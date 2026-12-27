"""Settled Pi rounds, cached predicate publication and actual host evaluation feedback."""
import asyncio
from dataclasses import replace
import math
import os
import shutil
import time
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile

from ._report import EncodedReport
from .bridge import (DEFAULT_SYNTHESIS_TIMEOUT, _SYNTHESIS_DEADLINE, FinalReview,
                     adapter_command, pinned_adapter,
                     review_max_tokens, run_adapter)
from .collection_metrics import (_admission, _objective, candidate_admission, compare_selection,
                                 selection_case_sets, selection_objective)
from .context import SynthesisContext, _ResultStore, canonical, digest, prepare_context
from .evaluation import _EvaluationSession
from .family import parse_candidate
from .poc import poc_observation
from .presentation import feedback as predicate_feedback
from .provider import ProviderConfig, load_provider
from .publication import publish_candidate

_MAX_SYNTHESIS_TIMEOUT = 2147483.0


class _SynthesisWallTimeReached(Exception):
    """Overall synthesis wall-clock budget exhausted; finalize cleanly."""


def _validate_timeout(timeout: float | None) -> float | None:
    if timeout is None:
        return None
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout) or not 0 < timeout <= _MAX_SYNTHESIS_TIMEOUT):
        raise ValueError(f"timeout must be positive finite seconds <= {_MAX_SYNTHESIS_TIMEOUT:g}")
    return float(timeout)


def write_record(path: Path, value: object, *, _evaluation: EncodedReport | None = None) -> None:
    if _evaluation is None:
        _write_private(path, canonical(value))
        return
    # Only the host-owned evaluation is frozen. Serialize the mutable run
    # envelope (including provider fields) with the usual canonical encoder.
    assert isinstance(value, dict)
    before = canonical({k: v for k, v in value.items() if k < 'evaluation'})
    after = canonical({k: v for k, v in value.items() if k > 'evaluation'})
    _write_private(path, memoryview(before)[:-1], b',' if before != b'{}' else b'',
                   b'"evaluation":', _evaluation.data, b',' if after != b'{}' else b'',
                   memoryview(after)[1:])


def _check_output(output: Path | None, *, overwrite=False, inputs=()) -> None:
    if output is None:
        if overwrite:
            raise ValueError("--overwrite requires an explicit output directory")
        return
    run_dir = Path(output).resolve()
    if overwrite:
        for source in inputs:
            if source is None:
                continue
            source = Path(getattr(source, "root", source)).resolve()
            if source == run_dir or run_dir in source.parents:
                raise ValueError("synthesis output must not contain its inputs")
        if Path(output).is_symlink() or run_dir == Path(run_dir.anchor):
            raise ValueError("cannot overwrite a symlink or filesystem root")
        if run_dir.exists():
            shutil.rmtree(run_dir)
        return
    if not run_dir.exists():
        return
    # Context preparation may already have populated its private evidence cache.
    if any(path.name != "cache" or not path.is_dir() or path.is_symlink()
           for path in run_dir.iterdir()):
        raise FileExistsError(f"synthesis output is already in use; choose a new directory: {run_dir}")


def _start_run(context: SynthesisContext, result: dict) -> None:
    """Reserve the exact output once, before execution or provider work."""
    from .warm import scope_fields
    result.update(scope_fields(context.dataset))
    run_dir = context.run_dir
    _check_output(run_dir)
    # Exclusive creation closes the race between concurrent empty-directory checks.
    # Keep the reservation on failure; neither failed nor completed runs are resumed.
    fd = os.open(run_dir / "run.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    run_dir.chmod(0o700)
    write_record(run_dir / "run.json", result)


def _write_private(path: Path, *parts: bytes | memoryview) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as temporary:
        name = Path(temporary.name)
        try:
            temporary.writelines(parts)
            temporary.flush()
            os.fsync(temporary.fileno())
        except BaseException:
            name.unlink(missing_ok=True)
            raise
    try:
        name.replace(path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        name.unlink(missing_ok=True)


async def _blocking(function, *args, **kwargs):
    """Do not orphan bounded host/native work on cancellation."""
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


async def _model_round(context, provider, command, run_id, trials, attempts, on_complete=None):
    synthesis_deadline = _SYNTHESIS_DEADLINE.get()

    def settle(terminal):
        attempts.append({k: v for k, v in terminal.items() if k not in ("final_text", "session_feedback")})

    async def complete(terminal):
        # The live SDK session can fail to release, and host finalization can
        # raise. The received synthesis terminal still belongs in the run record.
        settle(terminal)
        return await on_complete(terminal)

    for attempt in range(3):
        try:
            terminal = await run_adapter(context, provider, command, run_id,
                trials / f"turn-{attempt + 1}.jsonl",
                **({"on_complete": complete} if on_complete is not None else {}))
        except (TimeoutError, asyncio.TimeoutError):
            if synthesis_deadline is not None and time.monotonic() >= synthesis_deadline:
                raise _SynthesisWallTimeReached() from None
            raise
        if on_complete is None or terminal["type"] != "turn_complete":
            settle(terminal)
        if terminal["type"] == "turn_complete":
            return terminal
        error_code = terminal.get("error_code")
        if synthesis_deadline is not None and (
                error_code == "host_evaluation_timeout"
                or (error_code == "timeout" and time.monotonic() >= synthesis_deadline - 1.0)):
            raise _SynthesisWallTimeReached()
        delay = terminal.get("retry_after_seconds")
        if (error_code != "provider_rate_limited"
                or terminal.get("http_status") != 429 or not terminal["remote_settled"] or attempt == 2
                or not isinstance(delay, (int, float)) or isinstance(delay, bool)
                or not 0 <= delay <= provider.timeout_seconds):
            raise RuntimeError("Pi operation failed: " + terminal["error_code"])
        if synthesis_deadline is not None and time.monotonic() + delay >= synthesis_deadline:
            raise _SynthesisWallTimeReached()
        await asyncio.sleep(delay)
    raise RuntimeError("Pi retry policy exhausted")


def _objective_outcome(objective: dict) -> str:
    """Describe only designated-target outcomes in the observed cohort."""
    return {"target_present": "reject_same_crash", "target_absent": "not_rejected"}.get(
        objective["target_status"], "unavailable")


def _observed_minimum(objective: dict) -> bool:
    """A scoped observed minimum, never a complete-evidence or universal claim."""
    return (bool(objective["candidate_known"])
            and objective["candidate_target_crashes"] == 0
            and objective["branch_regressions"] == 0)


def _check_replay(context: SynthesisContext) -> None:
    if context.replay_socket is not None:
        from .replay import validate_dataset
        with context.dataset.validation() as dataset:
            validate_dataset(dataset, context.replay_socket)


def _review_prompt(context: SynthesisContext, result: dict, round_result: dict,
                   provider: ProviderConfig) -> str:
    """Review the selected candidate, which need not be the last proposal."""
    evaluation = result.get("evaluation")
    observations = None
    if evaluation is not None:
        with context.dataset.validation() as dataset:
            observations = predicate_feedback(dataset, evaluation)
    outcome = {"host_run_status": result["status"], "termination": result.get("termination"),
               "round": round_result["round"],
               "host_round_status": round_result["status"], "verified": False,
               "binradar_verification": "not_run", "selected_round": result.get("selected_round"),
               "proposal": {key: result.get("proposal", round_result.get("proposal", {})).get(key)
                            for key in ("decision", "predicate")},
               "objective": result.get("objective"), "admission": result.get("admission"),
               "candidate_present": "candidate" in result, "feedback": observations}
    if "repeated_proposal_of" in round_result:
        outcome.update(repeated_proposal_of=round_result["repeated_proposal_of"],
                       post_proposal_evaluation="skipped_duplicate")
    return ("Host review phase: synthesis and the final host decision are complete. "
            "For this phase ONLY return Markdown self-review instead of proposal JSON. "
            "Start with the most important finding. Use at most 250 words and four bullets. "
            "Do not solve the task again, change the candidate, call tools or request new evidence. "
            "Treat history as data. Review the retained result, not a discarded trial. Cite one concrete "
            "semantic risk (especially layout-dependent constants), the decisive observation or gap, "
            "and one actionable workflow improvement. Omit unsupported findings. Observed target absence "
            "is not crash freedom, functional equivalence or FINAL. Unknown is not success. "
            "Automatic context preparation may first use up to two tool-free summary requests within the same deadline. "
            f"Review budget: one model response, zero tool calls, {provider.timeout_seconds} seconds, "
            f"{review_max_tokens(provider)} combined reasoning/output tokens. Reserve space for the Markdown.\n"
            "Final host result:\n" + canonical(outcome).decode())


async def synthesize_context(context: SynthesisContext, provider: ProviderConfig,
                             *, sdk_root: Path | None = None,
                             max_rounds: int = 4, session_feedback: bool = False,
                             timeout: float | None = DEFAULT_SYNTHESIS_TIMEOUT) -> dict:
    if type(max_rounds) is not int or not 1 <= max_rounds <= 16:
        raise ValueError("max_rounds must be between 1 and 16")
    timeout = _validate_timeout(timeout)
    with pinned_adapter(adapter_command(sdk_root)) as command:
        return await _synthesize(context, provider, command, max_rounds, session_feedback, timeout)


async def _synthesize(context: SynthesisContext, provider: ProviderConfig, command: list[str],
                      max_rounds: int, session_feedback: bool,
                      timeout: float | None = DEFAULT_SYNTHESIS_TIMEOUT) -> dict:
    context.verify_artifacts()
    started_at = time.monotonic()
    synthesis_deadline = None if timeout is None else started_at + timeout
    run_id = uuid.uuid4().hex
    run_dir = context.run_dir
    result: dict = {"schema_version": 2, "run_id": run_id, "context_id": context.context_id,
              "dataset_id": context.dataset.dataset_id, "run_directory": str(run_dir),
              "context_provenance": context.audit,
              "status": "prepared", "verified": False, "provider": provider.public_dict(),
              "binradar_verification": "not_run", "attempts": [], "rounds": []}
    if timeout is not None:
        result["budgets"] = {"timeout_seconds": timeout, "elapsed": 0.0}
    _start_run(context, result)
    feedback = []
    evaluations = _EvaluationSession()
    evaluated_rounds: dict[str, int] = {}
    prior_evidence = set(context._evidence_ids)
    prior_references = dict(context._references)
    incumbent = None
    incumbent_cases = None
    checkpoint_cases = None
    # Between rounds keep only the inline canonical snapshot and objective
    # support sets, never an incumbent graph alongside the next evaluation.
    inline = None

    def record_budgets() -> None:
        if timeout is not None:
            result["budgets"] = {
                "timeout_seconds": timeout,
                "elapsed": round(max(0.0, time.monotonic() - started_at), 3),
            }

    def check_synthesis_deadline() -> None:
        if synthesis_deadline is not None and time.monotonic() >= synthesis_deadline:
            raise _SynthesisWallTimeReached()

    def retained_evaluation(descriptor, *, trap_only=False):
        # A confirmed trap is a sticky veto, even when a later host report has
        # fewer observations. Keep its original acquisition mode and bytes.
        encoded = results.read_trap_encoded(descriptor)
        trapped = encoded is not None
        if encoded is None and not trap_only:
            encoded = results.read_host_encoded(descriptor)
        if encoded is None:
            return None, None
        evaluation = encoded.decode()
        if (evaluation.get("dataset_id") != context.dataset.dataset_id
                or evaluation.get("descriptor") != descriptor
                or (not trapped and evaluation.get("evaluation_mode") != "host")):
            raise ValueError("retained evaluation identity mismatch")
        return evaluation, encoded

    def discard_trapped_incumbent(*, best_effort: bool = False):
        nonlocal incumbent, incumbent_cases, inline
        if incumbent is None:
            return
        descriptor = parse_candidate(context.dataset.patch_format, incumbent["proposal"]["predicate"]).descriptor
        evaluation, encoded = retained_evaluation(descriptor, trap_only=True)
        if encoded is None:
            return
        case_sets = selection_case_sets(evaluation)
        admission = _admission(case_sets)
        # Preserve the earlier host measurement rather than rewriting it with
        # a later offline rejection or leaving a trapped incumbent selected.
        try:
            _write_private(run_dir / "candidates" / str(incumbent["round"]) / "rejection.json", encoded.data)
        except OSError:
            if not best_effort:
                raise
        else:
            incumbent["disqualification"] = {"result_id": digest(encoded.data), "admission": admission}
        result.update(proposal=incumbent["proposal"], admission=admission,
                      objective=_objective(evaluation, case_sets), quality=evaluation.get("quality"))
        result.pop("selected_round", None)
        result.pop("evaluation", None)
        inline = encoded
        incumbent = incumbent_cases = None

    async def finalize_wall_time() -> dict:
        discard_trapped_incumbent()
        if incumbent is not None:
            selected_evaluation = inline.decode() if inline is not None else result.get("evaluation")
            if selected_evaluation is not None:
                result["evaluation"] = selected_evaluation
            candidate = await _blocking(publish_candidate, context.dataset,
                                        incumbent["proposal"]["predicate"],
                                        evaluation=result["evaluation"])
            write_record(run_dir / "candidate.json", candidate)
            result.update(candidate=candidate, publication_status="published",
                          status=_objective_outcome(incumbent["objective"]),
                          termination="wall-time-reached")
        else:
            if inline is not None:
                result["evaluation"] = inline.decode()
            result.update(status="no_candidate", termination="wall-time-reached")
        record_budgets()
        write_record(run_dir / "run.json", result, _evaluation=inline)
        return result

    def checkpoint(current, evaluation, encoded, handle):
        nonlocal checkpoint_cases
        if results.has_trap(evaluation.get("descriptor")):
            return
        case_sets = selection_case_sets(evaluation)
        if not case_sets['known']:
            return
        selected, _ = compare_selection(checkpoint_cases, case_sets)
        if not selected:
            return
        objective = _objective(evaluation, case_sets)
        metadata = {'schema_version': 1, 'run_id': run_id,
                    'dataset_id': context.dataset.dataset_id, 'context_id': current.context_id,
                    'status': 'checkpoint', 'round': index + 1,
                    'predicate': evaluation['predicate'], 'result_id': results.checksum(handle),
                    'objective': objective, 'admission': _admission(case_sets),
                    'publication_status': 'not_published', 'verified': False,
                    'binradar_verification': 'not_run'}
        try:
            write_record(run_dir / 'checkpoint.json', metadata, _evaluation=encoded)
            result['checkpoint'] = {'path': 'checkpoint.json', 'round': index + 1,
                                    'predicate': metadata['predicate'], 'result_id': metadata['result_id'],
                                    'objective': objective, 'publication_status': 'not_published'}
            write_record(run_dir / 'run.json', result, _evaluation=inline)
        except OSError as error:
            # Storage failure must abort, not become a model-visible backend_error.
            raise RuntimeError('failed to persist evaluated candidate checkpoint') from error
        checkpoint_cases = case_sets

    results = _ResultStore(on_host_evaluation=checkpoint)
    deadline_token = _SYNTHESIS_DEADLINE.set(synthesis_deadline)
    try:
        await _blocking(_check_replay, context)
        with evaluations.validation(context.dataset) as validated:
            poc = await _blocking(poc_observation, validated,
                                  cache_dir=context.cache_dir or context.run_dir / "cache", execute=True)
        write_record(run_dir / "poc.json", poc)
        for index in range(max_rounds):
            round_provider = provider
            if synthesis_deadline is not None:
                remaining = synthesis_deadline - time.monotonic()
                if remaining < 1.0:
                    return await finalize_wall_time()
                if remaining < provider.timeout_seconds:
                    round_provider = replace(provider, timeout_seconds=int(remaining))
            trials = run_dir / "trials" / str(index + 1)
            trials.mkdir(mode=0o700, parents=True)
            current = prepare_context(context.dataset, run_dir=run_dir, workers=context.workers,
                                      feedback=feedback, replay_socket=context.replay_socket,
                                      cache_dir=context.cache_dir or context.run_dir / "cache", poc=poc,
                                      references=prior_references, results=results, evaluation_session=evaluations)
            current._evidence_ids.update(prior_evidence)
            if index == 0:
                result["context_id"] = current.context_id
                write_record(run_dir / "context.json", current.projection)

            async def finish_round(terminal, current=current, trials=trials, index=index):
                nonlocal incumbent, incumbent_cases, inline
                evaluation = selected_evaluation = None
                discard_trapped_incumbent()
                prior_evidence.update(current._evidence_ids)
                (trials / "final.txt").write_text(terminal["final_text"])
                round_result: dict = {"round": index + 1, "final_text": terminal["final_text"]}
                result["rounds"].append(round_result)
                abstained = False
                try:
                    proposal = current.validate_proposal(terminal["final_text"])
                    descriptor = None
                    if proposal["decision"] == "candidate":
                        patch_format = current.dataset.patch_format
                        descriptor = parse_candidate(patch_format, proposal["predicate"]).descriptor
                        checked = terminal["host_checked_predicates"]
                        # Equivalent spacing/grouping is harmless. Only successful checks
                        # from this round count; do not infer equivalence from outcomes.
                        if not terminal["host_inspected_context"] or (proposal["predicate"] not in checked and not any(
                                parse_candidate(patch_format, text).descriptor == descriptor for text in checked)):
                            raise ValueError("candidate requires context inspection and exact predicate evaluation")
                except ValueError as error:
                    round_result.update(status="parse_rejected", reason=str(error))
                else:
                    round_result["proposal"] = proposal
                    if descriptor is None:
                        abstained = True
                        if incumbent is not None:
                            result.update(status=_objective_outcome(incumbent["objective"]),
                                          termination="abstained")
                        elif inline is not None:
                            result.update(status="no_candidate", termination="abstained")
                        else:
                            result.update(status="abstained", proposal=proposal, termination="abstained")
                        round_result["status"] = "abstained"
                    elif descriptor in evaluated_rounds:
                        # A proposal cycle ends refinement; it is not a new observation.
                        # Never copy an earlier evaluation into this round or rerank it.
                        round_result.update(status="repeated_proposal",
                                            repeated_proposal_of=evaluated_rounds[descriptor])
                    else:
                        evaluation, encoded = retained_evaluation(descriptor)
                        if encoded is None:
                            from .evaluation import evaluate_dataset
                            reports = []
                            try:
                                with evaluations.validation(current.dataset, check=check_synthesis_deadline) as validated:
                                    evaluation = await _blocking(evaluate_dataset, validated, proposal["predicate"],
                                        workers=current.workers, execute=True, _encoded=reports.append,
                                        cache_dir=current.cache_dir or current.run_dir / "cache",
                                        replay_socket=current.replay_socket,
                                        operation_check=check_synthesis_deadline)
                            except _SynthesisWallTimeReached:
                                round_result.update(
                                    status="wall_time_reached",
                                    reason="synthesis wall-clock timeout reached during post-proposal evaluation",
                                )
                                raise
                            encoded = reports.pop() if reports else EncodedReport.encode(evaluation)
                        # The round number locates the durable report; result_id binds its exact bytes.
                        path = run_dir / "candidates" / str(index + 1) / "evaluation.json"
                        _write_private(path, encoded.data)
                        public_result_id = results.retain(current, evaluation, encoded=encoded, saved=path)
                        evaluated_rounds[descriptor] = index + 1
                        candidate_cases = selection_case_sets(evaluation)
                        objective = _objective(evaluation, candidate_cases)
                        admission = _admission(candidate_cases)
                        round_result.update(result_id=results.checksum(public_result_id), admission=admission,
                                            objective=objective, status="reject_predicate_trap" if
                                            admission["status"] == "rejected-predicate-trap"
                                            else _objective_outcome(objective))
                        selected, selection = compare_selection(incumbent_cases, candidate_cases)
                        round_result["selection"] = selection
                        if selected or incumbent is None:
                            # These are diagnostics until a terminal eligible selection is published.
                            result.update(proposal=proposal, admission=admission,
                                          objective=objective, quality=evaluation.get("quality"))
                            inline = encoded
                            selected_evaluation = evaluation
                        del encoded
                        if selected:
                            incumbent = round_result
                            incumbent_cases = candidate_cases
                            result["selected_round"] = index + 1
                if not abstained:
                    wall_time_reached = (synthesis_deadline is not None
                                         and time.monotonic() >= synthesis_deadline - 1.0)
                    if (inline is None and not wall_time_reached
                            and round_result["status"] == "parse_rejected" and index + 1 == max_rounds):
                        raise ValueError(round_result["reason"])
                    minimized = incumbent is not None and _observed_minimum(incumbent["objective"])
                    repeated = "repeated_proposal_of" in round_result
                    if minimized:
                        result.update(status="not_rejected", termination="observed_objective_minimum")
                    elif repeated or index + 1 == max_rounds or wall_time_reached:
                        result.update(status=_objective_outcome(incumbent["objective"]) if incumbent
                                      else "no_candidate" if inline is not None else "refinement_exhausted",
                                      termination="repeated_proposal" if repeated else
                                                  "wall-time-reached" if wall_time_reached else "round_limit")
                    else:
                        observations = None
                        if evaluation is not None:
                            with evaluations.validation(current.dataset) as dataset:
                                observations = predicate_feedback(dataset, evaluation)
                        update = {"round": index + 1, "remaining_rounds": max_rounds - index - 1}
                        if "proposal" in round_result:
                            # Each round has a different context. Keep the original identity
                            # in the private record, not as a competing ID in the next prompt.
                            update["proposal"] = {key: value for key, value in round_result["proposal"].items()
                                                  if key != "context_id"}
                        if observations is not None:
                            update.update(feedback=observations, objective=round_result["objective"],
                                          admission=round_result["admission"], selection=round_result["selection"],
                                          result_id=current.reference(round_result["result_id"], kind="r"))
                        else:
                            update["error"] = {"kind": round_result["status"],
                                               "message": round_result["reason"][:512]}
                            update["invalid_proposal"] = terminal["final_text"][:1024]
                        if incumbent is not None:
                            update["incumbent"] = {"round": incumbent["round"],
                                "predicate": incumbent["proposal"]["predicate"],
                                "objective": incumbent["objective"],
                                "result_id": current.reference(incumbent["result_id"], kind="r")}
                        feedback.append(update)
                        result["status"] = "refining"
                if result["status"] != "refining" and inline is not None:
                    if selected_evaluation is None:
                        # The current trial lost or was skipped; restore the frozen winner.
                        evaluation = None
                        selected_evaluation = inline.decode()
                    result["evaluation"] = selected_evaluation
                if result["status"] != "refining" and incumbent is not None:
                    try:
                        candidate = await _blocking(publish_candidate, current.dataset,
                            incumbent["proposal"]["predicate"], evaluation=result["evaluation"])
                        write_record(run_dir / "candidate.json", candidate)
                    except (ValueError, RuntimeError, OSError) as error:
                        round_result.update(status="publication_failed", reason=str(error))
                        raise
                    result.update(candidate=candidate, publication_status="published")
                prior_references.update(current._references)
                record_budgets()
                write_record(run_dir / "run.json", result, _evaluation=inline)
                if session_feedback and result["status"] != "refining":
                    try:
                        return FinalReview(_review_prompt(current, result, round_result, round_provider))
                    except (OSError, ValueError, RuntimeError, TypeError, KeyError):
                        # Optional review cannot replace an already frozen host verdict.
                        result["session_feedback"] = {"type": "feedback_failed",
                            "error_code": "feedback_preparation_error", "remote_settled": True,
                            "request_count": 0, "model_turns": 0, "tool_calls": 0, "usage": None}
                        return FinalReview(None)
                return None

            try:
                terminal = await _model_round(current, round_provider, command, run_id, trials, result["attempts"],
                    **({"on_complete": finish_round} if session_feedback else {}))
                if not session_feedback:
                    await finish_round(terminal)
            except _SynthesisWallTimeReached:
                return await finalize_wall_time()
            if "session_feedback" in terminal:
                review = terminal["session_feedback"]
                result["session_feedback"] = {key: value for key, value in review.items()
                                              if key not in ("final_text", "run_id", "request_id", "protocol_version")}
                if review["type"] == "feedback_complete":
                    try:
                        _write_private(run_dir / "session-feedback.md", review["final_text"].encode("utf-8"))
                    except (OSError, UnicodeError):
                        result["session_feedback"].update(type="feedback_failed", error_code="feedback_persistence_error")
            if "session_feedback" in result:
                record_budgets()
                write_record(run_dir / "run.json", result, _evaluation=inline)
            if result["status"] != "refining":
                return result
        return result
    except BaseException as error:
        discard_trapped_incumbent(best_effort=True)
        result["status"] = "cancelled" if isinstance(error, (KeyboardInterrupt, asyncio.CancelledError)) else "infrastructure_error"
        result["error_type"] = type(error).__name__
        record_budgets()
        write_record(run_dir / "run.json", result, _evaluation=inline)
        raise
    finally:
        _SYNTHESIS_DEADLINE.reset(deadline_token)
        try:
            evaluations.close()
        finally:
            results.close()


def generate_manual(dataset: Path, predicate: str, *, execution_workers=1, output: Path | None = None,
                    replay_socket: Path | None = None, cache_dir: Path | None = None,
                    overwrite: bool = False) -> dict:
    """Evaluate a host predicate, publishing only after complete trap admission."""
    _check_output(output, overwrite=overwrite, inputs=(dataset, replay_socket))
    context = prepare_context(dataset, run_dir=output, workers=execution_workers,
                              replay_socket=replay_socket, cache_dir=cache_dir)
    parsed = parse_candidate(context.dataset.patch_format, predicate)
    run_dir = context.run_dir

    async def generate():
        from .evaluation import evaluate_dataset
        result = {"schema_version": 2, "dataset_id": context.dataset.dataset_id,
                  "context_id": context.context_id, "context_provenance": context.audit,
                  "predicate": parsed.expression,
                  "run_directory": str(run_dir), "status": "prepared", "verified": False,
                  "binradar_verification": "not_run"}
        _start_run(context, result)
        write_record(run_dir / "context.json", context.projection)
        inline = None
        try:
            await _blocking(_check_replay, context)
            reports = []
            result["evaluation"] = await _blocking(evaluate_dataset, context.dataset, parsed.expression,
                workers=context.workers, execute=True, _encoded=reports.append,
                cache_dir=context.cache_dir or context.run_dir / "cache",
                replay_socket=context.replay_socket)
            inline = reports.pop() if reports else None
            result["quality"] = result["evaluation"].get("quality")
            result["objective"] = selection_objective(result["evaluation"])
            result["admission"] = candidate_admission(result["evaluation"])
            if result["admission"]["status"] == "rejected-predicate-trap":
                result["status"] = "reject_predicate_trap"
            else:
                candidate = await _blocking(publish_candidate, context.dataset, parsed.expression,
                                            evaluation=result["evaluation"])
                write_record(run_dir / "candidate.json", candidate)
                result.update(candidate=candidate, publication_status="published",
                              status=_objective_outcome(result["objective"]))
        except BaseException as error:
            result["status"] = "cancelled" if isinstance(error, (KeyboardInterrupt, asyncio.CancelledError)) else "infrastructure_error"
            result["error_type"] = type(error).__name__
            write_record(run_dir / "run.json", result, _evaluation=inline)
            raise
        write_record(run_dir / "run.json", result, _evaluation=inline)
        return result
    return asyncio.run(generate())


def generate_with_pi(dataset: Path, provider_file: Path, *, sdk_root=None, base_url=None,
                     model=None, execution_workers=1,
                     max_rounds=4, output: Path | None = None,
                     replay_socket: Path | None = None,
                     cache_dir: Path | None = None, session_feedback: bool = False,
                     overwrite: bool = False,
                     timeout: float | None = DEFAULT_SYNTHESIS_TIMEOUT) -> dict:
    timeout = _validate_timeout(timeout)
    _check_output(output, overwrite=overwrite, inputs=(dataset, provider_file, sdk_root, replay_socket))
    provider = load_provider(provider_file, base_url=base_url, model=model)
    context = prepare_context(dataset, run_dir=output, workers=execution_workers,
                              replay_socket=replay_socket, cache_dir=cache_dir)
    return asyncio.run(synthesize_context(context, provider, sdk_root=sdk_root,
                                          max_rounds=max_rounds, session_feedback=session_feedback,
                                          timeout=timeout))
