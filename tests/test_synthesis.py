"""Refinement failures and exact host checks; no provider, target or fake verdict."""
import asyncio
import json

import pytest

from taosc_llm.context import prepare_context
from taosc_llm.provider import ProviderConfig
from taosc_llm import synthesis
from test_context_tools import make_dataset, proposal


def terminal(context, final, checked):
    return {"type": "turn_complete", "final_text": final, "host_inspected_context": True,
            "host_checked_predicates": checked}


@pytest.mark.parametrize("settled,status,delay,code,expected_attempts", [
    (True, 429, 2, "provider_rate_limited", 3),
    (False, 429, 2, "provider_rate_limited", 1),
    (True, 401, 2, "provider_rate_limited", 1),
    (True, 429, None, "provider_rate_limited", 1),
    (True, 429, True, "provider_rate_limited", 1),
    (True, 429, -1, "provider_rate_limited", 1),
    (True, 429, 31, "provider_rate_limited", 1),
    (True, 429, 2, "diagnostic_persistence_error", 1),
])
def test_retry_uses_terminal_settlement_and_existing_bounds(
        tmp_path, monkeypatch, settled, status, delay, code, expected_attempts):
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1",
                              model="offline", timeout_seconds=30)
    journals = []
    delays = []
    async def fail(context, provider, command, run_id, journal):
        journals.append(journal.name)
        return {"type": "turn_failed", "remote_settled": settled, "http_status": status,
                "retry_after_seconds": delay, "error_code": code,
                "request_count": 1}
    async def sleep(seconds):
        delays.append(seconds)
    monkeypatch.setattr(synthesis, "run_adapter", fail)
    monkeypatch.setattr(synthesis.asyncio, "sleep", sleep)
    attempts = []
    with pytest.raises(RuntimeError, match="Pi operation failed"):
        asyncio.run(synthesis._model_round(None, provider, ["not-executed"], "offline", tmp_path, attempts))
    assert journals == [f"turn-{index + 1}.jsonl" for index in range(expected_attempts)]
    assert len(attempts) == expected_attempts
    assert delays == [delay] * (expected_attempts - 1)
    assert all(attempt["remote_settled"] is settled for attempt in attempts)


@pytest.mark.parametrize("session_feedback", [False, True])
def test_retry_accounting_precedes_successful_host_callback(tmp_path, monkeypatch, session_feedback):
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    attempts = []
    rate = {"type": "turn_failed", "remote_settled": True, "http_status": 429, "retry_after_seconds": 0,
            "error_code": "provider_rate_limited", "request_count": 1}
    complete = {"type": "turn_complete", "request_count": 3, "remote_settled": True}
    response = {**complete, "final_text": "offline synthesis proposal"}

    async def model(context, provider, command, run_id, journal, *, on_complete=None):
        if journal.name == "turn-1.jsonl":
            return rate
        assert journal.name == "turn-2.jsonl"
        if on_complete is not None:
            await on_complete(response)
        return response

    async def finish(terminal):
        assert terminal == response
        assert attempts == [rate, complete]

    monkeypatch.setattr(synthesis, "run_adapter", model)
    result = asyncio.run(synthesis._model_round(None, provider, ["not-executed"], "offline", tmp_path, attempts,
                                                on_complete=finish if session_feedback else None))
    assert result == response
    assert attempts == [rate, complete]


def test_exact_candidate_must_have_been_evaluated(tmp_path, monkeypatch):
    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "runs")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    async def model(current, *args):
        return terminal(current, proposal(current, predicate="rax < 0"), ["rax <= 0"])
    monkeypatch.setattr(synthesis, "_model_round", model)
    with pytest.raises(ValueError, match="exact predicate"):
        asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=1))
    result = json.loads((context.run_dir / "run.json").read_text())
    assert result["status"] == "infrastructure_error"
    assert result["error_type"] == "ValueError"
    assert result["rounds"][0]["status"] == "parse_rejected"
    assert "exact predicate" in result["rounds"][0]["reason"]
    assert not (tmp_path / "runs" / "candidates").exists()
    assert result["verified"] is False


def test_settled_decorated_final_still_requires_a_checked_guard_and_host_evaluation(tmp_path, monkeypatch):
    context = prepare_context(make_dataset(tmp_path / 'dataset'), run_dir=tmp_path / 'result')
    provider = ProviderConfig(api_key='offline-only', base_url='https://example.invalid/v1', model='offline')
    monkeypatch.setattr(synthesis, 'adapter_command', lambda _: ['not-executed'])

    async def model(current, *args):
        first = not json.loads(current._feedback)
        expression = 'rdi < 8600000000' if first else '(rax < 0)'
        final = proposal(current, predicate=expression, assumptions_note=None, evidence_summary='diagnostic only')
        final += '\n</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'
        return terminal(current, final, [expression] if first else ['rax<0'])

    monkeypatch.setattr(synthesis, '_model_round', model)
    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2))
    first, last = result['rounds']
    assert first['status'] == 'parse_rejected' and 'address-like' in first['reason']
    assert 'result_id' not in first and last['result_id'] == result['candidate']['evaluation_sha256']
    assert result['selected_round'] == 2 and result['candidate']['predicate'] == '(rax < 0)'
    assert result['verified'] is False and result['binradar_verification'] == 'not_run'
    assert 'assumptions_note' not in last['proposal'] and 'evidence_summary' not in last['proposal']
    assert last['final_text'] == (context.run_dir / 'trials/2/final.txt').read_text()
    assert 'assumptions_note' in last['final_text'] and last['final_text'].endswith('</｜DSML｜ calls>')


def test_parser_feedback_does_not_mask_real_build_failure(tmp_path, monkeypatch):
    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "runs")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    prompts = []
    async def model(current, *args):
        prompts.append(current.initial_prompt())
        if len(prompts) == 1:
            return terminal(current, proposal(current, predicate="rax &&"), [])
        latest = json.loads(current._feedback)[-1]
        if len(prompts) == 2:
            assert latest['error']['kind'] == 'parse_rejected'
            assert json.loads(latest['invalid_proposal'])['predicate'] == 'rax &&'
            return terminal(current, proposal(current), ["rax < 0"])
        pytest.fail("a real publication failure must stop before another provider round")
    monkeypatch.setattr(synthesis, "_model_round", model)
    # A changed frozen runtime must remain fatal after recoverable parser feedback.
    original_publish = synthesis.publish_candidate
    def tampered(dataset, predicate, *, evaluation):
        dataset.artifact('fixture.brcached').write_bytes(b'changed runtime')
        return original_publish(dataset, predicate, evaluation=evaluation)
    monkeypatch.setattr(synthesis, 'publish_candidate', tampered)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2))
    result = json.loads((context.run_dir / "run.json").read_text())
    assert len(prompts) == 2
    assert [r["status"] for r in result["rounds"]] == ["parse_rejected", "publication_failed"]
    assert result["rounds"][-1]["proposal"]["predicate"] == "rax < 0"
    assert result["status"] == "infrastructure_error" and result["verified"] is False
    assert result["binradar_verification"] == "not_run"
    assert 'evaluation' not in result['rounds'][-1]
    assert result['evaluation'] == json.loads((context.run_dir / 'candidates/2/evaluation.json').read_bytes())
    assert result["selected_round"] == 2
    assert "candidate" not in result and "publication_status" not in result
    assert not (context.run_dir / "candidate.json").exists()


@pytest.mark.parametrize("error,status", [(RuntimeError("intentional benign abort"), "infrastructure_error"),
                                         (asyncio.CancelledError(), "cancelled")])
def test_manual_failure_retains_unverified_run_record(tmp_path, monkeypatch, error, status):
    dataset = make_dataset(tmp_path / "dataset")
    def abort_build(*args, **kwargs):
        raise error
    monkeypatch.setattr(synthesis, "publish_candidate", abort_build)
    with pytest.raises(type(error)):
        synthesis.generate_manual(dataset, "0", output=tmp_path / "runs")
    record = tmp_path / "runs" / "run.json"
    result = json.loads(record.read_text())
    before = record.read_bytes()
    with pytest.raises(FileExistsError):
        synthesis.generate_manual(dataset, "0", output=tmp_path / "runs")
    assert record.read_bytes() == before
    assert result["run_directory"] == str(tmp_path / "runs")
    assert result["status"] == status and result["error_type"] == type(error).__name__
    assert result["verified"] is False and result["binradar_verification"] == "not_run"
    assert "candidate" not in result and "publication_status" not in result
    assert result["evaluation"] and result["admission"]["status"] == "eligible"
    assert not record.with_name("candidate.json").exists()
    assert json.loads(record.with_name("context.json").read_text())["context_id"] == result["context_id"]


@pytest.mark.parametrize('mode', ['manual', 'llm', 'llm_entry'])
@pytest.mark.parametrize('occupied', ['run.json', 'context.json', 'legacy/run.json', 'symlink'])
def test_existing_output_is_rejected_without_execution_or_overwrite(tmp_path, monkeypatch, mode, occupied):
    dataset = make_dataset(tmp_path / 'dataset')
    output = tmp_path / 'result'
    output.mkdir()
    if occupied == 'symlink':
        original = tmp_path / 'original.json'
        original.write_bytes(b'preserve original result')
        marker = output / 'run.json'
        marker.symlink_to(original)
    else:
        marker = output / occupied
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_bytes(b'preserve original result')
    context = prepare_context(dataset, run_dir=output)

    def forbidden(*args, **kwargs):
        pytest.fail('occupied output must fail before execution or provider work')

    monkeypatch.setattr(synthesis, 'adapter_command', lambda _: ['not-executed'])
    monkeypatch.setattr(synthesis, 'publish_candidate', forbidden)
    monkeypatch.setattr(synthesis, '_model_round', forbidden)
    monkeypatch.setattr(synthesis, 'poc_observation', forbidden)
    monkeypatch.setattr(synthesis, 'prepare_context', forbidden)
    monkeypatch.setattr(synthesis, 'load_provider', forbidden)
    with pytest.raises(FileExistsError):
        if mode == 'manual':
            synthesis.generate_manual(dataset, '0', output=output)
        elif mode == 'llm_entry':
            synthesis.generate_with_pi(dataset, tmp_path / 'provider.env', output=output)
        else:
            provider = ProviderConfig(api_key='offline-only', base_url='https://example.invalid/v1', model='offline')
            asyncio.run(synthesis.synthesize_context(context, provider))
    assert marker.read_bytes() == b'preserve original result'
    assert not (output / 'trials').exists() and not (output / 'candidate.json').exists()


@pytest.mark.parametrize('mode', ['manual', 'llm'])
def test_explicit_overwrite_replaces_old_run_before_new_context(tmp_path, monkeypatch, mode):
    dataset = make_dataset(tmp_path / 'dataset')
    output = tmp_path / 'result'
    output.mkdir()
    (output / 'run.json').write_text('old result')
    original = synthesis.prepare_context

    def context(*args, **kwargs):
        record = output / 'run.json'
        if record.exists():
            assert json.loads(record.read_text())['dataset_id'] == dataset.dataset_id
        return original(*args, **kwargs)

    monkeypatch.setattr(synthesis, 'prepare_context', context)
    if mode == 'manual':
        result = synthesis.generate_manual(dataset, '0', output=output, overwrite=True)
    else:
        provider = ProviderConfig(api_key='offline-only', base_url='https://example.invalid/v1', model='offline')
        monkeypatch.setattr(synthesis, 'load_provider', lambda *args, **kwargs: provider)
        monkeypatch.setattr(synthesis, 'adapter_command', lambda _: ['not-executed'])
        async def abstain(current, *args, **kwargs):
            return terminal(current, proposal(current, decision='abstain', predicate=None), [])
        monkeypatch.setattr(synthesis, '_model_round', abstain)
        result = synthesis.generate_with_pi(dataset, tmp_path / 'provider.env', output=output, overwrite=True)
    assert json.loads((output / 'run.json').read_text())['dataset_id'] == dataset.dataset_id
    assert result['verified'] is False


@pytest.mark.parametrize('target', ['dataset', 'parent', 'symlink'])
def test_overwrite_does_not_remove_inputs(tmp_path, target):
    dataset = make_dataset(tmp_path / 'dataset')
    output = dataset.root if target == 'dataset' else tmp_path
    if target == 'symlink':
        output = tmp_path / 'linked'
        output.symlink_to(dataset.root, target_is_directory=True)
    before = (dataset.root / 'manifest.json').read_bytes()
    with pytest.raises(ValueError):
        synthesis.generate_manual(dataset, '0', output=output, overwrite=True)
    assert (dataset.root / 'manifest.json').read_bytes() == before


def test_dataset_verify_command_checks_hashes_without_execution(tmp_path, monkeypatch, capsys):
    from taosc_llm import cli, evaluation
    dataset = make_dataset(tmp_path / 'dataset')
    monkeypatch.setattr(evaluation, 'evaluate_dataset', lambda *args, **kwargs: pytest.fail('verify must not execute'))
    assert cli.evaluate_main(['--dataset', str(dataset.root), '--verify']) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['status'] == 'dataset_valid' and report['verified'] is False
    (dataset.root / 'state.brch').write_bytes(b'changed')
    assert cli.evaluate_main(['--dataset', str(dataset.root), '--verify']) == 1


def test_concurrent_output_claim_has_one_owner_and_preserves_cache(tmp_path):
    context = prepare_context(make_dataset(tmp_path / 'dataset'), run_dir=tmp_path / 'result')
    context.run_dir.chmod(0o755)
    cache = context.run_dir / 'cache'
    cache.mkdir()
    (cache / 'observation').write_bytes(b'preserve cached evidence')

    def claim(owner):
        try:
            synthesis._start_run(context, {'owner': owner})
        except FileExistsError:
            return None
        return owner

    async def race():
        return await asyncio.gather(*(asyncio.to_thread(claim, owner) for owner in range(16)))

    winners = [owner for owner in asyncio.run(race()) if owner is not None]
    assert len(winners) == 1
    record = context.run_dir / 'run.json'
    assert json.loads(record.read_text())['owner'] == winners[0]
    assert context.run_dir.stat().st_mode & 0o777 == 0o700
    assert record.stat().st_mode & 0o777 == 0o600
    assert (cache / 'observation').read_bytes() == b'preserve cached evidence'
    assert {entry.name for entry in context.run_dir.iterdir()} == {'run.json', 'cache'}


def test_cli_stdout_is_one_json_after_native_and_child_diagnostics(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    from taosc_llm import cli

    code = r'''import os, subprocess, sys
sys.path.insert(0, sys.argv[1])
from taosc_llm.cli import _run

def operation():
    print("python diagnostic")
    os.write(1, b"native diagnostic\n")
    subprocess.run([sys.executable, "-c", "print('child diagnostic')"], check=True)
    return {"status": "prepared", "verified": False}

raise SystemExit(_run("fixture", operation))
'''
    result = subprocess.run([sys.executable, "-I", "-c", code,
                             str(Path(cli.__file__).resolve().parent.parent)],
                            cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode == 0
    assert json.loads(result.stdout) == {"status": "prepared", "verified": False}
    assert set(result.stderr.splitlines()) == {
        "python diagnostic", "native diagnostic", "child diagnostic"}


def test_manual_cli_rejects_provider_round_limit(tmp_path):
    from taosc_llm.cli import main
    with pytest.raises(SystemExit) as error:
        main(["--dataset", str(tmp_path), "--predicate", "0", "--max-rounds", "2"])
    assert error.value.code == 2


def test_blocking_tool_cancellation_waits_for_worker():
    import threading
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    def work():
        started.set()
        release.wait(5)
        finished.set()
    async def scenario():
        task = asyncio.create_task(synthesis._blocking(work))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()
    asyncio.run(scenario())


@pytest.mark.parametrize("outcome", ["not_rejected", "unavailable", "abstained"])
def test_feedback_follows_final_host_outcome_only(tmp_path, monkeypatch, outcome):
    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "runs")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    prompts = []
    settled = []
    written = []
    write_record = synthesis.write_record

    def record(path, value, **kwargs):
        if path.name == "run.json":
            written.append((value["status"], len(value["attempts"]), "session_feedback" in value))
        write_record(path, value, **kwargs)

    monkeypatch.setattr(synthesis, "write_record", record)

    async def model(current, provider, command, run_id, journal, *, on_complete):
        # First round is invalid; it must settle/release without a review call.
        first = not settled
        final = (proposal(current, predicate="rax &&") if first
                 else proposal(current, decision="abstain", predicate=None) if outcome == "abstained"
                 else proposal(current))
        response = {**terminal(current, final, ["rax < 0"]), "request_count": 2 if first else 1}
        review = await on_complete(response)
        prompt = review.prompt if review is not None else None
        settled.append(final)
        prompts.append(prompt)
        if prompt is not None:
            reviewed = json.loads(prompt[prompt.index('{'):])
            assert reviewed['host_run_status'] == outcome
            if outcome != 'abstained':
                assert reviewed['objective'] == reviewed['feedback']['objective']
                assert reviewed['objective']['candidate_known'] == (outcome == 'not_rejected')
                assert reviewed['objective']['candidate_target_crashes'] == 0
            assert '32768 combined reasoning/output tokens' in prompt
            assert '250 words and four bullets' in prompt
            assert "private-host-path" not in prompt
            assert "raw-provider-secret" not in prompt
            response["session_feedback"] = {"type": "feedback_complete", "final_text": "# Review\nBounded evidence.",
                "remote_settled": True, "model_turns": 1, "tool_calls": 0,
                "request_count": 1, "usage": None}
        return response

    def build(*args, **kwargs):
        return {"status": "published", "verified": False}

    def evaluate(*args, **kwargs):
        return {"status": outcome, "evaluation_mode": "host", "private_path": "private-host-path",
                "quality": {"status": "improved" if outcome == "not_rejected" else "incomplete",
                            "counts": {}, "reasons": []},
                "report_summary": {"domains": {}}, "cases": [{"case_id": "function:0", "source": "raw-provider-secret",
                    "report": {"case_id": "function:0", "domain": "function",
                               "candidate": {"outcome": "normal" if outcome == "not_rejected" else "unknown"},
                               "activation": {"status": "unknown"}}}]}

    monkeypatch.setattr(synthesis, "run_adapter", model)
    monkeypatch.setattr(synthesis, "publish_candidate", build)
    from taosc_llm import evaluation
    monkeypatch.setattr(evaluation, "evaluate_dataset", evaluate)
    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2, session_feedback=True))
    assert result["status"] == outcome and result["verified"] is False
    assert prompts[0] is None and prompts[1] is not None
    assert written == [("prepared", 0, False), ("refining", 1, False), (outcome, 2, False), (outcome, 2, True)]
    path = context.run_dir / "session-feedback.md"
    assert path.read_text() == "# Review\nBounded evidence."
    assert path.stat().st_mode & 0o777 == 0o600
    assert "final_text" not in result["session_feedback"]
    assert [attempt["request_count"] for attempt in result["attempts"]] == [2, 1]
    assert all(not {"final_text", "session_feedback"}.intersection(attempt) for attempt in result["attempts"])
    assert json.loads((context.run_dir / "run.json").read_text()) == result


def test_feedback_failure_is_separate_from_abstention(tmp_path, monkeypatch):
    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "runs")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])

    async def model(current, provider, command, run_id, journal, *, on_complete):
        response = terminal(current, proposal(current, decision="abstain", predicate=None), [])
        assert await on_complete(response) is not None
        response["session_feedback"] = {"type": "feedback_failed", "error_code": "timeout",
                                        "remote_settled": False, "request_count": 1}
        return response

    monkeypatch.setattr(synthesis, "run_adapter", model)
    result = asyncio.run(synthesis.synthesize_context(context, provider, session_feedback=True))
    assert result["status"] == "abstained"
    assert result["session_feedback"]["error_code"] == "timeout"
    assert not (context.run_dir / "session-feedback.md").exists()


def test_review_preparation_failure_preserves_frozen_verdict(tmp_path, monkeypatch):
    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "runs")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])

    def fail_review(*args):
        raise ValueError("evidence changed after final host result")

    async def model(current, provider, command, run_id, journal, *, on_complete):
        response = terminal(current, proposal(current, decision="abstain", predicate=None), [])
        review = await on_complete(response)
        assert review is not None and review.prompt is None
        return response

    monkeypatch.setattr(synthesis, "_review_prompt", fail_review)
    monkeypatch.setattr(synthesis, "run_adapter", model)
    result = asyncio.run(synthesis.synthesize_context(context, provider, session_feedback=True))
    assert result["status"] == "abstained" and result["verified"] is False
    assert result["session_feedback"]["error_code"] == "feedback_preparation_error"
    record = json.loads((context.run_dir / "run.json").read_text())
    assert record["status"] == "abstained"
    assert not (context.run_dir / "session-feedback.md").exists()


def test_manual_cli_rejects_session_feedback_before_preparing(tmp_path):
    from taosc_llm.cli import main
    output = tmp_path / "must-not-exist"
    with pytest.raises(SystemExit) as error:
        main(["--dataset", str(tmp_path), "--predicate", "0", "--session-feedback", "--output", str(output)])
    assert error.value.code == 2 and not output.exists()


def test_provider_preflight_precedes_prompt_and_survives_refinement(tmp_path, monkeypatch):
    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "runs")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    original_preflight = synthesis.poc_observation
    preflights = []
    rounds = []
    alias = None

    def preflight(dataset, *, cache_dir, execute):
        assert execute is True and not rounds
        preflights.append((dataset, cache_dir))
        # The fixture has no frozen POC: exercise the real unavailable observation,
        # not invented registers or a fake original/neutral outcome.
        return original_preflight(dataset, cache_dir=cache_dir, execute=False)

    async def model(current, *args):
        nonlocal alias
        assert len(preflights) == 1 and current._poc is not None
        rounds.append(current)
        if len(rounds) == 1:
            alias = current.reference("private-test-evidence")
            return terminal(current, proposal(current, predicate="rax &&"), [])
        assert current.reference("private-test-evidence") == alias
        assert current._poc == rounds[0]._poc
        return terminal(current, proposal(current, decision="abstain", predicate=None), [])

    monkeypatch.setattr(synthesis, "poc_observation", preflight)
    monkeypatch.setattr(synthesis, "_model_round", model)
    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2))
    assert result["status"] == "abstained" and len(rounds) == 2
    assert preflights[0][1] == context.run_dir / "cache"
    run = context.run_dir
    assert json.loads((run / "poc.json").read_text()) == rounds[0]._poc
    assert json.loads((run / "context.json").read_text())["context_id"] == result["context_id"]
    assert result["context_provenance"] == context.audit
    assert result["run_directory"] == str(run)
    before = (run / 'run.json').read_bytes()
    with pytest.raises(FileExistsError):
        asyncio.run(synthesis.synthesize_context(context, provider))
    assert (run / 'run.json').read_bytes() == before
    assert len(preflights) == 1


def test_manual_mode_does_not_run_provider_preflight(tmp_path, monkeypatch):
    dataset = make_dataset(tmp_path / "dataset")

    def forbidden(*args, **kwargs):
        pytest.fail("manual generation must not run provider POC preflight")

    def stop(*args, **kwargs):
        raise RuntimeError("stop before publication")

    monkeypatch.setattr(synthesis, "poc_observation", forbidden)
    monkeypatch.setattr(synthesis, "publish_candidate", stop)
    with pytest.raises(RuntimeError, match="stop before publication"):
        synthesis.generate_manual(dataset, "0", output=tmp_path / "runs")


def test_refinement_uses_same_minimal_feedback_as_review(tmp_path, monkeypatch):
    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "runs")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    evaluated = {"status": "reject_same_crash", "evaluation_mode": "host",
                 "report_summary": {"audit_digest": "private-summary-digest"},
                 "cases": [{"case_id": "function:0", "report": {
                     "case_id": "function:0", "domain": "function",
                     "candidate": {"outcome": "target_crash"},
                     "activation": {"status": "not_fired"}}},
                    {"case_id": "function:1", "report": {
                     "case_id": "function:1", "domain": "function",
                     "candidate": {"outcome": "other_crash"},
                     "activation": {"status": "unknown"}}}]}
    calls = []

    async def model(current, *args):
        calls.append(current)
        if len(calls) == 1:
            return terminal(current, proposal(current), ["rax < 0"])
        feedback = json.loads(current._feedback)[0]
        assert feedback["feedback"]["missed_target_crashes"]["count"] == 1
        retrieved = current.call_tool("get_candidate_result", {
            "context_id": current.context_id, "result_id": feedback["result_id"]})
        assert retrieved["ok"] and retrieved["missed_target_crashes"]["count"] == 1
        # A valid, same-size substitute is not the report bound to this handle.
        path = current.run_dir / 'candidates/1/evaluation.json'
        saved = path.read_bytes()
        path.write_bytes(saved.replace(b'function:0', b'function:9'))
        changed = current.call_tool('get_candidate_result', {
            'context_id': current.context_id, 'result_id': feedback['result_id']})
        assert changed['error']['code'] == 'backend_error'
        path.write_bytes(saved)
        assert feedback["result_id"].startswith("r") and len(feedback["result_id"]) < 10
        public = json.dumps(feedback)
        for forbidden in ("report_summary", "private-summary-digest", "case_results"):
            assert forbidden not in public
        return terminal(current, proposal(current, decision="abstain", predicate=None), [])

    def build(*args, **kwargs):
        return {"status": "published", "verified": False}

    from taosc_llm import evaluation
    monkeypatch.setattr(synthesis, "_model_round", model)
    monkeypatch.setattr(synthesis, "publish_candidate", build)
    monkeypatch.setattr(evaluation, "evaluate_dataset", lambda *args, **kwargs: evaluated)
    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2))
    assert result["status"] == "reject_same_crash" and len(calls) == 2
    assert result["termination"] == "abstained" and result["selected_round"] == 1
    assert result["evaluation"] == evaluated
    # The selected evaluation is inline once; the round binds the separate full report.
    import hashlib
    report = (context.run_dir / 'candidates/1/evaluation.json').read_bytes()
    from taosc_llm.dataset import canonical
    run = (context.run_dir / 'run.json').read_bytes()
    assert run == canonical(result)
    saved = json.loads(run)
    assert saved['evaluation'] == json.loads(report) == evaluated
    assert saved['rounds'][0]['result_id'] == hashlib.sha256(report).hexdigest()
    assert all('evaluation' not in row for row in saved['rounds'])
    assert not calls[0]._results


def quality_round(*, repaired=(), normals=(), branches=(), misses=(), missing=(), others=(), gaps=(),
                  traps=(), predicate="rax < 0"):
    """Saved report boundary fixtures with actual outcomes, not quality-only scores."""
    from test_collection_metrics import case
    from taosc_llm.evidence import summarize_quality

    rows = []
    for ids, facet in ((repaired, "improved"), (normals, "preserved_normal"),
                       (branches, "branch_regressions"), (misses, "target_misses"),
                       (missing, "unavailable"), (others, "other_crashes"), (gaps, "baseline_gaps"),
                       (traps, "predicate_traps")):
        for identifier in ids:
            normal = facet in ("preserved_normal", "branch_regressions")
            row = case(int.from_bytes(identifier.encode(), 'big'),
                       original='normal' if normal else 'target_crash',
                       neutral='normal' if normal else 'target_crash',
                       outcome={'target_misses': 'target_crash', 'unavailable': 'unknown',
                                'other_crashes': 'other_crash'}.get(facet, 'normal'),
                       comparison='different' if facet == 'branch_regressions' else 'equal')
            if facet == 'baseline_gaps':
                row['report']['neutral_baseline']['compatible_control'] = False
            if facet == 'predicate_traps':
                row['report']['activation']['status'] = 'trapped'
                row['report']['candidate']['outcome'] = 'unknown'
            row['report']['quality'] = {
                'category': facet, 'facets': [facet], 'known_normal': normal,
                'observed_normal': normal, 'reasons': []}
            rows.append(row)
    return {"proposal": {"predicate": predicate},
            "evaluation": {"cases": rows, "quality": summarize_quality(row["report"] for row in rows)}}


@pytest.mark.parametrize('ending', ['resource_limit', 'cancelled', 'abstained'])
def test_best_host_checkpoint_survives_before_first_final_proposal(tmp_path, monkeypatch, ending):
    context = prepare_context(make_dataset(tmp_path / 'dataset'), run_dir=tmp_path / 'run')
    provider = ProviderConfig(api_key='offline-only', base_url='https://example.invalid/v1', model='offline')
    monkeypatch.setattr(synthesis, 'adapter_command', lambda _: ['not-executed'])
    path = context.run_dir / 'checkpoint.json'
    best = quality_round(repaired=('t1',), misses=('t2',), normals=('n1',))['evaluation']
    best.update(evaluation_mode='host', predicate='rax <= 0')

    async def model(current, *args):
        def retain(expression, mode='host', **facets):
            report = quality_round(**facets)['evaluation']
            report.update(evaluation_mode=mode, predicate=expression)
            return current._results.retain(current, report)

        retain('0', mode='offline', repaired=('t1', 't2'), normals=('n1',))
        retain('1', missing=('t1', 't2', 'n1'))
        retain('rax / rbx', repaired=('t1',), traps=('t2',), normals=('n1',))
        assert not path.exists()
        retain('rax < 0', misses=('t1', 't2'), normals=('n1',))
        handle = current._results.retain(current, best)
        saved = path.read_bytes()
        assert json.loads(saved)['result_id'] == current._results.checksum(handle)
        # Ties, evidence loss, a worse target count and known traps cannot replace it.
        retain('rax < 1', repaired=('t1',), misses=('t2',), normals=('n1',))
        retain('rax < 2', repaired=('t1',), missing=('t2', 'n1'))
        retain('rax < 3', misses=('t1', 't2'), normals=('n1',))
        retain('rax / rcx', repaired=('t1', 't2'), traps=('n1',))
        assert path.read_bytes() == saved
        if ending == 'resource_limit':
            raise RuntimeError('Pi operation failed: resource_limit')
        if ending == 'cancelled':
            raise asyncio.CancelledError()
        return terminal(current, proposal(current, decision='abstain', predicate=None), [])

    monkeypatch.setattr(synthesis, '_model_round', model)
    if ending == 'abstained':
        result = asyncio.run(synthesis.synthesize_context(context, provider))
        assert result['status'] == 'abstained'
    else:
        error = RuntimeError if ending == 'resource_limit' else asyncio.CancelledError
        with pytest.raises(error):
            asyncio.run(synthesis.synthesize_context(context, provider))
    saved = json.loads(path.read_bytes())
    run = json.loads((context.run_dir / 'run.json').read_bytes())
    assert saved['predicate'] == 'rax <= 0' and saved['evaluation'] == best
    assert saved['objective']['candidate_target_crashes'] == 1
    assert saved['admission']['status'] == 'eligible'
    assert saved['verified'] is False and saved['binradar_verification'] == 'not_run'
    assert saved['publication_status'] == 'not_published'
    assert run['checkpoint']['result_id'] == saved['result_id']
    assert run['checkpoint']['path'] == 'checkpoint.json'
    assert 'candidate' not in run and 'selected_round' not in run
    assert not (context.run_dir / 'candidate.json').exists()
    assert run['status'] == {'resource_limit': 'infrastructure_error',
                             'cancelled': 'cancelled', 'abstained': 'abstained'}[ending]


def test_checkpoint_storage_failure_keeps_previous_best_and_aborts(tmp_path, monkeypatch):
    context = prepare_context(make_dataset(tmp_path / 'dataset'), run_dir=tmp_path / 'run')
    provider = ProviderConfig(api_key='offline-only', base_url='https://example.invalid/v1', model='offline')
    monkeypatch.setattr(synthesis, 'adapter_command', lambda _: ['not-executed'])
    write = synthesis._write_private
    fail_checkpoint = False

    def write_private(path, *parts):
        if fail_checkpoint and path.name == 'checkpoint.json':
            raise OSError('fixture storage full')
        return write(path, *parts)

    async def model(current, *args):
        nonlocal fail_checkpoint
        previous = quality_round(misses=('target',), normals=('normal',))['evaluation']
        previous.update(evaluation_mode='host', predicate='rax < 0')
        current._results.retain(current, previous)
        fail_checkpoint = True
        improved = quality_round(repaired=('target',), normals=('normal',))['evaluation']
        improved.update(evaluation_mode='host', predicate='rax <= 0')
        current._results.retain(current, improved)
        pytest.fail('checkpoint persistence failure must abort the synthesis attempt')

    monkeypatch.setattr(synthesis, '_write_private', write_private)
    monkeypatch.setattr(synthesis, '_model_round', model)
    with pytest.raises(RuntimeError, match='persist evaluated candidate checkpoint'):
        asyncio.run(synthesis.synthesize_context(context, provider))
    saved = json.loads((context.run_dir / 'checkpoint.json').read_bytes())
    run = json.loads((context.run_dir / 'run.json').read_bytes())
    assert saved['predicate'] == run['checkpoint']['predicate'] == 'rax < 0'
    assert run['status'] == 'infrastructure_error' and run['error_type'] == 'RuntimeError'
    assert 'candidate' not in run


def compare_rounds(previous, candidate):
    return synthesis.compare_selection(synthesis.selection_case_sets(previous['evaluation']),
                                       synthesis.selection_case_sets(candidate['evaluation']))


@pytest.mark.parametrize('change,accepted,reason', [
    ({'repaired': ('target',), 'normals': ('n1',), 'branches': ('n2',)}, True,
     'branch-regressions-reduced'),
    ({'repaired': ('target',), 'normals': ('n1',), 'missing': ('n2',)}, True,
     'branch-regressions-reduced'),
    ({'repaired': ('target',), 'normals': ('n1',), 'misses': ('n2',)}, False,
     'target-crashes-increased'),
    ({'repaired': ('target',), 'branches': ('n1', 'n2')}, False,
     'no-objective-improvement'),
])
def test_selection_compares_target_then_shared_branch_outcomes(change, accepted, reason):
    previous = quality_round(repaired=('target',), branches=('n1', 'n2'))
    selected, comparison = compare_rounds(previous, quality_round(**change))
    assert selected is accepted and comparison['reason'] == reason


def test_ming_branch_regression_increase_cannot_win_by_losing_other_observations():
    previous = quality_round(repaired=('target',), normals=('n1', 'n2'), others=('f1', 'f2'))
    candidate = quality_round(repaired=('target',), branches=('n1', 'n2'), missing=('f1', 'f2'))
    selected, comparison = compare_rounds(previous, candidate)
    assert selected is False and comparison['reason'] == 'branch-regressions-increased'
    assert comparison['comparison'] == {
        'shared_known': 3, 'shared_branch_comparable': 2,
        'previous_target_crashes': 0, 'candidate_target_crashes': 0,
        'previous_branch_regressions': 0, 'candidate_branch_regressions': 2}


def test_true_target_repair_outranks_extra_branch_differences_and_other_crashes():
    previous = quality_round(misses=('target',), normals=('n1', 'n2'), repaired=('other',))
    candidate = quality_round(others=('target', 'other'), branches=('n1', 'n2'))
    selected, comparison = compare_rounds(previous, candidate)
    assert selected is True and comparison['reason'] == 'target-crashes-reduced'
    objective = synthesis.selection_objective(candidate['evaluation'])
    assert synthesis._objective_outcome(objective) == 'not_rejected'
    assert objective['candidate_target_crashes'] == 0 and objective['branch_regressions'] == 2


@pytest.mark.parametrize('remaining', ['missing', 'others', 'repaired'])
def test_gap_or_other_only_changes_do_not_win(remaining):
    previous = quality_round(branches=('n1',), others=('other',))
    candidate = quality_round(**{remaining: ('n1', 'other')})
    selected, comparison = compare_rounds(previous, candidate)
    assert selected is False and comparison['reason'] == 'no-objective-improvement'


def test_real_branch_improvement_with_unrelated_gaps_and_other_crash_is_not_vetoed():
    previous = quality_round(branches=('n1',), normals=('n2',), repaired=('target',))
    candidate = quality_round(normals=('n1',), missing=('n2',), others=('target',))
    selected, comparison = compare_rounds(previous, candidate)
    assert selected is True and comparison['reason'] == 'branch-regressions-reduced'
    assert comparison['comparison']['shared_branch_comparable'] == 1


def test_shared_target_repair_is_not_vetoed_by_an_unrelated_observation_gap():
    previous = quality_round(misses=('target',), normals=('unrelated',))
    candidate = quality_round(others=('target',), missing=('unrelated',))
    selected, comparison = compare_rounds(previous, candidate)
    assert selected is True and comparison['reason'] == 'target-crashes-reduced'
    assert comparison['comparison']['shared_known'] == 1
    assert comparison['comparison']['candidate_target_crashes'] == 0


def test_target_crash_can_move_between_cases_when_shared_target_count_improves():
    previous = quality_round(misses=('t1', 't2'), repaired=('t3',))
    candidate = quality_round(repaired=('t1', 't2'), misses=('t3',))
    selected, comparison = compare_rounds(previous, candidate)
    assert selected is True and comparison['reason'] == 'target-crashes-reduced'


@pytest.mark.parametrize(('before_diff', 'after_diff', 'accepted', 'reason'), [
    (False, True, False, 'branch-regressions-increased'),
    (True, False, True, 'branch-regressions-reduced'),
    (False, False, False, 'no-objective-improvement'),
])
def test_provider_selects_other_crashes_by_normal_control_branch_evidence(before_diff, after_diff, accepted, reason):
    previous = quality_round(**{'branches' if before_diff else 'normals': ('n1',)})
    candidate = quality_round(**{'branches' if after_diff else 'normals': ('n1',)})
    candidate['evaluation']['cases'][0]['report']['candidate']['outcome'] = 'other_crash'
    selected, comparison = compare_rounds(previous, candidate)
    assert selected is accepted and comparison['reason'] == reason
    assert comparison['comparison']['shared_branch_comparable'] == 1


def test_target_count_drop_from_observation_loss_is_not_improvement():
    previous = quality_round(misses=('target',), branches=('n1',))
    candidate = quality_round(missing=('target', 'n1'))
    selected, comparison = compare_rounds(previous, candidate)
    assert selected is False and comparison['reason'] == 'no-objective-improvement'


@pytest.mark.parametrize("checked", [False, True])
def test_duplicate_requires_fresh_exact_check_and_does_not_replay_unknowns(tmp_path, monkeypatch, checked):
    from taosc_llm import evaluation

    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "runs")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    evaluate = evaluation.evaluate_dataset
    calls = []
    reviews = []

    def observed(dataset, predicate, **kwargs):
        calls.append((predicate, kwargs["execute"]))
        return evaluate(dataset, predicate, **kwargs)

    async def model(current, provider, command, run_id, journal, *, on_complete):
        predicate = "rax  < 0" if reviews else "rax < 0"
        if reviews:
            previous = json.loads(current._feedback)[-1]
            assert "context_id" not in previous["proposal"]
            assert previous["incumbent"]["result_id"] in current._results
        response = terminal(current, proposal(current, predicate=predicate),
                            ["rax < 0"] if checked or not reviews else ["rax <= 0"])
        review = await on_complete(response)
        reviews.append(None if review is None else json.loads(review.prompt[review.prompt.index('{'):]))
        return response

    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    monkeypatch.setattr(synthesis, "run_adapter", model)
    monkeypatch.setattr(evaluation, "evaluate_dataset", observed)
    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2, session_feedback=True))
    assert calls == [("rax < 0", True)]
    assert result["status"] == "unavailable" and result["objective"]["candidate_unknown"] == 2
    assert result['selected_round'] == 1
    assert result['evaluation'] == json.loads((context.run_dir / 'candidates/1/evaluation.json').read_bytes())
    assert result["termination"] == ("repeated_proposal" if checked else "round_limit")
    final = result["rounds"][-1]
    assert final["status"] == ("repeated_proposal" if checked else "parse_rejected")
    assert not {"result_id", "evaluation", "selection", "objective", "admission"}.intersection(final)
    assert not (context.run_dir / "candidates" / "2").exists()
    assert reviews[0] is None and reviews[1]["selected_round"] == 1
    if checked:
        assert final["repeated_proposal_of"] == reviews[1]["repeated_proposal_of"] == 1
        assert reviews[1]["post_proposal_evaluation"] == "skipped_duplicate"
    else:
        assert "exact predicate" in final["reason"]


@pytest.mark.parametrize("ending,termination,round_count", [
    ("abstain", "abstained", 4),
    ("malformed", "round_limit", 4),
    ("worse", "round_limit", 4),
    ("repeat", "repeated_proposal", 3),
    ("oscillate", "repeated_proposal", 3),
])
def test_provider_retains_crash_repair_before_minimizing_residual_branches(
        tmp_path, monkeypatch, ending, termination, round_count):
    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "runs")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    # Classifier boundary values exercise orchestration, not invented captures.
    initial = quality_round(repaired=("target",), misses=("other",), normals=("n1", "n2"))
    repaired = quality_round(repaired=("target", "other"), branches=("n1", "n2"), predicate="rax <= 0")
    worse = quality_round(repaired=("target",), misses=("other",), normals=("n1", "n2"),
                          predicate="rax < 1")
    third = {"repeat": "rax <= 0", "oscillate": "rax  < 0"}.get(ending, "rax < 1")
    predicates = ["rax < 0", "rax <= 0", third, "rax < 2"]
    evaluated = [initial["evaluation"], repaired["evaluation"]]
    if termination != "repeated_proposal":
        evaluated.append(worse["evaluation"])
        if ending == "worse":
            evaluated.append(worse["evaluation"])
    model_calls = []
    build_calls = []

    async def model(current, *args):
        index = len(model_calls)
        model_calls.append(current)
        if index:
            update = json.loads(current._feedback)[-1]
            assert update['objective'] == update['feedback']['objective']
            expected = repaired if index >= 2 else initial
            assert update['incumbent']['objective'] == synthesis.selection_objective(expected['evaluation'])
        if index == 3 and ending == "abstain":
            return terminal(current, proposal(current, decision="abstain", predicate=None), [])
        predicate = "rax &&" if index == 3 and ending == "malformed" else predicates[index]
        return terminal(current, proposal(current, predicate=predicate), [predicate])

    def build(dataset, predicate, *, evaluation):
        assert len(model_calls) == round_count
        assert evaluation == repaired["evaluation"]
        assert not (context.run_dir / "candidate.json").exists()
        build_calls.append(predicate)
        return {"status": "published", "verified": False, "predicate": predicate}

    from taosc_llm import evaluation
    monkeypatch.setattr(synthesis, "_model_round", model)
    monkeypatch.setattr(synthesis, "publish_candidate", build)
    monkeypatch.setattr(evaluation, "evaluate_dataset", lambda *args, **kwargs: evaluated.pop(0))
    monkeypatch.setattr(synthesis, "predicate_feedback", lambda dataset, value: {
        "objective": synthesis.selection_objective(value)})
    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=4))
    assert result["status"] == "not_rejected" and result["termination"] == termination
    assert result["selected_round"] == 2 and result["proposal"]["predicate"] == "rax <= 0"
    assert result["quality"] == repaired["evaluation"]["quality"]
    assert result['objective'] == result['rounds'][1]['objective'] == synthesis.selection_objective(
        repaired['evaluation'])
    assert result['objective']['candidate_target_crashes'] == 0
    assert result['objective']['branch_regressions'] == 2
    assert result["quality"]["status"] == "improved_with_regressions"
    assert result["quality"]["counts"]["improved"] == 2
    assert result["quality"]["counts"]["branch_regressions"] == 2
    assert len(model_calls) == round_count and len(result["rounds"]) == round_count
    assert build_calls == ["rax <= 0"]
    assert all("candidate" not in row for row in result["rounds"])
    assert not list((context.run_dir / "candidates").rglob("candidate.json"))
    assert json.loads((context.run_dir / "candidate.json").read_text()) == result["candidate"]
    assert result["rounds"][1]["selection"]["accepted"] is True
    assert json.loads((context.run_dir / "candidates" / "2" / "evaluation.json").read_text()) == result["evaluation"]
    assert not evaluated
    if termination == "repeated_proposal":
        assert result["rounds"][2]["repeated_proposal_of"] == (2 if ending == "repeat" else 1)
        assert "evaluation" not in result["rounds"][2]
        assert not (context.run_dir / "candidates" / "3").exists()
    else:
        assert result["rounds"][2]["selection"]["reason"] == "target-crashes-increased"
    assert result["candidate"]["predicate"] == "rax <= 0"
    assert result["verified"] is False and result["binradar_verification"] == "not_run"
    assert json.loads((context.run_dir / "run.json").read_text()) == result


@pytest.mark.parametrize("cases,status,quality", [
    ({"repaired": ("target",), "normals": ("normal",)}, "not_rejected", "improved"),
    ({"repaired": ("target",), "branches": ("normal",)}, "not_rejected", "improved_with_regressions"),
    ({"misses": ("target",)}, "reject_same_crash", "rejected"),
    ({"others": ("other",)}, "not_rejected", "unproven"),
    ({"missing": ("target",)}, "unavailable", "incomplete"),
    ({"normals": ("normal",)}, "not_rejected", "unproven"),
    ({}, "unavailable", "incomplete"),
])
def test_manual_completed_quality_is_reported_without_runtime_error(tmp_path, monkeypatch, cases, status, quality):
    dataset = make_dataset(tmp_path / "dataset")
    evaluated = quality_round(**cases)["evaluation"]

    def build(*args, **kwargs):
        return {"status": "published", "verified": False}

    from taosc_llm import evaluation
    monkeypatch.setattr(synthesis, "publish_candidate", build)
    monkeypatch.setattr(evaluation, "evaluate_dataset", lambda *args, **kwargs: evaluated)
    result = synthesis.generate_manual(dataset, "0", output=tmp_path / "runs")
    assert result["status"] == status and result["quality"]["status"] == quality
    assert result["evaluation"] == evaluated and "error_type" not in result
    assert result["verified"] is False and result["binradar_verification"] == "not_run"
    assert json.loads((tmp_path / "runs" / "run.json").read_text()) == result


@pytest.mark.parametrize("error", [ValueError("integrity failure"), RuntimeError("publication failed"),
                                    OSError("storage failure")])
def test_provider_build_failure_cannot_become_abstention_or_exhaustion(tmp_path, monkeypatch, error):
    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "runs")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    calls = []

    async def model(current, *args):
        calls.append(current)
        return terminal(current, proposal(current), ["rax < 0"])

    def build(*args, **kwargs):
        raise error

    monkeypatch.setattr(synthesis, "_model_round", model)
    monkeypatch.setattr(synthesis, "publish_candidate", build)
    with pytest.raises(type(error), match=str(error)):
        asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=1))
    result = json.loads((context.run_dir / "run.json").read_text())
    assert len(calls) == 1 and result["status"] == "infrastructure_error"
    assert result["error_type"] == type(error).__name__
    assert result["rounds"][0]["status"] == "publication_failed"
    assert "evaluation" in result and result["selected_round"] == 1
    assert "candidate" not in result and "publication_status" not in result
    assert not (context.run_dir / "candidate.json").exists()
    assert result["verified"] is False and result["binradar_verification"] == "not_run"


@pytest.mark.parametrize("phase", ["provider", "build"])
def test_real_failure_after_repair_is_not_masked_by_retained_incumbent(tmp_path, monkeypatch, phase):
    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "runs")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    evaluated = quality_round(repaired=("target",), branches=("normal",))["evaluation"]
    calls = []

    async def model(current, *args):
        calls.append(current)
        if len(calls) == 2 and phase == "provider":
            raise RuntimeError("provider request failed")
        predicate = "rax < 0" if len(calls) == 1 else "rax <= 0"
        return terminal(current, proposal(current, predicate=predicate), [predicate])

    def build(dataset, predicate, *, evaluation):
        if len(calls) == 2:
            raise RuntimeError("publication failed")
        return {"status": "published", "verified": False, "predicate": predicate}

    from taosc_llm import evaluation
    monkeypatch.setattr(synthesis, "_model_round", model)
    monkeypatch.setattr(synthesis, "publish_candidate", build)
    monkeypatch.setattr(evaluation, "evaluate_dataset", lambda *args, **kwargs: evaluated)
    monkeypatch.setattr(synthesis, "predicate_feedback", lambda dataset, value: {
        "objective": synthesis.selection_objective(value)})
    with pytest.raises(RuntimeError, match="provider request failed" if phase == "provider" else "publication failed"):
        asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2))
    result = json.loads((context.run_dir / "run.json").read_text())
    assert result["status"] == "infrastructure_error" and result["error_type"] == "RuntimeError"
    assert len(calls) == 2 and result["selected_round"] == 1
    assert not calls[0]._results
    assert all('evaluation' not in row for row in result['rounds'])
    assert result["quality"]["status"] == "improved_with_regressions"
    assert result["evaluation"] == evaluated and result["proposal"]["predicate"] == "rax < 0"
    assert "candidate" not in result and "publication_status" not in result
    assert all("candidate" not in row for row in result["rounds"])
    assert not (context.run_dir / "candidate.json").exists()
    assert not list((context.run_dir / "candidates").rglob("candidate.json"))
    assert result["verified"] is False and result["binradar_verification"] == "not_run"


@pytest.mark.parametrize('cases,minimum,status', [
    ({}, False, 'unavailable'),
    ({'missing': ('target',)}, False, 'unavailable'),
    ({'others': ('target',)}, True, 'not_rejected'),
    ({'repaired': ('target',), 'missing': ('unrelated',)}, True, 'not_rejected'),
    ({'gaps': ('target',)}, True, 'not_rejected'),
    ({'repaired': ('target',), 'branches': ('normal',)}, False, 'not_rejected'),
    ({'misses': ('target',)}, False, 'reject_same_crash'),
])
def test_provider_stop_uses_known_observed_objective_not_strict_quality(
        tmp_path, monkeypatch, cases, minimum, status):
    context = prepare_context(make_dataset(tmp_path / 'dataset'), run_dir=tmp_path / 'runs')
    provider = ProviderConfig(api_key='offline-only', base_url='https://example.invalid/v1', model='offline')
    evaluated = quality_round(**cases)['evaluation']
    for index, row in enumerate(evaluated['cases']):
        row.update(case_id=f'function:{index}', domain='function')
        row['report'].update(case_id=row['case_id'], domain='function')
        row['report']['original_baseline']['applicable'] = False
    # Even a forged legacy success must not turn missing observations into repair.
    if not evaluated['cases'] or cases.get('missing') and not cases.get('repaired'):
        evaluated['quality']['status'] = 'improved'
    calls = []

    async def model(current, *args):
        calls.append(current)
        if len(calls) == 1:
            return terminal(current, proposal(current), ['rax < 0'])
        return terminal(current, proposal(current, decision='abstain', predicate=None), [])

    def build(*args, **kwargs):
        return {'status': 'published', 'verified': False}

    from taosc_llm import evaluation
    monkeypatch.setattr(synthesis, 'adapter_command', lambda _: ['not-executed'])
    monkeypatch.setattr(synthesis, '_model_round', model)
    monkeypatch.setattr(synthesis, 'publish_candidate', build)
    monkeypatch.setattr(evaluation, 'evaluate_dataset', lambda *args, **kwargs: evaluated)
    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2))
    assert result['status'] == status
    assert result['termination'] == ('observed_objective_minimum' if minimum else 'abstained')
    assert len(calls) == (1 if minimum else 2)
    assert result['selected_round'] == 1 and result['evaluation'] == evaluated
    assert result['objective'] == result['rounds'][0]['objective'] == synthesis.selection_objective(evaluated)
    assert result['verified'] is False and result['binradar_verification'] == 'not_run'


def test_round_limit_does_not_construct_next_round_feedback(tmp_path, monkeypatch):
    from taosc_llm import evaluation

    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "runs")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    evaluated = quality_round(misses=("target",))["evaluation"]
    written = []
    write_record = synthesis.write_record

    def record(path, value, **kwargs):
        if path.name == "run.json":
            written.append(value["status"])
        write_record(path, value, **kwargs)

    async def model(current, *args):
        return terminal(current, proposal(current), ["rax < 0"])

    def unused_feedback(*args):
        pytest.fail("no next round would consume this projection")

    monkeypatch.setattr(synthesis, "write_record", record)
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    monkeypatch.setattr(synthesis, "_model_round", model)
    monkeypatch.setattr(synthesis, "predicate_feedback", unused_feedback)
    monkeypatch.setattr(synthesis, "publish_candidate", lambda *args, **kwargs: {"status": "published"})
    monkeypatch.setattr(evaluation, "evaluate_dataset", lambda *args, **kwargs: evaluated)
    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=1))
    assert result["status"] == "reject_same_crash" and result["termination"] == "round_limit"
    assert result["selected_round"] == 1 and result["evaluation"] == evaluated
    assert written == ["prepared", "reject_same_crash"]


@pytest.mark.parametrize("invalid", [{"context_id": "ctx-previous"}, {"evidence_ids": ["r98765"]},
                                      {"evidence_ids": ["e98765"]}, {"extra": "field"}])
def test_retry_prompt_binds_current_identity_after_rejected_text(tmp_path, monkeypatch, invalid):
    from taosc_llm.bridge import _synthesis_prompt

    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "runs")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    rounds = []

    async def model(current, *args):
        rounds.append(current.context_id)
        if len(rounds) == 1:
            return terminal(current, proposal(current, **invalid), ["rax < 0"])
        prompt = _synthesis_prompt(current, provider, synthesis_remaining_ms=60000, session_feedback=False)
        assert json.loads(current._feedback)[0]["error"]["kind"] == "parse_rejected"
        # The last host instruction, not an old proposal or ID in the evidence,
        # supplies the copyable fields for the next independent response.
        contract = prompt.splitlines()[-1]
        identity, _ = json.JSONDecoder().raw_decode(contract[contract.index("{"):])
        assert identity == {"schema_version": 1, "context_id": current.context_id}
        assert current.context_id != rounds[0] and "evidence_ids=[]" in contract
        return terminal(current, proposal(current, **identity, evidence_ids=[]), ["rax < 0"])

    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    monkeypatch.setattr(synthesis, "_model_round", model)
    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2))
    assert result["selected_round"] == 2 and result["proposal"]["context_id"] == rounds[1]
    rejected = result["rounds"][0]
    assert rejected["status"] == "parse_rejected" and "evaluation" not in rejected
    original = json.loads(rejected["final_text"])
    assert all(original[key] == value for key, value in invalid.items())
    assert not (context.run_dir / "candidates" / "1").exists()


def test_replay_binding_fails_before_provider_or_original_execution(tmp_path, monkeypatch):
    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "result",
                              replay_socket=tmp_path / "unrelated.sock")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])

    def forbidden(*args, **kwargs):
        pytest.fail("invalid replay binding must fail before provider or target execution")

    monkeypatch.setattr(synthesis, "poc_observation", forbidden)
    monkeypatch.setattr(synthesis, "_model_round", forbidden)
    from taosc_llm.replay import ReplayError
    with pytest.raises(ReplayError):
        asyncio.run(synthesis.synthesize_context(context, provider))
    saved = json.loads((context.run_dir / "run.json").read_text())
    assert saved["status"] == "infrastructure_error" and saved["rounds"] == []


def test_provider_rejects_real_division_trap_then_publishes_guarded_complete_predicate(tmp_path, monkeypatch):
    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "result")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    unsafe = "rax / rbx != 0"
    guarded = "rbx != 0 && (rax / rbx != 0)"
    calls = []
    checked = []

    async def model(current, *args):
        assert not (context.run_dir / "candidate.json").exists()
        calls.append(current)
        if len(calls) == 1:
            checked.append(current.call_tool('evaluate_predicate', {
                'context_id': current.context_id, 'predicate': '0'}))
        else:
            earlier = current.call_tool('get_candidate_result', {
                'context_id': current.context_id, 'result_id': checked[0]['result_id']})
            assert earlier == {**checked[0], 'context_id': current.context_id}
            update = json.loads(current._feedback)[-1]
            assert update["admission"]["status"] == "rejected-predicate-trap"
            assert update["admission"]["predicate_traps"] == 2
            assert update["selection"]["accepted"] is False
            assert "incumbent" not in update
        predicate = unsafe if len(calls) == 1 else guarded
        return terminal(current, proposal(current, predicate=predicate), [predicate])

    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    monkeypatch.setattr(synthesis, "_model_round", model)
    # Real evaluator, prepared capture and publication; only the provider is substituted.
    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2))
    assert len(calls) == 2 and result["selected_round"] == 2
    assert result["rounds"][0]["status"] == "reject_predicate_trap"
    assert result["rounds"][0]["selection"]["accepted"] is False
    assert result["rounds"][1]["selection"]["accepted"] is True
    assert result["admission"]["status"] == "eligible"
    assert result["candidate"]["predicate"] == guarded
    assert result["publication_status"] == "published"
    assert all("candidate" not in row for row in result["rounds"])
    assert not list((context.run_dir / "candidates").rglob("candidate.json"))
    assert json.loads((context.run_dir / "candidate.json").read_text()) == result["candidate"]


@pytest.mark.parametrize("ending", ["round_limit", "repeat", "abstain", "malformed"])
def test_zero_objective_trap_never_becomes_final_candidate_or_early_success(tmp_path, monkeypatch, ending):
    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "result")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    evaluated = quality_round(repaired=("target",), traps=("normal",))["evaluation"]
    assert synthesis._observed_minimum(synthesis.selection_objective(evaluated))
    calls = []

    async def model(current, *args):
        calls.append(current)
        if len(calls) > 1:
            update = json.loads(current._feedback)[-1]
            assert update["admission"]["status"] == "rejected-predicate-trap"
            assert update["selection"]["accepted"] is False
            assert "incumbent" not in update
            if ending == "abstain":
                return terminal(current, proposal(current, decision="abstain", predicate=None), [])
            if ending == "malformed":
                return terminal(current, proposal(current, predicate="rax &&"), [])
        return terminal(current, proposal(current), ["rax < 0"])

    def forbidden(*args, **kwargs):
        pytest.fail("known-trapping proposals must never reach publication")

    from taosc_llm import evaluation
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    monkeypatch.setattr(synthesis, "_model_round", model)
    monkeypatch.setattr(synthesis, "publish_candidate", forbidden)
    monkeypatch.setattr(evaluation, "evaluate_dataset", lambda *args, **kwargs: evaluated)
    monkeypatch.setattr(synthesis, "predicate_feedback", lambda dataset, value: {
        "objective": synthesis.selection_objective(value)})
    result = asyncio.run(synthesis.synthesize_context(context, provider,
        max_rounds=1 if ending == "round_limit" else 3 if ending == "repeat" else 2))
    assert result["status"] == "no_candidate" and result["termination"] != "observed_objective_minimum"
    assert len(calls) == (1 if ending == "round_limit" else 2)
    if ending == "repeat":
        assert result["termination"] == "repeated_proposal"
        assert result["rounds"][1]["repeated_proposal_of"] == 1
        assert "evaluation" not in result["rounds"][1]
    assert result["admission"]["status"] == "rejected-predicate-trap"
    assert result["evaluation"] == evaluated
    assert "selected_round" not in result and "candidate" not in result
    assert "publication_status" not in result and "error_type" not in result
    assert not (context.run_dir / "candidate.json").exists()
    assert not list((context.run_dir / "candidates").rglob("candidate.json"))


@pytest.mark.parametrize("ending", ["round_limit", "abstain"])
def test_unsafe_better_objective_cannot_replace_eligible_provider_incumbent(tmp_path, monkeypatch, ending):
    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "result")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    incumbent = quality_round(misses=("target",), normals=("normal",))["evaluation"]
    unsafe = quality_round(repaired=("target",), traps=("normal",))["evaluation"]
    evaluations = iter((incumbent, unsafe))
    calls, publications = [], []

    async def model(current, *args):
        assert not (context.run_dir / "candidate.json").exists()
        calls.append(current)
        if len(calls) == 3:
            update = json.loads(current._feedback)[-1]
            assert update["selection"]["accepted"] is False
            assert update["incumbent"]["predicate"] == "rax < 0"
            return terminal(current, proposal(current, decision="abstain", predicate=None), [])
        predicate = "rax < 0" if len(calls) == 1 else "rax <= 0"
        return terminal(current, proposal(current, predicate=predicate), [predicate])

    def publish(dataset, predicate, *, evaluation):
        assert evaluation == incumbent and predicate == "rax < 0"
        publications.append(predicate)
        return {"status": "published", "predicate": predicate, "verified": False}

    from taosc_llm import evaluation
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    monkeypatch.setattr(synthesis, "_model_round", model)
    monkeypatch.setattr(synthesis, "publish_candidate", publish)
    monkeypatch.setattr(evaluation, "evaluate_dataset", lambda *args, **kwargs: next(evaluations))
    monkeypatch.setattr(synthesis, "predicate_feedback", lambda dataset, value: {
        "objective": synthesis.selection_objective(value)})
    result = asyncio.run(synthesis.synthesize_context(context, provider,
        max_rounds=3 if ending == "abstain" else 2))
    assert result["status"] == "reject_same_crash"
    assert result["selected_round"] == 1 and result["evaluation"] == incumbent
    assert result["admission"]["status"] == "eligible"
    assert result["rounds"][1]["status"] == "reject_predicate_trap"
    assert result["rounds"][1]["selection"]["accepted"] is False
    assert result["candidate"]["predicate"] == "rax < 0" and publications == ["rax < 0"]


def test_manual_real_division_trap_retains_diagnostics_without_publication(tmp_path, monkeypatch):
    dataset = make_dataset(tmp_path / "dataset")
    def forbidden(*args, **kwargs):
        pytest.fail("manual trap must be rejected before publication")
    monkeypatch.setattr(synthesis, "publish_candidate", forbidden)
    result = synthesis.generate_manual(dataset, "rax / rbx != 0", output=tmp_path / "result")
    assert result["status"] == "reject_predicate_trap"
    assert result["predicate"] == "rax / rbx != 0"
    assert result["evaluation"]["status"] == "reject_predicate_trap"
    assert result["admission"]["status"] == "rejected-predicate-trap"
    assert result["admission"]["predicate_traps"] == 2
    assert "candidate" not in result and "publication_status" not in result
    assert "error_type" not in result and result["verified"] is False
    assert not (tmp_path / "result" / "candidate.json").exists()
    assert json.loads((tmp_path / "result" / "run.json").read_text()) == result


def test_manual_trap_cli_is_normal_quality_rejection(tmp_path, capfd):
    from taosc_llm.cli import main
    dataset = make_dataset(tmp_path / "dataset")
    assert main(["--dataset", str(dataset.root), "--predicate", "rax / rbx != 0",
                 "--output", str(tmp_path / "result")]) == 0
    result = json.loads(capfd.readouterr().out)
    assert result["status"] == "reject_predicate_trap"
    assert result["admission"]["predicate_traps"] == 2
    assert "candidate" not in result and "publication_status" not in result


@pytest.mark.parametrize("mode", ["manual", "llm"])
def test_failed_full_evaluation_never_publishes_even_first_proposal(tmp_path, monkeypatch, mode):
    dataset = make_dataset(tmp_path / "dataset")
    def forbidden(*args, **kwargs):
        pytest.fail("publication must happen only after complete evaluation")
    def fail(*args, **kwargs):
        raise OSError("evaluation storage failed")
    from taosc_llm import evaluation
    monkeypatch.setattr(synthesis, "publish_candidate", forbidden)
    monkeypatch.setattr(evaluation, "evaluate_dataset", fail)
    if mode == "llm":
        context = prepare_context(dataset, run_dir=tmp_path / "result")
        provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
        async def model(current, *args):
            return terminal(current, proposal(current), ["rax < 0"])
        monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
        monkeypatch.setattr(synthesis, "_model_round", model)
    with pytest.raises(OSError, match="evaluation storage failed"):
        if mode == "manual":
            synthesis.generate_manual(dataset, "rax < 0", output=tmp_path / "result")
        else:
            asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=1))
    saved = json.loads((tmp_path / "result" / "run.json").read_text())
    assert saved["status"] == "infrastructure_error" and saved["error_type"] == "OSError"
    assert "candidate" not in saved and "publication_status" not in saved
    assert not (tmp_path / "result" / "candidate.json").exists()


def test_overall_synthesis_timeout_shares_budget_across_rounds_and_publishes_incumbent(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from taosc_llm import evaluation

    now = 0.0
    monkeypatch.setattr(synthesis, "time", SimpleNamespace(monotonic=lambda: now))
    dataset = make_dataset(tmp_path / "dataset")
    context = prepare_context(dataset, run_dir=tmp_path / "result")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1",
                              model="offline", timeout_seconds=3600)
    seen_providers = []
    published = []

    def fake_eval(ds, predicate, **kwargs):
        return quality_round(repaired=("t1",), misses=("t2",), normals=("n1",))["evaluation"] | {
            "predicate": predicate, "evaluation_mode": "host",
        }

    def fake_publish(ds, predicate, *, evaluation):
        published.append(predicate)
        return {"status": "published", "predicate": predicate}

    async def fake_run_adapter(current, round_provider, command, run_id, journal, *, on_complete=None):
        nonlocal now
        seen_providers.append(round_provider.timeout_seconds)
        if len(seen_providers) == 1:
            now += 60.0
            return terminal(current, proposal(current, predicate="rax < 0"), ["rax < 0"])
        now += 45.0
        return {"type": "turn_failed", "remote_settled": True, "http_status": 200,
                "retry_after_seconds": None, "error_code": "host_evaluation_timeout",
                "request_count": 2}

    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    monkeypatch.setattr(synthesis, "run_adapter", fake_run_adapter)
    monkeypatch.setattr(synthesis, "publish_candidate", fake_publish)
    monkeypatch.setattr(synthesis, "predicate_feedback", lambda ds, ev: {"summary": "feedback"})
    monkeypatch.setattr(evaluation, "evaluate_dataset", fake_eval)

    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=4, timeout=100.0))
    assert seen_providers == [100, 40]
    assert result["termination"] == "wall-time-reached"
    assert result["status"] == "reject_same_crash"
    assert result["publication_status"] == "published"
    assert result["selected_round"] == 1
    assert published == ["rax < 0"]
    assert result["budgets"] == {"timeout_seconds": 100.0, "elapsed": 105.0}
    assert (tmp_path / "result" / "candidate.json").exists()


def test_overall_synthesis_timeout_in_round_one_exits_cleanly_without_promoting_checkpoint(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from taosc_llm.cli import COMPLETED_SYNTHESIS_STATUSES

    now = 0.0
    monkeypatch.setattr(synthesis, "time", SimpleNamespace(monotonic=lambda: now))
    dataset = make_dataset(tmp_path / "dataset")
    context = prepare_context(dataset, run_dir=tmp_path / "result")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])

    async def fake_run_adapter(current, round_provider, command, run_id, journal, *, on_complete=None):
        nonlocal now
        best = quality_round(repaired=("t1",), misses=("t2",), normals=("n1",))["evaluation"]
        best.update(evaluation_mode="host", predicate="rax <= 0")
        current._results.retain(current, best)
        now += 101.0
        return {"type": "turn_failed", "remote_settled": True, "http_status": 200,
                "retry_after_seconds": None, "error_code": "host_evaluation_timeout",
                "request_count": 2}

    monkeypatch.setattr(synthesis, "run_adapter", fake_run_adapter)
    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2, timeout=100.0))
    assert result["status"] == "no_candidate"
    assert result["status"] in COMPLETED_SYNTHESIS_STATUSES
    assert result["termination"] == "wall-time-reached"
    assert result["checkpoint"]["predicate"] == "rax <= 0"
    assert result["checkpoint"]["publication_status"] == "not_published"
    assert "candidate" not in result and "publication_status" not in result
    assert not (tmp_path / "result" / "candidate.json").exists()
    assert result["budgets"] == {"timeout_seconds": 100.0, "elapsed": 101.0}


def test_overall_synthesis_timeout_interrupts_post_proposal_evaluation_and_retains_incumbent(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from taosc_llm import evaluation

    now = 0.0
    monkeypatch.setattr(synthesis, "time", SimpleNamespace(monotonic=lambda: now))
    dataset = make_dataset(tmp_path / "dataset")
    context = prepare_context(dataset, run_dir=tmp_path / "result")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    eval_calls = 0

    def fake_eval(ds, predicate, *, operation_check=None, **kwargs):
        nonlocal now, eval_calls
        eval_calls += 1
        if eval_calls == 2:
            now = 105.0
            assert operation_check is not None
            operation_check()
        return quality_round(repaired=("t1",), misses=("t2",), normals=("n1",))["evaluation"] | {
            "predicate": predicate, "evaluation_mode": "host",
        }

    async def fake_run_adapter(current, round_provider, command, run_id, journal, *, on_complete=None):
        nonlocal now
        now += 10.0
        pred = "rax < 0" if eval_calls == 0 else "rax <= 0"
        return terminal(current, proposal(current, predicate=pred), [pred])

    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    monkeypatch.setattr(synthesis, "run_adapter", fake_run_adapter)
    monkeypatch.setattr(synthesis, "publish_candidate", lambda ds, p, *, evaluation: {"status": "published", "predicate": p})
    monkeypatch.setattr(synthesis, "predicate_feedback", lambda ds, ev: {"summary": "feedback"})
    monkeypatch.setattr(evaluation, "evaluate_dataset", fake_eval)

    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=3, timeout=100.0))
    assert result["termination"] == "wall-time-reached"
    assert result["status"] == "reject_same_crash"
    assert result["publication_status"] == "published"
    assert result["selected_round"] == 1
    assert result["rounds"][1]["status"] == "wall_time_reached"
    assert (tmp_path / "result" / "candidate.json").exists()


def test_post_proposal_reuses_completed_host_test_without_re_evaluating(tmp_path, monkeypatch):
    from taosc_llm import evaluation
    from taosc_llm.family import parse_candidate

    dataset = make_dataset(tmp_path / "dataset")
    context = prepare_context(dataset, run_dir=tmp_path / "result")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    eval_calls = []

    def fail_eval(*args, **kwargs):
        eval_calls.append((args, kwargs))
        raise AssertionError("post-proposal must reuse completed host test for same descriptor")

    async def fake_run_adapter(current, round_provider, command, run_id, journal, *, on_complete=None):
        pred = "rax < 0"
        desc = parse_candidate(current.dataset.patch_format, pred).descriptor
        # Retain an offline result first, then a completed host result for the same descriptor.
        offline = quality_round(repaired=("t1",), misses=("t2",), normals=("n1",))["evaluation"] | {
            "dataset_id": current.dataset.dataset_id, "predicate": pred, "descriptor": desc,
            "evaluation_mode": "offline",
        }
        current._results.retain(current, offline)
        host = quality_round(repaired=("t1", "t2"), misses=(), normals=("n1",))["evaluation"] | {
            "dataset_id": current.dataset.dataset_id, "predicate": pred, "descriptor": desc,
            "evaluation_mode": "host",
        }
        current._results.retain(current, host)
        return terminal(current, proposal(current, predicate="rax  <  0"), [pred])

    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    monkeypatch.setattr(synthesis, "run_adapter", fake_run_adapter)
    monkeypatch.setattr(synthesis, "publish_candidate", lambda ds, p, *, evaluation: {"status": "published", "predicate": p})
    monkeypatch.setattr(evaluation, "evaluate_dataset", fail_eval)

    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2, timeout=100.0))
    assert eval_calls == []
    assert result["status"] == "not_rejected"
    assert result["termination"] == "observed_objective_minimum"
    assert result["publication_status"] == "published"
    assert result["selected_round"] == 1
    assert (tmp_path / "result" / "candidates" / "1" / "evaluation.json").exists()
    assert (tmp_path / "result" / "candidate.json").exists()


def retained_report(current, predicate, mode="host", **facets):
    report = quality_round(**facets)["evaluation"]
    report.update(dataset_id=current.dataset.dataset_id, predicate=predicate,
                  descriptor=synthesis.parse_candidate(current.dataset.patch_format, predicate).descriptor,
                  evaluation_mode=mode)
    current._results.retain(current, report)
    return report


@pytest.mark.parametrize("later_mode", [None, "offline", "host"])
def test_later_confirmed_trap_vetoes_reused_host_report(tmp_path, monkeypatch, later_mode):
    from taosc_llm import evaluation
    from taosc_llm.context import digest

    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "result")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    rejected = []

    async def model(current, *args):
        # The first host pass has an unavailable case; a later offline pass
        # authenticates a trap on a newly available representative's prefix.
        retained_report(current, "rax / rbx != 0", repaired=("target",), missing=("timeout",))
        report = retained_report(current, "(rax / rbx != 0)", "offline",
                                 repaired=("target",), traps=("timeout",))
        rejected.append(synthesis.EncodedReport.encode(report).data)
        if later_mode is not None:
            retained_report(current, "rax/rbx!=0", later_mode,
                            repaired=("target",), missing=("timeout",))
        return terminal(current, proposal(current, predicate="rax/rbx!=0"), ["(rax / rbx != 0)"])

    def forbidden(*args, **kwargs):
        pytest.fail("known trap must veto selection without fresh execution or publication")

    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    monkeypatch.setattr(synthesis, "_model_round", model)
    monkeypatch.setattr(synthesis, "publish_candidate", forbidden)
    monkeypatch.setattr(evaluation, "evaluate_dataset", forbidden)
    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=1))
    assert result["status"] == "no_candidate"
    assert result["admission"]["status"] == "rejected-predicate-trap"
    assert result["rounds"][0]["selection"]["reason"] == "predicate-trap"
    assert result["rounds"][0]["result_id"] == digest(rejected[0])
    assert result["evaluation"]["evaluation_mode"] == "offline"
    assert (context.run_dir / "candidates/1/evaluation.json").read_bytes() == rejected[0]
    assert not (context.run_dir / "candidate.json").exists()
    assert "selected_round" not in result and "publication_status" not in result


@pytest.mark.parametrize("ending", ["abstain", "repeat", "candidate", "malformed", "error"])
def test_later_trap_disqualifies_incumbent_without_rewriting_host_evidence(tmp_path, monkeypatch, ending):
    from taosc_llm import evaluation
    from taosc_llm.context import digest

    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "result")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    reports = []
    published = []
    rounds = 0

    async def model(current, *args):
        nonlocal rounds
        rounds += 1
        if rounds == 1:
            host = retained_report(current, "rax / rbx != 0", misses=("target",), missing=("timeout",))
            reports.append(synthesis.EncodedReport.encode(host).data)
            return terminal(current, proposal(current, predicate="rax / rbx != 0"), ["rax / rbx != 0"])
        trap = retained_report(current, "rax/rbx!=0", "offline", misses=("target",), traps=("timeout",))
        reports.append(synthesis.EncodedReport.encode(trap).data)
        if ending == "error":
            raise RuntimeError("provider unavailable after completed screening")
        if ending == "abstain":
            return terminal(current, proposal(current, decision="abstain", predicate=None), [])
        if ending == "malformed":
            return terminal(current, proposal(current, predicate="rax &&"), [])
        predicate = "rax / rbx != 0"
        if ending == "candidate":
            predicate = "rbx != 0 && rax / rbx != 0"
            retained_report(current, predicate, repaired=("target",), missing=("timeout",))
        return terminal(current, proposal(current, predicate=predicate), [predicate])

    def forbidden_evaluation(*args, **kwargs):
        pytest.fail("retained complete host reports or confirmed traps require no fresh execution")

    def publish(dataset, predicate, *, evaluation):
        assert predicate == "rbx != 0 && rax / rbx != 0"
        published.append(predicate)
        return {"status": "published", "predicate": predicate}

    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    monkeypatch.setattr(synthesis, "_model_round", model)
    monkeypatch.setattr(synthesis, "publish_candidate", publish)
    monkeypatch.setattr(synthesis, "predicate_feedback", lambda ds, report: {})
    monkeypatch.setattr(evaluation, "evaluate_dataset", forbidden_evaluation)
    if ending == "error":
        with pytest.raises(RuntimeError, match="provider unavailable"):
            asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2))
        result = json.loads((context.run_dir / "run.json").read_bytes())
    else:
        result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2))
    assert (context.run_dir / "candidates/1/evaluation.json").read_bytes() == reports[0]
    assert (context.run_dir / "candidates/1/rejection.json").read_bytes() == reports[1]
    rejected = result["rounds"][0]["disqualification"]
    assert rejected["result_id"] == digest(reports[1])
    assert rejected["admission"]["status"] == "rejected-predicate-trap"
    if ending == "candidate":
        assert result["selected_round"] == 2 and published == ["rbx != 0 && rax / rbx != 0"]
        assert result["admission"]["status"] == "eligible"
    else:
        assert result["status"] == ("infrastructure_error" if ending == "error" else "no_candidate")
        assert result["admission"]["status"] == "rejected-predicate-trap"
        assert synthesis.EncodedReport.encode(result["evaluation"]).data == reports[1]
        assert "selected_round" not in result and "publication_status" not in result
        assert not published and not (context.run_dir / "candidate.json").exists()


def test_losing_reused_report_is_released_before_incumbent_publication(tmp_path, monkeypatch):
    import weakref
    from taosc_llm import evaluation

    context = prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "result")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    losing_descriptor = synthesis.parse_candidate(context.dataset.patch_format, "rax <= 0").descriptor
    read_host = synthesis._ResultStore.read_host_encoded
    losing_bytes = []
    losing_graphs = []

    class Report(dict):
        pass

    class Encoded(synthesis.EncodedReport):
        def decode(self):
            report = Report(super().decode())
            losing_graphs.append(weakref.ref(report))
            return report

    def tracked_host(store, descriptor):
        encoded = read_host(store, descriptor)
        if descriptor == losing_descriptor and encoded is not None:
            encoded = Encoded(encoded.data, encoded.fast)
            losing_bytes.append(weakref.ref(encoded))
        return encoded

    rounds = 0
    async def model(current, *args):
        nonlocal rounds
        rounds += 1
        predicate = "rax < 0" if rounds == 1 else "rax <= 0"
        retained_report(current, predicate, misses=("target",), normals=("normal",))
        return terminal(current, proposal(current, predicate=predicate), [predicate])

    def publish(dataset, predicate, *, evaluation):
        assert predicate == "rax < 0" and evaluation["predicate"] == predicate
        assert losing_bytes and all(reference() is None for reference in losing_bytes)
        assert losing_graphs and all(reference() is None for reference in losing_graphs)
        return {"status": "published", "predicate": predicate}

    def forbidden(*args, **kwargs):
        pytest.fail("completed host evaluation must be reused")

    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    monkeypatch.setattr(synthesis, "_model_round", model)
    monkeypatch.setattr(synthesis._ResultStore, "read_host_encoded", tracked_host)
    decode_report = synthesis.EncodedReport.decode

    def decode_incumbent(encoded):
        if type(encoded) is synthesis.EncodedReport and losing_graphs:
            assert all(reference() is None for reference in losing_bytes)
            assert all(reference() is None for reference in losing_graphs)
        return decode_report(encoded)

    monkeypatch.setattr(synthesis.EncodedReport, "decode", decode_incumbent)
    monkeypatch.setattr(synthesis, "publish_candidate", publish)
    monkeypatch.setattr(synthesis, "predicate_feedback", lambda ds, report: {})
    monkeypatch.setattr(evaluation, "evaluate_dataset", forbidden)
    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2))
    assert result["selected_round"] == 1 and result["candidate"]["predicate"] == "rax < 0"


def test_post_proposal_never_reuses_offline_only_evaluation(tmp_path, monkeypatch):
    from taosc_llm import evaluation
    from taosc_llm.family import parse_candidate

    dataset = make_dataset(tmp_path / "dataset")
    context = prepare_context(dataset, run_dir=tmp_path / "result")
    provider = ProviderConfig(api_key="offline-only", base_url="https://example.invalid/v1", model="offline")
    eval_calls = []

    def fake_eval(ds, predicate, **kwargs):
        eval_calls.append((predicate, kwargs.get("execute")))
        desc = parse_candidate(ds.patch_format, predicate).descriptor
        return quality_round(repaired=("t1", "t2"), misses=(), normals=("n1",))["evaluation"] | {
            "dataset_id": ds.dataset_id, "predicate": predicate, "descriptor": desc,
            "evaluation_mode": "host",
        }

    async def fake_run_adapter(current, round_provider, command, run_id, journal, *, on_complete=None):
        pred = "rax < 0"
        desc = parse_candidate(current.dataset.patch_format, pred).descriptor
        offline = quality_round(repaired=("t1", "t2"), misses=(), normals=("n1",))["evaluation"] | {
            "dataset_id": current.dataset.dataset_id, "predicate": pred, "descriptor": desc,
            "evaluation_mode": "offline",
        }
        current._results.retain(current, offline)
        return terminal(current, proposal(current, predicate=pred), [pred])

    monkeypatch.setattr(synthesis, "adapter_command", lambda _: ["not-executed"])
    monkeypatch.setattr(synthesis, "run_adapter", fake_run_adapter)
    monkeypatch.setattr(synthesis, "publish_candidate", lambda ds, p, *, evaluation: {"status": "published", "predicate": p})
    monkeypatch.setattr(evaluation, "evaluate_dataset", fake_eval)

    result = asyncio.run(synthesis.synthesize_context(context, provider, max_rounds=2, timeout=100.0))
    assert eval_calls == [("rax < 0", True)]
    assert result["publication_status"] == "published"


@pytest.mark.parametrize("bad_timeout", ["0", "-1", "inf", "nan", "2147484"])
def test_cli_timeout_validation_and_manual_rejection(tmp_path, bad_timeout):
    from taosc_llm.cli import main

    dataset = make_dataset(tmp_path / "dataset")
    with pytest.raises(SystemExit) as exc:
        main(["--dataset", str(dataset.root), "--provider-env", str(tmp_path / "env"), "--timeout", bad_timeout])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as manual_exc:
        main(["--dataset", str(dataset.root), "--predicate", "rax < 0", "--timeout", "60"])
    assert manual_exc.value.code == 2




