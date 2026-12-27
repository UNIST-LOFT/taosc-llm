"""Authenticated execution adapter; no model, prompt, or provider state."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import hashlib
import time

from .. import evaluation
from .._report import encode_report
from ..dataset import PreparedDataset, _case_rows, canonical
from ..execution import _versioned_runtime, execution_identity
from ..family import parse_candidate
from ..poc import COLLECTOR_VERSION
from ..warm import scope_fields
from .model import ATOM_POLICY_VERSION, SearchLimits, SearchStopped


SESSION_VERSION = 1


def session_identity(dataset: PreparedDataset, limits: SearchLimits, *, workers: int,
                     replay_socket: Path | None) -> dict:
    dataset.verify_artifacts()
    return {"schema_version": 1, "engine": "taosc-llm-no-llm",
            "final_admission_policy": "reject-known-predicate-traps-v1",
            "capture_protocol": "BRCHv3-schema3-observation-strict-trap",
            **({"atom_policy_version": ATOM_POLICY_VERSION}
               if limits.search_policy == "stratified-v2" else {}),
            "dataset_id": dataset.dataset_id, "manifest": dataset.manifest, **scope_fields(dataset),
            "environment": dataset.execution_environment(), "runtime": execution_identity(),
            "session_version": SESSION_VERSION, "evaluator": evaluation.EVALUATOR_VERSION,
            "collector": COLLECTOR_VERSION,
            "limits": limits.to_dict(), "workers": workers,
            "replay_socket": str(Path(replay_socket).absolute()) if replay_socket is not None else None}


def _versioned_session(saved):
    """Map the source-bound v1 header without changing the on-disk chain."""
    sources = saved.get('implementation')
    if (saved.get('engine') != 'taosc-llm-no-llm' or not isinstance(sources, dict)
            or 'evaluation.py' not in sources or not all(key.endswith('.py') for key in sources)
            or not isinstance(saved.get('runtime'), dict)
            or any(key in saved for key in ('session_version', 'collector', 'evaluator'))):
        return saved
    current = saved.copy()
    del current['implementation']
    current.pop('atom_policy_implementation', None)
    current.update(session_version=1, evaluator=1, collector=1, runtime=_versioned_runtime(saved['runtime']))
    return current


class Backend:
    def __init__(self, dataset, journal, limits, *, workers=1, cache_dir=None, replay_socket=None, cancelled=None):
        if type(workers) is not int or not 1 <= workers <= 32:
            raise ValueError("execution workers must be in 1..32")
        self.dataset, self.journal, self.limits = dataset, journal, limits
        self.workers = workers
        self.cancelled = cancelled
        self.cache_dir = Path(cache_dir) if cache_dir is not None else journal.directory / "cache"
        self.socket = Path(replay_socket).absolute() if replay_socket is not None else None
        self.started = time.monotonic()
        self.spent = 0.0
        self.evaluations = 0
        self.result_refs = {}
        self.baseline_ref = None
        self.population = None
        self._restoring = False
        self._operation_dataset = None
        self._session = evaluation._EvaluationSession(journal.legacy_identity)
        self._operation_results = {}
        self._operation_loads = {}
        # This writer never replaces journal payloads. Retain paths, not bytes.
        self._stored_captures = {}
        # Negative observations belong to this host search invocation only.
        self._execution_failures = evaluation._ExecutionFailures()
        self._bound_socket = None
        unsettled_since = None
        for event in journal.events:
            data = event["data"]
            if event["kind"] == "budget":
                self.spent = max(self.spent, data["elapsed"])
                self.evaluations = max(self.evaluations, data["evaluations"])
                unsettled_since = data["wall_time"]
            elif event["kind"] == "session_closed":
                unsettled_since = None
            elif event["kind"] == "evaluation":
                self.result_refs[data["descriptor"]] = data["result"]
            elif event["kind"] == "baseline":
                self.baseline_ref = data["result"]
            elif event["kind"] == "replay_bound":
                self._bound_socket = data
        if unsettled_since is not None:
            # SIGKILL cannot report its exact stop time. Charge the unclosed
            # interval (including downtime) rather than replenish its budget.
            self.spent += max(0.0, time.time() - unsettled_since)
        self.checkpoint_budget()
        self._connect_policy()

    def _connect_policy(self):
        if self.socket is None:
            return
        from ..replay import dataset_socket
        expected = dataset_socket(self.dataset)
        if self.socket.resolve() != expected.resolve():
            raise ValueError("replay endpoint does not belong to this dataset")
        try:
            real = self.socket.resolve(strict=True)
            info = real.stat()
        except FileNotFoundError:
            self.socket = None
            self.journal.append("replay_unavailable", {"reason": "endpoint-missing"})
            return
        bound = {"path": str(real), "device": info.st_dev, "inode": info.st_ino}
        if self._bound_socket is not None and self._bound_socket != bound:
            raise ValueError("replay endpoint replaced; old mutation IDs cannot be rebound")
        if self._bound_socket is None:
            self.journal.append("replay_bound", bound)
            self._bound_socket = bound

    @property
    def elapsed(self):
        return self.spent + time.monotonic() - self.started

    def checkpoint_budget(self):
        self.journal.append("budget", {"elapsed": self.elapsed, "evaluations": self.evaluations,
                                       "wall_time": time.time()})

    def check_cancelled(self):
        if self.cancelled is not None and self.cancelled.is_set():
            raise SearchStopped("interrupted")

    @contextmanager
    def restoration(self):
        """Authenticate saved evidence even when finalization exhausted time.

        This permits no new evaluation admission and never replenishes a budget.
        No working draft is promoted. Cancellation and complete capture
        validation still apply.
        """
        previous = self._restoring
        self._restoring = self.baseline_ref is not None
        # Start a fresh, read-only inventory for this restoration only. Each
        # operation still authenticates its journal payloads and vectors.
        isolated = self._restoring and not previous and self._operation_dataset is None
        if isolated:
            self._session.close()
        try:
            yield
        finally:
            self._restoring = previous
            if isolated:
                self._session.close()

    def check_operation(self):
        """Bound admitted work without rejecting the final allowed evaluation."""
        self.check_cancelled()
        if not self._restoring and self.elapsed >= self.limits.timeout:
            raise SearchStopped("wall-time-reached")

    def check(self):
        self.check_cancelled()
        # Read-only restoration must never admit new work past the deadline.
        if self.elapsed >= self.limits.timeout:
            raise SearchStopped("wall-time-reached")
        if self.evaluations >= self.limits.max_evaluations:
            raise SearchStopped("evaluation-budget-reached")

    def admit_evaluation(self):
        self.check()
        self.evaluations += 1
        self.checkpoint_budget()

    def close(self):
        self._session.close()

    @contextmanager
    def operation(self):
        """Isolate mutable evidence and results by scheduling operation."""
        self.check_operation()
        if self._operation_dataset is not None:
            yield self._operation_dataset
            return
        with self._session.validation(self.dataset, check=self.check_operation,
                                      read_only=self._restoring) as dataset:
            self._operation_dataset = dataset
            try:
                yield dataset
            finally:
                self._operation_dataset = None
                self._operation_results.clear()
                self._operation_loads.clear()

    @staticmethod
    def _result_key(result):
        # Never use object identity as authority: callers receive mutable dicts.
        return hashlib.sha256(encode_report(result)).digest()

    def _remember_result(self, result, snapshots, reference=None):
        # Journal.load/store already authenticated this exact canonical JSON.
        key = bytes.fromhex(reference['sha256']) if reference is not None else self._result_key(result)
        self._operation_results[key] = snapshots
        if reference is not None:
            self._operation_loads[canonical(reference)] = (result, key)

    def _preserve(self, result, dataset, *, dependencies=None, snapshots=None):
        """Relocate the evaluator's capture fields, not the entire report graph."""
        objects = {}
        metadata = evaluation._capture_metadata(dataset)

        def preserve(capture):
            saved = objects.get(id(capture))
            if saved is not None:
                return saved
            states = evaluation._validated_snapshots(dataset, capture, metadata)
            digest = capture['sha256']
            stored = self._stored_captures.get(digest)
            if stored is None:
                raw = dataset._capture_payload(capture)
                self.check_operation()
                reference = self.journal.store_bytes(raw, suffix='.brch')
                path = self.journal.directory / reference['path']
                stored = self._stored_captures[digest] = (str(path), path.name)
            if dependencies is not None:
                dependencies.add(stored[1])
            owned = (evaluation._copy_capture(capture) if id(capture) in dataset._prepared_states
                     else capture.copy())
            owned['path'] = stored[0]
            objects[id(capture)] = owned, states
            return owned, states

        cases = []
        for item in result['cases']:
            self.check_operation()
            saved = item.copy()
            if 'neutral_baseline' in item:
                saved['neutral_baseline'] = item['neutral_baseline'].copy()
            selected = None
            for record in (item, item.get('neutral_baseline', {})):
                for key in ('capture', 'offline_reference'):
                    capture = record.get(key)
                    if not capture or capture.get('complete') is not True:
                        continue
                    owned, states = preserve(capture)
                    evaluation._detach_capture(saved, capture, owned)
                    if key == 'capture' and selected is None:
                        selected = states
            if selected and snapshots is not None:
                snapshots[item['case_id']] = selected
            cases.append(saved)
        self.check_operation()
        return {**result, 'cases': cases}

    def _store_evaluation(self, result, dataset):
        snapshots, dependencies = {}, set()
        preserved = self._preserve(result, dataset, dependencies=dependencies, snapshots=snapshots)
        reference = self.journal.store_evaluation(preserved, dependencies)
        self._remember_result(preserved, snapshots, reference)
        self.check_operation()
        return preserved, reference

    def _validate_result(self, dataset, result, *, snapshots=None):
        """Authenticate every report/vector, optionally collecting prediction states."""
        from ..evidence import _project_case
        from ..poc import poc_case
        descriptor = result["descriptor"]
        identity = {"base": evaluation._execution_context(dataset), "descriptor": descriptor}
        if "replay" in result:
            identity["replay"] = result["replay"]
        if result.get('candidate_id') != evaluation._digest(identity):
            legacy = evaluation._legacy_context(identity['base'], self.journal.legacy_identity)
            if legacy is None or result.get('candidate_id') != evaluation._digest({**identity, 'base': legacy}):
                raise ValueError('journal evaluation identity mismatch')
        if (result["dataset_id"] != dataset.dataset_id
                or result.get('synthesis_scope') != scope_fields(dataset).get('synthesis_scope')
                or result.get("observation") != dataset.observation_binding()
                or (descriptor == "p0" and result["predicate"] is not None)
                or (descriptor != "p0" and parse_candidate(dataset.patch_format, result["predicate"],
                    observation_count=dataset.observation_binding()["count"]).descriptor != descriptor)):
            raise ValueError("journal evaluation identity mismatch")
        metadata = evaluation._capture_metadata(dataset)
        poc = poc_case(dataset)
        seen = set()
        for item in result["cases"]:
            self.check_operation()
            identifier = item["case_id"]
            if identifier in seen or item["descriptor"] != descriptor:
                raise ValueError("journal case predicate identity mismatch")
            seen.add(identifier)
            case = poc if poc is not None and identifier == poc["id"] else dataset.case(identifier)
            if "original_observation" in item:
                case = {**case, "observation": item["original_observation"]["outcome"]}
            if item["report"] != _project_case(dataset, case, item, metadata=metadata, descriptor=descriptor):
                raise ValueError("journal case report mismatch")
            selected = None
            for record in (item, item.get("neutral_baseline", {})):
                capture = record.get("capture")
                if capture and capture.get("complete") is True:
                    states = evaluation._validated_snapshots(dataset, capture, metadata)
                    actual, representative = capture["branches"], capture["descriptor"]
                    if evaluation._borrow_vector(representative, states, dataset) != actual:
                        raise ValueError("journal representative evaluator mismatch")
                    if ((record.get("status") != "unavailable" or record.get("branches") is not None)
                            and record.get("branches") != actual):
                        raise ValueError("journal observed vector mismatch")
                    if (record.get("status") != "unavailable" and record["descriptor"] != representative
                            and evaluation._borrow_vector(record["descriptor"], states, dataset) != actual):
                        raise ValueError("journal candidate vector mismatch")
                    # A complete candidate capture wins even when it has zero hits.
                    if selected is None:
                        selected = states
                reference = record.get("offline_reference")
                if reference and reference.get("complete") is True:
                    states = evaluation._validated_snapshots(dataset, reference, metadata)
                    actual, representative = reference["branches"], reference["descriptor"]
                    if evaluation._borrow_vector(representative, states, dataset) != actual:
                        raise ValueError("journal offline representative evaluator mismatch")
                    if record["descriptor"] == representative:
                        predicted, divergence = actual, None
                    else:
                        predicted = evaluation._borrow_vector(record["descriptor"], states, dataset)
                        divergence = evaluation._first_divergence(predicted, actual)
                    if (record.get("offline_branches") != predicted
                            or record.get("first_divergence") != divergence):
                        raise ValueError("journal offline vector mismatch")
            if snapshots is not None and selected:
                snapshots[identifier] = selected
        self.check_operation()

    def load(self, reference):
        with self.operation() as dataset:
            saved = self._operation_loads.get(canonical(reference))
            if saved is not None and self._result_key(saved[0]) == saved[1]:
                return saved[0]
            result = self.journal.load(reference)
            output = {}
            self._validate_result(dataset, result, snapshots=output)
            self._remember_result(result, output, reference)
            return result

    def baseline(self):
        if self.baseline_ref is not None:
            return self.load(self.baseline_ref)
        from ..poc import poc_case
        from ..execution import execute_original
        from ..evidence import _project_case
        self.check()
        with self.operation() as dataset:
            cases = {case["id"]: case for case in _case_rows(dataset)}
            poc = poc_case(dataset)
            if poc is not None:
                cases.setdefault(poc["id"], poc)
            missing = [case for case in cases.values()
                       if case["domain"] == "system" and not case.get("observation")]
            self.admit_evaluation()
            originals = {}
            for case in missing:
                self.check_operation()
                record = execute_original(dataset, case, self.cache_dir / "originals")
                if record["artifact_sha256"] != dataset.manifest["artifacts"][dataset.binary + ".orig"]["sha256"]:
                    raise ValueError("original baseline artifact mismatch")
                originals[case["id"]] = record
            result = evaluation._evaluate(dataset, None, "p0", case_ids=None, workers=self.workers,
                                          execute=True, cache_dir=self.cache_dir,
                                          operation_check=self.check_operation,
                                          execution_failures=self._execution_failures, journaled=True)
            for item in result["cases"]:
                self.check_operation()
                case = cases[item["case_id"]]
                if case["id"] in originals:
                    record = originals[case["id"]]
                    case = {**case, "observation": record["outcome"]}
                    item["report"] = _project_case(dataset, case, item, descriptor="p0")
                    item["original_observation"] = record
                    hits = record.get("patch_hits")
                else:
                    hits = (case.get("observation") or {}).get("patch-hit")
                if type(hits) is int:
                    item["original_patch_hits"] = hits
            result, reference = self._store_evaluation(result, dataset)
            self.journal.append("baseline", {"result": reference})
            self.baseline_ref = reference
        self.checkpoint_budget()
        return result

    def evaluate(self, source: str) -> tuple[dict, dict]:
        candidate = parse_candidate(self.dataset.patch_format, source)
        if candidate.descriptor in self.result_refs:
            reference = self.result_refs[candidate.descriptor]
            result = self.load(reference)
            if result["descriptor"] != candidate.descriptor:
                raise ValueError("journal evaluation identity mismatch")
            return result, reference.copy()
        self.check()
        with self.operation() as dataset:
            if self.socket is not None:
                self._connect_policy()
            self.admit_evaluation()
            result = evaluation._evaluate(dataset, candidate, candidate.descriptor,
                                          case_ids=None, workers=self.workers, execute=True,
                                          cache_dir=self.cache_dir, replay_socket=self.socket,
                                          operation_check=self.check_operation,
                                          execution_failures=self._execution_failures, journaled=True)
            result, reference = self._store_evaluation(result, dataset)
            self.journal.append("evaluation", {"descriptor": candidate.descriptor, "result": reference})
            self.result_refs[candidate.descriptor] = reference
        self.checkpoint_budget()
        return result, reference.copy()

    def load_snapshots(self, reference):
        """Load and authenticate a saved result, returning only prediction states."""
        with self.operation():
            # Caller-visible report dicts may change; the state's immutable
            # tuples were captured before the canonical journal write.
            key = canonical(reference)
            if key not in self._operation_loads:
                self.load(reference)
            _, digest = self._operation_loads[key]
            return self._active_snapshots(self._operation_results[digest])

    def _active_snapshots(self, output):
        active = self.population.active if self.population is not None else None
        return {identifier: states for identifier, states in output.items()
                if active is None or identifier in active}

    def snapshots(self, result):
        with self.operation() as dataset:
            key = self._result_key(result)
            output = self._operation_results.get(key)
            if output is None:
                output = {}
                self._validate_result(dataset, result, snapshots=output)
                self._remember_result(result, output)
            return self._active_snapshots(output)
