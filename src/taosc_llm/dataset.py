"""Identity-bound, file-backed prepared datasets (no P1 evidence compatibility)."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from threading import RLock
import hashlib
import json
import os
from pathlib import Path
import re

from binradar import binradar_config, binradar_setup, observation_plan, qasan_execution
from binradar import binradar_taosc_predicates as predicates
from binradar.binradar_capture import decompress_capture_bytes, read_capture_bytes, read_compressed_capture

from .warm import WarmScope


def _encoded_record(record: dict) -> bool:
    # Owned absolute cache/journal names carry their own codec. Relative
    # dataset records are raw unless cases.jsonl explicitly binds zlib.
    if "encoding" not in record:
        return False
    if record["encoding"] != "zlib" or not record["path"].endswith(".brch.zlib"):
        raise ValueError("invalid capture encoding")
    return True


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON field: {key}")
            result[key] = value
        return result
    return json.loads(path.read_text(), object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def bound_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("dataset path must be root-relative")
    path = root / relative
    if not path.resolve().is_relative_to(root.absolute()) or path.is_symlink():
        raise ValueError("dataset path escapes immutable root")
    return path


def _load_runtime_manifest(path: Path, family: predicates.PredicateFamily | None) -> predicates.RuntimeManifest:
    try:
        runtime = predicates.load_runtime_manifest(path, include_source_lines=False)
    except ValueError as exc:
        raise ValueError(f"invalid {path.name}; regenerate the cached runtime and dataset: {exc}") from exc
    if runtime.family != family:
        raise ValueError("runtime manifest family disagrees with patch-format")
    return runtime


def _capture_selector(capture: dict) -> int:
    branches = capture.get("branches")
    if (not isinstance(branches, list)
            or any(type(branch) is not int or branch not in (0, 1, 2) for branch in branches)):
        raise ValueError("capture-vector-invalid")
    selector = capture.get("patch_id", capture.get("capture_id", 0))
    if (type(selector) is not int or not -1 <= selector <= 0xffffffff
            or (selector == -1 and branches)):
        raise ValueError("capture-id-invalid")
    return selector


def _finding_stopped(capture: dict, *, outcome=None) -> bool:
    """Validate controlled-stop metadata without inventing a guest outcome."""
    if not isinstance(capture, dict):
        raise ValueError("capture-record-invalid")
    if outcome is None:
        outcome = capture.get("outcome")
    outcome = outcome if isinstance(outcome, dict) else {}
    stopped = capture.get("finding_stopped", False)
    if type(stopped) is not bool:
        raise ValueError("capture-finding-stop-mismatch")
    for key in ("finding_stopped", "finding-stopped"):
        if key in outcome and (type(outcome[key]) is not bool or outcome[key] != stopped):
            raise ValueError("capture-finding-stop-mismatch")
    policy, version = capture.get("memcheck_policy"), capture.get("evidence_version")
    if (version is not None and (version in (5, 6) or policy in ("coverage-v8", "coverage-v9"))
            and (policy, version) not in (("coverage-v8", 5), ("coverage-v9", 6))):
        raise ValueError("capture-finding-stop-policy-mismatch")
    if policy in ("coverage-v8", "coverage-v9") and "finding_stopped" not in capture:
        raise ValueError("capture-finding-stop-unavailable")
    if stopped and (capture.get("finding_stopped") is not True
            or capture.get("complete") is not True
            or outcome.get("outcome") not in ("crash", "target-crash", "other-crash")
            or outcome.get("process_outcome") != "unknown"
            or policy not in (None, "coverage-v8", "coverage-v9") or version not in (None, 5, 6)
            or outcome.get("fault_source", "provenance-access") not in
            ("provenance-access", "syscall-request")):
        raise ValueError("capture-finding-stop-outcome-mismatch")
    return stopped


class _UnknownCase(ValueError):
    """An inventory miss, distinct from invalid evidence for a known case."""


@dataclass(frozen=True)
class PreparedDataset:
    root: Path
    manifest: dict
    # Explicitly constructed in-memory revisions have no backing manifest file.
    _manifest_name: str | None = field(default=None, init=False, repr=False, compare=False)
    _warm_scope: WarmScope | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def dataset_id(self) -> str:
        return self.manifest["dataset_id"]

    @property
    def workdir(self) -> Path:
        return self.root / "workdir"

    @property
    def binary(self) -> str:
        return self.manifest["binary"]

    @property
    def patch_format(self) -> str:
        return self.manifest["patch_format"]

    def artifact(self, name: str) -> Path:
        try:
            record = self.manifest["artifacts"][name]
        except KeyError as exc:
            raise ValueError(f"dataset artifact unavailable: {name}") from exc
        return bound_path(self.root, record["path"])

    def _verify(self, record: dict) -> Path:
        path = bound_path(self.root, record["path"])
        if not path.is_file() or sha256(path) != record["sha256"]:
            raise ValueError(f"dataset hash mismatch: {record['path']}")
        return path

    def validation(self, *, check=None):
        """Bind the execution runtime and inventory; validate payloads on access."""
        return self._validation(full=True, check=check)

    def read_validation(self, *, check=None):
        """Bind the same inventory without granting execution authority."""
        return self._validation(full=False, check=check)

    @contextmanager
    def _validation(self, *, full, check=None, strict_verify=False, loading=False):
        if check is not None:
            check()
        validated = _ValidatedDataset(self, full=full, strict_verify=strict_verify, loading=loading)
        try:
            if self._manifest_name is not None:
                current = read_json(validated._path(self._manifest_name))
                if canonical(current) != canonical(validated.manifest):
                    raise ValueError("dataset manifest identity mismatch")
            validated._validate_inventory(strict_verify=strict_verify, loading=loading, check=check)
            validated.execution_environment()
            if check is not None:
                check()
            yield validated
        finally:
            validated._expire()

    def verify_artifacts(self, *, strict_verify: bool = False) -> None:
        """Check runtime identity, optionally scanning every file and BRCH record."""
        with self._validation(full=False, strict_verify=strict_verify):
            pass

    def _validate_inventory(self, *, strict_verify: bool, loading: bool, check=None) -> None:
        if type(self.manifest.get("schema_version")) is not int or self.manifest["schema_version"] != 3:
            raise ValueError("only prepared v3 ERM datasets are supported; regenerate old datasets")
        identity = dict(self.manifest)
        identity.pop("dataset_id", None)
        if hashlib.sha256(canonical(identity)).hexdigest() != self.dataset_id:
            raise ValueError("dataset manifest identity mismatch")
        artifacts = self.manifest["artifacts"]
        binaries = (self.binary + ".orig", self.binary + ".brcached")
        for name in binaries:
            if name not in artifacts or artifacts[name].get("path") != f"workdir/{name}":
                raise ValueError(f"dataset requires workdir/{name}")
        for name, record in artifacts.items():
            if check is not None:
                check()
            if strict_verify or (not loading and (name in binaries or name.endswith(".e9map.json"))):
                self._verify(record)
            elif (not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
                  or not self._path(record["path"]).is_file()):
                raise ValueError(f"dataset artifact unavailable: {name}")
        if strict_verify:
            for record in self.manifest["analysis"]:
                self._verify(record)
        self.observation_binding()
        seen = set()
        for case in self._case_rows():
            if check is not None:
                check()
            if case["id"] in seen or case["domain"] not in ("system", "function"):
                raise ValueError("duplicate or invalid case")
            seen.add(case["id"])
            if not re.fullmatch(r"(?:system|function):[0-9]+", case["id"]) or not case["id"].startswith(case["domain"] + ":"):
                raise ValueError("invalid scoped case id/domain binding")
            capture = case["capture"]
            if case["domain"] == "function":
                if not isinstance(capture, dict):
                    raise ValueError("function evidence lacks a capture")
                if (capture.get("outcome", {}).get("outcome") in ("timeout", "cancelled")
                        or (case.get("observation") or {}).get("outcome") in ("timeout", "cancelled")):
                    raise ValueError("timeout or cancelled function evidence cannot be reused")
            if capture is not None:
                _finding_stopped(capture)
                _encoded_record(capture)
                self._prepared_states[id(capture)] = None
            if strict_verify:
                self._validate_payload(case)

    def _validate_payload(self, case: dict) -> None:
        if case["input_path"] is not None:
            self._verify({"path": case["input_path"], "sha256": case["input_sha256"]})
        if case["capture"] is not None:
            self._checked_snapshots(case["capture"])

    def _case_rows(self) -> list[dict]:
        # Internal readers must not mutate these rows or expose them to callers.
        path = self._verify(self.manifest["cases"])
        with path.open() as stream:
            rows = (json.loads(line) for line in stream if line.strip())
            if self._warm_scope is None:
                return list(rows)
            excluded = self._warm_scope.excluded
            return [row for row in rows if row['id'] not in excluded]

    def cases(self, domain: str = "all") -> list[dict]:
        if domain not in ("all", "system", "function"):
            raise ValueError("invalid case domain")
        return [row for row in self._case_rows() if domain == "all" or row["domain"] == domain]

    def case(self, case_id: str) -> dict:
        if not isinstance(case_id, str) or not re.fullmatch(r"(?:system|function):[0-9]+", case_id):
            raise _UnknownCase("invalid scoped case id")
        for row in self.cases():
            if row["id"] == case_id:
                return row
        raise _UnknownCase(f"unknown dataset case: {case_id}")

    def _runtime_manifest(self) -> predicates.RuntimeManifest:
        """Share the table with journal readers only within this validation scope."""
        def load():
            name = predicates.RUNTIME_MANIFEST_NAME
            record = self.manifest["artifacts"].get(name)
            if not record or record.get("path") != f"workdir/{name}":
                raise ValueError(f"dataset requires workdir/{name}; regenerate the cached runtime and dataset")
            return _load_runtime_manifest(self._verify(record), predicates.PATCH_FORMAT_TO_FAMILY[self.patch_format])
        return self._memo("runtime-manifest", None, load)

    def _observation_metadata(self) -> tuple[dict, dict]:
        """Bind synthesis metadata to the exact plan used by the cached runtime."""
        def load():
            binding = self._runtime_manifest().observation
            for name in ("brobs_plan.inc", "br-observation.h", self.binary + ".brcached.brobs.json"):
                if name not in self.manifest["artifacts"]:
                    raise ValueError(f"dataset observation runtime artifact unavailable: {name}")
                self._verify(self.manifest["artifacts"][name])
            if self.manifest.get("observation") != binding:
                raise ValueError("dataset observation plan identity mismatch")
            name = "observation-plan.json"
            path = self.workdir / name
            record = self.manifest["artifacts"].get(name)
            if record is None:
                if os.path.lexists(path) or binding["count"]:
                    raise ValueError("frozen observation plan missing from dataset inventory")
                metadata = {"slots": [], "cooccurrence_groups": []}
            else:
                if self._verify(record) != path:
                    raise ValueError("invalid frozen observation plan path")
                plan, expected = observation_plan.load_observation_plan(
                    path, original_sha256=self.manifest["artifacts"][self.binary + ".orig"]["sha256"],
                    patch_location=self.manifest["patch"]["location"])
                if expected != binding:
                    raise ValueError("frozen observation plan identity mismatch")
                metadata = {"slots": plan["slots"], "cooccurrence_groups": plan.get("cooccurrence_groups", [])}
            binaries = (self.binary + ".orig", self.binary + ".brcached")
            environment = observation_plan.artifact_observation_environment(
                self.artifact(binaries[1]), original=self.artifact(binaries[0]),
                known_digests={name: self.manifest["artifacts"][name]["sha256"] for name in binaries})
            if (environment.get("BINRADAR_BROBS_SHA256") != binding["plan_sha256"]
                    or int(environment.get("BINRADAR_BROBS_COUNT", "-1")) != binding["count"]
                    or int(environment.get("BINRADAR_BROBS_CRC32", "-1"), 0) != binding["plan_crc32"]):
                raise ValueError("runtime observation plan identity mismatch")
            return binding, metadata
        return self._memo("observation-metadata", None, load)

    def observation_binding(self) -> dict:
        """Authenticate the frozen full plan identity, independently of BRCH CRC."""
        return dict(self._observation_metadata()[0])

    def observation_plan(self) -> dict:
        """Owned slot and cooccurrence hints; the private analyzer report is not model input."""
        return deepcopy(self._observation_metadata()[1])

    def validate_descriptor(self, descriptor: str):
        parsed = predicates.parse_predicate_descriptor(descriptor)
        predicates.validate_predicate_observations(parsed, self.observation_binding()["count"])
        return parsed

    def snapshots(self, capture: dict) -> list[predicates.CachedSnapshot]:
        return list(self._checked_snapshots(capture))

    def _checked_snapshots(self, capture: dict) -> tuple[predicates.CachedSnapshot, ...]:
        _finding_stopped(capture)
        if capture.get("observation") != self.observation_binding():
            raise ValueError("capture observation plan identity mismatch")
        if capture.get("complete") is not True:
            raise ValueError("incomplete capture")
        if capture.get("artifact_sha256") != self.manifest["artifacts"][self.binary + ".brcached"]["sha256"]:
            raise ValueError("capture artifact identity mismatch")
        selector = _capture_selector(capture)
        snapshots = self._parsed_capture(capture)
        # The parser enforces uniform family, stack size and selector throughout
        # each stream. Only its bytes, never the case binding, can be shared.
        if self._trace_branches(snapshots) != capture.get("branches"):
            raise ValueError("capture branch vector mismatch")
        cwe805 = self.patch_format == "ERM CWE-805"
        stack = int(self.execution_environment().get("BRCACHE_STACK_SIZE", "0"), 0)
        if snapshots and (snapshots[0].is_CWE805 != cwe805 or len(snapshots[0].stack) != stack):
            raise ValueError("capture family/stack mismatch")
        if not isinstance(capture.get("descriptor"), str) or not capture["descriptor"]:
            raise ValueError("capture descriptor unavailable")
        descriptor = self._memo("descriptor", capture["descriptor"],
                                lambda: self.validate_descriptor(capture["descriptor"]))
        if capture["descriptor"] != "p0" and isinstance(descriptor, str) == cwe805:
            raise ValueError("capture descriptor family mismatch")
        if snapshots and snapshots[0].patch_id != selector:
            raise ValueError("capture selector identity mismatch")
        return snapshots

    def _trace_branches(self, snapshots):
        # Private, read-only mirror. Retain the tuple so its id cannot be recycled.
        return self._memo('trace-branches', id(snapshots),
                          lambda: (snapshots, [item.branch for item in snapshots]))[1]

    def _memo(self, namespace, key, factory):
        # Raw datasets retain no trust or derived state between operations.
        return factory()

    def _capture_payload(self, capture: dict) -> bytes:
        def read_record(record, *, brch=False):
            path = Path(record["path"])
            absolute = path.is_absolute()
            if not absolute:
                path = bound_path(self.root, record["path"])
            encoded = brch and (_encoded_record(record) or absolute)
            raw = read_capture_bytes(path) if encoded else path.read_bytes()
            if not (brch and absolute and self._replay_path(path)) and hashlib.sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError("capture-hash-mismatch" if absolute
                                 else f"dataset hash mismatch: {record['path']}")
            return raw
        if "sidecar" in capture:
            read_record(capture["sidecar"])
        return read_record(capture, brch=True)

    def _parsed_capture(self, capture: dict) -> tuple[predicates.CachedSnapshot, ...]:
        raw = self._capture_payload(capture)
        def parse():
            binding = self.observation_binding()
            snapshots, error = predicates.parse_cached_snapshots(
                raw, expected_observation_count=binding["count"],
                expected_observation_plan_crc32=binding["plan_crc32"])
            if error:
                raise ValueError(error)
            return tuple(snapshots)
        key = capture["sha256"]
        if self._replay_path(Path(capture["path"])):
            key = (capture["path"], key)
        return self._memo("parsed-brch", key, parse)

    def _replay_path(self, path: Path) -> bool:
        if not path.is_absolute() or path.parent.name != "replay":
            return False
        run = self.manifest.get("sources", {}).get("binradar_run")
        return bool(run and path.parent == Path(run) / "replay")

    def capture_bytes(self, capture: dict) -> bytes:
        """Return bytes only after the complete capture binding is authenticated."""
        from .evaluation import _snapshots
        with self.validation() as validated:
            _snapshots(validated, capture)
            return validated._capture_payload(capture)

    def execution_environment(self) -> dict[str, str]:
        allowed = {"BINARY", "TEST_CMD", "POC_INPUT", "POC_DIR", "MEMCHECK", "PATCH_LOC", "PATCH_DEST",
                   "BRCACHE_STACK_SIZE", "BINRADAR_QEMU_EXEC_TIMEOUT", "BINRADAR_PROBE_TRACER_TIMEOUT",
                   "BINRADAR_FORKSERVER_CHILD_TIMEOUT_CAP", qasan_execution.MEMORY_KEY}
        result = {}
        for name in ("config.env", "binradar.env", "generate-concrete.env", "generate-binradar.env"):
            if name not in self.manifest["artifacts"]:
                continue
            self._verify(self.manifest["artifacts"][name])
            settings = binradar_setup.load_env(self.artifact(name))
            if name in ("config.env", "generate-binradar.env"):
                limit = binradar_config.resolve_brcache_max_capture_bytes(settings)
                if limit is not None:
                    result["BRCACHE_MAX_CAPTURE_BYTES"] = limit
            for key, value in settings.items():
                if key in allowed or key.startswith(("E9_", "BRCACHED_E9_", "BRPATCHED_E9_")):
                    if key in ("PATCH_LOC", "PATCH_DEST"):
                        field = "location" if key == "PATCH_LOC" else "destination"
                        if int(value, 16) != self.manifest["patch"][field]:
                            raise ValueError(f"{name} {key} identity mismatch")
                    if "\x00" in value or "\n" in value:
                        raise ValueError("invalid execution environment value")
                    result[key] = value
        if result.get("BINARY") != self.binary or "TEST_CMD" not in result:
            raise ValueError("missing explicit execution configuration")
        qasan_execution.Limits.from_env(result)
        for key in ("BINRADAR_QEMU_EXEC_TIMEOUT", "BINRADAR_PROBE_TRACER_TIMEOUT", "BINRADAR_FORKSERVER_CHILD_TIMEOUT_CAP"):
            if key in result:
                import math
                number = float(result[key])
                if not math.isfinite(number) or number <= 0:
                    raise ValueError(f"invalid {key}")
        if self.patch_format == "ERM CWE-805":
            stack_record = self.manifest["artifacts"].get("stack-size")
            if stack_record is None:
                raise ValueError("CWE-805 stack-size unavailable")
            stack_text = self._verify(stack_record).read_text().strip()
            if "BRCACHE_STACK_SIZE" in result and int(result["BRCACHE_STACK_SIZE"], 0) != int(stack_text, 0):
                raise ValueError("capture and family stack sizes disagree")
            result["BRCACHE_STACK_SIZE"] = stack_text
        stack = int(result.get("BRCACHE_STACK_SIZE", "0"), 0)
        if not 0 <= stack <= predicates.CACHED_SNAPSHOT_MAX_STACK_SIZE:
            raise ValueError("invalid capture stack size")
        return result


def _case_rows(dataset, domain='all'):
    """Borrow only for host reads. Public results must detach mutable fields."""
    if not isinstance(dataset, _ValidatedDataset):
        return dataset.cases() if domain == 'all' else dataset.cases(domain)
    if domain == 'all':
        return dataset._case_rows()
    return dataset._memo('case-domain', domain, lambda: tuple(
        row for row in dataset._case_rows() if row['domain'] == domain))


def _copy_json(value):
    # Validated JSON has no cycles or arbitrary Python objects. Only the two
    # container types need copying at an external ownership boundary.
    if type(value) is dict:
        return {key: _copy_json(child) for key, child in value.items()}
    if type(value) is list:
        return [_copy_json(child) for child in value]
    return value


class _ValidatedDataset(PreparedDataset):
    """Short-lived trust state, owned by exactly one validation context."""

    def __init__(self, source: PreparedDataset, *, full: bool, strict_verify: bool = False, loading: bool = False):
        root = source.root.resolve(strict=True)
        if root != source.root.absolute() or not root.is_dir():
            raise ValueError("dataset root is no longer immutable")
        object.__setattr__(self, "root", root)
        object.__setattr__(self, "manifest", deepcopy(source.manifest))
        object.__setattr__(self, "_manifest_name", source._manifest_name)
        # An explicit strict audit still visits every original input.
        object.__setattr__(self, '_warm_scope', None if strict_verify else source._warm_scope)
        object.__setattr__(self, "_full", full)
        object.__setattr__(self, "_strict_verify", strict_verify)
        object.__setattr__(self, "_loading", loading and not strict_verify)
        object.__setattr__(self, "_active", True)
        object.__setattr__(self, "_lock", RLock())
        object.__setattr__(self, "_paths", {})
        object.__setattr__(self, "_verified", {})
        object.__setattr__(self, "_rows", None)
        object.__setattr__(self, "_case_index", {})
        object.__setattr__(self, "_captures", {})
        object.__setattr__(self, '_prepared_states', {})
        object.__setattr__(self, "_operation_cache", {})
        object.__setattr__(self, "_environment", None)
        object.__setattr__(self, '_inventory', None)

    @contextmanager
    def _operation(self, session, *, read_only=False):
        """Borrow an immutable inventory, never its mutable operation results."""
        view = _ValidatedDataset(self, full=self._full and not read_only)
        object.__setattr__(view, '_evaluation_session', None if read_only else session)
        object.__setattr__(view, '_prepared_states', self._prepared_states)
        object.__setattr__(view, '_inventory', self)
        object.__setattr__(view, '_rows', self._rows)
        object.__setattr__(view, '_environment', self._environment)
        try:
            yield view
        finally:
            view._expire()
            object.__setattr__(view, '_inventory', None)
            object.__setattr__(view, '_evaluation_session', None)

    def __getattr__(self, name):
        # Expired views release their root and manifest. Avoid intercepting
        # every attribute access in the evaluator's inner loops.
        if name in ('root', 'manifest'):
            self._ensure_active()
        raise AttributeError(name)

    def _ensure_active(self):
        if not self._active:
            raise ValueError("dataset validation scope has expired")

    def _expire(self):
        with self._lock:
            object.__setattr__(self, "_active", False)
            self._paths.clear()
            self._verified.clear()
            self._case_index.clear()
            self._captures.clear()
            self._operation_cache.clear()
            object.__setattr__(self, "_rows", None)
            object.__setattr__(self, "_environment", None)
            object.__setattr__(self, '_prepared_states', {})
            object.__delattr__(self, 'manifest')
            object.__delattr__(self, 'root')

    def validation(self, *, check=None):
        self._ensure_active()
        if not self._full:
            # Never promote a read-only view or carry its caches into execution.
            return super().validation(check=check)
        return self._reuse(check=check)

    @contextmanager
    def _reuse(self, *, check=None):
        self._ensure_active()
        if check is not None:
            check()
        yield self

    _SESSION_KEYS = frozenset({
        'execution-context', 'execution-digest', 'capture-metadata', 'worker-files',
        'worker-runtime', 'producer-metadata', 'producer-descriptor', 'mutation-provenance',
        'case-domain', 'poc-case', 'retained-cases', 'case-list-ids', 'execution-failures',
    })

    def _memo(self, namespace, key, factory):
        with self._lock:
            self._ensure_active()
            # A full audit may span hundreds of GiB. Do not retain its wire
            # payloads or parsed states after checking the current case.
            if self._strict_verify and namespace in ("record-bytes", "encoded-brch", "sidecar-bytes",
                                                     "parsed-brch", "trace-branches"):
                return factory()
            owner = self._inventory
            caches = self._operation_cache
            if owner is not None:
                if namespace in self._SESSION_KEYS:
                    # The session lease grants one view exclusive ownership;
                    # this view's lock already covers its worker threads.
                    caches = owner._operation_cache
                else:
                    prepared = owner._operation_cache.get(namespace)
                    if prepared is not None and key in prepared:
                        return prepared[key]
            cache = caches.get(namespace)
            if cache is None:
                cache = caches[namespace] = {}
            if key not in cache:
                cache[key] = factory()
            return cache[key]

    def _capture_payload(self, capture: dict) -> bytes:
        # Authenticate sidecars independently even when BRCH bytes are shared.
        sidecar = capture.get("sidecar")
        if sidecar is not None:
            self._record_bytes(sidecar)
        return self._record_bytes(capture, brch=True)

    def _record_bytes(self, record: dict, *, brch=False) -> bytes:
        key = (record["path"], record["sha256"])
        encoded = brch and _encoded_record(record)
        def load():
            path = Path(record["path"])
            absolute = path.is_absolute()
            if not absolute:
                path = self._path(record["path"])
            owned = (absolute and brch and path.parent in (getattr(self, '_state_directory', None),
                                                           getattr(self, '_warm_state_directory', None))
                     and path.name in (record['sha256'] + '.brch', record['sha256'] + '.brch.zlib'))
            if owned:
                cached = self._evaluation_session.index.get(('brch', key))
                if cached is not None:
                    return cached
            if encoded and not absolute and not self._strict_verify:
                # Read every path, even aliases with the same claimed digest.
                # Only identical physical streams with a verified decoded hash
                # may share inflation and raw storage in this operation.
                payload = read_compressed_capture(path)
                def decode():
                    raw = decompress_capture_bytes(payload)
                    if hashlib.sha256(raw).hexdigest() != record['sha256']:
                        raise ValueError(f"dataset hash mismatch: {record['path']}")
                    return raw
                return self._memo('decoded-brch', (record['sha256'], hashlib.sha256(payload).digest()), decode)
            raw = read_capture_bytes(path) if encoded or (absolute and brch) else path.read_bytes()
            if not (brch and absolute and self._replay_path(path)) and hashlib.sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError("capture-hash-mismatch" if absolute
                                 else f"dataset hash mismatch: {record['path']}")
            if owned:
                self._evaluation_session.index._put(('brch', key), raw, len(raw) + 512)
            if not absolute and not encoded:
                self._verified[key] = path
            return raw
        # A decoded capture cannot vouch for a raw record or a sidecar.
        namespace = "encoded-brch" if encoded else "record-bytes" if brch else "sidecar-bytes"
        return self._memo(namespace, key, load)

    def _path(self, relative):
        self._ensure_active()
        if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("dataset path must be root-relative")
        if self._inventory is not None and relative in self._inventory._paths:
            return self._inventory._paths[relative]
        if relative not in self._paths:
            self._paths[relative] = bound_path(self.root, relative)
        return self._paths[relative]

    def artifact(self, name: str) -> Path:
        with self._lock:
            try:
                record = self.manifest["artifacts"][name]
            except KeyError as exc:
                raise ValueError(f"dataset artifact unavailable: {name}") from exc
            return self._path(record["path"])

    def _verify(self, record: dict) -> Path:
        with self._lock:
            self._ensure_active()
            key = (record["path"], record["sha256"])
            if self._inventory is not None and key in self._inventory._verified:
                return self._inventory._verified[key]
            if key not in self._verified:
                path = self._path(record["path"])
                if not path.is_file() or (not self._loading and sha256(path) != record["sha256"]):
                    raise ValueError(f"dataset hash mismatch: {record['path']}")
                self._verified[key] = path
            return self._verified[key]

    def _case_rows(self) -> list[dict]:
        with self._lock:
            self._ensure_active()
            if self._rows is None:
                rows = super()._case_rows()
                object.__setattr__(self, "_rows", rows)
                self._case_index.update((row["id"], row) for row in rows)
            return self._rows

    def cases(self, domain: str = "all") -> list[dict]:
        with self._lock:
            if domain not in ("all", "system", "function"):
                raise ValueError("invalid case domain")
            return [_copy_json(row) for row in _case_rows(self, domain)]

    def case(self, case_id: str) -> dict:
        with self._lock:
            if not isinstance(case_id, str) or not re.fullmatch(r"(?:system|function):[0-9]+", case_id):
                raise _UnknownCase("invalid scoped case id")
            if self._rows is None:
                self._case_rows()
            try:
                index = self if self._inventory is None else self._inventory
                row = index._case_index[case_id]
            except KeyError as exc:
                raise _UnknownCase(f"unknown dataset case: {case_id}") from exc
            index._memo("read-payload", case_id, lambda: index._validate_payload(row))
            return _copy_json(row)

    def _parsed_capture(self, capture: dict) -> tuple[predicates.CachedSnapshot, ...]:
        # Evaluators request the immutable tuple after checking the selector.
        # A detached copy may reuse the session's validated private row only
        # when the complete metadata (including path and sidecar) matches.
        with self._lock:
            states = self._prepared_states.get(id(capture))
            if states is not None:
                return states
            owner = self._inventory or self
            if (id(capture) not in self._prepared_states and owner._captures
                    and not Path(capture['path']).is_absolute()):
                states = owner._captures.get(canonical(capture))
                if states is not None:
                    return states
            return super()._parsed_capture(capture)

    def _checked_snapshots(self, capture: dict) -> tuple[predicates.CachedSnapshot, ...]:
        with self._lock:
            if self._strict_verify:
                return super()._checked_snapshots(capture)
            # Keep the parser's tuple, not a list/tuple round trip per case:
            # vector replay and search both index immutable traces by identity.
            if id(capture) in self._prepared_states:
                states = self._prepared_states[id(capture)]
                if states is None:
                    states = super()._checked_snapshots(capture)
                    self._prepared_states[id(capture)] = states
                    owner = self._inventory or self
                    owner._captures[canonical(capture)] = states
                return states
            # Caller-owned captures must still bind every field.
            key = canonical(capture)
            if key not in self._captures:
                self._captures[key] = super()._checked_snapshots(capture)
            return self._captures[key]

    def execution_environment(self) -> dict[str, str]:
        with self._lock:
            if self._environment is None:
                object.__setattr__(self, "_environment", super().execution_environment())
            return dict(self._environment)


def _inspection(dataset):
    """Read helpers alone may reuse a tool's partial view. Standalone calls bind the runtime."""
    if isinstance(dataset, _ValidatedDataset):
        return dataset._reuse()
    return dataset.validation()


def load_dataset(path: Path, *, strict_verify: bool = False) -> PreparedDataset:
    path = Path(path).resolve(strict=True)
    manifest_path = path / "manifest.json" if path.is_dir() else path
    manifest = read_json(manifest_path)
    if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 3
            or manifest.get("patch_format") not in ("ERM generic", "ERM CWE-805")):
        raise ValueError("only prepared v3 ERM datasets are supported; regenerate old datasets")
    binary = manifest.get("binary")
    if not isinstance(binary, str) or Path(binary).name != binary or binary in ("", ".", ".."):
        raise ValueError("invalid dataset binary")
    patch = manifest.get("patch", {})
    if patch.get("address_domain") != "elf-va" or any(
            type(patch.get(key)) is not int or not minimum <= patch[key] < 2**64
            for key, minimum in (("location", 1), ("destination", 0))):
        raise ValueError("invalid ELF patch addresses")
    dataset = PreparedDataset(manifest_path.parent, manifest)
    with dataset._validation(full=False, strict_verify=strict_verify, loading=True):
        pass
    object.__setattr__(dataset, "_manifest_name", manifest_path.name)
    return dataset
