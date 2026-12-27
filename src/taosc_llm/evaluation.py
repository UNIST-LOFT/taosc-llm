"""Identity-bound offline inference and independent concrete candidate evaluation.

Host rejection statuses remain rejected, not rejected, or unavailable. Attached
reports distinguish outcomes, neutral controls and actual activation; neither
branch equivalence nor a normal process exit is a claim of repair verification.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from threading import Lock
import time

from binradar import binradar_utils
from binradar.binradar_feedback_capture import read_case, read_header, unpack_branches
from binradar.binradar_taosc_predicates import (
    RUNTIME_MANIFEST_NAME, RuntimeManifest, evaluate_cached_predicate, parse_cached_snapshots,
    parse_predicate_descriptor, predicate_descriptor, predicate_stack_bytes,
    prepare_generic_environments,
)
from binradar.binradar_verifier import CONCRETE_ORACLE

from binradar.native_exec import ExecutionUnavailable, sha256

from ._report import EncodedReport, finalize_report
from binradar.binradar_capture import read_capture_bytes
from .dataset import PreparedDataset, _case_rows, _copy_json, _finding_stopped, load_dataset
from .warm import scope_fields
from .execution import _Workspaces, _is_pie, _versioned_runtime, execute_capture, execution_identity
from .family import parse_candidate


# v2 preserves finding-stop oracle rejection without claiming guest completion.
EVALUATOR_VERSION = 2


class HostEvaluationBudgetExhausted(Exception):
    """Soft host-evaluation reserve reached before all cases finished."""



def _reason(error) -> str:
    text = str(error)
    if re.fullmatch(r'[a-z][a-z0-9]*(?:-[a-z0-9]+)*', text):
        return text
    if 'truncated' in text or 'partial' in text:
        return 'capture-truncated'
    if 'family' in text or 'stack' in text:
        return 'capture-family-or-stack-mismatch'
    if 'E9 instruction identity' in text:
        return 'instruction-identity-unavailable'
    return 'capture-or-execution-unavailable'


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _atomic(path: Path, value) -> None:
    fd, part = tempfile.mkstemp(prefix='.part-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(value if isinstance(value, bytes) else
                         json.dumps(value, sort_keys=True, separators=(',', ':')).encode())
            stream.write(b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(part, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(part):
            os.unlink(part)


@contextmanager
def _lock(path: Path, operation_check=None):
    # flock is per open file description, protecting both threads and processes.
    with path.open('a') as stream:
        if operation_check is None:
            fcntl.flock(stream, fcntl.LOCK_EX)
        else:
            while True:
                operation_check()
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


@dataclass(frozen=True)
class _CaptureMetadata:
    artifact_sha256: str
    pie: bool
    cwe: bool
    stack_bytes: int


def _memo(dataset, namespace, key, factory):
    memo = getattr(dataset, '_memo', None)
    return factory() if memo is None else memo(namespace, key, factory)


def _descriptor(dataset, descriptor):
    return _memo(dataset, 'descriptor', descriptor,
                 lambda: dataset.validate_descriptor(descriptor) if dataset is not None
                 else parse_predicate_descriptor(descriptor))


def _capture_metadata(dataset):
    return _memo(dataset, 'capture-metadata', None, lambda: _read_capture_metadata(dataset))


def _execution_context(dataset):
    def read():
        environment = dataset.execution_environment()
        return {'dataset': dataset.dataset_id, 'artifacts': dataset.manifest['artifacts'],
                'observation': dataset.observation_binding(), 'environment': environment,
                'family': dataset.patch_format, 'patch': dataset.manifest['patch'],
                'oracles': dataset.manifest.get('oracles'), 'runtime': execution_identity(),
                'evaluator': EVALUATOR_VERSION,
                'timeout': binradar_utils.parse_positive_timeout(
                    'BINRADAR_QEMU_EXEC_TIMEOUT', environment.get(
                        'BINRADAR_QEMU_EXEC_TIMEOUT', binradar_utils.QEMU_EXEC_TIMEOUT_DEFAULT))}
    return _memo(dataset, 'execution-context', None, read)


def _concrete_digest(dataset, base):
    """Only execution inputs belong in the system pool, not the search identity."""
    from .execution import _worker_artifacts

    def compute():
        oracles = base['oracles'] or {}
        return _digest({
            'artifacts': dict(_worker_artifacts(dataset, False, base['environment'].get('TEST_CMD', ''))),
            'oracles': {key: oracles.get(key) for key in ('concrete', 'concrete_reference')},
            **{key: base[key] for key in ('observation', 'environment', 'family', 'patch',
                                          'runtime', 'evaluator', 'timeout')},
        })
    return _memo(dataset, 'execution-digest', None, compute)


def _concrete_cache(dataset, cache_base, base):
    context = _concrete_digest(dataset, base)
    root = cache_base / 'evaluation-v3' / context
    # Paired runs expose only the coordinator's completed p0 cache. Never
    # publish arm-local captures or routing hints into that read-only layer.
    seed = cache_base / 'warm' / 'evaluation-v3' / context
    return root, seed if seed.is_dir() else None


def _warm_input_digest(context, cases):
    """Bind admission (including skipped rows) to the ordered concrete inventory."""
    from .dataset import canonical
    digest = hashlib.sha256(context.encode())
    for case in cases:
        digest.update(canonical(case))
    return digest.hexdigest()


def _legacy_context(base, saved):
    """Use a matched journal's original fields to reproduce opaque v1 digests."""
    if (saved is None or base['evaluator'] != 1
            or _versioned_runtime(saved['runtime']) != base['runtime']):
        return None
    return {**base, 'runtime': saved['runtime'], 'evaluator': saved['implementation']['evaluation.py']}


def _read_capture_metadata(dataset):
    return _CaptureMetadata(
        dataset.manifest['artifacts'][dataset.binary + '.brcached']['sha256'],
        _is_pie(dataset.artifact(dataset.binary + '.brcached')),
        dataset.patch_format == 'ERM CWE-805',
        int(dataset.execution_environment().get('BRCACHE_STACK_SIZE', '0'), 0))


def _snapshots(dataset, capture):
    """Authenticate a capture even when called outside an evaluation/tool scope."""
    from .dataset import _inspection
    with _inspection(dataset) as validated:
        return _validated_snapshots(validated, capture, _capture_metadata(validated))


def _validated_snapshots(dataset, capture, metadata):
    _finding_stopped(capture)
    # Mutation captures use the resident tracer's separate, normalized oracle.
    # Never infer concrete PIE capability from a neutral or legacy observation.
    if (metadata.pie and capture.get('descriptor') != 'p0'
            and 'outcome' in capture and 'same_crash' not in capture
            and (type(capture.get('load_bias')) is not int or not 0 <= capture['load_bias'] < 2**64)):
        raise ValueError('pie-load-bias-unavailable')
    # Private inventory rows have already passed the exact metadata checks.
    prepared = getattr(dataset, '_prepared_states', None)
    if prepared and id(capture) in prepared:
        states = prepared[id(capture)]
        if states is not None:
            return states
        if not Path(capture['path']).is_absolute():
            return _read_validated_snapshots(dataset, capture, metadata)
    # Caller-owned captures can change: bind all their metadata, not just bytes.
    from .dataset import canonical
    key = (canonical(capture), metadata)
    return _memo(dataset, 'validated-captures', key,
                 lambda: tuple(_read_validated_snapshots(dataset, capture, metadata)))


def _read_validated_snapshots(dataset, capture, metadata):
    from .dataset import _capture_selector
    if capture.get('complete') is not True:
        raise ValueError(capture.get('reason', 'incomplete-capture'))
    if capture.get('observation') != dataset.observation_binding():
        raise ValueError('capture-observation-plan-mismatch')
    descriptor = capture.get('descriptor')
    if not isinstance(descriptor, str) or not descriptor:
        raise ValueError('capture-descriptor-unavailable')
    parsed = _descriptor(dataset, descriptor)
    if descriptor != 'p0' and isinstance(parsed, str) == metadata.cwe:
        raise ValueError('capture-descriptor-family-mismatch')
    if capture.get('artifact_sha256') != metadata.artifact_sha256:
        raise ValueError('capture-artifact-mismatch')
    path = Path(capture['path'])
    if not path.is_absolute() and isinstance(dataset, PreparedDataset):
        return dataset._checked_snapshots(capture)
    expected_id = _capture_selector(capture)
    if not path.is_absolute():
        snapshots = dataset.snapshots(capture)
        if [state.branch for state in snapshots] != capture['branches']:
            raise ValueError('capture-vector-mismatch')
        if any(state.patch_id != expected_id for state in snapshots):
            raise ValueError('capture-id-mismatch')
        return snapshots
    # Absolute paths arise only from our owned cache or authenticated journals.
    parse = getattr(dataset, '_parsed_capture', None)
    if parse is not None:
        snapshots = parse(capture)
    else:
        raw = read_capture_bytes(path)
        if hashlib.sha256(raw).hexdigest() != capture['sha256']:
            raise ValueError('capture-hash-mismatch')
        sidecar = capture.get('sidecar')
        if sidecar is not None:
            sidecar_path = Path(sidecar['path'])
            if not sidecar_path.is_absolute():
                sidecar_path = dataset.root / sidecar_path
            if sha256(sidecar_path) != sidecar['sha256']:
                raise ValueError('capture-sidecar-hash-mismatch')
        binding = dataset.observation_binding()
        snapshots, error = parse_cached_snapshots(
            raw, expected_observation_count=binding['count'],
            expected_observation_plan_crc32=binding['plan_crc32'])
        if error:
            raise ValueError(error)
    if [s.branch for s in snapshots] != capture['branches']:
        raise ValueError('capture-vector-mismatch')
    if any(state.patch_id != expected_id for state in snapshots):
        raise ValueError('capture-id-mismatch')
    if any(s.is_CWE805 != metadata.cwe
           or len(s.stack) != metadata.stack_bytes for s in snapshots):
        raise ValueError('capture-family-or-stack-mismatch')
    return snapshots


class _TraceReplay:
    """One operation's private vectors; keep the tuple alive for its identity key."""

    def __init__(self, snapshots):
        self.snapshots = snapshots
        self.lock = Lock()
        self.environments = None
        self.vectors = {}

    def vector(self, descriptor, parsed):
        # Do not hold the dataset memo lock across a whole trace evaluation.
        with self.lock:
            if descriptor not in self.vectors:
                required = predicate_stack_bytes(parsed)
                if required and any(len(state.stack) < required for state in self.snapshots):
                    raise ValueError('representative-stack-unavailable')
                if isinstance(parsed, str) and self.environments is None:
                    self.environments = prepare_generic_environments(self.snapshots)
                self.vectors[descriptor] = evaluate_cached_predicate(parsed, self.snapshots, self.environments)
            return self.vectors[descriptor]


def _borrow_vector(descriptor, snapshots, dataset):
    """Read-only full prediction. Never expose the cached list in a report."""
    if descriptor == 'p0':
        return _memo(dataset, 'neutral-vectors', len(snapshots), lambda: [0] * len(snapshots))
    scoped = dataset if isinstance(snapshots, tuple) else None
    replay = _memo(scoped, 'vectors', id(snapshots), lambda: _TraceReplay(snapshots))
    return replay.vector(descriptor, _descriptor(dataset, descriptor))


def _vector(descriptor, snapshots, dataset=None):
    """Return an independent vector, retaining diagnostics even after divergence."""
    if descriptor == 'p0':
        return [0] * len(snapshots)
    return _borrow_vector(descriptor, snapshots, dataset).copy()


def _first_divergence(branches, actual):
    # The common equal case is a native list comparison, not a Python hit loop.
    if branches == actual:
        return None
    return next(i for i, (a, b) in enumerate(zip(branches, actual)) if a != b)


@dataclass(frozen=True)
class _ProducerMetadata:
    run: str
    runtime: RuntimeManifest
    manifest_sha256: str
    environment_sha256: str | None
    original_sha256: str
    qemu_sha256: str


def _producer_metadata(dataset, identity):
    """Freeze expected identities, never trust mutable producer records ahead of use."""
    return _memo(dataset, 'producer-metadata', identity.get('qemu'),
                 lambda: _read_producer_metadata(dataset, identity))


def _read_producer_metadata(dataset, identity):
    run = dataset.manifest.get('sources', {}).get('concrete_run')
    if run is None or not identity.get('qemu'):
        return None
    artifacts = dataset.manifest['artifacts']
    env_entry = artifacts.get('binradar.env')
    return _ProducerMetadata(run, dataset._runtime_manifest(), artifacts[RUNTIME_MANIFEST_NAME]['sha256'],
        env_entry['sha256'] if env_entry else None,
        artifacts[dataset.binary + '.orig']['sha256'], identity['qemu'])


def _external_captures(dataset, case, producer, metadata):
    """Read only complete producer commits; producers never share our locks."""
    if case['domain'] != 'system' or producer is None:
        return
    number = case.get('source', {}).get('case_id')
    if type(number) is not int:
        return
    for channel in ('baseline', 'verifier'):
        try:
            # Producers may republish this channel between cases. Authenticate
            # its current header before consuming any of its mutable commits.
            header = read_header(producer.run, channel)
            if not header or header.get(RUNTIME_MANIFEST_NAME) != producer.manifest_sha256:
                continue
            if header.get('binradar.env') != producer.environment_sha256:
                continue
            context = header['context']
            if (context.get('observation') != producer.runtime.observation
                    or context.get('original_sha256') != producer.original_sha256
                    or context.get('qemu_sha256') != producer.qemu_sha256):
                continue
            matched = False
            for row in read_case(producer.run, channel, number):
                if row['kind'] == 'input':
                    matched = row.get('sha256') == case.get('input_sha256') and row.get('file') == case.get('source', {}).get('filename')
                    continue
                if not matched or row['kind'] != 'trace' or row.get('state_reason') != 'none':
                    continue
                if row.get('artifact') != metadata.artifact_sha256:
                    continue
                representative = row.get('representative')
                if representative == 0:
                    descriptor = 'p0'
                elif representative in producer.runtime.predicates:
                    descriptor = _memo(dataset, 'producer-descriptor', representative,
                        lambda: predicate_descriptor(producer.runtime.predicates[representative]))
                else:
                    continue
                branches = unpack_branches(row['hits'], row['branches'])
                if branches is None:
                    continue
                path = Path(producer.run) / 'feedback-capture' / 'states' / (row['state_sha256'] + '.brch')
                yield {'path': str(path), 'sha256': row['state_sha256'],
                       'artifact_sha256': row['artifact'], 'descriptor': descriptor,
                       'branches': branches, 'outcome': row, 'complete': True,
                       'capture_id': row.get('capture_id'),
                       'observation': context['observation']}
        except (OSError, ValueError, KeyError, TypeError):
            # A missing/partial producer is not an empty execution.
            continue

def _same_crash(dataset, case, capture):
    if case['domain'] == 'function':
        # Preparation authenticates committed frame + typed attempt-1 oracle.
        return capture.get('same_crash') if type(capture.get('same_crash')) is bool else None
    outcome = capture.get('outcome', {})
    if not isinstance(outcome, dict):
        return None
    oracle = outcome.get('oracle', outcome.get('concrete-oracle'))
    observed = outcome.get('outcome')
    if observed is None:
        observed = {'ok': 'normal', 'crash': 'crash'}.get(outcome.get('exit'))
    if oracle != CONCRETE_ORACLE:
        return None
    if observed == 'normal':
        return False
    reference = dataset.manifest.get('oracles', {}).get('concrete_reference')
    if (observed != 'crash' or type(reference) is not int
            or outcome.get('fault_valid', outcome.get('concrete-fault-valid')) is not True):
        return None
    address = outcome.get('fault_addr', outcome.get('fault-addr'))
    return address == reference if type(address) is int else None


def _cache_record(path, key):
    try:
        value = json.loads(path.read_text())
        if not isinstance(value, dict) or value.get('identity') != key:
            return None
        capture = value.get('capture')
        if not isinstance(capture, dict) or value.get('capture_digest') != _digest(capture):
            return None
        return capture
    except (OSError, ValueError, TypeError):
        return None


class _RepresentativePool:
    """An inverted index over ordered (visit, predicate-visible state, branch).

    Bit i is durable insertion position i. Unseen and truncated routes always
    remain eligible for full comparison. Index entries never prove an outcome.
    """

    def __init__(self, descriptors):
        self.descriptors = descriptors
        self.positions = {text: i for i, text in enumerate(descriptors)}
        self.size = 512 + sum(128 + len(d) for d in descriptors)
        self._indexed = 0
        self._slots = {}
        self._states = []
        self._levels = []
        self._environments = None

    def append(self, descriptor):
        self.positions[descriptor] = len(self.descriptors)
        self.descriptors.append(descriptor)
        self.size += 128 + len(descriptor)

    def learn(self, position, states):
        bit = 1 << position
        if self._indexed & bit or not states:
            return False
        # Limit the work and retained memory for unusually long or unique
        # traces. A short prefix can only rule out a definite mismatch.
        for hit, state in enumerate(states):
            if hit == 64 or self.size >= 4 * 1024 * 1024 or state.branch == 2:
                break
            key = (state.registers, state.stack, state.clamps,
                   state.observation_values, state.observation_status)
            slot = self._slots.get(key)
            if slot is None:
                slot = self._slots[key] = len(self._states)
                self._states.append(state)
                self._environments = None
                self.size += (1536 + len(state.stack) + 144 * len(state.clamps)
                              + 80 * len(state.observation_values))
            if hit == len(self._levels):
                self._levels.append({})
            masks = self._levels[hit].get(slot)
            if masks is None:
                masks = self._levels[hit][slot] = [0, 0]
                self.size += 256 + (position // 4)
            masks[state.branch] |= bit
        self._indexed |= bit
        return True

    def candidates(self, dataset, descriptor):
        count = len(self.descriptors)
        eligible = (1 << count) - 1
        if not self._states or count < 2:
            return eligible
        if descriptor == 'p0':
            predictions = [0] * len(self._states)
        else:
            if self._environments is None and not self._states[0].is_CWE805:
                self._environments = prepare_generic_environments(self._states)
            predictions = evaluate_cached_predicate(_descriptor(dataset, descriptor),
                                                    self._states, self._environments)
        # A trap reached before any mismatch must still be checked in the
        # original order. A later trap cannot revive an already excluded bit.
        traps = 0
        for level in self._levels:
            for slot, (zeros, ones) in level.items():
                branch = predictions[slot]
                if branch == 2:
                    traps |= eligible & (zeros | ones)
                else:
                    eligible &= ~(zeros if branch else ones)
            if not eligible:
                break
        # Always recheck the last witness, including on a total miss.
        return eligible | traps | (1 << (count - 1))


class _RepresentativeIndex:
    """Bounded session-owned records and routing hints, never verdicts."""

    def __init__(self):
        self._entries = OrderedDict()
        self._bytes = 0
        self._lock = Lock()

    def _put(self, path, value, size):
        with self._lock:
            previous = self._entries.pop(path, None)
            if previous:
                self._bytes -= previous[1]
            self._entries[path] = value, size
            self._bytes += size
            while self._bytes > 64 * 1024 * 1024:
                self._bytes -= self._entries.popitem(last=False)[1][1]

    def get(self, key):
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                return entry[0]
        return None

    def record(self, path, identity):
        found = self.get(path)
        if found is not None:
            # Caller-visible reports must never alias a later cache hit.
            return _copy_json(found)
        capture = _cache_record(path, identity)
        if capture is not None:
            self.remember_record(path, capture)
        return capture

    def remember_record(self, path, capture):
        branches = capture.get('branches')
        size = 3072 + (8 * len(branches) if isinstance(branches, list) else 0) + len(str(capture.get('descriptor', '')))
        runs = capture.get('branches_rle')
        if isinstance(runs, list):
            size += 128 * len(runs)
        self._put(path, _copy_json(capture), size)

    def remember_pool(self, path, pool):
        self._put(path, pool, pool.size)


class _EvaluationSession:
    """One search or tool session; mutable evidence stays operation-local."""

    def __init__(self, legacy_identity=None):
        self.legacy_identity = legacy_identity
        self._scope = ExitStack()
        self.workspaces = _Workspaces()
        self._source = self._inventory = None
        self._lease = Lock()
        self._pool = None
        self._workers = None
        self.index = _RepresentativeIndex()

    @contextmanager
    def validation(self, dataset, *, check=None, read_only=False):
        validate = dataset.read_validation if read_only else dataset.validation
        # An overlapping inspection gets independent read-only authority, not
        # a partially constructed snapshot or a lock held by its own caller.
        if type(dataset) is not PreparedDataset or (read_only and not self._lease.acquire(False)):
            with validate(check=check) as view:
                yield view
            return
        if not read_only:
            if check is None:
                self._lease.acquire()
            else:
                while not self._lease.acquire(timeout=0.05):
                    check()
        try:
            if check is not None:
                check()
            if self._source is not dataset or (not read_only and not self._inventory._full):
                self.workspaces.close()
                self._scope.close()
                self._source = self._inventory = None
                self.index = _RepresentativeIndex()
                self._inventory = self._scope.enter_context(validate(check=check))
                self._source = dataset
            with self._inventory._operation(self, read_only=read_only) as view:
                yield view
        finally:
            self._lease.release()

    def executor(self, workers):
        if self._workers != workers:
            if self._pool is not None:
                self._pool.shutdown()
                self.workspaces.close()
            self._pool = ThreadPoolExecutor(max_workers=workers)
            self._workers = workers
        return self._pool

    def close(self):
        with self._lease:
            if self._pool is not None:
                self._pool.shutdown()
                self._pool = self._workers = None
            self.workspaces.close()
            self._scope.close()
            self._source = self._inventory = None
            self.index = _RepresentativeIndex()


def _pool_descriptors(path, identity):
    """The durable index holds record references, never reusable verdicts."""
    try:
        value = json.loads(path.read_bytes())
        if (not isinstance(value, dict) or value.get('schema_version') != 1
                or value.get('identity') != identity):
            return []
        descriptors = value.get('descriptors')
        if (not isinstance(descriptors, list)
                or any(not isinstance(item, str) or not item for item in descriptors)
                or len(set(descriptors)) != len(descriptors)):
            return []
        return descriptors
    except (OSError, ValueError, TypeError):
        return []


class _ExecutionFailures:
    """Host-operation-local timeout keys, never outcomes or branch prefixes."""

    def __init__(self, capacity=4096):
        self._capacity = capacity
        self._keys = OrderedDict()
        self._lock = Lock()

    def __contains__(self, key):
        with self._lock:
            if key not in self._keys:
                return False
            self._keys.move_to_end(key)
            return True

    def add(self, key):
        with self._lock:
            self._keys[key] = None
            self._keys.move_to_end(key)
            if len(self._keys) > self._capacity:
                self._keys.popitem(last=False)


def _truncated_diagnostic(capture, descriptor, metadata, binding):
    """Only a completed private execution with the native BRCH limit marker."""
    outcome = capture.get('outcome')
    if (capture.get('complete') is not False
            or capture.get('reason') != 'cached snapshot capture truncated'
            or capture.get('descriptor') != descriptor
            or capture.get('artifact_sha256') != metadata.artifact_sha256
            or capture.get('observation') != binding
            or not isinstance(outcome, dict) or outcome.get('outcome') not in ('normal', 'crash')
            or outcome.get('oracle') != CONCRETE_ORACLE):
        return False
    try:
        _finding_stopped(capture)
    except ValueError:
        return False
    # PATCH_RLE_FD is independent of the truncated state stream. Never
    # expand long traces, admit a trap, or accept a firing neutral selector.
    allowed = (0,) if descriptor == 'p0' else (0, 1)
    branches = capture.get('branches')
    if isinstance(branches, list):
        return (bool(branches) and 'branches_rle' not in capture and 'total_hits' not in capture
                and all(type(b) is int and b in allowed for b in branches))
    runs, total = capture.get('branches_rle'), capture.get('total_hits')
    if (branches is not None or not isinstance(runs, list) or type(total) is not int or total <= 0):
        return False
    remaining = total
    for run in runs:
        if (not isinstance(run, list) or len(run) != 2 or type(run[0]) is not int
                or run[0] not in allowed or type(run[1]) is not int or not 0 < run[1] <= remaining):
            return False
        remaining -= run[1]
    return remaining == 0


def _unavailable(case, descriptor, reason='capture-unavailable'):
    return {'case_id': case['id'], 'domain': case['domain'], 'source': 'unavailable',
            'status': 'unavailable', 'reason': reason, 'branches': None,
            'descriptor': descriptor, 'offline_branches': None, 'first_divergence': None,
            'offline_reference': None}


def _warm_gap(case):
    return {**_unavailable(case, 'p0', 'warm-timeout'), 'capture': None, 'outcome': None}


def _case_result(dataset, case, candidate, descriptor, execute, root, base_identity,
                 metadata, producer, operation_check=None, execution_failures=None, *, warm_deadline=None, seed=None):
    if operation_check is not None:
        operation_check()
    base = _unavailable(case, descriptor)
    if candidate is not None and candidate.required_stack_bytes > metadata.stack_bytes:
        return {**base, 'reason': 'candidate-stack-unavailable'}
    concrete = case['domain'] == 'system'
    session = getattr(dataset, '_evaluation_session', None)
    index = session.index if session is not None else None
    if concrete:
        pool_identity = {'context': root.name, 'input': case.get('input_sha256'), 'case': case['id'],
                         'input_path': case.get('input_path'),
                         'case_observation': case.get('observation'), 'source': case.get('source')}
        identity = {**pool_identity, 'descriptor': descriptor}
        record_path = root / (_digest(identity) + '.json')
        pool_key = _digest(pool_identity)
        pool_path = root / (pool_key + '.representatives.json')
    # Read-only callers must not create a directory or lock, even on a cold cache.
    # A leased session owns its cache and schedules each case exactly once.
    # Independent public evaluations still serialize competing cache writers.
    lock = (_lock(root / (pool_key + '.lock'), operation_check=operation_check)
            if execute and concrete and session is None else nullcontext())
    read_record = index.record if index is not None else _cache_record

    def lookup(path, key):
        record = read_record(path, key)
        if record is None and seed is not None and key['descriptor'] == 'p0':
            return read_record(seed / path.name, key)
        return record

    with lock:
        if operation_check is not None:
            operation_check()
        own = lookup(record_path, identity) if concrete else None
        if own and own.get('complete') is False and _truncated_diagnostic(
                own, descriptor, metadata, dataset.observation_binding()):
            return {**base, 'source': 'cache', 'reason': 'capture-truncated',
                    'branches': own.get('branches'), 'outcome': own['outcome'], 'capture': own}
        routes = None
        position = None
        deferred = False

        def pooled(mask):
            nonlocal position, deferred
            previous = -1
            while mask:
                if operation_check is not None:
                    operation_check()
                bit = mask & -mask
                mask ^= bit
                position = bit.bit_length() - 1
                if position != previous + 1:
                    deferred = True
                previous = position
                representative = routes.descriptors[position]
                if representative in (descriptor, 'p0'):
                    continue
                key = {**pool_identity, 'descriptor': representative}
                path = root / (_digest(key) + '.json')
                capture = read_record(path, key)
                if capture is not None and capture.get('complete') is True:
                    yield capture, 'cache'

        def captures():
            # Function cases have no concrete worker or durable concrete pool.
            nonlocal routes
            if not concrete:
                if case.get('capture'):
                    yield case['capture'], 'offline'
                return
            if own:
                yield own, 'cache'
            # Only a matched v1 journal can reconstruct the opaque old context
            # digest. Do not guess a binding for orphaned cache files.
            if session is not None and session.legacy_identity is not None:
                def legacy_digest():
                    old = _legacy_context(base_identity, session.legacy_identity)
                    return _digest(old) if old is not None else None
                old_context = _memo(dataset, 'legacy-execution-digest', None, legacy_digest)
                if old_context is not None:
                    old_pool = {**pool_identity, 'context': old_context}
                    old_pool.pop('input_path')
                    old_root = root.parent / _digest(dataset.dataset_id)
                    old_path = old_root / (_digest(old_pool) + '.representatives.json')
                    for text in dict.fromkeys((descriptor, 'p0', *_pool_descriptors(old_path, old_pool))):
                        key = {**old_pool, 'descriptor': text}
                        saved = read_record(old_root / (_digest(key) + '.json'), key)
                        if saved:
                            yield saved, 'cache'
            if case.get('capture'):
                yield case['capture'], 'cache'
            for capture in _external_captures(dataset, case, producer, metadata):
                yield capture, 'cache'
            if descriptor != 'p0':
                neutral_identity = {**pool_identity, 'descriptor': 'p0'}
                neutral = lookup(root / (_digest(neutral_identity) + '.json'), neutral_identity)
                if neutral and neutral.get('complete') is True:
                    yield neutral, 'cache'
            routes = index.get(pool_path) if index is not None else None
            if routes is None:
                routes = _RepresentativePool(_pool_descriptors(pool_path, pool_identity))
            yield from pooled(routes.candidates(dataset, descriptor))
            if deferred:
                # A corrupt or excluded tail cannot stand in for a witness.
                yield from pooled((1 << len(routes.descriptors)) - 1)

        for capture, source in captures():
            if operation_check is not None:
                operation_check()
            try:
                snapshots = _validated_snapshots(dataset, capture, metadata)
                if (candidate is not None and candidate.required_stack_bytes and not isinstance(dataset, PreparedDataset)
                        and any(len(s.stack) < candidate.required_stack_bytes for s in snapshots)):
                    raise ValueError('candidate-stack-unavailable')
                actual = capture['branches']
                if _borrow_vector(capture['descriptor'], snapshots, dataset) != actual:
                    raise ValueError('representative-evaluator-mismatch')
                if (index is not None and position is not None
                        and routes.learn(position, snapshots)):
                    index.remember_pool(pool_path, routes)
                branches = (actual.copy() if descriptor == capture['descriptor']
                            else _vector(descriptor, snapshots, dataset=dataset))
                deferred = False
                base['offline_branches'] = branches
                base['offline_reference'] = capture
                divergence = _first_divergence(branches, actual)
                base['first_divergence'] = divergence
                if divergence is not None:
                    # The matching prefix reaches this trap on an authenticated
                    # representative. Later old states after a different branch
                    # are predictions only. Neither path borrows its outcome.
                    if any(branches[i] == 2 for i in range(divergence + 1)):
                        return {**base, 'source': 'offline', 'reason': 'predicate-trap'}
                    base['reason'] = 'branch-divergence'
                    continue
                base['reuse'] = ('exact-descriptor' if descriptor == capture['descriptor']
                                 else 'full-vector-equivalent')
                if 2 in branches:
                    return {**base, 'source': source, 'branches': branches,
                            'reason': 'predicate-trap', 'outcome': capture.get('outcome'), 'capture': capture}
                same = _same_crash(dataset, case, capture)
                return {**base, 'source': source, 'status': 'reject_same_crash' if same is True else ('not_rejected' if same is False else 'unavailable'),
                        'reason': 'same-crash' if same is True else ('observed-not-same-crash' if same is False else 'oracle-unavailable'),
                        'branches': actual, 'outcome': capture.get('outcome'), 'capture': capture}
            except (OSError, ValueError, KeyError, TypeError) as error:
                base['reason'] = _reason(error)
        if case['domain'] != 'system' or not execute:
            return base
        if operation_check is not None:
            operation_check()
        failure_key = _digest({'identity': identity, 'dataset': dataset.dataset_id, 'case': case,
                               'root': str(dataset.root), 'metadata': vars(metadata)})
        if execution_failures is not None and failure_key in execution_failures:
            return {**base, 'reason': 'timeout', 'ignored': True,
                    'timeout_memoized': True, 'branches': None, 'capture': None}
        if warm_deadline is not None and time.monotonic() >= warm_deadline:
            return _warm_gap(case)
        try:
            capture = execute_capture(dataset, case, descriptor, root / 'states')
            # Save actual executions even when BRCH is unavailable. Such entries
            # are diagnostic only and never become reusable branch evidence.
            _atomic(record_path, {'identity': identity, 'capture': capture,
                                  'capture_digest': _digest(capture)})
            if index is not None:
                index.remember_record(record_path, capture)
                if descriptor in routes.positions:
                    # Replacing a corrupt/partial record invalidates its route.
                    routes = _RepresentativePool(routes.descriptors)
                    index.remember_pool(pool_path, routes)
            base.update(source='executed', reuse='fresh', branches=capture.get('branches'),
                        outcome=capture.get('outcome'), capture=capture)
            snapshots = _validated_snapshots(dataset, capture, metadata)
            if capture['descriptor'] != descriptor:
                raise ExecutionUnavailable('candidate-descriptor-mismatch')
            if _borrow_vector(descriptor, snapshots, dataset) != capture['branches']:
                raise ExecutionUnavailable('candidate-evaluator-mismatch')
            if 2 in capture['branches']:
                return {**base, 'reason': 'predicate-trap'}
            same = _same_crash(dataset, case, capture)
            if same is not None and descriptor != 'p0':
                if descriptor not in routes.positions:
                    _atomic(pool_path, {'schema_version': 1, 'identity': pool_identity,
                                        'descriptors': [*routes.descriptors, descriptor]})
                    routes.append(descriptor)
                if index is not None:
                    routes.learn(routes.positions[descriptor], snapshots)
                    index.remember_pool(pool_path, routes)
            return {**base, 'source': 'executed', 'branches': capture['branches'],
                    'status': 'reject_same_crash' if same is True else ('not_rejected' if same is False else 'unavailable'),
                    'reason': 'same-crash' if same is True else ('observed-not-same-crash' if same is False else 'oracle-unavailable'),
                    'outcome': capture['outcome'], 'capture': capture}
        except (OSError, ValueError, ExecutionUnavailable, KeyError) as error:
            reason = _reason(error)
            if isinstance(error, ExecutionUnavailable) and reason == 'timeout':
                if execution_failures is not None:
                    execution_failures.add(failure_key)
                return {**base, 'reason': reason, 'ignored': True,
                        'branches': None, 'capture': None, 'outcome': None}
            return {**base, 'reason': reason,
                    **({'ignored': True} if isinstance(error, ExecutionUnavailable)
                       and reason == 'unsupported-external-state' else {})}


def _replay_evaluate(dataset, candidate, *, case_ids, socket_path, operation_check=None):
    from . import replay
    function_ids = {case['id'] for case in _case_rows(dataset, 'function')}
    if case_ids is not None and any(case not in function_ids for case in case_ids):
        raise ValueError('live replay selects only function cases')
    result = replay.evaluate_replay(dataset, candidate, socket_path=socket_path,
                                    operation_check=operation_check)
    if case_ids is not None:
        selected = set(case_ids)
        result['cases'] = [item for item in result['cases'] if item['case_id'] in selected]
        counts = {status: sum(item['status'] == status for item in result['cases'])
                  for status in ('reject_predicate_trap', 'reject_same_crash', 'not_rejected', 'unavailable')}
        result['status'] = ('reject_predicate_trap' if counts['reject_predicate_trap'] else
                            'reject_same_crash' if counts['reject_same_crash'] else
                            'unavailable' if not result['cases']
                            else 'not_rejected')
        result['summary'] = {'total': len(result['cases']), **counts}
    result.update(dataset_id=dataset.dataset_id,
                  candidate_id=_digest({'dataset': dataset.dataset_id,
                                        'descriptor': candidate.descriptor,
                                        'replay': result['replay']}),
                  predicate=candidate.expression, descriptor=candidate.descriptor,
                  verified=False)
    return result


def _copy_capture(capture):
    # Only called for authenticated records: a branch is always an integer.
    return {key: value.copy() if key == 'branches' and isinstance(value, list) else _copy_json(value)
            for key, value in capture.items()}


def _detach_capture(item, capture, owned):
    """Replace all aliases of a borrowed capture in an outgoing case record."""
    for record in (item, item.get('neutral_baseline')):
        if not record:
            continue
        if record.get('capture') is capture:
            record['capture'] = owned
            for key in ('branches', 'outcome'):
                if key in record and record[key] is capture.get(key):
                    record[key] = owned.get(key)
        if record.get('offline_reference') is capture:
            record['offline_reference'] = owned


class _WarmBudget:
    def __init__(self, timeout):
        if timeout is not None and (type(timeout) not in (float, int)
                                    or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError('warm timeout must be positive finite seconds')
        self.started = time.monotonic()
        self.timeout = timeout
        self.deadline = None if timeout is None else self.started + timeout

    @staticmethod
    def order(cases, poc):
        def priority(index):
            case = cases[index]
            if poc is not None and case['id'] == poc['id']:
                return 0
            original = case.get('observation') or {}
            return 1 if original.get('exit') == 'ok' or original.get('outcome') == 'normal' else 2
        return sorted(range(len(cases)), key=priority)

    def summary(self, results, poc, functions):
        skipped = Counter(row['report']['original_baseline']['outcome'] for row in results
                          if row['reason'] == 'warm-timeout')
        count = sum(skipped.values())
        return {'timeout_seconds': self.timeout or 0.0, 'elapsed_seconds': time.monotonic() - self.started,
                'timed_out': bool(count), 'completed_cases': len(results) - count,
                'unstarted_cases': count, 'unstarted_by_outcome': dict(skipped),
                'poc_case_id': poc['id'] if poc is not None else None, 'function_cases': functions}


def _evaluate(dataset, candidate, descriptor, *, case_ids, workers, execute, cache_dir,
              replay_socket=None, include_poc=True, operation_check=None,
              execution_failures=None, journaled=False, _encoded=None, warm=None):
    """Evaluate one candidate inside the caller's active validation scope.

    ``replay_socket`` selects the trusted live host bridge for **function**
    cases.  It is a host-side option only: neither the model nor a public patch
    entry can name a socket.  Concrete ``system`` cases keep their existing
    capture/cache/execution path and never use the live mutation snapshot.
    ``execute=False`` suppresses both concrete execution and socket access.
    Function observations without a retained native plan stay offline even
    when the host enables replay.
    """
    if operation_check is not None:
        operation_check()
    if dataset.patch_format not in ('ERM generic', 'ERM CWE-805'):
        raise ValueError('only ERM generic and ERM CWE-805 evaluation is supported')
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError('workers must be in 1..32')
    # Public entry points hold a validation scope until all worker threads settle.
    from .poc import poc_case
    original_poc = poc_case(dataset) if include_poc else None
    prepared = _case_rows(dataset, 'system' if warm is not None else 'all')
    deadline = warm.deadline if warm is not None else None
    if case_ids is None:
        cases = prepared
    else:
        by_id = {case['id']: case for case in prepared}
        if original_poc is not None:
            by_id.setdefault(original_poc['id'], original_poc)
        if any(case_id not in by_id for case_id in case_ids):
            raise ValueError('unknown scoped case id')
        if len(set(case_ids)) != len(case_ids):
            raise ValueError('duplicate case ids')
        cases = [by_id[case_id] for case_id in case_ids]
    if (original_poc is not None
            and not any(case.get('input_sha256') == original_poc['input_sha256']
                        for case in cases if case['domain'] == 'system')):
        cases = [*cases, original_poc]
    # Offline is an API guarantee, even if a trusted context has an endpoint.
    if not execute:
        replay_socket = None
    if replay_socket is not None and candidate is None:
        raise ValueError('live replay requires a candidate predicate, not --warm')
    live_cases = []
    if replay_socket is not None:
        live_cases = [c for c in cases if c['domain'] == 'function']
        from . import replay
        # Requesting a bridge for a dataset without a frozen mutation run must
        # not silently degrade to concrete-only evaluation.
        replay.dataset_socket(dataset)
    # A dataset with a mutation run can still retain zero useful cases.  The
    # bridge then has nothing to evaluate, and concrete cases take their normal
    # path instead of failing the whole candidate.
    if replay_socket is not None and live_cases:
        retained_ids = {case['id'] for case in replay._retained_cases(dataset)}
        live_cases = [case for case in live_cases if case['id'] in retained_ids]
    use_replay = replay_socket is not None and bool(live_cases)
    cache_base = Path(cache_dir) if cache_dir is not None else Path.home() / '.cache' / 'taosc-llm'
    base_identity = _execution_context(dataset)
    root, seed = _concrete_cache(dataset, cache_base, base_identity)
    if execute:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if getattr(dataset, '_evaluation_session', None) is not None:
        object.__setattr__(dataset, '_state_directory', root.resolve() / 'states')
        if seed is not None:
            object.__setattr__(dataset, '_warm_state_directory', seed.resolve() / 'states')
    if execution_failures is None:
        execution_failures = _memo(dataset, 'execution-failures', None, _ExecutionFailures)
    metadata = _capture_metadata(dataset)
    producer = (_producer_metadata(dataset, base_identity['runtime'])
                if any(case['domain'] == 'system'
                       and type(case.get('source', {}).get('case_id')) is int
                       for case in cases) else None)
    def neutral_baseline(case):
        # Finish the p0 operation before taking the candidate lock. Equal keys
        # (warming/neutral candidates) must never recursively acquire flock.
        return _case_result(dataset, case, None, 'p0', execute, root,
                            base_identity, metadata, producer, operation_check, execution_failures,
                            warm_deadline=deadline, seed=seed)

    def evaluate(case):
        if operation_check is not None:
            operation_check()
        neutral = neutral_baseline(case)
        item = (dict(live[case['id']]) if case['id'] in live else
                neutral.copy() if descriptor == 'p0' else
                _case_result(dataset, case, candidate, descriptor, execute, root,
                             base_identity, metadata, producer, operation_check, execution_failures, seed=seed))
        item['neutral_baseline'] = neutral
        return item
    live = {}
    replay_result = None
    if use_replay:
        replay_result = _replay_evaluate(dataset, candidate,
                                         case_ids=sorted(c['id'] for c in live_cases),
                                         socket_path=replay_socket,
                                         operation_check=operation_check)
        live = {item['case_id']: item for item in replay_result['cases']}
    # Schedule by priority only during warm-up. Each result retains its
    # original index; an expired budget stops admission, never an active child.
    order = range(len(cases)) if warm is None else warm.order(cases, original_poc)
    results = [None] * len(cases)
    if workers == 1:
        for index in order:
            if deadline is not None and time.monotonic() >= deadline:
                break
            results[index] = evaluate(cases[index])
    else:
        session = getattr(dataset, '_evaluation_session', None)
        executor = (nullcontext(session.executor(workers)) if session is not None
                    else ThreadPoolExecutor(max_workers=workers))
        with executor as pool:
            pending = {}
            limit = workers if deadline is not None else 2 * workers
            position = 0
            try:
                while pending or position < len(order):
                    while position < len(order) and len(pending) < limit:
                        if operation_check is not None:
                            operation_check()
                        if deadline is not None and time.monotonic() >= deadline:
                            position = len(order)
                            break
                        index = order[position]
                        pending[pool.submit(evaluate, cases[index])] = index
                        position += 1
                    if not pending:
                        break
                    if operation_check is not None:
                        operation_check()
                        done, _ = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                    else:
                        done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        results[pending.pop(future)] = future.result()
            except BaseException:
                for future in pending:
                    future.cancel()
                wait(pending)
                raise
    from .evidence import _project_case, summarize_quality, summarize_reports
    checked_arrays = set()
    for index, (case, item) in enumerate(zip(cases, results)):
        if item is None and deadline is not None:
            neutral = _warm_gap(case)
            results[index] = item = {**neutral, 'neutral_baseline': neutral}
        if operation_check is not None:
            operation_check()
        from .cases import _original_case
        report_case = _original_case(dataset, case, cache_base)
        item['report'] = _project_case(dataset, report_case, item, metadata=metadata, descriptor=descriptor)
        captured = case.get('capture')
        if not journaled and captured is not None and id(captured) in getattr(dataset, '_prepared_states', ()):
            records = (item, item['neutral_baseline'])
            if any(row.get('offline_reference') is captured or row.get('capture') is captured for row in records):
                owned = _copy_capture(captured)
                _detach_capture(item, captured, owned)
                # Only predictions and the validated copy held by this report
                # have proved integer elements. Never trust caller-owned lists.
                if isinstance(owned.get('branches'), list) and len(owned['branches']) >= 256:
                    checked_arrays.add(id(owned['branches']))
                    for row in records:
                        if row.get('offline_reference') is owned:
                            checked_arrays.add(id(row['offline_branches']))
    from .collection_metrics import candidate_admission
    admission = candidate_admission({'cases': results})
    trap_cases = set(admission['trap_cases'])
    for item in results:
        if item['case_id'] in trap_cases:
            item['status'] = 'reject_predicate_trap'
    counts = {status: sum(c['status'] == status for c in results)
              for status in ('reject_predicate_trap', 'reject_same_crash', 'not_rejected', 'unavailable')}
    # Ordinary gaps remain nonrejecting. A known predicate trap is a hard
    # rejection independent of target outcomes, controls or repair ownership.
    status = ('reject_predicate_trap' if trap_cases else
              'reject_same_crash' if counts['reject_same_crash'] else
              'unavailable' if not results else 'not_rejected')
    result = {'dataset_id': dataset.dataset_id, 'observation': dataset.observation_binding(), 'candidate_id': _digest({'base': base_identity, 'descriptor': descriptor}),
              'predicate': candidate.expression if candidate is not None else None,
              'descriptor': descriptor, 'status': status, 'verified': False,
              'cases': results, 'summary': {'total': len(results), **counts},
              'admission': admission,
              'evaluation_mode': 'host' if execute else 'offline',
              'quality': summarize_quality(item['report'] for item in results),
              'report_summary': summarize_reports(item['report'] for item in results)}
    if warm is not None:
        result['warm_input_sha256'] = _warm_input_digest(root.name, prepared)
        result['warm_budget'] = warm.summary(results, original_poc, len(_case_rows(dataset, 'function')))
        if not result['warm_budget']['completed_cases']:
            result['status'] = 'unavailable'
    result.update(scope_fields(dataset))
    if 'generation_exclusions' in dataset.manifest:
        result['generation_exclusions'] = dict(dataset.manifest['generation_exclusions'])
    if replay_result is not None:
        result['replay'] = replay_result['replay']
        result['candidate_id'] = _digest({'base': base_identity,
                                          'descriptor': descriptor,
                                          'replay': replay_result['replay']})
    if journaled:
        # The journal hashes the definitive report after capture relocation.
        return result
    save_result = warm is None and execute and getattr(dataset, '_inventory', None) is None
    if _encoded is not None or save_result:
        encoded = finalize_report(result, _checked_arrays=checked_arrays)
        if _encoded is not None:
            _encoded(encoded)
        if save_result:
            _atomic(root / (result['result_id'] + '.result.json'), encoded.data)
    else:
        data = EncodedReport.encode(result, _checked_arrays=checked_arrays).data
        result['result_id'] = hashlib.sha256(data).hexdigest()
    return result


def evaluate_dataset(dataset, predicate: str, *, case_ids: list[str] | None = None,
                     workers: int = 1, execute: bool = True, cache_dir: Path | None = None,
                     replay_socket=None, include_poc: bool = True,
                     operation_check=None, _encoded=None) -> dict:
    """Evaluate a family predicate; ``replay_socket`` is trusted host input.

    It is never serialized into a model tool argument or a public patch entry.
    The frozen original POC participates by default, even when absent from the
    prepared system population or an explicit selection. ``include_poc`` is a
    trusted host-only control; no caller-defined cases or inputs are accepted.
    """
    if isinstance(dataset, (str, Path)):
        dataset = load_dataset(Path(dataset))
    scope = (dataset.validation() if operation_check is None
             else dataset.validation(check=operation_check))
    with scope as validated:
        candidate = parse_candidate(validated.patch_format, predicate,
                                    observation_count=validated.observation_binding()["count"])
        return _evaluate(validated, candidate, candidate.descriptor, case_ids=case_ids,
                         workers=workers, execute=execute, cache_dir=cache_dir,
                         replay_socket=replay_socket, include_poc=include_poc,
                         operation_check=operation_check, _encoded=_encoded)


def warm_dataset(dataset, *, workers: int = 1, cache_dir: Path | None = None,
                 timeout: float | None = None) -> dict:
    """Warm neutral p0, draining admitted executions after the optional soft cutoff."""
    budget = _WarmBudget(timeout)
    if isinstance(dataset, (str, Path)):
        dataset = load_dataset(Path(dataset))
    with closing(_EvaluationSession()) as session, session.validation(dataset) as validated:
        return _evaluate(validated, None, 'p0', case_ids=None, workers=workers,
                         execute=True, cache_dir=cache_dir, warm=budget)
