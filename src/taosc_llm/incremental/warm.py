"""Opt-in committed evidence warming; no producer or mutation scheduler ownership."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import threading
import time

import sbsv

from binradar import binradar_baseline as baseline
from binradar import binradar_evidence as evidence
from binradar import binradar_feedback as feedback
from binradar import binradar_verifier as verifier
from binradar import concrete_stream as concrete
from binradar.binradar_capture import decompress_capture_bytes, read_compressed_capture
from binradar.gpe_evaluation import (
    BranchLog, Case, Evaluator, NEUTRAL, Oracle, Outcome, Selection, _identity, system_oracle,
)
from binradar.gpe_generation import _run_binding
from binradar.gpe_replay import GPEReplayClient

from .store import EvidencePool


def _version(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def _outcome(outcome: Outcome | None) -> dict | None:
    return asdict(outcome) if outcome is not None else None


def _operational_error(error: BaseException) -> bool:
    """Do not mistake wrapped I/O, SQLite or metadata reads for producer drift."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, (OSError, sqlite3.Error, json.JSONDecodeError)):
            return True
        error = error.__cause__ or error.__context__
    return False


class WarmRunner:
    """Consume one producer delta and maintain at most ``workers`` owned futures.

    Only the calling thread touches the pool. Each execution thread owns its C
    evaluator and its caches. Interrupted work is recovered explicitly through
    EvidencePool.resume_pending(), never by silently retrying completed gaps.
    """

    def __init__(self, pool: EvidencePool, concrete_run: Path, *, workers=4,
                 timeout=60, memory_mb=6144, oracle=Oracle(), priority_ids=(), deadline=None,
                 execution_deadline=None, soft_deadline=None, execution_policy=None, frozen_view=None):
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError('warm admission deadline must be finite')
        if execution_deadline is not None and not math.isfinite(execution_deadline):
            raise ValueError('warm execution deadline must be finite')
        if soft_deadline is not None and not math.isfinite(soft_deadline):
            raise ValueError('warm soft deadline must be finite')
        self.deadline = deadline
        self.soft_deadline = soft_deadline
        self.execution_policy = pool.evaluation_policy(execution_policy)
        self.execution_deadline = execution_deadline
        if type(workers) is not int or workers <= 0:
            raise ValueError('workers must be a positive integer')
        Evaluator._limits(timeout, memory_mb)
        if oracle.kind not in ('normal', 'signal'):
            raise ValueError('SYSTEM warming requires an explicit native oracle')
        pool.assert_valid()
        self.pool = pool
        self.concrete_run = Path(concrete_run).resolve(strict=True)
        self.frozen_view = pool.frozen_view
        if frozen_view is not None:
            from .store import _load_frozen_view
            supplied = _load_frozen_view(frozen_view, pool.root)
            if self.frozen_view is None or supplied.binding != self.frozen_view.binding:
                raise ValueError('warm frozen view differs from evidence pool')
        if self.frozen_view is not None and self.concrete_run != self.frozen_view.run:
            raise ValueError('warm concrete source differs from frozen view')
        self._frozen_admitted = False
        if self.frozen_view is not None:
            self._active_lock = threading.Lock()
            self._active_workers = 0
            self._active_seconds = 0.0
        self.workers, self.timeout, self.memory_mb = workers, timeout, memory_mb
        self.oracle = system_oracle(pool.generation, oracle)
        self.priority_ids = tuple(priority_ids)
        self._next_label = 'normal'
        self._local = threading.local()
        self._evaluators = []
        self._futures = {}
        self._closed = False
        self._cutoff_reason = None
        self._executor = None
        self._reader = None
        self._counts = dict(pool._connection.execute(
            "SELECT state,COUNT(*) FROM cases WHERE domain='SYSTEM' GROUP BY state"))
        counts = pool.counts()
        self.targets, self.normals = counts['targets'], counts['normals']
        self._legacy = False
        self._representative_id = pool.metadata('concrete_representative_id')
        saved_run = pool.metadata('concrete_run')
        if saved_run is not None and saved_run != str(self.concrete_run):
            raise ValueError('pool belongs to another concrete source path')
        try:
            self._restore_reader()
        except concrete.ConcreteError as exc:
            if not _operational_error(exc):
                pool.invalidate(str(exc))
            raise
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='gpe-warm')

    def _restore_reader(self):
        # Ordinary startup needs counts only. Historical original rows are read
        # solely to restore an admitted streaming cursor (also after a failed write).
        self._legacy = False
        if self.frozen_view is not None:
            self.frozen_view.validate(verify_inputs=False)
            saved = self.pool.metadata('frozen_inputs')
            number = sum(self._counts.values())
            if saved is not None:
                if saved != self.frozen_view.binding or number != self.frozen_view.summary['offered_count']:
                    raise concrete.ConcreteError('saved frozen SYSTEM inventory differs from selected view')
                self._frozen_admitted = True
            elif number:
                raise concrete.ConcreteError('frozen warm restore lacks selected inventory binding')
            return
        reader = concrete.ConcreteReader(self.concrete_run)
        boundary = self.pool.metadata('concrete_boundary')
        if boundary is not None:
            self._legacy = boundary.get('kind') == 'completed-source'
            if self._legacy:
                self._check_legacy()
            else:
                rows = [json.loads(row[0])['producer_row'] for row in self.pool._connection.execute(
                    "SELECT original_json FROM cases WHERE domain='SYSTEM' ORDER BY position,case_id")]
                reader = concrete.ConcreteReader.from_snapshot(self.concrete_run, {
                    'schema_version': 1, 'identity': self.pool.metadata('concrete_identity'),
                    'boundary': boundary, 'rows': rows,
                })
        self._reader = reader

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _check_source(self, source: dict) -> None:
        if source != self.pool.generation.manifest['run']:
            error = (concrete.ConcreteError if self.pool.metadata('concrete_boundary') is not None
                     else ValueError)
            raise error('concrete source/run differs from execution generation')

    def _check_legacy(self):
        if _version(self.concrete_run / 'minimizer.sbsv') != self.pool.metadata('concrete_legacy_version'):
            raise concrete.ConcreteError('completed concrete manifest changed after admission')
        source, _ = _run_binding(self.concrete_run)
        self._check_source(source)

    def _require_open(self):
        if self._closed:
            raise ValueError('warm runner is closed')
        self.pool.assert_valid()

    def ingest(self) -> list[str]:
        """Admit only published rows, atomically with their small cursor metadata."""
        self._require_open()
        try:
            if self.frozen_view is not None:
                if self._frozen_admitted:
                    return []
                view = self.frozen_view
                view.validate(verify_inputs=False)
                self._check_source(view.run_binding)
                rows, identity, boundary = view.rows, view.identity, view.boundary
            else:
                if self._reader is None:
                    self._restore_reader()
                if self._legacy:
                    # Completed legacy runs are immutable and admitted once.
                    self._check_legacy()
                    return []
                rows = self._reader.poll()
                identity, boundary = self._reader.identity, self._reader.boundary
                if boundary is None:
                    # Only a strict terminal trailer authorizes legacy admission.
                    manifest = self.concrete_run / 'minimizer.sbsv'
                    if not manifest.is_file():
                        return []
                    with manifest.open('rb') as stream:
                        stream.seek(max(0, manifest.stat().st_size - 4096))
                        tail = stream.read().splitlines(keepends=True)
                    if not tail or concrete._TERMINAL.fullmatch(tail[-1].decode('utf-8')) is None:
                        return []
                    source, boundary = _run_binding(self.concrete_run)
                    self._check_source(source)
                    identity = source['identity']
                    rows, reason = concrete.completed_rows(
                        self.concrete_run, int(identity['patch_location'], 16), check_inputs=True)
                    boundary = {**boundary, 'terminal_reason': reason}
                    self._legacy = True
                else:
                    self._check_source({'run_id': boundary['run_id'], 'identity': identity,
                                        'execution': boundary.get('execution')})
            previous = self.pool.metadata('concrete_boundary')
            # Publication timestamps do not advance the authenticated prefix or
            # its terminal evidence. Do not open an empty ingest transaction.
            if (previous is not None and not rows
                    and {key: value for key, value in boundary.items() if key != 'published_at'}
                    == {key: value for key, value in previous.items() if key != 'published_at'}):
                return []
            target = self.pool.metadata('concrete_target_fault')
            representative_id = (f'system:{self.frozen_view.representative_id}'
                                 if self.frozen_view is not None else self._representative_id)
            # Original IDs and payload identities are independent. Duplicate PoC
            # bytes remain obligations, but only the authenticated ID represents it.
            for row in rows:
                if row['sha256'] == identity['poc']['sha256']:
                    fault = verifier.concrete_fault_addr_from_row(row['original'])
                    if not fault or target is not None and target != fault:
                        raise concrete.ConcreteError('representative lacks a consistent concrete target')
                    target = fault
                    if representative_id is None:
                        representative_id = f"system:{row['id']}"
            if rows and target is None:
                raise concrete.ConcreteError('committed source lacks its representative target')
            entries = []
            position = sum(self._counts.values())
            for ordinal, row in enumerate(rows, position):
                if self.frozen_view is not None:
                    self.frozen_view.validate_row(row)
                fault = verifier.concrete_fault_addr_from_row(row['original'])
                classification = ('normal' if row['original']['exit'] == 'ok' else
                                  'target_crash' if fault == target else 'other_crash')
                producer_row = {**row, 'path': row['path'].name,
                                'input_version': row['input_version'] if self.frozen_view is not None
                                                 else _version(row['path'])}
                case = self.pool.evaluator.system_case(
                    row['path'], oracle=self.oracle, timeout=self.timeout, memory_mb=self.memory_mb,
                    admitted_sha256=row['sha256'])
                entries.append({'case_id': f"system:{row['id']}", 'case': case,
                                'original': {'producer_row': producer_row,
                                             'classification': classification, 'fault': fault,
                                             'oracle': row['original']['concrete-oracle']},
                                'order': ordinal,
                                'representative': f"system:{row['id']}" == representative_id})
            inserted = self.pool.admit_cases(entries, metadata={
                'concrete_identity': identity, 'concrete_boundary': boundary,
                'concrete_run': str(self.concrete_run), 'concrete_target_fault': target,
                'concrete_representative_id': representative_id,
                'concrete_legacy_version': _version(self.concrete_run / 'minimizer.sbsv')
                if self._legacy else None,
                **({'frozen_inputs': self.frozen_view.binding,
                    'frozen_view': self.frozen_view.reference(self.pool.root),
                    'input_supply_closed': True} if self.frozen_view is not None else {}),
            })
            self._frozen_admitted = self.frozen_view is not None
            self._representative_id = representative_id
            self._counts['pending'] = self._counts.get('pending', 0) + len(inserted)
            return inserted
        except BaseException as exc:
            # poll() and its admission parser may already have advanced. Rebuild
            # from the durable cursor on retry, including poisoned reader errors.
            self._reader = None
            self._legacy = False
            if isinstance(exc, concrete.ConcreteError) and not _operational_error(exc):
                self.pool.invalidate(str(exc))
            raise

    def _timed_execute(self, entry):
        # Union of worker intervals: exclude queueing, idle polling and time
        # spent searching after the SYSTEM backlog has drained.
        with self._active_lock:
            if not self._active_workers:
                self._active_since = time.monotonic()
            self._active_workers += 1
        try:
            return self._execute(entry)
        finally:
            with self._active_lock:
                self._active_workers -= 1
                if not self._active_workers:
                    self._active_seconds += time.monotonic() - self._active_since

    def _execute(self, entry):
        classification = entry.original['classification']
        if classification == 'other_crash':
            return 'unavailable', 'original-other-crash', {
                'alignment': 'diagnostic-only', 'outcome': None,
                'reason': 'original-other-crash', 'verified': False,
            }, None
        engine = getattr(self._local, 'evaluator', None)
        if engine is None:
            engine = self._local.evaluator = Evaluator(self.pool.generation, cache_bytes=0,
                execution_deadline=lambda: self.execution_deadline,
                **({'execution_policy': self.execution_policy} if self.execution_policy is not None else {}))
            self._evaluators.append(engine)
        actual = Selection(NEUTRAL, id=0)
        result = engine.evaluate(entry.case, actual)
        record = result.recording
        log = record.branch_log if record is not None else None
        observed = record.outcome if record is not None else result.outcome
        qasan = entry.case.oracle.kind == 'qasan-normal'
        neutral = {'alignment': 'normal' if classification == 'normal' else 'crash-outcome-only',
                   'cross_engine_fault_identity': 'same-engine' if qasan else 'not-established',
                   'outcome': _outcome(observed), 'oracle': asdict(entry.case.oracle),
                   'capture_available': record is not None and record.capture is not None,
                   'branches_complete': log is not None and log.complete,
                   'branch_count': len(log.branches) if log is not None else None,
                   'completed': record is not None and record.completed,
                   'observed_trap': log is not None and 2 in log.branches,
                   'reason': result.reason, 'verified': False}
        reason = result.reason
        state = 'unavailable'
        if record is not None:
            if (record.completed and observed is not None and record.gap is None
                    and result.verdict in ('pass', 'fail')):
                expected = 'normal' if classification == 'normal' else 'signal'
                if qasan:
                    expected = 'qasan-normal' if classification == 'normal' else 'qasan-crash'
                if observed.kind != expected:
                    reason = 'neutral-outcome-category-drift'
                elif qasan and classification == 'target_crash' and observed.value != entry.original['fault']:
                    reason = 'neutral-fault-identity-drift'
                elif log is not None and not log.branches:
                    reason = 'neutral-site-miss'
                else:
                    state, reason = 'usable', None
                    if qasan and classification == 'target_crash':
                        neutral['alignment'] = 'exact-qasan-fault'
            else:
                reason = record.gap or reason or 'incomplete-neutral-evidence'
                if (record.capture is not None and record.capture
                        and (not log or not log.complete or 'incomplete' in reason
                             or 'truncat' in reason)):
                    state = 'truncated'
        if qasan and state != 'usable':
            neutral['alignment'] = 'unavailable'
        neutral['reason'] = reason
        return state, reason, neutral, result

    def _collect(self):
        for future, entry in tuple(self._futures.items()):
            if not future.done():
                continue
            if future.cancelled():
                # shutdown(cancel_futures=True) cancelled a queue admission,
                # not a native execution. Return its claim through pool cutoff
                # accounting rather than manufacture a failed observation.
                count = self.pool.cutoff_pending(unsubmitted=(entry,))
                self._counts['started'] -= 1
                self._counts['pending'] = self._counts.get('pending', 0) - (count - 1)
                self._counts['unstarted-at-cutoff'] = self._counts.get('unstarted-at-cutoff', 0) + count
                del self._futures[future]
                continue
            try:
                state, reason, neutral, result = future.result()
            except Exception as exc:
                state, reason, neutral, result = (
                    'unavailable', f'warm-exception:{type(exc).__name__}: {exc}', None, None)
            if reason == 'artifact-changed-after-admission':
                self.pool.invalidate(reason)
                raise ValueError(reason)
            self.pool._finish(entry.case_id, state=state, reason=reason, neutral=neutral,
                              recording=result.recording if result else None, evaluated=result)
            if state == 'usable':
                self.targets += entry.original['classification'] == 'target_crash'
                self.normals += entry.original['classification'] == 'normal'
            self._counts['started'] -= 1
            self._counts[state] = self._counts.get(state, 0) + 1
            del self._futures[future]

    def _expired(self):
        now = time.monotonic()
        first, reason = None, None
        for deadline, cause in ((self.deadline, 'hard-deadline'),
                (self.soft_deadline, 'warm-soft-timeout'), (self.execution_deadline, 'hard-deadline')):
            if deadline is not None and now >= deadline and (first is None or deadline < first):
                first, reason = deadline, cause
        if first is not None and self._cutoff_reason is None:
            self._cutoff_reason = reason
        return first is not None

    def _cutoff(self, unsubmitted=()):
        if self._counts.get('pending'):
            count = self.pool.cutoff_pending(unsubmitted=unsubmitted)
            self._counts['pending'] -= count
            self._counts['unstarted-at-cutoff'] = self._counts.get('unstarted-at-cutoff', 0) + count

    def _submit(self, entries):
        for index, entry in enumerate(entries):
            if self._expired():
                self._cutoff(entries[index:])
                return
            execute = self._timed_execute if self.frozen_view is not None else self._execute
            self._futures[self._executor.submit(execute, entry)] = entry
            self._counts['pending'] -= 1
            self._counts['started'] = self._counts.get('started', 0) + 1

    def _fill(self):
        if self._expired():
            self._cutoff()
            return
        slots = self.workers - len(self._futures)
        if not slots or not self._counts.get('pending'):
            return
        if self._representative_id is not None:
            _, state = self.pool._case_status(self._representative_id)
            if state == 'started':
                return
            if state == 'pending':
                entries = self.pool.claim_pending(1, priority_ids=(self._representative_id,))
                self._submit(entries)
                return
        entries = self.pool.claim_pending(slots, priority_ids=self.priority_ids,
                                          next_label=self._next_label)
        for entry in entries:
            if not entry.representative and entry.case_id not in self.priority_ids:
                label = entry.original.get('classification')
                if label in ('normal', 'target_crash'):
                    self._next_label = 'target_crash' if label == 'normal' else 'normal'
        self._submit(entries)

    def pump(self, *, ingest=True) -> dict:
        self._require_open()
        self._collect()
        if ingest:
            self.ingest()
        self._fill()
        return self.summary()

    def drain(self, *, cutoff=False, follow=False) -> dict:
        """Drain one prefix, or poll for more independently of worker completions."""
        self._require_open()
        self._collect()
        self.ingest()
        follow = follow and not (self.frozen_view is not None or self._legacy or self._reader.closed)
        next_poll = time.monotonic() + 0.25
        while True:
            if cutoff or self._expired():
                self._cutoff()
                cutoff = True
                follow = False
            else:
                self._fill()
            if not self._futures and not follow:
                break
            wake = next_poll if follow else None
            for deadline in (self.deadline, self.soft_deadline):
                if not cutoff and deadline is not None:
                    wake = min(wake, deadline) if wake is not None else deadline
            delay = None if wake is None else max(0, wake - time.monotonic())
            if self._futures:
                wait(tuple(self._futures), timeout=delay, return_when=FIRST_COMPLETED)
                self._collect()
            else:
                time.sleep(delay)
            if follow and (self._expired() or time.monotonic() >= next_poll):
                self.ingest()
                follow = not (self.frozen_view is not None or self._legacy or self._reader.closed)
                next_poll = time.monotonic() + 0.25
        return self.summary(details=True)

    def summary(self, *, details=False) -> dict:
        counts = {state: count for state, count in self._counts.items() if count}
        boundary = self.pool.metadata('concrete_boundary')
        return {'states': counts, 'admitted': sum(counts.values()),
                'completed': sum(counts.get(state, 0) for state in
                                 ('usable', 'truncated', 'unavailable')),
                'in_flight': len(self._futures), 'workers': self.workers,
                'cursor': boundary,
                'input_supply_closed': self.frozen_view is not None or (boundary is not None and boundary.get('terminal_reason') is not None),
                **({'input_mode': 'frozen', 'frozen_inputs': self.frozen_view.summary}
                   if self.frozen_view is not None else {}),
                'collection_closed': boundary is not None and boundary.get('terminal_reason') is not None,
                'collection_successful': boundary is not None and boundary.get('terminal_reason')
                                        in ('done', 'wall-time-reached'),
                'closure_reason': boundary.get('terminal_reason') if boundary else None,
                **({'active_seconds': self._active_seconds} if self.frozen_view is not None and self._closed else {}),
                'cutoff_reason': self._cutoff_reason,
                **({'unstarted': [{'case_id': row[0], 'classification': json.loads(row[1])['classification']}
                    for row in self.pool._connection.execute("SELECT case_id,original_json FROM cases "
                        "WHERE domain='SYSTEM' AND state='unstarted-at-cutoff' ORDER BY position,case_id")]}
                    if details else {}),
                'verified': False}

    def close(self):
        if self._closed:
            return
        try:
            # Native waits enforce the absolute execution deadline and reap their
            # process groups before returning. Never detach workers at that same
            # instant: they still own native cleanup and recording construction.
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._collect()
        finally:
            try:
                with ExitStack() as resources:
                    for engine in self._evaluators:
                        resources.callback(engine.close)
            finally:
                self._evaluators.clear()
                self._closed = True


def _function_pair(pool, case, frame, group, reference, baseline_group, parser, directory):
    """Join the actual GPE pair to one committed neutral representative."""
    stem = f'iteration-{frame.iteration:08d}-patch-00000000'
    sidecar = directory / (stem + '.sbsv')
    peers = [directory / (stem + suffix) for suffix in ('.brgc', '.brgc.zlib')
             if (directory / (stem + suffix)).is_file()]
    if not sidecar.is_file():
        raise ValueError('missing-function-sidecar')
    if len(peers) != 1:
        raise ValueError('missing-or-ambiguous-function-capture')
    capture_path = peers[0]
    with sidecar.open('rb') as stream:
        raw = stream.readline()
        if not raw.endswith(b'\n'):
            raise ValueError('incomplete-function-sidecar')
        text = raw.decode('utf-8')
        row = parser.parse_line_detached(text)
        if row is None or row.get_name() != 'binradar-feedback':
            raise ValueError('incomplete-function-sidecar')
        header = dict(row.data)
        observed, poc = feedback._validate_feedback_identity(text)
        if (header['version'] != 5 or header['iteration'] != frame.iteration
                or header['patch'] != 0 or header['snapshot-file'] != capture_path.name):
            raise ValueError('function-sidecar-selector-mismatch')
        if poc is None or poc.exact_fault_key != reference.exact_fault_key:
            raise ValueError('function-sidecar-reference-mismatch')
        committed = verifier.TracerFaultReference(
            group.fault_addr, group.source, group.image_id, group.image_offset,
            group.fault_signal, group.callee_image_id, group.callee_image_offset
        ) if group.outcome == 'crash' and group.source is not None else None
        if (header['outcome'] != group.outcome
                or observed != committed
                or header['finding-stopped'] != group.finding_stopped
                or header['poc-finding-stopped'] != baseline_group.finding_stopped
                or header['result'] != ('benign' if group.outcome == 'normal' else
                                       'malicious' if header['same-fault'] else 'ignored')):
            raise ValueError('function-sidecar-committed-outcome-mismatch')
        writes = 0
        for index, raw in enumerate(stream):
            text = raw.decode('utf-8')
            write = parser.parse_line_detached(text)
            if (not raw.endswith(b'\n') or write is None or write.get_name() != 'binradar-mutation'
                    or write['index'] != index or write['size'] <= 0
                    or write['kind'] not in ('bytes', 'pointer-null', 'pointer-oob', 'pointer-fresh')):
                raise ValueError('incomplete-function-mutation-writes')
            value = write['value']
            if (write['kind'] == 'pointer-fresh' and value != 'dynamic'
                    or write['kind'] != 'pointer-fresh'
                    and (len(value) != 2 * write['size']
                         or any(char not in '0123456789abcdef' for char in value))):
                raise ValueError('invalid-function-mutation-write')
            writes += 1
        if writes != header['mutation-writes']:
            raise ValueError('incomplete-function-mutation-writes')
    branches = (() if header['branches'] == 'none' else
                tuple(int(value) for value in header['branches'].split(',')))
    if (group.branches is None or tuple(group.branches) != branches
            or header['snapshot-count'] != len(branches)):
        raise ValueError('function-independent-vector-mismatch')
    compressed_capture = (read_compressed_capture(capture_path)
                          if capture_path.name.endswith('.zlib') else None)
    raw = (decompress_capture_bytes(compressed_capture) if compressed_capture is not None
           else capture_path.read_bytes())
    if not branches:
        raise ValueError('function-capture-selector-vector-mismatch')
    # compare() checks this committed selector against every BRGC hit, the
    # independent vector and the reproduced neutral descriptor in one decode.
    actual = Selection(NEUTRAL, id=0, iteration=frame.iteration)
    if group.outcome == 'normal':
        outcome = Outcome('resident-normal')
    elif committed is not None:
        outcome = Outcome('resident-target-crash' if committed.same_fault(reference)
                          else 'resident-other-crash')
    else:
        raise ValueError('function-missing-typed-outcome')
    recording = pool.evaluator.recording(case, actual, capture=raw,
        branch_log=BranchLog(actual, branches, True, not branches), completed=True, outcome=outcome)
    result = pool.evaluator.compare(case, actual, recording)
    if result.verdict not in ('pass', 'fail'):
        if result.reason == 'incomplete-capture':
            raise ValueError('truncated-function-capture')
        raise ValueError(result.reason or 'invalid-function-recording')
    return result, header, compressed_capture


def import_functions(pool: EvidencePool, resident_run: Path, endpoint: Path, *, timeout=120,
                     deadline=None) -> dict:
    """Import retained FUNCTION obligations in bounded, atomic case batches.

    An optional monotonic admission deadline preserves completed batches without
    issuing a completed-import receipt. Unconsumed inventory stays an obligation
    of the caller's closing scope, not an implicitly successful empty import.
    """
    batches = _function_batches(pool, resident_run, endpoint, timeout=timeout, deadline=deadline)
    while True:
        try:
            next(batches)
        except StopIteration as done:
            return done.value


class _FunctionPrefix:
    """Seek only the unconsumed interval of one append-only native log."""

    def __init__(self, path, cursor):
        self.cursor = cursor
        self.stream = path.open('rb')
        self.pending = None
        try:
            stat = path.stat()
            self.size = stat.st_size
            identity = [stat.st_dev, stat.st_ino]
            if (cursor['file_identity'] is not None and cursor['file_identity'] != identity
                    or self.size < cursor['offset']):
                raise ValueError('FUNCTION committed prefix identity changed or truncated')
            header = self.stream.read(evidence.HEADER_STRUCT.size)
            expected = (evidence.MAGIC, evidence.BINRADAR_VERSION,
                        int(evidence.EvidenceKind.BINRADAR), 0)
            if (len(header) != evidence.HEADER_STRUCT.size
                    or evidence.HEADER_STRUCT.unpack(header) != expected):
                raise ValueError('FUNCTION import requires typed current committed evidence')
            cursor['file_identity'] = identity
        except BaseException:
            self.close()
            raise

    def baseline(self):
        saved = self.cursor['baseline']
        if saved is not None:
            return evidence.BinradarIteration(**{**saved, 'groups': [
                evidence.BinradarGroup(**group) for group in saved['groups']]})
        frame = self.peek()
        if frame is None:
            return None
        self.consume()
        # Only typed oracle fields and finding-stop certification participate in
        # subsequent joins; do not copy a historical baseline vector per tick.
        frame = replace(frame, groups=[replace(group, branches=None) for group in frame.groups])
        self.cursor['baseline'] = asdict(frame)
        return frame

    def peek(self, limit=None):
        if self.pending is not None:
            return self.pending[0]
        offset = self.cursor['offset']
        if self.size - offset < evidence.FRAME_HEADER_STRUCT.size:
            return None
        self.stream.seek(offset)
        length, raw_type, flags = evidence.FRAME_HEADER_STRUCT.unpack(
            self.stream.read(evidence.FRAME_HEADER_STRUCT.size))
        if limit is not None and length >= evidence.BINRADAR_ITERATION_STRUCT.size:
            prefix = self.stream.read(evidence.BINRADAR_ITERATION_STRUCT.size)
            if len(prefix) != evidence.BINRADAR_ITERATION_STRUCT.size:
                return None
            iteration, _ = evidence.BINRADAR_ITERATION_STRUCT.unpack(prefix)
            if iteration > limit:
                return None  # Future retentions are outside this exact join.
            self.stream.seek(offset + evidence.FRAME_HEADER_STRUCT.size)
        if length > evidence.MAX_FRAME_SIZE:
            raise evidence.EvidenceError(f'evidence frame too large: {length} bytes')
        end = offset + evidence.FRAME_HEADER_STRUCT.size + length + evidence.FRAME_CRC_STRUCT.size
        if end > self.size:
            return None  # A torn tail never advances the durable offset.
        payload = self.stream.read(length)
        checksum = self.stream.read(evidence.FRAME_CRC_STRUCT.size)
        if (len(payload) != length or len(checksum) != evidence.FRAME_CRC_STRUCT.size
                or evidence.FRAME_CRC_STRUCT.unpack(checksum)[0]
                != evidence._frame_crc(raw_type, flags, payload)):
            raise evidence.EvidenceError('FUNCTION evidence frame checksum mismatch or truncation')
        allowed = (evidence.BINRADAR_ITERATION_TIMEOUT_EXCLUDED |
                   evidence.BINRADAR_ITERATION_EXTERNAL_UNSUPPORTED)
        if raw_type != int(evidence.RecordType.BINRADAR_ITERATION) or flags & ~allowed:
            raise evidence.EvidenceError('unexpected BINRADAR evidence frame')
        frame = replace(evidence._parse_binradar_iteration(payload, evidence.BINRADAR_VERSION),
            timeout_excluded=bool(flags & evidence.BINRADAR_ITERATION_TIMEOUT_EXCLUDED),
            external_unsupported=bool(flags & evidence.BINRADAR_ITERATION_EXTERNAL_UNSUPPORTED))
        previous = self.cursor['previous_iteration']
        if (previous == 0 and frame.iteration != 1
                or previous != 0 and frame.iteration <= previous):
            raise evidence.EvidenceError('FUNCTION committed attempt ids changed or unordered')
        if frame.external_unsupported and (not frame.timeout_excluded or frame.iteration <= 1
                or len(frame.groups) != 1 or frame.groups[0].members != [0]):
            raise evidence.EvidenceError('unexpected BINRADAR external-state diagnostic frame')
        self.pending = frame, end
        return frame

    def consume(self):
        frame, end = self.pending
        self.cursor.update(offset=end, previous_iteration=frame.iteration)
        self.pending = None

    def close(self):
        self.stream.close()


def _function_batches(pool, resident_run, endpoint, *, timeout, deadline, ready=None,
                      batch_seconds=None, live=False):
    """Yield bounded committed deltas; close to suspend without an import receipt.

    A supplied authenticated snapshot is authoritative. Live mode checkpoints
    its exact retained prefix without a closed-run receipt or closure-file gate.
    The optional tick budget is checked between frame/case work; both modes
    retain 128-work batches and never yield inside a transaction.
    """
    pool.assert_valid()
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('function import requires a finite positive timeout')
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError('function import deadline must be finite')
    if batch_seconds is not None and (not math.isfinite(batch_seconds) or batch_seconds <= 0):
        raise ValueError('function batch duration must be finite and positive')

    def check_deadline():
        if deadline is not None and time.monotonic() >= deadline:
            raise ValueError('function-import-admission-deadline')

    check_deadline()
    timeout = float(timeout)
    resident_run, endpoint = Path(resident_run).resolve(strict=True), Path(endpoint).resolve(strict=True)
    if ready is None:
        client = GPEReplayClient(endpoint, pool.generation, timeout=timeout,
                                 deadline_monotonic=lambda: deadline)
        status = client.status()
        inventory = client.inventory()
    else:
        status, inventory = ready
    model = status.get('model_sha256')
    expected = {'generation_id': pool.generation_id, 'resident_id': inventory.resident_id,
                'execution_sha256': inventory.execution_sha256, 'model_sha256': model}
    closure = resident_run / 'gpe-run.json'
    run = json.loads(closure.read_text()) if not live or closure.exists() else None
    if (not isinstance(model, str) or not model
            or run is not None and (run.get('schema_version') != 1
                or any(run.get(key) != value for key, value in expected.items()))
            or live and (any(status.get(key) != value for key, value in expected.items())
                or status.get('inventory_revision') != inventory.inventory_revision)):
        raise ValueError('FUNCTION run/model/resident/execution identity mismatch')
    path = resident_run / 'binradar.br'
    imported, gaps = [], []
    summary = {'imported': imported, 'gaps': gaps, 'resident_id': inventory.resident_id,
               'retained': len(inventory.retained), 'discarded_unretained': 0, 'verified': False}
    if live:
        cursor_key = 'function_cursor:' + inventory.resident_id
        binding = {'schema_version': 1, **expected, 'timeout': timeout,
                   'endpoint': str(endpoint), 'path': str(path)}
        cursor = pool.metadata(cursor_key)
        new_cursor = cursor is None
        if new_cursor:
            cursor = {**binding, 'revision': 0, 'last_mutation': 1,
                      'offset': evidence.HEADER_STRUCT.size, 'previous_iteration': 0,
                      'baseline': None, 'file_identity': None, 'discarded_unretained': 0}
        elif (any(cursor.get(key) != value for key, value in binding.items())
                or cursor['revision'] > inventory.inventory_revision
                or cursor['revision'] and inventory.mutation_ids[cursor['revision'] - 1]
                    != cursor['last_mutation']):
            raise ValueError('FUNCTION live prefix resident/execution/model identity changed')
        summary.update(discarded_unretained=cursor['discarded_unretained'],
                       inventory_revision=inventory.inventory_revision, prefix_complete=True)
        if cursor['revision'] == inventory.inventory_revision:
            # An empty generating inventory may precede even the native log.
            # Pin identity anyway, including the model, before any future joins.
            if new_cursor:
                pool.set_metadata(cursor_key, cursor)
            return summary
        frames = _FunctionPrefix(path, cursor)
    else:
        # FINISH freezes this inventory. Only a completed join can issue a receipt;
        # an interrupted import resumes by indexed case ID, never a pool-wide scan.
        receipt_key = 'function_import:' + inventory.resident_id
        if batch_seconds is None:
            retained_identity = _identity(inventory.mutation_ids)
        else:
            # Match canonical JSON identity without allocating/encoding the entire
            # retained inventory in one coordinator tick, even on receipt lookup.
            digest = hashlib.sha256(b'[')
            tick_started = time.monotonic()
            for index, mutation_id in enumerate(inventory.mutation_ids):
                check_deadline()
                if index:
                    digest.update(b',')
                digest.update(str(mutation_id).encode('ascii'))
                if time.monotonic() - tick_started >= batch_seconds:
                    yield 0, 0
                    tick_started = time.monotonic()
            digest.update(b']')
            retained_identity = digest.hexdigest()
        receipt = {'schema_version': 1, 'execution': inventory.execution_sha256,
                   'model': model, 'retained': retained_identity,
                   'timeout': timeout, 'endpoint': str(endpoint), 'path': str(path),
                   'version': _version(path)}
        saved = pool.metadata(receipt_key)
        if (saved is not None and all(saved.get(key) == value for key, value in receipt.items())
                and type(saved.get('discarded_unretained')) is int):
            summary['discarded_unretained'] = saved['discarded_unretained']
            return summary
        if evidence.evidence_version(path, evidence.EvidenceKind.BINRADAR) != evidence.BINRADAR_VERSION:
            raise ValueError('FUNCTION import requires typed current committed evidence')
        frames = evidence.read_binradar(path)
    processed = None if live else set()
    parser = sbsv.parser(ignore_unknown=False)
    parser.add_schema(feedback.FEEDBACK_SCHEMAS[5])
    parser.add_schema(feedback._MUTATION_SCHEMA)
    with closing(frames):
        tick_started = time.monotonic() if live else None
        baseline_work = int(live and cursor['baseline'] is None)
        attempt1 = frames.baseline() if live else next(frames, None)
        reference = baseline.reference_from_baseline(attempt1) if attempt1 is not None else None
        if reference is None or not attempt1.timeout_excluded:
            raise ValueError('FUNCTION import requires a typed attempt-1 native fault oracle')
        original_reference = asdict(reference)

        def admit(mutation_id, frame=None):
            check_deadline()
            case_id = f'function:{inventory.resident_id}:{mutation_id}'
            if processed is not None:
                processed.add(mutation_id)
            oracle = Oracle('resident-normal', None)
            binding = [pool.context, 'FUNCTION', inventory.resident_id,
                       inventory.execution_sha256, mutation_id, oracle.identity]
            identity = _identity([*binding, timeout])
            previous = pool._case_status(case_id)
            if previous is not None:
                saved_id, state = previous
                if saved_id != identity:
                    # Preserve integer-valued limits admitted before normalization.
                    saved_case = pool.case(case_id).case
                    if (saved_case.timeout != timeout
                            or saved_id != _identity([*binding, saved_case.timeout])):
                        raise ValueError('FUNCTION case resident/execution/oracle identity changed')
                if state not in ('pending', 'started'):
                    return None
                if state == 'pending':
                    pool.begin(case_id)
                return case_id, pool.case(case_id).case
            case = Case(pool.context, identity, 'FUNCTION', oracle, timeout, 6144, endpoint=endpoint,
                        resident_id=inventory.resident_id, execution_sha256=inventory.execution_sha256,
                        mutation_id=mutation_id)
            original = {'reference': original_reference, 'resident_run': str(resident_run),
                        'resident_id': inventory.resident_id,
                        'execution_sha256': inventory.execution_sha256,
                        'model_sha256': model,
                        'attempt': mutation_id, 'committed': frame is not None,
                        'neutral_groups': [asdict(group) for group in frame.groups] if frame else None}
            pool.admit_cases([{'case_id': case_id, 'case': case, 'original': original,
                              'order': mutation_id, 'representative': False}])
            pool.begin(case_id)
            return case_id, case

        def import_frame(frame):
            if frame.iteration not in inventory.retained:
                summary['discarded_unretained'] += 1
                return
            admitted = admit(frame.iteration, frame)
            if admitted is None:
                return
            case_id, case = admitted
            neutral = {'alignment': 'resident-reference', 'reference': original_reference,
                       'outcome': None, 'verified': False}
            result, compressed_capture = None, None
            try:
                if not frame.timeout_excluded:
                    raise ValueError('function-incomplete-timeout-commit')
                if frame.external_unsupported:
                    raise ValueError('function-unsupported-external-state')
                groups = [group for group in frame.groups if 0 in group.members]
                if (len(groups) != 1 or len(frame.groups) != 1
                        or groups[0].representative != 0 or groups[0].members != [0]):
                    raise ValueError('function-missing-neutral-commit')
                group = groups[0]
                neutral.update(committed_outcome=group.outcome,
                               branch_count=len(group.branches) if group.branches is not None else None,
                               observed_trap=group.branches is not None and 2 in group.branches)
                result, header, compressed_capture = _function_pair(
                    pool, case, frame, group, reference, attempt1.groups[0], parser,
                    resident_run / 'binradar-feedback')
                record = result.recording
                neutral.update(outcome=_outcome(record.outcome), sidecar=header,
                               selection={'id': 0, 'iteration': record.actual.iteration,
                                          'descriptor': record.actual.descriptor.hex()},
                               branch_count=len(record.branch_log.branches), completed=True)
                state, reason = 'usable', None
                imported.append(case_id)
            except (ValueError, UnicodeError, KeyError) as exc:
                if _operational_error(exc):
                    raise
                reason = str(exc)
                state = ('truncated' if any(word in reason for word in ('truncat', 'incomplete'))
                         else 'unavailable')
                gaps.append({'case_id': case_id, 'reason': reason})
            neutral['reason'] = reason
            pool._finish(case_id, state=state, reason=reason, neutral=neutral,
                         recording=result.recording if result else None, evaluated=result,
                         compressed_capture=compressed_capture)

        def missing_frame(mutation_id):
            admitted = admit(mutation_id)
            if admitted is not None:
                case_id, _ = admitted
                reason = 'function-missing-committed-frame'
                pool.finish(case_id, state='unavailable', reason=reason,
                            neutral={'reason': reason, 'outcome': None, 'verified': False},
                            recording=None)
                gaps.append({'case_id': case_id, 'reason': reason})

        if live:
            end_revision = inventory.inventory_revision
            last_mutation = inventory.mutation_ids[-1]
            exhausted = False
            while cursor['revision'] < end_revision:
                check_deadline()
                before, skipped = len(imported), len(gaps)
                with pool._transaction():
                    work = baseline_work
                    while cursor['revision'] < end_revision and work < 128:
                        check_deadline()
                        if (work and batch_seconds is not None
                                and time.monotonic() - tick_started >= batch_seconds):
                            break
                        mutation_id = inventory.mutation_ids[cursor['revision']]
                        frame = None if exhausted else frames.peek(last_mutation)
                        work += 1
                        if frame is None or frame.iteration > mutation_id:
                            exhausted = frame is None
                            missing_frame(mutation_id)
                        elif frame.iteration < mutation_id:
                            # Never advance past a retained obligation until its
                            # admission and cursor can commit in the same batch.
                            frames.consume()
                            if frame.iteration not in inventory.retained:
                                summary['discarded_unretained'] += 1
                            continue
                        else:
                            import_frame(frame)
                            frames.consume()
                        cursor.update(revision=cursor['revision'] + 1, last_mutation=mutation_id)
                    cursor['discarded_unretained'] = summary['discarded_unretained']
                    pool.set_metadata(cursor_key, cursor)
                added = len(imported) - before
                yield added, added + len(gaps) - skipped
                baseline_work = 0
                tick_started = time.monotonic()
            return summary

        def work_items():
            for frame in frames:
                yield frame, None
            # Even already processed IDs count against the tick budget: finding
            # a missing frame must not scan a large retained inventory in one tick.
            if len(processed) != len(inventory.retained):
                yield None, None  # Commit the final frame batch before missing IDs.
                for mutation_id in inventory.mutation_ids:
                    yield None, mutation_id

        work = work_items()
        # The baseline frame is also frame work in the first cooperative tick.
        initial_work = 1 if batch_seconds is not None else 0
        while True:
            check_deadline()
            tick_started = time.monotonic()
            item = next(work, None)
            if item == (None, None):
                item = next(work, None)
            if item is None:
                break
            before, skipped = len(imported), len(gaps)
            with pool._transaction():
                for index in range(initial_work, 128):
                    check_deadline()
                    frame, mutation_id = item
                    if frame is None and mutation_id is None:
                        break
                    if frame is not None:
                        import_frame(frame)
                    elif mutation_id not in processed:
                        missing_frame(mutation_id)
                    if (index == 127 or batch_seconds is not None
                            and time.monotonic() - tick_started >= batch_seconds):
                        break
                    check_deadline()
                    item = next(work, None)
                    if item is None:
                        break
            initial_work = 0
            added = len(imported) - before
            yield added, added + len(gaps) - skipped
            if item is None:
                break
    check_deadline()
    pool.set_metadata(receipt_key, {**receipt, 'discarded_unretained': summary['discarded_unretained']})
    return summary
