"""GPE case execution reuse and reports over immutable evidence epochs.

Neither cache membership nor an oracle-matching exit is repair verification.
This module never chooses a candidate, action, epoch or live resident itself.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time

from binradar.general_patch import compile_patch
from binradar.gpe_evaluation import Evaluation, Evaluator, NEUTRAL, Selection, SEMANTICS
from binradar.gpe_generation import _output_lock

from ..warm import bind_epoch
from .store import EvidencePool, recording_from_data, recording_to_data

_CACHE_FORMAT = 'gpe-epoch-evaluation-v1'
VERSION = 'gpe-epoch-evaluation-v2'


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _selection(value: Selection | None):
    return None if value is None else {
        'descriptor': value.descriptor.hex(), 'id': value.id,
        'iteration': value.iteration, 'statement': value.statement,
    }


def _result_data(result: Evaluation) -> dict:
    return {
        'verdict': result.verdict, 'source': result.source, 'reason': result.reason,
        'outcome': None if result.outcome is None else asdict(result.outcome),
        'representative': _selection(result.representative),
        'first_divergence': result.first_divergence,
        'recording_fingerprint': result.recording.fingerprint if result.recording else None,
        'resident_capture': result.resident_capture,
        **({'prefix_fired': True} if result.prefix_fired else {}),
    }


class _Cache:
    """One private writer; exact-case hits never decode or copy capture payloads."""
    def __init__(self, root: Path, *, threaded=False):
        self.root = root.resolve()
        self._writes = 0
        self._scope = ExitStack()
        try:
            self._scope.enter_context(_output_lock(self.root))
            self.root.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.root / 'evaluation.sqlite3', check_same_thread=not threaded)
            self._scope.callback(self.db.close)
            self.db.execute('PRAGMA journal_mode=WAL')
            self.db.execute('PRAGMA synchronous=NORMAL')
            self.db.executescript('''
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS executions (
                    key TEXT PRIMARY KEY, context TEXT NOT NULL, case_identity TEXT NOT NULL,
                    value TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS executions_case ON executions(context,case_identity);
                CREATE TABLE IF NOT EXISTS recordings (
                    fingerprint TEXT PRIMARY KEY, metadata TEXT NOT NULL, capture BLOB);
                CREATE TABLE IF NOT EXISTS traps (
                    context TEXT NOT NULL, descriptor BLOB NOT NULL, witness TEXT NOT NULL,
                    PRIMARY KEY (context, descriptor));
                CREATE TABLE IF NOT EXISTS activities (identity TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS reports (id TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS report_keys (key TEXT PRIMARY KEY, id TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS assessments (id TEXT PRIMARY KEY, binding TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS assessment_cursors (
                    id TEXT PRIMARY KEY, position INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS assessment_cases (
                    assessment TEXT NOT NULL, position INTEGER NOT NULL, function INTEGER NOT NULL,
                    value TEXT, PRIMARY KEY (assessment, position));
            ''')
            row = self.db.execute("SELECT value FROM metadata WHERE key='format'").fetchone()
            if row is not None and row[0] != _CACHE_FORMAT:
                raise ValueError('incompatible incremental evaluation cache')
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('format', ?)", (_CACHE_FORMAT,))
        except BaseException:
            self.close()
            raise

    def close(self):
        self._scope.close()

    def execution(self, key, context, entry):
        row = self.db.execute('SELECT context,case_identity,value FROM executions WHERE key=?',
                              (key,)).fetchone()
        if row is None:
            return None
        if row[:2] != (context, entry.case.identity):
            raise ValueError('case execution cache identity mismatch')
        result = json.loads(row[2])
        # A pool reference names the exact neutral revision (including its
        # fingerprint). Native executions and resident replies are independent.
        ref = result.get('recording_ref')
        if ref and ref['store'] == 'pool' and ref['evidence_id'] != entry.evidence_id:
            return None
        if result['verdict'] not in ('pass', 'fail', 'rejected'):
            raise ValueError('cached case is not an authenticated outcome or rejection')
        return result

    def compare_recordings(self, engine, entry, candidate):
        # Indexed per-case lookup, not a corpus scan. Decision-only, incomplete
        # and outcome-less recordings cannot supply another descriptor's vector.
        rows = self.db.execute('''
            SELECT DISTINCT r.fingerprint,r.metadata FROM executions e
            JOIN recordings r ON r.fingerprint=json_extract(e.value,'$.recording_ref.fingerprint')
            WHERE e.context=? AND e.case_identity=? AND r.capture IS NOT NULL
              AND json_extract(r.metadata,'$.completed')=1
              AND json_extract(r.metadata,'$.outcome') IS NOT NULL
            ORDER BY e.rowid DESC''', (entry.case.context, entry.case.identity))
        for fingerprint, metadata in rows:
            data = json.loads(metadata)
            if data['oracle_identity'] != entry.case.oracle.identity:
                continue
            capture = self.db.execute('SELECT capture FROM recordings WHERE fingerprint=?',
                                      (fingerprint,)).fetchone()[0]
            record = recording_from_data(data, capture)
            result = engine.compare(entry.case, candidate, record)
            if result.verdict != 'unavailable':
                return result
        return None

    def save_execution(self, key, context, entry, candidate, result, neutral_fingerprint):
        value = _result_data(result)
        record = result.recording
        log = record.branch_log if record is not None else None
        actual = (record is not None and record.actual.descriptor == candidate.descriptor
                  and result.source == 'executed')
        equivalent = result.verdict in ('pass', 'fail')
        if (log is not None and (actual or equivalent) and log.selection == record.actual
                and record.context == context and record.case_identity == entry.case.identity):
            # Equivalent neutral evidence already proved every hit was zero.
            neutral = equivalent and record.fingerprint == neutral_fingerprint
            value['activity'] = {'hits': len(log.branches) if log.complete else None,
                                 'fired': not neutral and 1 in log.branches,
                                 'trapped': result.verdict == 'rejected' or (not neutral and 2 in log.branches)}
        if result.verdict == 'unavailable':
            return value
        if record is not None and result.reason != 'scalar-capture-truncated':
            if record.fingerprint == neutral_fingerprint:
                value['recording_ref'] = {'store': 'pool', 'evidence_id': entry.evidence_id}
            else:
                value['recording_ref'] = {'store': 'cache', 'fingerprint': record.fingerprint}
                found = self.db.execute('SELECT 1 FROM recordings WHERE fingerprint=?',
                                        (record.fingerprint,)).fetchone()
                if found is None:
                    metadata, capture = recording_to_data(record)
                    self.db.execute('INSERT INTO recordings VALUES (?,?,?)',
                                    (record.fingerprint, _json(metadata), capture))
        self.db.execute('INSERT OR REPLACE INTO executions VALUES (?,?,?,?)',
                        (key, context, entry.case.identity, _json(value)))
        self.written()
        return value

    def written(self):
        # The enclosing evaluation/assessment commits the final short batch.
        self._writes += 1
        if self._writes >= 128:
            self.db.commit()
            self._writes = 0

    def trap(self, context, descriptor):
        row = self.db.execute('SELECT witness FROM traps WHERE context=? AND descriptor=?',
                              (context, descriptor)).fetchone()
        return None if row is None else json.loads(row[0])

    def save_trap(self, context, descriptor, entry, result):
        if result.verdict != 'rejected' or result.reason != 'authenticated-semantic-trap':
            return
        witness = {'case_id': entry.case_id, 'case_identity': entry.case.identity,
                   'reason': result.reason, 'first_divergence': result.first_divergence,
                   'recording_fingerprint': (result.recording.fingerprint
                                              if result.recording is not None else None)}
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO traps VALUES (?,?,?)',
                            (context, descriptor, _json(witness)))

    def report(self, key):
        row = self.db.execute('SELECT r.value FROM reports r JOIN report_keys k ON r.id=k.id WHERE k.key=?',
                              (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def save_report(self, key, report, *, reusable):
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO reports VALUES (?,?)',
                            (report['report_id'], _json(report)))
            if reusable:
                self.db.execute('INSERT OR REPLACE INTO report_keys VALUES (?,?)',
                                (key, report['report_id']))


class EvaluationStopped(ValueError):
    """Stop at a case boundary while retaining completed case-cache work."""


@dataclass
class _Progress:
    # One in-flight host report, not a reusable execution cache. Retain gap
    # rows (including any prefix activity) until this assessment is finished.
    epoch_id: str
    candidate: Selection
    results: list
    assessment_id: str | None = None
    position: int = 0
    functions: list[int] = field(default_factory=list)
    replayed: int = 0
    gaps: dict = field(default_factory=dict)
    checkpointed: bool = False
    steps: int = 0
    capture: bool = True


class EpochEvaluator:
    """Evaluate a sealed population, reusing only identity-bound case results.

    ``cold=True`` bypasses durable and C in-memory outcome caches, but still uses
    authenticated neutral evidence. Fresh observations remain durable. Warm
    workers may finish concurrently; their results enter later epochs only.
    """
    def __init__(self, pool: EvidencePool, cache_dir: Path, *, threaded=False, execution_policy=None,
                 workers=4, execution_deadline=None):
        if type(workers) is not int or workers <= 0:
            raise ValueError('workers must be a positive integer')
        self.workers = workers
        self.execution_deadline = execution_deadline
        self.replay_deadline = None
        self._cancel_deadline = None
        self._local = threading.local()
        self._worker_engines = []
        self._worker_lock = threading.Lock()
        self.pool = pool
        cache_dir = Path(cache_dir).resolve()
        protected = [pool.root, pool.generation.artifact.parent.resolve()]
        concrete_run = pool.metadata('concrete_run')
        if concrete_run is not None:
            protected.append(Path(concrete_run).resolve())
        if any(cache_dir.is_relative_to(path) or path.is_relative_to(cache_dir) for path in protected):
            raise ValueError('candidate cache overlaps an evidence or generation input tree')
        self._execution_policy = pool.evaluation_policy(execution_policy)
        self._evaluator = Evaluator(pool.generation, execution_policy=self._execution_policy,
                                    execution_deadline=self._deadline)
        try:
            if self._evaluator.context != pool.context:
                raise ValueError('execution policy differs from frozen evidence; prepare and warm a compatible pool')
            self._cache = _Cache(cache_dir, threaded=threaded)
        except BaseException:
            self._evaluator.close()
            raise
        self._epoch_id = None
        self._entries = ()
        self._scope = None
        self.last_stats = {}
        self.check_admission = None
        self._replay_seconds = .125
        self._progress = None
        # The host supplies a durable admission token. It is not a candidate
        # execution key: completing an assessment retires its transient gaps.
        self.assessment_id = None
        self.retain_assessment = False

    def _deadline(self):
        source = self.execution_deadline
        deadline = source() if callable(source) else source
        if self.replay_deadline is not None and (deadline is None or self.replay_deadline < deadline):
            deadline = self.replay_deadline
        if self._cancel_deadline is not None and (deadline is None or self._cancel_deadline < deadline):
            deadline = self._cancel_deadline
        return deadline

    def _execute_system(self, entry, candidate, capture):
        engine = getattr(self._local, 'engine', None)
        if engine is None:
            engine = self._local.engine = Evaluator(
                self.pool.generation, cache_bytes=0, execution_policy=self._execution_policy,
                execution_deadline=self._deadline)
            with self._worker_lock:
                self._worker_engines.append(engine)
        return (engine.evaluate(entry.case, candidate) if capture else
                engine.evaluate(entry.case, candidate, capture=False))

    def configure_policy(self, execution_policy):
        execution_policy = self.pool.evaluation_policy(execution_policy)
        if execution_policy == self._execution_policy:
            return
        engine = Evaluator(self.pool.generation, execution_policy=execution_policy,
                           execution_deadline=self._deadline)
        if engine.context != self.pool.context:
            engine.close()
            raise ValueError('execution policy differs from frozen evidence; prepare and warm a compatible pool')
        previous = self._evaluator
        self._evaluator, self._execution_policy = engine, execution_policy
        previous.close()

    def _assessment_binding(self, epoch_id, candidate, capture=True):
        epoch = self.pool.epoch(epoch_id)
        binding = [VERSION, self.pool.context, epoch_id, epoch.scope_digest, _selection(candidate)]
        if not capture:
            binding.append('decision-only')
        return _json(binding)

    def continuing(self, epoch_id, candidate):
        progress = self._progress
        return (progress is not None and progress.assessment_id == self.assessment_id
                and progress.epoch_id == epoch_id and progress.candidate == candidate
                and progress.candidate.statement == candidate.statement)

    def _restore_progress(self, epoch_id, candidate, entries, capture=True):
        progress = _Progress(epoch_id, candidate, [None] * len(entries),
                             assessment_id=self.assessment_id, capture=capture)
        if self.assessment_id is None:
            return progress
        binding = self._assessment_binding(epoch_id, candidate, capture)
        saved = self._cache.db.execute('SELECT binding FROM assessments WHERE id=?',
                                      (self.assessment_id,)).fetchone()
        if saved is not None and saved[0] != binding:
            raise ValueError('interrupted assessment identity mismatch')
        if saved is None:
            return progress
        progress.checkpointed = True
        cursor = self._cache.db.execute('SELECT position FROM assessment_cursors WHERE id=?',
                                        (self.assessment_id,)).fetchone()
        stored = {}
        legacy_position = 0
        for index, function, value in self._cache.db.execute(
                'SELECT position,function,value FROM assessment_cases WHERE assessment=? ORDER BY position',
                (self.assessment_id,)):
            if (not 0 <= index < len(entries) or function not in (0, 1)
                    or (function and entries[index].case.kind != 'FUNCTION')
                    or (cursor is None and index != legacy_position)):
                raise ValueError('interrupted assessment membership mismatch')
            legacy_position = index + 1
            if value is not None:
                result = json.loads(value)
                if (result['identity'] != [entries[index].case.identity, entries[index].evidence_id]
                        or ('digest' in result and result['digest'] != _digest(result['result']))
                        or result['result']['verdict'] not in ('pass', 'fail', 'rejected', 'unavailable')):
                    raise ValueError('interrupted assessment case identity mismatch')
                stored[index] = result['result']
            elif not function:
                raise ValueError('interrupted assessment is missing a case result')
        progress.position = legacy_position if cursor is None else cursor[0]
        if not 0 <= progress.position <= len(entries) or any(i >= progress.position for i in stored):
            raise ValueError('interrupted assessment membership mismatch')
        for index in range(progress.position):
            entry = entries[index]
            result = stored.get(index)
            if result is None:
                result = self._cache.execution(self._case_key(entry.case, candidate, capture),
                                               self.pool.context, entry)
            if result is None:
                if entry.case.kind != 'FUNCTION':
                    raise ValueError('interrupted assessment is missing a case result')
                progress.functions.append(index)
            progress.results[index] = result
        return progress

    def _checkpoint_progress(self, progress, entries):
        if self.assessment_id is None:
            return
        self._cache.db.execute('INSERT OR IGNORE INTO assessments VALUES (?,?)',
            (self.assessment_id, self._assessment_binding(progress.epoch_id, progress.candidate,
                                                        progress.capture)))
        self._cache.db.execute('INSERT OR REPLACE INTO assessment_cursors VALUES (?,?)',
                               (self.assessment_id, progress.position))
        # Only temporary gaps need a second representation. Successful outcomes
        # are reconstructed from the authenticated execution cache on restart.
        self._cache.db.executemany('INSERT OR REPLACE INTO assessment_cases VALUES (?,?,?,?)',
            ((self.assessment_id, index, int(entries[index].case.kind == 'FUNCTION'),
              _json({'identity': [entries[index].case.identity, entries[index].evidence_id],
                     'result': result})) for index, result in progress.gaps.items()))
        self._cache.db.commit()
        self._cache._writes = 0
        progress.gaps.clear()
        progress.checkpointed = True
        progress.steps = 0

    def _completed_case(self, progress, index, entries):
        result = progress.results[index]
        if result is not None and result['verdict'] == 'unavailable':
            progress.gaps[index] = result
        progress.steps += 1
        if progress.steps >= 128 and progress.gaps:
            self._checkpoint_progress(progress, entries)

    def _finish_progress(self):
        self._progress = None
        if (self.assessment_id is not None and self._cache.db.execute(
                'SELECT 1 FROM assessments WHERE id=?', (self.assessment_id,)).fetchone() is not None):
            with self._cache.db:
                self._cache.db.execute('DELETE FROM assessment_cases WHERE assessment=?', (self.assessment_id,))
                self._cache.db.execute('DELETE FROM assessment_cursors WHERE id=?', (self.assessment_id,))
                self._cache.db.execute('DELETE FROM assessments WHERE id=?', (self.assessment_id,))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        try:
            self._cache.close()
        finally:
            self._evaluator.close()

    @staticmethod
    def _capture_case(case, candidate, capture):
        return (capture or case.kind != 'SYSTEM' or case.oracle.kind != 'qasan-normal'
                or candidate.descriptor == NEUTRAL)

    def _case_key(self, case, candidate, capture=True):
        key = [VERSION, SEMANTICS, self.pool.context, case.identity,
               case.oracle.identity, candidate.descriptor.hex(), candidate.iteration]
        if not self._capture_case(case, candidate, capture):
            key.append('decision-only')
        return _digest(key)

    def _report_key(self, epoch, candidate, execute, witness, capture=True):
        key = [VERSION, self.pool.context, epoch.epoch_id, epoch.scope_digest,
               candidate.descriptor.hex(), candidate.iteration, bool(execute), witness]
        if not capture:
            key.append('decision-only')
        return _digest(key)

    @staticmethod
    def _report_entry(entry):
        # Project once per scope. Producer rows, branch vectors and sidecars
        # remain available via pool.case(case_id, evidence_id).
        original = {k: entry.original[k] for k in ('classification', 'fault', 'oracle', 'attempt')
                    if k in entry.original}
        neutral = {k: entry.neutral[k] for k in ('alignment', 'outcome', 'branch_count',
                                                 'cross_engine_fault_identity') if k in entry.neutral}
        return replace(entry, original=original, neutral=neutral)

    def _bind_entries(self, epoch):
        if self._epoch_id != epoch.epoch_id:
            scope = bind_epoch(self.pool, epoch.epoch_id)
            entries = tuple(self._report_entry(entry) for entry in self.pool.epoch_cases(epoch))
            if len(entries) != scope.summary['selected_cases']:
                raise ValueError('incomplete sealed epoch membership')
            self._entries, self._scope, self._epoch_id = entries, scope, epoch.epoch_id
        return self._entries

    def evaluate(self, epoch_id: str, proposal: str | Selection, *, execute=True, cold=False,
                 capture=True, stop_on_fixed_rejection=False) -> dict:
        with ExitStack() as resources:
            engine = (resources.enter_context(closing(Evaluator(
                self.pool.generation, cache_bytes=0, execution_policy=self._execution_policy,
                execution_deadline=self._deadline))) if cold else self._evaluator)
            return self._evaluate(epoch_id, proposal, engine, execute, cold, capture,
                                  stop_on_fixed_rejection)

    def _evaluate(self, epoch_id, proposal, engine, execute, cold, capture, fixed):
        epoch = self.pool.epoch(epoch_id)
        candidate = engine.selection(proposal) if isinstance(proposal, str) else proposal
        engine._program(candidate)
        if (candidate.statement is not None
                and compile_patch(candidate.statement, self.pool.generation.plan) != candidate.descriptor):
            raise ValueError('candidate statement/descriptor mismatch')
        witness = self._cache.trap(self.pool.context, candidate.descriptor)
        key = self._report_key(epoch, candidate, execute, witness, capture)
        self.last_stats = {'case_cache_hits': 0, 'case_evaluations': 0,
                           'executed_cases': 0, 'offline_reuses': 0, 'report_cache_hit': False}
        resumable = execute and not cold and self.check_admission is not None
        if not cold:
            saved = self._cache.report(key)
            if saved is not None:
                self.pool.assert_valid()
                self.last_stats['report_cache_hit'] = True
                if resumable and not self.retain_assessment:
                    self._finish_progress()
                return saved
        entries = self._bind_entries(epoch)
        self._known_trap = witness is not None
        progress = (self._progress if resumable and self.continuing(epoch_id, candidate)
                    and self._progress.capture == capture else None)
        if resumable:
            self._progress = None
        with self._cache.db:
            if progress is None:
                progress = (self._restore_progress(epoch_id, candidate, entries, capture) if resumable else
                            _Progress(epoch_id, candidate, [None] * len(entries), capture=capture))
            try:
                self._evaluate_entries(entries, progress, engine, execute, cold, resumable, fixed)
                self.pool.assert_valid()
                if (resumable and self.retain_assessment
                        and (progress.gaps or (progress.checkpointed and progress.steps))):
                    self._checkpoint_progress(progress, entries)
                report = self._report(epoch, candidate, execute, entries, progress.results, capture)
            except BaseException:
                if resumable:
                    # The case whose call raised has not advanced either cursor.
                    self._checkpoint_progress(progress, entries)
                    self._progress = progress
                raise
        if resumable:
            if self.retain_assessment:
                self._progress = progress
            else:
                self._finish_progress()
        return report

    @staticmethod
    def _unexecuted(reason):
        return _result_data(Evaluation('unavailable', 'unavailable', reason))

    def _rejection_reason(self, entry, result, fixed):
        if result['verdict'] == 'rejected' and result['reason'] == 'authenticated-semantic-trap':
            return 'unexecuted-after-semantic-trap'
        if fixed:
            activity = self._activity({**result, 'case_identity': entry.case.identity})
            label = entry.original.get('classification')
            if label == 'normal' and activity['fired']:
                return 'unexecuted-after-fixed-normal-fire'
            if (label == 'target_crash' and activity['hits'] is not None and activity['hits'] > 0
                    and not activity['fired'] and not activity['trapped']):
                return 'unexecuted-after-fixed-target-nonfire'
        return None

    def _evaluate_entries(self, entries, progress, engine, execute, cold, resumable, fixed):
        candidate, results, functions = progress.candidate, progress.results, progress.functions
        stopped = 'unexecuted-after-semantic-trap' if self._known_trap else None
        if fixed and stopped is None:
            for index in range(progress.position):
                result = results[index]
                if result is not None:
                    stopped = self._rejection_reason(entries[index], result, True)
                    if stopped:
                        break
        executor = None
        pending = []

        def completed(index, result):
            nonlocal stopped
            results[index] = result
            stopped = stopped or self._rejection_reason(entries[index], result, fixed)
            if stopped and pending and self._cancel_deadline is None:
                self._cancel_deadline = time.monotonic()
            progress.position = index + 1
            if resumable:
                self._completed_case(progress, index, entries)

        def collect():
            nonlocal stopped
            # SQLite stays on the owner. Observe ready vetoes immediately, but
            # advance the durable cursor only over a contiguous sealed prefix.
            # The final report always projects the original membership order.
            if not pending:
                return
            end = pending[-1][0] + 1
            while pending:
                done, _ = wait((item[1] for item in pending), return_when=FIRST_COMPLETED)
                for item in tuple(pending):
                    index, future, case_key, fingerprint = item
                    if future not in done:
                        continue
                    pending.remove(item)
                    if future.cancelled():
                        value = self._unexecuted(stopped or 'unexecuted-at-operation-boundary')
                    else:
                        value = self._save_case(entries[index], case_key, candidate,
                                                future.result(), fingerprint)
                    results[index] = value
                    stopped = stopped or self._rejection_reason(entries[index], value, fixed)
                    if stopped and self._cancel_deadline is None:
                        self._cancel_deadline = time.monotonic()
                while progress.position < end and results[progress.position] is not None:
                    completed(progress.position, results[progress.position])

        try:
            for index in range(progress.position, len(entries)):
                try:
                    if not stopped and self.check_admission is not None:
                        self.check_admission()
                except BaseException:
                    self._cancel_deadline = time.monotonic()
                    collect()
                    raise
                entry = entries[index]
                case_key = self._case_key(entry.case, candidate, progress.capture)
                cached = None if cold else self._cache.execution(case_key, self.pool.context, entry)
                if cached is not None:
                    collect()
                    self.last_stats['case_cache_hits'] += 1
                    completed(index, cached)
                    continue
                if stopped:
                    collect()
                    completed(index, self._unexecuted(stopped))
                    continue
                self.last_stats['case_evaluations'] += 1
                result = engine.compare_neutral(entry.case, candidate, entry.evidence_id, self.pool.load_recording)
                neutral = result.recording
                fingerprint = neutral.fingerprint if neutral is not None else None
                if result.verdict == 'unavailable' and not cold:
                    reused = self._cache.compare_recordings(engine, entry, candidate)
                    if reused is not None:
                        result = reused
                if execute and result.verdict == 'unavailable' and entry.case.kind == 'SYSTEM':
                    if executor is None:
                        executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix='gpe-candidate')
                    future = executor.submit(self._execute_system, entry, candidate,
                                             self._capture_case(entry.case, candidate, progress.capture))
                    pending.append((index, future, case_key, fingerprint))
                    if len(pending) >= self.workers:
                        collect()
                else:
                    value = None
                    if result.verdict != 'unavailable':
                        value = self._save_case(entry, case_key, candidate, result, fingerprint)
                        stopped = stopped or self._rejection_reason(entry, value, fixed)
                        if stopped and pending:
                            self._cancel_deadline = time.monotonic()
                    collect()
                    if value is not None:
                        completed(index, value)
                    elif stopped:
                        completed(index, self._unexecuted(stopped))
                    elif execute and entry.case.kind == 'FUNCTION':
                        functions.append(index)
                        progress.position = index + 1
                        if resumable:
                            self._completed_case(progress, index, entries)
                    else:
                        completed(index, self._save_case(entry, case_key, candidate, result, fingerprint))
            collect()
        finally:
            try:
                if executor is not None:
                    # Dynamic native deadlines interrupt active waits before joining;
                    # no thread, resident connection or owned child is detached.
                    self._cancel_deadline = time.monotonic()
                    executor.shutdown(wait=True, cancel_futures=True)
                    with ExitStack() as resources:
                        for worker in self._worker_engines:
                            resources.callback(worker.close)
            finally:
                self._worker_engines.clear()
                self._local = threading.local()
                self._cancel_deadline = None
        while progress.replayed < len(functions):
            if stopped:
                for index in functions[progress.replayed:]:
                    results[index] = self._unexecuted(stopped)
                    progress.replayed += 1
                    if resumable:
                        self._completed_case(progress, index, entries)
                break
            if self.check_admission is not None:
                self.check_admission()
            start = progress.replayed
            size = min(256, len(functions) - start)
            deadline = self._deadline()
            started = time.monotonic()
            if deadline is not None:
                window = min(1., max(0., deadline - started) / 2)
                size = min(size, max(1, int(window / self._replay_seconds)))
            if fixed:
                size = 1
            batch = functions[start:start + size]
            observed = engine.evaluate_functions([entries[index].case for index in batch], candidate)
            if len(observed) != len(batch):
                raise ValueError('incomplete terminal-confirmed FUNCTION batch')
            if deadline is not None:
                cost = (time.monotonic() - started) / len(batch)
                self._replay_seconds = max(.001, cost, self._replay_seconds / 2)
            for index, result in zip(batch, observed, strict=True):
                entry = entries[index]
                results[index] = self._save_case(entry, self._case_key(entry.case, candidate),
                                                candidate, result, None)
                stopped = stopped or self._rejection_reason(entry, results[index], fixed)
                progress.replayed += 1
                if resumable:
                    self._completed_case(progress, index, entries)

    def _report(self, epoch, candidate, execute, entries, results, capture=True):
        # A trap discovered in any epoch of this generation remains a veto.
        witness = self._cache.trap(self.pool.context, candidate.descriptor)
        rows = [self._row(entry, result) for entry, result in zip(entries, results)]
        exclusions = [dict(item) for item in epoch.exclusions]
        counts = Counter(row['verdict'] for row in rows)
        partial = bool(exclusions or counts['unavailable'])
        status = ('rejected' if witness or counts['rejected'] else
                  'fail' if counts['fail'] else 'unavailable' if not rows else
                  'partial' if partial else 'pass')
        domains = {}
        for domain in ('SYSTEM', 'FUNCTION'):
            domain_rows = [row for row in rows if row['domain'] == domain]
            verdicts = Counter(row['verdict'] for row in domain_rows)
            domains[domain] = {'admitted': len(domain_rows),
                               **{name: verdicts[name] for name in ('pass', 'fail', 'rejected', 'unavailable')},
                               'excluded': sum(item['domain'] == domain for item in exclusions)}
        report = {
            'schema_version': 2, 'evaluator_version': VERSION,
            'generation_id': self.pool.generation_id, 'epoch_id': epoch.epoch_id,
            'scope_digest': epoch.scope_digest,
            'candidate_id': _digest([self.pool.context, candidate.descriptor.hex()]),
            'descriptor': candidate.descriptor.hex(), 'iteration': candidate.iteration,
            'evaluation_mode': 'host' if execute else 'offline', 'verified': False,
            'status': status, 'coverage': 'empty' if not rows else 'partial' if partial else 'complete',
            'cases': rows, 'exclusions': exclusions, 'domains': domains,
            'summary': {'admitted': len(rows), 'excluded': len(exclusions),
                        **{name: counts[name] for name in ('pass', 'fail', 'rejected', 'unavailable')}},
            'candidate_admission': {'rejected': bool(witness or counts['rejected']), 'trap_witness': witness},
            'synthesis_scope': {**self._scope.summary,
                                'excluded_by_state': self._scope.summary['excluded_by_state'].copy()},
        }
        report['report_id'] = _digest(report)
        # Store partial reports, but don't let transient gaps prevent a later
        # delta retry on this same scope. Complete reports include exclusions.
        key = self._report_key(epoch, candidate, execute, witness, capture)
        self._cache.save_report(key, report, reusable=bool(rows) and not counts['unavailable'])
        return report

    def _save_case(self, entry, key, candidate, result, neutral_fingerprint):
        if result.source == 'executed':
            self.last_stats['executed_cases'] += 1
        elif result.source == 'reuse':
            self.last_stats['offline_reuses'] += 1
        if not self._known_trap and result.verdict == 'rejected' and result.reason == 'authenticated-semantic-trap':
            # The first witness commits immediately, even if the rest of this
            # evaluation is interrupted. Later rejections share that veto.
            self._cache.save_trap(self.pool.context, candidate.descriptor, entry, result)
            self._known_trap = True
        return self._cache.save_execution(key, self.pool.context, entry, candidate, result, neutral_fingerprint)

    def report(self, report_id: str) -> dict:
        self.pool.assert_valid()
        row = self._cache.db.execute('SELECT value FROM reports WHERE id=?', (report_id,)).fetchone()
        if row is None:
            raise ValueError('unknown epoch evaluation report')
        report = json.loads(row[0])
        if (report['report_id'] != report_id or report['generation_id'] != self.pool.generation_id
                or _digest({key: value for key, value in report.items() if key != 'report_id'}) != report_id):
            raise ValueError('stored evaluation report identity mismatch')
        epoch = self.pool.epoch(report['epoch_id'])
        if epoch.scope_digest != report['scope_digest']:
            raise ValueError('stored evaluation scope mismatch')
        return report

    def trap(self, descriptor: bytes) -> dict | None:
        self.pool.assert_valid()
        return self._cache.trap(self.pool.context, descriptor)

    def activity(self, row: dict) -> dict:
        """Compact actual activity; decode a resident capture only on first admission.

        C already authenticated outcome/vector reuse. Old owned recording metadata
        supplies branch summaries without loading its BRGC BLOB. Resident replies
        reference immutable BRGC files; admit their bytes once and retain only facts.
        A gap never becomes an all-zero vector. Prefix firing is reported only for
        an actually executed, matching selector, never a divergent prediction.
        """
        self.pool.assert_valid()
        with self._cache.db:
            return self._activity(row)

    def _activities(self, rows):
        # Session.assess checks pool validity around the entire pinned batch.
        with self._cache.db:
            for row in rows:
                yield row, self._activity(row)

    def _activity(self, row: dict) -> dict:
        if 'activity' in row:
            return dict(row['activity'])
        missing = {'hits': None, 'fired': row.get('prefix_fired', False),
                   'trapped': row['verdict'] == 'rejected'}
        reference, resident = row.get('recording_ref'), row.get('resident_capture')
        complete = row['verdict'] in ('pass', 'fail')
        if resident is None and (not complete or reference is None):
            return missing
        identity = _digest([self.pool.context, row['case_identity'], reference, resident,
                            complete, missing['fired'], missing['trapped']])
        saved = self._cache.db.execute('SELECT value FROM activities WHERE identity=?', (identity,)).fetchone()
        if saved is not None:
            return json.loads(saved[0])
        try:
            if reference is not None:
                if reference['store'] == 'pool':
                    metadata = self.pool.recording_metadata(reference['evidence_id'])
                elif reference['store'] == 'cache':
                    stored = self._cache.db.execute('SELECT metadata FROM recordings WHERE fingerprint=?',
                                                    (reference['fingerprint'],)).fetchone()
                    metadata = None if stored is None else json.loads(stored[0])
                else:
                    raise ValueError('unknown recording store')
                if (metadata is None or metadata['context'] != self.pool.context
                        or metadata['case_identity'] != row['case_identity']
                        or metadata['fingerprint'] != row['recording_fingerprint']):
                    raise ValueError('recording metadata identity mismatch')
                log = metadata['branch_log']
                if (not metadata['completed'] or log is None or not log['complete']
                        or log['selection'] != metadata['actual']):
                    return missing
                from binradar.branch_runs import BranchRuns
                branches = log['branches']
                if isinstance(branches, dict):
                    branches = BranchRuns.decode(branches['rle'])
                branch_count = len(branches)
            else:
                from binradar.gpe_capture import read_capture, encode_binding
                if resident['gpe_binding'] != encode_binding(self.pool.generation.binding).hex():
                    raise ValueError('resident branch binding mismatch')
                path = Path(resident['path'])
                if path.name.endswith('.brgc.zlib'):
                    from binradar.binradar_capture import decompress_capture_bytes, read_compressed_capture
                    raw = decompress_capture_bytes(read_compressed_capture(path))
                else:
                    raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != resident['sha256']:
                    raise ValueError('resident branch capture changed')
                capture = read_capture(raw, self.pool.generation.binding,
                                       resident['patch_id'], resident['mutation'])
                complete = complete and capture.complete
                if not complete and resident.get('reuse') == 'full-vector-equivalent':
                    return missing  # No candidate activity from a truncated alias.
                branch_count = len(capture.records)
                branches = {frame.branch for frame in capture.records}
            result = {'hits': branch_count if complete else None,
                      'fired': missing['fired'] or 1 in branches,
                      'trapped': missing['trapped'] or 2 in branches}
            self._cache.db.execute('INSERT OR IGNORE INTO activities VALUES (?,?)',
                                   (identity, _json(result)))
            self._cache.written()
            return result
        except (OSError, ValueError, KeyError, TypeError) as error:
            return {**missing, 'reason': 'branch-evidence-unavailable: ' + str(error)}

    @staticmethod
    def _row(entry, result):
        neutral = entry.neutral.copy()
        if neutral.get('outcome') is not None:
            neutral['outcome'] = neutral['outcome'].copy()
        return {
            'case_id': entry.case_id, 'case_identity': entry.case.identity,
            'evidence_id': entry.evidence_id, 'domain': entry.case.kind,
            'original': entry.original.copy(), 'neutral': neutral,
            'oracle': asdict(entry.case.oracle), **result,
        }
