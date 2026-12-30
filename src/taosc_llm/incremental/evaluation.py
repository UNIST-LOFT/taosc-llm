"""GPE case execution reuse and reports over immutable evidence epochs.

Neither cache membership nor an oracle-matching exit is repair verification.
This module never chooses a candidate, action, epoch or live resident itself.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sqlite3

from binradar.general_patch import compile_patch
from binradar.gpe_evaluation import Evaluation, Evaluator, Selection, SEMANTICS
from binradar.gpe_generation import _output_lock

from ..warm import bind_epoch
from .store import EvidencePool, recording_to_data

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
                CREATE TABLE IF NOT EXISTS recordings (
                    fingerprint TEXT PRIMARY KEY, metadata TEXT NOT NULL, capture BLOB);
                CREATE TABLE IF NOT EXISTS traps (
                    context TEXT NOT NULL, descriptor BLOB NOT NULL, witness TEXT NOT NULL,
                    PRIMARY KEY (context, descriptor));
                CREATE TABLE IF NOT EXISTS activities (identity TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS reports (id TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS report_keys (key TEXT PRIMARY KEY, id TEXT NOT NULL);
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
            value['activity'] = {'hits': len(log.branches) if log.complete and record.completed else None,
                                 'fired': not neutral and 1 in log.branches,
                                 'trapped': result.verdict == 'rejected' or (not neutral and 2 in log.branches)}
        if result.verdict == 'unavailable':
            return value
        if record is not None:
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


class EpochEvaluator:
    """Evaluate a sealed population, reusing only identity-bound case results.

    ``cold=True`` bypasses durable and C in-memory outcome caches, but still uses
    authenticated neutral evidence. Fresh observations remain durable. Warm
    workers may finish concurrently; their results enter later epochs only.
    """
    def __init__(self, pool: EvidencePool, cache_dir: Path, *, threaded=False):
        self.pool = pool
        cache_dir = Path(cache_dir).resolve()
        protected = [pool.root, pool.generation.artifact.parent.resolve()]
        concrete_run = pool.metadata('concrete_run')
        if concrete_run is not None:
            protected.append(Path(concrete_run).resolve())
        if any(cache_dir.is_relative_to(path) or path.is_relative_to(cache_dir) for path in protected):
            raise ValueError('candidate cache overlaps an evidence or generation input tree')
        self._evaluator = Evaluator(pool.generation)
        self._cache = _Cache(cache_dir, threaded=threaded)
        self._epoch_id = None
        self._entries = ()
        self._scope = None
        self.last_stats = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._cache.close()

    def _case_key(self, case, candidate):
        return _digest([VERSION, SEMANTICS, self.pool.context, case.identity,
                        case.oracle.identity, candidate.descriptor.hex(), candidate.iteration])

    def _report_key(self, epoch, candidate, execute, witness):
        return _digest([VERSION, self.pool.context, epoch.epoch_id, epoch.scope_digest,
                        candidate.descriptor.hex(), candidate.iteration, bool(execute), witness])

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

    def evaluate(self, epoch_id: str, proposal: str | Selection, *, execute=True, cold=False) -> dict:
        epoch = self.pool.epoch(epoch_id)
        engine = Evaluator(self.pool.generation, cache_bytes=0) if cold else self._evaluator
        candidate = engine.selection(proposal) if isinstance(proposal, str) else proposal
        engine._program(candidate)
        if (candidate.statement is not None
                and compile_patch(candidate.statement, self.pool.generation.plan) != candidate.descriptor):
            raise ValueError('candidate statement/descriptor mismatch')
        witness = self._cache.trap(self.pool.context, candidate.descriptor)
        key = self._report_key(epoch, candidate, execute, witness)
        self.last_stats = {'case_cache_hits': 0, 'case_evaluations': 0,
                           'executed_cases': 0, 'offline_reuses': 0, 'report_cache_hit': False}
        if not cold:
            saved = self._cache.report(key)
            if saved is not None:
                self.pool.assert_valid()
                self.last_stats['report_cache_hit'] = True
                return saved
        entries = self._bind_entries(epoch)
        self._known_trap = witness is not None
        with self._cache.db:
            results = self._evaluate_entries(entries, candidate, engine, execute, cold)
            self.pool.assert_valid()
        return self._report(epoch, candidate, execute, entries, results)

    def _evaluate_entries(self, entries, candidate, engine, execute, cold):
        results = [None] * len(entries)
        functions = []
        for index, entry in enumerate(entries):
            case_key = self._case_key(entry.case, candidate)
            cached = None if cold else self._cache.execution(case_key, self.pool.context, entry)
            if cached is not None:
                self.last_stats['case_cache_hits'] += 1
                results[index] = cached
                continue
            self.last_stats['case_evaluations'] += 1
            result = engine.compare_neutral(entry.case, candidate, entry.evidence_id, self.pool.load_recording)
            neutral = result.recording
            if execute and result.verdict == 'unavailable':
                if entry.case.kind == 'FUNCTION':
                    functions.append(index)
                    continue
                result = engine.evaluate(entry.case, candidate)
            results[index] = self._save_case(entry, case_key, candidate, result,
                                            neutral.fingerprint if neutral is not None else None)
        if functions:
            observed = engine.evaluate_functions([entries[index].case for index in functions], candidate)
            for index, result in zip(functions, observed):
                entry = entries[index]
                results[index] = self._save_case(entry, self._case_key(entry.case, candidate),
                                                candidate, result, None)
        return results

    def _report(self, epoch, candidate, execute, entries, results):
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
        key = self._report_key(epoch, candidate, execute, witness)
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
                branches = log['branches']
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
                branches = tuple(frame.branch for frame in capture.records)
            result = {'hits': len(branches) if complete else None,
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
