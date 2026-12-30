"""Single-writer, compact GPE assessments and scope-local candidate selection.

The archive owns no captures or execution cache. Historical candidates supply
recheck work, never an aggregate score for a different sealed population.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import sqlite3
import zlib

from binradar.gpe_generation import _output_lock

from .model import Candidate, Report, VERSION


_STORAGE = '2'


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _pack(value) -> bytes:
    return zlib.compress(_json(value).encode())


def _unpack(value):
    return json.loads(zlib.decompress(value))


@dataclass(frozen=True, slots=True)
class _Facts:
    evaluation_id: str
    candidate_id: str
    epoch_id: str
    position: int
    origin: str
    accepted: bool
    # Membership, known outcomes, target outcomes, comparable branches,
    # regressions, known hit counts, activation, and traps, in scope-local bits.
    support: tuple[int, ...]
    behavior: bytes
    origins: tuple[str, ...]
    fixed_reason: str | None
    trapped: bool

    @classmethod
    def restore(cls, row):
        return cls(*row[:6], tuple(int(mask, 16) for mask in _unpack(row[6])),
                   row[7], tuple(origin for origin in json.loads(row[8]) if origin is not None),
                   row[9], bool(row[10]))

    @property
    def admitted_origin(self):
        if self.trapped or not self.support[1]:
            return None
        for origin in (self.origin, *self.origins):
            if origin in self.origins and (origin != 'fixed' or (self.accepted and not self.fixed_reason)):
                return origin
        return None


def _better(challenger: _Facts, incumbent: _Facts) -> bool:
    """Compare only shared, known evidence in one exact sealed scope."""
    if challenger.epoch_id != incumbent.epoch_id:
        return False
    left, right = challenger.support, incumbent.support
    known = left[1] & right[1]
    targets_left, targets_right = (left[2] & known).bit_count(), (right[2] & known).bit_count()
    if targets_left != targets_right:
        return targets_left < targets_right
    comparable = left[3] & right[3]
    return (left[4] & comparable).bit_count() < (right[4] & comparable).bit_count()


def _covers(current: _Facts, previous: _Facts) -> bool:
    return all(previous.support[index] & current.support[index] == previous.support[index]
               for index in (0, 1, 3, 5, 6, 7))


def _extends(current: _Facts, previous: _Facts) -> bool:
    """Prefer a more complete host report, never a synthetic union of runs."""
    return (current.evaluation_id != previous.evaluation_id and _covers(current, previous)
            and any(current.support[index] & previous.support[0] != previous.support[index]
                    for index in (1, 3, 5, 6)))


class Archive:
    def __init__(self, root: Path, generation_id: str, context: str, *, shortlist_size=8,
                 threaded=False):
        if not isinstance(shortlist_size, int) or isinstance(shortlist_size, bool) or shortlist_size < 1:
            raise ValueError('shortlist_size must be positive')
        self.root = Path(root).resolve()
        self.generation_id = generation_id
        self.context = context
        self.shortlist_size = shortlist_size
        self._scope = ExitStack()
        self._closed = False
        self._support_epoch = None
        self._support_positions = {}
        try:
            self._scope.enter_context(_output_lock(self.root))
            self.root.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.root / 'archive.sqlite3', check_same_thread=not threaded)
            self._scope.callback(self._db.close)
            self._db.execute('PRAGMA journal_mode=WAL')
            self._db.execute('PRAGMA synchronous=NORMAL')
            self._db.execute('PRAGMA foreign_keys=ON')
            self._db.executescript('''
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS candidates (
                    id TEXT PRIMARY KEY, value TEXT NOT NULL, latest_report TEXT);
                CREATE TABLE IF NOT EXISTS host_admissions (
                    candidate_id TEXT NOT NULL REFERENCES candidates(id),
                    evaluation_id TEXT NOT NULL REFERENCES reports(id), origin TEXT NOT NULL,
                    UNIQUE(candidate_id, evaluation_id, origin));
                CREATE INDEX IF NOT EXISTS admissions_evaluation ON host_admissions(evaluation_id);
                CREATE TABLE IF NOT EXISTS epochs (
                    id TEXT PRIMARY KEY, scope_digest TEXT NOT NULL, incumbent TEXT, selected_origin TEXT);
                CREATE TABLE IF NOT EXISTS reports (
                    position INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE,
                    candidate_id TEXT NOT NULL REFERENCES candidates(id),
                    epoch_id TEXT NOT NULL REFERENCES epochs(id), mode TEXT NOT NULL,
                    value BLOB NOT NULL);
                CREATE INDEX IF NOT EXISTS reports_epoch ON reports(epoch_id, position);
                CREATE TABLE IF NOT EXISTS candidate_scopes (
                    candidate_id TEXT NOT NULL REFERENCES candidates(id),
                    epoch_id TEXT NOT NULL REFERENCES epochs(id), best_report TEXT NOT NULL,
                    PRIMARY KEY(candidate_id, epoch_id));
                CREATE INDEX IF NOT EXISTS scopes_epoch ON candidate_scopes(epoch_id);
                CREATE TABLE IF NOT EXISTS traps (
                    candidate_id TEXT PRIMARY KEY REFERENCES candidates(id), witness TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS fixed_rejections (
                    candidate_id TEXT PRIMARY KEY REFERENCES candidates(id), reason TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS counterexamples (id TEXT NOT NULL UNIQUE);
                CREATE TABLE IF NOT EXISTS proposal_traversal (
                    sweep TEXT NOT NULL, origin TEXT NOT NULL, candidate_id TEXT NOT NULL,
                    PRIMARY KEY(sweep, origin, candidate_id));
                CREATE TABLE IF NOT EXISTS assessment_payloads (
                    id TEXT PRIMARY KEY, value BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS scope_cases (
                    epoch_id TEXT NOT NULL REFERENCES epochs(id), domain TEXT NOT NULL,
                    case_id TEXT NOT NULL, position INTEGER NOT NULL,
                    PRIMARY KEY(epoch_id, domain, case_id), UNIQUE(epoch_id, position));
                CREATE TABLE IF NOT EXISTS report_facts (
                    report_id TEXT PRIMARY KEY REFERENCES reports(id), origin TEXT NOT NULL,
                    accepted INTEGER NOT NULL, support BLOB NOT NULL, behavior BLOB NOT NULL,
                    origins TEXT NOT NULL);
            ''')
            identities = {'format': VERSION, 'generation_id': generation_id, 'context': context}
            with self._db:
                self._db.execute("INSERT OR IGNORE INTO metadata VALUES ('evaluations','0')")
                for key, value in identities.items():
                    old = self._db.execute('SELECT value FROM metadata WHERE key=?', (key,)).fetchone()
                    if old is not None and old[0] != value:
                        raise ValueError(f'incompatible synthesis archive {key}')
                    self._db.execute('INSERT OR IGNORE INTO metadata VALUES (?,?)', (key, value))
                storage = self._db.execute("SELECT value FROM metadata WHERE key='archive_storage'").fetchone()
                if storage is not None and storage[0] != _STORAGE:
                    raise ValueError('incompatible synthesis archive storage')
                if storage is None:
                    self._migrate()
            row = self._db.execute("SELECT value FROM metadata WHERE key='active_epoch'").fetchone()
            self.epoch_id = None if row is None else row[0]
        except BaseException:
            self.close()
            raise

    def _migrate(self):
        """One transactional conversion of legacy JSON; never an ordinary-load audit."""
        if not self._db.execute("SELECT 1 FROM metadata WHERE key='host_admissions'").fetchone():
            # Mixed candidate origin inventories are not host authorization.
            self._db.execute('''INSERT OR IGNORE INTO host_admissions
                SELECT candidate_id,id,json_extract(value,'$.candidate.origin')
                FROM reports WHERE mode='host' ORDER BY position''')
            self._db.execute('''UPDATE candidates SET latest_report=(SELECT id FROM reports
                WHERE candidate_id=candidates.id AND mode='host' ORDER BY position DESC LIMIT 1)''')
            self._db.execute('''DELETE FROM candidate_scopes WHERE best_report IN
                (SELECT id FROM reports WHERE mode='offline')''')
            self._db.execute('''INSERT OR IGNORE INTO candidate_scopes
                SELECT candidate_id,epoch_id,id FROM reports WHERE mode='host' ORDER BY position DESC''')
            self._db.execute('''UPDATE epochs SET incumbent=NULL,selected_origin=NULL
                WHERE incumbent IS NOT NULL AND NOT EXISTS (SELECT 1 FROM host_admissions
                WHERE evaluation_id=epochs.incumbent AND origin=epochs.selected_origin)''')
            self._db.execute("INSERT INTO metadata VALUES ('host_admissions','1')")
        # Rebuild diagnostics from host reports and sticky trap witnesses, rather
        # than importing every speculative offline failure into the work queue.
        self._db.execute('DELETE FROM counterexamples')
        for report_id, mode, value in self._db.execute('SELECT id,mode,value FROM reports ORDER BY position'):
            report = Report.from_dict(json.loads(value))
            if mode == 'host':
                payload = self._store_assessment(report)
                self._db.execute('UPDATE reports SET value=? WHERE id=?', (payload, report_id))
                self._remember_counterexamples(report)
            else:
                self._db.executemany('INSERT OR IGNORE INTO counterexamples VALUES (?)',
                                     ((row.id,) for row in report.rows if row.trapped))
                self._db.execute('UPDATE reports SET value=? WHERE id=?', (b'', report_id))
            if any(row.scope == 'normal' and row.fired for row in report.rows):
                self._remember_fixed(report.candidate.id, 'normal_repair_fired')
        for (witness,) in self._db.execute('SELECT witness FROM traps ORDER BY rowid'):
            case_id = json.loads(witness).get('case_id')
            if case_id is not None:
                self._db.execute('INSERT OR IGNORE INTO counterexamples VALUES (?)', (case_id,))
        # Reconcile legacy winners with exact host authorization, including
        # retries previously ignored solely because their support did not grow.
        self._db.execute('DELETE FROM candidate_scopes')
        best = None
        for row in self._facts(order='r.epoch_id,r.candidate_id,r.position'):
            facts = _Facts.restore(row)
            if best is not None and (best.epoch_id, best.candidate_id) != (facts.epoch_id, facts.candidate_id):
                self._db.execute('INSERT INTO candidate_scopes VALUES (?,?,?)',
                                 (best.candidate_id, best.epoch_id, best.evaluation_id))
                best = None
            if (best is None or _extends(facts, best) or (
                    _covers(facts, best) and facts.admitted_origin is not None and best.admitted_origin is None)):
                best = facts
        if best is not None:
            self._db.execute('INSERT INTO candidate_scopes VALUES (?,?,?)',
                             (best.candidate_id, best.epoch_id, best.evaluation_id))
        for epoch_id, incumbent_id in self._db.execute('''SELECT e.id,r.candidate_id FROM epochs e
                LEFT JOIN reports r ON r.id=e.incumbent'''):
            self._rerank(epoch_id, incumbent_id)
        self._db.execute("INSERT INTO metadata VALUES ('archive_storage',?)", (_STORAGE,))

    def _store_assessment(self, report):
        body = report.to_dict()
        shared = _json({'rows': body.pop('rows'), 'exclusions': body.pop('exclusions')}).encode()
        payload_id = hashlib.sha256(shared).hexdigest()
        self._db.execute('INSERT OR IGNORE INTO assessment_payloads VALUES (?,?)',
                         (payload_id, zlib.compress(shared)))
        body['payload'] = payload_id
        body.pop('generation_id')
        body.pop('context')
        if self._support_epoch != report.epoch_id:
            self._support_positions = {(domain, case_id): position for domain, case_id, position in
                self._db.execute('SELECT domain,case_id,position FROM scope_cases WHERE epoch_id=?',
                                 (report.epoch_id,))}
            self._support_epoch = report.epoch_id
        positions = self._support_positions
        added = []
        masks = [0] * 8
        behavior = hashlib.sha256()
        for row in sorted(report.rows, key=lambda row: (row.domain, row.id)):
            key = (row.domain, row.id)
            position = positions.get(key)
            if position is None:
                position = len(positions)
                positions[key] = position
                added.append((report.epoch_id, *key, position))
            bit = 1 << position
            for index, present in enumerate((True, row.outcome is not None, row.outcome == 'target',
                    row.regression is not None, row.regression is True, row.hits is not None,
                    row.fired, row.trapped)):
                if present:
                    masks[index] |= bit
            behavior.update(_json((row.domain, row.id, row.outcome or '', row.fired,
                                  row.trapped, -1 if row.regression is None else int(row.regression))).encode())
        if added:
            self._db.executemany('INSERT INTO scope_cases VALUES (?,?,?,?)', added)
        self._db.execute('''INSERT INTO report_facts
                SELECT ?,?,?,?,?,json_group_array(origin) FROM host_admissions
                WHERE evaluation_id=?''',
                         (report.evaluation_id, report.candidate.origin,
                          report.qualification.get('accepted') is True,
                          _pack([format(mask, 'x') for mask in masks]), behavior.digest(),
                          report.evaluation_id))
        return _pack(body)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if not self._closed:
            self._closed = True
            self._scope.close()

    def begin_epoch(self, epoch_id: str, scope_digest: str):
        with self._db:
            row = self._db.execute('SELECT scope_digest FROM epochs WHERE id=?', (epoch_id,)).fetchone()
            if row is not None and row[0] != scope_digest:
                raise ValueError('epoch scope mismatch')
            self._db.execute('INSERT OR IGNORE INTO epochs(id,scope_digest) VALUES (?,?)',
                             (epoch_id, scope_digest))
            self._db.execute("INSERT OR REPLACE INTO metadata VALUES ('active_epoch',?)", (epoch_id,))
        self.epoch_id = epoch_id

    @property
    def scope_digest(self) -> str | None:
        row = self._db.execute('SELECT scope_digest FROM epochs WHERE id=?', (self.epoch_id,)).fetchone()
        return None if row is None else row[0]

    @property
    def evaluations(self) -> int:
        return int(self._db.execute("SELECT value FROM metadata WHERE key='evaluations'").fetchone()[0])

    def state(self, key: str, default=None):
        row = self._db.execute('SELECT value FROM metadata WHERE key=?', ('search:' + key,)).fetchone()
        return default if row is None else json.loads(row[0])

    def set_state(self, key: str, value):
        with self._db:
            self._db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',
                             ('search:' + key, _json(value)))

    def fixed_reason(self, candidate_id: str):
        row = self._db.execute('SELECT reason FROM fixed_rejections WHERE candidate_id=?',
                               (candidate_id,)).fetchone()
        return None if row is None else row[0]

    def trap_witness(self, candidate_id: str):
        row = self._db.execute('SELECT witness FROM traps WHERE candidate_id=?', (candidate_id,)).fetchone()
        return None if row is None else json.loads(row[0])

    @property
    def counterexamples(self) -> tuple[str, ...]:
        return tuple(row[0] for row in self._db.execute('SELECT id FROM counterexamples ORDER BY rowid'))

    def origins(self, candidate_id: str) -> tuple[str, ...]:
        return tuple(row[0] for row in self._db.execute(
            'SELECT origin FROM host_admissions WHERE candidate_id=? GROUP BY origin ORDER BY MIN(rowid)',
            (candidate_id,)))

    def host_origins(self, candidate_id: str, evaluation_id: str) -> tuple[str, ...]:
        return tuple(row[0] for row in self._db.execute(
            'SELECT origin FROM host_admissions WHERE candidate_id=? AND evaluation_id=? ORDER BY rowid',
            (candidate_id, evaluation_id)))

    def rejected(self, candidate_id: str) -> bool:
        return self._db.execute('SELECT 1 FROM traps WHERE candidate_id=?', (candidate_id,)).fetchone() is not None

    def fixed_rejected(self, candidate_id: str) -> bool:
        return self._db.execute('SELECT 1 FROM fixed_rejections WHERE candidate_id=?',
                                (candidate_id,)).fetchone() is not None

    def _restore(self, value: bytes) -> Report:
        body = _unpack(value)
        (payload,) = self._db.execute('SELECT value FROM assessment_payloads WHERE id=?',
                                     (body.pop('payload'),)).fetchone()
        body.update(_unpack(payload), generation_id=self.generation_id, context=self.context)
        report = Report.from_dict(body)
        trap, fixed = self.trap_witness(report.candidate.id), self.fixed_reason(report.candidate.id)
        return report.with_veto(trap, fixed)

    def _eligible(self, report: Report) -> bool:
        return (report.mode == 'host' and not report.rejected
                and any(row.outcome is not None for row in report.rows)
                and (report.candidate.origin != 'fixed' or report.qualification.get('accepted') is True))

    def _incumbent(self, epoch_id: str | None) -> Report | None:
        row = self._db.execute('''SELECT reports.value,epochs.selected_origin FROM epochs JOIN reports
            ON reports.id=epochs.incumbent WHERE epochs.id=?''', (epoch_id,)).fetchone()
        if row is None:
            return None
        report = self._restore(row[0])
        report = replace(report, candidate=replace(report.candidate, origin=row[1]))
        return report if self._eligible(report) else None

    @property
    def incumbent(self) -> Report | None:
        return self._incumbent(self.epoch_id)

    def reports(self, epoch_id=None) -> tuple[Report, ...]:
        """Reconstruct host assessments; exploratory rows are never archived."""
        query = "SELECT value FROM reports WHERE mode='host'"
        args = ()
        if epoch_id is not None:
            query += ' AND epoch_id=?'
            args = (epoch_id,)
        return tuple(self._restore(row[0]) for row in self._db.execute(query + ' ORDER BY position', args))

    def _facts(self, joins='', where='1', args=(), order='r.position'):
        # Persisted authorization and joined vetoes avoid per-candidate reads.
        # Sort only IDs. LIMIT prevents SQLite dropping the inner ordering;
        # CROSS JOIN keeps that reference cursor outermost while hydrating masks.
        return self._db.execute(f'''WITH refs AS (
                SELECT r.id FROM reports r {joins} WHERE {where} ORDER BY {order} LIMIT -1)
            SELECT r.id,r.candidate_id,r.epoch_id,r.position,
                f.origin,f.accepted,f.support,f.behavior,f.origins,
                fixed.reason,t.candidate_id IS NOT NULL
            FROM refs CROSS JOIN reports r ON r.id=refs.id
            CROSS JOIN report_facts f ON f.report_id=r.id
            LEFT JOIN fixed_rejections fixed ON fixed.candidate_id=r.candidate_id
            LEFT JOIN traps t ON t.candidate_id=r.candidate_id''', args)

    def _fact(self, report_id):
        row = self._facts(where='r.id=?', args=(report_id,)).fetchone()
        return None if row is None else _Facts.restore(row)

    def _set_incumbent(self, epoch_id, facts):
        self._db.execute('UPDATE epochs SET incumbent=?,selected_origin=? WHERE id=?',
                         (facts.evaluation_id if facts else None,
                          facts.admitted_origin if facts else None, epoch_id))

    def _rerank(self, epoch_id, incumbent_id):
        # One current report per candidate, incumbent first on ties.
        winner = None
        for row in self._facts('JOIN candidate_scopes s ON s.best_report=r.id',
                's.epoch_id=?', (epoch_id, incumbent_id), 's.candidate_id=? DESC,r.position'):
            facts = _Facts.restore(row)
            if facts.admitted_origin is not None and (winner is None or _better(facts, winner)):
                winner = facts
        self._set_incumbent(epoch_id, winner)

    def _remember_fixed(self, candidate_id, reason):
        return self._db.execute('''INSERT INTO fixed_rejections VALUES (?,?)
            ON CONFLICT(candidate_id) DO UPDATE SET reason=excluded.reason
            WHERE excluded.reason='normal_repair_fired' AND fixed_rejections.reason!=excluded.reason''',
            (candidate_id, reason)).rowcount != 0

    def _remember_counterexamples(self, report):
        self._db.executemany('INSERT OR IGNORE INTO counterexamples VALUES (?)',
            ((row.id,) for row in report.rows if report.mode == 'host' and (
                row.trapped or row.outcome == 'target' or row.regression is True
                or (row.scope == 'normal' and row.fired)
                or (row.scope != 'other-crash' and row.outcome == 'other-crash')
                or (row.scope == 'target' and not row.fired and row.hits is not None
                    and (row.hits > 0 or row.outcome == 'normal')))))

    def record(self, report: Report):
        if (report.generation_id, report.context) != (self.generation_id, self.context):
            raise ValueError('report generation/context mismatch')
        epoch = self._db.execute('SELECT scope_digest FROM epochs WHERE id=?', (report.epoch_id,)).fetchone()
        if epoch is None or epoch[0] != report.scope_digest:
            raise ValueError('report has no matching archive epoch scope')
        if report.mode not in ('host', 'offline'):
            raise ValueError('unknown synthesis evaluation mode')
        candidate = report.candidate
        previous = self._db.execute('SELECT value FROM candidates WHERE id=?', (candidate.id,)).fetchone()
        if previous is not None and Candidate.from_dict(json.loads(previous[0])).descriptor != candidate.descriptor:
            raise ValueError('candidate descriptor identity mismatch')
        duplicate = self._db.execute('SELECT candidate_id,epoch_id,mode FROM reports WHERE id=?',
                                     (report.evaluation_id,)).fetchone()
        if duplicate is not None and duplicate != (candidate.id, report.epoch_id, report.mode):
            raise ValueError('evaluation identity mismatch')
        trapped = report.rejected or report.trap_witness is not None or any(row.trapped for row in report.rows)
        fixed_reason = 'normal_repair_fired' if any(
            row.scope == 'normal' and row.fired for row in report.rows) else None
        if fixed_reason is None:
            for row in report.rows:
                if row.scope == 'other-crash':
                    continue
                if row.outcome in ('target', 'other-crash'):
                    fixed_reason = 'target_crash' if row.outcome == 'target' else 'other_crash'
                    break
                if (row.scope == 'target' and not row.fired and not row.trapped
                        and row.hits is not None and (row.hits > 0 or row.outcome == 'normal')):
                    fixed_reason = 'repair_not_observed'
                    break
        try:
            with self._db:
                self._db.execute('INSERT OR IGNORE INTO candidates(id,value) VALUES (?,?)',
                                 (candidate.id, _json(candidate.to_dict())))
                if duplicate is None:
                    # Insert the identity before facts (foreign key), then replace
                    # the empty envelope only for actual host assessments.
                    self._db.execute('INSERT INTO reports(id,candidate_id,epoch_id,mode,value) VALUES (?,?,?,?,?)',
                                     (report.evaluation_id, candidate.id, report.epoch_id, report.mode, b''))
                    if report.mode == 'host':
                        value = self._store_assessment(report)
                        self._db.execute('UPDATE reports SET value=? WHERE id=?', (value, report.evaluation_id))
                if report.mode == 'host':
                    admitted = self._db.execute('INSERT OR IGNORE INTO host_admissions VALUES (?,?,?)',
                                               (candidate.id, report.evaluation_id, candidate.origin))
                    if admitted.rowcount:
                        self._db.execute('''UPDATE report_facts SET origins=(SELECT json_group_array(origin)
                            FROM host_admissions WHERE evaluation_id=?) WHERE report_id=?''',
                            (report.evaluation_id, report.evaluation_id))
                    if duplicate is None:
                        self._db.execute('UPDATE candidates SET latest_report=? WHERE id=?',
                                         (report.evaluation_id, candidate.id))
                        self._db.execute("UPDATE metadata SET value=CAST(value AS INTEGER)+1 WHERE key='evaluations'")
                self._remember_counterexamples(report)
                new_trap = False
                if trapped:
                    witness = report.trap_witness
                    if witness is None:
                        row = next((row for row in report.rows if row.trapped), None)
                        witness = {'evaluation_id': report.evaluation_id,
                                   'case_id': None if row is None else row.id, 'reason': 'predicate-trap'}
                    new_trap = self._db.execute('INSERT OR IGNORE INTO traps VALUES (?,?)',
                                               (candidate.id, _json(witness))).rowcount != 0
                    # Even offline trap witnesses are confirmed generation-wide
                    # counterexamples, but speculative diagnostic rows are not.
                    self._db.executemany('INSERT OR IGNORE INTO counterexamples VALUES (?)',
                        ((row.id,) for row in report.rows if row.trapped))
                    if witness.get('case_id') is not None:
                        self._db.execute('INSERT OR IGNORE INTO counterexamples VALUES (?)', (witness['case_id'],))
                new_fixed = fixed_reason is not None and self._remember_fixed(candidate.id, fixed_reason)
                affected = set()
                if new_trap or new_fixed:
                    affected.update(row[0] for row in self._db.execute('''SELECT e.id FROM epochs e JOIN reports r
                        ON r.id=e.incumbent WHERE r.candidate_id=? AND (? OR e.selected_origin='fixed')''',
                        (candidate.id, new_trap)))
                current = None
                selected = False
                if report.mode == 'host' and not trapped:
                    current = self._fact(report.evaluation_id)
                    best_row = self._db.execute('''SELECT best_report FROM candidate_scopes
                        WHERE candidate_id=? AND epoch_id=?''', (candidate.id, report.epoch_id)).fetchone()
                    best = None if best_row is None else self._fact(best_row[0])
                    selected = best is None or best.evaluation_id == current.evaluation_id
                    if best is not None and best.evaluation_id != current.evaluation_id:
                        # New authorization may make an equally supported, distinct
                        # host assessment eligible. Keep that exact evaluation and
                        # origin; never relabel the old fixed report or lose support.
                        selected = _extends(current, best) or (
                            _covers(current, best) and current.admitted_origin is not None
                            and best.admitted_origin is None)
                    if selected:
                        self._db.execute('INSERT OR REPLACE INTO candidate_scopes VALUES (?,?,?)',
                                         (candidate.id, report.epoch_id, report.evaluation_id))
                        if best is not None and best.evaluation_id != current.evaluation_id:
                            if self._db.execute('SELECT 1 FROM epochs WHERE id=? AND incumbent=?',
                                                (report.epoch_id, best.evaluation_id)).fetchone():
                                affected.add(report.epoch_id)
                for epoch_id in affected:
                    (incumbent_id,) = self._db.execute('''SELECT r.candidate_id FROM epochs e
                        JOIN reports r ON r.id=e.incumbent WHERE e.id=?''', (epoch_id,)).fetchone()
                    self._rerank(epoch_id, incumbent_id)
                if selected and current.admitted_origin is not None and report.epoch_id not in affected:
                    (incumbent_id,) = self._db.execute('SELECT incumbent FROM epochs WHERE id=?',
                                                     (report.epoch_id,)).fetchone()
                    incumbent = None if incumbent_id is None else self._fact(incumbent_id)
                    if incumbent is None or incumbent.admitted_origin is None or _better(current, incumbent):
                        self._set_incumbent(report.epoch_id, current)
        except BaseException:
            self._support_epoch = None
            raise

    def shortlist(self) -> tuple[Candidate, ...]:
        """Stream compact recheck facts, retaining bounded diverse contenders."""
        # Active scope always precedes historical work. Outside it, start with
        # the most recently assessed candidates; never compare different epochs.
        references = self._db.execute('''WITH origins AS (
                SELECT candidate_id,json_group_array(origin) AS value FROM (
                    SELECT candidate_id,origin,MIN(rowid) AS first FROM host_admissions
                    GROUP BY candidate_id,origin ORDER BY first) GROUP BY candidate_id),
            refs AS (
                SELECT r.id,latest.position AS latest_position
                FROM candidates c JOIN reports latest ON latest.id=c.latest_report
                LEFT JOIN candidate_scopes active ON active.candidate_id=c.id AND active.epoch_id=?
                JOIN candidate_scopes historical ON historical.candidate_id=c.id AND historical.epoch_id=latest.epoch_id
                JOIN reports r ON r.id=COALESCE(active.best_report,historical.best_report)
                ORDER BY (r.epoch_id=?) DESC,
                    CASE WHEN r.epoch_id=? THEN r.position END,latest.position DESC LIMIT -1)
            SELECT r.id,r.candidate_id,r.epoch_id,r.position,f.origin,f.accepted,f.support,f.behavior,
                origins.value,fixed.reason,t.candidate_id IS NOT NULL,c.value,e.incumbent,e.selected_origin,
                refs.latest_position
            FROM refs CROSS JOIN reports r ON r.id=refs.id
            CROSS JOIN report_facts f ON f.report_id=r.id
            CROSS JOIN candidates c ON c.id=r.candidate_id
            CROSS JOIN origins ON origins.candidate_id=c.id
            LEFT JOIN fixed_rejections fixed ON fixed.candidate_id=c.id
            LEFT JOIN traps t ON t.candidate_id=c.id
            LEFT JOIN epochs e ON e.id=?''', (self.epoch_id,) * 4)
        champions = {}
        behaviors = ({}, {})
        fallback = ([], [])
        incumbent = None
        for row in references:
            facts = _Facts.restore(row[:11])
            origins = tuple(origin for origin in facts.origins if origin != 'fixed' or not facts.fixed_reason)
            if facts.trapped or not origins:
                continue
            candidate = Candidate.from_dict(json.loads(row[11]))
            origin = facts.origin if facts.origin in origins else origins[0]
            candidate = replace(candidate, origin=origin)
            active = facts.epoch_id == self.epoch_id
            entry = (candidate, facts, row[14])
            if facts.evaluation_id == row[12] and row[13] in origins:
                incumbent = replace(candidate, origin=row[13])
            for origin in origins:
                previous = champions.get(origin)
                # Historical quality is not a score for the active epoch.
                # Its first (most recent) work item wins, even within an old
                # epoch; exact shared-support comparison is active-only.
                if previous is None or (active and _better(facts, previous[1])):
                    champions[origin] = entry
            bucket = 0 if active else 1
            if len(behaviors[bucket]) < self.shortlist_size:
                behaviors[bucket].setdefault((facts.epoch_id, facts.behavior), candidate)
            if len(fallback[bucket]) < self.shortlist_size:
                fallback[bucket].append(candidate)
        selected = []
        covered = set()

        def add(candidate, origin=None):
            if candidate.id not in covered and len(selected) < self.shortlist_size:
                selected.append(replace(candidate, origin=origin) if origin else candidate)
                covered.add(candidate.id)

        if incumbent is not None:
            add(incumbent)
        for origin in ('fixed', 'manual', 'no-llm', 'llm'):
            if origin in champions and champions[origin][1].epoch_id == self.epoch_id:
                add(champions[origin][0], origin)
        for candidate in behaviors[0].values():
            add(candidate)
        for candidate in fallback[0]:
            add(candidate)
        for origin, (candidate, facts, _) in sorted(champions.items(), key=lambda item: item[1][2], reverse=True):
            if facts.epoch_id != self.epoch_id:
                add(candidate, origin)
        for candidate in behaviors[1].values():
            add(candidate)
        for candidate in fallback[1]:
            add(candidate)
        return tuple(selected)
