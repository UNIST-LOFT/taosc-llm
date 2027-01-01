"""Generation-owned evidence and immutable, metadata-only comparison epochs.

Capture bytes are authenticated at admission and explicitly audited by ``verify``.
Owned SQLite payloads are otherwise trusted: opening, polling and sealing never
read a capture BLOB, and lazy restoration uses C's stored-fingerprint constructor.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from types import MappingProxyType
from typing import Iterator

from binradar.branch_runs import BranchRuns
from binradar.binradar_capture import decompress_capture_bytes, encode_capture_bytes
from binradar.gpe_evaluation import (
    SEMANTICS, NEUTRAL, BranchLog, Case, Evaluation, Evaluator, Oracle, Outcome, Recording, Selection,
)
from binradar.gpe_generation import Generation, _output_lock


_FORMAT = 1
_TERMINAL = ('usable', 'truncated', 'unavailable')
_CASE_COLUMNS = ('c.case_id, c.case_json, c.original_json, c.position, c.representative, '
                 'c.state, c.reason, c.evidence_id, c.neutral_json')


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def case_to_dict(case: Case) -> dict:
    data = asdict(case)
    for name in ('input_path', 'endpoint'):
        if data[name] is not None:
            data[name] = str(data[name])
    return data


def case_from_dict(data: dict) -> Case:
    values = dict(data)
    values['oracle'] = Oracle(**values['oracle'])
    for name in ('input_path', 'endpoint'):
        if values.get(name) is not None:
            values[name] = Path(values[name])
    return Case(**values)


def _selection_to_dict(selection: Selection) -> dict:
    return {'descriptor': selection.descriptor.hex(), 'id': selection.id,
            'iteration': selection.iteration, 'statement': selection.statement}


def _selection_from_dict(data: dict) -> Selection:
    return Selection(bytes.fromhex(data['descriptor']), data['id'], data['iteration'],
                     data.get('statement'))


def recording_to_data(recording: Recording, *, compressed_capture: bytes | None = None
                      ) -> tuple[dict, bytes | None]:
    """Encode owned storage; fingerprints always describe the raw recording.

    ``compressed_capture`` may preserve an already decoded/authenticated producer
    stream. It must encode this recording's capture; it is never decoded again.
    """
    capture = recording.capture
    codec = 'raw'
    if capture is not None:
        if (compressed_capture is not None and len(capture) >= 4096
                and len(compressed_capture) < len(capture)):
            capture, codec = compressed_capture, 'zlib'
        else:
            suffix, capture = encode_capture_bytes(capture)
            if suffix.endswith('.zlib'):
                codec = 'zlib'
    log = recording.branch_log
    metadata = {
        'schema_version': _FORMAT, 'context': recording.context,
        'case_identity': recording.case_identity, 'oracle_identity': recording.oracle_identity,
        'actual': _selection_to_dict(recording.actual),
        'branch_log': None if log is None else {
            'selection': _selection_to_dict(log.selection), 'branches': ({'rle': log.branches.encode()} if isinstance(log.branches, BranchRuns) else list(log.branches)),
            'complete': log.complete, 'zero_hits': log.zero_hits},
        'completed': recording.completed,
        'outcome': None if recording.outcome is None else asdict(recording.outcome),
        'gap': recording.gap, 'fingerprint': recording.fingerprint,
        'capture_codec': codec,
    }
    return metadata, capture


def recording_from_data(data: dict, capture: bytes | None) -> Recording:
    """Restore raw trusted pool/cache data without rehashing capture bytes.

    Schema-1 metadata without a codec describes the original raw BLOB format.
    """
    if data['schema_version'] != _FORMAT:
        raise ValueError('incompatible recording format')
    codec = data.get('capture_codec', 'raw')
    if codec == 'zlib':
        if capture is None:
            raise ValueError('compressed recording has no capture')
        capture = decompress_capture_bytes(capture)
    elif codec != 'raw':
        raise ValueError('unsupported recording capture codec')
    log = data['branch_log']
    return Recording(
        context=data['context'], case_identity=data['case_identity'],
        oracle_identity=data['oracle_identity'], actual=_selection_from_dict(data['actual']),
        capture=capture,
        branch_log=None if log is None else BranchLog(
            _selection_from_dict(log['selection']),
            (BranchRuns.decode(log['branches']['rle']) if isinstance(log['branches'], dict) else tuple(log['branches'])),
            log['complete'], log['zero_hits']),
        completed=data['completed'],
        outcome=None if data['outcome'] is None else Outcome(**data['outcome']),
        gap=data['gap'], _trusted_fingerprint=data['fingerprint'])


@dataclass(frozen=True, slots=True)
class CaseEntry:
    case_id: str
    case: Case
    original: dict
    order: int
    representative: bool
    state: str
    reason: str | None
    evidence_id: str | None
    neutral: dict | None


@dataclass(frozen=True, slots=True)
class Epoch:
    epoch_id: str
    generation_id: str
    scope_digest: str
    system_ids: tuple[str, ...]
    function_ids: tuple[str, ...]
    context: str
    poc_case_id: str | None
    exclusions: tuple[MappingProxyType, ...] = field(repr=False, compare=False)
    _payload: str = field(repr=False, compare=False)

    def as_dict(self) -> dict:
        return json.loads(self._payload)


def _epoch(payload: str) -> Epoch:
    data = json.loads(payload)
    body = {key: value for key, value in data.items()
            if key not in ('scope_digest', 'epoch_id', 'parent_epoch')}
    if (data['schema_version'] != _FORMAT or data['verified'] is not False
            or _digest(body) != data['scope_digest']
            or data['epoch_id'] != 'epoch:' + _digest([data['scope_digest'], data['parent_epoch']])):
        raise ValueError('invalid sealed epoch digest')
    return Epoch(data['epoch_id'], data['generation_id'], data['scope_digest'],
                 tuple(data['system_ids']), tuple(data['function_ids']), data['context'],
                 data['poc_case_id'], tuple(map(MappingProxyType, data['exclusions'])), payload)


def _load_frozen_view(value, base: Path):
    """Resolve a pinned reference without ever substituting its physical run."""
    from binradar.frozen_corpus import FrozenView, load_view
    if isinstance(value, FrozenView):
        current = load_view(value.path, verify_inputs=False)
        if current.binding != value.binding or current.run_binding != value.run_binding:
            raise ValueError('frozen view changed after admission')
        return current
    if not isinstance(value, dict):
        return load_view(Path(value), verify_inputs=False)
    path = (base / value['path']).resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != value['sha256']:
        raise ValueError('frozen view receipt checksum mismatch')
    view = load_view(path, verify_inputs=False)
    if (view.binding['view_id'] != value['view_id']
            or view.binding['input_digest'] != value['input_digest']):
        raise ValueError('frozen view reference binding mismatch')
    return view


class EvidencePool:
    def __init__(self, root: Path, generation: Generation, *, create=False,
                 overwrite=False, readonly=False, concrete_run: Path | None = None,
                 threaded=False, execution_policy=None, frozen_view=None):
        if readonly and (create or overwrite):
            raise ValueError('read-only pool cannot create or overwrite')
        self.root = Path(root).resolve()
        self.generation = generation
        self.generation_id = generation.generation_id
        self.frozen_view = None
        reference = generation.manifest.get('frozen_view')
        selection = generation.manifest.get('frozen_inputs')
        if reference is not None or selection is not None:
            if reference is None or selection is None:
                raise ValueError('generation lacks its exact frozen view binding')
            self.frozen_view = _load_frozen_view(
                reference if frozen_view is None else frozen_view, generation.artifact.parent)
            if self.frozen_view.reference(generation.artifact.parent) != reference:
                raise ValueError('generation frozen view reference mismatch')
            if self.frozen_view.binding != selection:
                raise ValueError('generation frozen view binding mismatch')
            if self.frozen_view.run_binding != generation.manifest['run']:
                raise ValueError('generation frozen physical source mismatch')
            if concrete_run is not None and Path(concrete_run).resolve() != self.frozen_view.run:
                raise ValueError('pool concrete source differs from frozen view')
            self._protect(self.frozen_view.source)
            self._protect(self.frozen_view.path)
            self._protect(self.frozen_view.inventory_path)
        elif frozen_view is not None:
            raise ValueError('pool frozen view requires a bound generation')
        self._frozen_rows = None
        self.readonly = readonly
        self._connection = None
        self._writer = None
        self._pinned: Epoch | None = None
        self._counts = self._empty_counts()
        self._policy_checks = {}
        self._cutoff_count = 0
        self._protect(generation.artifact.parent.resolve())
        if concrete_run is not None:
            self._protect(Path(concrete_run).resolve())
        bound = generation.manifest.get('execution_policy')
        if bound is not None and execution_policy is not None:
            from binradar.gpe_policy import execution_identity
            if bound != execution_identity(execution_policy):
                raise ValueError('execution policy differs from frozen generation')
        try:
            if not readonly:
                self._writer = _output_lock(self.root)
                self._writer.__enter__()
            database = self.root / 'pool.sqlite3'
            if overwrite and self.root.exists():
                if not self.root.is_dir():
                    raise ValueError('pool output is not a directory')
                if database.exists():
                    with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)) as old:
                        for (path,) in old.execute('SELECT path FROM protected_paths'):
                            self._protect(Path(path))
                        saved_view = old.execute(
                            "SELECT value_json FROM metadata WHERE name='frozen_view'").fetchone()
                        if saved_view is not None:
                            reference = json.loads(saved_view[0])
                            self._protect((self.root / reference['path']).resolve())
                            view = _load_frozen_view(reference, self.root)
                            self._protect(view.inventory_path)
                shutil.rmtree(self.root)
            if not database.exists():
                if readonly or not (create or overwrite):
                    raise ValueError('evidence pool does not exist; use create=True')
                if self.root.exists() and any(self.root.iterdir()):
                    raise ValueError('nonempty output is not an evidence pool; use overwrite=True')
                self.root.mkdir(parents=True, exist_ok=True)
                new = True
            else:
                new = False
            if new:
                self.evaluator = Evaluator(generation, cache_bytes=0, execution_policy=execution_policy)
            if readonly:
                connection = sqlite3.connect(database.as_uri() + '?mode=ro', uri=True,
                                             isolation_level=None, check_same_thread=not threaded)
                connection.execute('PRAGMA query_only=ON')
            else:
                connection = sqlite3.connect(database, isolation_level=None)
                connection.execute('PRAGMA journal_mode=WAL')
                connection.execute('PRAGMA synchronous=NORMAL')
            self._connection = connection
            connection.row_factory = sqlite3.Row
            connection.execute('PRAGMA foreign_keys=ON')
            saved = None if new else connection.execute(
                'SELECT identity_json FROM pool_info WHERE id=1').fetchone()
            previous = None if saved is None else json.loads(saved[0])
            self.execution_policy = (execution_policy if new else
                                     (previous or {}).get('execution_policy'))
            # Historical pools keep their original unbound context. New callers
            # can bind a receipt without changing any previously admitted cases.
            if not new:
                self.evaluator = Evaluator(generation, cache_bytes=0,
                                           execution_policy=self.execution_policy)
            self.context = self.evaluator.context
            identity = {'schema_version': _FORMAT, 'semantics': SEMANTICS,
                        'generation_id': self.generation_id, 'context': self.context,
                        'gpe_version': 1, 'brgc_version': 1, 'selector_version': 1}
            if self.execution_policy is not None:
                identity['execution_policy'] = self.execution_policy
            if self.frozen_view is not None:
                identity['frozen_inputs'] = self.frozen_view.binding
            if new:
                self._initialize(identity)
            elif previous != identity:
                raise ValueError('incompatible evidence pool generation/context/semantics')
            if not readonly:
                if self.frozen_view is not None:
                    connection.executemany('INSERT OR IGNORE INTO protected_paths VALUES(?)',
                        ((str(path),) for path in (self.frozen_view.path, self.frozen_view.inventory_path)))
                connection.execute('CREATE INDEX IF NOT EXISTS case_pending_label ON cases('
                    "domain,state,json_extract(original_json,'$.classification'),position,case_id)")
            # One metadata aggregate on open; ordinary updates maintain deltas.
            for domain, state, label, representative, number in connection.execute('''
                    SELECT domain,state,json_extract(original_json,'$.classification'),representative,COUNT(*)
                    FROM cases GROUP BY domain,state,json_extract(original_json,'$.classification'),representative'''):
                self._adjust_counts(domain, state, label, representative, number)
                if state == 'unstarted-at-cutoff':
                    self._cutoff_count += number
            self.evaluation_policy(execution_policy)
        except BaseException:
            self.close()
            raise

    def evaluation_policy(self, policy=None):
        """Use this pool's context convention, rejecting semantic overrides."""
        if policy is not None:
            from binradar.gpe_policy import execution_identity
            requested = execution_identity(policy)
            saved = execution_identity(self.evaluator.execution_policy)
            compatible = requested == saved
            if (not compatible and not self.readonly and self.execution_policy is None
                    and not self.generation.manifest.get('execution_policy')
                    and self._connection.execute('SELECT 1 FROM cases LIMIT 1').fetchone() is None
                    and self._connection.execute('SELECT 1 FROM epochs LIMIT 1').fetchone() is None):
                engine = Evaluator(self.generation, cache_bytes=0, execution_policy=policy)
                identity = json.loads(self._connection.execute(
                    'SELECT identity_json FROM pool_info WHERE id=1').fetchone()[0])
                identity.update(context=engine.context, execution_policy=policy)
                try:
                    self._connection.execute('UPDATE pool_info SET identity_json=? WHERE id=1', (_json(identity),))
                except BaseException:
                    engine.close()
                    raise
                previous = self.evaluator
                self.evaluator, self.execution_policy, self.context = engine, policy, engine.context
                previous.close()
                self._policy_checks.clear()
                compatible = True
            if (not compatible and self.execution_policy is None
                    and not self.generation.manifest.get('execution_policy')
                    and all(requested[key] == value for key, value in saved.items()
                            if key not in ('case_timeout', 'memory_mb'))):
                # Old contexts encoded these limits in each SYSTEM case, not
                # in the evaluator context. Check each immutable case once;
                # later live admissions inspect only appended rowids.
                limits = requested['case_timeout'], requested['memory_mb']
                count = self._counts['obligations']
                checked = self._policy_checks.get(limits, (-1, 0, False, True))
                if checked[0] != count:
                    _, position, seen_system, matches = checked
                    if matches:
                        for rowid, domain, timeout, memory in self._connection.execute('''
                                SELECT rowid,domain,json_extract(case_json,'$.timeout'),
                                       json_extract(case_json,'$.memory_mb')
                                FROM cases WHERE rowid>? ORDER BY rowid''', (position,)):
                            position = rowid
                            if domain == 'SYSTEM':
                                seen_system = True
                                if (timeout, memory) != limits:
                                    matches = False
                                    break
                    checked = count, position, seen_system, matches
                    self._policy_checks[limits] = checked
                compatible = checked[2] and checked[3]
            if not compatible:
                raise ValueError('execution policy differs from frozen evidence; prepare and warm a compatible pool')
        return policy if policy is not None and self.execution_policy is not None else self.execution_policy

    def _protect(self, path: Path) -> None:
        if self.root.is_relative_to(path) or path.is_relative_to(self.root):
            raise ValueError('pool output overlaps a generation or input tree')

    def _initialize(self, identity: dict) -> None:
        self._connection.executescript('''
            BEGIN IMMEDIATE;
            CREATE TABLE pool_info (
                id INTEGER PRIMARY KEY CHECK(id=1), identity_json TEXT NOT NULL,
                invalid_reason TEXT);
            CREATE TABLE metadata (name TEXT PRIMARY KEY, value_json TEXT NOT NULL);
            CREATE TABLE protected_paths (path TEXT PRIMARY KEY);
            CREATE TABLE cases (
                case_id TEXT PRIMARY KEY, identity TEXT NOT NULL,
                domain TEXT NOT NULL CHECK(domain IN ('SYSTEM','FUNCTION')),
                case_json TEXT NOT NULL, original_json TEXT NOT NULL,
                position INTEGER NOT NULL, representative INTEGER NOT NULL,
                state TEXT NOT NULL, reason TEXT, evidence_id TEXT, neutral_json TEXT);
            CREATE INDEX case_queue ON cases(domain,state,representative DESC,position,case_id);
            CREATE INDEX case_order ON cases(domain DESC,position,case_id);
            CREATE INDEX case_pending_order ON cases(domain,state,position,case_id);
            CREATE TABLE observations (
                evidence_id TEXT PRIMARY KEY, case_id TEXT NOT NULL REFERENCES cases(case_id),
                revision INTEGER NOT NULL, state TEXT NOT NULL, reason TEXT,
                neutral_json TEXT, recording_json TEXT, capture BLOB,
                UNIQUE(case_id,revision));
            CREATE INDEX observation_owner ON observations(case_id,evidence_id);
            CREATE TABLE epochs (
                sequence INTEGER PRIMARY KEY, epoch_id TEXT NOT NULL UNIQUE,
                scope_digest TEXT NOT NULL, payload_json TEXT NOT NULL);
            CREATE TABLE epoch_members (
                epoch_id TEXT NOT NULL REFERENCES epochs(epoch_id), position INTEGER NOT NULL,
                case_id TEXT NOT NULL REFERENCES cases(case_id),
                evidence_id TEXT NOT NULL REFERENCES observations(evidence_id),
                PRIMARY KEY(epoch_id,position), UNIQUE(epoch_id,case_id));
        ''')
        self._connection.execute('INSERT INTO pool_info(id,identity_json) VALUES(1,?)',
                                 (_json(identity),))
        self._connection.commit()

    def _identity_unique_indexes(self):
        return {row[1] for row in self._connection.execute('PRAGMA index_list(cases)')
                if row[2] and [column[2] for column in self._connection.execute(
                    'PRAGMA index_info(' + '"' + row[1].replace('"', '""') + '"' + ')')] == ['identity']}

    def _share_case_identity(self, prepared):
        # Old pools made execution/cache identity unique, conflating separate
        # original IDs with equal payloads. Upgrade only when such an obligation
        # is actually admitted; read-only and ordinary old pools stay untouched.
        if not hasattr(self, '_unique_identity_indexes'):
            self._unique_identity_indexes = self._identity_unique_indexes()
        if not self._unique_identity_indexes:
            return
        seen = {}
        for row in prepared:
            duplicate = (row[1] in seen and seen[row[1]] != row[0]) or self._connection.execute(
                'SELECT 1 FROM cases WHERE identity=? AND case_id<>? LIMIT 1',
                (row[1], row[0])).fetchone() is not None
            if duplicate:
                break
            seen[row[1]] = row[0]
        else:
            return
        connection = self._connection
        indexes = [row[1] for row in connection.execute(
            "SELECT name,sql FROM sqlite_master WHERE type='index' AND tbl_name='cases'")
            if row[1] is not None and row[0] not in self._unique_identity_indexes]
        # Keep child foreign keys pointing at the same final table name. Copy,
        # swap and index recreation are atomic; no observations/epochs are lost.
        connection.execute('PRAGMA foreign_keys=OFF')
        try:
            connection.execute('BEGIN IMMEDIATE')
            connection.execute('''CREATE TABLE cases_shared_identity (
                case_id TEXT PRIMARY KEY, identity TEXT NOT NULL,
                domain TEXT NOT NULL CHECK(domain IN ('SYSTEM','FUNCTION')),
                case_json TEXT NOT NULL, original_json TEXT NOT NULL,
                position INTEGER NOT NULL, representative INTEGER NOT NULL,
                state TEXT NOT NULL, reason TEXT, evidence_id TEXT, neutral_json TEXT)''')
            connection.execute('INSERT INTO cases_shared_identity('
                'rowid,case_id,identity,domain,case_json,original_json,position,representative,'
                'state,reason,evidence_id,neutral_json) SELECT rowid,* FROM cases')
            connection.execute('DROP TABLE cases')
            connection.execute('ALTER TABLE cases_shared_identity RENAME TO cases')
            for statement in indexes:
                connection.execute(statement)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.execute('PRAGMA foreign_keys=ON')
        self._unique_identity_indexes = set()

    @staticmethod
    def _empty_counts():
        return dict(system=0, function=0, targets=0, normals=0,
                    representative_target=0, obligations=0, completed=0)

    def _adjust_counts(self, domain, state, label, representative, number):
        counts = self._counts
        counts['obligations'] += number
        if state not in ('pending', 'started'):
            counts['completed'] += number
        if state == 'usable':
            counts[domain.lower()] += number
            if domain == 'SYSTEM':
                if label == 'target_crash':
                    counts['targets'] += number
                    if representative:
                        counts['representative_target'] += number
                elif label == 'normal':
                    counts['normals'] += number

    def counts(self) -> dict:
        """Return current admitted scope counts without scanning case metadata."""
        return dict(self._counts)

    def epoch_counts(self, epoch_id: str) -> dict:
        """Reconstruct a sealed scope once, reading metadata but never captures."""
        epoch = self.epoch(epoch_id)
        counts = self._empty_counts()
        counts['system'], counts['function'] = len(epoch.system_ids), len(epoch.function_ids)
        counts['obligations'] = counts['completed'] = counts['system'] + counts['function']
        for label, representative in self._connection.execute('''
                SELECT json_extract(c.original_json,'$.classification'),c.representative
                FROM epoch_members m JOIN cases c ON c.case_id=m.case_id
                WHERE m.epoch_id=? AND c.domain='SYSTEM' ''', (epoch_id,)):
            if label == 'target_crash':
                counts['targets'] += 1
                counts['representative_target'] += bool(representative)
            elif label == 'normal':
                counts['normals'] += 1
        for gap in epoch.exclusions:
            # Producer-domain diagnostics are not admitted case obligations.
            if gap['case_id'].startswith('producer:'):
                continue
            counts['obligations'] += 1
            counts['completed'] += gap['state'] not in ('pending', 'started')
        return counts

    @contextmanager
    def _transaction(self):
        if self.readonly:
            raise ValueError('evidence pool is read-only')
        if self._connection.in_transaction:
            # Internal batch owners commit or roll back every nested operation.
            yield
            return
        self._connection.execute('BEGIN IMMEDIATE')
        saved_counts, saved_cutoff = dict(self._counts), self._cutoff_count
        try:
            yield
            self._connection.commit()
        except BaseException:
            self._connection.rollback()
            self._counts, self._cutoff_count = saved_counts, saved_cutoff
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self) -> None:
        try:
            evaluator = getattr(self, 'evaluator', None)
            if evaluator is not None:
                evaluator.close()
        finally:
            try:
                if self._connection is not None:
                    self._connection.close()
                    self._connection = None
            finally:
                if self._writer is not None:
                    writer, self._writer = self._writer, None
                    writer.__exit__(None, None, None)

    def metadata(self, name: str) -> object | None:
        row = self._connection.execute('SELECT value_json FROM metadata WHERE name=?',
                                       (name,)).fetchone()
        return None if row is None else json.loads(row[0])

    def _metadata_values(self, metadata: dict) -> list[tuple[str, str]]:
        result = []
        for name, value in metadata.items():
            if not isinstance(name, str):
                raise ValueError('metadata names must be strings')
            if name == 'concrete_run' and value is not None:
                self._protect(Path(value).resolve())
            result.append((name, _json(value)))
        return result

    def _write_metadata(self, values: list[tuple[str, str]]) -> None:
        self._connection.executemany('INSERT INTO metadata VALUES(?,?) '
                                     'ON CONFLICT(name) DO UPDATE SET value_json=excluded.value_json', values)
        for name, encoded in values:
            if name == 'concrete_run' and json.loads(encoded) is not None:
                self._connection.execute('INSERT OR IGNORE INTO protected_paths VALUES(?)',
                                         (str(Path(json.loads(encoded)).resolve()),))

    def set_metadata(self, name: str, value) -> None:
        values = self._metadata_values({name: value})
        with self._transaction():
            self._write_metadata(values)

    def assert_valid(self) -> None:
        row = self._connection.execute('SELECT invalid_reason FROM pool_info WHERE id=1').fetchone()
        if row[0] is not None:
            raise ValueError(f'evidence pool invalidated: {row[0]}')

    def invalidate(self, reason: str) -> None:
        if not isinstance(reason, str) or not reason:
            raise ValueError('invalidation requires an explicit reason')
        with self._transaction():
            self._connection.execute('UPDATE pool_info SET invalid_reason=COALESCE(invalid_reason,?) '
                                     'WHERE id=1', (reason,))

    def admit_cases(self, entries: list[dict], *, metadata: dict | None = None) -> list[str]:
        self.assert_valid()
        values = self._metadata_values(metadata or {})
        prepared = []
        for entry in entries:
            case, case_id = entry['case'], entry['case_id']
            if not isinstance(case, Case) or case.context != self.context:
                raise ValueError('case belongs to another generation/context')
            if case.kind == 'SYSTEM':
                valid_id = isinstance(case_id, str) and case_id.startswith('system:') and len(case_id) > 7
                if case.input_path is None or case.input_sha256 is None:
                    raise ValueError('SYSTEM case lacks admitted input identity')
                if self.frozen_view is not None:
                    if self._frozen_rows is None:
                        self._frozen_rows = {f"system:{row['id']}": row for row in self.frozen_view.rows}
                    selected = self._frozen_rows.get(case_id)
                    producer = entry['original'].get('producer_row', {})
                    if (selected is None or case.input_path != selected['path']
                            or case.input_sha256 != selected['sha256']
                            or any(producer.get(key) != selected[key] for key in ('id', 'sha256', 'original'))):
                        raise ValueError('SYSTEM case lies outside exact frozen view')
            elif case.kind == 'FUNCTION':
                valid_id = (case.resident_id is not None and case.mutation_id is not None
                            and case_id == f'function:{case.resident_id}:{case.mutation_id}')
                if not case.execution_sha256 or case.endpoint is None:
                    raise ValueError('FUNCTION case lacks resident execution binding')
            else:
                raise ValueError('unknown evidence domain')
            if not valid_id:
                raise ValueError('invalid domain-scoped case ID')
            if (not isinstance(entry['original'], dict) or type(entry['order']) is not int
                    or type(entry['representative']) is not bool
                    or (entry['representative'] and case.kind != 'SYSTEM')):
                raise ValueError('invalid immutable original case metadata')
            protected = (case.input_path if case.kind == 'SYSTEM' else case.endpoint).resolve()
            # A file under the output would be destroyed by an explicit overwrite.
            if protected.is_relative_to(self.root):
                raise ValueError('pool output overlaps a case input')
            prepared.append((case_id, case.identity, case.kind, _json(case_to_dict(case)),
                             _json(entry['original']), entry['order'], int(entry['representative']),
                             str(protected), entry['original'].get('classification')))
        self._share_case_identity(prepared)
        inserted = []
        try:
            with self._transaction():
                for row in prepared:
                    existing = self._connection.execute(
                        'SELECT case_id,identity,domain,case_json,original_json,position,representative '
                        'FROM cases WHERE case_id=?', (row[0],)).fetchone()
                    if existing is not None:
                        if tuple(existing) != row[:7]:
                            raise ValueError(f'conflicting case admission: {row[0]}')
                        continue
                    if row[6] and self._connection.execute(
                            'SELECT 1 FROM cases WHERE representative=1').fetchone():
                        raise ValueError('conflicting representative SYSTEM case')
                    self._connection.execute(
                        "INSERT INTO cases(case_id,identity,domain,case_json,original_json,position,"
                        "representative,state) VALUES(?,?,?,?,?,?,?,'pending')", row[:7])
                    self._connection.execute('INSERT OR IGNORE INTO protected_paths VALUES(?)', (row[7],))
                    self._adjust_counts(row[2], 'pending', row[8], row[6], 1)
                    inserted.append(row[0])
                self._write_metadata(values)
        except sqlite3.IntegrityError as exc:
            raise ValueError('conflicting case identity') from exc
        return inserted

    @staticmethod
    def _entry(row) -> CaseEntry:
        return CaseEntry(row[0], case_from_dict(json.loads(row[1])), json.loads(row[2]),
                         row[3], bool(row[4]), row[5], row[6], row[7],
                         None if row[8] is None else json.loads(row[8]))

    def _case_status(self, case_id: str):
        return self._connection.execute('SELECT identity,state FROM cases WHERE case_id=?',
                                        (case_id,)).fetchone()

    def case(self, case_id: str, evidence_id: str | None = None) -> CaseEntry:
        if evidence_id is None:
            row = self._connection.execute('SELECT ' + _CASE_COLUMNS + ' FROM cases c WHERE c.case_id=?',
                                           (case_id,)).fetchone()
        else:
            row = self._connection.execute(
                'SELECT c.case_id,c.case_json,c.original_json,c.position,c.representative,'
                'o.state,o.reason,o.evidence_id,o.neutral_json FROM cases c JOIN observations o '
                'ON o.case_id=c.case_id WHERE c.case_id=? AND o.evidence_id=?',
                (case_id, evidence_id)).fetchone()
        if row is None:
            raise ValueError('unknown case or observation revision')
        return self._entry(row)

    def cases(self, *, domain=None, state=None) -> Iterator[CaseEntry]:
        clauses, arguments = [], []
        if domain is not None:
            if domain not in ('SYSTEM', 'FUNCTION'):
                raise ValueError('unknown evidence domain')
            clauses.append('c.domain=?')
            arguments.append(domain)
        if state is not None:
            clauses.append('c.state=?')
            arguments.append(state)
        query = 'SELECT ' + _CASE_COLUMNS + ' FROM cases c'
        if clauses:
            query += ' WHERE ' + ' AND '.join(clauses)
        query += ' ORDER BY c.domain DESC,c.position,c.case_id'
        for row in self._connection.execute(query, arguments):
            yield self._entry(row)

    def claim_pending(self, limit: int, *, priority_ids: tuple[str, ...] = (),
                      next_label: str | None = None) -> tuple[CaseEntry, ...]:
        self.assert_valid()
        if type(limit) is not int or limit < 0:
            raise ValueError('claim limit must be a nonnegative integer')
        if next_label not in (None, 'normal', 'target_crash'):
            raise ValueError('unknown pending label priority')
        with self._transaction():
            selected = []
            # Each query is indexed and bounded; no whole pending inventory is sorted in Python.
            for row in self._connection.execute(
                    "SELECT case_id FROM cases WHERE domain='SYSTEM' AND state='pending' "
                    'AND representative=1 ORDER BY position,case_id LIMIT ?', (limit,)):
                selected.append(row[0])
            for case_id in priority_ids:
                if len(selected) == limit:
                    break
                if case_id in selected:
                    continue
                if self._connection.execute(
                        "SELECT 1 FROM cases WHERE case_id=? AND domain='SYSTEM' AND state='pending'",
                        (case_id,)).fetchone():
                    selected.append(case_id)
            self._connection.executemany("UPDATE cases SET state='started' WHERE case_id=?",
                                         ((case_id,) for case_id in selected))
            while next_label is not None and len(selected) < limit:
                other = 'target_crash' if next_label == 'normal' else 'normal'
                found = None
                for label in (next_label, other):
                    found = self._connection.execute(
                        "SELECT case_id FROM cases WHERE domain='SYSTEM' AND state='pending' "
                        "AND json_extract(original_json,'$.classification')=? "
                        'ORDER BY position,case_id LIMIT 1', (label,)).fetchone()
                    if found is not None:
                        next_label = 'target_crash' if label == 'normal' else 'normal'
                        break
                if found is None:
                    break
                selected.append(found[0])
                self._connection.execute("UPDATE cases SET state='started' WHERE case_id=?", (found[0],))
            if len(selected) < limit:
                remaining = self._connection.execute(
                    "SELECT case_id FROM cases WHERE domain='SYSTEM' AND state='pending' "
                    'ORDER BY position,case_id LIMIT ?', (limit - len(selected),)).fetchall()
                selected.extend(row[0] for row in remaining)
                self._connection.executemany("UPDATE cases SET state='started' WHERE case_id=?", remaining)
            result = tuple(self.case(case_id) for case_id in selected)
        return result

    def begin(self, case_id: str) -> None:
        self.assert_valid()
        with self._transaction():
            changed = self._connection.execute("UPDATE cases SET state='started' "
                                               "WHERE case_id=? AND state='pending'", (case_id,))
            if changed.rowcount != 1:
                raise ValueError('only a pending case can be started')

    def _validate_recording(self, entry: CaseEntry, recording: Recording, *, usable: bool,
                            evaluated: Evaluation | None = None) -> None:
        if (recording.context != self.context or recording.case_identity != entry.case.identity
                or recording.oracle_identity != entry.case.oracle.identity):
            raise ValueError('recording belongs to another generation/case/oracle')
        if usable:
            if (recording.actual.descriptor != NEUTRAL or not recording.completed
                    or recording.outcome is None or recording.gap is not None):
                raise ValueError('usable evidence requires complete neutral outcome and capture')
            result = evaluated or self.evaluator.compare(entry.case, recording.actual, recording)
            if (result.verdict not in ('pass', 'fail') or result.recording is not recording
                    or result.representative != recording.actual or result.outcome != recording.outcome):
                raise ValueError('unusable neutral evidence: ' + (result.reason or result.verdict))

    def finish(self, case_id: str, *, state: str, reason: str | None,
               neutral: dict | None, recording: Recording | None) -> str:
        return self._finish(case_id, state=state, reason=reason, neutral=neutral, recording=recording)

    def _finish(self, case_id: str, *, state: str, reason: str | None, neutral: dict | None,
                recording: Recording | None, evaluated: Evaluation | None = None,
                compressed_capture: bytes | None = None) -> str:
        # Only the owning warm/import path can supply the comparison of this
        # exact frozen recording. Public finish() and verify() authenticate it.
        self.assert_valid()
        if state not in _TERMINAL or (neutral is not None and not isinstance(neutral, dict)):
            raise ValueError('invalid completed evidence state/metadata')
        entry = self.case(case_id)
        if entry.state not in ('started', *_TERMINAL):
            raise ValueError('case must be started before completion')
        if state == 'usable' and (recording is None or neutral is None or reason is not None):
            raise ValueError('usable evidence requires neutral metadata, recording and no gap')
        if state != 'usable' and (not isinstance(reason, str) or not reason):
            raise ValueError('evidence gap requires an explicit reason')
        if recording is not None:
            self._validate_recording(entry, recording, usable=state == 'usable', evaluated=evaluated)
            record_data, capture = recording_to_data(recording, compressed_capture=compressed_capture)
            record_json = _json(record_data)
        else:
            record_json, capture = None, None
        neutral_json = None if neutral is None else _json(neutral)
        with self._transaction():
            revision = self._connection.execute(
                'SELECT COALESCE(MAX(revision),0)+1 FROM observations WHERE case_id=?',
                (case_id,)).fetchone()[0]
            evidence_id = 'evidence:' + _digest([self.context, case_id, revision, state, reason,
                                              neutral, None if recording is None else recording.fingerprint])
            self._connection.execute('INSERT INTO observations VALUES(?,?,?,?,?,?,?,?)',
                                     (evidence_id, case_id, revision, state, reason,
                                      neutral_json, record_json, capture))
            self._connection.execute(
                'UPDATE cases SET state=?,reason=?,evidence_id=?,neutral_json=? WHERE case_id=?',
                (state, reason, evidence_id, neutral_json, case_id))
            label = entry.original.get('classification')
            self._adjust_counts(entry.case.kind, entry.state, label, entry.representative, -1)
            self._adjust_counts(entry.case.kind, state, label, entry.representative, 1)
        return evidence_id

    def cutoff_pending(self, *, unsubmitted=()) -> int:
        self.assert_valid()
        with self._transaction():
            # A deadline may expire while the bounded claim is being read.
            if unsubmitted:
                self._connection.executemany(
                    "UPDATE cases SET state='pending' WHERE case_id=? AND domain='SYSTEM' AND state='started'",
                    ((entry.case_id,) for entry in unsubmitted))
            changed = self._connection.execute(
                "UPDATE cases SET state='unstarted-at-cutoff',reason='unstarted-at-cutoff' "
                "WHERE domain='SYSTEM' AND state='pending'").rowcount
            self._counts['completed'] += changed
            self._cutoff_count += changed
            return changed

    def resume_pending(self) -> int:
        self.assert_valid()
        with self._transaction():
            changed = self._connection.execute(
                "UPDATE cases SET state='pending',reason=NULL WHERE state IN "
                "('started','unstarted-at-cutoff')").rowcount
            self._counts['completed'] -= self._cutoff_count
            self._cutoff_count = 0
            return changed

    def protect_output(self, output: Path) -> None:
        """Check a new writer root against indexed input paths, without reading inputs."""
        output = Path(output).resolve()
        if any(output.is_relative_to(path) or path.is_relative_to(output)
               for path in (self.root, self.generation.artifact.parent.resolve())):
            raise ValueError('output overlaps the evidence pool or generation')
        text = str(output)
        prefix = text.rstrip('/') + '/'
        row = self._connection.execute('''SELECT path FROM protected_paths WHERE path=?
            OR substr(path,1,?)=? OR substr(?,1,length(path)+1)=path||'/' LIMIT 1''',
            (text, len(prefix), prefix, text)).fetchone()
        if row is not None:
            raise ValueError('output overlaps an admitted generation or input')

    def recording_metadata(self, evidence_id: str) -> dict | None:
        """Read owned selector/branch metadata without loading the BRGC BLOB."""
        self.assert_valid()
        row = self._connection.execute(
            'SELECT recording_json FROM observations WHERE evidence_id=?', (evidence_id,)).fetchone()
        if row is None:
            raise ValueError('unknown evidence revision')
        return None if row[0] is None else json.loads(row[0])

    def load_recording(self, evidence_id: str) -> Recording | None:
        self.assert_valid()
        row = self._connection.execute('SELECT recording_json,capture FROM observations WHERE evidence_id=?',
                                       (evidence_id,)).fetchone()
        if row is None:
            raise ValueError('unknown observation revision')
        return None if row[0] is None else recording_from_data(json.loads(row[0]), row[1])

    def seal(self, *, policy: dict | None = None, parent_epoch: str | None = None,
             unavailable_domains: tuple[dict, ...] = ()) -> Epoch:
        """Pin current usable evidence without dropping earlier sealed obligations.

        An explicit older parent names lineage, not reduced generation coverage:
        latest sealed revisions take precedence over that parent's revisions.
        """
        self.assert_valid()
        if policy is not None and not isinstance(policy, dict):
            raise ValueError('epoch policy must be a dictionary')
        with self._transaction():
            latest_row = self._connection.execute(
                'SELECT epoch_id FROM epochs ORDER BY sequence DESC LIMIT 1').fetchone()
            latest = None if latest_row is None else self.epoch(latest_row[0])
            parent = self.epoch(parent_epoch) if parent_epoch is not None else latest
            if parent is not None:
                parent_epoch = parent.epoch_id
            # The newest seal already includes all prior obligations, even
            # when an explicit older parent supplies a different policy.
            previous = latest.as_dict() if latest is not None else None
            inherited = {} if previous is None else {
                member['case_id']: member['evidence_id'] for member in previous['members']}
            if policy is None:
                base = previous if parent is latest else parent.as_dict()
                policy = {} if base is None else base['policy']
            members, exclusions, system_ids, function_ids, residents, oracles = [], [], [], [], {}, []
            poc_case_id = None
            for row in self._connection.execute(
                    'SELECT case_id,domain,case_json,representative,state,reason,evidence_id '
                    'FROM cases ORDER BY domain DESC,position,case_id'):
                case_id, domain, case_json, representative, state, reason, current_id = row
                if representative:
                    poc_case_id = case_id
                evidence_id = inherited.get(case_id)
                if evidence_id is None and state == 'usable':
                    evidence_id = current_id
                if evidence_id is None:
                    exclusions.append({'case_id': case_id, 'domain': domain,
                                       'state': state, 'reason': reason or state})
                    continue
                case = case_from_dict(json.loads(case_json))
                members.append({'case_id': case_id, 'evidence_id': evidence_id})
                (system_ids if domain == 'SYSTEM' else function_ids).append(case_id)
                oracles.append({'case_id': case_id, 'identity': case.oracle.identity,
                                'oracle': asdict(case.oracle)})
                if domain == 'FUNCTION':
                    key = case.resident_id, case.execution_sha256
                    resident = residents.setdefault(key, {
                        'resident_id': case.resident_id,
                        'execution_sha256': case.execution_sha256,
                        'endpoint': str(case.endpoint), 'mutation_ids': [], 'case_ids': []})
                    resident['mutation_ids'].append(case.mutation_id)
                    resident['case_ids'].append(case_id)
            for gap in unavailable_domains:
                if (gap.get('domain') not in ('SYSTEM', 'FUNCTION')
                        or not isinstance(gap.get('reason'), str) or not gap['reason']
                        or gap.get('state') != 'unavailable'
                        or not str(gap.get('case_id', '')).startswith('producer:')
                        or gap.get('count') is not None and
                        (type(gap['count']) is not int or gap['count'] < 0)):
                    raise ValueError('invalid unavailable producer-domain accounting')
                exclusions.append(dict(gap))
            body = {'schema_version': _FORMAT, 'generation_id': self.generation_id,
                    'context': self.context, 'concrete_watermark': self.metadata('concrete_boundary'),
                    'system_ids': system_ids, 'function_ids': function_ids, 'members': members,
                    'exclusions': exclusions, 'residents': list(residents.values()), 'oracles': oracles,
                    'policy': policy,
                    'poc_case_id': poc_case_id, 'verified': False}
            scope_digest = _digest(body)
            if latest is not None and latest.scope_digest == scope_digest:
                return latest
            epoch_id = 'epoch:' + _digest([scope_digest, parent_epoch])
            if parent is not latest and self._connection.execute(
                    'SELECT 1 FROM epochs WHERE epoch_id=?', (epoch_id,)).fetchone():
                return self.epoch(epoch_id)
            payload = _json({**body, 'parent_epoch': parent_epoch,
                             'scope_digest': scope_digest, 'epoch_id': epoch_id})
            self._connection.execute('INSERT INTO epochs(epoch_id,scope_digest,payload_json) VALUES(?,?,?)',
                                     (epoch_id, scope_digest, payload))
            self._connection.executemany('INSERT INTO epoch_members VALUES(?,?,?,?)',
                                         ((epoch_id, index, member['case_id'], member['evidence_id'])
                                          for index, member in enumerate(members)))
            sealed = _epoch(payload)
        self._pinned = sealed
        return sealed

    def epoch(self, epoch_id: str) -> Epoch:
        self.assert_valid()
        if self._pinned is not None and self._pinned.epoch_id == epoch_id:
            return self._pinned
        row = self._connection.execute('SELECT payload_json FROM epochs WHERE epoch_id=?',
                                       (epoch_id,)).fetchone()
        if row is None:
            raise ValueError('unknown sealed epoch')
        result = _epoch(row[0])
        if result.generation_id != self.generation_id or result.context != self.context:
            raise ValueError('epoch belongs to another generation/context')
        self._pinned = result
        return result

    def epoch_cases(self, epoch: Epoch) -> Iterator[CaseEntry]:
        pinned = self.epoch(epoch.epoch_id)
        if pinned is not epoch and (pinned != epoch or pinned._payload != epoch._payload):
            raise ValueError('epoch does not match the stored scope')
        query = ('SELECT c.case_id,c.case_json,c.original_json,c.position,c.representative,'
                 'o.state,o.reason,o.evidence_id,o.neutral_json FROM epoch_members m '
                 'JOIN cases c ON c.case_id=m.case_id JOIN observations o '
                 'ON o.evidence_id=m.evidence_id AND o.case_id=c.case_id '
                 'WHERE m.epoch_id=? ORDER BY m.position')
        for row in self._connection.execute(query, (epoch.epoch_id,)):
            yield self._entry(row)

    def verify(self) -> dict:
        """Explicitly read/hash all stored payloads; never imply FINAL verification."""
        errors = []
        if self.frozen_view is not None:
            try:
                self.frozen_view.validate(audit=True)
            except (OSError, ValueError) as error:
                errors.append('frozen view: ' + str(error))
        for row in self._connection.execute('PRAGMA integrity_check'):
            if row[0] != 'ok':
                errors.append(row[0])
        errors.extend('foreign-key: ' + str(tuple(row)) for row in
                      self._connection.execute('PRAGMA foreign_key_check'))
        reason = self._connection.execute('SELECT invalid_reason FROM pool_info WHERE id=1').fetchone()[0]
        if reason is not None:
            errors.append('pool invalidated: ' + reason)
        case_count = 0
        for entry in self.cases():
            case_count += 1
            if entry.case.context != self.context:
                errors.append(entry.case_id + ': foreign case context')
            if entry.evidence_id is not None:
                try:
                    observed = self.case(entry.case_id, entry.evidence_id)
                    if observed != entry:
                        errors.append(entry.case_id + ': current observation mismatch')
                except ValueError as exc:
                    errors.append(entry.case_id + ': ' + str(exc))
        recording_count = 0
        for row in self._connection.execute(
                'SELECT evidence_id,case_id,state,recording_json,capture FROM observations'):
            try:
                entry = self.case(row[1], row[0])
                if row[3] is None:
                    if row[2] == 'usable':
                        raise ValueError('usable observation has no recording')
                    continue
                recording_count += 1
                restored = recording_from_data(json.loads(row[3]), row[4])
                audited = replace(restored)
                if audited.fingerprint != restored.fingerprint:
                    raise ValueError('stored payload fingerprint mismatch')
                self._validate_recording(entry, audited, usable=row[2] == 'usable')
            except (ValueError, TypeError, KeyError) as exc:
                errors.append(row[0] + ': ' + str(exc))
        epoch_count = 0
        for row in self._connection.execute('SELECT epoch_id,payload_json FROM epochs ORDER BY sequence'):
            epoch_count += 1
            try:
                sealed = _epoch(row[1])
                actual = [dict(member) for member in self._connection.execute(
                    'SELECT case_id,evidence_id FROM epoch_members WHERE epoch_id=? ORDER BY position',
                    (row[0],))]
                if actual != sealed.as_dict()['members']:
                    raise ValueError('sealed membership index mismatch')
                for member in actual:
                    if self.case(member['case_id'], member['evidence_id']).state != 'usable':
                        raise ValueError('sealed member is not usable')
            except (ValueError, TypeError, KeyError) as exc:
                errors.append(row[0] + ': ' + str(exc))
        return {'ok': not errors, 'cases': case_count, 'recordings': recording_count,
                'epochs': epoch_count, 'errors': errors, 'verified': False}
