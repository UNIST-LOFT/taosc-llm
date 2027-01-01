"""Single-writer subject checkpoints and crash-safe admission accounting.

The journal owns its SQLite files, not producer trees, search archives, selectors
or captures. Explicit semantic versions, rather than Python sources, bind resume.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import sqlite3
import time


VERSION = 1
_DATABASE = 'coordinator.sqlite3'
_RESERVED = frozenset({'current_epoch', 'last_completed_epoch', 'lifecycle', 'final_result'})


class JournalError(ValueError):
    """Incompatible identity, ownership, clock or journal transition."""


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _identity_binding(identity):
    if identity.get('format') != 'gpe-subject-v2':
        return identity
    binding = {key: value for key, value in identity.items() if key not in
               ('workers', 'slice_seconds', 'policy', 'planner_timeout', 'post_reconcile_reserve')}
    if 'execution_policy' in binding:
        from binradar.gpe_policy import execution_identity
        binding['execution_policy'] = execution_identity(binding['execution_policy'])
    return binding


def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative')
    return float(value)


@dataclass(frozen=True, slots=True)
class Limits:
    end: float = 7200
    collect: float = 6300
    search: float = 6900
    drain: float = 60
    cleanup: float = 60
    max_evaluations: int = 512

    def __post_init__(self):
        for name in ('end', 'collect', 'search', 'drain', 'cleanup'):
            object.__setattr__(self, name, _nonnegative(getattr(self, name), name))
        if not (0 <= self.collect <= self.search < self.end
                or self.end == self.collect == self.search == self.drain == self.cleanup == 0):
            raise ValueError('deadlines require T_collect <= T_search < T_end')
        if type(self.max_evaluations) is not int or self.max_evaluations < 0:
            raise ValueError('max_evaluations must be a nonnegative integer')


def schedule_limits(end=7200, *, collect=None, search=None, drain=None, cleanup=None,
                    max_evaluations=512):
    """Derive phase offsets inside, rather than in addition to, the subject clock."""
    end = _nonnegative(end, 'subject timeout')
    limits = Limits(end=end,
        collect=end - min(900., end / 8) if collect is None else collect,
        search=end - min(300., end / 24) if search is None else search,
        drain=min(60., end / 120) if drain is None else drain,
        cleanup=min(60., end / 120) if cleanup is None else cleanup,
        max_evaluations=max_evaluations)
    if limits.drain <= 0 or limits.cleanup <= 0 or limits.search > end - limits.cleanup:
        raise ValueError('schedule must leave positive drain and cleanup inside subject timeout')
    return limits


def _host_binding():
    # Linux boot identity makes monotonic values comparable across processes,
    # but never across a reboot or a copied journal on another host.
    try:
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:
        boot = None
    return {'host': os.uname().nodename, 'boot': boot}


class Journal:
    def __init__(self, root, identity, limits=Limits(), *, overwrite=False, extend_budget=False,
                 protected_paths=(), clock=time.monotonic, wall_clock=time.time):
        if not isinstance(identity, dict):
            raise TypeError('journal identity must be a dict')
        if not isinstance(limits, Limits):
            raise TypeError('limits must be Limits')
        self.root = Path(root).resolve()
        self.identity = json.loads(_json(identity))
        self.limits = limits
        self._clock, self._wall_clock = clock, wall_clock
        self._host = _host_binding()
        self._closed = False
        self._db = self._lock = None
        self._values = {'metadata': {}, 'state': {}}
        self._protected = sorted({str(Path(path).resolve()) for path in protected_paths})
        self._check_paths(self._protected)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self._lock = (self.root / 'coordinator.lock').open('a+b')
            try:
                fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise JournalError('coordinator already has an active writer') from exc
            path = self.root / _DATABASE
            if path.exists():
                with closing(sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)) as previous:
                    row = previous.execute("SELECT value FROM metadata WHERE key='protected_paths'").fetchone()
                    saved_paths = [] if row is None else json.loads(row[0])
                self._check_paths(saved_paths)
                self._protected = sorted(set(self._protected).union(saved_paths))
            if overwrite:
                # Keep the lock inode stable and never recursively remove root.
                for suffix in ('', '-wal', '-shm'):
                    (self.root / (_DATABASE + suffix)).unlink(missing_ok=True)
            self._db = sqlite3.connect(path)
            self._db.execute('PRAGMA journal_mode=WAL')
            self._db.execute('PRAGMA synchronous=NORMAL')
            self._db.execute('PRAGMA foreign_keys=ON')
            self._db.executescript('''
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events (
                    sequence INTEGER PRIMARY KEY, elapsed REAL NOT NULL,
                    event TEXT NOT NULL, detail TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS work (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, evaluations INTEGER NOT NULL,
                    search_seconds REAL NOT NULL, started REAL NOT NULL,
                    finished REAL, payload TEXT NOT NULL, result TEXT);
                CREATE TABLE IF NOT EXISTS epochs (
                    id TEXT PRIMARY KEY, parent TEXT REFERENCES epochs(id),
                    started REAL NOT NULL, completed REAL, archive TEXT, detail TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS processes (
                    id TEXT PRIMARY KEY, binding TEXT NOT NULL, state TEXT NOT NULL);
            ''')
            amendment = None
            old = self._metadata('identity')
            if old is None:
                now, wall = self._read_clocks()
                self._anchor = {'host': self._host, 'monotonic': now, 'wall': wall, 'elapsed': 0.0}
                with self._db:
                    for key, value in (('version', VERSION), ('identity', self.identity),
                                       ('limits', asdict(limits)), ('protected_paths', self._protected),
                                       ('clock', self._anchor), ('evaluations', 0), ('search_seconds', 0.0)):
                        self._put('metadata', key, value)
                    self._put('state', 'lifecycle', 'active')
                    self._event('created', {'identity': self.identity}, 0.0)
            else:
                if self._metadata('version') != VERSION:
                    raise JournalError('incompatible coordinator semantic version')
                if _json(_identity_binding(old)) != _json(_identity_binding(self.identity)):
                    raise JournalError('incompatible coordinator identity/generation')
                saved_limits = self._metadata('limits')
                if saved_limits != asdict(limits):
                    if (not extend_budget or self.completed or limits.end <= saved_limits['end']
                            or limits.max_evaluations < saved_limits['max_evaluations']):
                        raise JournalError('incompatible coordinator limits/configuration; active budget extension requires --extend-budget')
                    amendment = saved_limits
                if self.completed:
                    self._anchor = self._metadata('clock')
                else:
                    self._restore_clock()
                    with self._db:
                        self._put('metadata', 'clock', self._anchor)
                        self._put('metadata', 'protected_paths', self._protected)
            self._last_monotonic = self._anchor['monotonic']
            if amendment is not None:
                self._extend_limits(amendment)
            if old is not None and old != self.identity and not self.completed:
                self.checkpoint({'resume_configuration': self.identity}, event='scheduling-updated')
        except BaseException:
            self._release()
            raise

    def _extend_limits(self, previous):
        delta = self.limits.end - previous['end']
        with self._transaction('budget-extended', {'previous': previous, 'requested': asdict(self.limits)}):
            self._put('metadata', 'limits', asdict(self.limits))
            hard_end = self.get('hard_end', previous['end']) + delta
            self._put('state', 'hard_end', min(self.limits.end, hard_end))
            effective = self.get('effective_limits')
            if effective is not None:
                effective.update({key: min(getattr(self.limits, key), effective[key] + delta)
                                  for key in ('end', 'collect', 'search')})
                effective.update(drain=self.limits.drain, cleanup=self.limits.cleanup,
                                 max_evaluations=self.limits.max_evaluations)
                self._put('state', 'effective_limits', effective)
            reserve = self.get('reconciliation_reserve')
            if reserve is not None:
                reserve.update({key: min(getattr(self.limits, key), reserve[key] + delta)
                                for key in ('collect', 'search') if key in reserve})
                self._put('state', 'reconciliation_reserve', reserve)

    def _check_paths(self, paths):
        for value in paths:
            path = Path(value).resolve()
            if self.root.is_relative_to(path) or path.is_relative_to(self.root):
                raise JournalError('coordinator output overlaps a protected source/input tree')

    def _read_clocks(self):
        return (_nonnegative(self._clock(), 'monotonic clock'),
                _nonnegative(self._wall_clock(), 'wall clock'))

    def _restore_clock(self):
        saved = self._metadata('clock')
        now, wall = self._read_clocks()
        same_boot = (self._host['boot'] is not None and self._host == saved['host'])
        if same_boot:
            delta = now - saved['monotonic']
            if delta < 0:
                raise JournalError('monotonic clock regression prevents safe subject resume')
        else:
            # No comparable monotonic origin: count all wall downtime, never
            # grant a fresh subject allowance after reboot or migration.
            delta = wall - saved['wall']
            if delta < 0:
                raise JournalError('wall clock moved backwards; refusing budget reset')
        self._anchor = {'host': self._host, 'monotonic': now, 'wall': wall,
                        'elapsed': saved['elapsed'] + delta}

    def _timepoint(self):
        self._ensure_open()
        if self.completed:
            return dict(self._anchor)
        now, wall = self._read_clocks()
        delta = now - self._anchor['monotonic']
        if now < self._last_monotonic:
            raise JournalError('monotonic clock regression prevents safe subject accounting')
        # Observations, including uncommitted ones, establish progression.
        # Wall time is checkpointed only for a future cross-boot fallback.
        self._last_monotonic = now
        return {'host': self._host, 'monotonic': now, 'wall': wall,
                'elapsed': self._anchor['elapsed'] + delta}

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError('coordinator journal is closed')

    def _ensure_mutable(self):
        self._ensure_open()
        if self.completed:
            raise JournalError('completed coordinator journal is immutable')

    def _value(self, table, key, default=None):
        cache = self._values[table]
        if key not in cache:
            row = self._db.execute(f'SELECT value FROM {table} WHERE key=?', (key,)).fetchone()
            cache[key] = None if row is None else row[0]
        return default if cache[key] is None else json.loads(cache[key])

    def _metadata(self, key):
        return self._value('metadata', key)

    def _put(self, table, key, value):
        encoded = _json(value)
        self._db.execute(f'INSERT INTO {table} VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                         (key, encoded))
        self._values[table][key] = encoded

    def _event(self, event, detail, elapsed):
        if not isinstance(event, str) or not event:
            raise ValueError('event must be a nonempty string')
        self._db.execute('INSERT INTO events(elapsed,event,detail) VALUES (?,?,?)',
                         (elapsed, event, _json(detail)))

    @contextmanager
    def _transaction(self, event, detail=None, *, point=None):
        self._ensure_mutable()
        point = self._timepoint() if point is None else point
        try:
            with self._db:
                yield point['elapsed']
                self._put('metadata', 'clock', point)
                self._event(event, detail, point['elapsed'])
        except BaseException:
            for cache in self._values.values():
                cache.clear()
            raise

    def get(self, key, default=None):
        self._ensure_open()
        return self._value('state', key, default)

    def set(self, key, value):
        self.checkpoint({key: value})

    def checkpoint(self, changes=None, *, event='checkpoint', detail=None):
        changes = {} if changes is None else changes
        if not isinstance(changes, dict) or any(not isinstance(key, str) for key in changes):
            raise TypeError('checkpoint changes must be a string-keyed dict')
        if _RESERVED.intersection(changes):
            raise JournalError('reserved lifecycle/epoch state requires a journal transition')
        with self._transaction(event, detail):
            for key, value in changes.items():
                self._put('state', key, value)

    def append(self, event, detail=None):
        self.checkpoint(event=event, detail=detail)

    def events(self):
        self._ensure_open()
        return [{'sequence': row[0], 'elapsed': row[1], 'event': row[2], 'detail': json.loads(row[3])}
                for row in self._db.execute('SELECT sequence,elapsed,event,detail FROM events ORDER BY sequence')]

    @property
    def completed(self):
        return self.get('lifecycle') == 'completed'

    @property
    def final_result(self):
        return self.get('final_result')

    def elapsed(self):
        return self._timepoint()['elapsed']

    def remaining(self, boundary='end'):
        return max(0.0, self._boundary(boundary) - self.elapsed())

    def tighten_remaining(self, remaining, *, rescale=True):
        """Return runtime limits without changing the requested resume configuration.

        Phase arguments are ceilings, not fixed amounts to subtract from a shorter
        dispatcher window. Persist absolute offsets so resume cannot refund time.
        """
        saved = self.get('effective_limits')
        if self.completed:
            return self.limits if saved is None else Limits(**saved)
        end = self.get('hard_end', self.limits.end)
        if remaining is not None:
            remaining = _nonnegative(remaining, 'remaining timeout')
            end = min(end, self.elapsed() + remaining)
        if end == self.limits.end and saved is None:
            return self.limits
        if rescale and end:
            ceilings = asdict(schedule_limits(end))
        else:
            # A destination child already received the parent's remaining phase
            # offsets. Tighten its hard end without subtracting those gaps again.
            cleanup = min(self.limits.cleanup, end)
            search = max(0., end - cleanup)
            if end and search == end:
                search = math.nextafter(end, 0.)
            ceilings = {'collect': search, 'search': search,
                        'drain': end, 'cleanup': cleanup}
        effective = {'end': end, 'max_evaluations': self.limits.max_evaluations}
        for name in ('collect', 'search', 'drain', 'cleanup'):
            effective[name] = min(getattr(self.limits, name), ceilings[name],
                                  getattr(self.limits, name) if saved is None else saved[name])
        if saved != effective or end != self.get('hard_end', self.limits.end):
            self.checkpoint({'hard_end': end, 'effective_limits': effective}, event='window-tightened')
        return Limits(**effective)

    def _boundary(self, boundary):
        if boundary not in ('collect', 'search', 'end'):
            raise ValueError('unknown subject deadline boundary')
        effective = self.get('effective_limits')
        limit = getattr(self.limits, boundary) if effective is None else effective[boundary]
        phase_pause = self.get('paired_seconds', 0.0) if boundary != 'end' else 0.0
        return min(limit + phase_pause, self.get('hard_end', self.limits.end),
                   self.get('reconciliation_reserve', {}).get(boundary, limit) + phase_pause)

    def deadline(self, boundary='end'):
        point = self._timepoint()
        return point['monotonic'] + self._boundary(boundary) - point['elapsed']

    @property
    def deadlines(self):
        point = self._timepoint()
        origin = point['monotonic'] - point['elapsed']
        return {name: origin + self._boundary(name) for name in ('collect', 'search', 'end')}

    def budget(self):
        self._ensure_open()
        return {'elapsed': self.elapsed(), 'evaluations': self._metadata('evaluations'),
                'search_seconds': self._metadata('search_seconds'),
                'reconcile_seconds': self._metadata('reconcile_seconds') or 0.0,
                'max_evaluations': self.limits.max_evaluations}

    def reserve(self, work_id, *, kind, evaluations=0, search_seconds=0.0, payload=None):
        if not isinstance(work_id, str) or not work_id or not isinstance(kind, str) or not kind:
            raise ValueError('work ID and kind must be nonempty strings')
        if type(evaluations) is not int or evaluations < 0:
            raise ValueError('evaluations must be a nonnegative integer')
        search_seconds = _nonnegative(search_seconds, 'search_seconds')
        self._ensure_mutable()
        if self._db.execute('SELECT 1 FROM work WHERE id=?', (work_id,)).fetchone():
            raise JournalError('work ID already reserved; reconcile its persisted work instead')
        if kind == 'reconcile':
            boundary, seconds_key = 'end', 'reconcile_seconds'
        else:
            boundary = 'search' if evaluations or search_seconds or kind in ('search', 'evaluation') else 'collect'
            seconds_key = 'search_seconds'
        point = self._timepoint()
        elapsed = point['elapsed']
        spent_evaluations = self._metadata('evaluations')
        spent_seconds = self._metadata(seconds_key) or 0.0
        if (elapsed >= self._boundary(boundary)
                or spent_evaluations + evaluations > self.limits.max_evaluations
                or (kind != 'reconcile' and spent_seconds + search_seconds > self._boundary('search'))):
            return False
        with self._transaction('work-reserved', {'work_id': work_id, 'kind': kind}, point=point) as elapsed:
            self._db.execute('INSERT INTO work VALUES (?,?,?,?,?,NULL,?,NULL)',
                             (work_id, kind, evaluations, search_seconds, elapsed, _json(payload)))
            self._put('metadata', 'evaluations', spent_evaluations + evaluations)
            self._put('metadata', seconds_key, spent_seconds + search_seconds)
        return True

    def finish(self, work_id, result=None, *, search_seconds=None, interrupted=False):
        """Settle measured completion; interrupted/unknown work keeps its reservation."""
        self._ensure_mutable()
        row = self._db.execute('SELECT search_seconds,finished,kind FROM work WHERE id=?', (work_id,)).fetchone()
        if row is None or row[1] is not None:
            raise JournalError('work is absent or already finished')
        charged = row[0] if search_seconds is None else _nonnegative(search_seconds, 'search_seconds')
        if interrupted:
            charged = max(row[0], charged)
        seconds_key = 'reconcile_seconds' if row[2] == 'reconcile' else 'search_seconds'
        with self._transaction('work-finished', {'work_id': work_id}) as elapsed:
            self._db.execute('UPDATE work SET search_seconds=?,finished=?,result=? WHERE id=?',
                             (charged, elapsed, _json(result), work_id))
            self._put('metadata', seconds_key, (self._metadata(seconds_key) or 0.0) + charged - row[0])

    def pending(self):
        self._ensure_open()
        return [{'id': row[0], 'kind': row[1], 'evaluations': row[2], 'search_seconds': row[3],
                 'started': row[4], 'payload': json.loads(row[5])}
                for row in self._db.execute('SELECT id,kind,evaluations,search_seconds,started,payload '
                                            'FROM work WHERE finished IS NULL ORDER BY rowid')]

    @property
    def current_epoch(self):
        return self.get('current_epoch')

    @property
    def last_completed_epoch(self):
        return self.get('last_completed_epoch')

    def transition_epoch(self, epoch_id, *, parent=None, archive=None, detail=None):
        self._ensure_mutable()
        if not isinstance(epoch_id, str) or not epoch_id:
            raise ValueError('epoch ID must be a nonempty string')
        if parent is None:
            parent = self.current_epoch
        if self._db.execute('SELECT 1 FROM epochs WHERE id=?', (epoch_id,)).fetchone():
            raise JournalError('epoch already admitted; use its persisted checkpoint')
        if parent is not None:
            if not isinstance(parent, str) or not parent:
                raise ValueError('parent epoch ID must be a nonempty string')
            if not self._db.execute('SELECT 1 FROM epochs WHERE id=?', (parent,)).fetchone():
                raise JournalError('parent epoch has not been admitted')
        with self._transaction('epoch-started', {'epoch_id': epoch_id, 'parent': parent}) as elapsed:
            self._db.execute('INSERT INTO epochs VALUES (?,?,?,NULL,?,?)',
                             (epoch_id, parent, elapsed, _json(archive), _json(detail)))
            self._put('state', 'current_epoch', epoch_id)

    def complete_epoch(self, epoch_id, *, archive=None, detail=None):
        self._ensure_mutable()
        row = self._db.execute('SELECT completed FROM epochs WHERE id=?', (epoch_id,)).fetchone()
        if row is None:
            raise JournalError('only an admitted epoch can complete')
        if row[0] is not None:
            return
        with self._transaction('epoch-completed', {'epoch_id': epoch_id, 'archive': archive,
                                                   'detail': detail}) as elapsed:
            self._db.execute('UPDATE epochs SET completed=?,archive=COALESCE(?,archive) WHERE id=?',
                             (elapsed, None if archive is None else _json(archive), epoch_id))
            # Sealing can run ahead of asynchronous search. Admission order,
            # not completion time, identifies the newest completed checkpoint.
            latest = self._db.execute('SELECT id FROM epochs WHERE completed IS NOT NULL '
                                      'ORDER BY rowid DESC LIMIT 1').fetchone()[0]
            self._put('state', 'last_completed_epoch', latest)

    def record_process(self, process_id, record):
        self._ensure_mutable()
        if not isinstance(process_id, str) or not process_id or not isinstance(record, dict):
            raise ValueError('process ID and ownership record are required')
        encoded = _json(record)
        previous = self._db.execute('SELECT binding FROM processes WHERE id=?', (process_id,)).fetchone()
        if previous is not None:
            if previous[0] != encoded:
                raise JournalError('process/resident ID cannot acquire a new ownership binding')
            return
        with self._transaction('process-owned', {'process_id': process_id}):
            self._db.execute('INSERT INTO processes VALUES (?,?,?)', (process_id, encoded, '{}'))

    def update_process(self, process_id, changes):
        if not isinstance(changes, dict):
            raise TypeError('process changes must be a dict')
        with self._transaction('process-checkpoint', {'process_id': process_id}):
            row = self._db.execute('SELECT state FROM processes WHERE id=?', (process_id,)).fetchone()
            if row is None:
                raise JournalError('process has no owned binding')
            state = json.loads(row[0])
            state.update(changes)
            self._db.execute('UPDATE processes SET state=? WHERE id=?', (_json(state), process_id))

    def processes(self):
        self._ensure_open()
        return [{'id': row[0], 'binding': json.loads(row[1]), 'state': json.loads(row[2])}
                for row in self._db.execute('SELECT id,binding,state FROM processes ORDER BY rowid')]

    def complete(self, result):
        self._ensure_open()
        if self.completed:
            if _json(result) != _json(self.final_result):
                raise JournalError('completed coordinator outcome is immutable')
            return self.final_result
        with self._transaction('completed'):
            self._put('state', 'final_result', result)
            self._put('state', 'lifecycle', 'completed')
        self._anchor = self._metadata('clock')
        return self.final_result

    def _release(self):
        if self._db is not None:
            self._db.close()
            self._db = None
        if self._lock is not None:
            self._lock.close()
            self._lock = None
        self._closed = True

    def close(self):
        if self._closed:
            return
        try:
            if not self.completed:
                self.checkpoint(event='closed')
        finally:
            self._release()

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.close()
        else:
            # The saved host binding accounts for downtime without a final
            # write. Never replace the original failure with a clock error.
            self._release()
