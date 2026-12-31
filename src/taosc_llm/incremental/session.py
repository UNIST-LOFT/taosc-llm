"""One GPE execution path for fixed, manual, enumerated and model proposals."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import wraps
from itertools import chain, zip_longest
import math
from pathlib import Path
import tempfile
from threading import RLock
import time

from binradar.gpe_capture import read_capture
from binradar.gpe_evaluation import NEUTRAL
from binradar.gpe_generation import _output_lock
from binradar.gpe_selection import Observation, decide, fixed_templates, pre_action_key

from .archive import Archive
from .evaluation import EpochEvaluator, EvaluationStopped, _digest
from .model import Candidate, Report, Row
from .store import CaseEntry, EvidencePool


class SearchLimit(EvaluationStopped):
    """No new evaluation may be admitted; completed evidence remains usable."""


def _owned(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._mutex:
            if self._closed:
                raise ValueError('synthesis session is closed')
            return method(self, *args, **kwargs)
    return call


@dataclass(frozen=True, slots=True)
class CaseView:
    id: str
    domain: str
    scope: str
    gap: str | None
    entry: CaseEntry


def _scope(entry):
    if entry.case.kind == 'SYSTEM':
        classification = entry.original.get('classification')
        return {'normal': 'normal', 'target_crash': 'target', 'other_crash': 'other-crash'}.get(classification)
    outcome = (entry.neutral or {}).get('outcome') or {}
    return {'resident-normal': 'normal', 'resident-target-crash': 'target',
            'resident-other-crash': 'other-crash'}.get(outcome.get('kind'))


class Session:
    """Serialized host owner; model callbacks cannot execute or change its scope.

    The private read-only pool connection permits Pi's worker thread to read
    frozen evidence. One reentrant mutex serializes all cache/archive access;
    warm writers retain their original, separate calling-thread ownership.
    """
    def __init__(self, pool: EvidencePool, *, epoch_id: str, output: Path,
                 cache_dir: Path, shortlist_size=8, overwrite=False):
        self._mutex = RLock()
        self._closed = False
        self._resources = ExitStack()
        self.output = Path(output).resolve()
        cache_dir = Path(cache_dir).resolve()
        self.generation = pool.generation
        self._frames = OrderedDict()
        self._frame_bytes = 0
        self._neutral_counts = {}
        self._pending = ()
        self.scope_revision = 0
        self._deadline = None
        self._evaluation_limit = None
        self._sweep_key = None
        self._active_sweep = False
        self._settled = set()
        self._proposal_frontier = self._fixed_frontier = None
        self._next_proposal = self._next_fixed = None
        try:
            pool.protect_output(self.output)
            pool.protect_output(cache_dir)
            if cache_dir == self.output or self.output.is_relative_to(cache_dir):
                raise ValueError('synthesis output overlaps the private cache root')
            self.pool = self._resources.enter_context(EvidencePool(
                pool.root, self.generation, readonly=True, threaded=True))
            self.evaluator = self._resources.enter_context(EpochEvaluator(self.pool, cache_dir, threaded=True))
            if overwrite:
                # Preserve unrelated files and reusable case caches. Lock before
                # removing only owned search/publication records.
                with _output_lock(self.output):
                    for name in ('archive.sqlite3', 'archive.sqlite3-wal', 'archive.sqlite3-shm',
                                 'candidate.json', 'candidate.brgm', 'selector.json', 'search.json'):
                        (self.output / name).unlink(missing_ok=True)
            elif self.output.exists() and not (self.output / 'archive.sqlite3').exists():
                if any(path != cache_dir for path in self.output.iterdir()):
                    raise ValueError('nonempty synthesis output; use explicit overwrite')
            self.archive = self._resources.enter_context(Archive(
                self.output, self.pool.generation_id, self.pool.context,
                shortlist_size=shortlist_size, threaded=True))
            self.epoch_id: str
            self.scope_digest: str
            self._pin(epoch_id)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self._mutex:
            if not self._closed:
                self._closed = True
                self.scope_revision += 1
                self._frames.clear()
                self._proposal_frontier = self._fixed_frontier = None
                self._resources.close()

    def _pin(self, epoch_id):
        epoch = self.pool.epoch(epoch_id)
        previous = self.archive.epoch_id
        entries = self.evaluator._bind_entries(epoch)
        self.scope_revision += 1
        self.epoch_id, self.scope_digest = epoch.epoch_id, epoch.scope_digest
        self.epoch = epoch
        self.cases = tuple(CaseView(entry.case_id, entry.case.kind.lower(), scope or 'other-crash',
            None if scope is not None else 'original-classification-unavailable', entry)
            for entry, scope in zip(entries, map(_scope, entries)))
        self.has_target = any(case.scope == 'target' and case.gap is None for case in self.cases)
        self._cases = {case.id: case for case in self.cases}
        self._frames.clear()
        self._frame_bytes = 0
        self._neutral_counts.clear()
        if previous != epoch_id:
            self._sweep_key = None
            self._settled.clear()
            self._proposal_frontier = self._fixed_frontier = None
            self._next_proposal = self._next_fixed = None
            self._pending = self.archive.shortlist() if previous is not None else ()
        else:
            saved = self.archive.state('recheck')
            queued = saved['candidates'] if saved and saved['epoch_id'] == epoch_id else ()
            self._pending = tuple(Candidate.from_dict(item) for item in queued
                                  if item['origin'] in self.archive.origins(item['id']))
        self.archive.begin_epoch(epoch_id, epoch.scope_digest)
        self._save_pending()
        if previous is not None and previous != epoch_id:
            from .publication import withdraw
            withdraw(self)
        qasan = 'qasan_system' in self.generation.manifest
        self._qasan_fault = self.pool.metadata('concrete_target_fault') if qasan else None
        self.oracle_basis = {
            'system': 'qasan-main-v2' if qasan else 'native-neutral-signal-signature',
            'system_cross_engine_fault_identity': 'same-engine' if qasan else 'not-established',
            'function': 'committed-attempt-1-typed-resident-fault',
            'original_labels': 'unchanged; separate from neutral observations',
        }
        self._signal = next((case.entry.neutral['outcome']['value'] for case in self.cases
                             if case.domain == 'system' and case.scope == 'target'
                             and (case.entry.neutral or {}).get('outcome', {}).get('kind') == 'signal'), None)

    @_owned
    def advance(self, epoch_id: str, *, recheck=True):
        if epoch_id != self.epoch_id:
            self._pin(epoch_id)
        if recheck:
            return self.reconcile()
        return ()

    @property
    @_owned
    def incumbent(self):
        self.pool.assert_valid()
        while (report := self.archive.incumbent) is not None:
            trap = self.evaluator.trap(report.descriptor)
            if trap is None:
                return report
            self.archive.record(report.with_veto(trap))
            self._withdraw_veto(report.candidate)
        return None

    def _withdraw_veto(self, candidate):
        trap = self.archive.rejected(candidate.id)
        if not trap and not self.archive.fixed_rejected(candidate.id):
            return
        path = self.output / 'candidate.json'
        if path.exists():
            import json
            published = json.loads(path.read_bytes())['candidate']
            if published['id'] == candidate.id and (trap or published['origin'] == 'fixed'):
                from .publication import withdraw
                withdraw(self)

    def _admit_evaluation(self):
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise SearchLimit('search admission deadline reached')
        if self._evaluation_limit is not None and self.archive.evaluations >= self._evaluation_limit:
            raise SearchLimit('cumulative evaluation limit reached')

    @_owned
    def evaluate(self, statement: str, *, execute=True, origin='manual') -> Report:
        candidate = Candidate.create(self.pool, statement, origin)
        if execute:
            self._admit_evaluation()
            if not getattr(self, '_reserved', False):
                self.archive.set_state('pending', {'epoch_id': self.epoch_id, 'candidate': candidate.to_dict()})
        capture = (origin != 'fixed' or 'qasan_system' not in self.generation.manifest
                   or candidate.descriptor == NEUTRAL)
        raw = (self.evaluator.evaluate(self.epoch_id, candidate.selection, execute=execute) if capture else
               self.evaluator.evaluate(self.epoch_id, candidate.selection, execute=execute, capture=False))
        report = self.assess(candidate, raw)
        self.archive.record(report)
        self._withdraw_veto(candidate)
        if execute:
            self._settle_proposal(candidate)
            self.archive.set_state('pending', None)
        return report.with_veto(self.archive.trap_witness(candidate.id), self.archive.fixed_reason(candidate.id))

    def _try_fixed(self, statement):
        try:
            return self.evaluate(statement, origin='fixed'), None
        except SearchLimit:
            raise
        except (OSError, ValueError, RuntimeError) as error:
            # A settled trial gap is not interrupted work. Never consume a
            # producer invalidation or erase an unrelated pending submission.
            self.pool.assert_valid()
            pending = self.archive.state('pending')
            if (pending and pending['epoch_id'] == self.epoch_id
                    and pending['candidate']['origin'] == 'fixed'
                    and pending['candidate']['statement'] == statement):
                self.archive.set_state('pending', None)
            self._settle_proposal(Candidate.create(self.pool, statement, 'fixed'))
            return None, str(error)

    def _recheck(self, candidate):
        if candidate.origin == 'fixed':
            report, _ = self._try_fixed(candidate.statement)
            return report
        return self.evaluate(candidate.statement, origin=candidate.origin)

    def _neutral_hits(self, case):
        if case.id not in self._neutral_counts:
            count = (case.entry.neutral or {}).get('branch_count')
            if count is None:
                metadata = self.pool.recording_metadata(case.entry.evidence_id)
                log = metadata['branch_log'] if metadata is not None else None
                count = len(log['branches']) if log is not None and log['complete'] else None
            self._neutral_counts[case.id] = count
        return self._neutral_counts[case.id]

    def _outcome(self, case, raw):
        outcome = raw.get('outcome')
        if raw['verdict'] not in ('pass', 'fail') or outcome is None or case.gap:
            return None
        kind = outcome['kind']
        if kind in ('normal', 'resident-normal', 'qasan-normal'):
            return 'normal'
        if kind == 'qasan-crash':
            if self._qasan_fault is None or outcome['value'] is None:
                return None
            return 'target' if outcome['value'] == self._qasan_fault else 'other-crash'
        if kind == 'resident-target-crash':
            return 'target'
        if kind == 'resident-other-crash':
            return 'other-crash'
        if kind == 'signal':
            neutral = (case.entry.neutral or {}).get('outcome') or {}
            signal = neutral.get('value') if case.scope == 'target' and neutral.get('kind') == 'signal' else self._signal
            return 'target' if signal is not None and outcome['value'] == signal else 'other-crash'
        return None

    @_owned
    def assess(self, candidate: Candidate, evaluation: dict) -> Report:
        self.pool.assert_valid()
        if (candidate != Candidate.create(self.pool, candidate.statement, candidate.origin)
                or evaluation['generation_id'] != self.pool.generation_id
                or evaluation['epoch_id'] != self.epoch_id or evaluation['scope_digest'] != self.scope_digest
                or evaluation['descriptor'] != candidate.descriptor.hex()
                or evaluation['candidate_id'] != candidate.id or evaluation['iteration'] != 0
                or evaluation['verified'] is not False):
            raise ValueError('candidate evaluation is outside the current frozen scope')
        raw_rows = evaluation['cases']
        if (len(raw_rows) != len(self.cases) or
                {row['case_id']: row['evidence_id'] for row in raw_rows} !=
                {case.id: case.entry.evidence_id for case in self.cases}):
            raise ValueError('evaluation does not cover exact sealed membership')
        rows = []
        for raw, activity in self.evaluator._activities(raw_rows):
            case = self._cases[raw['case_id']]
            if raw['case_identity'] != case.entry.case.identity:
                raise ValueError('evaluation case identity mismatch')
            hits, fired, trapped = activity['hits'], activity['fired'], activity['trapped']
            if case.gap:
                hits, fired = None, False
            outcome = self._outcome(case, raw)
            neutral_hits = self._neutral_hits(case) if hits is not None else None
            regression = (None if case.scope != 'normal' or hits is None or neutral_hits is None else
                          hits != neutral_hits or fired or trapped)
            reason = case.gap or activity.get('reason')
            if outcome is None or hits is None:
                reason = reason or raw.get('reason') or 'incomplete-case-evidence'
            rows.append(Row(case.id, case.domain, case.scope, outcome, hits, fired, trapped,
                            regression, reason, case.entry.case.identity, case.entry.evidence_id))
        observations = (Observation(row.scope, row.outcome, row.hits, row.fired, row.trapped) for row in rows)
        trap = evaluation['candidate_admission']['trap_witness']
        report = Report(candidate, self.pool.generation_id, self.pool.context, self.epoch_id,
                        self.scope_digest, evaluation['report_id'], evaluation['evaluation_mode'], tuple(rows),
                        tuple(dict(item) for item in self.epoch.exclusions),
                        evaluation['candidate_admission']['rejected'] or any(row.trapped for row in rows),
                        trap, asdict(decide(observations)), dict(self.oracle_basis))
        return report.with_veto(self.evaluator.trap(candidate.descriptor) or self.archive.trap_witness(candidate.id),
                                self.archive.fixed_reason(candidate.id))

    @_owned
    def frames(self, case_id):
        self.pool.assert_valid()
        case = self._cases.get(case_id)
        if case is None or case.gap:
            raise ValueError('neutral case is outside this usable epoch')
        cached = self._frames.pop(case_id, None)
        if cached is not None:
            self._frames[case_id] = cached
            return cached[0]
        record = self.pool.load_recording(case.entry.evidence_id)
        if record is None or record.actual.descriptor != NEUTRAL or record.capture is None:
            raise ValueError('neutral evidence is unavailable')
        capture = read_capture(record.capture, self.generation.binding, record.actual.id, record.actual.iteration)
        if (not capture.complete or record.branch_log is None or not record.branch_log.complete
                or tuple(frame.branch for frame in capture.records) != record.branch_log.branches):
            raise ValueError('neutral capture/vector mismatch')
        size = len(record.capture) * 4 + len(capture.records) * (4096 if self.generation.plan.projection else 512)
        if size <= 32 * 1024 * 1024:
            while self._frames and self._frame_bytes + size > 32 * 1024 * 1024:
                _, (_, old_size) = self._frames.popitem(last=False)
                self._frame_bytes -= old_size
            self._frames[case_id] = (capture.records, size)
            self._frame_bytes += size
        return capture.records

    def samples(self):
        priority = (self.epoch.poc_case_id, *self.archive.counterexamples)

        def samples_for(scope):
            seen = set()
            ordinary = (() if scope == 'other-crash' else
                        (case.id for case in self.cases if case.scope == scope))
            for identity in chain(priority, ordinary):
                case = self._cases.get(identity)
                if not case or case.scope != scope or case.gap or identity in seen:
                    continue
                seen.add(identity)
                try:
                    frames = self.frames(identity)
                except (OSError, ValueError):
                    continue
                for frame in frames[:2]:
                    yield scope, frame

        # Prioritize the representative and counterexamples within each label;
        # even a full backlog of misses must leave room for normal controls.
        emitted = 0
        for group in zip_longest(samples_for('target'), samples_for('normal'), samples_for('other-crash')):
            for sample in group:
                if sample is not None:
                    yield sample
                    emitted += 1
                    if emitted == 64:
                        return

    def _begin_sweep(self, mode, weakness, fixed_first, max_atoms, beam_width):
        key = _digest([self.epoch_id, mode, weakness, fixed_first, max_atoms, beam_width])
        if key != self._sweep_key:
            self._sweep_key = key
            self._settled = set(self.archive._db.execute(
                'SELECT origin,candidate_id FROM proposal_traversal WHERE sweep=?', (key,)))
            self._proposal_frontier = self._fixed_frontier = None
            self._next_proposal = self._next_fixed = None
        self._active_sweep = True

    def _settle_proposal(self, candidate):
        if not self._active_sweep or candidate.origin not in ('fixed', 'no-llm'):
            return
        identity = (candidate.origin, candidate.id)
        if identity not in self._settled:
            with self.archive._db:
                self.archive._db.execute('INSERT OR IGNORE INTO proposal_traversal VALUES (?,?,?)',
                    (self._sweep_key, *identity))
            self._settled.add(identity)

    def _fixed_candidates(self, weakness):
        if not self._active_sweep:
            yield from fixed_templates(weakness, self.generation)
            return
        if self._fixed_frontier is None:
            self._fixed_frontier = iter(fixed_templates(weakness, self.generation))
        while True:
            if self._next_fixed is None:
                self._next_fixed = next(self._fixed_frontier, None)
            if self._next_fixed is None:
                return
            candidate = Candidate.create(self.pool, self._next_fixed, 'fixed')
            if ('fixed', candidate.id) not in self._settled:
                yield self._next_fixed
            self._next_fixed = None

    def _save_pending(self):
        self.archive.set_state('recheck', {'epoch_id': self.epoch_id,
                               'candidates': [candidate.to_dict() for candidate in self._pending]})

    @_owned
    def reconcile(self):
        reports = []
        while self._pending:
            candidate = self._pending[0]
            try:
                # evaluate() owns admission. A consumer may reuse an already
                # completed host assessment without spending another admission.
                if not self.archive.rejected(candidate.id):
                    report = self._recheck(candidate)
                    if report is not None:
                        reports.append(report)
            except SearchLimit:
                break
            self._pending = self._pending[1:]
            self._save_pending()
        return tuple(reports)

    def search(self, *, mode='no-llm', weakness=None, statement=None, max_evaluations=512,
               timeout=10800, max_atoms=1024, beam_width=12, rounds=4, provider_env=None,
               fixed_first=True, publish_result=True, operation_timeout=3600,
               stopped_guards=(), trap_vetoes=None):
        if (mode not in ('manual', 'no-llm', 'llm') or type(max_evaluations) is not int
                or max_evaluations < 0 or not math.isfinite(timeout) or timeout <= 0
                or isinstance(operation_timeout, bool) or not math.isfinite(operation_timeout)
                or not 0 < operation_timeout <= 3600):
            raise ValueError('invalid search mode or cumulative limits')
        if mode == 'manual' and not statement:
            raise ValueError('manual mode requires a full GPE statement')
        # Only the host coordinator supplies these scheduling/rejection facts.
        # They never transfer a successful outcome between action generations.
        self._stopped_fixed = frozenset(stopped_guards)
        if trap_vetoes:
            import json
            with self.evaluator._cache.db:
                self.evaluator._cache.db.executemany('INSERT OR IGNORE INTO traps VALUES (?,?,?)',
                    ((self.pool.context, bytes.fromhex(descriptor), json.dumps(witness, sort_keys=True))
                     for descriptor, witness in trap_vetoes.items()))
        started = time.monotonic()
        spent = self.archive.state('spent_seconds', 0.0)
        self._deadline = started + max(0, timeout - spent)
        self._evaluation_limit = max_evaluations
        result, selected = {'verified': False, 'mode': mode, 'epoch_id': self.epoch_id}, None
        reason = 'exhausted'
        limited = False
        if mode != 'manual':
            self._begin_sweep(mode, weakness, fixed_first, max_atoms, beam_width)
        try:
            if mode != 'manual':
                self.reconcile()
                pending = self.archive.state('pending')
                if pending is not None and pending['epoch_id'] == self.epoch_id:
                    candidate = Candidate.from_dict(pending['candidate'])
                    self._recheck(candidate)
            if mode == 'manual':
                selected = self.evaluate(statement, origin='manual')
                reason = 'manual-evaluated'
            elif not self.has_target:
                reason = 'missing-usable-neutral-target'
            else:
                if fixed_first:
                    _, selected, result['trials'] = fixed_trials((self,), weakness)
                    if selected is not None:
                        reason = 'fixed-qualified'
                if selected is None:
                    incumbent = self.incumbent
                    if incumbent is not None and self._objective_floor(incumbent):
                        selected, reason = incumbent, 'observed-epoch-optimum'
                if selected is None and mode == 'no-llm':
                    from ..no_llm.gpe import ProposalPreparationTimeout, proposals
                    while True:
                        self._admit_evaluation()
                        if self._proposal_frontier is None:
                            self._proposal_frontier = iter(proposals(self.generation.plan, self.samples(),
                                max_atoms=max_atoms, beam_width=beam_width, deadline=lambda: self._deadline))
                        if self._next_proposal is None:
                            try:
                                self._next_proposal = next(self._proposal_frontier, None)
                            except ProposalPreparationTimeout:
                                self._proposal_frontier = None
                                raise SearchLimit('search admission deadline reached') from None
                        if self._next_proposal is None:
                            break
                        candidate = Candidate.create(self.pool, self._next_proposal, 'no-llm')
                        if (('no-llm', candidate.id) in self._settled
                                or self.archive.rejected(candidate.id)
                                or _digest([pre_action_key(self.generation), candidate.descriptor.hex()])
                                   in self._stopped_fixed):
                            self._next_proposal = None
                            continue
                        self.evaluate(self._next_proposal, origin='no-llm')
                        self._next_proposal = None
                        best = self.incumbent
                        if best is not None and self._objective_floor(best):
                            reason = 'observed-epoch-optimum'
                            break
                elif selected is None and mode == 'llm':
                    self._admit_evaluation()
                    if provider_env is None or not 1 <= rounds <= 16:
                        raise ValueError('LLM fallback requires a provider file and 1–16 rounds')
                    from ..gpe_model import (
                        InvalidProposal, ModelOperationCancelled, ModelOperationDeadline, propose,
                    )
                    seen = set()
                    for _ in range(rounds):
                        self._admit_evaluation()
                        operation = self.archive.state('model_operations', 0) + 1
                        self.archive.set_state('model_operations', operation)
                        directory = Path(tempfile.mkdtemp(prefix=f'model-{operation:06d}-', dir=self.output))
                        try:
                            proposal = propose(self, provider_env, directory,
                                deadline=min(self._deadline, time.monotonic() + operation_timeout),
                                cancelled=getattr(self, '_model_cancelled', None))
                        except ModelOperationDeadline as error:
                            raise SearchLimit('model-operation-deadline') from error
                        except ModelOperationCancelled as error:
                            raise SearchLimit('coordinator-operation-boundary') from error
                        except InvalidProposal:
                            result.setdefault('invalid_proposal_rounds', []).append(operation)
                            reason = 'invalid-proposal'
                            continue
                        if proposal is None:
                            reason = 'abstained'
                            break
                        candidate = Candidate.create(self.pool, proposal, 'llm')
                        if (_digest([pre_action_key(self.generation), candidate.descriptor.hex()])
                                in self._stopped_fixed):
                            reason = 'guard-independent-rejection'
                            continue
                        if candidate.id in seen:
                            reason = 'repeated-proposal'
                            break
                        seen.add(candidate.id)
                        self.evaluate(proposal, origin='llm')
                        if self.incumbent is not None and self._objective_floor(self.incumbent):
                            reason = 'observed-epoch-optimum'
                            break
                if selected is None:
                    selected = self.incumbent
        except SearchLimit as error:
            reason, limited = str(error), True
            if mode != 'manual':
                selected = self.incumbent
        finally:
            self.archive.set_state('spent_seconds', spent + time.monotonic() - started)
            self._deadline = self._evaluation_limit = None
            self._active_sweep = False
        unassessed = (limited and self.archive._db.execute(
            "SELECT 1 FROM reports WHERE epoch_id=? AND mode='host' LIMIT 1",
            (self.epoch_id,)).fetchone() is None)
        result.update(reason=reason, evaluations=self.archive.evaluations,
                      spent_seconds=self.archive.state('spent_seconds'),
                      candidate=None, status='partial' if unassessed else 'no_candidate')
        if selected is not None and not selected.rejected and any(row.outcome is not None for row in selected.rows):
            if publish_result:
                from .publication import publish
                result['candidate'] = publish(self, selected)
            else:
                result['candidate'] = selected.to_dict()
            result['status'] = 'evaluated'
        elif publish_result:
            from .publication import _withdraw_invalid
            _withdraw_invalid(self)
        self.archive.set_state('last_result', {
            'epoch_id': self.epoch_id, 'mode': mode, 'status': result['status'], 'reason': reason,
            'candidate_id': selected.candidate.id if result['candidate'] is not None else None,
            'evaluation_id': selected.evaluation_id if result['candidate'] is not None else None,
            'verified': False})
        return result

    @staticmethod
    def _objective_floor(report):
        # Exclusions describe the producer backlog, not admitted obligations.
        # Keep them in coverage; a new seal rechecks the incumbent.
        return (bool(report.rows) and not report.rejected
                and all(row.outcome is not None and row.outcome != 'target' and row.hits is not None
                        and not row.trapped for row in report.rows)
                and all(row.outcome == 'normal' and row.hits is not None and row.regression is False
                        for row in report.rows if row.scope == 'normal')
                and all(row.outcome == 'normal' and row.fired and not row.trapped
                        for row in report.rows if row.scope == 'target'))


def fixed_trials(sessions, weakness, *, deadline=None, max_evaluations=None):
    """Try approved generations; guard-wide stops never stop synthesis.

    Each session owns its artifact and warmed evidence. The optional admission
    count is shared by this entire ordered trial pass, not reset per action.
    """
    stopped, trials = set(), []
    admitted = 0
    for session in sessions:
        stopped.update(getattr(session, '_stopped_fixed', ()))
        stops = session.archive.state('fixed_stops', {})
        stopped.update(stops)
        environment = pre_action_key(session.generation)
        for statement in session._fixed_candidates(weakness):
            candidate = Candidate.create(session.pool, statement, 'fixed')
            key = _digest([environment, candidate.descriptor.hex()])
            record = {'generation_id': session.generation.generation_id,
                      'destination': session.generation.destination, 'statement': statement}
            if key in stopped:
                trials.append({**record, 'status': 'skipped', 'reason': 'guard-independent-rejection'})
                continue
            fixed_reason = session.archive.fixed_reason(candidate.id)
            if fixed_reason == 'normal_repair_fired':
                stopped.add(key)
            if fixed_reason or session.archive.rejected(candidate.id):
                trials.append({**record, 'status': 'skipped', 'reason': 'previously-rejected'})
                continue
            incumbent = session.incumbent
            if (incumbent is not None and incumbent.candidate.id == candidate.id
                    and incumbent.candidate.origin == 'fixed' and incumbent.qualification['accepted']):
                trials.append({**record, 'status': 'evaluated', 'evaluation_id': incumbent.evaluation_id,
                               'decision': incumbent.qualification, 'reused': True})
                return session, incumbent, trials
            if deadline is not None and time.monotonic() >= deadline:
                trials.append({**record, 'status': 'gap', 'reason': 'trial-admission-deadline'})
                continue
            if max_evaluations is not None and admitted >= max_evaluations:
                trials.append({**record, 'status': 'gap', 'reason': 'trial-evaluation-limit'})
                continue
            before = session.archive.evaluations
            try:
                report, error = session._try_fixed(statement)
            except SearchLimit as limit:
                if deadline is None and max_evaluations is None:
                    raise
                trials.append({**record, 'status': 'gap', 'reason': str(limit)})
                continue
            admitted += session.archive.evaluations - before
            if report is None:
                trials.append({**record, 'status': 'gap', 'reason': error})
                continue
            decision = report.qualification
            trials.append({**record, 'status': 'evaluated', 'evaluation_id': report.evaluation_id,
                           'decision': decision})
            if decision['stop_guard']:
                stopped.add(key)
                stops[key] = report.evaluation_id
                session.archive.set_state('fixed_stops', stops)
            if decision['accepted'] and not report.rejected:
                return session, report, trials
    return None, None, trials
