"""One GPE execution path for fixed, manual, enumerated and model proposals."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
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


_NO_LLM_ALGORITHM = 'gpe-beam-atoms-v5'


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
                 cache_dir: Path, shortlist_size=8, overwrite=False, execution_policy=None,
                 workers=4):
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
        self._retained_operations = []
        self._model_feedback = []
        self._provider_stats = {}
        self._search_accounting = {}
        self._sample_ids = []
        self._sample_positions = {}
        try:
            pool.protect_output(self.output)
            pool.protect_output(cache_dir)
            if cache_dir == self.output or self.output.is_relative_to(cache_dir):
                raise ValueError('synthesis output overlaps the private cache root')
            self.pool = self._resources.enter_context(EvidencePool(
                pool.root, self.generation, readonly=True, threaded=True))
            self.evaluator = self._resources.enter_context(EpochEvaluator(
                self.pool, cache_dir, threaded=True, execution_policy=execution_policy,
                workers=workers, execution_deadline=lambda: self._deadline))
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
        # Never join a Pi thread while holding the mutex its last tool may need.
        for operation in self._retained_operations:
            operation.finish()
        self._retained_operations.clear()
        with self._mutex:
            if not self._closed:
                self._closed = True
                self.scope_revision += 1
                self._frames.clear()
                self._proposal_frontier = self._fixed_frontier = None
                self._resources.close()

    def finish_feedback(self, result, *, deadline):
        """One opt-in tool-free review; diagnostic failures cannot change the verdict."""
        import sqlite3
        from ..bridge import _SETTLEMENT_SECONDS
        try:
            return self._finish_feedback(result, deadline=deadline - _SETTLEMENT_SECONDS)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, sqlite3.Error, KeyboardInterrupt) as error:
            for operation in self._retained_operations:
                operation.finish()
            self._retained_operations.clear()
            feedback = {'status': 'failed', 'reason': 'cancelled' if isinstance(error, KeyboardInterrupt)
                        else 'feedback-preparation-or-persistence-error'}
            result['session_feedback'] = feedback
            return feedback

    def _finish_feedback(self, result, *, deadline):
        if not getattr(self, '_session_feedback_enabled', False):
            return {'status': 'disabled'}
        selected = self.incumbent
        eligible = selected is not None and result.get('candidate') is not None
        decision = (self.epoch_id, selected.candidate.id if eligible else None)
        if (getattr(self, '_feedback_decision', None) == decision
                or self.archive.state('feedback_decision') == list(decision)):
            feedback = self.archive.state('session_feedback', {
                'status': 'skipped', 'reason': 'original-session-unavailable'})
            result['session_feedback'] = feedback
            return feedback
        chosen = None
        if eligible:
            chosen = next((item for item in reversed(self._retained_operations)
                if item.epoch_id == self.epoch_id and item.statement is not None
                and Candidate.create(self.pool, item.statement, 'llm').id == selected.candidate.id), None)
        feedback = {'status': 'skipped', 'reason': 'original-session-unavailable'}
        self.archive.set_state('feedback_decision', list(decision))
        for operation in self._retained_operations:
            prompt = None
            if operation is chosen and time.monotonic() < deadline:
                import json
                prompt = ('The host decision is frozen and cannot be changed. Review this original session '
                    'once in Markdown, without tools or execution. Discuss evidence limitations; '
                    'this is not independent FINAL verification. Host decision data: ' + json.dumps({
                        'status': result.get('status'), 'reason': result.get('reason'),
                        'verified': False, 'candidate': selected.statement,
                        'assessment': selected.summary()}))
            value = operation.finish(prompt, deadline=deadline)
            if operation is chosen:
                feedback = value if prompt is not None else {'status': 'skipped', 'reason': 'time-expired'}
        self._retained_operations.clear()
        self.archive.set_state('session_feedback', feedback)
        self._feedback_decision = decision
        result['session_feedback'] = feedback
        return feedback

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
        self._sample_positions.clear()
        saved_feedback = self.archive.state('model_feedback', {})
        self._model_feedback = (saved_feedback.get('items', [])
            if saved_feedback.get('epoch_id') == epoch_id else [])
        self._provider_stats = self.archive.state('provider_accounting', {})
        self._search_accounting = self.archive.state('search_accounting', {})
        saved_policy = self.archive.state('search_policy', {})
        self._sample_ids = saved_policy.get('sample_ids', []) if saved_policy.get('epoch_id') == epoch_id else []
        self._provider_configuration = saved_policy.get('model_configuration', {})
        if previous != epoch_id:
            for operation in self._retained_operations:
                operation.finish()
            self._retained_operations.clear()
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
        if execute:
            origins = self._search_accounting.setdefault('proposals_by_origin', {})
            origins[origin] = origins.get(origin, 0) + 1
            self._search_accounting['host_admissions'] = self._search_accounting.get('host_admissions', 0) + 1
        self.evaluator.last_stats = {}
        try:
            options = {'execute': execute, 'stop_on_fixed_rejection': origin == 'fixed'}
            if not capture:
                options['capture'] = False
            raw = self.evaluator.evaluate(self.epoch_id, candidate.selection, **options)
        finally:
            if execute:
                stats = self.evaluator.last_stats
                for key in ('case_cache_hits', 'case_evaluations', 'executed_cases', 'offline_reuses'):
                    self._search_accounting[key] = self._search_accounting.get(key, 0) + stats.get(key, 0)
                self._search_accounting['report_cache_hits'] = self._search_accounting.get('report_cache_hits', 0) + int(stats.get('report_cache_hit', False))
                coordinated = self.archive.state('coordinator_admissions')
                if coordinated is not None:
                    self._search_accounting['host_admissions'] = coordinated
                self.archive.set_state('search_accounting', self._search_accounting)
        report = self.assess(candidate, raw)
        self.archive.record(report)
        self._withdraw_veto(candidate)
        if execute:
            self._settle_proposal(candidate)
            self.archive.set_state('pending', None)
        report = report.with_veto(self.archive.trap_witness(candidate.id), self.archive.fixed_reason(candidate.id))
        if self._fixed_qualified(report):
            self.archive.set_state('qualified_fixed', {'epoch_id': self.epoch_id,
                'evaluation_id': report.evaluation_id, 'candidate': candidate.to_dict()})
        return report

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
                if log is not None and log['complete']:
                    from binradar.branch_runs import BranchRuns
                    branches = log['branches']
                    count = len(BranchRuns.decode(branches['rle']) if isinstance(branches, dict) else branches)
                else:
                    count = None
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
        offline_program = None
        if evaluation['evaluation_mode'] == 'offline':
            from binradar.gpe_capture import decode_program
            offline_program = decode_program(candidate.descriptor, self.generation.plan)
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
            prediction = {}
            if offline_program is not None:
                from binradar.gpe_capture import evaluate_program
                try:
                    recorded = self.frames(case.id)
                    predicted_fired = predicted_trapped = False
                    for frame in recorded:
                        branch = evaluate_program(offline_program, frame)
                        predicted_fired |= branch == 1
                        predicted_trapped |= branch == 2
                    divergence = raw.get('first_divergence')
                    prediction = {'predicted_fired': predicted_fired,
                        'predicted_trapped': predicted_trapped, 'predicted_hits': len(recorded),
                        'divergence_index': divergence,
                        'prediction_reason': ('pre-divergence-trap' if raw['verdict'] == 'rejected'
                            else 'branch-divergence' if divergence is not None
                            else 'complete-vector-equivalent' if raw['verdict'] in ('pass', 'fail')
                            else 'prediction-unavailable')}
                except (OSError, ValueError):
                    prediction = {'divergence_index': raw.get('first_divergence'),
                                  'prediction_reason': 'evidence-unavailable'}
            rows.append(Row(case.id, case.domain, case.scope, outcome, hits, fired, trapped,
                            regression, reason, case.entry.case.identity, case.entry.evidence_id,
                            **prediction))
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
                or len(capture.records) != len(record.branch_log.branches)
                or any(frame.branch != branch for frame, branch in zip(capture.records, record.branch_log.branches))):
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

        def case_hits(case, alternate=False):
            try:
                frames = self.frames(case.id)
            except (OSError, ValueError):
                return
            if not frames:
                return
            # Visit every recorded hit when discovering distinct states: a long
            # repeated prefix must not hide a late cutpoint. Retain only bounded
            # distinct representatives, then evenly spaced fallback positions.
            indices = self._sample_positions.get(case.id)
            if indices is None:
                seen, distinct = set(), []
                for index, frame in enumerate(frames):
                    signature = (frame.regs, frame.mem, frame.operands, frame.status,
                                 frame.observations, frame.observation_status, frame.stack,
                                 frame.heap, frame.denied, frame.life,
                                 getattr(frame.projection, 'data', frame.projection))
                    if signature not in seen:
                        seen.add(signature)
                        distinct.append(index)
                        if len(distinct) == 64:
                            break
                indices = tuple(dict.fromkeys([*distinct, len(frames) - 1,
                    *(i * (len(frames) - 1) // 63 for i in range(64))]))[:64]
                self._sample_positions[case.id] = indices
            for position in range(len(indices)):
                index = indices[position ^ 1 if alternate and len(indices) > 1 and position < 2 else position]
                identity = {'case_id': case.id, 'hit_index': index, 'scope': case.scope}
                if identity not in self._sample_ids:
                    self._sample_ids.append(identity)
                yield case.scope, frames[index]

        def samples_for(scope):
            from ..no_llm.gpe import _round_robin
            seen, streams = set(), []
            ordinary = (() if scope == 'other-crash' else
                        (case.id for case in self.cases if case.scope == scope))
            for identity in chain(priority, ordinary):
                case = self._cases.get(identity)
                if not case or case.scope != scope or case.gap or identity in seen:
                    continue
                stream = case_hits(case, alternate=bool(len(seen) % 2))
                # Give priority evidence two distinct-state opportunities even
                # when a busy population would otherwise fill the hit cap.
                if identity in priority:
                    for _ in range(2):
                        sample = next(stream, None)
                        if sample is None:
                            break
                        yield sample
                seen.add(identity)
                streams.append(stream)
                if len(streams) == 32:
                    yield from _round_robin(streams)
                    streams.clear()
            yield from _round_robin(streams)

        emitted = 0
        for group in zip_longest(samples_for('target'), samples_for('normal'), samples_for('other-crash')):
            for sample in group:
                if sample is not None:
                    yield sample
                    emitted += 1
                    if emitted == 64:
                        return

    def _begin_sweep(self, mode, weakness, fixed_first, max_atoms, beam_width):
        algorithm = _NO_LLM_ALGORITHM if mode == 'no-llm' else mode
        key = _digest([self.epoch_id, mode, weakness, fixed_first, max_atoms, beam_width, algorithm])
        if key != self._sweep_key:
            self._sweep_key = key
            self._settled = set(self.archive._db.execute(
                'SELECT origin,candidate_id FROM proposal_traversal WHERE sweep=?', (key,)))
            self._proposal_frontier = self._fixed_frontier = None
            self._next_proposal = self._next_fixed = None
            self._prediction_counterexamples = tuple(self.archive.counterexamples)
        self._active_sweep = True

    def _settle_proposal(self, candidate):
        pending = tuple(item for item in self._pending
                        if (item.id, item.origin) != (candidate.id, candidate.origin))
        if pending != self._pending:
            self._pending = pending
            self._save_pending()
        counterexamples = tuple(self.archive.counterexamples)
        if counterexamples != getattr(self, '_prediction_counterexamples', counterexamples):
            # Newly witnessed failures can distinguish prediction aliases even
            # without an epoch transition. Settled admissions remain settled.
            self._proposal_frontier = None
            self._next_proposal = None
        self._prediction_counterexamples = counterexamples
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
            self._pending = tuple(item for item in self._pending if item != candidate)
            self._save_pending()
        return tuple(reports)

    def _retain_selected_operation(self):
        selected = self.incumbent
        identity = None if selected is None else selected.candidate.id
        retained = []
        for operation in self._retained_operations:
            if (operation.epoch_id == self.epoch_id and operation.statement is not None
                    and Candidate.create(self.pool, operation.statement, 'llm').id == identity):
                retained.append(operation)
            else:
                operation.finish()
        for operation in retained[:-1]:
            operation.finish()
        self._retained_operations = retained[-1:]

    def _refresh_search_policy(self, result):
        policy = self.archive.state('search_policy', {})
        if policy:
            policy.update(epoch_id=self.epoch_id, scope_digest=self.scope_digest,
                          sample_ids=self._sample_ids,
                          stopped_guards=sorted(self.archive.state('fixed_stops', {})),
                          accounting=dict(self._search_accounting),
                          provider=dict(self._provider_stats),
                          model_configuration=dict(getattr(self, '_provider_configuration', {})))
            self.archive.set_state('search_policy', policy)
        result['search_policy'] = policy
        result['provider_accounting'] = dict(self._provider_stats)
        return policy

    def _feedback(self, *, statement=None, status, report=None):
        outputs = self._search_accounting.setdefault('model_outputs', {})
        kind = status.split(':', 1)[0]
        outputs[kind] = outputs.get(kind, 0) + 1
        self.archive.set_state('search_accounting', self._search_accounting)
        item = {'status': status}
        if statement is not None:
            item['statement'] = statement
        if report is not None:
            item['basis'] = 'host-authorized-evaluation'
            item['summary'] = report.summary()
            item['counterexamples'] = [{'case_id': row.id, 'domain': row.domain, 'scope': row.scope,
                'outcome': row.outcome, 'fired': row.fired, 'trapped': row.trapped,
                'activity_available': row.hits is not None}
                for row in report.rows if row.outcome == 'target' or row.trapped
                    or (row.scope == 'normal' and row.fired) or row.outcome is None][:8]
        self._model_feedback = (self._model_feedback + [item])[-8:]
        self.archive.set_state('model_feedback', {'epoch_id': self.epoch_id, 'items': self._model_feedback})

    def search(self, *, mode='no-llm', weakness=None, statement=None, max_evaluations=512,
               timeout=10800, max_atoms=1024, beam_width=12, rounds=4, provider_env=None,
               fixed_first=True, publish_result=True, operation_timeout=3600,
               stopped_guards=(), trap_vetoes=None, session_feedback=False,
               llm_slots=None, llm_slot_dir=None, fixed_only=False, rea=None):
        if rea is not None:
            self._rea = rea
        if fixed_only and mode == 'manual':
            raise ValueError('fixed-only diagnostics cannot evaluate a manual statement')
        if fixed_only:
            fixed_first = True
        if session_feedback and fixed_only:
            raise ValueError('fixed-only diagnostics cannot request session feedback')
        if session_feedback and mode != 'llm':
            raise ValueError('session feedback requires LLM mode')
        if llm_slots is not None and (type(llm_slots) is not int or llm_slots < 1):
            raise ValueError('llm_slots must be a positive integer')
        self._session_feedback_enabled = session_feedback
        self._llm_slots = llm_slots if llm_slots is not None else getattr(self, '_llm_slots', None)
        self._llm_slot_dir = (Path(llm_slot_dir).resolve() if llm_slot_dir is not None
                              else getattr(self, '_llm_slot_dir', None))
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
            if mode != 'manual' and not fixed_only:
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
                incumbent = self._qualified_fixed()
                if (incumbent is not None
                        and (not fixed_only or any(
                            Candidate.create(self.pool, guard, 'fixed').id == incumbent.candidate.id
                            for guard in fixed_templates(weakness, self.generation)))):
                    selected, reason = incumbent, 'fixed-qualified'
                if fixed_first and selected is None:
                    _, selected, result['trials'] = fixed_trials((self,), weakness)
                    if selected is not None:
                        reason = 'fixed-qualified'
                if fixed_only and selected is None:
                    reason = 'fixed-only-diagnostic'
                if selected is None and not fixed_only:
                    incumbent = self.incumbent
                    if incumbent is not None and self._objective_floor(incumbent):
                        selected, reason = incumbent, 'observed-epoch-optimum'
                if selected is None and not fixed_only and mode == 'no-llm':
                    from ..no_llm.gpe import ProposalPreparationTimeout, proposals
                    while True:
                        self._admit_evaluation()
                        if self._proposal_frontier is None:
                            self._proposal_frontier = iter(proposals(self.generation.plan, self.samples(),
                                observation_slots=self.generation.observation_slots,
                                max_atoms=max_atoms, beam_width=beam_width, deadline=lambda: self._deadline))
                        if self._next_proposal is None:
                            try:
                                self._next_proposal = next(self._proposal_frontier, None)
                            except ProposalPreparationTimeout:
                                raise SearchLimit('proposal-preparation-paused') from None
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
                elif selected is None and not fixed_only and mode == 'llm':
                    self._admit_evaluation()
                    if provider_env is None or not 1 <= rounds <= 16:
                        raise ValueError('LLM fallback requires a provider file and 1–16 rounds')
                    from ..gpe_model import (
                        InvalidProposal, ModelOperationCancelled, ModelOperationDeadline,
                        ModelOperationFailed, propose,
                    )
                    seen_record = self.archive.state('model_seen', {})
                    seen = set(seen_record.get('ids', ())) if seen_record.get('epoch_id') == self.epoch_id else set()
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
                        except ModelOperationFailed as error:
                            result['operation_error_code'] = error.code
                            result['retryable'] = error.retryable
                            self._feedback(status='model-operation-error:' + error.code)
                            reason = 'model-operation-error'
                            break
                        except InvalidProposal:
                            result.setdefault('invalid_proposal_rounds', []).append(operation)
                            self._feedback(status='invalid-output: use strict JSON and a current checked descriptor citation')
                            reason = 'invalid-proposal'
                            continue
                        try:
                            if proposal is None:
                                self._feedback(status='abstained')
                                reason = 'abstained'
                                break
                            candidate = Candidate.create(self.pool, proposal, 'llm')
                            if (_digest([pre_action_key(self.generation), candidate.descriptor.hex()])
                                    in self._stopped_fixed):
                                self._feedback(statement=proposal, status='guard-independent-rejection')
                                reason = 'guard-independent-rejection'
                                continue
                            if (candidate.id in seen and self.archive._db.execute(
                                    "SELECT 1 FROM reports WHERE epoch_id=? AND candidate_id=? AND mode='host' LIMIT 1",
                                    (self.epoch_id, candidate.id)).fetchone() is not None):
                                self._feedback(statement=proposal, status='repeated-proposal: prior same-epoch host assessment retained')
                                reason = 'repeated-proposal'
                                break
                            report = self.evaluate(proposal, origin='llm')
                            seen.add(candidate.id)
                            self.archive.set_state('model_seen', {'epoch_id': self.epoch_id, 'ids': sorted(seen)})
                            self._feedback(statement=proposal, status='evaluated', report=report)
                        finally:
                            self._retain_selected_operation()
                        if self.incumbent is not None and self._objective_floor(self.incumbent):
                            reason = 'observed-epoch-optimum'
                            break
                if selected is None and not fixed_only:
                    selected = self.incumbent
        except SearchLimit as error:
            reason, limited = str(error), True
            if mode != 'manual' and not fixed_only:
                selected = self.incumbent
        finally:
            self.archive.set_state('spent_seconds', spent + time.monotonic() - started)
            self._deadline = self._evaluation_limit = None
            self._active_sweep = False
        unassessed = (limited and self.archive._db.execute(
            "SELECT 1 FROM reports WHERE epoch_id=? AND mode='host' LIMIT 1",
            (self.epoch_id,)).fetchone() is None)
        policy = {'algorithm': ('fixed-templates-v1' if fixed_only else {
                                'no-llm': _NO_LLM_ALGORITHM, 'llm': 'pi-gpe-v1',
                                'manual': 'manual-gpe-v1'}[mode]),
                  'staged_control_algorithm': 'stratified-v2', 'fixed_first': fixed_first,
                  'caps': {'max_evaluations': max_evaluations, 'max_atoms': max_atoms,
                           'beam_width': beam_width, 'rounds': rounds, 'sample_hits': 64,
                           'timeout_seconds': timeout, 'operation_timeout_seconds': operation_timeout},
                  'epoch_id': self.epoch_id, 'scope_digest': self.scope_digest,
                  'sample_ids': self._sample_ids,
                  'stopped_guards': sorted(self.archive.state('fixed_stops', {})),
                  'accounting': dict(self._search_accounting),
                  'provider': dict(self._provider_stats),
                  'model_configuration': dict(getattr(self, '_provider_configuration', {}))}
        self.archive.set_state('search_policy', policy)
        result['operation_settled'] = reason in (
            'exhausted', 'abstained', 'invalid-proposal', 'repeated-proposal',
            'guard-independent-rejection', 'model-operation-error',
            'fixed-only-diagnostic', 'fixed-qualified', 'observed-epoch-optimum')
        result['operation_status'] = ('settled' if result['operation_settled'] else 'paused')
        result.update(reason=reason, evaluations=self.archive.evaluations,
                      spent_seconds=self.archive.state('spent_seconds'), search_policy=policy,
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
        self._refresh_search_policy(result)
        if publish_result:
            from .publication import _atomic, _json
            _atomic(self.output / 'search.json', _json(result))
            if session_feedback:
                import sqlite3
                try:
                    self.finish_feedback(result, deadline=min(started + max(0, timeout - spent),
                                                             time.monotonic() + operation_timeout))
                    self._refresh_search_policy(result)
                    _atomic(self.output / 'search.json', _json(result))
                except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyboardInterrupt):
                    result['session_feedback'] = {'status': 'failed', 'reason': 'feedback-persistence-error'}
        return result

    def _qualified_fixed(self):
        incumbent = self.incumbent
        if self._fixed_qualified(incumbent):
            return incumbent
        saved = self.archive.state('qualified_fixed')
        if saved is not None and saved['epoch_id'] == self.epoch_id:
            row = self.archive._db.execute('SELECT value FROM reports WHERE id=?',
                                          (saved['evaluation_id'],)).fetchone()
            if row is not None:
                report = replace(self.archive._restore(row[0]),
                                 candidate=Candidate.from_dict(saved['candidate']))
                if self._fixed_qualified(report):
                    return report
        return None

    def _fixed_qualified(self, report):
        # Qualification admits gaps, unlike an observed objective minimum.
        # Consult current vetoes even when reusing an already settled trial.
        return (report is not None and report.epoch_id == self.epoch_id and report.mode == 'host'
                and report.candidate.origin == 'fixed' and report.qualification['accepted']
                and not report.rejected and report.trap_witness is None
                and not self.archive.rejected(report.candidate.id)
                and not self.archive.fixed_rejected(report.candidate.id)
                and self.evaluator.trap(report.descriptor) is None)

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
            incumbent = session._qualified_fixed()
            if incumbent is not None and incumbent.candidate.id == candidate.id:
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
