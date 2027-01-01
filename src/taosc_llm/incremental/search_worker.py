"""Private, persistent search owner for the opt-in subject coordinator.

The host writes one request at a time. SIGUSR1 cancels at a case boundary;
SIGTERM unwinds owned native children. Neither signal authorizes publication.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import secrets
import signal
import time

from binradar.gpe_generation import load_generation

from .model import Candidate
from .publication import _atomic, _json, publish, withdraw
from .session import SearchLimit, Session
from .store import EvidencePool


class CoordinatedSession(Session):
    """Charge host admissions before execution, including interrupted work."""

    def configure(self, request, emit, stopped):
        self.request = request
        self.emit = emit
        self.stopped = stopped
        self.evaluator.configure_policy(request.get('execution_policy'))
        self.evaluator.check_admission = self.boundary
        self.evaluator.replay_deadline = request['deadline']
        self.evaluator.execution_deadline = lambda: self.request['deadline']
        self.evaluator.retain_assessment = True
        self._rea = request.get('rea', getattr(self, '_rea', None))
        if request.get('static_cache_dir') is not None:
            self._static_cache_dir = Path(request['static_cache_dir'])
        self._model_cancelled = stopped
        self._llm_slots = request.get('llm_slots')
        slot_dir = request.get('llm_slot_dir')
        self._llm_slot_dir = Path(slot_dir) if slot_dir is not None else None
        if request.get('static_source') is not None:
            self.static_source = Path(request['static_source'])
        reservation = self.archive.state('coordinator_reservation')
        pending = (None if reservation is None else {
            'epoch_id': reservation['epoch_id'], 'candidate': reservation['candidate']})
        if self.archive.state('pending') != pending:
            self.archive.set_state('pending', pending)

    def _try_fixed(self, statement):
        report, error = super()._try_fixed(statement)
        if report is None:
            reservation = self.archive.state('coordinator_reservation')
            if (reservation is not None and reservation['epoch_id'] == self.epoch_id
                    and reservation['candidate']['origin'] == 'fixed'
                    and reservation['candidate']['statement'] == statement):
                self._complete_reservation()
        return report, error

    def boundary(self):
        if self.stopped() or time.monotonic() >= self.request['deadline']:
            raise SearchLimit('coordinator-operation-boundary')

    def _complete_reservation(self):
        self.archive.set_state('coordinator_reservation', None)
        self.evaluator._finish_progress()
        self.evaluator.assessment_id = None

    def evaluate(self, statement, *, execute=True, origin='manual'):
        if execute:
            self.pool.assert_valid()
            candidate = Candidate.create(self.pool, statement, origin)
            self.boundary()
            reservation = self.archive.state('coordinator_reservation')
            continuing = (reservation is not None and reservation['epoch_id'] == self.epoch_id
                          and reservation['candidate'] == candidate.to_dict())
            # Resuming enumeration must not repeatedly spend an admission on
            # an identical, completed host assessment in this exact epoch.
            row = self.archive._db.execute('''SELECT r.value FROM candidate_scopes c
                JOIN reports r ON r.id=c.best_report JOIN host_admissions h
                ON h.evaluation_id=r.id AND h.candidate_id=c.candidate_id
                WHERE c.epoch_id=? AND c.candidate_id=? AND h.origin=?''',
                (self.epoch_id, candidate.id, origin)).fetchone()
            if row is not None:
                report = self.archive._restore(row[0])
                if (not continuing and (self.request['kind'] == 'reconcile'
                        or all(item.outcome is not None and item.hits is not None for item in report.rows))):
                    from dataclasses import replace
                    report = replace(report, candidate=candidate).with_veto(
                        self.evaluator.trap(candidate.descriptor) or self.archive.trap_witness(candidate.id),
                        self.archive.fixed_reason(candidate.id))
                    if report.rejected:
                        self.archive.record(report)
                        self._withdraw_veto(candidate)
                    self._settle_proposal(candidate)
                    self._search_accounting['host_assessment_reuses'] = self._search_accounting.get('host_assessment_reuses', 0) + 1
                    self._search_accounting['host_admissions'] = self.archive.state('coordinator_admissions', 0)
                    self.archive.set_state('search_accounting', self._search_accounting)
                    if reservation is None:
                        self.archive.set_state('pending', None)
                    self.emit('evaluated', self, report)
                    return report
            if not continuing:
                self._admit_evaluation()
                if reservation is not None:
                    self.evaluator.assessment_id = reservation['id']
                    self.evaluator._finish_progress()
                    self.evaluator.assessment_id = None
                reservation = {'id': secrets.token_hex(16), 'epoch_id': self.epoch_id,
                               'candidate': candidate.to_dict()}
                pending = {'epoch_id': self.epoch_id, 'candidate': candidate.to_dict()}
                # Charge and retain the proposal in one archive transaction.
                # A crash before the evaluator starts cannot lose a model
                # proposal or charge it again when this admission resumes.
                with self.archive._db:
                    self.archive._db.executemany('INSERT OR REPLACE INTO metadata VALUES (?,?)', [
                        ('search:coordinator_admissions', json.dumps(
                            self.archive.state('coordinator_admissions', 0) + 1)),
                        ('search:coordinator_reservation', json.dumps(reservation)),
                        ('search:pending', json.dumps(pending))])
            if self.evaluator.assessment_id != reservation['id']:
                self.evaluator._progress = None
            self.evaluator.assessment_id = reservation['id']
            # Session.evaluate checks admission again. This reservation has
            # already been charged, so admit exactly this one call at the cap.
            self._reserved = True
            started = time.monotonic()
            self.evaluator.last_stats = {}
            try:
                report = super().evaluate(statement, execute=True, origin=origin)
            finally:
                self._reserved = False
                cases = self.evaluator.last_stats.get('case_evaluations', 0)
                if cases:
                    cost = self.archive.state('case_cost', {'seconds': 0., 'cases': 0})
                    cost['seconds'] += max(0., time.monotonic() - started)
                    cost['cases'] += cases
                    self.archive.set_state('case_cost', cost)
            self.archive.set_state('cached_counts:' + candidate.id, {
                domain: sum(row.domain == domain and row.outcome is not None and row.hits is not None
                            for row in report.rows) for domain in ('system', 'function')})
            self._complete_reservation()
            self.emit('evaluated', self, report)
            return report
        self.boundary()
        return super().evaluate(statement, execute=False, origin=origin)

    def _reconciliation_cost(self):
        cost = self.archive.state('case_cost', {'seconds': 0., 'cases': 0})
        return {'seconds_per_case': cost['seconds'] / cost['cases'] if cost['cases'] else 0.,
                'cached_counts': [self.archive.state('cached_counts:' + candidate.id,
                                                    {'system': 0, 'function': 0})
                                  for candidate in self.archive.shortlist()]}

    def _admit_evaluation(self):
        self.boundary()
        if not getattr(self, '_reserved', False):
            if self.archive.state('coordinator_admissions', 0) >= self.request['max_evaluations']:
                raise SearchLimit('cumulative evaluation limit reached')
        # The coordinator counts reservations, not only completed reports.
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise SearchLimit('search admission deadline reached')


def operate(session, request, emit, stopped):
    session.configure(request, emit, stopped)
    session.advance(request['epoch_id'], recheck=False)
    if request['kind'] == 'feedback':
        result = dict(request['result'])
        session._session_feedback_enabled = True
        session.finish_feedback(result, deadline=request['deadline'])
        session._refresh_search_policy(result)
        return {key: result[key] for key in ('session_feedback', 'search_policy', 'provider_accounting')}
    if request['kind'] == 'reconcile':
        pending_candidate = session.archive.state('pending')
        if not session._pending:
            session._pending = session.archive.shortlist()
            session._save_pending()
        session._deadline = request['deadline']
        try:
            if pending_candidate is not None:
                # Keep the durable proposal until its host assessment settles.
                # In the same epoch this continues the original admission;
                # after a scope transition it needs a fresh admission.
                candidate = Candidate.from_dict(pending_candidate['candidate'])
                session._recheck(candidate)
                session._pending = tuple(item for item in session._pending if item != candidate)
                session._save_pending()
            session.reconcile()
        except SearchLimit:
            pass
        finally:
            session._deadline = None
        last = session.archive.state('last_result', {})
        if last.get('epoch_id') != session.epoch_id:
            last = {}
        unassessed = session.archive._db.execute(
            "SELECT 1 FROM reports WHERE epoch_id=? AND mode='host' LIMIT 1",
            (session.epoch_id,)).fetchone() is None
        unexecuted = unassessed and (
            session.archive.state('pending') is not None or not last
            or last['status'] == 'partial'
            or last['reason'] in ('cumulative evaluation limit reached',
                'search admission deadline reached', 'coordinator-operation-boundary', 'model-operation-deadline'))
        pending = bool(unexecuted or session._pending or session.archive.state('pending'))
        selected = session.incumbent
        result = {'status': 'partial' if pending else 'no_candidate',
                  'reason': ('search-incomplete' if unexecuted else 'reconciliation-incomplete' if pending
                             else 'no-eligible-candidate'),
                  'candidate': None, 'epoch_id': session.epoch_id, 'verified': False,
                  'reconciled': not pending}
        if not pending and selected is not None:
            result.update(status='evaluated', reason='final-pool-reconciled', candidate=publish(session, selected))
        else:
            withdraw(session)
        session._retain_selected_operation()
        session._refresh_search_policy(result)
        session.archive.set_state('reconciled_result', result)
        _atomic(session.output / 'search.json', _json(result))
        return result
    options = dict(request['search'])
    if options.get('provider_env') is not None:
        options['provider_env'] = Path(options['provider_env'])
    options['max_evaluations'] = request['max_evaluations']
    options['timeout'] = max(1e-9, session.archive.state('spent_seconds', 0.0)
                             + request['deadline'] - time.monotonic())
    result = session.search(**options, publish_result=False)
    if result['reason'] == 'exhausted' and time.monotonic() >= request['deadline']:
        result['reason'] = 'coordinator-operation-boundary'
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.control
    binding = json.loads((root / 'binding.json').read_bytes())
    view = None
    if binding.get('frozen_view') is not None:
        from .store import _load_frozen_view
        view = _load_frozen_view(binding['frozen_view'], root)
        if view.binding != binding.get('frozen_inputs'):
            raise ValueError('worker frozen view binding mismatch')
    generation = load_generation(Path(binding['generation']), Path(binding['concrete_run']),
        **({'frozen_view': view} if view is not None else {}))
    if (generation.manifest.get('frozen_view') is not None) != (view is not None):
        raise ValueError('worker lacks exact frozen view reference')
    cancelled = False

    def cancel(*_):
        nonlocal cancelled
        cancelled = True

    def terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGUSR1, cancel)
    signal.signal(signal.SIGTERM, terminate)
    handled = None
    with ExitStack() as stack:
        pool = stack.enter_context(EvidencePool(Path(binding['pool']), generation, readonly=True,
            **({'frozen_view': view} if view is not None else {})))
        session = None
        while True:
            path = root / 'request.json'
            if not path.exists():
                time.sleep(0.05)
                continue
            request = json.loads(path.read_bytes())
            if request['id'] == handled:
                time.sleep(0.05)
                continue
            cancelled = False
            handled = request['id']
            operation_started = request['started'] if 'started' in request else time.monotonic()
            if session is None:
                session = stack.enter_context(CoordinatedSession(pool, epoch_id=request['epoch_id'],
                    output=Path(binding['output']), cache_dir=Path(binding['cache']),
                    shortlist_size=binding['shortlist_size'], execution_policy=binding.get('execution_policy'),
                    workers=binding.get('workers', request.get('workers', 4))))
                session._rea = binding.get('rea', request.get('rea'))
                if binding.get('static_cache_dir') is not None:
                    session._static_cache_dir = Path(binding['static_cache_dir'])
                if binding.get('static_source') is not None:
                    session.static_source = Path(binding['static_source'])

            def emit(state, current, report=None):
                incumbent = current.incumbent
                record = {'id': handled, 'state': state, 'epoch_id': current.epoch_id,
                          'evaluations': current.archive.state('coordinator_admissions', 0),
                          'reports': current.archive.evaluations,
                          'spent_seconds': current.archive.state('spent_seconds', 0.0),
                          'incumbent': None if incumbent is None else incumbent.candidate.id,
                          'incumbent_qualification': None if incumbent is None else incumbent.qualification,
                          'pending': current.archive.state('pending'),
                          'recheck': current.archive.state('recheck'),
                          'reconciliation_cost': current._reconciliation_cost(),
                          'provider_accounting': current.archive.state('provider_accounting', {}),
                          'search_policy': current.archive.state('search_policy'), 'verified': False}
                if report is not None:
                    current.archive.set_state('coordinator_last_evaluation', {
                        'id': report.evaluation_id, 'candidate': report.candidate.id,
                        'epoch_id': report.epoch_id,
                        'origin': report.candidate.origin, 'qualification': report.qualification})
                    if current.archive.state('coordinator_first_evaluation') is None:
                        current.archive.set_state('coordinator_first_evaluation', {
                            'monotonic': time.monotonic(), 'epoch_id': current.epoch_id,
                            'id': report.evaluation_id, 'candidate': report.candidate.id})
                record['last_evaluation'] = current.archive.state('coordinator_last_evaluation')
                record['first_evaluation'] = current.archive.state('coordinator_first_evaluation')
                _atomic(root / 'state.json', _json(record))

            emit('running', session)
            try:
                result = operate(session, request, emit, lambda: cancelled)
            except KeyboardInterrupt:
                emit('interrupted', session)
                raise
            except Exception as error:
                emit('failed', session)
                _atomic(root / 'response.json', _json({'id': handled, 'error': str(error),
                    'error_type': type(error).__name__,
                    'elapsed_seconds': max(0.0, time.monotonic() - operation_started), 'verified': False}))
            else:
                # Large reports stay out of the polled state file.
                checkpoint = session.incumbent
                if checkpoint is not None:
                    _atomic(root / 'checkpoint.json', _json({'status': 'checkpoint',
                        'epoch_id': session.epoch_id, 'report': checkpoint.to_dict(),
                        'verified': False, 'final_pool_winner': False}))
                emit('complete', session)
                if request['kind'] == 'feedback':
                    _atomic(root / 'feedback.json', _json({'id': handled, **result}))
                if request['kind'] == 'search':
                    result = {key: result[key] for key in (
                        'status', 'epoch_id', 'reason', 'verified', 'operation_status',
                        'operation_settled', 'operation_error_code', 'retryable',
                        'search_policy') if key in result}
                _atomic(root / 'response.json', _json({'id': handled, 'result': result,
                    'elapsed_seconds': max(0.0, time.monotonic() - operation_started), 'verified': False}))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
