"""Host-slice continuation using inert artifacts and authenticated synthetic evidence."""
from contextlib import ExitStack
import json
import time
from types import SimpleNamespace

import pytest

from binradar.gpe_evaluation import Evaluation, Evaluator
from taosc_llm.incremental import search_worker
from taosc_llm.incremental.search_worker import CoordinatedSession, operate
from taosc_llm.incremental.session import SearchLimit

from test_gpe_session import statement, worlds  # noqa: F401


def request_for(epoch, *, evaluations=1, deadline=None, **search):
    return {'kind': 'search', 'epoch_id': epoch.epoch_id,
            'deadline': time.monotonic() + 30 if deadline is None else deadline,
            'max_evaluations': evaluations, 'search': search or {'mode': 'no-llm'}}


def test_timeout_assessment_resumes_across_slices_and_process_reopen_without_recharging(worlds, monkeypatch):
    world = worlds()
    case_ids = [world.admit(1, target=True) for _ in range(4)]
    identities = [world.pool.case(case_id).case.identity for case_id in case_ids]
    epoch = world.pool.seal()
    clock = [0.0]
    monkeypatch.setattr(search_worker, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    execute = Evaluator._execute_system
    attempts = []

    def timed_case(engine, case, candidate):
        attempts.append(case.identity)
        clock[0] += 2.0
        if attempts == [identities[0]]:
            return Evaluation('unavailable', 'executed', 'timeout', prefix_fired=True)
        return execute(engine, case, candidate)

    monkeypatch.setattr(Evaluator, '_execute_system', timed_case)
    options = dict(epoch_id=epoch.epoch_id, output=world.root / 'search',
                   cache_dir=world.root / 'cache', workers=1)
    for _ in range(3):
        with CoordinatedSession(world.pool, **options) as session:
            request = request_for(epoch, deadline=clock[0] + 1.0)
            session.configure(request, lambda *_: None, lambda: False)
            with pytest.raises(SearchLimit, match='coordinator-operation-boundary'):
                session.evaluate(statement('true'))
            assert session.archive.state('coordinator_admissions') == 1
            assert session.archive.evaluations == 0
    with CoordinatedSession(world.pool, **options) as session:
        request = request_for(epoch, deadline=clock[0] + 1.0)
        session.configure(request, lambda *_: None, lambda: False)
        report = session.evaluate(statement('true'))
        assert attempts == identities
        assert [row.id for row in report.rows] == case_ids
        assert report.rows[0].outcome is None and report.rows[0].fired
        assert all(row.outcome == 'normal' for row in report.rows[1:])
        assert session.archive.state('coordinator_admissions') == session.archive.evaluations == 1
        assert session.archive.state('pending') is None
        request['deadline'] = clock[0] + 30.0
        with pytest.raises(SearchLimit, match='cumulative'):
            session.evaluate(statement('true'))
        request['max_evaluations'] = 2
        complete = session.evaluate(statement('true'))
        assert attempts == [*identities, identities[0]]
        assert all(row.outcome == 'normal' for row in complete.rows)
        assert session.archive.state('coordinator_admissions') == 2
        assert session.evaluator.last_stats['case_cache_hits'] == 3


def test_reconciliation_cost_counts_uncached_work_not_cache_hits_and_survives_reopen(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    epoch = world.pool.seal()
    clock = [0.]
    monkeypatch.setattr(search_worker, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    execute = Evaluator._execute_system
    def timed(engine, case, candidate):
        clock[0] += 2
        return execute(engine, case, candidate)
    monkeypatch.setattr(Evaluator, '_execute_system', timed)
    options = dict(epoch_id=epoch.epoch_id, output=world.root / 'search',
                   cache_dir=world.root / 'cache', workers=1)
    with CoordinatedSession(world.pool, **options) as session:
        session.configure(request_for(epoch, evaluations=4, deadline=30), lambda *_: None, lambda: False)
        session.evaluate(statement('true'), origin='no-llm')
        estimate = session._reconciliation_cost()
        assert estimate == {'seconds_per_case': 2., 'cached_counts': [{'system': 1, 'function': 0}]}
        session.evaluate(statement('true'), origin='no-llm')
        assert session._reconciliation_cost() == estimate
        world.admit(1, target=True)
        next_epoch = world.pool.seal()
        session.advance(next_epoch.epoch_id, recheck=False)
        session.configure(request_for(next_epoch, evaluations=4, deadline=30), lambda *_: None, lambda: False)
        session.evaluate(statement('true'), origin='no-llm')
        assert session.evaluator.last_stats['case_cache_hits'] == 1
        assert session._reconciliation_cost() == {
            'seconds_per_case': 2., 'cached_counts': [{'system': 2, 'function': 0}]}
    with CoordinatedSession(world.pool, **{**options, 'epoch_id': next_epoch.epoch_id}) as resumed:
        assert resumed._reconciliation_cost() == {
            'seconds_per_case': 2., 'cached_counts': [{'system': 2, 'function': 0}]}


def test_gap_survives_failure_after_raw_execution_before_host_assessment_commit(worlds, monkeypatch):
    world = worlds()
    first = world.admit(1, target=True)
    world.admit(1, target=True)
    identity = world.pool.case(first).case.identity
    epoch = world.pool.seal()
    execute = Evaluator._execute_system
    attempts = []

    def timeout(engine, case, candidate):
        attempts.append(case.identity)
        if case.identity == identity:
            return Evaluation('unavailable', 'executed', 'timeout')
        return execute(engine, case, candidate)

    monkeypatch.setattr(Evaluator, '_execute_system', timeout)
    options = dict(epoch_id=epoch.epoch_id, output=world.root / 'search',
                   cache_dir=world.root / 'cache', workers=1)
    request = request_for(epoch)
    with CoordinatedSession(world.pool, **options) as session:
        session.configure(request, lambda *_: None, lambda: False)

        def interrupted(*args):
            raise RuntimeError('interrupted assessment commit')

        monkeypatch.setattr(session, 'assess', interrupted)
        with pytest.raises(RuntimeError, match='assessment commit'):
            session.evaluate(statement('true'))
    executed = tuple(attempts)
    with CoordinatedSession(world.pool, **options) as resumed:
        resumed.configure(request, lambda *_: None, lambda: False)
        report = resumed.evaluate(statement('true'))
        assert tuple(attempts) == executed
        assert report.rows[0].reason == 'timeout' and report.rows[0].outcome is None
        assert report.rows[1].outcome == 'normal'
        assert resumed.archive.state('coordinator_admissions') == resumed.archive.evaluations == 1
        assert resumed.archive.state('pending') is None


@pytest.mark.parametrize('mode', ['manual', 'no-llm'])
def test_zero_budget_final_reconciliation_stays_partial_without_pending_proposal(worlds, mode):
    world = worlds()
    world.admit(1, target=True)
    epoch = world.pool.seal()
    with CoordinatedSession(world.pool, epoch_id=epoch.epoch_id,
            output=world.root / 'search', cache_dir=world.root / 'cache', workers=1) as session:
        request = request_for(epoch, evaluations=0, mode=mode, statement=statement('true'), fixed_first=False)
        searched = operate(session, request, lambda *_: None, lambda: False)
        assert searched['status'] == 'partial' and world.executions == []
        assert session.archive.state('pending') is None
        assert session.archive.state('coordinator_reservation') is None
        request['kind'] = 'reconcile'
        final = operate(session, request, lambda *_: None, lambda: False)
        assert final['status'] == 'partial' and not final['reconciled']
        assert final['candidate'] is None and session.archive.state('pending') is None
        request['max_evaluations'] = 1
        resumed = operate(session, request, lambda *_: None, lambda: False)
        assert resumed['status'] == 'partial' and not resumed['reconciled']
        assert world.executions == []


def test_real_abstention_without_proposal_is_not_incomplete_search(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    epoch = world.pool.seal()
    monkeypatch.setattr('taosc_llm.gpe_model.propose', lambda *args, **kwargs: None)
    with CoordinatedSession(world.pool, epoch_id=epoch.epoch_id,
            output=world.root / 'search', cache_dir=world.root / 'cache', workers=1) as session:
        request = request_for(epoch, mode='llm', fixed_first=False, provider_env=str(world.root / 'unused.env'))
        searched = operate(session, request, lambda *_: None, lambda: False)
        assert searched['status'] == 'no_candidate' and searched['reason'] == 'abstained'
        request['kind'] = 'reconcile'
        final = operate(session, request, lambda *_: None, lambda: False)
        assert final['status'] == 'no_candidate' and final['reconciled']
        assert final['candidate'] is None and world.executions == []


def test_worker_search_response_is_compact_while_checkpoint_retains_evidence(worlds, monkeypatch):
    world = worlds()
    for _ in range(8):
        world.admit(1, target=True)
    epoch = world.pool.seal()
    control = world.root / 'control'
    control.mkdir()
    binding = {'generation': str(world.generation.artifact.parent), 'concrete_run': str(world.root),
               'pool': str(world.pool.root), 'output': str(world.root / 'search'),
               'cache': str(world.root / 'cache'), 'shortlist_size': 8}
    (control / 'binding.json').write_text(json.dumps(binding))
    request = request_for(epoch, mode='manual', statement=statement('true'))
    request['started'] = time.monotonic() - 2.0
    request['id'] = 'one-response'
    (control / 'request.json').write_text(json.dumps(request))
    monkeypatch.setattr(search_worker, 'load_generation', lambda *args: world.generation)
    monkeypatch.setattr(search_worker.signal, 'signal', lambda *_: None)
    atomic = search_worker._atomic

    class ResponseWritten(BaseException):
        pass

    def write(path, content):
        atomic(path, content)
        if path.name == 'response.json':
            raise ResponseWritten

    monkeypatch.setattr(search_worker, '_atomic', write)
    with pytest.raises(ResponseWritten):
        search_worker.main(['--control', str(control)])
    response = json.loads((control / 'response.json').read_bytes())
    assert {'status', 'epoch_id', 'reason', 'verified'} <= set(response['result'])
    assert set(response['result']) <= {'status', 'epoch_id', 'reason', 'verified',
                                       'operation_status', 'operation_settled', 'search_policy'}
    assert 'candidate' not in response['result'] and 'rows' not in response['result']
    assert response['result']['status'] == 'evaluated' and len((control / 'response.json').read_bytes()) < 2048
    checkpoint = json.loads((control / 'checkpoint.json').read_bytes())
    assert len(checkpoint['report']['rows']) == 8 and not checkpoint['final_pool_winner']
    state = json.loads((control / 'state.json').read_bytes())
    assert state['last_evaluation']['epoch_id'] == epoch.epoch_id
    assert response['elapsed_seconds'] >= 2.0


def test_live_and_reopened_slices_advance_after_completed_timeout_proposal(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    epoch = world.pool.seal()
    guards = [statement(value) for value in ('rax == 1', 'rax <= 1', 'rax >= 1', 'rax != 0')]
    clock = [0.0]
    monkeypatch.setattr(search_worker, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    starts, yielded, attempts = [], [], []

    def proposals(*args, **kwargs):
        starts.append(True)
        for guard in guards:
            yielded.append(guard)
            yield guard

    def execute(engine, case, candidate):
        attempts.append(candidate.statement)
        clock[0] += 2.0
        return Evaluation('unavailable', 'executed', 'timeout')

    monkeypatch.setattr('taosc_llm.no_llm.gpe.proposals', proposals)
    monkeypatch.setattr(Evaluator, '_execute_system', execute)
    options = dict(epoch_id=epoch.epoch_id, output=world.root / 'search',
                   cache_dir=world.root / 'cache', workers=1)
    with CoordinatedSession(world.pool, **options) as session:
        for count in range(1, 3):
            result = operate(session, request_for(epoch, evaluations=8, deadline=clock[0] + 1,
                fixed_first=False), lambda *_: None, lambda: False)
            assert result['reason'] == 'coordinator-operation-boundary'
            assert attempts == guards[:count]
            assert starts == [True] and yielded == guards[:count]
            assert session.archive.state('pending') is None
            assert session.archive.state('coordinator_admissions') == count
    with CoordinatedSession(world.pool, **options) as resumed:
        for count in range(3, 5):
            operate(resumed, request_for(epoch, evaluations=8, deadline=clock[0] + 1,
                fixed_first=False), lambda *_: None, lambda: False)
            assert attempts == guards[:count]
            assert resumed.archive.state('coordinator_admissions') == count
        assert len(starts) == 2
        result = operate(resumed, request_for(epoch, evaluations=8, deadline=clock[0] + 1,
            fixed_first=False), lambda *_: None, lambda: False)
        assert result['reason'] == 'exhausted' and attempts == guards
        # Independent host rechecks retry gaps; traversal settlement is not an
        # execution-cache success and does not remove the case obligation.
        resumed.configure(request_for(epoch, evaluations=8, deadline=clock[0] + 30),
                          lambda *_: None, lambda: False)
        retried = resumed.evaluate(guards[0], origin='no-llm')
        assert attempts == [*guards, guards[0]]
        assert retried.rows[0].outcome is None


@pytest.mark.parametrize('reopen', [False, True])
def test_fixed_partial_assessment_advances_to_later_fixed_and_synthesis(worlds, monkeypatch, reopen):
    world = worlds()
    world.admit(1, target=True)
    epoch = world.pool.seal()
    guards = [statement(value) for value in ('rax == 1', 'rax <= 1', 'rax >= 1')]
    clock, fixed_starts, attempts = [0.0], [], []
    monkeypatch.setattr(search_worker, 'time', SimpleNamespace(monotonic=lambda: clock[0]))

    def templates(*args):
        fixed_starts.append(True)
        return iter(guards[:2])

    def execute(engine, case, candidate):
        attempts.append((candidate.statement, candidate.descriptor))
        clock[0] += 2.0
        return Evaluation('unavailable', 'executed', 'timeout')

    monkeypatch.setattr('taosc_llm.incremental.session.fixed_templates', templates)
    monkeypatch.setattr('taosc_llm.no_llm.gpe.proposals', lambda *a, **kw: iter(guards[2:]))
    monkeypatch.setattr(Evaluator, '_execute_system', execute)
    options = dict(epoch_id=epoch.epoch_id, output=world.root / 'search',
                   cache_dir=world.root / 'cache', workers=1)
    with ExitStack() as stack:
        session = stack.enter_context(CoordinatedSession(world.pool, **options))
        for count in range(1, 4):
            operate(session, request_for(epoch, evaluations=8, deadline=clock[0] + 1),
                    lambda *_: None, lambda: False)
            assert [attempt[0] for attempt in attempts] == guards[:count]
            assert session.archive.state('coordinator_admissions') == count
            assert session.archive.state('pending') is None
            if reopen and count < 3:
                session.close()
                session = stack.enter_context(CoordinatedSession(world.pool, **options))
        assert len(fixed_starts) == (3 if reopen else 1)
        assert [report.candidate.origin for report in session.archive.reports()] == ['fixed', 'fixed', 'no-llm']


def test_denied_different_candidate_preserves_admitted_assessment(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    world.admit(1, target=True)
    epoch = world.pool.seal()
    clock, attempts = [0.0], []
    monkeypatch.setattr(search_worker, 'time', SimpleNamespace(monotonic=lambda: clock[0]))

    def execute(engine, case, candidate):
        attempts.append(case.identity)
        clock[0] += 2.0
        return Evaluation('unavailable', 'executed', 'timeout')

    monkeypatch.setattr(Evaluator, '_execute_system', execute)
    with CoordinatedSession(world.pool, epoch_id=epoch.epoch_id,
            output=world.root / 'search', cache_dir=world.root / 'cache', workers=1) as session:
        request = request_for(epoch, deadline=1.0)
        session.configure(request, lambda *_: None, lambda: False)
        with pytest.raises(SearchLimit, match='boundary'):
            session.evaluate(statement('true'))
        pending = session.archive.state('pending')
        reservation = session.archive.state('coordinator_reservation')
        with pytest.raises(SearchLimit, match='boundary'):
            session.evaluate(statement('rax == 1'))
        assert session.archive.state('pending') == pending
        assert session.archive.state('coordinator_reservation') == reservation
        request['deadline'] = 30.0
        with pytest.raises(SearchLimit, match='cumulative'):
            session.evaluate(statement('rax == 1'))
        assert session.archive.state('pending') == pending
        assert session.archive.state('coordinator_reservation') == reservation
        report = session.evaluate(statement('true'))
        assert len(attempts) == 2 and all(row.outcome is None for row in report.rows)
        assert session.archive.state('coordinator_admissions') == 1
        assert session.archive.state('pending') is None


@pytest.mark.parametrize('allowance', [1, 2, 3])
def test_boundary_denied_draft_cannot_block_at_cap_incumbent_reconciliation(worlds, allowance):
    world = worlds()
    world.admit(1, target=True)
    epoch = world.pool.seal()
    with CoordinatedSession(world.pool, epoch_id=epoch.epoch_id,
            output=world.root / 'search', cache_dir=world.root / 'cache', workers=1) as session:
        request = request_for(epoch, evaluations=allowance)
        session.configure(request, lambda *_: None, lambda: False)
        for index in range(allowance):
            session.evaluate(statement(f'rax == 1 && rbx == {index}'))
        incumbent = session.incumbent
        request['deadline'] = time.monotonic() - 1
        with pytest.raises(SearchLimit, match='boundary'):
            session.evaluate(statement('rax == 99'))
        assert session.archive.state('pending') is None
        request.update(kind='reconcile', deadline=time.monotonic() + 30)
        final = operate(session, request, lambda *_: None, lambda: False)
        assert final['status'] == 'evaluated' and final['reconciled']
        assert final['candidate']['candidate']['id'] == incumbent.candidate.id
        assert session.archive.state('coordinator_admissions') == allowance
        assert final['candidate']['verified'] is False


@pytest.mark.parametrize('allowance', [1, 2, 3])
def test_at_cap_reconciliation_keeps_completed_partial_incumbent(worlds, monkeypatch, allowance):
    world = worlds()
    world.admit(1, target=True)
    missing = world.admit(1, target=True)
    missing_identity = world.pool.case(missing).case.identity
    epoch = world.pool.seal()
    execute = Evaluator._execute_system
    gaps = []

    def timeout(engine, case, candidate):
        if case.identity == missing_identity:
            gaps.append(candidate.descriptor)
            return Evaluation('unavailable', 'executed', 'timeout')
        return execute(engine, case, candidate)

    monkeypatch.setattr(Evaluator, '_execute_system', timeout)
    with CoordinatedSession(world.pool, epoch_id=epoch.epoch_id,
            output=world.root / 'search', cache_dir=world.root / 'cache', workers=1) as session:
        request = request_for(epoch, evaluations=allowance)
        session.configure(request, lambda *_: None, lambda: False)
        for index in range(allowance):
            report = session.evaluate(statement(f'rax == 1 && rbx <= {index}'))
            assert [row.outcome for row in report.rows] == ['normal', None]
        incumbent = session.incumbent
        assert session.archive.state('pending') is None
        assert session.archive.state('coordinator_reservation') is None
        request['kind'] = 'reconcile'
        final = operate(session, request, lambda *_: None, lambda: False)
        assert final['status'] == 'evaluated' and final['reconciled']
        assert final['candidate']['candidate']['id'] == incumbent.candidate.id
        assert [row['outcome'] for row in final['candidate']['report']['rows']] == ['normal', None]
        assert len(gaps) == session.archive.state('coordinator_admissions') == allowance
        assert final['candidate']['verified'] is False


@pytest.mark.parametrize('mode', ['no-llm', 'llm'])
def test_separate_fixed_gap_trial_stops_worker_search_and_reconciles_at_cap(worlds, monkeypatch, mode):
    from taosc_llm.incremental.session import fixed_trials
    world = worlds()
    world.admit(1, target=True)
    missing = world.admit(1, target=True)
    missing_identity = world.pool.case(missing).case.identity
    epoch = world.pool.seal()
    execute = Evaluator._execute_system

    def timeout(engine, case, candidate):
        if case.identity == missing_identity:
            return Evaluation('unavailable', 'executed', 'timeout')
        return execute(engine, case, candidate)

    monkeypatch.setattr(Evaluator, '_execute_system', timeout)
    monkeypatch.setattr('taosc_llm.incremental.session.fixed_templates',
                        lambda *a: (statement('rax == 1'),))
    with CoordinatedSession(world.pool, epoch_id=epoch.epoch_id,
            output=world.root / 'search', cache_dir=world.root / 'cache', workers=1) as session:
        request = request_for(epoch, mode=mode, fixed_first=False)
        session.configure(request, lambda *_: None, lambda: False)
        winner, report, _ = fixed_trials([session], 'synthetic')
        assert winner is session and report.qualification['accepted']
        assert not session._objective_floor(report)
        monkeypatch.setattr(session, 'samples', lambda: pytest.fail('beam fallback after fixed success'))
        monkeypatch.setattr('taosc_llm.gpe_model.propose',
                            lambda *a, **kw: pytest.fail('model fallback after fixed success'))

        result = operate(session, request, lambda *_: None, lambda: False)
        assert result['reason'] == 'fixed-qualified' and result['operation_settled']
        assert result['status'] == 'evaluated'
        request['kind'] = 'reconcile'
        final = operate(session, request, lambda *_: None, lambda: False)

        assert final['status'] == 'evaluated' and final['reconciled']
        assert final['candidate']['coverage'] == 'partial'
        assert final['candidate']['report']['qualification']['accepted']
        assert [row['outcome'] for row in final['candidate']['report']['rows']] == ['normal', None]
        assert session.archive.state('coordinator_admissions') == 1
        assert final['verified'] is False


def test_closing_reuse_does_not_supersede_newer_admitted_recheck(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    missing = world.admit(1, target=True)
    missing_identity = world.pool.case(missing).case.identity
    epoch = world.pool.seal()
    execute = Evaluator._execute_system
    attempts = []

    def timeout_once(engine, case, candidate):
        if case.identity == missing_identity:
            attempts.append(candidate.descriptor)
            if len(attempts) == 1:
                return Evaluation('unavailable', 'executed', 'timeout')
        return execute(engine, case, candidate)

    monkeypatch.setattr(Evaluator, '_execute_system', timeout_once)
    with CoordinatedSession(world.pool, epoch_id=epoch.epoch_id,
            output=world.root / 'search', cache_dir=world.root / 'cache', workers=1) as session:
        request = request_for(epoch, evaluations=2)
        session.configure(request, lambda *_: None, lambda: False)
        partial = session.evaluate(statement('true'))
        assert [row.outcome for row in partial.rows] == ['normal', None]
        assess = session.assess

        def interrupted(*args):
            raise RuntimeError('newer assessment not archived yet')

        monkeypatch.setattr(session, 'assess', interrupted)
        with pytest.raises(RuntimeError, match='not archived'):
            session.evaluate(statement('true'))
        assert session.archive.state('coordinator_admissions') == 2
        assert session.archive.state('coordinator_reservation') is not None
        monkeypatch.setattr(session, 'assess', assess)
        request['kind'] = 'reconcile'
        final = operate(session, request, lambda *_: None, lambda: False)
        assert final['status'] == 'evaluated' and final['reconciled']
        assert [row['outcome'] for row in final['candidate']['report']['rows']] == ['normal', 'normal']
        assert len(attempts) == session.archive.state('coordinator_admissions') == 2
        assert session.archive.state('pending') is None
        assert session.archive.state('coordinator_reservation') is None


def test_final_shortlist_of_eight_uses_only_eight_reserved_admissions(worlds):
    world = worlds()
    for value in range(1, 9):
        world.admit(value, target=True)
    first = world.pool.seal()
    with CoordinatedSession(world.pool, epoch_id=first.epoch_id,
            output=world.root / 'search', cache_dir=world.root / 'cache') as session:
        request = request_for(first, evaluations=8)
        session.configure(request, lambda *_: None, lambda: False)
        for value in range(1, 9):
            session.evaluate(statement(f'rax == {value}'))
        assert len(session.archive.shortlist()) == 8
        request['deadline'] = time.monotonic() - 1
        with pytest.raises(SearchLimit, match='boundary'):
            session.evaluate(statement('rax == 99'))
        assert session.archive.state('pending') is None
        world.admit(9, target=True)
        final_epoch = world.pool.seal()
        request = request_for(final_epoch, evaluations=16)
        request['kind'] = 'reconcile'
        final = operate(session, request, lambda *_: None, lambda: False)
        assert final['status'] == 'evaluated' and final['reconciled']
        assert session.archive.state('coordinator_admissions') == 16
        assert len([report for report in session.archive.reports() if report.epoch_id == final_epoch.epoch_id]) == 8
        assert len(final['candidate']['report']['rows']) == 9
        assert session.archive.state('pending') is None and final['candidate']['verified'] is False
