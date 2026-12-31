"""Benign ownership/resume and bounded scheduler regression checks."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from binradar.gpe_evaluation import Oracle
from binradar.gpe_generation import load_generation
from taosc_llm.incremental import coordinator as module, warm
from taosc_llm.incremental.coordinator import Coordinator, EpochPolicy
from taosc_llm.incremental.journal import Journal, Limits
from taosc_llm.incremental.producers import OwnedProcess, Preparation
from taosc_llm.incremental.search_worker import CoordinatedSession
from taosc_llm.incremental.store import EvidencePool
from test_coordinator_scheduling import controlled_coordinator, spinning_generation
from test_incremental_cli import native_world  # noqa: F401
from test_incremental_warm import world, resident, _commits  # noqa: F401
from test_subject_coordinator import POLICY, LIMITS, close_original


@contextmanager
def subject_checkpoint(native_world, tmp_path, *, closed=True, final=False, phase='search', paused=False,
                       reason=None):
    directory, run, writer, commit = native_world
    commit(0, b'!')
    if closed:
        close_original(writer, run)
    output = tmp_path / 'subject'
    options = dict(generation=directory, concrete_run=run, system_only=True, limits=LIMITS,
                   policy=POLICY, workers=1, case_timeout=.5, slice_seconds=.5,
                   search={'mode': 'manual', 'statement': 'if (true) goto error_handling;'})
    coordinator = Coordinator(output, **options)
    root = output / 'runs' / 'checkpoint'
    with Journal(output, coordinator._identity(), LIMITS) as journal:
        journal.checkpoint({'layout': 'runs/checkpoint', 'generation_path': str(directory),
            'concrete_run': str(run), 'resident_run': None, 'warm_started': journal.elapsed()})
        generation = load_generation(directory, run)
        with EvidencePool(root / 'pool', generation, concrete_run=run, create=True) as pool:
            with warm.WarmRunner(pool, run, workers=1, timeout=.5, oracle=Oracle('normal', 0)) as runner:
                runner.drain()
                summary = runner.summary()
            epoch = pool.seal()
            journal.transition_epoch(epoch.epoch_id)
            journal.checkpoint({'seal_counts': {'epoch_id': epoch.epoch_id, 'counts': pool.counts(),
                                               'elapsed': journal.elapsed()},
                'search_state': {'epoch_id': epoch.epoch_id, 'population': [1, 0],
                                 'paused': paused, 'phase': phase, 'reason': reason},
                'collection_cutoff': final, 'collection_frozen': final,
                'cutoff_elapsed': journal.elapsed(),
                'closure': {'warm': summary, 'gaps': {}, 'exclusions': 0},
                'final_epoch': epoch.epoch_id if final else None})
            with CoordinatedSession(pool, epoch_id=epoch.epoch_id,
                    output=root / 'search', cache_dir=root / 'cache') as session:
                session.configure({'deadline': time.monotonic() + 5, 'max_evaluations': 16},
                                  lambda *_: None, lambda: False)
                report = session.evaluate(options['search']['statement'])
                session.archive.set_state('last_result', {'epoch_id': epoch.epoch_id, 'status': 'evaluated',
                                                         'reason': reason or 'manual-evaluated'})
        yield SimpleNamespace(coordinator=coordinator, output=output, options=options, root=root,
                              journal=journal, epoch=epoch, run=run, writer=writer, commit=commit, report=report)


def completed_owner(root, name, *, exitcode=0):
    root.mkdir(parents=True, exist_ok=True)
    process = OwnedProcess.start(name, [sys.executable, '-c', f'raise SystemExit({exitcode})'],
                                 cwd=root, log=root / (name + '.log'))
    record = process.record()
    process._job.process.wait(timeout=3)
    assert process.poll() == exitcode
    return record


@pytest.mark.parametrize('late_input', [False, True])
def test_completed_owned_concrete_resume_keeps_ownership_and_last_prefix(native_world, tmp_path, late_input):
    with subject_checkpoint(native_world, tmp_path, closed=False) as saved:
        if late_input:
            saved.commit(1, b'A')
        close_original(saved.writer, saved.run)
        owner = completed_owner(saved.root / 'logs', 'concrete')
        saved.journal.checkpoint({'processes': {'concrete': owner}, 'collection_cutoff': True,
                                  'cutoff_elapsed': saved.journal.elapsed()})
    result = Coordinator(saved.output, **saved.options).run()
    assert result['status'] == 'evaluated', result
    assert 'concrete' not in result['closure']['gaps']
    exclusions = result['candidate']['report']['exclusions']
    assert not any(item['case_id'] == 'producer:concrete' for item in exclusions)
    assert result['closure']['warm']['admitted'] == 1 + int(late_input)
    assert result['coverage'] == ('partial' if late_input else 'complete')
    if late_input:
        assert exclusions[0]['case_id'] == 'system:1'
        assert exclusions[0]['state'] == 'unstarted-at-cutoff'


@pytest.mark.parametrize('reason,phase', [('abstained', 'search'), ('observed-epoch-optimum', 'search'),
                                        ('final-reconciliation', 'reconcile')])
def test_resume_settled_pause_or_reconciliation_never_restarts_search(native_world, tmp_path, reason, phase):
    with subject_checkpoint(native_world, tmp_path, final=True, paused=True, reason=reason, phase=phase) as saved:
        owner = completed_owner(saved.root / 'logs', 'concrete')
        saved.journal.set('processes', {'concrete': owner})
        if phase == 'reconcile':
            assert saved.journal.reserve('interrupted-final', kind='reconcile', payload={'epoch_id': saved.epoch.epoch_id})
            saved.journal.set('pending_operation', {'id': 'interrupted-final', 'kind': 'reconcile',
                                                    'epoch_id': saved.epoch.epoch_id})
    requests = []
    class Resumed(Coordinator):
        def _request(self, kind):
            requests.append(kind)
            assert kind == 'reconcile', 'settled epoch re-entered proposal/model search'
            return super()._request(kind)
    result = Resumed(saved.output, **saved.options).run()
    assert result['status'] == 'evaluated' and result['coverage'] == 'complete', result
    assert requests == ['reconcile']
    assert result['budget']['evaluations'] == 1


def test_completed_unacknowledged_response_restores_pause_and_refunds_unused_time(native_world, tmp_path):
    with subject_checkpoint(native_world, tmp_path, final=True) as saved:
        assert saved.journal.reserve('unacknowledged', kind='search', search_seconds=2,
                                     payload={'epoch_id': saved.epoch.epoch_id})
        saved.journal.set('pending_operation', {'id': 'unacknowledged', 'kind': 'search',
                                              'epoch_id': saved.epoch.epoch_id})
        control = saved.root / 'control'
        control.mkdir()
        (control / 'response.json').write_text(json.dumps({'id': 'unacknowledged', 'elapsed_seconds': .05,
            'result': {'epoch_id': saved.epoch.epoch_id, 'status': 'evaluated',
                       'reason': 'abstained', 'verified': False}}))
    class Resumed(Coordinator):
        def _request(self, kind):
            assert kind == 'reconcile'
            return super()._request(kind)
    result = Resumed(saved.output, **saved.options).run()
    assert result['status'] == 'evaluated', result
    assert result['budget']['search_seconds'] == pytest.approx(.05)


@pytest.mark.parametrize('reason', ['fixed-qualified', 'observed-epoch-optimum', 'abstained', 'exhausted'])
def test_previous_epoch_response_cannot_pause_new_final_scope(world, resident, monkeypatch, reason):
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        coordinator.journal.transition_epoch('old')
        assert coordinator._request('search')
        old = coordinator.request['id']
        coordinator.journal.transition_epoch('final', parent='old')
        coordinator.collection_frozen = True
        coordinator.status = {'pending': None, 'last_evaluation': {'epoch_id': 'old'}}
        (coordinator.control / 'response.json').write_text(json.dumps({'id': old, 'elapsed_seconds': .01,
            'result': {'reason': reason, 'epoch_id': 'old', 'status': 'evaluated', 'verified': False}}))
        coordinator._search_progress()
        assert not coordinator.paused and coordinator.search_phase == 'search'
        assert coordinator._request('search')
        assert coordinator.request['epoch_id'] == 'final'
        assert coordinator.journal.budget()['search_seconds'] == pytest.approx(.11)


def test_exclusion_growth_neither_triggers_epoch_nor_resumes_settled_search(world, resident, monkeypatch):
    before = dict(system=1, function=0, targets=1, normals=0, representative_target=1,
                  obligations=1, completed=1)
    assert not EpochPolicy().due(before, dict(before, obligations=200, completed=150), elapsed=3600)
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        coordinator._seal(coordinator._counts_now())
        coordinator._pause(True, reason='abstained')
        world.commit(0)
        runner = world.runner(deadline=clock.now - 1)
        runner.pump()
        later = coordinator._seal(coordinator._counts_now(), final=True)
        assert later.exclusions and not later.system_ids
        assert coordinator.paused
        assert coordinator.journal.get('search_state')['epoch_id'] == later.epoch_id


@pytest.mark.parametrize('stage', ['plan', 'build'])
@pytest.mark.parametrize('exitcode', [0, 7])
def test_interrupted_stage_reuses_settled_success_or_preserves_old_attempt(
        world, resident, monkeypatch, stage, exitcode):
    coordinator = Coordinator(world.root / 'subject', generation=world.generation.artifact.parent,
        concrete_run=world.run, resident_run=resident.root, limits=LIMITS)
    with Journal(coordinator.output, coordinator._identity(), LIMITS) as journal:
        coordinator.journal = journal
        coordinator.control = coordinator.output / 'control'
        coordinator.root = coordinator.output / 'runs' / 'one'
        coordinator.preparation = Preparation(world.generation.artifact.parent, coordinator.root)
        output = coordinator.preparation.plan.parent if stage == 'plan' else coordinator.preparation.generation
        output.mkdir(parents=True)
        (output / 'evidence').write_text('retained')
        record = completed_owner(coordinator.root / 'logs', stage, exitcode=exitcode)
        coordinator.journal.set('processes', {stage: record})
        coordinator._restore_processes()
        coordinator._stage_output(stage)
        chosen = coordinator.preparation.plan.parent if stage == 'plan' else coordinator.preparation.generation
        assert (output / 'evidence').read_text() == 'retained'
        if exitcode == 0:
            assert chosen == output
            monkeypatch.setattr(coordinator, '_launch', lambda *_: pytest.fail('completed stage was restarted'))
        else:
            assert chosen != output and not chosen.exists()
            # The real command uses exclusive mkdir just like planner/builder.
            command = [sys.executable, '-c', 'import pathlib,sys;pathlib.Path(sys.argv[1]).mkdir()', str(chosen)]
        assert coordinator._stage(stage, [] if exitcode == 0 else command, 2)
        assert chosen.is_dir()


def test_exhausted_stage_budget_never_launches_or_builds_invalid_argv(world, resident, monkeypatch):
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        clock.now = 8
        monkeypatch.setattr(coordinator, '_launch', lambda *_: pytest.fail('expired stage was launched'))
        assert not coordinator._stage('plan', [], 0)
        assert coordinator.gaps['plan'] == 'stage-deadline'


def test_status_and_concrete_polling_are_throttled_without_blocking_warm_completion(world, resident, monkeypatch):
    client = warm.GPEReplayClient
    created = []
    class Generating(client):
        def __init__(self, *args, **kwargs):
            created.append(True)
            super().__init__(*args, **kwargs)
        def status(self, *, ready_only=False, compact=False):
            return {**super().status(), 'state': 'generating', 'replay_available': True}
    monkeypatch.setattr(module, 'GPEReplayClient', Generating)
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        world.commit(0)
        coordinator.warm = world.runner()
        ingest = coordinator.warm.ingest
        polls = []
        def observed():
            polls.append(clock.now)
            return ingest()
        monkeypatch.setattr(coordinator.warm, 'ingest', observed)
        for index in range(200):
            clock.now = index / 100
            coordinator._pump_warm()
            coordinator._resident()
        assert len(created) == 1 and resident.state['status_calls'] == 2
        assert len(polls) == 8
        world.control.allow(0)
        coordinator.warm.close()
        assert world.pool.counts()['system'] == 1


def test_ready_import_does_not_sleep_between_pending_batches(world, resident, monkeypatch):
    ids = tuple(range(2, 262))
    resident.state['ids'] = ids
    _commits(resident.root / 'binradar.br', ids)
    close_original(world.writer, world.run)
    client = warm.GPEReplayClient
    class Ready(client):
        def status(self, *, ready_only=False, compact=False):
            return {**super().status(), 'mutation_ids': list(ids), 'retained_mutations': len(ids)}
    monkeypatch.setattr(module, 'GPEReplayClient', Ready)
    class ExistingGeneration(Coordinator):
        def _prepare(self):
            self.generation = world.generation
            return True
    coordinator = ExistingGeneration(world.root / 'subject', generation=world.generation.artifact.parent,
        concrete_run=world.run, resident_run=resident.root, limits=LIMITS, policy=POLICY, case_timeout=.5)
    sleeps = []
    def idle(seconds):
        assert coordinator.function_batches is None, 'work remained in the ready import queue'
        sleeps.append(seconds)
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=time.monotonic, sleep=idle))
    result = coordinator.run()
    assert result['candidate'] is None and result['coverage'] == 'partial'
    saved = json.loads((coordinator.output / 'result.json').read_text())
    assert saved['closure']['exclusions'] == 259
    with Journal(coordinator.output, coordinator._identity(), LIMITS) as journal:
        assert journal.get('function_import')['retained'] == 260


def test_cleanup_timeout_preserves_sealable_evidence_instead_of_aborting(world, resident, monkeypatch):
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        deadlines = []
        class SlowProducer:
            def poll(self):
                return None
            def stop(self, deadline, cooperative=True):
                deadlines.append(deadline)
                raise TimeoutError('controlled cleanup still draining')
        coordinator.processes['concrete'] = SlowProducer()
        world.commit(0)
        world.control.allow(0)
        coordinator.warm = world.runner()
        coordinator.warm.drain()
        coordinator.collection_cutoff, coordinator.cutoff_at = True, clock.now
        coordinator.external_cutoff = False
        coordinator.warm.deadline = clock.now
        monkeypatch.setattr(coordinator, '_resident', lambda: None)
        coordinator._freeze()
        assert deadlines == [1]  # configured cleanup, not the old hard-coded half second
        assert coordinator.cleanup_gaps['concrete'] == 'controlled cleanup still draining'
        epoch = coordinator.pool.epoch(coordinator.journal.current_epoch)
        assert epoch.system_ids == ('system:0',)
        assert any(gap['reason'] == 'producer-cleanup-incomplete' for gap in epoch.exclusions)


@pytest.mark.parametrize('failure', [KeyboardInterrupt, RuntimeError])
def test_interrupt_and_error_drain_warm_before_returning(native_world, tmp_path, failure):
    generation, run = spinning_generation(native_world)
    class Interrupted(Coordinator):
        def _search_progress(self):
            super()._search_progress()
            if self.warm.summary()['in_flight']:
                raise failure('controlled stop while native work is active')
    coordinator = Interrupted(tmp_path / 'subject', generation=generation, concrete_run=run,
        system_only=True, limits=Limits(end=8, collect=4, search=6, drain=60, cleanup=.5),
        policy=POLICY, case_timeout=180, poll_interval=.01)
    started = time.monotonic()
    result = coordinator.run()
    assert time.monotonic() - started < 2
    assert result['status'] == ('partial' if failure is KeyboardInterrupt else 'infrastructure_error')
    assert result['candidate'] is None and result['verified'] is False
    assert not coordinator.warm._futures
    assert all(not thread.is_alive() for thread in coordinator.warm._executor._threads)
    # Pool ownership ended before result publication, not in a later background drain.
    assert coordinator.warm._closed


def test_stop_all_drains_other_processes_even_when_search_times_out_past_end(world, resident, monkeypatch):
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        clock.now = 12.  # Past T_end (10).
        calls = []

        class StubProcess:
            def __init__(self, name, *, fail=False):
                self.name, self.fail = name, fail
                self.stopped = False

            def poll(self):
                return 0 if self.stopped else None

            def stop(self, deadline, cooperative=True):
                calls.append((self.name, deadline, cooperative))
                if self.fail:
                    raise TimeoutError(f'{self.name}: timed out')
                self.stopped = True
                return 0

        coordinator.processes['search'] = StubProcess('search', fail=True)
        coordinator.processes['concrete'] = StubProcess('concrete')
        coordinator.processes['resident'] = StubProcess('resident')
        with pytest.raises(TimeoutError, match='search: timed out'):
            coordinator._stop_all()
        assert [name for name, _, _ in calls] == ['search', 'concrete', 'resident']
        assert all(deadline == pytest.approx(13.) and not cooperative for _, deadline, cooperative in calls)
        assert coordinator.processes['concrete'].stopped and coordinator.processes['resident'].stopped
