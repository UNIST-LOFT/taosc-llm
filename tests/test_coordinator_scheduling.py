"""Bounded benign scheduling regressions; no benchmark or vulnerable subjects."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import subprocess
import time
from types import SimpleNamespace

import pytest

from binradar.gpe_generation import _digest
from taosc_llm.incremental import coordinator as module, warm
from taosc_llm.incremental.coordinator import Coordinator, EpochPolicy
from taosc_llm.incremental.journal import Journal, Limits
from test_incremental_cli import native_world, row, sha, ROOT  # noqa: F401
from test_incremental_warm import world, resident  # noqa: F401
from test_subject_coordinator import POLICY, LIMITS, close_original, live_original, state, wait_for


@pytest.mark.parametrize('reason', ['done', 'wall-time-reached', 'failed', 'cancelled'])
def test_failed_concrete_keeps_cases_but_never_complete_coverage(native_world, tmp_path, reason):
    generation, run, writer, commit = native_world
    commit(0, b'!')
    if reason in ('done', 'wall-time-reached'):
        terminal = (b'[minimizer] [done]\n' if reason == 'done' else
                    b'[minimizer] [stopped] [reason wall-time-reached]\n')
        with (run / 'minimizer.sbsv').open('ab') as stream:
            stream.write(terminal)
        writer.append(terminal)
    writer.close(reason)
    result = Coordinator(tmp_path / 'subject', generation=generation, concrete_run=run,
        system_only=True, limits=LIMITS, policy=POLICY, workers=1, case_timeout=.5,
        slice_seconds=.5, search={'mode': 'manual', 'statement': 'if (true) goto error_handling;'}).run()
    assert result['status'] == 'evaluated', result
    assert result['closure']['warm']['states'] == {'usable': 1}
    assert result['closure']['warm']['closure_reason'] == reason
    expected = 'partial' if reason in ('failed', 'cancelled') else 'complete'
    assert result['coverage'] == result['candidate']['coverage'] == expected
    if expected == 'partial':
        assert result['closure']['gaps']['concrete'] == 'producer-' + reason
        assert result['candidate']['report']['exclusions'][0]['domain'] == 'SYSTEM'
    assert result['verified'] is False


@pytest.mark.parametrize('handoff', ['pool', 'journal'])
def test_live_seal_recovery_still_advances_on_late_normal(native_world, tmp_path, handoff):
    class InterruptedSeal(Coordinator):
        def _seal(self, counts, *, final=False):
            transition = self.journal.transition_epoch
            def interrupt(*args, **kwargs):
                if handoff == 'journal':
                    transition(*args, **kwargs)
                raise KeyboardInterrupt
            self.journal.transition_epoch = interrupt
            return super()._seal(counts, final=final)
    with live_original(native_world, tmp_path) as (generation, run, producer, send):
        output = tmp_path / 'subject'
        options = dict(generation=generation, concrete_run=run, system_only=True,
            limits=LIMITS, policy=POLICY, workers=1, case_timeout=.5, slice_seconds=.5,
            search={'mode': 'manual', 'statement': 'if (true) goto error_handling;'})
        assert InterruptedSeal(output, **options).run()['interrupted']
        intent = state(output, 'seal_intent')
        assert intent['counts']['system'] == 1
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(Coordinator(output, **options).run)
            wait_for(lambda: state(output, 'first_evaluation'))
            before = state(output, 'current_epoch')
            assert state(output, 'seal_counts')['elapsed'] == intent['elapsed']
            send('normal')
            wait_for(lambda: state(output, 'seal_counts')['counts']['normals'] == 1)
            assert state(output, 'current_epoch') != before
            assert producer.poll() is None
            assert not state(output, 'collection_frozen')
            assert state(output, 'seal_counts')['counts']['normals'] == 1
            send('close')
            result = future.result(timeout=8)
        assert result['status'] == 'evaluated', result
        assert len(result['candidate']['report']['rows']) == 2


def test_closed_backlog_uses_growth_policy_not_per_completion_seals(native_world, tmp_path):
    generation, run, writer, commit = native_world
    commit(0, b'!')
    for index in range(1, 34):
        commit(index, f'normal-{index}'.encode())
    close_original(writer, run)
    output = tmp_path / 'subject'
    policy = EpochPolicy(first_cases=1, first_wait=0, drained_wait=0,
                         interval=3600, priority_cooldown=60)
    result = Coordinator(output, generation=generation, concrete_run=run, system_only=True,
        limits=LIMITS, policy=policy, workers=1, case_timeout=.5, poll_interval=.005,
        slice_seconds=.5, search={'mode': 'manual', 'statement': 'if (true) goto error_handling;'}).run()
    assert result['status'] == 'evaluated', result.get('reason')
    assert len(result['candidate']['report']['rows']) == 34
    with sqlite3.connect(output / 'coordinator.sqlite3') as db:
        seals = db.execute('SELECT COUNT(*) FROM epochs').fetchone()[0]
    assert 1 <= seals <= 5
    assert state(output, 'concrete_closure_consumed') is True


def test_representative_neutral_gap_does_not_block_other_target(native_world, tmp_path, monkeypatch):
    generation, run, writer, commit = native_world
    commit(0, b'!')
    payload = b'!another-target'
    (run / 'minimized/1_input').write_bytes(payload)
    data = row(0, payload).replace(b'[id 0]', b'[id 1]').replace(b'[file 0_input]', b'[file 1_input]')
    with (run / 'minimizer.sbsv').open('ab') as stream:
        stream.write(data)
    writer.append(data)
    writer.commit(sha(payload))
    close_original(writer, run)
    execute = warm.WarmRunner._execute
    def gap(runner, entry):
        if entry.representative:
            return 'unavailable', 'controlled-representative-timeout', None, None
        return execute(runner, entry)
    monkeypatch.setattr(warm.WarmRunner, '_execute', gap)
    result = Coordinator(tmp_path / 'subject', generation=generation, concrete_run=run,
        system_only=True, limits=LIMITS, policy=POLICY, case_timeout=.5, slice_seconds=.5,
        search={'mode': 'manual', 'statement': 'if (true) goto error_handling;'}).run()
    assert result['status'] == 'evaluated', result
    report = result['candidate']['report']
    assert [case['id'] for case in report['rows']] == ['system:1']
    assert report['exclusions'][0]['case_id'] == 'system:0'
    assert result['coverage'] == 'partial' and result['verified'] is False


@contextmanager
def controlled_coordinator(world, resident, monkeypatch, *, search=None):
    clock = SimpleNamespace(now=0.)
    limits = Limits(end=10, collect=8, search=9, drain=60, cleanup=1)
    coordinator = Coordinator(world.root / 'subject', generation=world.generation.artifact.parent,
        concrete_run=world.run, resident_run=resident.root, limits=limits,
        search=search, slice_seconds=.1)
    timer = SimpleNamespace(monotonic=lambda: clock.now)
    monkeypatch.setattr(module, 'time', timer)
    monkeypatch.setattr(warm, 'time', timer)
    with Journal(coordinator.output, coordinator._identity(), limits,
                 clock=lambda: clock.now, wall_clock=lambda: 1000 + clock.now) as journal:
        coordinator.journal = journal
        coordinator.pool, coordinator.generation = world.pool, world.generation
        coordinator.preparation = SimpleNamespace(source=world.root)
        coordinator.control = coordinator.output / 'control'
        coordinator.control.mkdir()
        coordinator.worker = SimpleNamespace(poll=lambda: None)
        monkeypatch.setattr(coordinator, '_start_worker', lambda: None)
        try:
            yield coordinator, clock
        finally:
            if coordinator.function_batches is not None:
                coordinator.function_batches.close()


@pytest.mark.parametrize('crossing', [False, True])
def test_borrowed_ready_at_or_after_cutoff_never_enters_epoch(world, resident, monkeypatch, crossing):
    client = warm.GPEReplayClient
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        class LateClient(client):
            def status(self, *, ready_only=False, compact=False):
                status = super().status()
                clock.now = 8.1
                return status
        monkeypatch.setattr(module, 'GPEReplayClient', LateClient)
        clock.now = 7.9 if crossing else 8.1
        coordinator._resident()
        epoch = coordinator._seal(coordinator._counts_now(), final=True)
        assert epoch.function_ids == ()
        assert epoch.exclusions[0]['reason'] == 'resident-unavailable-at-collection-cutoff'
        assert resident.state['status_calls'] == int(crossing)
        assert coordinator.pinned_resident is None
        assert coordinator._drain_deadline() == pytest.approx(9)


def test_pre_cutoff_ready_inventory_can_finish_import_without_repoll(world, resident, monkeypatch):
    client = warm.GPEReplayClient
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        class ReadyClient(client):
            def status(self, *, ready_only=False, compact=False):
                return {**super().status(), 'mutation_ids': list(resident.state['ids']),
                        'retained_mutations': len(resident.state['ids'])}
        monkeypatch.setattr(module, 'GPEReplayClient', ReadyClient)
        coordinator._resident()
        assert coordinator.pinned_resident['mutation_ids'] == [2]
        clock.now = 8.1
        coordinator.collection_cutoff, coordinator.cutoff_at = True, 8.
        resident.state['ids'] = (2, 3)
        for _ in range(4):
            if coordinator.imported:
                break
            coordinator._resident()
        assert coordinator.imported
        epoch = coordinator._seal(coordinator._counts_now(), final=True)
        assert epoch.function_ids == ('function:parent-a:2',)
        assert resident.state['status_calls'] == 1


@pytest.mark.parametrize('late_reply', [False, True])
def test_live_prefix_enters_epoch_and_borrowed_cutoff_freezes_last_acknowledgement(
        world, resident, monkeypatch, late_reply):
    import struct
    from test_incremental_warm import wire, _group, _function_pair_fixture

    client = warm.GPEReplayClient
    (resident.root / 'gpe-run.json').unlink()
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        class Live(client):
            def status(self, *, compact=False):
                result = {**super().status(), 'state': 'generating', 'replay_available': True,
                          'inventory_revision': len(resident.state['ids'])}
                if late_reply and resident.state['status_calls'] == 2:
                    clock.now = 8.1
                return result
        monkeypatch.setattr(module, 'GPEReplayClient', Live)
        for _ in range(8):
            coordinator._resident()
            if coordinator.function_prefix_complete:
                break
        assert coordinator.function_prefix_complete and not coordinator.imported, coordinator.gaps
        first = coordinator._seal(coordinator._counts_now())
        assert first.function_ids == ('function:parent-a:2',)
        assert coordinator.journal.get('function_import') is None
        with (resident.root / 'binradar.br').open('ab') as stream:
            wire._write_frame(stream, wire.RecordType.BINRADAR_ITERATION,
                struct.pack('<II', 5, 1) + _group(), wire.BINRADAR_ITERATION_TIMEOUT_EXCLUDED)
        _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding, 5)
        resident.state['ids'] = (2, 5)
        clock.now = 1.1
        coordinator._resident()
        for _ in range(8):
            if coordinator.function_prefix_complete:
                break
            coordinator._resident()
        assert coordinator.function_prefix_complete, coordinator.gaps
        clock.now = 8.1
        coordinator.collection_cutoff, coordinator.cutoff_at = True, 8.
        resident.state['ids'] = (2, 5, 9)
        coordinator._resident()
        final = coordinator._seal(coordinator._counts_now(), final=True)
        expected = ('function:parent-a:2',) if late_reply else ('function:parent-a:2', 'function:parent-a:5')
        assert final.function_ids == expected
        assert first.function_ids == ('function:parent-a:2',)
        assert coordinator.imported and not coordinator.gaps
        assert resident.state['status_calls'] == 2
        assert coordinator.journal.get('function_import')['retained'] == len(expected)


def test_owned_resident_imports_final_prefix_during_drain(world, resident, monkeypatch):
    import struct
    from test_incremental_warm import wire, _group, _function_pair_fixture

    client = warm.GPEReplayClient
    phase = {'state': 'generating'}
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        class Live(client):
            def status(self, *, compact=False):
                return {**super().status(), 'state': phase['state'], 'replay_available': True}
        monkeypatch.setattr(module, 'GPEReplayClient', Live)
        coordinator.processes['resident'] = SimpleNamespace(poll=lambda: None)
        for _ in range(8):
            coordinator._resident()
            if coordinator.function_prefix_complete:
                break
        assert coordinator.function_prefix_complete and not coordinator.imported, coordinator.gaps
        with (resident.root / 'binradar.br').open('ab') as stream:
            wire._write_frame(stream, wire.RecordType.BINRADAR_ITERATION,
                struct.pack('<II', 5, 1) + _group(), wire.BINRADAR_ITERATION_TIMEOUT_EXCLUDED)
        _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding, 5)
        resident.state['ids'] = (2, 5)
        phase['state'] = 'ready'
        clock.now = 8.1
        coordinator.collection_cutoff, coordinator.cutoff_at = True, 8.
        for _ in range(8):
            coordinator._resident()
            if coordinator.imported:
                break
        assert coordinator.imported and not coordinator.gaps
        assert coordinator._seal(coordinator._counts_now(), final=True).function_ids == (
            'function:parent-a:2', 'function:parent-a:5')
        assert resident.state['status_calls'] == 2


def test_response_consumed_once_and_model_timeout_resumes_with_longer_window(world, resident, monkeypatch):
    with controlled_coordinator(world, resident, monkeypatch,
            search={'mode': 'llm', 'operation_timeout': 2}) as (coordinator, clock):
        path = coordinator.control / 'response.json'
        path.write_text(json.dumps({'id': 'old', 'result': {'rows': ['old report'] * 512}}))
        assert coordinator._request('search')
        assert coordinator.request['deadline'] == 2
        assert coordinator.journal.budget()['search_seconds'] == .1
        read = Path.read_bytes
        reads = []
        def observed(file):
            if file == path:
                reads.append(file)
            return read(file)
        monkeypatch.setattr(Path, 'read_bytes', observed)
        for _ in range(100):
            coordinator._search_progress()
        assert reads == []
        identity = coordinator.request['id']
        path.write_text(json.dumps({'id': identity, 'result': {'reason': 'model-operation-deadline'}}))
        # In this transport-only fixture there is no completed epoch checkpoint.
        coordinator.status = {'pending': {'candidate': 'unexecuted'}}
        clock.now = 2
        coordinator._search_progress()
        assert len(reads) == 1 and not coordinator.paused
        assert coordinator.journal.budget()['search_seconds'] == 2
        assert coordinator._request('search')
        assert coordinator.request['deadline'] == 4


@pytest.mark.parametrize('seconds,delta,expected', [(0, 1000, 9), (.01, 1, 8.99), (.5, 2, 8), (10, 1000, 7.5)])
def test_measured_reconciliation_reserve_uses_uncached_delta_and_cap(
        world, resident, monkeypatch, seconds, delta, expected):
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        coordinator.status = {'reconciliation_cost': {'seconds_per_case': seconds,
            'cached_counts': [{'system': 100, 'function': 50}]}}
        coordinator.warm = SimpleNamespace(deadline=8, execution_deadline=9)
        coordinator._reserve_reconciliation({'system': 100 + delta, 'function': 50})
        assert coordinator.journal.deadline('search') == expected
        assert coordinator.journal.deadlines['search'] == expected
        if expected < 9:
            saved = coordinator.journal.get('reconciliation_reserve')
            assert saved['uncached_cases'] == delta
            assert saved['estimated_seconds'] == pytest.approx(seconds * delta)
            assert coordinator.warm.deadline <= expected
            assert coordinator.warm.execution_deadline <= 9
            # Completing delta work cannot regrant time.
            coordinator.status['reconciliation_cost']['cached_counts'][0]['system'] += delta
            coordinator._reserve_reconciliation({'system': 100 + delta, 'function': 50})
            assert coordinator.journal.deadline('search') == expected
            clock.now = expected
            assert coordinator.journal.remaining('search') == 0
            assert not coordinator._request('search')
            assert coordinator._request('reconcile')
            assert coordinator.request['deadline'] == pytest.approx(9)


def test_paired_reserve_bounds_search_reconcile_and_drain_without_moving_subject_end(
        world, resident, monkeypatch):
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        coordinator.post_reconcile_reserve = 3
        coordinator.slice_seconds = 10
        assert coordinator._request('search')
        assert coordinator.request['deadline'] == 6
        assert coordinator._drain_deadline() == 6
        coordinator.journal.finish(coordinator.request['id'], search_seconds=0)
        coordinator.request = None
        assert coordinator._request('reconcile')
        assert coordinator.request['deadline'] == 6
        assert coordinator.journal.deadline('end') == 10
        assert coordinator._identity()['post_reconcile_reserve'] == 3


def test_adaptive_reserve_does_not_spend_paired_tail(world, resident, monkeypatch):
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        coordinator.post_reconcile_reserve = 3
        coordinator.status = {'reconciliation_cost': {'seconds_per_case': 2.,
            'cached_counts': [{'system': 0, 'function': 0}]}}
        coordinator._reserve_reconciliation({'system': 10, 'function': 0})
        assert coordinator.journal.deadline('search') < coordinator._reconcile_deadline() == 6
        assert coordinator.journal.deadline('end') == 10


def test_adaptive_search_deadline_survives_journal_reopen(world, resident, monkeypatch):
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        coordinator.status = {'reconciliation_cost': {'seconds_per_case': 1.,
            'cached_counts': [{'system': 0, 'function': 0}]}}
        coordinator._reserve_reconciliation({'system': 100, 'function': 0})
        identity, limits, output = coordinator._identity(), coordinator.limits, coordinator.output
    clock.now = 1
    with Journal(output, identity, limits, clock=lambda: clock.now,
                 wall_clock=lambda: 1000 + clock.now) as resumed:
        assert resumed.deadline('search') == 7.5
        assert resumed.remaining('search') == 6.5
        assert resumed.deadline('end') == 10


def test_reconciliation_reserve_sums_each_shortlisted_guard_delta(world, resident, monkeypatch):
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        coordinator.status = {'reconciliation_cost': {'seconds_per_case': .1,
            'cached_counts': [{'system': 20, 'function': 0}, {'system': 10, 'function': 5}]}}
        coordinator._reserve_reconciliation({'system': 20, 'function': 5})
        saved = coordinator.journal.get('reconciliation_reserve')
        assert saved['uncached_cases'] == 15
        assert saved['search'] == 7.5 and saved['collect'] <= saved['search']
        assert coordinator.journal.deadline('end') == 10


def spinning_generation(native_world):
    generation, run, writer, commit = native_world
    commit(0, b'!')
    close_original(writer, run)
    source = generation / 'benign.c'
    source.write_text(source.read_text().replace('dest(&state);',
        'for (;;) __asm__ volatile("pause"); /* benign watchdog fixture */\n    dest(&state);'))
    artifact = generation / 'benign.brgpatched'
    compiled = subprocess.run(['cc', '-std=gnu11', '-O2', '-DGPE_BRGC', '-DGPE_SELECTABLE',
        '-I' + str(generation), '-I' + str(ROOT / 'resources/patches'),
        '-I' + str(ROOT / 'utils/e9patch/examples'), str(source), '-o', str(artifact)],
        capture_output=True, timeout=20)
    assert compiled.returncode == 0, compiled.stderr
    manifest = json.loads((generation / 'generation.json').read_bytes())
    manifest.pop('generation_id')
    manifest['files'][artifact.name] = sha(artifact.read_bytes())
    manifest['generation_id'] = _digest(manifest)
    (generation / 'generation.json').write_text(json.dumps(manifest))
    return generation, run


def test_long_configured_drain_cannot_extend_real_warm_subject_deadline(native_world, tmp_path):
    generation, run = spinning_generation(native_world)
    started = time.monotonic()
    result = Coordinator(tmp_path / 'subject', generation=generation, concrete_run=run,
        system_only=True, limits=Limits(end=1, collect=.8, search=.9, drain=60, cleanup=.1),
        policy=POLICY, case_timeout=180, poll_interval=.01).run()
    assert time.monotonic() - started < 2
    root = tmp_path / 'subject' / state(tmp_path / 'subject', 'layout')
    with sqlite3.connect(root / 'pool/pool.sqlite3') as db:
        assert db.execute("SELECT json_extract(case_json,'$.timeout') FROM cases").fetchone()[0] == 180
    assert result['coverage'] == 'partial' and result['candidate'] is None
    assert result['closure']['warm']['in_flight'] == 0
    assert result['verified'] is False


@pytest.fixture
def schedule_window(tmp_path, monkeypatch):
    """Stop at the scheduling boundary, before any preparation or native work."""
    clock = SimpleNamespace(now=0.)
    source = tmp_path / 'source'
    source.mkdir()
    observed = []

    class Scheduled(BaseException):
        pass

    def journal(*args, **kwargs):
        return Journal(*args, clock=lambda: clock.now,
                       wall_clock=lambda: 1000 + clock.now, **kwargs)

    def stop(coordinator):
        observed.append({'limits': coordinator.limits,
            'requested': coordinator.journal.limits,
            'reserve': coordinator.post_reconcile_reserve,
            'deadlines': coordinator.journal.deadlines,
            'reconcile': coordinator._reconcile_deadline(),
            'drain': coordinator._drain_deadline()})
        raise Scheduled

    monkeypatch.setattr(module, 'Journal', journal)
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(Coordinator, '_restore_processes', stop)

    def run(**kwargs):
        with pytest.raises(Scheduled):
            Coordinator(tmp_path / 'subject', source=source, **kwargs).run()
        return observed[-1]

    def paired_run(**kwargs):
        from taosc_llm.incremental.paired import run_paired
        with pytest.raises(Scheduled):
            run_paired(tmp_path / 'paired', source=source, llm_mode='no-llm', **kwargs)
        return observed[-1]

    return SimpleNamespace(run=run, paired_run=paired_run, clock=clock)


@pytest.mark.parametrize('remaining', [600., 60., .06])
def test_runtime_window_keeps_real_collection_drain_and_cleanup(schedule_window, remaining):
    snapshot = schedule_window.run(remaining_timeout=remaining)
    limits = snapshot['limits']
    assert limits.collect == pytest.approx(remaining * 7 / 8)
    assert limits.search == pytest.approx(remaining * 23 / 24)
    assert limits.drain == limits.cleanup == pytest.approx(remaining / 120)
    assert snapshot['requested'] == Limits()
    assert snapshot['deadlines']['end'] == remaining
    assert snapshot['drain'] == pytest.approx(limits.collect + limits.drain)
    assert snapshot['reconcile'] == pytest.approx(remaining - limits.cleanup)
    schedule_window.clock.now = remaining / 2
    resumed = schedule_window.run(remaining_timeout=7200)
    assert resumed['limits'] == limits
    assert resumed['deadlines'] == snapshot['deadlines']
    assert resumed['reconcile'] == snapshot['reconcile']


def test_allocated_runtime_window_keeps_existing_child_phase_offsets(schedule_window):
    requested = Limits(end=600, collect=125, search=175, drain=5, cleanup=5)
    snapshot = schedule_window.run(
        limits=requested, remaining_timeout=500, allocated_schedule=True)
    assert snapshot['limits'] == Limits(end=500, collect=125, search=175, drain=5, cleanup=5)
    assert snapshot['deadlines'] == {'collect': 125, 'search': 175, 'end': 500}
    schedule_window.clock.now = 100
    resumed = schedule_window.run(
        limits=requested, remaining_timeout=400, allocated_schedule=True)
    assert resumed == snapshot


def test_expired_runtime_window_keeps_every_work_deadline_closed(schedule_window):
    snapshot = schedule_window.run(remaining_timeout=0)
    assert snapshot['limits'] == Limits(end=0, collect=0, search=0, drain=0, cleanup=0)
    assert snapshot['deadlines'] == {'collect': 0, 'search': 0, 'end': 0}
    assert snapshot['drain'] == snapshot['reconcile'] == 0


@pytest.mark.parametrize('seconds,expected', [(0., 575.), (1., 495.), (100., 450.)])
def test_adaptive_reserve_uses_shortened_end_and_cleanup(
        world, resident, monkeypatch, seconds, expected):
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        # This fixture's requested end is ten seconds; use the real defaults to
        # exercise a dispatcher window shorter than a two-hour request.
        coordinator.journal.close()
        requested = Limits()
        with Journal(world.root / 'shortened', coordinator._identity(), requested,
                     clock=lambda: clock.now, wall_clock=lambda: 1000 + clock.now) as journal:
            coordinator.journal = journal
            coordinator.limits = journal.tighten_remaining(600)
            coordinator.status = {'reconciliation_cost': {'seconds_per_case': seconds,
                'cached_counts': [{'system': 0, 'function': 0}]}}
            coordinator._reserve_reconciliation({'system': 100, 'function': 0})
            assert journal.deadline('search') == expected
            assert journal.deadline('end') == 600
            assert coordinator._reconcile_deadline() == 595

