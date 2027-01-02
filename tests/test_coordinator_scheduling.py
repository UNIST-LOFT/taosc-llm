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


@pytest.mark.parametrize('usable,elapsed,drained,closed,expected', [
    (1, 0, False, True, False),
    (31, 10000, False, True, False),
    (32, 0, False, True, True),
    (1, 0, True, True, True),
    (1, 10000, True, False, False),
])
def test_frozen_first_epoch_waits_for_minimum_or_actual_closed_drain(
        usable, elapsed, drained, closed, expected):
    counts = {'system': usable, 'targets': 1}
    assert EpochPolicy().first(counts, elapsed=elapsed, drained=drained,
                               closed=closed, frozen=True) is expected
    assert not EpochPolicy().first(dict(counts, targets=0), elapsed=elapsed,
                                   drained=drained, closed=closed, frozen=True)


def frozen_native(native_world, tmp_path):
    """Bind the real harmless executable to an immutable finite input receipt."""
    from binradar.frozen_corpus import create_view

    generation, run, writer, _ = native_world
    close_original(writer, run)
    source = tmp_path / 'frozen-init'
    (source / 'input').mkdir(parents=True)
    (source / 'input' / 'seed').write_bytes(b'!')
    (source / 'poc').write_bytes(b'!')
    (source / 'benign.orig').write_bytes(b'controlled original evidence fixture')
    (source / 'generate-concrete.env').write_text(
        'BINARY=benign\nPOC_DIR=input\nPOC_INPUT=poc\nTEST_CMD=@@\nPATCH_LOC=0x1000\n')
    (source / 'patch-location').write_text('0x1000\n')
    (source / 'destinations').write_text('0\n1\n')
    (source / 'args').write_text('@@\n')
    (source / 'weakness').write_text('CWE-617\n')
    (source / 'out').mkdir()
    (source / 'out' / 'br-gen-con').symlink_to(run, target_is_directory=True)
    view = create_view(source, tmp_path / 'view' / 'frozen-view.json', cutoff_ms=None)
    manifest = json.loads((generation / 'generation.json').read_bytes())
    manifest.pop('generation_id')
    manifest.update(input_mode='frozen', frozen_view=view.reference(generation), frozen_inputs=view.binding)
    manifest['generation_id'] = _digest(manifest)
    (generation / 'generation.json').write_text(json.dumps(manifest))
    return generation, view


def test_frozen_fixed_success_closes_missing_resident_early_and_keeps_warm_gap(
        native_world, tmp_path, monkeypatch):
    _, run, _, commit = native_world
    commit(0, b'!')
    commit(1, b'A')
    generation, view = frozen_native(native_world, tmp_path)
    resident = tmp_path / 'resident-not-ready'
    resident.mkdir()
    execute = warm.WarmRunner._execute

    def gap(runner, entry):
        if entry.case_id == 'system:1':
            return 'unavailable', 'controlled-neutral-timeout', None, None
        return execute(runner, entry)

    monkeypatch.setattr(warm.WarmRunner, '_execute', gap)
    owner = Coordinator(tmp_path / 'frozen-fixed', frozen_view=view.path,
        generation=generation, resident_run=resident,
        limits=Limits(end=12, collect=9, search=10, drain=.1, cleanup=.2, max_evaluations=16),
        policy=EpochPolicy(), workers=1, case_timeout=.5, normal_exit=17,
        poll_interval=.005, slice_seconds=.5,
        search={'mode': 'no-llm', 'weakness': 'CWE-617', 'max_atoms': 16, 'beam_width': 2})
    result = owner.run()
    assert result['reconciled'] and result['candidate'] is not None, result
    assert result['elapsed_seconds'] < 6
    assert result['closure']['collection_stop_reason'] == 'fixed-qualified'
    assert result['closure']['warm']['states'] == {'usable': 1, 'unavailable': 1}
    assert result['closure']['gaps']['resident'] == 'resident-unavailable-at-collection-cutoff'
    candidate = result['candidate']
    assert candidate['candidate']['origin'] == 'fixed'
    assert candidate['report']['qualification']['accepted']
    assert not candidate['report']['rejected']
    assert any(gap['case_id'] == 'system:1' for gap in candidate['report']['exclusions'])
    assert candidate['epoch_id'] == result['final_epoch'] == result['last_completed_epoch']
    assert result['coverage'] == candidate['coverage'] == 'partial'
    assert result['verified'] is False


@pytest.mark.parametrize('condition,expected', [
    ('qualified-with-gaps', True), ('live', False), ('in-flight-warm', False),
    ('pending-warm', False), ('input-open', False), ('in-flight-search', False),
    ('pending-assessment', False), ('pending-recheck', False), ('stale-epoch', False),
    ('optimum-not-fixed', False), ('unqualified', False), ('unsettled', False),
])
def test_frozen_fixed_settlement_requires_drained_current_qualified_scope(
        world, resident, monkeypatch, condition, expected):
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, _):
        coordinator.frozen_view = None if condition == 'live' else object()
        coordinator.journal.transition_epoch('current')
        coordinator.paused = condition != 'unsettled'
        coordinator.status = {
            'epoch_id': 'old' if condition == 'stale-epoch' else 'current',
            'incumbent': 'fixed',
            'incumbent_qualification': {'accepted': condition != 'unqualified', 'repairs': 1,
                                      'required_gaps': 2},
            'pending': {'candidate': 'fixed'} if condition == 'pending-assessment' else None,
            'recheck': {'candidates': ['fixed']} if condition == 'pending-recheck' else None}
        coordinator.journal.set('search_state', {'reason': (
            'observed-epoch-optimum' if condition == 'optimum-not-fixed' else 'fixed-qualified')})
        if condition == 'in-flight-search':
            coordinator.request = {'kind': 'search'}
        summary = {'input_supply_closed': condition != 'input-open', 'collection_closed': True,
                   'in_flight': int(condition == 'in-flight-warm'),
                   'states': {'usable': 1, 'unavailable': 1, 'pending': int(condition == 'pending-warm')}}
        assert coordinator._frozen_fixed_settled(summary) is expected


def test_resident_stop_acknowledgement_cannot_extend_remaining_drain(world, resident, monkeypatch):
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        coordinator.collection_cutoff, coordinator.cutoff_at = True, 8.
        coordinator.processes['resident'] = SimpleNamespace(poll=lambda: None)
        clock.now = 8.9
        timeouts = []
        monkeypatch.setattr(module, 'stop_generation', lambda endpoint, timeout: timeouts.append(timeout))
        coordinator._stop_collection()
        assert timeouts == [pytest.approx(.1)]
        coordinator.journal.set('resident_stop_accepted', False)
        clock.now = 9.1
        coordinator._stop_collection()
        assert len(timeouts) == 1


def test_frozen_ordinary_growth_coalesces_without_cancelling_inflight_search(world, monkeypatch):
    from test_incremental_frozen import bound_generation, frozen_source
    from test_incremental_warm import _settled

    for index in range(3):
        world.commit(index, normal=index > 0)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    resident = world.root / 'still-generating'
    resident.mkdir()
    requests, cancellations, seals = [], [], []

    class Coalescing(Coordinator):
        ticks = 0

        def _search_progress(self):
            # Keep the first provider operation alive through both late warm
            # completions, then acknowledge it at an operation boundary.
            if self.ticks == 4:
                assert len(requests) == 1 and self.request is not None
                assert self.pool.counts()['system'] == 3
                self.request = None

        def _resident(self):
            self.ticks += 1
            if self.ticks <= 3:
                index = self.ticks - 1
                world.control.entered(index)
                world.control.allow(index)
                _settled(self.warm, index)

        def _request(self, kind):
            requests.append((kind, self.journal.current_epoch))
            if len(requests) == 2:
                assert self.pool.epoch(requests[0][1]).system_ids == ('system:0',)
                assert self.pool.epoch(requests[1][1]).system_ids == ('system:0', 'system:1', 'system:2')
                raise KeyboardInterrupt
            self.request = {'id': 'held-operation', 'kind': kind, 'epoch_id': self.journal.current_epoch}
            return True

        def _cancel_search(self):
            cancellations.append(self.ticks)

        def _seal(self, counts, *, final=False):
            result = super()._seal(counts, final=final)
            seals.append((counts['system'], self.concrete_closure_consumed))
            return result

    result = Coalescing(world.root / 'coalesced', frozen_view=view.path,
        generation=generation.artifact.parent, resident_run=resident, workers=1,
        policy=EpochPolicy(first_cases=1, growth_cases=1, growth_minimum=1, priority_cooldown=0),
        limits=Limits(end=10, collect=8, search=9, drain=.1, cleanup=.1), poll_interval=.001).run()
    assert result['interrupted']
    assert [kind for kind, _ in requests] == ['search', 'search']
    assert requests[0][1] != requests[1][1]
    assert seals == [(1, False), (3, True)]
    assert cancellations == []


def test_frozen_unusable_drained_supply_does_not_wait_out_search_budget(world, monkeypatch):
    from test_incremental_frozen import bound_generation, forbidden_reader, frozen_source

    world.commit(0)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    monkeypatch.setattr(warm.WarmRunner, '_execute',
        lambda *args: ('unavailable', 'controlled-neutral-timeout', None, None))
    monkeypatch.setattr(Coordinator, '_launch', forbidden_reader)
    result = Coordinator(world.root / 'unusable-drain', frozen_view=view.path,
        generation=generation.artifact.parent, system_only=True, workers=1,
        limits=Limits(end=10, collect=8, search=9, drain=.1, cleanup=.1), poll_interval=.001).run()
    assert result['status'] == 'no_candidate'
    assert result['reason'] == 'missing-usable-neutral-target'
    assert result['reconciled'] and result['elapsed_seconds'] < 3
    assert result['closure']['warm']['states'] == {'unavailable': 1}
    assert result['coverage'] == 'partial' and result['verified'] is False


def test_frozen_epoch_restore_does_not_consume_undrained_input_closure(world):
    from taosc_llm.incremental.store import EvidencePool
    from test_incremental_frozen import bound_generation, frozen_source
    from test_incremental_warm import _settled

    world.commit(0)
    world.commit(1, normal=True)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    owner = Coordinator(world.root / 'closure-resume', frozen_view=view.path,
        generation=generation.artifact.parent, system_only=True)
    with Journal(owner.output, owner._identity(), owner.limits) as journal:
        owner.journal = journal
        with EvidencePool(world.root / 'closure-pool', generation, create=True) as pool:
            owner.pool = pool
            with warm.WarmRunner(pool, world.run, workers=1) as runner:
                owner.warm = runner
                try:
                    runner.pump()
                    world.control.entered(0)
                    world.control.allow(0)
                    _settled(runner, 0)
                    runner.pump()
                    world.control.entered(1)
                    owner._seal(owner._counts_now())
                    assert not owner.concrete_closure_consumed
                    owner._restore_epochs()
                    assert not owner.concrete_closure_consumed
                    assert journal.get('concrete_closure_consumed') is False
                    world.control.allow(1)
                    _settled(runner, 1)
                    runner.pump()
                    owner._seal(owner._counts_now())
                    assert journal.get('concrete_closure_consumed') is True
                finally:
                    world.control.allow_all()


def test_collection_frozen_only_reconciles_after_search_settles(native_world, tmp_path):
    generation, run, writer, commit = native_world
    commit(0, b'!')
    close_original(writer, run)
    requests = []

    class Observed(Coordinator):
        def _request(self, kind):
            requests.append((kind, self.collection_frozen))
            return super()._request(kind)

    result = Observed(tmp_path / 'final-only', generation=generation, concrete_run=run,
        system_only=True, limits=LIMITS, policy=POLICY, workers=1, normal_exit=17,
        case_timeout=.5, slice_seconds=.5,
        search={'mode': 'manual', 'statement': 'if (true) goto error_handling;'}).run()
    assert result['status'] == 'evaluated' and result['reconciled'], result
    assert requests[0] == ('search', False)
    assert requests[-1] == ('reconcile', True)
    assert all(kind == 'reconcile' for kind, frozen in requests if frozen)


def test_frozen_automatic_search_uses_one_priority_action_not_repeated_enumeration(
        native_world, tmp_path, monkeypatch):
    import shutil
    from test_destination_live import controlled_proposals, UNREPAIRED
    from test_incremental_frozen import frozen_plan

    _, _, _, commit = native_world
    commit(0, b'!')
    commit(1, b'A')
    generation, view = frozen_native(native_world, tmp_path)
    plan = frozen_plan(tmp_path / 'plan.json', view)
    metadata = json.loads(plan.read_bytes())
    metadata['patch_location'] = 0x1000
    plan.write_text(json.dumps(metadata))
    owner = Coordinator(tmp_path / 'one-frozen-action', frozen_view=view.path,
        observation_plan=plan, system_only=True, limits=LIMITS, policy=POLICY,
        workers=1, normal_exit=17, case_timeout=.5, poll_interval=.005, slice_seconds=.5,
        search={'mode': 'no-llm', 'fixed_first': False})
    builds = []

    def build(name, argv, timeout):
        assert '--generate-gpe' in argv
        destination = int(argv[argv.index('--destination') + 1], 16)
        assert destination == 0, 'an unrepaired frozen search must not restart the expensive arm'
        path = Path(argv[argv.index('--output') + 1])
        shutil.copytree(generation, path)
        manifest = json.loads((path / 'generation.json').read_bytes())
        manifest.pop('generation_id')
        manifest['frozen_view'] = view.reference(path)
        manifest['generation_id'] = _digest(manifest)
        (path / 'generation.json').write_text(json.dumps(manifest))
        builds.append(destination)
        return True

    monkeypatch.setattr(owner, '_stage', build)
    launches = controlled_proposals(monkeypatch, UNREPAIRED)
    result = owner.run()
    assert result['reconciled'] and result['status'] == 'evaluated', result
    assert not result['candidate']['report']['qualification']['accepted']
    assert [name for name, _ in launches] == ['search']
    assert builds == [0]
    assert result['destination_search']['synthesis_limit'] == 1
    assert [trial['index'] for trial in result['destination_search']['trials']] == [0]
    assert result['destination_search']['not_tried'] == [
        {'index': 1, 'destination': 1, 'reason': 'frozen-synthesis-priority'}]
    assert result['budget']['evaluations'] == sum(
        trial['result']['budget']['evaluations'] for trial in result['destination_search']['trials'])
    assert result['verified'] is False


