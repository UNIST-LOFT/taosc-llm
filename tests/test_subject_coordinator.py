"""Subject scheduling against benign native artifacts and a live committed writer."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import select
import sqlite3
import subprocess
import sys
import time

import pytest

from binradar import concrete_stream as concrete
from binradar.gpe_generation import _digest, _run_binding, load_generation
from taosc_llm.incremental.coordinator import Coordinator, EpochPolicy
from taosc_llm.incremental.journal import Limits
from taosc_llm.incremental.search_worker import CoordinatedSession, operate
from taosc_llm.incremental.session import SearchLimit

from test_incremental_cli import native_world  # noqa: F401
from test_gpe_session import worlds  # noqa: F401


POLICY = EpochPolicy(first_cases=1, first_wait=0, drained_wait=0,
                     growth_cases=1, priority_cooldown=0, interval=.1)
LIMITS = Limits(end=8, collect=4, search=6, drain=.5, cleanup=.5, max_evaluations=16)


def wait_for(predicate, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = predicate()
        if result:
            return result
        time.sleep(.01)
    raise AssertionError('bounded fixture event did not arrive')


def state(output, key):
    path = output / 'coordinator.sqlite3'
    if not path.is_file():
        return None
    with sqlite3.connect(path) as db:
        try:
            row = db.execute('SELECT value FROM state WHERE key=?', (key,)).fetchone()
        except sqlite3.OperationalError:
            return None
    return None if row is None else json.loads(row[0])


def close_original(writer, run):
    terminal = b'[minimizer] [done]\n'
    with (run / 'minimizer.sbsv').open('ab') as stream:
        stream.write(terminal)
    writer.append(terminal)
    writer.close('done')


@contextmanager
def live_original(native_world, tmp_path):
    directory, original_run, _, _ = native_world
    run = tmp_path / 'live-original'
    run.mkdir()
    (run / 'minimized').mkdir()
    (run / 'original-identity.json').write_bytes((original_run / 'original-identity.json').read_bytes())
    (run / 'minimizer.sbsv').write_bytes(concrete.HEADER)
    code = '''import json,sys
from pathlib import Path
from binradar import concrete_stream as concrete
from test_incremental_cli import row,sha
from test_subject_coordinator import close_original
run=Path(sys.argv[1])
writer=concrete.ConcreteWriter(run,json.loads((run/'original-identity.json').read_bytes()),started_at=1)
def commit(index,payload):
    (run/'minimized'/f'{index}_input').write_bytes(payload)
    data=row(index,payload)
    with (run/'minimizer.sbsv').open('ab') as stream: stream.write(data)
    writer.append(data); writer.commit(sha(payload)); writer.publish()
commit(0,b'!')
print('ready',flush=True)
for command in sys.stdin:
    if command.strip()=='normal': commit(1,b'A'); print('normal',flush=True)
    elif command.strip()=='close': break
close_original(writer, run)
'''
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join((str(Path(__file__).parent.resolve()),
        str(Path(__file__).parents[1].resolve() / 'src'), str(Path(__file__).parents[3].resolve())))
    process = subprocess.Popen([sys.executable, '-c', code, str(run)], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    assert select.select([process.stdout], [], [], 3)[0]
    assert process.stdout.readline().strip() == 'ready'
    manifest = json.loads((directory / 'generation.json').read_bytes())
    manifest.pop('generation_id')
    manifest['run'] = _run_binding(run)[0]
    manifest['generation_id'] = _digest(manifest)
    (directory / 'generation.json').write_text(json.dumps(manifest))
    def send(command):
        process.stdin.write(command + '\n')
        process.stdin.flush()
    try:
        yield directory, run, process, send
    finally:
        if process.poll() is None:
            send('close')
        process.communicate(timeout=3)
        assert process.returncode == 0


def test_first_evaluation_overlaps_real_producer_and_late_normal_revokes_fixed(
        native_world, tmp_path):
    with live_original(native_world, tmp_path) as (generation, run, producer, send):
        output = tmp_path / 'subject'
        coordinator = Coordinator(output, generation=generation, concrete_run=run,
            system_only=True, limits=LIMITS, policy=POLICY, workers=1, normal_exit=17,
            case_timeout=.5, slice_seconds=.5,
            search={'mode': 'no-llm', 'weakness': 'CWE-617', 'max_atoms': 16, 'beam_width': 2})
        with ThreadPoolExecutor(max_workers=1) as executor:
            running = executor.submit(coordinator.run)
            first = wait_for(lambda: state(output, 'first_evaluation'))
            assert producer.poll() is None
            assert first['concrete_running'] and not first['resident_ready']
            assert first['qualification']['accepted']
            send('normal')
            assert select.select([producer.stdout], [], [], 2)[0]
            assert producer.stdout.readline().strip() == 'normal'
            send('close')
            result = running.result(timeout=8)
        assert result['verified'] is False and result['verification'] == 'not_run'
        assert result['reconciled']
        root = output / state(output, 'layout')
        with sqlite3.connect(root / 'search' / 'archive.sqlite3') as db:
            assert db.execute("SELECT reason FROM fixed_rejections WHERE candidate_id=?",
                              (first['candidate'],)).fetchone() == ('normal_repair_fired',)
        if result['candidate'] is not None:
            assert result['candidate']['candidate']['origin'] != 'fixed'
            assert result['candidate']['epoch_id'] == result['final_epoch']
            assert result['candidate']['verified'] is False
        # Recover a missing projection without reopening collection or search.
        (output / 'result.json').unlink()
        # A completed subject never silently includes a later corpus on reopen.
        reopened = Coordinator(output, generation=generation, concrete_run=run,
            system_only=True, limits=LIMITS, policy=POLICY, workers=1, normal_exit=17,
            case_timeout=.5, slice_seconds=.5,
            search={'mode': 'no-llm', 'weakness': 'CWE-617', 'max_atoms': 16, 'beam_width': 2}).run()
        assert reopened == result
        assert json.loads((output / 'result.json').read_bytes()) == result


def test_delayed_missing_resident_does_not_gate_system_search(native_world, tmp_path):
    generation, run, _, commit = native_world
    commit(0, b'!')
    resident = tmp_path / 'delayed-resident'
    resident.mkdir()
    output = tmp_path / 'subject'
    limits = Limits(end=3, collect=1, search=2, drain=.2, cleanup=.2, max_evaluations=8)
    result = Coordinator(output, generation=generation, concrete_run=run, resident_run=resident,
        limits=limits, policy=POLICY, case_timeout=.2, slice_seconds=.5,
        search={'mode': 'manual', 'statement': 'if (true) goto error_handling;'}).run()
    assert state(output, 'first_evaluation')['resident_ready'] is False
    assert result['status'] == 'evaluated', result
    assert result['coverage'] == 'partial' and result['candidate']['coverage'] == 'partial'
    assert result['closure']['gaps']['resident'] == 'resident-unavailable-at-collection-cutoff'
    assert result['candidate']['report']['exclusions'][0]['domain'] == 'FUNCTION'
    assert not result['verified']


def test_naturally_closed_producer_drains_backlog_before_final_seal(native_world, tmp_path):
    generation, run, writer, commit = native_world
    for index, payload in enumerate((b'!', b'A', b'B', b'C', b'D')):
        commit(index, payload)
    close_original(writer, run)
    result = Coordinator(tmp_path / 'closed-subject', generation=generation, concrete_run=run,
        system_only=True, limits=LIMITS, policy=POLICY, workers=1, case_timeout=.5,
        slice_seconds=.5, normal_exit=17,
        search={'mode': 'manual', 'statement': 'if (true) goto error_handling;'}).run()
    assert result['status'] == 'evaluated', result
    assert result['closure']['warm']['states'] == {'usable': 5}
    assert result['closure']['warm']['in_flight'] == 0
    assert result['closure']['warm']['cutoff_reason'] is None
    assert result['warm']['cutoff_reason'] is None
    assert len(result['candidate']['report']['rows']) == 5
    assert result['budget']['evaluations'] >= 1


@pytest.mark.parametrize('failure', ['owner-loss', 'partial'])
def test_live_preparation_failure_after_first_evaluation_remains_coverage_gap(
        native_world, tmp_path, monkeypatch, failure):
    from types import SimpleNamespace
    from binradar.gpe_policy import resolve_execution_policy
    from taosc_llm.incremental.preparation import SharedPreparation
    from test_incremental_policy import _shared_preparation
    with live_original(native_world, tmp_path) as (generation, run, producer, send):
        prepared = _shared_preparation(SimpleNamespace(root=tmp_path, run=run,
            generation=load_generation(generation, run)), status='ready',
            policy=resolve_execution_policy(None, options={'case_timeout': .5}, environ={}))
        monkeypatch.setattr(SharedPreparation, 'generation', lambda *args, **kwargs: generation)
        owner = Coordinator(tmp_path / 'shared-consumer', preparation=prepared.manifest,
            destination=0, policy=POLICY, workers=1, normal_exit=17,
            limits=Limits(end=4, collect=2, search=3, drain=.2, cleanup=.2, max_evaluations=8),
            case_timeout=.5, slice_seconds=.5,
            search={'mode': 'manual', 'statement': 'if (true) goto error_handling;'})
        with ThreadPoolExecutor(max_workers=1) as executor:
            running = executor.submit(owner.run)
            assert wait_for(lambda: state(owner.output, 'first_evaluation'))
            value = prepared._state()
            if failure == 'owner-loss':
                value['owner'] = {'pid': 99999999}
                key = 'concrete'
            else:
                value.update(status='partial', gaps={'owner': 'interrupted'},
                             cleanup_gaps={'concrete': 'cleanup incomplete'})
                key = 'preparation'
            from taosc_llm.incremental.producers import _publish
            _publish(prepared.manifest, value)
            assert wait_for(lambda: owner.gaps.get(key))
            result = running.result(timeout=6)
        assert producer.poll() is None
        assert result['coverage'] == 'partial'
        assert key in result['closure']['gaps']
        if failure == 'partial':
            assert result['closure']['gaps']['preparation-cleanup:concrete'] == 'cleanup incomplete'


def test_empty_deadline_is_no_candidate_not_empty_success(native_world, tmp_path):
    generation, run, _, _ = native_world
    result = Coordinator(tmp_path / 'subject', generation=generation, concrete_run=run,
        system_only=True, limits=Limits(end=1, collect=.1, search=.5, drain=.1, cleanup=.1),
        policy=POLICY, case_timeout=.1).run()
    assert result['status'] == 'no_candidate'
    assert result['reason'] == 'missing-usable-neutral-target'
    assert result['candidate'] is None and result['verified'] is False


def test_coordinate_cli_reports_infrastructure_error(native_world, tmp_path, capsys):
    from taosc_llm.incremental.__main__ import main
    generation, run, _, commit = native_world
    commit(0, b'!')
    (generation / 'generation.json').write_text('{}')
    with pytest.raises(SystemExit) as failed:
        main(['coordinate', '--generation', str(generation), '--concrete-run', str(run),
              '--system-only', '--output', str(tmp_path / 'broken-subject'),
              '--subject-timeout', '2', '--collect-until', '.5', '--search-until', '1',
              '--drain-timeout', '.2', '--cleanup-reserve', '.2'])
    assert failed.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'infrastructure_error' and result['verified'] is False
    assert result['candidate'] is None


def test_epoch_policy_no_idle_seals_and_priority_growth():
    base = dict(system=1, function=0, normals=0, targets=1, representative_target=1,
                obligations=1, completed=1)
    policy = EpochPolicy()
    assert not policy.first(base, elapsed=29, drained=True, closed=False)
    assert policy.first(base, elapsed=30, drained=True, closed=False)
    assert policy.first(dict(base, representative_target=0), elapsed=500, drained=True, closed=True)
    assert not policy.first(dict(base, targets=0), elapsed=500, drained=True, closed=True)
    assert not policy.due(base, base, elapsed=500, closed=False)
    assert policy.due(base, base, elapsed=0, closed=True)
    normal = dict(base, system=2, normals=1, obligations=2, completed=2)
    assert not policy.due(base, normal, elapsed=59)
    assert policy.due(base, normal, elapsed=60)
    function = dict(base, function=1, obligations=2, completed=2)
    assert policy.due(base, function, elapsed=60)
    assert policy.due(base, dict(base, system=65), elapsed=1)


def test_interrupted_host_admission_and_partial_cache_survive_resume(worlds):
    world = worlds()
    world.admit(1, target=True, representative=True)
    world.admit(2)
    epoch = world.pool.seal()
    output, cache = world.root / 'coordinated', world.root / 'coordinated-cache'
    request = {'id': 'test', 'kind': 'search', 'epoch_id': epoch.epoch_id,
               'deadline': time.monotonic() + 5, 'max_evaluations': 1, 'search': {'mode': 'no-llm'}}
    with CoordinatedSession(world.pool, epoch_id=epoch.epoch_id, output=output,
                            cache_dir=cache, workers=1) as session:
        session.configure(request, lambda *_: None, lambda: False)
        initial = session.evaluator._save_case
        def stop_after_first(*args):
            result = initial(*args)
            session.stopped = lambda: True
            return result
        session.evaluator._save_case = stop_after_first
        with pytest.raises(SearchLimit):
            session.evaluate('if (rax == 1) goto error_handling;')
        assert session.archive.state('coordinator_admissions') == 1
        assert session.archive.evaluations == 0
        assert [case_id for case_id, _ in world.executions] == ['system:1']
    with CoordinatedSession(world.pool, epoch_id=epoch.epoch_id, output=output,
                            cache_dir=cache, workers=1) as session:
        session.configure(request, lambda *_: None, lambda: False)
        assert session.archive.state('pending') is not None
        result = session.evaluate('if (rax == 1) goto error_handling;')
        assert session.archive.state('coordinator_admissions') == 1
        assert len(result.rows) == 2
        assert [case_id for case_id, _ in world.executions] == ['system:1']
        with pytest.raises(SearchLimit, match='cumulative'):
            session.evaluate('if (rax == 2) goto error_handling;')


def test_final_reconciliation_reuses_complete_scope_at_evaluation_cap(worlds):
    world = worlds()
    world.admit(1, target=True, representative=True)
    epoch = world.pool.seal()
    with CoordinatedSession(world.pool, epoch_id=epoch.epoch_id,
            output=world.root / 'coordinated', cache_dir=world.root / 'cache') as session:
        request = {'kind': 'search', 'epoch_id': epoch.epoch_id, 'deadline': time.monotonic() + 5,
                   'max_evaluations': 1, 'search': {'mode': 'manual',
                   'statement': 'if (true) goto error_handling;'}}
        first = operate(session, request, lambda *_: None, lambda: False)
        request['kind'] = 'reconcile'
        result = operate(session, request, lambda *_: None, lambda: False)
        assert result['status'] == 'evaluated' and result['reconciled']
        assert result['candidate']['evaluation_id'] == first['candidate']['evaluation_id']
        assert session.archive.state('coordinator_admissions') == 1
        assert result['candidate']['verified'] is False


def test_final_reconciliation_exhaustion_keeps_checkpoint_not_stale_winner(worlds):
    world = worlds()
    world.admit(1, target=True, representative=True)
    first = world.pool.seal()
    with CoordinatedSession(world.pool, epoch_id=first.epoch_id,
            output=world.root / 'coordinated', cache_dir=world.root / 'cache') as session:
        request = {'kind': 'search', 'epoch_id': first.epoch_id, 'deadline': time.monotonic() + 5,
                   'max_evaluations': 1, 'search': {'mode': 'manual',
                   'statement': 'if (true) goto error_handling;'}}
        before = operate(session, request, lambda *_: None, lambda: False)
        assert before['status'] == 'evaluated'
        world.admit(1)
        final = world.pool.seal()
        request.update(kind='reconcile', epoch_id=final.epoch_id)
        result = operate(session, request, lambda *_: None, lambda: False)
        assert result['status'] == 'partial' and not result['reconciled']
        assert result['candidate'] is None
        assert not (session.output / 'candidate.json').exists()


def test_subject_restart_preserves_admissions_and_subject_clock(native_world, tmp_path):
    generation, run, writer, commit = native_world
    commit(0, b'!')
    output = tmp_path / 'resume'
    class InterruptedCoordinator(Coordinator):
        def _search_progress(self):
            super()._search_progress()
            if self.journal.get('first_evaluation'):
                raise KeyboardInterrupt
    options = dict(generation=generation, concrete_run=run, system_only=True,
        limits=LIMITS, policy=POLICY, case_timeout=.5, slice_seconds=.5,
        search={'mode': 'manual', 'statement': 'if (true) goto error_handling;'})
    interrupted = InterruptedCoordinator(output, **options).run()
    assert interrupted['interrupted']
    before = state(output, 'archive_checkpoint')['evaluations']
    first = state(output, 'first_evaluation')['elapsed']
    commit(1, b'A')
    close_original(writer, run)
    resumed = Coordinator(output, **options).run()
    assert resumed['status'] == 'evaluated', resumed
    assert resumed['archive']['evaluations'] >= before
    assert resumed['budget']['evaluations'] >= before
    assert resumed['elapsed_seconds'] >= first
    with sqlite3.connect(output / 'coordinator.sqlite3') as db:
        assert db.execute('SELECT COUNT(*) FROM work WHERE finished IS NULL').fetchone()[0] == 0
    assert resumed['candidate']['report']['rows'][1]['scope'] == 'normal'
    assert resumed['verified'] is False


def test_subject_recovers_pool_seal_before_journal_handoff(native_world, tmp_path):
    generation, run, writer, commit = native_world
    commit(0, b'!')
    close_original(writer, run)
    output = tmp_path / 'seal-resume'
    class InterruptedSeal(Coordinator):
        def _seal(self, counts, *, final=False):
            self.pool.seal()
            raise KeyboardInterrupt
    options = dict(generation=generation, concrete_run=run, system_only=True,
        limits=LIMITS, policy=POLICY, workers=1, case_timeout=.5, slice_seconds=.5,
        search={'mode': 'manual', 'statement': 'if (true) goto error_handling;'})
    assert InterruptedSeal(output, **options).run()['interrupted']
    assert state(output, 'current_epoch') is None
    result = Coordinator(output, **options).run()
    assert result['status'] == 'evaluated' and result['reconciled'], result
    assert result['candidate']['epoch_id'] == result['final_epoch']
    assert result['verified'] is False


def _assert_live_native_coordinator(tmp_path, monkeypatch, generation, source, run, writer, entrypoint):
    import threading
    from binradar.binradar_replay import ReplayServer
    from binradar.gpe_replay import resident

    published, resume = threading.Event(), threading.Event()
    owner = {}
    generate = ReplayServer.run_generation_attempt

    def pause_at_committed_prefix(service, tracer):
        summary = generate(service, tracer)
        if service._mutation_ids and not published.is_set():
            owner['service'] = service
            published.set()
            assert resume.wait(8), 'native fixture generation was not released'
        return summary

    monkeypatch.setattr(ReplayServer, 'run_generation_attempt', pause_at_committed_prefix)
    resident_output = tmp_path / 'resident'

    def produce():
        with resident(generation, source, run, resident_output, timeout=10, child_timeout=1,
                      attempts=4, entrypoint=entrypoint) as active:
            active.serve()

    with ThreadPoolExecutor(max_workers=2) as workers:
        producing = workers.submit(produce)
        try:
            assert published.wait(5), 'native fixture did not publish a live prefix'
            assert not (resident_output / 'gpe-run.json').exists()
            output = tmp_path / 'subject'
            coordinator = Coordinator(output, generation=generation.artifact.parent, concrete_run=run,
                resident_run=resident_output, limits=Limits(end=10, collect=6, search=8, drain=1, cleanup=1),
                policy=POLICY, case_timeout=1, slice_seconds=.5,
                search={'mode': 'no-llm', 'weakness': 'CWE-617'})
            running = workers.submit(coordinator.run)
            prefix = wait_for(lambda: state(output, 'function_prefix_import'))
            assert prefix['imported'] and not state(output, 'function_import')
            first = wait_for(lambda: state(output, 'first_evaluation'))
            assert first['concrete_running'] and not first['resident_ready']
            close_original(writer, run)
            resume.set()
            result = running.result(timeout=10)
            assert result['status'] == 'evaluated' and result['reconciled'], result
            assert {row['domain'] for row in result['candidate']['report']['rows']} == {'system', 'function'}
            assert result['candidate']['epoch_id'] == result['final_epoch']
            assert result['verified'] is False
        finally:
            resume.set()
            if 'service' in owner:
                owner['service'].request_shutdown()
            producing.result(timeout=5)


@pytest.mark.parametrize('interleaved', [False, True])
def test_real_resident_ready_later_enters_successor_epoch(tmp_path, monkeypatch, interleaved):
    import hashlib
    import shutil
    from binradar import binradar_setup as setup, paths
    from binradar.gpe_generation import Inputs, build_generation
    from binradar.gpe_replay import resident
    from test_incremental_cli import row
    from test_incremental_native import _writer
    if not shutil.which('cc') or not shutil.which('nm') or not os.access(paths.TRACER_BIN, os.X_OK):
        pytest.skip('benign native coordinator integration needs cc/nm and matching tracer')
    try:
        tools = (paths.e9compile(), paths.e9tool(), paths.e9patch())
    except (OSError, subprocess.SubprocessError) as error:
        pytest.skip(f'E9 tools unavailable: {error}')
    if not all(os.access(path, os.X_OK) for path in tools):
        pytest.skip('executable E9 tools required')
    source, run = tmp_path / 'source', tmp_path / 'original'
    source.mkdir()
    run.mkdir()
    (run / 'minimized').mkdir()
    program = source / 'benign.c'
    program.write_text('''volatile unsigned long observed_value;
__attribute__((noinline)) void encounter(void) {
    unsigned long value = observed_value;
    __asm__ volatile(".globl patch_site\\npatch_site: add $0x1234, %%rax" : "+a"(value));
    __builtin_trap(); /* deliberate SIGILL, not a vulnerability */
}
int main(void) { encounter(); return 0; }
''')
    original = source / 'benign.orig'
    subprocess.run(['cc', '-O0', '-fno-builtin', '-no-pie', str(program), '-o', str(original)],
                   check=True, capture_output=True, timeout=20)
    symbols = subprocess.run(['nm', str(original)], check=True, capture_output=True,
                             text=True, timeout=5).stdout
    addresses = {parts[2]: int(parts[0], 16) for line in symbols.splitlines()
                 if len(parts := line.split()) == 3}
    payload = b'!'
    (source / 'poc').write_bytes(payload)
    (source / 'patch-location').write_text(hex(addresses['patch_site']))
    (source / 'destinations').write_text('0\n')
    setup.save_env({'BINARY': 'benign', 'PATCH_LOC': hex(addresses['patch_site']),
                    'TEST_CMD': '@@', 'POC_INPUT': 'poc'}, source / 'generate-concrete.env')
    identity = {'schema_version': 1, 'kind': 'original-only-minimizer', 'binary': 'benign',
        'original_sha256': hashlib.sha256(original.read_bytes()).hexdigest(), 'invocation': ['@@'],
        'patch_location': hex(addresses['patch_site']),
        'poc': {'path': 'poc', 'sha256': hashlib.sha256(payload).hexdigest()}}
    (run / 'original-identity.json').write_text(json.dumps(identity))
    (run / 'minimizer.sbsv').write_bytes(concrete.HEADER)
    with _writer(run, identity) as writer:
        (run / 'minimized' / '0_input').write_bytes(payload)
        data = row(0, payload).replace(b'[patch-loc 1000]',
            f"[patch-loc {addresses['patch_site']:x}]".encode()).replace(b'[func-entry 1000]',
            f"[func-entry {addresses['encounter']:x}]".encode())
        with (run / 'minimizer.sbsv').open('ab') as stream:
            stream.write(data)
        writer.append(data)
        writer.commit(hashlib.sha256(payload).hexdigest())
        writer.publish()
        generation = build_generation(source, run, tmp_path / 'generation', inputs=Inputs(registers_only=True))
        if interleaved:
            _assert_live_native_coordinator(tmp_path, monkeypatch, generation, source, run, writer,
                                            addresses['encounter'])
            return
        import threading
        from binradar.binradar_replay import ReplayServer

        resident_output = tmp_path / 'resident'
        baseline_committed, resume_generation = threading.Event(), threading.Event()
        owner = {}
        generate = ReplayServer.run_generation_attempt

        def pause_after_baseline(service, tracer):
            summary = generate(service, tracer)
            if summary.attempt == 1:
                assert not service._mutation_ids
                owner['service'] = service
                baseline_committed.set()
                assert resume_generation.wait(8), 'native baseline fixture was not released'
            return summary

        monkeypatch.setattr(ReplayServer, 'run_generation_attempt', pause_after_baseline)

        def produce():
            with resident(generation, source, run, resident_output, timeout=10, child_timeout=1,
                          attempts=4, entrypoint=addresses['encounter']) as active:
                assert active.inventory['mutation_ids']
                active.serve()

        with ThreadPoolExecutor(max_workers=2) as workers:
            producing = workers.submit(produce)
            try:
                assert baseline_committed.wait(5), 'native baseline was not committed'
                assert not (resident_output / 'gpe-run.json').exists()
                output = tmp_path / 'subject'
                coordinator = Coordinator(output, generation=generation.artifact.parent, concrete_run=run,
                    resident_run=resident_output, limits=Limits(end=10, collect=6, search=8, drain=1, cleanup=1),
                    policy=POLICY, case_timeout=1, slice_seconds=.5,
                    search={'mode': 'no-llm', 'weakness': 'CWE-617'})
                future = workers.submit(coordinator.run)
                first = wait_for(lambda: state(output, 'first_evaluation'))
                assert not first['resident_ready'] and first['concrete_running']
                assert not state(output, 'function_import')
                resume_generation.set()
                wait_for(lambda: state(output, 'function_import'))
                close_original(writer, run)
                result = future.result(timeout=10)
                assert result['status'] == 'evaluated', result
                assert result['candidate']['epoch_id'] == result['final_epoch']
                domains = {row['domain'] for row in result['candidate']['report']['rows']}
                assert domains == {'system', 'function'}
                with sqlite3.connect(output / 'coordinator.sqlite3') as db:
                    assert db.execute('SELECT COUNT(*) FROM epochs').fetchone()[0] >= 2
                assert result['verified'] is False
            finally:
                resume_generation.set()
                if 'service' in owner:
                    owner['service'].request_shutdown()
                producing.result(timeout=5)
