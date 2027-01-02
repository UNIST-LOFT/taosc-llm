"""Benign local ownership, preparation and producer-closure boundaries."""
from __future__ import annotations

import json
import os
from pathlib import Path
import select
import sys
import time

import pytest

from taosc_llm.incremental.producers import (
    OwnedProcess, Preparation, ProcessOwnershipError, stop_generation,
)


def _wait_file(path, timeout=3):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            pytest.fail(f'benign process did not publish {path.name}')
        time.sleep(.01)


@pytest.fixture
def source(tmp_path):
    source = tmp_path / 'init'
    (source / 'input' / 'poc').mkdir(parents=True)
    (source / 'input' / 'poc' / 'seed').write_bytes(b'benign input')
    (source / 'trace').mkdir()
    (source / 'trace' / 'crash.address').write_text('0x1000\n')
    (source / 'generate-concrete.env').write_text(
        'BINARY=example\nPOC_DIR=input/poc\nPOC_INPUT=input/poc/seed\nTEST_CMD=@@\nPATCH_LOC=0x1000\n')
    for name, value in [('example.orig', 'not an executable'), ('patch-location', '0x1000'),
                        ('destinations', '0\n0x2000'), ('weakness', 'CWE-369'), ('stack-size', '0\n')]:
        (source / name).write_text(value)
    (source / 'out').mkdir()
    (source / 'out' / 'old-evidence').write_text('not a preparation input')
    return source


def test_staging_is_private_atomic_and_does_not_mutate_init(source, tmp_path, monkeypatch):
    import binradar.patch_selection as selection
    before = {str(p.relative_to(source)): p.read_bytes() for p in source.rglob('*') if p.is_file()}
    preparation = Preparation(source, tmp_path / 'subject')
    copy = selection._copy_tree
    def interrupted(*args):
        raise OSError('partial preparation')
    monkeypatch.setattr(selection, '_copy_tree', interrupted)
    with pytest.raises(OSError, match='partial preparation'):
        preparation.stage_source()
    assert not preparation.workdir.exists()
    monkeypatch.setattr(selection, '_copy_tree', copy)
    preparation.stage_source()
    assert not (preparation.workdir / 'out').exists()
    (preparation.workdir / 'example.orig').write_text('private changes')
    (preparation.workdir / 'input/poc/seed').write_text('private input')
    assert preparation.stage_source() == preparation.workdir
    assert before == {str(p.relative_to(source)): p.read_bytes() for p in source.rglob('*') if p.is_file()}


def test_preparation_preserves_effective_subject_controls_but_not_original_guest_capture(source, tmp_path):
    from binradar.binradar_setup import _generate_concrete, load_env
    from binradar.gpe_policy import resolve_execution_policy
    (source / 'work').mkdir()
    (source / 'config.env').write_text('BINRADAR_REPLAY_CHILD_TIMEOUT=9\n')
    (source / 'work' / 'config.env').write_text(
        'BINRADAR_FORKSERVER_CHILD_TIMEOUT=190\nBINRADAR_REPLAY_CHILD_TIMEOUT=210\n'
        'BINRADAR_REPLAY_NO_OBSERVATION_LIMIT=256\nQEMU_RAND_SEED=17\n'
        'BINRADAR_OBS_MAX_OBJECTS=123456\nBRCACHE_MAX_CAPTURE_BYTES=67108864\n')
    policy = resolve_execution_policy(source, environ={})
    preparation = Preparation(source, tmp_path / 'subject', execution_policy=policy)
    preparation.stage_source()
    config = load_env(preparation.workdir / 'config.env')
    assert config['BINRADAR_FORKSERVER_CHILD_TIMEOUT'] == '190'
    assert config['BINRADAR_REPLAY_CHILD_TIMEOUT'] == '210'
    assert config['BINRADAR_REPLAY_NO_OBSERVATION_LIMIT'] == '256'
    assert config['QEMU_RAND_SEED'] == '17'
    assert config['BINRADAR_OBS_MAX_OBJECTS'] == '123456'
    _generate_concrete(preparation.workdir, preparation.workdir)
    original = load_env(preparation.workdir / 'generate-concrete.env')
    assert 'BINRADAR_OBS_MAX_OBJECTS' not in original
    assert 'BRCACHE_MAX_CAPTURE_BYTES' not in original
    assert load_env(preparation.workdir / 'config.env') == config
    command = preparation.resident_argv(2)
    assert command[command.index('--child-timeout') + 1] == '190'
    assert command[command.index('--execution-policy') + 1] == str(preparation.output / 'execution-policy.json')


def test_setup_uses_frozen_concrete_configuration_not_stale_subject_paths(source, tmp_path):
    from binradar.binradar_setup import _generate_concrete, load_env
    foreign = tmp_path / 'foreign-inputs'
    foreign.mkdir()
    (foreign / 'seed').write_bytes(b'not the frozen input')
    (source / 'config.env').write_text(
        f'BINARY=example\nPOC_DIR={foreign}\nPOC_INPUT={foreign}/seed\nTEST_CMD=@@\n')
    preparation = Preparation(source, tmp_path / 'subject')
    preparation.stage_source()
    _generate_concrete(preparation.workdir, preparation.workdir)
    environment = load_env(preparation.workdir / 'generate-concrete.env')
    admitted = preparation.workdir / environment['POC_INPUT']
    assert admitted.is_relative_to(preparation.workdir)
    assert admitted.read_bytes() == b'benign input'
    admitted.write_bytes(b'private execution changes')
    assert (foreign / 'seed').read_bytes() == b'not the frozen input'
    assert (source / 'input/poc/seed').read_bytes() == b'benign input'


@pytest.mark.parametrize('relative', ['init', 'init/output', '.'])
def test_overlapping_outputs_are_rejected_before_mutation(source, tmp_path, relative):
    with pytest.raises(ValueError, match='overlaps'):
        Preparation(source, tmp_path / relative)
    assert not (source / 'output').exists()


def test_partial_published_preparation_is_not_silently_replaced(source, tmp_path):
    preparation = Preparation(source, tmp_path / 'subject')
    preparation.workdir.mkdir(parents=True)
    (preparation.workdir / 'retained').write_text('incomplete evidence')
    with pytest.raises(ProcessOwnershipError, match='incomplete'):
        preparation.stage_source()
    assert (preparation.workdir / 'retained').read_text() == 'incomplete evidence'


def test_commands_bind_private_outputs_and_frozen_plan(source, tmp_path):
    preparation = Preparation(source, tmp_path / 'subject')
    preparation.stage_source()
    assert preparation.setup_argv()[:3] == [sys.executable, '-m', 'binradar.binradar_setup']
    concrete = preparation.concrete_argv(5, child_timeout=1)
    assert concrete[concrete.index('-w') + 1] == str(preparation.workdir)
    assert concrete[concrete.index('--output') + 1] == str(preparation.concrete)
    plan = preparation.plan_argv(2, subject_timeout=10, max_wait=1)
    assert '--stream' in plan and '--subject-timeout' in plan
    assert plan[plan.index('--wait-timeout') + 1] == '1'
    with pytest.raises(ValueError, match='completed frozen'):
        preparation.generation_argv(0)
    preparation.plan.parent.mkdir()
    preparation.plan.write_text('{}')
    build = preparation.generation_argv(0)
    assert build[build.index('--destination') + 1] == '0x0'
    assert build[build.index('--observation-plan') + 1] == str(preparation.plan)
    resident = preparation.resident_argv(5, 1, entrypoint=0x1000)
    assert resident[:3] == [sys.executable, '-m', 'binradar.gpe_replay']
    assert resident[resident.index('--source') + 1] == str(preparation.workdir)
    assert resident[resident.index('--entrypoint') + 1] == '0x1000'


@pytest.mark.parametrize('observation_timeout', [None, '240'])
@pytest.mark.parametrize('policy_timeout', [None, 210])
def test_planner_uses_effective_case_timeout_and_resumes_saved_controls(
        source, tmp_path, monkeypatch, observation_timeout, policy_timeout):
    from binradar.binradar_setup import load_env
    from binradar.gpe_policy import resolve_execution_policy

    (source / 'config.env').write_text('BINRADAR_QEMU_EXEC_TIMEOUT=180\n')
    monkeypatch.setenv('BINRADAR_OBS_MAX_OBJECTS', '321')
    if observation_timeout is None:
        monkeypatch.delenv('BINRADAR_OBS_CASE_TIMEOUT', raising=False)
    else:
        monkeypatch.setenv('BINRADAR_OBS_CASE_TIMEOUT', observation_timeout)
    policy = (None if policy_timeout is None else resolve_execution_policy(
        source, environ={}, options={'case_timeout': policy_timeout}))
    output = tmp_path / 'planner-controls'
    preparation = Preparation(source, output, execution_policy=policy)
    preparation.stage_source()
    command = preparation.plan_argv(1800)
    expected = float(observation_timeout or policy_timeout or 180)
    assert float(command[command.index('--case-timeout') + 1]) == expected
    config = load_env(preparation.workdir / 'config.env')
    assert config['BINRADAR_OBS_MAX_OBJECTS'] == '321'
    monkeypatch.setenv('BINRADAR_OBS_CASE_TIMEOUT', '7')
    monkeypatch.setenv('BINRADAR_OBS_MAX_OBJECTS', '999')
    resumed = Preparation(source, output, execution_policy=policy)
    resumed.stage_source()
    assert resumed.plan_argv(1800) == command
    assert load_env(resumed.workdir / 'config.env') == config


@pytest.mark.parametrize('value', ['', '0', '-1', 'nan', 'inf', 'invalid'])
def test_invalid_planner_case_timeout_does_not_launch(source, tmp_path, monkeypatch, value):
    monkeypatch.setenv('BINRADAR_OBS_CASE_TIMEOUT', value)
    preparation = Preparation(source, tmp_path / 'invalid-planning')
    preparation.stage_source()
    with pytest.raises(ValueError, match='BINRADAR_OBS_CASE_TIMEOUT'):
        preparation.plan_argv(1800)


def _resolved_generation_plan(preparation, weakness=None):
    import argparse
    from dataclasses import fields
    from binradar import gpe_generation as gpe
    from binradar.general_patch import Operand
    from binradar.gpe_site import Site

    preparation.plan.parent.mkdir(exist_ok=True)
    preparation.plan.write_text('{}')
    command = preparation.generation_argv(**preparation.generation_inputs(weakness))
    parser = argparse.ArgumentParser()
    gpe.add_arguments(parser)
    arguments, _ = parser.parse_known_args(command[3:])
    names = {field.name for field in fields(gpe.Inputs)}
    inputs = gpe.Inputs(**{name: value for name, value in vars(arguments).items()
                          if name in names and value is not None})
    if inputs.lifetime:
        assert inputs.lifetime_source == 'plt'
    # A declared, ordinary memory divisor supplies both scalar and memory
    # capabilities without decoding or executing any subject binary.
    site = Site(b'\x48\xf7\x39', (Operand('mem', 8),), 1, None, (), 'idiv', (8,), (1,))
    return inputs.resolve(site, [])


@pytest.mark.parametrize(('weakness', 'providers', 'statement'), [
    ('CWE-805', {'heap': 'plt', 'projection': True}, 'if (heap_oob(mem[0])) goto error_handling;'),
    ('CWE-416', {'lifetime': True}, 'if (freed(mem[0])) goto error_handling;'),
    ('CWE-823', {'permissions': True}, 'if (access_denied(mem[0])) goto error_handling;'),
    ('CWE-369', {}, 'if (op[0] == 0) goto error_handling;'),
    ('CWE-617', {}, 'if (true) goto error_handling;'),
    ('CWE-999', {}, 'if (op[0] == 0) goto error_handling;'),
    ('', {}, 'if (op[0] == 0) goto error_handling;'),
    (None, {}, 'if (op[0] == 0) goto error_handling;'),
])
def test_generation_inputs_enable_only_weakness_capabilities(source, tmp_path, weakness,
                                                             providers, statement):
    from binradar.general_patch import compile_patch
    weakness_path = source / 'weakness'
    if weakness is None:
        weakness_path.unlink()
    else:
        weakness_path.write_text(weakness + '\n')
    preparation = Preparation(source, tmp_path / 'subject')
    preparation.stage_source()
    assert preparation.generation_inputs() == providers
    plan = _resolved_generation_plan(preparation)
    compile_patch(statement, plan)
    for predicate, enabled, mask in (
            ('heap_oob', 'heap' in providers, plan.heap_mask),
            ('freed', 'lifetime' in providers, plan.freed_mask),
            ('access_denied', 'permissions' in providers, plan.denied_mask)):
        assert mask == int(enabled)
        if not enabled:
            with pytest.raises(ValueError):
                compile_patch(f'if ({predicate}(mem[0])) goto error_handling;', plan)
    assert plan.projection == providers.get('projection', False)
    assert not plan.ranges
    projected = 'if (none(c, fits(c, rdi, 1))) goto error_handling;'
    if plan.projection:
        compile_patch(projected, plan)
    else:
        with pytest.raises(ValueError):
            compile_patch(projected, plan)


@pytest.mark.parametrize(('override', 'providers'), [
    ('CWE-805', {'heap': 'plt', 'projection': True}),
    ('CWE-416', {'lifetime': True}),
    ('CWE-823', {'permissions': True}),
    ('CWE-369', {}),
    ('CWE-617', {}),
    ('CWE-999', {}),
    ('', {}),
])
def test_generation_inputs_weakness_override_replaces_staged_providers(source, tmp_path,
                                                                      override, providers):
    (source / 'weakness').write_text('CWE-805\n')
    preparation = Preparation(source, tmp_path / 'subject')
    preparation.stage_source()
    assert preparation.generation_inputs(override) == providers
    assert preparation.generation_inputs() == {'heap': 'plt', 'projection': True}
    assert (preparation.workdir / 'weakness').read_text() == 'CWE-805\n'
    assert (source / 'weakness').read_text() == 'CWE-805\n'


@pytest.mark.parametrize('contents', [None, '0\n', '8192\n', '1048576\n', 'invalid\n', ''])
def test_automatic_generation_ignores_init_stack_extent(source, tmp_path, monkeypatch, contents):
    from binradar.general_patch import compile_patch
    path = source / 'stack-size'
    if contents is None:
        path.unlink()
    else:
        path.write_text(contents)
    monkeypatch.setenv('TAOSC_GUARD', str(tmp_path / 'absent-helper'))
    preparation = Preparation(source, tmp_path / 'subject')
    preparation.stage_source()
    plan = _resolved_generation_plan(preparation)
    assert plan.stack_size == 0
    assert not (preparation.workdir / 'stack-size').exists()
    with pytest.raises(ValueError):
        compile_patch('if (stack(0, 1) == 0) goto error_handling;', plan)
    with pytest.raises(ValueError):
        compile_patch('if (false && stack(0, 1) == 0) goto error_handling;', plan)
    if contents is None:
        assert not path.exists()
    else:
        assert path.read_text() == contents


def test_generation_inputs_resume_uses_frozen_metadata_not_live_init(source, tmp_path):
    (source / 'weakness').write_text('CWE-805\n')
    (source / 'stack-size').write_text('8192\n')
    preparation = Preparation(source, tmp_path / 'subject')
    preparation.stage_source()
    (source / 'weakness').write_text('CWE-416\n')
    (source / 'stack-size').write_text('16\n')
    resumed = Preparation(source, tmp_path / 'subject')
    resumed.stage_source()
    assert resumed.generation_inputs() == {'heap': 'plt', 'projection': True}
    assert resumed.generation_inputs('CWE-823') == {'permissions': True}
    assert (source / 'weakness').read_text() == 'CWE-416\n'
    assert (source / 'stack-size').read_text() == '16\n'


@pytest.mark.parametrize('options', [
    {'heap': 'ring', 'projection': True, 'permissions': True},
    {'heap': 'plt', 'lifetime': True, 'quarantine_bytes': 64},
    {'lifetime': True, 'lifetime_source': 'qasan'},
    {'registers_only': True},
])
def test_generation_argv_keeps_explicit_providers(source, tmp_path, options):
    preparation = Preparation(source, tmp_path / 'subject')
    preparation.stage_source()
    preparation.plan.parent.mkdir()
    preparation.plan.write_text('{}')
    command = preparation.generation_argv(**options)
    for name, value in options.items():
        flag = '--' + name.replace('_', '-')
        assert flag in command
        if value is not True:
            assert command[command.index(flag) + 1] == str(value)
    assert '--stack-size' not in command


@pytest.mark.parametrize('contents', [None, '', ' \n', '0xdeadbeef\n'])
def test_plan_defers_missing_fault_file_to_committed_representative(source, tmp_path, contents):
    path = source / 'trace/crash.address'
    if contents is None:
        path.unlink()
    else:
        path.write_text(contents)
    preparation = Preparation(source, tmp_path / 'subject')
    preparation.stage_source()
    command = preparation.plan_argv(2)
    assert '--stream' in command and '--fault-reference' not in command


def test_completed_allocator_refusal_selects_fresh_scalar_fallback(source, tmp_path):
    from dataclasses import asdict
    from types import SimpleNamespace
    from binradar.gpe_generation import Inputs
    preparation = Preparation(source, tmp_path / 'subject')
    preparation.stage_source()
    preparation.plan.parent.mkdir()
    preparation.plan.write_text('{}')
    original = preparation.generation
    original.mkdir()
    (original / 'retained').write_text('original provider gap')
    generation = SimpleNamespace(generation_id='a' * 64, destination=0, manifest={
        'requested_inputs': asdict(Inputs(heap='plt', projection=True)),
        'providers': {'allocator_availability': {'requested': 'plt',
            'status': 'unavailable', 'reason': 'unsupported-model', 'fallback': ['none']}}})
    command = preparation.generation_fallback_argv(generation)
    assert '--heap' not in command and '--projection' not in command
    assert preparation.generation != original
    assert command[command.index('--output') + 1] == str(preparation.generation)
    assert (original / 'retained').read_text() == 'original provider gap'
    receipt = json.loads((preparation.output / 'generation-fallback.json').read_text())
    assert receipt['allocator_availability']['reason'] == 'unsupported-model'
    assert receipt['source_generation_id'] == generation.generation_id


def test_explicit_plan_and_prebuilt_resident_do_not_require_owned_concrete(source, tmp_path):
    preparation = Preparation(source, tmp_path / 'subject')
    external_plan = tmp_path / 'supplied-plan.json'
    external_plan.write_text('{}')
    preparation.stage_source()
    build = preparation.generation_argv(0, observation_plan=external_plan)
    assert build[build.index('--observation-plan') + 1] == str(external_plan)
    assert not preparation.plan.exists() and not preparation.concrete.exists()
    prebuilt = Preparation(source, tmp_path / 'reused-subject')
    generation, concrete = tmp_path / 'prebuilt', tmp_path / 'live-concrete'
    resident = prebuilt.resident_argv(5, 1, generation=generation, concrete_run=concrete)
    assert resident[resident.index('--generation') + 1] == str(generation)
    assert resident[resident.index('--concrete-run') + 1] == str(concrete)
    assert resident[resident.index('--source') + 1] == str(source)
    assert resident[resident.index('--output') + 1] == str(prebuilt.resident)
    assert not prebuilt.workdir.exists() and not prebuilt.concrete.exists()


@pytest.mark.parametrize('stage', ['concrete', 'planner', 'generation', 'resident', 'search'])
def test_scratch_workers_keep_selected_qasan_peer(source, tmp_path, monkeypatch, stage):
    from binradar import paths

    selected = tmp_path / 'selected/afl-qemu-trace'
    selected.parent.mkdir()
    selected.write_bytes(b'engine identity only')
    library = selected.with_name('libqasan.so')
    library.write_bytes(b'runtime identity only')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('BINRADAR_QASAN_QEMU', 'selected/afl-qemu-trace')
    # Model paths imported at host startup; the raw inherited override stays
    # relative so every fresh Python worker must receive the frozen selection.
    monkeypatch.setattr(paths, 'QASAN_QEMU_BIN', str(selected))
    preparation = Preparation(source, tmp_path / 'subject')
    command = [sys.executable, '-c',
               'import json,os;from binradar import paths;'
               'print(json.dumps([paths.QASAN_QEMU_BIN,str(paths.qasan_library()),'
               'str(paths.qasan_library_dir()),os.environ["BINRADAR_QASAN_QEMU"]]))']
    process = preparation.start(stage, command)
    try:
        assert process._supervisor.wait(process._job, timeout=3) == 0
    finally:
        if process.poll() is None:
            process.stop(time.monotonic() + 3, cooperative=False)
    assert json.loads(process.log.read_text()) == [str(selected), str(library),
                                                  str(library.parent), str(selected)]


def test_real_processes_have_separate_cwd_logs_and_process_groups(source, tmp_path, monkeypatch):
    preparation = Preparation(source, tmp_path / 'subject')
    preparation.stage_source()
    monkeypatch.delenv('PYTHONPATH', raising=False)
    command = [sys.executable, '-c',
               "import binradar,taosc_llm,os,time;from pathlib import Path;"
               "Path('started').write_text(str(os.getpgrp()));"
               "print(os.getcwd(),flush=True);time.sleep(30)"]
    first = preparation.start('concrete', command)
    second = preparation.start('planner', command)
    try:
        _wait_file(first.cwd / 'started')
        _wait_file(second.cwd / 'started')
        assert first.cwd != second.cwd
        assert first.cwd.is_relative_to(preparation.scratch)
        assert first.pgid != second.pgid != os.getpgrp()
        assert int((first.cwd / 'started').read_text()) == first.pgid
        assert first.log != second.log
        assert str(first.cwd) in first.log.read_text()
        assert not (source / 'started').exists()
        with pytest.raises(ProcessOwnershipError, match='active producer'):
            preparation.start('concrete', command)
    finally:
        first.stop(time.monotonic() + 3)
        second.stop(time.monotonic() + 3)
    assert first._job.process.returncode is not None
    with pytest.raises(ProcessOwnershipError, match='recorded producer'):
        preparation.start('concrete', command)


def test_cooperative_stop_signals_producer_before_waiting(tmp_path):
    command = '''
import signal,sys,time
from pathlib import Path
def stop(signum, frame):
    time.sleep(.65)
    Path('cancelled-watermark').write_text('{"terminal_reason":"cancelled"}')
    Path('stopped').write_text('cooperative')
    sys.exit(0)
signal.signal(signal.SIGINT, stop)
Path('started').write_text('ready')
time.sleep(30)
'''
    process = OwnedProcess.start('cooperative', [sys.executable, '-c', command],
                                 cwd=tmp_path, log=tmp_path / 'cooperative.log')
    try:
        _wait_file(tmp_path / 'started')
        deadline = time.monotonic() + 3
        assert process.stop(deadline) == 0
        assert (tmp_path / 'stopped').read_text() == 'cooperative'
        assert json.loads((tmp_path / 'cancelled-watermark').read_text())['terminal_reason'] == 'cancelled'
        receipt = Path(process.record()['terminal']['path'])
        terminal = receipt.read_bytes()
        assert process.stop(deadline, cooperative=False) == process.poll() == 0
        assert receipt.read_bytes() == terminal
        assert not OwnedProcess.writer_active(process.record())
        assert OwnedProcess.completed_status(process.record()) == 0
    finally:
        if process.poll() is None:
            process.stop(time.monotonic() + 3, cooperative=False)


def test_real_poll_transport_failure_still_forces_reaps_and_releases(tmp_path, monkeypatch):
    process = OwnedProcess.start('broken-status', [sys.executable, '-c',
        "from pathlib import Path;import signal,time;"
        "signal.signal(signal.SIGINT,signal.SIG_IGN);"
        "Path('ready').touch();time.sleep(30)"], cwd=tmp_path, log=tmp_path / 'broken.log')
    _wait_file(tmp_path / 'ready')
    failure = OSError('controlled status transport failure')
    def broken_poll():
        raise failure
    monkeypatch.setattr(process, 'poll', broken_poll)
    try:
        with pytest.raises(OSError) as caught:
            process.stop(time.monotonic() + 2)
        assert caught.value is failure
        assert process._job.process.returncode is not None
        assert not OwnedProcess.writer_active(process.record())
        assert OwnedProcess.completed_status(process.record()) != 0
    finally:
        monkeypatch.undo()
        if process._job.process.poll() is None:
            process.stop(time.monotonic() + 2, cooperative=False)


def test_reattached_cooperative_stop_preserves_delayed_terminal_write(tmp_path):
    script = '''
import signal,sys,time
from pathlib import Path
def stop(signum, frame):
    time.sleep(.65)
    Path('terminal').write_text('cancelled')
    sys.exit(0)
signal.signal(signal.SIGINT, stop)
Path('ready').touch()
time.sleep(30)
'''
    original = OwnedProcess.start('reattached', [sys.executable, '-c', script],
                                 cwd=tmp_path, log=tmp_path / 'reattached.log')
    attached = OwnedProcess.attach(original.record())
    try:
        _wait_file(tmp_path / 'ready')
        deadline = time.monotonic() + 3
        attached.request_stop(deadline)
        # Emulate the old owner releasing its caller-side resources, without
        # replacing the live guardian or its inherited writer lock.
        original._release()
        assert attached.stop(deadline) == 0
        original._job.process.wait(timeout=1)
        assert (tmp_path / 'terminal').read_text() == 'cancelled'
        assert not OwnedProcess.writer_active(attached.record())
    finally:
        if not attached._closed:
            attached.stop(time.monotonic() + 2, cooperative=False)
        original._job.process.wait(timeout=2)
        original._release()


def test_expired_stop_forces_cleanup_without_inventing_success(tmp_path):
    process = OwnedProcess.start('expired', [sys.executable, '-c',
        "from pathlib import Path;import signal,time;"
        "signal.signal(signal.SIGINT,signal.SIG_IGN);"
        "Path('ready').touch();time.sleep(30)"], cwd=tmp_path, log=tmp_path / 'expired.log')
    try:
        _wait_file(tmp_path / 'ready')
        with pytest.raises(TimeoutError, match='bounded cleanup'):
            process.stop(time.monotonic() - 1)
        # Expiry did not abandon the guardian. A later bounded owner join can
        # retrieve its actual killed status, never a fabricated zero receipt.
        assert process.stop(time.monotonic() + 2, cooperative=False) != 0
        assert OwnedProcess.completed_status(process.record()) != 0
        assert not OwnedProcess.writer_active(process.record())
    finally:
        if process._job.process.poll() is None:
            process.stop(time.monotonic() + 2, cooperative=False)


def test_stop_requests_before_wait_and_bounds_ignored_signals_with_detached_child(tmp_path):
    script = '''
import os,signal,subprocess,sys,time
from pathlib import Path
signal.signal(signal.SIGINT,signal.SIG_IGN)
signal.signal(signal.SIGTERM,signal.SIG_IGN)
child = subprocess.Popen([sys.executable,'-c',
    'import signal,time;signal.signal(signal.SIGINT,signal.SIG_IGN);'
    'signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(30)'],start_new_session=True)
Path('started').write_text(str(child.pid))
time.sleep(30)
'''
    process = OwnedProcess.start('ignored', [sys.executable, '-c', script],
                                 cwd=tmp_path, log=tmp_path / 'ignored.log')
    descriptor = None
    try:
        _wait_file(tmp_path / 'started')
        child = int((tmp_path / 'started').read_text())
        descriptor = os.pidfd_open(child)
        started = time.monotonic()
        process.stop(started + 3)
        assert time.monotonic() - started < 3
        assert process._job.process.returncode is not None
        assert select.select([descriptor], [], [], 0)[0] == [descriptor]
    finally:
        if process.poll() is None:
            process.stop(time.monotonic() + 3, cooperative=False)
        if descriptor is not None:
            os.close(descriptor)


def test_real_short_stage_is_completed_not_a_startup_failure(tmp_path):
    process = OwnedProcess.start('short', [sys.executable, '-c', 'print("complete")'],
                                 cwd=tmp_path, log=tmp_path / 'short.log')
    deadline = time.monotonic() + 3
    try:
        while process.poll() is None:
            if time.monotonic() >= deadline:
                pytest.fail('short stage did not finish')
            time.sleep(.01)
        assert process.poll() == 0
        assert process.log.read_text().strip() == 'complete'
    finally:
        if process.poll() is None:
            process.stop(time.monotonic() + 3, cooperative=False)


@pytest.mark.parametrize('status', [0, 7])
def test_completed_status_requires_drained_writer_and_matching_receipt(tmp_path, status):
    process = OwnedProcess.start('receipt', [sys.executable, '-c', f'raise SystemExit({status})'],
                                 cwd=tmp_path, log=tmp_path / 'receipt.log')
    record = process.record()
    try:
        receipt = Path(record['terminal']['path'])
        _wait_file(receipt)
        process._job.process.wait(timeout=2)
        assert OwnedProcess.writer_active(record)
        assert OwnedProcess.completed_status(record) is None
        assert process.stop(time.monotonic() + 3) == status
        assert not OwnedProcess.writer_active(record)
        assert OwnedProcess.completed_status(record) == status
        historical = {key: value for key, value in record.items() if key != 'terminal'}
        Path(record['owner']).write_text(json.dumps(historical))
        assert OwnedProcess.completed_status(historical) is None
        assert not OwnedProcess.writer_active(historical)
        Path(record['owner']).write_text(json.dumps(record))
        terminal = json.loads(receipt.read_text())
        receipt.write_text(json.dumps({**terminal, 'token': 'other-command'}))
        with pytest.raises(ProcessOwnershipError, match='terminal receipt'):
            OwnedProcess.completed_status(record)
        receipt.write_text(json.dumps(terminal))
        assert json.loads(Path(record['owner']).read_text()) == record
    finally:
        if process.poll() is None:
            process.stop(time.monotonic() + 3, cooperative=False)


def test_stop_without_guardian_pidfd_still_drains_owned_process(tmp_path, monkeypatch):
    from taosc_llm.incremental import producers
    started_descriptor = producers._started_descriptor

    def missing_guardian(identity, *, parent=None):
        return None if parent == os.getpid() else started_descriptor(identity, parent=parent)

    monkeypatch.setattr(producers, '_started_descriptor', missing_guardian)
    process = OwnedProcess.start('missing-pidfd', [sys.executable, '-c', 'import time;time.sleep(30)'],
                                 cwd=tmp_path, log=tmp_path / 'missing-pidfd.log')
    try:
        assert process._guardian_fd is None
        process.stop(time.monotonic() + 3, cooperative=False)
        assert process._job.process.returncode is not None
        assert not OwnedProcess.writer_active(process.record())
        assert OwnedProcess.completed_status(process.record()) == process.poll()
    finally:
        if process.poll() is None:
            process.stop(time.monotonic() + 3, cooperative=False)


def test_guardian_only_attachment_keeps_descendants_owned(tmp_path):
    script = '''
import subprocess,sys,time
from pathlib import Path
subprocess.Popen([sys.executable, '-c',
    "from pathlib import Path;import time;Path('child-ready').write_text('ready');time.sleep(30)"],
    start_new_session=True)
while not Path('child-ready').exists():
    time.sleep(.01)
'''
    process = OwnedProcess.start('draining', [sys.executable, '-c', script],
                                 cwd=tmp_path, log=tmp_path / 'draining.log')
    attached = None
    try:
        _wait_file(tmp_path / 'child-ready')
        deadline = time.monotonic() + 3
        while process._job.poll() is None:
            if time.monotonic() >= deadline:
                pytest.fail('benign leader did not exit')
            time.sleep(.01)
        attached = OwnedProcess.attach(process.record())
        assert attached._command_fd is None and attached.poll() is None
        assert OwnedProcess.writer_active(process.record())
        process.stop(time.monotonic() + 3, cooperative=False)
        assert attached.poll() == 0
    finally:
        if process.poll() is None:
            process.stop(time.monotonic() + 3, cooperative=False)
        if attached is not None:
            attached._release()


@pytest.mark.parametrize('failure', ['handshake', 'publication'])
@pytest.mark.parametrize('cleanup_failure', [False, True])
def test_failed_start_reaps_guardian_and_releases_writer(tmp_path, monkeypatch, failure, cleanup_failure):
    import fcntl
    from taosc_llm.incremental import producers
    supervisors = []
    descriptors = []
    supervisor_type = producers.Supervisor
    class InterruptedSupervisor(supervisor_type):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            supervisors.append(self)
        def start(self, *args, **kwargs):
            job = super().start(*args, **kwargs)
            descriptors.append(os.pidfd_open(job.pid))
            if failure == 'handshake':
                raise OSError('interrupted producer handshake')
            return job
        def close(self):
            super().close()
            if cleanup_failure:
                raise RuntimeError('controlled producer cleanup failure')
    def interrupted_publication(*args):
        raise OSError('interrupted ownership publication')
    monkeypatch.setattr(producers, 'Supervisor', InterruptedSupervisor)
    if failure == 'publication':
        monkeypatch.setattr(producers, '_publish', interrupted_publication)
    log = tmp_path / 'failed.log'
    try:
        with pytest.raises(OSError, match='interrupted') as caught:
            OwnedProcess.start('failed', [sys.executable, '-c', 'import time;time.sleep(30)'],
                               cwd=tmp_path, log=log)
        if cleanup_failure:
            assert any('controlled producer cleanup failure' in note for note in caught.value.__notes__)
        assert supervisors[0].jobs[0].process.returncode is not None
        assert select.select(descriptors, [], [], 0)[0] == descriptors
        with (tmp_path / 'failed.log.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_real_live_attachment_and_lost_identity_never_restart(tmp_path):
    process = OwnedProcess.start('resident', [sys.executable, '-c', 'import time;time.sleep(30)'],
                                 cwd=tmp_path, log=tmp_path / 'resident.log')
    record = process.record()
    attached = OwnedProcess.attach(record)
    try:
        assert attached.pid == process.pid and attached.poll() is None
        stale = {**record, 'command': {**record['command'], 'started': -1}}
        Path(record['owner']).write_text(json.dumps(stale))
        with pytest.raises(ProcessOwnershipError, match='identity lost'):
            OwnedProcess.attach(stale)
        Path(record['owner']).write_text(json.dumps(record))
    finally:
        process.stop(time.monotonic() + 3)
        attached.poll()
    (tmp_path / 'committed').write_text('retained')
    with pytest.raises(ProcessOwnershipError, match='identity lost|exited'):
        OwnedProcess.attach(record)
    assert (tmp_path / 'committed').read_text() == 'retained'


def test_stop_generation_trickled_response_cannot_extend_control_deadline(tmp_path, monkeypatch):
    from taosc_llm.incremental import producers
    now = 0.
    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def settimeout(self, timeout):
            pass
        def connect(self, endpoint):
            pass
        def sendall(self, data):
            pass
        def recv(self, size):
            nonlocal now
            now += .6
            return b' ' if now < 1.5 else b'{"accepted":true}\n'
    endpoint = tmp_path / 'endpoint'
    endpoint.touch()
    monkeypatch.setattr(producers.time, 'monotonic', lambda: now)
    monkeypatch.setattr(producers.socket, 'socket', lambda *args: Connection())
    with pytest.raises(TimeoutError):
        stop_generation(endpoint, 1)


def test_stop_generation_keeps_gpe_resident_and_ready_gate(tmp_path):
    from binradar.binradar_replay import ReplayServer, parse_request, ReplayProtocolError
    from binradar.general_patch import Plan
    from binradar.gpe_capture import Binding, plan_digest
    from binradar.gpe_generation import Generation
    from binradar.gpe_replay import GPEReplayClient
    plan = Plan()
    binding = Binding(plan, 0x1000, 0, plan_digest(plan), '0' * 64, 'a' * 64)
    generation = Generation('b' * 64, tmp_path / 'unused', plan, 0, binding)
    server = ReplayServer(str(tmp_path / 'resident'), 'GPE/1', gpe_generation=generation)
    server.update_generation(state='generating')
    server.start()
    try:
        client = GPEReplayClient(Path(server.path), generation)
        assert stop_generation(Path(server.path), 1) == {'accepted': True}
        assert server.generation_stop_requested.is_set()
        assert not server.shutdown_requested.is_set()
        assert client.status()['state'] == 'generating'
        with pytest.raises(ValueError, match='cannot evaluate'):
            client.evaluate([{'id': 1, 'predicate': 'if (false) goto error_handling;'}])
        assert stop_generation(Path(server.path), 1) == {'accepted': True}
        with pytest.raises(ReplayProtocolError, match='unknown op'):
            parse_request(b'{"op":"stop-generation"}')
    finally:
        server.close()
