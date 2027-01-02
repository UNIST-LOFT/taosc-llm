"""Read-only frozen init handoffs; native generation is tested across processes upstream."""
import json
import sys
import time
from pathlib import Path

import pytest

from binradar.binradar_setup import load_env
from binradar.frozen_corpus import create_view
from taosc_llm.incremental.producers import Preparation

from test_incremental_frozen import frozen_source
from test_incremental_warm import world  # noqa: F401


@pytest.mark.parametrize('relative', ['fresh', 'subject/destinations/second/run'])
def test_frozen_private_staging_never_copies_payloads_and_all_commands_use_source(
        world, monkeypatch, relative):
    world.commit(0)
    view = frozen_source(world)
    before = {path: path.read_bytes() for path in view.source.rglob('*') if path.is_file()}
    for path in before:
        path.chmod(0o444)

    def copied(*args, **kwargs):
        pytest.fail('frozen preparation copied immutable source payloads')

    monkeypatch.setattr('shutil.copy2', copied)
    monkeypatch.setattr('binradar.patch_selection._copy_tree', copied)
    preparation = Preparation(view.source, world.root / relative, frozen_view=view)
    assert preparation.input_source == view.source
    preparation.stage_source()
    assert {path.name for path in preparation.workdir.iterdir()} == {
        'config.env', '.preparation.json'}
    config = load_env(preparation.workdir / 'config.env')
    assert Path(config['POC_INPUT']) == view.source / 'poc'
    assert Path(config['POC_INPUT']).read_bytes() == before[view.source / 'poc']
    assert Path(config['POC_DIR']) == view.source / 'input'
    # Stray mutable metadata cannot steer lazy action selection/providers.
    (preparation.workdir / 'weakness').write_text('CWE-805\n')
    assert preparation.generation_inputs() == {}
    planner = preparation.plan_argv(1)
    assert planner[planner.index('--binary') + 1] == str(view.source / 'fixture.orig')
    assert planner[planner.index('--config') + 1] == str(preparation.workdir / 'config.env')
    assert '--stream' not in planner and '--wait-timeout' not in planner
    preparation.plan.parent.mkdir()
    preparation.plan.write_text('{}')
    generation = preparation.generation_argv(0)
    resident = preparation.resident_argv(1)
    assert generation[generation.index('-w') + 1] == str(view.source)
    assert resident[resident.index('--source') + 1] == str(view.source)
    assert generation[generation.index('--frozen-view') + 1] == str(view.path)
    assert before == {path: path.read_bytes() for path in view.source.rglob('*') if path.is_file()}


@pytest.mark.parametrize('receipt_settings', [None, {
    'BINRADAR_OBS_MAX_OBJECTS': '321', 'BRCACHE_MAX_CAPTURE_BYTES': '8192',
    'TAOSC_LLM_MOUNT_NAMESPACE': '0'}])
def test_frozen_fresh_observation_overrides_are_saved_without_resumed_ambient_drift(
        world, monkeypatch, receipt_settings):
    world.commit(0)
    initial = frozen_source(world)
    (initial.source / 'config.env').write_text('BINRADAR_OBS_MAX_OBJECTS=123\n')
    # Keep the real source/receipt boundary: a settings-only receipt mock would
    # miss the producer identity checks performed by separate consumers.
    if receipt_settings is not None:
        record = {'format': 'gpe-frozen-corpus-v1', 'run_id': initial.run_binding['run_id'],
            'producer_identity': initial.identity, 'producer_execution': initial.run_binding['execution'],
            'boundary': initial.boundary, 'status': 'completed', 'process_status': 'completed',
            'corpus_status': 'complete', 'usable': True,
            'cleanup': {'status': 'complete', 'owned_processes_reaped': True},
            'consumer_settings': receipt_settings}
        (initial.source / 'frozen-corpus.json').write_text(json.dumps(record))
    view = create_view(initial.source, world.root / 'configured-view/frozen-view.json')
    monkeypatch.setenv('BINRADAR_OBS_MAX_OBJECTS', '999')
    monkeypatch.setenv('BINRADAR_OBS_MAX_EVENTS', '888')
    monkeypatch.setenv('BRCACHE_MAX_CAPTURE_BYTES', '777')
    monkeypatch.setenv('TAOSC_LLM_MOUNT_NAMESPACE', '1')
    preparation = Preparation(view.source, world.root / 'settings', frozen_view=view)
    preparation.stage_source()
    expected = {**(receipt_settings or {}), 'BINRADAR_OBS_MAX_OBJECTS': '999',
                'BINRADAR_OBS_MAX_EVENTS': '888'}
    config = load_env(preparation.workdir / 'config.env')
    assert {key: value for key, value in config.items() if key.startswith('BINRADAR_OBS_')} == {
        key: value for key, value in expected.items() if key.startswith('BINRADAR_OBS_')}
    # Resume/lazy starts keep the private captured settings after ambient changes.
    monkeypatch.setenv('BINRADAR_OBS_MAX_OBJECTS', '555')
    command = [sys.executable, '-c',
        "import json,os;print(json.dumps({k:v for k,v in os.environ.items() "
        "if k.startswith('BINRADAR_OBS_') or k in "
        "('BRCACHE_MAX_CAPTURE_BYTES','TAOSC_LLM_MOUNT_NAMESPACE')}),flush=True)"]
    process = preparation.start('settings', command)
    deadline = time.monotonic() + 3
    try:
        while process.poll() is None:
            if time.monotonic() >= deadline:
                pytest.fail('private settings child did not finish')
            time.sleep(.01)
        assert process.poll() == 0
        assert json.loads(process.log.read_text()) == expected
    finally:
        if process.poll() is None:
            process.stop(time.monotonic() + 3, cooperative=False)


@pytest.mark.parametrize('with_receipt', [False, True])
def test_direct_frozen_consumers_share_recorded_policy_and_only_explicit_overrides(world, monkeypatch, with_receipt):
    from binradar.gpe_policy import resolve_execution_policy, resolve_frozen_policy
    from taosc_llm.incremental.__main__ import _parser
    from taosc_llm.incremental.coordinator import Coordinator
    from taosc_llm.incremental.preparation import argument_policy

    world.commit(0)
    initial = frozen_source(world)
    (initial.source / 'config.env').write_text('BINRADAR_QEMU_EXEC_TIMEOUT=91\nQEMU_RAND_SEED=7\n')
    if with_receipt:
        policy = resolve_execution_policy(initial.source, environ={}, options={
            'case_timeout': 12, 'qemu_rand_seed': '13', 'mount_namespace': True, 'capture_max_bytes': 4096})
        (initial.source / 'frozen-corpus.json').write_text(json.dumps({
            'format': 'gpe-frozen-corpus-v1', 'run_id': initial.run_binding['run_id'],
            'producer_identity': initial.identity, 'boundary': initial.boundary, 'execution_policy': policy,
            'status': 'completed', 'cleanup': {'status': 'complete', 'owned_processes_reaped': True}}))
    view = create_view(initial.source, world.root / 'direct-view/frozen-view.json')
    monkeypatch.setenv('QEMU_RAND_SEED', '999')
    monkeypatch.setenv('BINRADAR_QEMU_EXEC_TIMEOUT', '300')
    monkeypatch.setenv('BRCACHE_MAX_CAPTURE_BYTES', '888')
    output = world.root / 'direct'
    args = _parser().parse_args(['coordinate', '--output', str(output), '--frozen-view', str(view.path),
                                '--memory-mb', '512'])
    policy = argument_policy(args)
    assert policy == resolve_frozen_policy(view.source, {'memory_mb': 512})
    assert Coordinator(output, frozen_view=view.path, memory_mb=512).execution_policy == policy
    assert policy['effective']['memory_mb'] == 512 and policy['origins']['memory_mb'] == 'option'
    assert policy['effective']['qemu_rand_seed'] == ('13' if with_receipt else '7')
    assert policy['effective']['case_timeout'] == (12 if with_receipt else 91)
    preparation = Preparation(view.source, world.root / 'planned-policy',
                              frozen_view=view, execution_policy=policy)
    preparation.stage_source()
    command = preparation.plan_argv(1800)
    assert float(command[command.index('--case-timeout') + 1]) == (12 if with_receipt else 91)
    assert policy['effective']['mount_namespace'] is with_receipt
    assert policy['effective']['capture_max_bytes'] == (4096 if with_receipt else 8 * 1024 * 1024)


def test_frozen_invalid_collection_receipt_is_not_replaced_by_ambient_settings(world, monkeypatch):
    world.commit(0)
    view = frozen_source(world)

    (view.source / 'frozen-corpus.json').write_text(json.dumps({
        'format': 'gpe-frozen-corpus-v1', 'run_id': 'different-producer'}))
    monkeypatch.setenv('BINRADAR_OBS_MAX_OBJECTS', '999')
    output = world.root / 'invalid-receipt'
    with pytest.raises(ValueError, match='collection receipt differs'):
        preparation = Preparation(view.source, output, frozen_view=view)
        preparation.stage_source()
    assert not (output / 'workdir').exists()
