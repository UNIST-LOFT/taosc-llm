"""Finite SYSTEM supply over inert artifacts and controlled BRGC observations only."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import re
import threading
from types import SimpleNamespace

import pytest

from binradar import concrete_stream as concrete
from binradar.frozen_corpus import create_view
from binradar.gpe_capture import encode_binding, encode_manifest
from binradar.gpe_generation import Generation, _capture_binding, _digest, _plan_fields, load_generation
from taosc_llm.incremental.coordinator import Coordinator, EpochPolicy
from taosc_llm.incremental.journal import Journal, Limits
from taosc_llm.incremental.preparation import admit_plan
from taosc_llm.incremental.producers import Preparation
from taosc_llm.incremental.publication import publish, validate_publication
from taosc_llm.incremental.session import Session
from taosc_llm.incremental.store import EvidencePool
from taosc_llm.incremental.warm import WarmRunner

from test_incremental_warm import POC, _settled, world  # noqa: F401


def frozen_source(world, *, cutoff=1, reason='done'):
    source = world.root / 'frozen-init'
    if not source.exists():
        (source / 'input').mkdir(parents=True)
        (source / 'input' / 'seed').write_bytes(POC)
        (source / 'poc').write_bytes(POC)
        (source / 'fixture.orig').write_bytes(b'original')
        (source / 'generate-concrete.env').write_text(
            'BINARY=fixture\nPOC_DIR=input\nPOC_INPUT=poc\nTEST_CMD=@@\nPATCH_LOC=0x401a82\n')
        (source / 'patch-location').write_text('0x401a82\n')
        (source / 'destinations').write_text('0\n1\n')
        (source / 'args').write_text('@@\n')
        (source / 'weakness').write_text('CWE-617\n')
        (source / 'out').mkdir()
        (source / 'out' / 'br-gen-con').symlink_to(
            os.path.relpath(world.run, source / 'out'), target_is_directory=True)
        if reason == 'done':
            terminal = b'[minimizer] [done]\n'
            with (world.run / 'minimizer.sbsv').open('ab') as stream:
                stream.write(terminal)
            world.writer.append(terminal)
        world.writer.close(reason)
    name = 'all' if cutoff is None else str(cutoff)
    return create_view(source, world.root / ('view-' + name) / 'frozen-view.json', cutoff_ms=cutoff)


def bound_generation(world, view, *, destination=0, diagnostic=False):
    directory = world.root / f'frozen-generation-{destination}'
    directory.mkdir()
    artifact = directory / 'fixture.brgpatched'
    artifact.write_bytes(b'inert selected-view artifact; never executed')
    observation = {'plan_sha256': '0' * 64}
    plan_files = []
    if diagnostic:
        from binradar.observation_plan import load_observation_plan
        preparation = Preparation(view.source, directory, frozen_view=view)
        preparation.plan = frozen_plan(directory / 'diagnostic.json', view, diagnostic=True)
        receipt = admit_plan(preparation, allow_k0=True)
        saved = directory / 'observation-plan.json'
        Path(receipt['path']).rename(saved)
        _, observation = load_observation_plan(saved,
            original_sha256=view.identity['original_sha256'], patch_location=0x401a82)
        plan_files.append(saved)
    providers = {'allocator': None, 'quarantine_bytes': 0}
    plan = world.generation.plan
    binding = _capture_binding(plan, 0x401a82, destination, observation, providers, '1' * 64)
    runtime = directory / 'gpe-runtime.brgm'
    runtime.write_bytes(encode_manifest(binding))
    manifest = {'schema_version': 1, 'gpe_version': 1, 'brgc_version': 1, 'selector_version': 1,
        'artifact': artifact.name, 'runtime_manifest': runtime.name,
        'files': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in (artifact, runtime, *plan_files)},
        'run': view.run_binding, 'site': {'address': 0x401a82}, 'destination': destination,
        'plan': json.loads(json.dumps(_plan_fields(plan))), 'observation': observation,
        'providers': providers, 'execution_sha256': '1' * 64, 'brgc_binding': encode_binding(binding).hex(),
        'policy': world.generation.manifest['policy'], 'verified': False,
        'input_mode': 'frozen', 'frozen_view': view.reference(directory), 'frozen_inputs': view.binding}
    manifest['generation_id'] = _digest(manifest)
    (directory / 'generation.json').write_text(json.dumps(manifest))
    return Generation(manifest['generation_id'], artifact, plan, destination, binding, manifest)


def frozen_plan(path, view, *, diagnostic=False):
    available = [f"corpus:{row['id']}" for row in view.rows]
    inventory = {'available_ids': available, 'sampled_ids': available, 'usable_ids': []}
    plan = {'schema_version': 1, 'artifact_orig_sha256': view.identity['original_sha256'],
        'patch_location': view.identity['patch_location'], 'slots': [],
        'analysis_status': 'missing_target_crash' if diagnostic else 'ok',
        'collection': {'status': 'complete', 'cases': [
            {'case_id': available[0], 'status': 'excluded', 'reason': 'missing_target_crash'}]},
        'concrete_snapshot': {**view.snapshot(), **inventory}, 'corpus_inventory': inventory,
        'concrete_source': {'kind': 'frozen-view', **view.binding},
        'frozen_view': view.reference(path.parent), 'frozen_inputs': view.binding}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan))
    return path


def forbidden_reader(*args, **kwargs):
    pytest.fail('frozen consumer reopened an unrestricted concrete reader')


def test_zero_normals_finite_ingest_resume_and_standalone_pool_never_admit_suffix(world, monkeypatch):
    world.commit(0, time_ms=1)
    world.commit(1, normal=True, time_ms=2)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    # An unavailable suffix cannot affect selected admission or standalone reopen.
    (world.run / 'minimized' / '1_input').unlink()
    monkeypatch.setattr(concrete.ConcreteReader, 'poll', forbidden_reader)
    monkeypatch.setattr(concrete.ConcreteReader, 'from_snapshot', forbidden_reader)
    root = world.root / 'frozen-pool'
    world.control.allow_all()
    with EvidencePool(root, generation, create=True, frozen_view=view) as pool:
        with WarmRunner(pool, world.run, workers=1) as runner:
            summary = runner.drain(follow=True)
            assert summary['input_supply_closed'] and summary['states'] == {'usable': 1}
            assert pool.counts()['normals'] == 0
            admitted = pool.case('system:0')
            with pytest.raises(ValueError, match='outside exact frozen view'):
                pool.admit_cases([{'case_id': 'system:99', 'case': admitted.case,
                    'original': admitted.original, 'order': 99, 'representative': False}])
            before = pool.seal()
            for _ in range(3):
                assert runner.ingest() == []
                assert pool.seal().epoch_id == before.epoch_id
    with EvidencePool(root, load_generation(generation.artifact.parent, world.run), readonly=False) as pool:
        with WarmRunner(pool, world.run) as runner:
            assert runner.ingest() == []
            assert [case.case_id for case in pool.cases()] == ['system:0']
            assert pool.seal().epoch_id == before.epoch_id
    assert [index for index, *_ in world.control.calls] == [0]


def test_partial_parent_closes_only_input_supply_and_preserves_producer_gap(world):
    world.commit(0)
    view = frozen_source(world, reason='failed')
    generation = bound_generation(world, view)
    world.control.allow_all()
    with EvidencePool(world.root / 'frozen-pool', generation, create=True) as pool:
        with WarmRunner(pool, world.run) as runner:
            summary = runner.drain(follow=True)
            assert summary['input_supply_closed'] and not summary['collection_successful']
            assert summary['closure_reason'] == 'failed'
    coordinator = Coordinator(world.root / 'partial-consumer', frozen_view=view.path, system_only=True)
    coordinator._record_concrete_gap(summary)
    assert coordinator.gaps == {'concrete': 'frozen-parent-partial:failed'}
    assert view.summary['parent_complete'] is False


def test_late_warm_gap_stays_in_exact_selected_obligations(world):
    world.commit(0, time_ms=1)
    world.commit(1, normal=True, time_ms=1)
    world.commit(2, normal=True, time_ms=2)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    world.control.modes[1] = 'timeout'
    with EvidencePool(world.root / 'frozen-pool', generation, create=True) as pool:
        with WarmRunner(pool, world.run, workers=1) as runner:
            runner.pump()
            world.control.entered(0)
            world.control.allow(0)
            _settled(runner, 0)
            runner.pump()
            first = pool.seal()
            assert first.system_ids == ('system:0',)
            assert first.exclusions[0]['case_id'] == 'system:1'
            world.control.entered(1)
            world.control.allow(1)
            _settled(runner, 1)
            summary = runner.drain()
            closing = pool.seal()
            assert summary['states'] == {'usable': 1, 'truncated': 1}
            assert closing.exclusions[0]['case_id'] == 'system:1'
            assert closing.exclusions[0]['reason'] == 'timeout'
            assert all(row['case_id'] != 'system:2' for row in closing.exclusions)
            assert not closing.as_dict()['verified']


def test_independent_arm_clocks_and_warm_epochs_do_not_wait_or_share_state(world):
    world.commit(0)
    world.commit(1, normal=True)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    clocks = [[0.], [0.]]
    world.control.allow_all()
    with EvidencePool(world.root / 'arm-a-pool', generation, create=True) as a, \
            EvidencePool(world.root / 'arm-b-pool', generation, create=True) as b:
        with WarmRunner(a, world.run) as first, WarmRunner(b, world.run) as delayed:
            delayed.ingest()
            first.drain()
            early = a.seal()
            assert early.system_ids == ('system:0', 'system:1')
            assert b.counts()['system'] == 0
            assert delayed.summary()['states'] == {'pending': 2}
            with Journal(world.root / 'arm-a', {'frozen_inputs': view.binding},
                         clock=lambda: clocks[0][0], wall_clock=lambda: 1000 + clocks[0][0]) as ja, \
                    Journal(world.root / 'arm-b', {'frozen_inputs': view.binding},
                            clock=lambda: clocks[1][0], wall_clock=lambda: 1000 + clocks[1][0]) as jb:
                clocks[0][0] = 4.
                assert ja.elapsed() == 4. and jb.elapsed() == 0.
            delayed.drain()
            assert b.seal().system_ids == early.system_ids
            assert a.metadata('frozen_inputs') == b.metadata('frozen_inputs') == view.binding


@pytest.mark.parametrize('cutoff', [1, 2])
def test_two_arm_cutoff_operation_delayed_provider_cannot_block_enumeration(world, monkeypatch, cutoff):
    from taosc_llm import bridge, gpe_context, gpe_model, llm_slots
    from taosc_llm.llm_slots import LlmSlots
    from test_gpe_model import final

    world.commit(0, time_ms=1)
    world.commit(1, normal=True, time_ms=2)
    world.commit(2, normal=True, time_ms=3)
    view = frozen_source(world, cutoff=cutoff)
    generation = bound_generation(world, view)
    monkeypatch.setattr('subprocess.Popen', forbidden_reader)
    original_bytes = {path: path.read_bytes() for path in world.run.rglob('*') if path.is_file()}
    expected = []
    for line in (world.run / 'minimizer.sbsv').read_bytes().splitlines():
        row = re.search(rb'\[id (\d+)\].*\[input-sha256 ([0-9a-f]+)\].*\[exit (ok|crash)\].*\[time (\d+)\]', line)
        if row is None:
            continue
        index, digest, outcome, milliseconds = row.groups()
        if int(milliseconds) > cutoff:
            break
        expected.append((int(index), digest.decode(), outcome.decode()))
    assert [(row['id'], row['sha256'], row['original']['exit']) for row in view.rows] == expected
    world.control.allow_all()
    pool_roots = [world.root / 'enum-pool', world.root / 'model-pool']
    for root in pool_roots:
        with EvidencePool(root, generation, create=True) as pool:
            with WarmRunner(pool, world.run) as runner:
                runner.drain()
            pool.seal()

    queued, continue_queue, enumeration_finished = (threading.Event() for _ in range(3))
    clock = [1.]
    def wait_for_capacity(seconds):
        queued.set()
        assert continue_queue.wait(5), 'controlled provider queue was not released'
    monkeypatch.setattr(llm_slots, 'time', SimpleNamespace(sleep=wait_for_capacity))
    monkeypatch.setattr(gpe_model, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(gpe_context, 'prepare', lambda *args, **kwargs: None)
    monkeypatch.setattr(gpe_model, 'load_provider', lambda path: SimpleNamespace(
        max_tool_calls=16, max_turns=4, context_window=8192, max_tokens=1024))
    monkeypatch.setattr(bridge, 'adapter_command', lambda: ['offline'])
    async def adapter(tools, *args, **kwargs):
        assert enumeration_finished.is_set(), 'provider started before its held slot was released'
        return {'type': 'turn_complete', 'final_text': final(tools, None), 'request_count': 1}
    monkeypatch.setattr(bridge, 'run_adapter', adapter)
    slot_directory = world.root / 'provider-slots'
    def model_arm():
        with EvidencePool(pool_roots[1], generation, readonly=True) as pool:
            epoch = pool._connection.execute(
                'SELECT epoch_id FROM epochs ORDER BY sequence DESC LIMIT 1').fetchone()[0]
            with Session(pool, epoch_id=epoch, output=world.root / 'model-search',
                         cache_dir=world.root / 'model-cache') as session:
                session._llm_slots, session._llm_slot_dir = 1, slot_directory
                assert gpe_model.propose(session, world.root / 'provider', world.root / 'model-operation',
                                         deadline=100.) is None
                return pool.metadata('frozen_inputs'), dict(session._provider_stats)
    with ThreadPoolExecutor(max_workers=1) as workers:
        with LlmSlots(slot_directory, 1).acquire(lambda: None):
            delayed = workers.submit(model_arm)
            assert queued.wait(5), 'model arm never reached its held provider slot'
            with EvidencePool(pool_roots[0], generation, readonly=True) as pool:
                epoch = pool._connection.execute('SELECT epoch_id FROM epochs ORDER BY sequence DESC LIMIT 1').fetchone()[0]
                with Session(pool, epoch_id=epoch, output=world.root / 'enum-search',
                             cache_dir=world.root / 'enum-cache') as session:
                    report = session.evaluate('if (false) goto error_handling;')
                    publication = publish(session, report)
                    assert [row['id'] for row in publication['report']['rows']] == [
                        'system:' + str(row[0]) for row in expected]
                    assert publication['frozen_view']['input_digest'] == view.binding['input_digest']
                    assert publication['verified'] is False
            assert not delayed.done()
            enumeration_finished.set()
            clock[0] = 6.
        continue_queue.set()
        binding, measured = delayed.result(timeout=5)
    assert binding == view.binding
    assert measured['queue_wait_seconds'] == 5.
    assert measured['operations_started'] == measured['released_capacity'] == 1
    assert all(path.read_bytes() == contents for path, contents in original_bytes.items())


def test_frozen_fallback_preflight_and_lazy_destination_reuse_exact_view(world, monkeypatch):
    world.commit(0)
    world.commit(1, normal=True, time_ms=2)
    view = frozen_source(world)
    before = {str(path.relative_to(view.source)): path.read_bytes()
              for path in view.source.rglob('*') if path.is_file() and 'out' not in path.relative_to(view.source).parts}
    generation = bound_generation(world, view)
    second = bound_generation(world, view, destination=1)
    coord = Coordinator(world.root / 'consumer', frozen_view=view.path, system_only=True,
                        search={'mode': 'no-llm', 'fixed_first': False})
    with Journal(coord.output, coord._identity(), coord.limits) as journal:
        coord.journal = journal
        coord.root = coord.output / 'run'
        coord.preparation = Preparation(view.source, coord.root, frozen_view=view,
                                        execution_policy=coord.execution_policy)
        coord.preparation.stage_source()
        frozen_plan(coord.preparation.plan, view, diagnostic=True)
        monkeypatch.setattr(concrete.ConcreteReader, 'poll', forbidden_reader)
        monkeypatch.setattr(concrete.ConcreteReader, 'from_snapshot', forbidden_reader)
        receipt = admit_plan(coord.preparation, allow_k0=True)
        assert receipt['k0_fallback'] and receipt['scope'] == 'SYSTEM'
        assert [row['id'] for row in coord._destination_sample(generation)] == [0]
        prepared = {0: generation, 1: second}
        # Retained completed builds exercise normal action admission and lazy reopen.
        journal.set('destination_trials', {'destinations': [0, 1], 'trials': [
            {'index': index, 'destination': index, 'path': str(item.artifact.parent),
             'status': 'built', 'evaluations': []} for index, item in prepared.items()],
            'sample': None, 'stopped_guards': [], 'until': 60., 'selected': None})
        assert coord._prepare_destinations(Path(receipt['path']), [0, 1])
        selected = journal.get('destination_trials')['selected']
        assert coord._prepare_destinations(Path(receipt['path']), [0, 1], start_index=1)
        assert journal.get('destination_trials')['selected'] == selected
        assert coord.system_only
        assert [row['id'] for row in coord._destination_sample(second)] == [0]
    assert before == {str(path.relative_to(view.source)): path.read_bytes()
                      for path in view.source.rglob('*') if path.is_file() and 'out' not in path.relative_to(view.source).parts}


def test_changed_cut_rejected_on_resume_pool_and_fallback_even_with_equal_membership(world):
    world.commit(0)
    first = frozen_source(world, cutoff=1)
    later = frozen_source(world, cutoff=2)
    generation = bound_generation(world, first)
    output = world.root / 'consumer'
    original = Coordinator(output, frozen_view=first.path, system_only=True)
    with Journal(output, original._identity(), original.limits):
        pass
    restored = Coordinator(output, system_only=True)
    assert restored.frozen_view.binding == first.binding
    with pytest.raises(ValueError, match='frozen view changed'):
        Coordinator(output, frozen_view=later.path, system_only=True)
    with EvidencePool(world.root / 'frozen-pool', generation, create=True):
        pass
    with pytest.raises(ValueError, match='frozen view'):
        EvidencePool(world.root / 'frozen-pool', generation, frozen_view=later)
    preparation = Preparation(first.source, world.root / 'preparation', frozen_view=first)
    frozen_plan(preparation.plan, later, diagnostic=True)
    with pytest.raises(ValueError, match='frozen'):
        admit_plan(preparation, allow_k0=True)


def test_finite_supply_does_not_stop_resident_search_or_within_arm_epochs(world, monkeypatch):
    world.commit(0)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    resident = world.root / 'borrowed-resident'
    resident.mkdir()
    calls = []
    class StillGenerating(Coordinator):
        def _resident(self):
            calls.append(self.collection_cutoff)
            assert not self.collection_cutoff and not self.collection_frozen and not self.system_only
            if len(calls) == 1:
                world.control.allow(0)
                _settled(self.warm, 0)
            elif len(calls) == 3:
                assert self.journal.current_epoch is not None
                assert self.pool.counts()['targets'] == 1
                raise KeyboardInterrupt
        def _request(self, kind):
            return False
    monkeypatch.setattr(Coordinator, '_launch', forbidden_reader)
    result = StillGenerating(world.root / 'ongoing-consumer', frozen_view=view.path,
        generation=generation.artifact.parent, resident_run=resident,
        poll_interval=.001, policy=EpochPolicy(first_cases=32, first_wait=120),
        limits=Limits(end=10, collect=8, search=9, drain=.1, cleanup=.1)).run()
    assert result['interrupted'] and calls == [False, False, False]


def test_frozen_preparation_cannot_launch_setup_or_concrete_and_keeps_private_config(world):
    world.commit(0)
    view = frozen_source(world)
    preparation = Preparation(view.source, world.root / 'private', frozen_view=view)
    preparation.stage_source()
    assert preparation.concrete == world.run
    with pytest.raises(ValueError, match='setup'):
        preparation.setup_argv()
    with pytest.raises(ValueError, match='production'):
        preparation.concrete_argv(1)
    command = preparation.plan_argv(1)
    assert '--stream' not in command and '--wait-timeout' not in command
    assert Path(command[command.index('--config') + 1]).is_relative_to(preparation.output)
    frozen_plan(preparation.plan, view)
    command = preparation.generation_argv(0)
    assert command[command.index('--frozen-view') + 1] == str(view.path)
    assert not preparation.workdir.is_relative_to(view.source)


def test_fresh_frozen_prepare_plans_builds_and_starts_only_function_resident(world, monkeypatch):
    world.commit(0)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    coordinator = Coordinator(world.root / 'fresh-consumer', frozen_view=view.path, destination=0)
    source_bytes = {path: path.read_bytes() for path in view.source.rglob('*')
                    if path.is_file() and 'out' not in path.relative_to(view.source).parts}
    stages, launched = [], []
    with Journal(coordinator.output, coordinator._identity(), coordinator.limits) as journal:
        coordinator.journal = journal
        coordinator.root = coordinator.output / 'run'
        coordinator.preparation = Preparation(view.source, coordinator.root, frozen_view=view,
            execution_policy=coordinator.execution_policy)
        def stage(name, argv, timeout):
            stages.append(name)
            if name == 'plan':
                frozen_plan(coordinator.preparation.plan, view)
            elif name == 'build':
                coordinator.preparation.generation = generation.artifact.parent
            else:
                pytest.fail('frozen preparation ran an original-production stage')
            return True
        monkeypatch.setattr(coordinator, '_stage', stage)
        monkeypatch.setattr(coordinator, '_launch', lambda name, argv: launched.append(name))
        assert coordinator._prepare()
        assert stages == ['plan', 'build']
        assert launched == ['resident'] and not coordinator.system_only
        assert coordinator.concrete_run == world.run
    assert all(path.read_bytes() == contents for path, contents in source_bytes.items())


def test_publication_has_pinned_reference_small_summary_and_never_claims_final(world):
    world.commit(0)
    world.commit(1, normal=True, time_ms=2)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    world.control.allow_all()
    with EvidencePool(world.root / 'frozen-pool', generation, create=True) as pool:
        with WarmRunner(pool, world.run) as runner:
            runner.drain()
        epoch = pool.seal()
        with Session(pool, epoch_id=epoch.epoch_id, output=world.root / 'search',
                     cache_dir=world.root / 'cache') as session:
            report = session.evaluate('if (false) goto error_handling;')
            record = publish(session, report)
            validate_publication(session, record)
            assert record['frozen_view'] == view.reference(session.output)
            assert record['frozen_inputs'] == {**view.summary,
                'source': os.path.relpath(view.source, session.output),
                'concrete_run': os.path.relpath(view.run, session.output)}
            assert 'rows' not in record['frozen_inputs']
            assert record['frozen_inputs']['offered_count'] == 1
            assert record['report']['epoch_id'] == epoch.epoch_id
            assert record['verified'] is False and record['verification'] == 'not_run'
            assert record['input_mode'] == 'frozen' and record['budget_scope'] == 'frozen-consumer'


def test_legacy_duplicate_payloads_keep_ids_manifest_order_and_one_representative(world):
    from test_incremental_warm import _row
    source = world.root / 'legacy-init'
    run = source / 'out' / 'br-gen-con'
    (run / 'minimized').mkdir(parents=True)
    (source / 'fixture.orig').write_bytes(b'original')
    (source / 'poc').write_bytes(POC)
    (source / 'patch-location').write_text('401a82\n')
    (source / 'destinations').write_text('0\n')
    (source / 'generate-concrete.env').write_text(
        'BINARY=fixture\nPOC_DIR=input\nPOC_INPUT=poc\nTEST_CMD=@@\nPATCH_LOC=0x401a82\n')
    (run / 'original-identity.json').write_bytes((world.run / 'original-identity.json').read_bytes())
    originals = [(9, b'equal normals', True), (2, POC, False), (21, POC, False),
                 (7, b'equal normals', True), (12, b'another normal', True)]
    lines = []
    for index, payload, normal in originals:
        (run / 'minimized' / f'{index}_input').write_bytes(payload)
        lines.append(_row(index, payload, normal=normal))
        if normal:
            world.control.normals.add(index)
    (run / 'minimizer.sbsv').write_bytes(concrete.HEADER + b''.join(lines) + b'[minimizer] [done]\n')
    view = create_view(source, world.root / 'legacy-view' / 'frozen-view.json')
    generation = bound_generation(world, view)
    root = world.root / 'legacy-pool'
    with EvidencePool(root, generation, create=True) as pool:
        with WarmRunner(pool, run, deadline=time.monotonic() - 1) as runner:
            summary = runner.drain()
        entries = list(pool.cases())
        assert [entry.case_id for entry in entries] == [f'system:{index}' for index, *_ in originals]
        assert [entry.order for entry in entries] == list(range(5))
        assert [entry.case_id for entry in entries if entry.representative] == ['system:2']
        assert entries[1].case.identity == entries[2].case.identity
        assert entries[0].case.identity == entries[3].case.identity
        assert summary['states'] == {'unstarted-at-cutoff': 5}
        assert pool.metadata('concrete_representative_id') == 'system:2'
    world.control.allow_all()
    with EvidencePool(root, generation) as pool:
        pool.resume_pending()
        with WarmRunner(pool, run, workers=1) as runner:
            assert runner.drain()['states'] == {'usable': 5}
        epoch = pool.seal()
        assert epoch.system_ids == tuple(f'system:{index}' for index, *_ in originals)
        assert epoch.poc_case_id == 'system:2'
    assert world.control.calls[0][0] == 2


@pytest.mark.parametrize('legacy_schema', ['constraint', 'index'])
def test_legacy_unique_execution_schema_migrates_only_for_a_distinct_obligation(world, legacy_schema):
    if legacy_schema == 'constraint':
        connection = world.pool._connection
        schema = connection.execute("SELECT sql FROM sqlite_master WHERE name='cases'").fetchone()[0]
        indexes = [row[0] for row in connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name='cases' AND sql IS NOT NULL")]
        connection.execute('PRAGMA foreign_keys=OFF')
        connection.execute('BEGIN IMMEDIATE')
        connection.execute('DROP TABLE cases')
        connection.execute(schema.replace('identity TEXT NOT NULL,', 'identity TEXT NOT NULL UNIQUE,'))
        for statement in indexes:
            connection.execute(statement)
        connection.commit()
        connection.execute('PRAGMA foreign_keys=ON')
    world.commit(0)
    world.control.allow_all()
    with world.runner() as runner:
        runner.drain()
    pool = world.pool
    original = pool.case('system:0')
    epoch = pool.seal()
    if legacy_schema == 'index':
        pool._connection.execute('CREATE UNIQUE INDEX legacy_execution_identity ON cases(identity)')
    pool.close()
    with EvidencePool(pool.root, world.generation, readonly=True) as old:
        assert old._identity_unique_indexes()
        assert old.case('system:0', original.evidence_id) == original
    with EvidencePool(pool.root, world.generation) as resumed:
        # Equal-ID idempotent admission must not migrate the old schema.
        entry = {'case_id': original.case_id, 'case': original.case, 'original': original.original,
                 'order': original.order, 'representative': True}
        assert resumed.admit_cases([entry]) == []
        assert resumed._identity_unique_indexes()
        assert resumed.admit_cases([{**entry, 'case_id': 'system:42', 'order': 1,
                                   'representative': False}]) == ['system:42']
        assert not resumed._identity_unique_indexes()
        assert resumed.case('system:0', original.evidence_id) == original
        assert resumed.epoch(epoch.epoch_id).system_ids == ('system:0',)
        assert resumed.case('system:42').case.identity == original.case.identity
        assert resumed.counts()['obligations'] == 2
        assert list(resumed._connection.execute('PRAGMA foreign_key_check')) == []
    with EvidencePool(pool.root, world.generation, readonly=True) as reopened:
        assert reopened.epoch(epoch.epoch_id).poc_case_id == 'system:0'
        assert reopened.case('system:42').state == 'pending'


@pytest.mark.parametrize('elapsed,collect', [(0, 0), (40, 5)])
def test_coordinator_admits_all_frozen_obligations_at_zero_cutoff_and_expired_resume(
        world, monkeypatch, elapsed, collect):
    world.commit(0, time_ms=0)
    world.commit(1, normal=True, time_ms=0)
    view = frozen_source(world, cutoff=0)
    generation = bound_generation(world, view)
    coordinator = Coordinator(world.root / 'expired-consumer', frozen_view=view.path,
        generation=generation.artifact.parent, system_only=True,
        limits=Limits(end=30, collect=collect, search=25, drain=.1, cleanup=.1), poll_interval=.001)
    if elapsed:
        anchor, wall = time.monotonic() - elapsed, time.time() - elapsed
        with Journal(coordinator.output, coordinator._identity(), coordinator.limits,
                     clock=lambda: anchor, wall_clock=lambda: wall):
            pass
    monkeypatch.setattr(WarmRunner, '_execute', forbidden_reader)
    monkeypatch.setattr('subprocess.Popen', forbidden_reader)
    result = coordinator.run()
    assert result['warm']['states'] == {'unstarted-at-cutoff': 2}
    assert result['input_scope']['system']['admitted'] == 2
    assert result['input_supply']['offered_count'] == 2
    assert [case['case_id'] for case in result['closure']['warm']['unstarted']] == ['system:0', 'system:1']
    assert result['coverage'] != 'complete' and not world.control.calls


def test_reconciled_resume_keeps_saved_warm_counts_and_timing(world, monkeypatch):
    world.commit(0, time_ms=0)
    world.commit(1, normal=True, time_ms=1)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    output = world.root / 'reconciled-resume'
    options = dict(frozen_view=view.path, generation=generation.artifact.parent, system_only=True,
                   limits=Limits(end=30, collect=5, search=20, drain=1, cleanup=1))
    owner = Coordinator(output, **options)
    with Journal(output, owner._identity(), owner.limits) as journal:
        journal.set('layout', 'run')
        with EvidencePool(output / 'run/pool', generation, create=True,
                          execution_policy=owner.execution_policy) as pool:
            world.control.allow_all()
            with WarmRunner(pool, view.run) as runner:
                runner.drain()
            warm = runner.summary(details=True)
            assert warm['active_seconds'] >= 0 and warm['states'] == {'usable': 2}
            warm['clock_elapsed_seconds'] = 3.25
            epoch = pool.seal()
            journal.transition_epoch(epoch.epoch_id)
            journal.complete_epoch(epoch.epoch_id)
            journal.set('final_epoch', epoch.epoch_id)
            journal.set('collection_frozen', True)
            journal.set('collection_cutoff', True)
            journal.set('closure', {'warm': warm, 'gaps': {}, 'exclusions': 0})
            journal.set('reconcile_result', {'epoch_id': epoch.epoch_id, 'reconciled': True,
                'status': 'no_candidate', 'candidate': None, 'reason': 'exhausted'})
    monkeypatch.setattr(WarmRunner, '__init__', forbidden_reader)
    result = Coordinator(output, **options).run()
    assert result['input_scope']['system'] == {'admitted': 2, 'states': {'usable': 2}, 'in_flight': 0}
    assert result['timing']['warm_active_seconds'] == warm['active_seconds']
    assert result['timing']['warm_clock_elapsed_seconds'] == 3.25
    assert result['timing']['provider_slot_wait_seconds'] is None
    assert result['resource_usage']['llm_slot_wait_seconds'] is None


@pytest.mark.parametrize('borrowed', [False, True])
def test_supplied_admitted_diagnostic_is_system_only_before_resident_launch(world, monkeypatch, borrowed):
    world.commit(0)
    view = frozen_source(world)
    generation = bound_generation(world, view, diagnostic=True)
    resident = world.root / 'borrowed-resident'
    resident.mkdir()
    coordinator = Coordinator(world.root / 'diagnostic-consumer', frozen_view=view.path,
        generation=generation.artifact.parent, resident_run=resident if borrowed else None)
    monkeypatch.setattr(coordinator, '_launch', forbidden_reader)
    with Journal(coordinator.output, coordinator._identity(), coordinator.limits) as journal:
        coordinator.journal = journal
        coordinator.root = coordinator.output / 'run'
        coordinator.preparation = Preparation(view.source, coordinator.root, frozen_view=view,
            execution_policy=coordinator.execution_policy)
        if borrowed:
            with pytest.raises(ValueError, match='cannot borrow FUNCTION'):
                coordinator._prepare()
        else:
            assert coordinator._prepare() and coordinator.system_only
            assert coordinator.resident_run is None
            assert journal.get('effective_system_only') is True


def test_standalone_trials_and_guard_stops_cannot_cross_equal_membership_cuts(world):
    from dataclasses import replace
    from binradar.gpe_selection import pre_action_key
    from taosc_llm.incremental.__main__ import _select
    world.commit(0)
    first = frozen_source(world, cutoff=1)
    later = frozen_source(world, cutoff=2)
    generations = [bound_generation(world, first), bound_generation(world, later, destination=1)]
    assert first.binding['input_digest'] == later.binding['input_digest']
    assert pre_action_key(generations[0]) != pre_action_key(generations[1])
    moved_reference = replace(generations[0], manifest={**generations[0].manifest,
        'frozen_view': {**generations[0].manifest['frozen_view'], 'path': 'relocated-receipt.json'}})
    assert pre_action_key(generations[0]) == pre_action_key(moved_reference)
    trials = []
    for index, generation in enumerate(generations):
        root = world.root / f'trial-pool-{index}'
        with EvidencePool(root, generation, create=True) as pool:
            epoch = pool.seal()
        trials.append({'generation': str(generation.artifact.parent), 'concrete_run': str(world.run),
                       'pool': str(root), 'epoch': epoch.epoch_id})
    path = world.root / 'trials.json'
    path.write_text(json.dumps(trials))
    with pytest.raises(ValueError, match='destination trials require'):
        _select(SimpleNamespace(trials=path, output=world.root / 'selection', cache=None,
                                timeout=1, max_evaluations=1))


@pytest.mark.parametrize('location', ['receipt', 'inventory', 'directory'])
def test_pool_overwrite_protects_frozen_receipt_and_inventory_before_admission(world, location):
    world.commit(0)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    originals = {path: path.read_bytes() for path in (view.path, view.inventory_path)}
    output = {'receipt': view.path, 'inventory': view.inventory_path,
              'directory': view.path.parent}[location]
    with pytest.raises(ValueError, match='overlaps'):
        EvidencePool(output, generation, overwrite=True)
    assert all(path.read_bytes() == value for path, value in originals.items())


def test_frozen_idle_pumps_do_not_revalidate_admitted_producer(world, monkeypatch):
    world.commit(0)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    with EvidencePool(world.root / 'idle-pool', generation, create=True) as pool:
        with WarmRunner(pool, world.run, deadline=time.monotonic() - 1) as runner:
            assert runner.ingest() == ['system:0']
            monkeypatch.setattr(type(view), 'validate', forbidden_reader)
            for _ in range(4):
                assert runner.pump()['states'] == {'unstarted-at-cutoff': 1}
                assert runner.ingest() == []
    assert not world.control.calls


def test_reopening_frozen_pool_and_warm_cursor_never_decodes_known_inventory(world, monkeypatch):
    world.commit(0)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    root = world.root / 'metadata-pool'
    with EvidencePool(root, generation, create=True) as pool:
        with WarmRunner(pool, world.run, deadline=time.monotonic() - 1) as runner:
            runner.drain()
    monkeypatch.setattr(type(view), 'rows', property(forbidden_reader))
    generation = load_generation(generation.artifact.parent, world.run)
    with EvidencePool(root, generation, readonly=True) as pool:
        assert pool.counts()['obligations'] == 1
    with EvidencePool(root, generation) as pool:
        with WarmRunner(pool, world.run, deadline=time.monotonic() - 1) as runner:
            assert runner.ingest() == []
            assert runner.summary()['states'] == {'unstarted-at-cutoff': 1}


def test_frozen_feedback_wait_is_saved_with_recovered_timing(world):
    world.commit(0)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    world.control.allow_all()
    output = world.root / 'reviewed'
    options = dict(frozen_view=view.path, generation=generation.artifact.parent, system_only=True,
                   search={'mode': 'llm', 'session_feedback': True})
    coord = Coordinator(output, **options)
    coord.root = output / 'run'
    coord.control = coord.root / 'control'
    coord.control.mkdir(parents=True)
    with Journal(output, coord._identity(), coord.limits) as journal, \
            EvidencePool(coord.root / 'pool', generation, create=True) as pool:
        coord.journal, coord.generation, coord.pool = journal, generation, pool
        with WarmRunner(pool, view.run) as runner:
            runner.drain()
        epoch = pool.seal()
        journal.transition_epoch(epoch.epoch_id)
        journal.complete_epoch(epoch.epoch_id)
        journal.set('final_epoch', epoch.epoch_id)
        journal.set('closure', {'warm': runner.summary(details=True), 'gaps': {}, 'exclusions': 0})
        with Session(pool, epoch_id=epoch.epoch_id, output=coord.root / 'search',
                     cache_dir=coord.root / 'cache') as session:
            report = session.evaluate('if (false) goto error_handling;')
            candidate = publish(session, report)
            session.archive.set_state('provider_accounting', {'queue_wait_seconds': 0.0})
            class ReviewWorker:
                stopped = False

                def poll(self):
                    request = coord.control / 'request.json'
                    reply = coord.control / 'feedback.json'
                    if request.exists() and not reply.exists():
                        before = json.loads((output / 'result.json').read_bytes())
                        assert before['timing']['provider_slot_wait_seconds'] == 0.0
                        stats = {'queue_wait_seconds': 1.25}
                        session.archive.set_state('provider_accounting', stats)
                        reply.write_text(json.dumps({'id': json.loads(request.read_bytes())['id'],
                            'provider_accounting': stats, 'search_policy': {}, 'session_feedback': {'status': 'complete'}}))
                    return 0 if self.stopped else None

                def stop(self, deadline, *, cooperative=True):
                    self.stopped = True
                    return 0

            coord.worker = coord.processes['search'] = ReviewWorker()
            result = coord._finish({'status': 'evaluated', 'reconciled': True, 'candidate': candidate,
                                    'reason': 'final-pool-reconciled', 'epoch_id': epoch.epoch_id})
    for record in (result, Coordinator(output, **options).run()):
        assert record['timing']['provider_slot_wait_seconds'] == record['resource_usage']['llm_slot_wait_seconds'] == 1.25
        assert record['timing']['consumer_elapsed_seconds'] == record['elapsed_seconds']


def test_actual_nested_second_destination_writers_survive_archive_move_without_rewriting(world):
    from binradar.gpe_verification import load_published_selection
    world.commit(0)
    view = frozen_source(world)
    generations = [bound_generation(world, view, destination=index) for index in (0, 1)]
    world.control.allow_all()
    parent = Coordinator(world.root / 'subject', frozen_view=view.path, system_only=True)
    parent.root = parent.output / 'run'
    parent.root.mkdir(parents=True)
    parent.preparation = Preparation(view.source, parent.root, frozen_view=view,
        execution_policy=parent.execution_policy)
    trials, untouched, standalone_paths = [], {}, []
    for index, generation in enumerate(generations):
        child = Coordinator(parent.root / 'destination-search' / str(index), frozen_view=view.path,
            generation=generation.artifact.parent, system_only=True)
        child.root = child.output / 'run'
        child.root.mkdir(parents=True)
        child.preparation = Preparation(view.source, child.root, frozen_view=view,
            execution_policy=child.execution_policy)
        child.generation = generation
        with Journal(child.output, child._identity(), child.limits) as journal, \
                EvidencePool(child.root / 'pool', generation, create=True) as pool:
            child.journal, child.pool = journal, pool
            with WarmRunner(pool, world.run) as runner:
                runner.drain()
            child.warm = runner
            epoch = pool.seal()
            journal.transition_epoch(epoch.epoch_id)
            journal.complete_epoch(epoch.epoch_id)
            journal.set('final_epoch', epoch.epoch_id)
            journal.set('closure', {'warm': runner.summary(details=True), 'gaps': {}, 'exclusions': 0})
            with Session(pool, epoch_id=epoch.epoch_id, output=child.root / 'search',
                         cache_dir=child.root / 'cache') as session:
                report = session.evaluate('if (false) goto error_handling;')
                publication = publish(session, report)
            candidate_path = child.root / 'search' / 'candidate.json'
            standalone_paths.append(candidate_path)
            untouched[candidate_path] = candidate_path.read_bytes()
            result = child._finish({'status': 'evaluated', 'reason': 'final-pool-reconciled',
                'candidate': publication, 'epoch_id': epoch.epoch_id, 'reconciled': True})
            assert result['candidate'] != publication  # distinct owning file, same artifact
            assert candidate_path.read_bytes() == untouched[candidate_path]
        trials.append({'index': index, 'destination': index, 'output': str(child.output),
            'result': {key: result[key] for key in ('status', 'budget', 'reconciled', 'resource_usage')}})
    with Journal(parent.output, parent._identity(), parent.limits) as journal:
        parent.journal = journal
        journal.set('destination_trials', {'destinations': [0, 1], 'trials': [
            {'index': index, 'path': str(generation.artifact.parent), 'generation_id': generation.generation_id}
            for index, generation in enumerate(generations)]})
        journal.set('destination_search', {'order': [0, 1], 'selected': 1, 'limited': False, 'trials': trials})
        result = parent._coordinate_destinations()
    assert result['destination_search']['result_index'] == 1
    assert result['candidate']['generation_id'] == generations[1].generation_id
    assert all(path.read_bytes() == value for path, value in untouched.items())
    files = [*standalone_paths, *(Path(trial['output']) / 'result.json' for trial in trials),
             parent.output / 'result.json']
    saved = {path.relative_to(world.root): path.read_bytes() for path in files}
    moved = world.root.with_name(world.root.name + '-archive')
    world.pool.close()
    shutil.move(str(world.root), moved)
    for relative, contents in saved.items():
        path = moved / relative
        assert path.read_bytes() == contents
        selected = load_published_selection(path)
        expected = generations[1] if relative == parent.output.relative_to(world.root) / 'result.json' else \
            generations[0] if '/0/' in str(relative) else generations[1]
        assert selected.generation.generation_id == expected.generation_id
        assert selected.frozen_view.binding == view.binding
        for name in ('artifact', 'generation_manifest', 'candidate_manifest', 'frozen_view'):
            assert not Path(selected.publication[name]['path']).is_absolute()
