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
from test_gpe_session import worlds  # noqa: F401


@contextmanager
def automatic_destinations(worlds, tmp_path, monkeypatch, *, normals=False, maximum=16, qasan=False):
    """Real per-artifact authentication, replacing only builds/native execution."""
    from dataclasses import replace
    import hashlib
    import shutil
    from binradar.gpe_evaluation import NEUTRAL, Outcome

    actions = [worlds(destination=destination, qasan=qasan) for destination in (0, 1, 2)]
    for world in actions:
        world.admit(1, target=True, representative=True)
        if normals:
            world.admit(2)
        def native(spec, candidate, destination=world.generation.destination):
            crashing = spec['target'] and (candidate.descriptor == NEUTRAL or destination == 0)
            return {'outcome': Outcome('signal', 11) if crashing else Outcome('normal', 128)}
        world.native = native
    source = tmp_path / 'init-actions'
    source.mkdir()
    output = tmp_path / 'automatic-subject'
    limits = Limits(end=100, collect=80, search=90, drain=1, cleanup=1, max_evaluations=maximum)
    coordinator = Coordinator(output, source=source, system_only=True, limits=limits,
        normal_exit=128, search={'mode': 'no-llm', 'weakness': 'CWE-617'})
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    coordinator.root = output / 'runs' / 'actions'
    coordinator.control = coordinator.root / 'control'
    coordinator.preparation = Preparation(source, coordinator.root)
    coordinator.preparation.workdir.mkdir(parents=True)
    (coordinator.preparation.workdir / 'destinations').write_text('0\n1\n2\n')
    plan = tmp_path / 'frozen-plan.json'
    plan.write_text('{}')
    coordinator.observation_plan = plan
    coordinator.concrete_run = coordinator.preparation.concrete
    coordinator.concrete_run.mkdir()
    from binradar.concrete_stream import WATERMARK
    (coordinator.concrete_run / WATERMARK).write_text('{}')
    coordinator.owned_names.add('concrete')
    monkeypatch.setattr(coordinator.preparation, 'stage_source', lambda: coordinator.preparation.workdir)
    builds, loaded = [], {}

    def stage(name, argv, timeout):
        if name == 'setup':
            return True
        assert '--generate-gpe' in argv
        assert '--stack-size' not in argv
        assert not (coordinator.preparation.workdir / 'stack-size').exists()
        destination = int(argv[argv.index('--destination') + 1], 16) if '--destination' in argv else 0
        path = Path(argv[argv.index('--output') + 1])
        builds.append((destination, path))
        world = actions[destination]
        shutil.copytree(world.generation.artifact.parent, path)
        loaded[path] = replace(world.generation, artifact=path / world.generation.artifact.name)
        return True

    monkeypatch.setattr(coordinator, '_stage', stage)
    monkeypatch.setattr(module, 'load_generation', lambda path, run: loaded[Path(path)])
    sample = [{'id': index, 'path': str(spec['path']),
               'sha256': hashlib.sha256(spec['path'].read_bytes()).hexdigest(),
               'scope': 'target' if spec['target'] else 'normal', 'fault': 0x1234}
              for index, spec in enumerate(actions[0].specs.values())]
    # The preflight consumer has an explicit frozen policy even for historical
    # no-policy artifacts; register that exact case identity at the native seam.
    from binradar.gpe_evaluation import Evaluator, system_oracle
    for world in actions:
        engine = Evaluator(world.generation, execution_policy=coordinator.execution_policy)
        for spec in list(world.specs.values()):
            case = engine.system_case(spec['path'], timeout=coordinator.case_timeout,
                memory_mb=coordinator.memory_mb,
                oracle=system_oracle(world.generation, Oracle('normal', coordinator.normal_exit)))
            world.specs[case.identity] = spec
        engine.close()
    samples = []
    def take_sample(generation):
        samples.append(generation.generation_id)
        return sample
    monkeypatch.setattr(coordinator, '_destination_sample', take_sample)
    with Journal(output, coordinator._identity(), limits,
            clock=lambda: clock.now, wall_clock=lambda: 1000 + clock.now) as journal:
        coordinator.journal = journal
        yield SimpleNamespace(coordinator=coordinator, actions=actions, builds=builds, samples=samples,
                              plan=plan, clock=clock, loaded=loaded, stage=stage)


@pytest.mark.parametrize('first_failure', ['crash', 'build', 'trial'])
@pytest.mark.parametrize('maximum', [3, 16])
def test_automatic_destination_failure_isolated_and_exact_successful_artifact_reused(
        worlds, tmp_path, monkeypatch, first_failure, maximum):
    with automatic_destinations(worlds, tmp_path, monkeypatch, maximum=maximum) as setup:
        coordinator = setup.coordinator
        if first_failure == 'build':
            def stage(name, argv, timeout):
                if name == 'build':
                    coordinator.gaps[name] = 'stage-exit:1'
                    setup.builds.append((0, coordinator.preparation.generation))
                    return False
                return setup.stage(name, argv, timeout)
            monkeypatch.setattr(coordinator, '_stage', stage)
        elif first_failure == 'trial':
            trial = coordinator._destination_trial
            def failed_trial(generation, *args):
                if generation.destination == 0:
                    raise ValueError('unavailable destination evidence')
                return trial(generation, *args)
            monkeypatch.setattr(coordinator, '_destination_trial', failed_trial)
        assert coordinator._prepare_destinations(setup.plan, [0, 1, 2])
        state = coordinator.journal.get('destination_trials')
        assert [destination for destination, _ in setup.builds] == [0, 1]
        assert setup.builds[0][1] != setup.builds[1][1]
        assert coordinator.generation_path == setup.builds[1][1]
        assert len(setup.samples) == 1 and not coordinator.gaps
        assert state['trials'][1]['evaluations'][0]['decision']['accepted']
        assert coordinator.journal.budget()['evaluations'] == (1 if first_failure == 'build' else 2)
        # Resuming the completed choice preserves its exact bytes and does not
        # rebuild, resample, transfer executions, or spend another admission.
        executions = [tuple(world.executions) for world in setup.actions]
        assert coordinator._prepare_destinations(setup.plan, [0, 1, 2])
        assert len(setup.builds) == 2 and len(setup.samples) == 1
        assert [tuple(world.executions) for world in setup.actions] == executions
        assert coordinator.generation_path == setup.loaded[coordinator.generation_path].artifact.parent
        assert setup.actions[2].executions == []


@pytest.mark.parametrize('failure', ['build', 'load', None])
def test_lazy_preparation_touches_only_requested_action_and_never_changes_selection(
        worlds, tmp_path, monkeypatch, failure):
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        coordinator.search['fixed_first'] = False
        assert coordinator._prepare()
        selected = coordinator.generation_path
        original_selection = coordinator.journal.get('destination_trials')['selected']
        if failure == 'build':
            def stage(name, argv, timeout):
                if name == 'destination-build-1':
                    setup.builds.append((1, Path(argv[argv.index('--output') + 1])))
                    coordinator.gaps[name] = 'stage-exit:1'
                    return False
                return setup.stage(name, argv, timeout)
            monkeypatch.setattr(coordinator, '_stage', stage)
        elif failure == 'load':
            def load(path, run):
                generation = setup.loaded[Path(path)]
                if generation.destination == 1:
                    raise ValueError('invalid generation binding')
                return generation
            monkeypatch.setattr(module, 'load_generation', load)
        assert coordinator._prepare_destinations(setup.plan, [0, 1, 2], start_index=1) is (failure is None)
        assert [action for action, _ in setup.builds] == [0, 1]
        state = coordinator.journal.get('destination_trials')
        assert [trial['index'] for trial in state['trials']] == [0, 1]
        assert state['selected'] == original_selection and coordinator.generation_path == selected
        assert setup.actions[2].executions == []
        if failure is None:
            # Explicit index zero is also a one-action request, not initial selection.
            assert coordinator._prepare_destinations(setup.plan, [0, 1, 2], start_index=0)
            assert coordinator.generation_path == selected and len(setup.builds) == 2


def test_late_destination_build_uses_remaining_phase_not_an_arbitrary_quarter(worlds, tmp_path, monkeypatch):
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        coordinator.search['fixed_first'] = False
        assert coordinator._prepare()
        setup.clock.now = 60.0  # Twenty seconds remain in this fixture's collect phase.
        def stage(name, argv, timeout):
            if name == 'destination-build-1':
                if timeout < 6.0:
                    coordinator.gaps[name] = 'stage-deadline'
                    return False
                assert timeout <= coordinator.journal.remaining('collect')
                setup.clock.now += 6.0
            return setup.stage(name, argv, timeout)
        monkeypatch.setattr(coordinator, '_stage', stage)
        assert coordinator._prepare_destinations(setup.plan, [0, 1, 2], start_index=1)
        second = coordinator.journal.get('destination_trials')['trials'][1]
        assert second['status'] == 'complete' and 'reason' not in second


@pytest.mark.parametrize('failure', ['normal-fire', 'zero-vector', 'missing-capture'])
def test_automatic_guard_stop_requires_authenticated_decisive_activity(
        worlds, tmp_path, monkeypatch, failure):
    from binradar.gpe_evaluation import NEUTRAL, Outcome
    import binradar.gpe_selection as selection

    with automatic_destinations(worlds, tmp_path, monkeypatch, normals=failure == 'normal-fire') as setup:
        coordinator = setup.coordinator
        # The explicit scalar fixture still goes through the real fixed policy,
        # descriptor interpreter and independent complete-vector authentication.
        guard = ('if (true) goto error_handling;' if failure == 'normal-fire' else
                 'if (rax == 1) goto error_handling;')
        monkeypatch.setattr(selection, 'fixed_templates', lambda weakness, generation: (guard,))
        native = setup.actions[0].native
        def first(spec, candidate):
            if candidate.descriptor == NEUTRAL:
                return native(spec, candidate)
            if failure == 'normal-fire' and not spec['target']:
                return {'value': 1, 'outcome': None}
            if failure in ('zero-vector', 'missing-capture'):
                return {'value': 2, 'outcome': None, 'capture': failure != 'missing-capture'}
            return native(spec, candidate)
        setup.actions[0].native = first
        assert coordinator._prepare_destinations(setup.plan, [0, 1, 2])
        state = coordinator.journal.get('destination_trials')
        decision = state['trials'][0]['evaluations'][0]['decision']
        if failure == 'missing-capture':
            assert not decision['stop_guard']
            assert coordinator.generation_path == setup.builds[1][1]
            assert len(setup.builds) == 2
        else:
            assert decision['stop_guard'] and len(setup.builds) == 1
            assert setup.actions[1].executions == []
            assert coordinator.generation_path == setup.builds[0][1]
        assert decision['normal_activations'] == int(failure == 'normal-fire')


def test_stopped_fixed_guard_does_not_block_another_guard_at_the_next_destination(
        worlds, tmp_path, monkeypatch):
    import binradar.gpe_selection as selection

    guards = ('if (true) goto error_handling;', 'if (rax == 1) goto error_handling;')
    monkeypatch.setattr(selection, 'fixed_templates', lambda weakness, generation: guards)
    with automatic_destinations(worlds, tmp_path, monkeypatch, normals=True) as setup:
        coordinator = setup.coordinator
        assert coordinator._prepare_destinations(setup.plan, [0, 1, 2])
        trials = coordinator.journal.get('destination_trials')['trials']
        assert len(trials) == 2
        assert trials[0]['evaluations'][0]['decision']['stop_guard']
        assert not trials[0]['evaluations'][1]['decision']['stop_guard']
        assert [item['statement'] for item in trials[1]['evaluations']] == [guards[1]]
        assert trials[1]['evaluations'][0]['decision']['accepted']
        assert coordinator.generation_path == setup.builds[1][1]


def test_interrupted_destination_build_keeps_partial_bytes_and_uses_new_output(
        worlds, tmp_path, monkeypatch):
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        partial = []
        def interrupted(name, argv, timeout):
            path = Path(argv[argv.index('--output') + 1])
            path.mkdir(parents=True)
            (path / 'retained-partial').write_bytes(b'original partial build')
            partial.append(path)
            raise KeyboardInterrupt
        monkeypatch.setattr(coordinator, '_stage', interrupted)
        with pytest.raises(KeyboardInterrupt):
            coordinator._prepare_destinations(setup.plan, [0, 1, 2])
        monkeypatch.setattr(coordinator, '_stage', setup.stage)
        coordinator._restore_processes()
        assert coordinator._prepare_destinations(setup.plan, [0, 1, 2])
        assert (partial[0] / 'retained-partial').read_bytes() == b'original partial build'
        assert all(path != partial[0] for _, path in setup.builds)
        assert coordinator.generation_path == setup.builds[1][1]


@pytest.mark.parametrize('boundary', ['evaluations', 'time'])
def test_automatic_trials_leave_bounded_budget_for_ordinary_synthesis(
        worlds, tmp_path, monkeypatch, boundary):
    from binradar.gpe_evaluation import NEUTRAL

    with automatic_destinations(worlds, tmp_path, monkeypatch,
            maximum=2 if boundary == 'evaluations' else 16) as setup:
        coordinator = setup.coordinator
        native = setup.actions[0].native
        def expensive(spec, candidate):
            if boundary == 'time' and candidate.descriptor != NEUTRAL:
                setup.clock.now = 9.
            return native(spec, candidate)
        setup.actions[0].native = expensive
        assert coordinator._prepare_destinations(setup.plan, [0, 1, 2])
        assert len(setup.builds) == 1
        assert coordinator.journal.budget()['evaluations'] == 1
        assert coordinator.journal.budget()['search_seconds'] == (9. if boundary == 'time' else 0.)
        assert coordinator.journal.budget()['evaluations'] < coordinator.limits.max_evaluations
        assert coordinator.generation_path == setup.builds[0][1]


def test_interrupted_destination_assessment_stays_charged_without_reexecution(
        worlds, tmp_path, monkeypatch):
    from binradar.gpe_evaluation import NEUTRAL

    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        native = setup.actions[0].native
        def interrupted(spec, candidate):
            if candidate.descriptor != NEUTRAL:
                raise KeyboardInterrupt
            return native(spec, candidate)
        setup.actions[0].native = interrupted
        with pytest.raises(KeyboardInterrupt):
            coordinator._prepare_destinations(setup.plan, [0, 1, 2])
        first_executions = tuple(setup.actions[0].executions)
        coordinator._restore_processes()
        assert coordinator.journal.budget()['evaluations'] == 1
        assert coordinator._prepare_destinations(setup.plan, [0, 1, 2])
        assert tuple(setup.actions[0].executions) == first_executions
        assert coordinator.generation_path == setup.builds[1][1]
        assert coordinator.journal.budget()['evaluations'] == 2
        assert coordinator.journal.get('destination_trials')['trials'][0]['evaluations'][0]['status'] == 'gap'


@pytest.mark.parametrize('pinned', ['destination', 'single', 'generation', 'manual'])
def test_pinned_or_single_setup_does_not_build_or_trial_future_destinations(
        worlds, tmp_path, monkeypatch, pinned):
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        if pinned == 'destination':
            coordinator.destination = 1
        elif pinned == 'single':
            (coordinator.preparation.workdir / 'destinations').write_text('0\n')
        elif pinned == 'generation':
            coordinator.generation_path = setup.actions[0].generation.artifact.parent
            setup.loaded[coordinator.generation_path] = setup.actions[0].generation
        elif pinned == 'manual':
            coordinator.search = {'mode': 'manual'}
        assert coordinator._prepare()
        assert coordinator.journal.get('destination_trials') is None
        assert setup.samples == [] and not any(world.executions for world in setup.actions)
        assert len(setup.builds) == (0 if pinned == 'generation' else 1)


@pytest.mark.parametrize('wrong_pc', [False, True])
def test_destination_preflight_qasan_neutral_requires_exact_original_pc(
        worlds, tmp_path, monkeypatch, wrong_pc):
    import binradar.gpe_evaluation as evaluation
    from binradar.gpe_evaluation import Evaluator, NEUTRAL, Outcome

    with automatic_destinations(worlds, tmp_path, monkeypatch, qasan=True) as setup:
        oracle = Oracle('qasan-normal', None, 'qasan-main-v2')
        monkeypatch.setattr(evaluation, 'system_oracle', lambda generation, native: oracle)
        for world in setup.actions:
            spec = next(iter(world.specs.values()))
            case = Evaluator(world.generation).system_case(spec['path'], oracle=oracle)
            world.specs[case.identity] = spec
            def native(spec, candidate, destination=world.generation.destination):
                if candidate.descriptor == NEUTRAL:
                    fault = 0x5678 if wrong_pc and destination == 0 else 0x1234
                    return {'outcome': Outcome('qasan-crash', fault)}
                return {'outcome': Outcome('qasan-normal')}
            world.native = native
        coordinator = setup.coordinator
        assert coordinator._prepare_destinations(setup.plan, [0, 1, 2])
        assert coordinator.generation_path == setup.builds[int(wrong_pc)][1]
        first = coordinator.journal.get('destination_trials')['trials'][0]['evaluations'][0]['decision']
        assert first['accepted'] is not wrong_pc
        if wrong_pc:
            assert first['gaps'] == 1
            assert all(descriptor == NEUTRAL for _, descriptor in setup.actions[0].executions)


def test_destination_admissions_are_included_in_terminal_budget(worlds, tmp_path, monkeypatch):
    import sqlite3

    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        assert coordinator._prepare_destinations(setup.plan, [0, 1, 2])
        archive = coordinator.root / 'search' / 'archive.sqlite3'
        archive.parent.mkdir()
        with sqlite3.connect(archive) as database:
            database.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
            database.execute('INSERT INTO metadata VALUES (?,?)', ('search:coordinator_admissions', '3'))
        result = coordinator._finish({'status': 'no_candidate', 'candidate': None,
                                      'reason': 'no-eligible-candidate', 'reconciled': True})
        assert result['budget']['evaluations'] == 5
        assert result['destination_trials']['selected'] == str(coordinator.generation_path)


@pytest.mark.parametrize('actual', ['fire', 'nonfire', 'zero-hit', 'count-gap', 'runtime-gap', 'trap'])
def test_qasan_preflight_keeps_full_neutral_and_independent_decision_checks(
        worlds, tmp_path, monkeypatch, actual):
    from binradar.gpe_capture import Frame, encode_capture
    from binradar.gpe_evaluation import Evaluator, NEUTRAL

    with automatic_destinations(worlds, tmp_path, monkeypatch, qasan=True) as setup:
        world = setup.actions[0]
        monkeypatch.setattr(Evaluator, '_execute_system', world.execute_system)
        captures = []

        def probe(staged, work, timeout, memory_mb, *, selection, capture, deadline):
            neutral = selection.descriptor == NEUTRAL
            captures.append(capture is not None)
            assert (capture is not None) == neutral
            branch = 0 if neutral or actual == 'nonfire' else 2 if actual == 'trap' else 1
            if neutral:
                frame = Frame(world.generation.plan, id=selection.id, branch=0, regs=(1,) + (0,) * 15)
                capture.write(encode_capture(world.generation.binding, [frame]))
            gap = None if neutral else 'gpe-runtime-error' if actual == 'runtime-gap' else 'timeout' if actual == 'trap' else None
            text = (b'' if not neutral and actual == 'zero-hit' else
                    f'[patch] [id {selection.id}] [br {branch}] [v 0]\n'.encode())
            hits = 1 if neutral or actual != 'zero-hit' else 0
            if not neutral and actual == 'count-gap':
                hits = 2
            return (None if gap else SimpleNamespace(exit_info='crash' if neutral else 'ok',
                concrete_fault_addr=0x1234 if neutral else None, patch_hit_cnt=hits), text, gap)

        closed = []
        monkeypatch.setattr('binradar.gpe_qasan.GpeQasan',
            lambda *args, execution_policy=None: SimpleNamespace(probe=probe, close=lambda: closed.append(True)))
        coordinator = setup.coordinator
        coordinator.journal.set('destination_trials', {})
        sample = coordinator._destination_sample(world.generation)
        decision = coordinator._destination_trial(world.generation,
            'if (rax == 1) goto error_handling;', sample, time.monotonic() + 10)
        assert captures == [True, False]
        assert closed == [True]
        assert decision.accepted == (actual == 'fire')
        assert decision.stop_guard == (actual == 'nonfire')
        if actual == 'fire':
            assert decision.repairs == 1 and decision.gaps == 0
        elif actual == 'trap':
            assert decision.traps == 1
            assert coordinator.journal.get('destination_trials')['trap_vetoes'][world.generation.generation_id]
        elif actual == 'zero-hit':
            assert decision.repairs == 0 and decision.target_failures == 1
        elif actual in ('count-gap', 'runtime-gap'):
            assert decision.required_gaps == 1


def test_preflight_sample_is_committed_bounded_and_does_not_wait_for_normals(native_world, tmp_path):
    generation_path, run, writer, commit = native_world
    commit(0, b'!')
    coordinator = Coordinator(tmp_path / 'sample-subject', generation=generation_path,
        concrete_run=run, system_only=True)
    generation = load_generation(generation_path, run)
    sample = coordinator._destination_sample(generation)
    assert [row['scope'] for row in sample] == ['target']
    for index in range(1, 6):
        commit(index, bytes([64 + index]))
    assert [row['scope'] for row in sample] == ['target']
    expanded = coordinator._destination_sample(generation)
    assert [row['scope'] for row in expanded] == ['target', 'normal', 'normal']


def controlled_action_searches(setup, monkeypatch, *, interrupt=None):
    """Keep real child journals/pools/search; replace only producer scheduling."""
    from taosc_llm.incremental.publication import publish

    calls, hooks = [], []
    monkeypatch.setattr('taosc_llm.no_llm.gpe.proposals',
                        lambda *args, **kwargs: iter(('if (true) goto error_handling;',)))
    monkeypatch.setattr('taosc_llm.gpe_model.propose',
                        lambda *args, **kwargs: 'if (true) goto error_handling;')
    setup.coordinator.post_reconcile_hook = lambda child, result: hooks.append(
        (child.generation.destination, child.pool.generation_id, result['candidate']))

    def run(child):
        generation = setup.loaded[child.generation_path]
        calls.append(generation.destination)
        child.root = child.output / 'runs' / 'controlled'
        child.control = child.root / 'control'
        child.preparation = Preparation(child.source, child.root)
        with Journal(child.output, child._identity(), child.limits,
                clock=lambda: setup.clock.now, wall_clock=lambda: 1000 + setup.clock.now) as journal:
            child.journal = journal
            if journal.completed:
                return journal.final_result
            child.generation = generation
            with EvidencePool(child.root / 'pool', generation, create=True) as pool:
                child.pool = pool
                pool.set_metadata('concrete_run', str(child.concrete_run))
                if not list(pool.cases()):
                    for entry in setup.actions[generation.destination].pool.cases():
                        pool.admit_cases([{'case_id': entry.case_id, 'case': entry.case,
                            'original': entry.original, 'order': entry.order,
                            'representative': entry.representative}])
                        pool.begin(entry.case_id)
                        recording = setup.actions[generation.destination].pool.load_recording(entry.evidence_id)
                        pool.finish(entry.case_id, state='usable', reason=None,
                                    neutral=entry.neutral, recording=recording)
                epoch = pool.epoch(journal.current_epoch) if journal.current_epoch else pool.seal()
                if journal.current_epoch is None:
                    journal.transition_epoch(epoch.epoch_id)
                journal.checkpoint({'final_epoch': epoch.epoch_id,
                    'closure': {'gaps': {}, 'exclusions': 0}})
                with CoordinatedSession(pool, epoch_id=epoch.epoch_id, output=child.root / 'search',
                        cache_dir=child.root / 'cache') as session:
                    session.configure({'deadline': time.monotonic() + 5, 'kind': 'search',
                                       'max_evaluations': child.limits.max_evaluations},
                                      lambda *_: None, lambda: False)
                    result = session.search(**child.search, timeout=5,
                                            max_evaluations=child.limits.max_evaluations)
                    child.status = {'evaluations': session.archive.state('coordinator_admissions', 0)}
                    report = session.incumbent
                    result['candidate'] = publish(session, report) if report else None
                if interrupt is not None:
                    interrupt(child)
                setup.clock.now += 1
                return child._finish({**result, 'reconciled': True})
    monkeypatch.setattr(Coordinator, 'run', run)
    return calls, hooks


@pytest.mark.parametrize('mode', ['no-llm', 'llm'])
@pytest.mark.parametrize('failure', ['target-crash', 'other-crash', 'outcome-gap'])
def test_synthesized_only_action_failure_retries_fresh_action_with_shared_budget(
        worlds, tmp_path, monkeypatch, mode, failure):
    from binradar.gpe_evaluation import NEUTRAL, Outcome
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        original = setup.actions[0].native
        if failure != 'target-crash':
            setup.actions[0].native = lambda spec, candidate: (original(spec, candidate)
                if candidate.descriptor == NEUTRAL else
                {'outcome': None if failure == 'outcome-gap' else Outcome('signal', 6)})
        coordinator.search.update(mode=mode, fixed_first=False, provider_env='unused-provider.env')
        assert coordinator._prepare()
        assert not any(world.executions for world in setup.actions)
        calls, hooks = controlled_action_searches(setup, monkeypatch)
        result = coordinator._coordinate_destinations()
        assert calls == [0, 1]
        assert [item[0] for item in hooks] == [0, 1]
        assert result['candidate']['destination'] == 1 and result['status'] == 'evaluated'
        assert result['candidate']['generation_id'] == setup.actions[1].generation.generation_id
        assert result['candidate']['artifact']['path'] == str(setup.builds[1][1] / 'benign.brgpatched')
        assert result['concrete_run'] == result['candidate']['concrete_run'] == str(coordinator.concrete_run)
        assert result['budget']['evaluations'] == 2
        assert result['budget']['evaluations'] == sum(
            trial['result']['budget']['evaluations'] for trial in result['destination_search']['trials'])
        assert result['budget']['evaluations'] <= coordinator.limits.max_evaluations
        trials = result['destination_search']['trials']
        assert trials[0]['limits']['max_evaluations'] == coordinator.limits.max_evaluations
        assert trials[1]['limits']['max_evaluations'] == coordinator.limits.max_evaluations - 1
        assert trials[0]['limits']['collect'] == coordinator.limits.collect
        assert all(trial['limits']['end'] <= coordinator.limits.end for trial in trials)
        assert len(setup.builds) == 2  # The unused third action is never built.
        assert setup.actions[0].executions and setup.actions[1].executions
        assert not setup.actions[2].executions
        assert coordinator.processes == {}  # No second concrete or borrowed resident owner.
        assert result['verified'] is False


def test_paired_action_time_does_not_consume_later_first_arm_windows(worlds, tmp_path, monkeypatch):
    from dataclasses import replace
    from binradar.gpe_evaluation import Outcome
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        coordinator.search['fixed_first'] = False
        coordinator.limits = replace(coordinator.limits, collect=20, search=30)
        coordinator.journal.limits = coordinator.limits
        coordinator.post_reconcile_reserve = 40
        for action in setup.actions:
            action.native = lambda *_: {'outcome': Outcome('signal', 11)}
        assert coordinator._prepare()
        calls, _ = controlled_action_searches(setup, monkeypatch)
        def paired(child, result):
            setup.clock.now += 25
            return False
        coordinator.post_reconcile_hook = paired
        result = coordinator._coordinate_destinations()
        assert calls == [0, 1, 2]
        assert result['budget']['elapsed'] == 78
        assert coordinator.journal.get('paired_seconds') == 75
        assert coordinator.journal.deadline('end') == 100
        assert not result['destination_search']['limited']


def test_later_empty_actions_preserve_earlier_paired_candidate_scope(worlds, tmp_path, monkeypatch):
    from binradar.gpe_evaluation import Outcome
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        coordinator.search['fixed_first'] = False
        for action in setup.actions:
            action.native = lambda *_: {'outcome': Outcome('signal', 11)}
        assert coordinator._prepare()
        calls, _ = controlled_action_searches(setup, monkeypatch)
        finish = Coordinator._finish
        def no_first_arm_candidate(child, result, **kwargs):
            if child is not coordinator:
                result = {**result, 'candidate': None, 'status': 'no_candidate', 'reconciled': True}
            return finish(child, result, **kwargs)
        monkeypatch.setattr(Coordinator, '_finish', no_first_arm_candidate)
        def paired(child, result):
            child.paired_candidate_eligible = child.generation.destination == 0
            return False
        coordinator.post_reconcile_hook = paired
        result = coordinator._coordinate_destinations()
        assert calls == [0, 1, 2]
        assert result['destination_search']['result_index'] == 0
        assert result['generation_id'] == setup.actions[0].generation.generation_id
        assert result['candidate'] is None and result['reconciled']


def test_fixed_only_stopped_guard_does_not_build_later_actions(worlds, tmp_path, monkeypatch):
    with automatic_destinations(worlds, tmp_path, monkeypatch, normals=True) as setup:
        coordinator = setup.coordinator
        coordinator.search['fixed_only'] = True
        assert coordinator._prepare()
        calls, _ = controlled_action_searches(setup, monkeypatch)
        result = coordinator._coordinate_destinations()
        assert calls == [0] and len(setup.builds) == 1
        assert result['destination_search']['fixed_exhausted']
        assert {item['reason'] for item in result['destination_search']['not_tried']} == {'fixed-guards-exhausted'}


def test_missing_preflight_target_sample_does_not_spend_admissions_or_abort_full_search(
        worlds, tmp_path, monkeypatch):
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        monkeypatch.setattr(coordinator, '_destination_sample', lambda generation: [])
        assert coordinator._prepare()
        assert coordinator.journal.budget()['evaluations'] == 0
        assert not any(world.executions for world in setup.actions)
        # The full-search fixture supplies the now-available, independently
        # warmed target. Only this evidence can support the eventual choice.
        coordinator.search['fixed_first'] = False
        calls, _ = controlled_action_searches(setup, monkeypatch)
        result = coordinator._coordinate_destinations()
        assert calls == [0, 1] and result['candidate']['destination'] == 1
        assert result['budget']['evaluations'] == 2


def test_partial_fired_repair_with_required_outcome_gap_keeps_candidate(
        worlds, tmp_path, monkeypatch):
    from binradar.gpe_evaluation import Outcome
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        coordinator.search['fixed_first'] = False
        for action in setup.actions:
            action.admit(1, target=True)
        setup.actions[0].native = lambda spec, candidate: {
            'outcome': Outcome('normal', 128) if spec['id'] == 'system:1' else None}
        assert coordinator._prepare()
        calls, _ = controlled_action_searches(setup, monkeypatch)
        result = coordinator._coordinate_destinations()
        assert calls == [0] and result['candidate']['destination'] == 0
        first = result['destination_search']['trials'][0]
        qualification = result['candidate']['report']['qualification']
        assert qualification['accepted'] and qualification['repairs'] == 1
        assert qualification['required_gaps'] == 1 and first['result']['repaired']
        assert result['budget']['evaluations'] == 1
        assert result['coverage'] == 'partial' and result['verified'] is False
        assert len(setup.builds) == 1


def test_exhausted_synthesized_actions_retain_evaluation_without_claiming_repair(
        worlds, tmp_path, monkeypatch):
    from binradar.gpe_evaluation import Outcome
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        coordinator.search['fixed_first'] = False
        for action in setup.actions:
            action.native = lambda *_: {'outcome': Outcome('signal', 11)}
        assert coordinator._prepare()
        calls, hooks = controlled_action_searches(setup, monkeypatch)
        result = coordinator._coordinate_destinations()
        assert calls == [0, 1, 2]
        assert [item[0] for item in hooks] == [0, 1, 2]
        assert result['status'] == 'evaluated' and result['candidate']['destination'] == 2
        assert not result['candidate']['report']['qualification']['accepted']
        assert result['verified'] is False
        assert result['reason'] == 'destination-actions-exhausted'
        assert result['budget']['evaluations'] == 3
        assert all(not trial['result']['repaired'] for trial in result['destination_search']['trials'])


@pytest.mark.parametrize('later', ['partial', 'no_candidate', 'infrastructure_error'])
def test_later_failed_actions_cannot_erase_earlier_reconciled_candidate(
        worlds, tmp_path, monkeypatch, later):
    from binradar.gpe_evaluation import Outcome
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        coordinator.search['fixed_first'] = False
        for action in setup.actions:
            action.native = lambda *_: {'outcome': Outcome('signal', 11)}
        assert coordinator._prepare()
        calls, _ = controlled_action_searches(setup, monkeypatch)
        finish = Coordinator._finish
        def failed(child, result, **kwargs):
            if child is not coordinator and child.generation.destination:
                result = {**result, 'status': later, 'candidate': None,
                          'reconciled': later == 'no_candidate', 'reason': 'later-action-unavailable'}
            return finish(child, result, **kwargs)
        monkeypatch.setattr(Coordinator, '_finish', failed)
        result = coordinator._coordinate_destinations()
        assert calls == [0, 1, 2]
        assert result['candidate']['destination'] == result['destination_search']['result_index'] == 0
        assert result['reconciled'] and not result['verified']
        assert result['generation_id'] == setup.actions[0].generation.generation_id
        first = json.loads((Path(result['destination_search']['trials'][0]['output']) / 'result.json').read_bytes())
        assert result['final_epoch'] == first['final_epoch']
        assert result['candidate'] == first['candidate'] and result['closure'] == first['closure']
        assert result['budget']['evaluations'] == 3


def test_exhausted_action_allowance_keeps_evaluated_candidate_and_runs_hook(
        worlds, tmp_path, monkeypatch):
    with automatic_destinations(worlds, tmp_path, monkeypatch, maximum=1) as setup:
        coordinator = setup.coordinator
        coordinator.search['fixed_first'] = False
        assert coordinator._prepare()
        calls, hooks = controlled_action_searches(setup, monkeypatch)
        result = coordinator._coordinate_destinations()
        assert calls == [0] and result['budget']['evaluations'] == 1
        assert result['status'] == 'evaluated' and result['candidate']['destination'] == 0
        assert result['candidate']['report']['qualification']['target_failures'] == 1
        assert result['reason'] == 'destination-search-budget-exhausted'
        assert result['destination_search']['limited'] and result['verified'] is False
        assert [item[0] for item in hooks] == [0]
        assert len(setup.builds) == 1


def test_guard_independent_preflight_stop_is_not_reexecuted_during_action_search(
        worlds, tmp_path, monkeypatch):
    with automatic_destinations(worlds, tmp_path, monkeypatch, normals=True) as setup:
        coordinator = setup.coordinator
        assert coordinator._prepare()
        executions = [tuple(action.executions) for action in setup.actions]
        calls, hooks = controlled_action_searches(setup, monkeypatch)
        result = coordinator._coordinate_destinations()
        assert calls == [0, 1, 2] and result['candidate'] is None
        assert [tuple(action.executions) for action in setup.actions] == executions
        assert result['budget']['evaluations'] == 1


def test_interrupted_full_action_search_resumes_same_admission_and_cumulative_limits(
        worlds, tmp_path, monkeypatch):
    with automatic_destinations(worlds, tmp_path, monkeypatch, maximum=4) as setup:
        coordinator = setup.coordinator
        coordinator.search['fixed_first'] = False
        assert coordinator._prepare()
        stopped = []
        def interrupt(child):
            if not stopped:
                stopped.append(child.limits)
                raise KeyboardInterrupt
        calls, hooks = controlled_action_searches(setup, monkeypatch, interrupt=interrupt)
        with pytest.raises(KeyboardInterrupt):
            coordinator._coordinate_destinations()
        first_executions = tuple(setup.actions[0].executions)
        setup.clock.now += 2
        result = coordinator._coordinate_destinations()
        assert calls == [0, 0, 1]
        assert tuple(setup.actions[0].executions) == first_executions
        assert result['budget']['evaluations'] == 2
        from dataclasses import asdict
        assert result['destination_search']['trials'][0]['limits'] == asdict(stopped[0])
        assert [item[0] for item in hooks] == [0, 1]


def test_preflight_trap_remains_vetoed_by_later_search_on_same_generation(
        worlds, tmp_path, monkeypatch):
    import binradar.gpe_selection as selection
    from binradar.general_patch import compile_patch
    from taosc_llm.incremental.session import Session

    from binradar.gpe_evaluation import NEUTRAL
    guard = 'if (1 / rax == 1) goto error_handling;'
    monkeypatch.setattr(selection, 'fixed_templates', lambda *args: (guard,))
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        original = setup.actions[0].native
        setup.actions[0].native = lambda spec, candidate: (original(spec, candidate)
            if candidate.descriptor == NEUTRAL else {'value': 0, 'outcome': None, 'capture': False})
        assert coordinator._prepare_destinations(setup.plan, [0, 1, 2])
        setup.actions[0].native = original
        state = coordinator.journal.get('destination_trials')
        generation_id = setup.actions[0].generation.generation_id
        assert state['trials'][0]['evaluations'][0]['decision']['traps'] == 1
        vetoes = state['trap_vetoes'][generation_id]
        world = setup.actions[0]
        with Session(world.pool, epoch_id=world.pool.seal().epoch_id,
                output=world.root / 'seeded-search', cache_dir=world.root / 'seeded-cache') as session:
            result = session.search(mode='manual', statement=guard, timeout=5, trap_vetoes=vetoes)
            assert result['candidate'] is None
            assert session.evaluator.trap(compile_patch(guard, world.generation.plan))


def test_fixed_accepted_first_action_does_not_prebuild_later_actions(worlds, tmp_path, monkeypatch):
    from binradar.gpe_evaluation import NEUTRAL, Outcome
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        native = setup.actions[0].native
        setup.actions[0].native = lambda spec, candidate: (native(spec, candidate)
            if candidate.descriptor == NEUTRAL else {'outcome': Outcome('normal', 128)})
        assert setup.coordinator._prepare()
        assert len(setup.builds) == 1
        calls, hooks = controlled_action_searches(setup, monkeypatch)
        result = setup.coordinator._coordinate_destinations()
        assert calls == [0] and len(setup.builds) == 1
        assert [item[0] for item in hooks] == [0]
        trial = result['destination_search']['trials'][0]
        assert trial['limits']['max_evaluations'] == setup.coordinator.limits.max_evaluations - 1
        assert trial['limits']['collect'] == setup.coordinator.limits.collect
        assert result['candidate']['report']['qualification']['accepted']


@pytest.mark.parametrize('boundary', ['collect', 'evaluations'])
def test_middle_action_budget_cutoff_still_runs_paired_hook(worlds, tmp_path, monkeypatch, boundary):
    from binradar.gpe_evaluation import Outcome
    with automatic_destinations(worlds, tmp_path, monkeypatch,
            maximum=2 if boundary == 'evaluations' else 16) as setup:
        coordinator = setup.coordinator
        coordinator.search['fixed_first'] = False
        for action in setup.actions:
            action.native = lambda *_: {'outcome': Outcome('signal', 11)}
        assert coordinator._prepare()
        calls, hooks = controlled_action_searches(setup, monkeypatch)
        hook = coordinator.post_reconcile_hook
        def paired(child, result):
            hook(child, result)
            if boundary == 'collect' and child.generation.destination == 1:
                setup.clock.now = coordinator.limits.collect
        coordinator.post_reconcile_hook = paired
        result = coordinator._coordinate_destinations()
        assert calls == [0, 1] and [item[0] for item in hooks] == [0, 1]
        assert result['candidate']['destination'] == 1
        assert result['destination_search']['limited'] and len(setup.builds) == 2


def test_paired_repair_selects_same_middle_action_without_erasing_no_llm_evaluation(
        worlds, tmp_path, monkeypatch):
    from binradar.gpe_evaluation import Outcome
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        coordinator.search['fixed_first'] = False
        for action in setup.actions:
            action.native = lambda *_: {'outcome': Outcome('signal', 11)}
        assert coordinator._prepare()
        calls, _ = controlled_action_searches(setup, monkeypatch)
        coordinator.post_reconcile_hook = lambda child, result: child.generation.destination == 1
        result = coordinator._coordinate_destinations()
        assert calls == [0, 1] and len(setup.builds) == 2
        assert result['destination_search']['selected'] == 1
        assert result['candidate']['destination'] == 1
        assert not result['candidate']['report']['qualification']['accepted']
        assert not result['verified']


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
        with EvidencePool(root / 'pool', generation, concrete_run=run, create=True,
                          execution_policy=coordinator.execution_policy) as pool:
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
        clock.now = 12.5
        with pytest.raises(TimeoutError, match='search: timed out'):
            coordinator._stop_all()
        assert calls[-1] == ('search', pytest.approx(13.), False)
        assert [name for name, _, _ in calls] == ['search', 'concrete', 'resident', 'search']
        assert coordinator.cleanup_gaps == {'search': 'search: timed out'}


def test_lazy_k0_actions_keep_admitted_plan_instead_of_raw_planner_output(worlds, tmp_path, monkeypatch):
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        admitted = tmp_path / 'admitted-observation-plan.json'
        admitted.write_text('{"k0_fallback": true}')
        coordinator.journal.set('plan_admission', {'path': str(admitted),
            'k0_fallback': True, 'scope': 'SYSTEM'})
        coordinator.search['fixed_first'] = False
        plans = []
        def stage(name, argv, timeout):
            if '--observation-plan' in argv:
                plans.append(Path(argv[argv.index('--observation-plan') + 1]))
            return setup.stage(name, argv, timeout)
        monkeypatch.setattr(coordinator, '_stage', stage)
        assert coordinator._prepare()
        calls, _ = controlled_action_searches(setup, monkeypatch)
        result = coordinator._coordinate_destinations()
        assert calls == [0, 1]
        assert plans == [admitted, admitted]
        assert result['destination_search']['selected'] == 1
        assert coordinator.journal.get('plan_binding')['path'] == str(admitted)


def test_historical_selected_action_keeps_frozen_order_on_resume(worlds, tmp_path, monkeypatch):
    with automatic_destinations(worlds, tmp_path, monkeypatch) as setup:
        coordinator = setup.coordinator
        coordinator.search['fixed_first'] = False
        assert coordinator._prepare()
        coordinator.journal.set('prepared_actions', None)
        (coordinator.preparation.workdir / 'destinations').write_text('1\n0\n2\n')
        with pytest.raises(ValueError, match='action order changed'):
            coordinator._prepare()


class _CleanupProcess:
    def __init__(self, error=None, *, fail_poll=False):
        self.error, self.fail_poll = error, fail_poll
        self.stopped = False
        self.calls = []

    def poll(self):
        if self.error is not None and self.fail_poll:
            raise self.error
        return 0 if self.stopped else None

    def stop(self, deadline, cooperative=True):
        self.calls.append((deadline, cooperative))
        if self.error is not None:
            raise self.error
        self.stopped = True
        return 0


def _cleanup_subject(tmp_path, processes, *, result=None, primary=None):
    source = tmp_path / 'benign-init'
    source.mkdir()
    outcome = result or {'status': 'no_candidate', 'candidate': None,
                         'reason': 'benign-empty-scope', 'reconciled': True}

    class LocalSubject(Coordinator):
        def _restore_processes(self):
            self.processes.update(processes)

        def _prepare(self):
            if primary is not None:
                raise primary
            self.journal.set('destination_trials', {})
            return True

        def _coordinate_destinations(self):
            return self._finish(outcome)

    return LocalSubject(tmp_path / 'subject', source=source, system_only=True,
        limits=Limits(end=6, collect=3, search=4, drain=.5, cleanup=.5))


def test_successful_final_cleanup_keeps_terminal_journal_and_result_consistent(tmp_path):
    concrete, resident = _CleanupProcess(), _CleanupProcess()
    coordinator = _cleanup_subject(tmp_path, {'concrete': concrete, 'resident': resident})
    result = coordinator.run()
    assert result['status'] == 'no_candidate' and result['cleanup_gaps'] == {}
    assert concrete.stopped and resident.stopped
    assert concrete.calls == resident.calls
    assert result['verified'] is False and result['verification'] == 'not_run'
    with Journal(coordinator.output, coordinator._identity(), coordinator.limits) as journal:
        assert journal.final_result['status'] == result['status']
        assert sum(event['event'] == 'completed' for event in journal.events()) == 1


@pytest.mark.parametrize('fail_poll', [False, True])
@pytest.mark.parametrize('status', ['evaluated', 'partial'])
def test_late_ownership_failure_preserves_durable_outcome_and_diagnostics(
        tmp_path, fail_poll, status):
    from taosc_llm.incremental.producers import ProcessOwnershipError
    error = ProcessOwnershipError('benign owner: descendants survived cleanup')
    concrete = _CleanupProcess(error, fail_poll=fail_poll)
    resident = _CleanupProcess()
    candidate = {'coverage': 'partial', 'candidate': {'id': 'benign-candidate'}}
    outcome = {'status': status, 'candidate': candidate if status == 'evaluated' else None,
               'reason': 'benign-reconciled' if status == 'evaluated' else 'benign-deadline',
               'reconciled': status == 'evaluated'}
    coordinator = _cleanup_subject(tmp_path, {'concrete': concrete, 'resident': resident},
                                   result=outcome)
    with pytest.raises(ProcessOwnershipError) as caught:
        coordinator.run()
    assert caught.value is error and resident.stopped
    result = json.loads((coordinator.output / 'result.json').read_text())
    assert result['status'] == status and result['candidate'] == outcome['candidate']
    assert result['reason'] == outcome['reason'] and result['coverage'] == 'partial'
    assert result['cleanup_gaps'] == {'concrete': str(error)}
    assert result['verified'] is False and result['verification'] == 'not_run'
    with Journal(coordinator.output, coordinator._identity(), coordinator.limits) as journal:
        terminal = journal.final_result
        events = journal.events()
        assert terminal['status'] == status and terminal['cleanup_gaps'] == {}
        assert sum(event['event'] == 'completed' for event in events) == 1
        coordinator.journal = journal
        assert coordinator._finish({'status': 'infrastructure_error'}) == result
        assert journal.final_result == terminal and journal.events() == events
    resumed = Coordinator(coordinator.output, source=coordinator.source, system_only=True,
                          limits=coordinator.limits).run()
    assert resumed == result


@pytest.mark.parametrize('fail_poll', [False, True])
def test_primary_infrastructure_failure_remains_primary_when_cleanup_fails(tmp_path, fail_poll):
    from taosc_llm.incremental.producers import ProcessOwnershipError
    primary = ValueError('benign preparation unavailable')
    cleanup = ProcessOwnershipError('benign owner identity unavailable')
    concrete = _CleanupProcess(cleanup, fail_poll=fail_poll)
    resident = _CleanupProcess()
    coordinator = _cleanup_subject(tmp_path, {'concrete': concrete, 'resident': resident},
                                   primary=primary)
    with pytest.raises(ValueError) as caught:
        coordinator.run()
    assert caught.value is primary and caught.value.__cause__ is cleanup
    assert resident.stopped
    result = json.loads((coordinator.output / 'result.json').read_text())
    assert result['status'] == 'infrastructure_error' and result['candidate'] is None
    assert result['reason'] == str(primary) and result['error_type'] == 'ValueError'
    assert result['cleanup_gaps'] == {'concrete': str(cleanup)}
    with Journal(coordinator.output, coordinator._identity(), coordinator.limits) as journal:
        assert journal.final_result['reason'] == str(primary)
        assert sum(event['event'] == 'completed' for event in journal.events()) == 1


def test_unsettled_search_cleanup_failure_cannot_commit_a_terminal_result(tmp_path):
    from taosc_llm.incremental.producers import ProcessOwnershipError
    primary = ValueError('benign preparation unavailable')
    ownership = ProcessOwnershipError('benign publisher ownership unresolved')
    search = _CleanupProcess(ownership)
    concrete = _CleanupProcess()
    coordinator = _cleanup_subject(tmp_path, {'search': search, 'concrete': concrete},
                                   primary=primary)
    with pytest.raises(ValueError) as caught:
        coordinator.run()
    assert caught.value is primary and caught.value.__cause__ is ownership
    assert concrete.stopped
    assert not (coordinator.output / 'result.json').exists()
    with Journal(coordinator.output, coordinator._identity(), coordinator.limits) as journal:
        assert not journal.completed and journal.final_result is None
    assert coordinator.cleanup_gaps == {'search': str(ownership)}


def test_late_search_timeout_cannot_hide_another_active_ownership_failure(tmp_path):
    from taosc_llm.incremental.producers import ProcessOwnershipError
    ownership = ProcessOwnershipError('benign concrete ownership lost')
    timeout = TimeoutError('benign search still draining')
    search = _CleanupProcess(timeout)
    concrete = _CleanupProcess(ownership)
    resident = _CleanupProcess()
    coordinator = _cleanup_subject(tmp_path, {'search': search, 'concrete': concrete,
                                             'resident': resident})
    with pytest.raises(TimeoutError) as caught:
        coordinator.run()
    assert caught.value is timeout and resident.stopped
    assert any(str(ownership) in note for note in timeout.__notes__)
    result = json.loads((coordinator.output / 'result.json').read_text())
    assert result['status'] == 'no_candidate'
    assert result['cleanup_gaps'] == {'search': 'benign search still draining',
                                      'concrete': str(ownership)}
    assert search.calls == concrete.calls == resident.calls


def test_late_cleanup_interrupt_preserves_terminal_result_and_drains_other_owners(tmp_path):
    concrete = _CleanupProcess(KeyboardInterrupt())
    resident = _CleanupProcess()
    coordinator = _cleanup_subject(tmp_path, {'concrete': concrete, 'resident': resident})
    with pytest.raises(KeyboardInterrupt):
        coordinator.run()
    assert resident.stopped
    result = json.loads((coordinator.output / 'result.json').read_text())
    assert result['status'] == 'no_candidate' and result['verified'] is False
    assert result['cleanup_gaps'] == {'concrete': 'interrupted-during-cleanup',
                                      'coordinator': 'interrupted-during-cleanup'}
    with Journal(coordinator.output, coordinator._identity(), coordinator.limits) as journal:
        assert journal.completed and not journal.get('interrupted', False)


def test_late_cleanup_timeout_is_exposed_without_replacing_completed_status(tmp_path):
    search = _CleanupProcess(TimeoutError('benign search still draining'))
    concrete = _CleanupProcess()
    coordinator = _cleanup_subject(tmp_path, {'search': search, 'concrete': concrete})
    result = coordinator.run()
    assert result['status'] == 'no_candidate' and concrete.stopped
    assert result['cleanup_gaps'] == {'search': 'benign search still draining'}
    assert json.loads((coordinator.output / 'result.json').read_text()) == result
    assert len(search.calls) == len(concrete.calls) == 1


def test_initial_publisher_stop_and_final_sweep_share_one_deadline(world, resident, monkeypatch):
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        failure = TimeoutError('benign publisher still draining')

        class ExpiringPublisher(_CleanupProcess):
            def stop(self, deadline, cooperative=True):
                clock.now = deadline
                return super().stop(deadline, cooperative=cooperative)

        search, concrete = ExpiringPublisher(failure), _CleanupProcess()
        coordinator.processes.update(search=search, concrete=concrete)
        with pytest.raises(TimeoutError) as caught:
            coordinator._finish({'status': 'partial', 'candidate': None,
                'reason': 'benign-deadline', 'reconciled': False})
        assert caught.value is failure and not coordinator.journal.completed
        with pytest.raises(TimeoutError) as caught:
            coordinator._stop_all()
        assert caught.value is failure and concrete.stopped
        assert search.calls == [(1., True), (1., False)]
        assert concrete.calls == [(1., False)]
        assert coordinator.cleanup_gaps == {'search': str(failure)}


def test_status_failure_still_forces_stop_and_keeps_first_error(tmp_path):
    status_error = RuntimeError('benign guardian status unavailable')
    stop_error = OSError('benign stop channel unavailable')

    class FailedStatus(_CleanupProcess):
        def poll(self):
            raise status_error

    concrete, resident = FailedStatus(stop_error), _CleanupProcess()
    coordinator = _cleanup_subject(tmp_path, {'concrete': concrete, 'resident': resident})
    with pytest.raises(RuntimeError) as caught:
        coordinator.run()
    assert caught.value is status_error and resident.stopped
    assert len(concrete.calls) == 1 and concrete.calls[0][1] is False
    assert any(str(stop_error) in note for note in status_error.__notes__)
    result = json.loads((coordinator.output / 'result.json').read_text())
    assert result['status'] == 'no_candidate'
    assert result['cleanup_gaps'] == {'concrete': str(status_error)}


def test_resume_recovers_other_owners_before_stale_publisher_cleanup_fails(world, resident, monkeypatch):
    with controlled_coordinator(world, resident, monkeypatch) as (coordinator, clock):
        failure = TimeoutError('benign old publisher still draining')
        search = _CleanupProcess(failure)
        concrete, native_resident = _CleanupProcess(), _CleanupProcess()
        owners = {'search': search, 'concrete': concrete, 'resident': native_resident}
        coordinator.journal.set('processes', {name: {'name': name} for name in owners})
        monkeypatch.setattr(OwnedProcess, 'completed_status', lambda record: None)
        monkeypatch.setattr(OwnedProcess, 'attach', lambda record: owners[record['name']])
        with pytest.raises(TimeoutError) as caught:
            coordinator._restore_processes()
        assert caught.value is failure and coordinator.processes == owners
        clock.now = 1.
        with pytest.raises(TimeoutError) as caught:
            coordinator._stop_all()
        assert caught.value is failure and concrete.stopped and native_resident.stopped
        assert concrete.calls == native_resident.calls == [(2., True)]
        assert coordinator.cleanup_gaps == {'search': str(failure)}
