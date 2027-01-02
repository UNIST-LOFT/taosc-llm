"""Session policies over real D pools and authenticated, benign synthetic BRGC.

The inert artifact is never executed. Only the native execution boundary is
replaced; selection, descriptor interpretation, evidence authentication, epoch
caches, qualification, archive selection and publication remain real.
"""
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

import pytest

from binradar.general_patch import Plan, compile_patch
from binradar.gpe_capture import (
    Frame, decode_program, encode_binding, encode_capture, encode_manifest,
    evaluate_program,
)
from binradar.gpe_evaluation import BranchLog, Evaluator, NATIVE_POLICY, Outcome, Oracle
from binradar.gpe_generation import Generation, _capture_binding, _plan_fields
from taosc_llm.incremental.evaluation import _digest
from taosc_llm.incremental.publication import publish, validate_publication
from taosc_llm.incremental.session import Session, fixed_trials
from taosc_llm.incremental.store import EvidencePool


def statement(expression):
    return f'if ({expression}) goto error_handling;'


@pytest.fixture
def worlds(tmp_path, monkeypatch):
    """Create independent action generations with controllable native replies."""
    stack = ExitStack()
    by_generation = {}
    execute_system = Evaluator._execute_system

    def execute(engine, case, candidate, *, capture=True):
        world = by_generation[engine.generation.generation_id]
        spec = world.specs[case.identity]
        world.executions.append((spec['id'], candidate.descriptor))
        options = world.native(spec, candidate)
        frame = Frame(engine.generation.plan, id=candidate.id,
                      iteration=candidate.iteration,
                      regs=(options.get('value', spec['value']),) + (0,) * 15,
                      observations=spec['observations'], observation_status=spec['observation_status'])
        branch = evaluate_program(decode_program(candidate.descriptor, engine.generation.plan), frame)
        frame = replace(frame, branch=branch)
        recording = engine.recording(case, candidate,
            capture=(encode_capture(engine.binding, [frame])
                     if options.get('capture', True) else None),
            branch_log=BranchLog(candidate, (branch,), options.get('log_complete', True)),
            completed=options.get('completed', True),
            outcome=options.get('outcome', Outcome('normal', 128)))
        return replace(engine.compare(case, candidate, recording), source='executed')

    monkeypatch.setattr(Evaluator, '_execute_system', execute)

    def create(*, destination=0, environment=0, qasan=False, plan=None, observation_slots=()):
        root = tmp_path / f'world-{len(by_generation)}'
        directory = root / 'generation'
        directory.mkdir(parents=True)
        inputs = root / 'inputs'
        inputs.mkdir()
        artifact = directory / 'benign.brgpatched'
        artifact.write_bytes(f'inert action identity {destination}'.encode())
        plan = plan or Plan()
        observation = {'plan_sha256': '0' * 64}
        providers = {'allocator': None, 'quarantine_bytes': 0}
        binding = _capture_binding(plan, 0x1000, destination, observation, providers, 'e' * 64)
        runtime = directory / 'gpe-runtime.brgm'
        runtime.write_bytes(encode_manifest(binding))
        manifest = {
            'schema_version': 1, 'gpe_version': 1, 'brgc_version': 1, 'selector_version': 1,
            'artifact': artifact.name, 'runtime_manifest': runtime.name,
            'files': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (artifact, runtime)},
            'run': {'run_id': f'benign-source-{environment}', 'identity': {'invocation': ['@@'],
                    'original_sha256': '1' * 64}, 'execution': None},
            'site': {'address': 0x1000}, 'destination': destination,
            'plan': json.loads(json.dumps(_plan_fields(plan))),
            'observation': observation, 'providers': providers,
            'execution_sha256': 'e' * 64, 'brgc_binding': encode_binding(binding).hex(),
            'policy': NATIVE_POLICY, 'verified': False,
        }
        if qasan:
            manifest['qasan_system'] = {'source': str(root), 'engine': 'a' * 64, 'runtime': 'b' * 64}
        manifest['generation_id'] = _digest(manifest)
        (directory / 'generation.json').write_text(json.dumps(manifest))
        generation = Generation(manifest['generation_id'], artifact, plan, destination, binding, manifest,
                                observation_slots=observation_slots)
        pool = stack.enter_context(EvidencePool(root / 'pool', generation, create=True))
        world = SimpleNamespace(root=root, inputs=inputs, pool=pool, generation=generation,
                                specs={}, executions=[], native=lambda spec, candidate: {},
                                execute_system=execute_system)
        by_generation[generation.generation_id] = world

        def admit(value=1, *, target=False, representative=False, observations=None, observation_status=None):
            number = len(world.specs) + 1
            path = inputs / f'input-{number}'
            # Distinct contents keep repeated scalar observations distinct cases.
            path.write_text(json.dumps({'value': value, 'serial': number}))
            oracle = Oracle('qasan-normal', None, 'qasan-main-v2') if qasan else Oracle('normal', 128)
            case = pool.evaluator.system_case(path, oracle=oracle)
            case_id = f'system:{number}'
            values = (0,) * plan.observation_count if observations is None else observations
            statuses = (0,) * plan.observation_count if observation_status is None else observation_status
            world.specs[case.identity] = {'id': case_id, 'value': value, 'target': target,
                                         'path': path, 'observations': values, 'observation_status': statuses}
            pool.admit_cases([{'case_id': case_id, 'case': case,
                'original': {'classification': 'target_crash' if target else 'normal'},
                'order': number, 'representative': representative}])
            pool.begin(case_id)
            neutral = pool.evaluator.selection(statement('false'), id=0)
            frame = Frame(plan, regs=(value,) + (0,) * 15,
                          observations=values, observation_status=statuses)
            if qasan:
                outcome = Outcome('qasan-crash', 0x1234) if target else Outcome('qasan-normal')
            else:
                outcome = Outcome('signal', 11) if target else Outcome('normal', 128)
            recording = pool.evaluator.recording(case, neutral,
                capture=encode_capture(binding, [frame]),
                branch_log=BranchLog(neutral, (0,), True), completed=True, outcome=outcome)
            pool.finish(case_id, state='usable', reason=None,
                neutral={'alignment': 'crash-outcome-only' if target else 'normal',
                         'outcome': {'kind': outcome.kind, 'value': outcome.value},
                         'branch_count': 1}, recording=recording)
            return case_id

        def session(*, epoch_id=None, output=None, cache_dir=None, **kwargs):
            epoch_id = epoch_id or pool.seal().epoch_id
            return stack.enter_context(Session(pool, epoch_id=epoch_id,
                output=output or root / 'output', cache_dir=cache_dir or root / 'cache', **kwargs))

        world.admit, world.session = admit, session
        return world

    yield create
    stack.close()


def offer(monkeypatch, *guards):
    """Supply valid frozen proposals without depending on a site's template inventory."""
    monkeypatch.setattr('taosc_llm.incremental.session.fixed_templates',
                        lambda weakness, generation: tuple(guards))


def assert_unpublished(session):
    assert not any((session.output / name).exists()
                   for name in ('candidate.json', 'candidate.brgm', 'selector.json'))


@pytest.mark.parametrize(('outcome', 'fault', 'expected'), [
    ({'kind': 'qasan-crash', 'value': 0x1234}, 0x1234, 'target'),
    ({'kind': 'qasan-crash', 'value': 0x5678}, 0x1234, 'other-crash'),
    ({'kind': 'qasan-crash', 'value': None}, 0x1234, None),
    ({'kind': 'qasan-crash', 'value': 0x1234}, None, None),
    ({'kind': 'qasan-normal', 'value': None}, 0x1234, 'normal'),
])
def test_qasan_session_outcomes_use_original_exact_fault_not_native_signal(worlds, outcome, fault, expected):
    world = worlds(qasan=True)
    world.admit(1, target=True, representative=True)
    world.pool.set_metadata('concrete_target_fault', fault)
    session = world.session()
    case = session.cases[0]
    raw = {'verdict': 'fail', 'outcome': outcome}
    assert session._outcome(case, raw) == expected
    assert session._outcome(case, {**raw, 'verdict': 'unavailable'}) is None
    assert session._outcome(replace(case, gap='neutral-identity-drift'), raw) is None


def test_qasan_normal_firing_is_rejected_by_fixed_qualification(worlds):
    world = worlds(qasan=True)
    world.admit(1, target=True, representative=True)
    normal = world.admit(2)
    world.pool.set_metadata('concrete_target_fault', 0x1234)
    world.native = lambda *_: {'outcome': Outcome('qasan-normal')}
    session = world.session()
    report = session.evaluate(statement('true'), origin='fixed')
    control = next(row for row in report.rows if row.id == normal)
    assert control.outcome == 'normal' and control.fired
    assert report.qualification['stop_guard'] and not report.qualification['accepted']
    assert report.qualification['normal_activations'] == 1 and session.incumbent is None


def test_fixed_qasan_trial_uses_decisions_but_manual_proposal_keeps_full_capture(worlds, monkeypatch):
    guard = statement('rax == 1')
    offer(monkeypatch, guard)
    world = worlds(qasan=True)
    target = world.admit(1, target=True, representative=True)
    normal = world.admit(2)
    world.pool.set_metadata('concrete_target_fault', 0x1234)
    monkeypatch.setattr(Evaluator, '_execute_system', world.execute_system)
    captures = []

    def probe(staged, work, timeout, memory_mb, *, selection, capture, deadline):
        value = json.loads(staged.read_text())['value']
        assert value == 1  # The fully authenticated neutral control stays reusable.
        captures.append(capture is not None)
        if capture is not None:
            frame = Frame(world.generation.plan, id=selection.id, branch=1, regs=(value,) + (0,) * 15)
            capture.write(encode_capture(world.generation.binding, [frame]))
        return (SimpleNamespace(exit_info='ok', concrete_fault_addr=None, patch_hit_cnt=1),
                f'[patch] [id {selection.id}] [br 1] [v 0]\n'.encode(), None)

    monkeypatch.setattr('binradar.gpe_qasan.GpeQasan', lambda *args, execution_policy=None: SimpleNamespace(probe=probe, close=lambda: None))
    session = world.session()
    selected, report, _ = fixed_trials([session], 'synthetic')
    assert selected is session and report.qualification['accepted']
    assert [(row.id, row.outcome, row.hits, row.fired) for row in report.rows] == [
        (target, 'normal', 1, True), (normal, 'normal', 1, False)]
    assert captures == [False]
    manual = session.evaluate(guard)
    assert manual.qualification['accepted'] and captures == [False, True]
    raw = session.evaluator.report(report.evaluation_id)
    reference = raw['cases'][0]['recording_ref']
    capture = session.evaluator._cache.db.execute('SELECT capture FROM recordings WHERE fingerprint=?',
                                                (reference['fingerprint'],)).fetchone()[0]
    assert capture is None
    # Reusable neutral controls are still authenticated, not decision-only data.
    assert world.pool.load_recording(session.cases[1].entry.evidence_id).capture is not None


def test_fixed_normal_activation_stops_same_guard_at_compatible_destination(worlds, monkeypatch):
    guard = statement('rax == 1')
    offer(monkeypatch, guard)
    first, later = worlds(), worlds(destination=1)
    first.admit(1, target=True)
    first.admit(1)
    later.admit(1, target=True)
    later.admit(2)
    a, b = first.session(), later.session()

    selected, report, trials = fixed_trials([a, b], 'synthetic')

    assert selected is report is None
    assert [trial['status'] for trial in trials] == ['evaluated', 'skipped']
    assert trials[0]['decision']['normal_activations'] == 1
    assert trials[0]['decision']['stop_guard']
    assert a.archive.reports()[0].rows[1].fired
    assert later.executions == [] and b.archive.reports() == ()


@pytest.mark.parametrize('missing_outcome', [False, True])
def test_fixed_nonempty_zero_vector_stops_even_without_outcome(worlds, monkeypatch, missing_outcome):
    guard = statement('rax == 1')
    offer(monkeypatch, guard)
    first, later = worlds(), worlds(destination=1)
    first.admit(1, target=True)
    later.admit(1, target=True)
    # Neutral prediction fires, so C must obtain this different actual vector.
    first.native = lambda spec, candidate: {
        'value': 2, 'outcome': None if missing_outcome else Outcome('normal', 128)}
    a, b = first.session(), later.session()

    selected, report, trials = fixed_trials([a, b], 'synthetic')

    row = a.archive.reports()[0].rows[0]
    assert row.hits == 1 and not row.fired and not row.trapped
    assert row.outcome == (None if missing_outcome else 'normal')
    assert trials[0]['decision']['stop_guard']
    assert [trial['status'] for trial in trials] == ['evaluated', 'skipped']
    assert selected is report is None and later.executions == []


def test_lost_outcome_with_complete_zero_vector_prevents_mixed_repair_publication(worlds, monkeypatch):
    guard = statement('rax == 1')
    offer(monkeypatch, guard)
    world, later = worlds(), worlds(destination=1)
    world.admit(1, target=True)
    missed = world.admit(1, target=True)
    later.admit(1, target=True)
    world.native = lambda spec, _: {'value': 2, 'outcome': None} if spec['id'] == missed else {}
    session = world.session()
    winner, report, trials = fixed_trials([session, later.session()], 'synthetic')
    assert winner is report is None and trials[1]['status'] == 'skipped'
    assert trials[0]['decision']['repairs'] == 1
    assert trials[0]['decision']['reason'] == 'repair_not_observed'
    assert session.archive.fixed_rejected(session.archive.reports()[0].candidate.id)
    assert missed in session.archive.counterexamples
    assert session.incumbent is None and not later.executions


def test_function_timeout_firing_blocks_fixed_action_but_remains_an_outcome_gap(worlds, monkeypatch):
    from test_incremental_store import function_entry, finish_usable
    world, later = worlds(), worlds(destination=1)
    world.admit(1, target=True)
    later.admit(1, target=True)
    control = function_entry(world.pool, world.root)
    world.pool.admit_cases([control])
    finish_usable(world.pool, control, iteration=control['case'].mutation_id)
    def timed_out(engine, cases, candidate):
        assert cases == [control['case']]
        return [engine._function_result(cases[0], {'source': 'executed', 'outcome': 'ignored',
                 'reason': 'timeout', 'prefix_fired': True, 'capture': None})]
    monkeypatch.setattr(Evaluator, 'evaluate_functions', timed_out)
    first = world.session()
    winner, report, trials = fixed_trials([first, later.session()], 'CWE-617')
    assert winner is report is None and trials[1]['status'] == 'skipped'
    assert trials[0]['decision']['normal_activations'] == 1
    assert trials[0]['decision']['required_gaps'] == 1
    row = first.archive.reports()[0].rows[-1]
    assert row.fired and row.outcome is None and row.hits is None and row.reason == 'timeout'
    assert not later.executions


def test_failed_guard_repairs_select_the_more_useful_action_for_synthesis(worlds, monkeypatch):
    from binradar.gpe_selection import Decision, preferred_destination
    offer(monkeypatch, statement('rax == 1'))
    first, later = worlds(), worlds(destination=1)
    for index in range(10):
        first.admit(1, target=True)
        later.admit(1 if index < 8 else 0, target=True)
    first.native = lambda *_: {'outcome': Outcome('signal', 11)}
    winner, report, trials = fixed_trials((first.session(), later.session()), 'synthetic')
    assert winner is report is None
    assert [row['decision']['repairs'] for row in trials] == [0, 8]
    assert preferred_destination([0, 1], ((row['destination'], Decision(**row['decision']))
                                          for row in trials)) == 1


def test_late_normal_fire_upgrades_previous_failure_and_stops_later_action(worlds, monkeypatch):
    guard = statement('rax == 1')
    offer(monkeypatch, guard)
    first, later = worlds(), worlds(destination=1)
    first.admit(1, target=True)
    first.native = lambda *_: {'outcome': Outcome('signal', 11)}
    session = first.session()
    report = session.evaluate(guard)
    assert session.archive.fixed_reason(report.candidate.id) == 'target_crash'
    first.admit(1)
    session.advance(first.pool.seal().epoch_id)
    assert session.archive.fixed_reason(report.candidate.id) == 'normal_repair_fired'
    later.admit(1, target=True)
    _, _, trials = fixed_trials([session, later.session()], 'synthetic')
    assert trials[-1]['status'] == 'skipped' and later.executions == []


def test_fixed_fired_but_crashed_does_not_stop_later_action(worlds, monkeypatch):
    offer(monkeypatch, statement('rax == 1'))
    first, later = worlds(), worlds(destination=1)
    first.admit(1, target=True)
    later.admit(1, target=True)
    first.native = lambda spec, candidate: {'outcome': Outcome('signal', 11)}
    a, b = first.session(), later.session()

    selected, report, trials = fixed_trials([a, b], 'synthetic')

    assert [trial['status'] for trial in trials] == ['evaluated', 'evaluated']
    assert not trials[0]['decision']['stop_guard']
    assert not trials[0]['decision']['accepted']
    assert a.archive.reports()[0].rows[0].fired
    assert a.archive.reports()[0].rows[0].outcome == 'target'
    assert selected is b and report.qualification['accepted']
    assert len(first.executions) == len(later.executions) == 1


@pytest.mark.parametrize('change', ['guard', 'environment'])
def test_guard_stop_does_not_conflate_other_guard_or_environment(worlds, monkeypatch, change):
    guard, other = statement('rax == 1'), statement('rax == 1 && rbx == 0')
    first = worlds()
    later = worlds(destination=1, environment=1 if change == 'environment' else 0)
    first.admit(1, target=True)
    first.admit(1)
    later.admit(1, target=True)
    later.admit(2)
    monkeypatch.setattr('taosc_llm.incremental.session.fixed_templates',
        lambda weakness, generation: ((guard, other)
            if change == 'guard' and generation.destination == 1 else (guard,)))
    a, b = first.session(), later.session()

    selected, report, trials = fixed_trials([a, b], 'synthetic')

    assert selected is b and report.qualification['accepted']
    if change == 'guard':
        assert [trial['status'] for trial in trials] == ['evaluated', 'skipped', 'evaluated']
        assert report.descriptor != compile_patch(guard, b.generation.plan)
    else:
        assert [trial['status'] for trial in trials] == ['evaluated', 'evaluated']
        assert report.descriptor == compile_patch(guard, b.generation.plan)
    assert len(later.executions) == 1


def test_no_llm_uses_frozen_stack_observations_with_zero_raw_extent(worlds):
    plan = Plan(observation_count=1)
    slots = ({'id': 0, 'kind': 'deref_chain', 'root': {'kind': 'reg', 'reg': 'rsp'},
              'offsets': [4092], 'width': 4, 'signed': False},)
    world = worlds(plan=plan, observation_slots=slots)
    world.admit(target=True, representative=True, observations=(1 << 31,))
    world.admit(target=True, observations=((1 << 31) + 31,))
    world.admit(observations=((1 << 31) - 1,))
    world.admit(observations=((1 << 31) - 2,))
    world.admit(observations=(0,), observation_status=(2,))
    session = world.session()

    result = session.search(mode='no-llm', fixed_first=False, timeout=10,
                            max_evaluations=4, max_atoms=256, beam_width=4)

    assert result['status'] == 'evaluated' and result['candidate']['verified'] is False
    validate_publication(session, result['candidate'])
    selected = session.incumbent
    assert selected.qualification['accepted'] and not selected.rejected
    assert 'obs[0]' in selected.statement and 'stack(' not in selected.statement
    program = decode_program(selected.descriptor, plan)
    for case in session.cases:
        hits = session.frames(case.id)
        assert all(hit.stack == b'' for hit in hits)
        assert [evaluate_program(program, hit) for hit in hits] == [int(case.scope == 'target')]


@pytest.mark.parametrize('old_algorithm', ['gpe-beam-atoms-v1', 'gpe-beam-atoms-v2'])
def test_scaled_search_uses_frozen_inventory_and_reopens_under_new_algorithm(worlds, old_algorithm):
    plan = Plan(observation_count=3)
    slots = (
        {'id': 0, 'kind': 'heap_meta', 'meta_op': 'obj_size',
         'root': {'kind': 'reg', 'reg': 'r12'}, 'offsets': [], 'width': 8, 'signed': False},
        {'id': 1, 'kind': 'heap_meta', 'meta_op': 'obj_remaining',
         'root': {'kind': 'reg', 'reg': 'r12'}, 'offsets': [], 'width': 8, 'signed': False},
        {'id': 2, 'kind': 'deref_chain', 'root': {'kind': 'reg', 'reg': 'rsp'},
         'offsets': [16], 'width': 4, 'signed': False},
    )
    world = worlds(plan=plan, observation_slots=slots)
    world.admit(target=True, observations=(100, 40, 6))
    world.admit(observations=(100, 48, 6))
    world.admit(observations=(100, 48, 0), observation_status=(0, 0, 2))
    session = world.session()
    guard = statement('valid(obs[2]) && valid(obs[1]) && obs[2] > obs[1] / 8')
    from taosc_llm.incremental.model import Candidate
    candidate = Candidate.create(session.pool, guard, 'no-llm')
    # Old settled IDs must not settle the reordered frontier. v1 predates
    # explicit algorithm identities in the traversal key; v2 includes one.
    old_settings = [session.epoch_id, 'no-llm', None, False, 16, 2]
    old_sweep = _digest(old_settings + ([old_algorithm] if old_algorithm.endswith('v2') else []))
    with session.archive._db:
        session.archive._db.execute('INSERT INTO proposal_traversal VALUES (?,?,?)',
                                   (old_sweep, 'no-llm', candidate.id))
    session.evaluate(statement('false'), origin='manual')
    session.archive.set_state('spent_seconds', 3.0)
    session.archive.set_state('search_policy', {'algorithm': old_algorithm})
    executions = list(world.executions)
    session.close()
    session = world.session()
    blocked = session.search(mode='no-llm', fixed_first=False, max_atoms=16,
                             beam_width=2, max_evaluations=1, timeout=10)
    assert blocked['reason'] == 'cumulative evaluation limit reached'
    assert blocked['evaluations'] == 1 and world.executions == executions
    assert blocked['spent_seconds'] >= 3.0
    spent = blocked['spent_seconds']
    blocked_time = session.search(mode='no-llm', fixed_first=False, max_atoms=16,
                                  beam_width=2, max_evaluations=2, timeout=2)
    assert blocked_time['reason'] == 'search admission deadline reached'
    assert blocked_time['evaluations'] == 1 and world.executions == executions
    result = session.search(mode='no-llm', fixed_first=False, max_atoms=16,
                            beam_width=2, max_evaluations=2, timeout=10)
    assert result['status'] == 'evaluated' and result['evaluations'] == 2
    assert result['spent_seconds'] >= spent
    assert result['search_policy']['algorithm'] != old_algorithm
    assert session.incumbent.descriptor == compile_patch(guard, plan)
    assert session.incumbent.qualification['accepted']
    validate_publication(session, result['candidate'])
    executions = list(world.executions)
    spent = result['spent_seconds']
    session.close()
    resumed = world.session()
    again = resumed.search(mode='no-llm', fixed_first=False, max_atoms=16,
                           beam_width=2, max_evaluations=3, timeout=10)
    assert again['reason'] == 'observed-epoch-optimum'
    assert again['evaluations'] == 2 and world.executions == executions
    assert again['spent_seconds'] >= spent
    assert again['search_policy']['algorithm'] == result['search_policy']['algorithm']
    validate_publication(resumed, again['candidate'])


def test_all_fixed_failures_still_allow_real_no_llm_refinement_and_publication(worlds):
    first, later = worlds(), worlds(destination=1)
    for world in (first, later):
        world.admit(7, target=True)
        world.admit(0)
    a, b = first.session(), later.session()
    selected, report, trials = fixed_trials([a, b], 'CWE-617')
    assert selected is report is None
    assert [trial['status'] for trial in trials] == ['evaluated', 'skipped']

    result = a.search(mode='no-llm', weakness='CWE-617', max_evaluations=8,
                      timeout=30, max_atoms=24, beam_width=3)

    assert result['status'] == 'evaluated'
    record = result['candidate']
    validate_publication(a, record)
    assert record['candidate']['origin'] == 'no-llm'
    assert record['verified'] is False
    refined = a.incumbent
    assert refined.descriptor not in {compile_patch(statement(value), a.generation.plan)
                                      for value in ('true', 'false')}
    for case in a.cases:
        branches = [evaluate_program(decode_program(refined.descriptor, a.generation.plan), frame)
                    for frame in a.frames(case.id)]
        assert branches == [int(case.scope == 'target')]
    assert refined.qualification['accepted']
    assert any(report.candidate.origin == 'fixed' and not report.qualification['accepted']
               for report in a.archive.reports())
    assert later.executions == []


@pytest.mark.parametrize('separate_trials', [False, True])
def test_fixed_exception_settles_as_gap_and_does_not_replay_on_fallback(worlds, monkeypatch, separate_trials):
    world = worlds()
    world.admit(1, target=True)
    world.admit(2)
    session = world.session()
    fixed = compile_patch(statement('true'), world.generation.plan)
    def native(_, candidate):
        if candidate.descriptor == fixed:
            raise OSError('fixed execution unavailable')
        return {}
    world.native = native
    settled_attempts = None
    if separate_trials:
        _, _, trials = fixed_trials([session], 'CWE-617')
        assert trials[0]['status'] == 'gap'
        assert session.archive.state('pending') is None
        settled_attempts = tuple(item for item in world.executions if item[1] == fixed)
    monkeypatch.setattr('taosc_llm.no_llm.gpe.proposals', lambda *a, **kw: iter([statement('rax == 1')]))
    result = session.search(weakness='CWE-617', fixed_first=not separate_trials, max_evaluations=3)
    if not separate_trials:
        assert result['trials'][0]['status'] == 'gap'
    assert result['candidate']['candidate']['origin'] == 'no-llm'
    assert session.archive.state('pending') is None
    attempts = tuple(item for item in world.executions if item[1] == fixed)
    assert attempts
    if settled_attempts is not None:
        assert attempts == settled_attempts
    session.search(weakness='CWE-617', fixed_first=not separate_trials,
                   max_evaluations=3, publish_result=False)
    assert tuple(item for item in world.executions if item[1] == fixed) == attempts


@pytest.mark.parametrize('mode', ['no-llm', 'llm'])
def test_observed_optimum_stops_on_pinned_members_and_keeps_partial_coverage(worlds, mode):
    world = worlds()
    world.admit(1, target=True)
    world.admit(2)
    for number, reason in enumerate(('original-other-crash', 'unstarted-at-cutoff', 'pending'), 1):
        path = world.inputs / f'excluded-{number}'
        path.write_text(reason)
        case_id = 'system:' + reason
        world.pool.admit_cases([{'case_id': case_id, 'case': world.pool.evaluator.system_case(path),
            'original': {'classification': 'other_crash' if number == 1 else 'normal'},
            'order': 10 + number, 'representative': False}])
        if number == 1:
            world.pool.begin(case_id)
            world.pool.finish(case_id, state='unavailable', reason=reason, recording=None, neutral=None)
        if number == 2:
            world.pool.cutoff_pending()
    session = world.session()
    known = session.evaluate(statement('rax == 1'))
    result = session.search(mode=mode)
    assert result['reason'] == 'observed-epoch-optimum' and result['evaluations'] == 1
    assert result['candidate']['evaluation_id'] == known.evaluation_id
    assert result['candidate']['coverage'] == 'partial'
    assert {item['reason'] for item in result['candidate']['report']['exclusions']} == {
        'original-other-crash', 'unstarted-at-cutoff', 'pending'}
    assert not session._objective_floor(replace(known, rows=()))
    assert not session._objective_floor(replace(known, rows=(known.rows[0], replace(known.rows[1], outcome=None))))


@pytest.mark.parametrize('mode', ['no-llm', 'llm'])
@pytest.mark.parametrize('separate_trials', [False, True])
@pytest.mark.parametrize('normal_controls', [0, 1])
def test_qualified_fixed_gap_settles_without_fallback_or_optimum_claim(
        worlds, monkeypatch, mode, separate_trials, normal_controls):
    guard = statement('rax == 1' if normal_controls else 'true')
    offer(monkeypatch, guard)
    world = worlds()
    world.admit(1, target=True, representative=True)
    missing = world.admit(1, target=True)
    if normal_controls:
        world.admit(2)
    world.native = lambda spec, candidate: ({'completed': False, 'outcome': None,
        'capture': False, 'log_complete': False} if spec['id'] == missing else {})
    session = world.session()
    if separate_trials:
        winner, report, _ = fixed_trials([session], 'synthetic')
        assert winner is session and report.qualification['accepted']
        assert not session._objective_floor(report)
        session.close()
        session = world.session()
    monkeypatch.setattr(session, 'samples', lambda: pytest.fail('qualified fixed trial started beam search'))
    monkeypatch.setattr('taosc_llm.gpe_model.propose',
                        lambda *a, **kw: pytest.fail('qualified fixed trial called provider'))

    result = session.search(mode=mode, weakness='synthetic', fixed_first=not separate_trials)

    assert result['reason'] == 'fixed-qualified' and result['operation_settled']
    assert result['status'] == 'evaluated' and result['verified'] is False
    assert result['evaluations'] == 1
    assert result['candidate']['coverage'] == 'partial'
    assert result['candidate']['candidate']['origin'] == 'fixed'
    retained = session.incumbent
    assert retained.qualification['accepted'] and not session._objective_floor(retained)
    gap = next(row for row in retained.rows if row.id == missing)
    assert gap.outcome is None and gap.hits is None
    validate_publication(session, result['candidate'])


@pytest.mark.parametrize('mode', ['no-llm', 'llm'])
def test_fixed_gap_without_observed_repair_declines_and_runs_fallback(worlds, monkeypatch, mode):
    offer(monkeypatch, statement('rax == 1'))
    world = worlds()
    world.admit(1, target=True)
    world.native = lambda *_: {'completed': False, 'outcome': None,
                              'capture': False, 'log_complete': False}
    session = world.session()
    calls = []

    def fallback(*args, **kwargs):
        calls.append(mode)
        return iter(()) if mode == 'no-llm' else None

    monkeypatch.setattr('taosc_llm.no_llm.gpe.proposals', fallback)
    monkeypatch.setattr('taosc_llm.gpe_model.propose', fallback)

    result = session.search(mode=mode, weakness='synthetic', provider_env=world.root / 'unused.env')

    assert calls == [mode]
    assert not result['trials'][0]['decision']['accepted']
    assert result['reason'] == ('exhausted' if mode == 'no-llm' else 'abstained')
    assert result['candidate'] is None and result['verified'] is False


def test_separate_qualified_fixed_trial_settles_despite_tied_nonfixed_incumbent(worlds, monkeypatch):
    guard = statement('rax == 1 && rbx == 0')
    offer(monkeypatch, guard)
    world = worlds()
    world.admit(1, target=True)
    missing = world.admit(1, target=True)
    world.native = lambda spec, candidate: ({'completed': False, 'outcome': None,
        'capture': False, 'log_complete': False} if spec['id'] == missing else {})
    session = world.session()
    manual = session.evaluate(statement('rax == 1'))
    winner, fixed, _ = fixed_trials([session], 'synthetic')
    assert winner is session and fixed.qualification['accepted']
    assert session.incumbent.candidate.id == manual.candidate.id
    session.close()
    session = world.session()

    result = session.search(mode='llm', fixed_first=False)

    assert result['reason'] == 'fixed-qualified' and result['evaluations'] == 2
    assert result['candidate']['candidate']['origin'] == 'fixed'
    assert result['candidate']['candidate']['id'] == fixed.candidate.id
    assert result['candidate']['coverage'] == 'partial'


@pytest.mark.parametrize('failure', ['target-crash', 'trap'])
def test_resolved_fixed_gap_revokes_early_settlement(worlds, monkeypatch, failure):
    guard = statement('rax == 1 || 1 / 0 == 0')
    offer(monkeypatch, guard)
    world = worlds()
    world.admit(1, target=True)
    missing = world.admit(1, target=True)
    world.native = lambda spec, candidate: ({'completed': False, 'outcome': None,
        'capture': False, 'log_complete': False} if spec['id'] == missing else {})
    session = world.session()
    accepted = session.search(weakness='synthetic')
    assert accepted['reason'] == 'fixed-qualified'
    world.native = lambda spec, candidate: (({'value': 0} if failure == 'trap'
        else {'outcome': Outcome('signal', 11)}) if spec['id'] == missing else {})

    rechecked = session.evaluate(guard, origin='fixed')
    monkeypatch.setattr('taosc_llm.no_llm.gpe.proposals', lambda *a, **kw: iter(()))
    result = session.search(weakness='synthetic', fixed_first=False)

    assert not rechecked.qualification['accepted']
    assert rechecked.rejected is (failure == 'trap')
    assert result['reason'] != 'fixed-qualified' and result['candidate'] is None
    assert_unpublished(session)


@pytest.mark.parametrize('attempt', ['trap', 'unknown', 'limit'])
def test_failed_manual_search_leaves_unrelated_current_publication(worlds, attempt):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    if attempt == 'unknown':
        # Save a complete, independently observed runtime state where this
        # guard did not fire. A later true guard diverges from both this saved
        # vector and the frozen neutral vector, so its outcome must execute.
        world.native = lambda *_: {'value': 2}
    published = session.search(mode='manual', statement=statement('rax == 1'))['candidate']
    assert published is not None
    if attempt == 'unknown':
        world.native = lambda *_: {'outcome': None, 'completed': False, 'log_complete': False}
    guard = statement('1 / 0 == 1' if attempt == 'trap' else 'true')
    result = session.search(mode='manual', statement=guard, max_evaluations=1 if attempt == 'limit' else 8)
    assert result['status'] == 'no_candidate' and result['candidate'] is None
    validate_publication(session, published)
    assert session.incumbent.evaluation_id == published['evaluation_id']


@pytest.mark.parametrize('origin', ['no-llm', 'llm'])
def test_host_retry_can_promote_rejected_fixed_descriptor_at_equal_support(worlds, monkeypatch, origin):
    from binradar.gpe_evaluation import Evaluation
    world = worlds()
    world.admit(0, target=True)
    world.admit(1)
    session = world.session()
    reasons = iter(('timeout', 'missing-capture'))
    monkeypatch.setattr(Evaluator, '_execute_system', lambda *_: Evaluation('unavailable', 'unavailable', next(reasons)))
    first = session.evaluate(statement('rax == 1'), origin='fixed')
    assert not first.qualification['accepted'] and session.incumbent is None
    retry = session.evaluate(first.statement, origin=origin)
    assert first.evaluation_id != retry.evaluation_id
    assert session.incumbent.evaluation_id == retry.evaluation_id
    assert session.incumbent.candidate.origin == origin
    assert session.archive.host_origins(first.candidate.id, first.evaluation_id) == ('fixed',)
    validate_publication(session, publish(session, session.incumbent))


def test_fixed_first_wins_over_previous_manual_optimum(worlds):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    manual = session.evaluate(statement('rax == 1'))
    assert manual.qualification['accepted']
    result = session.search(mode='llm', weakness='CWE-617', max_evaluations=2)
    assert result['reason'] == 'fixed-qualified'
    assert result['candidate']['candidate']['origin'] == 'fixed'
    assert result['candidate']['candidate']['statement'] == statement('true')


def test_exhausted_fixed_budget_does_not_start_prediction(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    world.admit(2)
    session = world.session()
    monkeypatch.setattr(session, 'samples', lambda: pytest.fail('prediction after budget exhaustion'))
    result = session.search(weakness='CWE-617', max_evaluations=1)
    assert result['status'] == 'no_candidate' and result['evaluations'] == 1
    assert result['reason'] == 'cumulative evaluation limit reached'


def test_same_ordered_descriptor_in_fixed_manual_and_no_llm_executes_once(worlds, monkeypatch):
    guard = statement('rax == 1 && rbx == 0')
    offer(monkeypatch, guard)
    world = worlds()
    target = world.admit(1, target=True)
    world.admit(2)
    session = world.session()
    selected, fixed, _ = fixed_trials([session], 'synthetic')
    assert selected is session
    manual = session.evaluate(guard, origin='manual')
    enumerated = session.evaluate(guard, origin='no-llm')
    assert enumerated.evaluation_id == manual.evaluation_id
    def unexpected(*args, **kwargs):
        pytest.fail('an observed optimum should pause new proposals')
    monkeypatch.setattr('taosc_llm.no_llm.gpe.proposals', unexpected)

    result = session.search(mode='no-llm', fixed_first=False, max_evaluations=8,
                            timeout=30, publish_result=False)

    assert result['status'] == 'evaluated'
    assert manual.descriptor == fixed.descriptor == compile_patch(guard, world.generation.plan)
    assert manual.evaluation_id == fixed.evaluation_id
    assert world.executions == [(target, fixed.descriptor)]
    assert set(session.archive.origins(fixed.candidate.id)) == {'fixed', 'manual', 'no-llm'}
    assert session.archive.evaluations == 1


def test_advance_late_normal_revokes_fixed_qualification_without_mutating_old_scope(worlds):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    guard = statement('rax == 1')
    original = session.evaluate(guard, origin='fixed')
    assert original.qualification['accepted']
    publish(session, original)
    old_epoch = world.pool.epoch(session.epoch_id).as_dict()
    old_evaluation = session.evaluator.report(original.evaluation_id)
    late = world.admit(1)
    new_epoch = world.pool.seal()
    assert session.epoch_id == original.epoch_id
    assert session.evaluate(guard, origin='fixed').evaluation_id == original.evaluation_id

    rechecked, = session.advance(new_epoch.epoch_id)

    assert {row.id for row in rechecked.rows} == {original.rows[0].id, late}
    assert not rechecked.qualification['accepted']
    assert rechecked.qualification['normal_activations'] == 1
    assert session.archive.fixed_rejected(original.candidate.id)
    assert session.incumbent is None
    assert_unpublished(session)
    assert world.pool.epoch(original.epoch_id).as_dict() == old_epoch
    assert session.evaluator.report(original.evaluation_id) == old_evaluation
    session.advance(original.epoch_id)
    assert not session.evaluate(guard, origin='fixed').qualification['accepted']
    assert session.incumbent is None


def test_100_to_300_rechecks_only_delta_new_contender_full_scope_and_cold_parity(worlds):
    world = worlds()
    for _ in range(100):
        world.admit(1, target=True)
    session = world.session(shortlist_size=2)
    guard = statement('rax == 1 && rbx == 0')
    old = session.evaluate(guard, origin='manual')
    old_scope = world.pool.epoch(old.epoch_id).as_dict()
    old_report = session.evaluator.report(old.evaluation_id)
    assert len(world.executions) == 100
    for _ in range(200):
        world.admit(1, target=True)
    expanded = world.pool.seal()

    rechecked, = session.advance(expanded.epoch_id)

    counts = Counter(descriptor for _, descriptor in world.executions)
    assert counts[old.descriptor] == 300  # 100 cached + exactly 200 new executions.
    assert len(rechecked.rows) == 300
    assert session.evaluator.last_stats['case_cache_hits'] == 100
    assert session.evaluator.last_stats['executed_cases'] == 200
    attempts = tuple(world.executions)
    newcomer = session.evaluate(statement('rax <= 1'), origin='no-llm')
    assert newcomer.epoch_id == expanded.epoch_id
    assert newcomer.scope_digest == rechecked.scope_digest
    assert {row.id for row in newcomer.rows} == {row.id for row in rechecked.rows}
    assert len(newcomer.rows) == 300
    assert all(row.outcome == 'normal' and row.hits == 1 and row.fired and not row.trapped
               for row in newcomer.rows)
    assert tuple(world.executions) == attempts
    assert session.evaluator.last_stats['case_cache_hits'] == 0
    assert session.evaluator.last_stats['executed_cases'] == 0
    assert world.pool.epoch(old.epoch_id).as_dict() == old_scope
    assert session.evaluator.report(old.evaluation_id) == old_report
    assert len(old.rows) == 100

    cold = session.evaluator.evaluate(expanded.epoch_id, rechecked.candidate.selection, cold=True)
    cold_report = session.assess(rechecked.candidate, cold)
    assert cold_report.rows == rechecked.rows
    assert cold_report.qualification == rechecked.qualification
    assert cold_report.scope_digest == rechecked.scope_digest
    assert session.evaluator.last_stats['executed_cases'] == 300


def test_counterexamples_precede_unrelated_samples_and_survive_reopen(worlds):
    world = worlds()
    world.admit(4, target=True, representative=True)
    world.admit(1)
    fired = world.admit(2)
    trapped = world.admit(0)
    session = world.session()
    report = session.evaluate(statement('rax == 2 || (rax == 0 && 1 / rax == 0)'))
    assert report.rejected
    assert {fired, trapped}.issubset(session.archive.counterexamples)
    assert [frame.regs[0] for _, frame in session.samples()] == [4, 2, 0, 1]
    before = session.archive.counterexamples
    session.close()

    resumed = world.session()

    assert resumed.archive.counterexamples == before
    assert [frame.regs[0] for _, frame in resumed.samples()] == [4, 2, 0, 1]
    assert report.candidate.id not in {candidate.id for candidate in resumed.archive.shortlist()}


def test_full_target_counterexample_backlog_still_samples_late_normal(worlds):
    world = worlds()
    for value in range(64):
        world.admit(value, target=True, representative=value == 0)
    session = world.session()
    session.evaluate(statement('false'))
    assert len(session.archive.counterexamples) == 64
    world.admit(97)
    session.advance(world.pool.seal().epoch_id, recheck=False)
    samples = list(session.samples())
    assert len(samples) == 64 and samples[0][1].regs[0] == 0
    assert ('normal', 97) in [(scope, frame.regs[0]) for scope, frame in samples]


def test_resume_does_not_read_every_historical_report(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    previous = session.evaluate(statement('true'))
    session.close()
    monkeypatch.setattr(type(session.archive), 'shortlist',
                        lambda self: pytest.fail('same-epoch resume traversed historical reports'))
    reopened = world.session()
    assert reopened.incumbent.evaluation_id == previous.evaluation_id


def test_batch_activity_checks_validity_without_one_query_per_row(worlds):
    world = worlds()
    for index in range(30):
        world.admit(index, target=True)
    session = world.session()
    report = session.evaluate(statement('false'))
    raw = session.evaluator.report(report.evaluation_id)
    reads = []
    session.pool._connection.set_trace_callback(lambda sql: reads.append(sql) if 'invalid_reason' in sql else None)
    assert session.assess(report.candidate, raw).rows == report.rows
    assert 1 <= len(reads) <= 3
    world.pool.invalidate('source lost')
    with pytest.raises(ValueError, match='source lost'):
        session.evaluator.activity(raw['cases'][0])
    with pytest.raises(ValueError, match='source lost'):
        session.assess(report.candidate, raw)


def test_known_trap_without_outcome_or_capture_stays_vetoed_with_fresh_cache(worlds):
    world = worlds()
    trapped = world.admit(2)
    world.admit(1)
    world.native = lambda spec, candidate: {
        'value': 0, 'capture': False, 'log_complete': False, 'outcome': None,
        'completed': False}
    session = world.session()
    guard = statement('1 / rax == 0')
    report = session.evaluate(guard)
    assert report.rejected and report.trap_witness['case_id'] == trapped
    row = next(row for row in report.rows if row.id == trapped)
    assert row.trapped and row.hits is None and row.outcome is None
    assert session.incumbent is None
    session.close()

    resumed = world.session(cache_dir=world.root / 'fresh-cache')
    assert resumed.evaluator.trap(report.descriptor) is None
    again = resumed.evaluate(guard, execute=False)

    assert again.rejected and again.trap_witness == report.trap_witness
    assert not again.qualification['accepted']
    assert resumed.archive.rejected(report.candidate.id)
    assert report.candidate.id not in {candidate.id for candidate in resumed.archive.shortlist()}
    with pytest.raises(ValueError):
        publish(resumed, again)
    assert_unpublished(resumed)


def test_evaluation_budget_is_cumulative_across_reopen(worlds):
    world = worlds()
    world.admit(1, target=True)
    world.admit(2)
    session = world.session()
    first = session.search(mode='manual', statement=statement('rax == 1'),
                           max_evaluations=1, timeout=30, publish_result=False)
    assert first['status'] == 'evaluated' and first['evaluations'] == 1
    attempts = list(world.executions)
    session.close()
    resumed = world.session()

    blocked = resumed.search(mode='manual', statement=statement('rax == 2'),
                             max_evaluations=1, timeout=30, publish_result=False)

    assert blocked['reason'] == 'cumulative evaluation limit reached'
    assert blocked['evaluations'] == 1 and world.executions == attempts
    assert resumed.archive.state('pending') is None
    assert resumed.archive.state('spent_seconds') >= first['spent_seconds']
    allowed = resumed.search(mode='manual', statement=statement('rax == 2'),
                             max_evaluations=2, timeout=30, publish_result=False)
    assert allowed['status'] == 'evaluated' and allowed['evaluations'] == 2
    assert resumed.archive.state('pending') is None


def test_model_abstention_publishes_known_incumbent(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    known = session.evaluate(statement('false'))
    monkeypatch.setattr('taosc_llm.gpe_model.propose', lambda *args, **kwargs: None)
    result = session.search(mode='llm', provider_env=world.root / 'unused.env', timeout=5)
    assert result['reason'] == 'abstained'
    assert result['candidate']['evaluation_id'] == known.evaluation_id
    validate_publication(session, result['candidate'])


@pytest.mark.parametrize('expired', [False, True])
def test_model_abstention_and_operation_deadline_without_host_report(worlds, monkeypatch, expired):
    from taosc_llm.gpe_model import ModelOperationDeadline
    world = worlds()
    world.admit(1, target=True)
    session = world.session()

    def proposal(*args, **kwargs):
        if expired:
            raise ModelOperationDeadline('model-operation-deadline')
        return None

    monkeypatch.setattr('taosc_llm.gpe_model.propose', proposal)
    result = session.search(mode='llm', provider_env=world.root / 'unused.env',
                            fixed_first=False, publish_result=False)
    assert result['status'] == ('partial' if expired else 'no_candidate')
    assert result['reason'] == ('model-operation-deadline' if expired else 'abstained')
    assert result['evaluations'] == 0 and result['candidate'] is None
    assert world.executions == []


@pytest.mark.parametrize('timeout,operation_timeout,expected', [(100, 10, 110), (3, 10, 103)])
def test_model_window_is_configured_but_total_search_deadline_wins(
        worlds, monkeypatch, timeout, operation_timeout, expected):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    monkeypatch.setattr('taosc_llm.incremental.session.time', SimpleNamespace(monotonic=lambda: 100.0))
    deadlines = []

    def proposal(*args, **kwargs):
        deadlines.append(kwargs['deadline'])
        return None

    monkeypatch.setattr('taosc_llm.gpe_model.propose', proposal)
    session.search(mode='llm', provider_env=world.root / 'unused.env', fixed_first=False,
                   publish_result=False, timeout=timeout, operation_timeout=operation_timeout)
    assert deadlines == [expected] and world.executions == []


@pytest.mark.parametrize('operation_timeout', [0, -1, 3601, float('inf'), float('nan'), True])
def test_model_window_rejects_invalid_configured_duration(worlds, operation_timeout):
    world = worlds()
    world.admit(1, target=True)
    with pytest.raises(ValueError, match='invalid search'):
        world.session().search(mode='llm', operation_timeout=operation_timeout)
    assert world.executions == []


@pytest.mark.parametrize('mode', ['manual', 'no-llm', 'llm'])
def test_zero_evaluation_allowance_is_partial_not_a_completed_search(worlds, mode):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    result = session.search(mode=mode, statement=statement('true'), max_evaluations=0,
                            fixed_first=False, publish_result=False)
    assert result['status'] == 'partial' and result['reason'] == 'cumulative evaluation limit reached'
    assert result['evaluations'] == 0 and result['candidate'] is None
    assert world.executions == []


def test_time_budget_is_cumulative_not_reset_on_reopen(worlds, monkeypatch):
    clock = SimpleNamespace(value=0.0)
    monkeypatch.setattr('taosc_llm.incremental.session.time',
                        SimpleNamespace(monotonic=lambda: clock.value))
    world = worlds()
    world.admit(1, target=True)
    world.admit(2)

    def native(spec, candidate):
        clock.value += 1.0
        return {}

    world.native = native
    session = world.session()
    first = session.search(mode='manual', statement=statement('true'), max_evaluations=10,
                           timeout=1.5, publish_result=False)
    assert first['spent_seconds'] == clock.value
    assert first['spent_seconds'] > 1.5
    attempts = list(world.executions)
    session.close()
    resumed = world.session()

    blocked = resumed.search(mode='manual', statement=statement('rax == 1'),
                             max_evaluations=10, timeout=1.5, publish_result=False)

    assert blocked['reason'] == 'search admission deadline reached'
    assert blocked['spent_seconds'] == first['spent_seconds']
    assert world.executions == attempts
    before_allowed = clock.value
    allowed = resumed.search(mode='manual', statement=statement('rax == 1'),
                             max_evaluations=10, timeout=4, publish_result=False)
    assert allowed['status'] == 'evaluated'
    assert allowed['spent_seconds'] == first['spent_seconds'] + clock.value - before_allowed


def test_interrupted_candidate_is_retried_from_durable_pending_work(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    world.admit(2)
    session = world.session()
    guard = statement('rax == 1')

    def interrupted(spec, candidate):
        raise RuntimeError('synthetic host interruption')

    world.native = interrupted
    with pytest.raises(RuntimeError, match='synthetic host interruption'):
        session.evaluate(guard)
    assert session.archive.state('pending')['candidate']['statement'] == guard
    assert session.archive.evaluations == 0
    session.close()
    world.native = lambda spec, candidate: {}
    resumed = world.session()
    monkeypatch.setattr('taosc_llm.no_llm.gpe.proposals', lambda *args, **kwargs: iter(()))

    result = resumed.search(mode='no-llm', fixed_first=False, max_evaluations=2,
                            timeout=30, publish_result=False)

    assert result['status'] == 'evaluated' and result['evaluations'] == 1
    assert resumed.incumbent.descriptor == compile_patch(guard, world.generation.plan)
    assert resumed.archive.state('pending') is None
    assert len(world.executions) == 2  # Interrupted attempt, then one successful retry.


def test_unfinished_epoch_rechecks_resume_after_reopen(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    guard = statement('rax == 1')
    old = session.evaluate(guard)
    late = world.admit(2)
    expanded = world.pool.seal()
    session.advance(expanded.epoch_id, recheck=False)
    assert session.incumbent is None
    session.close()
    resumed = world.session(epoch_id=expanded.epoch_id)
    monkeypatch.setattr('taosc_llm.no_llm.gpe.proposals', lambda *args, **kwargs: iter(()))

    result = resumed.search(mode='no-llm', fixed_first=False, max_evaluations=2,
                            timeout=30, publish_result=False)

    assert result['status'] == 'evaluated' and result['evaluations'] == 2
    assert resumed.incumbent.epoch_id == expanded.epoch_id
    assert resumed.incumbent.descriptor == old.descriptor
    assert {row.id for row in resumed.incumbent.rows} == {old.rows[0].id, late}
    assert len(world.executions) == 1  # Late normal reuses its neutral vector.


def test_budget_cutoff_preserves_unfinished_shortlist_rechecks_across_reopen(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    session = world.session(shortlist_size=2)
    first = session.evaluate(statement('rax == 1'))
    second = session.evaluate(statement('rbx == 0 && rax == 1'))
    assert len(session.archive.shortlist()) == 2
    attempts = tuple(world.executions)
    world.admit(2)
    expanded = world.pool.seal()
    session.advance(expanded.epoch_id, recheck=False)
    monkeypatch.setattr('taosc_llm.no_llm.gpe.proposals', lambda *args, **kwargs: iter(()))

    partial = session.search(mode='no-llm', fixed_first=False, max_evaluations=3,
                             timeout=30, publish_result=False)

    assert partial['evaluations'] == 3
    completed = session.archive.reports(expanded.epoch_id)
    assert len(completed) == 1
    assert completed[0].candidate.id == first.candidate.id
    session.close()
    resumed = world.session(epoch_id=expanded.epoch_id, shortlist_size=2)
    result = resumed.search(mode='no-llm', fixed_first=False, max_evaluations=4,
                            timeout=30, publish_result=False)

    assert result['status'] == 'evaluated' and result['evaluations'] == 4
    assert {report.candidate.id for report in resumed.archive.reports(expanded.epoch_id)} == {
        first.candidate.id, second.candidate.id}
    assert tuple(world.executions) == attempts  # Both rechecks reuse complete observed vectors.


@pytest.mark.parametrize('destination', ['pool', 'generation', 'input', 'input-parent'])
@pytest.mark.parametrize('writer', ['output', 'cache'])
def test_outputs_and_caches_cannot_overlap_protected_inputs(worlds, destination, writer):
    world = worlds()
    world.admit(1, target=True)
    spec = next(iter(world.specs.values()))
    paths = {'pool': world.pool.root, 'generation': world.generation.artifact.parent,
             'input': spec['path'], 'input-parent': world.inputs}
    before = spec['path'].read_bytes()
    options = {'output': world.root / 'output', 'cache_dir': world.root / 'cache'}
    options['output' if writer == 'output' else 'cache_dir'] = paths[destination]

    with pytest.raises(ValueError, match='overlap'):
        world.session(overwrite=True, **options)

    assert spec['path'].read_bytes() == before
    assert world.generation.artifact.read_bytes().startswith(b'inert action identity')
    assert len(tuple(world.pool.cases())) == 1


def test_nonempty_output_requires_overwrite_and_preserves_unrelated_files(worlds):
    world = worlds()
    world.admit(1, target=True)
    output = world.root / 'output'
    output.mkdir()
    keep = output / 'keep.txt'
    keep.write_bytes(b'unrelated user file')
    for name in ('candidate.json', 'candidate.brgm', 'selector.json', 'search.json'):
        (output / name).write_bytes(b'obsolete owned search output')

    with pytest.raises(ValueError, match='nonempty'):
        world.session(output=output)
    assert keep.read_bytes() == b'unrelated user file'
    session = world.session(output=output, overwrite=True)
    assert session.archive.evaluations == 0
    assert keep.read_bytes() == b'unrelated user file'
    assert_unpublished(session)
    assert not (output / 'search.json').exists()
    guard = statement('rax == 1')
    publish(session, session.evaluate(guard))
    attempts = list(world.executions)
    session.close()

    replacement = world.session(output=output, overwrite=True)

    assert replacement.archive.evaluations == 0
    assert_unpublished(replacement)
    replacement.evaluate(guard)
    assert replacement.archive.evaluations == 1
    assert world.executions == attempts  # Overwrite does not discard the private C cache.
    assert keep.read_bytes() == b'unrelated user file'


def test_active_writer_cannot_be_overwritten_or_have_owned_records_removed(worlds):
    world = worlds()
    world.admit(1, target=True)
    active = world.session()
    report = active.evaluate(statement('rax == 1'))
    record = publish(active, report)
    candidate_bytes = (active.output / 'candidate.json').read_bytes()
    archive_bytes = (active.output / 'archive.sqlite3').read_bytes()

    with pytest.raises((ValueError, RuntimeError, OSError)):
        world.session(output=active.output, cache_dir=world.root / 'second-cache', overwrite=True)

    assert (active.output / 'candidate.json').read_bytes() == candidate_bytes
    assert (active.output / 'archive.sqlite3').read_bytes() == archive_bytes
    assert active.archive.evaluations == 1
    assert active.incumbent.candidate.id == report.candidate.id
    validate_publication(active, record)
    active.close()
    resumed = world.session()
    assert resumed.archive.evaluations == 1
    assert resumed.incumbent.candidate.id == report.candidate.id


def test_offline_prediction_exposes_divergence_without_witnessed_activity(worlds):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    report = session.evaluate(statement('rax == 1'), execute=False)
    row, = report.rows
    assert row.predicted_fired is True and row.predicted_trapped is False
    assert row.predicted_hits == 1 and row.divergence_index == 0
    assert row.prediction_reason == 'branch-divergence'
    assert row.outcome is None and row.hits is None and row.fired is False
    assert not world.executions
    assert session.incumbent is None


def test_sampling_preserves_late_distinct_hit_and_other_cases(worlds, monkeypatch):
    world = worlds()
    target = world.admit(0, target=True, representative=True)
    normal = world.admit(1)
    session = world.session()
    target_frame, = session.frames(target)
    normal_frames = session.frames(normal)
    frames = tuple(replace(target_frame, regs=((37 if index == 55 else 0),) + (0,) * 15)
                   for index in range(80))
    monkeypatch.setattr(session, 'frames', lambda identity: frames if identity == target else normal_frames)
    samples = list(session.samples())
    assert samples[0] == ('target', frames[0])
    assert ('target', frames[55]) in samples
    assert any(scope == 'normal' for scope, _ in samples)
    assert {'case_id': target, 'hit_index': 55, 'scope': 'target'} in session._sample_ids


def test_same_epoch_counterexample_refreshes_prediction_frontier(worlds):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    session._begin_sweep('no-llm', None, False, 64, 2)
    session._proposal_frontier = iter((statement('rax == 0'),))
    report = session.evaluate(statement('false'), origin='no-llm')
    assert report.rows[0].outcome == 'target'
    assert session._proposal_frontier is None
    assert ('no-llm', report.candidate.id) in session._settled


def test_direct_completed_recheck_removes_only_matching_pending_candidate(worlds):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    first = session.evaluate(statement('rax == 1'))
    second = session.evaluate(statement('rax == 1 && rbx == 0'))
    world.admit(2)
    session.advance(world.pool.seal().epoch_id, recheck=False)
    session.evaluate(first.statement)
    rechecked, = session.reconcile()
    assert rechecked.candidate.id == second.candidate.id
    assert session.archive.state('recheck')['candidates'] == []


@pytest.mark.parametrize('kind', ['provider', 'invalid', 'repeated', 'guard-rejected'])
def test_settled_model_outputs_return_worker_handshake_without_new_assessment(worlds, monkeypatch, kind):
    from binradar.gpe_selection import pre_action_key
    from taosc_llm.gpe_model import InvalidProposal, ModelOperationFailed
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    guard = statement('false')
    stopped = ()
    if kind == 'repeated':
        report = session.evaluate(guard, origin='llm')
        session.archive.set_state('model_seen', {'epoch_id': session.epoch_id,
                                               'ids': [report.candidate.id]})
    if kind == 'guard-rejected':
        descriptor = compile_patch(guard, world.generation.plan)
        stopped = (_digest([pre_action_key(world.generation), descriptor.hex()]),)
    before = session.archive.evaluations

    def proposal(*args, **kwargs):
        if kind == 'provider':
            raise ModelOperationFailed('provider_authentication')
        if kind == 'invalid':
            raise InvalidProposal('benign malformed response')
        return guard

    monkeypatch.setattr('taosc_llm.gpe_model.propose', proposal)
    result = session.search(mode='llm', fixed_first=False, rounds=1,
        provider_env=world.root / 'unused.env', publish_result=False, stopped_guards=stopped)
    assert result['operation_settled'] and result['operation_status'] == 'settled'
    assert result['reason'] == {'provider': 'model-operation-error', 'invalid': 'invalid-proposal',
        'repeated': 'repeated-proposal', 'guard-rejected': 'guard-independent-rejection'}[kind]
    assert session.archive.evaluations == before
    if kind == 'provider':
        assert result['operation_error_code'] == 'provider_authentication'
        assert result['retryable'] is False
