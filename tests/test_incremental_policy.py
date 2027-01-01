"""Policy, diagnostic admission and warm clocks over benign committed fixtures."""
import json
from types import SimpleNamespace

import pytest

from binradar.observation_plan import _validate_plan
from taosc_llm.generated_plan import admit_generated_plan
from taosc_llm.incremental import coordinator as module, warm
from taosc_llm.incremental.coordinator import Coordinator
from taosc_llm.incremental.journal import Journal, Limits
from test_incremental_warm import _settled, world  # noqa: F401


def diagnostic(tmp_path, status='missing_target_crash', *, collection='complete', slots=None, **extra):
    path = tmp_path / 'observation-plan.json'
    plan = {'schema_version': 1, 'artifact_orig_sha256': 'a' * 64,
            'patch_location': '0x401000', 'analysis_status': status, 'slots': slots or [],
            'collection': {'status': collection, 'cases': [
                {'id': '0', 'status': 'excluded', 'reason': status}]},
            'concrete_snapshot': {'available_ids': [0, 1], 'sampled_ids': [0], 'usable_ids': []},
            'corpus_inventory': {'available_ids': [0, 1], 'sampled_ids': [0], 'usable_ids': []},
            **extra}
    path.write_text(json.dumps(plan))
    return path, plan


@pytest.mark.parametrize('reason', [
    'initialization-shadow-capacity', 'window_overflow', 'native_reference_unavailable',
    'patch-not-reached', 'missing_target_crash', 'trace_capacity_exhausted', 'object-metadata-capacity',
])
def test_completed_diagnostic_requires_explicit_fallback_and_preserves_original(tmp_path, reason):
    source, original = diagnostic(tmp_path, reason)
    admitted = tmp_path / 'admitted.json'
    with pytest.raises(ValueError):
        admit_generated_plan(source, admitted, original_target=True)
    with pytest.raises(ValueError):
        _validate_plan(original)
    receipt = admit_generated_plan(source, admitted, allow_k0=True, original_target=True,
                                   original_sha256='a' * 64, patch_location=0x401000)
    assert receipt['k0_fallback'] is True and receipt['scope'] == 'SYSTEM'
    assert receipt['analysis_status'] == receipt['reason'] == reason
    assert receipt['concrete_snapshot'] == original['concrete_snapshot']
    assert receipt['corpus_inventory'] == original['corpus_inventory']
    assert json.loads(source.read_bytes()) == original
    assert json.loads(admitted.read_bytes()) == {**original, 'k0_fallback': True}
    assert _validate_plan(json.loads(admitted.read_bytes())) == []
    assert admit_generated_plan(source, admitted, allow_k0=True, original_target=True) == receipt


@pytest.mark.parametrize('status', ['timeout', 'execution_error', 'unsupported-tcg-semantics'])
def test_unusable_diagnostic_is_not_evidence_even_when_fallback_requested(tmp_path, status):
    source, _ = diagnostic(tmp_path, status)
    output = tmp_path / 'admitted.json'
    with pytest.raises(ValueError):
        admit_generated_plan(source, output, allow_k0=True, original_target=True)
    assert not output.exists()


@pytest.mark.parametrize('state', [
    'not_started', 'collecting', 'failed', 'budget_exhausted', 'total_budget_exhausted', 'expired',
])
def test_unfinished_or_expired_collection_cannot_become_k0(tmp_path, state):
    source, _ = diagnostic(tmp_path, collection=state)
    output = tmp_path / 'admitted.json'
    with pytest.raises(ValueError):
        admit_generated_plan(source, output, allow_k0=True, original_target=True)
    assert not output.exists()


@pytest.mark.parametrize('location', ['probe', 'case', 'attempt'])
@pytest.mark.parametrize('failure', [
    {'status': 'timeout', 'reason': 'timeout'},
    {'status': 'unavailable', 'reason': 'process_error', 'capture_status': 'patch-not-reached'},
    {'status': 'unavailable', 'reason': 'storage_error'},
    {'status': 'unavailable', 'reason': 'integrity_error'},
    {'status': 'interrupted', 'reason': 'collection_budget_exhausted'},
    {'status': 'running'},
    {'status': 'retry_pending', 'reason': 'timeout'},
])
def test_allowed_summary_cannot_hide_failed_required_execution(tmp_path, location, failure):
    source, plan = diagnostic(tmp_path, 'native_reference_unavailable',
                              collection='native_reference_unavailable')
    case = plan['collection']['cases'][0]
    if location == 'probe':
        plan['collection']['representative_probe'] = failure
    elif location == 'case':
        case.update(failure)
    else:
        case['attempts'] = [failure]
    source.write_text(json.dumps(plan))
    output = tmp_path / 'admitted.json'
    with pytest.raises(ValueError, match='diagnostic-only'):
        admit_generated_plan(source, output, allow_k0=True, original_target=True)
    assert not output.exists()
    assert json.loads(source.read_bytes()) == plan


@pytest.mark.parametrize('reason', [
    'initialization_shadow_capacity', 'window_overflow', 'trace_capacity_exhausted', 'object_metadata_capacity',
    'patch_not_reached', 'fault_reference_unavailable', 'fault_reference_mismatch', 'non_target_signal',
])
def test_completed_nonfatal_diagnostics_keep_actual_exclusion_reasons(tmp_path, reason):
    source, plan = diagnostic(tmp_path)
    attempt = {'status': 'unavailable', 'reason': reason}
    plan['collection'].update(representative_probe=attempt,
        cases=[{'case_id': '0', 'status': 'excluded', 'reason': reason, 'attempts': [attempt]}])
    source.write_text(json.dumps(plan))
    output = tmp_path / 'admitted.json'
    assert admit_generated_plan(source, output, allow_k0=True, original_target=True)['k0_fallback']
    assert json.loads(output.read_bytes())['collection'] == plan['collection']


@pytest.mark.parametrize('retained', [
    {'status': 'complete'},
    {'status': 'partial', 'reason': 'post_finding_timeout'},
    {'status': 'partial', 'reason': 'stopped_at_finding'},
])
def test_valid_retained_result_is_not_discarded_for_an_earlier_timeout(tmp_path, retained):
    source, plan = diagnostic(tmp_path, 'window_overflow')
    plan['collection'].update(representative_probe=retained,
        cases=[{'case_id': '0', **retained,
                'attempts': [{'status': 'timeout', 'reason': 'timeout'}, retained]}])
    source.write_text(json.dumps(plan))
    output = tmp_path / 'admitted.json'
    assert admit_generated_plan(source, output, allow_k0=True, original_target=True)['scope'] == 'SYSTEM'
    assert json.loads(output.read_bytes())['collection'] == plan['collection']


@pytest.mark.parametrize('collection', [
    None, [], {'status': 'complete'}, {'status': 'complete', 'cases': None},
    {'status': 'complete', 'cases': [None]},
    {'status': 'complete', 'cases': [], 'representative_probe': []},
    {'status': 'complete', 'cases': [], 'representative_probe': None},
    {'status': 'complete', 'cases': [{'status': 'excluded', 'reason': 'patch_not_reached', 'attempts': {}}]},
    {'status': 'complete', 'cases': [{'status': 'partial', 'reason': 'timeout'}]},
])
def test_malformed_or_unfinished_diagnostic_has_no_admitted_copy(tmp_path, collection):
    source, plan = diagnostic(tmp_path)
    plan['collection'] = collection
    source.write_text(json.dumps(plan))
    output = tmp_path / 'admitted.json'
    with pytest.raises(ValueError, match='diagnostic-only'):
        admit_generated_plan(source, output, allow_k0=True, original_target=True)
    assert not output.exists()


@pytest.mark.parametrize('reason,admitted', [('fault_reference_unavailable', True), ('timeout', False)])
def test_live_preparation_authenticates_target_before_diagnostic_admission(world, reason, admitted):
    from binradar.concrete_stream import ConcreteReader
    from taosc_llm.incremental.preparation import admit_plan
    world.commit(0)
    reader = ConcreteReader(world.run)
    reader.poll()
    source, plan = diagnostic(world.root, 'native_reference_unavailable',
        collection='native_reference_unavailable',
        artifact_orig_sha256=reader.identity['original_sha256'],
        patch_location=reader.identity['patch_location'], concrete_snapshot={
            'identity': reader.identity, 'boundary': reader.boundary})
    plan['collection']['representative_probe'] = {'status': 'unavailable', 'reason': reason}
    source.write_text(json.dumps(plan))
    preparation = SimpleNamespace(concrete=world.run, plan=source)
    output = source.with_name('admitted-observation-plan.json')
    if admitted:
        receipt = admit_plan(preparation, allow_k0=True)
        assert receipt['k0_fallback'] and receipt['scope'] == 'SYSTEM'
        assert admit_plan(preparation, allow_k0=True) == receipt
    else:
        with pytest.raises(ValueError, match='diagnostic-only'):
            admit_plan(preparation, allow_k0=True)
        assert not output.exists()


@pytest.mark.parametrize('contents', [None, '0\n', '8192\n', 'invalid\n', ''])
def test_shared_generation_uses_plan_without_stack_helper(world, monkeypatch, contents):
    import time
    from taosc_llm.incremental import preparation as shared
    prepared = _shared_preparation(world)
    value = prepared.load()
    path = prepared.path('workdir', value) / 'stack-size'
    if contents is not None:
        path.write_text(contents)
    monkeypatch.setenv('TAOSC_GUARD', str(world.root / 'absent-helper'))
    calls = []
    def start(preparation, name, argv):
        calls.append((name, argv))
        assert '--generate-gpe' in argv and '--stack-size' not in argv
        assert argv[argv.index('--observation-plan') + 1] == str(prepared.path('plan', value))
        return SimpleNamespace(poll=lambda: 0)
    monkeypatch.setattr(shared.Preparation, 'start', start)
    monkeypatch.setattr(shared, 'load_generation', lambda path, run:
        SimpleNamespace(generation_id='a' * 64, destination=0, manifest={}))
    artifact = prepared.generation(0, deadline=time.monotonic() + 1)
    assert prepared.generation(0, deadline=time.monotonic() + 1) == artifact
    assert [name for name, _ in calls] == ['build']
    assert prepared.load() == value
    if contents is None:
        assert not path.exists()
    else:
        assert path.read_text() == contents


def test_previous_shared_preparation_is_rejected_before_build(world, monkeypatch):
    from taosc_llm.incremental import preparation as shared
    prepared = _shared_preparation(world)
    value = prepared.load()
    value['format'] = 'gpe-shared-preparation-v1'
    prepared.manifest.write_text(json.dumps(value))
    monkeypatch.setattr(shared.Preparation, 'start', lambda *args:
        pytest.fail('incompatible preparation started work'))
    with pytest.raises(ValueError, match='not admitted'):
        prepared.generation(0, deadline=float('inf'))
    assert not (prepared.root / 'generations').exists()


def test_previous_subject_identity_is_rejected_before_preparation(tmp_path, monkeypatch):
    from taosc_llm.incremental.producers import Preparation
    source = tmp_path / 'init'
    source.mkdir()
    output = tmp_path / 'subject'
    owner = Coordinator(output, source=source, system_only=True)
    identity = {**owner._identity(), 'format': 'gpe-subject-v1'}
    with Journal(output, identity):
        pass
    monkeypatch.setattr(Preparation, 'stage_source', lambda *args:
        pytest.fail('incompatible subject started preparation'))
    resumed = Coordinator(output, source=source, system_only=True)
    with pytest.raises(ValueError, match='incompatible coordinator identity'):
        resumed.run()


def test_late_original_target_can_admit_but_never_overwrite_saved_plan(tmp_path):
    source, plan = diagnostic(tmp_path)
    output = tmp_path / 'admitted.json'
    with pytest.raises(ValueError):
        admit_generated_plan(source, output, allow_k0=True, original_target=False)
    assert not output.exists()
    receipt = admit_generated_plan(source, output, allow_k0=True, original_target=True)
    saved = output.read_bytes()
    source.write_text(json.dumps({**plan, 'analysis_status': 'patch-not-reached'}))
    with pytest.raises(ValueError, match='changed'):
        admit_generated_plan(source, output, allow_k0=True, original_target=True)
    assert output.read_bytes() == saved
    assert receipt['reason'] == 'missing_target_crash'


@pytest.mark.parametrize('defect', ['slots', 'original', 'site', 'running'])
def test_fallback_preserves_plan_and_source_validation(tmp_path, defect):
    source, plan = diagnostic(tmp_path)
    if defect == 'slots':
        plan['slots'] = [{'id': 0}]
    if defect == 'running':
        plan['collection']['cases'][0]['status'] = 'running'
    source.write_text(json.dumps(plan))
    output = tmp_path / 'admitted.json'
    with pytest.raises(ValueError):
        admit_generated_plan(source, output, allow_k0=True, original_target=True,
            original_sha256='b' * 64 if defect == 'original' else 'a' * 64,
            patch_location=0x401001 if defect == 'site' else 0x401000)
    assert not output.exists()


@pytest.mark.parametrize('kind', ['ordinary-zero', 'nonempty', 'partial-certified'])
def test_successful_plans_are_not_relabelled_fallback(tmp_path, kind):
    slot = {'id': 0, 'kind': 'reg', 'root': {'kind': 'reg', 'reg': 'rax'},
            'offsets': [], 'width': 8, 'signed': False}
    extra = {}
    if kind == 'partial-certified':
        slot['evidence_complete'] = True
        extra = {'analysis_completeness': 'partial', 'discovery_complete': False,
                 'unresolved_origins': []}
    source, _ = diagnostic(tmp_path,
        'no_additional_separating_slot' if kind == 'ordinary-zero' else 'ok',
        slots=[] if kind == 'ordinary-zero' else [slot], **extra)
    output = tmp_path / 'admitted.json'
    receipt = admit_generated_plan(source, output)
    assert receipt['k0_fallback'] is False and receipt['scope'] == 'SYSTEM+FUNCTION'
    assert receipt['reason'] is None
    assert len(_validate_plan(json.loads(output.read_bytes()))) == int(kind != 'ordinary-zero')


def test_soft_warm_cutoff_drains_admitted_work_but_not_new_cases(world, monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(warm, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    world.commit(0)
    world.commit(1, normal=True)
    world.commit(2)
    runner = world.runner(workers=1, soft_deadline=.5)
    assert runner.pump()['in_flight'] == 1
    world.control.entered(0)
    clock.now = .6
    world.commit(3, normal=True)
    progress = runner.pump()
    assert progress['cutoff_reason'] == 'warm-soft-timeout'
    assert progress['in_flight'] == 1
    world.control.allow(0)
    _settled(runner, 0)
    result = runner.drain()
    assert result['states'] == {'usable': 1, 'unstarted-at-cutoff': 3}
    assert result['unstarted'] == [
        {'case_id': 'system:1', 'classification': 'normal'},
        {'case_id': 'system:2', 'classification': 'target_crash'},
        {'case_id': 'system:3', 'classification': 'normal'},
    ]
    assert [call[0] for call in world.control.calls] == [0]
    assert result['in_flight'] == 0 and result['verified'] is False


@pytest.mark.parametrize('seconds', [0, 2])
def test_warm_clock_starts_once_and_survives_resume(world, monkeypatch, seconds):
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    limits = Limits(end=100, collect=80, search=90, drain=1, cleanup=1)
    output = world.root / 'coordinator'
    options = dict(generation=world.generation.artifact.parent, concrete_run=world.run,
                   system_only=True, limits=limits, warm_timeout=seconds)
    owner = Coordinator(output, **options)
    with Journal(output, owner._identity(), limits,
                 clock=lambda: clock.now, wall_clock=lambda: 1000 + clock.now) as journal:
        owner.journal = journal
        clock.now = 13.0
        assert owner._warm_deadline() == (None if seconds == 0 else 15.0)
        clock.now = 14.0
        assert owner._warm_deadline() == (None if seconds == 0 else 15.0)
    clock.now = 14.5
    resumed = Coordinator(output, **options)
    with Journal(output, resumed._identity(), limits,
                 clock=lambda: clock.now, wall_clock=lambda: 1000 + clock.now) as journal:
        resumed.journal = journal
        assert resumed._warm_deadline() == (None if seconds == 0 else 15.0)
        clock.now = 16.0
        assert resumed._warm_remaining() == (None if seconds == 0 else 0.0)
        assert journal.get('warm_soft_until') == (None if seconds == 0 else 5.0)


def _shared_preparation(world, *, root=None, policy=None, status='closed'):
    import hashlib
    import os
    from binradar.gpe_policy import resolve_execution_policy
    from taosc_llm.incremental.preparation import SharedPreparation
    from taosc_llm.incremental.producers import _identity
    root = root or world.root / 'shared'
    work = root / 'workdir'
    work.mkdir(parents=True)
    (work / 'destinations').write_text('0\n1\n')
    plan = root / 'plan.json'
    plan.write_text('{}')
    value = {'format': 'gpe-shared-preparation-v2', 'status': status,
        'owner': _identity(os.getpid()), 'workdir': 'workdir',
        'concrete_run': os.path.relpath(world.run, root), 'plan': plan.name,
        'plan_sha256': hashlib.sha256(plan.read_bytes()).hexdigest(),
        'run': world.generation.manifest['run'], 'actions': [0, 1],
        'execution_policy': policy or resolve_execution_policy(None, environ={}),
        'admission': {'path': str(plan), 'k0_fallback': True, 'scope': 'SYSTEM'}}
    manifest = root / 'preparation.json'
    manifest.write_text(json.dumps(value))
    return SharedPreparation(manifest)


def test_historical_default_policy_uses_original_pool_context(world):
    from binradar.gpe_policy import resolve_execution_policy
    from taosc_llm.incremental.evaluation import EpochEvaluator
    world.commit(0)
    policy = resolve_execution_policy(None, environ={})
    world.control.allow(0)
    with world.runner(workers=1, execution_policy=policy) as runner:
        runner.drain()
    assert world.pool.case('system:0').state == 'usable'
    with EpochEvaluator(world.pool, world.root / 'legacy-cache', execution_policy=policy) as engine:
        assert engine._evaluator.context == world.pool.context
        engine.configure_policy(policy)
        assert engine.evaluate(world.pool.seal().epoch_id,
            'if (false) goto error_handling;', execute=False)['status'] != 'unavailable'


def test_policy_bound_standalone_pool_restores_context_and_rejects_overrides(world):
    from binradar.gpe_policy import resolve_execution_policy
    from taosc_llm.incremental.evaluation import EpochEvaluator
    from taosc_llm.incremental.store import EvidencePool
    policy = resolve_execution_policy(None, options={'case_timeout': .5}, environ={})
    root = world.root / 'bound-pool'
    with EvidencePool(root, world.generation, create=True, execution_policy=policy) as pool:
        context = pool.context
        assert context != world.pool.context
    with EvidencePool(root, world.generation) as pool:
        assert pool.context == context
        with EpochEvaluator(pool, world.root / 'bound-cache') as engine:
            assert engine._evaluator.context == context
            engine.configure_policy(policy)
        incompatible = resolve_execution_policy(None, options={'case_timeout': 180}, environ={})
        with pytest.raises(ValueError, match='execution policy differs from frozen evidence'):
            warm.WarmRunner(pool, world.run, execution_policy=incompatible)
        with pytest.raises(ValueError, match='execution policy differs from frozen evidence'):
            EpochEvaluator(pool, world.root / 'bad-cache', execution_policy=incompatible)
    with pytest.raises(ValueError, match='execution policy differs from frozen evidence'):
        EvidencePool(root, world.generation, execution_policy=incompatible)


@pytest.mark.parametrize('fallback', [False, True])
def test_plan_admission_avoids_rehashing_ordinary_inputs(world, monkeypatch, fallback):
    from binradar import concrete_stream, native_exec
    from taosc_llm.incremental.preparation import admit_plan
    world.commit(0)
    world.commit(1, normal=True)
    identity = world.generation.manifest['run']['identity']
    source, _ = diagnostic(world.root,
        'missing_target_crash' if fallback else 'no_additional_separating_slot',
        artifact_orig_sha256=identity['original_sha256'], patch_location=identity['patch_location'],
        concrete_snapshot=None)
    hashed = []
    original = native_exec.cached_sha256
    def digest(path):
        if path.parent.name == 'minimized':
            hashed.append(path.name)
        return original(path)
    monkeypatch.setattr(native_exec, 'cached_sha256', digest)
    monkeypatch.setattr(concrete_stream, '_sha256', lambda path: pytest.fail('duplicate corpus hashing'))
    receipt = admit_plan(SimpleNamespace(concrete=world.run, plan=source), allow_k0=fallback)
    assert receipt['k0_fallback'] is fallback
    assert hashed == (['0_input'] if fallback else [])


@pytest.mark.parametrize('changed', ['plan', 'actions'])
def test_shared_manifest_detects_frozen_action_and_plan_changes(world, changed):
    prepared = _shared_preparation(world)
    value = prepared.load()
    assert prepared.load() == value
    if changed == 'plan':
        prepared.path('plan', value).write_text('{"changed": true}')
    else:
        (prepared.path('workdir', value) / 'destinations').write_text('1\n0\n')
    with pytest.raises(ValueError, match='observation plan changed' if changed == 'plan' else 'action order changed'):
        prepared.load()


def test_shared_failed_build_retries_privately_but_never_over_active_writer(world, monkeypatch):
    import time
    from taosc_llm.incremental import preparation as shared
    prepared = _shared_preparation(world)
    attempts = []
    active = SimpleNamespace(value=False)
    def start(preparation, name, argv):
        preparation.generation.mkdir()
        (preparation.generation / 'retained').write_text(str(len(attempts)))
        owner = preparation.logs / 'build.log.owner.json'
        owner.parent.mkdir()
        owner.write_text('{}')
        attempts.append(preparation.generation)
        return SimpleNamespace(poll=lambda: 7 if len(attempts) == 1 else 0)
    monkeypatch.setattr(shared.Preparation, 'start', start)
    monkeypatch.setattr(shared.OwnedProcess, 'writer_active', lambda record: active.value)
    monkeypatch.setattr(shared, 'load_generation', lambda path, run:
        SimpleNamespace(generation_id='a' * 64, destination=0, manifest={}))
    with pytest.raises(ValueError, match='build exited 7'):
        prepared.generation(0, deadline=time.monotonic() + 1)
    active.value = True
    with pytest.raises(shared.ProcessOwnershipError, match='duplicate writer'):
        prepared.generation(0, deadline=time.monotonic() + 1)
    active.value = False
    artifact = prepared.generation(0, deadline=time.monotonic() + 1)
    assert artifact == attempts[1] and attempts[0] != attempts[1]
    assert (attempts[0] / 'retained').read_text() == '0'
    assert prepared.generation(0, deadline=time.monotonic() + 1) == artifact
    assert len(attempts) == 2
    import hashlib
    value = prepared.load()
    plan = prepared.path('plan', value)
    plan.write_text('{"changed": true}')
    value['plan_sha256'] = hashlib.sha256(plan.read_bytes()).hexdigest()
    prepared.manifest.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='generation observation plan changed'):
        prepared.generation(0, deadline=time.monotonic() + 1)
    assert len(attempts) == 2


def test_shared_warm_clock_belongs_to_attempt_not_preparation(world, monkeypatch):
    from taosc_llm.incremental import preparation as shared
    prepared = _shared_preparation(world)
    clock = SimpleNamespace(now=10.)
    monkeypatch.setattr(shared, 'time', SimpleNamespace(monotonic=lambda: clock.now,
        time=lambda: 1000 + clock.now))
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    limits = Limits(end=100, collect=80, search=90, drain=1, cleanup=1)
    options = dict(preparation=prepared.manifest, limits=limits,
                   execution_policy=prepared.load()['execution_policy'])
    first_clock = world.root / 'first-attempt' / 'warm-clock.json'
    monkeypatch.setenv('BINRADAR_EXPERIMENT_WARM_CLOCK', str(first_clock))
    for name in ('no-llm', 'llm'):
        owner = Coordinator(world.root / name, **options)
        with Journal(owner.output, owner._identity(), limits) as journal:
            owner.journal = journal
            assert owner._warm_deadline() == 7210.
        clock.now += 1
    monkeypatch.setenv('BINRADAR_EXPERIMENT_WARM_CLOCK', str(world.root / 'second-attempt' / 'warm-clock.json'))
    owner = Coordinator(world.root / 'fresh', **options)
    with Journal(owner.output, owner._identity(), limits) as journal:
        owner.journal = journal
        assert owner._warm_deadline() == 7212.
    resumed = Coordinator(world.root / 'no-llm', **options)
    with Journal(resumed.output, resumed._identity(), limits) as journal:
        resumed.journal = journal
        assert resumed._warm_deadline() == 7210.
        assert journal.get('warm_clock') == str(first_clock)


def test_historical_journal_keeps_default_search_identity_and_rejects_nondefault(tmp_path):
    output = tmp_path / 'historical'
    owner = Coordinator(output, source=tmp_path, system_only=True)
    identity = owner._identity()
    for key in ('execution_policy', 'preparation', 'allow_k0_fallback', 'max_destinations'):
        identity.pop(key)
    identity['search'] = {'mode': 'no-llm'}
    with Journal(output, identity):
        pass
    resumed = Coordinator(output, source=tmp_path, system_only=True,
        search={'mode': 'no-llm', 'statement': None, 'max_atoms': 1024, 'beam_width': 12,
                'rounds': 4, 'provider_env': None, 'weakness': None})
    with Journal(output, resumed._identity()):
        pass
    with pytest.raises(ValueError, match='contradicts named resume'):
        Coordinator(output, source=tmp_path, system_only=True, case_timeout=180)
    changed = Coordinator(output, source=tmp_path, system_only=True, search={'mode': 'manual'})
    with pytest.raises(ValueError, match='incompatible coordinator identity'):
        Journal(output, changed._identity())


@pytest.mark.parametrize('contents', [None, '0\n', '8192\n', 'invalid\n'])
def test_shared_owner_publishes_after_plan_without_stack_stage(world, monkeypatch, contents):
    from taosc_llm.incremental import preparation as shared
    source = world.root / 'init-owner'
    source.mkdir()
    (source / 'input').mkdir()
    (source / 'input' / 'seed').write_bytes(b'input')
    (source / 'generate-concrete.env').write_text(
        'BINARY=example\nPOC_DIR=input\nPOC_INPUT=input/seed\nTEST_CMD=@@\nPATCH_LOC=0x401000\n')
    for name, value in (('example.orig', 'binary identity only'),
                        ('patch-location', '0x401000\n'), ('destinations', '0\n1\n')):
        (source / name).write_text(value)
    if contents is not None:
        (source / 'stack-size').write_text(contents)
    monkeypatch.setenv('TAOSC_GUARD', str(world.root / 'absent-helper'))
    world.commit(0)
    world.writer.close('done')
    coord = Coordinator(world.root / 'new-shared', source=source)
    coord.owned_names.add('concrete')
    coord.completed_processes['concrete'] = 0
    monkeypatch.setattr(coord, '_restore_processes', lambda: None)
    stages = []
    def stage(name, argv, timeout):
        stages.append(name)
        assert name in ('setup', 'plan')
        if name == 'setup':
            coord.preparation.concrete.symlink_to(world.run, target_is_directory=True)
        else:
            identity = world.generation.manifest['run']['identity']
            coord.preparation.plan.parent.mkdir(parents=True)
            coord.preparation.plan.write_text(json.dumps({'schema_version': 1,
                'artifact_orig_sha256': identity['original_sha256'],
                'patch_location': identity['patch_location'],
                'analysis_status': 'no_additional_separating_slot', 'slots': []}))
        return True
    monkeypatch.setattr(coord, '_stage', stage)
    result = shared.run_preparation(coord)
    assert result['status'] == 'prepared'
    value = shared.SharedPreparation(result['preparation']).load()
    assert value['format'] == 'gpe-shared-preparation-v2' and value['status'] == 'closed'
    assert value['admission']['k0_fallback'] is False
    assert 'stack_preparation' not in value
    assert not (coord.preparation.workdir / 'stack-size').exists()
    assert stages == ['setup', 'plan']


@pytest.mark.parametrize('closure', ['done', 'failed', 'cancelled', 'incomplete', 'bounded', 'timeout', 'cleanup'])
def test_shared_owner_records_actual_producer_and_cleanup_closure(world, monkeypatch, closure):
    from taosc_llm.incremental import preparation as shared
    source = world.root / 'init-owner'
    source.mkdir()
    output = world.root / 'owner'
    coord = Coordinator(output, source=source, limits=Limits(
        end=.3, collect=.02, search=.2, drain=.05, cleanup=.02), poll_interval=.005)
    prepared = _shared_preparation(world, root=output, policy=coord.execution_policy, status='ready')
    saved_owner = prepared.load()
    saved_owner['owner'] = {'pid': 99999999}
    prepared.manifest.write_text(json.dumps(saved_owner))
    world.commit(0)
    code = SimpleNamespace(value=None if closure in ('bounded', 'timeout') else (1 if closure == 'failed' else 0))
    if closure in ('done', 'failed', 'cancelled', 'cleanup'):
        world.writer.close('done' if closure == 'cleanup' else closure)
    def stop_signal(signum):
        import os
        assert prepared._state()['owner']['pid'] == os.getpid()
        if closure != 'timeout':
            world.writer.close('cancelled')
            code.value = 130
    def stop(deadline):
        if closure == 'timeout':
            raise TimeoutError('concrete cleanup deadline')
        if code.value is None:
            stop_signal(None)
        return code.value
    coord.processes['concrete'] = SimpleNamespace(poll=lambda: code.value, stop=stop)
    coord.owned_names.add('concrete')
    monkeypatch.setattr(coord, '_restore_processes', lambda: None)
    monkeypatch.setattr(coord, '_stage', lambda *args: True)
    def cleanup():
        if closure == 'cleanup':
            raise TimeoutError('bounded cleanup incomplete')
    monkeypatch.setattr(coord, '_stop_all', cleanup)
    original = shared.Preparation
    def preparation(source, root, **kwargs):
        value = original(source, root, **kwargs)
        value.concrete = world.run
        return value
    monkeypatch.setattr(shared, 'Preparation', preparation)
    monkeypatch.setattr(original, 'stage_source', lambda preparation: preparation.workdir)
    result = shared.run_preparation(coord)
    expected = 'prepared' if closure in ('done', 'bounded') else 'partial'
    assert result['status'] == expected
    saved = prepared.load()
    assert saved['status'] == ('closed' if expected == 'prepared' else 'partial')
    if closure == 'cleanup':
        assert result['cleanup_gaps'] == {'owner': 'bounded cleanup incomplete'}
    elif expected == 'partial':
        assert 'concrete' in result['reason']
    assert result['verified'] is False


@pytest.mark.parametrize('shared', [False, True])
def test_resumed_generation_restores_k0_scope_plan_stack_and_workdir(world, monkeypatch, shared):
    from taosc_llm.incremental.producers import Preparation
    monkeypatch.setattr(module, 'load_generation', lambda path, run: world.generation)
    prepared = _shared_preparation(world)
    value = prepared.load()
    output = world.root / 'consumer'
    options = ({'preparation': prepared.manifest} if shared else {
        'source': prepared.path('workdir', value),
        'generation': world.generation.artifact.parent, 'concrete_run': world.run})
    owner = Coordinator(output, **options)
    with Journal(output, owner._identity()) as journal:
        owner.journal = journal
        owner.root = output / 'runs' / 'saved'
        owner.preparation = Preparation(owner.source, owner.root,
                                        execution_policy=owner.execution_policy)
        journal.set('plan_admission', value['admission'])
        journal.set('generation_path', str(world.generation.artifact.parent))
    resumed = Coordinator(output, **options)
    with Journal(output, resumed._identity()) as journal:
        resumed.journal = journal
        resumed.root = output / 'runs' / 'saved'
        resumed.preparation = Preparation(resumed.source, resumed.root,
                                          execution_policy=resumed.execution_policy)
        resumed.generation_path = world.generation.artifact.parent
        resumed.concrete_run = world.run
        monkeypatch.setattr(resumed, '_launch', lambda *args: pytest.fail('K0 resumed a FUNCTION producer'))
        assert resumed._prepare()
        assert resumed.system_only
        assert resumed.preparation.plan == prepared.path('plan', value)
        assert journal.get('plan_admission') == value['admission']
        if shared:
            assert resumed.preparation.workdir == prepared.path('workdir', value)
            assert resumed.preparation.concrete == world.run
            (resumed.preparation.workdir / 'stack-size').write_text('invalid\n')
            assert resumed._prepare()
            (resumed.preparation.workdir / 'stack-size').unlink()
            assert resumed._prepare()


@pytest.mark.parametrize('status', ['prepared', 'partial', 'infrastructure_error'])
def test_prepare_cli_distinguishes_clean_bound_from_partial_owner(tmp_path, monkeypatch, capsys, status):
    from taosc_llm.incremental import __main__ as cli
    monkeypatch.setattr(cli, '_operate', lambda args: {'status': status, 'verified': False})
    arguments = ['prepare', '--output', str(tmp_path / 'preparation')]
    if status == 'prepared':
        cli.main(arguments)
    else:
        with pytest.raises(SystemExit) as stopped:
            cli.main(arguments)
        assert stopped.value.code == 1
    assert json.loads(capsys.readouterr().out)['status'] == status


def test_fresh_direct_shared_consumer_ignores_legacy_clock_but_named_resume_retains_it(world, monkeypatch):
    from taosc_llm.incremental import preparation as shared
    prepared = _shared_preparation(world)
    clock = SimpleNamespace(now=10.)
    monkeypatch.setattr(shared, 'time', SimpleNamespace(monotonic=lambda: clock.now,
        time=lambda: 1000 + clock.now))
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.delenv('BINRADAR_EXPERIMENT_WARM_CLOCK', raising=False)
    legacy = prepared.root / 'warm-clock.json'
    assert prepared.warm_deadline(7200., clock=legacy) == 7210.
    options = dict(preparation=prepared.manifest)
    output = world.root / 'historical-consumer'
    historical = Coordinator(output, **options)
    with Journal(output, historical._identity()) as journal:
        journal.set('warm_started', journal.elapsed())
    clock.now = 20.
    fresh = Coordinator(world.root / 'fresh-consumer', **options)
    fresh.root = fresh.output / 'runs' / 'new'
    with Journal(fresh.output, fresh._identity()) as journal:
        fresh.journal = journal
        assert fresh._warm_deadline() == 7220.
        assert journal.get('warm_clock') != str(legacy)
    resumed = Coordinator(output, **options)
    with Journal(output, resumed._identity()) as journal:
        resumed.journal = journal
        assert resumed._warm_deadline() == 7210.
        assert journal.get('warm_clock') == str(legacy)


def test_historical_case_limits_resume_without_relabelling_or_repeated_scans(world):
    from binradar.gpe_policy import resolve_execution_policy
    from taosc_llm.incremental.evaluation import EpochEvaluator
    from taosc_llm.incremental.store import EvidencePool
    world.commit(0)
    world.control.allow(0)
    with world.runner(workers=1, timeout=.5) as runner:
        runner.drain()
    policy = resolve_execution_policy(None, options={'case_timeout': .5}, environ={})
    queries = []
    world.pool._connection.set_trace_callback(queries.append)
    with EpochEvaluator(world.pool, world.root / 'historical-limits', execution_policy=policy) as engine:
        assert engine._evaluator.context == world.pool.context
        engine.configure_policy(policy)
        engine.configure_policy(policy)
    assert len([query for query in queries if 'FROM cases WHERE rowid>' in query]) == 1
    world.pool._connection.set_trace_callback(None)
    with EvidencePool(world.pool.root, world.generation, readonly=True, execution_policy=policy) as restored:
        assert restored.context == world.pool.context
        assert restored.execution_policy is None
    incompatible = resolve_execution_policy(None, options={'case_timeout': 180}, environ={})
    with pytest.raises(ValueError, match='execution policy differs from frozen evidence'):
        world.pool.evaluation_policy(incompatible)
    world.commit(1, normal=True)
    with world.runner(timeout=.75) as runner:
        runner.ingest()
    queries.clear()
    world.pool._connection.set_trace_callback(queries.append)
    with pytest.raises(ValueError, match='execution policy differs from frozen evidence'):
        world.pool.evaluation_policy(policy)
    world.pool._connection.set_trace_callback(None)
    checked = [query for query in queries if 'FROM cases WHERE rowid>' in query]
    assert len(checked) == 1 and 'rowid>1' in checked[0]


def test_expired_shared_generation_creates_no_build_output(world, monkeypatch):
    from taosc_llm.incremental import preparation as shared
    prepared = _shared_preparation(world)
    monkeypatch.setattr(shared, 'time', SimpleNamespace(monotonic=lambda: 10.))
    with pytest.raises(TimeoutError, match='admission deadline'):
        prepared.generation(0, deadline=10.)
    assert not (prepared.root / 'generations').exists()
    lock = prepared.root / 'expired-lock' / 'build.lock'
    with pytest.raises(TimeoutError, match='lock deadline'):
        with shared._lock(lock, 9.):
            pytest.fail('expired lock admitted a builder')
    assert not lock.parent.exists()


def test_shared_generation_timeout_reaps_and_allows_private_retry(world, monkeypatch):
    from taosc_llm.incremental import preparation as shared
    prepared = _shared_preparation(world)
    clock = SimpleNamespace(now=1.)
    attempts, stops = [], []
    monkeypatch.setattr(shared, 'time', SimpleNamespace(monotonic=lambda: clock.now,
        sleep=lambda delay: setattr(clock, 'now', clock.now + delay)))
    def start(preparation, name, argv):
        attempts.append(preparation.generation)
        preparation.generation.mkdir()
        owner = preparation.logs / 'build.log.owner.json'
        owner.parent.mkdir()
        owner.write_text('{}')
        state = SimpleNamespace(code=None if len(attempts) == 1 else 0)
        def stop(deadline, *, cooperative):
            stops.append((deadline, cooperative))
            assert deadline == clock.now + 2.
            state.code = -9
            return state.code
        return SimpleNamespace(poll=lambda: state.code, stop=stop)
    monkeypatch.setattr(shared.Preparation, 'start', start)
    monkeypatch.setattr(shared.OwnedProcess, 'writer_active', lambda record: False)
    monkeypatch.setattr(shared, 'load_generation', lambda path, run:
        SimpleNamespace(generation_id='a' * 64, destination=0, manifest={}))
    with pytest.raises(TimeoutError, match='build deadline'):
        prepared.generation(0, deadline=1.01)
    assert stops[0][0] == pytest.approx(3.01)
    assert stops[0][1] is False
    artifact = prepared.generation(0, deadline=2.)
    assert artifact == attempts[1] and artifact != attempts[0]
    assert attempts[0].exists()


@pytest.mark.parametrize('terminal', [False, True])
def test_shared_owner_loss_is_refreshed_during_consumer_run(world, monkeypatch, terminal):
    from taosc_llm.incremental import preparation as shared
    from types import SimpleNamespace
    clock = [100.]
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    prepared = _shared_preparation(world, status='ready')
    owner = Coordinator(world.root / 'consumer-live', preparation=prepared.manifest)
    owner._refresh_preparation_gaps()
    assert not owner.gaps
    value = prepared._state()
    monkeypatch.setattr(shared, '_identity', lambda pid: None)
    if terminal:
        world.writer.close('done')
    owner._refresh_preparation_gaps()
    assert not owner.gaps
    clock[0] += 1.
    owner._refresh_preparation_gaps()
    assert ('concrete' in owner.gaps) is not terminal
    value.update(status='partial', gaps={'concrete': 'producer-failed'},
        cleanup_gaps={'owner': 'bounded cleanup incomplete'})
    prepared.manifest.write_text(json.dumps(value))
    clock[0] += 1.
    owner._refresh_preparation_gaps()
    assert owner.gaps['preparation'] == 'shared-preparation-partial'
    assert owner.gaps['preparation:concrete'] == 'producer-failed'
    assert owner.gaps['preparation-cleanup:owner'] == 'bounded cleanup incomplete'


def test_empty_unbound_pool_binds_nondefault_policy_before_warming(world):
    from binradar.gpe_policy import resolve_execution_policy
    from taosc_llm.incremental.store import EvidencePool
    policy = resolve_execution_policy(None, options={'case_timeout': 180, 'memory_mb': 12288}, environ={})
    original = world.pool.context
    assert world.pool.evaluation_policy(policy) == policy
    assert world.pool.context != original
    context = world.pool.context
    with EvidencePool(world.pool.root, world.generation, readonly=True) as reopened:
        assert reopened.context == context and reopened.execution_policy == policy
    world.commit(0)
    world.control.allow(0)
    with world.runner(workers=1, timeout=180, memory_mb=12288, execution_policy=policy) as runner:
        runner.drain()
    assert world.pool.case('system:0').state == 'usable'


def test_epoch_reconfiguration_keeps_candidate_cache_and_closes_old_engine(world, monkeypatch):
    from binradar.gpe_policy import resolve_execution_policy
    from taosc_llm.incremental.evaluation import EpochEvaluator
    from taosc_llm.incremental.store import EvidencePool
    saved = resolve_execution_policy(None, environ={})
    policy = resolve_execution_policy(None, options={'warm_timeout': 7}, environ={})
    closed = []
    with EvidencePool(world.root / 'cache-policy-pool', world.generation,
            create=True, execution_policy=saved) as pool:
        with EpochEvaluator(pool, world.root / 'configured-cache') as engine:
            previous = engine._evaluator
            close = previous.close
            monkeypatch.setattr(previous, 'close', lambda: (closed.append(previous), close())[-1])
            engine.configure_policy(policy)
            assert closed == [previous]
            assert engine._evaluator._cache.limit == 64 * 1024 * 1024


def test_warm_closes_thread_engines_and_does_not_invent_completion_cutoff(world, monkeypatch):
    world.commit(0)
    terminal = b'[minimizer] [done]\n'
    with (world.run / 'minimizer.sbsv').open('ab') as stream:
        stream.write(terminal)
    world.writer.append(terminal)
    world.writer.close('done')
    world.control.allow(0)
    with world.runner(workers=1) as runner:
        result = runner.drain()
        engines = tuple(runner._evaluators)
        closed = []
        for engine in engines:
            close = engine.close
            monkeypatch.setattr(engine, 'close', lambda engine=engine, close=close:
                (closed.append(engine), close())[-1])
    assert engines and closed == list(engines)
    assert result['cutoff_reason'] is None
    runner.deadline = 0.
    assert runner.summary()['cutoff_reason'] is None


def test_warm_cutoff_reason_stays_at_first_expired_boundary(world, monkeypatch):
    clock = SimpleNamespace(now=10.)
    monkeypatch.setattr(warm, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    with world.runner(deadline=11., soft_deadline=12.) as runner:
        runner.pump()
        clock.now = 11.
        assert runner.pump()['cutoff_reason'] == 'hard-deadline'
        clock.now = 13.
        assert runner.summary()['cutoff_reason'] == 'hard-deadline'


@pytest.mark.parametrize('multiple', [False, True])
def test_shared_build_timeout_is_partial_not_infrastructure(world, monkeypatch, multiple):
    from taosc_llm.incremental.producers import Preparation
    prepared = _shared_preparation(world)
    owner = Coordinator(world.root / 'timeout-consumer', preparation=prepared.manifest,
        destination=None if multiple else 0, search={'mode': 'no-llm', 'fixed_first': False})
    with Journal(owner.output, owner._identity()) as journal:
        owner.journal = journal
        owner.root = owner.output / 'run'
        owner.preparation = Preparation(owner.source, owner.root, execution_policy=owner.execution_policy)
        def timeout(*args, **kwargs):
            raise TimeoutError('shared generation build deadline')
        monkeypatch.setattr(owner.shared_preparation, 'generation', timeout)
        monkeypatch.setattr(owner, '_stage_output', lambda *args: None)
        assert not owner._prepare()
        assert owner.gaps['build'] == 'stage-deadline'
        if multiple:
            assert journal.get('destination_trials')['trials'][0]['status'] == 'partial'


@pytest.mark.parametrize('via_cli', [False, True])
@pytest.mark.parametrize('mount', [True, False])
def test_preparation_namespace_boolean_option_and_scheduling_reuse(world, mount, via_cli):
    from binradar.gpe_policy import resolve_execution_policy
    from taosc_llm.incremental.__main__ import _parser
    from taosc_llm.incremental.preparation import argument_policy
    saved = resolve_execution_policy(None, options={'mount_namespace': mount}, environ={})
    prepared = _shared_preparation(world, policy=saved)
    args = _parser().parse_args(['coordinate', '--output', str(world.root / 'fresh-policy'),
        '--preparation', str(prepared.manifest), '--planner-timeout', '12', '--warm-timeout', '13',
        '--mount-namespace' if mount else '--no-mount-namespace'])
    policy = argument_policy(args)
    owner = (Coordinator(args.output, preparation=prepared.manifest, execution_policy=policy)
        if via_cli else Coordinator(args.output, preparation=prepared.manifest,
            planner_timeout=12, warm_timeout=13, mount_namespace=mount))
    assert owner.execution_policy == policy
    assert owner.planner_timeout == 12 and owner.warm_timeout == 13
    assert policy['subject'] == saved['subject']
    for section in ('requested', 'effective', 'origins'):
        for field in saved[section]:
            if field not in ('planner_timeout', 'warm_timeout', 'mount_namespace'):
                assert policy[section][field] == saved[section][field]
    assert policy['origins']['warm_timeout'] == 'option'
    assert saved['origins']['warm_timeout'] == 'default'
    args.mount_namespace = not mount
    with pytest.raises(ValueError, match='prepared execution policy differs'):
        argument_policy(args)


def test_direct_warm_omitted_limits_follow_saved_generation_policy(world, monkeypatch):
    from binradar.gpe_policy import resolve_execution_policy
    from taosc_llm.incremental import __main__ as cli
    policy = resolve_execution_policy(None, options={'case_timeout': 180, 'memory_mb': 12288}, environ={})
    world.pool.evaluation_policy(policy)
    args = cli._parser().parse_args(['warm', '--generation', str(world.generation.artifact.parent),
        '--concrete-run', str(world.run), '--pool', str(world.pool.root)])
    calls = []
    original = cli.WarmRunner
    def runner(*args, **kwargs):
        calls.append((kwargs['timeout'], kwargs['memory_mb']))
        return original(*args, **kwargs)
    monkeypatch.setattr(cli, 'WarmRunner', runner)
    assert args.case_timeout is None and args.memory_mb is None
    cli._warm(world.pool, args)
    assert calls == [(180., 12288)]
