"""Direct publication over inert generation metadata and benign synthetic BRGC.

No target binary, benchmark input, provider, compiler or copied executable is used.
The native GPE descriptor interpreter supplies the synthetic branch observations.
"""
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

import pytest

from binradar.general_patch import Plan
from binradar.gpe_capture import (
    Frame, decode_manifest, decode_program, encode_binding, encode_capture,
    encode_manifest, evaluate_program,
)
from binradar.gpe_evaluation import BranchLog, Evaluation, Evaluator, NATIVE_POLICY, Outcome, Oracle, Selection
from binradar.gpe_generation import Generation, _capture_binding, _plan_fields
from taosc_llm.incremental.evaluation import _digest
from taosc_llm.incremental.model import Candidate
from taosc_llm.incremental.publication import publish, validate_publication, withdraw
from taosc_llm.incremental.session import Session
from taosc_llm.incremental.store import EvidencePool


def statement(expression):
    return f'if ({expression}) goto error_handling;'


@pytest.fixture
def world(tmp_path, monkeypatch):
    directory = tmp_path / 'generation'
    directory.mkdir()
    artifact = directory / 'benign.brgpatched'
    artifact.write_bytes(b'inert publication identity; never an executable')
    plan = Plan()
    observation = {'plan_sha256': '0' * 64}
    providers = {'allocator': None, 'quarantine_bytes': 0}
    binding = _capture_binding(plan, 0x1000, 0, observation, providers, 'e' * 64)
    runtime = directory / 'gpe-runtime.brgm'
    runtime.write_bytes(encode_manifest(binding))
    manifest = {
        'schema_version': 1, 'gpe_version': 1, 'brgc_version': 1, 'selector_version': 1,
        'artifact': artifact.name, 'runtime_manifest': runtime.name,
        'files': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in (artifact, runtime)},
        'run': {'run_id': 'benign-source', 'identity': {'invocation': ['@@'],
                'original_sha256': '1' * 64}, 'execution': None},
        'site': {'address': 0x1000}, 'destination': 0,
        'plan': json.loads(json.dumps(_plan_fields(plan))),
        'observation': observation, 'providers': providers,
        'execution_sha256': 'e' * 64, 'brgc_binding': encode_binding(binding).hex(),
        'policy': NATIVE_POLICY, 'verified': False,
    }
    manifest['generation_id'] = _digest(manifest)
    (directory / 'generation.json').write_text(json.dumps(manifest))
    generation = Generation(manifest['generation_id'], artifact, plan, 0, binding, manifest)
    stack = ExitStack()
    pool = stack.enter_context(EvidencePool(tmp_path / 'pool', generation, create=True))
    executions = []

    def execute(engine, case, candidate):
        # An authenticated synthetic observation, not execution of the inert file.
        executions.append(case.identity)
        frame = Frame(engine.generation.plan, id=candidate.id, iteration=candidate.iteration,
                      regs=(int(case.input_path.read_text()),) + (0,) * 15)
        branch = evaluate_program(decode_program(candidate.descriptor, engine.generation.plan), frame)
        frame = replace(frame, branch=branch)
        record = engine.recording(case, candidate,
            capture=encode_capture(engine.binding, [frame]),
            branch_log=BranchLog(candidate, (branch,), True), completed=True,
            outcome=Outcome('normal', 128))
        return replace(engine.compare(case, candidate, record), source='executed')

    monkeypatch.setattr(Evaluator, '_execute_system', execute)
    count = 0

    def admit(value=1, *, usable=True, target=False):
        nonlocal count
        count += 1
        path = tmp_path / f'input-{count}'
        path.write_text(str(value))
        case = pool.evaluator.system_case(path, oracle=Oracle('normal', 128))
        case_id = f'system:{count}'
        pool.admit_cases([{'case_id': case_id, 'case': case,
            'original': {'classification': 'target_crash' if target else 'normal'},
            'order': count, 'representative': False}])
        if usable:
            pool.begin(case_id)
            neutral = pool.evaluator.selection(statement('false'), id=0)
            frame = Frame(plan, regs=(value,) + (0,) * 15)
            outcome = Outcome('signal', 11) if target else Outcome('normal', 128)
            recording = pool.evaluator.recording(case, neutral,
                capture=encode_capture(binding, [frame]),
                branch_log=BranchLog(neutral, (0,), True), completed=True, outcome=outcome)
            pool.finish(case_id, state='usable', reason=None,
                neutral={'alignment': 'crash-outcome-only' if target else 'normal',
                         'outcome': {'kind': outcome.kind, 'value': outcome.value}, 'hits': 1},
                recording=recording)
        return case_id

    def session():
        epoch = pool.seal()
        return stack.enter_context(Session(pool, epoch_id=epoch.epoch_id,
            output=tmp_path / 'output', cache_dir=tmp_path / 'cache'))

    yield SimpleNamespace(pool=pool, generation=generation, admit=admit,
                          session=session, executions=executions, root=tmp_path)
    stack.close()


def assert_withdrawn(session):
    assert not (session.output / 'candidate.json').exists()
    assert not (session.output / 'candidate.brgm').exists()
    assert not (session.output / 'selector.json').exists()


def test_exact_direct_activation_and_brgm_without_rebuild_or_copy(world, monkeypatch):
    world.admit()
    session = world.session()
    report = session.evaluate(statement('rax == 0'))
    before = world.generation.artifact.read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail('publication must not compile a binary or copy an executable')

    monkeypatch.setattr('subprocess.run', forbidden)
    monkeypatch.setattr('shutil.copyfile', forbidden)
    monkeypatch.setattr('shutil.copy2', forbidden)
    record = publish(session, report)
    validate_publication(session, record)
    assert record['artifact'] == {'path': str(world.generation.artifact),
                                 'sha256': hashlib.sha256(before).hexdigest()}
    assert world.generation.artifact.read_bytes() == before
    assert record['activation'] == {'PATCH_ID': '1', 'TAOSC_PRED': report.descriptor.hex()}
    selector = json.loads((session.output / 'selector.json').read_text())
    assert selector['mode'] == 'direct'
    assert selector['id'] == 1 and selector['iteration'] == 0
    table = decode_manifest((session.output / 'candidate.brgm').read_bytes())
    assert table['binding'] == world.generation.binding
    assert dict(table['candidates']) == {1: report.descriptor}
    assert record['evaluation_id'] == report.evaluation_id
    assert record['source'] == world.generation.manifest['run']
    assert record['providers'] == world.generation.manifest['providers']
    assert record['verified'] is False and record['verification'] == 'not_run'
    assert world.executions == []


def test_paired_publications_keep_one_explicit_concrete_producer(world):
    concrete_run = world.root / 'shared-producer'
    concrete_run.mkdir()
    world.pool.set_metadata('concrete_run', str(concrete_run))
    world.admit()
    no_llm = world.session()
    first = publish(no_llm, no_llm.evaluate(statement('rax == 0'), origin='no-llm'))
    with Session(world.pool, epoch_id=no_llm.epoch_id,
                 output=world.root / 'paired-llm/search',
                 cache_dir=world.root / 'paired-llm/cache') as llm:
        second = publish(llm, llm.evaluate(statement('rax == 0'), origin='llm'))
        validate_publication(llm, second)
        assert not (llm.output.parent / 'concrete').exists()
        assert second['concrete_run'] == first['concrete_run'] == str(concrete_run)
        assert second['generation_id'] == first['generation_id']
        assert second['epoch_id'] == first['epoch_id']
        assert second['verified'] is first['verified'] is False
    validate_publication(no_llm, first)


def test_canonical_statement_and_local_alias_keep_evaluated_program(world):
    world.admit()
    session = world.session()
    candidate = Candidate.create(world.pool, statement('rax == 0'), 'manual')
    raw = session.evaluator.evaluate(session.epoch_id,
        Selection(candidate.descriptor, id=91, iteration=0, statement=candidate.statement))
    candidate = replace(candidate, statement='if ( (rax == 0) ) goto error_handling;')
    report = session.assess(candidate, raw)
    session.archive.record(report)
    record = publish(session, report)
    assert record['activation']['PATCH_ID'] == '1'
    assert decode_manifest((session.output / 'candidate.brgm').read_bytes())['candidates'][1] == candidate.descriptor
    other = Candidate.create(world.pool, statement('rax == 1'), 'manual')
    with pytest.raises(ValueError):
        publish(session, replace(report, candidate=replace(other, id=candidate.id)))
    validate_publication(session, record)


@pytest.mark.parametrize('change', ['member', 'descriptor', 'epoch', 'generation', 'qualification'])
def test_changed_assessment_or_identity_cannot_publish(world, change):
    world.admit()
    world.admit(2)
    session = world.session()
    report = session.evaluate(statement('rax == 0'))
    record = publish(session, report)
    if change == 'member':
        bad = replace(report, rows=report.rows[:-1])
    elif change == 'descriptor':
        bad = replace(report, candidate=replace(report.candidate, statement=statement('true')))
    elif change == 'epoch':
        bad = replace(report, epoch_id='epoch:stale')
    elif change == 'generation':
        bad = replace(report, generation_id='f' * 64)
    else:
        bad = replace(report, qualification={**report.qualification, 'repairs': 900})
    with pytest.raises(ValueError):
        publish(session, bad)
    validate_publication(session, record)


def test_offline_unknown_empty_and_trapped_are_not_candidates(world, monkeypatch):
    world.admit()
    session = world.session()
    offline = session.evaluate(statement('rax == 0'), execute=False)
    with pytest.raises(ValueError):
        publish(session, offline)
    monkeypatch.setattr(Evaluator, '_execute_system',
        lambda *args: Evaluation('unavailable', 'unavailable', 'fixture-runtime-unavailable'))
    unknown = session.evaluate(statement('true'))
    assert unknown.rows and all(row.outcome is None for row in unknown.rows)
    with pytest.raises(ValueError):
        publish(session, unknown)
    trapped = session.evaluate(statement('1 / (rax - 1) == 0'))
    assert trapped.rejected
    with pytest.raises(ValueError):
        publish(session, trapped)
    assert_withdrawn(session)


def test_empty_sealed_scope_cannot_publish(world):
    session = world.session()
    report = session.evaluate(statement('false'))
    with pytest.raises(ValueError):
        publish(session, report)
    assert_withdrawn(session)


def test_partial_known_report_keeps_unknown_rows_and_exclusions(world, monkeypatch):
    known = world.admit(1)
    unknown = world.admit(2)
    excluded = world.admit(3, usable=False)
    session = world.session()
    monkeypatch.setattr(Evaluator, '_execute_system',
        lambda *args: Evaluation('unavailable', 'unavailable', 'fixture-runtime-unavailable'))
    report = session.evaluate(statement('rax == 2'))
    record = publish(session, report)
    validate_publication(session, record)
    assert record['coverage'] == 'partial' and record['evaluation_status'] == 'partial'
    assert {row['id'] for row in record['report']['rows']} == {known, unknown}
    assert next(row for row in record['report']['rows'] if row['id'] == unknown)['outcome'] is None
    assert record['report']['exclusions'][0]['case_id'] == excluded
    assert record['summary']['domains']['system']['unknown_outcomes'] == 1
    assert record['verified'] is False


def test_fixed_needs_observed_qualification_but_manual_does_not(world):
    world.admit()
    session = world.session()
    fixed = session.evaluate(statement('rax == 0'), origin='fixed')
    assert fixed.qualification['accepted'] is False
    with pytest.raises(ValueError, match='fixed qualification'):
        publish(session, fixed)
    manual = session.evaluate(statement('rax == 0'), origin='manual')
    record = publish(session, manual)
    assert record['report']['qualification']['accepted'] is False
    validate_publication(session, record)


def test_fixed_fired_target_repair_can_publish(world):
    world.admit(target=True)
    session = world.session()
    report = session.evaluate(statement('true'), origin='fixed')
    assert report.qualification['accepted'] is True
    assert report.qualification['repairs'] == 1
    assert publish(session, report)['candidate']['origin'] == 'fixed'


def test_late_sticky_trap_invalidates_and_withdraws_old_publication(world):
    world.admit(1)
    session = world.session()
    report = session.evaluate(statement('1 / rax == 0'))
    record = publish(session, report)
    world.admit(0)
    later = world.pool.seal()
    # Observe a real semantic trap through D, without changing the pinned session.
    raw = session.evaluator.evaluate(later.epoch_id, report.candidate.selection, execute=False)
    assert raw['candidate_admission']['rejected']
    with pytest.raises(ValueError, match='trap'):
        validate_publication(session, record)
    assert_withdrawn(session)
    with pytest.raises(ValueError, match='trap'):
        publish(session, report)


@pytest.mark.parametrize('name', ['artifact', 'generation.json', 'gpe-runtime.brgm',
                                  'candidate.brgm', 'selector.json'])
def test_changed_frozen_artifact_or_owned_sidecar_is_rejected(world, name):
    world.admit()
    session = world.session()
    record = publish(session, session.evaluate(statement('rax == 0')))
    if name == 'artifact':
        path = world.generation.artifact
    elif name in ('candidate.brgm', 'selector.json'):
        path = session.output / name
    else:
        path = world.generation.artifact.parent / name
    path.write_bytes(path.read_bytes() + b'changed')
    with pytest.raises((ValueError, OSError)):
        validate_publication(session, record)
    assert_withdrawn(session)


@pytest.mark.parametrize('field,value', [
    ('source', {'run_id': 'foreign-source'}),
    ('plan', {'stack_size': 999}),
    ('destination', 0x2000),
    ('providers', {'allocator': 'foreign-provider'}),
    ('evaluation_id', 'foreign-report'),
    ('verified', True),
])
def test_changed_publication_provenance_is_rejected(world, field, value):
    world.admit()
    session = world.session()
    record = publish(session, session.evaluate(statement('rax == 0')))
    changed = {**record, field: value}
    # A changed caller record must not withdraw the valid committed record.
    with pytest.raises(ValueError):
        validate_publication(session, changed)
    validate_publication(session, record)
    # Changing the committed provenance does invalidate owned publication.
    (session.output / 'candidate.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        validate_publication(session, changed)
    assert_withdrawn(session)


def test_owned_files_use_atomic_replacement_and_leave_other_files(world, monkeypatch):
    import taosc_llm.incremental.publication as publication

    world.admit()
    session = world.session()
    first = publish(session, session.evaluate(statement('rax == 0')))
    unrelated = session.output / 'keep.txt'
    unrelated.write_text('caller-owned unrelated output')
    retained = {path.name for path in session.output.iterdir()} - {
        'candidate.json', 'candidate.brgm', 'selector.json'}
    identities = {name: (session.output / name).stat().st_ino
                  for name in ('candidate.json', 'candidate.brgm', 'selector.json')}
    replaced = []
    original = publication.os.replace

    def replace_file(source, destination):
        assert source.parent == destination.parent == session.output
        assert source != destination
        replaced.append(destination.name)
        original(source, destination)

    monkeypatch.setattr(publication.os, 'replace', replace_file)
    second = publish(session, session.evaluate(statement('rax != 1')))
    assert second['descriptor'] != first['descriptor']
    assert replaced == ['candidate.brgm', 'selector.json', 'candidate.json']
    assert all((session.output / name).stat().st_ino != inode for name, inode in identities.items())
    validate_publication(session, second)
    withdraw(session)
    assert_withdrawn(session)
    assert unrelated.read_text() == 'caller-owned unrelated output'
    assert {path.name for path in session.output.iterdir()} == retained


@pytest.mark.parametrize('operation', ['validate', 'publish'])
@pytest.mark.parametrize('same_candidate', [False, True])
def test_stale_caller_preserves_newer_publication(world, operation, same_candidate):
    world.admit(1)
    session = world.session()
    old_report = session.evaluate(statement('rax == 0'))
    old_record = publish(session, old_report)
    world.admit(2)
    epoch = world.pool.seal()
    session.advance(epoch.epoch_id, recheck=False)
    expression = 'rax == 0' if same_candidate else 'rax == 3'
    current = publish(session, session.evaluate(statement(expression)))
    assert current['evaluation_id'] != old_record['evaluation_id']
    assert (current['candidate']['id'] == old_record['candidate']['id']) is same_candidate
    unrelated = session.output / 'keep.txt'
    unrelated.write_text('not publication-owned')
    saved = {name: (session.output / name).read_bytes()
             for name in ('candidate.json', 'selector.json', 'candidate.brgm')}
    with pytest.raises(ValueError):
        if operation == 'validate':
            validate_publication(session, old_record)
        else:
            publish(session, old_report)
    assert {name: (session.output / name).read_bytes() for name in saved} == saved
    assert unrelated.read_text() == 'not publication-owned'
    validate_publication(session, current)


def test_other_candidate_validation_preserves_current_same_epoch_publication(world):
    world.admit()
    session = world.session()
    old = publish(session, session.evaluate(statement('rax == 0')))
    current = publish(session, session.evaluate(statement('rax == 2')))
    with pytest.raises(ValueError, match='identity mismatch'):
        validate_publication(session, old)
    validate_publication(session, current)


@pytest.mark.parametrize('origin', ['no-llm', 'llm'])
def test_fabricated_nonfixed_origin_cannot_publish(world, origin):
    world.admit()
    session = world.session()
    report = session.evaluate(statement('rax == 0'), origin='manual')
    current = publish(session, report)
    fabricated = replace(report, candidate=replace(report.candidate, origin=origin))
    with pytest.raises(ValueError, match='origin provenance'):
        publish(session, fabricated)
    with pytest.raises(ValueError, match='origin provenance'):
        validate_publication(session, {**current, 'origins': sorted(['manual', origin])})
    validate_publication(session, current)


def test_origin_approval_is_exact_report_and_offline_does_not_grant_it(world):
    world.admit(1)
    session = world.session()
    old = session.evaluate(statement('rax == 0'), origin='llm')
    world.admit(2)
    epoch = world.pool.seal()
    session.advance(epoch.epoch_id, recheck=False)
    report = session.evaluate(statement('rax == 0'), origin='manual')
    session.evaluate(statement('rax == 0'), origin='llm', execute=False)
    assert old.candidate.id == report.candidate.id
    assert old.evaluation_id != report.evaluation_id
    current = publish(session, report)
    assert current['origins'] == ['manual']
    fabricated = replace(report, candidate=replace(report.candidate, origin='llm'))
    with pytest.raises(ValueError, match='origin provenance'):
        publish(session, fabricated)
    validate_publication(session, current)


def test_unarchived_host_assessment_cannot_supply_its_own_origin(world):
    world.admit()
    session = world.session()
    candidate = Candidate.create(world.pool, statement('rax == 0'), 'manual')
    raw = session.evaluator.evaluate(session.epoch_id, candidate.selection)
    report = session.assess(candidate, raw)
    with pytest.raises(ValueError, match='origin provenance'):
        publish(session, report)
    assert_withdrawn(session)


@pytest.mark.parametrize('failed_file', ['candidate.brgm', 'selector.json', 'candidate.json'])
def test_failed_replacement_removes_partial_owned_files_only(world, monkeypatch, failed_file):
    import taosc_llm.incremental.publication as publication

    world.admit()
    session = world.session()
    publish(session, session.evaluate(statement('rax == 0')))
    unrelated = session.output / 'keep.txt'
    unrelated.write_text('caller-owned')
    retained = {path.name for path in session.output.iterdir()} - {
        'candidate.json', 'candidate.brgm', 'selector.json'}
    report = session.evaluate(statement('rax == 2'))
    replace_file = publication.os.replace

    def fail_replace(source, destination):
        if destination.name == failed_file:
            raise OSError('synthetic atomic replacement failure')
        replace_file(source, destination)

    monkeypatch.setattr(publication.os, 'replace', fail_replace)
    with pytest.raises(OSError, match='synthetic atomic replacement'):
        publish(session, report)
    assert_withdrawn(session)
    assert unrelated.read_text() == 'caller-owned'
    assert {path.name for path in session.output.iterdir()} == retained


@pytest.mark.parametrize('commit', [None, 'not json', '[]'])
def test_invalid_commit_cleans_owned_sidecars_on_rejection(world, commit):
    world.admit()
    session = world.session()
    report = session.evaluate(statement('rax == 0'))
    current = publish(session, report)
    path = session.output / 'candidate.json'
    if commit is None:
        path.unlink()
    else:
        path.write_text(commit)
    with pytest.raises((ValueError, OSError)):
        validate_publication(session, current)
    assert_withdrawn(session)


def test_nonfixed_incumbent_with_target_crash_and_normal_fire_publishes_consistently(world):
    # Target case precedes normal control, so decide() sees target_crash first
    # while archive fixed_rejections records normal_repair_fired. Restore,
    # assess and publication must agree on the normalized qualification.
    world.admit(1, target=True)
    world.admit(2, target=False)
    session = world.session()
    report = session.evaluate(statement('rax == 2'), origin='no-llm')
    assert report.qualification['reason'] == 'normal_repair_fired'
    assert report.qualification['stop_guard'] is True
    incumbent = session.incumbent
    assert incumbent is not None and incumbent == report
    record = publish(session, incumbent)
    validate_publication(session, record)
    assert record['report']['qualification']['reason'] == 'normal_repair_fired'
    assert record['report']['qualification']['stop_guard'] is True

