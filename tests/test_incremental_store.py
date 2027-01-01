"""Persistent Stage D evidence using inert artifacts and synthetic BRGC only."""
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from binradar import gpe_capture as codec
from binradar.general_patch import Plan
from binradar.gpe_evaluation import (
    BranchLog, Case, Evaluator, NATIVE_POLICY, Oracle, Outcome,
)
from binradar.gpe_generation import Generation
from taosc_llm.incremental.store import (
    EvidencePool, case_from_dict, case_to_dict, recording_from_data, recording_to_data,
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


@pytest.fixture
def generation(tmp_path):
    directory = tmp_path / 'generation'
    directory.mkdir()
    artifact = directory / 'inert.brgpatched'
    artifact.write_bytes(b'benign offline-only artifact, never executed')
    plan = Plan()
    binding = codec.Binding(plan, 0x1000, 0, codec.plan_digest(plan), '0' * 64, 'a' * 64)
    manifest = {'brgc_version': 1, 'selector_version': 1, 'policy': NATIVE_POLICY,
                'run': {'identity': {'invocation': ['@@']}},
                'files': {artifact.name: hashlib.sha256(artifact.read_bytes()).hexdigest()}}
    return Generation('b' * 64, artifact, plan, 0, binding, manifest)


@pytest.fixture
def pool(tmp_path, generation):
    with EvidencePool(tmp_path / 'pool', generation, create=True) as result:
        yield result


def system_entry(pool, tmp_path, name, *, order=0, representative=False, oracle=Oracle()):
    inputs = tmp_path / 'inputs'
    inputs.mkdir(exist_ok=True)
    path = inputs / name
    path.write_bytes(name.encode())
    case = pool.evaluator.system_case(path, oracle=oracle)
    return {'case_id': 'system:' + name, 'case': case,
            'original': {'classification': 'normal', 'producer_row': {'id': name, 'labels': ['original']}},
            'order': order, 'representative': representative}


def function_entry(pool, tmp_path, mutation_id=2, *, resident_id='resident-a', order=0):
    oracle = Oracle('resident-normal', None)
    execution = 'c' * 64
    # Same identity tuple as Evaluator.function_case, with no socket/native execution.
    identity = digest([pool.context, 'FUNCTION', resident_id, execution, mutation_id,
                       oracle.identity, 120.0])
    case = Case(pool.context, identity, 'FUNCTION', oracle, 120.0, 6144,
                endpoint=tmp_path / resident_id / 'replay.sock', resident_id=resident_id,
                execution_sha256=execution, mutation_id=mutation_id)
    return {'case_id': f'function:{resident_id}:{mutation_id}', 'case': case,
            'original': {'reference': {'attempt': 1, 'outcome': 'resident-normal'},
                         'mutation_id': mutation_id}, 'order': order, 'representative': False}


def recording(pool, case, *, iteration=0, complete=True, completed=True, outcome=None,
              actual=None, branches=(0, 0), gap=None):
    actual = actual or replace(pool.evaluator.selection('if (false) goto error_handling;', id=0),
                               iteration=iteration)
    frames = [codec.Frame(pool.generation.plan, id=actual.id, iteration=actual.iteration,
                          branch=branch, regs=(index,) + (0,) * 15)
              for index, branch in enumerate(branches)]
    if outcome is None and completed:
        outcome = Outcome('normal', 0) if case.kind == 'SYSTEM' else Outcome('resident-normal')
    return pool.evaluator.recording(
        case, actual, capture=codec.encode_capture(pool.generation.binding, frames, complete=complete),
        branch_log=BranchLog(actual, tuple(branches), completed, completed and not branches),
        completed=completed, outcome=outcome, gap=gap)


def finish_usable(pool, entry, *, iteration=0):
    if pool.case(entry['case_id']).state == 'pending':
        pool.begin(entry['case_id'])
    record = recording(pool, entry['case'], iteration=iteration)
    evidence_id = pool.finish(entry['case_id'], state='usable', reason=None,
                              neutral={'alignment': 'normal' if entry['case'].kind == 'SYSTEM'
                                       else 'resident-reference',
                                       'outcome': {'kind': record.outcome.kind, 'value': record.outcome.value}},
                              recording=record)
    return evidence_id, record


def test_admission_conflicts_are_atomic_and_duplicates_are_idempotent(pool, tmp_path):
    first = system_entry(pool, tmp_path, 'one', representative=True)
    second = system_entry(pool, tmp_path, 'two', order=1)
    assert pool.admit_cases([first, first], metadata={'cursor': {'seq': 1}}) == [first['case_id']]
    pool.begin(first['case_id'])
    assert pool.admit_cases([first]) == []
    changed = {**first, 'original': {'classification': 'target_crash'}}
    with pytest.raises(ValueError, match='conflicting'):
        pool.admit_cases([second, changed], metadata={'cursor': {'seq': 2}})
    assert [entry.case_id for entry in pool.cases()] == [first['case_id']]
    assert pool.metadata('cursor') == {'seq': 1}
    # Original IDs are obligations, not execution-cache keys. Repeated payloads
    # may reuse execution identity without sharing their admission/warm state.
    alias = {**first, 'case_id': 'system:alias', 'representative': False}
    assert pool.admit_cases([alias]) == ['system:alias']
    assert pool.case('system:alias').case.identity == pool.case(first['case_id']).case.identity
    assert pool.case('system:alias').state == 'pending'
    assert pool.admit_cases([alias]) == []
    foreign = replace(first['case'], context='foreign-context')
    with pytest.raises(ValueError, match='generation/context'):
        pool.admit_cases([{**second, 'case': foreign}])
    assert pool.case(first['case_id']).state == 'started'


def test_claiming_is_bounded_representative_then_priority_then_order(pool, tmp_path):
    entries = [system_entry(pool, tmp_path, 'ordinary', order=1),
               system_entry(pool, tmp_path, 'priority', order=9),
               system_entry(pool, tmp_path, 'poc', order=20, representative=True),
               system_entry(pool, tmp_path, 'remainder', order=2)]
    function = function_entry(pool, tmp_path)
    pool.admit_cases([function, *entries])
    assert pool.claim_pending(0, priority_ids=('system:priority',)) == ()
    claimed = pool.claim_pending(3, priority_ids=(function['case_id'], 'missing',
                                                'system:priority', 'system:priority'))
    assert [entry.case_id for entry in claimed] == ['system:poc', 'system:priority', 'system:ordinary']
    assert all(entry.state == 'started' for entry in claimed)
    assert [entry.case_id for entry in pool.claim_pending(10)] == ['system:remainder']
    assert pool.claim_pending(10) == ()
    assert pool.case(function['case_id']).state == 'pending'
    with pytest.raises(ValueError, match='nonnegative'):
        pool.claim_pending(-1)


def test_fair_queue_is_label_indexed_and_preserves_representative_priority(pool, tmp_path):
    entries = [system_entry(pool, tmp_path, f'target-{i}', order=i,
                            representative=i == 0) for i in range(6)]
    for entry in entries:
        entry['original']['classification'] = 'target_crash'
    normal = system_entry(pool, tmp_path, 'normal', order=20)
    normal['original']['classification'] = 'normal'
    pool.admit_cases([*entries, normal])
    claimed = pool.claim_pending(4, priority_ids=('system:target-5',), next_label='normal')
    assert [entry.case_id for entry in claimed] == [
        'system:target-0', 'system:target-5', 'system:normal', 'system:target-1']
    plan = pool._connection.execute("EXPLAIN QUERY PLAN SELECT case_id FROM cases "
        "WHERE domain='SYSTEM' AND state='pending' "
        "AND json_extract(original_json,'$.classification')=? ORDER BY position,case_id LIMIT 1",
        ('normal',)).fetchall()
    assert any('case_pending_label' in row[3] for row in plan)
    assert all('TEMP B-TREE' not in row[3] for row in plan)


def test_returned_json_and_immutable_case_labels_are_detached(pool, tmp_path):
    entry = system_entry(pool, tmp_path, 'one', representative=True)
    original = json.loads(json.dumps(entry['original']))
    boundary = {'seq': 1, 'nested': ['committed']}
    pool.admit_cases([entry], metadata={'concrete_boundary': boundary})
    boundary['nested'].append('caller mutation')
    entry['original']['producer_row']['labels'].append('caller mutation')
    pool.case(entry['case_id']).original['producer_row']['labels'].append('returned mutation')
    assert pool.case(entry['case_id']).original == original
    pool.metadata('concrete_boundary')['nested'].append('returned mutation')
    assert pool.metadata('concrete_boundary') == {'seq': 1, 'nested': ['committed']}
    pool.begin(entry['case_id'])
    neutral = {'alignment': 'normal', 'nested': {'labels': ['native']}}
    evidence_id = pool.finish(entry['case_id'], state='usable', reason=None, neutral=neutral,
                              recording=recording(pool, entry['case']))
    neutral['nested']['labels'].append('changed')
    observed = pool.case(entry['case_id'], evidence_id)
    observed.neutral['nested']['labels'].append('changed returned')
    assert pool.case(entry['case_id']).neutral['nested']['labels'] == ['native']
    assert pool.case(entry['case_id']).original == original
    policy = {'compare': {'domains': ['SYSTEM']}}
    epoch = pool.seal(policy=policy)
    policy['compare']['domains'].append('FUNCTION')
    exposed = epoch.as_dict()
    exposed['members'].clear()
    exposed['policy']['compare']['domains'].append('changed returned')
    assert epoch.as_dict()['members'] == [{'case_id': entry['case_id'], 'evidence_id': evidence_id}]
    assert epoch.as_dict()['policy'] == {'compare': {'domains': ['SYSTEM']}}
    assert epoch.as_dict()['poc_case_id'] == entry['case_id']
    with pytest.raises(FrozenInstanceError):
        epoch.scope_digest = 'changed'
    with pytest.raises(FrozenInstanceError):
        observed.case.identity = 'changed'


@pytest.mark.parametrize('damage', ['missing-recording', 'missing-neutral', 'no-outcome',
                                    'missing-capture', 'partial-capture', 'partial-branches',
                                    'nonneutral', 'wrong-vector', 'foreign-oracle', 'gap'])
def test_usable_requires_complete_bound_neutral_evidence(pool, tmp_path, damage):
    entry = system_entry(pool, tmp_path, 'one')
    pool.admit_cases([entry])
    pool.begin(entry['case_id'])
    record = recording(pool, entry['case'])
    neutral = {'alignment': 'normal'}
    if damage == 'missing-recording':
        record = None
    elif damage == 'missing-neutral':
        neutral = None
    elif damage == 'no-outcome':
        record = replace(record, outcome=None)
    elif damage == 'missing-capture':
        record = replace(record, capture=None)
    elif damage == 'partial-capture':
        record = replace(record, capture=record.capture[:-1])
    elif damage == 'partial-branches':
        record = replace(record, branch_log=replace(record.branch_log, complete=False))
    elif damage == 'nonneutral':
        record = recording(pool, entry['case'], actual=pool.evaluator.selection(
            'if (true) goto error_handling;'))
    elif damage == 'wrong-vector':
        record = replace(record, branch_log=replace(record.branch_log, branches=(0, 1)))
    elif damage == 'foreign-oracle':
        record = replace(record, oracle_identity=Oracle('normal', 17).identity)
    else:
        record = replace(record, gap='timeout')
    with pytest.raises(ValueError):
        pool.finish(entry['case_id'], state='usable', reason=None, neutral=neutral, recording=record)
    assert pool.case(entry['case_id']).state == 'started'
    assert pool.case(entry['case_id']).evidence_id is None
    assert pool.seal().system_ids == ()


def test_native_outcome_and_original_class_are_independent(pool, tmp_path):
    entry = system_entry(pool, tmp_path, 'target', oracle=Oracle('normal', 0))
    entry['original']['classification'] = 'target_crash'
    pool.admit_cases([entry])
    pool.begin(entry['case_id'])
    record = recording(pool, entry['case'], outcome=Outcome('signal', 6))
    evidence_id = pool.finish(entry['case_id'], state='usable', reason=None,
                              neutral={'alignment': 'crash-outcome-only',
                                       'outcome': {'kind': 'signal', 'value': 6},
                                       'exact_native_qasan_fault_identity': False}, recording=record)
    assert pool.load_recording(evidence_id).outcome == Outcome('signal', 6)
    assert pool.case(entry['case_id']).original['classification'] == 'target_crash'
    assert pool.seal().system_ids == (entry['case_id'],)


def test_gaps_preserve_independent_traps_and_metadata_without_admitting_them(pool, tmp_path):
    entry = system_entry(pool, tmp_path, 'gap')
    entry['original']['classification'] = 'other_crash'
    pool.admit_cases([entry])
    pool.begin(entry['case_id'])
    actual = pool.evaluator.selection('if (1 / 0 == 1) goto error_handling;')
    record = pool.evaluator.recording(
        entry['case'], actual, capture=None, branch_log=BranchLog(actual, (2,), False),
        completed=False, outcome=None, gap='capture-budget')
    evidence_id = pool.finish(entry['case_id'], state='truncated', reason='capture-budget',
                              neutral={'alignment': 'unknown', 'observed_trap': True}, recording=record)
    assert pool.load_recording(evidence_id).branch_log.branches == (2,)
    assert pool.case(entry['case_id']).original['classification'] == 'other_crash'
    epoch = pool.seal()
    assert epoch.system_ids == ()
    assert epoch.as_dict()['exclusions'] == [{'case_id': entry['case_id'], 'domain': 'SYSTEM',
                                              'state': 'truncated', 'reason': 'capture-budget'}]
    assert pool.verify()['ok'] is True


def test_late_completions_and_later_gaps_never_change_sealed_membership(pool, tmp_path):
    entries = [system_entry(pool, tmp_path, 'poc', order=0, representative=True),
               system_entry(pool, tmp_path, 'late', order=1),
               system_entry(pool, tmp_path, 'early', order=2)]
    pool.admit_cases(entries, metadata={'concrete_boundary': {'seq': 3}})
    pool.claim_pending(3)
    early_id, _ = finish_usable(pool, entries[2])
    first = pool.seal(policy={'comparison': 'ordered'})
    assert first.system_ids == ('system:early',)
    assert first.as_dict()['poc_case_id'] == 'system:poc'
    assert [row['case_id'] for row in first.as_dict()['exclusions']] == ['system:poc', 'system:late']
    poc_id, _ = finish_usable(pool, entries[0])
    second = pool.seal()
    assert second.system_ids == ('system:poc', 'system:early')
    assert second.as_dict()['parent_epoch'] == first.epoch_id
    assert first.as_dict()['members'] == [{'case_id': 'system:early', 'evidence_id': early_id}]
    assert [(row.case_id, row.evidence_id) for row in pool.epoch_cases(first)] == [('system:early', early_id)]
    # A new diagnostic revision cannot erase the already sealed usable obligation.
    gap_id = pool.finish('system:poc', state='unavailable', reason='later-observation-gap',
                         neutral={'reason': 'later-observation-gap'}, recording=None)
    late_id, _ = finish_usable(pool, entries[1])
    third = pool.seal(parent_epoch=first.epoch_id)
    assert third.as_dict()['parent_epoch'] == first.epoch_id
    assert third.system_ids == ('system:poc', 'system:late', 'system:early')
    assert [(row.case_id, row.evidence_id) for row in pool.epoch_cases(third)] == [
        ('system:poc', poc_id), ('system:late', late_id), ('system:early', early_id)]
    assert pool.case('system:poc').evidence_id == gap_id
    assert pool.case('system:poc', poc_id).state == 'usable'
    assert pool.case('system:poc').state == 'unavailable'
    assert third.as_dict()['exclusions'] == []
    from taosc_llm.incremental.evaluation import EpochEvaluator
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        report = evaluator.evaluate(third.epoch_id, 'if (false) goto error_handling;', execute=False)
    assert report['synthesis_scope']['total_cases'] == report['summary']['admitted'] == 3
    assert report['summary']['excluded'] == 0 and report['coverage'] == 'complete'
    assert report['cases'][0]['evidence_id'] == poc_id
    assert pool.seal().epoch_id == third.epoch_id
    assert pool.epoch(second.epoch_id).as_dict() == second.as_dict()


def test_epochs_pin_function_resident_execution_mutation_oracle_and_actual_iteration(pool, tmp_path):
    system = system_entry(pool, tmp_path, 'poc', representative=True)
    functions = [function_entry(pool, tmp_path, 9, order=1),
                 function_entry(pool, tmp_path, 2, order=0),
                 function_entry(pool, tmp_path, 2, resident_id='resident-b', order=2)]
    pool.admit_cases([*functions, system])
    finish_usable(pool, system)
    revisions = {}
    for entry in functions:
        evidence_id, _ = finish_usable(pool, entry, iteration=37)
        revisions[entry['case_id']] = evidence_id
    sealed = pool.seal()
    assert sealed.system_ids == ('system:poc',)
    assert sealed.function_ids == ('function:resident-a:2', 'function:resident-a:9',
                                   'function:resident-b:2')
    data = sealed.as_dict()
    assert data['residents'] == [
        {'resident_id': 'resident-a', 'execution_sha256': 'c' * 64,
         'endpoint': str(tmp_path / 'resident-a' / 'replay.sock'), 'mutation_ids': [2, 9],
         'case_ids': ['function:resident-a:2', 'function:resident-a:9']},
        {'resident_id': 'resident-b', 'execution_sha256': 'c' * 64,
         'endpoint': str(tmp_path / 'resident-b' / 'replay.sock'), 'mutation_ids': [2],
         'case_ids': ['function:resident-b:2']}]
    assert [row['oracle']['kind'] for row in data['oracles']] == [
        'normal', 'resident-normal', 'resident-normal', 'resident-normal']
    for evidence_id in revisions.values():
        restored = pool.load_recording(evidence_id)
        assert restored.actual.iteration == 37
        assert restored.branch_log.selection.iteration == 37
    assert pool.verify()['ok'] is True


def test_empty_and_unchanged_seals_are_explicit_not_new_idle_epochs(pool, tmp_path):
    empty = pool.seal()
    assert empty.system_ids == empty.function_ids == ()
    assert empty.as_dict()['members'] == []
    assert empty.as_dict()['poc_case_id'] is None
    assert empty.as_dict()['verified'] is False
    assert pool.seal().epoch_id == empty.epoch_id
    pool.set_metadata('unrelated_telemetry', {'ticks': 10})
    assert pool.seal().epoch_id == empty.epoch_id
    entry = system_entry(pool, tmp_path, 'pending', representative=True)
    pool.admit_cases([entry])
    pending = pool.seal()
    assert pending.scope_digest != empty.scope_digest
    assert pending.as_dict()['exclusions'][0]['state'] == 'pending'
    assert pending.as_dict()['poc_case_id'] == entry['case_id']
    assert pool.seal().epoch_id == pending.epoch_id
    changed_policy = pool.seal(policy={'comparison': 'explicit-policy'})
    assert changed_policy.scope_digest != pending.scope_digest
    pool.set_metadata('concrete_boundary', {'seq': 1})
    watermark = pool.seal()
    assert watermark.scope_digest != changed_policy.scope_digest
    assert watermark.as_dict()['concrete_watermark'] == {'seq': 1}
    assert pool.seal().epoch_id == watermark.epoch_id


def test_resealing_an_older_sibling_preserves_latest_lineage(pool, tmp_path):
    entry = system_entry(pool, tmp_path, 'one')
    pool.admit_cases([entry])
    finish_usable(pool, entry)
    parent = pool.seal()
    older = pool.seal(parent_epoch=parent.epoch_id, policy={'arm': 'a'})
    latest = pool.seal(parent_epoch=parent.epoch_id, policy={'arm': 'b'})
    repeated = pool.seal(parent_epoch=parent.epoch_id, policy={'arm': 'a'})
    assert repeated.as_dict() == older.as_dict()
    assert pool.seal().epoch_id == latest.epoch_id
    assert pool.verify()['epochs'] == 3


def test_seal_digest_is_deterministic_across_completion_and_admission_order(tmp_path, generation):
    roots = [tmp_path / 'pool-a', tmp_path / 'pool-b']
    with EvidencePool(roots[0], generation, create=True) as a, EvidencePool(roots[1], generation, create=True) as b:
        one = system_entry(a, tmp_path, 'one', order=0)
        two = system_entry(a, tmp_path, 'two', order=1)
        a.admit_cases([one, two], metadata={'concrete_boundary': {'seq': 2}})
        b.admit_cases([two, one], metadata={'concrete_boundary': {'seq': 2}})
        finish_usable(a, two)
        finish_usable(a, one)
        finish_usable(b, one)
        finish_usable(b, two)
        assert a.seal().as_dict() == b.seal().as_dict()


def test_restart_cutoff_and_explicit_recovery_preserve_finished_gaps(tmp_path, generation):
    root = tmp_path / 'pool'
    with EvidencePool(root, generation, create=True) as pool:
        entries = [system_entry(pool, tmp_path, name, order=index)
                   for index, name in enumerate(('done', 'gap', 'started', 'cutoff'))]
        function = function_entry(pool, tmp_path)
        pool.admit_cases([*entries, function])
        usable_id, _ = finish_usable(pool, entries[0])
        pool.begin('system:gap')
        gap_id = pool.finish('system:gap', state='unavailable', reason='timeout',
                             neutral={'reason': 'timeout'}, recording=None)
        pool.begin('system:started')
        assert pool.cutoff_pending() == 1
        assert pool.case(function['case_id']).state == 'pending'
        sealed = pool.seal()
    with EvidencePool(root, generation) as pool:
        assert pool.case('system:started').state == 'started'
        assert pool.case('system:cutoff').state == 'unstarted-at-cutoff'
        assert pool.epoch(sealed.epoch_id).as_dict() == sealed.as_dict()
        new = system_entry(pool, tmp_path, 'new', order=5)
        pool.admit_cases([new])
        assert pool.case(new['case_id']).state == 'pending'
        assert pool.resume_pending() == 2
        assert pool.resume_pending() == 0
        assert pool.case('system:done').evidence_id == usable_id
        assert pool.case('system:gap').evidence_id == gap_id
        assert pool.case('system:gap').state == 'unavailable'
        assert [entry.case_id for entry in pool.claim_pending(10)] == [
            'system:started', 'system:cutoff', 'system:new']


def test_readonly_coexists_with_writer_and_cannot_write(pool, tmp_path, generation):
    entry = system_entry(pool, tmp_path, 'one')
    pool.admit_cases([entry])
    with EvidencePool(pool.root, generation, readonly=True) as reader:
        assert reader.case(entry['case_id']).state == 'pending'
        finish_usable(pool, entry)
        epoch = pool.seal()
        assert reader.case(entry['case_id']).state == 'usable'
        assert reader.epoch(epoch.epoch_id).as_dict() == epoch.as_dict()
        assert [item.case_id for item in reader.epoch_cases(epoch)] == [entry['case_id']]
        for write in (lambda: reader.set_metadata('x', 1), lambda: reader.admit_cases([]),
                      lambda: reader.claim_pending(1), lambda: reader.resume_pending(),
                      lambda: reader.cutoff_pending(), lambda: reader.invalidate('x'),
                      lambda: reader.seal()):
            with pytest.raises(ValueError, match='read-only'):
                write()
    assert pool.case(entry['case_id']).state == 'usable'
    with pytest.raises(ValueError, match='active writer'):
        EvidencePool(pool.root, generation)
    with pytest.raises(ValueError, match='active writer'):
        EvidencePool(pool.root, generation, overwrite=True)
    assert pool.metadata('x') is None


def test_overwrite_resets_only_explicit_inactive_pool_and_protects_inputs(tmp_path, generation):
    root = tmp_path / 'pool'
    concrete = tmp_path / 'concrete'
    concrete.mkdir()
    protected = concrete / 'input'
    protected.write_bytes(b'original input')
    with EvidencePool(root, generation, create=True) as pool:
        pool.set_metadata('concrete_run', str(concrete))
        pool.set_metadata('old', True)
    with EvidencePool(root, generation, overwrite=True) as pool:
        assert pool.metadata('old') is None
        assert list(pool.cases()) == []
    assert protected.read_bytes() == b'original input'
    with pytest.raises(ValueError, match='overlaps'):
        EvidencePool(concrete, generation, overwrite=True, concrete_run=concrete / 'run')
    assert protected.read_bytes() == b'original input'
    for output in (generation.artifact.parent, generation.artifact.parent / 'nested', tmp_path):
        with pytest.raises(ValueError, match='overlaps'):
            EvidencePool(output, generation, create=True, overwrite=True)
    with EvidencePool(root, generation) as pool:
        with pytest.raises(ValueError, match='overlaps'):
            pool.set_metadata('concrete_run', str(root.parent))
        inside = root / 'not-an-owned-input'
        inside.write_bytes(b'benign')
        case = pool.evaluator.system_case(inside)
        with pytest.raises(ValueError, match='overlaps'):
            pool.admit_cases([{'case_id': 'system:inside', 'case': case, 'original': {},
                               'order': 0, 'representative': False}])
    assert generation.artifact.read_bytes() == b'benign offline-only artifact, never executed'
    assert protected.read_bytes() == b'original input'


def test_incompatible_generation_and_format_reject_without_replacing_pool(tmp_path, generation):
    root = tmp_path / 'pool'
    with EvidencePool(root, generation, create=True) as pool:
        pool.set_metadata('keep', {'saved': True})
    with pytest.raises(ValueError, match='incompatible'):
        EvidencePool(root, replace(generation, generation_id='d' * 64))
    with EvidencePool(root, generation) as pool:
        assert pool.metadata('keep') == {'saved': True}
    with sqlite3.connect(root / 'pool.sqlite3') as database:
        identity = json.loads(database.execute('SELECT identity_json FROM pool_info').fetchone()[0])
        identity['schema_version'] = 999
        database.execute('UPDATE pool_info SET identity_json=?', (json.dumps(identity),))
    with pytest.raises(ValueError, match='incompatible'):
        EvidencePool(root, generation, readonly=True)


def test_case_and_recording_codecs_preserve_full_identity_and_do_not_rehash_restore(pool, tmp_path, monkeypatch):
    entry = function_entry(pool, tmp_path, mutation_id=7)
    converted = case_to_dict(entry['case'])
    assert converted['endpoint'] == str(entry['case'].endpoint)
    assert case_from_dict(converted) == entry['case']
    converted['oracle']['kind'] = 'resident-other-crash'
    assert entry['case'].oracle.kind == 'resident-normal'
    record = recording(pool, entry['case'], iteration=31)
    metadata, capture = recording_to_data(record)
    encoded = json.loads(json.dumps(metadata))
    original_sha256 = hashlib.sha256

    def no_capture_hash(data=b'', *args, **kwargs):
        if data == capture:
            raise AssertionError('owned capture rehashed during restore')
        return original_sha256(data, *args, **kwargs)

    monkeypatch.setattr(hashlib, 'sha256', no_capture_hash)
    restored = recording_from_data(encoded, capture)
    assert restored == record
    assert restored.capture is capture
    assert restored.fingerprint == record.fingerprint
    # Other metadata remains detached from the restored immutable record.
    encoded['branch_log']['branches'][0] = 2
    assert restored.branch_log.branches == (0, 0)
    with pytest.raises(AssertionError, match='rehashed'):
        replace(restored)


def test_open_reads_and_seal_never_load_payload_and_verify_audits_corruption(tmp_path, generation, monkeypatch):
    root = tmp_path / 'pool'
    with EvidencePool(root, generation, create=True) as pool:
        entry = system_entry(pool, tmp_path, 'one')
        pool.admit_cases([entry])
        evidence_id, record = finish_usable(pool, entry)
        first = pool.seal()
    with sqlite3.connect(root / 'pool.sqlite3') as database:
        damaged = record.capture[:-1] + bytes([record.capture[-1] ^ 1])
        database.execute('UPDATE observations SET capture=? WHERE evidence_id=?', (damaged, evidence_id))
    # A normal reopen is deliberately not a hidden full-payload audit.
    with EvidencePool(root, generation) as pool:
        original_sha256 = hashlib.sha256

        def no_capture_hash(data=b'', *args, **kwargs):
            if data == damaged:
                raise AssertionError('owned capture rehashed')
            return original_sha256(data, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(hashlib, 'sha256', no_capture_hash)
            restored = pool.load_recording(evidence_id)
            assert restored.capture == damaged
            assert restored.fingerprint == record.fingerprint

        def deny_payload(action, table, column, database, trigger):
            if action == sqlite3.SQLITE_READ and table == 'observations' and column in ('capture', 'recording_json'):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        pool._connection.set_authorizer(deny_payload)
        assert pool.case(entry['case_id']).state == 'usable'
        assert list(pool.cases())[0].case_id == entry['case_id']
        assert list(pool.epoch_cases(first))[0].evidence_id == evidence_id
        assert pool.seal().epoch_id == first.epoch_id
        # Python 3.10 cannot disable the authorizer with None.
        pool._connection.set_authorizer(lambda *args: sqlite3.SQLITE_OK)
        audit = pool.verify()
        assert audit['ok'] is False
        assert any('fingerprint mismatch' in error for error in audit['errors'])
        assert audit['verified'] is False


def test_invalidation_is_persistent_and_never_a_case_gap(pool, tmp_path, generation):
    entry = system_entry(pool, tmp_path, 'one')
    pool.admit_cases([entry])
    evidence_id, _ = finish_usable(pool, entry)
    epoch = pool.seal()
    pool.invalidate('concrete identity changed')
    pool.invalidate('later secondary error')
    for dependent in (pool.assert_valid, pool.seal, lambda: pool.epoch(epoch.epoch_id),
                      lambda: pool.load_recording(evidence_id),
                      lambda: list(pool.epoch_cases(epoch)), lambda: pool.admit_cases([])):
        with pytest.raises(ValueError, match='concrete identity changed'):
            dependent()
    assert pool.case(entry['case_id']).state == 'usable'
    assert pool.verify()['ok'] is False
    with EvidencePool(pool.root, generation, readonly=True) as reader:
        with pytest.raises(ValueError, match='concrete identity changed'):
            reader.assert_valid()


def test_seal_reads_neither_original_nor_neutral_json(pool, tmp_path):
    usable = system_entry(pool, tmp_path, 'usable', representative=True)
    pending = system_entry(pool, tmp_path, 'pending', order=1)
    function = function_entry(pool, tmp_path)
    pool.admit_cases([usable, pending, function])
    system_id, _ = finish_usable(pool, usable)
    function_id, _ = finish_usable(pool, function, iteration=11)

    def scalar_only(action, table, column, database, trigger):
        if action == sqlite3.SQLITE_READ:
            if table == 'cases' and column in ('original_json', 'neutral_json'):
                return sqlite3.SQLITE_DENY
            if table == 'observations' and column in ('capture', 'recording_json', 'neutral_json'):
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    pool._connection.set_authorizer(scalar_only)
    try:
        sealed = pool.seal()
        assert sealed.as_dict()['members'] == [
            {'case_id': usable['case_id'], 'evidence_id': system_id},
            {'case_id': function['case_id'], 'evidence_id': function_id}]
        assert sealed.as_dict()['exclusions'] == [
            {'case_id': pending['case_id'], 'domain': 'SYSTEM', 'state': 'pending', 'reason': 'pending'}]
        assert pool.seal().epoch_id == sealed.epoch_id
    finally:
        pool._connection.set_authorizer(lambda *args: sqlite3.SQLITE_OK)


def test_large_recording_codec_roundtrips_raw_fingerprint_without_restore_hash(pool, tmp_path, monkeypatch):
    entry = system_entry(pool, tmp_path, 'large')
    record = recording(pool, entry['case'], branches=(0,) * 128)
    metadata, physical = recording_to_data(record)
    assert metadata['capture_codec'] == 'zlib'
    assert len(physical) < len(record.capture)
    assert metadata['fingerprint'] == record.fingerprint
    original_hash = hashlib.sha256

    def no_capture_hash(data=b'', *args, **kwargs):
        if data == record.capture:
            pytest.fail('restoring compressed owned capture rehashed raw bytes')
        return original_hash(data, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(hashlib, 'sha256', no_capture_hash)
        restored = recording_from_data(metadata, physical)
    assert restored == record
    assert restored.capture == record.capture
    assert replace(restored).fingerprint == record.fingerprint


def test_recording_codec_keeps_small_incompressible_and_missing_captures_raw(pool, tmp_path):
    entry = system_entry(pool, tmp_path, 'small')
    small = recording(pool, entry['case'])
    metadata, capture = recording_to_data(small)
    assert metadata['capture_codec'] == 'raw'
    assert capture is small.capture
    noise = b''.join(hashlib.sha256(index.to_bytes(4, 'little')).digest() for index in range(256))
    for raw in (noise, None):
        record = replace(small, capture=raw)
        metadata, physical = recording_to_data(record)
        assert metadata['capture_codec'] == 'raw'
        assert physical is raw
        assert recording_from_data(metadata, physical) == record


def test_recording_codec_preserves_authenticated_compressed_stream_without_redecoding(pool, tmp_path, monkeypatch):
    import zlib
    from taosc_llm.incremental import store

    entry = system_entry(pool, tmp_path, 'preserved')
    record = recording(pool, entry['case'], branches=(0,) * 128)
    compressed = zlib.compress(record.capture, level=9)

    def forbidden(*args):
        pytest.fail('producer capture was unnecessarily recompressed or decompressed')

    with monkeypatch.context() as patch:
        patch.setattr(store, 'encode_capture_bytes', forbidden)
        patch.setattr(store, 'decompress_capture_bytes', forbidden)
        metadata, physical = recording_to_data(record, compressed_capture=compressed)
    assert metadata['capture_codec'] == 'zlib'
    assert physical is compressed
    assert recording_from_data(metadata, physical) == record


def test_recording_codec_reads_and_verifies_raw_schema_one_without_codec(pool, tmp_path):
    entry = system_entry(pool, tmp_path, 'legacy')
    pool.admit_cases([entry])
    evidence_id, record = finish_usable(pool, entry)
    metadata, _ = recording_to_data(record)
    del metadata['capture_codec']
    pool._connection.execute('UPDATE observations SET recording_json=?,capture=? WHERE evidence_id=?',
                             (json.dumps(metadata), record.capture, evidence_id))
    assert pool.load_recording(evidence_id) == record
    assert pool.verify()['ok'] is True


@pytest.mark.parametrize('damage', ['checksum', 'fingerprint', 'codec'])
def test_verify_reports_compressed_recording_damage(pool, tmp_path, damage):
    import zlib

    entry = system_entry(pool, tmp_path, 'damaged')
    pool.admit_cases([entry])
    pool.begin(entry['case_id'])
    record = recording(pool, entry['case'], branches=(0,) * 128)
    evidence_id = pool.finish(entry['case_id'], state='usable', reason=None,
                              neutral={'alignment': 'normal'}, recording=record)
    row = pool._connection.execute('SELECT recording_json,capture FROM observations WHERE evidence_id=?',
                                   (evidence_id,)).fetchone()
    metadata, physical = json.loads(row[0]), row[1]
    assert metadata['capture_codec'] == 'zlib'
    if damage == 'checksum':
        physical = physical[:-1] + bytes([physical[-1] ^ 1])
    elif damage == 'fingerprint':
        raw = record.capture[:-1] + bytes([record.capture[-1] ^ 1])
        physical = zlib.compress(raw)
    else:
        metadata['capture_codec'] = 'unknown'
    pool._connection.execute('UPDATE observations SET recording_json=?,capture=? WHERE evidence_id=?',
                             (json.dumps(metadata), physical, evidence_id))
    audit = pool.verify()
    assert audit['ok'] is False
    expected = {'checksum': 'invalid-compressed-capture', 'fingerprint': 'fingerprint mismatch',
                'codec': 'unsupported recording capture codec'}[damage]
    assert any(expected in error for error in audit['errors'])
    assert audit['verified'] is False


def test_counts_track_revisions_and_restore_sealed_scope_without_capture_reads(pool, tmp_path):
    target = system_entry(pool, tmp_path, 'target-count', representative=True)
    target['original']['classification'] = 'target_crash'
    normal = system_entry(pool, tmp_path, 'normal-count', order=1)
    function = function_entry(pool, tmp_path)
    pool.admit_cases([target, normal, function])
    statements = []
    pool._connection.set_trace_callback(statements.append)
    try:
        for entry in (target, normal):
            finish_usable(pool, entry)
            assert pool.counts()['completed'] in (1, 2)
        expected = dict(system=2, function=0, targets=1, normals=1,
                        representative_target=1, obligations=3, completed=2)
        assert pool.counts() == expected
        detached = pool.counts()
        detached['targets'] = 100
        assert pool.counts() == expected
        sealed = pool.seal(unavailable_domains=(
            {'case_id': 'producer:FUNCTION', 'domain': 'FUNCTION',
             'state': 'unavailable', 'reason': 'producer-gap', 'count': 5},))
        pool.finish(target['case_id'], state='unavailable', reason='later-gap',
                    neutral=None, recording=None)
        current = {**expected, 'system': 1, 'targets': 0, 'representative_target': 0}
        assert pool.counts() == current
    finally:
        pool._connection.set_trace_callback(None)
    assert not any('GROUP BY' in sql.upper() or 'json_extract' in sql.lower() for sql in statements)

    def metadata_only(action, table, column, database, trigger):
        if action == sqlite3.SQLITE_READ and table == 'observations':
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    pool._connection.set_authorizer(metadata_only)
    try:
        assert pool.epoch_counts(sealed.epoch_id) == expected
    finally:
        pool._connection.set_authorizer(None)
    with EvidencePool(pool.root, pool.generation, readonly=True) as resumed:
        assert resumed.counts() == current
        assert resumed.epoch_counts(sealed.epoch_id) == expected


def test_counts_rollback_nested_admissions_and_finished_revisions(pool, tmp_path):
    first = system_entry(pool, tmp_path, 'count-kept')
    extra = function_entry(pool, tmp_path)
    pool.admit_cases([first])
    finish_usable(pool, first)
    before = pool.counts()
    with pytest.raises(RuntimeError, match='abort-count-batch'):
        with pool._transaction():
            pool.admit_cases([extra])
            pool.begin(extra['case_id'])
            pool.finish(first['case_id'], state='unavailable', reason='rolled-back-gap',
                        neutral=None, recording=None)
            assert pool.counts()['normals'] == 0
            raise RuntimeError('abort-count-batch')
    assert pool.counts() == before
    assert pool._case_status(extra['case_id']) is None
    assert pool.case(first['case_id']).state == 'usable'


def test_counts_cutoff_and_resume_preserve_admitted_obligations(pool, tmp_path):
    entries = [system_entry(pool, tmp_path, name, order=index)
               for index, name in enumerate(('started-count', 'pending-count'))]
    pool.admit_cases(entries)
    pool.begin(entries[0]['case_id'])
    assert pool.cutoff_pending() == 1
    assert pool.counts()['obligations'] == 2
    assert pool.counts()['completed'] == 1
    assert pool.cutoff_pending() == 0
    assert pool.resume_pending() == 2
    assert pool.counts()['completed'] == 0
    assert pool.counts()['obligations'] == 2


def test_failed_commit_rolls_back_and_leaves_pool_writable(pool, monkeypatch):
    connection = pool._connection

    class FailedCommit:
        def __getattr__(self, name):
            return getattr(connection, name)

        def commit(self):
            raise sqlite3.OperationalError('controlled commit failure')

    with monkeypatch.context() as patch:
        patch.setattr(pool, '_connection', FailedCommit())
        with pytest.raises(sqlite3.OperationalError, match='controlled commit failure'):
            pool.set_metadata('transaction', 'uncommitted')
    assert not connection.in_transaction
    assert pool.metadata('transaction') is None
    pool.assert_valid()
    pool.set_metadata('transaction', 'recovered')
    assert pool.metadata('transaction') == 'recovered'


def test_long_branch_runs_roundtrip_without_expansion(pool, tmp_path, monkeypatch):
    from binradar.branch_runs import BranchRuns
    entry = system_entry(pool, tmp_path, 'normal')
    actual = pool.evaluator.selection('if (false) goto error_handling;', id=0)
    log = BranchLog(actual, BranchRuns(((0, 10**9), (1, 1), (2, 1))), False)
    record = pool.evaluator.recording(entry['case'], actual, capture=None, branch_log=log,
                                      completed=False, outcome=None, gap='timeout')
    monkeypatch.setattr(BranchRuns, '__iter__', lambda self: pytest.fail('expanded branch hits'))
    metadata, payload = recording_to_data(record)
    assert metadata['branch_log']['branches'] == {'rle': '0:1000000000,1:1,2:1'}
    restored = recording_from_data(json.loads(json.dumps(metadata)), payload)
    assert restored.fingerprint == record.fingerprint
    assert len(restored.branch_log.branches) == 1000000002
    assert 2 in restored.branch_log.branches and not restored.branch_log.complete
