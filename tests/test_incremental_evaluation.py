"""Sealed-population cache semantics using benign frozen GPE executions."""
from dataclasses import replace
import hashlib

import pytest

from binradar.general_patch import Plan
from binradar.gpe_capture import Binding, Frame, decode_program, encode_capture, evaluate_program, plan_digest
from binradar.gpe_evaluation import BranchLog, Evaluation, Evaluator, NATIVE_POLICY, Oracle, Outcome
from binradar.gpe_generation import Generation
from taosc_llm.incremental.evaluation import EpochEvaluator, EvaluationStopped
from taosc_llm.incremental.store import EvidencePool
from taosc_llm.warm import bind_epoch


def statement(expression):
    return f'if ({expression}) goto error_handling;'


@pytest.fixture
def pool(tmp_path):
    directory = tmp_path / 'generation'
    directory.mkdir()
    artifact = directory / 'benign.brgpatched'
    artifact.write_bytes(b'offline-only test identity; never executed')
    plan = Plan()
    binding = Binding(plan, 0x1000, 0, plan_digest(plan), '0' * 64, 'e' * 64)
    manifest = {'brgc_version': 1, 'selector_version': 1, 'policy': NATIVE_POLICY,
                'files': {artifact.name: hashlib.sha256(artifact.read_bytes()).hexdigest()},
                'run': {'identity': {'invocation': ['@@']}}}
    generation = Generation('a' * 64, artifact, plan, 0, binding, manifest)
    with EvidencePool(tmp_path / 'pool', generation, create=True) as value:
        yield value


def admit(pool, directory, index, *, usable=True, value=None):
    value = index if value is None else value
    source = directory / f'input-{index}'
    source.write_text(str(value))
    case = pool.evaluator.system_case(source, oracle=Oracle('normal', 128))
    case_id = f'system:{index}'
    pool.admit_cases([{'case_id': case_id, 'case': case,
                      'original': {'classification': 'normal', 'producer_id': index},
                      'order': index, 'representative': False}])
    if usable:
        complete(pool, case_id, value)
    return case_id


def complete(pool, case_id, value, *, exit_code=17):
    entry = pool.case(case_id)
    if entry.state == 'pending':
        pool.begin(case_id)
    neutral = pool.evaluator.selection(statement('false'), id=0)
    frame = Frame(pool.generation.plan, regs=(value,) + (0,) * 15)
    record = pool.evaluator.recording(entry.case, neutral,
        capture=encode_capture(pool.generation.binding, [frame]),
        branch_log=BranchLog(neutral, (0,), True), completed=True,
        outcome=Outcome('normal', exit_code))
    pool.finish(case_id, state='usable', reason=None,
                neutral={'alignment': 'normal', 'outcome': {'kind': 'normal', 'value': exit_code}, 'hits': 1},
                recording=record)


@pytest.fixture
def executions(monkeypatch):
    calls = []
    def execute(engine, case, candidate):
        calls.append(case.identity)
        frame = Frame(engine.generation.plan, id=candidate.id, iteration=candidate.iteration,
                      regs=(int(case.input_path.read_text()),) + (0,) * 15)
        branch = evaluate_program(decode_program(candidate.descriptor, engine.generation.plan), frame)
        frame = replace(frame, branch=branch)
        record = engine.recording(case, candidate,
            capture=encode_capture(engine.binding, [frame]),
            branch_log=BranchLog(candidate, (branch,), True), completed=True,
            outcome=Outcome('normal', 128 if branch == 1 else 17))
        return replace(engine.compare(case, candidate, record), source='executed')
    monkeypatch.setattr(Evaluator, '_execute_system', execute)
    return calls


@pytest.fixture
def qasan_cases(pool, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from binradar.gpe_evaluation import NEUTRAL

    pool.generation.manifest['qasan_system'] = {'source': str(tmp_path)}
    calls = []
    failures = {}

    def admit_case(index):
        path = tmp_path / f'qasan-input-{index}'
        path.write_text(str(index))
        case = pool.evaluator.system_case(path, oracle=Oracle('qasan-normal', None, 'qasan-main-v2'))
        identity = f'system:{index}'
        pool.admit_cases([{'case_id': identity, 'case': case,
                          'original': {'classification': 'target_crash', 'fault': 0x1234},
                          'order': index, 'representative': index == 0}])
        pool.begin(identity)
        neutral = pool.evaluator.selection(statement('false'), id=0)
        frame = Frame(pool.generation.plan, regs=(1,) + (0,) * 15)
        record = pool.evaluator.recording(case, neutral,
            capture=encode_capture(pool.generation.binding, [frame]),
            branch_log=BranchLog(neutral, (0,), True), completed=True,
            outcome=Outcome('qasan-crash', 0x1234))
        pool.finish(identity, state='usable', reason=None,
            neutral={'alignment': 'exact-qasan-fault', 'branch_count': 1,
                     'outcome': {'kind': 'qasan-crash', 'value': 0x1234}}, recording=record)
        return identity

    def probe(staged, work, timeout, memory_mb, *, selection, capture, deadline):
        assert selection.descriptor != NEUTRAL
        index = int(staged.read_text())
        calls.append((index, capture is not None))
        gap = failures.get(index)
        branch = 2 if gap == 'trap' else 1
        if capture is not None:
            frame = Frame(pool.generation.plan, id=selection.id, branch=branch,
                          regs=((0 if gap == 'trap' else 1),) + (0,) * 15)
            capture.write(encode_capture(pool.generation.binding, [frame]))
        return (None if gap else SimpleNamespace(exit_info='ok', concrete_fault_addr=None, patch_hit_cnt=1),
                f'[patch] [id {selection.id}] [br {branch}] [v 0]\n'.encode(), 'timeout' if gap else None)

    monkeypatch.setattr('binradar.gpe_qasan.GpeQasan', lambda *args, execution_policy=None: SimpleNamespace(probe=probe, close=lambda: None))
    return SimpleNamespace(admit=admit_case, calls=calls, failures=failures)


def test_fixed_decision_cache_cannot_supply_full_capture_or_cross_descriptors(pool, tmp_path, qasan_cases):
    qasan_cases.admit(0)
    epoch = pool.seal()
    cache = tmp_path / 'cache'
    with EpochEvaluator(pool, cache) as evaluator:
        fixed = evaluator.evaluate(epoch.epoch_id, statement('rax == 1'), capture=False)
        assert fixed['status'] == 'pass' and qasan_cases.calls == [(0, False)]
        assert evaluator.activity(fixed['cases'][0]) == {'hits': 1, 'fired': True, 'trapped': False}
        assert evaluator.evaluate(epoch.epoch_id, statement('rax == 1'), capture=False) == fixed
        assert evaluator.last_stats['report_cache_hit']
    with EpochEvaluator(pool, cache) as evaluator:
        full = evaluator.evaluate(epoch.epoch_id, statement('rax == 1'))
        assert full['status'] == 'pass' and qasan_cases.calls == [(0, False), (0, True)]
        assert not evaluator.last_stats['case_cache_hits'] and not evaluator.last_stats['report_cache_hit']
        assert full['cases'][0]['recording_fingerprint'] != fixed['cases'][0]['recording_fingerprint']
        offline = evaluator.evaluate(epoch.epoch_id, statement('rax != 0'), execute=False)
        assert offline['summary']['unavailable'] == 1
        evaluator.evaluate(epoch.epoch_id, statement('rax != 0'), capture=False)
        assert qasan_cases.calls == [(0, False), (0, True), (0, False)]
        qasan_cases.admit(1)
        expanded = pool.seal()
        evaluator.evaluate(expanded.epoch_id, statement('rax == 1'), capture=False)
        assert evaluator.last_stats['case_cache_hits'] == 1 and qasan_cases.calls[-1] == (1, False)
        evaluator.evaluate(expanded.epoch_id, statement('rax == 1'))
        assert evaluator.last_stats['case_cache_hits'] == 1 and qasan_cases.calls[-1] == (1, True)


def test_decision_only_trap_veto_survives_full_capture_report_cache(pool, tmp_path, qasan_cases):
    qasan_cases.admit(0)
    first = pool.seal()
    guard = statement('1 / rax == 1')
    cache = tmp_path / 'cache'
    with EpochEvaluator(pool, cache) as evaluator:
        assert evaluator.evaluate(first.epoch_id, guard)['status'] == 'pass'
        qasan_cases.admit(1)
        qasan_cases.failures[1] = 'trap'
        expanded = pool.seal()
        trapped = evaluator.evaluate(expanded.epoch_id, guard, capture=False)
        assert trapped['status'] == 'rejected'
        assert trapped['candidate_admission']['trap_witness']['case_id'] == 'system:1'
    with EpochEvaluator(pool, cache) as evaluator:
        old = evaluator.evaluate(first.epoch_id, guard)
        assert old['status'] == 'rejected' and old['summary']['pass'] == 1
        assert old['candidate_admission']['trap_witness']['case_id'] == 'system:1'


def test_decision_assessment_resume_pins_capture_policy(pool, tmp_path, qasan_cases):
    for index in range(2):
        qasan_cases.admit(index)
    epoch = pool.seal()
    cache = tmp_path / 'cache'

    def boundary():
        if qasan_cases.calls:
            raise EvaluationStopped('one completed fixed case')

    with EpochEvaluator(pool, cache) as evaluator:
        evaluator.assessment_id = 'fixed-admission'
        evaluator.check_admission = boundary
        with pytest.raises(EvaluationStopped, match='completed fixed case'):
            evaluator.evaluate(epoch.epoch_id, statement('true'), capture=False)
    assert qasan_cases.calls == [(0, False)]
    with EpochEvaluator(pool, cache) as evaluator:
        evaluator.assessment_id = 'fixed-admission'
        evaluator.check_admission = lambda: None
        with pytest.raises(ValueError, match='assessment identity mismatch'):
            evaluator.evaluate(epoch.epoch_id, statement('true'))
        resumed = evaluator.evaluate(epoch.epoch_id, statement('true'), capture=False)
        assert resumed['summary']['pass'] == 2 and qasan_cases.calls == [(0, False), (1, False)]


def test_100_to_300_only_evaluates_delta_and_matches_cold(pool, tmp_path, executions):
    for index in range(100):
        admit(pool, tmp_path, index)
    first = pool.seal()
    cache = tmp_path / 'cache'
    with EpochEvaluator(pool, cache) as evaluator:
        original = evaluator.evaluate(first.epoch_id, statement('true'))
        assert len(executions) == 100
        assert original['summary']['admitted'] == original['summary']['pass'] == 100
    # The durable cache, not the C evaluator's in-memory LRU, supplies the delta.
    for index in range(100, 300):
        admit(pool, tmp_path, index)
    second = pool.seal()
    with EpochEvaluator(pool, cache) as evaluator:
        expanded = evaluator.evaluate(second.epoch_id, statement('true'))
        assert len(executions) == 300
        assert evaluator.last_stats['case_cache_hits'] == 100
        assert evaluator.last_stats['case_evaluations'] == 200
        assert expanded['summary']['admitted'] == expanded['summary']['pass'] == 300
        assert evaluator.evaluate(first.epoch_id, statement('true')) == original
        assert evaluator.last_stats['report_cache_hit']
        challenger = evaluator.evaluate(second.epoch_id, statement('rax >= 0'))
        assert len(executions) == 600
        assert evaluator.last_stats['case_evaluations'] == 300
        assert challenger['summary'] == expanded['summary']
        cold = evaluator.evaluate(second.epoch_id, statement('true'), cold=True)
        assert len(executions) == 900
        assert evaluator.last_stats['case_cache_hits'] == 0
        assert cold == expanded
        # Equivalent local IDs never relabel the actual executed selector.
        selected = evaluator._evaluator.selection(statement('true'), id=91)
        assert evaluator.evaluate(second.epoch_id, selected) == expanded
        assert expanded['cases'][0]['representative']['id'] == 1
        assert expanded['verified'] is False


def test_new_neutral_revision_rechecks_offline_only_not_native_executions(pool, tmp_path, executions):
    case_id = admit(pool, tmp_path, 1)
    epoch = pool.seal()
    cache = tmp_path / 'cache'
    with EpochEvaluator(pool, cache) as evaluator:
        old = evaluator.evaluate(epoch.epoch_id, statement('false'), execute=False)
        actual = evaluator.evaluate(epoch.epoch_id, statement('true'))
        assert old['status'] == 'fail' and actual['status'] == 'pass'
    with EvidencePool(tmp_path / 'second-pool', pool.generation, create=True) as other:
        admit(other, tmp_path, 1, usable=False)
        complete(other, case_id, 1, exit_code=128)
        assert other.case(case_id).case.identity == pool.case(case_id).case.identity
        new = other.seal()
        with EpochEvaluator(other, cache) as evaluator:
            changed = evaluator.evaluate(new.epoch_id, statement('false'), execute=False)
            assert changed['status'] == 'pass'
            assert changed['cases'][0]['recording_ref']['evidence_id'] == other.case(case_id).evidence_id
            assert changed == evaluator.evaluate(new.epoch_id, statement('false'), execute=False, cold=True)
            assert evaluator.evaluate(new.epoch_id, statement('true'))['status'] == 'pass'
            assert len(executions) == 1 and evaluator.last_stats['case_cache_hits'] == 1


def test_pinned_reports_are_detached_without_reparsing_scope(pool, tmp_path, monkeypatch):
    import json
    admit(pool, tmp_path, 1)
    pending = admit(pool, tmp_path, 2, usable=False)
    epoch = pool.seal()
    payload = pool._connection.execute('SELECT payload_json FROM epochs').fetchone()[0]
    loads = json.loads
    def guarded(data, *args, **kwargs):
        if data == payload:
            pytest.fail('an already pinned epoch was decoded again')
        return loads(data, *args, **kwargs)
    monkeypatch.setattr(json, 'loads', guarded)
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        first = evaluator.evaluate(epoch.epoch_id, statement('false'), execute=False)
        first['cases'][0]['neutral']['outcome']['value'] = 0
        first['exclusions'].clear()
        first['synthesis_scope']['excluded_by_state'].clear()
        second = evaluator.evaluate(epoch.epoch_id, statement('rax == 0'), execute=False)
        assert second['cases'][0]['neutral']['outcome']['value'] == 17
        assert second['exclusions'][0]['case_id'] == pending
        assert second['synthesis_scope']['excluded_by_state'] == {'pending': 1}
        assert evaluator.evaluate(epoch.epoch_id, statement('rax == 0'), execute=False) == second
        assert evaluator.last_stats['report_cache_hit']


def test_completion_during_evaluation_cannot_join_frozen_epoch(pool, tmp_path, monkeypatch, executions):
    admit(pool, tmp_path, 0)
    admit(pool, tmp_path, 1)
    late = admit(pool, tmp_path, 2, usable=False)
    first = pool.seal()
    execute = Evaluator._execute_system
    def finish_late(engine, case, candidate):
        if pool.case(late).state == 'pending':
            complete(pool, late, 2)
        return execute(engine, case, candidate)
    monkeypatch.setattr(Evaluator, '_execute_system', finish_late)
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        old = evaluator.evaluate(first.epoch_id, statement('true'))
        assert [row['case_id'] for row in old['cases']] == ['system:0', 'system:1']
        assert old['exclusions'][0]['case_id'] == late
        assert old['coverage'] == 'partial'
        second = pool.seal()
        new = evaluator.evaluate(second.epoch_id, statement('true'))
        assert len(new['cases']) == 3 and new['exclusions'] == []
        assert evaluator.last_stats['case_cache_hits'] == 2
        assert evaluator.last_stats['case_evaluations'] == 1
    assert pool.epoch(first.epoch_id).as_dict() == first.as_dict()


def test_transient_gap_retries_only_unknown_case_without_shrinking_scope(pool, tmp_path, monkeypatch, executions):
    admit(pool, tmp_path, 0)
    failing = admit(pool, tmp_path, 1)
    epoch = pool.seal()
    execute = Evaluator._execute_system
    first = True
    def one_gap(engine, case, candidate):
        nonlocal first
        if case.identity == pool.case(failing).case.identity and first:
            first = False
            return Evaluation('unavailable', 'unavailable', 'timeout')
        return execute(engine, case, candidate)
    monkeypatch.setattr(Evaluator, '_execute_system', one_gap)
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        partial = evaluator.evaluate(epoch.epoch_id, statement('true'))
        assert partial['summary']['admitted'] == 2
        assert partial['summary']['unavailable'] == 1 and partial['coverage'] == 'partial'
        complete_report = evaluator.evaluate(epoch.epoch_id, statement('true'))
        assert complete_report['summary']['pass'] == 2
        assert evaluator.last_stats['case_cache_hits'] == 1
        assert evaluator.last_stats['case_evaluations'] == 1
        assert partial['summary']['unavailable'] == 1


def test_epoch_policy_changes_report_key_not_case_execution_key(pool, tmp_path, executions):
    admit(pool, tmp_path, 0)
    first = pool.seal(policy={'comparison': 'oracle-agreement-v1', 'label': 'first'})
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        a = evaluator.evaluate(first.epoch_id, statement('true'))
        second = pool.seal(policy={'comparison': 'oracle-agreement-v1', 'label': 'second'})
        b = evaluator.evaluate(second.epoch_id, statement('true'))
        assert a['epoch_id'] != b['epoch_id'] and a['scope_digest'] != b['scope_digest']
        assert a['summary'] == b['summary']
        assert len(executions) == 1 and evaluator.last_stats['case_cache_hits'] == 1
        with pytest.raises(ValueError, match='pinned consumer handle'):
            bind_epoch(pool, second.epoch_id, expected_scope=first.scope_digest)
        assert bind_epoch(pool, first.epoch_id).summary['selected_cases'] == 1


def test_known_trap_survives_other_epochs_and_old_report_cache(pool, tmp_path, executions):
    admit(pool, tmp_path, 1)
    first = pool.seal()
    candidate = statement('1 / rax == 1')
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        initially = evaluator.evaluate(first.epoch_id, candidate)
        assert initially['status'] == 'pass'
        trap_case = admit(pool, tmp_path, 2, value=0)
        second = pool.seal()
        rejected = evaluator.evaluate(second.epoch_id, candidate)
        assert rejected['status'] == 'rejected'
        assert rejected['candidate_admission']['trap_witness']['case_id'] == trap_case
        revisited = evaluator.evaluate(first.epoch_id, candidate)
        assert revisited['summary']['pass'] == 1
        assert revisited['candidate_admission']['rejected']
        assert revisited['status'] == 'rejected'
        assert initially['status'] == 'pass'


def test_empty_and_invalidated_scope_never_pass_from_cache(pool, tmp_path, executions):
    empty = pool.seal()
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        report = evaluator.evaluate(empty.epoch_id, statement('true'))
        assert report['coverage'] == 'empty' and report['status'] == 'unavailable'
        admit(pool, tmp_path, 0)
        ready = pool.seal()
        assert evaluator.evaluate(ready.epoch_id, statement('true'))['status'] == 'pass'
        pool.invalidate('producer identity changed')
        with pytest.raises(ValueError, match='invalid|producer identity'):
            evaluator.evaluate(ready.epoch_id, statement('true'))


@pytest.mark.parametrize('branches', [(1,), (2,), (1, 2), (0,)])
@pytest.mark.parametrize('compressed', [True, False])
def test_incomplete_actual_function_retains_only_positive_prefix(pool, tmp_path, branches, compressed):
    import zlib
    from binradar.gpe_capture import encode_binding
    from binradar.gpe_selection import Observation, decide
    from taosc_llm.incremental.evaluation import _result_data
    raw = encode_capture(pool.generation.binding,
        [Frame(pool.generation.plan, id=1, iteration=8, branch=b, regs=(0,) * 16) for b in branches],
        complete=False)
    path = tmp_path / ('case.brgc.zlib' if compressed else 'case.brgc')
    path.write_bytes(zlib.compress(raw) if compressed else raw)
    capture = {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(),
               'gpe_binding': encode_binding(pool.generation.binding).hex(), 'reuse': 'fresh',
               'mutation': 8, 'patch_id': 1}
    result = Evaluator._function_result(None, {'source': 'executed', 'outcome': 'ignored',
                                              'reason': 'timeout', 'capture': capture})
    row = {**_result_data(result), 'case_identity': 'function-case'}
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        activity = evaluator.activity(row)
        assert activity == {'hits': None, 'fired': 1 in branches, 'trapped': 2 in branches}
        decision = decide([Observation('normal', None, **activity)])
        assert not decision.accepted and decision.stop_guard == (1 in branches)
        assert decision.traps == int(2 in branches)
        foreign = dict(row, resident_capture={**capture, 'mutation': 9})
        assert not evaluator.activity(foreign)['fired'] and not evaluator.activity(foreign)['trapped']
        alias = dict(row, resident_capture={**capture, 'reuse': 'full-vector-equivalent'})
        assert evaluator.activity(alias) == {'hits': None, 'fired': False, 'trapped': False}
        observed = dict(row, resident_capture=None, prefix_fired=True)
        assert evaluator.activity(observed) == {'hits': None, 'fired': True, 'trapped': False}
        assert result.verdict == 'unavailable' and result.outcome is None


def test_activity_batch_amortizes_writes_and_hits_avoid_files(pool, tmp_path):
    from binradar.gpe_capture import encode_binding
    path = tmp_path / 'actual.brgc'
    raw = encode_capture(pool.generation.binding, [Frame(pool.generation.plan, id=1, iteration=4,
                                                        branch=1, regs=(0,) * 16)])
    path.write_bytes(raw)
    capture = {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(),
               'gpe_binding': encode_binding(pool.generation.binding).hex(), 'mutation': 4, 'patch_id': 1}
    rows = [dict(case_identity=str(i), verdict='pass', resident_capture=capture) for i in range(150)]
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        commits = []
        evaluator._cache.db.set_trace_callback(lambda sql: commits.append(sql) if sql == 'COMMIT' else None)
        activities = [value for _, value in evaluator._activities(rows)]
        assert activities == [{'hits': 1, 'fired': True, 'trapped': False}] * len(rows)
        assert 0 < len(commits) <= 2
        path.unlink()
        assert [value for _, value in evaluator._activities(rows)] == activities
        assert len(commits) <= 2


def test_candidate_cache_cannot_write_into_pool_generation_or_source(pool, tmp_path):
    source = tmp_path / 'concrete'
    source.mkdir()
    pool.set_metadata('concrete_run', str(source))
    for destination in (pool.root, pool.root / 'cache', pool.generation.artifact.parent, source, tmp_path):
        with pytest.raises(ValueError, match='overlaps'):
            EpochEvaluator(pool, destination)
    assert not (source / 'evaluation.sqlite3').exists()
    assert not (pool.root / 'evaluation.sqlite3').exists()


def test_fresh_descriptors_share_authenticated_neutrals_and_batch_cache_commits(pool, tmp_path, monkeypatch):
    for index in range(160):
        admit(pool, tmp_path, index)
    epoch = pool.seal()
    loads, commits = [], []
    load = pool.load_recording
    def counted(evidence_id):
        loads.append(evidence_id)
        return load(evidence_id)
    monkeypatch.setattr(pool, 'load_recording', counted)
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        evaluator._cache.db.set_trace_callback(lambda sql: commits.append(sql) if sql == 'COMMIT' else None)
        first = evaluator.evaluate(epoch.epoch_id, statement('false'), execute=False)
        assert first['summary']['fail'] == 160 and len(loads) == 160
        assert 0 < len(commits) <= 3
        second = evaluator.evaluate(epoch.epoch_id, statement('rax == 999'), execute=False)
        assert second['summary'] == first['summary'] and evaluator.last_stats['case_evaluations'] == 160
        assert len(loads) == 160 and len(commits) <= 6
        changed = evaluator.evaluate(epoch.epoch_id, statement('rax == 8'), execute=False)
        assert changed['summary']['unavailable'] == 1 and len(loads) == 160
        cold = evaluator.evaluate(epoch.epoch_id, statement('rax == 8'), execute=False, cold=True)
        assert cold == changed and len(loads) == 320
        assert evaluator._evaluator._cache.bytes <= evaluator._evaluator._cache.limit


def test_actual_execution_storage_compresses_without_changing_record_identity(pool, tmp_path, monkeypatch):
    import json
    from taosc_llm.incremental.store import recording_from_data
    admit(pool, tmp_path, 1)
    epoch = pool.seal()
    def execute(engine, case, candidate):
        frame = Frame(engine.generation.plan, id=candidate.id, branch=1, regs=(0,) * 16)
        recording = engine.recording(case, candidate, capture=encode_capture(engine.binding, [frame] * 80),
            branch_log=BranchLog(candidate, (1,) * 80, True), completed=True, outcome=Outcome('normal', 128))
        return replace(engine.compare(case, candidate, recording), source='executed')
    monkeypatch.setattr(Evaluator, '_execute_system', execute)
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        report = evaluator.evaluate(epoch.epoch_id, statement('true'))
        assert report['status'] == 'pass'
        identity, meta, physical = evaluator._cache.db.execute('SELECT * FROM recordings').fetchone()
        restored = recording_from_data(json.loads(meta), physical)
        assert len(physical) < len(restored.capture)
        assert identity == replace(restored).fingerprint == report['cases'][0]['recording_fingerprint']
        assert restored.branch_log.branches == (1,) * 80


def test_first_trap_witness_survives_interrupted_execution_batch(pool, tmp_path, monkeypatch):
    first = admit(pool, tmp_path, 0)
    admit(pool, tmp_path, 1)
    epoch = pool.seal()
    def interrupted(*args):
        raise RuntimeError('interrupted host evaluation')
    monkeypatch.setattr(Evaluator, '_execute_system', interrupted)
    candidate = pool.evaluator.selection(statement('1 / rax == 1'))
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        with pytest.raises(RuntimeError, match='interrupted host evaluation'):
            evaluator.evaluate(epoch.epoch_id, candidate)
    with EpochEvaluator(pool, tmp_path / 'cache') as resumed:
        assert resumed.trap(candidate.descriptor)['case_id'] == first
        rejected = resumed.evaluate(epoch.epoch_id, candidate, execute=False)
        assert rejected['status'] == 'rejected' and rejected['coverage'] == 'partial'


def test_cache_hit_does_not_reload_neutral_capture(pool, tmp_path, executions, monkeypatch):
    admit(pool, tmp_path, 0)
    first = pool.seal()
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        evaluator.evaluate(first.epoch_id, statement('true'))
        second = pool.seal(policy={'comparison': 'oracle-agreement-v1', 'revision': 2})
        def unexpected(*args):
            raise AssertionError('case cache hits must not load or hash neutral payloads')
        monkeypatch.setattr(pool, 'load_recording', unexpected)
        report = evaluator.evaluate(second.epoch_id, statement('true'))
        assert report['summary']['pass'] == 1
        assert evaluator.last_stats['case_cache_hits'] == 1 and len(executions) == 1


def test_timeout_gap_advances_across_slices_and_reopen_but_independent_assessment_retries(
        pool, tmp_path, monkeypatch, executions):
    identities = [pool.case(admit(pool, tmp_path, i)).case.identity for i in range(4)]
    epoch = pool.seal()
    execute = Evaluator._execute_system
    attempts = []
    remaining = [0]

    def one_case_boundary():
        if remaining[0] == 0:
            raise EvaluationStopped('slice exhausted')
        remaining[0] -= 1

    def timeout_once(engine, case, candidate):
        attempts.append(case.identity)
        if attempts == [identities[0]]:
            return Evaluation('unavailable', 'executed', 'timeout', prefix_fired=True)
        return execute(engine, case, candidate)

    monkeypatch.setattr(Evaluator, '_execute_system', timeout_once)
    for _ in range(3):
        with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
            evaluator.assessment_id = 'one-host-admission'
            evaluator.check_admission = one_case_boundary
            remaining[0] = 1
            with pytest.raises(EvaluationStopped, match='slice exhausted'):
                evaluator.evaluate(epoch.epoch_id, statement('true'))
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        evaluator.assessment_id = 'one-host-admission'
        evaluator.check_admission = one_case_boundary
        remaining[0] = 1
        report = evaluator.evaluate(epoch.epoch_id, statement('true'))
        assert attempts == identities
        assert [row['case_identity'] for row in report['cases']] == identities
        assert report['summary']['unavailable'] == 1 and report['summary']['pass'] == 3
        assert evaluator.activity(report['cases'][0]) == {'hits': None, 'fired': True, 'trapped': False}
        remaining[0] = 4
        retried = evaluator.evaluate(epoch.epoch_id, statement('true'))
        assert attempts == [*identities, identities[0]]
        assert retried['summary']['pass'] == 4 and retried['summary']['unavailable'] == 0
        assert evaluator.last_stats['case_cache_hits'] == 3


def test_interrupted_assessment_cannot_relabel_saved_gaps_as_another_candidate(pool, tmp_path, monkeypatch):
    for index in range(2):
        admit(pool, tmp_path, index)
    epoch = pool.seal()
    calls = []

    def timeout(engine, case, candidate):
        calls.append(case.identity)
        return Evaluation('unavailable', 'executed', 'timeout')

    def boundary():
        if calls:
            raise EvaluationStopped('slice exhausted')

    monkeypatch.setattr(Evaluator, '_execute_system', timeout)
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        evaluator.assessment_id = 'bound-admission'
        evaluator.check_admission = boundary
        with pytest.raises(EvaluationStopped):
            evaluator.evaluate(epoch.epoch_id, statement('true'))
    with EpochEvaluator(pool, tmp_path / 'cache') as resumed:
        resumed.assessment_id = 'bound-admission'
        resumed.check_admission = lambda: None
        with pytest.raises(ValueError, match='assessment identity mismatch'):
            resumed.evaluate(epoch.epoch_id, statement('rax >= 0'))
        assert len(calls) == 1
        report = resumed.evaluate(epoch.epoch_id, statement('true'))
        assert report['summary']['unavailable'] == 2 and len(calls) == 2


def test_case_that_raises_does_not_advance_durable_cursor(pool, tmp_path, monkeypatch, executions):
    identities = [pool.case(admit(pool, tmp_path, i)).case.identity for i in range(3)]
    epoch = pool.seal()
    execute = Evaluator._execute_system
    attempts = []

    def interrupted(engine, case, candidate):
        attempts.append(case.identity)
        if len(attempts) == 2:
            raise RuntimeError('synthetic interruption within a case')
        return execute(engine, case, candidate)

    monkeypatch.setattr(Evaluator, '_execute_system', interrupted)
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        evaluator.assessment_id = 'interrupted-admission'
        evaluator.check_admission = lambda: None
        with pytest.raises(RuntimeError, match='within a case'):
            evaluator.evaluate(epoch.epoch_id, statement('true'))
    with EpochEvaluator(pool, tmp_path / 'cache') as resumed:
        resumed.assessment_id = 'interrupted-admission'
        resumed.check_admission = lambda: None
        report = resumed.evaluate(epoch.epoch_id, statement('true'))
    assert attempts == [identities[0], identities[1], identities[1], identities[2]]
    assert report['summary']['pass'] == 3
    assert [row['case_identity'] for row in report['cases']] == identities


def test_fast_function_replays_use_adaptive_batches_and_keep_caller_order(pool, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from test_incremental_store import finish_usable, function_entry
    entries = [function_entry(pool, tmp_path, mutation_id=i + 1, order=i) for i in range(300)]
    pool.admit_cases(entries)
    for entry in entries:
        finish_usable(pool, entry, iteration=entry['case'].mutation_id)
    epoch = pool.seal()
    calls = []
    clock = [0.0]
    cancellation = {'enabled': True, 'stopped': False}

    def boundary():
        if cancellation['stopped']:
            raise EvaluationStopped('cancelled after terminal batch')

    class Resident:
        def inventory(self):
            return SimpleNamespace(resident_id='resident-a', execution_sha256='c' * 64)

        def evaluate(self, patches, *, mutation_ids):
            calls.append(tuple(mutation_ids))
            clock[0] += .001 * len(mutation_ids)
            cancellation['stopped'] = cancellation['enabled']
            return [{'mutation': mutation, 'source': 'executed', 'outcome': 'normal', 'capture': None}
                    for mutation in reversed(mutation_ids)] + [{'type': 'done'}]

    monkeypatch.setattr(Evaluator, '_resident', lambda *args: Resident())
    monkeypatch.setattr('taosc_llm.incremental.evaluation.time', SimpleNamespace(monotonic=lambda: clock[0]))
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        evaluator.assessment_id = 'adaptive-admission'
        evaluator.check_admission = boundary
        evaluator.replay_deadline = 30.0
        with pytest.raises(EvaluationStopped, match='terminal batch'):
            evaluator.evaluate(epoch.epoch_id, statement('true'))
        cancellation.update(enabled=False, stopped=False)
        report = evaluator.evaluate(epoch.epoch_id, statement('true'))
        assert [row['case_id'] for row in report['cases']] == [entry['case_id'] for entry in entries]
        assert report['summary']['pass'] == len(entries)
        assert [mutation for batch in calls for mutation in batch] == list(range(1, len(entries) + 1))
        assert len(calls) < len(entries) // 16 and all(1 < len(batch) <= 256 for batch in calls)
        assert evaluator.evaluate(epoch.epoch_id, statement('true'), cold=True) == report


def test_unconfirmed_function_batch_cannot_advance_any_case(pool, tmp_path, monkeypatch):
    from test_incremental_store import finish_usable, function_entry
    entries = [function_entry(pool, tmp_path, mutation_id=i + 1, order=i) for i in range(3)]
    pool.admit_cases(entries)
    for entry in entries:
        finish_usable(pool, entry, iteration=entry['case'].mutation_id)
    epoch = pool.seal()
    calls = []

    def replay(engine, cases, candidate):
        calls.append(tuple(case.identity for case in cases))
        result = Evaluation('pass', 'executed', outcome=Outcome('resident-normal'))
        return [result] * (1 if len(calls) == 1 else len(cases))

    monkeypatch.setattr(Evaluator, 'evaluate_functions', replay)
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        evaluator.assessment_id = 'terminal-confirmation'
        evaluator.check_admission = lambda: None
        with pytest.raises(ValueError, match='terminal-confirmed'):
            evaluator.evaluate(epoch.epoch_id, statement('true'))
    with EpochEvaluator(pool, tmp_path / 'cache') as resumed:
        resumed.assessment_id = 'terminal-confirmation'
        resumed.check_admission = lambda: None
        report = resumed.evaluate(epoch.epoch_id, statement('true'))
    expected = tuple(entry['case'].identity for entry in entries)
    assert calls == [expected, expected]
    assert report['summary']['pass'] == 3
    assert [row['case_id'] for row in report['cases']] == [entry['case_id'] for entry in entries]


def test_completed_case_hits_do_not_serialize_hash_or_write_assessment_corpus(
        pool, tmp_path, executions, monkeypatch):
    from taosc_llm.incremental import evaluation
    for index in range(8):
        admit(pool, tmp_path, index)
    first = pool.seal()
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        evaluator.evaluate(first.epoch_id, statement('true'))
        changed = pool.seal(policy={'revision': 'new-report-same-case-cache'})
        evaluator.assessment_id = 'successful-host-admission'
        evaluator.check_admission = lambda: None
        evaluator.retain_assessment = True
        sql = []
        evaluator._cache.db.set_trace_callback(sql.append)
        digest, encode = evaluation._digest, evaluation._json

        def no_result_hash(value):
            assert not (isinstance(value, dict) and 'verdict' in value), 'per-case assessment hash'
            return digest(value)

        def no_assessment_copy(value):
            assert not (isinstance(value, dict) and 'identity' in value and 'result' in value)
            return encode(value)

        monkeypatch.setattr(evaluation, '_digest', no_result_hash)
        monkeypatch.setattr(evaluation, '_json', no_assessment_copy)
        report = evaluator.evaluate(changed.epoch_id, statement('true'))
        evaluator._finish_progress()
        assert report['summary']['pass'] == 8 and len(executions) == 8
        assert evaluator.last_stats['case_cache_hits'] == 8
        assert not any(('INSERT' in query or 'DELETE' in query) and 'assessment' in query
                       for query in sql)
        assert evaluator._cache.db.execute('SELECT COUNT(*) FROM assessments').fetchone() == (0,)
        assert evaluator._cache.db.execute('SELECT COUNT(*) FROM assessment_cases').fetchone() == (0,)


@pytest.mark.parametrize('domain', ['SYSTEM', 'FUNCTION'])
def test_256_unavailable_cases_checkpoint_sparse_gaps_with_bounded_commits(
        pool, tmp_path, monkeypatch, domain):
    if domain == 'SYSTEM':
        for index in range(256):
            admit(pool, tmp_path, index)
    else:
        from test_incremental_store import finish_usable, function_entry
        entries = [function_entry(pool, tmp_path, mutation_id=i + 1, order=i) for i in range(256)]
        pool.admit_cases(entries)
        for entry in entries:
            finish_usable(pool, entry, iteration=entry['case'].mutation_id)
    epoch = pool.seal()
    attempts = []

    def timeout(engine, case, candidate):
        attempts.append(case.identity)
        return Evaluation('unavailable', 'executed', 'timeout', prefix_fired=True)

    def unavailable_batch(engine, cases, candidate):
        assert len(cases) == 256
        return [timeout(engine, case, candidate) for case in cases]

    monkeypatch.setattr(Evaluator, '_execute_system', timeout)
    monkeypatch.setattr(Evaluator, 'evaluate_functions', unavailable_batch)
    with EpochEvaluator(pool, tmp_path / 'cache') as evaluator:
        evaluator.assessment_id = 'one-gap-batch'
        evaluator.check_admission = lambda: None
        evaluator.retain_assessment = True
        commits = []
        evaluator._cache.db.set_trace_callback(lambda query: commits.append(query) if query == 'COMMIT' else None)
        report = evaluator.evaluate(epoch.epoch_id, statement('true'))
        assert report['summary']['unavailable'] == 256 and len(attempts) == 256
        assert 0 < len(commits) <= 4
        assert evaluator._cache.db.execute('SELECT COUNT(*) FROM executions').fetchone() == (0,)
        assert evaluator._cache.db.execute('SELECT COUNT(*) FROM assessment_cases').fetchone() == (256,)
    with EpochEvaluator(pool, tmp_path / 'cache') as resumed:
        resumed.assessment_id = 'one-gap-batch'
        resumed.check_admission = lambda: None
        completed = resumed.evaluate(epoch.epoch_id, statement('true'))
        assert completed == report and len(attempts) == 256
        assert all(resumed.activity(row)['fired'] for row in completed['cases'])
        assert resumed._cache.db.execute('SELECT COUNT(*) FROM assessment_cases').fetchone() == (0,)
