"""Behavioral evaluation contracts; no provider or research target execution."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import threading
import time

import pytest

from binradar import binradar_taosc_predicates as predicates
from binradar.binradar_taosc_predicates import (
    CACHED_SNAPSHOT_HEADER, CACHED_SNAPSHOT_MAGIC,
    CACHED_SNAPSHOT_REGS, CACHED_SNAPSHOT_CLAMPS, CACHED_SNAPSHOT_FLAG_CWE805,
)
from taosc_llm import evaluation
from binradar.native_exec import ExecutionUnavailable, sha256


class Dataset:
    binary = 'harmless'
    patch_format = 'ERM generic'
    dataset_id = 'test-dataset'

    def __init__(self, root):
        self.root = root
        self.workdir = root / 'artifacts'
        self.workdir.mkdir()
        for name in ('harmless.orig', 'harmless.brcached'):
            (self.workdir / name).write_bytes(b'harmless-' + name.encode())
        predicates.write_runtime_predicates(self.workdir / 'brpatches.sbsv',
            predicates.PredicateFamily.GENERIC_ERM, [], observation=self.observation_binding())
        self.manifest = {'artifacts': {name: {'sha256': sha256(path)} for name, path in
                                     ((p.name, p) for p in self.workdir.iterdir())},
                         'patch': {'location': '0x10', 'destination': '0x20', 'address_domain': 'elf-va'},
                         'sources': {'concrete_run': None},
                         'oracles': {'concrete_reference': 33}}
        (root / 'input').write_bytes(b'input')
        self.rows = [{'id': 'system:0', 'domain': 'system', 'input_path': 'input',
                      'input_sha256': sha256(root / 'input'), 'source': {}, 'observation': {}, 'capture': None}]

    def artifact(self, name):
        return self.workdir / name

    def _runtime_manifest(self):
        return predicates.load_runtime_manifest(self.artifact('brpatches.sbsv'), include_source_lines=False)

    def observation_binding(self):
        return predicates.empty_runtime_observation()

    def validate_descriptor(self, descriptor):
        parsed = predicates.parse_predicate_descriptor(descriptor)
        predicates.validate_predicate_observations(parsed, self.observation_binding()['count'])
        return parsed

    def execution_environment(self):
        return {'BINARY': self.binary, 'TEST_CMD': '@@', 'BRCACHE_STACK_SIZE': '0'}

    def verify_artifacts(self):
        for name, record in self.manifest['artifacts'].items():
            if sha256(self.artifact(name)) != record['sha256']:
                raise ValueError('fixture artifact mismatch')

    @contextmanager
    def validation(self, *, check=None):
        if check is not None:
            check()
        self.verify_artifacts()
        yield self

    def cases(self, domain='all'):
        return [row for row in self.rows if domain == 'all' or row['domain'] == domain]

    def case(self, case_id):
        return next(row for row in self.rows if row['id'] == case_id)


def capture(dataset, *, values=(0,), branches=(0,), descriptor='p0', normal=False, same=None,
            cwe=False):
    raw = b''
    for value, branch in zip(values, branches):
        registers = [0] * 16
        # BinRadar register layout uses rax at index 0.
        registers[0] = value
        flags = CACHED_SNAPSHOT_FLAG_CWE805 if cwe else 0
        # Dense v3 remains a supported historical representative.
        raw += CACHED_SNAPSHOT_HEADER.pack(CACHED_SNAPSHOT_MAGIC, 3, 0, branch, 0, flags, 0, 0)
        if cwe:
            clamps = [(100, 200)] + [(0, 0)] * 255
            raw += CACHED_SNAPSHOT_CLAMPS.pack(*(cell for clamp in clamps for cell in clamp))
        raw += CACHED_SNAPSHOT_REGS.pack(*registers)
    digest = hashlib.sha256(raw).hexdigest()
    path = dataset.root / (digest + '.brch')
    path.write_bytes(raw)
    result = {'path': str(path), 'sha256': digest, 'artifact_sha256': sha256(dataset.artifact('harmless.brcached')),
              'branches': list(branches), 'descriptor': descriptor, 'complete': True,
              'observation': dataset.observation_binding(),
              'outcome': {'outcome': 'normal' if normal else 'crash', 'oracle': 'qasan-main-v2',
                          'fault_valid': not normal, 'fault_addr': 33}}
    if same is not None:
        result['same_crash'] = same
    return result


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, 'execution_identity', lambda: {'qemu': 'fixture', 'oracle': 'qasan-main-v2'})
    return Dataset(tmp_path)


@pytest.mark.parametrize('observations,expected', [
    (('normal', 'missing'), 'not_rejected'),
    (('target', 'missing'), 'reject_same_crash'),
    (('missing', 'missing'), 'not_rejected'),
    ((), 'unavailable'),
])
def test_aggregate_rejection_preserves_case_availability(
        dataset, tmp_path, observations, expected):
    original = dataset.rows[0]
    dataset.rows = [
        {**original, 'id': f'system:{index}',
         'capture': None if observation == 'missing' else
             capture(dataset, normal=observation == 'normal')}
        for index, observation in enumerate(observations)
    ]
    result = evaluation.evaluate_dataset(
        dataset, 'rax != 0', execute=False, include_poc=False,
        cache_dir=tmp_path / 'cache')
    assert result['status'] == expected
    assert result['verified'] is False
    assert result['quality']['counts']['total'] == len(observations)
    assert result['quality']['counts']['improved'] == 0
    if not observations or all(observation == 'missing' for observation in observations):
        assert result['quality']['status'] == 'incomplete'
        assert result['quality']['counts']['unavailable'] == len(observations)
    assert result['summary'] == {
        'total': len(observations),
        'reject_predicate_trap': 0,
        'reject_same_crash': observations.count('target'),
        'not_rejected': observations.count('normal'),
        'unavailable': observations.count('missing'),
    }
    for row, observation in zip(result['cases'], observations):
        if observation == 'missing':
            assert row['status'] == 'unavailable'
            assert row['reason'] == 'capture-unavailable'
            assert row['branches'] is None


@pytest.mark.parametrize(('extra', 'expected_quality', 'expected_diagnostic'), [
    ('normal', 'improved_with_regressions', 'not_rejected'),
    ('other', 'rejected', 'not_rejected'),
    ('target', 'rejected', 'reject_same_crash'),
    ('unavailable', 'incomplete', 'not_rejected'),
    ('baseline-gap', 'incomplete', 'not_rejected'),
    ('no-repair', 'unproven', 'not_rejected'),
])
def test_candidate_quality_keeps_target_diagnostic_and_soft_branch_cli_outcome(
        dataset, tmp_path, monkeypatch, extra, expected_quality, expected_diagnostic, capsys):
    from taosc_llm.cli import _run

    template = dataset.rows[0]
    dataset.rows = []
    for index in range(3):
        normal = index != 0 or extra == 'no-repair'
        neutral = capture(dataset, values=(1,), normal=normal)
        dataset.rows.append({**template, 'id': f'system:{index}', 'capture': neutral,
                             'observation': neutral['outcome']})
    if extra == 'baseline-gap':
        dataset.rows[2]['observation'] = capture(dataset)['outcome']

    def execute(ds, case, descriptor, directory):
        if case['id'] == 'system:2' and extra == 'unavailable':
            raise ExecutionUnavailable('capture-unavailable')
        crash = case['id'] == 'system:2' and extra in ('target', 'other')
        candidate = capture(ds, values=(1,), branches=(1,), descriptor=descriptor, normal=not crash)
        if crash and extra == 'other':
            candidate['outcome']['fault_addr'] = 44
        return candidate

    monkeypatch.setattr(evaluation, 'execute_capture', execute)
    result = evaluation.evaluate_dataset(dataset, 'rax != 0', include_poc=False, cache_dir=tmp_path / 'cache')
    assert result['status'] == expected_diagnostic
    assert result['quality']['status'] == expected_quality
    assert result['quality']['counts']['branch_regressions'] >= 1
    assert result['quality']['counts']['improved'] == (0 if extra == 'no-repair' else 1)
    assert _run('taosc-llm-evaluate', lambda: result) == 0
    assert json.loads(capsys.readouterr().out)['quality']['status'] == expected_quality


@pytest.mark.parametrize('status', [
    'improved', 'improved_with_regressions', 'rejected', 'incomplete', 'unproven',
])
@pytest.mark.parametrize('label', ['taosc-llm', 'taosc-llm-evaluate'])
def test_cli_candidate_quality_exit_status(status, label, capsys):
    from taosc_llm.cli import _run
    result = {'status': 'not_rejected', 'predicate': 'rax != 0', 'quality': {'status': status}}
    assert _run(label, lambda: result) == 0
    assert json.loads(capsys.readouterr().out) == result


def test_cli_neutral_warming_is_not_candidate_success_accounting(capsys):
    from taosc_llm.cli import _run
    result = {'status': 'not_rejected', 'predicate': None, 'quality': {'status': 'unproven'}}
    assert _run('taosc-llm-evaluate', lambda: result) == 0
    assert json.loads(capsys.readouterr().out) == result


def test_complete_equal_vector_reuses_real_same_crash(dataset, tmp_path):
    dataset.rows[0]['capture'] = capture(dataset, values=(0, 0), branches=(0, 0))
    result = evaluation.evaluate_dataset(dataset, 'rax != 0', execute=False, cache_dir=tmp_path / 'cache')
    assert result['status'] == 'reject_same_crash'
    assert result['verified'] is False
    assert result['cases'][0]['branches'] == [0, 0]
    assert result['cases'][0]['first_divergence'] is None


def test_first_divergence_executes_actual_candidate(dataset, tmp_path, monkeypatch):
    dataset.rows[0]['capture'] = capture(dataset, values=(0, 1, 0), branches=(0, 0, 0))
    calls = []
    def run(ds, case, descriptor, directory):
        calls.append(descriptor)
        return capture(ds, values=(0, 1), branches=(0, 1), descriptor=descriptor, normal=True)
    monkeypatch.setattr(evaluation, 'execute_capture', run)
    result = evaluation.evaluate_dataset(dataset, 'rax != 0', cache_dir=tmp_path / 'cache')
    assert len(calls) == 1
    row = result['cases'][0]
    assert row['source'] == 'executed'
    assert row['first_divergence'] == 1
    assert row['branches'] == [0, 1]
    assert row['status'] == 'not_rejected'


@pytest.mark.parametrize('state', ['absent', 'partial'])
def test_missing_or_partial_capture_requires_independent_execution(dataset, tmp_path, monkeypatch, state):
    if state == 'partial':
        dataset.rows[0]['capture'] = capture(dataset)
        Path(dataset.rows[0]['capture']['path']).write_bytes(b'BR')
    calls = []
    def run(ds, case, descriptor, directory):
        calls.append(case['id'])
        return capture(ds, descriptor=descriptor)
    monkeypatch.setattr(evaluation, 'execute_capture', run)
    result = evaluation.evaluate_dataset(dataset, 'rax != 0', cache_dir=tmp_path / 'cache')
    assert calls == ['system:0']
    # The host collected a real neutral control, then reused its equal vector.
    row = result['cases'][0]
    assert row['neutral_baseline']['source'] == 'executed'
    assert row['capture'] == row['neutral_baseline']['capture']
    assert row['report']['activation']['status'] == 'not_fired'


@pytest.mark.parametrize('reason', ['qasan-library-unavailable', 'qasan-preload-unavailable'])
def test_missing_qasan_runtime_cannot_be_a_normal_control(dataset, tmp_path, monkeypatch, reason):
    dataset.rows[0]['observation'] = {
        'exit': 'crash', 'concrete-oracle': 'qasan-main-v2',
        'concrete-fault-valid': True, 'fault-addr': 33}
    def unavailable(*args):
        raise ExecutionUnavailable(reason)
    monkeypatch.setattr(evaluation, 'execute_capture', unavailable)
    result = evaluation.evaluate_dataset(dataset, '0', cache_dir=tmp_path / 'cache')
    row = result['cases'][0]
    assert row['status'] == row['neutral_baseline']['status'] == 'unavailable'
    assert row['reason'] == row['neutral_baseline']['reason'] == reason
    assert row.get('outcome') is None
    assert row['report']['neutral_baseline']['outcome'] == 'unknown'
    assert result['quality']['counts']['improved'] == 0
    assert result['quality']['status'] == 'incomplete'


def test_qasan_library_change_invalidates_owned_neutral_cache(dataset, tmp_path, monkeypatch):
    runtime = {'qemu': 'same-tracer', 'qasan_library': 'before', 'oracle': 'qasan-main-v2'}
    monkeypatch.setattr(evaluation, 'execution_identity', lambda: dict(runtime))
    monkeypatch.setattr(evaluation, 'execute_capture', lambda ds, case, descriptor, directory:
                        capture(ds, descriptor=descriptor, normal=True))
    root = tmp_path / 'cache'
    first = evaluation.evaluate_dataset(dataset, '0', cache_dir=root)
    assert first['cases'][0]['neutral_baseline']['outcome']['outcome'] == 'normal'
    runtime['qasan_library'] = 'after'
    second = evaluation.evaluate_dataset(dataset, '0', cache_dir=root, execute=False)
    row = second['cases'][0]
    assert row['status'] == row['neutral_baseline']['status'] == 'unavailable'
    assert row.get('outcome') is None


@pytest.mark.parametrize('predicate', ['0', '1'])
def test_pre_suffix_execution_cache_is_not_reused(dataset, tmp_path, monkeypatch, predicate):
    from taosc_llm import execution

    current = execution.execution_identity()
    monkeypatch.setattr(evaluation, 'execution_identity',
                        lambda: {**current, 'cache_version': 1})
    normal = True
    calls = []

    def collect(ds, case, descriptor, directory):
        calls.append(descriptor)
        return capture(ds, descriptor=descriptor,
                       branches=(int(descriptor != 'p0'),), normal=normal)

    monkeypatch.setattr(evaluation, 'execute_capture', collect)
    root = tmp_path / 'cache'
    old = evaluation.evaluate_dataset(dataset, predicate, cache_dir=root)
    assert old['cases'][0]['outcome']['outcome'] == 'normal'
    old_calls = list(calls)
    monkeypatch.setattr(evaluation, 'execution_identity', lambda: dict(current))
    offline = evaluation.evaluate_dataset(dataset, predicate, cache_dir=root, execute=False)
    row = offline['cases'][0]
    assert row['status'] == row['neutral_baseline']['status'] == 'unavailable'
    assert row.get('outcome') is None
    assert calls == old_calls

    normal = False
    fresh = evaluation.evaluate_dataset(dataset, predicate, cache_dir=root)
    assert fresh['cases'][0]['status'] == 'reject_same_crash'
    assert fresh['cases'][0]['neutral_baseline']['source'] == 'executed'
    fresh_calls = list(calls)
    reused = evaluation.evaluate_dataset(dataset, predicate, cache_dir=root, execute=False)
    assert reused['cases'][0]['status'] == 'reject_same_crash'
    assert reused['cases'][0]['source'] == 'cache'
    assert calls == fresh_calls


def test_owned_cache_reused_offline_and_environment_invalidates(dataset, tmp_path, monkeypatch):
    calls = []
    def run(ds, case, descriptor, directory):
        calls.append(descriptor)
        return capture(ds, descriptor=descriptor)
    monkeypatch.setattr(evaluation, 'execute_capture', run)
    root = tmp_path / 'cache'
    source = tmp_path / 'evaluation.py'
    source.write_text('# before')
    monkeypatch.setattr(evaluation, '__file__', str(source))
    first = evaluation.evaluate_dataset(dataset, 'rax != 0', cache_dir=root)
    source.write_text('# unrelated edit')
    second = evaluation.evaluate_dataset(dataset, 'rax != 0', cache_dir=root, execute=False)
    assert first['candidate_id'] == second['candidate_id']
    assert first['status'] == second['status'] == 'reject_same_crash'
    assert second['cases'][0]['source'] == 'cache'
    dataset.execution_environment = lambda: {'BINARY': 'harmless', 'TEST_CMD': 'different'}
    third = evaluation.evaluate_dataset(dataset, 'rax != 0', cache_dir=root, execute=False)
    assert third['status'] == 'not_rejected'
    assert third['cases'][0]['status'] == 'unavailable'
    assert len(calls) == 1


def test_cached_capture_tampering_is_not_hidden_by_earlier_result(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, 'execute_capture',
                        lambda ds, case, descriptor, directory: capture(ds, descriptor=descriptor))
    cache = tmp_path / 'cache'
    first = evaluation.evaluate_dataset(dataset, '0', cache_dir=cache)
    assert first['status'] == 'reject_same_crash'
    Path(first['cases'][0]['capture']['path']).write_bytes(b'tampered after evaluation')
    monkeypatch.setattr(evaluation, 'execute_capture', lambda *args: pytest.fail('offline target execution'))
    second = evaluation.evaluate_dataset(dataset, '0', execute=False, cache_dir=cache)
    assert second['status'] == 'not_rejected'
    assert second['cases'][0]['status'] == 'unavailable'
    assert second['cases'][0]['reason'] == 'capture-hash-mismatch'
    assert second['cases'][0]['branches'] is None


@pytest.mark.parametrize('operation', ['evaluate', 'warm', 'snapshots'])
def test_independent_evaluation_operations_revalidate_prepared_artifacts(tmp_path, operation):
    from test_context_tools import make_dataset
    dataset = make_dataset(tmp_path / 'prepared', concrete_run=None)
    evaluation.evaluate_dataset(dataset, '0', execute=False, cache_dir=tmp_path / 'cache')
    committed = dataset.case('function:0')['capture']
    dataset.artifact(dataset.binary + '.orig').write_bytes(b'tampered after evaluation')
    with pytest.raises(ValueError, match='hash mismatch'):
        if operation == 'evaluate':
            evaluation.evaluate_dataset(dataset, '0', execute=False, cache_dir=tmp_path / 'cache')
        elif operation == 'warm':
            evaluation.warm_dataset(dataset, cache_dir=tmp_path / 'cache')
        else:
            evaluation._snapshots(dataset, committed)


def test_function_same_crash_offline_only_and_no_divergence_inference(dataset, tmp_path, monkeypatch):
    dataset.rows[0].update(id='function:0', domain='function', capture=capture(dataset, same=True))
    monkeypatch.setattr(evaluation, 'execute_capture', lambda *a: pytest.fail('mutation executed'))
    result = evaluation.evaluate_dataset(dataset, 'rax != 0', cache_dir=tmp_path / 'cache')
    assert result['status'] == 'reject_same_crash'
    result = evaluation.evaluate_dataset(dataset, '1', cache_dir=tmp_path / 'cache')
    assert result['status'] == 'not_rejected'
    assert result['cases'][0]['status'] == 'unavailable'
    assert result['cases'][0]['first_divergence'] == 0


def test_unavailable_oracle_is_not_rejection_or_success(dataset, tmp_path):
    dataset.rows[0]['capture'] = capture(dataset)
    dataset.rows[0]['capture']['outcome']['oracle'] = 'unavailable'
    result = evaluation.evaluate_dataset(dataset, '0', execute=False, cache_dir=tmp_path / 'cache')
    assert result['status'] == 'not_rejected'
    assert result['cases'][0]['status'] == 'unavailable'
    assert result['cases'][0]['reason'] == 'oracle-unavailable'


def test_representative_mirror_mismatch_not_reused(dataset, tmp_path):
    dataset.rows[0]['capture'] = capture(dataset, values=(1,), branches=(1,), descriptor='p0')
    result = evaluation.evaluate_dataset(dataset, '1', execute=False, cache_dir=tmp_path / 'cache')
    assert result['status'] == 'not_rejected'
    assert result['cases'][0]['status'] == 'unavailable'
    assert result['cases'][0]['reason'] == 'representative-evaluator-mismatch'


@pytest.mark.parametrize('predicate,values,branches', [
    ('rax / 0', (0,), (2,)), ('1 / rax', (1, 0), (1, 2)),
    ('min64 / rax', ((1 << 64) - 1,), (2,)),
])
def test_branch_two_is_unavailable_not_safe_original_branch(dataset, tmp_path, predicate, values, branches):
    from taosc_llm.family import parse_candidate
    candidate = parse_candidate('ERM generic', predicate)
    dataset.rows[0]['capture'] = capture(dataset, values=values, branches=branches, descriptor=candidate.descriptor)
    result = evaluation.evaluate_dataset(dataset, predicate, execute=False, cache_dir=tmp_path / 'cache')
    assert result['status'] == result['cases'][0]['status'] == 'reject_predicate_trap'
    assert result['cases'][0]['branches'] == list(branches)
    assert result['cases'][0]['reason'] == 'predicate-trap'
    assert result['admission']['trap_cases'] == ['system:0']
    assert result['summary']['reject_predicate_trap'] == 1


@pytest.mark.parametrize('predicate,rejected', [
    ('1 / rax', True), ('1 / rax && rax != 0', True),
    ('rax != 0 && 1 / rax', False),
])
def test_guard_order_controls_reachable_offline_trap_rejection(dataset, tmp_path, predicate, rejected):
    dataset.rows[0]['capture'] = capture(dataset, values=(0,), normal=True)
    result = evaluation.evaluate_dataset(dataset, predicate, execute=False, cache_dir=tmp_path / 'cache')
    assert result['status'] == ('reject_predicate_trap' if rejected else 'not_rejected')
    assert result['admission']['predicate_traps'] == int(rejected)
    if rejected:
        row = result['cases'][0]
        assert row['branches'] is None
        assert row['report']['candidate']['outcome'] == 'unknown'
        assert row['report']['activation']['status'] == 'unknown'


def test_offline_later_trap_after_divergence_is_not_a_reachable_witness(dataset, tmp_path):
    dataset.rows[0]['capture'] = capture(dataset, values=(1, 0), branches=(0, 0), normal=True)
    result = evaluation.evaluate_dataset(dataset, '1 / rax', execute=False, cache_dir=tmp_path / 'cache')
    assert result['cases'][0]['offline_branches'] == [1, 2]
    assert result['cases'][0]['reason'] == 'branch-divergence'
    assert result['status'] == 'not_rejected'
    assert result['admission']['predicate_traps'] == 0


def test_bounded_workers_and_duplicate_lock(dataset, tmp_path, monkeypatch):
    guard = threading.Lock()
    active = peak = calls = 0
    committed = capture(dataset)
    def run(ds, case, descriptor, directory):
        nonlocal active, peak, calls
        with guard:
            active += 1
            peak = max(peak, active)
            calls += 1
        time.sleep(.02)
        result = {**committed, 'descriptor': descriptor}
        with guard:
            active -= 1
        return result
    monkeypatch.setattr(evaluation, 'execute_capture', run)
    dataset.rows += [{**dataset.rows[0], 'id': f'system:{i}'} for i in range(1, 5)]
    root = tmp_path / 'cache'
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: evaluation.evaluate_dataset(dataset, '0', workers=2, cache_dir=root), range(2)))
    assert calls == 5
    assert peak <= 4  # Two independently bounded callers; duplicate cases serialize.
    assert all(r['status'] == 'reject_same_crash' for r in results)


@pytest.mark.parametrize('qemu', ['fixture', None])
@pytest.mark.parametrize('plan_identity', ['matching', 'missing', 'mismatch', 'legacy-table', 'wrong-table'])
def test_late_journal_commit_requires_tracer_identity_and_preserves_producer(
        dataset, tmp_path, monkeypatch, qemu, plan_identity):
    import json
    monkeypatch.setattr(evaluation, 'execution_identity', lambda: {'qemu': qemu, 'oracle': 'qasan-main-v2'})
    committed = capture(dataset)
    run = tmp_path / 'producer'
    channel = run / 'feedback-capture' / 'baseline'
    states = run / 'feedback-capture' / 'states'
    channel.mkdir(parents=True)
    states.mkdir()
    dataset.manifest['sources']['concrete_run'] = str(run)
    dataset.rows[0]['source'] = {'case_id': 0, 'filename': 'input'}
    root = tmp_path / 'cache'
    first = evaluation.evaluate_dataset(dataset, '0', execute=False, cache_dir=root)
    assert first['status'] == 'not_rejected'
    assert first['cases'][0]['status'] == 'unavailable'
    header = {'version': 1, 'channel': 'baseline', 'candidates': 'none',
              'brpatches.sbsv': sha256(dataset.artifact('brpatches.sbsv')), 'binradar.env': None,
              'context': {'observation': dataset.observation_binding(), 'original_sha256': sha256(dataset.artifact('harmless.orig')), 'qemu_sha256': qemu}}
    if plan_identity == 'missing':
        header['context'].pop('observation')
    elif plan_identity == 'mismatch':
        header['context']['observation']['plan_sha256'] = 'f' * 64
    elif plan_identity == 'legacy-table':
        header.pop('brpatches.sbsv')
        legacy = json.dumps({'version': 2, 'kind': 'generic-erm', 'predicates': [],
                             'observation': dataset.observation_binding()}).encode()
        header['brpatches.json'] = hashlib.sha256(legacy).hexdigest()
    elif plan_identity == 'wrong-table':
        header['brpatches.sbsv'] = 'f' * 64
    (channel / 'header.json').write_text(json.dumps(header))
    (states / (committed['sha256'] + '.brch')).write_bytes(Path(committed['path']).read_bytes())
    input_row = {'kind': 'input', 'case': 0, 'file': 'input', 'sha256': dataset.rows[0]['input_sha256']}
    trace = {'kind': 'trace', 'key': 'c0-b1', 'representative': 0, 'members': 'none',
             'artifact': committed['artifact_sha256'], 'artifact_name': 'harmless.brcached',
             'state_reason': 'none', 'state_sha256': committed['sha256'], 'capture_id': 0,
             'observation': 'unobserved', 'fault_source': 'native', 'raw_fault_addr': 33,
             'fault_image': 'none', 'fault_offset': 0,
             'hits': 1, 'branches': '00', **committed['outcome']}
    journal = channel / '0.jsonl'
    journal.write_text(json.dumps(input_row) + '\n' + json.dumps(trace))
    partial = evaluation.evaluate_dataset(dataset, '0', execute=False, cache_dir=root)
    assert partial['status'] == 'not_rejected'
    assert partial['cases'][0]['status'] == 'unavailable'
    with journal.open('a') as stream:
        stream.write('\n')
    before = journal.read_bytes()
    final = evaluation.evaluate_dataset(dataset, '0', execute=False, cache_dir=root)
    admitted = qemu and plan_identity == 'matching'
    assert final['status'] == ('reject_same_crash' if admitted else 'not_rejected')
    assert final['cases'][0]['status'] == ('reject_same_crash' if admitted else 'unavailable')
    assert final['cases'][0]['source'] == ('cache' if admitted else 'unavailable')
    assert journal.read_bytes() == before


def test_republished_producer_header_is_reauthenticated_between_cases(dataset, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from binradar.binradar_feedback_capture import CaptureJournal

    committed = capture(dataset)
    run = tmp_path / 'producer'
    (run / 'minimized').mkdir(parents=True)
    (run / 'minimized/input').write_bytes((dataset.root / 'input').read_bytes())
    dataset.manifest['sources']['concrete_run'] = str(run)
    dataset.rows[0]['source'] = {'case_id': 0, 'filename': 'input'}
    dataset.rows.append({**dataset.rows[0], 'id': 'system:1',
                         'source': {'case_id': 1, 'filename': 'input'}})
    source = 'rax == 0'
    table = dataset.artifact('brpatches.sbsv')
    predicates.write_runtime_predicates(table, predicates.PredicateFamily.GENERIC_ERM,
        [predicates.PredicateRecord(1, 7, source, predicates.predicate_to_branch_patch_str(source))])
    dataset.manifest['artifacts'][table.name]['sha256'] = sha256(table)
    journal = CaptureJournal(str(run), 'baseline', workdir=str(dataset.workdir), candidates=[1],
        context={'original_sha256': sha256(dataset.artifact('harmless.orig')), 'qemu_sha256': 'fixture'})
    journal.record(1, 'input', representative=1, members=[1], branches=[0],
        artifact=str(dataset.artifact('harmless.brcached')),
        snapshots=[predicates.CachedSnapshot(1, 0, (0,) * 16)],
        probe=SimpleNamespace(exit_info='crash', concrete_fault_addr=33, concrete_oracle='qasan-main-v2'))
    header_path = run / 'feedback-capture/baseline/header.json'
    header = json.loads(header_path.read_text())

    def execute_after_republication(ds, case, descriptor, directory):
        if case['id'] == 'system:0':
            # Case 0 has no journal capture. While it executes, the producer
            # republishes the same channel under a different tracer identity.
            replaced = {**header, 'context': {**header['context'], 'qemu_sha256': 'other-tracer'}}
            header_path.write_text(json.dumps(replaced))
            return committed
        raise ExecutionUnavailable('replacement-producer-unavailable')

    monkeypatch.setattr(evaluation, 'execute_capture', execute_after_republication)
    root = tmp_path / 'cache'
    result = evaluation.evaluate_dataset(dataset, '0', workers=1, cache_dir=root)
    assert result['cases'][0]['status'] == 'reject_same_crash'
    assert result['cases'][1]['status'] == 'unavailable'
    assert result['cases'][1]['source'] == 'unavailable'
    # The journal bytes are reusable only after a currently matching header
    # authenticates them, not because a previous operation trusted this path.
    header_path.write_text(json.dumps(header))
    restored = evaluation.evaluate_dataset(dataset, '0', case_ids=['system:1'],
                                           execute=False, cache_dir=root)
    assert restored['cases'][0]['status'] == 'reject_same_crash'
    assert restored['cases'][0]['source'] == 'cache'


@pytest.mark.parametrize('value', [[], None, 1, 'cache', {'identity': {}, 'capture': []}])
def test_malformed_cache_records_are_unavailable(tmp_path, value):
    import json
    path = tmp_path / 'record.json'
    path.write_text(json.dumps(value))
    assert evaluation._cache_record(path, {}) is None


@pytest.mark.parametrize('cwe', [False, True])
def test_absolute_capture_descriptor_must_match_dataset_family(dataset, tmp_path, cwe):
    from taosc_llm.family import parse_candidate
    if cwe:
        dataset.patch_format = 'ERM CWE-805'
        descriptor = parse_candidate('ERM generic', '0').descriptor
        predicate = 's->rax >= i->begin && s->rax < i->end'
        committed = capture(dataset, values=(), branches=(), descriptor=descriptor)
    else:
        descriptor = parse_candidate('ERM CWE-805', 's->rax >= i->begin && s->rax < i->end').descriptor
        predicate = '1'
        committed = capture(dataset, branches=(1,), descriptor=descriptor)
    dataset.rows[0]['capture'] = committed
    result = evaluation.evaluate_dataset(dataset, predicate, execute=False, cache_dir=tmp_path / 'cache')
    assert result['status'] == 'not_rejected'
    assert result['cases'][0]['status'] == 'unavailable'
    assert result['cases'][0]['reason'] == 'capture-descriptor-family-mismatch'


@pytest.mark.parametrize('args', [
    ['--warm', '--timeout', '0'], ['--warm', '--timeout', 'inf'], ['--warm', '--timeout', '-1'],
    ['--warm', '--timeout', 'nan'], ['--verify', '--timeout', '2'], ['--predicate', '0', '--timeout', '2'],
])
def test_evaluator_timeout_is_for_positive_warm_budgets_only(tmp_path, args):
    from taosc_llm.cli import evaluate_main
    with pytest.raises(SystemExit) as exc:
        evaluate_main(['--dataset', str(tmp_path), *args])
    assert exc.value.code == 2


def test_warm_is_explicit_neutral_descriptor(dataset, tmp_path, monkeypatch):
    dataset.patch_format = 'ERM CWE-805'
    calls = []
    def run(ds, case, descriptor, directory):
        calls.append(descriptor)
        # No hits is valid for either family and needs no fabricated predicate.
        return capture(ds, values=(), branches=(), descriptor=descriptor)
    monkeypatch.setattr(evaluation, 'execute_capture', run)
    result = evaluation.warm_dataset(dataset, cache_dir=tmp_path / 'cache')
    assert calls == ['p0']
    assert result['predicate'] is None
    assert result['verified'] is False


@pytest.mark.parametrize('workers', [1, 2])
def test_warm_prioritizes_poc_then_controls_and_drains_only_active_jobs(
        dataset, tmp_path, monkeypatch, workers):
    from types import SimpleNamespace
    from taosc_llm import poc

    original = dataset.rows[0]
    target = {'outcome': 'crash', 'oracle': 'qasan-main-v2', 'fault_valid': True, 'fault_addr': 33}
    dataset.rows = [{**original, 'id': f'system:{i}', 'observation': observation}
                    for i, observation in enumerate((target, target, {**target, 'fault_addr': 42},
                                                      {'exit': 'ok', 'concrete-oracle': 'qasan-main-v2'}))]
    monkeypatch.setattr(poc, 'poc_case', lambda ds: ds.rows[1])
    now = [0.0]
    monkeypatch.setattr(evaluation, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    calls = []
    barrier = threading.Barrier(workers)

    def run(ds, case, descriptor, directory):
        calls.append(case['id'])
        barrier.wait(timeout=3)
        if len(calls) >= 2:
            now[0] = 11.0
        return capture(ds, normal=case['id'] == 'system:3', values=(int(case['id'][-1]),))

    monkeypatch.setattr(evaluation, 'execute_capture', run)
    cache = tmp_path / 'cache'
    result = evaluation.warm_dataset(dataset, cache_dir=cache, workers=workers, timeout=10)
    assert sorted(calls) == ['system:1', 'system:3']
    if workers == 1:
        assert calls[0] == 'system:1'
    assert [item['case_id'] for item in result['cases']] == [row['id'] for row in dataset.rows]
    budget = result['warm_budget']
    assert budget['timed_out'] and budget['unstarted_cases'] == budget['completed_cases'] == 2
    assert budget['unstarted_by_outcome'] == {'target_crash': 1, 'other_crash': 1}
    assert budget['elapsed_seconds'] == 11 and budget['timeout_seconds'] == 10
    for row in result['cases'][::2]:
        assert row['source'] == row['status'] == 'unavailable' and row['reason'] == 'warm-timeout'
        assert row['capture'] is row['branches'] is row['outcome'] is None
        for role in ('candidate', 'neutral_baseline'):
            projected = row['report'][role]
            assert projected['outcome'] == 'unknown' and projected['reason'] == 'warm-timeout'
            assert projected['capture'] == {'status': 'unavailable', 'total_hits': None}
    records = [json.loads(path.read_text()) for path in cache.glob('evaluation-v3/*/*.json')]
    assert sorted(rec['identity']['case'] for rec in records) == sorted(calls)
    # A new invocation can still warm omitted cases. Drained executions persisted.
    second = evaluation.warm_dataset(dataset, cache_dir=cache, workers=workers)
    assert not second['warm_budget']['timed_out']
    assert sorted(calls[2:]) == ['system:0', 'system:2']


def test_warm_expiring_during_cache_lookup_does_not_launch(dataset, tmp_path, monkeypatch):
    from types import SimpleNamespace
    now = [0.0]
    monkeypatch.setattr(evaluation, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    def miss(*args):
        now[0] = 1.0
    monkeypatch.setattr(evaluation, '_cache_record', miss)
    monkeypatch.setattr(evaluation, 'execute_capture', lambda *_: pytest.fail('late launch'))
    cache = tmp_path / 'cache'
    result = evaluation.warm_dataset(dataset, cache_dir=cache, timeout=1)
    assert result['status'] == 'unavailable' and result['cases'][0]['reason'] == 'warm-timeout'
    assert not list(cache.rglob('*.json'))


@pytest.mark.parametrize('timeout', [0, -1, True, float('inf'), float('nan')])
def test_warm_rejects_invalid_budget_before_execution(dataset, timeout, tmp_path):
    with pytest.raises(ValueError, match='positive finite'):
        evaluation.warm_dataset(dataset, cache_dir=tmp_path / 'cache', timeout=timeout)


def test_compressed_normal_representative_requires_entire_ordered_vector(dataset, tmp_path):
    import zlib

    values = (0,) * 31 + (1,)
    saved = capture(dataset, values=values, branches=(0,) * len(values), normal=True)
    raw = Path(saved['path'])
    encoded = raw.with_suffix('.brch.zlib')
    encoded.write_bytes(zlib.compress(raw.read_bytes()))
    dataset.rows[0]['capture'] = {**saved, 'path': str(encoded)}
    def offline(predicate):
        return evaluation.evaluate_dataset(dataset, predicate, execute=False, include_poc=False,
                                           cache_dir=tmp_path / 'cache')['cases'][0]
    matching = offline('rax > 1')
    assert matching['status'] == 'not_rejected'
    assert matching['branches'] == [0] * len(values)
    diverged = offline('rax != 0')
    assert diverged['status'] == 'unavailable' and diverged['branches'] is None
    assert diverged['first_divergence'] == len(values) - 1
    encoded.write_bytes(encoded.read_bytes() + zlib.compress(b''))
    assert offline('rax > 1')['status'] == 'unavailable'


def representative_scenario(dataset, cwe):
    from taosc_llm.family import parse_candidate
    pointer = 's->rax >= i->begin && s->rax < i->end'
    dataset.patch_format = 'ERM CWE-805' if cwe else 'ERM generic'
    expressions = ((pointer, f'({pointer}) || ({pointer})', '1 * s->rax < i->end - i->begin')
                   if cwe else ('rax != 0', 'rax > 0', 'rax == 0'))
    values = (99, 100, 99) if cwe else (1, 0, 1)
    candidates = [parse_candidate(dataset.patch_format, expression) for expression in expressions]
    dataset.rows[0]['capture'] = capture(dataset, values=values, branches=(0, 0, 0), cwe=cwe)
    return expressions, candidates, values


@pytest.mark.parametrize('cwe', [False, True])
def test_durable_nonneutral_representative_reuses_different_descriptor(dataset, tmp_path, monkeypatch, cwe):
    expressions, candidates, values = representative_scenario(dataset, cwe)
    actual = {candidates[0].descriptor: (1, 0, 1), candidates[2].descriptor: (0, 1, 0)}
    executions = []
    def run(ds, case, descriptor, directory):
        executions.append(descriptor)
        return capture(ds, values=values, branches=actual[descriptor], descriptor=descriptor,
                       normal=True, cwe=cwe)
    monkeypatch.setattr(evaluation, 'execute_capture', run)
    cache = tmp_path / 'cache'
    first = evaluation.evaluate_dataset(dataset, expressions[0], cache_dir=cache)
    assert first['cases'][0]['source'] == 'executed'
    assert first['cases'][0]['branches'] == [1, 0, 1]
    # A separate API operation must discover the real A capture through the
    # durable pool; B has no exact record and differs from the neutral vector.
    second = evaluation.evaluate_dataset(dataset, expressions[1], execute=False, cache_dir=cache)
    row = second['cases'][0]
    assert row['status'] == 'not_rejected'
    assert row['source'] == 'cache'
    assert row['reuse'] == 'full-vector-equivalent'
    assert row['capture']['descriptor'] == candidates[0].descriptor
    assert row['report']['candidate']['capture']['total_hits'] == 3
    third = evaluation.evaluate_dataset(dataset, expressions[2], cache_dir=cache)
    assert third['cases'][0]['source'] == 'executed'
    assert third['cases'][0]['branches'] == [0, 1, 0]
    assert executions == [candidates[0].descriptor, candidates[2].descriptor]


def test_screening_preserves_traps_hits_and_last_valid_divergence(dataset, tmp_path, monkeypatch):
    from contextlib import closing
    from taosc_llm.family import parse_candidate

    cache = tmp_path / 'cache'
    dataset.rows[0]['capture'] = capture(dataset, values=(0, 1, 2), branches=(0, 0, 0))
    predicates = ['rax == 0', 'rax == 1', 'rax == 2']
    descriptors = [parse_candidate(dataset.patch_format, text).descriptor for text in predicates]

    def execute(ds, case, descriptor, directory):
        position = descriptors.index(descriptor)
        return capture(ds, descriptor=descriptor, normal=True,
                       values=(0, 3, 2) if position == 0 else (0, 1, 2),
                       branches=tuple(int(i == position) for i in range(3)))

    def offline(expression):
        return evaluation.evaluate_dataset(dataset, expression, execute=False, cache_dir=cache)['cases'][0]

    monkeypatch.setattr(evaluation, 'execute_capture', execute)
    with closing(evaluation._EvaluationSession()) as session:
        dataset._evaluation_session = session
        stored = [evaluation.evaluate_dataset(dataset, text, cache_dir=cache)['cases'][0]['capture']
                  for text in predicates]
        # The last divergence witness still comes from the actual capture,
        # but none of this session's own descriptor JSON needs reopening.
        assert offline('1')['offline_reference'] == stored[-1]
        reads = []
        read = evaluation._cache_record
        def counted(path, key):
            reads.append(key['descriptor'])
            return read(path, key)
        monkeypatch.setattr(evaluation, '_cache_record', counted)
        assert offline('rax >= 0')['offline_reference'] == stored[-1]
        assert not set(descriptors).intersection(reads)
        hit = offline('rax < 1')
        assert hit['capture'] == stored[0]
        hit['capture']['branches'].clear()
        assert offline('rax < 1')['capture'] == stored[0]
        # The neutral disagrees before hit 1, but A actually reaches the trap.
        assert offline('3 / (3 - rax)')['status'] == 'reject_predicate_trap'
        Path(stored[-1]['path']).write_bytes(b'damaged tail')
        fallback = offline('1')
        assert fallback['offline_reference'] == stored[-2]
        assert fallback['branches'] is None and fallback['reason'] == 'capture-hash-mismatch'
        Path(stored[0]['path']).write_bytes(b'damaged matching record')
        assert offline('rax < 1')['status'] == 'unavailable'


@pytest.mark.parametrize('cwe', [False, True])
def test_parallel_equivalent_descriptors_share_real_representative(dataset, tmp_path, monkeypatch, cwe):
    expressions, candidates, values = representative_scenario(dataset, cwe)
    gate = threading.Barrier(2)
    executions = []
    def run(ds, case, descriptor, directory):
        executions.append(descriptor)
        time.sleep(0.03)
        return capture(ds, values=values, branches=(1, 0, 1), descriptor=descriptor,
                       normal=True, cwe=cwe)
    monkeypatch.setattr(evaluation, 'execute_capture', run)
    def evaluate(expression):
        gate.wait(timeout=5)
        return evaluation.evaluate_dataset(dataset, expression, cache_dir=tmp_path / 'cache')
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(evaluate, expressions[:2]))
    assert len(executions) == 1
    assert all(result['cases'][0]['status'] == 'not_rejected' for result in results)
    assert {result['cases'][0]['source'] for result in results} == {'executed', 'cache'}
    assert all(result['cases'][0]['capture']['descriptor'] == executions[0] for result in results)


@pytest.mark.parametrize('change', ['dataset', 'input', 'case', 'source', 'observation',
                                    'environment', 'oracle', 'runtime', 'evaluator'])
def test_representative_pool_retains_every_non_descriptor_identity(dataset, tmp_path, monkeypatch, change):
    expressions, candidates, values = representative_scenario(dataset, False)
    monkeypatch.setattr(evaluation, 'execute_capture', lambda ds, case, descriptor, directory:
                        capture(ds, values=values, branches=(1, 0, 1), descriptor=descriptor, normal=True))
    cache = tmp_path / 'cache'
    assert evaluation.evaluate_dataset(dataset, expressions[0], cache_dir=cache)['status'] == 'not_rejected'
    if change == 'dataset':
        dataset.dataset_id = 'other-dataset'
    elif change == 'input':
        dataset.rows[0]['input_sha256'] = 'f' * 64
    elif change == 'case':
        dataset.rows[0]['id'] = 'system:9'
    elif change == 'source':
        dataset.rows[0]['source'] = {'filename': 'other-input'}
    elif change == 'observation':
        dataset.rows[0]['observation'] = {'exit': 'ok'}
    elif change == 'environment':
        monkeypatch.setattr(dataset, 'execution_environment', lambda: {'BINARY': 'harmless', 'TEST_CMD': 'changed'})
    elif change == 'oracle':
        dataset.manifest['oracles']['concrete_reference'] = 44
    elif change == 'runtime':
        monkeypatch.setattr(evaluation, 'execution_identity', lambda: {'qemu': 'other', 'oracle': 'qasan-main-v2'})
    else:
        monkeypatch.setattr(evaluation, 'EVALUATOR_VERSION', evaluation.EVALUATOR_VERSION + 1)
    second = evaluation.evaluate_dataset(dataset, expressions[1], execute=False, cache_dir=cache)
    assert second['status'] == 'not_rejected'
    assert second['cases'][0]['status'] == 'unavailable'
    assert second['cases'][0]['branches'] is None


@pytest.mark.parametrize('damage', ['bytes', 'partial', 'selector', 'mirror', 'sidecar', 'index', 'record', 'metadata'])
def test_damaged_durable_representative_never_becomes_success(dataset, tmp_path, monkeypatch, damage):
    import json
    expressions, candidates, values = representative_scenario(dataset, False)
    monkeypatch.setattr(evaluation, 'execute_capture', lambda ds, case, descriptor, directory:
                        capture(ds, values=values, branches=(1, 0, 1), descriptor=descriptor, normal=True))
    cache = tmp_path / 'cache'
    first = evaluation.evaluate_dataset(dataset, expressions[0], cache_dir=cache)
    saved = first['cases'][0]['capture']
    root = cache / 'evaluation-v3' / evaluation._digest(dataset.dataset_id)
    index_path = next(root.glob('*.representatives.json'))
    index = json.loads(index_path.read_text())
    identity = {**index['identity'], 'descriptor': candidates[0].descriptor}
    record_path = root / (evaluation._digest(identity) + '.json')
    record = json.loads(record_path.read_text())
    if damage == 'bytes':
        Path(saved['path']).write_bytes(b'corrupt')
    elif damage == 'partial':
        raw = Path(saved['path']).read_bytes()[:-1]
        Path(saved['path']).write_bytes(raw)
        record['capture']['sha256'] = hashlib.sha256(raw).hexdigest()
    elif damage == 'selector':
        record['capture']['patch_id'] = 27
    elif damage == 'mirror':
        record['capture']['descriptor'] = 'p0'
    elif damage == 'sidecar':
        sidecar = tmp_path / 'sidecar.sbsv'
        sidecar.write_text('changed')
        record['capture']['sidecar'] = {'path': str(sidecar), 'sha256': '0' * 64}
    elif damage == 'index':
        index['descriptors'].append(None)
        index_path.write_text(json.dumps(index))
    elif damage == 'metadata':
        record['capture']['outcome']['fault_addr'] = 999
    else:
        record = {'identity': identity, 'capture': []}
    if damage != 'metadata' and isinstance(record.get('capture'), dict):
        record['capture_digest'] = evaluation._digest(record['capture'])
    record_path.write_text(json.dumps(record))
    second = evaluation.evaluate_dataset(dataset, expressions[1], execute=False, cache_dir=cache)
    assert second['status'] == 'not_rejected'
    assert second['cases'][0]['status'] == 'unavailable'
    assert second['cases'][0]['branches'] is None


@pytest.mark.parametrize('cwe', [False, True])
@pytest.mark.parametrize('state', ['trap', 'timeout', 'incomplete'])
def test_unusable_real_execution_is_not_published_as_representative(dataset, tmp_path, monkeypatch, cwe, state):
    from taosc_llm.family import parse_candidate
    expressions, candidates, values = representative_scenario(dataset, cwe)
    branches = (1, 0, 1)
    if state == 'trap':
        atom = '8 * s->rax < i->end - i->begin' if cwe else 'rax / 0'
        expressions = (atom, f'({atom}) || ({atom})')
        candidates = [parse_candidate(dataset.patch_format, expression) for expression in expressions]
        values = ((1 << 64) - 1,) if cwe else (1,)
        branches = (2,)
        # No neutral state may short-circuit the actual execution under test.
        dataset.rows[0]['capture'] = None
    def run(ds, case, descriptor, directory):
        if state == 'trap' and descriptor == 'p0':
            raise ExecutionUnavailable('capture-unavailable')
        result = capture(ds, values=values, branches=branches, descriptor=descriptor, normal=True, cwe=cwe)
        if state == 'timeout':
            result['outcome']['outcome'] = 'timeout'
        elif state == 'incomplete':
            result['complete'] = False
        return result
    monkeypatch.setattr(evaluation, 'execute_capture', run)
    cache = tmp_path / 'cache'
    first = evaluation.evaluate_dataset(dataset, expressions[0], cache_dir=cache)
    assert first['status'] == ('reject_predicate_trap' if state == 'trap' else 'not_rejected')
    assert first['cases'][0]['status'] == ('reject_predicate_trap' if state == 'trap' else 'unavailable')
    assert first['cases'][0]['source'] == 'executed'
    second = evaluation.evaluate_dataset(dataset, expressions[1], execute=False, cache_dir=cache)
    assert second['status'] == 'not_rejected'
    assert second['cases'][0]['status'] == 'unavailable'
    assert second['cases'][0]['branches'] is None
    root = cache / 'evaluation-v3' / evaluation._digest(dataset.dataset_id)
    assert not list(root.glob('*.representatives.json'))


def test_operation_stop_propagates_and_prevents_remaining_concrete_cases(dataset, tmp_path, monkeypatch):
    class SearchStopped(RuntimeError):
        pass
    stopped = threading.Event()
    executions = []
    dataset.rows += [{**dataset.rows[0], 'id': f'system:{index}'} for index in range(1, 20)]
    def check():
        if stopped.is_set():
            raise SearchStopped('cancelled')
    def run(ds, case, descriptor, directory):
        executions.append((case['id'], descriptor))
        stopped.set()
        return capture(ds, descriptor=descriptor)
    monkeypatch.setattr(evaluation, 'execute_capture', run)
    cache = tmp_path / 'cache'
    with pytest.raises(SearchStopped, match='cancelled'):
        evaluation.evaluate_dataset(dataset, '1', workers=1, cache_dir=cache, operation_check=check)
    assert executions == [('system:0', 'p0')]
    root = cache / 'evaluation-v3' / evaluation._digest(dataset.dataset_id)
    assert not list(root.glob('*.result.json'))


def test_operation_stop_interrupts_contended_pool_lock_without_releasing_owner(tmp_path):
    class SearchStopped(RuntimeError):
        pass
    path = tmp_path / 'pool.lock'
    checks = 0
    def check():
        nonlocal checks
        checks += 1
        if checks > 1:
            raise SearchStopped('cancelled while waiting')
    with evaluation._lock(path):
        with pytest.raises(SearchStopped, match='while waiting'):
            with evaluation._lock(path, operation_check=check):
                pytest.fail('contended cancelled operation acquired lock')
        # The interrupted waiter must not unlock the original owner's flock.
        with path.open('a') as contender:
            with pytest.raises(BlockingIOError):
                evaluation.fcntl.flock(contender, evaluation.fcntl.LOCK_EX | evaluation.fcntl.LOCK_NB)
    with evaluation._lock(path, operation_check=lambda: None):
        assert path.is_file()


def evaluate_with_failures(dataset, cache, failures, predicate='rax != 0', *, case_ids=None,
                           execute=True):
    from taosc_llm.family import parse_candidate
    with dataset.validation() as view:
        candidate = None if predicate is None else parse_candidate(view.patch_format, predicate)
        descriptor = 'p0' if candidate is None else candidate.descriptor
        return evaluation._evaluate(view, candidate, descriptor, case_ids=case_ids,
                                    workers=1, execute=execute, cache_dir=cache,
                                    include_poc=False, execution_failures=failures)


def test_exact_concrete_timeout_repeat_remains_unavailable_without_execution(dataset, tmp_path, monkeypatch):
    calls = []
    def timeout(ds, case, descriptor, directory):
        calls.append((case['id'], descriptor))
        raise ExecutionUnavailable('timeout')
    monkeypatch.setattr(evaluation, 'execute_capture', timeout)
    failures = evaluation._ExecutionFailures()
    cache = tmp_path / 'cache'
    first = evaluate_with_failures(dataset, cache, failures)
    executed = calls.copy()
    second = evaluate_with_failures(dataset, cache, failures)
    assert len(executed) == 2
    assert calls == executed
    for result in (first, second):
        row = result['cases'][0]
        for record in (row, row['neutral_baseline']):
            assert record['status'] == 'unavailable'
            assert record['reason'] == 'timeout'
            assert record['ignored'] is True
            assert record['branches'] is None
            assert record.get('capture') is None
            assert record.get('outcome') is None
        assert row['report']['candidate']['outcome'] == 'unknown'
        assert result['quality']['counts']['improved'] == 0
    assert second['cases'][0]['timeout_memoized'] is True
    offline = evaluate_with_failures(dataset, cache, failures, execute=False)
    assert offline['cases'][0]['reason'] == 'capture-unavailable'
    assert not offline['cases'][0].get('timeout_memoized')


@pytest.mark.parametrize('change', ['descriptor', 'timeout', 'default-timeout', 'artifact',
                                    'context', 'case', 'input', 'source', 'observation',
                                    'environment', 'oracle', 'runtime', 'plan'])
def test_timeout_memo_requires_exact_fresh_execution_identity(dataset, tmp_path, monkeypatch, change):
    calls = []
    runtime = {'qemu': 'fixture', 'qasan_library': 'one', 'oracle': 'qasan-main-v2'}
    monkeypatch.setattr(evaluation, 'execution_identity', lambda: dict(runtime))
    def timeout(ds, case, descriptor, directory):
        calls.append((case['id'], descriptor))
        raise ExecutionUnavailable('timeout')
    monkeypatch.setattr(evaluation, 'execute_capture', timeout)
    failures = evaluation._ExecutionFailures()
    cache = tmp_path / 'cache'
    evaluate_with_failures(dataset, cache, failures)
    count = len(calls)
    predicate = 'rax != 0'
    settings = dataset.execution_environment()
    if change == 'descriptor':
        predicate = 'rax > 0'
    elif change == 'timeout':
        dataset.execution_environment = lambda: {**settings, 'BINRADAR_QEMU_EXEC_TIMEOUT': '7'}
    elif change == 'default-timeout':
        monkeypatch.setattr(evaluation.binradar_utils, 'QEMU_EXEC_TIMEOUT_DEFAULT', 7.0)
    elif change == 'artifact':
        artifact = dataset.artifact('harmless.brcached')
        artifact.write_bytes(b'new harmless artifact')
        dataset.manifest['artifacts'][artifact.name]['sha256'] = sha256(artifact)
    elif change == 'context':
        dataset.dataset_id = 'different-context'
    elif change == 'case':
        dataset.rows[0]['id'] = 'system:9'
    elif change == 'input':
        (dataset.root / 'input').write_bytes(b'changed harmless input')
        dataset.rows[0]['input_sha256'] = sha256(dataset.root / 'input')
    elif change == 'source':
        dataset.rows[0]['source'] = {'version': 2}
    elif change == 'observation':
        dataset.rows[0]['observation'] = {'exit': 'ok', 'concrete-oracle': 'qasan-main-v2'}
    elif change == 'environment':
        dataset.execution_environment = lambda: {**settings, 'TEST_CMD': 'changed @@'}
    elif change == 'oracle':
        dataset.manifest['oracles']['concrete_reference'] = 44
    elif change == 'runtime':
        runtime['qasan_library'] = 'two'
    else:
        binding = dataset.observation_binding()
        dataset.observation_binding = lambda: {**binding, 'plan_sha256': '1' * 64}
    result = evaluate_with_failures(dataset, cache, failures, predicate)
    assert len(calls) == count + (1 if change == 'descriptor' else 2)
    assert result['cases'][0]['status'] == 'unavailable'
    assert result['cases'][0]['reason'] == 'timeout'
    assert not result['cases'][0].get('timeout_memoized')


def _limited_capture(ds, descriptor, *, rle):
    result = capture(ds, descriptor=descriptor, branches=(int(descriptor != 'p0'),), normal=True)
    Path(result['path']).unlink()
    result.update(complete=False, reason='cached snapshot capture truncated')
    if rle:
        runs = [[0, 56_417_565]] if descriptor == 'p0' else [[0, 56_417_564], [1, 1]]
        result.update(branches=None, branches_rle=runs, total_hits=56_417_565)
    return result


@pytest.mark.parametrize('rle', [False, True])
def test_truncated_own_cache_is_diagnostic_only_for_each_descriptor(dataset, tmp_path, monkeypatch, rle):
    calls = []
    def run(ds, case, descriptor, directory):
        calls.append(descriptor)
        return _limited_capture(ds, descriptor, rle=rle)
    monkeypatch.setattr(evaluation, 'execute_capture', run)
    cache = tmp_path / 'cache'
    evaluation.warm_dataset(dataset, cache_dir=cache)
    warm = evaluation.warm_dataset(dataset, cache_dir=cache)
    assert warm['cases'][0]['source'] == 'cache' and calls == ['p0']
    first = evaluation.evaluate_dataset(dataset, 'rax > 1', cache_dir=cache)['cases'][0]
    assert first['source'] == 'executed' and len(calls) == 2
    for execute in (False, True):
        result = evaluation.evaluate_dataset(dataset, 'rax > 1', execute=execute, cache_dir=cache)
        row, = result['cases']
        assert row['report']['activation']['status'] == 'unknown'
        assert row['report']['neutral_baseline']['compatible_control'] is False
        for record in (row, row['neutral_baseline']):
            assert record['status'] == 'unavailable' and record['source'] == 'cache'
            assert record['reason'] == 'capture-truncated' and record.get('reuse') is None
            assert record['capture']['complete'] is False and record['offline_reference'] is None
            assert record['outcome']['outcome'] == 'normal'
            if rle:
                assert record['branches'] is None and record['capture']['total_hits'] == 56_417_565
        assert row['report']['candidate']['capture']['status'] == 'incomplete'
        assert not result['verified'] and len(calls) == 2
    other = evaluation.evaluate_dataset(dataset, 'rax > 2', cache_dir=cache)['cases'][0]
    assert other['source'] == 'executed' and len(set(calls)) == len(calls) == 3
    assert not list(cache.rglob('*.representatives.json'))


@pytest.mark.parametrize('damage', ['digest', 'identity', 'runtime', 'timeout', 'plan', 'artifact',
                                    'wrong-descriptor', 'missing-brch', 'stop', 'bad-run', 'fired', 'length'])
def test_truncated_diagnostic_rejects_stale_or_invalid_evidence(dataset, tmp_path, monkeypatch, damage):
    calls = []
    def run(ds, case, descriptor, directory):
        calls.append(descriptor)
        return _limited_capture(ds, descriptor, rle=True)
    monkeypatch.setattr(evaluation, 'execute_capture', run)
    cache = tmp_path / 'cache'
    evaluation.warm_dataset(dataset, cache_dir=cache)
    path, = cache.glob('evaluation-v3/*/*.json')
    record = json.loads(path.read_text())
    item = record['capture']
    if damage == 'identity':
        record['identity']['case'] = 'system:1'
    elif damage == 'runtime':
        monkeypatch.setattr(evaluation, 'execution_identity', lambda: {'qemu': 'replacement'})
    elif damage == 'timeout':
        item['outcome']['outcome'] = 'timeout'
    elif damage == 'plan':
        item['observation']['plan_sha256'] = '1' * 64
    elif damage == 'artifact':
        item['artifact_sha256'] = '1' * 64
    elif damage == 'wrong-descriptor':
        item['descriptor'] = 'p1'
    elif damage == 'missing-brch':
        item['reason'] = 'missing-brch'
    elif damage == 'stop':
        item['finding_stopped'] = True
    elif damage == 'bad-run':
        item['branches_rle'] = [[0, True], [0, item['total_hits'] - 1]]
    elif damage == 'fired':
        item['branches_rle'][0][0] = 1
    elif damage == 'length':
        item['total_hits'] += 1
    record['capture_digest'] = 'f' * 64 if damage == 'digest' else evaluation._digest(item)
    path.write_text(json.dumps(record))
    row, = evaluation.warm_dataset(dataset, cache_dir=cache)['cases']
    assert calls == ['p0', 'p0'] and row['source'] == 'executed'


def test_timeout_prefix_cannot_represent_a_different_candidate(dataset, tmp_path, monkeypatch):
    # A deadline can leave matching-looking prefix bytes. They are not a commit.
    partial = capture(dataset, values=(1,), branches=(0,))
    partial.update(complete=False, reason='capture-truncated')
    dataset.rows[0]['capture'] = partial
    calls = []
    def timeout(ds, case, descriptor, directory):
        calls.append(descriptor)
        raise ExecutionUnavailable('timeout')
    monkeypatch.setattr(evaluation, 'execute_capture', timeout)
    failures = evaluation._ExecutionFailures()
    cache = tmp_path / 'cache'
    first = evaluate_with_failures(dataset, cache, failures, 'rax != 0')
    second = evaluate_with_failures(dataset, cache, failures, 'rax > 0')
    assert len(calls) == 3  # Exact neutral timeout skips; distinct candidate executes.
    assert calls[-1] != calls[-2]
    for result in (first, second):
        row = result['cases'][0]
        assert row['status'] == 'unavailable'
        assert row['reason'] == 'timeout'
        assert row['branches'] is None
        assert row.get('capture') is None
        assert row['offline_reference'] is None
    root = cache / 'evaluation-v3' / evaluation._digest(dataset.dataset_id)
    assert not list(root.glob('*.representatives.json'))


def test_timeout_failure_memory_does_not_survive_a_new_host_operation(dataset, tmp_path, monkeypatch):
    calls = []
    def timeout(ds, case, descriptor, directory):
        calls.append(descriptor)
        raise ExecutionUnavailable('timeout')
    monkeypatch.setattr(evaluation, 'execute_capture', timeout)
    cache = tmp_path / 'cache'
    first = evaluation.evaluate_dataset(dataset, 'rax != 0', cache_dir=cache, include_poc=False)
    second = evaluation.evaluate_dataset(dataset, 'rax != 0', cache_dir=cache, include_poc=False)
    assert len(calls) == 4
    assert first['cases'][0]['status'] == second['cases'][0]['status'] == 'unavailable'
    assert not second['cases'][0].get('timeout_memoized')
    root = cache / 'evaluation-v3' / evaluation._digest(dataset.dataset_id)
    assert not list(root.glob('*.representatives.json'))


def test_timeout_memo_eviction_reexecutes_unavailable_case(dataset, tmp_path, monkeypatch):
    calls = []
    dataset.rows += [{**dataset.rows[0], 'id': f'system:{index}'} for index in (1, 2)]
    def timeout(ds, case, descriptor, directory):
        calls.append(case['id'])
        raise ExecutionUnavailable('timeout')
    monkeypatch.setattr(evaluation, 'execute_capture', timeout)
    failures = evaluation._ExecutionFailures(capacity=2)
    cache = tmp_path / 'cache'
    evaluate_with_failures(dataset, cache, failures, None)
    result = evaluate_with_failures(dataset, cache, failures, None, case_ids=['system:0'])
    assert calls == ['system:0', 'system:1', 'system:2', 'system:0']
    assert result['cases'][0]['reason'] == 'timeout'
    assert not result['cases'][0].get('timeout_memoized')


def test_unsupported_execution_is_not_a_timeout_memo(dataset, tmp_path, monkeypatch):
    calls = []
    def unsupported(ds, case, descriptor, directory):
        calls.append(descriptor)
        raise ExecutionUnavailable('unsupported-external-state')
    monkeypatch.setattr(evaluation, 'execute_capture', unsupported)
    failures = evaluation._ExecutionFailures()
    cache = tmp_path / 'cache'
    evaluate_with_failures(dataset, cache, failures)
    result = evaluate_with_failures(dataset, cache, failures)
    assert len(calls) == 4
    row = result['cases'][0]
    assert row['status'] == 'unavailable'
    assert row['reason'] == 'unsupported-external-state'
    assert row['ignored'] is True
    assert not row.get('timeout_memoized')


@pytest.mark.parametrize('bias', [None, 0x7300000000])
def test_pie_reuse_requires_normalized_branch_evidence(dataset, tmp_path, bias):
    from taosc_llm.family import parse_candidate
    binary = dataset.artifact('harmless.brcached')
    binary.write_bytes(b'\x7fELF\x02\x01' + bytes(10) + b'\x03\x00')
    dataset.manifest['artifacts'][binary.name]['sha256'] = sha256(binary)
    descriptor = parse_candidate(dataset.patch_format, '1').descriptor
    witness = capture(dataset, branches=(1,), descriptor=descriptor)
    if bias is not None:
        witness['load_bias'] = bias
    dataset.rows[0]['capture'] = witness
    row = evaluation.evaluate_dataset(dataset, '1', execute=False, cache_dir=tmp_path / 'cache')['cases'][0]
    if bias is None:
        assert row['status'] == 'unavailable'
        assert row['reason'] == 'pie-load-bias-unavailable'
    else:
        assert row['status'] == 'reject_same_crash'
        assert row['branches'] == [1]


@pytest.mark.parametrize('legacy', [True, False])
def test_prepared_reuse_ignores_python_edits_but_preserves_binary_hashes(tmp_path, monkeypatch, legacy):
    from taosc_llm import prepared_run
    from taosc_llm.dataset import canonical
    from test_preparation import preparation_inputs

    _, work, _ = preparation_inputs(tmp_path)
    cached = work / 'fixture.brcached'
    cached.chmod(0o755)
    location = (work / 'patch-location').read_text()
    selection = {'binary': 'fixture', 'patch_location': location, 'patch_format': 'ERM generic',
                 'artifacts': {'orig': {'path': 'fixture.orig', 'sha256': sha256(work / 'fixture.orig')}}}
    with (work / 'generate-binradar.env').open('a') as stream:
        stream.write(f'PATCH_LOC={location}\nBINRADAR_GENERATE_BINRADAR=1\n'
                     'TOTAL_PATCHES=0\nBINRADAR_PATCH_KIND=generic-erm\n')
    plan = tmp_path / 'plan.json'
    plan.write_bytes(canonical({'schema_version': 1, 'analysis_status': 'no_additional_separating_slot',
                                'artifact_orig_sha256': sha256(work / 'fixture.orig'),
                                'patch_location': location, 'slots': []}))
    (work / 'observation-plan.json').write_bytes(plan.read_bytes())
    binding = predicates.empty_runtime_observation()
    source = tmp_path / 'binradar_setup.py'
    source.write_text('# before')
    monkeypatch.setattr(prepared_run.binradar_setup, '__file__', str(source))
    build = prepared_run.build_identity()
    source.write_text('# during setup')
    root = tmp_path / 'run'
    root.mkdir()
    digest = prepared_run.publish(root, work, selection,
                                  {'binding': binding, 'file_sha256': sha256(plan)}, build)
    if legacy:
        manifest = root / 'prepared' / 'manifest.json'
        data = json.loads(manifest.read_text())
        del data['build']['prepared_version']
        data['build'].update({name + '.py': '1' * 64 for name in (
            'binradar_setup', 'binradar_config', 'binradar_utils', 'binradar_taosc_predicates',
            'observation_plan', 'paths')})
        manifest.write_bytes(canonical(data) + b'\n')
        digest = sha256(manifest)
    (root / 'run.json').write_text(json.dumps({'engine': 'taosc-llm-run', 'status': 'finished',
        'exit_code': 0, 'options': {'stop_after': 'preparation'}, 'patch_selection': selection,
        'prepared_manifest_sha256': digest}))
    source.write_text('# before resume')
    if legacy:
        # Historical evidence remains readable, but an old prepared producer
        # layout cannot silently authorize a new finding-stop live run.
        with pytest.raises(ValueError, match='build implementation changed'):
            prepared_run.load(root, selection, plan, binding)
        return
    files, actual = prepared_run.load(root, selection, plan, binding)
    assert actual == digest
    prepared_run.restore(root, tmp_path / 'restored', files, selection, binding)
    with monkeypatch.context() as changed:
        changed.setattr(prepared_run, 'PREPARED_VERSION', prepared_run.PREPARED_VERSION + 1)
        with pytest.raises(ValueError, match='build implementation changed'):
            prepared_run.load(root, selection, plan, binding)
    (root / 'prepared' / cached.name).write_bytes(b'different ELF')
    with pytest.raises(ValueError, match='checksum mismatch: fixture.brcached'):
        prepared_run.restore(root, tmp_path / 'changed', files, selection, binding)
