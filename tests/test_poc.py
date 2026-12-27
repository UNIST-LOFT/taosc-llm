"""Frozen POC identity, acquisition, reuse and provenance; no target execution."""
import copy
import json
from pathlib import Path

import pytest
from binradar import binradar_taosc_predicates as predicates

from taosc_llm import evaluation, poc
from taosc_llm.dataset import canonical, load_dataset
from binradar.native_exec import ExecutionUnavailable, sha256
from test_context_tools import make_dataset


ORIGINAL = {'outcome': 'crash', 'oracle': 'qasan-main-v2',
            'fault_valid': True, 'fault_addr': 4096}


def prepared(root, *, family='ERM generic', matches=(), recorded=True, captured=True):
    dataset = make_dataset(root, count=0, patch_format=family, concrete_run=None)
    manifest = copy.deepcopy(dataset.manifest)
    payload = b'actual frozen POC, never model text'
    dataset.workdir.joinpath('poc').write_bytes(payload)
    manifest['artifacts']['poc'] = {'path': 'workdir/poc', 'sha256': sha256(dataset.workdir / 'poc')}
    manifest['oracles'] = {'concrete_reference': 4096}
    rows = []
    for number in matches:
        row = {'id': f'system:{number}', 'domain': 'system',
               'input_path': 'workdir/poc', 'input_sha256': manifest['artifacts']['poc']['sha256'],
               'source': {'kind': 'original-result', 'case_id': number, 'filename': f'input-{number}'},
               'observation': ORIGINAL if recorded else None, 'capture': None}
        if captured is True or (isinstance(captured, tuple) and number in captured):
            raw = (predicates.CACHED_SNAPSHOT_HEADER.pack(
                predicates.CACHED_SNAPSHOT_MAGIC, 3, 0, 0, 0, 2 if family == 'ERM CWE-805' else 0, 0, 0)
                + (b'\0' * predicates.CACHED_SNAPSHOT_CLAMPS.size if family == 'ERM CWE-805' else b'')
                + predicates.CACHED_SNAPSHOT_REGS.pack(17, *([0] * 15)))
            state = root / 'poc.brch'
            state.write_bytes(raw)
            row['capture'] = {'path': 'poc.brch', 'sha256': sha256(state), 'complete': True,
                              'artifact_sha256': manifest['artifacts']['fixture.brcached']['sha256'],
                              'observation': dataset.observation_binding(),
                              'branches': [0], 'descriptor': 'p0', 'outcome': {
                                  'outcome': 'normal', 'oracle': 'qasan-main-v2', 'fault_valid': False}}
        rows.append(row)
    (root / 'cases.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    manifest['cases']['sha256'] = sha256(root / 'cases.jsonl')
    manifest.pop('dataset_id')
    import hashlib
    manifest['dataset_id'] = hashlib.sha256(canonical(manifest)).hexdigest()
    (root / 'manifest.json').write_text(json.dumps(manifest))
    return load_dataset(root)


def no_execution(*args, **kwargs):
    pytest.fail('offline/reusable POC must not execute a target or socket')


@pytest.mark.parametrize('family', ['ERM generic', 'ERM CWE-805'])
def test_exact_original_input_reuses_real_observation_and_neutral_states(tmp_path, monkeypatch, family):
    dataset = prepared(tmp_path / 'dataset', family=family, matches=(861, 900), captured=(900,))
    monkeypatch.setattr(poc, 'execute_original', no_execution)
    monkeypatch.setattr(evaluation, 'execute_capture', no_execution)
    result = poc.poc_observation(dataset, cache_dir=tmp_path / 'cache', execute=False)
    assert result['case']['id'] == 'system:861'
    assert result['matching_case_ids'] == ['system:861', 'system:900']
    assert result['original']['source'] == 'recorded'
    assert result['original']['outcome']['fault_addr'] == 4096
    assert result['neutral']['basis'] == 'neutral-cached-artifact'
    assert result['neutral']['first_hit_registers']['rax'] == '17'
    assert result['neutral']['outcome']['outcome'] == 'normal'
    assert result['subject']['input_bytes'] == dataset.artifact('poc').stat().st_size
    assert result['subject']['args'] == ['<input>']
    assert 'note' not in result
    assert 'actual frozen POC' not in json.dumps(result)


def test_offline_missing_neutral_capture_preserves_original_and_case_tools(tmp_path, monkeypatch):
    from taosc_llm.context import prepare_context
    from test_context_tools import query

    dataset = prepared(tmp_path / 'dataset', matches=(861,), captured=False)
    before = dataset.case('system:861')
    cache = tmp_path / 'cache'
    monkeypatch.setattr(poc, 'execute_original', no_execution)
    monkeypatch.setattr(evaluation, 'execute_capture', no_execution)
    result = poc.poc_observation(dataset, cache_dir=cache, execute=False)
    assert result['original'] == {'basis': 'original-artifact', 'source': 'recorded', 'outcome': ORIGINAL}
    assert result['case']['observation'] == ORIGINAL
    neutral = result['neutral']
    assert neutral['status'] == 'unavailable'
    assert neutral['reason'] == 'capture-unavailable'
    assert neutral.get('capture') is None and neutral['branches'] is None
    assert 'first_hit_registers' not in neutral and 'total_hits' not in neutral
    assert result['note'] == 'Original POC: complete neutral patch-site capture unavailable.'

    # Context preflight and read-only case retrieval remain useful without
    # substituting original outcomes for neutral states or zero-hit evidence.
    context = prepare_context(dataset, run_dir=tmp_path / 'run', cache_dir=cache)
    example = context.projection['original_poc']
    assert example['original_baseline'] == 'target_crash'
    assert example['warning'] == result['note']
    assert 'neutral_baseline' not in example
    assert 'registers' not in example and 'patch_hits' not in example
    detail = query(context, 'get_case', case_id='system:861')
    assert detail['ok'] and detail['case']['original_baseline'] == 'target_crash'
    assert 'neutral_baseline' not in detail['case']
    assert 'states' not in detail and 'zero_hits' not in detail
    assert 'No authenticated captured registers' in detail['note']
    assert dataset.case('system:861') == before


def test_timed_out_neutral_capture_preserves_original_and_unavailable_reason(tmp_path, monkeypatch):
    dataset = prepared(tmp_path / 'dataset', matches=(861,), captured=False)
    before = dataset.case('system:861')
    calls = []

    def timeout(ds, case, descriptor, directory):
        calls.append((case['id'], descriptor))
        raise ExecutionUnavailable('timeout')

    monkeypatch.setattr(poc, 'execute_original', no_execution)
    monkeypatch.setattr(evaluation, 'execute_capture', timeout)
    result = poc.poc_observation(dataset, cache_dir=tmp_path / 'cache', execute=True)
    assert calls == [('system:861', 'p0')]
    assert result['original'] == {'basis': 'original-artifact', 'source': 'recorded', 'outcome': ORIGINAL}
    assert result['case']['observation'] == ORIGINAL
    neutral = result['neutral']
    assert neutral['status'] == 'unavailable' and neutral['reason'] == 'timeout'
    assert neutral['ignored'] is True
    assert neutral['capture'] is None and neutral['branches'] is None and neutral['outcome'] is None
    assert 'first_hit_registers' not in neutral and 'total_hits' not in neutral
    assert result['note'] == 'Original POC: complete neutral patch-site capture unavailable.'
    assert dataset.case('system:861') == before


def test_timeout_is_bounded_per_exact_descriptor_in_one_tool_session(tmp_path, monkeypatch):
    dataset = prepared(tmp_path / 'dataset', matches=(4,), captured=False)
    calls = []
    def timeout(ds, case, descriptor, directory):
        calls.append(descriptor)
        raise ExecutionUnavailable('timeout')
    monkeypatch.setattr(evaluation, 'execute_capture', timeout)
    session = evaluation._EvaluationSession()
    try:
        for predicate in ('rax > 1', 'rax > 1', 'rax > 2'):
            with session.validation(dataset) as view:
                row, = evaluation.evaluate_dataset(view, predicate, cache_dir=tmp_path / 'cache')['cases']
                assert row['reason'] == 'timeout' and row['status'] == 'unavailable'
        assert len(calls) == len(set(calls)) == 3 and calls.count('p0') == 1
    finally:
        session.close()
    evaluation.warm_dataset(dataset, cache_dir=tmp_path / 'cache')
    assert calls.count('p0') == 2  # No durable timeout verdict.


def test_absent_prepared_case_is_frozen_poc_not_manifest_mutation(tmp_path, monkeypatch):
    dataset = prepared(tmp_path / 'dataset')
    before = (dataset.root / 'manifest.json').read_bytes(), (dataset.root / 'cases.jsonl').read_bytes()
    monkeypatch.setattr(poc, 'execute_original', no_execution)
    monkeypatch.setattr(evaluation, 'execute_capture', no_execution)
    result = poc.poc_observation(dataset, cache_dir=tmp_path / 'cache', execute=False)
    case = result['case']
    assert case['id'] == 'system:0'
    assert case['input_sha256'] == dataset.manifest['artifacts']['poc']['sha256']
    assert case['input_path'] == dataset.manifest['artifacts']['poc']['path']
    assert result['original']['outcome'] is None
    assert 'first_hit_registers' not in result['neutral']
    # Even an explicitly empty host selection includes the original POC by default.
    candidate = evaluation.evaluate_dataset(dataset, '0', case_ids=[], execute=False,
                                            cache_dir=tmp_path / 'cache')
    assert [row['case_id'] for row in candidate['cases']] == [case['id']]
    assert before == ((dataset.root / 'manifest.json').read_bytes(), (dataset.root / 'cases.jsonl').read_bytes())


def test_run_scope_keeps_synthetic_poc_and_mutations_without_rewriting_inputs(tmp_path, monkeypatch):
    import hashlib
    from taosc_llm import warm
    from taosc_llm.context import prepare_context
    from taosc_llm.publication import publish_candidate
    from test_context_tools import query

    root = tmp_path / 'dataset'
    original = make_dataset(root, count=1, concrete_run=None)
    manifest = copy.deepcopy(original.manifest)
    (root / 'workdir/poc').write_bytes(b'held poc')
    manifest['artifacts']['poc'] = {'path': 'workdir/poc', 'sha256': sha256(root / 'workdir/poc')}
    (root / 'other').write_bytes(b'other input')
    rows = original.cases() + [{'id': 'system:17', 'domain': 'system', 'capture': None,
            'source': {}, 'input_path': 'other', 'input_sha256': sha256(root / 'other'),
            'observation': {'exit': 'ok', 'concrete-oracle': 'qasan-main-v2'}}]
    (root / 'cases.jsonl').write_bytes(b''.join(canonical(row) + b'\n' for row in rows))
    manifest['cases']['sha256'] = sha256(root / 'cases.jsonl')
    manifest.pop('dataset_id')
    manifest['dataset_id'] = hashlib.sha256(canonical(manifest)).hexdigest()
    (root / 'manifest.json').write_bytes(canonical(manifest))
    original = load_dataset(root)
    monkeypatch.setattr(evaluation, 'execute_capture', no_execution)
    result = evaluation.warm_dataset(original, timeout=1e-30, cache_dir=tmp_path / 'cache')
    selected = warm.select_population(warm.warm_population(result))
    assert selected['system_ids'] == ['system:18'] and selected['excluded'] == {'system:17': 'normal'}
    scope = tmp_path / 'selection.json'
    scope.write_bytes(canonical({'dataset_id': original.dataset_id, 'selection': selected}))
    digest = sha256(scope)
    view = warm.scoped_dataset(root, str(scope), digest)
    assert poc.poc_case(view)['id'] == 'system:18'
    assert [row['id'] for row in view.cases()] == ['function:0']
    with pytest.raises(ValueError, match='unknown dataset case: system:17'):
        view.case('system:17')
    ctx = prepare_context(view, run_dir=tmp_path / 'context')
    assert query(ctx, 'get_case', case_id='system:17')['error']['code'] == 'out_of_scope'
    result = evaluation.evaluate_dataset(view, 'rax > 0', execute=False, cache_dir=tmp_path / 'cache')
    assert [row['case_id'] for row in result['cases']] == ['function:0', 'system:18']
    assert result['synthesis_scope']['system_total'] == 2
    with pytest.raises(ValueError, match='identity mismatch'):
        publish_candidate(original, 'rax > 0', evaluation=result)
    assert load_dataset(root).cases() == rows
    selected['excluded']['system:18'] = 'unknown'
    selected['system_ids'].clear()
    scope.write_bytes(canonical({'dataset_id': original.dataset_id, 'selection': selected}))
    with pytest.raises(ValueError, match='digest mismatch'):
        warm.scoped_dataset(root, str(scope), digest)
    with pytest.raises(ValueError, match='PoC'):
        warm.scoped_dataset(root, str(scope), sha256(scope))
    (root / 'other').write_bytes(b'changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        view.verify_artifacts(strict_verify=True)


def test_missing_original_is_collected_once_and_runtime_bound(tmp_path, monkeypatch):
    dataset = prepared(tmp_path / 'dataset', matches=(861,), recorded=False)
    runtime = {'qemu': 'first-tracer', 'oracle': 'qasan-main-v2'}
    monkeypatch.setattr(poc, 'execution_identity', lambda: dict(runtime))
    calls = []
    def original(ds, case, directory):
        calls.append(case['id'])
        return {'artifact_sha256': ds.manifest['artifacts']['fixture.orig']['sha256'],
                'outcome': dict(ORIGINAL)}
    monkeypatch.setattr(poc, 'execute_original', original)
    monkeypatch.setattr(evaluation, 'execute_capture', no_execution)
    cache = tmp_path / 'cache'
    source = tmp_path / 'poc.py'
    source.write_text('# before')
    monkeypatch.setattr(poc, '__file__', str(source))
    first = poc.poc_observation(dataset, cache_dir=cache, execute=True)
    source.write_text('# unrelated edit')
    second = poc.poc_observation(dataset, cache_dir=cache, execute=False)
    assert first['original']['source'] == 'executed'
    assert second['original']['source'] == 'cache'
    assert calls == ['system:861']
    runtime['qemu'] = 'changed-tracer'
    third = poc.poc_observation(dataset, cache_dir=cache, execute=False)
    assert third['original']['outcome'] is None
    assert calls == ['system:861']


@pytest.mark.parametrize('legacy', [False, True])
def test_pre_suffix_original_cache_requires_fresh_observation(tmp_path, monkeypatch, legacy):
    from taosc_llm import execution

    dataset = prepared(tmp_path / 'dataset', matches=(861,), recorded=False)
    cache = tmp_path / 'cache'
    runtime = execution.execution_identity()
    monkeypatch.setattr(poc, 'execution_identity', lambda: dict(runtime))
    monkeypatch.setattr(poc, 'execute_original', no_execution)
    monkeypatch.setattr(evaluation, 'execute_capture', no_execution)
    case = dataset.case('system:861')
    root = cache / 'poc-v1' / evaluation._digest(dataset.dataset_id)
    root.mkdir(parents=True)
    old = {**runtime, 'cache_version': 1}
    if legacy:
        del old['cache_version']
        old.update({key: '3' * 64 for key in ('execution', 'predicates', 'native', 'verifier')})
    identity = {'dataset': dataset.dataset_id, 'artifacts': dataset.manifest['artifacts'],
                'input': case['input_sha256'], 'family': dataset.patch_format,
                'environment': dataset.execution_environment(),
                'runtime': old, 'collector': '4' * 64 if legacy else poc.COLLECTOR_VERSION}
    record = {'artifact_sha256': dataset.manifest['artifacts']['fixture.orig']['sha256'],
              'outcome': {'outcome': 'normal', 'oracle': 'qasan-main-v2', 'fault_valid': False}}
    old_path = root / (evaluation._digest(identity) + '.json')
    old_path.write_text(json.dumps({
        'identity': identity, 'record': record, 'record_digest': evaluation._digest(record)}))
    old_bytes = old_path.read_bytes()
    assert poc.poc_observation(dataset, cache_dir=cache, execute=False)['original']['outcome'] is None

    calls = []
    def original(ds, case, directory):
        calls.append(case['id'])
        return {**record, 'outcome': dict(ORIGINAL)}

    monkeypatch.setattr(poc, 'execute_original', original)
    fresh = poc.poc_observation(dataset, cache_dir=cache, execute=True)['original']
    assert fresh['source'] == 'executed' and fresh['outcome'] == ORIGINAL
    reused = poc.poc_observation(dataset, cache_dir=cache, execute=False)['original']
    assert reused['source'] == 'cache' and reused['outcome'] == ORIGINAL
    assert calls == ['system:861']
    assert old_path.read_bytes() == old_bytes


def test_owned_original_record_tamper_cannot_forge_observation(tmp_path, monkeypatch):
    dataset = prepared(tmp_path / 'dataset', matches=(861,), recorded=False)
    monkeypatch.setattr(poc, 'execute_original', lambda ds, case, directory: {
        'artifact_sha256': ds.manifest['artifacts']['fixture.orig']['sha256'], 'outcome': dict(ORIGINAL)})
    cache = tmp_path / 'cache'
    poc.poc_observation(dataset, cache_dir=cache, execute=True)
    path = next((cache / 'poc-v1').rglob('*.json'))
    record = json.loads(path.read_text())
    record['record']['outcome']['fault_addr'] = 12345
    path.write_text(json.dumps(record))
    monkeypatch.setattr(poc, 'execute_original', no_execution)
    result = poc.poc_observation(dataset, cache_dir=cache, execute=False)
    assert result['original']['outcome'] is None
    assert result['neutral']['first_hit_registers']['rax'] == '17'


def test_capture_tamper_fails_closed_and_does_not_become_original_registers(tmp_path, monkeypatch):
    dataset = prepared(tmp_path / 'dataset', matches=(861,))
    (dataset.root / 'poc.brch').write_bytes(b'changed')
    monkeypatch.setattr(poc, 'execute_original', no_execution)
    monkeypatch.setattr(evaluation, 'execute_capture', no_execution)
    result = poc.poc_observation(dataset, cache_dir=tmp_path / 'cache', execute=False)
    assert result['original']['outcome'] == ORIGINAL
    assert result['neutral']['status'] == 'unavailable'
    assert 'first_hit_registers' not in result['neutral']
    with pytest.raises(ValueError, match='hash mismatch'):
        load_dataset(dataset.root, strict_verify=True)


def test_real_failure_remains_one_concise_limitation_without_fake_example(tmp_path, monkeypatch):
    dataset = prepared(tmp_path / 'dataset')
    def unavailable(*args, **kwargs):
        raise ExecutionUnavailable('/private/secret/runtime failed')
    monkeypatch.setattr(poc, 'execute_original', unavailable)
    monkeypatch.setattr(evaluation, 'execute_capture', unavailable)
    result = poc.poc_observation(dataset, cache_dir=tmp_path / 'cache', execute=True)
    assert result['original']['outcome'] is None
    assert 'first_hit_registers' not in result['neutral']
    assert '/private/' not in result['note']


@pytest.mark.parametrize('family', ['ERM generic', 'ERM CWE-805'])
def test_absent_poc_fresh_capture_is_reused_and_candidate_evaluated(tmp_path, monkeypatch, family):
    dataset = prepared(tmp_path / 'dataset', family=family)
    calls = []
    monkeypatch.setattr(poc, 'execute_original', lambda ds, case, directory: {
        'artifact_sha256': ds.manifest['artifacts']['fixture.orig']['sha256'], 'outcome': dict(ORIGINAL)})
    def collect(ds, case, descriptor, directory):
        calls.append((case['id'], descriptor))
        assert (ds.root / case['input_path']).read_bytes() == ds.artifact('poc').read_bytes()
        branch = 0 if descriptor == 'p0' else 1
        raw = (predicates.CACHED_SNAPSHOT_HEADER.pack(
            predicates.CACHED_SNAPSHOT_MAGIC, 3, 0, branch, 0, 2 if family == 'ERM CWE-805' else 0, 0, 0)
            + (b'\0' * predicates.CACHED_SNAPSHOT_CLAMPS.size if family == 'ERM CWE-805' else b'')
            + predicates.CACHED_SNAPSHOT_REGS.pack(17, *([0] * 15)))
        directory.mkdir(parents=True, exist_ok=True)
        path = (directory / f'{branch}.brch').resolve()
        path.write_bytes(raw)
        return {'path': str(path), 'sha256': sha256(path), 'complete': True,
                'artifact_sha256': ds.manifest['artifacts']['fixture.brcached']['sha256'],
                'branches': [branch], 'descriptor': descriptor,
                'observation': ds.observation_binding(),
                'outcome': dict(ORIGINAL) if branch == 0 else {
                    'outcome': 'normal', 'oracle': 'qasan-main-v2', 'fault_valid': False}}
    monkeypatch.setattr(evaluation, 'execute_capture', collect)
    cache = tmp_path / 'cache'
    observation = poc.poc_observation(dataset, cache_dir=cache, execute=True)
    assert observation['neutral']['first_hit_registers']['rax'] == '17'
    assert observation['original']['source'] == 'executed'
    assert 'note' not in observation
    reused = poc.poc_observation(dataset, cache_dir=cache, execute=False)
    assert reused['neutral']['source'] == 'cache'
    expression = '1' if family == 'ERM generic' else 's->rax >= i->begin && s->rax < i->end'
    candidate = evaluation.evaluate_dataset(dataset, expression, cache_dir=cache)
    assert candidate['cases'][0]['case_id'] == observation['case']['id']
    assert candidate['cases'][0]['source'] == 'executed'
    assert candidate['cases'][0]['branches'] == [1]
    assert calls == [('system:0', 'p0'), ('system:0', candidate['descriptor'])]


def test_synthetic_poc_detail_uses_current_original_and_neutral_records_not_old_context(tmp_path, monkeypatch):
    from taosc_llm.context import prepare_context
    from test_context_tools import query
    dataset = prepared(tmp_path / 'dataset')
    runtime = {'qemu': 'fixture', 'oracle': 'qasan-main-v2'}
    monkeypatch.setattr(evaluation, 'execution_identity', lambda: dict(runtime))
    monkeypatch.setattr(poc, 'execution_identity', lambda: dict(runtime))
    monkeypatch.setattr(poc, 'execute_original', lambda ds, case, directory: {
        'artifact_sha256': ds.manifest['artifacts']['fixture.orig']['sha256'], 'outcome': dict(ORIGINAL)})
    value = 17
    normal = True
    def collect(ds, case, descriptor, directory):
        raw = (predicates.CACHED_SNAPSHOT_HEADER.pack(predicates.CACHED_SNAPSHOT_MAGIC, 3, 0, 0, 0, 0, 0, 0)
               + predicates.CACHED_SNAPSHOT_REGS.pack(value, *([0] * 15)))
        directory.mkdir(parents=True, exist_ok=True)
        path = (directory / f'{value}.brch').resolve()
        path.write_bytes(raw)
        return {'path': str(path), 'sha256': sha256(path), 'complete': True,
                'artifact_sha256': ds.manifest['artifacts']['fixture.brcached']['sha256'],
                'branches': [0], 'descriptor': descriptor, 'observation': ds.observation_binding(),
                'outcome': {'outcome': 'normal', 'oracle': 'qasan-main-v2'} if normal else dict(ORIGINAL)}
    monkeypatch.setattr(evaluation, 'execute_capture', collect)
    cache = tmp_path / 'cache'
    observation = poc.poc_observation(dataset, cache_dir=cache, execute=True)
    context = prepare_context(dataset, run_dir=tmp_path / 'run', cache_dir=cache, poc=observation)
    first = query(context, 'get_case', case_id='system:0')
    assert first['case']['original_baseline'] == 'target_crash'
    assert first['case']['neutral_baseline'] == 'normal'
    assert first['states']['items'][0]['registers']['rax'] == '17'
    # Publish a new authentic neutral observation while the old context remains.
    for path in cache.glob('evaluation-v3/*/*.json'):
        if 'capture_digest' in json.loads(path.read_text()):
            path.unlink()
    value, normal = 29, False
    evaluation.warm_dataset(dataset, cache_dir=cache)
    monkeypatch.setattr(evaluation, 'execute_capture', no_execution)
    monkeypatch.setattr(poc, 'execute_original', no_execution)
    fresh = query(context, 'get_case', case_id='system:0')
    assert fresh['case']['original_baseline'] == fresh['case']['neutral_baseline'] == 'target_crash'
    assert fresh['states']['items'][0]['registers']['rax'] == '29'
    result = query(context, 'evaluate_predicate', predicate='0')
    assert result['ok']
    scoped = query(context, 'get_case', case_id='system:0', result_id=result['result_id'])
    assert scoped['case']['original_baseline'] == 'target_crash'
    assert scoped['case']['candidate'] == 'target_crash'
    # An old context/result is not authority for a now-missing original record.
    for path in cache.glob('poc-v1/*/*.json'):
        path.unlink()
    for scope in ({}, {'result_id': result['result_id']}):
        missing = query(context, 'get_case', case_id='system:0', **scope)
        assert missing['ok'] and 'original_baseline' not in missing['case']
        assert missing['case']['neutral_baseline'] == 'target_crash'
        assert missing['states']['items'][0]['registers']['rax'] == '29'
    assert dataset.cases() == []


def test_exact_poc_neutral_lookup_stops_after_first_authenticated_match(tmp_path, monkeypatch):
    dataset = prepared(tmp_path / 'dataset', matches=range(70))
    original = evaluation._case_result
    inspected = []
    def observed(dataset, case, *args, **kwargs):
        inspected.append(case['id'])
        return original(dataset, case, *args, **kwargs)
    monkeypatch.setattr(evaluation, '_case_result', observed)
    monkeypatch.setattr(poc, 'execute_original', no_execution)
    monkeypatch.setattr(evaluation, 'execute_capture', no_execution)
    result = poc.poc_observation(dataset, cache_dir=tmp_path / 'absent-cache', execute=False)
    assert inspected == ['system:0']
    assert result['neutral']['first_hit_registers']['rax'] == '17'
    assert not (tmp_path / 'absent-cache').exists()


def test_offline_poc_collection_never_creates_cache_or_lock(tmp_path, monkeypatch):
    dataset = prepared(tmp_path / 'dataset')
    cache = tmp_path / 'read-only-parent'
    cache.mkdir(mode=0o555)
    cache = cache / 'absent-cache'
    original_open, original_mkdir = Path.open, Path.mkdir
    def checked_open(path, mode='r', *args, **kwargs):
        if path.is_relative_to(cache.parent):
            assert not set(mode) & set('awx+')
        return original_open(path, mode, *args, **kwargs)
    def checked_mkdir(path, *args, **kwargs):
        assert not path.is_relative_to(cache.parent)
        return original_mkdir(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', checked_open)
    monkeypatch.setattr(Path, 'mkdir', checked_mkdir)
    monkeypatch.setattr(poc, 'execute_original', no_execution)
    monkeypatch.setattr(evaluation, 'execute_capture', no_execution)
    result = poc.poc_observation(dataset, cache_dir=cache, execute=False)
    assert result['original']['outcome'] is None and result['neutral']['status'] == 'unavailable'
    assert 'unavailable' in result['note'] and not cache.exists()
    assert not list(cache.parent.rglob('*.lock'))


def test_fixture_without_frozen_poc_has_no_synthetic_case(tmp_path):
    dataset = make_dataset(tmp_path / 'dataset', count=0)
    assert poc.poc_case(dataset) is None
