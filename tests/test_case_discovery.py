"""Few examples preserve semantic filters without enumerating private reports."""
import json

import pytest

from taosc_llm.context import digest, prepare_context
from taosc_llm.dataset import canonical, load_dataset
from test_context_tools import make_dataset, proposal, query, record_result


def context_for(tmp_path, count=70):
    dataset = make_dataset(tmp_path / "dataset", count=count, concrete_run=None)
    cases = dataset.cases()
    for case in cases:
        case["capture"]["outcome"] = {"outcome": "normal"}
    raw = b"".join(canonical(case) + b"\n" for case in cases)
    (dataset.root / "cases.jsonl").write_bytes(raw)
    manifest = dataset.manifest
    manifest["cases"]["sha256"] = digest(raw)
    manifest.pop("dataset_id")
    manifest["dataset_id"] = digest(canonical(manifest))
    (dataset.root / "manifest.json").write_text(json.dumps(manifest))
    return prepare_context(load_dataset(dataset.root), run_dir=tmp_path / "run")


def test_search_returns_bounded_matching_examples_not_population(tmp_path):
    context = context_for(tmp_path)
    args = {"domain": "function", "filters": {"register": {
        "register": "rax", "op": "eq", "value": "-3", "hit": "any"}}}
    response = query(context, "list_cases", **args)
    assert response["ok"] and len(response["non_crash"]) == 3 and not response["crash"]
    search = response['search']
    assert (search['offset'], search['examined'], search['matched'], search['total']) == (0, 64, 64, 70)
    assert not search['complete'] and search['remaining'] == 6 and 'next_cursor' in search['next_action']
    assert response['next_cursor'] and 'items' not in response
    assert len(json.dumps(response).encode()) < 8192
    for example in response["non_crash"]:
        assert example["registers"]["hits"][0]["registers"]["rax"] == "-3"
    missing = query(context, "list_cases", domain="all", filters={"register": {
        "register": "rax", "op": "eq", "value": "99", "hit": "any"}})
    assert missing["crash"] == missing["non_crash"] == []


@pytest.mark.parametrize("args", [
    {"filters": {"candidate_outcome": "normal"}},
    {"filters": {"candidate_outcome": "target_crash"}},
    {"filters": {"candidate_outcome": "other_crash"}},
    {"filters": {"activation": "fired"}},
    {"filters": {"activation": "not_fired"}},
    {"filters": {"register": {"register": "rax", "op": "eq", "value": "0", "hit": "first_divergence"}}},
    {"same_as": {"case_id": "function:0", "features": ["candidate_outcome"]}},
])
@pytest.mark.parametrize("count", [0, 2])
def test_candidate_search_requires_returned_result_even_for_empty_population(tmp_path, args, count):
    context = context_for(tmp_path, count)
    response = query(context, "list_cases", **args)
    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_arguments"
    assert "result_id" in response["error"]["message"]
    assert "evaluate_predicate" in response["error"]["message"]
    assert "test_candidate" in response["error"]["message"]
    assert "crash" not in response and "non_crash" not in response


def test_candidate_search_uses_returned_result_and_neutral_search_uses_prepared_p0(tmp_path):
    context = context_for(tmp_path, 2)
    baseline = query(context, "list_cases", filters={"baseline_outcome": "normal"})
    assert baseline["ok"] and {row["case_id"] for row in baseline["non_crash"]} == {"function:0", "function:1"}
    evaluation = query(context, "evaluate_predicate", predicate="0")
    assert evaluation["ok"]
    result = query(context, "list_cases", result_id=evaluation["result_id"],
                   filters={"candidate_outcome": "normal", "activation": "not_fired"})
    assert result["ok"] and {row["case_id"] for row in result["non_crash"]} == {"function:0", "function:1"}
    similar = query(context, "list_cases", result_id=evaluation["result_id"],
                    same_as={"case_id": "function:0", "features": ["candidate_outcome"]})
    assert similar["ok"] and [row["case_id"] for row in similar["non_crash"]] == ["function:1"]


def test_search_similar_known_branch_pattern_excludes_reference(tmp_path):
    context = context_for(tmp_path, 4)
    response = query(context, "list_cases", domain="function",
                     same_as={"case_id": "function:2", "features": ["branch_pattern"]})
    assert {item["case_id"] for item in response["non_crash"]} == {"function:0", "function:1", "function:3"}
    missing = query(context, "list_cases", domain="all",
                    same_as={"case_id": "function:2", "features": ["mutation_shape"]})
    assert missing["error"]["code"] == "invalid_arguments"
    outside = query(context, "list_cases", domain="all",
                    same_as={"case_id": "function:99", "features": ["branch_pattern"]})
    assert outside["error"]["code"] == "out_of_scope"


@pytest.mark.parametrize("value", ["9223372036854775808", "-9223372036854775809", "0xff", "1.0"])
def test_register_filter_rejects_non_i64_values_even_without_matches(tmp_path, value):
    context = context_for(tmp_path, 0)
    result = query(context, "list_cases", domain="all", filters={"register": {
        "register": "rax", "op": "eq", "value": value, "hit": "any"}})
    assert result["error"]["code"] == "invalid_arguments"


def test_missing_candidate_state_cannot_match_baseline_register(tmp_path):
    context = context_for(tmp_path, 1)
    result_id = record_result(context, {"cases": [{"case_id": "function:0", "domain": "function",
        "status": "not_rejected", "reason": "observed-not-same-crash", "source": "executed",
        "outcome": {"outcome": "normal"}, "branches": None}]})
    result = query(context, "list_cases", domain="all", result_id=result_id, filters={"register": {
        "register": "rax", "op": "eq", "value": "-3", "hit": "any"}})
    assert result["ok"] and result["crash"] == result["non_crash"] == []
    detail = query(context, "get_case", case_id="function:0", result_id=result_id)
    assert detail["case"]["candidate"] == "normal"
    assert "activation" not in detail["case"] and "states" not in detail


def test_non_equivalent_capture_is_not_candidate_search_evidence(tmp_path):
    context = context_for(tmp_path, 1)
    result_id = record_result(context, {"predicate": "rax < 0", "cases": [{
        "case_id": "function:0", "domain": "function", "status": "not_rejected",
        "outcome": {"outcome": "normal"}, "capture": context.dataset.case("function:0")["capture"]}]})
    result = query(context, "list_cases", domain="all", result_id=result_id, filters={"register": {
        "register": "rax", "op": "eq", "value": "-3", "hit": "any"}})
    assert result["ok"] and result["crash"] == result["non_crash"] == []
    detail = query(context, "get_case", case_id="function:0", result_id=result_id)
    assert "activation" not in detail["case"] and "states" not in detail


def test_feedback_finds_late_target_failure_and_unavailable_evidence(tmp_path):
    dataset = make_dataset(tmp_path / "dataset", count=70, concrete_run=None)
    manifest = dict(dataset.manifest)
    manifest["oracles"] = {"mutation_reference": {"address": 4096, "source": "guest-signal", "image": None, "offset": None}}
    manifest.pop("dataset_id")
    manifest["dataset_id"] = digest(canonical(manifest))
    (dataset.root / "manifest.json").write_text(json.dumps(manifest))
    context = prepare_context(load_dataset(dataset.root), run_dir=tmp_path / "run")
    cases = []
    for index, prepared in enumerate(context.dataset.cases()):
        capture = dict(prepared["capture"])
        capture.update(outcome={"outcome": "normal"}, same_crash=False)
        case = {"case_id": prepared["id"], "domain": "function", "source": "offline",
                "status": "not_rejected", "reason": "observed-not-same-crash",
                "capture": capture, "branches": [0], "outcome": {"outcome": "normal"}}
        if index in (3, 4):
            capture.update(outcome={'outcome': 'crash'}, same_crash=False)
            case.update(outcome={'outcome': 'other-crash'})
        elif index == 68:
            capture.update(outcome={"outcome": "crash"}, same_crash=True)
            case.update(status="reject_same_crash", reason="same-crash", outcome={"outcome": "target-crash"})
        elif index == 69:
            case.update(status="unavailable", reason="unsupported-external-state", capture=None,
                        branches=None, outcome={"outcome": "unavailable"})
        from taosc_llm.evidence import project_case
        case['report'] = project_case(context.dataset, prepared, case, predicate='0')
        cases.append(case)
    result_id = record_result(context, {"predicate": "0", "status": "reject_same_crash", "cases": cases})
    result = query(context, "get_candidate_result", result_id=result_id)
    assert result["ok"] and result["missed_target_crashes"]["count"] == 1
    assert [case["case_id"] for case in result["missed_target_crashes"]["examples"]] == ["function:68"]
    assert result['diagnostics']['quality']['counts']['unavailable'] == 1
    assert [case['case_id'] for case in result['diagnostics']['examples']['unavailable']] == ['function:69']
    assert "cases" not in result and "summary" not in result
    other = query(context, 'list_cases', result_id=result_id, filters={'candidate_outcome': 'other_crash'})
    assert other['ok'] and other['crash'] == other['non_crash'] == []
    assert other['search']['matched'] == 2
    assert [(row['case_id'], row['basis'], row['outcome']) for row in other['other_crashes']] == [
        ('function:3', 'candidate', 'other_crash'), ('function:4', 'candidate', 'other_crash')]
    similar = query(context, 'list_cases', result_id=result_id,
                    same_as={'case_id': 'function:3', 'features': ['candidate_outcome']})
    assert [row['case_id'] for row in similar['other_crashes']] == ['function:4']
    last = query(context, 'list_cases', result_id=result_id, filters={'candidate_outcome': 'other_crash'},
                 cursor=other['next_cursor'])
    assert last['search']['complete'] and last['other_crashes'] == []


def warm_system_context(tmp_path, monkeypatch):
    from taosc_llm import evaluation

    monkeypatch.setattr(evaluation, 'execution_identity', lambda: {'qemu': 'fixture', 'oracle': 'qasan-main-v2'})
    dataset = make_dataset(tmp_path / 'dataset', concrete_run=None)
    template = dataset.case('function:0')['capture']
    rows = []
    for index in range(2):
        path = dataset.root / f'input-{index}'
        path.write_bytes(bytes([index]))
        # Original and neutral observations intentionally disagree: never relabel
        # neutral registers as original evidence or filter by the original result.
        rows.append({'id': f'system:{index}', 'domain': 'system', 'input_path': path.name,
                     'input_sha256': digest(path.read_bytes()), 'source': {}, 'capture': None,
                     'observation': {'outcome': 'normal'}})
    raw = b''.join(canonical(row) + b'\n' for row in rows)
    (dataset.root / 'cases.jsonl').write_bytes(raw)
    manifest = dataset.manifest
    manifest['cases']['sha256'] = digest(raw)
    manifest['oracles'] = {'concrete_reference': 4096}
    manifest.pop('dataset_id')
    manifest['dataset_id'] = digest(canonical(manifest))
    (dataset.root / 'manifest.json').write_bytes(canonical(manifest))
    dataset = load_dataset(dataset.root)
    cache = tmp_path / 'shared-cache'
    calls = []

    def execute(dataset, case, descriptor, states):
        calls.append(case['id'])
        outcome = {'outcome': 'normal', 'oracle': 'qasan-main-v2'} if case['id'] == 'system:1' else {
            'outcome': 'crash', 'oracle': 'qasan-main-v2', 'fault_valid': True, 'fault_addr': 4096}
        return {**template, 'path': str(dataset.root / template['path']), 'outcome': outcome}

    monkeypatch.setattr(evaluation, 'execute_capture', execute)
    evaluation.warm_dataset(dataset, cache_dir=cache)
    assert calls == ['system:0', 'system:1']

    def forbidden(*args, **kwargs):
        pytest.fail('read-only discovery must never execute')

    monkeypatch.setattr(evaluation, 'execute_capture', forbidden)
    context = prepare_context(dataset, run_dir=tmp_path / 'run', cache_dir=cache)
    return context, cache


def test_warm_system_baseline_registers_and_detail_without_result_id(tmp_path, monkeypatch):
    from taosc_llm import evaluation
    context, cache = warm_system_context(tmp_path, monkeypatch)
    for path in cache.rglob('*.lock'):
        path.unlink()
    monkeypatch.setattr(evaluation, '_lock', lambda *args, **kwargs: pytest.fail('read attempted cache lock'))
    monkeypatch.setattr(evaluation, '_atomic', lambda *args, **kwargs: pytest.fail('read attempted publication'))
    for outcome, group, case_id in [('normal', 'non_crash', 'system:1'),
                                    ('target_crash', 'crash', 'system:0')]:
        result = query(context, 'list_cases', domain='system', filters={
            'baseline_outcome': outcome, 'register': {'register': 'rax', 'op': 'eq', 'value': '-3', 'hit': 'all'}})
        assert result['ok'] and [item['case_id'] for item in result[group]] == [case_id]
        assert result[group][0]['basis'] == 'neutral_baseline'
        assert result[group][0]['registers']['basis'] == 'neutral_capture'
        detail = query(context, 'get_case', case_id=case_id)
        assert detail['ok'] and detail['basis'] == 'neutral_capture'
        assert detail['states']['items'][0]['registers']['rax'] == '-3'
        assert detail['case']['original_baseline'] == 'normal'
        assert detail['case']['neutral_baseline'] == outcome
        assert 'candidate' not in detail['case'] and 'activation' not in detail['case']
        assert 'note' not in result
    assert context.projection['examples']['crash'][0]['case_id'] == 'system:0'
    assert context.projection['examples']['crash'][0]['registers']['basis'] == 'neutral_capture'
    assert context.dataset.case('system:0')['capture'] is None


@pytest.mark.parametrize('damage', ['missing', 'identity', 'digest', 'bytes', 'vector', 'incomplete'])
def test_unavailable_or_corrupt_warm_cache_never_supplies_neutral_filters_or_states(tmp_path, monkeypatch, damage):
    from taosc_llm import evaluation
    context, cache = warm_system_context(tmp_path, monkeypatch)
    for path in cache.glob('evaluation-v3/*/*.json'):
        value = json.loads(path.read_text())
        if 'capture_digest' not in value:
            continue
        if damage == 'missing':
            path.unlink()
            continue
        if damage == 'identity':
            value['identity']['runtime'] = {'qemu': 'stale'}
        elif damage == 'digest':
            value['capture_digest'] = '0' * 64
        elif damage == 'bytes':
            capture_path = context.dataset.root / 'state.brch'
            raw = capture_path.read_bytes()
            capture_path.write_bytes(raw[:-1] + b'\xff')
        elif damage == 'vector':
            value['capture']['branches'] = [1]
            value['capture_digest'] = evaluation._digest(value['capture'])
        elif damage == 'incomplete':
            value['capture']['complete'] = False
            value['capture_digest'] = evaluation._digest(value['capture'])
        path.write_bytes(canonical(value))
    for filters in ({'baseline_outcome': 'normal'}, {'baseline_outcome': 'target_crash'},
                    {'register': {'register': 'rax', 'op': 'eq', 'value': '-3', 'hit': 'any'}}):
        result = query(context, 'list_cases', domain='system', filters=filters)
        assert result['ok'] and result['crash'] == result['non_crash'] == []
        assert 'authenticated neutral p0' in result['note']
    detail = query(context, 'get_case', case_id='system:0')
    assert detail['ok'] and 'states' not in detail and 'neutral_baseline' not in detail['case']
    assert 'does not execute' in detail['note']
    # Rebuilding a context cannot revive the previously displayed warm state.
    refreshed = prepare_context(context.dataset, run_dir=tmp_path / 'refreshed', cache_dir=cache)
    assert not refreshed.projection['examples']['crash']
    assert all('registers' not in item for item in refreshed.projection['examples']['non_crash'])


def test_readonly_cache_snapshot_survives_atomic_record_replacement_and_then_fails_closed(tmp_path, monkeypatch):
    from pathlib import Path
    from taosc_llm import evaluation
    context, cache = warm_system_context(tmp_path, monkeypatch)
    record_path = next(path for path in cache.glob('evaluation-v3/*/*.json')
                       if (value := json.loads(path.read_text())).get('identity', {}).get('case') == 'system:1'
                       and 'capture_digest' in value)
    original_read = Path.read_text
    replacement = json.loads(record_path.read_text())
    replacement['capture_digest'] = '0' * 64
    changed = False
    def replaced(path, *args, **kwargs):
        nonlocal changed
        text = original_read(path, *args, **kwargs)
        if path == record_path and not changed:
            changed = True
            evaluation._atomic(path, replacement)
        return text
    monkeypatch.setattr(Path, 'read_text', replaced)
    old = query(context, 'get_case', case_id='system:1')
    assert old['ok'] and old['case']['neutral_baseline'] == 'normal'
    assert old['states']['items'][0]['registers']['rax'] == '-3'
    current = query(context, 'get_case', case_id='system:1')
    assert current['ok'] and 'neutral_baseline' not in current['case'] and 'states' not in current
    assert 'authenticated' in current['note']


def test_returned_result_tools_reauthenticate_used_capture_bytes(tmp_path, monkeypatch):
    context, _ = warm_system_context(tmp_path, monkeypatch)
    evaluated = query(context, 'evaluate_predicate', predicate='0')
    assert evaluated['ok']
    result_id = evaluated['result_id']
    initial = query(context, 'get_case', case_id='system:1', result_id=result_id)
    assert initial['case']['candidate'] == 'normal' and initial['states']['items']
    capture = context.dataset.root / 'state.brch'
    raw = capture.read_bytes()
    capture.write_bytes(raw[:-1] + b'\xff')
    # The known target witness cannot be returned with its old activity after
    # the external (not prepared) capture changed.
    assert evaluated['missed_target_crashes']['count'] == 1
    assert query(context, 'get_candidate_result', result_id=result_id)['error']['code'] == 'backend_error'
    detail = query(context, 'get_case', case_id='system:1', result_id=result_id)
    assert detail['ok'] and detail['case']['candidate'] == 'normal' and 'states' not in detail
    assert 'authenticated' in detail['note']
    # The retained actual outcome is separate evidence, but cannot authenticate
    # registers or activity after the supporting capture bytes are changed.
    listed = query(context, 'list_cases', result_id=result_id, filters={'candidate_outcome': 'normal',
                   'register': {'register': 'rax', 'op': 'eq', 'value': '-3', 'hit': 'any'}})
    assert listed['ok'] and listed['crash'] == listed['non_crash'] == []


def test_case_search_continuation_reaches_late_register_match_without_repeating_cases(tmp_path, monkeypatch):
    from taosc_llm import cases as discovery
    from binradar import binradar_taosc_predicates as predicates
    context = context_for(tmp_path, 130)
    dataset = context.dataset
    rows = dataset.cases()
    header = predicates.CACHED_SNAPSHOT_HEADER.pack(predicates.CACHED_SNAPSHOT_MAGIC, 3, 0, 0, 0, 0, 0, 0)
    raw = b''.join(header + predicates.CACHED_SNAPSHOT_REGS.pack(*([0] * 15), value)
                   for value in [0] * 8 + [4294967295])
    (dataset.root / 'late.brch').write_bytes(raw)
    rows[-1]['capture'].update(path='late.brch', sha256=digest(raw), branches=[0] * 9)
    encoded = b''.join(canonical(row) + b'\n' for row in rows)
    (dataset.root / 'cases.jsonl').write_bytes(encoded)
    manifest = dataset.manifest
    manifest['cases']['sha256'] = digest(encoded)
    manifest.pop('dataset_id')
    manifest['dataset_id'] = digest(canonical(manifest))
    (dataset.root / 'manifest.json').write_bytes(canonical(manifest))
    context = prepare_context(load_dataset(dataset.root), run_dir=tmp_path / 'paged')
    seen = []
    original = discovery._neutral_record
    def observed(dataset, case, *args, **kwargs):
        seen.append(case['id'])
        return original(dataset, case, *args, **kwargs)
    monkeypatch.setattr(discovery, '_neutral_record', observed)
    args = {'domain': 'function', 'filters': {'baseline_outcome': 'normal',
            'register': {'register': 'r15', 'op': 'eq', 'value': '4294967295', 'hit': 'any'}}}
    result = query(context, 'list_cases', **args)
    assert result['ok'] and result['non_crash'] == [] and not result['search']['complete']
    cursor = result['next_cursor']
    for changes in ({'domain': 'all'}, {'filters': {}}, {'same_as': {'case_id': 'function:0', 'features': ['domain']}}):
        wrong = query(context, 'list_cases', **{**args, **changes}, cursor=cursor)
        assert wrong['ok'] and wrong['search']['offset'] == 0
    stale = prepare_context(context.dataset, run_dir=tmp_path / 'new-context')
    assert query(stale, 'list_cases', **args, cursor=cursor)['error']['code'] == 'invalid_cursor'
    seen.clear()
    # The first window is consumed once; later empty windows must still continue.
    result = query(context, 'list_cases', **args)
    examples, offsets = [], []
    while True:
        assert result['ok'] and result['search']['examined'] <= 64
        offsets.append(result['search']['offset'])
        examples.extend(item['case_id'] for item in result['non_crash'])
        if 'next_cursor' not in result:
            break
        result = query(context, 'list_cases', **args, cursor=result['next_cursor'])
    assert offsets == [0, 64, 128] and examples == ['function:129']
    witness = result['non_crash'][0]['registers']
    assert witness['basis'] == 'neutral_capture' and witness['total_hits'] == 9
    assert witness['match'] == {'hit_index': 8, 'register': 'r15'}
    assert witness['hits'][0]['hit_index'] == 8 and witness['hits'][0]['registers']['r15'] == '4294967295'
    assert len(witness['hits']) <= 2
    assert seen == [f'function:{number}' for number in range(130)]
    assert result['search']['complete']
    schema = next(tool for tool in context.tool_definitions() if tool['name'] == 'list_cases')
    assert schema['parameters']['properties']['cursor']['type'] == 'string'
    assert 'next_cursor' in schema['description']
    seen.clear()
    similar = query(context, 'list_cases', domain='function',
                    same_as={'case_id': 'function:129', 'features': ['branch_pattern']})
    assert similar['ok'] and len(seen) == 65 and seen[-1] == 'function:129'
    assert all(item['case_id'] != 'function:129' for item in similar['non_crash'])
    evaluated = query(context, 'evaluate_predicate', predicate='0')
    assert evaluated['ok']
    scoped_args = {**args, 'result_id': evaluated['result_id']}
    restarted = query(context, 'list_cases', **scoped_args, cursor=cursor)
    assert restarted['ok'] and restarted['search']['offset'] == 0
    result = query(context, 'list_cases', **scoped_args)
    matches = []
    while True:
        assert result['ok'] and result['search']['examined'] <= 64
        matches.extend(item['case_id'] for item in result['non_crash'])
        if 'next_cursor' not in result:
            break
        result = query(context, 'list_cases', **scoped_args, cursor=result['next_cursor'])
    assert matches == ['function:129']
    candidate = result['non_crash'][0]['registers']
    assert candidate['basis'] == 'candidate_capture' and candidate['match'] == witness['match']
    assert candidate['hits'][0] == {'hit_index': 8, 'registers': {'r15': '4294967295'}}


def test_cold_readonly_discovery_bounds_cache_io_and_skips_unrelated_system_scope(tmp_path, monkeypatch):
    from pathlib import Path
    from taosc_llm import evaluation
    from taosc_llm import cases as discovery
    dataset = make_dataset(tmp_path / 'dataset', concrete_run=None)
    rows = dataset.cases()
    for row in rows:
        row['capture']['outcome'] = {'outcome': 'normal'}
    input_path = dataset.root / 'system-input'
    input_path.write_bytes(b'one authenticated shared input')
    rows += [{'id': f'system:{index}', 'domain': 'system', 'input_path': input_path.name,
              'input_sha256': digest(input_path.read_bytes()), 'source': {},
              'capture': rows[0]['capture'] if index == 315 else None,
              'observation': {'outcome': 'normal'}} for index in range(2048)]
    raw = b''.join(canonical(row) + b'\n' for row in rows)
    (dataset.root / 'cases.jsonl').write_bytes(raw)
    manifest = dataset.manifest
    manifest['cases']['sha256'] = digest(raw)
    manifest.pop('dataset_id')
    manifest['dataset_id'] = digest(canonical(manifest))
    (dataset.root / 'manifest.json').write_bytes(canonical(manifest))
    dataset = load_dataset(dataset.root)
    cache = tmp_path / 'readonly-cache'
    cache.mkdir(mode=0o555)
    cache = cache / 'absent-child'
    opened, hydrated = [], []
    original_open, original_mkdir = Path.open, Path.mkdir
    def checked_open(path, mode='r', *args, **kwargs):
        if path.is_relative_to(cache.parent):
            assert not set(mode) & set('awx+'), 'read tool tried to write cache'
            opened.append(path)
        return original_open(path, mode, *args, **kwargs)
    def checked_mkdir(path, *args, **kwargs):
        assert not path.is_relative_to(cache.parent), 'read tool tried to create cache directory'
        return original_mkdir(path, *args, **kwargs)
    original_record = discovery._neutral_record
    def observed(dataset, case, *args, **kwargs):
        hydrated.append(case['id'])
        return original_record(dataset, case, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', checked_open)
    monkeypatch.setattr(Path, 'mkdir', checked_mkdir)
    monkeypatch.setattr(discovery, '_neutral_record', observed)
    monkeypatch.setattr(evaluation, 'execute_capture', lambda *args, **kwargs: pytest.fail('read execution'))
    monkeypatch.setattr(evaluation, 'execution_identity', lambda: {'qemu': 'fixture', 'oracle': 'qasan-main-v2'})
    context = prepare_context(dataset, run_dir=tmp_path / 'readonly-run', cache_dir=cache)
    assert len(hydrated) == 64 and context.projection['example_scope']['examined'] == 64
    opened.clear(); hydrated.clear()
    filtered = query(context, 'list_cases', domain='function', filters={'baseline_outcome': 'normal',
                     'register': {'register': 'rax', 'op': 'eq', 'value': '-3', 'hit': 'all'}})
    assert filtered['ok'] and {item['case_id'] for item in filtered['non_crash']} == {'function:0', 'function:1'}
    assert hydrated == ['function:0', 'function:1'] and opened == []
    hydrated.clear()
    detail = query(context, 'get_case', case_id='system:2047')
    assert detail['ok'] and 'states' not in detail and 'does not execute' in detail['note']
    assert hydrated == ['system:2047'] and len(opened) <= 2
    opened.clear(); hydrated.clear()
    cold = query(context, 'list_cases', domain='system', filters={'baseline_outcome': 'normal'})
    assert cold['ok'] and cold['non_crash'] == [] and cold['next_cursor']
    assert len(hydrated) == 64 and len(opened) <= 128
    assert 'authenticated neutral p0' in cold['note'] and not cache.exists()
    for offset in (64, 128, 192, 256):
        assert cold['search']['matched'] == 0 and cold['search']['remaining'] == 2048 - offset
        assert 'next_cursor' in cold['search']['next_action'] and 'list_cases' in cold['search']['next_action']
        opened.clear(); hydrated.clear()
        cold = query(context, 'list_cases', domain='system', filters={'baseline_outcome': 'normal'},
                     cursor=cold['next_cursor'])
        assert cold['ok'] and cold['search']['offset'] == offset
        assert len(hydrated) == 64 and len(opened) <= 128
    assert cold['search']['matched'] == 1 and not cold['search']['complete']
    assert [row['case_id'] for row in cold['non_crash']] == ['system:315']
    assert not list(cache.parent.rglob('*.lock'))
    # Offline evaluator and POC collection share the same write-free cache path.
    offline = evaluation.evaluate_dataset(dataset, '0', case_ids=['function:0'], include_poc=False,
                                          execute=False, cache_dir=cache)
    assert offline['cases'][0]['report']['candidate']['outcome'] == 'normal' and not cache.exists()


def test_initial_and_returned_static_evidence_ids_are_scoped(tmp_path):
    context = context_for(tmp_path, 1)
    inline = context.projection["analysis"]["windows"][0]["evidence_id"]
    assert context.validate_proposal(proposal(context, evidence_ids=[inline]))["evidence_ids"] == [inline]
    excerpt = query(context, "get_function_analysis", procedure_id="procedure:0x1000", view="instructions",
                    window={"address": "0x1010", "before": 2, "after": 3})
    assert [item["address"] for item in excerpt["instructions"]] == [hex(value) for value in range(0x100e, 0x1014)]
    assert context.validate_proposal(proposal(context, evidence_ids=[excerpt["evidence_id"]]))
    with pytest.raises(ValueError):
        context.validate_proposal(proposal(context, evidence_ids=["e9999"]))
    serialized = json.dumps(excerpt)
    assert "normalized_result" not in serialized and "/private/source-run" not in serialized
    assert len(excerpt["evidence_id"]) < 16
