"""Real file-backed prepared datasets; no provider or native execution."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import threading

import pytest
from binradar import binradar_taosc_predicates as predicates, observation_plan
from taosc_llm.context import canonical, digest, prepare_context
from taosc_llm.dataset import load_dataset


def make_dataset(root, *, count=2, patch_format="ERM generic", binradar_run=None,
                 concrete_run="/private/source-run", destination=4097, stack=b"",
                 cached=b"harmless cached identity"):
    root.mkdir(parents=True, exist_ok=True)
    workdir = root / "workdir"
    workdir.mkdir()
    payloads = {"config.env": f"BINARY=fixture\nTEST_CMD=./fixture @@\nBRCACHE_STACK_SIZE={len(stack)}\n".encode(),
                "fixture.orig": b"harmless fixture identity",
                "fixture.brcached": cached, "patch-format": patch_format.encode(),
                "patch-location": b"1000", "patch-destination": f"{destination:x}".encode()}
    observation = predicates.empty_runtime_observation()
    predicates.write_runtime_predicates(workdir / "brpatches.sbsv",
        predicates.PATCH_FORMAT_TO_FAMILY[patch_format], [], observation=observation)
    payloads["fixture.brcached.brobs.json"] = canonical({"schema_version": 1,
        "artifact_sha256": digest(payloads["fixture.brcached"]),
        "original_sha256": digest(payloads["fixture.orig"]),
        "plan_sha256": observation["plan_sha256"], "plan_crc32": 0, "count": 0, "probe_pc": 0})
    cwe805 = patch_format == "ERM CWE-805"
    if cwe805:
        payloads["stack-size"] = f"{len(stack)}\n".encode()
    artifacts = {}
    for name, data in payloads.items():
        path = workdir / name
        path.write_bytes(data)
        artifacts[name] = {"path": "workdir/" + name, "sha256": digest(data)}
    observation_plan.prepare_observation_plan(workdir, workdir / "fixture.orig", 4096)
    for name in ("brpatches.sbsv", "brobs_plan.inc", "br-observation.h"):
        artifacts[name] = {"path": "workdir/" + name, "sha256": digest((workdir / name).read_bytes())}
    analysis_records = []
    procedure = {"address": "0x1000", "body": {"available": True,
                 "ranges": [{"start": "0x1000", "end": "0x11ff"}]}}
    extent = {"entry": 4096, "start": 4096, "end": 4608,
              "ranges": [{"start": 4096, "end": 4608}], "confidence": "ghidra-function-body",
              "address_domain": "elf-va"}
    def evidence(operation, address, normalized):
        return {"ok": True, "data": {"subject": {"digest": {"sha256": artifacts["fixture.orig"]["sha256"]}},
            "provider": {"id": "ghidra", "version": "12.1"}, "operation": operation,
            "parameters": {"address" if operation in ("resolve_containing_procedure", "xrefs") else "procedure": hex(address)},
            "normalized_result": normalized}}
    for role, address in (("patch", 4096), ("destination", destination)):
        if role == "destination" and address == 0:
            continue
        resolution = evidence("resolve_containing_procedure", address,
            {"query_address": hex(address), "found": True, "procedure": procedure})
        for view in ("instructions", "decompilation", "references"):
            path = root / (role + "-" + view + ".json")
            operation = {"instructions": "read_function_instructions", "decompilation": "analyze_function", "references": "xrefs"}[view]
            normalized = ({"procedure": procedure, "instructions": [hex(4096 + i) + ": NOP" for i in range(512)]}
                if view == "instructions" else {"procedure": procedure, "pseudocode": "\n".join("  /* é */ step_" + str(i) + "();" for i in range(500)),
                    "facet_availability": {"pseudocode": {"available": True}}} if view == "decompilation" else ["0x1002"])
            record = {"function_id": role, "view": view, "path": path.name, "availability": "available",
                "reason": None, "complete": True, "backend": "ghidra", "backend_version": "12.1",
                "range": extent, "requested_address": address, "analysis_address": address if view == "references" else 4096,
                "artifact_sha256": artifacts["fixture.orig"]["sha256"]}
            payload = {"metadata": record, "resolution": resolution,
                       "evidence": evidence(operation, record["analysis_address"], normalized)}
            if view == "decompilation":
                payload["value"] = normalized["pseudocode"]
            path.write_bytes(canonical(payload))
            analysis_records.append({**record, "sha256": digest(path.read_bytes())})
    capture = root / "state.brch"
    capture.write_bytes(predicates.CACHED_SNAPSHOT_HEADER.pack(
        predicates.CACHED_SNAPSHOT_MAGIC, 3, 0, 0, len(stack), 2 if cwe805 else 0, 0, 0)
        + (b"\0" * predicates.CACHED_SNAPSHOT_CLAMPS.size if cwe805 else b"")
        + predicates.CACHED_SNAPSHOT_REGS.pack((1 << 64) - 3, *([0] * 15)) + stack)
    cases = []
    for index in range(count):
        cases.append({"id": f"function:{index}", "domain": "function", "input_path": None, "input_sha256": None,
                      "source": {"run": "/private/source-run", "case_id": index}, "observation": {},
                      "capture": {"path": "state.brch", "sha256": digest(capture.read_bytes()),
                                  "artifact_sha256": artifacts["fixture.brcached"]["sha256"], "branches": [0],
                                  "outcome": {}, "same_crash": None, "timeout_excluded": True,
                                  "complete": True, "descriptor": "p0", "observation": observation}})
    case_path = root / "cases.jsonl"
    case_path.write_text("".join(json.dumps(c) + "\n" for c in cases))
    manifest = {"schema_version": 3, "binary": "fixture", "patch_format": patch_format,
                "observation": observation,
                "patch": {"location": 4096, "destination": destination, "address_domain": "elf-va"},
                "artifacts": artifacts, "sources": {"concrete_run": concrete_run,
                                                   "binradar_run": None if binradar_run is None else str(binradar_run)},
                "analysis": analysis_records,
                "cases": {"path": "cases.jsonl", "sha256": digest(case_path.read_bytes())}}
    from taosc_llm.dataset import canonical as dataset_canonical
    manifest["dataset_id"] = digest(dataset_canonical(manifest))
    (root / "manifest.json").write_text(json.dumps(manifest))
    return load_dataset(root)


@pytest.fixture
def context(tmp_path):
    return prepare_context(make_dataset(tmp_path / "dataset"), run_dir=tmp_path / "run")


def query(context, name, **args):
    return context.call_tool(name, {"context_id": context.context_id, **args})


def record_result(context, evaluation):
    return context._results.retain(context, evaluation)


def proposal(context, **changes):
    value = {"schema_version": 1, "context_id": context.context_id, "decision": "candidate", "predicate": "rax < 0",
             "evidence_ids": ["function:0"], "assumptions": [], "reason": "Offline fixture only; no verified claim."}
    value.update(changes)
    return json.dumps(value)


def test_dataset_identity_and_private_projection(context):
    assert "action" not in context.projection["patch"]
    other = prepare_context(context.dataset)
    assert other.context_id != context.context_id
    assert other.call_tool("get_patch_context", {"context_id": context.context_id})["error"]["code"] == "stale_context"
    assert all(record["sha256"] not in context.initial_prompt()
               for record in context.dataset.manifest["artifacts"].values())
    assert "/private/source-run" not in context.initial_prompt()
    original = context.projection
    original["patch"]["location"] = 0
    assert int(context.projection["patch"]["location"], 16) == 4096
    context.dataset.artifact("fixture.orig").write_bytes(b"changed")
    with pytest.raises(ValueError):
        context.verify_artifacts()
    assert not query(context, "get_patch_context")["ok"]


@pytest.mark.parametrize("patch_format", ["ERM generic", "ERM CWE-805"])
def test_termination_context_has_no_executable_destination(tmp_path, patch_format):
    dataset = make_dataset(tmp_path / "dataset", patch_format=patch_format, destination=0)
    context = prepare_context(dataset, run_dir=tmp_path / "run")
    patch = context.projection["patch"]
    assert patch["destination"] == "0x0"
    assert patch["action"] == {"kind": "exit", "status": 128}
    assert "action" not in dataset.manifest["patch"]
    inventory = context.projection["analysis"]
    destination = inventory["sites"]["destination"]
    assert destination["procedure_id"] is None and "128" in destination["note"]
    assert "limitation" not in destination and "address" not in destination
    assert inventory["same_procedure"] is False
    assert "destination" not in inventory["references"]
    assert query(context, "get_patch_context")["ok"]
    expression = "0" if patch_format == "ERM generic" else "1 * s->rax < i->end - i->begin"
    assert query(context, "evaluate_predicate", predicate=expression)["ok"]
    for args in ({"view": "references", "site": "destination"},
                 {"view": "instructions", "window": {"address": "0x0"}},
                 {"view": "function", "facet": "cfg", "address": "0x0"}):
        result = query(context, "get_function_analysis", procedure_id="procedure:0x1000", **args)
        assert not result["ok"]
    assert not query(context, "get_function_analysis", procedure_id="procedure:0x0", view="function")["ok"]


@pytest.mark.parametrize('name,args', [
    ('get_patch_context', {}),
    ('get_function_analysis', {'procedure_id': 'procedure:0x1000', 'view': 'instructions'}),
    ('list_cases', {'domain': 'all'}),
    ('get_case', {'case_id': 'function:0'}),
    ('evaluate_predicate', {'predicate': '0'}),
    ('test_candidate', {'predicate': '0'}),
    ('get_candidate_result', {}),
])
def test_each_tool_revalidates_after_reopening_a_session(context, name, args):
    assert query(context, 'get_patch_context')['ok']
    context._evaluations.close()
    if name == 'get_candidate_result':
        args = {'result_id': record_result(context, {'cases': []})}
    context.dataset.artifact('fixture.orig').write_bytes(b'changed between tools')
    result = query(context, name, **args)
    assert result['ok'] is False
    assert result['error']['code'] == 'backend_error'


@pytest.mark.parametrize("name", ["evaluate_predicate", "test_candidate"])
def test_invalid_predicate_fails_before_dataset_io_but_valid_predicate_authenticates(context, monkeypatch, name):
    from taosc_llm import evaluation

    def forbidden_evaluation(*args, **kwargs):
        pytest.fail("unauthenticated candidate reached evaluation")

    monkeypatch.setattr(evaluation, "evaluate_dataset", forbidden_evaluation)
    before_results = dict(context._results)
    before_evidence = set(context._evidence_ids)
    # A malformed candidate has no evidence/target authority and needs only the
    # canonical family parser, even if the prepared source is now unavailable.
    context.dataset.artifact("fixture.orig").unlink()
    result = query(context, name, predicate="rax[")
    assert result["error"]["code"] == "invalid_predicate"
    # Successful parsing must still authenticate every record before evaluation.
    result = query(context, name, predicate="0")
    assert result["error"]["code"] == "backend_error"
    assert context._results == before_results
    assert set(context._evidence_ids) == before_evidence


def test_sampled_pointer_allows_scalar_threshold_without_changing_captures(tmp_path):
    dataset = make_dataset(tmp_path / 'dataset', concrete_run=None)
    capture = dataset.root / 'state.brch'
    raw = bytearray(capture.read_bytes())
    registers = [0] * 16
    registers[predicates.REGISTER_TO_VAR['rdi']] = 8835212096
    predicates.CACHED_SNAPSHOT_REGS.pack_into(raw, predicates.CACHED_SNAPSHOT_HEADER.size, *registers)
    capture.write_bytes(raw)
    cases = dataset.cases()
    for case in cases:
        case['capture'].update(sha256=digest(raw), outcome={'outcome': 'normal'})
    inventory = b''.join(canonical(case) + b'\n' for case in cases)
    (dataset.root / 'cases.jsonl').write_bytes(inventory)
    manifest = dataset.manifest
    manifest['cases']['sha256'] = digest(inventory)
    manifest.pop('dataset_id')
    manifest['dataset_id'] = digest(canonical(manifest))
    (dataset.root / 'manifest.json').write_bytes(canonical(manifest))
    context = prepare_context(load_dataset(dataset.root), run_dir=tmp_path / 'run')
    example = context.projection['examples']['non_crash'][0]
    assert example['registers']['hits'][0]['registers']['rdi'] == '8835212096'
    assert 'rdi' in context.projection['address_like_operands']
    assert query(context, 'evaluate_predicate', predicate='rdi < 4194304')['ok']
    assert query(context, 'evaluate_predicate', predicate='rdi == 0')['ok']


def test_parallel_tool_evaluation_does_not_share_validation_scope(context, monkeypatch):
    original = context.dataset
    validation = type(original).validation
    entered, release = threading.Event(), threading.Event()

    @contextmanager
    def pause_validated_operation(dataset, **options):
        with validation(dataset, **options) as validated:
            entered.set()
            if not release.wait(10):
                raise RuntimeError('test operation was not released')
            yield validated

    monkeypatch.setattr(type(original), 'validation', pause_validated_operation)
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(query, context, 'evaluate_predicate', predicate='0')
        try:
            assert entered.wait(10)
            assert context.dataset is original
            original.artifact('fixture.orig').write_bytes(b'changed during independent operation')
            # The new operation must authenticate independently, not borrow the
            # in-flight operation's already authenticated view.
            second = query(context, 'get_patch_context')
            assert second['ok'] is False
            assert second['error']['code'] == 'backend_error'
            assert context.dataset is original
        finally:
            release.set()
        first = running.result(timeout=10)
    assert first['ok'] is True
    assert context._results[first["result_id"]]["cases"][0]["report"]["activation"]["status"] == "not_fired"
    assert context.dataset is original


def test_scoped_authority(context):
    assert query(context, "shell")["error"]["code"] == "out_of_scope"
    for name, extra in (("test_candidate", {"predicate": "0", "case_ids": []}),
                        ("get_patch_context", {"path": "/etc/passwd"}),
                        ("evaluate_predicate", {"predicate": "0", "execute": True})):
        assert query(context, name, **extra)["error"]["code"] == "invalid_arguments"
    assert query(context, "get_case", case_id="system:999")["error"]["code"] == "out_of_scope"
    assert "/private" not in json.dumps(query(context, "get_case", case_id="function:0"))


def test_real_offline_evaluation_and_result_reference(context):
    result = query(context, "evaluate_predicate", predicate="rax < 0")
    assert result["ok"] and result["mode"] == "offline"
    objective = result["objective"]
    assert objective["target_status"] == "not_observed"
    assert objective["candidate_known"] == 0
    assert objective["candidate_unknown"] == 2
    assert objective["candidate_target_crashes"] == 0
    assert objective["branch_comparable"] == objective["branch_regressions"] == 0
    assert objective["domains"]["function"]["candidate_unknown"] == 2
    assert objective["domains"]["system"]["candidate_unknown"] == 0
    assert result["missed_target_crashes"]["count"] == result["branch_regressions"]["count"] == 0
    assert "warning" in result["diagnostics"]
    assert "quality" in result["diagnostics"] and "quality" not in result
    assert "cases" not in result and "summary" not in result
    public = json.dumps(result)
    assert "/private" not in public
    assert all(record["sha256"] not in public for record in context.dataset.manifest["artifacts"].values())
    referenced = query(context, "get_candidate_result", result_id=result["result_id"])
    assert referenced == result
    assert query(context, "get_candidate_result", result_id="foreign")["error"]["code"] == "out_of_scope"


def test_evaluated_state_ids_cannot_cross_result_boundaries(context):
    first = query(context, "evaluate_predicate", predicate="0")
    second = query(context, "evaluate_predicate", predicate="rax > 0")
    states = query(context, "get_case", case_id="function:0", result_id=first["result_id"])
    state_id = states["states"]["items"][0]["state_id"]
    selected = query(context, "get_case", case_id="function:0", result_id=first["result_id"], state_id=state_id)
    assert selected["state"]["registers"]["rax"] == "-3"
    assert query(context, "get_case", case_id="function:0", result_id=second["result_id"],
                 state_id=state_id)["error"]["code"] == "out_of_scope"


@pytest.mark.parametrize("family", ["ERM generic", "ERM CWE-805"])
def test_only_cwe_stack_is_projected_to_model(tmp_path, family):
    stack = b"\x00\xff\x80\x11"
    dataset = make_dataset(tmp_path / "dataset", patch_format=family, stack=stack)
    assert dataset.snapshots(dataset.case("function:0")["capture"])[0].stack == stack
    context = prepare_context(dataset)
    states = query(context, "get_case", case_id="function:0")
    state = states["states"]["items"][0]
    detail = query(context, "get_case", case_id="function:0", state_id=state["state_id"])
    expected = stack if family == "ERM CWE-805" else b""
    assert state.get("stack_bytes", 0) == len(expected)
    assert detail["stack"] == {"hex": expected.hex(), "byte_offset": 0, "total_bytes": len(expected)}


def test_unavailable_result_capture_rejects_state_and_cursor(context):
    result_id = record_result(context, {"cases": [{"case_id": "function:0", "capture": None}]})
    args = {"case_id": "function:0", "result_id": result_id}
    unavailable = query(context, "get_case", **args)
    assert unavailable["ok"] and "states" not in unavailable and "note" in unavailable
    assert "zero_hits" not in unavailable
    prepared = query(context, "get_case", case_id="function:0")
    state_id = prepared["states"]["items"][0]["state_id"]
    assert query(context, "get_case", **args, state_id=state_id)["error"]["code"] == "out_of_scope"
    assert query(context, "get_case", **args, cursor="malformed")["error"]["code"] == "invalid_cursor"
    analysis = query(context, "get_function_analysis", procedure_id="procedure:0x1000", view="decompilation")
    restarted = query(context, "get_case", **args, cursor=analysis["next_cursor"])
    assert restarted["ok"] and "states" not in restarted and "note" in restarted


@pytest.mark.parametrize('path', ['manifest.json', 'cases.jsonl', 'patch-instructions.json',
                                  'workdir/fixture.brcached.brobs.json'])
def test_static_queries_recheck_manifest_inventory_and_plan(context, path):
    import os
    artifact = context.dataset.root / path
    original = artifact.read_bytes()
    before = artifact.stat()
    assert query(context, 'get_patch_context')['ok']
    context._evaluations.close()
    artifact.write_bytes(original[:-1] + b'!')
    os.utime(artifact, ns=(before.st_atime_ns, before.st_mtime_ns))
    projection = query(context, 'get_patch_context')
    analysis = query(context, 'get_function_analysis', procedure_id='procedure:0x1000', view='instructions')
    if path == 'patch-instructions.json':
        # The frozen projection is not a fresh analysis read. Accessing the
        # damaged instructions themselves must still refuse to serve them.
        assert projection['patch_context'] == context.projection
        assert not analysis['ok'] and 'instructions' not in analysis
    else:
        assert projection['error']['code'] == analysis['error']['code'] == 'backend_error'
    with pytest.raises(ValueError):
        context.dataset.verify_artifacts(strict_verify=True)


def test_old_result_ids_retrieve_independent_reports_without_retaining_objects(context):
    import os
    import weakref

    class Evaluation(dict):
        pass

    first = query(context, 'evaluate_predicate', predicate='0')
    oldest = first['result_id']
    # A tool handle must not keep the original case graph alive.
    from taosc_llm.evaluation import evaluate_dataset
    report = Evaluation(evaluate_dataset(context.dataset, '1 / (rax + 3)', execute=False,
                                         cache_dir=context.run_dir / 'cache'))
    descriptor = report['descriptor']
    released = weakref.ref(report)
    record_result(context, report)
    del report
    assert released() is None
    assert context._results.has_trap(descriptor)
    assert context._results.read_trap_encoded(descriptor).decode()['admission']['status'] == 'rejected-predicate-trap'
    for operand in range(2, 10):
        assert query(context, 'evaluate_predicate', predicate=str(operand))['ok']
    assert query(context, 'get_candidate_result', result_id=oldest) == first
    assert query(context, 'get_case', result_id=oldest, case_id='function:0')['ok']
    assert query(context, 'list_cases', result_id=oldest)['search']['total'] == 2
    assert query(context, 'get_candidate_result', result_id='../run.json')['error']['code'] == 'out_of_scope'
    stream = context._results._stream
    assert os.fstat(stream.fileno()).st_nlink == 0
    assert not os.get_inheritable(stream.fileno())
    context.close()
    assert stream.closed


@pytest.mark.parametrize('first_tool', ['evaluate_predicate', 'test_candidate'])
def test_confirmed_trap_survives_later_clean_and_incomplete_reports(tmp_path, monkeypatch, first_tool):
    from taosc_llm._report import EncodedReport
    from taosc_llm.collection_metrics import candidate_admission
    from taosc_llm.evaluation import evaluate_dataset

    def registers_by_case(number, hit, registers, statuses, values):
        registers[0] = number

    context = observation_context(tmp_path, monkeypatch, customize_hit=registers_by_case)
    first = query(context, first_tool, predicate='0 / rax')
    assert first['ok'] and first['admission']['status'] == 'rejected-predicate-trap'
    original = context._results._read_encoded(first['result_id'])
    descriptor = original.decode()['descriptor']
    assert context._results.has_trap(descriptor)
    assert context._results.read_trap_encoded(descriptor) == original
    latest_host = original if first_tool == 'test_candidate' else None
    assert context._results.read_host_encoded(descriptor) == latest_host

    # The other case never traps. Subset evaluations can therefore be clean or
    # have no observations without refuting the earlier complete-predicate trap.
    for mode in ('host', 'offline'):
        for case_ids in (['function:1'], []):
            later = evaluate_dataset(context.dataset, '((0) / (rax))', case_ids=case_ids,
                execute=mode == 'host', include_poc=False, cache_dir=context.run_dir / 'cache')
            assert later['descriptor'] == descriptor
            assert candidate_admission(later)['status'] == 'eligible'
            if case_ids:
                assert later['cases'][0]['report']['candidate']['outcome'] == 'normal'
            else:
                assert later['status'] == 'unavailable'
            encoded = EncodedReport.encode(later)
            context._results.retain(context, later, encoded=encoded)
            if mode == 'host':
                latest_host = encoded
            assert context._results.read_host_encoded(descriptor) == latest_host
            assert context._results.has_trap(descriptor)
            assert context._results.read_trap_encoded(descriptor) == original

    # A second confirmed report (including another spelling/acquisition mode)
    # also leaves the first rejection's bytes and acquisition mode untouched.
    other_tool = 'test_candidate' if first_tool == 'evaluate_predicate' else 'evaluate_predicate'
    repeated = query(context, other_tool, predicate='((0) / (rax))')
    assert repeated['ok'] and repeated['admission']['status'] == 'rejected-predicate-trap'
    assert context._results.read_trap_encoded(descriptor) == original
    context.close()
    assert not context._results.has_trap(descriptor)
    assert context._results.read_trap_encoded(descriptor) is None
    assert context._results.read_host_encoded(descriptor) is None


def test_confirmed_traps_are_scoped_to_independent_descriptors(context):
    reports = {}
    for expression in ('1 / (rax + 3)', '2 / (rax + 3)'):
        result = query(context, 'evaluate_predicate', predicate=expression)
        assert result['ok'] and result['admission']['status'] == 'rejected-predicate-trap'
        encoded = context._results._read_encoded(result['result_id'])
        descriptor = encoded.decode()['descriptor']
        reports[descriptor] = encoded
    assert len(reports) == 2
    clean = query(context, 'test_candidate', predicate='0')
    assert clean['ok']
    clean_descriptor = context._results[clean['result_id']]['descriptor']
    for descriptor in (clean_descriptor, 'unknown-descriptor'):
        assert not context._results.has_trap(descriptor)
        assert context._results.read_trap_encoded(descriptor) is None
    for descriptor, encoded in reports.items():
        assert context._results.read_trap_encoded(descriptor) == encoded
        assert context._results.read_host_encoded(descriptor) is None


@pytest.mark.parametrize('tool', ['evaluate_predicate', 'test_candidate'])
def test_unavailable_and_post_divergence_traps_do_not_confirm_rejection(tmp_path, monkeypatch, tool):
    from taosc_llm.evaluation import evaluate_dataset

    def registers_by_hit(number, hit, registers, statuses, values):
        registers[0] = hit

    context = observation_context(tmp_path, monkeypatch, customize_hit=registers_by_hit)
    result = query(context, tool, predicate='rax == 0 || 1 / (rax - 1)')
    assert result['ok'] and result['admission']['status'] == 'eligible'
    report = context._results[result['result_id']]
    for case in report['cases']:
        prediction = case['report']['offline_prediction']
        assert prediction['first_divergence'] == 0 and 2 in prediction['branches']
        assert case['report']['activation']['status'] == 'unknown'
    assert not context._results.has_trap(report['descriptor'])
    assert context._results.read_trap_encoded(report['descriptor']) is None

    unavailable = evaluate_dataset(context.dataset, '1 / 0', case_ids=[],
        execute=tool == 'test_candidate', include_poc=False, cache_dir=context.run_dir / 'cache')
    assert unavailable['status'] == 'unavailable'
    context._results.retain(context, unavailable)
    assert not context._results.has_trap(unavailable['descriptor'])
    assert context._results.read_trap_encoded(unavailable['descriptor']) is None


@pytest.mark.parametrize('saved', [False, True])
def test_failed_trap_retention_publishes_neither_handle_nor_rejection(context, saved):
    from taosc_llm._report import EncodedReport
    from taosc_llm.evaluation import evaluate_dataset

    first = query(context, 'evaluate_predicate', predicate='0')
    report = evaluate_dataset(context.dataset, '1 / (rax + 3)', execute=True,
                              cache_dir=context.run_dir / 'cache')
    encoded = EncodedReport.encode(report)
    path = context.run_dir / 'trap.json' if saved else None
    if path is not None:
        path.write_bytes(encoded.data)
    references = dict(context._references)

    def reject_storage():
        raise RuntimeError('result storage rejected')

    with pytest.raises(RuntimeError, match='result storage rejected'):
        context._results.retain(context, report, encoded=encoded, saved=path, check=reject_storage)
    assert context._references == references
    assert list(context._results) == [first['result_id']]
    assert not context._results.has_trap(report['descriptor'])
    assert context._results.read_trap_encoded(report['descriptor']) is None
    assert context._results.read_host_encoded(report['descriptor']) is None
    retained = context._results.retain(context, report, encoded=encoded, saved=path)
    assert context._results.read_trap_encoded(report['descriptor']) == encoded
    assert context._results.read_host_encoded(report['descriptor']) == encoded
    assert context._results.checksum(retained) == digest(encoded.data)
    if path is not None:
        assert path.read_bytes() == encoded.data


@pytest.mark.parametrize('saved', [False, True])
def test_trap_retrieval_rejects_corruption_even_after_a_clean_host_report(context, saved):
    from taosc_llm._report import EncodedReport
    from taosc_llm.evaluation import evaluate_dataset

    expression = '1 / (rax + 3)'
    report = evaluate_dataset(context.dataset, expression, execute=False,
                              cache_dir=context.run_dir / 'cache')
    encoded = EncodedReport.encode(report)
    path = context.run_dir / 'trap.json' if saved else None
    if path is not None:
        path.write_bytes(encoded.data)
    context._results.retain(context, report, encoded=encoded, saved=path)
    if path is not None:
        path.write_bytes(encoded.data.replace(b'"offline"', b'"offlinX"', 1))
    else:
        stream = context._results._stream
        stream.seek(0)
        stream.write(b'!')
        stream.flush()
    clean = evaluate_dataset(context.dataset, expression, case_ids=[], execute=True,
                             include_poc=False, cache_dir=context.run_dir / 'cache')
    clean_encoded = EncodedReport.encode(clean)
    context._results.retain(context, clean, encoded=clean_encoded)
    descriptor = report['descriptor']
    assert context._results.read_host_encoded(descriptor) == clean_encoded
    assert context._results.has_trap(descriptor)
    with pytest.raises(ValueError, match='corrupt retained result|checksum mismatch'):
        context._results.read_trap_encoded(descriptor)


def test_host_checkpoint_failure_is_fatal_without_changing_offline_execution(context):
    def fail_checkpoint(current, evaluation, encoded, handle):
        assert evaluation['evaluation_mode'] == 'host'
        assert current._results[handle] == evaluation
        raise RuntimeError('failed to persist evaluated candidate checkpoint')

    context._results._on_host_evaluation = fail_checkpoint
    assert query(context, 'evaluate_predicate', predicate='0')['ok']
    with pytest.raises(RuntimeError, match='persist evaluated candidate checkpoint'):
        query(context, 'test_candidate', predicate='0')


def test_expired_result_write_keeps_only_previously_issued_handles(context):
    first = query(context, 'evaluate_predicate', predicate='0')
    before = context._results._stream.tell()
    references = dict(context._references)

    def deadline():
        if context._results._stream.tell() > before:
            raise TimeoutError('expired during storage')

    result = context.call_tool('evaluate_predicate', {'context_id': context.context_id, 'predicate': '1'},
                               operation_check=deadline)
    assert not result['ok'] and context._references == references
    assert list(context._results) == [first['result_id']]
    assert query(context, 'get_candidate_result', result_id=first['result_id']) == first


def test_result_queries_reject_changed_private_evaluation(context):
    result_id = query(context, 'evaluate_predicate', predicate='0')['result_id']
    # Damage the backing evidence itself, not a decoded copy returned to a caller.
    stream = context._results._stream
    stream.seek(0)
    stream.write(b'!')
    stream.flush()
    for name, args in [('get_candidate_result', {}), ('list_cases', {}), ('get_case', {'case_id': 'function:0'})]:
        assert query(context, name, result_id=result_id, **args)['error']['code'] == 'backend_error'


@pytest.mark.parametrize('view,correction', [('instructions', 'window.address'), ('references', 'site='),
                                              ('decompilation', 'procedure_id')])
def test_analysis_rejects_misplaced_function_arguments_with_recovery(context, view, correction):
    args = {'procedure_id': 'procedure:0x1000', 'view': view}
    for misplaced in ({'address': '0x1000'}, {'facet': 'cfg'}):
        error = query(context, 'get_function_analysis', **args, **misplaced)['error']
        assert error['code'] == 'out_of_scope'
        assert 'view=function' in error['message'] and correction in error['message']
    valid = {'instructions': {'window': {'address': '0x1000'}}, 'references': {'site': 'patch'},
             'decompilation': {}}[view]
    assert query(context, 'get_function_analysis', **args, **valid)['ok']


def test_analysis_pagination_and_cursor_scope(context):
    first = query(context, "get_function_analysis", procedure_id="procedure:0x1000", view="decompilation")
    assert len(first["text"].encode()) <= 8192 and first["truncated"]
    pages = [first["text"]]
    current = first
    while current.get("next_cursor"):
        current = query(context, "get_function_analysis", procedure_id="procedure:0x1000",
                        view="decompilation", cursor=current["next_cursor"])
        assert current["ok"]
        pages.append(current["text"])
    assert "".join(pages) == "\n".join("  /* é */ step_" + str(i) + "();" for i in range(500))
    wrong = query(context, "get_function_analysis", procedure_id="procedure:0x1000",
                  view="instructions", cursor=first["next_cursor"])
    assert wrong["ok"] and wrong["range"]["start"] == 0


@pytest.mark.parametrize("expression", ["", "rax &&", "rax; return 1", "rip == 0", "0xff"])
def test_family_parser_rejects_invalid_candidates(context, expression):
    assert not query(context, "evaluate_predicate", predicate=expression)["ok"]
    with pytest.raises(ValueError):
        context.validate_proposal(proposal(context, predicate=expression))


@pytest.mark.parametrize("changes", [{"schema_version": True}, {"jump_if": "0"}, {"evidence_ids": ["system:999"]},
                                     {"predicate": "rax < 0", "decision": "abstain"}, {"reason": ""},
                                     {"evidence_ids": ["function:0", "function:0"]}])
def test_exact_proposal_fields(context, changes):
    with pytest.raises(ValueError):
        context.validate_proposal(proposal(context, **changes))


@pytest.mark.parametrize("patch_format,expression", [
    ("ERM generic", "rax != 0 && 10 / rax < 0"),
    ("ERM CWE-805", "(s->rax >= i->begin && s->rax < i->end) || (1 * s->rbx < i->end - i->begin)"),
])
def test_logical_candidate_tool_and_proposal_roundtrip(tmp_path, patch_format, expression):
    context = prepare_context(make_dataset(tmp_path / "dataset", patch_format=patch_format))
    assert query(context, "get_patch_context")["ok"]
    result = query(context, "evaluate_predicate", predicate=expression)
    assert result["ok"]
    parsed = context.validate_proposal(proposal(
        context, predicate=expression, evidence_ids=[result["result_id"]]))
    assert parsed["predicate"] == expression


def test_exact_json_and_result_evidence(context):
    result = query(context, "evaluate_predicate", predicate="rax < 0")
    assert context.validate_proposal(proposal(context, evidence_ids=[result["result_id"]]))["predicate"] == "rax < 0"
    assert context.validate_proposal(proposal(context, decision="abstain", predicate=None))["decision"] == "abstain"
    for value in ("```" + proposal(context), proposal(context) + " trailing", proposal(context)[:-1] + ',"reason":"duplicate"}'):
        with pytest.raises(ValueError):
            context.validate_proposal(value)


def test_model_only_annotations_and_wrappers_cannot_change_proposal(context):
    expected = json.loads(proposal(context))
    suffix = '\n</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'
    decorated = proposal(context, assumptions_note=None, evidence_summary='Only commentary.')
    for text in (decorated, decorated + suffix, '```json\r\n' + decorated + '\r\n```',
                 '```\n' + decorated + '\n```'):
        assert context.validate_proposal(text) == expected
    for text in (decorated + suffix + ' trailing', decorated + '\n' + decorated,
                 '```json\n' + decorated + '\n```\n' + decorated, decorated + '\n</｜DSML｜ calls>',
                 proposal(context, notes={'predicate': '0'}), proposal(context, evidence_summary='x' * 16384),
                 proposal(context, note=None, decision='abstain'), proposal(context, notes='ok', context_id='stale'),
                 proposal(context, notes='ok', evidence_ids=['r999']), proposal(context, execute=None),
                 proposal(context, assumptions_note=None)[:-1] + ',"assumptions_note":null}'):
        with pytest.raises(ValueError):
            context.validate_proposal(text)


@pytest.mark.parametrize('expression', [
    'rdi > 140737488355328 || rdi < 8600000000', '8835212096 == rdi',
    'rdi < (8600 * 1000000)', 'rdi - 8600000000 < 0',
    '0 && (rax > 274890588832)', 'rax == 140737488355327',
])
def test_layout_cuts_rejected_before_model_execution_and_final(context, expression):
    from taosc_llm.family import parse_candidate
    # Model guidance is not a grammar change for manual/offline consumers.
    assert parse_candidate('ERM generic', expression).expression == expression
    for name in ('evaluate_predicate', 'test_candidate'):
        response = query(context, name, predicate=expression)
        assert response['error']['code'] == 'invalid_predicate'
        assert 'address-like' in response['error']['message']
    assert not context._results
    with pytest.raises(ValueError, match='address-like'):
        context.validate_proposal(proposal(context, predicate=expression))


@pytest.mark.parametrize('expression', ['rsp == 0', 'rbp < 4096', 'rsp == 4194304', 'rax < 4294967296',
                                        'rax == max64', '(rax & 8589934592) != 0',
                                        'rsp == rax', '0 && (rax > (1 / 0))'])
def test_portable_relations_masks_and_scalar_limits_are_not_address_cuts(context, expression):
    assert query(context, 'evaluate_predicate', predicate=expression)['ok']
    assert context.validate_proposal(proposal(context, predicate=expression))['predicate'] == expression


def _observation_cache_bytes():
    """Inert E9 layout: one relative, read/execute RESERVE page with one probe."""
    from binradar import binradar_setup as e9

    page, config = e9.PAGE_SIZE, e9.E9_CONFIG_STRUCT
    image = bytearray(2 * page)
    config.pack_into(image, 0, e9.E9_CONFIG_MAGIC, b'', 0, page, 0x3000, 0x1000, 0, 0,
                     1, 0, config.size, 0, *([0] * 11))
    rx_page = 1 | (e9.E9MapType.RESERVE << 20) | (0b101 << 28)
    e9.E9_MAP_STRUCT.pack_into(image, config.size, 2, 1, rx_page)
    marker = observation_plan.PROBE_MARKER
    image[page:page + len(marker)] = marker
    return image


def observation_context(tmp_path, monkeypatch, *, late_hit=False, differing_register=False, alloc_sites=False,
                        clamps=None, stack=b'', typed_slots=False, customize_hit=None):
    """Authenticated schema-3/BRCH-v3 evidence; no native/provider execution."""
    import struct
    family = 'ERM generic' if clamps is None else 'ERM CWE-805'
    dataset = make_dataset(tmp_path / 'dataset', concrete_run=None, cached=_observation_cache_bytes(),
                           patch_format=family, stack=stack)
    manifest = dataset.manifest
    slots = [{'id': index, 'kind': 'global', 'rva': hex(0xABCDEF00 + index * 8),
              'width': 8, 'signed': True, 'semantic_kind': 'scalar', 'slice_role': 'direct_fault'}
             for index in range(64)]
    slots[0].update(label='/private/labels.c', root={'kind': 'global', 'rva': '0xabcdef00'},
                    evidence={'path': '/private/evidence', 'address': '0xdeadbeef', 'sha256': 'c' * 64})
    slots[1].update(label='a' * 64, slice_role='/private/untrusted-role', semantic_kind='/private/type')
    if typed_slots:
        slots[58]['semantic_kind'] = 'pointer'
        slots[59]['semantic_kind'] = 'size_or_index'
        slots[60]['semantic_kind'] = 'enum_or_flags'
    slots[61].update(label='captured_length', nullable_observed=False)
    slots[62]['nullable_observed'] = True
    if alloc_sites:
        for index, site in ((2, '0x00001002'), (3, 0x1004)):
            slots[index] = {'id': index, 'kind': 'heap_meta', 'width': 8, 'signed': False,
                            'meta_op': 'obj_size',
                            'root': {'kind': 'alloc_site', 'site_pc': site, 'selection': 'last'}}
        monkeypatch.setattr(observation_plan, '_allocator_routes',
                            lambda *args, **kwargs: ([], [(0x1001, 0x1002, -1), (0x1003, 0x1004, -1)]))
    plan = {'schema_version': 1, 'analysis_status': 'ok',
            'artifact_orig_sha256': manifest['artifacts']['fixture.orig']['sha256'],
            'patch_location': '0x1000', 'slots': slots, 'cooccurrence_groups': [[61, 62]],
            'private_report': '/private/producer-report'}
    (dataset.workdir / 'observation-plan.json').write_bytes(canonical(plan))
    # The fixture bytes are identities, not an ELF to execute. Only the static
    # region inspection is supplied; plan/table/runtime/capture binding is real.
    monkeypatch.setattr(observation_plan, '_elf_regions', lambda _: ([(4096, 4608)], [(0xABCDEF00, 0xABCDF100)]))
    binding = observation_plan.prepare_observation_plan(dataset.workdir, dataset.artifact('fixture.orig'), 4096)
    predicates.write_runtime_predicates(dataset.artifact('brpatches.sbsv'),
        predicates.PATCH_FORMAT_TO_FAMILY[family], [], observation=binding)
    observation_plan.publish_artifact_observations(
        dataset.artifact('fixture.brcached'), dataset.artifact('fixture.orig'))
    manifest['artifacts']['observation-plan.json'] = {'path': 'workdir/observation-plan.json'}
    for record in manifest['artifacts'].values():
        record['sha256'] = digest((dataset.root / record['path']).read_bytes())
    cases = dataset.cases()
    for number, case in enumerate(cases):
        raw = b''
        for hit in range(4):
            status, values = [0] * 64, [hit] * 61 + [0, 0, 0]
            values[61] = (1 << 63) if number == 0 and (not late_hit or hit == 3) else 0
            values[63] = (1 << 63) - 1
            status[62] = 2
            registers = [0] * 16
            registers[15] = number if differing_register else 0
            if customize_hit is not None:
                customize_hit(number, hit, registers, status, values)
            flags = predicates.CACHED_SNAPSHOT_FLAG_HAS_OBS
            pairs = b''
            if clamps is not None:
                flags |= predicates.CACHED_SNAPSHOT_FLAG_CWE805
                pairs = predicates.CACHED_SNAPSHOT_CLAMPS.pack(*(v for pair in clamps[hit] for v in pair))
            raw += (predicates.CACHED_SNAPSHOT_HEADER.pack(predicates.CACHED_SNAPSHOT_MAGIC, 3, 0, 0,
                    len(stack), flags, 64, binding['plan_crc32']) + pairs
                    + predicates.CACHED_SNAPSHOT_REGS.pack(*registers) + stack + bytes(status)
                    + struct.pack('<64Q', *values))
        path = dataset.root / f'obs-{number}.brch'
        path.write_bytes(raw)
        outcome = {'outcome': 'normal'} if number else {
            'outcome': 'crash', 'oracle': 'qasan-main-v2', 'fault_valid': True, 'fault_addr': 4096}
        case['capture'].update(path=path.name, sha256=digest(raw), branches=[0] * 4,
                               observation=binding, outcome=outcome, same_crash=number == 0)
    raw_cases = b''.join(canonical(case) + b'\n' for case in cases)
    (dataset.root / 'cases.jsonl').write_bytes(raw_cases)
    manifest['cases']['sha256'] = digest(raw_cases)
    manifest['observation'] = binding
    manifest['oracles'] = {'mutation_reference': {
        'address': 4096, 'source': 'guest-signal', 'image': None, 'offset': None}}
    manifest.pop('dataset_id')
    manifest['dataset_id'] = digest(canonical(manifest))
    (dataset.root / 'manifest.json').write_bytes(canonical(manifest))
    return prepare_context(load_dataset(dataset.root), run_dir=tmp_path / 'run')


@pytest.mark.parametrize('cwe', [False, True])
def test_slot_portability_uses_semantics_without_banning_scalar_cuts(tmp_path, monkeypatch, cwe):
    clamps = [[(0, 0)] * 256] * 4 if cwe else None
    context = observation_context(tmp_path, monkeypatch, clamps=clamps, typed_slots=True)
    for expression in ('valid(o61) && o61 < 8600000000',):
        assert query(context, 'evaluate_predicate', predicate=expression)['error']['code'] == 'invalid_predicate'
        with pytest.raises(ValueError, match='address-like'):
            context.validate_proposal(proposal(context, predicate=expression))
    for expression in ('valid(o58) && o58 == 4194304', 'valid(o58) && o58 != 0', 'valid(o59) && o59 >= 8600000000',
                       'valid(o60) && o60 == 8589934592', 'valid(o61) && o61 > 724',
                       'valid(o58) && (o58 >= i->begin && o58 < i->end)' if cwe else 'o58 == rdi'):
        result = query(context, 'evaluate_predicate', predicate=expression)
        assert result['ok'], result
        assert context.validate_proposal(proposal(context, predicate=expression))['predicate'] == expression


def test_static_alloc_anchors_are_distinct_frozen_analysis_query_addresses(tmp_path, monkeypatch):
    context = observation_context(tmp_path, monkeypatch, alloc_sites=True)
    anchors = [context.projection['observation_slots'][index]['anchor'] for index in (2, 3)]
    assert anchors == [{'kind': 'alloc_site', 'selection': 'last', 'site_pc': site}
                       for site in ('0x1002', '0x1004')]
    for anchor in anchors:
        response = query(context, 'get_function_analysis', procedure_id='procedure:0x1000',
                         view='instructions', window={'address': anchor['site_pc'], 'before': 0, 'after': 0})
        assert response['ok'] and anchor['site_pc'] in json.dumps(response)


def test_observation_case_detail_never_hydrates_the_whole_population(tmp_path, monkeypatch):
    from taosc_llm import cases
    context = observation_context(tmp_path, monkeypatch)
    original = cases._neutral_record
    hydrated = []
    def observed(dataset, case, *args, **kwargs):
        hydrated.append(case['id'])
        return original(dataset, case, *args, **kwargs)
    monkeypatch.setattr(cases, '_neutral_record', observed)
    detail = query(context, 'get_case', case_id='function:1', include_all_obs=True)
    assert detail['ok'] and hydrated == ['function:1']
    assert len(detail['states']['items'][0]['observations']) == 64
    assert detail['observation_view']['contrast_cases_examined'] == 0
    hydrated.clear()
    detail = query(context, 'get_case', case_id='function:1')
    assert detail['ok'] and hydrated == ['function:1', 'function:0']
    assert detail['observation_view']['contrast_cases_examined'] == 1
    assert detail['observation_view']['same_register_contrast']['case_id'] == 'function:0'


def test_read_tools_open_only_selected_captures_including_result_contrasts(tmp_path, monkeypatch):
    dataset = observation_context(tmp_path, monkeypatch).dataset
    rows = dataset.cases()
    # Separate paths sharing one digest must be checked independently, but
    # only when selected. The target and normal cases differ in slot 61.
    raw = (dataset.root / 'obs-1.brch').read_bytes()
    for n in range(2, 66):
        path = dataset.root / f'obs-{n}.brch'
        path.write_bytes(raw)
        rows.append({**rows[1], 'id': f'function:{n}', 'capture': {**rows[1]['capture'], 'path': path.name}})
    inventory = b''.join(canonical(row) + b'\n' for row in rows)
    (dataset.root / 'cases.jsonl').write_bytes(inventory)
    manifest = {**dataset.manifest, 'cases': {'path': 'cases.jsonl', 'sha256': digest(inventory)}}
    manifest.pop('dataset_id')
    manifest['dataset_id'] = digest(canonical(manifest))
    (dataset.root / 'manifest.json').write_bytes(canonical(manifest))
    context = prepare_context(load_dataset(dataset.root), run_dir=tmp_path / 'new-context')
    evaluated = query(context, 'evaluate_predicate', predicate='0')
    result_id = evaluated['result_id']
    opened = []
    original_open = Path.open
    def track(path, *args, **kwargs):
        if path.suffix == '.brch':
            opened.append(path.name)
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', track)
    assert query(context, 'get_patch_context')['patch_context'] == context.projection
    assert query(context, 'get_function_analysis', procedure_id='procedure:0x1000', view='instructions')['ok']
    assert not opened
    assert query(context, 'get_case', case_id='function:65', include_all_obs=True)['states']['total'] == 4
    assert not opened  # The preceding evaluation already used this capture.
    for args in ({}, {'result_id': result_id}):
        context._evaluations.close()
        opened.clear()
        first = query(context, 'list_cases', **args)
        assert first['search']['remaining'] == 2
        assert opened == [f'obs-{n}.brch' for n in range(64)]
        opened.clear()
        last = query(context, 'list_cases', cursor=first['next_cursor'], **args)
        assert last['search']['complete'] and opened == ['obs-64.brch', 'obs-65.brch']
        opened.clear()
        assert query(context, 'get_case', case_id='function:65', **args)['states']['total'] == 4
        assert not opened
    context._evaluations.close()
    assert query(context, 'get_candidate_result', result_id=result_id) == evaluated
    assert sorted(opened) == [f'obs-{n}.brch' for n in range(4)]
    context._evaluations.close()
    (dataset.root / 'obs-65.brch').write_bytes(b'changed')
    assert query(context, 'get_candidate_result', result_id=result_id) == evaluated
    assert query(context, 'list_cases')['search']['matched'] == 64
    assert query(context, 'get_case', case_id='function:65')['error']['code'] == 'backend_error'
    similar = query(context, 'list_cases', same_as={'case_id': 'function:65', 'features': ['domain']})
    assert similar['error']['code'] == 'backend_error'
    # An evaluation selects the entire population, including the damaged
    # capture. Start a new session before changing another pinned witness.
    context._evaluations.close()
    for name in ('evaluate_predicate', 'test_candidate'):
        assert query(context, name, predicate='0')['error']['code'] == 'backend_error'
    context._evaluations.close()
    (dataset.root / 'obs-0.brch').write_bytes(b'changed witness')
    assert query(context, 'get_candidate_result', result_id=result_id)['error']['code'] == 'backend_error'


@pytest.mark.parametrize('cwe', [False, True])
def test_corpus_separation_hints_use_safe_case_extrema_and_validity(tmp_path, monkeypatch, cwe):
    from taosc_llm.presentation import corpus_separation_hints

    def customize(number, hit, registers, status, values):
        registers[predicates.REGISTER_TO_VAR['r15']] = 10 if number else 30
        registers[predicates.REGISTER_TO_VAR['rsp']] = 1000 + number
        registers[predicates.REGISTER_TO_VAR['rbp']] = 2000 + number
        registers[predicates.REGISTER_TO_VAR['r10']] = 8835212096 if hit == 2 else number
        values[58] = 700 + number  # pointer metadata, even without an address-like literal
        values[59] = 8835212096 if hit == 2 else 600 + number
        values[12] = 500 + number
        status[9] = 2 if not number or hit < 3 else 0
        status[13] = 2 if number and hit == 1 else 0
        values[13] = 0
        values[9] = 42 if not status[9] else 0

    clamps = [[(500, 502)] + [(0, 0)] * 255] * 4 if cwe else None
    context = observation_context(tmp_path, monkeypatch, typed_slots=True, clamps=clamps, customize_hit=customize)
    hints = context.projection['corpus_separation_hints']
    with context.dataset.validation() as dataset:
        assert hints == corpus_separation_hints(dataset)
        filtered = corpus_separation_hints(dataset, address_like=('o12', 'o13', 'o61'), max_hints=1)
        one = corpus_separation_hints(dataset, max_samples=1)
    assert one['sampled_cases'] == 1 and one['operands'] == []
    assert hints['sampled_targets'] == hints['sampled_normals'] == 1
    operands = {entry['operand']: entry for entry in hints['operands']}
    assert list(operands) == (['o13', 'o61', 'o9', 'r15'] if cwe else ['o12', 'o13', 'o61', 'o9', 'r15'])
    assert operands['o13']['direction_hint'] == 'more_valid_on_targets'
    assert filtered['operands'] == [operands['o9']]
    assert operands['o9'] == {'operand': 'o9', 'kind': 'slot', 'separation_score': 1.0,
        'target_valid_cases': 0, 'normal_valid_cases': 1, 'target_min': None, 'target_max': None,
        'normal_min': '42', 'normal_max': '42', 'direction_hint': 'more_invalid_on_targets'}
    assert operands['r15']['direction_hint'] == 'higher_on_targets'
    assert operands['o61']['direction_hint'] == ('higher_on_targets' if cwe else 'lower_on_targets')
    assert operands['o61']['target_min'] == str(1 << 63 if cwe else -(1 << 63))
    for private in ('8835212096', '/private/', '0xabcdef', 'c' * 64, 'function:', 'clamp'):
        assert private not in json.dumps(hints)


def test_corpus_separation_reaches_late_target_outside_inline_window(tmp_path, monkeypatch):
    context = observation_context(tmp_path, monkeypatch, late_hit=True)
    dataset = context.dataset
    target, normal = dataset.cases()
    rows = [{**(target if i == 299 else normal), 'id': f'function:{i}',
             'source': {'case_id': i, 'run': '/private/source-run'}} for i in reversed(range(300))]
    # A small second domain gets its full quota; its original-only outcomes
    # cannot count as neutral controls. The remaining places go to functions.
    rows.extend({'domain': 'system', 'id': f'system:{i}', 'capture': None, 'source': {},
                 'observation': {'outcome': 'normal'}, 'input_path': None, 'input_sha256': None}
                for i in range(3))
    raw = b''.join(canonical(row) + b'\n' for row in rows)
    (dataset.root / 'cases.jsonl').write_bytes(raw)
    manifest = dataset.manifest
    manifest['cases']['sha256'] = digest(raw)
    manifest.pop('dataset_id')
    manifest['dataset_id'] = digest(canonical(manifest))
    (dataset.root / 'manifest.json').write_bytes(canonical(manifest))
    projection = prepare_context(load_dataset(dataset.root), run_dir=tmp_path / 'late').projection
    assert not projection['examples']['crash']
    hints = projection['corpus_separation_hints']
    assert (hints['sampled_cases'], hints['sampled_targets'], hints['sampled_normals']) == (256, 1, 252)
    slot, = hints['operands']
    assert slot['operand'] == 'o61' and slot['separation_score'] == 1.0
    assert slot['target_min'] == str(-(1 << 63)) and slot['target_max'] == '0'


def test_bound_slot_inventory_and_distinguishing_benign_example(tmp_path, monkeypatch):
    context = observation_context(tmp_path, monkeypatch)
    inventory = context.projection['observation_slots']
    assert len(inventory) == 64
    assert inventory[61]['label'] == 'captured_length'
    assert inventory[61]['width'] == 8 and inventory[61]['signed'] is True
    assert inventory[62]['capture_non_ok_observed'] is True
    assert inventory[61]['capture_non_ok_observed'] is False
    assert 'label' not in inventory[0] and 'label' not in inventory[1]
    assert 'nullable_observed' not in inventory[0]
    assert inventory[0]['anchor'] == {'kind': 'global'}
    assert inventory[0]['deref_offsets'] == []
    public = context.initial_prompt()
    for private in ('/private/', '0xabcdef', '0xdeadbeef', 'private_report', 'cooccurrence_groups', 'c' * 64):
        assert private not in public
    crash = context.projection['examples']['crash'][0]['observations']
    normal = context.projection['examples']['non_crash'][0]['observations']
    assert crash['hits'][0]['slots']['o61']['value'] == '-9223372036854775808'
    assert normal['hits'][0]['slots']['o61'] == {'status': 0, 'valid': True, 'value': '0'}
    assert normal['hits'][0]['slots']['o62'] == {'status': 2, 'valid': False, 'value': None}
    assert len(normal['hits'][0]['slots']) <= 17
    assert 'o63' not in normal['hits'][0]['slots']
    contrast = normal['same_register_contrast']
    assert contrast['basis'] == 'actual_same_register_capture'
    assert contrast['case_id'] == 'function:0' and contrast['differing_slots'] == ['o61']
    assert contrast['slots']['o61']['value'] == '-9223372036854775808'
    detail = query(context, 'get_case', case_id='function:1')
    assert detail['ok'] and detail['states']['items'][0]['observations']['o61']['value'] == '0'
    assert 'o63' not in detail['states']['items'][0]['observations']
    filtered = query(context, 'list_cases', filters={'baseline_outcome': 'normal'})
    assert filtered['ok'] and not filtered['crash']
    assert 'o61' in filtered['non_crash'][0]['observations']['hits'][0]['slots']


def test_cwe_observation_pages_bound_clamps_and_preserve_exact_hit_detail(tmp_path, monkeypatch):
    stack = bytes(range(256)) * 96
    zeros = [(0, 0)] * 256
    sparse = zeros.copy()
    sparse[137] = ((1 << 64) - 2, (1 << 64) - 1)
    dense = [(i, i + 5) for i in range(256)]
    context = observation_context(tmp_path, monkeypatch, clamps=[sparse, dense, zeros, sparse], stack=stack)
    args = {'case_id': 'function:0', 'include_all_obs': True}
    result = query(context, 'get_case', **args)
    assert result['ok'] and 'stack' not in result and len(canonical(result)) < 16384
    assert 'clamp_index' in result['capture_view'] and 'stack_offset' in result['capture_view']
    a, b, c = result['states']['items']
    for state in (a, b, c):
        assert len(state['observations']) == 64 and state['stack_bytes'] == len(stack)
        assert 'stack' not in state
    assert a['clamps'] == {'total': 256, 'zero_pairs': 255, 'omitted_nonzero': 0, 'items': [
        {'index': 137, 'begin': '18446744073709551614', 'end': '18446744073709551615'}]}
    assert b['clamps']['omitted_nonzero'] == 248
    assert [pair['index'] for pair in b['clamps']['items']] == list(range(255, 247, -1))
    assert c['clamps']['zero_pairs'] == 256 and not c['clamps']['items']

    exact = {**args, 'state_id': b['state_id'], 'clamp_index': 3}
    raw = query(context, 'get_case', **exact)
    assert raw['ok'] and 'stack' not in raw and raw['state']['hit_index'] == 1
    assert raw['clamps']['items'] == [{'index': i, 'begin': str(i), 'end': str(i + 5)} for i in range(3, 19)]
    cursor = raw['clamps']['next_cursor']
    more = query(context, 'get_case', **exact, cursor=cursor)
    assert more['clamps']['items'][0] == {'index': 19, 'begin': '19', 'end': '24'}
    for change in ({'clamp_index': 4}, {'state_id': a['state_id']}, {'include_all_obs': False}):
        wrong = query(context, 'get_case', **{**exact, **change}, cursor=cursor)
        assert wrong['ok'] and wrong['clamps']['offset'] == change.get('clamp_index', 3)
    raw_zero = query(context, 'get_case', **args, state_id=c['state_id'], clamp_index=255)
    assert raw_zero['clamps']['items'] == [{'index': 255, 'begin': '0', 'end': '0'}]
    assert 'next_cursor' not in raw_zero['clamps']

    stack_args = {**args, 'state_id': a['state_id'], 'stack_offset': len(stack) - 517}
    page = query(context, 'get_case', **stack_args)['stack']
    assert page['hex'] == stack[-517:-5].hex() and page['total_bytes'] == len(stack)
    tail = query(context, 'get_case', **stack_args, cursor=page['next_cursor'])['stack']
    assert tail == {'byte_offset': len(stack) - 5, 'hex': stack[-5:].hex(), 'total_bytes': len(stack)}
    restarted = query(context, 'get_case', **stack_args, cursor=cursor)
    assert restarted['ok'] and restarted['stack']['byte_offset'] == len(stack) - 517
    restarted = query(context, 'get_case', **args, state_id=a['state_id'], cursor=page['next_cursor'])
    assert restarted['ok'] and restarted['stack']['byte_offset'] == 0
    for invalid in ({'clamp_index': 1}, {'stack_offset': 0}, {'state_id': a['state_id'], 'clamp_index': 256},
                    {**stack_args, 'clamp_index': 0}, {**stack_args, 'stack_offset': len(stack)}):
        assert query(context, 'get_case', **{**args, **invalid})['error']['code'] == 'invalid_arguments'


def test_full_observation_pages_preserve_i64_and_cursor_scope(tmp_path, monkeypatch):
    context = observation_context(tmp_path, monkeypatch)
    first = query(context, 'get_case', case_id='function:1', include_all_obs=True)
    assert first['ok']
    states = first['states']['items']
    assert all(len(state['observations']) == 64 for state in states)
    assert states[0]['observations']['o63']['value'] == '9223372036854775807'
    cursor = first['states']['next_cursor']
    restarted = query(context, 'get_case', case_id='function:1', cursor=cursor)
    assert restarted['ok'] and restarted['states']['offset'] == 0
    next_page = query(context, 'get_case', case_id='function:1', include_all_obs=True, cursor=cursor)
    assert next_page['ok'] and next_page['states']['items'][0]['hit_index'] == 3
    selected = query(context, 'get_case', case_id='function:1', include_all_obs=True,
                     state_id=states[0]['state_id'])
    assert len(selected['state']['observations']) == 64
    assert selected['state']['observations']['o62']['value'] is None
    for wrong in (1, 'true', None):
        assert query(context, 'get_case', case_id='function:1', include_all_obs=wrong)['error']['code'] == 'invalid_arguments'


def test_direct_hit_and_tail_pages_are_bounded_and_query_bound(tmp_path, monkeypatch):
    context = observation_context(tmp_path, monkeypatch, late_hit=True)
    direct = query(context, 'get_case', case_id='function:0', hit_index=3, include_all_obs=True)
    assert direct['ok'] and [item['hit_index'] for item in direct['states']['items']] == [3]
    assert direct['states']['items'][0]['observations']['o61']['value'] == '-9223372036854775808'
    tail = query(context, 'get_case', case_id='function:0', tail=True)
    assert tail['ok'] and [item['hit_index'] for item in tail['states']['items']] == [1, 2, 3]
    assert 'next_cursor' not in tail['states']
    first = query(context, 'get_case', case_id='function:0', hit_index=0, include_all_obs=True)
    cursor = first['states']['next_cursor']
    for changes in ({'include_all_obs': False}, {'hit_index': 1}, {'tail': True}):
        args = {'case_id': 'function:0', 'hit_index': 0, 'include_all_obs': True, 'cursor': cursor, **changes}
        if 'tail' in changes:
            args.pop('hit_index')
        result = query(context, 'get_case', **args)
        assert result['ok']
        assert result['states']['offset'] == (1 if changes.get('tail') else changes.get('hit_index', 0))
    direct_false = query(context, 'get_case', case_id='function:0', hit_index=3, tail=False, include_all_obs=True)
    assert direct_false['ok'] and direct_false['states'] == direct['states']
    state_false = query(context, 'get_case', case_id='function:0',
                        state_id=direct['states']['items'][0]['state_id'], tail=False)
    assert state_false['ok'] and state_false['state']['hit_index'] == 3
    for args in ({'hit_index': -1}, {'hit_index': 4}, {'hit_index': 2147483648},
                 {'hit_index': True}, {'tail': 1}, {'hit_index': 0, 'tail': True},
                 {'state_id': direct['states']['items'][0]['state_id'], 'tail': True}):
        assert query(context, 'get_case', case_id='function:0', **args)['error']['code'] == 'invalid_arguments'
    continuation = query(context, 'get_case', case_id='function:0', hit_index=0, tail=False,
                         include_all_obs=True, cursor=cursor)
    assert continuation['ok'] and continuation['states']['items'][0]['hit_index'] == 3
    for after in (101, -1):
        assert query(context, 'get_function_analysis', procedure_id='procedure:0x1000', view='instructions',
                     window={'address': '0x1000', 'after': after})['error']['code'] == 'invalid_arguments'


def test_repeated_incumbent_warns_without_weakening_execution_policy(context, monkeypatch):
    from taosc_llm import evaluation
    evaluate = evaluation.evaluate_dataset
    calls = []

    def observed(*args, **kwargs):
        calls.append(kwargs['execute'])
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(evaluation, 'evaluate_dataset', observed)
    offline = query(context, 'evaluate_predicate', predicate='0')
    first = query(context, 'test_candidate', predicate='0')
    repeated = query(context, 'test_candidate', predicate=' 0 ')
    rechecked = query(context, 'evaluate_predicate', predicate=' 0 ')
    assert offline['ok'] and first['ok'] and repeated['ok'] and calls == [False, True, True, False]
    assert 'host_evaluated' not in offline
    assert rechecked['host_evaluated'] is True and rechecked['mode'] == 'offline'
    assert rechecked['result_id'] == offline['result_id'] != first['result_id']
    assert 'warning' not in first
    assert 'get_candidate_result' in repeated['warning'] and 'authenticated' in repeated['warning']
    assert 'retained function replay runs again' in repeated['warning']
    assert query(context, 'get_candidate_result', result_id=first['result_id'])['ok']


def test_contrasting_late_hit_is_not_hidden_by_example_hit_cap(tmp_path, monkeypatch):
    context = observation_context(tmp_path, monkeypatch, late_hit=True)
    normal = context.projection['examples']['non_crash'][0]['observations']
    assert [hit['hit_index'] for hit in normal['hits']] == [0, 3]
    assert normal['same_register_contrast']['hit_index'] == 3
    assert normal['same_register_contrast']['slots']['o61']['value'] == '-9223372036854775808'


def test_same_register_contrast_requires_all_registers_equal(tmp_path, monkeypatch):
    context = observation_context(tmp_path, monkeypatch, differing_register=True)
    for group in context.projection['examples'].values():
        for example in group:
            assert 'same_register_contrast' not in example['observations']
    # Slot variation remains useful without claiming register equality.
    assert 'o61' in context.projection['examples']['non_crash'][0]['observations']['hits'][0]['slots']


@pytest.mark.parametrize('name', ['evaluate_predicate', 'test_candidate'])
def test_model_operations_and_final_proposal_enforce_plan_slots(tmp_path, monkeypatch, name):
    context = observation_context(tmp_path, monkeypatch)
    for expression in ('o64 == 0', '0 && valid(o64)', '0 && o64'):
        assert query(context, name, predicate=expression)['error']['code'] == 'invalid_predicate'
        with pytest.raises(ValueError):
            context.validate_proposal(proposal(context, predicate=expression))
    valid = 'valid(o63) && o63 > 0'
    assert context.validate_proposal(proposal(context, predicate=valid))['predicate'] == valid
    offline = query(context, 'evaluate_predicate', predicate='valid(o62) && o62 == 0')
    assert offline['ok'] and offline['mode'] == 'offline'
    assert offline['admission']['predicate_traps'] == 0
    assert query(context, 'evaluate_predicate', predicate='o62 == 0')['admission']['predicate_traps'] == 2


def test_zero_slots_reject_observation_candidates_and_preserve_register_view(context):
    assert context.projection['observation_slots'] == []
    for expression in ('o0 == 0', '0 && valid(o0)'):
        assert query(context, 'evaluate_predicate', predicate=expression)['error']['code'] == 'invalid_predicate'
        with pytest.raises(ValueError):
            context.validate_proposal(proposal(context, predicate=expression))
    detail = query(context, 'get_case', case_id='function:0', include_all_obs=True)
    assert detail['ok'] and detail['states']['items'][0]['registers']['rax'] == '-3'
    assert 'observations' not in detail['states']['items'][0]
    assert 'observation_view' not in detail


def test_actual_failure_witnesses_include_late_slots_without_private_metadata(tmp_path, monkeypatch):
    from taosc_llm.cases import case_records
    from taosc_llm.presentation import sample_cases
    context = observation_context(tmp_path, monkeypatch)
    result = query(context, 'evaluate_predicate', predicate='0')
    assert result['ok'] and result['mode'] == 'offline'
    witness = result['missed_target_crashes']['examples'][0]
    assert witness['observations']['basis'] == 'candidate_capture'
    assert witness['observations']['hits'][0]['slots']['o61']['value'] == '-9223372036854775808'
    records = case_records(context.dataset)
    assert sample_cases(context.dataset, records) == sample_cases(context.dataset, list(reversed(records)))
    public = json.dumps(query(context, 'get_candidate_result', result_id=result['result_id']))
    assert '/private/' not in public and '0xabcdef' not in public
    result_id = record_result(context, {'predicate': '0', 'cases': [{
        'case_id': 'function:1', 'status': 'not_rejected',
        'outcome': {'outcome': 'normal'}, 'capture': None, 'branches': None}]})
    unavailable = query(context, 'get_case', case_id='function:1', result_id=result_id, include_all_obs=True)
    assert unavailable['ok'] and 'states' not in unavailable
    examples = query(context, 'list_cases', result_id=result_id)['non_crash']
    assert examples and 'observations' not in examples[0]


def test_poc_slot_example_uses_comparable_population_ranking(tmp_path, monkeypatch):
    from taosc_llm.cases import case_records
    from taosc_llm.presentation import poc_example
    context = observation_context(tmp_path, monkeypatch)
    case = context.dataset.case('function:0')
    captured = case['capture']
    private = {'case': case, 'subject': {'program': 'fixture', 'args': ['@@']},
               'original': {'outcome': captured['outcome']},
               'neutral': {'capture': captured, 'outcome': captured['outcome'],
                           'descriptor': 'p0', 'status': 'reject_same_crash'}}
    example = poc_example(context.dataset, private, records=case_records(context.dataset))
    assert example['observations']['basis'] == 'neutral_capture'
    assert example['observations']['hits'][0]['slots']['o61']['value'] == '-9223372036854775808'


@pytest.mark.parametrize('family,expression', [
    ('ERM generic', '0 && valid(o0)'),
    ('ERM CWE-805', 'valid(o0) && (1 * s->rax < i->end - i->begin)'),
])
def test_both_model_family_operations_reject_unbound_validity(tmp_path, family, expression):
    context = prepare_context(make_dataset(tmp_path / 'dataset', patch_format=family))
    for name in ('evaluate_predicate', 'test_candidate'):
        assert query(context, name, predicate=expression)['error']['code'] == 'invalid_predicate'
    with pytest.raises(ValueError):
        context.validate_proposal(proposal(context, predicate=expression))
