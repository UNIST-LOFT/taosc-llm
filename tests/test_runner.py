"""Public runner admission, evidence ownership and immutable resume boundaries."""

import json
import socket
import sys
import tempfile
from pathlib import Path

import pytest

from binradar import binradar_taosc_predicates as predicates
from taosc_llm.runner import _directory_lock, main


def _warm_response(dataset_id, *, skipped=(), functions=0):
    cases = []
    for i in range(3):
        row = {'case_id': f'system:{i}', 'domain': 'system', 'status': 'not_rejected'}
        if i in skipped:
            row.update(status='unavailable', reason='warm-timeout', source='unavailable',
                       report={'original_baseline': {'outcome': 'target_crash'}})
        cases.append(row)
    return {'dataset_id': dataset_id, 'status': 'not_rejected', 'verified': False, 'predicate': None,
            'cases': cases, 'warm_budget': {'timeout_seconds': 7200, 'elapsed_seconds': 1,
            'completed_cases': len(cases) - len(skipped), 'unstarted_cases': len(skipped),
            'timed_out': bool(skipped), 'poc_case_id': 'system:0', 'function_cases': functions,
            'unstarted_by_outcome': {'target_crash': len(skipped)} if skipped else {}}}


@pytest.fixture
def child_contract(tmp_path, monkeypatch):
    from taosc_llm import runner
    warm = {**_warm_response('fixture'), "status": "reject_same_crash",
            "quality": {"status": "rejected"}, "summary": {"reject_same_crash": 1}}
    synthesis = {"schema_version": 1, "engine": "taosc-llm-no-llm",
                 "termination": "evidence-unavailable", "predicate": None, "coverage": "partial",
                 "publication_status": "unavailable", "verified": False,
                 "binradar_verification": "not_run", "score": {"target_failures": ["system:0"]},
                 "population": {"unresolved": ["system:0"]}}
    contract = {"warm": warm, "synthesis": synthesis, "warm_code": 0, "synthesis_code": 0}
    def command(stage):
        payload = contract[stage]
        text = json.dumps(payload) if not isinstance(payload, str) else payload
        return [sys.executable, "-c", f"print({text!r}); raise SystemExit({contract[stage + '_code']})"]
    monkeypatch.setattr(runner, "_preflight", lambda args: None)
    monkeypatch.setattr(runner, "_cli", lambda entry, *args: command("warm"))
    monkeypatch.setattr(runner, "_python", lambda module, *args: command("synthesis"))
    contract["arguments"] = ["--dataset", str(tmp_path / "dataset"), "--output", str(tmp_path / "run")]
    return contract


@pytest.mark.parametrize("mode,outcome", [
    ("no-llm", "bounded-search-exhausted"), ("no-llm", "no-target-cases"), ("no-llm", "wall-time-reached"),
    ("no-llm", "partial-evidence-stalled"), ("no-llm", "objective-stalled"),
    ("manual", "rejected"), ("manual", "abstained"), ("manual", "refinement_exhausted"),
    ("llm", "rejected"), ("llm", "abstained"), ("llm", "refinement_exhausted"),
    ("manual", "reject_predicate_trap"), ("llm", "no_candidate"),
])
def test_runner_records_completed_scoped_outcomes_without_quality_exit(
        tmp_path, capsys, child_contract, mode, outcome):
    result = child_contract["synthesis"]
    if mode != "no-llm":
        result.update(status=outcome, quality={"status": "unproven", "counts": {"other_crash": 1}})
    else:
        result["termination"] = outcome
    arguments = child_contract["arguments"] + ["--mode", mode]
    if mode == "manual":
        arguments += ["--predicate", "rax != 0"]
    elif mode == "llm":
        arguments += ["--provider-env", str(tmp_path / "provider.env")]
    assert main(arguments) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "finished" and record["exit_code"] == 0
    assert record["mode"] == record["options"]["mode"] == mode
    assert record["attempts"][-1]["status"] == "finished"
    assert record["warm"]["status"] == "reject_same_crash"
    assert record["warm"]["quality"]["status"] == "rejected"
    assert record["synthesis"]["score"] == result["score"]
    assert record["synthesis"]["publication_status"] == "unavailable"
    assert record["synthesis"]["verified"] is False
    assert record["synthesis"]["binradar_verification"] == "not_run"
    assert json.loads(Path(record["synthesis_result"]).read_text()) == result
    assert json.loads((tmp_path / "run" / "run.json").read_text()) == record


@pytest.mark.parametrize("stage", ["warm", "synthesis"])
@pytest.mark.parametrize("code,expected,status", [
    (1, 1, "failed"), (2, 1, "failed"), (3, 1, "failed"), (130, 130, "interrupted"),
])
def test_runner_requires_current_child_exit_contract(capsys, child_contract, stage, code, expected, status):
    child_contract[stage + "_code"] = code
    assert main(child_contract["arguments"]) == expected
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == status and record["exit_code"] == expected
    assert record["attempts"][-1]["stages"][-1]["exit_code"] == code
    assert "synthesis" not in record


@pytest.mark.parametrize("stage", ["warm", "synthesis"])
@pytest.mark.parametrize("invalid", ["empty", "malformed", "verified", "nonterminal"])
def test_runner_zero_exit_does_not_establish_scoped_completion(capsys, child_contract, stage, invalid):
    result = child_contract[stage]
    if invalid == "empty":
        child_contract[stage] = {}
    elif invalid == "malformed":
        child_contract[stage] = "not json"
    elif invalid == "verified":
        result["verified"] = True
    elif stage == "warm":
        result["status"] = "infrastructure_error"
    else:
        result["termination"] = "interrupted"
    assert main(child_contract["arguments"]) == 1
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "failed"
    assert "synthesis" not in record


@pytest.mark.parametrize("status", ["prepared", "refining", "infrastructure_error", "cancelled"])
def test_runner_zero_provider_exit_requires_completed_status(tmp_path, capsys, child_contract, status):
    child_contract["synthesis"].update(status=status)
    assert main(child_contract["arguments"] + [
        "--mode", "llm", "--provider-env", str(tmp_path / "provider.env")]) == 1
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "failed"
    assert "synthesis" not in record


@pytest.mark.parametrize("status", ["reject_same_crash", "not_rejected", "unavailable"])
def test_runner_warm_boundary_is_completed_evaluation(capsys, child_contract, status):
    child_contract["warm"]["status"] = status
    assert main(child_contract["arguments"] + ["--stop-after", "warm"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "finished"
    assert record['warm'] == {key: value for key, value in child_contract['warm'].items()
                              if key not in ('dataset_id', 'cases')}
    assert "synthesis" not in record
    assert [stage["name"] for stage in record["attempts"][-1]["stages"]] == ["warm"]


@pytest.mark.parametrize('mode', ['manual', 'no-llm'])
def test_runner_warm_timeout_scopes_search_without_removing_poc(tmp_path, capsys, monkeypatch, mode):
    import os
    from test_poc import prepared
    from taosc_llm.collect_results import RunSpec, collect_run

    monkeypatch.setenv('PYTHONPATH', os.pathsep.join(str(Path(p).absolute()) for p in sys.path if p))
    dataset = prepared(tmp_path / 'dataset', matches=(1, 5, 7))
    root = tmp_path / 'run'
    extra = ['--predicate', 'rax == 0'] if mode == 'manual' else ['--max-evaluations', '1']
    args = ['--dataset', str(dataset.root), '--output', str(root), '--mode', mode, *extra]
    # A sub-tick budget expires before admission. The prepared PoC already
    # contains its own full trace; neither the host nor a provider must run it.
    assert main([*args, '--warm-timeout', '1e-30']) == 0
    record = json.loads(capsys.readouterr().out)
    assert record['warm']['warm_budget']['unstarted_cases'] == 3
    assert record['synthesis_scope']['system_selected'] == 1
    assert record['synthesis_scope']['excluded_by_outcome']['target_crash'] == 2
    assert json.loads((root / 'warm-scope.json').read_text())['selection']['system_ids'] == ['system:1']
    result = json.loads(Path(record['synthesis_result']).read_text())
    assert result['synthesis_scope'] == record['synthesis_scope'] and not result['verified']
    assert len(dataset.cases()) == 3
    collected = collect_run(RunSpec('fixture', root))
    assert collected['synthesis_total_cases'] == collected['warm_unstarted_cases'] == 3
    assert collected['synthesis_selected_cases'] == 1 and collected['warm_excluded_target_crash'] == 2
    if mode == 'manual':
        assert [item['case_id'] for item in result['evaluation']['cases']] == ['system:1']
        assert result['candidate']['synthesis_scope'] == record['synthesis_scope']
    else:
        assert main([*args, '--resume']) == 0
        resumed = json.loads(capsys.readouterr().out)
        assert resumed['synthesis_scope'] == record['synthesis_scope']
        assert [s['name'] for s in resumed['attempts'][-1]['stages']] == ['synthesis']
        (root / 'warm-scope.json').write_text('{}')
        assert main([*args, '--resume']) == 1


def test_runner_unlimited_warm_stop_keeps_every_input(tmp_path, capsys, monkeypatch):
    import os
    from test_poc import prepared
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join(str(Path(p).absolute()) for p in sys.path if p))
    dataset = prepared(tmp_path / 'dataset', matches=(1, 5))
    root = tmp_path / 'run'
    assert main(['--dataset', str(dataset.root), '--output', str(root),
                 '--warm-timeout', '0', '--stop-after', 'warm']) == 0
    record = json.loads(capsys.readouterr().out)
    assert record['warm']['warm_budget']['completed_cases'] == 2
    assert record['synthesis_scope']['excluded_cases'] == 0
    assert not (root / 'warm-scope.json').exists() and not (root / 'result').exists()


def subject(tmp_path, patch_format="ERM generic"):
    directory = tmp_path / "subject"
    workdir = directory / "prepared"
    workdir.mkdir(parents=True)
    (directory / "config.env").write_text("BINARY=fixture\nTEST_CMD=@@\nPOC_INPUT=poc/input\nPOC_DIR=poc\n")
    (directory / "poc").mkdir()
    (directory / "poc/input").write_bytes(b"fixture")
    (workdir / "patch-location").write_text("401000\n")
    (workdir / "patch-destination").write_text("401010\n")
    if patch_format is not None:
        (workdir / "patch-format").write_text(patch_format)
    return directory, workdir


def arguments(directory, workdir, output):
    return ["--subject", str(directory), "--workdir", str(workdir), "--output", str(output)]


@pytest.mark.parametrize("patch_format", ["Single CWE-805", "unknown", "  ERM CWE-119 \n"])
def test_unbound_family_fails_before_dependencies_or_output(tmp_path, monkeypatch, capsys, patch_format):
    directory, workdir = subject(tmp_path, patch_format)
    (workdir / "patch-location").unlink()
    output = tmp_path / "result"
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("TAOSC_LLM_REA", raising=False)
    code = main(arguments(directory, workdir, output))
    assert code == 1
    result = capsys.readouterr()
    assert not result.out and "unsupported or unbound patch-format" in result.err
    assert not output.exists()


@pytest.mark.parametrize("format_kind", ["empty", "missing", "directory", "dangling"])
def test_invalid_workdir_metadata_never_falls_back_or_allocates(tmp_path, capsys, format_kind):
    directory, workdir = subject(tmp_path, None)
    (directory / "patch-format").write_text("ERM generic")
    path = workdir / "patch-format"
    if format_kind == "empty":
        path.write_text(" \n\t")
    elif format_kind == "directory":
        path.mkdir()
    elif format_kind == "dangling":
        path.symlink_to("absent")
    else:
        (directory / "patch-format").unlink()
    output = tmp_path / "result"
    assert main(arguments(directory, workdir, output)) == 1
    assert not output.exists()
    assert "taosc-llm-run:" in capsys.readouterr().err


def test_completed_concrete_reuse_preserves_source_and_needs_no_runtime(tmp_path, monkeypatch, capsys):
    directory, workdir = subject(tmp_path, "Single CWE-805")
    concrete = tmp_path / "concrete"
    concrete.mkdir()
    manifest = concrete / "minimizer.sbsv"
    manifest.write_bytes(b"completed producer evidence\n")
    before = manifest.stat()
    output = tmp_path / "result"
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("TAOSC_LLM_REA", raising=False)
    args = arguments(directory, workdir, output) + [
        "--concrete-only", "--stop-after", "generation", "--concrete-run", str(concrete)]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["sources"]["concrete_run"] == str(concrete)
    assert not result["sources"]["owns_concrete"]
    assert "dataset" not in result and not (output / "dataset").exists()
    assert not (output / "concrete").exists() and not (output / "binradar").exists()
    after = manifest.stat()
    assert (before.st_ino, before.st_mtime_ns, before.st_size) == (after.st_ino, after.st_mtime_ns, after.st_size)
    assert manifest.read_bytes() == b"completed producer evidence\n"
    saved = (output / "run.json").read_bytes()
    assert main(args) == 1
    assert (output / "run.json").read_bytes() == saved


@pytest.mark.parametrize("destination", ["401010", "0"])
def test_reused_mutation_endpoint_and_outputs_are_not_owned(tmp_path, capsys, destination):
    directory, workdir = subject(tmp_path)
    (workdir / "patch-destination").write_text(destination + "\n")
    concrete, mutation = tmp_path / "concrete", tmp_path / "mutation"
    concrete.mkdir()
    mutation.mkdir()
    (concrete / "minimizer.sbsv").write_text("retained evidence")
    (mutation / "binradar.br").write_bytes(b"retained mutations")
    endpoint = mutation / "replay.sock"
    output = tmp_path / "result"
    # No explicit --replay-socket: reuse is offline and must not contact, signal,
    # shut down or unlink this caller-owned endpoint.
    with tempfile.TemporaryDirectory(prefix="runner-peer-", dir="/tmp") as short, socket.socket(socket.AF_UNIX) as external:
        actual = Path(short) / "socket"
        external.bind(str(actual))
        endpoint.symlink_to(actual)
        external.listen()
        before = endpoint.lstat()
        assert main(arguments(directory, workdir, output) + [
            "--concrete-run", str(concrete), "--binradar-run", str(mutation),
            "--stop-after", "generation"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert not result["sources"]["owns_binradar"]
        assert result["replay_socket"] is None
        assert endpoint.lstat().st_ino == before.st_ino
        assert (mutation / "binradar.br").read_bytes() == b"retained mutations"
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(endpoint.resolve()))
            accepted, _ = external.accept()
            accepted.close()


@pytest.mark.parametrize('reuse', [True, False])
def test_warm_overlaps_only_completed_concrete_and_binds_final_scope(tmp_path, monkeypatch, capsys, reuse):
    import os
    from taosc_llm import runner
    from taosc_llm.warm import scoped_dataset
    from test_preparation import mutation_inputs, preparation_inputs

    config, work, concrete = preparation_inputs(tmp_path)
    config.write_text(config.read_text() + 'POC_DIR=.\n')
    mutation = mutation_inputs(tmp_path, work)
    root = tmp_path / 'run'
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join(str(Path(p).absolute()) for p in sys.path if p))
    python = runner._python

    def producer(module, *values):
        if module == 'binradar.binradar_setup':
            # Inert ELF fixture: verify the files in place of a native rebuild.
            return [sys.executable, '-c', 'from pathlib import Path; assert Path("work/fixture.brcached").is_file()']
        if module != 'binradar.cli':
            return python(module, *values)
        output = values[values.index('--output') + 1]
        if '--generate-concrete' in values:
            return [sys.executable, '-c', 'import os,sys; os.rename(*sys.argv[1:])', str(concrete), str(output)]
        # In the reuse case readiness depends on the completed warm report:
        # a serial runner hits the watchdog instead of passing by luck.
        return [sys.executable, '-c', '''
import os, sys, time
from pathlib import Path
from binradar.binradar_replay import ReplayServer
source, output, family, reuse = sys.argv[1:]
os.rename(source, output)
server = ReplayServer(output, family)
try:
    server.start()
    if reuse == 'True':
        warm = Path(output).parent / 'logs/attempt-00000/warm.json'
        while not warm.exists() or not warm.stat().st_size:
            time.sleep(.01)
    server._mutation_ids = [2]
    server._generation_attempt = 2
    server._generation_retained = 1
    server.update_generation(state='ready', retained_mutations=1)
    assert server.shutdown_requested.wait(10)
finally:
    server.close()
''', str(mutation), str(output), predicates.PredicateFamily.GENERIC_ERM.value, str(reuse)]

    monkeypatch.setattr(runner, '_python', producer)
    args = arguments(tmp_path, work, root) + ['--stop-after', 'warm', '--ready-timeout', '5',
                                            '--warm-timeout', '1e-30', '--graceful-timeout', '1']
    if reuse:
        args.extend(('--concrete-run', str(concrete)))
    assert main(args) == 0
    record = json.loads(capsys.readouterr().out)
    stages = {s['name']: s for s in record['attempts'][0]['stages']}
    if reuse:
        assert stages['ready']['started_at'] <= stages['warm']['started_at'] < stages['ready']['ended_at']
        assert max(stages[k]['ended_at'] for k in ('ready', 'warm')) <= stages['dataset']['started_at']
        assert record['warm_dataset_id'] != record['dataset_id']
    else:
        assert 'warm-dataset' not in stages and record['warm_dataset_id'] == record['dataset_id']
        assert stages['concrete']['ended_at'] <= stages['dataset']['started_at'] < stages['warm']['started_at']
    final = scoped_dataset(root / 'dataset', root / 'warm-scope.json', record['warm_scope_sha256'])
    assert final.dataset_id == record['dataset_id'] and record['synthesis_scope']['selected_cases'] == 2
    assert final._warm_scope.poc_case_id == 'system:1' and final._warm_scope.excluded == {'system:0'}
    assert [row['id'] for row in final.cases()] == ['function:2']
    assert 'synthesis' not in stages and not (root / 'binradar/replay.sock').exists()


def test_workdir_has_one_runner_owner_without_lock_file_mutation(tmp_path, capsys):
    directory, workdir = subject(tmp_path)
    concrete = tmp_path / "concrete"
    concrete.mkdir()
    (concrete / "minimizer.sbsv").write_text("retained")
    before = {path.name: path.read_bytes() for path in workdir.iterdir()}
    output = tmp_path / "result"
    with _directory_lock(workdir):
        assert main(arguments(directory, workdir, output) + [
            "--concrete-only", "--stop-after", "generation", "--concrete-run", str(concrete)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert "another runner owns" in result["error"]
    assert {path.name: path.read_bytes() for path in workdir.iterdir()} == before


def test_resume_refuses_uninitialized_search_without_rewriting_run(tmp_path, capsys):
    output = tmp_path / "result"
    output.mkdir()
    record = {"schema_version": 1, "engine": "taosc-llm-run", "mode": "no-llm", "status": "interrupted"}
    summary = output / "run.json"
    summary.write_text(json.dumps(record))
    before = summary.read_bytes()
    assert main(["--output", str(output), "--resume"]) == 1
    assert "search was not initialized" in capsys.readouterr().err
    assert summary.read_bytes() == before
    assert not (output / "logs").exists()


@pytest.mark.parametrize("option,saved,changed", [
    ("--search-policy", "boundaries", "adaptive"), ("--partial-stall-evaluations", "7", "0"),
    ("--objective-stall-evaluations", "7", "0"),
])
def test_resume_refuses_changed_search_options_before_execution(tmp_path, capsys, option, saved, changed):
    from taosc_llm.runner import _options
    from taosc_llm.runner_options import parse_args

    output = tmp_path / "run"
    (output / "result").mkdir(parents=True)
    (output / "result" / "identity.json").write_text("{}")
    saved_args = parse_args(["--dataset", str(tmp_path / "dataset"), option, saved])
    record = {"schema_version": 1, "engine": "taosc-llm-run", "mode": "no-llm",
              "dataset": str(saved_args.dataset), "options": _options(saved_args)}
    summary = output / "run.json"
    summary.write_text(json.dumps(record))
    before = summary.read_bytes()
    assert main(["--output", str(output), "--resume", option, changed]) == 1
    assert f"resume must preserve {option}" in capsys.readouterr().err
    assert summary.read_bytes() == before
    assert not (output / "logs").exists()


@pytest.mark.parametrize("field,value", [
    ("patch-location", "0"), ("patch-destination", "-1"),
    ("patch-destination", "10000000000000000"), ("patch-destination", "not-an-address"),
])
def test_invalid_address_fails_before_generation_or_output(tmp_path, capsys, field, value):
    directory, workdir = subject(tmp_path)
    (workdir / field).write_text(value)
    before = {path.name: path.read_bytes() for path in workdir.iterdir()}
    output = tmp_path / "result"
    assert main(arguments(directory, workdir, output)) == 1
    assert field in capsys.readouterr().err
    assert not output.exists()
    assert {path.name: path.read_bytes() for path in workdir.iterdir()} == before


def test_invalid_native_timeout_fails_before_generation(tmp_path, capsys):
    directory, workdir = subject(tmp_path)
    config = directory / "config.env"
    config.write_text(config.read_text() + "BINRADAR_QEMU_EXEC_TIMEOUT=nan\n")
    output = tmp_path / "result"
    assert main(arguments(directory, workdir, output)) == 1
    assert "BINRADAR_QEMU_EXEC_TIMEOUT" in capsys.readouterr().err
    assert not output.exists()


def test_invalid_provider_configuration_is_private_and_early(tmp_path, capsys):
    directory, workdir = subject(tmp_path)
    provider = tmp_path / "provider.env"
    secret = "private-fixture-secret-never-log"
    provider.write_text(f"OPENAI_API_KEY={secret}\nOPENAI_BASE_URL=http://unsafe.example/v1\nOPENAI_MODEL=x\n")
    output = tmp_path / "result"
    assert main(arguments(directory, workdir, output) + [
        "--mode", "llm", "--provider-env", str(provider)]) == 1
    diagnostic = capsys.readouterr()
    assert secret not in diagnostic.out + diagnostic.err
    assert "base_url" in diagnostic.err
    assert not output.exists()


def test_missing_sdk_fails_before_producers(tmp_path, monkeypatch, capsys):
    directory, workdir = subject(tmp_path)
    provider = tmp_path / "provider.env"
    provider.write_text("OPENAI_API_KEY=fixture-secret\nOPENAI_BASE_URL=https://ollama.com/v1\n"
                        "OPENAI_MODEL=fixture-model:1214\n")
    monkeypatch.delenv("TAOSC_LLM_PI_SDK_ROOT", raising=False)
    output = tmp_path / "result"
    assert main(arguments(directory, workdir, output) + [
        "--mode", "llm", "--provider-env", str(provider)]) == 1
    assert "--pi-sdk-root" in capsys.readouterr().err
    assert not output.exists()


def test_missing_external_replay_fails_before_output(tmp_path, capsys):
    directory, workdir = subject(tmp_path)
    concrete, mutation = tmp_path / "concrete", tmp_path / "mutation"
    concrete.mkdir()
    mutation.mkdir()
    (concrete / "minimizer.sbsv").write_text("retained")
    (mutation / "binradar.br").write_bytes(b"retained")
    output = tmp_path / "result"
    assert main(arguments(directory, workdir, output) + [
        "--concrete-run", str(concrete), "--binradar-run", str(mutation),
        "--replay-socket", str(mutation / "replay.sock"), "--stop-after", "generation"]) == 1
    assert "replay" in capsys.readouterr().err
    assert not output.exists()


def test_invalid_manual_predicate_fails_before_producers(tmp_path, capsys):
    directory, workdir = subject(tmp_path)
    output = tmp_path / "result"
    assert main(arguments(directory, workdir, output) + ["--mode", "manual", "--predicate", "rax ==="]) == 1
    assert not output.exists()
    assert "taosc-llm-run:" in capsys.readouterr().err


@pytest.fixture
def selected_contract(tmp_path, monkeypatch):
    """Real supervisor children; native verification and selector auth are unit boundaries."""
    import hashlib
    from taosc_llm import runner

    directory, workdir = subject(tmp_path, "Single CWE-617")
    (workdir / "config.env").write_bytes((directory / "config.env").read_bytes())
    (workdir / "fixture.orig").write_bytes(b"original fixture")
    (workdir / "fixture.brpatched").write_bytes(b"selected fixed fixture")
    (workdir / "fixture.brcached").write_bytes(b"selected cached fixture")
    source = "rax == 0"
    predicates.write_runtime_predicates(workdir / "brpatches.sbsv", predicates.PredicateFamily.GENERIC_ERM,
        [predicates.PredicateRecord(1, 1, source, predicates.predicate_to_branch_patch_str(source))])
    (workdir / "poc").mkdir()
    (workdir / "poc/input").write_bytes(b"fixture")
    (workdir / "trace").mkdir()
    (workdir / "trace/malloc.calls").write_bytes(b"allocator call fixture")
    (workdir / "trace/malloc.returns").write_bytes(b"allocator return fixture")
    (workdir / "evaluation.json").write_text(json.dumps({
        "schema_version": 2, "acceptance_policy": "target-normal-v2", "status": "accepted",
        "observations": [{"id": 1, "scope": "target", "status": "repaired",
                          "candidate": {"outcome": "normal", "branches": [1]}},
                         {"id": 2, "scope": "other-crash", "status": "unavailable",
                          "reason": "timeout", "candidate": None}],
    }))
    concrete = workdir / "out" / "br-gen-con"
    concrete.mkdir(parents=True)
    (concrete / "minimizer.sbsv").write_text("fresh selected-site evidence")
    (workdir / "out" / "private-cache").write_text("must not copy")
    (workdir / "trials").mkdir()
    (workdir / "trials" / "diagnostic").write_text("must not copy")
    def reference(path):
        return {"path": str(path.relative_to(workdir)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    artifacts = {str(path.relative_to(workdir)): reference(path)
                 for path in workdir.rglob("*") if path.is_file()
                 and path.relative_to(workdir).parts[0] not in ("out", "trials")}
    selection = {"schema_version": 5, "kind": "single-first-selection", "status": "selected",
                 "normal_controls": 0,
                 "acceptance_policy": "target-normal-v2",
                 "selection": "single", "binary": "fixture", "patch_format": "Single CWE-617",
                 "source": {"configuration": {"subject": str(directory), "artifact": {
                     "path": "config.env", "sha256": hashlib.sha256((directory / "config.env").read_bytes()).hexdigest()}}},
                 "patch_location": "0x401000", "patch_destination": "0x401010",
                 "concrete_run": "out/br-gen-con", "artifacts": artifacts,
                 "evaluation": reference(workdir / "evaluation.json"), "verified": False,
                 "binradar_verification": "not_run"}
    selection["publication"] = {"kind": "single-patch", "status": "published",
                                "artifact": reference(workdir / "fixture.brpatched"),
                                "patch_format": selection["patch_format"],
                                "patch_location": selection["patch_location"],
                                "patch_destination": selection["patch_destination"],
                                "verified": False, "binradar_verification": "not_run"}
    (workdir / "patch-selection.json").write_text(json.dumps(selection))
    contract = {"selection": selection, "workdir": workdir, "subject": directory,
                "outcome": "verified", "calls": [], "authentications": 0}
    def authenticate(path):
        assert path == workdir
        contract["authentications"] += 1
        record = json.loads((path / "patch-selection.json").read_text())
        for item in record["artifacts"].values():
            if hashlib.sha256((path / item["path"]).read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError("selected artifact checksum mismatch")
        return record
    monkeypatch.setattr(runner, "load_patch_selection", authenticate)
    def forbidden(*args, **kwargs):
        pytest.fail("selected Single must bypass ERM/provider/REA preparation")
    contract.update(prepare=runner.Experiment.prepare, synthesize=runner.Experiment.synthesize,
                    python=runner._python, preflight=runner._provider_preflight)
    monkeypatch.setattr(runner, "_provider_preflight", forbidden)
    monkeypatch.setattr(runner.Experiment, "prepare", forbidden)
    monkeypatch.setattr(runner.Experiment, "synthesize", forbidden)
    monkeypatch.setattr(runner, "_cli", forbidden)
    def command(module, *values):
        contract["calls"].append((module, tuple(map(str, values))))
        values = list(map(str, values))
        private = Path(values[values.index("-w") + 1])
        assert not (private / "out").exists() and not (private / "trials").exists()
        assert (private / "fixture.orig").read_bytes() == b"original fixture"
        assert (private / "poc/input").read_bytes() == b"fixture"
        for suffix in ("calls", "returns"):
            assert (private / "trace" / f"malloc.{suffix}").read_bytes() == (
                workdir / "trace" / f"malloc.{suffix}").read_bytes()
        if module == "binradar.binradar_setup":
            total = 0 if contract["outcome"] == "setup-rejected" else 1
            passed = "false" if total == 0 else "true"
            text = ("from pathlib import Path; "
                    f"p=Path({str(private)!r}); assert Path.cwd()==p; "
                    f"(p/'binradar.env').write_text('TOTAL_PATCHES={total}\\n'); "
                    f"(p/'filter.sbsv').write_text('[filter] [res] [id 1] [pass {passed}] [new-id {1 if total else -1}]\\n')")
            if contract["outcome"] == "changed-artifact":
                text += "; (p/'fixture.brpatched').write_bytes(b'changed')"
        else:
            assert module == "binradar.cli" and "--generate-binradar" not in values
            assert "--timeout" in values
            output = Path(values[values.index("--output") + 1])
            verdict = "rejected" if contract["outcome"] == "rejected" else "verified"
            coverage = "partial" if contract["outcome"] == "partial" else "complete"
            final = (f"[final] [verifier] [patch 1] [res {verdict}]\n"
                     f"[final] [binradar] [patch 1] [res {verdict}] [reason none] [iter -1]\n"
                     f"[final] [coverage] [binradar-coverage {coverage}] [collection-complete true] "
                     f"[fault-reference-valid {'false' if contract['outcome'] == 'no-reference' else 'true'}]\n"
                     "[final] [done] [prefix run] [id 0] [remaining_patches [1]] "
                     "[binradar_remaining_patches [1]] [issues false] [failed-phases none] "
                     f"[wall-time-reached {'true' if contract['outcome'] == 'cutoff' else 'false'}]\n")
            if contract.get("incomplete_final") or contract["outcome"] == "incomplete-final":
                final = final.split("[final] [done]", 1)[0]
            text = (f"from pathlib import Path; assert Path.cwd()==Path({str(private)!r}); "
                    f"p=Path({str(output)!r}); p.mkdir(); ")
            if contract["outcome"] != "missing-final":
                text += f"(p/'final.sbsv').write_text({final!r}); "
                if contract["outcome"] in ("verified", "no-concrete"):
                    from binradar import binradar_evidence as evidence
                    count = int(contract["outcome"] == "verified")
                    path = private / "verifier.br"
                    evidence.write_verifier(path, [evidence.VerifierPatchResult(1, True, count, count, {})])
                    text += f"Path({str(path)!r}).rename(p/'verifier.br'); "
            if contract.get("hold_stage") != module:
                text += f"raise SystemExit({1 if contract['outcome'] == 'failed' else 0})"
        if contract.get("hold_stage") == module:
            text = text.rstrip("; ") + "; import os, time; "
            if contract.get("signal") is not None:
                import os
                text += f"os.kill({os.getpid()}, {contract['signal']}); "
            text += "time.sleep(60)"
        return [sys.executable, "-c", text]
    monkeypatch.setattr(runner, "_python", command)
    return contract


@pytest.mark.parametrize("mode", ["no-llm", "manual", "llm"])
def test_selected_single_all_modes_verify_without_model_or_erm_requirements(
        tmp_path, capsys, selected_contract, mode):
    contract = selected_contract
    workdir = contract["workdir"]
    before = {str(path.relative_to(workdir)): path.read_bytes()
              for path in workdir.rglob("*") if path.is_file()}
    output = tmp_path / "run"
    assert main(arguments(contract["subject"], workdir, output) + ["--mode", mode]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["verified"] is True and result["binradar_verification"] == "verified"
    assert result["verification"]["final_observed"] is True
    assert result["publication"] == contract["selection"]["publication"]
    assert result["sources"]["concrete_run"] == str(workdir / "out/br-gen-con")
    assert "dataset" not in result and "synthesis" not in result and "warm" not in result
    assert not (output / "cache").exists() and not (output / "binradar").exists()
    assert len(contract["calls"]) == 2
    assert before == {str(path.relative_to(workdir)): path.read_bytes()
                      for path in workdir.rglob("*") if path.is_file()}


@pytest.mark.parametrize("outcome,code,status,final", [
    ("rejected", 0, "rejected", True), ("setup-rejected", 0, "rejected", False),
    ("partial", 0, "unavailable", True), ("no-reference", 0, "unavailable", True),
    ("cutoff", 0, "unavailable", True), ("no-concrete", 0, "unavailable", True),
    ("failed", 1, "failed", True), ("missing-final", 1, "failed", False),
    ("incomplete-final", 1, "failed", True), ("changed-artifact", 1, "failed", False),
])
def test_selected_single_retains_publication_without_fabricating_verification(
        tmp_path, capsys, selected_contract, outcome, code, status, final):
    contract = selected_contract
    contract["outcome"] = outcome
    assert main(arguments(contract["subject"], contract["workdir"], tmp_path / "run")) == code
    result = json.loads(capsys.readouterr().out)
    assert result["verified"] is False and result["binradar_verification"] == status
    assert result["verification"]["final_observed"] is final
    assert result["publication"] == contract["selection"]["publication"]
    assert result["publication_status"] == "published"
    assert result["status"] == ("finished" if code == 0 else "failed")


@pytest.mark.parametrize("phase,final_kind", [
    ("setup", None), ("verification", None),
    ("verification", "partial"), ("verification", "complete"),
])
@pytest.mark.parametrize("stop", ["timeout", "sigint", "sigterm"])
def test_selected_single_supervisory_stops_finish_verification_and_keep_actual_final(
        tmp_path, capsys, selected_contract, phase, final_kind, stop):
    import hashlib
    import signal

    contract = selected_contract
    contract["hold_stage"] = "binradar.binradar_setup" if phase == "setup" else "binradar.cli"
    contract["outcome"] = {None: "missing-final", "partial": "partial", "complete": "verified"}[final_kind]
    contract["incomplete_final"] = final_kind == "partial"
    if stop != "timeout":
        contract["signal"] = signal.SIGINT if stop == "sigint" else signal.SIGTERM
    code = 124 if stop == "timeout" else 128 + contract["signal"]
    lifecycle = "timed-out" if stop == "timeout" else "interrupted"
    output = tmp_path / "run"
    assert main(arguments(contract["subject"], contract["workdir"], output) + [
        "--stage-timeout", "1", "--graceful-timeout", "0.1"]) == code
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == lifecycle and result["exit_code"] == code
    assert result["verified"] is False and result["binradar_verification"] == "failed"
    verification = result["verification"]
    assert verification["status"] == "failed"
    assert verification["final_observed"] is (final_kind is not None)
    assert result["publication"] == contract["selection"]["publication"]
    assert result["publication_status"] == "published"
    assert result["attempts"][-1]["status"] == lifecycle
    assert result["attempts"][-1]["stages"][-1]["status"] == lifecycle
    if final_kind is not None:
        final = Path(verification["final_result"])
        assert verification["final_sha256"] == hashlib.sha256(final.read_bytes()).hexdigest()
        assert verification["verifier"] == verification["binradar"] == "verified"
        assert verification["coverage"]["binradar-coverage"] == final_kind
        assert ("[final] [done]" in final.read_text()) is (final_kind == "complete")
    else:
        assert "final_result" not in verification and "verifier" not in verification
    assert json.loads((output / "run.json").read_text()) == result


@pytest.fixture
def mutation_selection(selected_contract, monkeypatch):
    """Admit through the real lightweight loader; only the native child is substituted."""
    import hashlib
    from binradar.patch_selection import load_patch_selection
    from taosc_llm import runner

    contract = selected_contract
    work, marker = contract['workdir'], contract['selection']
    env = (work / 'config.env').read_text() + 'PATCH_LOC=0x401000\n'
    files = {'fixture.brpatched.json': '{}', 'fixture.brpatched.e9map.json': 'map',
             'fixture.brpatched.brobs.json': 'binding', 'original-evidence.json': '{}',
             'generate-concrete.env': env, 'binradar.env': env + 'BINRADAR_PATCH_KIND=taosc-specialized\n'
             'TOTAL_PATCHES=1\nFILTER_TOTAL_PATCHES=1\n'}
    for name, text in files.items():
        (work / name).write_text(text)
        marker['artifacts'][name] = {'path': name, 'sha256': hashlib.sha256(text.encode()).hexdigest()}
    concrete = {'path': str(work / 'out/br-gen-con'), 'original_sha256': marker['artifacts']['fixture.orig']['sha256']}
    marker.update(concrete=concrete, concrete_run=concrete['path'], source_concrete=concrete,
                  target={'poc': marker['artifacts']['poc/input']}, trials=[])
    (work / 'patch-selection.json').write_text(json.dumps(marker))
    monkeypatch.setattr(runner, 'load_patch_selection', load_patch_selection)
    return contract


@pytest.mark.parametrize('missing_side', ['none', 'original', 'candidate'])
@pytest.mark.parametrize('collection_complete', ['true', 'false'])
@pytest.mark.parametrize('outcome,reason', [
    ('not_rejected', 'exhausted'), ('not_rejected', 'wall-time-reached'),
    ('not_rejected', 'representative-budget-reached'), ('not_rejected', 'failure-limit'),
    ('rejected', 'exhausted'), ('rejected', 'wall-time-reached'),
    ('rejected', 'representative-budget-reached'), ('rejected', 'failure-limit'),
    ('missing', 'exhausted'), ('failed', 'exhausted'),
])
def test_single_mutation_runs_selected_candidate_without_setup_or_final(
        tmp_path, capsys, monkeypatch, mutation_selection, outcome, reason, collection_complete, missing_side):
    from io import BytesIO
    from binradar import binradar_evidence as evidence
    from taosc_llm import runner

    work = mutation_selection['workdir']
    source = (work / 'patch-selection.json').read_bytes()
    stream = BytesIO()
    evidence._write_header(stream, evidence.EvidenceKind.BINRADAR)

    def group(patch, crash, missing=False):
        return (evidence.BINRADAR_GROUP_STRUCT.pack(
            patch, 2 if crash else 1, int(missing), int(crash),
            0x401000 if crash else 0, int(not missing), 1)
            + (bytes([11, 0]) if crash else bytes())
            + (b'' if missing else bytes([patch])) + bytes([patch]))

    frames = [(1, [group(0, True)]), (2, [group(0, True), group(1, outcome == 'rejected')])]
    if missing_side != 'none':
        frames.append((3, [group(0, False, missing_side == 'original'),
                           group(1, False, missing_side == 'candidate')]))
    for attempt, groups in frames:
        evidence._write_frame(stream, evidence.RecordType.BINRADAR_ITERATION,
                              evidence.BINRADAR_ITERATION_STRUCT.pack(attempt, len(groups)) + b''.join(groups), flags=1)
    mutations = len(frames) - 1
    remaining = int(reason != 'exhausted')
    progress = (f'[binradar] [stop] [prefix run] [id 0] [reason {reason}] [collection-complete {collection_complete}] '
                f'[attempt {len(frames)}] [remaining {remaining}] [committed {len(frames)}] [discarded 0] '
                f'[representative-runs {1 + 2 * mutations}] [representative-runs-partial false] '
                f'[planned {mutations + remaining}] [attempted {len(frames)}] [mutation-attempted {mutations}] '
                f'[mutation-discarded 0] [mutation-committed {mutations}] [mutation-pending 0] [queued {remaining}]\\n')

    def command(module, *values):
        assert module == 'binradar.cli'
        return [sys.executable, '-c', f'''
from pathlib import Path
import sys
args = sys.argv[1:]
assert args[args.index('--run-single-phase') + 1] == 'binradar'
assert '--generate-binradar' not in args and '--replay-server' not in args
assert args[args.index('--timeout') + 1] == '12'
assert args[args.index('--forkserver-child-timeout') + 1] == '3'
assert args[args.index('--binradar-representative-budget') + 1] == '20'
assert Path('fixture.brpatched').read_bytes() == b'selected fixed fixture'
assert Path('fixture.brpatched.e9map.json').read_text() == 'map'
assert Path('fixture.brpatched.brobs.json').read_text() == 'binding'
assert Path('poc/input').read_bytes() == b'fixture'
assert not Path('fixture.brcached').exists() and not Path('out').exists()
output = Path(args[args.index('--output') + 1])
output.mkdir()
(output / 'progress.sbsv').write_text({progress!r})
if {outcome != 'missing'}:
    (output / 'binradar.br').write_bytes({stream.getvalue()!r})
raise SystemExit({int(outcome == 'failed')})
''', *map(str, values)]

    monkeypatch.setattr(runner, '_python', command)
    code = main(['--mode', 'single', '--workdir', str(work), '--generation-timeout', '12',
                 '--forkserver-child-timeout', '3', '--binradar-representative-budget', '20'])
    record = json.loads(capsys.readouterr().out)
    failed = outcome in ('missing', 'failed')
    assert code == int(failed), record.get('error')
    assert record['binradar_verification'] == ('failed' if failed else outcome)
    verification = record['verification']
    assert verification['status'] == record['binradar_verification'] and verification['kind'] == 'mutation'
    assert record['verified'] is verification['final_observed'] is False
    assert record['sources']['owns_binradar'] and not record['sources']['owns_concrete']
    assert record['publication'] == mutation_selection['selection']['publication']
    assert not (Path(verification['run_directory']) / 'final.sbsv').exists()
    assert (work / 'patch-selection.json').read_bytes() == source
    if not failed:
        assert verification['coverage']['observed'] == 1
        assert verification['coverage']['stop-reason'] == reason
        assert verification['coverage']['collection-complete'] == collection_complete
        assert verification['coverage']['binradar-coverage'] == (
            'partial' if remaining or collection_complete == 'false' or missing_side != 'none' else 'complete')
        assert verification['coverage']['mutation-committed'] == mutations
        assert verification['coverage']['patch0-no-observation'] == int(missing_side == 'original')
        assert verification['coverage']['candidate-no-observation'] == int(missing_side == 'candidate')
        assert verification['iteration'] == (2 if outcome == 'rejected' else None)


@pytest.mark.parametrize('name', ['fixture.brpatched', 'fixture.orig', 'poc/input', 'binradar.env',
                                  'fixture.brpatched.e9map.json', 'fixture.brpatched.brobs.json'])
def test_single_mutation_refuses_drift_before_execution(mutation_selection, capsys, name):
    work = mutation_selection['workdir']
    (work / name).write_bytes(b'changed')
    assert main(['--workdir', str(work), '--mode', 'single']) == 1
    result = json.loads(capsys.readouterr().out)
    assert 'checksum mismatch' in result['error'] and name in result['error']
    assert result['verified'] is False and not mutation_selection['calls']


def test_single_mutation_rejects_erm_instead_of_entering_synthesis(selected_contract, tmp_path, capsys):
    work = selected_contract['workdir']
    marker = selected_contract['selection']
    marker.update(selection='erm', patch_format='ERM generic')
    (work / 'patch-selection.json').write_text(json.dumps(marker))
    output = tmp_path / 'output'
    assert main(['--mode', 'single', '--workdir', str(work), '--output', str(output)]) == 1
    assert 'requires a selected Single' in capsys.readouterr().err and not output.exists()


def test_selected_single_resume_reauthenticates_and_uses_fresh_scratch(
        tmp_path, capsys, selected_contract):
    contract = selected_contract
    output = tmp_path / "run"
    assert main(arguments(contract["subject"], contract["workdir"], output)) == 0
    first = json.loads(capsys.readouterr().out)
    assert main(["--output", str(output), "--resume"]) == 0
    resumed = json.loads(capsys.readouterr().out)
    assert len(resumed["attempts"]) == 2 and contract["authentications"] == 4
    assert resumed["verification"]["workdir"] != first["verification"]["workdir"]
    before = (output / "run.json").read_bytes()
    (contract["workdir"] / "fixture.brpatched").write_bytes(b"tampered")
    assert main(["--output", str(output), "--resume"]) == 1
    assert "checksum mismatch" in capsys.readouterr().err
    assert (output / "run.json").read_bytes() == before


def test_selected_single_authentication_refusal_precedes_output(
        tmp_path, capsys, monkeypatch, selected_contract):
    from taosc_llm import runner

    def refuse(workdir):
        assert workdir == selected_contract["workdir"]
        raise ValueError("fresh selection required")
    monkeypatch.setattr(runner, "load_patch_selection", refuse)
    output = tmp_path / "run"
    assert main(arguments(selected_contract["subject"], selected_contract["workdir"], output)) == 1
    assert "fresh selection required" in capsys.readouterr().err
    assert not output.exists() and not selected_contract["calls"]


def test_selected_concrete_handoff_refuses_explicit_other_source(
        tmp_path, capsys, selected_contract):
    contract = selected_contract
    output = tmp_path / "run"
    assert main(arguments(contract["subject"], contract["workdir"], output) + [
        "--concrete-run", str(tmp_path / "old-concrete")]) == 1
    assert "contradicts" in capsys.readouterr().err
    assert not output.exists() and not contract["calls"]


@pytest.mark.parametrize("stop", ["generation", "dataset"])
@pytest.mark.parametrize("reuse_mutation", [False, True])
@pytest.mark.parametrize("mode", ["no-llm", "manual"])
def test_selected_erm_preserves_selection_and_uses_authenticated_private_inputs(
        tmp_path, capsys, monkeypatch, selected_contract, stop, reuse_mutation, mode):
    contract = selected_contract
    workdir = contract["workdir"]
    selection = contract["selection"]
    selection.update(selection="erm", patch_format="ERM generic")
    (workdir / "patch-format").write_text("ERM generic")
    import hashlib
    selection["artifacts"]["patch-format"]["sha256"] = hashlib.sha256(b"ERM generic").hexdigest()
    selection.pop("publication")
    (workdir / "patch-selection.json").write_text(json.dumps(selection))
    from taosc_llm import runner
    monkeypatch.setattr(runner.Experiment, "prepare", contract["prepare"])
    # Invoking outside the subject must not substitute cwd/config.env for the
    # authenticated selection's configuration, PoC, or native preparation cwd.
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)
    monkeypatch.setattr(runner, "_python", lambda module, *args: [module, *map(str, args)])
    monkeypatch.setattr(runner, "_cli", lambda entry, *args: [entry, *map(str, args)])
    stages = []
    def stage(experiment, name, command, **kwargs):
        stages.append(name)
        private = Path(experiment.record["preparation_workdir"])
        assert private != workdir and private.is_relative_to(experiment.log)
        assert kwargs["cwd"] == private
        assert not (private / "out").exists() and not (private / "trials").exists()
        assert (private / "config.env").read_bytes() == (workdir / "config.env").read_bytes()
        assert (private / "poc/input").read_bytes() == b"fixture"
        if name == "prepare-cached":
            assert command == ["binradar.binradar_setup", "--generate-binradar",
                               "-c", str(private), "-w", str(private)]
            (private / "fixture.brcached").write_bytes(b"rebuilt cached fixture")
            predicates.write_runtime_predicates(private / "brpatches.sbsv", predicates.PredicateFamily.GENERIC_ERM, [])
        else:
            assert name == "dataset" and command[0] == "setup_main"
            if mode == "no-llm":
                assert command[command.index("--analysis-provider") + 1] == "none"
                assert "--rea" not in command
            else:
                assert command[command.index("--rea") + 1] == sys.executable
            assert command[command.index("--config") + 1] == str(private / "config.env")
            assert command[command.index("--workdir") + 1] == str(private)
            assert command[command.index("--concrete-run") + 1] == str(workdir / "out/br-gen-con")
            if reuse_mutation:
                assert command[command.index("--binradar-run") + 1] == str(mutation)
                assert (private / "fixture.brcached").read_bytes() == b"selected cached fixture"
            Path(command[command.index("--output") + 1]).mkdir()
        return 0
    monkeypatch.setattr(runner.Experiment, "stage", stage)
    extra = ["--concrete-only"]
    if reuse_mutation:
        mutation = tmp_path / "mutation"
        mutation.mkdir()
        (mutation / "binradar.br").write_bytes(b"committed mutation fixture")
        extra = ["--binradar-run", str(mutation)]
    before = {str(path.relative_to(workdir)): path.read_bytes()
              for path in workdir.rglob("*") if path.is_file()}
    rea = sys.executable
    if mode == "no-llm":
        rea = "/unavailable/rea"
        monkeypatch.setenv("TAOSC_LLM_REA", rea)
        def forbidden_rea(*args):
            pytest.fail("no-LLM preparation must not resolve or install REA")
        monkeypatch.setattr(runner.Experiment, "resolve_rea", forbidden_rea)
    else:
        extra.extend(("--predicate", "1"))
    assert main(["--workdir", str(workdir), "--output", str(tmp_path / "run"),
                 "--mode", mode, "--rea", rea, "--stop-after", stop, *extra]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["sources"]["concrete_run"] == str(workdir / "out/br-gen-con")
    assert result["sources"]["owns_concrete"] is False
    assert result["patch_selection"]["selection"] == "erm"
    assert stages == ([] if stop == "generation" else
                      ["dataset"] if reuse_mutation else ["prepare-cached", "dataset"])
    assert before == {str(path.relative_to(workdir)): path.read_bytes()
                      for path in workdir.rglob("*") if path.is_file()}
    other = tmp_path / "other-run"
    assert main(arguments(contract["subject"], workdir, other) + [
        "--concrete-only", "--stop-after", "generation",
        "--concrete-run", str(tmp_path / "old-site")]) == 1
    assert "contradicts" in capsys.readouterr().err and not other.exists()


@pytest.mark.parametrize("defect", [None, "empty", "partial-empty", "corpus", "original", "site", "diagnostic", "unbound", "symlink"])
def test_external_observations_bind_selected_erm_before_cache_build(
        tmp_path, monkeypatch, capsys, selected_contract, defect):
    from taosc_llm import runner
    from taosc_llm.dataset import sha256

    work = selected_contract["workdir"]
    selected = selected_contract["selection"]
    selected.update(selection="erm", patch_format="ERM generic")
    selected.pop("publication")
    (work / "patch-format").write_text("ERM generic")
    selected["artifacts"]["patch-format"]["sha256"] = sha256(work / "patch-format")
    original = sha256(work / "fixture.orig")
    producer = sha256(work / selected["concrete_run"] / "minimizer.sbsv")
    selected["concrete"] = {"original_sha256": original, "minimizer_sha256": producer, "identity": {"sha256": "a" * 64}}
    (work / "patch-selection.json").write_text(json.dumps(selected))
    # Imported plans must not parse or apply current planning-only settings.
    with (selected_contract["subject"] / "config.env").open("a") as stream:
        stream.write("BINRADAR_OBS_MAX_EVENTS=invalid-unused-setting\n")
    monkeypatch.setattr(runner.Experiment, "prepare", selected_contract["prepare"])
    plan = {"schema_version": 1, "analysis_status": "ok", "patch_location": selected["patch_location"],
            "artifact_orig_sha256": original, "concrete_source": {"minimizer_sha256": producer, "identity_sha256": "a" * 64},
            "slots": [{"kind": "reg", "id": 0, "root": {"kind": "reg", "reg": "rdx"}, "width": 8, "signed": True}]}
    if defect == "corpus":
        plan["concrete_source"]["minimizer_sha256"] = "f" * 64
    elif defect == "unbound":
        del plan["concrete_source"]
    elif defect == "site":
        plan["patch_location"] = "0x401005"
    elif defect == "original":
        plan["artifact_orig_sha256"] = "f" * 64
    elif defect in ("empty", "partial-empty", "diagnostic"):
        plan.update(slots=[], analysis_status="no_contrastive_pairs" if defect == "diagnostic" else "no_additional_separating_slot")
        if defect == "partial-empty":
            plan.update(analysis_completeness="partial", discovery_complete=False, unresolved_origins=[])
    source, output = tmp_path / "custom.plan", tmp_path / "result"
    source.write_text(json.dumps(plan))
    if defect == "symlink":
        link = tmp_path / "linked.plan"
        link.symlink_to(source)
        source = link
    # Stop this unit at the expensive build; assert on the actual admitted bytes,
    # not a fabricated capture, runtime sidecar or repair outcome.
    def at_build(experiment, name, *args, **kwargs):
        assert name == "prepare-cached"
        assert (Path(experiment.record["preparation_workdir"]) / "observation-plan.json").read_bytes() == source.read_bytes()
        raise runner.StageFailure("captured build input")
    monkeypatch.setattr(runner.Experiment, "stage", at_build)
    monkeypatch.setattr(runner, "_python", lambda *args: list(args))
    assert main(["--workdir", str(work), "--output", str(output), "--observation-plan", str(source),
                 "--stop-after", "generation"]) == 1
    if defect in (None, "empty", "partial-empty"):
        record = json.loads(capsys.readouterr().out)
        assert record["error"] == "captured build input"
        assert record["observation_plan"]["binding"]["count"] == len(plan["slots"])
        assert record["observation_plan"]["file_sha256"] == sha256(source)
        assert record["observation_plan"]["source"] == "supplied"
        assert "config" not in record["observation_plan"]
    else:
        assert not output.exists()
    assert not (work / "observation-plan.json").exists()


@pytest.fixture
def observation_contract(tmp_path, monkeypatch, selected_contract):
    """Real planner subprocess boundary; no native analysis or runtime evidence."""
    from taosc_llm import runner
    from taosc_llm.dataset import sha256

    contract = selected_contract
    work = contract["workdir"]
    selected = contract["selection"]
    selected.update(selection="erm", patch_format="ERM generic", target={"fault_addr": 0x401020})
    selected.pop("publication")
    (work / "patch-format").write_text("ERM generic")
    selected["artifacts"]["patch-format"]["sha256"] = sha256(work / "patch-format")
    selected["concrete"] = {"original_sha256": sha256(work / "fixture.orig"),
                            "minimizer_sha256": sha256(work / selected["concrete_run"] / "minimizer.sbsv"),
                            "identity": {"sha256": "a" * 64}}
    (work / "patch-selection.json").write_text(json.dumps(selected))
    contract.update(planner_code=0, planner_status="no_contrastive_pairs", planner_payload=None)
    monkeypatch.setattr(runner.Experiment, "prepare", contract["prepare"])

    def command(module, *values):
        assert module == "binradar.plan_observations"
        values = list(map(str, values))
        contract["calls"].append((module, values))
        output = Path(values[values.index("--output-dir") + 1])
        source = output / "observation-plan.json"
        plan = {"schema_version": 1, "analysis_status": contract["planner_status"], "slots": [],
                'collection': {'status': 'complete', 'cases': []},
                "patch_location": selected["patch_location"], "artifact_orig_sha256": selected["concrete"]["original_sha256"],
                "fault_reference": values[values.index("--fault-reference") + 1],
                "concrete_source": {"minimizer_sha256": selected["concrete"]["minimizer_sha256"],
                                    "identity_sha256": "a" * 64}}
        payload = contract["planner_payload"] or json.dumps(plan)
        summary = {"analysis_status": plan["analysis_status"], "slots": 0, "plan": str(source)}
        script = ("from pathlib import Path; "
                  f"p=Path({str(source)!r}); p.parent.mkdir(); p.write_text({payload!r}); "
                  f"print({json.dumps(summary)!r}); raise SystemExit({contract['planner_code']})")
        return [sys.executable, "-c", script]

    monkeypatch.setattr(runner, "_python", command)
    return contract


@pytest.mark.parametrize("extra,timeout,fault", [
    ([], 1800, 0x401020),
    (["--observation-timeout", "180.5", "--observation-fault-reference", "0x401030"], 180.5, 0x401030),
])
def test_generated_observation_forwarding_preserves_selected_oracle(
        tmp_path, capsys, observation_contract, extra, timeout, fault):
    contract = observation_contract
    work, output = contract["workdir"], tmp_path / "plan-run"
    before = (work / "patch-selection.json").read_bytes()
    assert main(["--workdir", str(work), "--stop-after", "observations", "--output", str(output), *extra]) == 0
    record = json.loads(capsys.readouterr().out)
    command = contract["calls"][0][1]
    assert float(command[command.index("--timeout") + 1]) == timeout
    assert command[command.index("--fault-reference") + 1] == hex(fault)
    assert command[command.index("--concrete-run") + 1] == str(work / contract["selection"]["concrete_run"])
    assert command[command.index("--patch-location") + 1] == contract["selection"]["patch_location"]
    assert command[command.index("--config") + 1] == str(contract["subject"] / "config.env")
    plan = record["observation_plan"]
    assert plan["config"] == str(contract["subject"] / "config.env")
    assert plan["timeout"] == timeout and plan["fault_reference"] == hex(fault)
    assert plan["analysis_status"] == "no_contrastive_pairs" and plan["slots"] == 0
    assert json.loads(Path(plan["path"]).read_text())["fault_reference"] == hex(fault)
    assert record["patch_selection"]["target"]["fault_addr"] == 0x401020
    assert (work / "patch-selection.json").read_bytes() == before
    assert not (work / "observation-plan.json").exists() and "dataset" not in record


def test_generated_successful_observation_receipt_keeps_source_kind(
        tmp_path, monkeypatch, capsys, observation_contract):
    from taosc_llm import runner

    contract = observation_contract
    contract['planner_status'] = 'no_additional_separating_slot'
    stage = runner.Experiment.stage

    def stop_at_build(experiment, name, *args, **kwargs):
        if name == 'prepare-cached':
            raise runner.StageFailure('captured admitted observation plan')
        return stage(experiment, name, *args, **kwargs)

    command = runner._python
    monkeypatch.setattr(runner, '_python', lambda module, *values:
        command(module, *values) if module == 'binradar.plan_observations' else [module])
    monkeypatch.setattr(runner.Experiment, 'stage', stop_at_build)
    output = tmp_path / 'generated-run'
    assert main(['--workdir', str(contract['workdir']), '--plan-observations',
                 '--stop-after', 'generation', '--output', str(output)]) == 1
    record = json.loads(capsys.readouterr().out)
    assert record['error'] == 'captured admitted observation plan'
    plan = record['observation_plan']
    assert plan['source'] == 'generated'
    assert plan['diagnostic_source'] == str(output / 'observation-analysis/observation-plan.json')
    assert plan['path'] == str(output / 'observation-analysis/admitted-observation-plan.json')
    assert plan['k0_fallback'] is False and plan['binding']['count'] == 0


@pytest.mark.parametrize("subject_option", [None, "--subject", "--subject="])
def test_generated_observations_use_current_subject_config_as_literal_argv(
        tmp_path, monkeypatch, capsys, observation_contract, subject_option):
    c = observation_contract
    work = c["workdir"]
    authoritative = tmp_path / "authoritative subject with spaces"
    authoritative.mkdir()
    config = authoritative / "config.env"
    config.write_bytes((c["subject"] / "config.env").read_bytes())
    c["selection"]["source"]["configuration"]["subject"] = str(authoritative)
    (work / "patch-selection.json").write_text(json.dumps(c["selection"]))
    # Update only the live subject configuration after selection; its copied
    # config and recorded identity deliberately retain the earlier settings.
    with config.open("a") as stream:
        stream.write("BINRADAR_OBS_MAX_EVENTS=4000000\nBINRADAR_OBS_MAX_OBJECTS=131072\n")
    extra = []
    if subject_option is not None:
        override = tmp_path / "explicit subject with spaces"
        override.mkdir()
        config = override / "config.env"
        config.write_text("BINRADAR_OBS_MAX_EVENTS=6000000\n")
        extra = ([subject_option, str(override)] if subject_option == "--subject"
                 else [subject_option + str(override)])
    unrelated = tmp_path / "unrelated cwd"
    unrelated.mkdir()
    (unrelated / "config.env").write_text("BINRADAR_OBS_MAX_EVENTS=1\n")
    monkeypatch.chdir(unrelated)
    before = {path.relative_to(work): path.read_bytes() for path in work.rglob("*") if path.is_file()}
    expected = config.read_bytes()
    output = tmp_path / "planning output with spaces"
    assert main(["--workdir", str(work), "--output", str(output),
                 "--stop-after", "observations", *extra]) == 0
    record = json.loads(capsys.readouterr().out)
    assert len(c["calls"]) == 1
    command = c["calls"][0][1]
    assert command.count("--config") == 1
    assert command[command.index("--config") + 1] == str(config)
    assert Path(command[command.index("--config") + 1]).read_bytes() == expected
    assert record["observation_plan"]["config"] == str(config)
    assert (Path(record["preparation_workdir"]) / "config.env").read_bytes() != expected
    assert before == {path.relative_to(work): path.read_bytes() for path in work.rglob("*") if path.is_file()}
    assert config.read_bytes() == expected


@pytest.mark.parametrize("configuration", [None, {}, {"subject": "relative subject"}])
def test_generated_observations_refuse_missing_authoritative_subject_without_cwd_fallback(
        tmp_path, capsys, observation_contract, configuration):
    c = observation_contract
    c["selection"]["source"]["configuration"] = configuration
    (c["workdir"] / "patch-selection.json").write_text(json.dumps(c["selection"]))
    assert main(["--workdir", str(c["workdir"]), "--output", str(tmp_path / "run"),
                 "--stop-after", "observations"]) == 1
    record = json.loads(capsys.readouterr().out)
    assert "absolute source configuration subject" in record["error"]
    assert not c["calls"] and not record["attempts"][-1]["stages"]
    assert not Path(record["observation_plan"]["path"]).exists()


@pytest.fixture
def paired_contract(tmp_path, monkeypatch, observation_contract):
    """Real guardians, status-only replay service and bridge. No native or model execution."""
    import os
    from taosc_llm import dataset, runner

    contract = observation_contract
    selected = contract["selection"]
    work = contract["workdir"]
    concrete = selected["concrete"]
    plan = tmp_path / "admitted.json"
    plan.write_text(json.dumps({
        "schema_version": 1, "analysis_status": "no_additional_separating_slot", "slots": [],
        "patch_location": selected["patch_location"], "artifact_orig_sha256": concrete["original_sha256"],
        "concrete_source": {"identity_sha256": concrete["identity"]["sha256"],
                            "minimizer_sha256": concrete["minimizer_sha256"]},
    }))
    provider = tmp_path / "private-provider.env"
    provider.write_text("OPENAI_API_KEY=fixture-only\nOPENAI_BASE_URL=http://unsafe.example/v1\nOPENAI_MODEL=x\n")
    contract.update(plan=plan, defect=None, arguments=[
        "--mode", "paired", "--workdir", str(work), "--observation-plan", str(plan),
        "--provider-env", str(provider), "--rea", sys.executable, "--pi-sdk-root", str(tmp_path / "sdk"),
        "--session-feedback", "--max-evaluations", "3", "--max-rounds", "2", "--ready-timeout", "5",
        "--stage-timeout", "5", "--graceful-timeout", "2"])
    monkeypatch.setattr(runner.Experiment, "synthesize", contract["synthesize"])
    monkeypatch.setattr(runner, "_provider_preflight", lambda args: contract["calls"].append(("preflight", args.provider_env)))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(str(Path(p).absolute()) for p in sys.path if p))

    from contextlib import nullcontext
    from taosc_llm import evaluation

    class Frozen(dataset.PreparedDataset):
        # The fixture has no native runtime, but real system/PoC bindings.
        def validation(self):
            return nullcontext(self)

        read_validation = validation

        def execution_environment(self):
            return {'BINARY': 'fixture', 'TEST_CMD': '@@'}

        def observation_binding(self):
            return self.manifest['observation']

    system = [{'id': f'system:{i}', 'domain': 'system', 'input_sha256': str(i), 'capture': None}
              for i in range(3)]

    def inputs(workdir):
        copied = Path(workdir) / 'observation-plan.json'
        return {'binary': 'fixture', 'patch_format': 'ERM generic', 'patch': {'location': 1},
                'observation': runner._selected_observation_plan(copied, selected)['binding'],
                'artifacts': {'observation-plan.json': {'sha256': dataset.sha256(copied)},
                              'poc': {'sha256': '0'}}}

    def cli(entry, *values):
        args = list(map(str, values))
        contract["calls"].append((entry, args))
        if entry == "evaluate_main":
            cache = args[args.index("--cache-dir") + 1]
            setup = next(values for name, values in reversed(contract['calls']) if name == 'setup_main')
            identity = 'snapshot' if Path(setup[setup.index('--output') + 1]).name == 'warm-dataset' else 'neutral'
            view = Frozen(tmp_path, {**inputs(setup[setup.index('--workdir') + 1]), 'dataset_id': identity})
            context = evaluation._concrete_digest(view, evaluation._execution_context(view))
            output = _warm_response(identity, skipped=contract.get('warm_skips', ()))
            output['warm_input_sha256'] = evaluation._warm_input_digest(context, system)
            return [sys.executable, '-c', f'from pathlib import Path; Path({cache!r}).mkdir(); '
                    + contract.get('warm_script', '') + f'print({json.dumps(output)!r})']
        assert entry == "setup_main"
        return [sys.executable, "-c", "from pathlib import Path; import sys; Path(sys.argv[1]).mkdir(); "
                "print('{\"dataset_id\": \"snapshot\"}')", args[args.index("--output") + 1]]

    def frozen(root):
        # Replace only native dataset import. Use real checksummed case rows and
        # the real replay client, including the useful-case inventory check.
        args = next(args for name, args in reversed(contract["calls"]) if name == "setup_main")
        second = "--rea" in args
        identity = 9 if second and contract["defect"] == "changed-corpus" else 2
        case = {"domain": "function", "id": f"function:{identity}",
                "capture": {"timeout_excluded": True, "outcome": {"outcome": "normal"}}}
        path = root / "cases.jsonl"
        rows = [dict(row) for row in system]
        if contract['defect'] == 'changed-input':
            rows[1]['input_sha256'] = 'other'
        if '--binradar-run' in args:
            rows.append(case)
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        manifest = {**inputs(args[args.index('--workdir') + 1]),
                    "dataset_id": "static" if second else "neutral", "analysis": ["view"] if second else [],
                    "sources": {k: args[args.index("--" + k.replace("_", "-")) + 1]
                                if '--' + k.replace('_', '-') in args else None
                                for k in ("binradar_run", "concrete_run")},
                    "cases": {"path": path.name, "sha256": dataset.sha256(path)}}
        if second and "replacement" in contract:
            link = Path(manifest["sources"]["binradar_run"]) / "replay.sock"
            link.unlink()
            link.symlink_to(contract["replacement"])
        return Frozen(root, manifest)

    planner = runner._python

    def command(module, *values):
        if module == "binradar.plan_observations":
            return planner(module, *values)
        args = list(map(str, values))
        contract["calls"].append((module, args))
        if module == "binradar.binradar_setup":
            script = contract.get("cache_setup", "from pathlib import Path; assert Path('observation-plan.json').is_file()")
            return [sys.executable, "-c", script, *args]
        if module == "binradar.cli":
            assert "--generate-binradar" in args and "--replay-server" in args
            return [sys.executable, "-c", '''
import json, sys
from binradar.binradar_replay import ReplayServer
server = ReplayServer(sys.argv[1], sys.argv[2])
try:
    server.start()
    server._mutation_ids = json.loads(sys.argv[3])
    server._generation_attempt = max(server._mutation_ids, default=1)
    server._generation_retained = len(server._mutation_ids)
    server.update_generation(state="ready", retained_mutations=len(server._mutation_ids))
    if not server.shutdown_requested.wait(20):
        raise SystemExit(1)
finally:
    server.close()
''', args[args.index("--output") + 1], predicates.PredicateFamily.GENERIC_ERM.value,
                    json.dumps(contract.get("live_ids", [2]))]
        if module == "taosc_llm.replay":
            if args[0] == 'wait' and 'ready_script' in contract:
                return [sys.executable, '-c', contract['ready_script']]
            return contract["python"](module, *args)
        assert module in ("taosc_llm.no_llm", "taosc_llm")
        mode = "no-llm" if module == "taosc_llm.no_llm" else "llm"
        result = {"verified": False, "binradar_verification": "not_run", "predicate": None}
        if '--warm-scope' in args:
            from taosc_llm.warm import scope_summary
            selection = json.loads(Path(args[args.index('--warm-scope') + 1]).read_text())['selection']
            result['synthesis_scope'] = scope_summary(selection)
        if mode == "no-llm":
            result.update(schema_version=1, engine="taosc-llm-no-llm", termination="evidence-unavailable")
        else:
            result.update(status="abstained")
        if '--replay-socket' not in args:
            assert '--binradar-run' not in next(a for entry, a in reversed(contract['calls']) if entry == 'setup_main')
            return [sys.executable, '-c', f'print({json.dumps(result)!r})']
        script = '''
import os, sys, signal, time
from pathlib import Path
from taosc_llm import replay
endpoint = Path(sys.argv[1])
assert replay.status(endpoint)["state"] == "ready"
Path(sys.argv[2]).mkdir()
if sys.argv[3] == sys.argv[4]:
    raise SystemExit(1)
if sys.argv[4] == "interrupt":
    os.kill(int(sys.argv[5]), signal.SIGTERM)
    time.sleep(15)
if sys.argv[4] == "lost":
    replay.shutdown(endpoint)
    time.sleep(15)
print(sys.argv[6])
'''
        return [sys.executable, "-c", script, args[args.index("--replay-socket") + 1],
                args[args.index("--output") + 1], mode, str(contract["defect"]), str(os.getpid()), json.dumps(result)]

    # Dataset and synthesis flags are appended after the command prefix is
    # built. Exercise the actual final argv of each arm, not a partial prefix.
    launch = runner.Experiment._start

    def start(experiment, name, argv, **kwargs):
        factory, *arguments = argv
        return launch(experiment, name, factory(*arguments), **kwargs)

    monkeypatch.setattr(runner, "_python", lambda *args: [command, *args])
    monkeypatch.setattr(runner, "_cli", lambda *args: [cli, *args])
    monkeypatch.setattr(runner.Experiment, "_start", start)
    monkeypatch.setattr(dataset, "load_dataset", frozen)
    return contract


@pytest.fixture
def cache_preparation(tmp_path, paired_contract):
    """Run actual generation setup, substituting only the native E9 build."""
    from taosc_llm.dataset import sha256

    c = paired_contract
    work = c["workdir"]
    stack = work / "stack-size"
    stack.write_text("0\n")
    c["selection"]["artifacts"][stack.name] = {"path": stack.name, "sha256": sha256(stack)}
    (work / "patch-selection.json").write_text(json.dumps(c["selection"]))
    c["planner_status"] = "no_additional_separating_slot"
    c["cache_setup"] = '''
import json, sys
from pathlib import Path
from binradar import binradar_setup as setup, observation_plan
from taosc_llm.dataset import sha256

def build(work, config, env, family, allocator, *, persist_metadata):
    orig, cached = work / 'fixture.orig', work / 'fixture.brcached'
    observation_plan.prepare_observation_plan(work, orig, int(env['PATCH_LOC'], 16))
    cached.write_bytes(b'newly prepared runtime')
    cached.chmod(0o700)
    (work / 'fixture.brcached.json').write_text('{}')
    (work / 'fixture.brcached.e9map.json').write_text(json.dumps({
        'version': 1, 'artifact-sha256': sha256(cached), 'original-sha256': sha256(orig), 'instructions': []}))
    observation_plan.publish_artifact_observations(cached, orig)
    return setup.E9RuntimeMetadata((), ())

setup.build_cached_binary = build
assert sys.argv[1:] == ['--generate-binradar', '-c', str(Path.cwd()), '-w', str(Path.cwd())]
setup._generate_binradar(Path.cwd(), Path.cwd())
'''
    plan = tmp_path / "plan-run"
    return plan, ["--workdir", str(work), "--output", str(plan), "--stop-after", "preparation"]


@pytest.fixture
def prepared_run(capsys, paired_contract, cache_preparation):
    plan, argv = cache_preparation
    c = paired_contract
    assert main(argv) == 0
    record = json.loads(capsys.readouterr().out)
    assert [name for name, _ in c["calls"]] == ["binradar.plan_observations", "binradar.binradar_setup"]
    assert not record["sources"]["owns_binradar"] and not (plan / "binradar").exists()
    assert (plan / "prepared/manifest.json").is_file()
    assert (plan / "prepared/fixture.brcached").read_bytes() == b"newly prepared runtime"
    assert (plan / "prepared/observation-plan.json").read_bytes() == Path(record["observation_plan"]["path"]).read_bytes()
    assert (c["workdir"] / "fixture.brcached").read_bytes() == b"selected cached fixture"
    c["calls"].clear()
    return plan


@pytest.mark.parametrize("failure", ["raise SystemExit(1)", "Path('fixture.brcached.brobs.json').unlink()",
                                     "Path('generate-binradar.env').write_text('BINARY=wrong')"])
def test_failed_or_incomplete_setup_keeps_plan_but_never_publishes(
        capsys, paired_contract, cache_preparation, failure):
    plan, argv = cache_preparation
    paired_contract["cache_setup"] += failure
    assert main(argv) == 1
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "failed" and not (plan / "prepared").exists()
    assert (plan / "observation-analysis/observation-plan.json").is_file()
    assert [name for name, _ in paired_contract["calls"]] == ["binradar.plan_observations", "binradar.binradar_setup"]


def test_prepared_run_supplies_private_copies_to_independent_and_paired_producers(
        tmp_path, capsys, paired_contract, prepared_run):
    c = paired_contract
    frozen = prepared_run / "prepared"
    before = {path.relative_to(frozen): path.read_bytes() for path in frozen.rglob("*") if path.is_file()}
    # A consumer reuses frozen settings even after the subject has changed.
    with (c["subject"] / "config.env").open("a") as stream:
        stream.write("BINRADAR_OBS_MAX_EVENTS=invalid-unused-setting\n")
    manifest_digest = json.loads((prepared_run / "run.json").read_text())["prepared_manifest_sha256"]
    for mode in ("no-llm", "llm", "paired"):
        root = tmp_path / mode
        extra = [] if mode == "no-llm" else ["--provider-env", str(tmp_path / "private-provider.env"),
                                             "--rea", sys.executable]
        with _directory_lock(c["workdir"], shared=True):
            assert main(["--workdir", str(c["workdir"]), "--mode", mode, "--output", str(root),
                         "--prepared-run", str(prepared_run), "--mount-namespace", "--ready-timeout", "5", *extra]) == 0
        record = json.loads(capsys.readouterr().out)
        assert record["options"]["mount_namespace"] is True
        assert [name for name, args in c["calls"] if isinstance(args, list) and "--mount-namespace" in args] == ["binradar.cli"]
        assert record["observation_plan"]["source"] == "prepared"
        assert "config" not in record["observation_plan"]
        assert record["prepared_manifest_sha256"] == manifest_digest
        names = [name for name, _ in c["calls"]]
        assert "binradar.plan_observations" not in names and "binradar.binradar_setup" not in names
        assert names.count("binradar.cli") == 1 and names.count("preflight") == int(mode != "no-llm")
        assert names.count('setup_main') == (3 if mode == 'paired' else 2)
        assert names.count('evaluate_main') == 1
        assert record['warm_dataset_id'] == 'snapshot'
        assert record['synthesis_scope']['function_cases'] == 1
        assert not (root / 'warm-dataset').exists()
        private = Path(record["preparation_workdir"])
        assert private.is_relative_to(root) and record["sources"]["binradar_run"] == str(root / "binradar")
        for name, args in c["calls"]:
            if name in ("binradar.cli", "setup_main"):
                flag = "-w" if name == "binradar.cli" else "--workdir"
                assert args[args.index(flag) + 1] == str(private)
        for name in ("config.env", "fixture.brcached", "generate-binradar.env", "brpatches.sbsv", "observation-plan.json"):
            assert (private / name).read_bytes() == before[Path(name)]
            assert not (private / name).samefile(frozen / name)
        c["calls"].clear()
    assert before == {path.relative_to(frozen): path.read_bytes() for path in frozen.rglob("*") if path.is_file()}


@pytest.mark.parametrize("defect", ["manifest.json", "fixture.brcached", "generate-binradar.env", "symlink",
                                    "plan", "selection", "build"])
def test_invalid_prepared_run_never_replans_rebuilds_or_starts_a_producer(
        tmp_path, monkeypatch, paired_contract, prepared_run, defect):
    c = paired_contract
    frozen = prepared_run / "prepared"
    if defect == "build":
        from binradar import paths
        replacement = tmp_path / paths.BRPATCH_CACHED_SOURCE.name
        replacement.write_bytes(b"new runtime implementation")
        monkeypatch.setattr(paths, "BRPATCH_CACHED_SOURCE", replacement)
    elif defect == "selection":
        # Still authenticated, with identical plan inputs but a different selected target.
        c["selection"]["target"]["fault_addr"] += 1
        (c["workdir"] / "patch-selection.json").write_text(json.dumps(c["selection"]))
    elif defect == "plan":
        # A valid K=0 plan with the same runtime binding is not the frozen plan.
        with (frozen / "observation-plan.json").open("a") as stream:
            stream.write("\n")
    elif defect == "symlink":
        path = frozen / "brpatches.sbsv"
        path.symlink_to(path.rename(tmp_path / path.name))
    elif defect == "manifest.json":
        (frozen / defect).unlink()
    else:
        with (frozen / defect).open("ab") as stream:
            stream.write(b"changed")
    assert main(["--workdir", str(c["workdir"]), "--prepared-run", str(prepared_run),
                 "--output", str(tmp_path / "consumer"), "--stop-after", "generation"]) == 1
    assert not c["calls"]


def test_selected_erm_readers_coexist_but_exclude_writers_and_lock_their_own_output(
        tmp_path, monkeypatch, observation_contract):
    import fcntl
    import os
    from taosc_llm import runner

    work, output = observation_contract["workdir"], tmp_path / "plan-run"
    planner = runner._python

    def concurrent_reader(*args):
        # Independent open descriptions contend even in one process. Probe during
        # execution, not after the wrapped runner has already released its locks.
        with pytest.raises(ValueError, match="another runner owns"), _directory_lock(work):
            pytest.fail("writer acquired selected ERM while the runner was reading it")
        reader = os.open(work, os.O_RDONLY | os.O_DIRECTORY)
        other = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(reader, fcntl.LOCK_SH | fcntl.LOCK_NB)
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_SH | fcntl.LOCK_NB)
        finally:
            os.close(reader)
            os.close(other)
        return planner(*args)

    monkeypatch.setattr(runner, "_python", concurrent_reader)
    assert main(["--workdir", str(work), "--output", str(output), "--stop-after", "observations"]) == 0


@pytest.mark.parametrize("live_ids,coverage", [([2], 1), ([2, 3], 1), ([3], 0), ([], 0)])
def test_paired_runner_shares_live_producer_not_search_or_model_state(
        tmp_path, capsys, paired_contract, live_ids, coverage):
    from taosc_llm.collect_results import collect_run, discover_runs

    c = paired_contract
    c["live_ids"] = live_ids
    assert main(c["arguments"] + ["--run-prefix", "post-patch-paired",
                                  "--objective-stall-evaluations", "2"]) == 0
    pair = json.loads(capsys.readouterr().out)
    names = [name for name, _ in c["calls"]]
    assert names.count('binradar.cli') == 1 and names.count('evaluate_main') == 1
    assert names.index('evaluate_main') < names.index('taosc_llm.no_llm')
    snapshot = next(args for name, args in c['calls'] if name == 'setup_main')
    assert '--binradar-run' not in snapshot and '--rea' not in snapshot
    assert snapshot[snapshot.index('--analysis-provider') + 1] == 'none'
    warm, = [args for name, args in c['calls'] if name == 'evaluate_main']
    assert float(warm[warm.index('--timeout') + 1]) == 7200
    assert warm[warm.index('--dataset') + 1] == snapshot[snapshot.index('--output') + 1]
    shared = Path(warm[warm.index('--cache-dir') + 1])
    assert names.index('taosc_llm.no_llm') < names.index('taosc_llm')
    assert c["authentications"] == 2 and pair["sources"]["owns_binradar"]
    assert not Path(pair["replay_socket"]).exists() and pair["verified"] is False
    assert pair["paired_evidence"]["retained_mutations"] == coverage
    inventory = tmp_path / "subjects.list"
    inventory.write_text(c["subject"].name + "\n")
    for mode in ('no-llm', 'llm'):
        prefix = "post-patch-paired-" + mode
        spec, = discover_runs(inventory, workdir=c["workdir"].name, run_prefix=prefix)
        row = collect_run(spec)
        assert (row["mode"], row["lifecycle"], row["collection_status"]) == (mode, "finished", "collected")
        root = spec.directory
        assert root.name == prefix + "-00000" and str(root) == pair["arms"][mode]["run_directory"]
        record = json.loads((root / "run.json").read_text())
        assert record["pair_directory"] == pair["run_directory"] and not record["sources"]["owns_binradar"]
        assert record["paired_evidence"] == pair["paired_evidence"] and record["verified"] is False
        assert record['warm_result'] == pair['warm_result']
        assert record['warm_dataset_id'] == 'snapshot' != record['dataset_id']
        assert record['synthesis_scope']['function_cases'] == 1
        assert [stage['name'] for stage in record['attempts'][0]['stages']] == ['dataset', 'synthesis']
        setup, synthesis = [args for name, args in c['calls']
                            if name in ('setup_main', 'taosc_llm.no_llm', 'taosc_llm') and str(root / 'dataset') in args]
        assert setup[setup.index("--binradar-run") + 1] == pair["sources"]["binradar_run"]
        assert setup[setup.index("--workdir") + 1] == pair["preparation_workdir"]
        assert synthesis[synthesis.index('--cache-dir') + 1] == str(root / 'cache')
        assert (root / 'cache/warm').samefile(shared) and not (root / 'cache').samefile(shared)
        assert synthesis[synthesis.index('--dataset') + 1] == str(root / 'dataset')
        assert synthesis[synthesis.index("--replay-socket") + 1] == pair["replay_socket"]
        if mode == "no-llm":
            assert setup[setup.index("--analysis-provider") + 1] == "none" and "--rea" not in setup
            assert not set(synthesis) & {"--provider-env", "--pi-sdk-root", "--session-feedback", "--max-rounds"}
            assert record["options"]["provider_env"] is None
            assert synthesis[synthesis.index("--search-policy") + 1] == "stratified-v2"
            assert synthesis[synthesis.index("--max-evaluations") + 1] == "3"
            assert synthesis[synthesis.index("--objective-stall-evaluations") + 1] == "2"
            assert main(["--resume", "--output", str(root)]) == 1
            assert "cannot be resumed" in capsys.readouterr().err
        else:
            assert setup[setup.index("--rea") + 1] == sys.executable
            assert "--objective-stall-evaluations" not in synthesis
            assert synthesis[synthesis.index("--max-rounds") + 1] == "2"
            assert "--session-feedback" in synthesis and "--pi-sdk-root" in synthesis
            assert synthesis[synthesis.index("--provider-env") + 1] == str(tmp_path / "private-provider.env")


@pytest.mark.parametrize("defect,code,first,second", [
    ("no-llm", 1, "failed", "skipped"), ("llm", 1, "finished", "failed"),
    ("changed-corpus", 1, "skipped", "failed"), ("changed-input", 1, "failed", "not_run"),
    ("lost", 1, "failed", "skipped"), ("interrupt", 143, "interrupted", "skipped"),
])
def test_paired_failure_stops_without_restart_or_offline_fallback(
        tmp_path, capsys, paired_contract, defect, code, first, second):
    c = paired_contract
    c["defect"] = defect
    root = tmp_path / "pair"
    assert main(c["arguments"] + ["--output", str(root)]) == code
    pair = json.loads(capsys.readouterr().out)
    assert pair["exit_code"] == code and pair["verified"] is False
    assert not Path(pair["replay_socket"]).exists()
    assert not (root / "binradar/replay.sock").is_symlink()
    for mode, status in (("no-llm", first), ("llm", second)):
        record = json.loads((root / mode / "run.json").read_text())
        assert pair["arms"][mode]["status"] == record["status"] == status
        if status != "not_run":
            assert record["attempts"][0]["status"] == status
    names = [name for name, _ in c["calls"]]
    assert names.count("binradar.cli") == 1
    assert ("taosc_llm" in names) == (defect == "llm")
    if defect == "changed-corpus":
        assert "disagree on frozen evidence" in pair["error"]
    if defect == 'changed-input':
        assert 'warm inputs disagree' in pair['error'] and 'taosc_llm.no_llm' not in names
    if defect == "lost":
        assert "resident producer exited" in pair["error"]


@pytest.mark.parametrize('failure,code', [('warm', 1), ('ready', 1), ('ready-timeout', 124), ('warm-timeout', 124)])
def test_parallel_stage_failure_drains_owned_children_before_search(tmp_path, capsys, paired_contract, failure, code):
    import os
    c = paired_contract
    root = tmp_path / 'pair'
    wait = 'import time; time.sleep(15); '
    c['warm_script'] = 'raise SystemExit(7); ' if failure == 'warm' else wait
    c['ready_script'] = wait
    extra = []
    if failure == 'ready':
        c['ready_script'] = f'''from pathlib import Path
import time
while not Path({str(root / 'cache')!r}).exists():
    time.sleep(.01)
raise SystemExit(8)
'''
    elif failure == 'ready-timeout':
        extra = ['--ready-timeout', '.6']
    elif failure == 'warm-timeout':
        extra = ['--stage-timeout', '.6']
    assert main(c['arguments'] + ['--output', str(root), '--graceful-timeout', '.2', *extra]) == code
    record = json.loads(capsys.readouterr().out)
    name = failure.split('-')[0]
    reason = 'exceeded' if code == 124 else 'failed'
    assert f'{name} {reason}' in record['error']
    assert all(arm['status'] == 'not_run' for arm in record['arms'].values())
    for stage in record['attempts'][0]['stages']:
        if stage['name'] in ('binradar', 'warm', 'ready'):
            with pytest.raises(ProcessLookupError):
                os.kill(stage['pid'], 0)


def test_paired_cutoffs_select_identical_cases_before_either_synthesis(tmp_path, capsys, paired_contract):
    from taosc_llm.dataset import sha256
    c = paired_contract
    c['warm_skips'] = (1, 2)
    root = tmp_path / 'pair'
    assert main(c['arguments'] + ['--output', str(root), '--warm-timeout', '1.25']) == 0
    pair = json.loads(capsys.readouterr().out)
    assert pair['synthesis_scope']['selected_cases'] == 2  # PoC and the retained mutation
    assert pair['synthesis_scope']['excluded_by_outcome']['target_crash'] == 2
    for mode in ('no-llm', 'llm'):
        record = json.loads((root / mode / 'run.json').read_text())
        assert record['warm']['warm_budget']['unstarted_cases'] == 2
        assert record['warm']['warm_budget']['function_cases'] == 0
        assert record['synthesis_scope']['function_cases'] == 1
        assert record['synthesis_scope'] == pair['synthesis_scope']
        path = root / mode / 'warm-scope.json'
        assert sha256(path) == record['warm_scope_sha256']
        scope = json.loads(path.read_text())
        assert scope['dataset_id'] == record['dataset_id']
        assert scope['selection']['system_ids'] == ['system:0']
    for name, args in c['calls']:
        if name == 'evaluate_main':
            assert float(args[args.index('--timeout') + 1]) == 1.25


def test_paired_k0_fallback_warms_first_final_dataset_once(tmp_path, capsys, paired_contract):
    c = paired_contract
    plan = json.loads(c['plan'].read_text())
    plan.update(analysis_status='timeout', k0_fallback=True)
    c['plan'].write_text(json.dumps(plan))
    root = tmp_path / 'pair'
    assert main(c['arguments'] + ['--output', str(root)]) == 0
    pair = json.loads(capsys.readouterr().out)
    assert pair['sources']['binradar_skipped_reason'] == 'observation-k0-fallback'
    assert pair['synthesis_scope']['function_cases'] == 0 and pair['warm_dataset_id'] == 'neutral'
    assert all(arm['status'] == 'finished' for arm in pair['arms'].values())
    names = [name for name, _ in c['calls']]
    assert 'binradar.cli' not in names and names.count('evaluate_main') == 1
    assert names.index('setup_main') < names.index('evaluate_main') < names.index('taosc_llm.no_llm')


def test_paired_socket_replacement_cannot_receive_second_arm_or_shutdown(tmp_path, capsys, paired_contract):
    from binradar.binradar_replay import ReplayServer
    from taosc_llm import replay

    external = ReplayServer(str(tmp_path / "external"), predicates.PredicateFamily.GENERIC_ERM.value)
    c = paired_contract
    root = tmp_path / "pair"
    try:
        external.start()
        external.update_generation(state="ready", retained_mutations=1)
        c["replacement"] = Path(external.path).resolve()
        assert main(c["arguments"] + ["--output", str(root)]) == 1
        pair = json.loads(capsys.readouterr().out)
        assert "endpoint changed" in pair["error"] and not Path(pair["replay_socket"]).exists()
        assert (root / "binradar/replay.sock").resolve() == c["replacement"]
        assert replay.status(external.path)["state"] == "ready" and not external.shutdown_requested.is_set()
        assert "taosc_llm" not in [name for name, _ in c["calls"]]
    finally:
        external.close()


def test_preparation_rejects_selected_single_without_planning_or_verification(tmp_path, capsys, selected_contract):
    root = tmp_path / "plan-run"
    assert main(["--workdir", str(selected_contract["workdir"]), "--output", str(root),
                 "--stop-after", "preparation"]) == 1
    assert "authenticated ERM" in capsys.readouterr().err
    assert not root.exists() and not selected_contract["calls"]


def test_namespace_rejects_selected_single_before_verification(tmp_path, capsys, selected_contract):
    output = tmp_path / "namespace-single"
    assert main(["--workdir", str(selected_contract["workdir"]), "--mount-namespace",
                 "--output", str(output)]) == 1
    assert "--mount-namespace requires" in capsys.readouterr().err
    assert not output.exists()


def test_paired_rejects_selected_single_before_provider_or_verification(tmp_path, capsys, selected_contract):
    root = tmp_path / "pair"
    assert main(["--workdir", str(selected_contract["workdir"]), "--output", str(root), "--mode", "paired",
                 "--observation-plan", "missing-plan", "--provider-env", "missing-provider"]) == 1
    assert "authenticated ERM" in capsys.readouterr().err
    assert not root.exists() and not selected_contract["calls"]


@pytest.mark.parametrize("defect", ["provider", "plan", "source"])
def test_paired_preflight_rejects_invalid_inputs_before_reservation(
        tmp_path, monkeypatch, capsys, paired_contract, defect):
    from taosc_llm import runner
    c = paired_contract
    if defect == "provider":
        monkeypatch.setattr(runner, "_provider_preflight", c["preflight"])
    elif defect == "plan":
        plan = json.loads(c["plan"].read_text())
        plan["concrete_source"]["identity_sha256"] = "b" * 64
        c["plan"].write_text(json.dumps(plan))
    else:
        (c["workdir"] / "fixture.orig").write_bytes(b"changed fixture")
    root = tmp_path / "pair"
    assert main(c["arguments"] + ["--output", str(root)]) == 1
    assert not root.exists() and not c["calls"]
    assert "fixture-only" not in capsys.readouterr().err


@pytest.mark.parametrize("status", ["no_contrastive_pairs", "unsupported-tcg-semantics", "timeout"])
@pytest.mark.parametrize("stop", ["observations", "preparation", "generation"])
def test_generated_diagnostics_never_activate_runtime(
        tmp_path, capsys, observation_contract, status, stop):
    contract = observation_contract
    contract["planner_status"] = status
    expected = 0 if stop == "observations" else 1
    assert main(["--workdir", str(contract["workdir"]), "--plan-observations",
                 "--stop-after", stop, "--output", str(tmp_path / "run")]) == expected
    record = json.loads(capsys.readouterr().out)
    assert record["observation_plan"]["analysis_status"] == status
    assert Path(record["observation_plan"]["path"]).is_file()
    assert not (tmp_path / "run/prepared").exists()
    assert len(record["attempts"][-1]["stages"]) == 1
    assert not (contract["workdir"] / "observation-plan.json").exists()
    assert "binding" not in record["observation_plan"]
    if expected:
        assert "diagnostic-only" in record["error"]


@pytest.mark.parametrize("status", ["initialization-shadow-capacity", "window_overflow", "native_reference_unavailable", "patch-not-reached"])
def test_allow_k0_fallback_prepares_and_reuses_k0_runtime_preserving_status(
        tmp_path, capsys, paired_contract, cache_preparation, status):
    plan_dir, argv = cache_preparation
    paired_contract["planner_status"] = status
    assert main(argv + ["--allow-k0-fallback"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "finished" and record["exit_code"] == 0
    plan_info = record["observation_plan"]
    assert plan_info["analysis_status"] == status
    assert plan_info["source"] == "generated"
    assert plan_info["diagnostic_source"] == str(plan_dir / "observation-analysis/observation-plan.json")
    assert plan_info["path"] == str(plan_dir / "observation-analysis/admitted-observation-plan.json")
    assert plan_info["k0_fallback"] is True
    assert plan_info["slots"] == 0
    assert plan_info["binding"] == {"schema_version": 1, "count": 0, "plan_crc32": 0, "plan_sha256": "0" * 64}
    saved = json.loads((plan_dir / "observation-analysis/observation-plan.json").read_text())
    assert saved['analysis_status'] == status and 'k0_fallback' not in saved and saved['slots'] == []
    admitted = json.loads((plan_dir / 'observation-analysis/admitted-observation-plan.json').read_text())
    assert admitted['analysis_status'] == status and admitted['k0_fallback'] is True and admitted['slots'] == []
    assert (plan_dir / "prepared/manifest.json").is_file()

    # Downstream --prepared-run consumer authenticates the k0_fallback preparation
    # and skips owned binradar --generate-binradar mutation generation.
    consumer = tmp_path / "consumer-run"
    assert main(["--workdir", str(paired_contract["workdir"]), "--prepared-run", str(plan_dir),
                 "--stop-after", "generation", "--output", str(consumer)]) == 0
    consumed = json.loads(capsys.readouterr().out)
    assert consumed["status"] == "finished"
    assert consumed["observation_plan"]["analysis_status"] == status
    assert consumed["observation_plan"]["k0_fallback"] is True
    assert consumed["observation_plan"]["slots"] == 0
    assert consumed["sources"]["binradar_run"] is None
    assert consumed["sources"]["owns_binradar"] is False
    assert consumed["sources"]["binradar_skipped_reason"] == "observation-k0-fallback"
    assert consumed["replay_socket"] is None
    stage_names = [stage["name"] for stage in consumed["attempts"][-1]["stages"]]
    assert "binradar" not in stage_names and "ready" not in stage_names and "shutdown" not in stage_names


@pytest.mark.parametrize('reason', ['timeout', 'process_error', 'collection_budget_exhausted'])
def test_generated_k0_rejects_probe_failure_hidden_by_nonfatal_summary(
        tmp_path, capsys, observation_contract, reason):
    contract = observation_contract
    selected = contract['selection']
    contract['planner_status'] = 'native_reference_unavailable'
    plan = {'schema_version': 1, 'analysis_status': 'native_reference_unavailable', 'slots': [],
            'patch_location': selected['patch_location'],
            'artifact_orig_sha256': selected['concrete']['original_sha256'],
            'collection': {'status': 'native_reference_unavailable', 'cases': [],
                           'representative_probe': {'status': 'unavailable', 'reason': reason}}}
    contract['planner_payload'] = json.dumps(plan)
    output = tmp_path / 'run'
    assert main(['--workdir', str(contract['workdir']), '--stop-after', 'preparation',
                 '--allow-k0-fallback', '--output', str(output)]) == 1
    record = json.loads(capsys.readouterr().out)
    assert record['status'] == 'failed' and 'diagnostic-only' in record['error']
    assert record['observation_plan']['analysis_status'] == 'native_reference_unavailable'
    assert 'k0_fallback' not in record['observation_plan']
    assert json.loads((output / 'observation-analysis/observation-plan.json').read_bytes()) == plan
    assert not (output / 'observation-analysis/admitted-observation-plan.json').exists()
    assert not (output / 'prepared').exists()


@pytest.mark.parametrize('unfinished', [None, 'representative-probe', 'excluded-attempt'])
def test_generated_k0_normal_target_fault_preserves_execution_eligibility(tmp_path, unfinished):
    from taosc_llm.generated_plan import admit_generated_plan

    normal_fault = {'status': 'excluded', 'reason': 'normal_target_fault'}
    collection = {'status': 'native_reference_unavailable',
        'representative_probe': {'status': 'unavailable', 'reason': 'native_reference_unavailable'},
        'cases': [{**normal_fault, 'attempts': [dict(normal_fault)]}]}
    if unfinished == 'representative-probe':
        collection['representative_probe'] = {'status': 'unavailable', 'reason': 'timeout'}
    elif unfinished == 'excluded-attempt':
        collection['cases'][0]['attempts'].append({'status': 'unavailable', 'reason': 'process_error'})
    plan = {'schema_version': 1, 'analysis_status': 'native_reference_unavailable', 'slots': [],
            'artifact_orig_sha256': 'a' * 64, 'patch_location': '0x401000', 'collection': collection}
    source, output = tmp_path / 'diagnostic.json', tmp_path / 'admitted.json'
    source.write_text(json.dumps(plan))
    saved = source.read_bytes()
    if unfinished is not None:
        with pytest.raises(ValueError, match='diagnostic-only'):
            admit_generated_plan(source, output, allow_k0=True, original_target=True)
        assert not output.exists()
    else:
        with pytest.raises(ValueError, match='diagnostic-only'):
            admit_generated_plan(source, output, allow_k0=True, original_target=False)
        receipt = admit_generated_plan(source, output, allow_k0=True, original_target=True)
        assert receipt['scope'] == 'SYSTEM' and receipt['k0_fallback'] is True
        assert json.loads(output.read_bytes())['collection'] == collection
    assert source.read_bytes() == saved


def test_allow_k0_fallback_still_rejects_execution_error(tmp_path, capsys, observation_contract):
    contract = observation_contract
    contract["planner_status"] = "execution_error"
    assert main(["--workdir", str(contract["workdir"]), "--stop-after", "preparation",
                 "--allow-k0-fallback", "--output", str(tmp_path / "run")]) == 1
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "failed"
    assert "k0_fallback" not in record["observation_plan"]
    assert not (tmp_path / "run/prepared").exists()


@pytest.mark.parametrize("payload", [None, "not JSON"])
def test_failed_planner_retains_published_diagnostic_without_suppressing_failure(
        tmp_path, capsys, observation_contract, payload):
    contract = observation_contract
    contract.update(planner_code=1, planner_status="execution_error", planner_payload=payload)
    output = tmp_path / "run"
    assert main(["--workdir", str(contract["workdir"]), "--stop-after", "observations",
                 "--output", str(output)]) == 1
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "failed" and "plan-observations failed (exit 1)" in record["error"]
    assert record["attempts"][-1]["stages"][-1]["exit_code"] == 1
    diagnostic = record["observation_plan"]
    if payload is None:
        assert diagnostic["analysis_status"] == "execution_error" and diagnostic["slots"] == 0
    else:
        assert "diagnostic_error" in diagnostic and "analysis_status" not in diagnostic
    assert "binding" not in diagnostic and "dataset" not in record
    assert json.loads((output / "run.json").read_text()) == record


def test_selected_single_copy_failure_keeps_publication_and_records_failed_verification(
        tmp_path, capsys, monkeypatch, selected_contract):
    from taosc_llm import runner

    def fail_copy(*args):
        raise OSError("private input copy failed")
    monkeypatch.setattr(runner.Experiment, "_copy_selection", fail_copy)
    contract = selected_contract
    assert main(arguments(contract["subject"], contract["workdir"], tmp_path / "run")) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "failed" and "private input copy failed" in result["error"]
    assert result["verified"] is False and result["binradar_verification"] == "failed"
    assert result["verification"]["status"] == "failed"
    assert result["verification"]["final_observed"] is False
    assert result["publication"] == contract["selection"]["publication"]
    assert result["publication_status"] == "published" and not contract["calls"]


@pytest.mark.parametrize("extra", [
    ["--generation-timeout", "0"], ["--binradar-run", "old-mutation"],
])
def test_selected_single_rejects_incompatible_runtime_options_before_output(
        tmp_path, capsys, selected_contract, extra):
    contract = selected_contract
    output = tmp_path / "run"
    assert main(arguments(contract["subject"], contract["workdir"], output) + extra) == 1
    assert not output.exists() and not contract["calls"]
    assert "selected Single verification" in capsys.readouterr().err


def test_selected_single_rejects_supplied_plan_before_reading_it(tmp_path, capsys, selected_contract):
    output = tmp_path / 'run'
    assert main(['--workdir', str(selected_contract['workdir']), '--observation-plan', str(tmp_path / 'missing'),
                 '--output', str(output)]) == 1
    assert 'selected Single artifact' in capsys.readouterr().err
    assert not output.exists() and not selected_contract['calls']


@pytest.mark.parametrize("stop", ["observations", "generation", "dataset", "warm"])
def test_selected_single_explicit_stop_keeps_unverified_publication(
        tmp_path, capsys, selected_contract, stop):
    contract = selected_contract
    overrides = (["--observation-timeout", "1", "--observation-fault-reference", "0x401030"]
                 if stop == "observations" else [])
    assert main(arguments(contract["subject"], contract["workdir"], tmp_path / "run") + [
        "--stop-after", stop, *overrides]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["publication_status"] == "published"
    assert result["verified"] is False and result["binradar_verification"] == "not_run"
    assert result["verification"]["final_observed"] is False
    assert not contract["calls"]


def _await_admission_state(predicate, timeout=10):
    import time
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("isolated runner did not reach the expected admission state")
        time.sleep(0.01)


@pytest.fixture
def slot_runners(tmp_path):
    """Independent runner interpreters and real guardians; substitute only payloads."""
    import os
    import subprocess

    script = r'''
import json, os, sys
from pathlib import Path
from taosc_llm import runner
base, pool, capacity, mode, behavior, deadline = sys.argv[1:]
base, pool = Path(base), Path(pool)
runner._preflight = lambda args: None
warm = {"status": "not_rejected", "predicate": None, "verified": False, "dataset_id": "fixture",
        "cases": [], "warm_budget": {"completed_cases": 0, "unstarted_cases": 0,
        "timed_out": False, "unstarted_by_outcome": {}, "function_cases": 0}}
runner._cli = lambda *args: [sys.executable, "-c",
    "from pathlib import Path; Path(" + repr(str(base / "warm")) + ").touch(); print(" + repr(json.dumps(warm)) + ")"]
payload = r"""
import json, os, signal, subprocess, sys, time
from pathlib import Path
base, pool, behavior, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
def event(kind):
    with (pool / 'events').open('a') as stream:
        stream.write(kind + ' ' + base.name + '\n')
if behavior in ('failure', 'timeout', 'interrupt', 'death', 'health'):
    descendant = PACKED_DESCENDANT
    subprocess.Popen([sys.executable, '-c', descendant, str(base), str(pool)])
    while not (base / 'descendant-ready').exists():
        time.sleep(.005)
event('start')
(base / 'started').touch()
if behavior == 'failure':
    raise SystemExit(1)
while not (base / 'release').exists():
    time.sleep(.01)
event('end')
result = {'verified': False, 'binradar_verification': 'not_run', 'predicate': None}
if mode == 'no-llm':
    result.update(schema_version=1, engine='taosc-llm-no-llm', termination='evidence-unavailable')
else:
    result.update(status='abstained')
print(json.dumps(result))
"""
# A setsid grandchild checks the lock during graceful drain. It does not
# inherit the slot itself: only its dedicated guardian is allowed that FD.
descendant = r"""
import fcntl, json, os, signal, sys, time
from pathlib import Path
base, pool = Path(sys.argv[1]), Path(sys.argv[2])
os.setsid()
signal.signal(signal.SIGINT, signal.SIG_IGN)
def drained(*args):
    descriptor = os.open(pool / 'slot-0', os.O_RDWR)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            retained = False
        except BlockingIOError:
            retained = True
        (base / 'drained').write_text(json.dumps({'retained': retained, 'pid': os.getpid()}))
    finally:
        os.close(descriptor)
    raise SystemExit(0)
signal.signal(signal.SIGTERM, drained)
(base / 'descendant-ready').touch()
while True:
    time.sleep(1)
"""
payload = payload.replace('PACKED_DESCENDANT', repr(descendant))
runner._python = lambda module, *args: [sys.executable, '-c', payload, str(base), str(pool), behavior, mode]
health = runner.Experiment.health
def check(self):
    health(self)
    if (base / 'health-failure').exists():
        raise runner.StageFailure('fixture resident exited')
runner.Experiment.health = check
argv = ['--mode', mode, '--output', str(base / 'run'), '--progress-file', str(base / 'progress.json'),
        '--graceful-timeout', '.15', '--stage-timeout', deadline]
if mode == 'generation':
    argv[1] = 'no-llm'
    argv += ['--stop-after', 'generation', '--subject', str(base), '--workdir', str(base)]
    def prepare(self):
        self.stage('concrete', [sys.executable, '-c', 'from pathlib import Path; Path(' + repr(str(base / 'generated')) + ').touch()'])
        return None
    runner.Experiment.prepare = prepare
else:
    argv += ['--dataset', str(base / 'dataset')]
if mode == 'llm':
    argv += ['--provider-env', str(base / 'provider.env'), '--llm-slots', capacity, '--llm-slot-dir', str(pool)]
raise SystemExit(runner.main(argv))
'''
    processes = []

    def launch(name, pool=None, *, capacity=3, mode="llm", behavior="hold", hold=True, deadline=0):
        base = tmp_path / name
        base.mkdir()
        pool = pool or tmp_path / "pool"
        pool.mkdir(exist_ok=True)
        if not hold:
            (base / "release").touch()
        output = (base / "stdout").open("wb")
        errors = (base / "stderr").open("wb")
        try:
            process = subprocess.Popen(
                [sys.executable, "-c", script, str(base), str(pool), str(capacity), mode, behavior, str(deadline)],
                stdout=output, stderr=errors,
                env={**os.environ, "PYTHONPATH": os.pathsep.join(str(Path(p).absolute()) for p in sys.path if p)})
        finally:
            output.close()
            errors.close()
        processes.append(process)
        return process, base

    yield launch
    for process in processes:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def _slot_phase(base):
    path = base / "progress.json"
    return json.loads(path.read_text())["phase"] if path.exists() else None


def test_shared_slots_bound_independent_runners_without_blocking_other_work(tmp_path, slot_runners):
    running = [slot_runners(f"active-{index}") for index in range(3)]
    _await_admission_state(lambda: all((base / "started").exists() for _, base in running))
    queued = [slot_runners(f"queued-{index}") for index in range(4)]
    _await_admission_state(lambda: all(_slot_phase(base) == "wait_llm" for _, base in queued))
    assert all((base / "warm").exists() and not (base / "started").exists() for _, base in queued)
    for name, mode, pool in (("no-model", "no-llm", None), ("generation", "generation", None),
                             ("other-pool", "llm", tmp_path / "other-pool")):
        process, base = slot_runners(name, mode=mode, pool=pool, hold=False)
        assert process.wait(timeout=10) == 0, (base / "stderr").read_text()
        assert (base / ("generated" if mode == "generation" else "started")).exists()
    for _, base in running + queued:
        (base / "release").touch()
    for process, base in running + queued:
        assert process.wait(timeout=10) == 0, (base / "stderr").read_text()
        assert _slot_phase(base) == "finished"
    active = peak = 0
    for line in (tmp_path / "pool/events").read_text().splitlines():
        kind, name = line.split()
        if name == "no-model":
            continue
        active += 1 if kind == "start" else -1
        peak = max(peak, active)
        assert 0 <= active <= 3
    assert peak == 3 and active == 0


def test_slot_queue_wait_does_not_consume_synthesis_stage_deadline(tmp_path, slot_runners):
    import time
    from taosc_llm.llm_slots import LlmSlots
    pool = tmp_path / "deadline-pool"
    with LlmSlots(pool, 1).acquire(lambda: None):
        process, base = slot_runners("deadline", pool, capacity=1, hold=False, deadline=.5)
        _await_admission_state(lambda: _slot_phase(base) == "wait_llm")
        started = time.monotonic()
        _await_admission_state(lambda: time.monotonic() - started > .7)
        assert process.poll() is None and not (base / "started").exists()
    assert process.wait(timeout=10) == 0, (base / "stderr").read_text()
    record = json.loads((base / "run/run.json").read_text())
    gate = record["llm_gate"]
    synthesis = record["attempts"][0]["stages"][-1]
    assert gate["wait_seconds"] >= .7
    assert gate["wait_started_at"] <= gate["admitted_at"] <= synthesis["started_at"]


@pytest.mark.parametrize("stop,code,phase", [("interrupt", 143, "interrupted"), ("health", 1, "failed")])
def test_waiting_slot_checks_cancellation_and_health_without_provider(
        tmp_path, slot_runners, stop, code, phase):
    from taosc_llm.llm_slots import LlmSlots
    pool = tmp_path / "waiting-pool"
    with LlmSlots(pool, 1).acquire(lambda: None):
        process, base = slot_runners("waiting", pool, capacity=1)
        _await_admission_state(lambda: _slot_phase(base) == "wait_llm")
        if stop == "interrupt":
            process.terminate()
        else:
            (base / "health-failure").touch()
        assert process.wait(timeout=10) == code, (base / "stderr").read_text()
    assert not (base / "started").exists()
    assert _slot_phase(base) == phase
    record = json.loads((base / "run/run.json").read_text())
    assert "admitted_at" not in record["llm_gate"]
    assert [stage["name"] for stage in record["attempts"][0]["stages"]] == ["warm"]


@pytest.mark.parametrize("stop,code", [
    ("failure", 1), ("timeout", 124), ("interrupt", 130), ("death", -9), ("health", 1),
])
def test_synthesis_guardian_retains_slot_through_descendant_drain(tmp_path, slot_runners, stop, code):
    import signal
    process, base = slot_runners("stopping", capacity=1, behavior=stop,
                                 deadline=.5 if stop == "timeout" else 0)
    _await_admission_state(lambda: (base / "started").exists())
    if stop in ("interrupt", "death"):
        process.send_signal(signal.SIGINT if stop == "interrupt" else signal.SIGKILL)
    elif stop == "health":
        (base / "health-failure").touch()
    assert process.wait(timeout=10) == code, (base / "stderr").read_text()
    _await_admission_state(lambda: (base / "drained").exists())
    assert json.loads((base / "drained").read_text())["retained"] is True
    successor, other = slot_runners("successor", capacity=1, hold=False)
    assert successor.wait(timeout=10) == 0, (other / "stderr").read_text()
    assert (other / "started").exists()


def test_selected_single_ignores_unused_slots_without_creating_pool(tmp_path, selected_contract):
    root = tmp_path / "single-with-slots"
    pool = tmp_path / "pool"
    assert main(["--workdir", str(selected_contract["workdir"]), "--output", str(root), "--mode", "llm",
                 "--llm-slots", "3", "--llm-slot-dir", str(pool)]) == 0
    assert not pool.exists()


def test_pool_allows_changing_capacity_across_runs_in_same_directory(tmp_path, slot_runners):
    pool = tmp_path / "shared-pool"
    first, base1 = slot_runners("first", pool, capacity=3, hold=False)
    assert first.wait(timeout=10) == 0, (base1 / "stderr").read_text()
    second, base2 = slot_runners("second", pool, capacity=5, hold=False)
    assert second.wait(timeout=10) == 0, (base2 / "stderr").read_text()
    third, base3 = slot_runners("third", pool, capacity=1, hold=False)
    assert third.wait(timeout=10) == 0, (base3 / "stderr").read_text()
    assert not (pool / "capacity").exists()


def test_paired_admission_waits_until_neutral_arm_and_llm_warm_finish(
        tmp_path, monkeypatch, capsys, paired_contract, slot_runners):
    from concurrent.futures import ThreadPoolExecutor
    from taosc_llm import runner
    holder, base = slot_runners("holder", capacity=1)
    _await_admission_state(lambda: (base / "started").exists())
    root, progress = tmp_path / "pair", tmp_path / "pair-progress.json"
    phases = []
    publish = runner._progress
    def capture(args, directory, phase, status="running"):
        phases.append(phase)
        publish(args, directory, phase, status)
    monkeypatch.setattr(runner, "_progress", capture)
    def release_after_warm():
        try:
            _await_admission_state(lambda: progress.exists() and json.loads(progress.read_text())["phase"] == "wait_llm")
            neutral = json.loads((root / "no-llm/run.json").read_text())
            model = json.loads((root / "llm/run.json").read_text())
            assert neutral["status"] == "finished" and "llm_gate" not in neutral
            assert neutral["options"]["llm_slots"] is None and neutral["options"]["llm_slot_dir"] is None
            assert [stage['name'] for stage in model['attempts'][0]['stages']] == ['dataset']
            assert model['warm_result'] == neutral['warm_result']
            assert model["warm"]["status"] == "not_rejected"
            assert "taosc_llm" not in [name for name, _ in paired_contract["calls"]]
        finally:
            (base / "release").touch()
    with ThreadPoolExecutor(max_workers=1) as executor:
        release = executor.submit(release_after_warm)
        assert main(paired_contract["arguments"] + ["--output", str(root), "--progress-file", str(progress),
                    "--llm-slots", "1", "--llm-slot-dir", str(tmp_path / "pool")]) == 0
        release.result(timeout=10)
    assert holder.wait(timeout=10) == 0
    pair = json.loads(capsys.readouterr().out)
    model = json.loads((root / "llm/run.json").read_text())
    assert pair["llm_gate"] == model["llm_gate"]
    warm = next(i for i, phase in enumerate(phases) if phase in ('paired:ready+warm', 'paired:warm'))
    assert warm < phases.index('no_llm') < phases.index('wait_llm') < phases.index('llm')
    assert phases.count("finished") == 1 and phases[-1] == "finished"
    terminal = json.loads(progress.read_text())
    assert terminal["status"] == terminal["phase"] == "finished"
    assert terminal["mode"] == "paired" and terminal["run_directory"] == str(root)
