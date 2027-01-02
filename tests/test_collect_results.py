"""Consumer-visible collection of saved reports; no datasets, models or native runs."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import pytest

from taosc_llm.collect_results import (
    RunSpec, collect_all, collect_report, collect_run, discover_runs, main, write_output,
)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def case(number=0, *, outcome="normal", baseline="target_crash", domain="system",
         capture="complete", original=None, comparison="different"):
    """Small saved-report schema, including authenticated normal-vector controls."""
    identity = f"{domain}:{number}"
    artifact = "a" * 64
    original = baseline if original is None else original
    report = {
        "case_id": identity, "domain": domain,
        "candidate": {"applicable": True, "outcome": outcome,
                      "artifact_sha256": artifact,
                      "capture": {"status": capture, "total_hits": 1}},
        "neutral_baseline": {"applicable": True, "outcome": baseline,
                             "artifact_sha256": artifact, "compatible_control": True,
                             "capture": {"status": "complete", "total_hits": 1}},
        "original_baseline": {"applicable": domain == "system", "outcome": original,
                              "artifact_sha256": "b" * 64,
                              "capture": {"status": "unavailable", "total_hits": None}},
        "oracle": {"domain": domain, "oracle_id": "qasan-main-v2",
                   "evaluation_artifact_sha256": artifact,
                   "target": {"address": "0x4012ed", "source": "qasan-main-v2"}},
        "activation": {"status": "fired", "repair_hits": 1, "trap_hits": 0},
        "branch_comparison": {"status": comparison, "basis": "actual_complete_vectors",
                              "neutral_hits": 1, "candidate_hits": 1,
                              "first_difference": 0, "neutral_branch": 0,
                              "candidate_branch": 1},
        "transition": {"original_paired": domain == "system", "neutral_paired": True},
        "quality": {"category": "other_crash", "facets": ["other_crashes"],
                    "known_normal": False, "observed_normal": False, "reasons": []},
    }
    return {"case_id": identity, "domain": domain, "report": report}


def evaluation(predicate="rax < 0", cases=None):
    return {"predicate": predicate, "descriptor": "c1p13", "status": "not_rejected",
            "verified": False, "cases": [case()] if cases is None else cases,
            "quality": {"status": "rejected"}}


def provider(root, *, selected=1, cases=None, lifecycle="finished", exit_code=0):
    report = evaluation(cases=cases)
    save(root / "result" / "candidates" / str(selected) / "evaluation.json", report)
    save(root / "run.json", {
        "schema_version": 1, "engine": "taosc-llm-run", "mode": "llm",
        "status": lifecycle, "exit_code": exit_code, "verified": False,
        "binradar_verification": "not_run", "result_directory": str(root / "result"),
        "synthesis": {"status": "unavailable", "selected_round": selected,
                      "termination": "round_limit", "quality": {"status": "rejected"},
                      "verified": False, "binradar_verification": "not_run"},
    })
    return root


def manual(root, *, cases=None):
    save(root / "run.json", {"schema_version": 2, "predicate": "rax < 0",
                            "status": "rejected", "verified": False,
                            "binradar_verification": "not_run",
                            "evaluation": evaluation(cases=cases)})
    return root


def collect(root):
    return collect_run(RunSpec("package/subject", root))


def store(root, value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=True, allow_nan=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    path = root / "payloads" / (digest + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {"path": str(path.relative_to(root)), "sha256": digest}


def event(kind, data, seq=1):
    value = {"seq": seq, "prev": "", "kind": kind, "data": data}
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return {**value, "sha256": hashlib.sha256(raw).hexdigest()}


def no_llm(root, *, runner=False):
    reference = store(root, evaluation(cases=[case(), case(1, baseline="normal")]))
    result = {"schema_version": 1, "engine": "taosc-llm-no-llm", "predicate": "rax < 0",
              "evaluation": reference, "termination": "evaluation-budget-reached",
              "publication_status": "matched", "verified": False,
              "binradar_verification": "not_run",
              # Historical clause evidence need not be loaded to report the
              # saved selected evaluation. It is not used to reselect a patch.
              "clauses": [{"introduction": {"path": "payloads/" + "f" * 64 + ".json",
                                              "sha256": "f" * 64}}]}
    saved = store(root, result)
    if runner:
        save(root.parent / "run.json", {
            "engine": "taosc-llm-run", "mode": "no-llm", "status": "finished",
            "exit_code": 0, "result_directory": str(root),
            "synthesis": {"predicate": "rax < 0", "result_record": str(root / saved["path"]),
                          "publication_status": "matched", "verified": False,
                          "binradar_verification": "not_run"},
        })
    else:
        segments = root / "segments"
        segments.mkdir()
        final = event("result", {"result": saved})
        (segments / "00000001.jsonl").write_text(json.dumps(final) + "\n" + '{"torn":', encoding="utf-8")
        (segments / "00000002.jsonl").write_text(
            json.dumps(event("session_closed", {}, 2)) + "\n", encoding="utf-8")
    return reference


@pytest.mark.parametrize('mode', ['llm', 'manual'])
def test_historical_trapped_publication_keeps_raw_metrics_but_loses_final_admission(tmp_path, mode):
    trapped = case(outcome='normal')
    trapped['report']['activation'].update(status='trapped', repair_hits=1, trap_hits=1)
    root = (provider(tmp_path / 'run', cases=[trapped]) if mode == 'llm'
            else manual(tmp_path / 'run', cases=[trapped]))
    path = root / 'run.json'
    record = json.loads(path.read_text())
    (record['synthesis'] if mode == 'llm' else record)['publication_status'] = 'published'
    save(path, record)
    original = path.read_bytes()
    row = collect(root)
    assert row['collection_error'] is None
    assert row['final_admission'] == 'rejected-predicate-trap'
    assert row['target_status'] == 'no_candidate'
    assert row['publication_status'] == 'published'
    assert row['candidate_known'] == row['target_fixed'] == row['predicate_traps'] == 1
    assert path.read_bytes() == original


@pytest.mark.parametrize('runner', [False, True])
def test_rejected_provider_proposal_collects_diagnostics_not_a_final_candidate(tmp_path, runner):
    root = tmp_path / 'run'
    result_root = root / 'result' if runner else root
    trapped = case(outcome='unknown', capture='unavailable')
    trapped['report']['candidate']['reason'] = 'predicate-trap'
    result = {'schema_version': 2, 'provider': {}, 'rounds': [], 'status': 'no_candidate',
              'proposal': {'decision': 'candidate', 'predicate': 'rax < 0'},
              'evaluation': evaluation(cases=[trapped])}
    save(result_root / 'run.json', result)
    if runner:
        save(root / 'run.json', {'engine': 'taosc-llm-run', 'mode': 'llm',
                                'status': 'finished', 'exit_code': 0,
                                'result_directory': str(result_root),
                                'synthesis': {'status': 'no_candidate'}})
    row = collect(root)
    assert row['collection_error'] is None
    assert row['lifecycle'] == 'finished'
    assert row['target_status'] == 'no_candidate'
    assert row['final_admission'] == 'rejected-predicate-trap'
    assert row['predicate_traps'] == 1
    assert row['selected_round'] is None
    assert row['publication_status'] is None


@pytest.mark.parametrize("plan,skipped,expected,slots", [
    ({"analysis_status": "timeout", "slots": 0, "k0_fallback": True}, None, True, 0),
    ({"analysis_status": "patch-not-reached", "binding": {"count": 0},
      "k0_fallback": True}, None, True, 0),
    ({"analysis_status": "window_overflow", "slots": 0}, "observation-k0-fallback", True, 0),
    (None, "observation-k0-fallback", True, None),
    ({"analysis_status": "no_additional_separating_slot", "slots": 0}, None, False, 0),
    ({"analysis_status": "ok", "slots": 2}, None, False, 2),
    ({"analysis_status": "timeout", "slots": 0}, None, None, 0),
    (None, None, None, None),
])
def test_observation_metadata_preserves_target_absent_with_other_crashes(
        tmp_path, plan, skipped, expected, slots):
    root = provider(tmp_path / "fallback", cases=[case(outcome="other_crash")])
    path = root / "run.json"
    record = json.loads(path.read_text())
    if plan is not None:
        record["observation_plan"] = {"source": "prepared", "path": "/not-opened/plan.json", **plan}
    if skipped is not None:
        record["sources"] = {"binradar_skipped_reason": skipped}
    save(path, record)
    before = path.read_bytes()
    row = collect(root)
    assert row["observation_fallback"] is expected
    assert row["observation_analysis_status"] == (plan or {}).get("analysis_status")
    assert row["observation_slots"] == slots
    assert row["observation_plan_source"] == ("prepared" if plan is not None else None)
    assert row["binradar_skipped_reason"] == skipped
    assert row["target_status"] == "target_absent"
    assert row["candidate_other_crashes"] == row["candidate_known"] == 1
    assert row["candidate_normal"] == row["candidate_unknown"] == 0
    assert row["lifecycle"] == "finished" and row["exit_code"] == 0
    assert row["legacy_quality"] == "rejected" and row["verified"] is False
    assert row["collection_error"] is None
    assert path.read_bytes() == before


@pytest.mark.parametrize("output_format", ["json", "csv", "tsv", "log"])
@pytest.mark.parametrize("verbose", ["compact", "full"])
def test_fallback_and_target_status_are_explicit_in_every_output(tmp_path, output_format, verbose):
    root = provider(tmp_path / "fallback", cases=[case(outcome="other_crash")])
    path = root / "run.json"
    record = json.loads(path.read_text())
    record.update(observation_plan={"source": "prepared", "analysis_status": "timeout",
                                    "slots": 0, "k0_fallback": True},
                  sources={"binradar_skipped_reason": "observation-k0-fallback"})
    save(path, record)
    output = tmp_path / ("collected." + output_format)
    assert main(["--run-dir", str(root), "--format", output_format, "--verbose", verbose,
                 "--output", str(output)]) == 0
    text = output.read_text()
    if output_format == "log":
        assert 'observation_fallback: true' in text
        assert 'observation_analysis_status: "timeout"' in text
        assert 'target_status: "target_absent"' in text
        if verbose == "full":
            assert 'binradar_skipped_reason: "observation-k0-fallback"' in text
        return
    if output_format == "json":
        row = json.loads(text)["rows"][0]
        assert row["observation_fallback"] is True
    else:
        row = next(csv.DictReader(io.StringIO(text), delimiter="\t" if output_format == "tsv" else ","))
        assert row["observation_fallback"] == "True"
    assert row["observation_analysis_status"] == "timeout"
    assert row["target_status"] == "target_absent"
    if verbose == "full":
        assert row["binradar_skipped_reason"] == "observation-k0-fallback"
        assert str(row["candidate_other_crashes"]) == "1"


def saved_provider_identity(root, report, predicate, *, layout, identity=None,
                            status="not_rejected", selected=1):
    """Save either standalone results or the runner's selected-only summary."""
    runner = layout.startswith("runner-")
    result_root = root / "result" if runner else root
    summary = {"status": status, "verified": False, **(identity or {})}
    if selected is not None:
        summary["selected_round"] = selected
    if layout.endswith("inline"):
        summary["evaluation"] = report
        source = result_root / "run.json"
    else:
        source = result_root / "candidates" / str(selected) / "evaluation.json"
        save(source, report)
    if runner:
        summary["predicate"] = predicate
        save(root / "run.json", {"engine": "taosc-llm-run", "mode": "llm",
                                 "status": "finished", "exit_code": 0,
                                 "result_directory": str(result_root), "synthesis": summary})
    else:
        save(root / "run.json", {"provider": {}, "rounds": [], **summary,
                                 "proposal": {"decision": "candidate", "predicate": predicate}})
    return source


@pytest.mark.parametrize("layout", ["result-inline", "result-round", "runner-inline", "runner-round"])
@pytest.mark.parametrize("metadata", ["none", "descriptor", "family", "both"])
@pytest.mark.parametrize("patch_format,host,proposal", [
    ("ERM generic", "rax<0", "(rax < 0)"),
    ("ERM generic", "rax < 0", " (( rax < 0 )) "),
    ("ERM CWE-805", "s->rax >= i->begin && s->rax < i->end",
     "(s->rax >= i->begin && s->rax < i->end)"),
    ("ERM CWE-805", "1 * s->rax < i->end - i->begin",
     " (( 1  *  s->rax < i->end  - i->begin )) "),
])
def test_selected_predicate_uses_canonical_identity_without_rewriting_evidence(
        tmp_path, layout, metadata, patch_format, host, proposal):
    from taosc_llm.family import parse_candidate

    report = evaluation(host)
    report.pop("descriptor")
    identity = {}
    if metadata in ("descriptor", "both"):
        identity["descriptor"] = report["descriptor"] = parse_candidate(patch_format, host).descriptor
    if metadata in ("family", "both"):
        identity["patch_format"] = patch_format
        report["family"] = "generic-erm" if patch_format == "ERM generic" else "CWE805-erm"
    root = tmp_path / "run"
    source = saved_provider_identity(root, report, proposal, layout=layout, identity=identity)
    original = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    spec = RunSpec("subject", root)
    for row in (collect_run(spec), collect_report(spec, cases=True)):
        assert row["collection_error"] is None
        assert row["predicate"] == proposal
        assert row["selected_round"] == 1 and row["mode"] == "llm"
        assert row["candidate_known"] == row["target_fixed"] == 1
        assert row["target_status"] == "target_absent"
        assert row["evaluation_source"] == str(source)
    assert original == {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("layout", ["result-inline", "result-round", "runner-inline", "runner-round"])
@pytest.mark.parametrize("changed", ["predicate", "evaluation", "malformed-proposal", "malformed-evaluation",
                                     "descriptor", "claimed-descriptors", "family", "conflicting-family"])
@pytest.mark.parametrize("patch_format,host,different", [
    ("ERM generic", "rax<0", "rax <= 0"),
    ("ERM CWE-805", "1 * s->rax < i->end - i->begin", "2 * s->rax < i->end - i->begin"),
])
def test_canonical_collection_rejects_changed_or_malformed_identity(
        tmp_path, layout, changed, patch_format, host, different):
    from taosc_llm.family import parse_candidate

    report = evaluation(host)
    descriptor = parse_candidate(patch_format, host).descriptor
    identity = {"descriptor": descriptor, "patch_format": patch_format}
    report["descriptor"] = descriptor
    proposal = "(" + host + ")"
    if changed == "predicate":
        proposal = different
    elif changed == "evaluation":
        report["predicate"] = different
    elif changed == "malformed-proposal":
        proposal += " +"
    elif changed == "malformed-evaluation":
        report["predicate"] += " +"
    elif changed == "descriptor":
        report["descriptor"] = parse_candidate(patch_format, different).descriptor
    elif changed == "claimed-descriptors":
        # Equal claims are not proof that either expression encodes them.
        identity["descriptor"] = report["descriptor"] = parse_candidate(patch_format, different).descriptor
    elif changed == "family":
        identity["patch_format"] = "ERM CWE-805" if patch_format == "ERM generic" else "ERM generic"
    else:
        report["patch_format"] = "ERM CWE-805" if patch_format == "ERM generic" else "ERM generic"
    root = tmp_path / "run"
    saved_provider_identity(root, report, proposal, layout=layout, identity=identity)
    original = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    row = collect_report(RunSpec("subject", root), cases=True)
    assert row["collection_status"] == "collection_error"
    assert row["candidate_known"] is None and row["case_rows"] == []
    assert original == {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("runner", [False, True])
@pytest.mark.parametrize("status,lifecycle", [("no_candidate", "finished"),
                                               ("infrastructure_error", "failed"),
                                               ("cancelled", "interrupted")])
def test_disqualified_incumbent_keeps_known_trap_diagnostics_across_finalization(
        tmp_path, runner, status, lifecycle):
    from taosc_llm.family import parse_candidate

    root = tmp_path / "run"
    trapped = case(outcome="unknown", capture="unavailable")
    trapped["report"]["candidate"]["reason"] = "predicate-trap"
    report = evaluation("rax<0", cases=[trapped])
    report["descriptor"] = parse_candidate("ERM generic", "rax<0").descriptor
    report["evaluation_mode"] = "offline"
    report["admission"] = {"status": "eligible"}  # Saved summaries cannot hide a case-level trap.
    source = saved_provider_identity(root, report, "(rax < 0)", selected=None, status=status,
                                     layout="runner-inline" if runner else "result-inline")
    result_root = root / "result" if runner else root
    old_host = result_root / "candidates" / "1" / "evaluation.json"
    save(old_host, evaluation("rax<0"))
    save(old_host.with_name("rejection.json"), report)
    if runner:
        path = root / "run.json"
        record = json.loads(path.read_text())
        record.update(status=lifecycle, exit_code=0 if lifecycle == "finished" else 1)
        save(path, record)
        # Failed/no-candidate runners recover retained root diagnostics rather
        # than treating an old selected host report as the final evaluation.
        save(source, {"provider": {}, "rounds": [], "status": status,
                      "proposal": {"decision": "candidate", "predicate": "(rax < 0)"},
                      "evaluation": report})
    original = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    row = collect_report(RunSpec("subject", root), cases=True)
    assert row["collection_error"] is None
    assert row["lifecycle"] == lifecycle and row["selected_round"] is None
    assert row["predicate"] == "(rax < 0)"
    assert row["final_admission"] == "rejected-predicate-trap"
    assert row["target_status"] == "no_candidate" and row["predicate_traps"] == 1
    assert row["case_rows"][0]["case_id"] == "system:0"
    assert old_host not in row["dependencies"]
    assert old_host.with_name("rejection.json") not in row["dependencies"]
    assert original == {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_nonselected_evaluation_cannot_claim_trap_admission_without_case_evidence(tmp_path):
    root = tmp_path / "run"
    report = evaluation()
    report["admission"] = {"status": "rejected-predicate-trap"}
    saved_provider_identity(root, report, "rax < 0", selected=None,
                            status="infrastructure_error", layout="result-inline")
    row = collect(root)
    assert row["collection_status"] == "collection_error"
    assert "no saved selected_round" in row["collection_error"]
    assert row["candidate_known"] is None


@pytest.mark.parametrize("mode", ["llm", "manual", "no-llm"])
def test_historical_exact_text_does_not_require_predicate_parser(tmp_path, monkeypatch, mode):
    import builtins

    root = tmp_path / "run"
    if mode == "llm":
        provider(root)
    elif mode == "manual":
        manual(root)
    else:
        no_llm(root)
    original_import = builtins.__import__
    def without_parser(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "taosc_llm.family" or (name == "family" and level == 1):
            raise AssertionError("historical exact-text collection must not import the parser")
        return original_import(name, globals, locals, fromlist, level)
    monkeypatch.setattr(builtins, "__import__", without_parser)
    row = collect(root)
    assert row["collection_error"] is None and row["predicate"] == "rax < 0"
    assert row["target_fixed"] == 1


@pytest.mark.parametrize("equivalent", [False, True])
def test_collector_clean_import_and_lazy_parser_never_load_execution_stack(tmp_path, equivalent):
    root = tmp_path / "run"
    report = evaluation("rax<0")
    report.pop("descriptor")
    predicate = "(rax < 0)" if equivalent else "rax<0"
    saved_provider_identity(root, report, predicate, layout="result-inline")
    original = (root / "run.json").read_bytes()
    checkout = Path(__file__).resolve().parents[3]
    code = '''import sys
sys.dont_write_bytecode = True
sys.path[:0] = sys.argv[1:4]
blocked = ("taosc_llm.dataset", "taosc_llm.evaluation", "taosc_llm.execution",
           "taosc_llm.context", "taosc_llm.preparation", "taosc_llm.provider",
           "taosc_llm.synthesis", "taosc_llm.publication", "binradar.native_exec")
class DenyExecutionImports:
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + ".") for name in blocked):
            raise AssertionError("execution-stack import: " + fullname)
sys.meta_path.insert(0, DenyExecutionImports())
def read_only(event, args):
    if event in ("subprocess.Popen", "os.system", "socket.__new__"):
        raise AssertionError("execution during collection: " + event)
sys.addaudithook(read_only)
from pathlib import Path
from taosc_llm.collect_results import RunSpec, collect_report
assert "taosc_llm.family" not in sys.modules
assert "binradar" not in sys.modules
row = collect_report(RunSpec("subject", Path(sys.argv[4])), cases=True)
assert row["collection_error"] is None, row["collection_error"]
assert row["target_fixed"] == 1 and row["predicate"] == sys.argv[5]
'''
    result = subprocess.run([sys.executable, "-I", "-c", code,
                             str(checkout / "utils/taosc-llm/src"), str(checkout),
                             str(checkout / "utils/sbsv"), str(root), predicate],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert (root / "run.json").read_bytes() == original


@pytest.mark.parametrize("mode", ["manual", "no-llm"])
def test_nonprovider_canonical_identity_preserves_saved_report_and_payload_checksum(tmp_path, mode):
    from taosc_llm.family import parse_candidate

    root = tmp_path / "run"
    report = evaluation("rax<0")
    report["descriptor"] = parse_candidate("ERM generic", "rax<0").descriptor
    if mode == "manual":
        save(root / "run.json", {"status": "not_rejected", "predicate": "(rax < 0)",
                                 "evaluation": report})
    else:
        reference = store(root, report)
        saved = store(root, {"engine": "taosc-llm-no-llm", "predicate": "(rax < 0)",
                             "evaluation": reference})
        segments = root / "segments"
        segments.mkdir()
        (segments / "00000001.jsonl").write_text(json.dumps(event("result", {"result": saved})) + "\n")
    original = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    row = collect(root)
    assert row["collection_error"] is None and row["predicate"] == "(rax < 0)"
    assert row["mode"] == mode and row["target_fixed"] == 1
    assert original == {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    if mode == "no-llm":
        assert hashlib.sha256((root / reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
        assert not (root / ".writer.lock").exists()


@pytest.mark.parametrize("patch_format,host,proposal", [
    ("ERM generic", "rax<0", "(rax < 0)"),
    ("ERM CWE-805", "s->rax >= i->begin && s->rax < i->end",
     "(s->rax >= i->begin && s->rax < i->end)"),
])
def test_publication_and_collection_share_identity_and_original_evaluation_hash(
        tmp_path, patch_format, host, proposal):
    from taosc_llm._report import encode_report
    from taosc_llm.family import parse_candidate
    from taosc_llm.publication import publish_candidate, validate_publication
    from test_context_tools import make_dataset

    dataset = make_dataset(tmp_path / "dataset", count=1, patch_format=patch_format)
    report = evaluation(host, cases=[case(domain="function")])
    descriptor = parse_candidate(patch_format, host).descriptor
    report.update(dataset_id=dataset.dataset_id, observation=dataset.observation_binding(),
                  descriptor=descriptor)
    report["cases"][0]["descriptor"] = descriptor
    original = encode_report(report)
    publication = publish_candidate(dataset, proposal, evaluation=report)
    root = tmp_path / "run"
    source = saved_provider_identity(root, report, proposal, layout="result-round")
    source.write_bytes(original)
    row = collect(root)
    assert row["collection_error"] is None and row["predicate"] == proposal
    assert row["target_status"] == "target_absent"
    assert source.read_bytes() == original
    assert hashlib.sha256(source.read_bytes()).hexdigest() == publication["evaluation_sha256"]
    validate_publication(dataset, publication, proposal, evaluation=json.loads(source.read_bytes()))


def test_selected_round_not_last_failed_candidate(tmp_path):
    root = provider(tmp_path / "run with spaces", selected=2,
                    cases=[case(outcome="other_crash")])
    save(root / "result" / "candidates" / "3" / "evaluation.json",
         evaluation("rax > 0", [case(outcome="target_crash")]))
    # Neither repeated synthesis report is needed on the compact-summary path.
    (root / "result" / "run.json").write_text("not JSON", encoding="utf-8")
    row = collect(root)
    assert row["collection_error"] is None
    assert row["selected_round"] == 2
    assert row["predicate"] == "rax < 0"
    assert row["target_status"] == "target_absent"
    assert row["target_fixed"] == 1
    assert row["candidate_other_crashes"] == 1
    assert row["legacy_quality"] == "rejected"
    assert row["evaluation_source"].endswith("candidates/2/evaluation.json")


@pytest.mark.parametrize('runner', [False, True])
def test_failed_provider_checkpoint_is_only_a_full_output_diagnostic(tmp_path, runner):
    root = tmp_path / 'failed'
    result_root = root / 'result' if runner else root
    if runner:
        save(root / 'run.json', {'engine': 'taosc-llm-run', 'mode': 'llm', 'status': 'failed', 'exit_code': 1})
    save(result_root / 'run.json', {'status': 'infrastructure_error', 'provider': {}, 'rounds': [],
         'checkpoint': {'predicate': 'rax < 0', 'publication_status': 'not_published', 'path': 'checkpoint.json'}})
    row = collect(root)
    assert row['collection_error'] is None and row['lifecycle'] == 'failed'
    assert row['target_status'] == 'no_candidate' and row['final_admission'] == 'not_evaluated'
    assert row['predicate'] is None and row['publication_status'] is None and row['selected_round'] is None
    for verbose in ('full', 'compact'):
        stream = io.StringIO()
        write_output(stream, 'json', [row], verbose=verbose)
        saved = json.loads(stream.getvalue())['rows'][0]
        if verbose == 'full':
            assert saved['checkpoint_predicate'] == 'rax < 0'
            assert saved['checkpoint_status'] == 'not_published'
        else:
            assert 'checkpoint_predicate' not in saved and 'checkpoint_status' not in saved


def test_failed_provider_keeps_incumbent_without_outer_pointers(tmp_path):
    root = tmp_path / "failed"
    save(root / "run.json", {"engine": "taosc-llm-run", "mode": "llm",
                             "status": "failed", "exit_code": 1, "error": "provider failed"})
    save(root / "result" / "run.json", {
        "status": "infrastructure_error", "provider": {}, "rounds": [{"status": "build_failed"}],
        "selected_round": 1, "proposal": {"decision": "candidate", "predicate": "rax < 0"},
        "verified": False, "binradar_verification": "not_run"})
    save(root / "result" / "candidates" / "1" / "evaluation.json", evaluation())
    row = collect(root)
    assert row["collection_error"] is None
    assert (row["lifecycle"], row["exit_code"]) == ("failed", 1)
    assert row["run_error"] == "provider failed"
    assert row["target_status"] == "target_absent"
    assert main(["--run-dir", str(root), "--format", "json", "--output", str(tmp_path / "out.json")]) == 0


def test_manual_reports_use_target_only_outcomes_and_separate_branch_metric(tmp_path):
    root = manual(tmp_path / "manual", cases=[
        case(outcome="other_crash"),
        case(1, baseline="other_crash", outcome="other_crash"),
        case(2, baseline="normal"),
        case(3, domain="function", baseline="target_crash", outcome="normal",
             original="unknown", capture="unavailable"),
    ])
    row = collect(root)
    assert row["collection_error"] is None
    assert row["mode"] == "manual"
    assert row["lifecycle"] == "finished"
    assert row["target_status"] == "target_absent"
    assert row["target_fixed"] == 2
    assert row["candidate_other_crashes"] == 2
    assert row["branch_regressions"] == row["branch_comparable"] == 1
    assert row["function_target_fixed"] == 1
    assert row["candidate_capture_incomplete"] == 1
    assert row["legacy_quality"] == "rejected"


@pytest.mark.parametrize("runner", [False, True])
def test_no_llm_saved_references_are_read_only_and_select_final_evaluation(tmp_path, runner):
    root = tmp_path / "journal with spaces"
    journal = root / "result" if runner else root
    reference = no_llm(journal, runner=runner)
    before = {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    row = collect(root)
    after = {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert after == before
    assert row["collection_error"] is None
    assert row["mode"] == "no-llm"
    assert row["publication_status"] == "matched"
    assert row["verified"] is False
    assert row["binradar_verification"] == "not_run"
    assert row["target_fixed"] == 1
    assert row["target_status"] == "target_absent"
    assert row["branch_regressions"] == row["branch_comparable"] == 1
    assert row["evaluation_source"] == str(journal / reference["path"])
    assert not (journal / ".writer.lock").exists()


def test_no_llm_checksum_failure_is_reported_without_erasing_other_rows(tmp_path):
    bad = tmp_path / "bad"
    reference = no_llm(bad)
    (bad / reference["path"]).write_text("{}", encoding="utf-8")
    good = manual(tmp_path / "good")
    output = tmp_path / "results.json"
    code = main(["--run-dir", str(bad), "--run-dir", str(good),
                 "--format", "json", "--output", str(output)])
    data = json.loads(output.read_text())
    assert code == 1
    assert len(data["rows"]) == 2
    assert "checksum mismatch" in data["rows"][0]["collection_error"]
    assert data["rows"][1]["target_status"] == "target_absent"
    assert data["summary"]["collection_errors"] == 1


@pytest.mark.parametrize("reference", [
    {"path": "../outside.json", "sha256": "a" * 64},
    {"path": "payloads/" + "a" * 64 + ".json", "sha256": "b" * 64},
])
def test_no_llm_escaping_or_mismatched_payload_reference_is_error(tmp_path, reference):
    root = tmp_path / "journal"
    no_llm(root)
    result = {"engine": "taosc-llm-no-llm", "predicate": "rax < 0", "evaluation": reference}
    selected = store(root, result)
    save(root / "run.json", {**result, "result_record": str(root / selected["path"])})
    row = collect(root)
    assert row["collection_status"] == "collection_error"
    assert row["candidate_known"] is None


def test_archived_no_llm_reports_do_not_require_native_capture_files(tmp_path):
    root = tmp_path / "journal"
    raw = b"saved native capture bytes, never parsed by collection"
    digest = hashlib.sha256(raw).hexdigest()
    capture_path = root / "payloads" / (digest + ".brch")
    capture_path.parent.mkdir(parents=True)
    report = evaluation()
    report["cases"][0]["capture"] = {"path": str(capture_path), "sha256": digest}
    reference = store(root, report)
    save(root / "run.json", {"engine": "taosc-llm-no-llm", "predicate": "rax < 0",
                             "evaluation": reference, "termination": "evaluation-budget-reached"})
    row = collect(root)
    assert row["collection_status"] == "collected"
    assert row["target_status"] == "target_absent"
    assert row["target_fixed"] == 1
    assert not capture_path.exists()


def test_discovery_resolves_list_paths_preserves_spaces_and_sorts_numerically(tmp_path, monkeypatch):
    lists = tmp_path / "lists"
    subject = lists / "package with spaces" / "CVE-1"
    work = subject / "workdir"
    for name in ("taosc-llm-out-10", "taosc-llm-out-00002", "taosc-llm-out-1",
                 "taosc-llm-out-11.tmp", "taosc-llm-out-error", "other-20"):
        (work / "out" / name).mkdir(parents=True)
    exp = lists / "exp.list"
    exp.write_text("package with spaces/CVE-1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    found = discover_runs(exp)
    assert [item.directory.name for item in found] == [
        "taosc-llm-out-1", "taosc-llm-out-00002", "taosc-llm-out-10"]
    assert all(item.subject == "package with spaces/CVE-1" for item in found)
    assert discover_runs(exp, runs="latest")[0].directory.name == "taosc-llm-out-10"


def test_latest_means_latest_run_not_latest_finished(tmp_path):
    subject = tmp_path / "subject"
    provider(subject / "workdir" / "out" / "taosc-llm-out-1")
    latest = provider(subject / "workdir" / "out" / "taosc-llm-out-2",
                      lifecycle="failed", exit_code=1)
    exp = tmp_path / "exp.list"
    exp.write_text("subject\n", encoding="utf-8")
    rows = collect_all(discover_runs(exp, runs="latest"))
    assert len(rows) == 1
    assert rows[0]["run_directory"] == str(latest)
    assert rows[0]["lifecycle"] == "failed"


def test_missing_workdirs_runs_and_single_formats_have_explicit_rows(tmp_path):
    (tmp_path / "empty" / "workdir").mkdir(parents=True)
    single = tmp_path / "single" / "workdir"
    single.mkdir(parents=True)
    (single / "patch-format").write_text("Single CWE-369\n", encoding="utf-8")
    exp = tmp_path / "exp.list"
    exp.write_text("missing\nempty\nsingle\n", encoding="utf-8")
    rows = collect_all(discover_runs(exp))
    assert [row["collection_status"] for row in rows] == ["missing_workdir", "missing_runs", "unsupported"]
    assert rows[0]["collection_error"] and rows[1]["collection_error"]
    assert rows[2]["collection_error"] is None
    assert all(row["target_status"] == "no_candidate" for row in rows)


def test_malformed_missing_selected_and_duplicate_cases_keep_other_runs(tmp_path):
    malformed = tmp_path / "malformed"
    malformed.mkdir()
    (malformed / "run.json").write_text("{", encoding="utf-8")
    missing = provider(tmp_path / "missing")
    (missing / "result" / "candidates" / "1" / "evaluation.json").unlink()
    duplicate = manual(tmp_path / "duplicate", cases=[case(), case()])
    good = manual(tmp_path / "good")
    specs = [RunSpec(path.name, path) for path in (malformed, missing, duplicate, good)]
    rows = collect_all(specs)
    assert [row["collection_status"] for row in rows] == ["collection_error"] * 3 + ["collected"]
    assert rows[1]["target_status"] == "not_observed"
    assert "duplicate" in rows[2]["collection_error"]
    assert rows[3]["target_fixed"] == 1


def test_parallel_collection_has_identical_order_and_rows(tmp_path):
    roots = [manual(tmp_path / name, cases=[case(outcome=outcome)]) for name, outcome in (
        ("z", "target_crash"), ("a", "other_crash"), ("m", "normal"))]
    specs = [RunSpec(root.name, root) for root in roots]
    assert collect_all(specs, jobs=2) == collect_all(specs, jobs=1)


@pytest.mark.parametrize("output_format,delimiter", [("csv", ","), ("tsv", "\t")])
@pytest.mark.parametrize("verbose", ["full", "compact"])
def test_tabular_columns_are_stable_and_quote_special_paths(tmp_path, output_format, delimiter, verbose):
    root = manual(tmp_path / 'run "quoted", with spaces', cases=[
        case(0, outcome="target_crash"),
        case(1, outcome="target_crash", domain="function"),
        case(2, outcome="target_crash", domain="function"),
        case(3),
    ])
    row = collect(root)
    stream = io.StringIO()
    write_output(stream, output_format, [row], verbose=verbose)
    reader = csv.DictReader(io.StringIO(stream.getvalue()), delimiter=delimiter)
    full = list(reader)
    assert full[0]["subject"] == "package/subject"
    assert "subject_id" not in reader.fieldnames
    assert "subject_id" not in row
    if verbose == "compact":
        assert {"observation_fallback", "observation_analysis_status", "target_status"} <= set(reader.fieldnames)
        assert "evaluation_source" not in reader.fieldnames
    assert full[0]["target_status"] == "target_present"

    stream = io.StringIO()
    write_output(stream, output_format, [row], include_subject_id=False, verbose=verbose)
    reduced_reader = csv.DictReader(io.StringIO(stream.getvalue()), delimiter=delimiter)
    saved = list(reduced_reader)
    assert reduced_reader.fieldnames == [key for key in reader.fieldnames if key != "subject"]
    assert saved == [{key: value for key, value in full[0].items() if key != "subject"}]
    assert saved[0]["candidate_known"] == "4"
    assert saved[0]["system_candidate_target_crashes"] == "1"
    assert saved[0]["function_candidate_target_crashes"] == "2"
    if verbose == "full":
        assert saved[0]["candidate_target_crashes"] == "3"
        assert saved[0]["run_directory"] == str(root)
        assert saved[0]["target_status"] == "target_present"


@pytest.mark.parametrize("output_format", ["json", "log"])
@pytest.mark.parametrize("verbose", ["full", "compact"])
def test_subject_omission_preserves_results_without_numeric_ids(tmp_path, output_format, verbose):
    row = collect(manual(tmp_path / "saved"))
    full = io.StringIO()
    reduced = io.StringIO()
    write_output(full, output_format, [row], verbose=verbose)
    write_output(reduced, output_format, [row], include_subject_id=False, verbose=verbose)
    if output_format == "json":
        expected = json.loads(full.getvalue())
        assert "subject_id" not in expected["rows"][0]
        assert expected["rows"][0].pop("subject") == "package/subject"
        assert json.loads(reduced.getvalue()) == expected
    else:
        if verbose == "full":
            assert "\npackage/subject / saved\n" in full.getvalue()
            assert "\nsaved\n" in reduced.getvalue()
        else:
            assert "saved" not in full.getvalue()
            assert "  subject: \"package/subject\"" in full.getvalue()
        assert "subject_id:" not in full.getvalue()
        assert "package/subject" not in reduced.getvalue()
        assert "  subject:" not in reduced.getvalue()
        assert full.getvalue().split("\nSummary: ")[1] == reduced.getvalue().split("\nSummary: ")[1]


def test_explicit_output_avoids_default_logs_and_stdout_is_clean(tmp_path, capsys):
    root = manual(tmp_path / "saved")
    output = tmp_path / "explicit.json"
    absent_exp = tmp_path / "unused" / "exp.list"
    args = ["--exp", str(absent_exp), "--run-dir", str(root), "--format", "json"]
    assert main([*args, "--output", str(output)]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert not (absent_exp.parent / "logs").exists()
    assert main([*args, "--output", "-"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["scope"] == "observed_cohort"
    assert data["summary"]["target_statuses"] == {"target_absent": 1}


def test_default_output_uses_exp_list_directory(tmp_path):
    root = manual(tmp_path / "saved")
    exp = tmp_path / "lists" / "exp.list"
    assert main(["--run-dir", str(root), "--exp", str(exp), "--format", "log"]) == 0
    files = list((exp.parent / "logs").glob("taosc-llm-results-*.log"))
    assert len(files) == 1


@pytest.mark.parametrize("verbose", ["full", "compact"])
def test_mode_filter_keeps_unknown_errors_but_excludes_other_modes(tmp_path, verbose):
    one = manual(tmp_path / "manual")
    two = provider(tmp_path / "llm")
    missing = tmp_path / "missing"
    output = tmp_path / "filtered.json"
    assert main(["--run-dir", str(one), "--run-dir", str(two), "--run-dir", str(missing),
                 "--mode", "llm", "--format", "json", "--verbose", verbose,
                 "--output", str(output)]) == 1
    rows = json.loads(output.read_text())["rows"]
    assert [row["mode"] for row in rows] == ["llm", "unknown"]


@pytest.mark.parametrize("verbose", ["full", "compact"])
def test_recorded_no_candidate_and_unknown_evidence_are_not_failures(tmp_path, verbose):
    abstained = tmp_path / "abstained"
    save(abstained / "run.json", {"provider": {}, "rounds": [], "status": "abstained",
                                  "proposal": {"decision": "abstain"}, "verified": False,
                                  "binradar_verification": "not_run",
                                  "observation_plan": {"analysis_status": "timeout", "slots": 0,
                                                       "k0_fallback": True}})
    unknown = manual(tmp_path / "unknown", cases=[case(outcome="unknown")])
    unknown_record = json.loads((unknown / "run.json").read_text())
    unknown_record["observation_plan"] = {"analysis_status": "timeout", "slots": 0, "k0_fallback": True}
    save(unknown / "run.json", unknown_record)
    output = tmp_path / "rows.json"
    assert main(["--run-dir", str(abstained), "--run-dir", str(unknown),
                 "--format", "json", "--verbose", verbose, "--output", str(output)]) == 0
    rows = json.loads(output.read_text())["rows"]
    assert [row["candidate_known"] for row in rows] == [None, 0]
    for domain in ("system", "function"):
        assert [row[f"{domain}_candidate_target_crashes"] for row in rows] == [None, 0]
    assert [row["target_status"] for row in rows] == ["no_candidate", "not_observed"]
    assert all(row["observation_fallback"] is True for row in rows)
    if verbose == "full":
        assert rows[0]["candidate_total"] is None


def test_residual_target_is_data_not_collection_failure(tmp_path):
    root = provider(tmp_path / "target-remaining", cases=[case(outcome="target_crash")])
    output = tmp_path / "target.json"
    assert main(["--run-dir", str(root), "--format", "json", "--output", str(output)]) == 0
    row = json.loads(output.read_text())["rows"][0]
    assert row["target_status"] == "target_present"
    assert row["target_remaining"] == 1
    assert row["collection_error"] is None


def test_completed_runner_missing_synthesis_differs_from_intentional_dataset_stop(tmp_path):
    missing = tmp_path / "missing"
    stopped = tmp_path / "dataset-only"
    warmed = tmp_path / "warm-only"
    for root, stop in ((missing, "synthesis"), (stopped, "dataset"), (warmed, "warm")):
        save(root / "run.json", {"engine": "taosc-llm-run", "mode": "llm",
                                 "status": "finished", "exit_code": 0,
                                 "options": {"stop_after": stop}})
    assert collect(missing)["collection_status"] == "collection_error"
    row = collect(stopped)
    assert row["collection_error"] is None
    assert row["target_status"] == "no_candidate"
    assert row["candidate_total"] is None
    warm_row = collect(warmed)
    assert warm_row["collection_error"] is None
    assert warm_row["target_status"] == "no_candidate"


def test_missing_runner_record_keeps_recoverable_candidate_and_reports_lifecycle_gap(tmp_path):
    root = tmp_path / "missing-runner"
    manual(root / "result")
    row = collect(root)
    assert row["collection_status"] == "collection_error"
    assert "runner record not found" in row["collection_error"]
    assert row["lifecycle"] == "unknown"
    assert row["exit_code"] is None
    assert row["target_status"] == "target_absent"


def test_saved_journal_symlinks_keep_payload_digest_checks(tmp_path):
    from taosc_llm.collect_results import _journal_result
    root = tmp_path / 'journal'
    reference = store(root, {'status': 'saved'})
    segments = root / 'segments'
    segments.mkdir()
    source = root / 'segment.jsonl'
    source.write_text(json.dumps(event('result', {'result': reference})) + '\n')
    (segments / '00000001.jsonl').symlink_to('../segment.jsonl')
    payload = root / reference['path']
    saved = root / 'saved.json'
    payload.rename(saved)
    payload.symlink_to('../saved.json')
    projected, _ = _journal_result(root)
    assert projected == {'status': 'saved'}
    saved.write_text('{}')
    with pytest.raises(ValueError, match='checksum mismatch'):
        _journal_result(root)


def test_negative_jobs_is_usage_error():
    with pytest.raises(SystemExit) as raised:
        main(["--jobs", "-1"])
    assert raised.value.code == 2


def selected_single(root, *, schema_version=5, observations=None):
    root.mkdir(parents=True)
    (root / "fixture.brpatched").write_bytes(b"fixed selected artifact")
    report = {"schema_version": 2 if schema_version >= 4 else 1,
              "status": "accepted", "observations": observations or []}
    if schema_version >= 4:
        report["acceptance_policy"] = "target-normal-v2" if schema_version == 5 else "target-normal-v1"
    save(root / "evaluation.json", report)
    (root / "patch-format").write_text("Single CWE-617")
    def reference(name):
        return {"path": name, "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest()}
    selected = {"schema_version": schema_version, "kind": "single-first-selection", "status": "selected",
                "selection": "single", "binary": "fixture", "patch_format": "Single CWE-617",
                "patch_location": "0x401000", "patch_destination": "0x401010",
                "evaluation": reference("evaluation.json"), "verified": False,
                "binradar_verification": "not_run"}
    if schema_version >= 4:
        selected["acceptance_policy"] = report["acceptance_policy"]
    if schema_version == 5:
        selected["normal_controls"] = 0
    selected["publication"] = {"kind": "single-patch", "status": "published",
                               "artifact": reference("fixture.brpatched"),
                               "verified": False, "binradar_verification": "not_run"}
    save(root / "patch-selection.json", selected)
    return selected


@pytest.mark.parametrize('name', ['fixture.brpatched', 'evaluation.json'])
def test_saved_single_symlinks_keep_digest_authenticated_identity(tmp_path, name):
    root = tmp_path / 'selection'
    selected_single(root)
    target = root / (name + '.saved')
    (root / name).rename(target)
    (root / name).symlink_to(target.name)
    assert collect(root)['collection_error'] is None
    target.write_bytes(b'changed archived bytes')
    row = collect(root)
    assert 'checksum mismatch' in row['collection_error'] and not row.get('verified')


@pytest.mark.parametrize("schema_version", [2, 3, 4, 5])
@pytest.mark.parametrize("lifecycle,status,verified,final", [
    ("finished", "verified", True, True), ("finished", "rejected", False, True),
    ("finished", "unavailable", False, True), ("failed", "failed", False, False),
    ("interrupted", "failed", False, False),
])
def test_fixed_single_collection_keeps_publication_separate_from_verification(
        tmp_path, lifecycle, status, verified, final, schema_version):
    # Historical records remain diagnostics; this does not invoke active selector admission.
    workdir = tmp_path / "selected"
    selected = selected_single(workdir, schema_version=schema_version)
    root = tmp_path / "run"
    save(root / "run.json", {"engine": "taosc-llm-run", "mode": "llm",
                            "status": lifecycle, "exit_code": 0 if lifecycle == "finished" else 1,
                            "error": "native failure" if lifecycle != "finished" else None,
                            "patch_selection": selected, "selection_workdir": str(workdir),
                            "publication": selected["publication"], "publication_status": "published",
                            "verified": verified, "binradar_verification": status,
                            "verification": {"status": status, "final_observed": final},
                            "observation_plan": {"source": "not_applicable", "reason": "selected-single"}})
    row = collect(root)
    assert row["collection_error"] is None
    assert row["mode"] == "single"
    assert row["predicate"] is None and row["publication_status"] == "published"
    assert row["artifact_kind"] == "single-patch" and row["patch_format"] == "Single CWE-617"
    assert row["artifact_path"] == str(workdir / "fixture.brpatched")
    assert row["artifact_sha256"] == selected["publication"]["artifact"]["sha256"]
    assert row["lifecycle"] == lifecycle and row["verified"] is verified
    assert row["binradar_verification"] == row["verification_status"] == status
    assert row["final_observed"] is final and row["final_admission"] == "fixed-artifact"
    assert row["observation_plan_source"] == "not_applicable"
    assert row["observation_plan_reason"] == "selected-single"
    assert row["observation_fallback"] is None and row["observation_analysis_status"] is None
    assert row["target_status"] == "not_observed" and row["candidate_total"] is None
    assert row["evaluation_source"] == str(workdir / "evaluation.json")


@pytest.mark.parametrize("requested_mode", ["no-llm", "manual", "llm"])
@pytest.mark.parametrize("collected_mode", ["single", "no-llm", "manual", "llm"])
def test_single_runner_cli_filters_actual_artifact_not_requested_synthesis_mode(
        tmp_path, requested_mode, collected_mode):
    workdir = tmp_path / "selected"
    selected = selected_single(workdir)
    root = tmp_path / "run"
    record = {"engine": "taosc-llm-run", "mode": requested_mode,
              "status": "interrupted", "exit_code": 130,
              "patch_selection": selected, "selection_workdir": str(workdir),
              "publication": selected["publication"], "publication_status": "published",
              "verified": False, "binradar_verification": "failed",
              "verification": {"status": "failed", "final_observed": False}}
    save(root / "run.json", record)
    before = (root / "run.json").read_bytes()
    output = tmp_path / "collected.json"
    assert main(["--run-dir", str(root), "--mode", collected_mode,
                 "--format", "json", "--output", str(output)]) == 0
    rows = json.loads(output.read_text())["rows"]
    if collected_mode == "single":
        assert len(rows) == 1
        assert rows[0]["mode"] == "single" and rows[0]["selection"] == "single"
        assert rows[0]["lifecycle"] == "interrupted"
        assert rows[0]["verified"] is False and rows[0]["verification_status"] == "failed"
    else:
        assert rows == []
    assert (root / "run.json").read_bytes() == before


def test_single_mode_finds_mutation_attempt_without_promoting_it_to_final(tmp_path):
    selected = tmp_path / 'fixture/patch'
    marker = selected_single(selected)
    root = selected / 'out/post-patch-single-00001'
    run = {'engine': 'taosc-llm-run', 'mode': 'single', 'status': 'finished', 'exit_code': 0,
           'patch_selection': marker, 'selection_workdir': str(selected), 'verified': False,
           'binradar_verification': 'rejected',
           'verification': {'kind': 'mutation', 'status': 'rejected', 'final_observed': False,
                            'reason': 'same-crash', 'iteration': 3,
                            'coverage': {'binradar-coverage': 'partial', 'stop-reason': 'wall-time-reached',
                                         'observed': 2, 'mutation-committed': 2}}}
    save(root / 'run.json', run)
    exp = tmp_path / 'exp.list'
    exp.write_text('fixture\nother\n')
    save(tmp_path / 'other/patch/patch-selection.json', {'status': 'selected', 'selection': 'erm'})
    output = tmp_path / 'result.json'
    assert main(['--exp', str(exp), '--workdir', 'patch', '--mode', 'single', '--format', 'json',
                 '--output', str(output)]) == 0
    row, = json.loads(output.read_text())['rows']
    assert row['binradar_verification'] == 'rejected' and row['verified'] is row['final_observed'] is False
    assert (row['mutation_reason'], row['mutation_iteration']) == ('same-crash', 3)
    assert (row['mutation_coverage'], row['mutation_observed']) == ('partial', 2)
    assert row['target_status'] == 'not_observed'
    save(root / 'run.json', dict(run, verified=True))
    invalid = collect(root)
    assert invalid['collection_error'] and invalid['verified'] is None


def test_selected_single_without_runner_is_not_an_unsupported_or_verified_run(tmp_path):
    subject_root = tmp_path / "subject"
    workdir = subject_root / "workdir-patch"
    selected_single(workdir)
    exp = tmp_path / "experiment.list"
    exp.write_text("subject\n")
    specs = discover_runs(exp, workdir="workdir-patch")
    assert len(specs) == 1 and specs[0].directory == workdir
    row = collect_all(specs)[0]
    assert row["collection_error"] is None and row["lifecycle"] == "selected"
    assert row["mode"] == "single" and row["publication_status"] == "published"
    assert row["verified"] is False and row["binradar_verification"] == "not_run"
    assert row["final_observed"] is False and row["predicate"] is None
    output = tmp_path / "collected.json"
    assert main(["--exp", str(exp), "--workdir", "workdir-patch", "--mode", "single",
                 "--format", "json", "--output", str(output)]) == 0
    assert json.loads(output.read_text())["rows"] == [row]


def test_current_single_diagnostics_do_not_invent_observed_metrics(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("saved reporting must not authenticate runtime inputs or execute targets")
    monkeypatch.setattr("binradar.patch_selection.load_patch_selection", forbidden)
    monkeypatch.setattr("binradar.patch_execution.observe", forbidden)
    monkeypatch.setattr("taosc_llm.dataset.load_dataset", forbidden)
    root = tmp_path / "selected"
    observations = [
        {"id": 1, "scope": "target", "status": "repaired",
         "candidate": {"outcome": "normal", "branches": [1]}},
        {"id": 2, "scope": "normal", "status": "preserved",
         "candidate": {"outcome": "normal"}},
        {"id": 3, "scope": "other-crash", "status": "diagnostic",
         "candidate": {"outcome": "crash", "fault_addr": 123}},
        {"id": 4, "scope": "other-crash", "status": "unavailable",
         "reason": "timeout", "candidate": None},
    ]
    selected_single(root, observations=observations)
    before = {path.name: path.read_bytes() for path in root.iterdir()}
    row = collect(root)
    assert row["collection_error"] is None
    assert row["publication_status"] == "published"
    assert row["verified"] is False and row["binradar_verification"] == "not_run"
    assert row["final_admission"] == "fixed-artifact" and row["final_observed"] is False
    # Fixed native artifacts are not predicate evaluations; do not fabricate
    # neutral captures or turn diagnostic/unknown observations into successes.
    assert row["target_status"] == "not_observed"
    for field in ("candidate_total", "candidate_known", "candidate_normal", "target_fixed",
                  "branch_comparable", "branch_regressions"):
        assert row[field] is None
    assert json.loads((root / "evaluation.json").read_text())["observations"] == observations
    assert before == {path.name: path.read_bytes() for path in root.iterdir()}


def test_current_erm_selection_reports_saved_candidate_without_runtime_authentication(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("saved reporting must not reload datasets or rerank selections")
    monkeypatch.setattr("binradar.patch_selection.load_patch_selection", forbidden)
    monkeypatch.setattr("taosc_llm.dataset.load_dataset", forbidden)
    root = provider(tmp_path / "run", selected=2,
                    cases=[case(), case(1, outcome="unknown", baseline="normal")])
    path = root / "run.json"
    record = json.loads(path.read_text())
    record["patch_selection"] = {
        "schema_version": 4, "kind": "single-first-selection", "status": "selected",
        "selection": "erm", "acceptance_policy": "target-normal-v1",
        "patch_format": "ERM generic", "concrete_run": "unavailable-archived-run",
    }
    save(path, record)
    before = path.read_bytes()
    row = collect(root)
    assert row["collection_error"] is None
    assert row["mode"] == "llm" and row["selected_round"] == 2
    assert row["candidate_known"] == row["candidate_unknown"] == 1
    assert row["candidate_normal"] == row["target_fixed"] == 1
    assert row["verified"] is False and row["binradar_verification"] == "not_run"
    assert path.read_bytes() == before


@pytest.mark.parametrize("name", ["fixture.brpatched", "evaluation.json"])
def test_collector_detects_changed_selected_single_evidence(tmp_path, name):
    selected_single(tmp_path / "selected")
    (tmp_path / "selected" / name).write_bytes(b"tampered")
    row = collect(tmp_path / "selected")
    assert row["collection_status"] == "collection_error"
    assert "checksum mismatch" in row["collection_error"]
    assert row["predicate"] is None and row["artifact_kind"] == "single-patch"


def test_saved_report_projects_target_to_normal_not_all_target_fixes(tmp_path):
    cases = [
        case(0, baseline='normal', original='target_crash', comparison='equal'),
        case(1, baseline='normal', original='target_crash', outcome='other_crash'),
        case(2, baseline='target_crash', original='unknown'),
        case(3, baseline='target_crash', original='normal'),
        case(0, domain='function', baseline='normal', original='target_crash'),
        case(1, domain='function', baseline='target_crash', original='normal'),
        case(2, domain='function', baseline='normal', original='target_crash'),
    ]
    cases[1]['report']['candidate']['reason'] = 'saved-other-crash'
    cases[4]['report']['candidate']['artifact_sha256'] = 'unrelated-artifact'
    cases[6]['report']['original_baseline']['applicable'] = True
    root = manual(tmp_path / 'saved', cases=cases)
    spec = RunSpec('package/subject', root)
    legacy = collect_run(spec)
    summary = collect_report(spec)
    report = collect_report(spec, cases=True)
    assert {key: report[key] for key in legacy} == legacy
    assert {key: summary[key] for key in legacy} == legacy
    assert report['target_fixed'] == 4
    assert report['target_normal'] == 3
    assert report['system_target_normal'] == 1
    assert report['function_target_normal'] == 2
    assert summary['case_rows'] == []
    assert report['dependencies'] == ()
    assert report['case_rows'] == [
        {'case_id': 'system:0', 'domain': 'system', 'baseline': 'target_crash',
         'outcome': 'normal', 'branch': 'equal', 'activation': 'fired', 'reason': ''},
        {'case_id': 'system:1', 'domain': 'system', 'baseline': 'target_crash',
         'outcome': 'other_crash', 'branch': 'different', 'activation': 'fired',
         'reason': 'saved-other-crash'},
        {'case_id': 'system:2', 'domain': 'system', 'baseline': 'unknown',
         'outcome': 'normal', 'branch': 'unavailable', 'activation': 'fired', 'reason': ''},
        {'case_id': 'system:3', 'domain': 'system', 'baseline': 'normal',
         'outcome': 'normal', 'branch': 'unavailable', 'activation': 'fired', 'reason': ''},
        {'case_id': 'function:0', 'domain': 'function', 'baseline': 'normal',
         'outcome': 'normal', 'branch': 'unavailable', 'activation': 'fired', 'reason': ''},
        {'case_id': 'function:1', 'domain': 'function', 'baseline': 'target_crash',
         'outcome': 'normal', 'branch': 'unavailable', 'activation': 'fired', 'reason': ''},
        {'case_id': 'function:2', 'domain': 'function', 'baseline': 'target_crash',
         'outcome': 'normal', 'branch': 'different', 'activation': 'fired', 'reason': ''},
    ]


def test_saved_report_erm_metadata_does_not_change_collector_or_cli(tmp_path):
    root = provider(tmp_path / 'runner', selected=2)
    path = root / 'run.json'
    record = json.loads(path.read_text())
    metadata = {'patch_format': 'ERM generic', 'patch_location': '0x401000',
                'patch_destination': '0x401010'}
    record['patch_selection'] = {'selection': 'erm', **metadata}
    save(path, record)
    before = path.read_bytes()
    spec = RunSpec('package/subject', root)
    legacy = collect_run(spec)
    report = collect_report(spec, cases=True)
    assert {key: report[key] for key in metadata} == metadata
    assert all(legacy[key] is None for key in metadata)
    assert {key: report[key] for key in legacy if key not in metadata} == {
        key: value for key, value in legacy.items() if key not in metadata}
    assert report['dependencies'] == (root / 'result' / 'candidates' / '2' / 'evaluation.json',)
    output = tmp_path / 'collector.json'
    assert main(['--run-dir', str(root), '--format', 'json', '--output', str(output)]) == 0
    cli = json.loads(output.read_text())['rows'][0]
    assert set(cli) == set(legacy)
    assert all(cli[key] is None for key in metadata)
    assert not {'target_normal', 'system_target_normal', 'function_target_normal',
                'case_rows', 'dependencies'} & cli.keys()
    assert path.read_bytes() == before


def test_saved_report_reads_selected_evaluation_once_and_ignores_history(tmp_path, monkeypatch):
    root = provider(tmp_path / 'runner', selected=2)
    selected = root / 'result' / 'candidates' / '2' / 'evaluation.json'
    forbidden = {
        root / 'result' / 'run.json', root / 'synthesis.json',
        root / 'result' / 'candidates' / '1' / 'evaluation.json',
        root / 'result' / 'candidates' / '3' / 'evaluation.json',
    }
    for path in forbidden:
        save(path, {'unrelated': 'must not be opened'})
    reads = []
    original = Path.read_bytes
    def read_bytes(path):
        assert path not in forbidden
        reads.append(path)
        return original(path)
    monkeypatch.setattr(Path, 'read_bytes', read_bytes)
    report = collect_report(RunSpec('subject', root), cases=True)
    assert report['collection_error'] is None
    assert report['target_normal'] == 1
    assert report['dependencies'] == (selected,)
    assert reads == [root / 'run.json', selected]


@pytest.mark.parametrize('evidence', ['missing', 'corrupt', 'invalid-cases'])
def test_saved_report_failed_selected_llm_keeps_dependency_and_no_cases(tmp_path, evidence):
    root = provider(tmp_path / 'runner')
    selected = root / 'result' / 'candidates' / '1' / 'evaluation.json'
    if evidence == 'missing':
        selected.unlink()
    elif evidence == 'corrupt':
        selected.write_text('{bad json')
    else:
        save(selected, evaluation(cases=[case(), case()]))
    report = collect_report(RunSpec('subject', root), cases=True)
    assert report['collection_status'] == 'collection_error'
    assert report['target_normal'] is None
    assert report['system_target_normal'] is None
    assert report['function_target_normal'] is None
    assert report['case_rows'] == []
    assert report['dependencies'] == (selected,)


@pytest.mark.parametrize('broken', [None, 'result-missing', 'result-corrupt',
                                    'evaluation-missing', 'evaluation-corrupt'])
def test_saved_report_no_llm_tracks_selected_payloads_even_when_broken(tmp_path, broken):
    root = tmp_path / 'runner'
    journal = root / 'result'
    reference = no_llm(journal, runner=True)
    selected = journal / reference['path']
    record = json.loads((root / 'run.json').read_text())
    result = Path(record['synthesis']['result_record'])
    if broken is not None:
        path = result if broken.startswith('result-') else selected
        if broken.endswith('-missing'):
            path.unlink()
        else:
            path.write_bytes(b'{}')
    report = collect_report(RunSpec('subject', root), cases=True)
    assert result in report['dependencies']
    if broken is None or broken.startswith('evaluation-'):
        assert report['dependencies'] == (result, selected)
    else:
        assert report['dependencies'] == (result,)
    if broken is None:
        assert report['collection_error'] is None
        assert report['target_normal'] == 1
        assert [row['case_id'] for row in report['case_rows']] == ['system:0', 'system:1']
    else:
        assert report['collection_status'] == 'collection_error'
        assert report['target_normal'] is None
        assert report['case_rows'] == []


def test_saved_report_journal_dependencies_cover_scanned_segments_not_old_payloads(tmp_path):
    root = tmp_path / 'journal'
    reference = no_llm(root)
    first = root / 'segments' / '00000001.jsonl'
    selected_result = json.loads(first.read_text().splitlines()[0])['data']['result']
    old = store(root, {'unrelated': 'historical-payload'})
    report = collect_report(RunSpec('subject', root), cases=True)
    assert report['collection_error'] is None
    assert report['target_normal'] == 1
    assert {root / 'segments', first, root / 'segments' / '00000002.jsonl',
            root / selected_result['path'], root / reference['path']} <= set(report['dependencies'])
    assert root / old['path'] not in report['dependencies']
    assert all(isinstance(path, Path) for path in report['dependencies'])


def test_saved_report_recoverable_runner_gap_keeps_counts_but_not_case_rows(tmp_path):
    root = tmp_path / 'missing-runner'
    manual(root / 'result')
    spec = RunSpec('subject', root)
    legacy = collect_run(spec)
    report = collect_report(spec, cases=True)
    assert {key: report[key] for key in legacy} == legacy
    assert report['collection_status'] == 'collection_error'
    assert report['target_normal'] == 1
    assert report['case_rows'] == []
    assert root / 'result' / 'run.json' in report['dependencies']


def test_saved_report_single_keeps_fixed_artifact_checks_without_predicate_metrics(tmp_path):
    root = tmp_path / 'single'
    selected_single(root)
    spec = RunSpec('subject', root)
    legacy = collect_run(spec)
    report = collect_report(spec, cases=True)
    assert {key: report[key] for key in legacy} == legacy
    assert report['target_normal'] is None
    assert report['system_target_normal'] is None
    assert report['function_target_normal'] is None
    assert report['case_rows'] == []
    assert report['dependencies'] == (root / 'patch-selection.json',
                                      root / 'fixture.brpatched', root / 'evaluation.json')
    (root / 'fixture.brpatched').write_bytes(b'tampered')
    failed = collect_report(spec, cases=True)
    assert failed['collection_status'] == 'collection_error'
    assert 'checksum mismatch' in failed['collection_error']
    assert root / 'fixture.brpatched' in failed['dependencies']
    assert failed['case_rows'] == []


def test_saved_report_empty_unknown_and_rejected_evidence_are_not_normal_repairs(tmp_path):
    absent = tmp_path / 'absent'
    save(absent / 'run.json', {'provider': {}, 'rounds': [], 'status': 'abstained'})
    empty = manual(tmp_path / 'empty', cases=[])
    unknown = manual(tmp_path / 'unknown', cases=[case(outcome='unknown')])
    unobserved = manual(tmp_path / 'unobserved', cases=[{'case_id': 'system:0', 'domain': 'system'}])
    trapped_case = case(baseline='normal', original='target_crash')
    trapped_case['report']['activation']['status'] = 'trapped'
    trapped = manual(tmp_path / 'trapped', cases=[trapped_case])
    for root, count, ids in ((absent, None, []), (empty, 0, []),
                             (unknown, 0, ['system:0']), (unobserved, 0, []),
                             (trapped, 1, ['system:0'])):
        report = collect_report(RunSpec('subject', root), cases=True)
        assert report['collection_error'] is None
        assert report['target_normal'] == count
        assert [row['case_id'] for row in report['case_rows']] == ids
        if root == trapped:
            assert report['final_admission'] == 'rejected-predicate-trap'
            assert report['case_rows'][0]['activation'] == 'trapped'
            assert report['case_rows'][0]['branch'] == 'unavailable'


def saved_gpe_publication(*, gaps=False, excluded=False, origin='manual'):
    """Current publication/Report.to_dict/Report.summary shapes, no native imports."""
    candidate = {'id': 'c' * 64, 'statement': 'if (rax == 0) goto error_handling;',
                 'descriptor': '0100', 'origin': origin}
    qualification = {'accepted': True, 'repairs': 1} if origin == 'fixed' else {}
    rows = [
        {'id': 'system:0', 'domain': 'system', 'scope': 'target', 'outcome': 'normal',
         'hits': 1, 'fired': True, 'trapped': False, 'regression': None,
         'reason': None, 'case_identity': 'input-0', 'evidence_id': 'evidence-0'},
        {'id': 'system:1', 'domain': 'system', 'scope': 'normal', 'outcome': 'normal',
         'hits': 1, 'fired': False, 'trapped': False, 'regression': False,
         'reason': None, 'case_identity': 'input-1', 'evidence_id': 'evidence-1'},
        {'id': 'function:0', 'domain': 'function', 'scope': 'target',
         'outcome': None if gaps else 'other-crash', 'hits': None if gaps else 2,
         'fired': False if gaps else True, 'trapped': False, 'regression': None,
         'reason': 'timeout' if gaps else None,
         'case_identity': 'mutation-0', 'evidence_id': 'evidence-2'},
    ]
    exclusions = [{'domain': 'FUNCTION', 'reason': 'missing-neutral', 'case_id': 'function:1'}] if excluded else []
    identity = {'generation_id': 'g' * 64, 'context': 'x' * 64,
                'epoch_id': 'epoch-1', 'scope_digest': 's' * 64, 'evaluation_id': 'e' * 64}
    report = {'format': 'gpe-synthesis-v1', **identity, 'candidate': candidate,
              'mode': 'host', 'rows': rows, 'exclusions': exclusions,
              'rejected': False, 'trap_witness': None, 'qualification': qualification,
              'oracle_basis': {'system': 'qasan', 'function': 'native'}, 'verified': False}
    system = {'total': 2, 'known_outcomes': 2, 'unknown_outcomes': 0, 'target_crashes': 0,
              'other_crashes': 0, 'comparable': 1, 'regressions': 0, 'normal_fires': 0,
              'repairs': 1, 'traps': 0, 'gaps': 0, 'excluded': 0}
    function = {'total': 1, 'known_outcomes': 0 if gaps else 1,
                'unknown_outcomes': 1 if gaps else 0, 'target_crashes': 0,
                'other_crashes': 0 if gaps else 1, 'comparable': 0, 'regressions': 0,
                'normal_fires': 0, 'repairs': 0, 'traps': 0, 'gaps': 1 if gaps else 0,
                'excluded': 1 if excluded else 0}
    summary = {'total': 3, 'domains': {'system': system, 'function': function},
               'excluded': len(exclusions), 'known_trap_rejected': False,
               'fixed_qualification': qualification, 'oracle_basis': report['oracle_basis'],
               'verified': False}
    return {'format': 'gpe-synthesis-publication-v1', 'kind': 'gpe-direct-candidate',
            'status': 'published', **identity, 'candidate': candidate, 'origins': [origin],
            'descriptor': candidate['descriptor'],
            'selector': {'mode': 'direct', 'id': 1, 'iteration': 0,
                         'descriptor': candidate['descriptor'], 'verified': False},
            'artifact': {'path': '/archived/missing/program.brgpatched', 'sha256': 'a' * 64},
            'generation_manifest': {'path': '/archived/missing/generation.json', 'sha256': 'b' * 64},
            'candidate_manifest': {'path': '/archived/missing/candidate.brgm', 'sha256': 'd' * 64},
            'evaluation_status': 'not_rejected', 'evaluation_sha256': 'e' * 64,
            'report': report, 'summary': summary, 'coverage': 'partial' if gaps or excluded else 'complete',
            'verified': False, 'verification': 'not_run', 'binradar_verification': 'not_run'}


def saved_gpe_subject(publication=None, *, status='evaluated'):
    return {'format': 'gpe-subject-result-v1', 'status': status,
            'candidate': publication, 'reason': 'final-pool-reconciled' if status == 'evaluated' else status,
            'reconciled': status in ('evaluated', 'no_candidate'),
            'generation_id': 'g' * 64, 'epoch_id': 'epoch-1', 'final_epoch': 'epoch-1',
            'last_completed_epoch': 'epoch-1',
            'closure': {'warm': {'states': {'usable': 3}}, 'gaps': {},
                        'exclusions': 0 if publication is None else publication['summary']['excluded']},
            'archive': {'state': 'paused'},
            'budget': {'elapsed': 7.5, 'evaluations': 4, 'max_evaluations': 8,
                       'search_seconds': 2.0, 'reconcile_seconds': 0.5},
            'cleanup_gaps': {}, 'elapsed_seconds': 7.5,
            'coverage': ('partial' if status in ('partial', 'infrastructure_error') else
                         'unavailable' if publication is None else publication['coverage']),
            'verified': False, 'verification': 'not_run', 'binradar_verification': 'not_run'}


@pytest.mark.parametrize('subject', [False, True])
@pytest.mark.parametrize('origin', ['fixed', 'manual', 'no-llm', 'llm'])
@pytest.mark.parametrize('gaps,excluded', [(False, False), (True, False), (False, True)])
def test_saved_gpe_reports_keep_native_summary_semantics_and_distinct_identity(
        tmp_path, subject, origin, gaps, excluded):
    publication = saved_gpe_publication(gaps=gaps, excluded=excluded, origin=origin)
    root = tmp_path / 'saved'
    source = save(root / ('result.json' if subject else 'candidate.json'),
                  saved_gpe_subject(publication) if subject else publication)
    row = collect_report(RunSpec('subject', root), cases=True)
    assert row['collection_error'] is None
    assert row['mode'] == 'gpe'
    assert row['workflow'] == ('gpe-subject' if subject else 'gpe-publication')
    assert row['format'] == ('gpe-subject-result-v1' if subject else 'gpe-synthesis-publication-v1')
    assert row['candidate_role'] == 'selected' and row['candidate_id'] == publication['candidate']['id']
    assert row['candidate_statement'] == publication['candidate']['statement']
    assert row['candidate_origin'] == origin and row['candidate_origins'] == [origin]
    assert row['descriptor'] == publication['descriptor']
    assert row['generation_id'] == publication['generation_id']
    assert row['epoch_id'] == publication['epoch_id'] and row['scope_digest'] == publication['scope_digest']
    assert row['gpe_summary'] == publication['summary']
    assert row['gpe_summary']['domains']['system']['repairs'] == 1
    assert row['gpe_summary']['domains']['function']['other_crashes'] == (0 if gaps else 1)
    assert row['gpe_summary']['domains']['function']['comparable'] == 0
    assert row['coverage'] == ('partial' if gaps or excluded else 'complete')
    assert row['verified'] is False and row['final_observed'] is False
    assert row['verification_status'] == row['binradar_verification'] == 'not_run'
    assert row['final_admission'] == 'not_applicable'
    assert row['predicate'] is row['selection'] is row['verification_kind'] is None
    assert row['candidate_total'] is row['target_baselines'] is row['branch_comparable'] is None
    assert row['target_status'] == 'not_observed' and row['case_rows'] == []
    assert row['evaluation_source'] == str(source)
    assert row['dependencies'] == ((source,) if subject else (root / 'result.json', source))
    if subject:
        assert row['lifecycle'] == 'finished' and row['reconciled'] is True
        assert row['budget']['evaluations'] == 4 and row['closure']['exclusions'] == int(excluded)


def test_saved_gpe_additive_diagnostics_preserve_required_publication_checks(tmp_path):
    record = saved_gpe_publication()
    record['summary']['diagnostics'] = {'search_attempts': 4}
    record['summary']['domains']['system']['diagnostic_observations'] = 7
    root = tmp_path / 'saved'
    save(root / 'candidate.json', record)
    row = collect(root)
    assert row['collection_error'] is None and row['candidate_role'] == 'selected'
    assert row['gpe_summary']['diagnostics'] == {'search_attempts': 4}
    record['summary']['domains']['system']['repairs'] = 2
    save(root / 'candidate.json', record)
    assert 'disagrees' in collect(root)['collection_error']
    record['summary']['domains']['system']['repairs'] = 1
    record['report']['scope_digest'] = 'wrong-scope'
    save(root / 'candidate.json', record)
    assert 'scope_digest mismatch' in collect(root)['collection_error']


@pytest.mark.parametrize('status,reconciled', [('partial', False), ('evaluated', False),
                                               ('infrastructure_error', False)])
def test_saved_gpe_unreconciled_candidate_is_only_a_stale_checkpoint(tmp_path, status, reconciled):
    root = tmp_path / 'checkpoint'
    publication = saved_gpe_publication()
    result = saved_gpe_subject(publication, status=status)
    result.update(reconciled=reconciled, final_epoch='epoch-2', epoch_id='epoch-2',
                  coverage='partial', checkpoint='/archived/missing/checkpoint.json')
    save(root / 'result.json', result)
    row = collect_report(RunSpec('subject', root), cases=True)
    assert row['collection_error'] is None
    assert row['candidate_role'] == 'checkpoint' and row['candidate_id'] is None
    assert row['candidate_statement'] is row['publication_status'] is row['gpe_summary'] is None
    assert row['checkpoint_candidate_id'] == publication['candidate']['id']
    assert row['checkpoint_statement'] == publication['candidate']['statement']
    assert row['checkpoint_epoch_id'] == 'epoch-1' and row['epoch_id'] == 'epoch-2'
    assert row['gpe_checkpoint_summary'] == publication['summary']
    assert row['predicate'] is row['artifact_path'] is None
    assert row['verified'] is False and row['final_admission'] == 'not_applicable'
    assert row['lifecycle'] == ('failed' if status == 'infrastructure_error' else 'partial')


@pytest.mark.parametrize('status,lifecycle', [('no_candidate', 'finished'), ('partial', 'partial'),
                                              ('infrastructure_error', 'failed')])
def test_saved_gpe_no_candidate_and_infrastructure_are_separate_quality_outcomes(tmp_path, status, lifecycle):
    root = tmp_path / status
    save(root / 'result.json', saved_gpe_subject(status=status))
    # A stale sidecar must never override the terminal subject result.
    save(root / 'candidate.json', saved_gpe_publication())
    row = collect_report(RunSpec('subject', root))
    assert row['collection_error'] is None and row['lifecycle'] == lifecycle
    assert row['synthesis_status'] == status and row['candidate_role'] == 'none'
    assert row['candidate_id'] is row['publication_status'] is None
    assert row['target_status'] == 'no_candidate' and row['candidate_total'] is None
    assert row['verified'] is False and row['binradar_verification'] == 'not_run'
    assert row['dependencies'] == (root / 'result.json',)
    assert (row['run_error'] is not None) == (status == 'infrastructure_error')


@pytest.mark.parametrize('path,value', [
    (('verified',), True), (('verification',), 'verified'),
    (('binradar_verification',), 'not_rejected'), (('final_observed',), True),
    (('verification_status',), 'verified'),
    (('report', 'verified'), True), (('summary', 'verified'), True),
    (('selector', 'verified'), True), (('selector', 'descriptor'), 'ff'),
    (('report', 'scope_digest'), 'different'), (('report', 'candidate', 'id'), 'different'),
    (('origins',), ['llm']), (('coverage',), None), (('artifact', 'sha256'), 'bad'),
    (('report', 'rows', 0, 'outcome'), 'target_crash'),
    (('report', 'rows', 0, 'trapped'), True),
    (('report', 'rows', 0, 'hits'), -1), (('report', 'rows', 0, 'regression'), 'equal'),
    (('report', 'rows', 1, 'id'), 'system:0'),
    (('summary', 'domains', 'system', 'repairs'), 2),
    (('summary', 'domains', 'system', 'comparable'), True),
])
def test_saved_gpe_malformed_or_contradictory_publications_are_per_run_errors(tmp_path, path, value):
    record = saved_gpe_publication()
    # Detach the report's candidate/summary dictionaries just as saved JSON does.
    record = json.loads(json.dumps(record))
    node = record
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    bad = tmp_path / 'bad'
    save(bad / 'candidate.json', record)
    good = manual(tmp_path / 'legacy')
    rows = collect_all([RunSpec('bad', bad), RunSpec('legacy', good)])
    assert rows[0]['collection_status'] == 'collection_error'
    assert 'ValueError:' in rows[0]['collection_error']
    assert rows[0]['candidate_id'] is rows[0]['publication_status'] is None
    assert rows[0]['verified'] is False
    assert rows[1]['collection_error'] is None and rows[1]['target_fixed'] == 1


@pytest.mark.parametrize('change', ['missing-coverage', 'missing-candidate', 'verified',
                                     'bad-budget', 'bad-reconciled', 'wrong-generation',
                                     'wrong-final-epoch', 'incomplete-final-epoch',
                                     'no-candidate-contradiction', 'complete-with-gaps'])
def test_saved_gpe_malformed_subject_accounting_is_not_a_selected_winner(tmp_path, change):
    root = tmp_path / change
    record = saved_gpe_subject(saved_gpe_publication())
    if change == 'missing-coverage':
        del record['coverage']
    elif change == 'missing-candidate':
        del record['candidate']
    elif change == 'verified':
        record['verified'] = True
    elif change == 'bad-budget':
        record['budget']['evaluations'] = -1
    elif change == 'bad-reconciled':
        record['reconciled'] = 1
    elif change == 'wrong-generation':
        record['generation_id'] = 'different'
    elif change == 'wrong-final-epoch':
        record['final_epoch'] = 'epoch-2'
    elif change == 'incomplete-final-epoch':
        record['last_completed_epoch'] = 'epoch-0'
    elif change == 'no-candidate-contradiction':
        record['status'] = 'no_candidate'
    else:
        record['closure']['gaps'] = {'resident': 'producer-failed'}
    save(root / 'result.json', record)
    row = collect_report(RunSpec('subject', root))
    assert row['collection_status'] == 'collection_error' and row['collection_error']
    assert row['candidate_id'] is row['publication_status'] is None
    assert row['verified'] is False and row['case_rows'] == []


@pytest.mark.parametrize('missing', ['coverage', 'outcome', 'hits', 'regression'])
def test_saved_gpe_missing_evidence_fields_are_not_fabricated(tmp_path, missing):
    record = saved_gpe_publication()
    if missing == 'coverage':
        del record[missing]
    else:
        del record['report']['rows'][0][missing]
    root = tmp_path / 'missing'
    save(root / 'candidate.json', record)
    row = collect(root)
    assert row['collection_error'] and row['candidate_total'] is None
    assert row['candidate_id'] is None and row['verified'] is False


def test_saved_gpe_complete_coverage_cannot_hide_missing_observations(tmp_path):
    record = saved_gpe_publication(gaps=True)
    record['coverage'] = 'complete'
    root = tmp_path / 'missing'
    save(root / 'candidate.json', record)
    row = collect(root)
    assert 'gaps/exclusions' in row['collection_error']
    assert row['candidate_id'] is None


@pytest.mark.parametrize('subject', [False, True])
def test_saved_gpe_archives_consult_only_metadata_and_never_execution_imports(tmp_path, monkeypatch, subject):
    import builtins

    root = tmp_path / 'archive'
    record = saved_gpe_publication()
    source = save(root / ('result.json' if subject else 'candidate.json'),
                  saved_gpe_subject(record) if subject else record)
    before = source.read_bytes()
    real_read = Path.read_bytes
    real_import = builtins.__import__
    reads = []
    def saved_only(path):
        assert path == source, f'unexpected artifact/corpus read: {path}'
        reads.append(path)
        return real_read(path)
    def forbidden(*args, **kwargs):
        raise AssertionError('read-only collection must not scan a corpus')
    def pure_import(name, *args, **kwargs):
        assert name not in ('taosc_llm.incremental.coordinator', 'taosc_llm.incremental.evaluation',
                            'taosc_llm.incremental.publication', 'taosc_llm.incremental.model',
                            'taosc_llm.runtime', 'binradar.general_patch', 'binradar.native_exec')
        assert name not in ('coordinator', 'evaluation', 'publication', 'runtime')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_bytes', saved_only)
    monkeypatch.setattr(Path, 'iterdir', forbidden)
    monkeypatch.setattr(builtins, '__import__', pure_import)
    row = collect_report(RunSpec('subject', root), cases=True)
    assert row['collection_error'] is None and reads == [source]
    assert row['artifact_path'] == '/archived/missing/program.brgpatched'
    assert row['dependencies'] == ((source,) if subject else (root / 'result.json', source))
    assert real_read(source) == before


def test_saved_gpe_prefix_discovery_and_legacy_coexistence_keep_errors_visible(tmp_path):
    output = tmp_path / 'subject' / 'workdir' / 'out'
    legacy = manual(output / 'saved-1')
    publication = output / 'saved-2'
    save(publication / 'candidate.json', saved_gpe_publication())
    no_candidate = output / 'saved-3'
    save(no_candidate / 'result.json', saved_gpe_subject(status='no_candidate'))
    bad = output / 'saved-4'
    bad.mkdir()
    (bad / 'result.json').write_text('{', encoding='utf-8')
    exp = tmp_path / 'exp.list'
    exp.write_text('subject\n', encoding='utf-8')
    specs = discover_runs(exp, run_prefix='saved')
    assert [spec.directory for spec in specs] == [legacy, publication, no_candidate, bad]
    rows = collect_all(specs)
    assert rows[0]['mode'] == 'manual' and rows[0]['workflow'] is None
    assert rows[0]['target_fixed'] == 1
    assert [row['mode'] for row in rows[1:]] == ['gpe'] * 3
    assert rows[-1]['collection_error'] and rows[2]['lifecycle'] == 'finished'
    assert discover_runs(exp, run_prefix='saved', runs='latest')[0].directory == bad
    destination = tmp_path / 'collected.json'
    assert main(['--exp', str(exp), '--run-prefix', 'saved', '--runs', 'all', '--mode', 'gpe',
                 '--format', 'json', '--output', str(destination)]) == 1
    saved = json.loads(destination.read_text())
    assert [row['run'] for row in saved['rows']] == ['saved-2', 'saved-3', 'saved-4']
    assert saved['summary']['collection_errors'] == 1


@pytest.mark.parametrize('output_format', ['json', 'csv', 'tsv', 'log'])
@pytest.mark.parametrize('verbose', ['compact', 'full'])
def test_saved_gpe_cli_outputs_preserve_unverified_workflow_identity(tmp_path, output_format, verbose):
    root = tmp_path / 'saved'
    save(root / 'result.json', saved_gpe_subject(saved_gpe_publication()))
    destination = tmp_path / ('results.' + output_format)
    assert main(['--run-directory', str(root), '--mode', 'gpe', '--format', output_format,
                 '--verbose', verbose, '--output', str(destination)]) == 0
    text = destination.read_text()
    if output_format == 'json':
        row = json.loads(text)['rows'][0]
        assert row['workflow'] == 'gpe-subject' and row['verified'] is False
        assert row['candidate_role'] == 'selected' and row['verification_status'] == 'not_run'
    elif output_format in ('csv', 'tsv'):
        row, = csv.DictReader(io.StringIO(text), delimiter=',' if output_format == 'csv' else '\t')
        assert row['workflow'] == 'gpe-subject' and row['verified'] == 'False'
        assert row['candidate_role'] == 'selected' and row['verification_status'] == 'not_run'
        if verbose == 'full':
            assert json.loads(row['budget'])['evaluations'] == 4
            assert json.loads(row['gpe_summary'])['domains']['system']['repairs'] == 1
    else:
        assert 'workflow: "gpe-subject"' in text and 'verified: false' in text
        assert 'verification_status: "not_run"' in text


@pytest.mark.parametrize('filename', ['result.json', 'candidate.json'])
@pytest.mark.parametrize('raw', ['{', '[]', '{"verified":false,"verified":true}',
                                 '{"format":"unknown","verified":false}',
                                 '{"verified":NaN}'])
def test_saved_gpe_corrupt_commit_keeps_cache_dependency_and_never_falls_back(tmp_path, filename, raw):
    root = tmp_path / 'corrupt'
    source = root / filename
    root.mkdir()
    source.write_text(raw, encoding='utf-8')
    if filename == 'result.json':
        save(root / 'candidate.json', saved_gpe_publication())
    report = collect_report(RunSpec('subject', root), cases=True)
    assert report['mode'] == 'gpe' and report['collection_status'] == 'collection_error'
    assert report['collection_error'] and report['candidate_id'] is None
    assert report['verified'] is False and report['case_rows'] == []
    assert report['dependencies'] == ((source,) if filename == 'result.json'
                                       else (root / 'result.json', source))


def saved_attempt(root, statuses=None):
    statuses = statuses or {'no-llm': 'evaluated', 'llm': 'evaluated'}
    receipt = {'format': 'gpe-campaign-attempt-v1', 'attempt_id': root.name,
               'mode': 'independent', 'source': None, 'execution_policy': {'case_timeout': 180},
               'schedule': {'subject_timeout': 600}, 'arms': {}}
    sources = {}
    for name, status in statuses.items():
        if status == 'missing':
            receipt['arms'][name] = {'status': 'missing', 'reason': 'no saved result'}
            continue
        publication = saved_gpe_publication(gaps=True, excluded=True)
        source = saved_gpe_subject(publication if status != 'no_candidate' else None, status=status)
        source['resource_usage'] = {'child_max_rss_kb': 32}
        source['llm_slot_wait_seconds'] = 3.5
        source['observation_plan'] = {'k0_fallback': True, 'reason': 'diagnostic-empty'}
        path = save(root / name / 'result.json', source)
        reference = {'path': f'{name}/result.json', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        receipt['arms'][name] = {'status': status, 'result': reference}
        if status == 'evaluated':
            receipt['arms'][name]['publication'] = {**reference,
                'generation_id': publication['generation_id'], 'artifact_id': publication['artifact']['sha256'],
                'descriptor_id': publication['descriptor'], 'scope_digest': publication['scope_digest'],
                'epoch_id': publication['epoch_id'], 'context': publication['context'],
                'candidate_id': publication['candidate']['id'], 'corpus_digest': None}
        sources[name] = source
    save(root / 'attempt.json', receipt)
    return receipt, sources


def saved_attempt_summary(root, receipt, sources):
    import os

    output = root / 'verification/verify-1'
    snapshot = json.loads(json.dumps(receipt))
    for arm in snapshot['arms'].values():
        for key in ('result', 'publication'):
            if key in arm:
                arm[key]['path'] = os.path.relpath(root / arm[key]['path'], output)
    if snapshot.get('paired_result'):
        snapshot['paired_result']['path'] = os.path.relpath(root / snapshot['paired_result']['path'], output)

    def pin(path):
        return {'path': os.path.relpath(path, output),
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

    summary = {'format': 'gpe-verification-summary-v1', 'attempt_id': receipt['attempt_id'],
               'verification_attempt_id': output.name, 'mode': receipt['mode'],
               'source': pin(save(output / 'source-attempt.json', snapshot)), 'arms': {}}
    for name, info in receipt['arms'].items():
        if not info.get('publication'):
            summary['arms'][name] = {'status': 'unavailable', 'verdict': 'unavailable',
                                     'verified': False, 'coverage': 'unavailable',
                                     'reason': 'no reconciled published candidate'}
            continue
        pub = sources[name]['candidate']
        candidate = pub['candidate']
        final = {'format': 'gpe-verification-v1', 'schema_version': 1,
                 'verdict': 'not_rejected', 'verified': True, 'final_observed': True,
                 'coverage': 'partial', 'source_publication': {
                     **{key: pub[key] for key in ('generation_id', 'context', 'epoch_id', 'scope_digest')},
                     'candidate_id': candidate['id'], 'statement': candidate['statement'],
                     'origin': candidate['origin'], 'descriptor': pub['descriptor'],
                     'artifact_path': '/missing/not-opened', 'artifact_sha256': pub['artifact']['sha256'],
                     'sha256': info['publication']['sha256']},
                 'concrete': {'engine': 'qasan', 'status': 'not_rejected', 'coverage': 'partial'},
                 'mutation': {'status': 'unavailable', 'coverage': 'unavailable'}}
        reference = pin(save(output / name / 'gpe-final.json', final))
        summary['arms'][name] = {'status': 'completed', 'verdict': 'not_rejected',
                                 'verified': True, 'coverage': 'partial', 'verification': reference}
    save(output / 'summary.json', summary)
    return output, summary


def saved_collector_campaign(root, attempt_root, receipt, *, summary_root=None, skipped=False):
    import os

    pin = os.path.relpath(attempt_root / 'attempt.json', root)
    cells = {stage: {'status': 'ok', 'attempt_id': receipt['attempt_id'], 'attempt_receipt': pin}
             for stage in ('gpe-no-llm', 'gpe-llm')}
    if summary_root is not None or skipped:
        summary_root = summary_root or attempt_root / 'verification/never-started'
        cells['gpe-verify'] = {'status': 'skipped' if skipped else 'ok',
                              'attempt_id': receipt['attempt_id'],
                              'verification_summary': os.path.relpath(summary_root / 'summary.json', root)}
    save(root / 'manifest.json', {'workflow': 'gpe'})
    save(root / 'state.json', {'status': 'completed', 'subjects': {'pkg/subject': cells}})


@pytest.mark.parametrize('status,publication', [('failed', False), ('interrupted', False),
    ('error', True), ('cancelled', True), ('evaluated', False)])
def test_failed_or_withdrawn_receipt_never_resurrects_selected_arm(tmp_path, status, publication):
    root = tmp_path / 'attempt-A'
    receipt, sources = saved_attempt(root)
    pair = {'format': 'gpe-paired-result-v1', 'schema_version': 1, 'status': 'evaluated',
            'matched': True, 'generation_id': 'g' * 64, 'final_epoch': 'epoch-1',
            'scope_digest': 's' * 64, 'resident_id': 'resident-1', 'arms': sources,
            'verified': False, 'verification': 'not_run', 'binradar_verification': 'not_run'}
    path = save(root / 'paired-result.json', pair)
    receipt['paired_result'] = {'path': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    receipt['mode'] = 'paired'
    receipt['arms']['llm']['status'] = status
    if not publication:
        del receipt['arms']['llm']['publication']
    save(root / 'attempt.json', receipt)
    no_llm, llm = collect_all([RunSpec('subject', root)])
    assert no_llm['candidate_role'] == 'selected' and no_llm['publication_status'] == 'published'
    assert llm['candidate_role'] == 'checkpoint' and llm['checkpoint_candidate_id']
    assert llm['candidate_id'] is llm['publication_status'] is llm['artifact_sha256'] is None
    assert llm['saved_metadata'] == sources['llm'] and llm['verified'] is False
    assert all(row['matched'] is False and row['pairing_key'] is None for row in (no_llm, llm))


@pytest.mark.parametrize('mode,expected', [('all', ['gpe', 'llm']), ('llm', ['llm']), ('gpe', ['gpe'])])
def test_attempt_inventory_keeps_numbered_runs_and_mode_filters(tmp_path, mode, expected):
    attempts = tmp_path / 'pkg/subject/work-gpe/attempts'
    saved_attempt(attempts / 'attempt-A', {'no-llm': 'no_candidate'})
    saved_attempt(attempts / 'attempt-B', {'no-llm': 'no_candidate'})
    output = tmp_path / 'pkg/subject/work/out'
    provider(output / 'taosc-llm-out-1')
    provider(output / 'taosc-llm-out-10')
    inventory = tmp_path / 'exp.list'
    inventory.write_text('pkg/subject\n')
    assert [spec.directory.name for spec in discover_runs(inventory, workdir='work', runs='all', include_gpe=True)] == [
        'attempt-A', 'attempt-B', 'taosc-llm-out-1', 'taosc-llm-out-10']
    destination = tmp_path / 'collected.json'
    assert main(['--exp', str(inventory), '--workdir', 'work', '--mode', mode, '--format', 'json',
                 '--output', str(destination)]) == 0
    rows = json.loads(destination.read_text())['rows']
    assert [row['mode'] for row in rows] == expected
    assert all(row['run'] in ('attempt-B', 'taosc-llm-out-10') for row in rows)


@pytest.mark.parametrize('slots,fallback', [(0, True), (3, False)])
def test_actual_plan_admission_and_resource_slot_wait_are_exported(tmp_path, slots, fallback):
    root = tmp_path / 'saved'
    source = saved_gpe_subject(saved_gpe_publication())
    source['plan_admission'] = {'analysis_status': 'window_overflow' if fallback else 'ok',
        'slots': slots, 'k0_fallback': fallback, 'source': '/saved/diagnostic.json',
        'reason': 'window_overflow' if fallback else None}
    source['resource_usage'] = {'llm_slot_wait_seconds': 7.25}
    save(root / 'result.json', source)
    row = collect(root)
    assert row['plan_admission'] == source['plan_admission']
    assert row['fallback'] is row['observation_fallback'] is fallback
    assert row['observation_slots'] == slots and row['llm_slot_wait_seconds'] == 7.25
    stream = io.StringIO()
    write_output(stream, 'json', [row])
    assert json.loads(stream.getvalue())['rows'][0]['plan_admission'] == source['plan_admission']


@pytest.mark.parametrize('campaign', [False, True])
def test_relative_saved_directory_rebases_nested_references_once(tmp_path, monkeypatch, campaign):
    attempt = tmp_path / 'attempt-A'
    receipt, _ = saved_attempt(attempt, {'no-llm': 'evaluated'})
    root = attempt
    if campaign:
        root = tmp_path / 'campaign'
        saved_collector_campaign(root, attempt, receipt)
    monkeypatch.chdir(tmp_path)
    row, = collect_all([RunSpec('subject', Path(root.name))])
    assert row['candidate_role'] == 'selected' and row['collection_error'] is None


def test_paired_slot_wait_is_not_copied_to_each_arm(tmp_path):
    root = tmp_path / 'paired'
    arms = {name: saved_gpe_subject(saved_gpe_publication()) for name in ('no-llm', 'llm')}
    arms['no-llm']['resource_usage'] = {'llm_slot_wait_seconds': 0}
    arms['llm']['resource_usage'] = {'llm_slot_wait_seconds': 7.25}
    save(root / 'paired-result.json', {'format': 'gpe-paired-result-v1', 'schema_version': 1,
        'status': 'evaluated', 'matched': True, 'generation_id': 'g' * 64, 'final_epoch': 'epoch-1',
        'scope_digest': 's' * 64, 'arms': arms, 'llm_slot_wait_seconds': 7.25,
        'verified': False, 'verification': 'not_run', 'binradar_verification': 'not_run'})
    rows = collect_all([RunSpec('subject', root)])
    assert {row['arm']: row['llm_slot_wait_seconds'] for row in rows} == {'no-llm': 0, 'llm': 7.25}
    assert sum(row['llm_slot_wait_seconds'] for row in rows) == 7.25


@pytest.mark.parametrize('embedded', [False, True])
def test_attempt_common_fields_preserve_synthesis_and_final_policy_and_source(tmp_path, embedded):
    root = tmp_path / 'attempt-A'
    receipt, sources = saved_attempt(root, {'no-llm': 'evaluated'})
    source = sources['no-llm']
    source.update(execution_policy={'case_timeout': 12}, source='synthesis-source')
    path = save(root / 'no-llm/result.json', source)
    for key in ('result', 'publication'):
        receipt['arms']['no-llm'][key]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    output, summary = saved_attempt_summary(root, receipt, sources)
    summary['execution_policy'] = {'case_timeout': 99}
    reference = summary['arms']['no-llm']['verification']
    path = output / reference['path']
    final = json.loads(path.read_bytes())
    final.update(execution_policy={'case_timeout': 3}, source='independent-final')
    save(path, final)
    reference['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    path = save(output / 'summary.json', summary)
    if embedded:
        receipt['verification_summary'] = {'path': str(path.relative_to(root)),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        save(root / 'attempt.json', receipt)
    synthesis, final = collect_all([RunSpec('subject', root if embedded else output)])
    assert synthesis['execution_policy'] == {'case_timeout': 12}
    assert synthesis['source'] == 'synthesis-source'
    assert final['execution_policy'] == {'case_timeout': 3}
    assert final['source'] == 'independent-final'
    assert final['verified'] is True and final['collection_error'] is None


@pytest.mark.parametrize('verification,error', [
    ({'verified': True}, True), ({'status': 'completed'}, True),
    ({'status': 'error', 'reason': 'FINAL deadline exhausted'}, True),
    ({'status': 'unavailable', 'reason': 'FINAL deadline exhausted'}, False),
])
def test_unpinned_final_uses_verification_payload_not_synthesis_status(tmp_path, verification, error):
    root = tmp_path / 'attempt-A'
    receipt, _ = saved_attempt(root, {'no-llm': 'evaluated'})
    receipt['arms']['no-llm']['verification'] = verification
    receipt['arms']['no-llm']['reason'] = 'synthesis completed'
    save(root / 'attempt.json', receipt)
    synthesis, final = collect_all([RunSpec('subject', root)])
    assert synthesis['candidate_role'] == 'selected'
    assert final['verified'] is False and final['final_observed'] is False
    assert final['matched'] is False and final['pairing_key'] is None
    assert bool(final['collection_error']) is error
    if verification.get('reason'):
        assert final['termination'] == verification['reason']
        assert final['synthesis_status'] == verification['status']


@pytest.mark.parametrize('claim', [{'verified': False}, {'status': 'failed'}, {'verdict': 'rejected'}])
def test_campaign_nested_final_claims_must_agree_with_pinned_verification(tmp_path, claim):
    root = tmp_path / 'attempt-A'
    receipt, sources = saved_attempt(root, {'no-llm': 'evaluated'})
    output, summary = saved_attempt_summary(root, receipt, sources)
    reference = summary['arms']['no-llm']['verification']
    path = output / reference['path']
    receipt['arms']['no-llm']['verification'] = {**reference,
        'path': str(path.relative_to(root)), **claim}
    save(root / 'attempt.json', receipt)
    synthesis, final = collect_all([RunSpec('subject', root)])
    assert synthesis['candidate_role'] == 'selected'
    assert final['verified'] is False and final['collection_error']


def test_embedded_paired_final_gap_cannot_inherit_matched_claim(tmp_path):
    root = tmp_path / 'attempt-A'
    receipt, sources = saved_attempt(root)
    pair = {'format': 'gpe-paired-result-v1', 'schema_version': 1, 'status': 'evaluated',
        'matched': True, 'generation_id': 'g' * 64, 'final_epoch': 'epoch-1',
        'scope_digest': 's' * 64, 'resident_id': 'resident', 'arms': sources,
        'verified': False, 'verification': 'not_run', 'binradar_verification': 'not_run'}
    path = save(root / 'paired-result.json', pair)
    receipt['mode'] = 'paired'
    receipt['paired_result'] = {'path': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    output, summary = saved_attempt_summary(root, receipt, sources)
    summary['arms']['llm'] = {'status': 'unavailable', 'verified': False, 'verdict': 'unavailable',
                             'reason': 'FINAL allowance exhausted'}
    path = save(output / 'summary.json', summary)
    receipt['verification_summary'] = {'path': str(path.relative_to(root)),
                                       'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    save(root / 'attempt.json', receipt)
    rows = collect_all([RunSpec('subject', root)])
    synthesis = next(row for row in rows if row['arm'] == 'llm' and row['evidence_stage'] == 'synthesis')
    final = next(row for row in rows if row['arm'] == 'llm' and row['evidence_stage'] == 'final')
    assert synthesis['matched'] is True
    assert final['verified'] is False and final['matched'] is False and final['pairing_key'] is None
    assert final['termination'] == 'FINAL allowance exhausted'


@pytest.mark.parametrize('wait', [None, 0, 7.25])
def test_paired_provider_accounting_exports_only_each_arms_recorded_wait(tmp_path, wait):
    root = tmp_path / 'paired'
    arms = {name: saved_gpe_subject(saved_gpe_publication()) for name in ('no-llm', 'llm')}
    if wait is not None:
        arms['llm']['provider_accounting'] = {'queue_wait_seconds': wait, 'requests': 0}
    pair = {'format': 'gpe-paired-result-v1', 'schema_version': 1,
        'status': 'evaluated', 'matched': True, 'generation_id': 'g' * 64, 'final_epoch': 'epoch-1',
        'scope_digest': 's' * 64, 'arms': arms,
        'provider_accounting': {'queue_wait_seconds': 123, 'requests': 1},
        'verified': False, 'verification': 'not_run', 'binradar_verification': 'not_run'}
    save(root / 'paired-result.json', pair)
    no_llm, llm = collect_all([RunSpec('subject', root)])
    assert no_llm['llm_slot_wait_seconds'] is None and no_llm['provider_accounting'] is None
    assert llm['llm_slot_wait_seconds'] == wait
    assert llm['provider_accounting'] == arms['llm'].get('provider_accounting')
    stream = io.StringIO()
    write_output(stream, 'json', [no_llm, llm])
    exported = json.loads(stream.getvalue())['rows']
    assert exported[0]['provider_accounting'] is None
    assert exported[1]['provider_accounting'] == arms['llm'].get('provider_accounting')


def test_no_candidate_final_summary_keeps_unavailable_evidence_without_error(tmp_path):
    root = tmp_path / 'attempt-A'
    receipt, sources = saved_attempt(root, {'no-llm': 'no_candidate'})
    summary_root, _ = saved_attempt_summary(root, receipt, sources)
    synth, final = collect_all([RunSpec('subject', summary_root)])
    assert synth['synthesis_status'] == 'no_candidate' and synth['candidate_role'] == 'none'
    assert final['verified'] is False and final['final_observed'] is False
    assert final['candidate_id'] is None and final['collection_error'] is None


@pytest.mark.parametrize('no_candidate', [False, True])
def test_skipped_final_ignores_stale_planned_summary_and_keeps_synthesis(tmp_path, no_candidate):
    root = tmp_path / 'logs/experiment-taosc-llm/campaign'
    attempt = tmp_path / 'pkg/subject/work-gpe/attempts/attempt-A'
    receipt, _ = saved_attempt(attempt, {'no-llm': 'no_candidate' if no_candidate else 'evaluated'})
    saved_collector_campaign(root, attempt, receipt, skipped=True)
    rows = collect_all([RunSpec('campaign', root)])
    row, = rows
    assert row['collection_error'] is None and row['evidence_stage'] == 'synthesis'
    assert row['candidate_role'] == ('none' if no_candidate else 'selected')
    report = collect_report(RunSpec('campaign', root))
    assert all(path.name != 'summary.json' for path in report['dependencies'])


def test_campaign_receipt_and_summary_have_one_projection_per_arm_stage(tmp_path):
    root = tmp_path / 'logs/experiment-taosc-llm/campaign'
    attempt = tmp_path / 'pkg/subject/work-gpe/attempts/attempt-A'
    receipt, sources = saved_attempt(attempt)
    summary_root, _ = saved_attempt_summary(attempt, receipt, sources)
    saved_collector_campaign(root, attempt, receipt, summary_root=summary_root)
    rows = collect_all([RunSpec('campaign', root)])
    assert {(row['arm'], row['evidence_stage']) for row in rows} == {
        (arm, stage) for arm in ('no-llm', 'llm') for stage in ('synthesis', 'final')}
    assert len(rows) == 4 and all(row['collection_error'] is None for row in rows)
    assert all(row['verified'] is True for row in rows if row['evidence_stage'] == 'final')


@pytest.mark.parametrize('embedded', [False, True])
def test_new_receipt_withdrawal_overrides_older_verification_snapshot(tmp_path, embedded):
    root = tmp_path / 'logs/experiment-taosc-llm/campaign'
    attempt = tmp_path / 'pkg/subject/work-gpe/attempts/attempt-A'
    receipt, sources = saved_attempt(attempt)
    summary_root, _ = saved_attempt_summary(attempt, receipt, sources)
    receipt['arms']['llm']['status'] = 'interrupted'
    del receipt['arms']['llm']['publication']
    if embedded:
        path = summary_root / 'summary.json'
        receipt['verification_summary'] = {'path': str(path.relative_to(attempt)),
                                           'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    save(attempt / 'attempt.json', receipt)
    saved_collector_campaign(root, attempt, receipt, summary_root=summary_root)
    rows = collect_all([RunSpec('campaign', root)])
    llm = next(row for row in rows if row['arm'] == 'llm' and row['evidence_stage'] == 'final')
    assert llm['verified'] is False and llm['final_observed'] is False and llm['collection_error']
    peer = next(row for row in rows if row['arm'] == 'no-llm' and row['evidence_stage'] == 'synthesis')
    assert peer['candidate_role'] == 'selected' and peer['collection_error'] is None


@pytest.mark.parametrize('change', ['aggregate', 'summary-status', 'summary-verified',
                                     'summary-verdict', 'missing-pin', 'forged-publication'])
def test_contradictory_final_is_not_credited(tmp_path, change):
    root = tmp_path / 'attempt-A'
    receipt, sources = saved_attempt(root, {'no-llm': 'evaluated'})
    summary_root, summary = saved_attempt_summary(root, receipt, sources)
    arm = summary['arms']['no-llm']
    if change in ('aggregate', 'forged-publication'):
        path = summary_root / arm['verification']['path']
        final = json.loads(path.read_bytes())
        if change == 'aggregate':
            final['mutation']['status'] = 'rejected'
        else:
            arm['publication'] = {'sha256': 'f' * 64}
            final['source_publication']['sha256'] = 'f' * 64
        save(path, final)
        arm['verification']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    elif change == 'missing-pin':
        del arm['verification']
    elif change == 'summary-status':
        arm['status'] = 'unavailable'
    elif change == 'summary-verified':
        arm['verified'] = False
    else:
        arm['verdict'] = 'unavailable'
    save(summary_root / 'summary.json', summary)
    rows = collect_all([RunSpec('subject', summary_root)])
    synth, final = rows
    assert synth['candidate_role'] == 'selected' and synth['collection_error'] is None
    assert final['verified'] is False and final['final_observed'] is False and final['collection_error']


def test_moved_campaign_and_nested_receipt_paths_resolve_without_rewriting(tmp_path):
    import os
    import shutil

    root = tmp_path / 'logs/experiment-taosc-llm/campaign'
    attempt = tmp_path / 'pkg/subject/work-gpe/attempts/attempt-A'
    receipt, _ = saved_attempt(attempt, {'no-llm': 'evaluated'})
    # Older receipts may live in the campaign itself, not the subject tree.
    for key in ('result', 'publication'):
        receipt['arms']['no-llm'][key]['path'] = os.path.relpath(
            attempt / receipt['arms']['no-llm'][key]['path'], root)
    save(root / 'receipt.json', receipt)
    save(root / 'manifest.json', {'workflow': 'gpe'})
    save(root / 'state.json', {'subjects': {'pkg/subject': {'gpe-no-llm': {
        'status': 'ok', 'attempt_id': receipt['attempt_id'], 'attempt_receipt': 'receipt.json'}}}})
    old = tmp_path / 'logs/old/experiment-taosc-llm/campaign'
    old.parent.mkdir(parents=True)
    root.rename(old)
    original = (old / 'receipt.json').read_bytes()
    archived = tmp_path / 'relocated/data'
    shutil.copytree(tmp_path / 'logs', archived / 'logs')
    shutil.copytree(tmp_path / 'pkg', archived / 'pkg')
    shutil.rmtree(tmp_path / 'pkg')
    row, = collect_all([RunSpec('campaign', archived / 'logs/old/experiment-taosc-llm/campaign')])
    assert row['candidate_role'] == 'selected' and row['collection_error'] is None
    assert (archived / 'logs/old/experiment-taosc-llm/campaign/receipt.json').read_bytes() == original


@pytest.mark.parametrize('absolute_locator', [False, True])
@pytest.mark.parametrize('moved_to_old', [False, True])
def test_preserved_gpe_campaign_resolves_each_archive_locator_once(tmp_path, absolute_locator, moved_to_old):
    import shutil

    source = tmp_path / 'source'
    campaign = source / 'logs/experiment-taosc-llm/campaign'
    attempt = source / 'pkg/subject/work-gpe/attempts/attempt-A'
    receipt, sources = saved_attempt(attempt, {'no-llm': 'evaluated'})
    summary_root, _ = saved_attempt_summary(attempt, receipt, sources)
    saved_collector_campaign(campaign, attempt, receipt, summary_root=summary_root)
    if absolute_locator:
        state = json.loads((campaign / 'state.json').read_bytes())
        for cell in state['subjects']['pkg/subject'].values():
            for key in ('attempt_receipt', 'verification_summary'):
                if key in cell:
                    cell[key] = str((campaign / cell[key]).resolve())
        save(campaign / 'state.json', state)
    if moved_to_old:
        moved = source / 'logs/old/experiment-taosc-llm/campaign'
        moved.parent.mkdir(parents=True)
        campaign.rename(moved)
        campaign = moved
    archive = tmp_path / 'archive'
    shutil.copytree(source, archive)
    archived_campaign = archive / campaign.relative_to(source)
    shutil.rmtree(source)
    before = {path: path.read_bytes() for path in archive.rglob('*') if path.is_file()}
    relocated = []
    def relocate(path):
        assert path.is_relative_to(source), f'already destination-relative locator: {path}'
        relocated.append(path)
        return archive / path.relative_to(source)
    report = collect_report(RunSpec('campaign', archived_campaign), relocate=relocate, cases=True)
    synthesis, final = report['evidence_rows']
    assert synthesis['candidate_role'] == 'selected' and final['verified'] is True
    assert synthesis.get('collection_error') is None and final.get('collection_error') is None
    assert all(path.is_relative_to(archive) for path in report['dependencies'])
    assert bool(relocated) is absolute_locator
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize('legacy_exists', [False, True])
def test_default_workdir_discovery_does_not_import_sibling_gpe_attempts(tmp_path, monkeypatch, legacy_exists):
    monkeypatch.chdir(tmp_path)
    work = tmp_path / 'pkg/subject/work'
    if legacy_exists:
        provider(work / 'out/taosc-llm-out-1')
    saved_attempt(tmp_path / 'pkg/subject/work-gpe/attempts/attempt-A', {'no-llm': 'no_candidate'})
    inventory = tmp_path / 'exp.list'
    inventory.write_text('pkg/subject\n')
    specs = discover_runs(inventory, workdir='work')
    assert all(spec.directory.name != 'attempt-A' for spec in specs)
    if not legacy_exists:
        assert specs[0].problem == 'missing_workdir'
    output = tmp_path / 'legacy.json'
    assert main(['--workdir', 'work', '--runs', 'all', '--format', 'json', '--output', str(output)]) == (
        0 if legacy_exists else 1)
    rows = json.loads(output.read_text())['rows']
    assert all(row['mode'] != 'gpe' for row in rows)
    for selection in (['--exp', str(inventory)], ['--mode', 'gpe']):
        assert main([*selection, '--workdir', 'work', '--runs', 'all', '--format', 'json',
                     '--output', str(output)]) == 0
        assert any(row['arm'] == 'no-llm' for row in json.loads(output.read_text())['rows'])


@pytest.mark.parametrize('output_format,delimiter', [('json', None), ('csv', ','), ('tsv', '\t')])
def test_gpe_attempt_full_exports_preserve_named_arm_sources_and_saved_fields(tmp_path, output_format, delimiter):
    root = tmp_path / 'attempt-A'
    receipt, sources = saved_attempt(root, {'no-llm': 'evaluated', 'llm': 'partial'})
    rows = collect_all([RunSpec('subject', root)])
    assert [row['arm'] for row in rows] == ['no-llm', 'llm']
    assert rows[0]['candidate_role'] == 'selected' and rows[1]['candidate_role'] == 'checkpoint'
    assert all(row['predicate'] is row['branch_comparable'] is row['target_baselines'] is None for row in rows)
    stream = io.StringIO()
    write_output(stream, output_format, rows)
    exported = (json.loads(stream.getvalue())['rows'] if output_format == 'json'
                else list(csv.DictReader(io.StringIO(stream.getvalue()), delimiter=delimiter)))
    for raw, row in zip(exported, rows):
        source = raw['saved_metadata'] if output_format == 'json' else json.loads(raw['saved_metadata'])
        assert source == sources[row['arm']]
        assert raw['attempt_id'] == receipt['attempt_id']
        assert raw['evidence_stage'] == 'synthesis'
        for key in ('gpe_summary', 'gpe_checkpoint_summary', 'gpe_case_rows', 'resource_usage',
                    'llm_slot_wait_seconds', 'observation_plan', 'execution_policy', 'schedule'):
            value = raw[key] if output_format == 'json' else (
                json.loads(raw[key]) if isinstance(row[key], (dict, list)) else raw[key])
            assert value == row[key] or str(value) == str(row[key]) or value == '' and row[key] is None
    assert rows[1]['gpe_case_rows'][2]['outcome'] is None


@pytest.mark.parametrize('status', ['missing', 'no_candidate', 'infrastructure_error', 'partial'])
def test_gpe_attempt_gaps_keep_own_arm_without_other_arm_candidate(tmp_path, status):
    root = tmp_path / 'attempt-A'
    saved_attempt(root, {'no-llm': 'evaluated', 'llm': status})
    no_llm, llm = collect_all([RunSpec('subject', root)])
    assert no_llm['candidate_role'] == 'selected' and no_llm['candidate_id']
    assert llm['candidate_id'] is None and llm['verified'] is False
    assert llm['arm'] == 'llm' and llm['matched'] is False
    if status in ('partial', 'infrastructure_error'):
        assert llm['candidate_role'] == 'checkpoint' and llm['checkpoint_candidate_id']
    else:
        assert llm['candidate_role'] == 'none'


def test_gpe_attempt_exp_workdir_discovery_preserves_fresh_retry_and_no_sibling(tmp_path):
    output = tmp_path / 'pkg/subject/work-gpe/attempts'
    saved_attempt(output / 'attempt-A')
    saved_attempt(output / 'attempt-B', {'no-llm': 'no_candidate'})
    exp = tmp_path / 'exp.list'
    exp.write_text('pkg/subject\n')
    specs = discover_runs(exp, workdir='work', runs='all', include_gpe=True)
    assert [spec.directory.name for spec in specs] == ['attempt-A', 'attempt-B']
    latest = collect_all(discover_runs(exp, workdir='work', runs='latest', include_gpe=True))
    assert len(latest) == 1 and latest[0]['arm'] == 'no-llm'
    assert latest[0]['synthesis_status'] == 'no_candidate' and latest[0]['candidate_id'] is None


def test_gpe_receipt_hash_mismatch_keeps_missing_dependency_and_other_arm(tmp_path):
    root = tmp_path / 'attempt-A'
    receipt, _ = saved_attempt(root)
    source = root / 'llm/result.json'
    source.write_text('{}')
    no_llm, llm = collect_all([RunSpec('subject', root)])
    assert no_llm['candidate_role'] == 'selected'
    assert llm['verified'] is False and 'checksum mismatch' in llm['collection_error']
    source.unlink()
    report = collect_report(RunSpec('subject', root), cases=True)
    assert source in report['dependencies']
    assert report['evidence_rows'][1]['candidate_role'] == 'none'


def test_gpe_original_neutral_details_preserve_identity_and_no_legacy_metrics(tmp_path):
    publication = saved_gpe_publication()
    row = publication['report']['rows'][0]
    publication['case_details'] = {'format': 'gpe-case-details-v1', 'rows': [
        {**{key: row[key] for key in ('id', 'domain', 'scope', 'case_identity', 'evidence_id')},
         'original': {'classification': 'target_crash'},
         'neutral': {'alignment': 'exact-qasan-fault', 'outcome': 'target'}}]}
    root = tmp_path / 'saved'
    save(root / 'candidate.json', publication)
    report = collect_report(RunSpec('subject', root), cases=True)
    assert report['gpe_case_rows'][0]['original']['classification'] == 'target_crash'
    assert report['gpe_case_rows'][0]['neutral']['outcome'] == 'target'
    assert report['gpe_case_rows'][0]['outcome'] == 'normal'
    assert report['case_rows'] == [] and report['branch_comparable'] is None
    summary = collect_report(RunSpec('subject', root), cases=False)
    assert summary['gpe_case_details'] is None and summary['gpe_case_details_available'] is True
    assert summary['gpe_case_rows'] is None
    assert 'rows' not in summary['saved_metadata']['report']
    assert 'case_details' not in summary['saved_metadata']
    assert summary['gpe_summary']['domains']['system']['known_outcomes'] > 0
    publication['case_details']['rows'][0]['evidence_id'] = 'another-observation'
    save(root / 'candidate.json', publication)
    invalid = collect_report(RunSpec('subject', root), cases=True)
    assert invalid['collection_error'] and invalid['verified'] is False


@pytest.mark.parametrize('mode', ['llm', 'no-llm'])
def test_preserved_staged_reports_relocate_absolute_locators_before_containment_checks(tmp_path, mode):
    import shutil
    source = tmp_path / 'source'
    root = source / 'runner'
    if mode == 'llm':
        provider(root)
    else:
        journal = root / 'result'
        evaluation_reference = store(journal, evaluation())
        evaluation_reference['path'] = str(journal / evaluation_reference['path'])
        result_reference = store(journal, {'engine': 'taosc-llm-no-llm', 'predicate': 'rax < 0',
            'evaluation': evaluation_reference, 'publication_status': 'matched', 'verified': False,
            'binradar_verification': 'not_run'})
        save(root / 'run.json', {'engine': 'taosc-llm-run', 'mode': 'no-llm', 'status': 'finished',
            'exit_code': 0, 'result_directory': str(journal), 'verified': False,
            'binradar_verification': 'not_run', 'synthesis': {'predicate': 'rax < 0',
                'result_record': str(journal / result_reference['path']), 'verified': False}})
    archive = tmp_path / 'preserved'
    shutil.copytree(source, archive)
    before = {path.relative_to(archive): path.read_bytes() for path in archive.rglob('*') if path.is_file()}
    shutil.rmtree(source)
    def relocate(path):
        return archive / path.relative_to(source)
    report = collect_report(RunSpec('subject', archive / 'runner'), cases=True, relocate=relocate)
    assert report['collection_error'] is None and report['target_fixed'] == 1
    assert report['case_rows'][0]['case_id'] == 'system:0'
    assert all(path.is_relative_to(archive) for path in report['dependencies'])
    assert {path.relative_to(archive): path.read_bytes() for path in archive.rglob('*') if path.is_file()} == before


def test_gpe_terminal_metadata_cannot_dispatch_an_incidental_legacy_runner(tmp_path):
    root = tmp_path / 'saved'
    save(root / 'candidate.json', saved_gpe_publication())
    save(root / 'run.json', {'engine': 'taosc-llm-run', 'mode': 'single',
        'selection_workdir': '/unavailable/must-not-read', 'patch_selection': {'selection': 'single'}})
    report = collect_report(RunSpec('subject', root), cases=True)
    assert report['collection_error'] is None and report['mode'] == 'gpe'
    assert report['candidate_role'] == 'selected'
    assert all(path.is_relative_to(root) for path in report['dependencies'])


@pytest.mark.parametrize('status', ['no_candidate', 'infrastructure_error'])
def test_frozen_saved_collector_uses_only_small_saved_metadata(tmp_path, status):
    root = tmp_path / 'saved'
    summary = {'view_id': 'a' * 64, 'input_digest': 'b' * 64, 'source_binding': 'c' * 64,
               'time_basis': 'minimizer-result-ms-v1', 'cutoff_ms': 0,
               'offered_count': 1, 'excluded_count': 8, 'source': '/never-opened/source',
               'source_cost': {'elapsed_seconds': 7200}}
    record = saved_gpe_subject(status=status)
    record.update(input_mode='frozen', frozen_inputs=summary, budget_scope='frozen-consumer',
                  frozen_view={'path': 'missing/frozen-view.json', 'sha256': 'd' * 64},
                  input_supply={'closed': True, 'offered_count': 1},
                  input_scope={'system': {'states': {'usable': 0, 'unavailable': 1}},
                               'function': {'usable': 2}},
                  timing={'consumer_elapsed_seconds': 7.5})
    source = save(root / 'result.json', record)
    row = collect_report(RunSpec('subject', root))
    assert row['collection_error'] is None and row['frozen_inputs'] == summary
    assert row['budget_scope'] == 'frozen-consumer'
    assert row['input_scope']['function']['usable'] == 2
    assert 'provider_slot_wait_seconds' not in row['timing']
    assert row['dependencies'] == (source,) and not row['verified']
    output = io.StringIO()
    write_output(output, 'tsv', [row])
    parsed, = csv.DictReader(io.StringIO(output.getvalue()), delimiter='\t')
    assert json.loads(parsed['frozen_inputs'])['cutoff_ms'] == 0
    assert json.loads(parsed['input_scope'])['system']['states']['unavailable'] == 1


@pytest.mark.parametrize('campaign_mode', [False, True])
def test_collection_receipt_collector_never_parses_candidates(tmp_path, monkeypatch, campaign_mode):
    import binradar.gpe_collection as projection
    source = tmp_path / 'subject/source'
    receipt = {'format': 'gpe-frozen-corpus-v1', 'subject': 'subject', 'status': 'failed',
               'parent_complete': False, 'retained_counts': {'normal': 2, 'target_crash': 1},
               'limits': {'collect_timeout_requested': 7200, 'collect_timeout_effective': 30}}
    path = save(source / 'frozen-corpus.json', receipt)
    root = source
    if campaign_mode:
        root = tmp_path / 'campaign'
        save(root / 'manifest.json', {'subjects': ['subject', 'missing'], 'workflow': 'gpe',
                                     'collect_only': True, 'input_mode': 'collection'})
        save(root / 'state.json', {'subjects': {'subject': {'br-gen-con': {
            'status': 'failed', 'collection_receipt': '../subject/source/frozen-corpus.json',
            'collection_receipt_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}}}})
    monkeypatch.setattr(projection, 'project_saved', lambda *a, **kw: pytest.fail('candidate parser used'))
    row = collect_report(RunSpec('subject', root))
    assert row['collection_error'] is None and row['mode'] == 'collection'
    records = row['evidence_rows'] if campaign_mode else [row]
    assert all(item['evidence_stage'] == 'collection' and not item.get('verified')
               and not item.get('candidate_id') for item in records)
    if campaign_mode:
        assert {item['subject'] for item in records} == {'subject', 'missing'}
        selected = next(item for item in records if item['subject'] == 'subject')
    else:
        selected = row
    assert selected['collection_status'] == 'failed'
    assert selected['frozen_corpus']['retained_counts']['normal'] == 2


def test_frozen_collector_keeps_pre_receipt_failure_and_missing_subject(tmp_path):
    root = tmp_path / 'campaign'
    summary = {'offered_count': 3, 'cutoff_ms': 900}
    save(root / 'manifest.json', {'subjects': ['failed', 'missing'], 'workflow': 'gpe',
                                 'input_mode': 'frozen', 'budget_scope': 'frozen-consumer',
                                 'frozen_inputs': {'failed': summary, 'missing': summary}})
    save(root / 'state.json', {'subjects': {'failed': {'gpe-llm': {
        'status': 'failed', 'attempt_id': 'retry-B', 'error': 'failed before receipt',
        'input_mode': 'frozen'}}}})
    row = collect_report(RunSpec('campaign', root))
    assert row['collection_error'] is None
    saved = {item['subject']: item for item in row['evidence_rows']}
    assert saved['failed']['collection_error'] == 'failed before receipt'
    assert saved['failed']['attempt_id'] == 'retry-B'
    assert saved['failed']['frozen_inputs'] == summary
    assert saved['failed']['budget_scope'] == 'frozen-consumer'
    assert saved['missing']['collection_error'] == 'No pinned frozen attempt evidence for declared subject'
    assert saved['missing']['frozen_inputs'] == summary
    assert all(not item['verified'] and not item['matched'] for item in saved.values())


def test_collection_discovery_keeps_failed_source_without_numbered_runs(tmp_path):
    source = tmp_path / 'subject/source'
    save(source / 'frozen-corpus.json', {'format': 'gpe-frozen-corpus-v1',
         'subject': 'subject', 'status': 'failed', 'retained_counts': {'normal': 2}})
    experiment = tmp_path / 'exp.list'
    experiment.write_text('subject\n')
    spec, = discover_runs(experiment, workdir='source')
    assert spec.directory == source and spec.problem is None
    row, = collect_all([spec])
    assert row['mode'] == 'collection' and row['collection_status'] == 'failed'
    assert row['frozen_corpus']['retained_counts'] == {'normal': 2}
    assert row['candidate_role'] == 'none' and not row['verified']
