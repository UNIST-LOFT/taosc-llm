"""Saved campaign diagnostics only; no providers, subjects, or tail processes."""

import importlib.util
import json
import os
from pathlib import Path

import pytest


_SPEC = importlib.util.spec_from_file_location(
    "experiment_monitor_under_test",
    Path(__file__).resolve().parents[3] / "benchmarks/scripts/experiment_monitor.py",
)
monitor = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(monitor)

INDEPENDENT = (
    "taosc-init", "br-gen-con", "binradar-select-patch", "post-patch-plan",
    "post-patch-no-llm", "post-patch-llm",
)
PAIRED = (*INDEPENDENT[:4], "post-patch-paired")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def progress(path, phase="llm", status="running"):
    return save(path, {
        "pid": os.getpid(), "updated_at": 999.0,
        "run_directory": str(path.parent.resolve()), "mode": "paired",
        "status": status, "phase": phase,
    })


def make_campaign(tmp_path, *, stages=PAIRED, subjects=("project/subject",), historical=False):
    root = tmp_path / "campaign"
    manifest = {"subjects": list(subjects), "created": 900.0}
    if not historical:
        manifest["stages"] = list(stages)
    state = {
        "status": "running", "pid": os.getpid(), "created": 900.0,
        "subjects": {
            subject: {
                stage: ({"status": "running", "started": 940.0} if stage == stages[-1]
                        else {"status": "ok", "started": 900.0, "finished": 910.0})
                for stage in stages
            }
            for subject in subjects
        },
    }
    save(root / "manifest.json", manifest)
    save(root / "state.json", state)
    return root, manifest, state


def row(output, subject="project/subject"):
    return next(line for line in output.splitlines() if line.startswith(subject + "  "))


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    monkeypatch.setattr(monitor.time, "time", lambda: 1000.0)


def test_paired_manifest_drives_columns_and_distinguishes_running_phases(tmp_path, capsys):
    root, _, state = make_campaign(tmp_path, subjects=("waiting", "active", "mutation", "rea"))
    for subject, phase in (("waiting", "wait_llm"), ("active", "llm"), ("mutation", "no_llm"), ("rea", "llm:dataset")):
        path = progress(root / "progress" / (subject + ".json"), phase)
        state["subjects"][subject][PAIRED[-1]]["progress_file"] = str(path)
    save(root / "state.json", state)

    assert monitor.display(str(root), INDEPENDENT) == 0
    output = capsys.readouterr().out
    assert "PAIRED" in output
    assert "post-patch-no-llm" not in output and "NO-LLM" not in output
    assert "post-patch-paired: running=4 (llm=1, llm:dataset=1, no_llm=1, wait_llm=1)" in output
    assert row(output, "waiting").endswith("WAIT_LLM (0:01:00)")
    assert row(output, "active").endswith("LLM (0:01:00)")
    assert row(output, "mutation").endswith("NO_LLM (0:01:00)")
    assert row(output, "rea").endswith("LLM:DATASET (0:01:00)")
    assert "completed 0/4" in output and "pending 4/4" in output


@pytest.mark.parametrize("final_status,campaign_status", [("ok", "completed"), ("failed", "failed")])
def test_watch_real_job_result_overrides_stale_progress(
        tmp_path, monkeypatch, capsys, final_status, campaign_status):
    root, _, state = make_campaign(tmp_path)
    cell = state["subjects"]["project/subject"][PAIRED[-1]]
    cell["progress_file"] = str(progress(root / "progress.json", "wait_llm"))
    save(root / "state.json", state)

    def finish(_):
        cell.update(status=final_status, finished=1000.0, exit=0 if final_status == "ok" else 2)
        state.update(status=campaign_status, finished=1000.0)
        save(root / "state.json", state)

    monkeypatch.setattr(monitor.time, "sleep", finish)
    assert monitor.display(str(root), INDEPENDENT, watch=True) == 0
    output = capsys.readouterr().out
    first, last = output.split("Campaign: ")[1:]
    assert row(first).endswith("WAIT_LLM (0:01:00)")
    assert row(last).endswith(final_status.upper())
    assert "WAIT_LLM" not in last and "wait_llm=" not in last
    assert f"Status: {campaign_status.upper()}" in last
    assert f"completed {int(final_status == 'ok')}/1" in last
    assert f"failed {int(final_status == 'failed')}/1" in last


@pytest.mark.parametrize("status", ["finished", "failed", "interrupted", "timed-out"])
def test_attempt_terminal_progress_cannot_finish_campaign_job(tmp_path, capsys, status):
    root, _, state = make_campaign(tmp_path)
    cell = state["subjects"]["project/subject"][PAIRED[-1]]
    cell["progress_file"] = str(progress(root / "progress.json", status, status))
    save(root / "state.json", state)

    assert monitor.display(str(root), INDEPENDENT) == 0
    output = capsys.readouterr().out
    assert row(output).endswith("RUNNING (0:01:00)")
    assert "Status: RUNNING" in output and "completed 0/1" in output


@pytest.mark.parametrize("contents", [None, "{", "[]", "{}"])
def test_missing_or_unreadable_progress_falls_back_to_running(tmp_path, capsys, contents):
    root, _, state = make_campaign(tmp_path)
    path = root / "progress.json"
    if contents is not None:
        path.write_text(contents, encoding="utf-8")
    state["subjects"]["project/subject"][PAIRED[-1]]["progress_file"] = str(path)
    save(root / "state.json", state)

    assert monitor.display(str(root), INDEPENDENT) == 0
    output = capsys.readouterr().out
    assert row(output).endswith("RUNNING (0:01:00)")
    assert "completed 0/1" in output and "failed 0/1" in output


def test_paired_and_arm_phase_labels(tmp_path, capsys):
    root, _, state = make_campaign(tmp_path, subjects=("p", "n"))
    state["subjects"]["p"][PAIRED[-1]]["progress_file"] = str(progress(root / "p.json", "paired:binradar"))
    state["subjects"]["n"][PAIRED[-1]]["progress_file"] = str(progress(root / "n.json", "no-llm:warm"))
    save(root / "state.json", state)

    assert monitor.display(str(root), INDEPENDENT) == 0
    output = capsys.readouterr().out
    assert row(output, "p").endswith("BINRADAR (0:01:00)")
    assert row(output, "n").endswith("NO-LLM:WARM (0:01:00)")


def test_dead_scheduler_overrides_active_sidecar_and_stops_watch(tmp_path, monkeypatch, capsys):
    root, _, state = make_campaign(tmp_path)
    state["subjects"]["project/subject"][PAIRED[-1]]["progress_file"] = str(
        progress(root / "progress.json", "llm"))
    save(root / "state.json", state)

    def dead_owner(pid, signum):
        raise ProcessLookupError

    def must_not_sleep(_):
        pytest.fail("A dead scheduler must stop watch")

    monkeypatch.setattr(monitor.os, "kill", dead_owner)
    monkeypatch.setattr(monitor.time, "sleep", must_not_sleep)
    assert monitor.display(str(root), INDEPENDENT, watch=True) == 0
    output = capsys.readouterr().out
    assert "Status: UNKNOWN" in output and "owner not alive" in output
    assert row(output).endswith("UNKNOWN (0:01:00)")
    assert "post-patch-paired: unknown=1" in output
    assert "llm=1" not in output


@pytest.mark.parametrize("status", ["ok", "failed"])
@pytest.mark.parametrize("historical", [False, True])
def test_plan_fallback_annotation_preserves_job_and_completion_status(tmp_path, capsys, status, historical):
    root, _, state = make_campaign(tmp_path)
    state.update(status="completed" if status == "ok" else "failed", finished=990.0)
    for cell in state["subjects"]["project/subject"].values():
        cell.update(status="ok", finished=990.0)
    state["subjects"]["project/subject"]["post-patch-plan"].update(status=status, exit=0 if status == "ok" else 2)
    record = {"observation_plan": {"analysis_status": "window_overflow", "slots": 0}}
    if historical:
        record["sources"] = {"binradar_skipped_reason": "observation-k0-fallback"}
    else:
        record["observation_plan"]["k0_fallback"] = True
    save(root / "post-patch-plan/project_subject", record)
    save(root / "state.json", state)
    before = (root / "state.json").read_bytes()
    assert monitor.display(str(root), INDEPENDENT) == 0
    output = capsys.readouterr().out
    assert f"{status.upper()} [K0 FALLBACK: window_overflow]" in row(output)
    assert f"post-patch-plan: {status}=1" in output
    assert f"completed {int(status == 'ok')}/1" in output
    assert f"failed {int(status == 'failed')}/1" in output
    assert (root / "state.json").read_bytes() == before


@pytest.mark.parametrize("plan,status", [
    ({"analysis_status": "no_additional_separating_slot", "slots": 0}, "ok"),
    (None, "ok"),
    ({"source": "not_applicable", "reason": "selected-single"}, "skipped"),
    ({"analysis_status": "timeout", "k0_fallback": True}, "skipped"),
])
def test_ordinary_legacy_and_skipped_single_plans_are_not_labelled_fallback(tmp_path, capsys, plan, status):
    root, _, state = make_campaign(tmp_path)
    state["subjects"]["project/subject"]["post-patch-plan"]["status"] = status
    save(root / "post-patch-plan/project_subject", {"observation_plan": plan})
    save(root / "state.json", state)
    assert monitor.display(str(root), INDEPENDENT) == 0
    output = capsys.readouterr().out
    assert "FALLBACK" not in output
    assert f"post-patch-plan: {status}=1" in output


def test_historical_manifest_uses_supplied_independent_stages(tmp_path, capsys):
    root, _, _ = make_campaign(tmp_path, stages=INDEPENDENT, historical=True)
    assert monitor.display(str(root), INDEPENDENT) == 0
    output = capsys.readouterr().out
    header = next(line for line in output.splitlines() if line.startswith("Subject  "))
    assert "NO-LLM" in header and "LLM" in header and "PAIRED" not in header
    assert "post-patch-no-llm: ok=1" in output
    assert "post-patch-llm: running=1" in output
    assert row(output).endswith("RUNNING (0:01:00)")


def write_log(root, stage, *, stderr=False):
    path = root / stage / ("project_subject.err" if stderr else "project_subject")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("saved diagnostic\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("running", [True, False])
def test_auto_log_selects_paired_stage_and_both_streams(tmp_path, monkeypatch, running):
    root, _, state = make_campaign(tmp_path)
    if not running:
        state["subjects"]["project/subject"][PAIRED[-1]].update(status="ok", finished=990.0)
        state.update(status="completed", finished=990.0)
        save(root / "state.json", state)
    stderr = write_log(root, PAIRED[-1], stderr=True)
    commands = []
    monkeypatch.setattr(monitor.subprocess, "call", lambda command: commands.append(command) or 0)

    assert monitor.log("./project/subject", "", str(root), INDEPENDENT) == 0
    assert commands == [["tail", "-n", "30", "-F", "--",
                         str(stderr.with_name("project_subject").resolve()), str(stderr.resolve())]]


def test_paired_log_rejects_stage_not_in_manifest(tmp_path, capsys):
    root, _, _ = make_campaign(tmp_path)
    assert monitor.log("project/subject", "post-patch-llm", str(root), INDEPENDENT) == 1
    error = capsys.readouterr().err
    assert "Unknown stage 'post-patch-llm'" in error
    assert "post-patch-paired" in error


def test_historical_auto_log_keeps_both_independent_arms(tmp_path, monkeypatch):
    root, _, state = make_campaign(tmp_path, stages=INDEPENDENT, historical=True)
    state.update(status="completed", finished=990.0)
    for stage in INDEPENDENT:
        state["subjects"]["project/subject"][stage].update(status="ok", finished=990.0)
    save(root / "state.json", state)
    paths = [write_log(root, stage) for stage in INDEPENDENT[-2:]]
    commands = []
    monkeypatch.setattr(monitor.subprocess, "call", lambda command: commands.append(command) or 0)

    assert monitor.log("project/subject", "", str(root), INDEPENDENT) == 0
    expected = [str(path.resolve()) for stdout in paths
                for path in (stdout, stdout.with_name(stdout.name + ".err"))]
    assert commands[0][5:] == expected


def test_log_pins_latest_and_stage_symlink_and_keeps_missing_stderr(tmp_path, monkeypatch):
    root, _, _ = make_campaign(tmp_path)
    first = tmp_path / "first-logs"
    first.mkdir()
    (first / "project_subject").write_text("first\n", encoding="utf-8")
    second = tmp_path / "second-logs"
    second.mkdir()
    (root / PAIRED[-1]).symlink_to(first, target_is_directory=True)
    other = tmp_path / "other-campaign"
    other.mkdir()
    latest = tmp_path / "latest"
    latest.symlink_to(root, target_is_directory=True)
    commands = []

    def tail(command):
        latest.unlink()
        latest.symlink_to(other, target_is_directory=True)
        (root / PAIRED[-1]).unlink()
        (root / PAIRED[-1]).symlink_to(second, target_is_directory=True)
        commands.append(command)
        return 0

    monkeypatch.setattr(monitor.subprocess, "call", tail)
    assert monitor.log("project/subject", PAIRED[-1], str(latest), INDEPENDENT) == 0
    assert commands[0][5:] == [str(first / "project_subject"), str(first / "project_subject.err")]


def test_ctrl_c_watch_and_log_return_cleanly(tmp_path, monkeypatch):
    root, _, _ = make_campaign(tmp_path)
    write_log(root, PAIRED[-1])
    before = (root / "state.json").read_bytes()

    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(monitor.time, "sleep", interrupt)
    assert monitor.display(str(root), INDEPENDENT, watch=True) == 0
    monkeypatch.setattr(monitor.subprocess, "call", interrupt)
    assert monitor.log("project/subject", "", str(root), INDEPENDENT) == 0
    assert (root / "state.json").read_bytes() == before
