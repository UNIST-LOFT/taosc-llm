"""Saved campaign diagnostics only; no providers, subjects, or tail processes."""

import fcntl
import importlib.util
import json
import os
import pty
import select
import signal
import struct
import subprocess
import sys
import termios
import time
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from urllib.parse import urlencode

import pytest

_SCRIPTS = Path(__file__).resolve().parents[3] / "benchmarks/scripts"
_SPEC = importlib.util.spec_from_file_location(
    "experiment_monitor_under_test", _SCRIPTS / "experiment_monitor.py",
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
    assert f"{status.upper()}*" in row(output)
    assert "window_overflow" not in row(output)
    assert "K0 FALLBACK (*):\n  project/subject: window_overflow" in output
    assert f"post-patch-plan: {status}=1" in output
    assert f"completed {int(status == 'ok')}/1" in output
    assert f"failed {int(status == 'failed')}/1" in output
    assert (root / "state.json").read_bytes() == before


def test_narrow_status_preserves_last_stage_and_separates_fallback(tmp_path):
    subject = "arvo/libdwarf/oss-fuzz-42525052"
    root, manifest, state = make_campaign(tmp_path, subjects=(subject,), stages=INDEPENDENT)
    save(root / "post-patch-plan/arvo_libdwarf_oss-fuzz-42525052", {
        "observation_plan": {"analysis_status": "native_reference_unavailable", "k0_fallback": True},
    })
    state["subjects"][subject][INDEPENDENT[-1]]["progress_file"] = str(progress(root / "phase", "wait_llm"))
    frame = monitor._snapshot(root, manifest, state, INDEPENDENT, {})
    for width in (60, 80, 120):
        text = monitor._text(frame, width)
        header, rule, line = text.split("\n\n")[1].splitlines()[:3]
        assert max(map(len, (header, rule, line))) <= width
        assert "25052" in line and "OK*" in line and "W:" in line
        assert "native_reference_unavailable" not in line
        assert f"{subject}: native_reference_unavailable" in text


def test_watch_selection_follows_subject_across_resort_and_filters(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(_SPEC.origin).parent))
    import experiment_watch as watch

    subjects = ("arvo/same", "loftix/same", "arvo/third")
    root, manifest, state = make_campaign(tmp_path, subjects=subjects)
    save(root / "post-patch-plan/loftix_same", {
        "observation_plan": {"k0_fallback": True, "analysis_status": "native_reference_unavailable"},
    })
    view = watch._View()
    fallbacks = {}
    frame = monitor._snapshot(root, manifest, state, PAIRED, fallbacks)
    view.update(frame)
    view.key("j", frame, 2)
    state["subjects"]["loftix/same"][PAIRED[-1]] = {"status": "failed", "exit": 2}
    frame = monitor._snapshot(root, manifest, state, PAIRED, fallbacks)
    view.update(frame)
    assert view.index == 2 and view.rows[view.index].subject == "loftix/same"
    for key in ("b", "f"):
        view.key(key, frame, 2)
        assert [r.subject for r in view.rows] == ["loftix/same"]
        assert view.rows[0].failures == ["post-patch-paired: exit=2"]
    view.key("r", frame, 2)
    assert [r.subject for r in view.rows] == ["arvo/same", "arvo/third"]
    for key in "/THIRD\n":
        view.key(key, frame, 2)
    assert [r.subject for r in view.rows] == ["arvo/third"]
    view.key("f", frame, 2)
    assert not view.rows
    view.key("a", frame, 2)
    assert {r.subject for r in view.rows} == set(subjects)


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


@pytest.mark.parametrize("interrupt", [False, True])
def test_interactive_watch_restores_terminal_and_preserves_running_campaign(tmp_path, interrupt):
    root, _, _ = make_campaign(tmp_path)
    save(root / "post-patch-plan/project_subject", {
        "observation_plan": {"k0_fallback": True, "analysis_status": "native_reference_unavailable"},
    })
    before = (root / "state.json").read_bytes()
    master, slave = pty.openpty()
    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 16, 80, 0, 0))
        original = termios.tcgetattr(slave)
        command = [sys.executable, str(Path(_SPEC.origin).with_name("experiment.py")), "watch", str(root)]
        with subprocess.Popen(command, stdin=slave, stdout=slave, stderr=slave,
                              env=dict(os.environ, TERM="xterm-256color")) as process:
            try:
                output = bytearray()
                deadline = time.monotonic() + 5

                def expect(text):
                    while text not in output:
                        remaining = deadline - time.monotonic()
                        assert remaining > 0 and select.select([master], [], [], remaining)[0], output
                        output.extend(os.read(master, 65536))

                expect(b"native_reference_unavailable")
                assert b"\x1b[?1049h" in output and b"OK*" in output
                os.write(master, b" ")
                expect(b"PAUSED")
                if interrupt:
                    process.send_signal(signal.SIGINT)
                else:
                    os.write(master, b"q")
                expect(b"\x1b[?1049l")
                assert process.wait(timeout=3) == 0
            finally:
                if process.poll() is None:
                    process.kill()
        assert termios.tcgetattr(slave) == original
        assert (root / "state.json").read_bytes() == before
    finally:
        os.close(master)
        os.close(slave)


@pytest.fixture
def dashboard(monkeypatch):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    web = importlib.import_module('experiment_web')

    servers = []

    def start(root):
        server = web._Server(str(root), INDEPENDENT, ('127.0.0.1', 0))
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        servers.append((server, thread))

        def get(path, expected=200, **params):
            connection = HTTPConnection('127.0.0.1', server.server_port, timeout=3)
            try:
                connection.request('GET', path + ('?' + urlencode(params) if params else ''))
                response = connection.getresponse()
                body = response.read().decode()
                assert response.status == expected, body
                return response.headers, body
            finally:
                connection.close()
        return get

    yield start
    for server, thread in servers:
        server.shutdown()
        thread.join()
        server.server_close()


def test_web_pins_latest_and_only_switches_to_named_campaigns(tmp_path, dashboard):
    root, _, state = make_campaign(tmp_path)
    latest = tmp_path / 'latest'
    latest.symlink_to(root)
    get = dashboard(latest)
    other, _, _ = make_campaign(tmp_path / 'other', stages=INDEPENDENT, subjects=('new/subject',))
    other = other.rename(tmp_path / 'new run')
    latest.unlink()
    latest.symlink_to(other)
    assert get('/', 303)[0]['Location'] == '/?run=campaign'
    assert 'project/subject' in get('/dashboard')[1]
    assert 'new run' in get('/runs')[1]
    assert 'new/subject' in get('/', run=other.name)[1]
    for run in ('latest', '..', str(other), '../new run'):
        get('/dashboard', 400, run=run)
    state.update(status='completed', finished=990)
    state['subjects']['project/subject'][PAIRED[-1]].update(status='ok', finished=990)
    save(root / 'state.json', state)
    _, page = get('/dashboard')
    assert 'COMPLETED' in page and '0:01:30' in page and 'hx-trigger="every' not in page


def test_web_history_disambiguates_same_id_and_keeps_local_views_local(tmp_path, dashboard):
    launch = tmp_path / 'benchmarks'
    joint, manifest, _ = make_campaign(launch / 'logs/experiment-taosc-llm', subjects=('arvo/same',))
    save(joint / 'manifest.json', dict(manifest, cohorts=['arvo'], workdir='joint work'))
    local, manifest, _ = make_campaign(launch / 'arvo/logs/experiment-taosc-llm', subjects=('same',))
    save(local / 'manifest.json', dict(manifest, workdir='old & <work>'))
    archive, _, state = make_campaign(launch / 'loftix/logs/old/experiment-taosc-llm')
    save(archive / 'state.json', dict(state, workdir='archived'))
    get = dashboard(joint)
    _, menu = get('/runs', view='patches')
    assert 'joint work' in menu and 'old &amp; &lt;work&gt;' in menu
    assert menu.count('aria-current="true"') == 1
    assert '/patches?run=arvo%2Fcampaign' in menu and '/patches?run=loftix%2Fold%2Fcampaign' in menu
    _, page = get('/', run='arvo/campaign')
    assert 'old &amp; &lt;work&gt;' in page and 'arvo/same' not in page
    assert 'name="run" value="arvo/campaign"' in page
    assert 'archived' in get('/patches', run='loftix/old/campaign')[1]
    get('/dashboard', 400, run='arvo/../campaign')
    get('/dashboard', 400, run='loftix/old/latest')
    local_get = dashboard(local)
    assert 'joint work' not in local_get('/runs')[1]
    local_get('/', 400, run='loftix/old/campaign')


def test_history_hides_only_cohort_mirrors_even_across_archives(tmp_path, dashboard):
    launch = tmp_path / 'benchmarks'
    joint, manifest, _ = make_campaign(launch / 'logs/experiment-taosc-llm', subjects=('loftix/a', 'arvo/b'))
    save(joint / 'manifest.json', dict(manifest, cohorts=['loftix', 'arvo'], workdir='shared'))
    for cohort, logs in [('arvo', 'logs'), ('loftix', 'logs/old')]:
        local, manifest, _ = make_campaign(launch / cohort / logs / 'experiment-taosc-llm')
        save(local / 'manifest.json', dict(manifest, cohort=cohort, workdir='shared'))
    get = dashboard(joint)
    for view in ('progress', 'patches'):
        menu = get('/runs', view=view)[1]
        assert 'Combined' in menu and menu.count('shared') == 1
        assert 'Loftix' not in menu and 'ARVO' not in menu
    assert 'Loftix' in get('/', run='loftix/old/campaign')[1]
    assert 'ARVO' in get('/patches', run='arvo/campaign')[1]
    assert 'Loftix' in dashboard(local)('/runs')[1]


def test_patch_type_filter_keeps_undecided_rows_and_combines_with_results(tmp_path, dashboard):
    root, _, state = make_campaign(tmp_path, subjects=('fixed/a', 'erm/b', 'pending/c', 'resumed/d'))
    for name, status, choice in [('fixed/a', 'ok', 'single'), ('erm/b', 'ok', 'erm'),
                                 ('pending/c', 'queued', None), ('resumed/d', 'skipped', None)]:
        cells = state['subjects'][name]
        cells['binradar-select-patch'] = {'status': status, 'selection': choice}
        if name in ('fixed/a', 'pending/c'):
            cells[PAIRED[-1]] = {'status': 'skipped' if choice else 'blocked'}
    save(root / 'state.json', state)
    get = dashboard(root)
    _, page = get('/patches', run=root.name)
    assert 'fixed/a' not in page and '3/3 rows loaded' in page
    assert 'value="hide" selected>Hide Single' in page
    _, all_types = get('/patches', run=root.name, selection='all')
    assert 'fixed/a' in all_types and 'erm/b' in all_types
    assert all(name in page for name in ('erm/b', 'pending/c', 'resumed/d'))
    _, active = get('/patches', run=root.name, selection='hide', filter='active')
    assert 'erm/b' in active and 'resumed/d' in active and 'pending/c' not in active
    _, single = get('/patches', run=root.name, selection='single')
    assert 'fixed/a' in single and 'erm/b' not in single and 'pending/c' not in single
    _, detail = get('/patches', run=root.name, selection='hide', subject='erm/b')
    assert 'selection=hide' in detail and '← Subjects' in detail
    get('/patches', 400, run=root.name, selection='invalid')


@pytest.mark.parametrize('stages', [INDEPENDENT, PAIRED])
def test_patch_filter_recognizes_explicit_downstream_single_skip_only(tmp_path, dashboard, stages):
    root, _, state = make_campaign(tmp_path, stages=stages, subjects=('reused/a', 'other/b'))
    for cells in state['subjects'].values():
        for name in stages:
            cells[name] = dict(status='skipped', reason=f'not rerun (--from-stage {stages[-1]})')
    state['subjects']['reused/a'][stages[-1]]['reason'] = 'selected Single; no synthesis or FINAL'
    save(root / 'state.json', state)
    get = dashboard(root)
    hidden = get('/patches', run=root.name)[1]
    assert 'reused/a' not in hidden and 'other/b' in hidden
    single = get('/patches', run=root.name, selection='single')[1]
    assert 'reused/a' in single and 'other/b' not in single
    assert 'SINGLE (skipped)' in get('/dashboard')[1]


def test_single_mutation_verdict_is_not_the_job_exit(tmp_path, dashboard):
    stages = (*INDEPENDENT[:3], 'post-patch-single', *INDEPENDENT[3:])
    root, manifest, state = make_campaign(tmp_path, stages=stages, subjects=('fixed',))
    cells = state['subjects']['fixed']
    cells['binradar-select-patch'] = dict(status='skipped', selection='single')
    cells['post-patch-single'] = dict(status='ok', verification='rejected')
    for stage in INDEPENDENT[3:]:
        cells[stage] = dict(status='skipped')
    save(root / 'state.json', state)
    frame = monitor._snapshot(root, manifest, state, stages, {})
    assert frame.completed == 1 and frame.failed == 0
    assert 'REJECTED' in monitor._text(frame)
    get = dashboard(root)
    page = get('/dashboard')[1]
    assert 'SINGLE (skipped)' in page and 'REJECTED' in page
    patches = get('/patches', run=root.name, selection='single')[1]
    assert 'post-patch-single' in patches and 'data-field="Mutation result">rejected<' in patches
    assert 'Campaign status only' in patches and 'Observed mutations' not in patches


def test_web_combined_selection_stays_pinned_and_escapes_log_content(tmp_path, dashboard):
    subject = 'loftix/a & <b>'
    root, manifest, state = make_campaign(tmp_path, subjects=('arvo/same', subject))
    save(root / 'manifest.json', dict(manifest, cohorts=['arvo', 'loftix']))
    cell = state['subjects'][subject][PAIRED[-1]]
    cell.update(status='failed', exit=7, error='<b>unavailable</b>', finished=960)
    save(root / 'state.json', state)
    log = tmp_path / 'local.err'
    log.write_bytes(b'old\n' + b'x' * 70000 + b'\n<script>bad</script>\xff')
    (root / PAIRED[-1]).mkdir()
    (root / PAIRED[-1] / 'loftix_a & <b>.err').symlink_to(log)
    get = dashboard(root)
    params = {'subject': subject, 'stage': PAIRED[-1], 'stream': 'stderr'}
    headers, body = get('/dashboard', cohort='loftix', status='failed', q='A &', **params)
    assert 'arvo/same' not in body and 'loftix/a &amp; &lt;b&gt;' in body
    assert 'exit=7' in body and '&lt;b&gt;unavailable&lt;/b&gt;' in body
    assert 'old\n' not in body and '&lt;script&gt;bad&lt;/script&gt;�' in body
    assert 'subject=loftix%2Fa+%26+%3Cb%3E' in headers['HX-Replace-Url']
    log.write_text(''.join(f'line {i}\n' for i in range(101)))
    headers, tail = get('/log', **params)
    assert headers['Content-Type'].startswith('text/plain')
    assert 'line 0\n' not in tail and 'line 1\n' in tail and tail.endswith('line 100')
    assert 'No log available' in get('/log', **dict(params, stream='stdout'))[1]
    for change in ({'subject': 'a & <b>'}, {'stage': '../other'}, {'stream': 'state.json'}):
        get('/log', 400, **(params | change))


def test_web_elapsed_sort_uses_parallel_span_and_owner_loss_stops_polling(tmp_path, dashboard):
    root, _, state = make_campaign(tmp_path, stages=INDEPENDENT, subjects=('short', 'long'))
    cells = state['subjects']['long']
    cells[INDEPENDENT[0]]['started'] = 800
    cells[INDEPENDENT[-2]].update(status='running', started=930)
    cells[INDEPENDENT[-1]]['progress_file'] = str(progress(root / 'phase', 'wait_llm'))
    save(root / 'state.json', state)
    get = dashboard(root)
    _, page = get('/dashboard', sort='longest')
    assert page.index('>long<') < page.index('>short<') and '0:03:20' in page
    assert 'WAIT_LLM' in page and 'hx-trigger="every 2s"' in page
    _, page = get('/dashboard', sort='shortest', pause='1')
    assert page.index('>long<') > page.index('>short<') and 'hx-trigger="every' not in page
    state.pop('pid')
    save(root / 'state.json', state)
    _, page = get('/dashboard')
    assert 'UNKNOWN' in page and 'WAIT_LLM' not in page and 'hx-trigger="every' not in page


@pytest.mark.parametrize('stages', [INDEPENDENT, PAIRED])
def test_web_stage_order_and_times_are_independent_of_subject_elapsed(tmp_path, dashboard, stages):
    root, _, state = make_campaign(tmp_path, stages=stages, subjects=('slow', 'fast', 'active', 'missing'))
    jobs = state['subjects']
    stage = stages[1]
    jobs['slow'][stage] = dict(status='failed', started=901, finished=990)
    jobs['fast'][stage] = dict(status='ok', started=910, finished=910.5)
    jobs['active'][stage] = dict(status='running', started=970)
    jobs['active'][stages[-1]] = dict(status='blocked')
    jobs['missing'][stage] = dict(status='skipped')
    jobs['fast'][stages[2]] = dict(status='ok', selection='erm', started=911, finished=914)
    save(root / 'state.json', state)
    get = dashboard(root)
    _, page = get('/', run=root.name, sort=f'{stage}:longest')
    assert page.index('>slow<') < page.index('>active<') < page.index('>fast<') < page.index('>missing<')
    assert 'FAILED<small>0:01:29' in page and 'ERM<small>0:00:03' in page
    assert 'RUNNING<small>0:00:30' in page and 'SKIPPED<small>' not in page
    assert f'value="{stages[-1]}:active"' in page
    _, page = get('/dashboard', sort=f'{stage}:shortest', hide_times='1')
    assert page.index('>fast<') < page.index('>active<') < page.index('>slow<') < page.index('>missing<')
    assert '<small>0:' not in page and '>ERM</button>' in page
    _, page = get('/dashboard', sort=f'{stage}:active', status='running')
    assert page.index('>active<') < page.index('>slow<')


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
