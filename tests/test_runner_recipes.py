"""Post-selection recipe reachability without invoking native tools or cohorts."""
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import sys
import time

import pytest


_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(params=["loftix", "arvo"])
def benchmark(request):
    return request.param


def _copy_batch_justfile(benchmark, destination):
    source = (_ROOT / "benchmarks" / benchmark / "Justfile").read_text()
    destination.write_text(source.replace(
        'import "../scripts/experiment.justfile"',
        f'import "{_ROOT / "benchmarks/scripts/experiment.justfile"}"',
    ))


@pytest.fixture
def recipe_environment(tmp_path, monkeypatch, benchmark):
    if shutil.which("just") is None:
        pytest.skip("just is not installed")
    tools = tmp_path / "tools"
    tools.mkdir()
    capture = tmp_path / "runner-arguments.json"
    uv = tools / "uv"
    # Execute only the batch inventory's ordinary Python script. Intercept the
    # actual runner command so this test cannot start analysis or synthesis.
    uv.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if args[:3] == ['run', '--no-project', 'python']:\n"
        "    os.execv(sys.executable, [sys.executable, *args[3:]])\n"
        "if len(args) < 4 or args[:2] != ['run', '--project'] or args[3] != 'taosc-llm-run':\n"
        "    raise SystemExit('unexpected uv command')\n"
        "capture = Path(os.environ['RUNNER_ARGUMENTS'])\n"
        "capture.write_text(json.dumps(args))\n"
        "capture.with_suffix('.env.json').write_text(json.dumps({key: os.environ.get(key) for key in "
        "('GUIX_PACKAGE_PATH', 'BINRADAR_QASAN_QEMU', 'TAOSC_LLM_MOUNT_NAMESPACE')}))\n"
    )
    uv.chmod(0o700)
    monkeypatch.setenv("PATH", str(tools) + os.pathsep + os.environ.get("PATH", os.defpath))
    monkeypatch.setenv("RUNNER_ARGUMENTS", str(capture))
    for key, value in {"BINARY": "fixture", "POC_INPUT": "poc", "POC_DIR": "input/poc", "GUIX_SPEC": "fixture", "TEST_CMD": "@@"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("TAOSC_LLM_OBSERVATION_TIMEOUT", raising=False)
    monkeypatch.delenv("TAOSC_LLM_MOUNT_NAMESPACE", raising=False)
    subject = tmp_path / "subject"
    subject.mkdir()
    (subject / "Justfile").write_text(f'import "{_ROOT / "benchmarks" / benchmark / f"{benchmark}.justfile"}"\n')
    selection = subject / "selected work" / "patch-selection.json"
    selection.parent.mkdir()
    selection.write_text(json.dumps({"status": "selected", "selection": "erm"}))
    return subject, capture


@pytest.fixture
def init_recipe_environment(recipe_environment, monkeypatch):
    subject, _ = recipe_environment
    tools = subject.parent / "tools"
    capture = subject.parent / "native-commands.jsonl"
    monkeypatch.setenv("NATIVE_COMMANDS", str(capture))
    monkeypatch.delenv("TAOSC_INIT_TIMEOUT", raising=False)
    monkeypatch.delenv("BINRADAR_QEMU_EXEC_TIMEOUT", raising=False)
    monkeypatch.delenv("BINRADAR_TAOSC_INIT_RETRY_PARTIAL", raising=False)
    (tools / "uv").write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if len(args) > 3 and args[3] == 'python':\n"
        "    os.execv(sys.executable, [sys.executable, *args[4:]])\n"
        "if Path(args[1]).name == 'binradar_get_binary.py':\n"
        "    print('/fixture path/binary'); raise SystemExit(0)\n"
        "with open(os.environ['NATIVE_COMMANDS'], 'a') as f: f.write(json.dumps(args) + '\\n')\n"
    )
    guix = tools / "guix"
    guix.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['NATIVE_COMMANDS'], 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    guix.chmod(0o700)
    return subject, capture


@pytest.mark.parametrize("configured,subject_cap,explicit,expected", [
    (None, None, None, "60"), (None, "180", None, "180"),
    (None, "15", None, "60"), (None, "180.125", None, "180.125"),
    ("90.5", "180", None, "90.5"), ("90.5", None, None, "90.5"),
    ("15", "180", None, "15"), (None, "180", "15", "15"),
    ("90", "180", "240", "240"), ("90", "180", "2.5", "2.5"),
    (None, "180", "0.123456789", "0.123456789"),
    ("0.123456789", "180", None, "0.123456789"),
    (None, "", None, "60"), ("", None, None, "60"),
    ("", "", None, "60"), ("", "180", None, "180"),
    (None, "180", "", "180"), (None, "", "15", "15"),
    ("15", "180", "", "180"), (None, None, "", "60"),
])
def test_init_timeout_precedence(
        init_recipe_environment, monkeypatch, configured, subject_cap, explicit, expected):
    subject, capture = init_recipe_environment
    if configured is not None:
        monkeypatch.setenv("TAOSC_INIT_TIMEOUT", configured)
    if subject_cap is not None:
        monkeypatch.setenv("BINRADAR_QEMU_EXEC_TIMEOUT", subject_cap)
    command = ["just", "taosc-init", "fresh init"]
    if explicit is not None:
        command.append(explicit)
    result = subprocess.run(command, cwd=subject, capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert json.loads(capture.read_text()) == [
        "shell", "taosc", "--", "taosc-init", expected, "fresh init", "input/poc", "/fixture path/binary", "@@"]


@pytest.mark.parametrize("bad", ["0", "-1", "nan", "inf", "-inf", "garbage"])
@pytest.mark.parametrize("source", [
    "cli", "TAOSC_INIT_TIMEOUT", "BINRADAR_QEMU_EXEC_TIMEOUT", "subject-with-cli",
])
def test_init_invalid_timeout_launches_nothing(init_recipe_environment, monkeypatch, bad, source):
    subject, capture = init_recipe_environment
    command = ["just", "taosc-init", "fresh"]
    if source == "cli":
        command.append(bad)
    elif source == "subject-with-cli":
        monkeypatch.setenv("BINRADAR_QEMU_EXEC_TIMEOUT", bad)
        command.append("15")
    else:
        monkeypatch.setenv(source, bad)
    # Even an authorized retry must validate before archiving failed evidence.
    monkeypatch.setenv("BINRADAR_TAOSC_INIT_RETRY_PARTIAL", "1")
    work = subject / "fresh"
    work.mkdir()
    (work / "proof").write_bytes(b"immutable")
    result = subprocess.run(command, cwd=subject, capture_output=True, text=True, timeout=5)
    assert result.returncode != 0 and not capture.exists()
    assert "positive finite seconds" in result.stderr and "Traceback" not in result.stderr
    assert (work / "proof").read_bytes() == b"immutable"
    assert not list(subject.glob("fresh.failed-*"))


@pytest.mark.parametrize("kind", ["directory", "file", "dangling-link"])
def test_init_refuses_existing_output_without_deleting_it(init_recipe_environment, kind):
    subject, capture = init_recipe_environment
    path = subject / "occupied"
    if kind == "directory":
        path.mkdir()
        (path / "proof").write_bytes(b"immutable")
    elif kind == "file":
        path.write_bytes(b"immutable")
    else:
        path.symlink_to("missing")
    result = subprocess.run(["just", "taosc-init", "occupied"], cwd=subject,
                            capture_output=True, text=True, timeout=5)
    assert result.returncode != 0 and "already exists" in result.stderr
    assert not capture.exists()
    if kind == "directory":
        assert (path / "proof").read_bytes() == b"immutable"
    elif kind == "file":
        assert path.read_bytes() == b"immutable"
    else:
        assert path.is_symlink() and os.readlink(path) == "missing"


@pytest.mark.parametrize("kind", [
    "complete", "out", "corpus", "patch-selection.json", "original-identity.json",
    "binradar.env", "file", "dangling-link", "directory-link",
])
def test_init_retry_refuses_complete_or_saved_evidence(init_recipe_environment, monkeypatch, kind):
    subject, capture = init_recipe_environment
    monkeypatch.setenv("BINRADAR_TAOSC_INIT_RETRY_PARTIAL", "1")
    work = subject / "occupied"
    if kind == "file":
        work.write_bytes(b"immutable")
    elif kind in ("dangling-link", "directory-link"):
        if kind == "directory-link":
            (subject / "target").mkdir()
        work.symlink_to("target")
    else:
        work.mkdir()
        (work / "proof").write_bytes(b"immutable")
        names = ("args", "poc", "weakness", "patch-location", "destinations", "patch-format",
                 "trace/qasan.log") if kind == "complete" else (kind,)
        for name in names:
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"immutable")
    before = {str(path.relative_to(work)): path.read_bytes()
              for path in work.rglob("*") if path.is_file()} if work.is_dir() else None
    result = subprocess.run(["just", "taosc-init", "occupied/"], cwd=subject,
                            capture_output=True, text=True, timeout=5)
    assert result.returncode != 0 and not capture.exists()
    assert not list(subject.glob("occupied.failed-*"))
    if kind in ("dangling-link", "directory-link"):
        assert work.is_symlink() and os.readlink(work) == "target"
    elif kind == "file":
        assert work.read_bytes() == b"immutable"
    else:
        assert {str(path.relative_to(work)): path.read_bytes()
                for path in work.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("native_exit", [1, 2])
def test_batch_init_resumes_partial_without_overwriting_success(
        tmp_path, init_recipe_environment, native_exit, benchmark):
    if shutil.which("parallel") is None:
        pytest.skip("GNU Parallel is not installed")
    subject, _ = init_recipe_environment
    _copy_batch_justfile(benchmark, tmp_path / "Justfile")
    guix = tmp_path / "tools/guix"
    guix.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "assert args[:4] == ['shell', 'taosc', '--', 'taosc-init']\n"
        "work = Path(args[5])\n"
        "assert not work.exists() and not work.is_symlink(), 'native would overwrite evidence'\n"
        "attempts = Path('attempts.jsonl')\n"
        "number = len(attempts.read_text().splitlines()) + 1 if attempts.exists() else 1\n"
        "status = int(Path('native-status').read_text())\n"
        "with attempts.open('a') as f: f.write(json.dumps({'attempt': number, 'exit': status}) + '\\n')\n"
        "work.mkdir(parents=True)\n"
        "(work / 'proof').write_text(f'attempt {number}')\n"
        "names = ('args',) if status else ('args', 'poc', 'weakness', 'patch-location', "
        "'destinations', 'patch-format', 'trace/qasan.log')\n"
        "for name in names:\n"
        "    path = work / name\n"
        "    path.parent.mkdir(parents=True, exist_ok=True)\n"
        "    path.write_text(f'attempt {number}')\n"
        "raise SystemExit(status)\n"
    )
    failed = tmp_path / "project space/failed subject"
    completed = tmp_path / "project space/completed subject"
    for path, status in ((failed, native_exit), (completed, 0)):
        path.mkdir(parents=True)
        shutil.copyfile(subject / "Justfile", path / "Justfile")
        (path / "native-status").write_text(str(status))
    subjects = tmp_path / "subjects list"
    subjects.write_text("project space/failed subject\nproject space/completed subject\n")
    workdir = "nested path/init work"
    arguments = ["taosc-init", workdir, subjects.name, "2"]
    first = subprocess.run(["just", "run", *arguments], cwd=tmp_path,
                           capture_output=True, text=True, timeout=15)
    assert first.returncode != 0, first.stderr
    complete_work = completed / workdir
    preserved = {str(path.relative_to(complete_work)): path.read_bytes()
                 for path in complete_work.rglob("*") if path.is_file()}
    assert preserved
    logs = tmp_path / "logs/taosc-init"
    joblog = logs / os.readlink(logs / "latest.tsv")
    assert len(joblog.read_text().splitlines()) == 3
    assert (failed / workdir / "proof").read_text() == "attempt 1"
    assert not list((failed / "nested path").glob("init work.failed-*"))

    # A second failed native attempt must preserve its own fresh partial output.
    for attempt, status in ((2, native_exit), (3, 0)):
        (failed / "native-status").write_text(str(status))
        resumed = subprocess.run(["just", "resume", *arguments], cwd=tmp_path,
                                 capture_output=True, text=True, timeout=15)
        assert (resumed.returncode == 0) == (status == 0), resumed.stderr
        assert (failed / workdir / "proof").read_text() == f"attempt {attempt}"
        archives = list((failed / "nested path").glob("init work.failed-*"))
        assert sorted((path / "proof").read_text() for path in archives) == [
            f"attempt {previous}" for previous in range(1, attempt)]
        assert {str(path.relative_to(complete_work)): path.read_bytes()
                for path in complete_work.rglob("*") if path.is_file()} == preserved
        assert len((completed / "attempts.jsonl").read_text().splitlines()) == 1
        assert joblog == logs / os.readlink(logs / "latest.tsv")

    again = subprocess.run(["just", "resume", *arguments], cwd=tmp_path,
                           capture_output=True, text=True, timeout=15)
    assert again.returncode == 0, again.stderr
    attempts = [json.loads(line) for line in (failed / "attempts.jsonl").read_text().splitlines()]
    assert [entry["exit"] for entry in attempts] == [native_exit, native_exit, 0]
    rows = [line.split("\t", 8) for line in joblog.read_text().splitlines()[1:]]
    # Real --resume-failed logs retain just one row for the completed subject.
    assert len(rows) == 4
    assert sorted(sum(row[0] == seq for row in rows) for seq in {row[0] for row in rows}) == [1, 3]
    latest = {row[0]: row for row in rows}
    assert all(row[6:8] == ["0", "0"] for row in latest.values())


@pytest.mark.parametrize("missing", ["patch-format", "destinations", "args", "trace/qasan.log", None])
def test_concrete_recipe_refuses_partial_init_before_setup(init_recipe_environment, missing):
    subject, capture = init_recipe_environment
    work = subject / "init work"
    for name in ("args", "poc", "weakness", "patch-location", "destinations", "patch-format", "trace/qasan.log"):
        if name != missing:
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture\n")
    result = subprocess.run(["just", "br-gen-con", "init work"], cwd=subject,
                            capture_output=True, text=True, timeout=5)
    if missing:
        assert result.returncode != 0 and "Incomplete taosc-init" in result.stderr
        assert not capture.exists()
    else:
        assert result.returncode == 0, result.stderr
        setup, run = [json.loads(line) for line in capture.read_text().splitlines()]
        assert Path(setup[1]).name == "binradar-setup.py"
        assert setup[setup.index("-w") + 1] == "init work"
        assert Path(run[1]).name == "binradar.py"
        assert run[run.index("--output") + 1] == "init work/out/br-gen-con"


@pytest.mark.parametrize("timeout,explicit,expected", [(None, False, "1800"), ("180.5", False, "180.5"),
                                                       ("180", True, "2.5")])
def test_subject_post_patch_planning_reaches_runner_timeout(
        recipe_environment, monkeypatch, timeout, explicit, expected):
    subject, capture = recipe_environment
    if timeout is not None:
        monkeypatch.setenv("TAOSC_LLM_OBSERVATION_TIMEOUT", timeout)
    command = ["just", "binradar-plan-observations" if explicit else "post-patch"]
    if not explicit:
        command.append("plan")
    command.extend(("selected work", "fresh plan run"))
    if explicit:
        command.append("2.5")
    result = subprocess.run(command, cwd=subject, capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    args = json.loads(capture.read_text())
    assert args[args.index("--observation-timeout") + 1] == expected
    assert args[args.index("--workdir") + 1] == "selected work"
    assert args[args.index("--output") + 1] == "fresh plan run"
    assert args[args.index("--stop-after") + 1] == ("observations" if explicit else "preparation")
    assert not {"--rea", "--provider-env", "--session-feedback", "--pi-sdk-root"}.intersection(args)


def test_post_patch_rejects_empty_prepared_run_instead_of_unplanned_synthesis(recipe_environment):
    subject, capture = recipe_environment
    result = subprocess.run(
        ["just", "post-patch", "no-llm", "selected work", ""],
        cwd=subject, capture_output=True, text=True, timeout=5,
    )
    assert result.returncode != 0
    assert not capture.exists()


@pytest.mark.parametrize("mode", ["no-llm", "llm", "paired"])
@pytest.mark.parametrize("gated", [False, True])
def test_post_patch_reuses_prepared_run_with_provider_only_static_analysis(recipe_environment, mode, gated, monkeypatch):
    subject, capture = recipe_environment
    monkeypatch.setenv("GUIX_PACKAGE_PATH", "/temporary-overlay:/inherited-packages")
    monkeypatch.setenv("LOFTIX_ARVO_PATH", "/arvo-packages")
    monkeypatch.setenv("BINRADAR_QASAN_QEMU", "/overlay/bin/afl-qemu-trace")
    monkeypatch.setenv("TAOSC_LLM_MOUNT_NAMESPACE", "1" if gated else "0")
    monkeypatch.setenv("TAOSC_LLM_WARM_TIMEOUT", "0" if gated else "7.25")
    if gated:
        monkeypatch.setenv("BINRADAR_EXPERIMENT_LLM_SLOTS", "3")
        monkeypatch.setenv("BINRADAR_EXPERIMENT_LLM_SLOT_DIR", str(subject.parent / "slots"))
        monkeypatch.setenv("BINRADAR_EXPERIMENT_PROGRESS", str(subject.parent / "phase.json"))
    result = subprocess.run(
        ["just", "post-patch", mode, "selected work", "saved plan"],
        cwd=subject, capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 0, result.stderr
    args = json.loads(capture.read_text())
    assert args[args.index("--mode") + 1] == mode
    assert args[args.index("--prepared-run") + 1] == "saved plan"
    assert not {"--observation-plan", "--plan-observations", "--concrete-run"}.intersection(args)
    assert ("--mount-namespace" in args) == gated
    assert args[args.index('--warm-timeout') + 1] == ('0' if gated else '7.25')
    environment = json.loads(capture.with_suffix('.env.json').read_text())
    assert environment["GUIX_PACKAGE_PATH"].split(":")[:2] == ["/temporary-overlay", "/inherited-packages"]
    assert environment["BINRADAR_QASAN_QEMU"] == "/overlay/bin/afl-qemu-trace"
    assert environment["TAOSC_LLM_MOUNT_NAMESPACE"] is None
    assert args[args.index("--run-prefix") + 1] == "post-patch-" + mode
    for option in ("--rea", "--provider-env", "--session-feedback", "--pi-sdk-root"):
        assert (option in args) == (mode in ("llm", "paired"))
    assert ("--progress-file" in args) == gated
    for option in ("--llm-slots", "--llm-slot-dir"):
        assert (option in args) == (gated and mode in ("llm", "paired"))
    if gated and mode in ("llm", "paired"):
        assert args[args.index("--llm-slots") + 1] == "3"
        assert args[args.index("--llm-slot-dir") + 1] == str(subject.parent / "slots")


def test_invalid_namespace_setting_never_launches_a_producer(recipe_environment, monkeypatch):
    subject, capture = recipe_environment
    monkeypatch.setenv("TAOSC_LLM_MOUNT_NAMESPACE", "yes")
    result = subprocess.run(["just", "post-patch", "no-llm", "selected work", "saved plan"],
                            cwd=subject, capture_output=True, text=True, timeout=5)
    assert result.returncode and "TAOSC_LLM_MOUNT_NAMESPACE" in result.stderr
    assert not capture.exists()


def test_batch_single_only_dispatches_fixed_artifacts(tmp_path, recipe_environment, monkeypatch, benchmark):
    if shutil.which("parallel") is None:
        pytest.skip("GNU Parallel is not installed")
    subject, capture = recipe_environment
    _copy_batch_justfile(benchmark, tmp_path / "Justfile")
    fixed = tmp_path / "fixed"
    (fixed / "selected work").mkdir(parents=True)
    shutil.copyfile(subject / "Justfile", fixed / "Justfile")
    (fixed / "selected work/patch-selection.json").write_text('{"status":"selected","selection":"single"}')
    (tmp_path / "subjects.list").write_text(f"{subject.name}\nfixed\nmissing\nfixed\n")
    monkeypatch.setenv("TAOSC_LLM_MOUNT_NAMESPACE", "1")
    monkeypatch.setenv("BINRADAR_EXPERIMENT_PROGRESS", str(tmp_path / "single.json"))
    result = subprocess.run(["just", "post-patch", "single", "selected work", "subjects.list"],
                            cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    args = json.loads(capture.read_text())
    assert args[args.index("--mode") + 1] == "single"
    assert args[args.index("--progress-file") + 1] == str(tmp_path / "single.json")
    assert not {"--provider-env", "--prepared-run", "--mount-namespace", "--llm-slots", "--rea"}.intersection(args)
    rows = (tmp_path / "logs/post-patch-single/latest.tsv").read_text().splitlines()
    assert len(rows) == 2 and "fixed/Justfile" in rows[1]


def test_batch_paired_dispatches_one_job_per_selected_erm(tmp_path, recipe_environment, monkeypatch, benchmark):
    monkeypatch.setenv("TAOSC_LLM_MOUNT_NAMESPACE", "1")
    if shutil.which("parallel") is None:
        pytest.skip("GNU Parallel is not installed")
    subject, capture = recipe_environment
    _copy_batch_justfile(benchmark, tmp_path / "Justfile")
    single = tmp_path / "fixed" / "selected work"
    single.mkdir(parents=True)
    (single / "patch-selection.json").write_text(json.dumps({"status": "selected", "selection": "single"}))
    (tmp_path / "subjects.list").write_text(f"fixed\nmissing\n{subject.name}\n{subject.name}\n")
    result = subprocess.run(
        ["just", "post-patch", "paired", "selected work", "subjects.list", "1", "saved plan"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    args = json.loads(capture.read_text())
    assert args[args.index("--mode") + 1] == "paired"
    assert "--mount-namespace" in args
    assert args[args.index("--prepared-run") + 1] == "saved plan"
    assert args[args.index("--provider-env") + 1] == str(Path(args[2]) / ".env")
    rows = (tmp_path / "logs/post-patch-paired/latest.tsv").read_text().splitlines()
    assert len(rows) == 2 and subject.name + "/Justfile" in rows[1]


def test_batch_post_patch_preserves_planning_timeout_environment(
        tmp_path, recipe_environment, monkeypatch, benchmark):
    if shutil.which("parallel") is None:
        pytest.skip("GNU Parallel is not installed")
    subject, capture = recipe_environment
    _copy_batch_justfile(benchmark, tmp_path / "Justfile")
    (tmp_path / "subjects.list").write_text(subject.name + "\n")
    monkeypatch.setenv("TAOSC_LLM_OBSERVATION_TIMEOUT", "180")
    result = subprocess.run(
        ["just", "post-patch", "plan", "selected work", "subjects.list", "1", "fresh plan run"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    args = json.loads(capture.read_text())
    assert args[args.index("--observation-timeout") + 1] == "180"
    assert args[args.index("--stop-after") + 1] == "preparation"
    assert args[args.index("--output") + 1] == "fresh plan run"
    log_dir = tmp_path / "logs/post-patch-plan"
    latest_tsv = log_dir / "latest.tsv"
    latest_dir = log_dir / "latest"
    assert latest_tsv.is_symlink() and latest_tsv.is_file()
    assert latest_dir.is_symlink() and latest_dir.is_dir()
    target_tsv = os.readlink(latest_tsv)
    target_dir = os.readlink(latest_dir)
    assert target_tsv == f"{target_dir}.tsv"
    assert (log_dir / target_tsv).is_file()
    assert (log_dir / target_dir / subject.name).is_file()


_CAMPAIGN_STAGES = (
    "taosc-init", "br-gen-con", "binradar-select-patch", "post-patch-plan",
    "post-patch-no-llm", "post-patch-llm",
)


# These are isolated subjects, not replacements for any scheduler or native tool.
_EXPERIMENT_SUBJECT = r'''
import fcntl
import json
import os
from contextlib import nullcontext
from pathlib import Path
import signal
import sys
import time

root = Path(__file__).resolve().parent
subject = str(Path.cwd().relative_to(root))
config = json.loads(Path("fixture.json").read_text())
if config.get("ignore_sigint"):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
if config.get("ignore_sigterm"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
stage, *args = sys.argv[1:]
if stage == "post-patch":
    mode, *args = args
    stage += "-" + mode

def event(phase):
    with (root / "fixture-events.jsonl").open("a") as out:
        fcntl.flock(out, fcntl.LOCK_EX)
        out.write(json.dumps({"subject": subject, "stage": stage, "phase": phase,
                              "time": time.monotonic()}) + "\n")

def progress(phase, status="running"):
    destination = os.environ.get("BINRADAR_EXPERIMENT_PROGRESS")
    if destination:
        path = Path(destination)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"pid": os.getpid(), "updated_at": time.time(),
            "run_directory": str(Path.cwd()), "mode": mode, "status": status, "phase": phase}))
        temporary.replace(path)

def wait_gate(name):
    gate = config.get("gates", {}).get(name)
    if gate:
        deadline = time.monotonic() + 10
        while not (root / gate).exists():
            if time.monotonic() >= deadline:
                raise RuntimeError(f"fixture gate timed out: {gate}")
            time.sleep(0.01)

def synthesis_slot():
    from taosc_llm.llm_slots import LlmSlots
    pool = LlmSlots(Path(os.environ["BINRADAR_EXPERIMENT_LLM_SLOT_DIR"]),
                    int(os.environ["BINRADAR_EXPERIMENT_LLM_SLOTS"]))
    progress("wait_llm")
    return pool.acquire(lambda: None)

def paired(plan):
    global stage
    (plan / "mutation-owner").write_text(str(os.getpid()))
    pair_stage = stage
    try:
        for mode in ("no-llm", "llm"):
            stage = "post-patch-" + mode
            with synthesis_slot() if mode == "llm" else nullcontext():
                progress(mode.replace("-", "_"))
                event("start")
                try:
                    wait_gate(stage)
                    (plan / mode).touch()
                    assert not Path("fail-" + mode).exists()
                finally:
                    event("end")
        progress("finished", "finished")
    except BaseException:
        progress("failed", "failed")
        raise
    finally:
        stage = pair_stage

event("start")
if stage != "post-patch-single":
    print(f"fixture stdout {subject} {stage}", flush=True)
print(f"fixture stderr {subject} {stage}", file=sys.stderr, flush=True)
try:
    wait_gate(stage)
    if stage == "taosc-init":
        Path(args[0]).mkdir()
    elif stage == "br-gen-con":
        corpus = Path(args[0]) / "out/br-gen-con/corpus"
        corpus.parent.mkdir(parents=True, exist_ok=True)
        corpus.write_text("fresh")
    elif stage == "binradar-select-patch":
        work, corpus, flag, patch = args
        assert flag == "--output"
        assert (Path(corpus) / "corpus").read_text() == "fresh"
        Path(patch).mkdir()
        selection = config.get("selection", "valid")
        marker = Path(patch) / "patch-selection.json"
        if selection == "malformed":
            marker.write_text("{not json")
        elif selection != "missing":
            marker.write_text(json.dumps(config.get("marker", {
                "status": "selected", "selection": config.get("family", "erm")})))
    else:
        patch, plan = map(Path, args)
        if stage == "post-patch-single":
            assert json.loads((patch / 'patch-selection.json').read_text())['selection'] == 'single'
            assert 'BINRADAR_EXPERIMENT_LLM_SLOTS' not in os.environ
            progress('single:single-mutation')
            verdict = config.get('mutation', 'not_rejected')
            if verdict == 'failed':
                sys.exit(1)
            print(json.dumps(dict(mode='single', status='finished', exit_code=0,
                verified=False, binradar_verification=verdict,
                verification=dict(kind='mutation', final_observed=False, status=verdict))))
            progress('finished', 'finished')
        elif stage == "post-patch-plan":
            plan.parent.mkdir(parents=True, exist_ok=True)
            plan.mkdir()
        elif stage == "post-patch-paired":
            assert plan.is_dir()
            paired(plan)
        else:
            assert plan.is_dir()
            if mode == "llm":
                progress("llm:warm")
                wait_gate("warm")
            with synthesis_slot() if mode == "llm" else nullcontext():
                if mode == "llm":
                    progress("llm")
                    wait_gate("synthesis")
                (plan / mode).touch()
                assert not Path("fail-" + mode).exists()
finally:
    event("end")
'''


@pytest.fixture
def experiment(tmp_path, monkeypatch, benchmark):
    if shutil.which("just") is None:
        pytest.skip("just is required")
    monkeypatch.setenv("BINRADAR_EXPERIMENT_JOBS", "4")
    monkeypatch.setenv("BINRADAR_EXPERIMENT_LLM_JOBS", "2")
    monkeypatch.delenv("BINRADAR_EXPERIMENT_LLM_SLOTS", raising=False)
    monkeypatch.setenv("BINRADAR_EXPERIMENT_LLM_SLOT_DIR", str(tmp_path / "llm slots"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(_ROOT / "utils/taosc-llm/src"),
                       str(_ROOT), os.environ.get("PYTHONPATH", ""))))
    (tmp_path / benchmark).mkdir()
    (tmp_path / "scripts").mkdir()
    _copy_batch_justfile(benchmark, tmp_path / benchmark / "Justfile")
    for name in ("experiment.py", "experiment_monitor.py", "experiment_watch.py"):
        shutil.copyfile(_ROOT / "benchmarks/scripts" / name, tmp_path / "scripts" / name)
    worker = tmp_path / "fixture-subject.py"
    worker.write_text(_EXPERIMENT_SUBJECT)
    recipe = (
        "python := " + json.dumps(sys.executable) + "\n"
        "worker := " + json.dumps(str(worker)) + "\n"
        "taosc-init work:\n"
        "    {{quote(python)}} {{quote(worker)}} taosc-init {{quote(work)}}\n"
        "br-gen-con work:\n"
        "    {{quote(python)}} {{quote(worker)}} br-gen-con {{quote(work)}}\n"
        "binradar-select-patch work corpus flag patch:\n"
        "    {{quote(python)}} {{quote(worker)}} binradar-select-patch "
        "{{quote(work)}} {{quote(corpus)}} {{quote(flag)}} {{quote(patch)}}\n"
        "post-patch stage patch plan:\n"
        "    {{quote(python)}} {{quote(worker)}} post-patch "
        "{{quote(stage)}} {{quote(patch)}} {{quote(plan)}}\n"
    )
    processes = []
    gates = set()

    class Campaign:
        just = ["just", "--justfile", str(tmp_path / benchmark / "Justfile"),
                "--working-directory", str(tmp_path)]

        def prepare(self, *subjects, settings=None, input_text=None):
            for name in subjects:
                root = tmp_path / name
                root.mkdir(parents=True, exist_ok=True)
                (root / "Justfile").write_text(recipe)
                config = {"family": "single" if name == "fixed" else "erm"}
                config.update((settings or {}).get(name, {}))
                gates.update(config.get("gates", {}).values())
                (root / "fixture.json").write_text(json.dumps(config))
            (tmp_path / "exp.list").write_text(
                input_text if input_text is not None else "\n".join(subjects) + "\n")

        def command(self, *args, **kwargs):
            return subprocess.run(
                [sys.executable, str(tmp_path / "scripts/experiment.py"), *args],
                cwd=tmp_path, capture_output=True, text=True, timeout=15, **kwargs)

        def __call__(self, *subjects, paths=(), settings=None, env=None, input_text=None, paired=False):
            self.prepare(*subjects, settings=settings, input_text=input_text)
            recipe = "experiment-taosc-llm-paired" if paired else "experiment-taosc-llm"
            return subprocess.run(
                [*self.just, recipe, *paths], cwd=tmp_path,
                env=env, capture_output=True, text=True, timeout=20)

        def start(self, *subjects, paths=(), settings=None, env=None, paired=False):
            self.prepare(*subjects, settings=settings)
            recipe = "experiment-taosc-llm-paired" if paired else "experiment-taosc-llm"
            process = subprocess.Popen(
                [*self.just, recipe, *paths], cwd=tmp_path,
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, start_new_session=True)
            processes.append(process)
            return process

    try:
        yield Campaign()
    finally:
        # Release every bounded fixture gate before draining the scheduler. This also
        # cleans descendants if an assertion fails while GNU Parallel owns a worker.
        for gate in gates:
            (tmp_path / gate).touch()
        for process in processes:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            try:
                process.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.communicate(timeout=5)


def _campaign(tmp_path):
    return (tmp_path / "logs/experiment-taosc-llm/latest").resolve(strict=True)


def _fixture_events(tmp_path):
    path = tmp_path / "fixture-events.jsonl"
    return ([json.loads(line) for line in path.read_text().splitlines(keepends=True)
             if line.endswith("\n")] if path.exists() else [])


def _await(predicate, *, process=None, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        if process is not None and process.poll() is not None:
            stdout, stderr = process.communicate()
            pytest.fail(f"campaign exited before fixture barrier: {stdout}\n{stderr}")
        time.sleep(0.01)
    pytest.fail("fixture barrier did not complete before deadline")


@pytest.mark.parametrize('from_stage,paired', [
    ('post-patch-plan', False), ('post-patch-plan', True),
    ('post-patch-synthesis', False), ('post-patch-synthesis', True),
    ('post-patch-no-llm', False), ('post-patch-llm', False), ('post-patch-paired', True),
])
def test_experiment_restarts_selected_subjects_without_rewriting_upstream(
        tmp_path, experiment, from_stage, paired):
    work, patch, old_plan = 'initial work', 'selected patch', 'old plan'
    initial = experiment('ready', 'fixed', 'unlisted', paths=(work, patch, old_plan))
    assert initial.returncode == 0, initial.stderr
    previous = _campaign(tmp_path)
    retained = [previous / name for name in ('manifest.json', 'state.json', 'events.jsonl', 'subjects.list')]
    for subject in ('ready', 'fixed', 'unlisted'):
        retained.extend((tmp_path / subject / work / 'out/br-gen-con/corpus',
                         tmp_path / subject / patch / 'patch-selection.json'))
    retained.extend(tmp_path / subject / old_plan / mode
                    for subject in ('ready', 'unlisted') for mode in ('no-llm', 'llm'))
    before = {path: path.read_bytes() for path in retained}
    events_before = len(_fixture_events(tmp_path))
    inventory = tmp_path / 'lists' / 'retry subjects.list'
    inventory.parent.mkdir()
    inventory.write_text('\n./ready\nfixed\nready\n')
    # The list's own directory must not become the subject root. Exercise both
    # relative and absolute list paths and leave the default exp.list unchanged.
    list_arg = str(inventory if paired else inventory.relative_to(tmp_path))
    plan = 'selected patch/out/new plan' if from_stage == 'post-patch-plan' else old_plan
    recipe = 'experiment-taosc-llm-paired' if paired else 'experiment-taosc-llm'
    result = subprocess.run([*experiment.just, recipe, work, patch, plan,
                             '--from-stage', from_stage, '--exp-list', list_arg],
                            cwd=tmp_path, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    campaign = _campaign(tmp_path)
    assert campaign != previous
    assert {path: path.read_bytes() for path in retained} == before
    manifest = json.loads((campaign / 'manifest.json').read_text())
    assert manifest['subjects'] == ['ready', 'fixed']
    assert manifest['exp_list'] == str(inventory) and manifest['from_stage'] == from_stage
    assert (campaign / 'subjects.list').read_text() == 'ready\nfixed\n'
    stages = (*_CAMPAIGN_STAGES[:4], 'post-patch-paired') if paired else _CAMPAIGN_STAGES
    if from_stage == 'post-patch-plan':
        ran_stages = set(stages[3:])
    elif from_stage == 'post-patch-synthesis':
        ran_stages = set(stages[4:])
    else:
        ran_stages = {from_stage}
    skipped_stages = set(stages) - ran_stages
    state = json.loads((campaign / 'state.json').read_text())['subjects']
    assert all(state['ready'][stage]['status'] == 'skipped' for stage in skipped_stages)
    assert all(state['ready'][stage]['status'] == 'ok' for stage in ran_stages)
    assert all(cell['status'] == 'skipped' for cell in state['fixed'].values())
    events = _fixture_events(tmp_path)[events_before:]
    expected = ran_stages | ({'post-patch-no-llm', 'post-patch-llm'} if paired else set())
    assert {row['stage'] for row in events} == expected
    assert {row['subject'] for row in events} == {'ready'}
    assert not any((campaign / stage).exists() for stage in skipped_stages)
    status = experiment.command('status', str(campaign))
    assert status.returncode == 0 and 'completed 2/2' in status.stdout
    assert 'SKIPPED' in status.stdout


@pytest.mark.parametrize('paired', [False, True])
def test_single_only_rerun_preserves_upstream_and_rejects_invalid_results(tmp_path, experiment, paired):
    outcomes = {'fixed': 'not_rejected', 'counterexample': 'rejected', 'gap': 'unavailable',
                'broken': 'failed', 'invalid': 'verified'}
    subjects = [*outcomes, 'erm']
    experiment.prepare(*subjects, settings={name: {'family': 'single', 'mutation': outcome}
                                           for name, outcome in outcomes.items()})
    for subject in subjects:
        patch = tmp_path / subject / 'patch'
        patch.mkdir()
        (patch / 'patch-selection.json').write_text(json.dumps({
            'status': 'selected', 'selection': 'erm' if subject == 'erm' else 'single'}))
    result = experiment.command('run', 'work', 'patch', '--from-stage', 'post-patch-single',
                                *(['--paired'] if paired else []))
    assert result.returncode == 1, result.stderr
    campaign = _campaign(tmp_path)
    state = json.loads((campaign / 'state.json').read_text())['subjects']
    assert all(cell['status'] == 'skipped' for cell in state['erm'].values())
    assert {(e['subject'], e['stage']) for e in _fixture_events(tmp_path)} == {
        (subject, 'post-patch-single') for subject in outcomes}
    for name, outcome in outcomes.items():
        assert state[name]['binradar-select-patch']['status'] == 'skipped'
        assert state[name]['binradar-select-patch']['selection'] == 'single'
        cell = state[name]['post-patch-single']
        if name in ('broken', 'invalid'):
            assert cell['status'] == 'failed' and 'verification' not in cell
        else:
            assert cell['status'] == 'ok' and cell['verification'] == outcome
            assert outcome.upper() in result.stdout


def test_experiment_reentry_isolates_bad_selections_and_missing_preparation(tmp_path, experiment):
    subjects = ('missing', 'malformed', 'array', 'unselected', 'ready')
    experiment.prepare(*subjects)
    for subject in subjects[1:]:
        patch = tmp_path / subject / 'patch'
        patch.mkdir()
        payload = {'malformed': '{', 'array': '[]', 'unselected': '{"status":"failed","selection":"erm"}'}
        (patch / 'patch-selection.json').write_text(payload.get(subject, '{"status":"selected","selection":"erm"}'))
    result = experiment.command('run', 'work', 'patch', 'plan', '--from-stage', 'post-patch-plan')
    assert result.returncode != 0
    state = json.loads((_campaign(tmp_path) / 'state.json').read_text())['subjects']
    for subject in subjects[:-1]:
        assert state[subject]['post-patch-plan']['status'] == 'failed'
        assert all(state[subject][stage]['status'] == 'blocked' for stage in _CAMPAIGN_STAGES[4:])
    assert {row['subject'] for row in _fixture_events(tmp_path)} == {'ready'}
    assert all(state['ready'][stage]['status'] == 'ok' for stage in _CAMPAIGN_STAGES[3:])
    # An absent prepared run is a failed LLM job, never implicit preparation or
    # an excuse to recreate init/corpus/selection.
    (tmp_path / 'retry.list').write_text('ready\n')
    count = len(_fixture_events(tmp_path))
    failed = experiment.command('run', 'work', 'patch', 'missing-plan',
                                '--exp-list', 'retry.list', '--from-stage', 'post-patch-llm')
    assert failed.returncode != 0
    assert {row['stage'] for row in _fixture_events(tmp_path)[count:]} == {'post-patch-llm'}
    state = json.loads((_campaign(tmp_path) / 'state.json').read_text())['subjects']['ready']
    assert state['post-patch-llm']['status'] == 'failed'


def test_experiment_existing_plan_is_not_overwritten_or_used_after_failed_replanning(tmp_path, experiment):
    initial = experiment('ready')
    assert initial.returncode == 0, initial.stderr
    plan = tmp_path / 'ready/workdir-patch/out/observations'
    before = {p.name: p.read_bytes() for p in plan.iterdir()}
    count = len(_fixture_events(tmp_path))
    retry = experiment.command('run', 'workdir', 'workdir-patch', 'workdir-patch/out/observations',
                               '--from-stage', 'post-patch-plan')
    assert retry.returncode != 0
    assert {p.name: p.read_bytes() for p in plan.iterdir()} == before
    assert {row['stage'] for row in _fixture_events(tmp_path)[count:]} == {'post-patch-plan'}
    state = json.loads((_campaign(tmp_path) / 'state.json').read_text())['subjects']['ready']
    assert state['post-patch-plan']['status'] == 'failed'
    assert all(state[stage]['status'] == 'blocked' for stage in _CAMPAIGN_STAGES[4:])


def test_experiment_reentered_arms_keep_independent_failure_semantics(tmp_path, experiment):
    initial = experiment('ready')
    assert initial.returncode == 0, initial.stderr
    (tmp_path / 'ready/fail-no-llm').touch()
    retry = experiment.command('run', 'workdir', '--from-stage', 'post-patch-synthesis')
    assert retry.returncode != 0
    state = json.loads((_campaign(tmp_path) / 'state.json').read_text())['subjects']['ready']
    assert state['post-patch-no-llm']['status'] == 'failed'
    assert state['post-patch-llm']['status'] == 'ok'


@pytest.mark.parametrize('stage', ['br-gen-con', 'binradar-select-patch'])
def test_experiment_can_continue_completed_early_prerequisites(tmp_path, experiment, stage):
    experiment.prepare('ready')
    work = tmp_path / 'ready/work'
    work.mkdir()
    if stage == 'binradar-select-patch':
        corpus = work / 'out/br-gen-con/corpus'
        corpus.parent.mkdir(parents=True)
        corpus.write_text('fresh')
    result = experiment.command('run', 'work', 'patch', 'plan', '--from-stage', stage)
    assert result.returncode == 0, result.stdout + result.stderr
    assert {row['stage'] for row in _fixture_events(tmp_path)} == set(_CAMPAIGN_STAGES[_CAMPAIGN_STAGES.index(stage):])


def test_experiment_allows_replacing_existing_concrete_corpus_on_br_gen_con_reentry(tmp_path, experiment):
    experiment.prepare('ready')
    corpus = tmp_path / 'ready/work/out/br-gen-con/corpus'
    corpus.parent.mkdir(parents=True)
    corpus.write_text('stale partial concrete')
    result = experiment.command('run', 'work', 'patch', 'plan', '--from-stage', 'br-gen-con')
    assert result.returncode == 0, result.stdout + result.stderr
    assert {row['stage'] for row in _fixture_events(tmp_path)} == set(_CAMPAIGN_STAGES[1:])
    state = json.loads((_campaign(tmp_path) / 'state.json').read_text())['subjects']['ready']
    assert state['taosc-init']['status'] == 'skipped'
    assert all(state[stage]['status'] == 'ok' for stage in _CAMPAIGN_STAGES[1:])


@pytest.mark.parametrize('contents', [None, '', '\n  \n', '../outside\n'])
def test_experiment_invalid_explicit_inventory_creates_no_campaign(tmp_path, experiment, contents):
    experiment.prepare('ready')
    inventory = tmp_path / 'explicit.list'
    if contents is not None:
        inventory.write_text(contents)
    result = experiment.command('run', 'work', 'patch', 'plan', '--exp-list', str(inventory))
    assert result.returncode != 0
    assert not _fixture_events(tmp_path) and not (tmp_path / 'logs').exists()


@pytest.mark.parametrize('options', [('--from-stage', 'unknown'), ('--from-stage', 'post-patch-paired'),
                                     ('--paired', '--from-stage', 'post-patch-no-llm'),
                                     ('--paired', '--from-stage', 'post-patch-llm')])
def test_experiment_invalid_stage_mode_creates_no_campaign(tmp_path, experiment, options):
    experiment.prepare('ready')
    result = experiment.command('run', 'work', 'patch', 'plan', *options)
    assert result.returncode != 0
    assert not _fixture_events(tmp_path) and not (tmp_path / 'logs').exists()


def test_experiment_preserves_old_corpus_and_excludes_failed_plans(tmp_path, experiment):
    corpus = tmp_path / "old/workdir/out/br-gen-con/corpus"
    corpus.parent.mkdir(parents=True)
    corpus.write_text("retained")
    stale = tmp_path / "stale/saved plan"
    stale.mkdir(parents=True)
    result = experiment("old", "fixed", "stale", "ready", "ready", paths=("workdir", "new patch", "saved plan"))
    assert result.returncode != 0, result.stderr
    assert corpus.read_text() == "retained" and not (tmp_path / "old/new patch").exists()
    assert not (tmp_path / "fixed/saved plan").exists() and not list(stale.iterdir())
    assert {p.name for p in (tmp_path / "ready/saved plan").iterdir()} == {"no-llm", "llm"}
    state = json.loads((_campaign(tmp_path) / "state.json").read_text())["subjects"]
    assert state["old"]["taosc-init"]["status"] == "failed"
    assert all(state["old"][stage]["status"] == "blocked" for stage in _CAMPAIGN_STAGES[1:])
    assert state["stale"]["post-patch-plan"]["status"] == "failed"
    assert all(state["stale"][stage]["status"] == "blocked" for stage in _CAMPAIGN_STAGES[4:])
    assert not any(event["subject"] == "stale" and event["stage"] in _CAMPAIGN_STAGES[4:]
                   for event in _fixture_events(tmp_path))


@pytest.mark.parametrize("failure", [None, "no-llm", "llm"])
def test_experiment_waits_for_both_arms_and_reports_either_failure(tmp_path, experiment, failure):
    root = tmp_path / "ready"
    root.mkdir()
    if failure:
        (root / f"fail-{failure}").touch()
    result = experiment("ready")
    assert (result.returncode == 0) == (failure is None), result.stderr
    plan = root / "workdir-patch/out/observations"
    assert {p.name for p in plan.iterdir()} == {"no-llm", "llm"}


def test_experiment_stops_before_concrete_when_all_init_jobs_fail(tmp_path, experiment):
    (tmp_path / "old/workdir").mkdir(parents=True)
    result = experiment("old")
    assert result.returncode != 0 and not (tmp_path / "logs/br-gen-con").exists()
    assert not (tmp_path / "old/workdir/out").exists()


def test_experiment_streams_subjects_with_shared_and_independent_caps(tmp_path, experiment):
    settings = {"slow": {"gates": {"taosc-init": "release-slow"}}}
    settings.update({name: {"gates": {
        "post-patch-no-llm": "release-nonllm", "post-patch-llm": "release-llm",
    }} for name in ("fast", "third")})
    env = dict(os.environ, BINRADAR_EXPERIMENT_JOBS="2", BINRADAR_EXPERIMENT_LLM_JOBS="1")
    process = experiment.start("slow", "fast", "third", settings=settings, env=env)

    def started(stage):
        return [event for event in _fixture_events(tmp_path)
                if event["stage"] == stage and event["phase"] == "start"]

    _await(lambda: started("post-patch-no-llm") and started("post-patch-llm"), process=process)
    # A slow initializer and one no-LLM arm consume both ordinary slots; an
    # LLM arm must nevertheless run, rather than sharing that exhausted pool.
    assert not any(event["subject"] == "slow" and event["phase"] == "end"
                   for event in _fixture_events(tmp_path))
    (tmp_path / "release-nonllm").touch()
    _await(lambda: len([event for event in _fixture_events(tmp_path)
                       if event["stage"] == "post-patch-no-llm" and event["phase"] == "end"]) == 2,
           process=process)
    campaign = _campaign(tmp_path)
    state = json.loads((campaign / "state.json").read_text())
    assert sorted(state["subjects"][name]["post-patch-llm"]["status"]
                  for name in ("fast", "third")) == ["queued", "running"]
    assert len(started("post-patch-llm")) == 1
    status = experiment.command("status")
    assert status.returncode == 0, status.stderr
    assert all(name in status.stdout for name in ("slow", "fast", "third"))
    assert "running" in status.stdout.lower() and "post-patch-llm" in status.stdout
    (tmp_path / "release-llm").touch()
    _await(lambda: all((tmp_path / name / "workdir-patch/out/observations/llm").exists()
                      for name in ("fast", "third")), process=process)
    _await(lambda: all(json.loads((campaign / "state.json").read_text())["subjects"][name]
                      ["post-patch-llm"]["status"] == "ok" for name in ("fast", "third")),
           process=process)
    assert not (tmp_path / "slow/workdir").exists()
    (tmp_path / "release-slow").touch()
    stdout, stderr = process.communicate(timeout=12)
    assert process.returncode == 0, stdout + stderr

    active = {"ordinary": 0, "llm": 0}
    maxima = dict(active)
    for event in _fixture_events(tmp_path):
        pool = "llm" if event["stage"] == "post-patch-llm" else "ordinary"
        active[pool] += 1 if event["phase"] == "start" else -1
        assert active[pool] >= 0
        maxima[pool] = max(maxima[pool], active[pool])
    assert active == {"ordinary": 0, "llm": 0}
    assert maxima == {"ordinary": 2, "llm": 1}
    manifest = json.loads((campaign / "manifest.json").read_text())
    assert (manifest["jobs"], manifest["llm_jobs"]) == (2, 1)


@pytest.mark.parametrize('combined,runners,capacity', [(False, 10, 3), (True, 4, 1)])
def test_experiment_llm_preparation_overlaps_bounded_synthesis(tmp_path, experiment, combined, runners, capacity):
    stage = 'post-patch-llm'
    paths = ['--from-stage', stage]
    names = [f'job-{i}' for i in range(runners + 1)]
    env = dict(os.environ, BINRADAR_EXPERIMENT_LLM_JOBS='', BINRADAR_EXPERIMENT_LLM_SLOTS='')
    if combined:
        env.update(BINRADAR_EXPERIMENT_LLM_JOBS='2', BINRADAR_EXPERIMENT_LLM_SLOTS='2')
        paths.extend(['--combined', '--exp-list', 'exp.list', '--llm-jobs', str(runners), '--llm-slots', str(capacity)])
        suites = ('loftix', 'arvo')
        names = [f'{suites[i % 2]}/{name}' for i, name in enumerate(names)]
    for name in names:
        patch = tmp_path / name / 'workdir-patch'
        (patch / 'out/observations').mkdir(parents=True)
        (patch / 'patch-selection.json').write_text('{"status":"selected","selection":"erm"}')
    settings = {name: {'gates': {'synthesis': 'release-synthesis'}} for name in names}
    settings[names[0]]['gates']['warm'] = 'release-warm'
    process = experiment.start(*names, paths=paths, env=env, settings=settings)
    _await(lambda: len(_fixture_events(tmp_path)) >= runners, process=process)
    campaign = _campaign(tmp_path)
    state = json.loads((campaign / 'state.json').read_text())['subjects']
    assert state[names[-1]][stage]['status'] == 'queued'
    progress = [Path(state[name][stage]['progress_file']) for name in names[:-1]]

    def phases():
        return sorted(json.loads(path.read_text())['phase'] for path in progress if path.exists())

    # Hold one runner before admission: synthesis can fill every slot without it.
    _await(lambda: phases() == ['llm'] * capacity + ['llm:warm'] + ['wait_llm'] * (runners - capacity - 1),
           process=process)
    (tmp_path / 'release-warm').touch()
    _await(lambda: phases() == ['llm'] * capacity + ['wait_llm'] * (runners - capacity), process=process)
    views = [campaign]
    if combined:
        views.extend(_campaign(tmp_path / suite) for suite in suites)
    for view in views:
        manifest = json.loads((view / 'manifest.json').read_text())
        assert (manifest['llm_jobs'], manifest['llm_slots']) == (runners, capacity)
    status = experiment.command('status', str(campaign))
    assert f'llm={capacity}, wait_llm={runners - capacity}' in status.stdout
    (tmp_path / 'release-synthesis').touch()
    stdout, stderr = process.communicate(timeout=10)
    assert process.returncode == 0, stdout + stderr
    assert all((tmp_path / name / 'workdir-patch/out/observations/llm').exists() for name in names)


def test_experiment_combined_shared_budget_and_local_views(tmp_path, experiment, benchmark):
    # Exercise the actual parent recipes and both local views with overlapping names.
    other = 'arvo' if benchmark == 'loftix' else 'loftix'
    shutil.copyfile(_ROOT / 'benchmarks/Justfile', tmp_path / 'Justfile')
    shutil.copyfile(_ROOT / 'benchmarks/scripts/experiment.justfile', tmp_path / 'scripts/experiment.justfile')
    (tmp_path / other).mkdir()
    _copy_batch_justfile(other, tmp_path / other / 'Justfile')
    experiment.just = ['just']
    shared = 'project/same subject'
    for suite in (benchmark, other):
        (tmp_path / suite / 'exp.list').write_text(f'./{shared}\n{shared}\nproject/second\n')
    names = [f'{suite}/{name}' for name in (shared, 'project/second') for suite in ('loftix', 'arvo')]
    settings = {name: {'gates': {'taosc-init': 'release-' + name.split('/')[0]}} for name in names[:2]}
    (tmp_path / benchmark / shared).mkdir(parents=True)
    (tmp_path / benchmark / shared / 'fail-no-llm').touch()
    process = experiment.start(*names, paths=('--jobs', '2', '--llm-jobs', '1'), settings=settings)
    _await(lambda: len(_fixture_events(tmp_path)) >= 2, process=process)
    joint = _campaign(tmp_path)
    live = json.loads((joint / 'state.json').read_text())
    assert {name for name, cells in live['subjects'].items()
            if cells['taosc-init']['status'] == 'running'} == set(names[:2])
    assert all(live['subjects'][name]['taosc-init']['status'] == 'queued' for name in names[2:])
    assert (joint / 'subjects.list').read_text().splitlines() == names
    assert 'Ambiguous' in experiment.command('log', shared).stderr
    # The other suite must drain while the first one is still running.
    (tmp_path / ('release-' + other)).touch()
    good = _campaign(tmp_path / other)
    _await(lambda: json.loads((good / 'state.json').read_text())['status'] == 'completed', process=process)
    watch = subprocess.run(['just', 'experiment-watch'], cwd=tmp_path / other,
                           capture_output=True, text=True, timeout=3)
    assert watch.returncode == 0 and 'completed 2/2' in watch.stdout
    assert json.loads((joint / 'state.json').read_text())['status'] == 'running'
    (tmp_path / ('release-' + benchmark)).touch()
    stdout, stderr = process.communicate(timeout=10)
    assert process.returncode != 0, stdout + stderr
    assert 'failed 1/4' in stdout
    stage = 'post-patch-no-llm'
    for suite in (benchmark, other):
        local = _campaign(tmp_path / suite)
        assert local.name == joint.name
        state = json.loads((local / 'state.json').read_text())
        assert state['status'] == ('failed' if suite == benchmark else 'completed')
        assert list(state['subjects']) == [shared, 'project/second']
        events = [json.loads(line) for line in (local / 'events.jsonl').read_text().splitlines()]
        assert {e['subject'] for e in events} == {shared, 'project/second'}
        for suffix in ('', '.err'):
            stream = shared.replace('/', '_') + suffix
            path = joint / stage / f'{suite}_{stream}'
            assert path.samefile(local / stage / stream)
            assert f'{suite}/{shared}' in path.read_text()
        local_rows = (local / f'{stage}.tsv').read_text().splitlines()[1:]
        assert sorted(int(row.split('\t')[0]) for row in local_rows) == [1, 2]
    for directory, expected in ((tmp_path, [f'{benchmark}/{shared}']), (tmp_path / benchmark, [shared]),
                                (tmp_path / other, [])):
        result = subprocess.run(['just', 'failed', stage], cwd=directory,
                                capture_output=True, text=True, timeout=5)
        assert result.returncode == 0, result.stderr
        assert (directory / 'failed.list').read_text().splitlines() == expected

    # Joint extraction must feed a scoped retry, leaving the other suite's latest pinned.
    (tmp_path / benchmark / shared / 'fail-no-llm').unlink()
    retry = subprocess.run(['just', 'experiment-taosc-llm', '--exp-list', 'failed.list', '--from-stage', stage],
                           cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert retry.returncode == 0, retry.stdout + retry.stderr
    assert _campaign(tmp_path / other) == good
    assert _campaign(tmp_path) != joint
    assert (_campaign(tmp_path / benchmark) / 'subjects.list').read_text() == shared + '\n'
    assert json.loads((joint / 'state.json').read_text())['status'] == 'failed'


def test_experiment_combined_paired_progress_and_interrupt(tmp_path, experiment, benchmark):
    other = 'arvo' if benchmark == 'loftix' else 'loftix'
    names = [f'{benchmark}/active', f'{other}/waiting']
    for name in names:
        patch = tmp_path / name / 'workdir-patch'
        (patch / 'out/observations').mkdir(parents=True)
        (patch / 'patch-selection.json').write_text('{"status":"selected","selection":"erm"}')
    stage = 'post-patch-paired'
    process = experiment.start(*names, paired=True,
                               paths=('--combined', '--exp-list', 'exp.list', '--from-stage', stage, '--jobs', '1'),
                               settings={names[0]: {'gates': {'post-patch-no-llm': 'release-no-llm'}}})
    _await(lambda: any(e['stage'] == 'post-patch-no-llm' for e in _fixture_events(tmp_path)), process=process)
    joint = _campaign(tmp_path)
    local = _campaign(tmp_path / benchmark)
    assert (joint / 'progress' / stage / f'{benchmark}_active.json').samefile(local / 'progress' / stage / 'active.json')
    for root in (joint, local):
        report = experiment.command('status', str(root))
        assert report.returncode == 0 and 'NO_LLM' in report.stdout
    os.kill(json.loads((joint / 'state.json').read_text())['pid'], signal.SIGINT)
    stdout, stderr = process.communicate(timeout=10)
    assert process.returncode == 130, stdout + stderr
    for root in (joint, local, _campaign(tmp_path / other)):
        state = json.loads((root / 'state.json').read_text())
        assert state['status'] == 'interrupted'
        assert all(cells[stage]['status'] == 'cancelled' for cells in state['subjects'].values())
    assert not (_campaign(tmp_path / other) / stage).exists()


def test_experiment_combined_invalid_inventory_does_not_start_partial_campaign(tmp_path, experiment, benchmark):
    (tmp_path / benchmark / 'exp.list').write_text('project/ready\n')
    missing = experiment.command('run', '--combined')
    assert missing.returncode != 0 and 'exp.list' in missing.stderr
    unqualified = experiment.command('run', '--combined', '--exp-list', f'{benchmark}/exp.list')
    assert unqualified.returncode != 0 and 'loftix/SUBJECT' in unqualified.stderr
    assert not (tmp_path / 'logs').exists() and not (tmp_path / benchmark / 'logs').exists()


def test_experiment_selection_failures_logs_and_monitoring(tmp_path, experiment):
    ready = "project/ready subject"
    failed = "project/failed subject"
    (tmp_path / failed).mkdir(parents=True)
    (tmp_path / failed / "fail-no-llm").touch()
    settings = {
        "malformed": {"selection": "malformed"},
        "missing": {"selection": "missing"},
        "unselected": {"marker": {"status": "failed", "selection": "erm"}},
        "unknown-family": {"marker": {"status": "selected", "selection": "other"}},
    }
    subjects = (*settings, "fixed", failed, ready)
    paths = ("initial work", "selected patch", "saved plan")
    result = experiment(*subjects, ready, paths=paths, settings=settings)
    assert result.returncode != 0, result.stderr
    campaign = _campaign(tmp_path)
    assert (tmp_path / "logs/experiment-taosc-llm/latest").is_symlink()
    assert not os.path.isabs(os.readlink(tmp_path / "logs/experiment-taosc-llm/latest"))
    manifest = json.loads((campaign / "manifest.json").read_text())
    assert manifest["subjects"] == list(subjects)
    assert (manifest["workdir"], manifest["patchdir"], manifest["plan"]) == paths
    assert (campaign / "subjects.list").read_text().splitlines() == list(subjects)
    state = json.loads((campaign / "state.json").read_text())
    assert state["status"] == "failed" and state["updated"]
    for subject in settings:
        assert state["subjects"][subject]["binradar-select-patch"]["status"] == "failed"
        assert not (tmp_path / subject / paths[2]).exists()
        assert not any(event["subject"] == subject and event["stage"].startswith("post-patch-")
                       for event in _fixture_events(tmp_path))
    assert all(state["subjects"]["fixed"][stage]["status"] == "skipped"
               for stage in _CAMPAIGN_STAGES[3:])
    assert state["subjects"]["fixed"]["post-patch-single"]["verification"] == "not_rejected"
    assert state["subjects"][ready]["post-patch-single"]["status"] == "skipped"
    assert not (tmp_path / "fixed" / paths[2]).exists()
    assert state["subjects"][failed]["post-patch-no-llm"]["status"] == "failed"
    assert state["subjects"][failed]["post-patch-llm"]["status"] == "ok"
    assert all(state["subjects"][ready][stage]["status"] == "ok" for stage in _CAMPAIGN_STAGES)
    assert sum(event["subject"] == ready and event["stage"] == "taosc-init"
               and event["phase"] == "start" for event in _fixture_events(tmp_path)) == 1
    events = [json.loads(line) for line in (campaign / "events.jsonl").read_text().splitlines()]
    for stage in _CAMPAIGN_STAGES:
        assert [event["status"] for event in events
                if event["subject"] == ready and event["stage"] == stage] == ["queued", "running", "ok"]
        entry = state["subjects"][ready][stage]
        assert entry["started"] <= entry["finished"]
        assert (entry["exit"], entry["signal"]) == (0, 0)
    assert any(event["subject"] == failed and event["stage"] == "post-patch-no-llm"
               and event["status"] == "failed" for event in events)

    assert not (campaign / "raw").exists()
    for stage in _CAMPAIGN_STAGES:
        aggregate = campaign / (stage + ".tsv")
        assert aggregate.is_symlink() and (campaign / stage).is_symlink()
        rows = [line.split("\t", 8) for line in aggregate.read_text().splitlines()[1:]]
        assert rows
        assert sorted(int(row[0]) for row in rows) == list(range(1, len(rows) + 1))
        assert all(len(row) == 9 for row in rows)
        log_root = tmp_path / "logs" / stage
        assert (log_root / "latest.tsv").resolve() == aggregate.resolve()
        assert (log_root / "latest").resolve() == (campaign / stage).resolve()
        admitted = [subject for subject in subjects
                    if state["subjects"][subject][stage]["status"] in ("ok", "failed")]
        assert len(admitted) == len(rows)
        for subject in admitted:
            output = campaign / stage / subject.replace("/", "_")
            assert f"fixture stdout {subject} {stage}" in output.read_text()
            assert f"fixture stderr {subject} {stage}" in Path(str(output) + ".err").read_text()
    # Marker validation is a scheduler failure, not permission to rewrite the
    # successfully executed selector's original exit status.
    selection_rows = (campaign / "binradar-select-patch.tsv").read_text().splitlines()[1:]
    assert all(row.split("\t")[6:8] == ["0", "0"] for row in selection_rows)
    for mode, expected in (("failed", [failed]), ("success", [ready])):
        output = tmp_path / (mode + " subjects.list")
        extraction = subprocess.run(
            [*experiment.just, mode, "post-patch-no-llm", str(output),
             str(campaign / "post-patch-no-llm.tsv")],
            cwd=tmp_path, capture_output=True, text=True, timeout=5)
        assert extraction.returncode == 0, extraction.stderr
        assert output.read_text().splitlines() == expected
    before = _fixture_events(tmp_path)
    for command in ("status", "watch"):
        report = experiment.command(command)
        assert report.returncode == 0, report.stderr
        assert "failed" in report.stdout.lower() and ready in report.stdout
    # Follow both stdout and stderr for an explicitly requested subject/stage.
    log = subprocess.Popen(
        [sys.executable, str(tmp_path / "scripts/experiment.py"), "log", ready, "taosc-init"],
        cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        captured = b""
        with selectors.DefaultSelector() as selector:
            selector.register(log.stdout, selectors.EVENT_READ)
            selector.register(log.stderr, selectors.EVENT_READ)
            deadline = time.monotonic() + 5
            while not all(token in captured for token in (
                    b"fixture stdout", b"fixture stderr", ready.encode())):
                assert time.monotonic() < deadline, captured.decode(errors="replace")
                for key, _ in selector.select(timeout=0.1):
                    chunk = os.read(key.fileobj.fileno(), 65536)
                    if chunk:
                        captured += chunk
                    else:
                        selector.unregister(key.fileobj)
                assert selector.get_map(), captured.decode(errors="replace")
    finally:
        if log.poll() is None:
            os.killpg(log.pid, signal.SIGTERM)
        try:
            log.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(log.pid, signal.SIGKILL)
            log.communicate(timeout=3)
    assert _fixture_events(tmp_path) == before


@pytest.mark.parametrize("paths", [("", "patch", "plan"), ("/absolute", "patch", "plan"),
                                    ("work", "../patch", "plan"), ("work", "patch", "a/../plan"),
                                    ("work", "work/patch", "plan")])
def test_experiment_invalid_paths_never_launch_subjects(tmp_path, experiment, paths):
    result = experiment("ready", paths=paths)
    assert result.returncode != 0, result.stderr
    assert not _fixture_events(tmp_path)
    assert not (tmp_path / "ready/workdir").exists()


def test_experiment_empty_input_never_launches_subjects(tmp_path, experiment):
    result = experiment(input_text="\n  \n")
    assert result.returncode != 0, result.stderr
    assert not _fixture_events(tmp_path)


@pytest.mark.parametrize("limit", ["0", "-1", "1.5", "nan", "invalid"])
@pytest.mark.parametrize("option,variable", [
    ("--jobs", "BINRADAR_EXPERIMENT_JOBS"),
    ("--llm-jobs", "BINRADAR_EXPERIMENT_LLM_JOBS"),
    ("--llm-slots", "BINRADAR_EXPERIMENT_LLM_SLOTS"),
])
def test_experiment_invalid_job_limits_never_launch_subjects(
        tmp_path, experiment, limit, option, variable):
    experiment.prepare("ready")
    direct = experiment.command("run", "workdir", "patch", "plan", option + "=" + limit)
    assert direct.returncode != 0, direct.stderr
    env = dict(os.environ, **{variable: limit})
    recipe = subprocess.run(
        [*experiment.just, "experiment-taosc-llm"], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=5)
    assert recipe.returncode != 0, recipe.stderr
    assert not _fixture_events(tmp_path)
    assert not (tmp_path / "ready/workdir").exists()


def test_experiment_interrupt_stops_active_jobs_and_exits_130(tmp_path, experiment):
    env = dict(os.environ, BINRADAR_EXPERIMENT_JOBS="1", BINRADAR_EXPERIMENT_LLM_JOBS="1")
    process = experiment.start("active", "queued", settings={
        "active": {"gates": {"taosc-init": "release-interrupted"}},
    }, env=env)
    _await(lambda: _fixture_events(tmp_path), process=process)
    campaign = _campaign(tmp_path)
    owner = json.loads((campaign / "state.json").read_text())["pid"]
    os.kill(owner, signal.SIGINT)
    stdout, stderr = process.communicate(timeout=10)
    assert process.returncode == 130, stdout + stderr
    assert not (tmp_path / "active/workdir").exists()
    events = _fixture_events(tmp_path)
    assert all(event["subject"] == "active" and event["stage"] == "taosc-init" for event in events)
    state = json.loads((campaign / "state.json").read_text())
    assert state["status"] == "interrupted"
    assert all(entry["status"] == "cancelled"
               for stages in state["subjects"].values()
               for entry in stages.values())


@pytest.mark.parametrize("second_sigint", [False, True])
def test_experiment_interrupt_escalates_or_force_kills_stubborn_jobs(tmp_path, experiment, second_sigint):
    env = dict(os.environ, BINRADAR_EXPERIMENT_JOBS="1", BINRADAR_EXPERIMENT_LLM_JOBS="1",
               BINRADAR_EXPERIMENT_GRACE_SECONDS="30" if second_sigint else "0.2")
    process = experiment.start("stubborn", "queued", settings={
        "stubborn": {"ignore_sigint": True, "ignore_sigterm": True,
                     "gates": {"taosc-init": "never-released"}},
    }, env=env)
    _await(lambda: _fixture_events(tmp_path), process=process)
    campaign = _campaign(tmp_path)
    owner = json.loads((campaign / "state.json").read_text())["pid"]
    os.kill(owner, signal.SIGINT)
    if second_sigint:
        _await(lambda: json.loads((campaign / "state.json").read_text())["status"] == "interrupting",
               process=process)
        os.kill(owner, signal.SIGINT)
    stdout, stderr = process.communicate(timeout=10)
    assert process.returncode == 130, stdout + stderr
    state = json.loads((campaign / "state.json").read_text())
    assert state["status"] == "interrupted"
    assert state["subjects"]["stubborn"]["taosc-init"]["status"] == "cancelled"
    assert state["subjects"]["queued"]["taosc-init"]["status"] == "cancelled"


def test_experiment_empty_env_defaults_and_varying_llm_jobs_share_slot_dir(tmp_path, experiment):
    env = dict(os.environ, BINRADAR_EXPERIMENT_JOBS="", BINRADAR_EXPERIMENT_LLM_JOBS="",
               BINRADAR_EXPERIMENT_LLM_SLOT_DIR="")
    # Inspect the default namespace without taking a slot from a live campaign.
    result = experiment("fixed", paths=("w-fixed",), env=env, paired=True)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((_campaign(tmp_path) / 'manifest.json').read_text())
    assert manifest['llm_slot_dir'] == f'/tmp/binradar-llm-slots-{os.getuid()}'
    shared = tmp_path / "shared-slots"
    result = experiment("ready", paths=("w0", "p0", "p0/plan", "--llm-slot-dir", str(shared)), env=env, paired=True)
    assert result.returncode == 0, result.stderr
    assert (shared / 'slot-0').is_file() and not (tmp_path / 'slot-0').exists()
    for idx, llm_jobs in enumerate(("2", "4"), 1):
        env = dict(os.environ, BINRADAR_EXPERIMENT_JOBS="4", BINRADAR_EXPERIMENT_LLM_JOBS=llm_jobs,
                   BINRADAR_EXPERIMENT_LLM_SLOTS=str(idx), BINRADAR_EXPERIMENT_LLM_SLOT_DIR=str(shared))
        result = experiment("ready", paths=(f"w{idx}", f"p{idx}", f"p{idx}/plan"), env=env, paired=True)
        assert result.returncode == 0, result.stderr
        manifest = json.loads((_campaign(tmp_path) / 'manifest.json').read_text())
        assert (manifest['llm_jobs'], manifest['llm_slots']) == (int(llm_jobs), idx)
    assert not (shared / "capacity").exists()


def test_paired_experiment_only_limits_llm_synthesis_and_reports_waiters(tmp_path, experiment):
    names = tuple(f"project/pair {number}" for number in range(5))
    settings = {name: {"gates": {"post-patch-llm": "release-paired-llm"}} for name in names}
    env = dict(os.environ, BINRADAR_EXPERIMENT_JOBS="6", BINRADAR_EXPERIMENT_LLM_JOBS="1",
               BINRADAR_EXPERIMENT_LLM_SLOTS="3")
    process = experiment.start(*names, settings=settings, env=env, paired=True)

    def ready():
        events = _fixture_events(tmp_path)
        return (sum(row["stage"] == "post-patch-no-llm" and row["phase"] == "end" for row in events) == 5
                and sum(row["stage"] == "post-patch-llm" and row["phase"] == "start" for row in events) == 3)

    _await(ready, process=process)
    campaign = _campaign(tmp_path)
    manifest = json.loads((campaign / "manifest.json").read_text())
    assert manifest["mode"] == "paired"
    assert manifest["stages"] == [*_CAMPAIGN_STAGES[:3], "post-patch-single", "post-patch-plan", "post-patch-paired"]
    assert manifest["llm_slot_dir"] == str(tmp_path / "llm slots")
    assert (manifest["llm_jobs"], manifest["llm_slots"]) == (1, 3)
    state = json.loads((campaign / "state.json").read_text())

    def phases():
        return [json.loads(Path(state["subjects"][name]["post-patch-paired"]["progress_file"]).read_text())["phase"]
                for name in names]

    _await(lambda: sorted(phases()) == ["llm", "llm", "llm", "wait_llm", "wait_llm"], process=process)
    status = experiment.command("status", str(campaign))
    assert status.returncode == 0, status.stderr
    assert "WAIT_LLM" in status.stdout and "PAIRED" in status.stdout
    for name in names:
        plan = tmp_path / name / "workdir-patch/out/observations"
        assert (plan / "mutation-owner").is_file() and (plan / "no-llm").exists()
        assert not (plan / "llm").exists()
    (tmp_path / "release-paired-llm").touch()
    stdout, stderr = process.communicate(timeout=12)
    assert process.returncode == 0, stdout + stderr
    assert not (tmp_path / "logs/post-patch-llm").exists()
    assert not (tmp_path / "logs/post-patch-no-llm").exists()
    rows = (campaign / "post-patch-paired.tsv").read_text().splitlines()[1:]
    assert len(rows) == 5 and all(row.split("\t")[6:8] == ["0", "0"] for row in rows)
    active = maximum = 0
    for row in _fixture_events(tmp_path):
        if row["stage"] == "post-patch-llm":
            active += 1 if row["phase"] == "start" else -1
            maximum = max(maximum, active)
    assert active == 0 and maximum == 3
    final = json.loads((campaign / "state.json").read_text())
    assert final["status"] == "completed"
    assert all(final["subjects"][name]["post-patch-paired"]["status"] == "ok" for name in names)


@pytest.mark.parametrize("failure", ["no-llm", "llm"])
def test_paired_experiment_keeps_completed_arm_and_stops_failed_pair(tmp_path, experiment, failure):
    (tmp_path / "failed").mkdir()
    (tmp_path / "failed" / f"fail-{failure}").touch()
    result = experiment("failed", "ready", "fixed", paired=True)
    assert result.returncode != 0, result.stderr
    failed_plan = tmp_path / "failed/workdir-patch/out/observations"
    assert (failed_plan / "no-llm").exists()
    assert (failed_plan / "llm").exists() == (failure == "llm")
    assert (tmp_path / "ready/workdir-patch/out/observations/llm").exists()
    assert not (tmp_path / "fixed/workdir-patch/out/observations").exists()
    state = json.loads((_campaign(tmp_path) / "state.json").read_text())
    assert state["subjects"]["failed"]["post-patch-paired"]["status"] == "failed"
    assert state["subjects"]["ready"]["post-patch-paired"]["status"] == "ok"
    assert state["subjects"]["fixed"]["post-patch-paired"]["status"] == "skipped"
    assert state["subjects"]["fixed"]["post-patch-single"]["verification"] == "not_rejected"
    if failure == "no-llm":
        assert not any(row["subject"] == "failed" and row["stage"] == "post-patch-llm"
                       for row in _fixture_events(tmp_path))


def test_paired_experiment_does_not_reuse_failed_init_or_plan(tmp_path, experiment):
    old = tmp_path / "old/workdir/out/br-gen-con/corpus"
    old.parent.mkdir(parents=True)
    old.write_text("retained")
    stale = tmp_path / "stale/workdir-patch/out/observations"
    stale.mkdir(parents=True)
    result = experiment("old", "stale", "ready", paired=True)
    assert result.returncode != 0, result.stderr
    assert old.read_text() == "retained"
    assert not (tmp_path / "old/workdir-patch").exists()
    assert not list(stale.iterdir())
    assert (tmp_path / "ready/workdir-patch/out/observations/llm").exists()
    for row in _fixture_events(tmp_path):
        if row["subject"] in {"old", "stale"}:
            assert row["stage"] != "post-patch-paired"


def test_batch_run_timestamped_logs_resume_and_extract(tmp_path, benchmark):
    if shutil.which("just") is None or shutil.which("parallel") is None:
        pytest.skip("just and GNU Parallel are required")
    _copy_batch_justfile(benchmark, tmp_path / "Justfile")
    for line in (tmp_path / "Justfile").read_text(encoding="utf-8").splitlines():
        if not line.lstrip().startswith("#") and "parallel " in line:
            assert " -k" not in line and "--keep-order" not in line
    flag = tmp_path / "allow-second"
    runs_log = tmp_path / "runs.log"
    for name in ("proj/s1", "proj/s2"):
        subject = tmp_path / name
        subject.mkdir(parents=True)
        (subject / "Justfile").write_text(
            "demo workdir:\n"
            "    #!/usr/bin/env bash\n"
            "    set -euo pipefail\n"
            f"    echo \"{name}\" >> '{runs_log}'\n"
            "    echo \"ok:{{workdir}}:$PWD:TZ=${TZ:-unset}\"\n"
            f"    if [[ \"$PWD\" == */proj/s2 && ! -f '{flag}' ]]; then exit 1; fi\n"
        )
    (tmp_path / "subjects.list").write_text("proj/s1\nproj/s2\n")

    first = subprocess.run(
        ["just", "run", "demo", "work 1", "subjects.list", "2"],
        cwd=tmp_path, capture_output=True, text=True, timeout=15,
    )
    assert first.returncode != 0
    assert sorted(runs_log.read_text().splitlines()) == ["proj/s1", "proj/s2"]
    log_dir = tmp_path / "logs/demo"
    first_tsv = os.readlink(log_dir / "latest.tsv")
    first_res = os.readlink(log_dir / "latest")
    assert first_tsv == f"{first_res}.tsv"
    assert (log_dir / first_res / "proj_s1").is_file()
    assert (log_dir / first_res / "proj_s2").is_file()
    # TZ=Asia/Seoul must stay scoped to log naming, not leak into jobs.
    assert "TZ=Asia/Seoul" not in (log_dir / first_res / "proj_s1").read_text(encoding="utf-8")

    failed = subprocess.run(
        ["just", "failed", "demo", "failed.list"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert failed.returncode == 0, failed.stderr
    assert (tmp_path / "failed.list").read_text().splitlines() == ["proj/s2"]

    success = subprocess.run(
        ["just", "success", "demo", "success.list"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert success.returncode == 0, success.stderr
    assert (tmp_path / "success.list").read_text().splitlines() == ["proj/s1"]

    flag.write_text("ok\n")
    resumed = subprocess.run(
        ["just", "resume", "demo", "work 1", "subjects.list", "2"],
        cwd=tmp_path, capture_output=True, text=True, timeout=15,
    )
    assert resumed.returncode == 0, resumed.stderr
    assert os.readlink(log_dir / "latest.tsv") == first_tsv
    # Only the failed subject should have been re-executed.
    assert runs_log.read_text().splitlines().count("proj/s1") == 1
    assert runs_log.read_text().splitlines().count("proj/s2") == 2

    failed_after = subprocess.run(
        ["just", "failed", "demo", "failed-after.list"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert failed_after.returncode == 0, failed_after.stderr
    assert (tmp_path / "failed-after.list").read_text().splitlines() == []

    success_after = subprocess.run(
        ["just", "success", "demo", "success-after.list"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert success_after.returncode == 0, success_after.stderr
    assert (tmp_path / "success-after.list").read_text().splitlines() == ["proj/s1", "proj/s2"]

    second = subprocess.run(
        ["just", "run", "demo", "work 1", "subjects.list", "2"],
        cwd=tmp_path, capture_output=True, text=True, timeout=15,
    )
    assert second.returncode == 0, second.stderr
    second_tsv = os.readlink(log_dir / "latest.tsv")
    assert second_tsv != first_tsv
    assert (log_dir / first_tsv).is_file()
    assert (log_dir / second_tsv).is_file()
