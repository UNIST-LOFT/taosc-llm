"""Post-selection recipe reachability without invoking native tools or cohorts."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def recipe_environment(tmp_path, monkeypatch):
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
        "Path(os.environ['RUNNER_ARGUMENTS']).write_text(json.dumps(args))\n"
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
    (subject / "Justfile").write_text(f'import "{_ROOT / "benchmarks/loftix/loftix.justfile"}"\n')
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
        tmp_path, init_recipe_environment, native_exit):
    if shutil.which("parallel") is None:
        pytest.skip("GNU Parallel is not installed")
    subject, _ = init_recipe_environment
    shutil.copyfile(_ROOT / "benchmarks/loftix/Justfile", tmp_path / "Justfile")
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
def test_post_patch_reuses_prepared_run_with_provider_only_static_analysis(recipe_environment, mode):
    subject, capture = recipe_environment
    result = subprocess.run(
        ["just", "post-patch", mode, "selected work", "saved plan"],
        cwd=subject, capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 0, result.stderr
    args = json.loads(capture.read_text())
    assert args[args.index("--mode") + 1] == mode
    assert args[args.index("--prepared-run") + 1] == "saved plan"
    assert not {"--observation-plan", "--plan-observations", "--concrete-run", "--mount-namespace"}.intersection(args)
    assert args[args.index("--run-prefix") + 1] == "post-patch-" + mode
    for option in ("--rea", "--provider-env", "--session-feedback", "--pi-sdk-root"):
        assert (option in args) == (mode in ("llm", "paired"))


def test_invalid_namespace_setting_never_launches_a_producer(recipe_environment, monkeypatch):
    subject, capture = recipe_environment
    monkeypatch.setenv("TAOSC_LLM_MOUNT_NAMESPACE", "yes")
    result = subprocess.run(["just", "post-patch", "no-llm", "selected work", "saved plan"],
                            cwd=subject, capture_output=True, text=True, timeout=5)
    assert result.returncode and "TAOSC_LLM_MOUNT_NAMESPACE" in result.stderr
    assert not capture.exists()


def test_batch_paired_dispatches_one_job_per_selected_erm(tmp_path, recipe_environment, monkeypatch):
    monkeypatch.setenv("TAOSC_LLM_MOUNT_NAMESPACE", "1")
    if shutil.which("parallel") is None:
        pytest.skip("GNU Parallel is not installed")
    subject, capture = recipe_environment
    shutil.copyfile(_ROOT / "benchmarks/loftix/Justfile", tmp_path / "Justfile")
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
        tmp_path, recipe_environment, monkeypatch):
    if shutil.which("parallel") is None:
        pytest.skip("GNU Parallel is not installed")
    subject, capture = recipe_environment
    shutil.copyfile(_ROOT / "benchmarks/loftix/Justfile", tmp_path / "Justfile")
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


@pytest.fixture
def experiment(tmp_path):
    if shutil.which("just") is None or shutil.which("parallel") is None:
        pytest.skip("just and GNU Parallel are required")
    shutil.copyfile(_ROOT / "benchmarks/loftix/Justfile", tmp_path / "Justfile")
    # File-only subjects: a repeated concrete run would overwrite the retained corpus.
    recipe = r'''
taosc-init work:
    mkdir -- {{quote(work)}}
br-gen-con work:
    mkdir -p {{quote(work)}}/out/br-gen-con
    echo fresh > {{quote(work)}}/out/br-gen-con/corpus
binradar-select-patch work corpus flag patch:
    test -s {{quote(corpus)}}/corpus && test {{quote(flag)}} = --output
    mkdir -- {{quote(patch)}}
    cp selection.json {{quote(patch)}}/patch-selection.json
post-patch stage patch plan:
    #!/usr/bin/env bash
    set -eu
    plan={{quote(plan)}}; stage={{quote(stage)}}
    if [[ $stage == plan ]]; then mkdir -p "$(dirname "$plan")"; mkdir "$plan"; exit; fi
    test -d "$plan"
    touch "$plan/$stage"
    test ! -e "fail-$stage"
'''
    def run(*subjects, paths=()):
        for name in subjects:
            root = tmp_path / name
            root.mkdir(exist_ok=True)
            (root / "Justfile").write_text(recipe)
            family = "single" if name == "fixed" else "erm"
            (root / "selection.json").write_text(json.dumps({"status": "selected", "selection": family}))
        (tmp_path / "exp.list").write_text("\n".join(subjects) + "\n")
        return subprocess.run(["just", "experiment-taosc-llm", *paths], cwd=tmp_path,
                              capture_output=True, text=True, timeout=20)
    return run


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


def test_batch_run_timestamped_logs_resume_and_extract(tmp_path):
    if shutil.which("just") is None or shutil.which("parallel") is None:
        pytest.skip("just and GNU Parallel are required")
    shutil.copyfile(_ROOT / "benchmarks/loftix/Justfile", tmp_path / "Justfile")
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
