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
    for key, value in {"BINARY": "fixture", "POC_INPUT": "poc", "GUIX_SPEC": "fixture", "TEST_CMD": "@@"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("TAOSC_LLM_OBSERVATION_TIMEOUT", raising=False)
    subject = tmp_path / "subject"
    subject.mkdir()
    (subject / "Justfile").write_text(f'import "{_ROOT / "benchmarks/loftix/loftix.justfile"}"\n')
    selection = subject / "selected work" / "patch-selection.json"
    selection.parent.mkdir()
    selection.write_text(json.dumps({"status": "selected", "selection": "erm"}))
    return subject, capture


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
    assert args[args.index("--stop-after") + 1] == "observations"


@pytest.mark.parametrize("mode", ["no-llm", "provider"])
def test_post_patch_static_analysis_is_provider_only(recipe_environment, mode):
    subject, capture = recipe_environment
    result = subprocess.run(
        ["just", "post-patch", mode, "selected work", "saved plan"],
        cwd=subject, capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 0, result.stderr
    args = json.loads(capture.read_text())
    assert args[args.index("--mode") + 1] == mode
    assert args[args.index("--observation-plan") + 1] == (
        "saved plan/observation-analysis/observation-plan.json")
    assert ("--rea" in args) == (mode == "provider")
    assert ("--provider-env" in args) == (mode == "provider")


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
    assert args[args.index("--output") + 1] == "fresh plan run"
    assert (tmp_path / "logs/post-patch-plan.tsv").is_file()
