"""Harmless native execution under container permissions and inherited limits."""

import json
import resource
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from binradar.native_exec import run_native


def test_native_can_access_synthetic_file_outside_scratch(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    external = tmp_path / "synthetic.txt"
    external.write_text("synthetic fixture value")
    result = run_native([
        sys.executable, "-I", "-S", "-c",
        "from pathlib import Path; import sys; "
        "path = Path(sys.argv[1]); print(path.read_text()); "
        "path.write_text('updated fixture value')",
        str(external),
    ], scratch, timeout=5)
    assert result.stdout == b"synthetic fixture value\n"
    assert external.read_text() == "updated fixture value"


def test_native_credentials_are_absent_and_home_is_private(tmp_path, monkeypatch):
    credentials = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY")
    for name in credentials:
        monkeypatch.setenv(name, "never-pass-to-native-child")
    monkeypatch.setenv("HOME", str(tmp_path / "ambient-home"))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "ambient-tmp"))
    result = run_native([
        sys.executable, "-I", "-S", "-c",
        "import json, os, sys; "
        "print(json.dumps({'credentials': [os.getenv(name) for name in sys.argv[1:]], "
        "'home': os.environ['HOME'], 'tmpdir': os.environ['TMPDIR'], "
        "'cwd': os.getcwd(), 'private_exists': os.path.isdir(os.environ['HOME'])}))",
        *credentials,
    ], tmp_path, timeout=5)
    observed = json.loads(result.stdout)
    assert observed["credentials"] == [None] * len(credentials)
    private = Path(observed["home"])
    assert private.parent == tmp_path.resolve()
    assert private.name.startswith(".native-")
    assert observed["tmpdir"] == str(private)
    assert observed["cwd"] == str(tmp_path.resolve())
    assert observed["private_exists"]
    assert not private.exists()


def test_native_inherits_resource_limits(tmp_path):
    names = ("RLIMIT_CPU", "RLIMIT_AS", "RLIMIT_FSIZE", "RLIMIT_NOFILE",
             "RLIMIT_NPROC", "RLIMIT_CORE", "RLIMIT_STACK")
    expected = {name: list(resource.getrlimit(getattr(resource, name))) for name in names}
    result = run_native([
        sys.executable, "-I", "-S", "-c",
        "import json, resource, sys; "
        "print(json.dumps({name: resource.getrlimit(getattr(resource, name)) "
        "for name in sys.argv[1:]}))",
        *names,
    ], tmp_path, timeout=5)
    assert json.loads(result.stdout) == expected


def test_native_sparse_write_beyond_former_one_gib_limit(tmp_path):
    inherited = resource.getrlimit(resource.RLIMIT_FSIZE)
    if inherited[0] != resource.RLIM_INFINITY:
        pytest.skip(f"sparse write requires inherited unlimited RLIMIT_FSIZE, got {inherited}")
    offset = (1 << 30) + 4096
    result = run_native([
        sys.executable, "-I", "-S", "-c",
        "import os, sys; "
        "file = open('sparse.bin', 'wb'); file.seek(int(sys.argv[1])); "
        "file.write(b'x'); file.close(); print(os.stat('sparse.bin').st_size)",
        str(offset),
    ], tmp_path, timeout=5)
    assert int(result.stdout) == offset + 1
    assert (tmp_path / "sparse.bin").stat().st_size == offset + 1


def test_native_abort_preserves_sigabrt(tmp_path):
    aborted = run_native([
        sys.executable, "-I", "-S", "-c",
        "import os, resource; resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); os.abort()",
    ], tmp_path, timeout=5, check=False)
    assert aborted.returncode == -signal.SIGABRT


@pytest.mark.parametrize("check", [False, True])
def test_native_exit_125_is_an_ordinary_command_status(tmp_path, check):
    command = [
        sys.executable, "-I", "-S", "-c",
        "import sys; print('native stdout'); "
        "print('native stderr', file=sys.stderr); sys.exit(125)",
    ]
    if check:
        with pytest.raises(subprocess.CalledProcessError) as raised:
            run_native(command, tmp_path, timeout=5)
        result = raised.value
    else:
        result = run_native(command, tmp_path, timeout=5, check=False)
    assert result.returncode == 125
    assert result.stdout == b"native stdout\n"
    assert result.stderr == b"native stderr\n"
