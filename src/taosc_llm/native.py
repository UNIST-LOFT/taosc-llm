"""Host-owned direct native execution with an allowlisted environment."""

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile


def native_environment() -> dict[str, str]:
    """Do not inherit credentials, HOME, preload hooks, or SDK discovery state."""
    allowed = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "LC_COLLATE", "LC_MESSAGES",
               "LC_NUMERIC", "LC_TIME", "E9TOOL", "E9COMPILE",
               "C_INCLUDE_PATH", "LIBRARY_PATH")
    return {name: os.environ[name] for name in allowed if name in os.environ}


async def kill_process(process) -> None:
    """Reap an owned process session before propagating cancellation."""
    if process.returncode is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    await process.wait()


def run_native(command: list[str], scratch: Path, *, timeout: int = 300,
               extra_env: dict[str, str] | None = None,
               check: bool = True) -> subprocess.CompletedProcess:
    """Run an argv directly with a private cwd, HOME and TMPDIR.

    Container permissions and inherited resource limits apply. Extra environment
    is restricted to the fixture selector, never arbitrary preload, shell,
    dynamic-loader or provider configuration.
    """
    if not command:
        raise ValueError("empty native command")
    environment = native_environment()
    if extra_env:
        if set(extra_env) - {"PATCH_ID", "TAOSC_PRED", "BRCACHE_STACK_SIZE"}:
            raise ValueError("unsupported native environment field")
        environment.update(extra_env)
    executable = shutil.which(command[0], path=environment.get("PATH"))
    if executable is None:
        raise FileNotFoundError("native executable is unavailable")
    command = [str(Path(executable).absolute()), *command[1:]]
    scratch = Path(scratch).resolve(strict=True)
    with TemporaryDirectory(prefix=".native-", dir=scratch) as temporary:
        environment.update(HOME=temporary, TMPDIR=temporary, LC_ALL="C")
        with TemporaryFile() as output, TemporaryFile() as errors:
            process = subprocess.Popen(command, cwd=scratch, env=environment,
                                       stdin=subprocess.DEVNULL, stdout=output,
                                       stderr=errors, start_new_session=True)
            try:
                returncode = process.wait(timeout=timeout)
            except BaseException:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise
            output.seek(0)
            errors.seek(0)
            stdout = output.read(65537)
            stderr = errors.read(65537)
            if len(stdout) > 65536 or len(stderr) > 65536:
                raise RuntimeError("native diagnostic output exceeded 64 KiB")
            result = subprocess.CompletedProcess(command, returncode, stdout, stderr)
    if check and returncode:
        if stderr:
            sys.stderr.write(stderr.decode("utf-8", errors="replace"))
        raise subprocess.CalledProcessError(returncode, command, stdout, stderr)
    return result


def build_command(command: list[str], stage: Path) -> None:
    run_native(command, stage)
