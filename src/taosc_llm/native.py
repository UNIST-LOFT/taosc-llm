"""Asynchronous cleanup for owned Pi process sessions."""

import os
import signal


async def kill_process(process) -> None:
    """Reap an owned process session before propagating cancellation."""
    if process.returncode is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    await process.wait()
