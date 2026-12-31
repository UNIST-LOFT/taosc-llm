"""Retain only a provider lease until its process is settled or killed.

The isolated guardian has no credentials, tools or unrelated child descriptors.
An unexpected owner disconnect kills the provider process group before capacity
can be reused. An acknowledged settled turn explicitly releases it, including
while the original adapter stays idle for optional host feedback.
"""
from __future__ import annotations

import os
from pathlib import Path
import select
import signal
import subprocess
import sys


class ProviderLeaseGuard:
    def __init__(self, provider_pid, descriptor):
        read_fd, self.write_fd = os.pipe()
        try:
            self.process = subprocess.Popen(
                [sys.executable, '-I', '-S', str(Path(__file__).resolve()),
                 str(provider_pid), str(read_fd), str(descriptor)],
                pass_fds=(read_fd, descriptor), stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True)
        except BaseException:
            os.close(self.write_fd)
            raise
        finally:
            os.close(read_fd)

    def release(self):
        if self.write_fd is not None:
            try:
                os.write(self.write_fd, b'R')
            except BrokenPipeError:
                pass  # The provider had already exited.
            finally:
                os.close(self.write_fd)
                self.write_fd = None
            if self.process.wait() != 0:
                raise RuntimeError('provider lease guardian failed')


def _guard(provider_pid, control, lease):
    try:
        provider = os.pidfd_open(provider_pid)
    except ProcessLookupError:
        return
    try:
        ready, _, _ = select.select((control, provider), (), ())
        if control in ready and os.read(control, 1) != b'R':
            try:
                os.killpg(provider_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            select.select((provider,), (), ())
    finally:
        os.close(provider)
        os.close(control)
        os.close(lease)


if __name__ == '__main__':
    _guard(*(int(value) for value in sys.argv[1:]))
