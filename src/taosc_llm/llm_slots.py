"""Opt-in, host-local synthesis slots retained by descendant-owning guardians."""
from __future__ import annotations

import fcntl
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable


def default_slot_dir() -> Path:
    return Path(f"/tmp/binradar-llm-slots-{os.getuid()}")


class LlmSlots:
    def __init__(self, directory: Path, capacity: int):
        if capacity < 1:
            raise ValueError("LLM slot capacity must be positive")
        self.directory, self.capacity = directory, capacity

    @contextmanager
    def acquire(self, check: Callable[[], None]):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        while True:
            check()
            for index in range(self.capacity):
                descriptor = os.open(self.directory / f"slot-{index}",
                                     os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
                try:
                    try:
                        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    check()
                    yield descriptor, index
                    return
                finally:
                    # NEVER LOCK_UN: the synthesis guardian shares this open
                    # description and must retain its lock until children drain.
                    os.close(descriptor)
            time.sleep(0.1)
