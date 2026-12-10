"""Cross-platform advisory file lock for coordinating host-wide Docker subnet reservations."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import TracebackType

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


class FileLockTimeoutError(TimeoutError):
    """Raised when an exclusive host file lock cannot be acquired before timeout."""


class FileLock:
    """Exclusive non-blocking-retry advisory lock usable as a context manager."""

    def __init__(
        self,
        lock_path: Path,
        *,
        timeout_sec: float = 60.0,
        poll_interval_sec: float = 0.05,
    ) -> None:
        if timeout_sec < 0:
            raise ValueError("timeout_sec must be non-negative.")
        if poll_interval_sec <= 0:
            raise ValueError("poll_interval_sec must be positive.")
        self._lock_path = lock_path
        self._timeout_sec = timeout_sec
        self._poll_interval_sec = poll_interval_sec
        self._fd: int | None = None

    @property
    def lock_path(self) -> Path:
        return self._lock_path

    def acquire(self) -> None:
        if self._fd is not None:
            raise RuntimeError(f"Lock {self._lock_path} is already held by this instance.")

        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR
        fd = os.open(self._lock_path, flags, 0o600)

        deadline = time.monotonic() + self._timeout_sec
        try:
            while True:
                if self._try_lock_fd(fd):
                    self._fd = fd
                    return
                if time.monotonic() >= deadline:
                    raise FileLockTimeoutError(
                        f"Timed out after {self._timeout_sec:.2f}s waiting for lock {self._lock_path}."
                    )
                time.sleep(self._poll_interval_sec)
        except BaseException:
            os.close(fd)
            raise

    def release(self) -> None:
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        try:
            self._unlock_fd(fd)
        finally:
            os.close(fd)

    def _try_lock_fd(self, fd: int) -> bool:
        if sys.platform == "win32":
            if os.fstat(fd).st_size == 0:
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, b"0")
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return True
            except OSError:
                return False
        else:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                return False

    def _unlock_fd(self, fd: int) -> None:
        if sys.platform == "win32":
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)

    def __enter__(self) -> FileLock:
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.release()
