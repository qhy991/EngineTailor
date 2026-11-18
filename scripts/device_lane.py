"""The shared accelerator lane: is the host device idle, and may a test own it?

``scripts/run-tests.sh`` runs CPU-only by default.  Device tests (pytest marker
``device``) use a real Metal/MLX device and some of them also take the shared
advisory lock that every measured Metal job uses.  On a shared host a device
test must never *wait* for another lane: it either gets the lock now, or it is
skipped with the reason.  This module is the one implementation of that rule,
used by the pytest conftest (the enforcement point) and by ``run-tests.sh``
(the preflight line a person reads).

It is stdlib-only and read-only by default.  ``DeviceLease.acquire`` takes the
same ``flock(2)`` locks as ``orchestrate/lock_run.py``, with a short bounded
poll and without creating an unfair blocking queue: failing to acquire is a
skip, not a wait.

Environment:
    ENGINETAILOR_TEST_DEVICE_LOCKS   ``:``-separated lock paths to use instead
                                     of the canonical host locks (tests only).
    ENGINETAILOR_TEST_MAX_LOAD       Override the soft load ceiling.

Exit codes for the CLI:
    0  device idle (or no device lock exists yet)
    3  device busy / load above the ceiling / lock state unreadable
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

DEFAULT_LOCKS = (
    Path("/tmp/enginetailor-metal.lock"),
    Path.home() / ".cache/enginetailor/metal-measure.lock",
)

# A probe must not wait for a measurement lane.  The buyer of a device-test run
# either gets the lock now (plus a short courtesy retry for a lane that is
# releasing) or skips the device tests; it never queues behind a 35-minute job.
ACQUIRE_TIMEOUT_SECONDS = 2.0


def configured_locks(paths: Sequence[str | Path] | None = None) -> tuple[Path, ...]:
    """Resolve the lock set for this session from arguments or the environment."""
    if paths:
        return tuple(Path(path).expanduser() for path in paths)
    raw = os.environ.get("ENGINETAILOR_TEST_DEVICE_LOCKS")
    if raw:
        return tuple(Path(part).expanduser() for part in raw.split(":") if part)
    return DEFAULT_LOCKS


def load_ceiling() -> float:
    """Soft load ceiling; the device lock remains the authoritative busy signal."""
    configured = os.environ.get("ENGINETAILOR_TEST_MAX_LOAD")
    if configured:
        return float(configured)
    return max(4.0, float(os.cpu_count() or 4) * 2.0)


def _holder_pids(path: Path) -> list[int] | None:
    """Lock holders reported by lsof, or None when lsof cannot answer."""
    tool = "/usr/sbin/lsof" if Path("/usr/sbin/lsof").exists() else shutil.which("lsof")
    if tool is None:
        return None
    try:
        result = subprocess.run(
            [tool, "-t", str(path)], capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode not in (0, 1):
        return None
    return [int(item) for item in result.stdout.split() if item.isdigit()]


@dataclass
class LockState:
    path: str
    exists: bool
    free: bool
    holder_pids: list[int] | None = None
    error: str | None = None

    def to_json(self) -> dict:
        return {
            "path": self.path,
            "exists": self.exists,
            "free": self.free,
            "holder_pids": self.holder_pids,
            "error": self.error,
        }


def probe_lock(path: Path) -> LockState:
    """One non-blocking question: is this lock free right now?

    A missing lock file is free: ``lock_run`` creates it when a job starts.  A
    missing file is not created here, so a preflight has no side effects.
    """
    resolved = Path(path).expanduser()
    try:
        resolved = resolved.resolve()
    except OSError:
        pass
    if not resolved.exists():
        return LockState(str(resolved), exists=False, free=True)
    try:
        descriptor = os.open(resolved, os.O_RDWR)
    except OSError as exc:
        return LockState(str(resolved), exists=True, free=False, error=str(exc))
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # Close our own descriptor first: lsof would otherwise report this
            # probe as a holder, muddying the message with our own PID.
            os.close(descriptor)
            descriptor = -1
            return LockState(
                str(resolved), exists=True, free=False, holder_pids=_holder_pids(resolved)
            )
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        return LockState(str(resolved), exists=True, free=True)
    finally:
        if descriptor >= 0:
            os.close(descriptor)


@dataclass
class DeviceState:
    available: bool
    reasons: list[str] = field(default_factory=list)
    locks: list[LockState] = field(default_factory=list)
    load1: float | None = None
    max_load: float = 0.0

    def to_json(self) -> dict:
        return {
            "available": self.available,
            "reasons": self.reasons,
            "locks": [lock.to_json() for lock in self.locks],
            "load1": self.load1,
            "max_load": self.max_load,
        }

    def describe(self) -> str:
        if self.available:
            load = "unknown" if self.load1 is None else f"{self.load1:.2f}"
            return f"device idle; load {load} (soft max {self.max_load:.1f})"
        return "device busy: " + "; ".join(self.reasons)


def probe(
    paths: Sequence[str | Path] | None = None, *, max_load: float | None = None
) -> DeviceState:
    """Read-only device availability for the CPU/device split and its message."""
    ceiling = load_ceiling() if max_load is None else max_load
    locks = [probe_lock(path) for path in configured_locks(paths)]
    try:
        load1 = float(os.getloadavg()[0])
    except (OSError, AttributeError):
        load1 = None

    reasons: list[str] = []
    for lock in locks:
        if lock.free:
            continue
        if lock.error:
            reasons.append(f"{lock.path} unreadable ({lock.error})")
        elif lock.holder_pids:
            reasons.append(
                f"{lock.path} held by pid {', '.join(map(str, lock.holder_pids))}"
            )
        elif lock.holder_pids is None:
            reasons.append(f"{lock.path} held (lsof unavailable)")
        else:
            reasons.append(f"{lock.path} held")
    if load1 is not None and load1 > ceiling:
        reasons.append(f"load 1-minute {load1:.2f} exceeds {ceiling:.1f}")
    return DeviceState(not reasons, reasons, locks, load1, ceiling)


class DeviceLease:
    """Own the canonical accelerator locks for one device test, or refuse.

    Acquisition is bounded: a short non-blocking retry loop.  Failure releases
    anything already taken and returns the reason, so the caller can skip the
    device tests instead of hanging behind another lane.
    """

    def __init__(
        self,
        paths: Sequence[str | Path] | None = None,
        *,
        max_load: float | None = None,
        acquire_timeout: float = ACQUIRE_TIMEOUT_SECONDS,
    ):
        self.paths = configured_locks(paths)
        self.max_load = load_ceiling() if max_load is None else max_load
        self.acquire_timeout = acquire_timeout
        self._descriptors: list[int] = []
        self._lock_files: list[object] = []

    @property
    def held(self) -> bool:
        return bool(self._descriptors)

    def acquire(self) -> DeviceState:
        state = probe(self.paths, max_load=self.max_load)
        if not state.available:
            return state

        deadline = time.monotonic() + self.acquire_timeout
        delay = 0.02
        while True:
            held: list[int] = []
            files: list[object] = []
            failure: str | None = None
            try:
                for path in self.paths:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    handle = open(path, "a+")
                    files.append(handle)
                    try:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        failure = f"{path} acquired by another lane"
                        break
                    os.set_inheritable(handle.fileno(), True)
                    held.append(handle.fileno())
            except OSError as exc:  # permission/disk problems are a skip, not a wait
                failure = f"cannot lock the accelerator: {exc}"
            if failure is None:
                self._descriptors = held
                self._lock_files = files
                return DeviceState(True, [], state.locks, state.load1, state.max_load)
            for handle in files:
                handle.close()
            if time.monotonic() >= deadline:
                state = probe(self.paths, max_load=self.max_load)
                if state.available:  # it looked free, but we could not own it
                    state.available = False
                    state.reasons = [failure]
                return state
            time.sleep(min(delay, max(deadline - time.monotonic(), 0)))
            delay = min(delay * 2, 0.2)

    def release(self) -> None:
        for handle in reversed(self._lock_files):
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()
        self._lock_files = []
        self._descriptors = []


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Report whether the shared accelerator device is idle (read-only probe)."
    )
    parser.add_argument("--lock", action="append", default=None, metavar="PATH",
                        help="lock path to probe (repeatable; default: canonical host locks)")
    parser.add_argument("--max-load", type=float, default=None,
                        help="soft load ceiling (default: %g or ENGINETAILOR_TEST_MAX_LOAD)" % load_ceiling())
    parser.add_argument("--json", action="store_true", help="print machine-readable state")
    parser.add_argument("--wait", type=float, default=0.0,
                        help="bounded seconds to wait before reporting busy (default: 0)")
    args = parser.parse_args(list(argv) if argv is not None else None)

    state = probe(args.lock, max_load=args.max_load)
    if state.available and args.wait > 0:
        lease = DeviceLease(args.lock, max_load=args.max_load, acquire_timeout=args.wait)
        state = lease.acquire()
        lease.release()
    print(json.dumps(state.to_json(), indent=2, sort_keys=True) if args.json else state.describe())
    return 0 if state.available else 3


if __name__ == "__main__":
    sys.exit(main())
