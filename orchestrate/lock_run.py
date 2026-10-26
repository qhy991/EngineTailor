"""Run one command under POSIX advisory locks on Linux and macOS.

The supervising process keeps each lock until its child exits, including when
the supervisor receives a termination signal. Lock descriptors also survive
the child's exec, so killing only the supervisor cannot release a live job's
lock. An interactive child retains its controlling terminal and job control.
There is no environment-based claim that a lock is already held.

The default mode sorts the paths and blocks on each lock in turn. The opt-in
ordered mode (`--acquire-order=argument --acquire-timeout=SECONDS`) takes the
locks in the caller's order, never waits while holding a partial set, and
fails before starting the command once the deadline passes. A contender that
gets the first lock but not the second releases the first, so a legacy holder
that took the locks in the opposite order can still finish.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Sequence


class LockTimeout(TimeoutError):
    """The ordered lock set was not acquired before the deadline; no command ran."""


def canonical_paths(paths: Sequence[str], *, ordered: bool) -> list[str]:
    """Resolved lock paths: sorted and unique by default, or in argument order with duplicates dropped."""
    resolved = [str(Path(path).expanduser().resolve()) for path in paths]
    return list(dict.fromkeys(resolved)) if ordered else sorted(set(resolved))


def acquire_ordered(paths: Sequence[str], timeout: float, *, backoff: float = 0.05,
                    clock=time.monotonic, sleep=time.sleep) -> list[int]:
    """All-or-release acquisition in the given order: nonblocking tries, full release on contention, bounded."""
    deadline = clock() + timeout
    delay = backoff
    while True:
        held: list[int] = []
        try:
            for path in paths:
                descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
                held.append(descriptor)
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return held
        except BlockingIOError:
            for descriptor in reversed(held):
                os.close(descriptor)
        except BaseException:
            for descriptor in reversed(held):
                os.close(descriptor)
            raise
        if clock() >= deadline:
            raise LockTimeout(f"could not acquire {len(paths)} locks in order within {timeout:g} s")
        sleep(min(delay, max(deadline - clock(), 0)))
        delay = min(delay * 2, 1.0)


def run_locked(paths: Sequence[str], command: Sequence[str], *, ordered: bool = False,
               timeout: float | None = None) -> int:
    """Acquire the lock set (sorted and blocking, or ordered all-or-release), then supervise the command."""
    if not paths or not command:
        raise ValueError("at least one lock and a command are required")
    if ordered != (timeout is not None):
        raise ValueError("ordered acquisition requires a timeout, and a timeout requires ordered acquisition")
    if timeout is not None and not timeout > 0:
        raise ValueError("the acquisition timeout must be positive")
    descriptors: list[int] = []
    child: subprocess.Popen | None = None
    pending_signals: list[int] = []
    previous_handlers = {}
    separate_group = not sys.stdin.isatty()

    def forward(signum, _frame):
        if child is None:
            pending_signals.append(signum)
            return
        try:
            if separate_group:
                os.killpg(child.pid, signum)
            else:
                child.send_signal(signum)
        except ProcessLookupError:
            pass

    try:
        if ordered:
            descriptors.extend(acquire_ordered(canonical_paths(paths, ordered=True), timeout))
        else:
            for path in canonical_paths(paths, ordered=False):
                descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
                descriptors.append(descriptor)
                fcntl.flock(descriptor, fcntl.LOCK_EX)
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
            previous_handlers[signum] = signal.signal(signum, forward)
        child = subprocess.Popen(
            list(command),
            pass_fds=tuple(descriptors),
            start_new_session=separate_group,
        )
        for signum in pending_signals:
            forward(signum, None)
        returncode = child.wait()
        return returncode if returncode >= 0 else 128 - returncode
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        # Closing instead of LOCK_UN preserves a live descendant's inherited
        # lock if the command unexpectedly leaves a child behind.
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", action="append", required=True, help="lock file; repeat for a set")
    parser.add_argument("--acquire-order", choices=("sorted", "argument"), default="sorted",
                        help="sorted blocking acquisition (default) or argument-order all-or-release")
    parser.add_argument("--acquire-timeout", type=float,
                        help="seconds to keep retrying the ordered set; required with --acquire-order=argument")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("a command after -- is required")
    ordered = args.acquire_order == "argument"
    if ordered != (args.acquire_timeout is not None):
        parser.error("--acquire-order=argument and --acquire-timeout must be given together")
    try:
        return run_locked(args.lock, command, ordered=ordered, timeout=args.acquire_timeout)
    except LockTimeout as exc:
        print(f"lock-run: {exc}", file=sys.stderr)
        return 75
    except OSError as exc:
        print(f"lock-run: {exc}", file=sys.stderr)
        return 127 if isinstance(exc, FileNotFoundError) else 1


if __name__ == "__main__":
    raise SystemExit(main())
