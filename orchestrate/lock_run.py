"""Run one command under POSIX advisory locks on Linux and macOS.

The supervising process keeps each lock until its child exits, including when
the supervisor receives a termination signal. Lock descriptors also survive
the child's exec, so killing only the supervisor cannot release a live job's
lock. An interactive child retains its controlling terminal and job control.
There is no environment-based claim that a lock is already held.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
from typing import Sequence


def run_locked(paths: Sequence[str], command: Sequence[str]) -> int:
    """Acquire all locks in a consistent order, then supervise the command."""
    if not paths or not command:
        raise ValueError("at least one lock and a command are required")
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
        for path in sorted({str(Path(path).expanduser().resolve()) for path in paths}):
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
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("a command after -- is required")
    try:
        return run_locked(args.lock, command)
    except OSError as exc:
        print(f"lock-run: {exc}", file=sys.stderr)
        return 127 if isinstance(exc, FileNotFoundError) else 1


if __name__ == "__main__":
    raise SystemExit(main())
