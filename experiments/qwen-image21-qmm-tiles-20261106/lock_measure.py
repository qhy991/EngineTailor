#!/usr/bin/env python3
"""Exec a measurement command while holding the repository's Metal locks.

``orchestrate.lock_run`` supervises its child in a separate process (and,
without a tty, starts a new session), which is fine for ordinary commands but
not for ``xctrace --attach``: the recorder must attach to the actual
``measure.py`` pid and the lock must belong to that pid's process group.

This wrapper acquires the same two POSIX advisory locks in the same sorted
order and then ``exec`` s the command in place, so the launcher's ``$!`` is
the traced process, the locks survive the exec, and no supervisor process
sits between the recorder and the target.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import sys
from pathlib import Path


def canonical(paths: list[str]) -> list[str]:
    return sorted({str(Path(path).expanduser().resolve()) for path in paths})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", action="append", required=True,
                        help="lock file; repeat for a set")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("a command after -- is required")

    descriptors: list[int] = []
    try:
        for path in canonical(args.lock):
            descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            # Lock descriptors must survive exec; clear FD_CLOEXEC explicitly.
            fcntl.fcntl(descriptor, fcntl.F_SETFD, 0)
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            descriptors.append(descriptor)
        os.execv(command[0], command)
    except OSError as exc:
        print(f"lock-measure: {exc}", file=sys.stderr)
        return 127 if isinstance(exc, FileNotFoundError) else 1
    finally:
        # Unreachable after a successful exec; reached only on failure.
        for descriptor in reversed(descriptors):
            try:
                os.close(descriptor)
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
