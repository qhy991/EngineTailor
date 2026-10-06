#!/usr/bin/env python3
"""Execute the verified acceptance contract exactly, without a shell."""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import signal
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchestrate.gate_registry import capability
from orchestrate.verify_config import resolve

DEFAULT_TIMEOUT_SECONDS = 3600.0
_VERDICT_RE = re.compile(r"^(?:GATE|CONTROL) (?:PASS|FAIL)(?::|\s|$)")


def _clean_environment(
    environ: Mapping[str, str],
    contract_environment: Mapping[str, str],
) -> dict[str, str]:
    """Remove ambient candidate knobs, then apply the trusted contract."""
    child = dict(environ)
    preserved_enginetailor = {
        key: child[key]
        # These are dispatch-pinned authorities, not candidate selectors.
        # The supervisor clears ambient values before restoring its trusted
        # verify_env; preserve them across the second sanitization boundary.
        for key in ("ENGINETAILOR_MODEL_DIR", "ENGINETAILOR_MODEL_REPO", "ENGINETAILOR_CAMPAIGN_GPUS",
                    "ENGINETAILOR_DSPARK_DRAFT_DIR")
        if key in child
    }
    for key in list(child):
        if key.startswith("ENGINETAILOR_") or key in ("PYTHONHOME", "PYTHONPATH"):
            child.pop(key, None)
    child.update(preserved_enginetailor)
    child.update(contract_environment)
    return child


def _run_captured(
    argv: list[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: float,
) -> tuple[int, str]:
    process = subprocess.Popen(
        argv,
        cwd=cwd,
        env=dict(environment),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            output, _ = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
        print(output, end="", flush=True)
        print(
            f"acceptance runner: FAIL — timed out after {timeout_seconds:g}s",
            file=sys.stderr,
        )
        return 124, output
    print(output, end="", flush=True)
    return process.returncode, output


def _has_expected_verdict(output: str, expected: str) -> bool:
    verdicts = [
        line.strip()
        for line in output.splitlines()
        if _VERDICT_RE.match(line.strip())
    ]
    return len(verdicts) == 1 and (
        verdicts[0] == expected
        or verdicts[0].startswith(expected + " ")
        or verdicts[0].startswith(expected + ":")
    )


def command(
    worktree: Path,
    *,
    negative_control: bool = False,
    python_executable: str | None = None,
) -> tuple[list[str], dict[str, str], dict[str, object]]:
    """Resolve a trusted command, substituting only the verifier interpreter."""
    config = resolve(worktree)
    argv = list(config["argv"])
    argv[0] = python_executable or sys.executable
    registered = capability(str(config["gate_module"]))
    if negative_control:
        argv = registered.control.resolve(argv)
    if registered.trusted_entry:
        # Registry-owned opt-in only: TASK/RESULT/environment cannot choose an
        # executable. Avoid importing a same-named worker gate from its cwd.
        root = Path(__file__).resolve().parents[1]
        entry = root.joinpath(*str(config["gate_module"]).split(".")).with_suffix(".py")
        if not entry.is_file() or not entry.resolve().is_relative_to(root):
            raise ValueError("registered trusted gate entry is missing or escaped control checkout")
        argv = [argv[0], str(entry), "--runtime-worktree", str(worktree.resolve()), *argv[3:]]
    environment = dict(config["environment"])
    if registered.trusted_entry:
        # Absolute model-lane scripts otherwise put profile.py ahead of the
        # standard library profile module when Transformers imports cProfile.
        # The trusted entry explicitly adds only its control repository root.
        environment["PYTHONSAFEPATH"] = "1"
    return argv, environment, config


def execute(
    worktree: Path,
    *,
    negative_control: bool = False,
    environ: Mapping[str, str] | None = None,
    python_executable: str | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> int:
    """Run the faithful gate or its registered control invocation."""
    argv, contract_environment, config = command(
        worktree,
        negative_control=negative_control,
        python_executable=python_executable,
    )
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    child_environment = _clean_environment(
        os.environ if environ is None else environ,
        contract_environment,
    )
    environment_keys = ",".join(sorted(contract_environment)) or "(none)"
    variant = "negative-control" if negative_control else "faithful"
    print(
        "acceptance:"
        f" mode={config['mode']} variant={variant}"
        f" env={environment_keys} argv={shlex.join(argv)}",
        flush=True,
    )
    returncode, output = _run_captured(
        argv,
        cwd=worktree,
        environment=child_environment,
        timeout_seconds=timeout_seconds,
    )
    if returncode != 0:
        return returncode if returncode >= 0 else 128 - returncode
    registered = capability(str(config["gate_module"]))
    expected = (
        registered.control.expected_marker
        if negative_control
        else registered.faithful_marker
    )
    if not _has_expected_verdict(output, expected):
        print(
            "acceptance runner: FAIL — child exited zero without exactly one "
            f"{expected!r} verdict",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="execute the verified task acceptance command"
    )
    parser.add_argument("worktree", type=Path)
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
    )
    args = parser.parse_args(argv)
    try:
        return execute(
            args.worktree.resolve(),
            negative_control=args.negative_control,
            timeout_seconds=args.timeout_seconds,
        )
    except (OSError, ValueError) as exc:
        print(f"acceptance runner: FAIL — {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
