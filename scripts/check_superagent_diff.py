#!/usr/bin/env python3
"""Protected-path guard for resident-superagent pull requests.

A resident `dsh-superagent` runs maintenance-class work only; the paths that
carry the oracle, the gates, the task/campaign lifecycle and the agent's own
rules stay under human review. This script fails a pull request whose diff
touches one of those paths, and is what `.github/workflows/superagent-guard.yml`
runs.

Usage:

    # CI: diff a pull request head against its base
    python scripts/check_superagent_diff.py --base origin/main --head HEAD

    # local: inspect an explicit list
    git diff --name-only origin/main...HEAD | \
        python scripts/check_superagent_diff.py --paths-from-stdin

    # maintainer override (mirrors the `superagent:allow-protected` label)
    python scripts/check_superagent_diff.py --base origin/main --head HEAD \
        --allow-protected

Exit codes: 0 clean (or explicitly overridden), 1 a protected path changed,
2 usage/environment error. The override prints a warning to stderr; it does not
silence the listing.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Iterable, Sequence

# Directories whose every file is protected. Reasons are printed with the path.
PROTECTED_PREFIXES: tuple[tuple[str, str], ...] = (
    ("enginetailor/", "runtime, oracle, judges and gates"),
    ("tasks/", "frozen task contracts"),
    ("orchestrate/", "dispatch, supervision and verification plane"),
    ("campaigns/", "campaign state and objectives"),
    ("runs/", "archived experiment evidence"),
    ("targets/", "deployment closures and qualification receipts"),
    ("probe/", "measurement probes"),
    ("skills/", "curated decision knowledge"),
    ("recipes/", "curated reusable mechanisms"),
    (".github/workflows/", "CI definitions, including this guard's workflow"),
)

# Individual files outside those directories.
PROTECTED_FILES: tuple[tuple[str, str], ...] = (
    ("AGENTS.md", "the agent's own operating rules"),
    ("CLAUDE.md", "the agent's own operating rules"),
    ("CONTRIBUTING.md", "contribution and issue/Pull-request policy"),
    ("docs/SUPERAGENT.md", "this contract"),
    ("docs/PHILOSOPHY.md", "the north-star design"),
    ("scripts/check_superagent_diff.py", "the guard itself"),
    ("scripts/make_base.sh", "the one-way substrate projection"),
    ("base-manifest.paths", "reviewed base inventory"),
    ("base-manifest.exclude", "reviewed base exclusions"),
    ("base-manifest.metal", "reviewed base-metal inventory"),
)


def violation(path: str) -> str | None:
    """Return why `path` is protected, or None when it is allowed."""
    normalized = path.strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if not normalized or normalized.startswith("#"):
        return None
    for name, reason in PROTECTED_FILES:
        if normalized == name:
            return reason
    for prefix, reason in PROTECTED_PREFIXES:
        if normalized.startswith(prefix):
            return reason
    return None


def classify(paths: Iterable[str]) -> list[tuple[str, str]]:
    """Return `(path, reason)` for every protected path, in input order."""
    found = []
    seen = set()
    for raw in paths:
        path = raw.strip()
        if not path or path in seen:
            continue
        seen.add(path)
        reason = violation(path)
        if reason is not None:
            found.append((path, reason))
    return found


def git_names(base: str, head: str, cwd: str | None = None) -> list[str]:
    """Return the paths changed between `base` and `head` (merge-base diff)."""
    cmd = ["git", "diff", "--name-only", "--no-renames", f"{base}...{head}"]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    if result.returncode != 0:
        raise SystemExit(
            f"check_superagent_diff: git diff failed ({' '.join(cmd)}):\n"
            f"{result.stderr.strip()}"
        )
    return [line for line in result.stdout.splitlines() if line.strip()]


def read_paths(args: argparse.Namespace) -> list[str]:
    if args.paths_from_stdin:
        return sys.stdin.read().splitlines()
    if args.paths_from_file:
        with open(args.paths_from_file, encoding="utf-8") as handle:
            return handle.read().splitlines()
    if args.paths:
        return list(args.paths)
    return git_names(args.base, args.head)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail a resident-superagent pull request that touches a protected path."
    )
    parser.add_argument("--base", default="origin/main", help="base ref (default: origin/main)")
    parser.add_argument("--head", default="HEAD", help="head ref (default: HEAD)")
    parser.add_argument(
        "--paths", nargs="+", metavar="PATH", help="check these paths instead of a git diff"
    )
    parser.add_argument(
        "--paths-from-file", metavar="FILE", help="read one path per line instead of a git diff"
    )
    parser.add_argument(
        "--paths-from-stdin", action="store_true", help="read one path per line from stdin"
    )
    parser.add_argument(
        "--allow-protected",
        action="store_true",
        help="maintainer override; mirrors the superagent:allow-protected label",
    )
    args = parser.parse_args(argv)

    paths = read_paths(args)
    offending = classify(paths)
    if not offending:
        print(f"superagent guard: {len(paths)} changed path(s), none protected")
        return 0

    print(
        f"superagent guard: {len(offending)} protected path(s) in {len(paths)} changed file(s)",
        file=sys.stderr,
    )
    for path, reason in offending:
        print(f"  {path}  ({reason})", file=sys.stderr)
    print(
        "A resident superagent must not change these paths. "
        "A maintainer may apply the `superagent:allow-protected` label to review one exception.",
        file=sys.stderr,
    )
    if args.allow_protected:
        print(
            "OVERRIDE APPLIED: --allow-protected / superagent:allow-protected is set; "
            "the trusted gate still decides acceptance.",
            file=sys.stderr,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
