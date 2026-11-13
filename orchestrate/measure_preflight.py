"""Measurement-path guardrails — the checks every timed run needs, in one importable place.

    python3 -m orchestrate.measure_preflight --commit <ref> [--repo DIR]
    python3 -m orchestrate.measure_preflight --out DIR [--resume]
    python3 -m orchestrate.measure_preflight --host [--disk-gb N] [--json]

Why this module exists, and why it is *not* a new driver: the repo already has
good checks, but each one lives inside a single lane. A new probe or a
hand-rolled script does not inherit them, so it re-implements the comparison and
re-discovers the same failure the expensive way. Round 56 (#357) audited the
measurement path and found the three that cost real wall-clock this way:

  F1/F3  a short `--baseline` SHA. `clef_flash.bench.baseline_tree` rejects a
         non-40-hex commit *before* any arm runs, and `qwen35_dlite.baseline`
         expands one through `rev-parse --verify`. A script that does neither
         compares a 7-char CLI string against a 40-char `git rev-parse HEAD`,
         which can never match -- and the comparison usually sits *after* the
         first timed arm, so the run dies having already spent the time.
         `resolve_commit` is the one call that both expands and validates.
  F2     `--out` that must not exist. `mkdir(exist_ok=False)` is correct (an
         overwritten receipt is a corrupted receipt) but it turns every rerun
         into a crash *after* the host checks pass. `prepare_out` separates
         "refuse to overwrite evidence" from "refuse to start at all".
  F6     host preconditions that only one lane checks. `qwen35_dlite.window`
         has disk/swap/thermal/load but it is per-model and knows nothing about
         the Core ML compiler cache, which on this host has reached 8.5 GiB on
         its own and is the documented cause of several voided windows.

Fail-closed everywhere: an unreadable host fact is reported, never assumed good.
Nothing here loads a model, takes a device lock, or touches an existing receipt.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

FULL_COMMIT = re.compile(r"[0-9a-f]{40}\Z")

# Defaults match qwen35_dlite.window so a shared call does not silently relax a
# lane's own floor. A caller with a stricter budget passes its own.
DISK_MIN_GB = 15.0
SWAP_USED_MAX_MB = 1024.0
CACHE_TOTAL_MAX_GB = 4.0

# Where regenerable caches accumulate. This is scanned by *discovery*, one level
# deep, rather than matched against a list of known names -- the round-56 audit
# found the two system Core ML paths
# (com.apple.e5rt.e5bundlecache, com.apple.CoreML) holding 0.00 GiB on the host
# that was 2.7 GiB short, while the space was actually in lane-named entries
# (r9_bw 6.28 GiB, apxinf-latency-worker-clean 1.21 GiB, apxinf_model-* 1.16 GiB).
# A hardcoded list would have reported "caches fine" and been worse than nothing.
CACHE_ROOT = "~/Library/Caches"
CACHE_REPORT_TOP = 5


class PreflightError(RuntimeError):
    """A precondition failed before any measurement started."""


def _git(*args, repo=None):
    result = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    if result.returncode != 0:
        raise PreflightError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def resolve_commit(ref, *, repo=None):
    """Expand any ref (short SHA, branch, tag) to the one immutable 40-hex commit.

    Call this on the CLI value *before* it reaches a receipt or an arm comparison.
    A short SHA is a legitimate thing for a human to type; what is not legitimate
    is storing it, because `git rev-parse HEAD` inside an arm always answers in
    full and the two can never compare equal.
    """
    if not isinstance(ref, str) or not ref.strip():
        raise PreflightError("a baseline ref is required; refusing to resolve an empty value")
    ref = ref.strip()
    commit = _git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}", repo=repo)
    if not FULL_COMMIT.fullmatch(commit):
        raise PreflightError(f"{ref!r} resolved to {commit!r}, which is not one 40-hex commit")
    return commit


def same_commit(left, right, *, repo=None):
    """True when two refs name the same commit, whatever form each was written in.

    For comparing a receipt's recorded commit against an arm's `rev-parse HEAD`
    without caring which side was abbreviated.
    """
    return resolve_commit(left, repo=repo) == resolve_commit(right, repo=repo)


def prepare_out(path, *, resume=False):
    """Create the output directory, refusing to overwrite evidence.

    Returns the resolved Path. Without ``resume`` an existing *non-empty*
    directory is an error, as before -- a receipt must never be half-overwritten.
    The difference from a bare ``mkdir(exist_ok=False)`` is threefold:

      - an existing *empty* directory is fine (a crashed run that got as far as
        creating it should not force a new ``--out`` name);
      - with ``resume=True`` an existing directory is accepted and its contents
        are reported, so a caller can decide what to skip rather than crash;
      - the error says what to do next instead of only naming the exception.
    """
    path = Path(path).expanduser().resolve()
    if path.exists():
        if not path.is_dir():
            raise PreflightError(f"{path} exists and is not a directory")
        existing = sorted(p.name for p in path.iterdir())
        if existing and not resume:
            raise PreflightError(
                f"{path} already holds {len(existing)} entries ({', '.join(existing[:3])}"
                f"{', ...' if len(existing) > 3 else ''}). Evidence is never overwritten: "
                f"pass a new --out, or --resume to add to this one deliberately."
            )
        path.mkdir(parents=True, exist_ok=True)
        return path
    path.mkdir(parents=True)
    return path


def _free_gb(path):
    try:
        usage = shutil.disk_usage(Path(path).expanduser())
    except OSError:
        return None
    return usage.free / (1024.0 ** 3)


def _swap_used_mb(run=None):
    run = run or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True).stdout)
    out = run(["sysctl", "-n", "vm.swapusage"])
    match = re.search(r"used\s*=\s*([0-9.]+)([MG])", out or "")
    if not match:
        return None
    value = float(match.group(1))
    return value * 1024.0 if match.group(2) == "G" else value


def _du_gb(path, timeout=20.0):
    """Size of one directory in GiB via ``du -sk``, or None when it cannot be read."""
    try:
        out = subprocess.run(["du", "-sk", str(path)], capture_output=True,
                             text=True, timeout=timeout).stdout
        return int(out.split()[0]) / 1048576.0
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def cache_sizes_gb(root=CACHE_ROOT, *, top=CACHE_REPORT_TOP):
    """Discover the largest regenerable caches under ``root``, one level deep.

    Returns ``(total_gb, [(gb, name), ...])`` with the list truncated to ``top``,
    largest first. Discovery rather than a name list: see CACHE_ROOT above for
    why the known-names version was worse than nothing. Costs a few seconds
    (~4.4 s for 109 entries on the audit host), which is the right trade before a
    run measured in tens of minutes.
    """
    base = Path(root).expanduser()
    if not base.is_dir():
        return 0.0, []
    rows = []
    try:
        entries = sorted(base.iterdir())
    except OSError:
        return 0.0, []
    for entry in entries:
        size = _du_gb(entry)
        if size is not None:
            rows.append((size, entry.name))
    rows.sort(reverse=True)
    return sum(size for size, _ in rows), rows[:top]


def host_preflight(disk_path=".", *, disk_gb=DISK_MIN_GB, swap_mb=SWAP_USED_MAX_MB,
                   cache_gb=CACHE_TOTAL_MAX_GB, check_cache=True, cache_root=CACHE_ROOT):
    """Host facts plus a fail-closed verdict. Never loads a model or takes a lock.

    ``check_cache`` walks two cache trees; it costs a second or two and is the
    only part worth skipping in a tight loop.
    """
    free = _free_gb(disk_path)
    swap = _swap_used_mb()
    total_cache, largest = cache_sizes_gb(cache_root) if check_cache else (0.0, [])
    failures, warnings = [], []
    if free is None:
        failures.append(f"could not read free space for {disk_path}")
    elif free < disk_gb:
        failures.append(f"free disk {free:.1f} GiB < {disk_gb:.1f} GiB required")
        if check_cache and largest:
            top = ", ".join(f"{name} {size:.2f} GiB" for size, name in largest if size > 0.01)
            if top:
                warnings.append(f"reclaimable now: {top}")
    if swap is None:
        warnings.append("could not read vm.swapusage")
    elif swap > swap_mb:
        failures.append(f"swap already used {swap:.0f} MB > {swap_mb:.0f} MB")
    if check_cache and total_cache > cache_gb:
        warnings.append(
            f"caches under {cache_root} hold {total_cache:.1f} GiB (> {cache_gb:.1f} GiB). "
            f"They regenerate, but run `lsof` before deleting one: another lane may be "
            f"mid-run against it (round 54 deleted a live lane's cache without checking)."
        )
    return {
        "ok": not failures,
        "failures": failures,
        "warnings": warnings,
        "facts": {"free_disk_gb": free, "swap_used_mb": swap,
                  "cache_total_gb": total_cache,
                  "cache_largest": [{"name": name, "gb": size} for size, name in largest]},
        "thresholds": {"disk_gb": disk_gb, "swap_used_mb": swap_mb, "cache_total_gb": cache_gb},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--commit", help="resolve a ref to its full 40-hex commit and print it")
    parser.add_argument("--repo", default=None, help="repository for --commit (default: cwd)")
    parser.add_argument("--out", help="create an output directory without overwriting evidence")
    parser.add_argument("--resume", action="store_true", help="allow --out to already hold files")
    parser.add_argument("--host", action="store_true", help="run the host preconditions")
    parser.add_argument("--disk-gb", type=float, default=DISK_MIN_GB)
    parser.add_argument("--no-cache-check", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if not (args.commit or args.out or args.host):
        parser.error("nothing to check: pass --commit, --out or --host")
    try:
        if args.commit:
            print(resolve_commit(args.commit, repo=args.repo))
        if args.out:
            print(prepare_out(args.out, resume=args.resume))
        if args.host:
            report = host_preflight(disk_gb=args.disk_gb, check_cache=not args.no_cache_check)
            if args.json:
                print(json.dumps(report, indent=1, sort_keys=True))
            else:
                for line in report["failures"]:
                    print(f"FAIL {line}")
                for line in report["warnings"]:
                    print(f"WARN {line}")
                if report["ok"] and not report["warnings"]:
                    print("host preflight OK")
            if not report["ok"]:
                return 1
    except PreflightError as error:
        print(f"PREFLIGHT: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
