"""68.5% ANE-share A/B driver: parameterised, with ``--dry-run`` and ``--preflight``.

This is the #343 pre-flight copy of the lane's #43 ``abba_driver.py``.  It keeps
the measured protocol unchanged where it was sound (one fresh child per arm,
AB-BA-AB-BA-AB interleaving, registered 8-case suite with its sha256 checked,
per-arm commit/share checks, ``validate_probabilities`` on every request,
swapout-guarded timed windows) and adds the pre-flight surface the next window
needs:

  * case selection (``--case-set registered|short5`` or ``--cases id,...``);
  * rounds (``--blocks``, ``--aa-runs``) with the registered 5-block ceiling;
  * thresholds (``--accepted-swapout-pages``, ``--gate-disk-gib``,
    ``--gate-swap-gib``, ``--max-rss-gib``, ``--max-load``, ``--parity-max-dp``);
  * a per-arm hard timeout, a log-progress heartbeat, and a whole-run deadline;
  * a read-only host pre-flight (disk, swap, lock holders via ``lsof``, load,
    thermal, physical RAM) that never acquires a lock and never loads a model;
  * a read-only ANE-cache snapshot; the measured run refuses new packages
    unless ``--allow-new-ane-packages`` is given.

Modes:

    python3 .../ab68_driver.py --dry-run   --repo . --baseline <sha> --out <dir>
    python3 .../ab68_driver.py --preflight
    python3 .../ab68_driver.py --run       --repo . --baseline <sha> --out <dir>

``--dry-run`` validates parameters and output paths and prints the host gates;
it exits 0 when the plan is valid even when the host is not ready.  Use
``--preflight`` (exit 3) for the start gate.  Neither mode loads a model, runs
an arm or touches a Metal lock.  A measured run is wrapped in one outer
``orchestrate.lock_run`` by the caller and passes ``--lock-held``; without it
the driver nests ``lock_run`` per arm (the old behaviour, supported for
diagnostics only).

The registered suite is external to this repository and lives at
``$CLEF_TIMING_SUITE`` or the default path below.  ``--allow-unregistered-suite``
exists for a copy whose sha256 is not the registered one; a measured run should
not use it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from common import write_json   # noqa: E402

DEFAULT_SUITE = Path(os.environ.get(
    "CLEF_TIMING_SUITE",
    "/Users/haiyan-mini/Agent4Kernel/EngineTailor/campaigns/"
    "clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/timing-suite.json"))
REGISTERED_SUITE_SHA256 = "16c571a18e24196e7c6af421f7930398f10c97a019d2a0dba4514b5777162e91"
TARGET_REQUESTS = "targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/{suite}.requests.jsonl"
DEFAULT_PYTHON = os.environ.get("CLEF_M4_PYTHON",
                                "/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python")
DEFAULT_MODEL_DIR = os.environ.get(
    "ENGINETAILOR_MODEL_DIR", "/Users/haiyan-mini/Agent4Kernel/models/clef-flash-4bit-b5adbe2")
DEFAULT_BASELINE = "03f17029c88a64dc1f85364d776617732002a817"
LOCK_PATHS = ("/tmp/enginetailor-metal.lock",
              "~/.cache/enginetailor/metal-measure.lock",
              "/tmp/enginetor-metal.lock")
BLOCK_ORDERS = ("AB", "BA", "AB", "BA", "AB")
SUBSET_SHORT_MAX_TOKENS = 512

# Expected per-case MLX peaks for the 68.5% lane, from the 2026-11-11 incomplete
# four-block run (`runs/clef-tkeyed-dispatch-20261112/RESULT.md` §3): A (5632)
# max 7.02 GiB on inventory-128, B (7168) max 6.13 GiB on the same case; the five
# 0-511 cases peak at 6.58/5.65 GiB.  They are observations, not a promise.
EXPECTED_PEAK_GIB = {
    "registered": {"A": 7.02, "B": 6.13, "basis": "inventory-128-en (3514 tokens)"},
    "short5": {"A": 6.58, "B": 5.65, "basis": "inventory-008-en (448 tokens)"},
}

# One lock file per `lock_run --lock`; the first two are the canonical pair, the
# third is the lane's old spelling that a live sibling may still hold.
MIN_PHYSICAL_HEADROOM_GIB = 1.0


class PlanError(ValueError):
    """Invalid plan; ``errors`` is the complete list for one JSON report."""

    def __init__(self, errors):
        if isinstance(errors, str):
            errors = [errors]
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


class ArmTimeout(RuntimeError):
    pass


class ArmStalled(RuntimeError):
    pass


class MemoryCapExceeded(RuntimeError):
    pass


class ANECacheChanged(RuntimeError):
    pass


def band(stratum):
    return str(stratum).rsplit("/", 1)[-1]


def git(repo, *args, check=True):
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise PlanError(f"git {' '.join(args)} failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout.strip()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_key_values(items):
    if isinstance(items, str):
        items = [items]
    env = {}
    for item in items or []:
        if "=" not in item:
            raise PlanError(f"--candidate-env needs KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        if not key or not value:
            raise PlanError(f"--candidate-env needs a non-empty key and value, got {item!r}")
        env[key] = value
    return env


def parse_swap_usage_mib(text):
    """'used = 893.56M' or 'used = 1.20G' -> MiB; None when absent."""
    match = re.search(r"used\s*=\s*([\d.]+)([MG])", text or "")
    if not match:
        return None
    value = float(match.group(1))
    return value * 1024.0 if match.group(2) == "G" else value


def swap_used_mib():
    try:
        proc = subprocess.run(["/usr/sbin/sysctl", "-n", "vm.swapusage"],
                              capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return parse_swap_usage_mib(proc.stdout)


def disk_free_gib(path):
    try:
        stat = os.statvfs(str(path))
    except OSError:
        return None
    return stat.f_bavail * stat.f_frsize / 2 ** 30


def physical_mib():
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
    except (ValueError, OSError, AttributeError):
        return None


def load1():
    try:
        return float(os.getloadavg()[0])
    except (OSError, AttributeError):
        return None


def thermal_pressure():
    tool = "/usr/bin/notifyutil"
    if not Path(tool).exists():
        return None
    try:
        proc = subprocess.run([tool, "-g", "com.apple.system.thermalpressurelevel"],
                              capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"(\d+)\s*$", proc.stdout or "")
    return int(match.group(1)) if match else None


def lock_holders(path):
    """PIDs holding the lock file open, [] when free, None when unprobeable.

    ``lsof`` is read-only: it observes the open descriptor that ``flock`` needs.
    The driver never acquires a lock in pre-flight.
    """
    path = Path(path).expanduser()
    if not path.exists():
        return []
    tool = shutil.which("lsof")
    if not tool:
        return None
    proc = subprocess.run([tool, "-t", str(path)], capture_output=True, text=True)
    if proc.returncode == 1:
        return []
    if proc.returncode != 0:
        return None
    return [int(line) for line in proc.stdout.split() if line.strip().isdigit()]


def ane_cache_state(cache):
    cache = Path(cache).expanduser()
    if not cache.is_dir():
        return {"path": str(cache), "exists": False, "packages": 0, "total_mib": 0.0,
                "mean_mib": None, "min_mib": None, "max_mib": None}
    packages = sorted(p for p in cache.iterdir() if p.name.endswith(".mlpackage"))
    sizes = []
    for package in packages:
        try:
            sizes.append(sum(f.stat().st_size for f in package.rglob("*") if f.is_file()))
        except OSError:
            continue
    total = sum(sizes)
    return {"path": str(cache), "exists": True, "packages": len(packages),
            "total_mib": round(total / 2 ** 20, 1),
            "mean_mib": round(total / len(sizes) / 2 ** 20, 1) if sizes else None,
            "min_mib": round(min(sizes) / 2 ** 20, 1) if sizes else None,
            "max_mib": round(max(sizes) / 2 ** 20, 1) if sizes else None}


def cache_looks_unprepared(state):
    """True when the cache cannot serve the 7168 B arm without new packages.

    The cache is content-addressed, so the share is not in the name.  The lane's
    three groups are 32 packages each and the recorded mean sizes are 95.3 MiB
    (5632), ~113 MiB (7168) and ~127 MiB (8352); 32 packages at the 5632 size is
    the observed "5632 only" signature.  A full 96-package cache is prepared.
    """
    if not state.get("exists"):
        return True
    return state.get("packages") == 32 and (state.get("mean_mib") or 0.0) < 104.0


def ane_names(cache):
    cache = Path(cache).expanduser()
    if not cache.is_dir():
        return set()
    return {p.name for p in cache.iterdir() if p.name.endswith(".mlpackage")}


def check_no_new_ane(cache, before, allow=False):
    after = ane_names(cache)
    new = sorted(after - before)
    if new and not allow:
        raise ANECacheChanged(
            f"{len(new)} new ANE package(s) appeared; the lane's red line forbids new "
            f"artifacts unless --allow-new-ane-packages is given: {new[:3]}")
    return {"before": len(before), "after": len(after), "new": new, "allowed": allow,
            "clean": not new or allow}


def load_suite(path, expected_sha256=REGISTERED_SUITE_SHA256, allow_unregistered=False):
    path = Path(path).expanduser()
    if not path.is_file():
        raise PlanError(f"timing suite does not exist: {path}")
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if not allow_unregistered and actual != expected_sha256:
        raise PlanError(f"registered timing-suite selection changed: {actual} != {expected_sha256}")
    try:
        selection = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PlanError(f"timing suite is not JSON: {exc}") from exc
    cases = selection.get("cases")
    if not isinstance(cases, list) or not cases:
        raise PlanError("timing suite has no cases")
    for case in cases:
        missing = [key for key in ("id", "suite", "total_tokens", "stratum") if key not in case]
        if missing:
            raise PlanError(f"suite case {case.get('id', '<unknown>')} lacks {missing}")
    return actual, selection


def select_cases(selection, case_set="registered", cases_csv=None):
    catalogue = selection["cases"]
    by_id = {case["id"]: case for case in catalogue}
    if cases_csv:
        ids = [item.strip() for item in cases_csv.split(",") if item.strip()]
        if not ids:
            raise PlanError("--cases selected no case ids")
        if len(set(ids)) != len(ids):
            raise PlanError("--cases repeats an id")
        unknown = [item for item in ids if item not in by_id]
        if unknown:
            raise PlanError(f"--cases names ids outside the suite: {unknown}")
        chosen = [by_id[item] for item in ids]
    elif case_set == "registered":
        chosen = list(catalogue)
    elif case_set == "short5":
        chosen = [case for case in catalogue
                  if int(case["total_tokens"]) <= SUBSET_SHORT_MAX_TOKENS]
        if len(chosen) != 5:
            raise PlanError(f"short5 selected {len(chosen)} cases, expected 5")
        if any(not band(case["stratum"]).startswith("0-511") for case in chosen):
            raise PlanError("short5 selected a case outside the 0-511 stratum")
    else:
        raise PlanError(f"unknown case set {case_set!r}")
    if not chosen:
        raise PlanError("case selection is empty")
    return chosen


def expected_peaks(cases):
    max_tokens = max(int(case["total_tokens"]) for case in cases)
    key = "registered" if max_tokens > SUBSET_SHORT_MAX_TOKENS else "short5"
    return {**EXPECTED_PEAK_GIB[key], "max_tokens": max_tokens, "key": key}


def validate_limits(*, blocks, aa_runs, accepted_swapout_pages, max_void_retries,
                    max_case_regression, parity_max_dp, gate_disk_gib, gate_swap_gib,
                    max_load, max_rss_gib, max_process_rss_gib, swap_used_cap_gib,
                    disk_hard_gib, hard_timeout_s, heartbeat_s, total_timeout_s,
                    expected_peak_gib):
    errors = []
    if not 1 <= blocks <= len(BLOCK_ORDERS):
        errors.append(f"--blocks must be 1..{len(BLOCK_ORDERS)}, got {blocks}")
    if aa_runs < 2:
        errors.append(f"--aa-runs must be at least 2 to measure a noise floor, got {aa_runs}")
    if accepted_swapout_pages < 0:
        errors.append("--accepted-swapout-pages must be >= 0")
    if max_void_retries < 1:
        errors.append("--max-void-retries must be >= 1")
    if not 0 <= max_case_regression < 1:
        errors.append("--max-case-regression must be in [0, 1)")
    if not 0 <= parity_max_dp < 1:
        errors.append("--parity-max-dp must be in [0, 1)")
    if gate_disk_gib <= 0:
        errors.append("--gate-disk-gib must be > 0")
    if gate_swap_gib <= 0:
        errors.append("--gate-swap-gib must be > 0")
    if max_load <= 0:
        errors.append("--max-load must be > 0")
    if max_rss_gib <= expected_peak_gib:
        errors.append(f"--max-rss-gib {max_rss_gib} must exceed the expected peak "
                      f"{expected_peak_gib} GiB")
    if max_process_rss_gib <= max_rss_gib:
        errors.append("--max-process-rss-gib must exceed --max-rss-gib (OS RSS includes "
                      "the MLX peak)")
    if swap_used_cap_gib <= gate_swap_gib:
        errors.append("--swap-used-cap-gib must exceed the --gate-swap-gib start gate")
    if not 0 < disk_hard_gib < gate_disk_gib:
        errors.append("--disk-hard-gib must be positive and below --gate-disk-gib")
    if heartbeat_s < 5:
        errors.append("--heartbeat-s must be at least 5 s")
    if hard_timeout_s < 30:
        errors.append("--hard-timeout-s must be at least 30 s")
    if hard_timeout_s <= heartbeat_s:
        errors.append("--hard-timeout-s must exceed --heartbeat-s")
    if total_timeout_s <= hard_timeout_s:
        errors.append("--total-timeout-s must exceed --hard-timeout-s")
    arms = aa_runs + 2 * blocks
    if total_timeout_s < arms * heartbeat_s:
        errors.append(f"--total-timeout-s {total_timeout_s}s is shorter than "
                      f"{arms} arms x {heartbeat_s}s")
    return errors


def _nearest_existing(path):
    path = Path(path)
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    return None


def build_plan(args, suite_sha256, selection, cases):
    errors = []
    warnings = []
    repo = Path(args.repo).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    baseline = str(args.baseline).strip().lower()
    python = Path(args.python).expanduser()
    model_dir = Path(args.model_dir).expanduser()
    cache = Path(args.ane_cache).expanduser()
    locks = [Path(path).expanduser().resolve() for path in args.lock]

    if not repo.is_dir():
        errors.append(f"--repo is not a directory: {repo}")
    elif git(repo, "rev-parse", "--is-inside-work-tree", check=False) != "true":
        errors.append(f"--repo is not a git work tree: {repo}")
    if not re.fullmatch(r"[0-9a-f]{40}", baseline):
        errors.append("--baseline must be the full 40-hex commit SHA")
    if repo.is_dir() and re.fullmatch(r"[0-9a-f]{40}", baseline):
        probe = subprocess.run(["git", "-C", str(repo), "cat-file", "-e",
                                f"{baseline}^{{commit}}"], capture_output=True, text=True)
        if probe.returncode != 0:
            errors.append(f"--baseline commit is not present: {baseline}")
        candidate = git(repo, "rev-parse", "HEAD", check=False)
        if not candidate:
            errors.append("--repo has no readable HEAD")
        dirty = git(repo, "status", "--porcelain", "--untracked-files=all", "--",
                    "enginetailor", "targets", check=False)
        if dirty:
            errors.append("measured source is dirty (enginetailor/ or targets/); "
                          "commit the candidate before a run")
    if not python.is_file() or not os.access(python, os.X_OK):
        errors.append(f"--python is not executable: {python}")
    if not model_dir.is_dir():
        errors.append(f"--model-dir is not a directory: {model_dir}")
    if out.exists():
        errors.append(f"--out already exists; an A/B run never reuses an output directory: {out}")
    else:
        parent = _nearest_existing(out)
        if parent is None:
            errors.append(f"no existing ancestor for --out: {out}")
        elif not os.access(parent, os.W_OK):
            errors.append(f"--out ancestor is not writable: {parent}")
    for lock in locks:
        if not lock.parent.is_dir():
            errors.append(f"lock parent directory does not exist: {lock.parent}")

    try:
        candidate_env = parse_key_values(args.candidate_env) if args.candidate_env else {}
    except PlanError as exc:
        errors.extend(exc.errors)
        candidate_env = {}
    if not candidate_env:
        candidate_env = {"CLEF_ANE_INT8": "7168"}
    if "CLEF_ANE" in candidate_env and "CLEF_ANE_INT8" in candidate_env:
        errors.append("CLEF_ANE=off conflicts with CLEF_ANE_INT8")
    if "CLEF_ANE_INT8" not in candidate_env:
        errors.append("this lane needs a fixed CLEF_ANE_INT8 candidate share")
    try:
        expect_b_int8 = int(candidate_env.get("CLEF_ANE_INT8", "0"))
    except ValueError:
        errors.append("CLEF_ANE_INT8 must be an integer")
        expect_b_int8 = 0
    try:
        expect_a_int8 = int(args.expect_a_int8)
    except ValueError:
        errors.append("--expect-a-int8 must be an integer")
        expect_a_int8 = 0

    suite_path = Path(args.suite).expanduser()
    request_files = {}
    request_ids = {}
    for suite in sorted({case["suite"] for case in cases}):
        path = repo / TARGET_REQUESTS.format(suite=suite)
        if not path.is_file():
            errors.append(f"request file is missing for suite {suite!r}: {path}")
            continue
        ids = set()
        try:
            for line in path.read_text().splitlines():
                if line.strip():
                    ids.add(json.loads(line)["id"])
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            errors.append(f"request file {path} is unreadable: {exc}")
            continue
        request_ids[suite] = ids
        request_files[suite] = {"path": str(path), "sha256": sha256_file(path),
                                "cases": len(ids)}
    for case in cases:
        if case["id"] not in request_ids.get(case["suite"], set()):
            errors.append(f"request file for {case['suite']!r} lacks {case['id']}")

    peaks = expected_peaks(cases)
    limits = validate_limits(
        blocks=args.blocks, aa_runs=args.aa_runs,
        accepted_swapout_pages=args.accepted_swapout_pages,
        max_void_retries=args.max_void_retries,
        max_case_regression=args.max_case_regression,
        parity_max_dp=args.parity_max_dp,
        gate_disk_gib=args.gate_disk_gib, gate_swap_gib=args.gate_swap_gib,
        max_load=args.max_load, max_rss_gib=args.max_rss_gib,
        max_process_rss_gib=args.max_process_rss_gib,
        swap_used_cap_gib=args.swap_used_cap_gib,
        disk_hard_gib=args.disk_hard_gib,
        hard_timeout_s=args.hard_timeout_s, heartbeat_s=args.heartbeat_s,
        total_timeout_s=args.total_timeout_s,
        expected_peak_gib=max(peaks["A"], peaks["B"]))
    errors.extend(limits)

    if args.blocks < len(BLOCK_ORDERS):
        warnings.append(f"--blocks {args.blocks} < 5: the registered 5/5 sign test "
                        "and p=0.031 are not available")
    if args.case_set != "registered" or args.cases:
        warnings.append("supplementary subset: this run is not registered 8-case coverage "
                        "and cannot by itself decide KEEP/STOP for the direction")
    cache_state = ane_cache_state(cache)
    if not cache_state["exists"]:
        warnings.append(f"ANE cache is absent at {cache}; a B arm will compile packages "
                        "and the artifact guard will abort unless allowed")
    elif cache_looks_unprepared(cache_state):
        warnings.append("ANE cache looks like the 5632 group only (32 packages, "
                        f"~{cache_state['mean_mib']} MiB each); the 7168 group is absent")
    if peaks["A"] + MIN_PHYSICAL_HEADROOM_GIB > (physical_mib() or 0) / 1024:
        warnings.append(f"expected A peak {peaks['A']} GiB leaves less than "
                        f"{MIN_PHYSICAL_HEADROOM_GIB} GiB of physical memory")

    if errors:
        raise PlanError(errors)

    return {
        "schema": "enginetailor.clef_ab68.plan.v1",
        "issue": 343,
        "mode": "measured-ab68",
        "repo": str(repo),
        "candidate_commit": git(repo, "rev-parse", "HEAD", check=False),
        "baseline_commit": baseline,
        "python": str(python),
        "model_dir": str(model_dir),
        "suite": {"path": str(suite_path), "sha256": suite_sha256,
                  "case_set": args.case_set,
                  "registered": args.case_set == "registered" and not args.cases,
                  "registered_sha256": REGISTERED_SUITE_SHA256},
        "cases": [{"id": case["id"], "suite": case["suite"],
                   "tokens": int(case["total_tokens"]),
                   "stratum": case["stratum"],
                   "request_sha256": case.get("request_sha256")} for case in cases],
        "cases_sha256": hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
        "request_files": request_files,
        "candidate_env": candidate_env,
        "expect_a_int8": expect_a_int8,
        "expect_b_int8": expect_b_int8,
        "blocks": args.blocks,
        "aa_runs": args.aa_runs,
        "arms": args.aa_runs + 2 * args.blocks,
        "max_void_retries": args.max_void_retries,
        "thresholds": {
            "accepted_swapout_pages": args.accepted_swapout_pages,
            "max_case_regression": args.max_case_regression,
            "parity_max_dp": args.parity_max_dp,
            "gate_disk_gib": args.gate_disk_gib,
            "gate_swap_gib": args.gate_swap_gib,
            "max_load": args.max_load,
            "max_rss_gib": args.max_rss_gib,
            "max_process_rss_gib": args.max_process_rss_gib,
            "swap_used_cap_gib": args.swap_used_cap_gib,
            "disk_hard_gib": args.disk_hard_gib,
        },
        "timeouts": {
            "hard_arm_s": args.hard_timeout_s,
            "heartbeat_s": args.heartbeat_s,
            "total_s": args.total_timeout_s,
        },
        "expected_peak_gib": peaks,
        "out": str(out),
        "out_parent": str(out.parent),
        "out_exists": out.exists(),
        "logs": str(out / "logs"),
        "voids": str(out / "voids"),
        "report": str(out / "report.json"),
        "lock_mode": "caller-held whole-block lock" if args.lock_held
                     else "per-arm orchestrate.lock_run",
        "locks": [str(lock) for lock in locks],
        "ane_cache": cache_state,
        "allow_new_ane_packages": bool(args.allow_new_ane_packages),
        "warnings": warnings,
        "note": "dry-run prints only; no model load, no arm, no lock, no output directory",
    }


def host_report(args):
    data_volume = Path(args.data_volume).expanduser()
    if not data_volume.exists():
        data_volume = Path("/")
    disk = disk_free_gib(data_volume)
    swap = swap_used_mib()
    physical = physical_mib()
    load = load1()
    thermal = thermal_pressure()
    locks = {str(Path(path).expanduser().resolve()): lock_holders(path) for path in args.lock}
    cache = ane_cache_state(args.ane_cache)

    def gate(ok, value, threshold, note=None):
        return {"ok": ok, "value": value, "threshold": threshold, "note": note}

    gates = {
        "disk": gate(None if disk is None else disk >= args.gate_disk_gib,
                     None if disk is None else round(disk, 2), args.gate_disk_gib,
                     f"free GiB on {data_volume}"),
        "swap": gate(None if swap is None else swap < args.gate_swap_gib * 1024,
                     None if swap is None else round(swap, 1), args.gate_swap_gib * 1024,
                     "swap used MiB; start gate is strictly below 3 GiB"),
        "lock": gate(None if args.lock_held else
                     (None if any(holders is None for holders in locks.values())
                      else not any(locks.values())),
                     {path: holders for path, holders in locks.items()}, "no holders",
                     "lsof read-only probe; --lock-held skips it"),
        "load": gate(None if load is None else load < args.max_load,
                     None if load is None else round(load, 2), args.max_load,
                     "1-min load average"),
        "thermal": gate(None if thermal is None else thermal == 0,
                        thermal, 0, "thermal pressure; None means not reported"),
    }
    expected_peak = max(EXPECTED_PEAK_GIB["registered"]["A"],
                        EXPECTED_PEAK_GIB["registered"]["B"])
    headroom = None if physical is None else round(physical / 1024 - expected_peak, 2)
    gates["memory_headroom"] = gate(
        headroom is not None and headroom >= MIN_PHYSICAL_HEADROOM_GIB,
        headroom, MIN_PHYSICAL_HEADROOM_GIB,
        "physical RAM GiB minus expected registered A peak (7.02 GiB); not free memory")
    failures = [name for name, item in gates.items() if item["ok"] is False]
    unknown = [name for name, item in gates.items() if item["ok"] is None]
    cache_note = None
    if not cache["exists"]:
        cache_note = "cache absent"
    elif cache_looks_unprepared(cache):
        cache_note = ("looks like the 5632 group only: the 7168 group a 68.5% B arm needs "
                      "is absent; prebuild it or allow new packages")
    elif cache["packages"] >= 96:
        cache_note = "all three share groups present"
    return {
        "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_volume": str(data_volume),
        "disk_free_gib": None if disk is None else round(disk, 2),
        "swap_used_mib": None if swap is None else round(swap, 1),
        "physical_mib": None if physical is None else round(physical, 1),
        "load1": None if load is None else round(load, 2),
        "thermal": thermal,
        "locks": {path: holders for path, holders in locks.items()},
        "ane_cache": cache,
        "ane_cache_note": cache_note,
        "cache_prepared": not cache_looks_unprepared(cache),
        "expected_peak_gib": {key: {"A": value["A"], "B": value["B"], "basis": value["basis"]}
                              for key, value in EXPECTED_PEAK_GIB.items()},
        "memory_headroom_gib": headroom,
        "gates": gates,
        "failures": failures,
        "unknown": unknown,
        "ok": not failures,
    }


def materialise_inputs(repo, cases):
    records = {}
    for suite in sorted({case["suite"] for case in cases}):
        path = Path(repo) / TARGET_REQUESTS.format(suite=suite)
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                records[row["id"]] = row["record"]
    inputs = []
    for case in cases:
        if case["id"] not in records:
            raise RuntimeError(f"request {case['id']} is absent from {case['suite']}")
        inputs.append({"id": case["id"], "stratum": case["stratum"],
                       "tokens": int(case["total_tokens"]), "record": records[case["id"]]})
    return inputs


def _terminate(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def run_arm(checkout, inputs, output, extra_env, log, *, python, lock_held, locks,
            hard_timeout_s, heartbeat_s):
    env = dict(os.environ)
    env.update(extra_env)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    child = [str(python), str(SCRIPT_DIR / "arm_child.py"),
             "--checkout", str(checkout), "--inputs", str(inputs), "--output", str(output),
             "--heartbeat-s", str(heartbeat_s)]
    if lock_held:
        argv = child
    else:
        argv = [str(python), "-m", "orchestrate.lock_run"]
        for lock in locks:
            argv += ["--lock", str(lock)]
        argv += ["--"] + child
    started = time.monotonic()
    last_progress = started
    last_size = 0
    with log.open("x") as stream:
        proc = subprocess.Popen(argv, cwd=checkout, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True)
        while True:
            code = proc.poll()
            if code is not None:
                break
            now = time.monotonic()
            if now - started > hard_timeout_s:
                _terminate(proc)
                raise ArmTimeout(f"arm exceeded {hard_timeout_s}s: {log}")
            try:
                size = log.stat().st_size
            except OSError:
                size = 0
            if size > last_size:
                last_size = size
                last_progress = now
            elif now - last_progress > heartbeat_s:
                _terminate(proc)
                raise ArmStalled(f"arm made no log progress for {heartbeat_s}s: {log}")
            time.sleep(1.0)
    if code:
        raise RuntimeError(f"arm child exited {code}: {log}")
    return json.loads(Path(output).read_text())


def arm_with_guard(checkout, inputs, output, extra_env, log, *, python, lock_held, locks,
                   accepted_pages, retries, max_rss_gib, max_process_rss_gib, voids_dir,
                   hard_timeout_s, heartbeat_s):
    voids = []
    for attempt in range(1, retries + 1):
        result = run_arm(checkout, inputs, output, extra_env, log, python=python,
                         lock_held=lock_held, locks=locks, hard_timeout_s=hard_timeout_s,
                         heartbeat_s=heartbeat_s)
        growth = int(result["timing_guard_swapout_growth"])
        peaks = [float(row.get("peak", 0)) / 2 ** 30 for row in result["samples"]]
        peak = max(peaks) if peaks else 0.0
        process_peak = float(result.get("process_max_rss_gib", 0.0))
        if peak > max_rss_gib:
            raise MemoryCapExceeded(f"{output.name} MLX peak {peak:.2f} GiB > "
                                    f"--max-rss-gib {max_rss_gib}")
        if process_peak > max_process_rss_gib:
            raise MemoryCapExceeded(f"{output.name} process RSS {process_peak:.2f} GiB > "
                                    f"--max-process-rss-gib {max_process_rss_gib}")
        if growth <= accepted_pages:
            result["void_retries"] = attempt - 1
            result["voids"] = voids
            return result
        voids.append({"arm": output.name, "attempt": attempt, "swapout_growth": growth,
                      "peak_gib": round(peak, 3),
                      "process_rss_gib": round(process_peak, 3)})
        target_out = Path(voids_dir) / f"{Path(output).stem}.attempt{attempt}.json"
        target_log = Path(voids_dir) / f"{Path(log).stem}.attempt{attempt}.log"
        shutil.move(str(output), str(target_out))
        shutil.move(str(log), str(target_log))
    raise RuntimeError(f"arm stayed swap-contaminated after {retries} attempts: "
                       f"{Path(log).stem}")


def _assert_arm(result, *, expected_commit, expected_int8, cases, side):
    if result.get("source_commit") != expected_commit:
        raise RuntimeError(f"{side} arm source {result.get('source_commit')} != {expected_commit}")
    if result.get("dispatch_active"):
        raise RuntimeError(f"{side} arm unexpectedly enabled dispatch")
    fixed = result.get("fixed_share") or {}
    if int(fixed.get("int8", -1)) != expected_int8:
        raise RuntimeError(f"{side} arm int8 share {fixed.get('int8')} != {expected_int8}")
    samples = result.get("samples") or []
    if len(samples) != len(cases):
        raise RuntimeError(f"{side} arm measured {len(samples)} cases, expected {len(cases)}")
    if {row["id"] for row in samples} != {case["id"] for case in cases}:
        raise RuntimeError(f"{side} arm measured a different case set")
    for row in samples:
        value = float(row["milliseconds"])
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError(f"{side} arm has a non-finite completed-request time")
    if not float(result.get("load_s", 0)) > 0:
        raise RuntimeError(f"{side} arm has no positive load time")


def _geomean(samples):
    return math.exp(statistics.mean(math.log(row["milliseconds"]) for row in samples))


def sign_test_one_sided_p(gains):
    n = len(gains)
    if not n:
        return None
    positive = sum(1 for gain in gains if gain > 0)
    return sum(math.comb(n, k) for k in range(positive, n + 1)) / 2 ** n


def build_report(*, plan, args, cases, aa_runs, block_rows, outputs, voids, host,
                 cache_before, cache_after):
    strata = sorted({band(case["stratum"]) for case in cases})
    aa_geomeans = [row["geomean_ms"] for row in aa_runs]
    noise_floor = max(abs(aa_geomeans[i + 1] / aa_geomeans[i] - 1)
                      for i in range(len(aa_geomeans) - 1))
    aa_strata = {}
    for stratum in strata:
        values = [_geomean([row for row in arm["samples"]
                            if band(row["stratum"]) == stratum]) for arm in aa_runs]
        aa_strata[stratum] = {
            "geomeans_ms": [round(value, 1) for value in values],
            "floor": max(abs(values[i + 1] / values[i] - 1) for i in range(len(values) - 1))}
    gains = [row["gain"] for row in block_rows]

    case_regressions = {}
    case_strata = {}
    parity_cases = {}
    peaks = {"A": {}, "B": {}}
    process_peaks = {"A": 0.0, "B": 0.0}
    for case in cases:
        per_side = {"A": [], "B": []}
        per_side_probs = {"A": [], "B": []}
        for index in range(len(block_rows)):
            for side in ("A", "B"):
                arm = json.loads(Path(outputs[index][side]).read_text())
                row = next(item for item in arm["samples"] if item["id"] == case["id"])
                per_side[side].append(row["milliseconds"])
                per_side_probs[side].append(row["probabilities"])
                peaks[side][case["id"]] = max(peaks[side].get(case["id"], 0.0),
                                              float(row.get("peak", 0)) / 2 ** 30)
                process_peaks[side] = max(process_peaks[side],
                                          float(arm.get("process_max_rss_gib", 0.0)))
        medians = {side: statistics.median(per_side[side]) for side in ("A", "B")}
        case_regressions[case["id"]] = medians["B"] / medians["A"] - 1
        case_strata[case["id"]] = band(case["stratum"])
        errors = []
        for probs_a, probs_b in zip(per_side_probs["A"], per_side_probs["B"]):
            for question, options in probs_a.items():
                errors += [abs(options[key] - probs_b[question][key]) for key in options]
        parity_cases[case["id"]] = {"max_abs": max(errors) if errors else 0.0,
                                    "mean_abs": statistics.mean(errors) if errors else 0.0}

    per_stratum = {}
    for stratum in strata:
        ids = [case["id"] for case in cases if band(case["stratum"]) == stratum]
        per_block = []
        for index in range(len(block_rows)):
            arm_a = json.loads(Path(outputs[index]["A"]).read_text())
            arm_b = json.loads(Path(outputs[index]["B"]).read_text())
            ga = _geomean([row for row in arm_a["samples"] if row["id"] in ids])
            gb = _geomean([row for row in arm_b["samples"] if row["id"] in ids])
            per_block.append(gb / ga - 1)
        per_stratum[stratum] = {
            "cases": ids, "gains": per_block,
            "median_gain": statistics.median(per_block),
            "aa_floor": aa_strata[stratum]["floor"],
            "max_case_regression": max(case_regressions[item] for item in ids),
            "median_gain_above_floor": statistics.median(per_block) > aa_strata[stratum]["floor"],
            "no_case_regression_above_1pct": max(case_regressions[item] for item in ids) <= 0.01,
        }

    parity_max = max(row["max_abs"] for row in parity_cases.values())
    parity_mean = statistics.mean(row["mean_abs"] for row in parity_cases.values())
    parity_passed = parity_max <= args.parity_max_dp
    rss = {}
    for side in ("A", "B"):
        by_case = {key: round(value, 3) for key, value in peaks[side].items()}
        rss[side] = {"max_case_peak_gib": round(max(by_case.values()), 3),
                     "max_process_rss_gib": round(process_peaks[side], 3),
                     "by_case": by_case}
    rss["mlx_cap_gib"] = args.max_rss_gib
    rss["process_cap_gib"] = args.max_process_rss_gib
    rss["mlx_passed"] = all(value["max_case_peak_gib"] <= args.max_rss_gib for value in
                            (rss["A"], rss["B"]))
    rss["process_passed"] = all(value["max_process_rss_gib"] <= args.max_process_rss_gib
                                for value in (rss["A"], rss["B"]))
    rss["passed"] = rss["mlx_passed"] and rss["process_passed"]
    timing_passed = (all(gain > 0 for gain in gains)
                     and statistics.median(gains) > noise_floor
                     and max(case_regressions.values()) <= args.max_case_regression)
    cache_clean = cache_after["clean"]
    abba_passed = timing_passed and parity_passed and cache_clean and rss["passed"]
    subset = not plan["suite"]["registered"]
    return {
        "schema": "enginetailor.clef_ab68.report.v1",
        "label": args.label,
        "issue": 343,
        "suite": plan["suite"],
        "cases": plan["cases"],
        "claim_scope": ("registered 8-case A/B" if not subset else
                        "supplementary short5 subset: short-case regression only; "
                        "not registered 8-case coverage and not a KEEP/STOP by itself"),
        "supplementary": subset,
        "baseline_commit": plan["baseline_commit"],
        "candidate_commit": plan["candidate_commit"],
        "candidate_env": plan["candidate_env"],
        "preflight": host,
        "thresholds": plan["thresholds"],
        "timeouts": plan["timeouts"],
        "expected_peak_gib": plan["expected_peak_gib"],
        "calibration": {"kind": "fresh A/A on this host, same protocol",
                        "geomeans_ms": [round(value, 1) for value in aa_geomeans],
                        "noise_floor": noise_floor, "per_stratum": aa_strata},
        "blocks": block_rows,
        "gains": gains,
        "median_gain": statistics.median(gains),
        "positive_blocks": sum(1 for gain in gains if gain > 0),
        "sign_test_one_sided_p": sign_test_one_sided_p(gains),
        "case_median_regressions": case_regressions,
        "case_strata": case_strata,
        "per_stratum": per_stratum,
        "parity": {"kind": "candidate-vs-shipped real-request probability drift; "
                           "NOT the frozen-stock gate",
                   "max_abs": parity_max, "mean_abs": parity_mean,
                   "threshold": args.parity_max_dp, "passed": parity_passed,
                   "per_case": parity_cases},
        "rss": rss,
        "ane_cache": {"before": cache_before, "after": cache_after,
                      "allow_new": plan["allow_new_ane_packages"],
                      "clean": cache_after["clean"]},
        "void_events": voids,
        "void_retries_total": (sum(row.get("void_retries", 0) for row in aa_runs)
                               + sum(row[side].get("void_retries", 0)
                                     for row in block_rows for side in ("A", "B"))),
        "metric_name": "equal-stratum geometric mean of synchronized complete-request ms",
        "metric_definition": ("over the selected cases; for short5 this is a 5-case 0-511 "
                              "subset metric, not the registered 8-case metric"),
        "metric_before": statistics.median(row["A"]["geomean_ms"] for row in block_rows),
        "metric_after": statistics.median(row["B"]["geomean_ms"] for row in block_rows),
        "max_case_regression": max(case_regressions.values()),
        "timing_passed": timing_passed,
        "stable_gain_passed": timing_passed,
        "parity_passed": parity_passed,
        "swap_clean": True,
        "rss_passed": rss["passed"],
        "cache_clean": cache_clean,
        "abba_passed": abba_passed,
        "verdict": "PASS" if abba_passed else "FAIL",
        "frozen_input_binding": "not_run: m4 campaign data root absent on this host",
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _run(args, plan, cases, host):
    out = Path(plan["out"])
    out.mkdir(parents=True, exist_ok=False)
    logs = out / "logs"
    logs.mkdir()
    voids_dir = out / "voids"
    voids_dir.mkdir()
    plan = {**plan, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(out / "plan.json", plan)
    cache = Path(args.ane_cache).expanduser()
    cache_before = ane_cache_state(cache)
    before_names = ane_names(cache)
    work = Path(tempfile.mkdtemp(prefix="clef-ab68-"))
    base = work / "baseline"
    started = time.monotonic()
    voids = []

    def check_artifacts():
        state = check_no_new_ane(cache, before_names, allow=args.allow_new_ane_packages)
        if not state["clean"]:
            raise ANECacheChanged(state)
        return state

    def check_deadline():
        elapsed = time.monotonic() - started
        if elapsed + args.hard_timeout_s > args.total_timeout_s:
            raise RuntimeError(f"total deadline {args.total_timeout_s}s would be exceeded by "
                               f"another {args.hard_timeout_s}s arm (elapsed {elapsed:.0f}s)")

    def check_host_after_arm(label):
        swap = swap_used_mib()
        disk = disk_free_gib(args.data_volume)
        if swap is not None and swap > args.swap_used_cap_gib * 1024:
            raise RuntimeError(f"swap used {swap:.0f} MiB > --swap-used-cap-gib "
                               f"{args.swap_used_cap_gib} after {label}")
        if disk is not None and disk < args.disk_hard_gib:
            raise RuntimeError(f"free disk {disk:.2f} GiB < --disk-hard-gib "
                               f"{args.disk_hard_gib} after {label}")

    try:
        subprocess.run(["git", "-C", str(plan["repo"]), "worktree", "add", "--detach",
                        str(base), plan["baseline_commit"]],
                       check=True, stdout=subprocess.DEVNULL)
        inputs = materialise_inputs(plan["repo"], cases)
        inputs_path = work / "inputs.json"
        inputs_path.write_text(json.dumps(inputs, ensure_ascii=False))
        print("LABEL", args.label, "CASES", [case["id"] for case in cases],
              "CANDIDATE_ENV", plan["candidate_env"], flush=True)
        model_dir = plan["model_dir"]
        env_a = {"ENGINETAILOR_MODEL_DIR": model_dir}
        candidate_env = {"ENGINETAILOR_MODEL_DIR": model_dir, **plan["candidate_env"]}
        common = dict(python=plan["python"], lock_held=args.lock_held, locks=plan["locks"],
                      accepted_pages=args.accepted_swapout_pages,
                      retries=args.max_void_retries, max_rss_gib=args.max_rss_gib,
                      max_process_rss_gib=args.max_process_rss_gib,
                      voids_dir=voids_dir, hard_timeout_s=args.hard_timeout_s,
                      heartbeat_s=args.heartbeat_s)

        aa_runs = []
        for index in range(args.aa_runs):
            check_deadline()
            path = out / f"aa-{index}.json"
            log = logs / f"aa-{index}.log"
            result = arm_with_guard(base, inputs_path, path, env_a, log, **common)
            voids.extend(result.get("voids", []))
            _assert_arm(result, expected_commit=plan["baseline_commit"],
                        expected_int8=plan["expect_a_int8"], cases=cases, side="A/A")
            check_artifacts()
            check_host_after_arm(f"aa-{index}")
            aa_runs.append(result)
            print("AA", index, round(result["geomean_ms"], 1), flush=True)

        outputs = []
        block_rows = []
        for index, order in enumerate(BLOCK_ORDERS[:args.blocks]):
            arms = {}
            output_paths = {}
            for side in order:
                check_deadline()
                checkout, env = (base, env_a) if side == "A" else (Path(plan["repo"]), candidate_env)
                path = out / f"block-{index}-{side}.json"
                log = logs / f"block-{index}-{side}.log"
                result = arm_with_guard(checkout, inputs_path, path, env, log, **common)
                voids.extend(result.get("voids", []))
                _assert_arm(result, expected_commit=(plan["baseline_commit"] if side == "A"
                                                     else plan["candidate_commit"]),
                            expected_int8=(plan["expect_a_int8"] if side == "A"
                                           else plan["expect_b_int8"]),
                            cases=cases, side=f"block-{index}-{side}")
                check_artifacts()
                check_host_after_arm(f"block-{index}-{side}")
                arms[side] = result
                output_paths[side] = path
                print("PAIR ARM", index, side, round(result["geomean_ms"], 1),
                      "lazy_build", result.get("lazy_build_seconds"),
                      "void_retries", result.get("void_retries", 0), flush=True)
            block_rows.append({
                "index": index, "order": order,
                "A": {"geomean_ms": arms["A"]["geomean_ms"], "pages": arms["A"]["pages"],
                      "lazy_build_seconds": arms["A"].get("lazy_build_seconds"),
                      "shares_built": arms["A"].get("shares_built"),
                      "void_retries": arms["A"].get("void_retries", 0)},
                "B": {"geomean_ms": arms["B"]["geomean_ms"], "pages": arms["B"]["pages"],
                      "lazy_build_seconds": arms["B"].get("lazy_build_seconds"),
                      "lazy_build_count": arms["B"].get("lazy_build_count"),
                      "shares_built": arms["B"].get("shares_built"),
                      "void_retries": arms["B"].get("void_retries", 0)},
                "gain": 1 - arms["B"]["geomean_ms"] / arms["A"]["geomean_ms"]})
            outputs.append(output_paths)

        cache_after = {**ane_cache_state(cache), **check_artifacts()}
        report = build_report(plan=plan, args=args, cases=cases, aa_runs=aa_runs,
                              block_rows=block_rows, outputs=outputs, voids=voids,
                              host=host, cache_before=cache_before, cache_after=cache_after)
        write_json(out / "report.json", report)
        print("ABBA", report["verdict"], "label", args.label,
              "median_gain", round(report["median_gain"], 4),
              "floor", round(report["calibration"]["noise_floor"], 4),
              "max_case_regression", round(report["max_case_regression"], 4),
              "parity_max_abs", round(report["parity"]["max_abs"], 4), flush=True)
        return 0
    except (PlanError, ArmTimeout, ArmStalled, MemoryCapExceeded, ANECacheChanged,
            RuntimeError, OSError) as exc:
        elapsed = round(time.monotonic() - started, 1)
        print(f"ABORT after {elapsed}s: {exc}", file=sys.stderr, flush=True)
        try:
            write_json(out / "failure.json",
                       {"schema": "enginetailor.clef_ab68.failure.v1",
                        "aborted": True, "reason": str(exc), "elapsed_s": elapsed,
                        "void_events": voids,
                        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        except (FileExistsError, OSError):
            pass
        return 1
    finally:
        subprocess.run(["git", "-C", str(plan["repo"]), "worktree", "remove", "--force",
                        str(base)], check=False, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true",
                      help="validate parameters and paths; print the host gates; load no model")
    mode.add_argument("--preflight", action="store_true",
                      help="read-only host start gate; exit 3 when not ready")
    mode.add_argument("--run", action="store_true", help="run the measured ABBA")
    parser.add_argument("--repo", type=Path, default=SCRIPT_DIR.parents[1])
    parser.add_argument("--baseline", default=DEFAULT_BASELINE,
                        help="full 40-hex shipped commit; default is the lane's 5632 baseline")
    parser.add_argument("--out", type=Path, help="new output directory; must not exist")
    parser.add_argument("--label", default="ab68")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--suite-sha256", default=REGISTERED_SUITE_SHA256)
    parser.add_argument("--allow-unregistered-suite", action="store_true")
    parser.add_argument("--case-set", choices=("registered", "short5"), default="registered")
    parser.add_argument("--cases", help="comma-separated suite ids; overrides --case-set")
    parser.add_argument("--python", default=DEFAULT_PYTHON)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--candidate-env", action="append", default=None,
                        metavar="KEY=VALUE", help="extra environment for the B arm")
    parser.add_argument("--expect-a-int8", type=int, default=5632)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--aa-runs", type=int, default=4)
    parser.add_argument("--accepted-swapout-pages", type=int, default=1024)
    parser.add_argument("--max-void-retries", type=int, default=3)
    parser.add_argument("--max-case-regression", type=float, default=0.03)
    parser.add_argument("--parity-max-dp", type=float, default=0.035)
    parser.add_argument("--gate-disk-gib", type=float, default=20.0)
    parser.add_argument("--gate-swap-gib", type=float, default=3.0)
    parser.add_argument("--max-load", type=float, default=4.0)
    parser.add_argument("--max-rss-gib", type=float, default=8.0,
                        help="cap on the per-case MLX allocator peak")
    parser.add_argument("--max-process-rss-gib", type=float, default=10.0,
                        help="cap on the arm process ru_maxrss (OS resident set)")
    parser.add_argument("--swap-used-cap-gib", type=float, default=8.0,
                        help="hard stop when host swap used exceeds this during the run")
    parser.add_argument("--disk-hard-gib", type=float, default=8.0,
                        help="hard stop when free disk falls below this during the run")
    parser.add_argument("--hard-timeout-s", type=float, default=900.0)
    parser.add_argument("--heartbeat-s", type=float, default=180.0)
    parser.add_argument("--total-timeout-s", type=float, default=10800.0)
    parser.add_argument("--data-volume", type=Path, default=Path("/System/Volumes/Data"))
    parser.add_argument("--ane-cache", type=Path,
                        default=Path(os.environ.get("ENGINETAILOR_CLEF_ANE_CACHE",
                                                    Path.home() / ".cache/enginetailor/clef-ane")))
    parser.add_argument("--allow-new-ane-packages", action="store_true",
                        help="authorised exception to the no-new-ANE-artifact red line")
    parser.add_argument("--lock", action="append", default=None,
                        help="lock file to probe / hold; repeatable")
    parser.add_argument("--lock-held", action="store_true",
                        help="run inside a caller-held outer lock_run; do not nest lock_run")
    args = parser.parse_args(argv)
    if not args.lock:
        args.lock = list(LOCK_PATHS)

    if args.cases and args.case_set != "registered":
        parser.error("use --cases or --case-set short5, not both")
    if args.preflight:
        host = host_report(args)
        print(json.dumps({"mode": "preflight", "ok": host["ok"], "host": host},
                         ensure_ascii=False, indent=1, sort_keys=True))
        return 0 if host["ok"] else 3

    if not args.out:
        parser.error("--dry-run and --run require --out")
    try:
        suite_sha256, selection = load_suite(args.suite, args.suite_sha256,
                                             args.allow_unregistered_suite)
        cases = select_cases(selection, args.case_set, args.cases)
        plan = build_plan(args, suite_sha256, selection, cases)
    except PlanError as exc:
        print(json.dumps({"mode": "dry-run" if args.dry_run else "run",
                          "valid": False, "errors": exc.errors},
                         ensure_ascii=False, indent=1, sort_keys=True))
        return 2

    host = host_report(args)
    if args.dry_run:
        cache_blocked = not args.allow_new_ane_packages and not host["cache_prepared"]
        blocked = list(host["failures"]) + (["ane_cache_7168"] if cache_blocked else [])
        print(json.dumps({"mode": "dry-run", "valid": True, "plan": plan, "host": host,
                          "ready_to_run": host["ok"] and not cache_blocked,
                          "blocked_by": blocked},
                         ensure_ascii=False, indent=1, sort_keys=True))
        return 0
    if not host["ok"]:
        print(json.dumps({"mode": "run", "started": False, "host": host},
                         ensure_ascii=False, indent=1, sort_keys=True))
        return 3
    if not args.allow_new_ane_packages and not host["cache_prepared"]:
        print(json.dumps({
            "mode": "run", "started": False,
            "reason": "ANE cache does not contain the 7168 group; prebuild it or pass "
                      "--allow-new-ane-packages",
            "host": host}, ensure_ascii=False, indent=1, sort_keys=True))
        return 3
    return _run(args, plan, cases, host)


if __name__ == "__main__":
    raise SystemExit(main())
