"""Trusted judge, trial ledger and request queue for the MiniMax-H3 lane (vendored h3.c).

Testing is separate from optimization. A worker submits a committed candidate by commit, never
by numbers; this judge, running from the controller checkout, produces every number:

1. freezes the candidate into a detached worktree under the evidence root and refuses it if any
   trusted evaluator (``evaluator_paths``) differs from the lane branch;
2. builds two binaries out of tree with the lane's own ``build.py``: the **baseline** from the
   pinned baseline commit (its vendored source digest must equal ``baseline_source_digest``) and
   the **candidate** from the frozen checkout;
3. under the shared accelerator lock, warms each cell once with the candidate, then runs
   candidate and baseline **paired and interleaved** (AB, BA, AB, ...) per cell. Video generation
   on this machine is thermally sensitive, so a same-window paired comparison is the claim, not
   a comparison with numbers stored days earlier;
4. judges every run against the frozen capture (``gate.judge_cell``: Layer E exact + Layer S
   sanity). Layer N (numeric bars) is not available until the owner approves its bars, so today
   a candidate must be byte-identical on every run;
5. appends exactly one ledger row whatever the outcome.

Tiers:

* ``fast``: ``s1-establish`` (t2v), ``s3-intervene`` (fl2va) and ``s4-water`` (fl2va, 1344x768), 2 pairs
  each: one cell per axis. Budget <= 20 min (owner, 2026-11-27). Screening only, never admission.
* ``full``: all six drama shots, 2 pairs (AB/BA) each. Budget <= 30 min (owner, 2026-11-27). Admission.
* ``milestone``: ``m4-water-107`` (s4-water at 1344x768x107, where denoise dominates), 1 pair.
  Budget <= 25 min (a run is ~575 s). A production-shape check and, since stage 2, the worker's screen; never
  admission and never part of ``suite_generate_s``.
* ``admission`` (owner 2026-11-28, two-stage gate): a **sequential** trial, run in decision order with
  early stopping: (1) ``m4-water-107`` x 3 pairs, the per-candidate screen; (2) the six 22-frame shots x 2
  pairs, a no-regression guard; (3) ``p4-water-362`` (1344x768x362, production length) x 1 pair, the
  production-shape confirmation that only screen winners reach. A candidate stops at the first pair that rules
  out ADMITTED (a loser pays about 20 min); a re-score of the lane tip itself runs everything. Budget <= 5 h.
  Every decision number is an **increment over the incumbent**, ``(1 + c) / (1 + c_incumbent) - 1``, with the
  cell statistic c = the median of its per-pair changes. The incumbent is the earliest complete, exact
  ADMITTED row of the lane tip's vendored h3.c tree (the merged winner), else the earliest complete re-score of
  the lane tip commit, else stock for that re-score itself; any other candidate is refused until the lane tip is
  measured. A candidate must descend from the lane tip, and its checked-out vendored bytes must be its commit's
  blobs exactly.
* ``anchor``: ``p4-water-362`` alone, 1 pair; the manager's diagnostic. Never admission.

The page cache is warmed once per trial by one discarded candidate run of ``WARM_CELL`` (the cheapest
cell): every cell maps the same 134 GB of weights, so a per-cell warm-up would only spend budget.

``ADMITTED`` at ``full`` (stage 1) needs: every candidate run exact; no cell slower than its paired
baseline by more than ``noise.cell``; suite (sum of per-cell medians) faster by more than
``noise.suite``.

``ADMITTED`` at ``admission`` (stage 2) needs a complete trial with: every candidate run exact; m4's increment
< -noise.m4 **and** each of its three pair increments < 0; every 22-frame cell's increment <= +sqrt(2)*noise.cell
(two trials' noise) and the 22-frame suite's <= +noise.cell; p362's increment < 0 (production shape confirmed);
and a vendored tree different from the incumbent's. REJECTED: a non-exact run, m4 above +noise.m4, a guard
breach, or p362 above +noise.p362. Anything else, including an early stop, is NOT_SIGNIFICANT. All noise values
come from the hash-pinned judge config. After the ledger row and receipt are written, frames and decoded PCM of
every run identical to the capture are deleted (``prune.json``); ``out.mp4``, ``record.json`` and logs stay.

    python3 orchestrate/minimax_h3_judge.py --config <judge.json> submit --candidate <commit> --tier admission --round <id>
    python3 orchestrate/minimax_h3_judge.py --config <judge.json> serve --until <UTC>       # owner, outside the fence
    python3 orchestrate/minimax_h3_judge.py request --id <id> --candidate <commit> --tier fast --wait   # worker
    python3 orchestrate/minimax_h3_judge.py --config <judge.json> best
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import fcntl
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import tarfile
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from orchestrate.lock_run import acquired_locks  # noqa: E402

SCHEMA = "enginetailor.minimax-h3-trial.v1"
HUMAN_REVIEW_SCHEMA = "enginetailor.minimax-h3-human-review.v1"
CONFIG_SCHEMA = "enginetailor.minimax-h3-judge-config.v1"
ROUND_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
OPTIN_NAME_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
OPTIN_TOKEN_RE = re.compile(r"[A-Za-z0-9_.:,=+-]+\Z")
FORBIDDEN_OPTIN_FLAGS = frozenset({
    "-d", "--model-dir", "-p", "--prompt", "-o", "--output", "--frames-dir",
    "--width", "--height", "--frames", "--seconds", "--steps", "--seed",
    "--first-frame", "--last-frame", "--ref-image", "--ref-video",
    "--ref-silent-video", "--ref-video-audio", "--ref-audio", "--show",
    "--enginetailor-prepare", "--info", "-h", "--help",
})
COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")
TIERS = {
    "fast": {"cells": ("s1-establish", "s3-intervene", "s4-water"), "pairs": 2, "budget_s": 20 * 60},
    "full": {"cells": ("s1-establish", "s2-conflict", "s3-intervene", "s4-water", "s5-realize", "s6-night"),
             "pairs": 2, "budget_s": 30 * 60},
    "milestone": {"cells": ("m4-water-107",), "pairs": 1, "budget_s": 25 * 60},
}
ADMISSION_GUARD_CELLS = TIERS["full"]["cells"]
ADMISSION_GAIN_CELL = "m4-water-107"
ADMISSION_CONFIRM_CELL = "p4-water-362"
# Run order is the decision order (owner 2026-11-28): the m4 screen first (a loser stops after ~20 min), then the
# 22-frame guard, then one production-length confirmation pair that only screen winners pay for.
ADMISSION_PLAN = (((ADMISSION_GAIN_CELL, 3),) + tuple((cell, 2) for cell in ADMISSION_GUARD_CELLS)
                  + ((ADMISSION_CONFIRM_CELL, 1),))
TIERS["admission"] = {"cells": tuple(cell for cell, _ in ADMISSION_PLAN), "pairs": 2,
                      "cell_pairs": dict(ADMISSION_PLAN), "budget_s": 5 * 3600}
# The same trial without early stopping, for an enabling change that claims no gain: it can pass the gate only as
# NOT_SIGNIFICANT with --accept-neutral, is never ADMITTED and never becomes an incumbent (review r2 #4).
TIERS["admission-neutral"] = dict(TIERS["admission"])
ADMISSION_TIERS = ("admission", "admission-neutral")
# Stage-3 opt-in tiers (owner 2026-12-03): default path (no flags) must stay 100% bit-exact, while opt-in flags are
# measured paired AB/BA and packaged for owner human review (PENDING_HUMAN_REVIEW -> ADMITTED_OPTIN / REJECTED_HUMAN).
TIERS["optin-screen"] = {"cells": (ADMISSION_GAIN_CELL,), "pairs": 2,
                         "default_check_cells": ("s1-establish", ADMISSION_GAIN_CELL), "budget_s": 90 * 60}
TIERS["optin-confirm"] = {"cells": (ADMISSION_GAIN_CELL, ADMISSION_CONFIRM_CELL), "pairs": 2,
                          "cell_pairs": {ADMISSION_GAIN_CELL: 2, ADMISSION_CONFIRM_CELL: 1},
                          "default_check_cells": ADMISSION_GUARD_CELLS + (ADMISSION_GAIN_CELL,), "budget_s": 5 * 3600}
OPTIN_TIERS = ("optin-screen", "optin-confirm")
OPTIN_VAE_MIN_PSNR_DB = 30.0
TIERS["anchor"] = {"cells": (ADMISSION_CONFIRM_CELL,), "pairs": 1, "budget_s": 3 * 3600}
WARM_CELL = "s1-establish"
# Optional deterministic offline preparation (owner 2026-11-27, OWNER-NOTE-20261127 s1): the judge runs
# ``<candidate h3> --enginetailor-prepare -d <model dir>`` once per trial, in the candidate's build tree,
# under the accelerator lock, before the warm-up, twice (the second run must reproduce every byte).
PREPARE_FLAG = "--enginetailor-prepare"
PREPARE_UNSUPPORTED = f"unrecognized option `{PREPARE_FLAG}'"
PREPARE_RUN_TIMEOUT_S = 15 * 60      # one prepare run
PREPARE_TOTAL_TIMEOUT_S = 25 * 60    # both runs together
UNSUPPORTED_MAX_S = 10.0             # a binary without the option exits at argument parsing
VENDOR_REL = "enginetailor/models/minimax_h3/vendor/h3c"
CSV_FIELDS = (["trial", "utc", "round", "tier", "candidate_commit", "status", "verdict", "reason",
               "suite_candidate_s", "suite_baseline_s", "suite_change", "all_exact", "max_footprint_gb",
               "swap_growth_gb", "candidate_source_digest", "evaluators_sha256", "wall_s"]
              + [f"{c}:{m}" for c in TIERS["full"]["cells"]
                 for m in ("candidate_median_s", "baseline_median_s", "change", "exact_runs")])
QUEUE = Path("/tmp") / f"enginetailor-minimax-h3-judge-{os.getuid()}"
# The code this process loaded (computed once at import), recorded on every ledger row.
JUDGE_SHA256 = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


class Refused(RuntimeError):
    """A precondition failed before any model ran; still recorded as a trial."""


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(repo, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def swap_used_gb() -> float:
    text = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    match = re.search(r"used = ([0-9.]+)M", text)
    return round(float(match.group(1)) / 1024, 2) if match else 0.0


# --------------------------------------------------------------------------- config

def load_config(path: Path) -> dict:
    """Controller-owned config; every input it names is hash-pinned."""
    raw = Path(path).read_bytes()
    config = json.loads(raw)
    required = {"schema", "repository", "lane_branch", "evidence_root", "baseline_commit",
                "baseline_source_digest", "baseline_binary_sha256", "evaluator_paths", "noise", "pins",
                "memory_guard", "prepare_max_bytes"}
    missing = required - set(config)
    if missing or config["schema"] != CONFIG_SCHEMA:
        raise ValueError(f"judge config invalid or missing {sorted(missing)}")
    for key in ("cell", "suite", "m4", "p362"):
        value = config["noise"].get(key)
        if key in ("m4", "p362") and value is None:
            continue  # optional until stage 2; the admission tier refuses without them
        if not isinstance(value, (int, float)) or not 0 < value < 0.5:
            raise ValueError(f"noise.{key} must be a fraction in (0, 0.5)")
    if not COMMIT_RE.fullmatch(config["baseline_commit"]):
        raise ValueError("baseline_commit must be a 40-hex commit")
    tools = config.get("tools")
    if tools is not None and (not isinstance(tools, dict) or set(tools) != {"ffmpeg", "ffprobe"} or not all(
            isinstance(t, dict) and str(t.get("path", "")).startswith("/") and re.fullmatch(r"[0-9a-f]{64}", str(t.get("sha256", "")))
            for t in tools.values())):
        raise ValueError("tools must pin ffmpeg and ffprobe as {path (real, absolute), sha256}")
    band = config.get("baseline_band", {})
    if not isinstance(band, dict) or not all(isinstance(v, (int, float)) and 0 < v < 0.5 for v in band.values()):
        raise ValueError("baseline_band must map cells (or 'guard') to fractions in (0, 0.5)")
    voided = config.get("voided_trials", [])
    if not isinstance(voided, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in voided):
        raise ValueError("voided_trials must be a list of trial numbers")
    for name, expected in config["pins"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"pinned judge input changed: {name}")
    config["_config_sha256"] = hashlib.sha256(raw).hexdigest()
    return config


# --------------------------------------------------------------------------- ledger

def _ledger_dir(config: dict) -> Path:
    path = Path(config["evidence_root"]) / "ledger"
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_trials(ledger: Path) -> list:
    path = ledger / "trials.jsonl"
    return [json.loads(line) for line in path.open() if line.strip()] if path.exists() else []


def read_human_reviews(ledger: Path) -> list:
    path = ledger / "human_reviews.jsonl"
    return [json.loads(line) for line in path.open() if line.strip()] if path.exists() else []


def validate_opt_in(tier: str, opt_in_name, opt_in_flags) -> tuple[str | None, list[str]]:
    """Validate opt-in name and CLI flags strictly; non-optin tiers must omit both."""
    if tier not in OPTIN_TIERS:
        if opt_in_name is not None or opt_in_flags:
            raise ValueError(f"opt_in_name / opt_in_flags are only allowed for {OPTIN_TIERS}")
        return None, []
    if not isinstance(opt_in_name, str) or not OPTIN_NAME_RE.fullmatch(opt_in_name):
        raise ValueError("optin tiers require opt_in_name matching [a-z0-9][a-z0-9._-]{0,63}")
    if not isinstance(opt_in_flags, (list, tuple)) or not opt_in_flags or len(opt_in_flags) > 16:
        raise ValueError("optin tiers require 1..16 opt_in_flags tokens")
    flags = [str(tok) for tok in opt_in_flags]
    if sum(len(t) for t in flags) > 256:
        raise ValueError("opt_in_flags exceed 256-character limit")
    if not flags[0].startswith("--"):
        raise ValueError("first opt_in_flags token must start with '--'")
    for tok in flags:
        if not OPTIN_TOKEN_RE.fullmatch(tok) or ".." in tok or "/" in tok:
            raise ValueError(f"invalid opt_in_flags token: {tok!r}")
        flag_head = tok.split("=", 1)[0]
        if flag_head in FORBIDDEN_OPTIN_FLAGS:
            raise ValueError(f"opt_in_flags may not override benchmark control flag {flag_head!r}")
    return opt_in_name, flags


def is_vae_optin(opt_in_name: str | None, opt_in_flags: list[str]) -> bool:
    haystack = f"{opt_in_name or ''} {' '.join(opt_in_flags)}".lower()
    return "vae" in haystack


def _read_ppm(path: Path) -> tuple[int, int, bytes]:
    data = path.read_bytes()
    fields, pos = [], 0
    while len(fields) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        fields.append(data[pos:end])
        pos = end
    pos += 1
    magic, width, height, maxval = fields[0], int(fields[1]), int(fields[2]), int(fields[3])
    if magic != b"P6" or maxval != 255:
        raise ValueError(f"{path}: not an 8-bit P6 PPM")
    pixels = data[pos:pos + width * height * 3]
    if len(pixels) != width * height * 3:
        raise ValueError(f"{path}: truncated pixel data")
    return width, height, pixels


def _sumsq(a: bytes, b: bytes) -> int:
    d = list(map(operator.sub, a, b))
    return sum(map(operator.mul, d, d))


def _encode_png_rgb(width: int, height: int, rgb: bytes) -> bytes:
    """Minimal stdlib-only 8-bit RGB PNG encoder (zero third-party deps)."""
    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        start = y * stride
        raw.extend(rgb[start:start + stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), level=6)) + chunk(b"IEND", b""))


def _side_by_side_rgb(width: int, height: int, left: bytes, right: bytes, gap: int = 4) -> tuple[int, int, bytes]:
    out_w = width * 2 + gap
    stride = width * 3
    sep = bytes([255, 255, 0]) * gap
    out = bytearray()
    for y in range(height):
        s = y * stride
        out.extend(left[s:s + stride])
        out.extend(sep)
        out.extend(right[s:s + stride])
    return out_w, height, bytes(out)


BASELINE_STORE = Path.home() / ".config" / "enginetailor" / "minimax-h3-baselines"


def build_review_pack(directory: Path, record: dict, baseline_store: Path = BASELINE_STORE) -> dict:
    """Build owner review bundle (MP4s, side-by-side keyframe PNGs, metrics.json, REVIEW-SUMMARY.md)."""
    pack = directory / "review-pack"
    pack.mkdir(parents=True, exist_ok=True)
    cell_metrics = {}
    artifacts = {}
    for cell in TIERS[record["tier"]]["cells"]:
        if cell not in record.get("cells", {}):
            continue
        base_dir = directory / "runs" / cell / "baseline0"
        cand_dir = directory / "runs" / cell / "candidate0"
        ref_dir = Path(baseline_store) / cell
        base_mp4 = base_dir / "out.mp4" if (base_dir / "out.mp4").is_file() else (ref_dir / "out.mp4")
        cand_mp4 = cand_dir / "out.mp4"
        for label, src in ((f"baseline_{cell}.mp4", base_mp4), (f"candidate_{cell}.mp4", cand_mp4)):
            if src.is_file():
                dst = pack / label
                shutil.copy2(src, dst)
                artifacts[label] = _sha256_file(dst)
        base_frames = sorted((base_dir / "frames").glob("frame-*.ppm")) if (base_dir / "frames").is_dir() else []
        if not base_frames and (ref_dir / "frames").is_dir():
            base_frames = sorted((ref_dir / "frames").glob("frame-*.ppm"))
        cand_frames = sorted((cand_dir / "frames").glob("frame-*.ppm")) if (cand_dir / "frames").is_dir() else []
        mse_list = []
        worst = None
        if base_frames and len(base_frames) == len(cand_frames):
            for idx, (bp, cp) in enumerate(zip(base_frames, cand_frames)):
                bw, bh, bpix = _read_ppm(bp)
                cw, ch, cpix = _read_ppm(cp)
                if (bw, bh) != (cw, ch):
                    raise ValueError(f"{cell} frame {idx}: dims {cw}x{ch} != {bw}x{bh}")
                val = _sumsq(cpix, bpix) / (bw * bh * 3)
                mse_list.append(val)
                if worst is None or val > worst[0]:
                    worst = (val, idx)
            psnr_list = [10.0 * math.log10(255.0 ** 2 / m) if m > 0 else 999.0 for m in mse_list]
            e_worst = max(mse_list)
            e_med = statistics.median(mse_list)
            psnr_min = min(psnr_list)
            psnr_med = statistics.median(psnr_list)
            picks = {
                "first": 0,
                "mid": len(base_frames) // 2,
                "last": len(base_frames) - 1,
                "worst": worst[1],
            }
            for tag, fidx in picks.items():
                bw, bh, bpix = _read_ppm(base_frames[fidx])
                _, _, cpix = _read_ppm(cand_frames[fidx])
                sw, sh, srgb = _side_by_side_rgb(bw, bh, bpix, cpix)
                png_name = f"compare_{cell}_{tag}_f{fidx:04d}.png"
                (pack / png_name).write_bytes(_encode_png_rgb(sw, sh, srgb))
                artifacts[png_name] = _sha256_file(pack / png_name)
        else:
            e_worst = e_med = psnr_min = psnr_med = None
        cand0_row = next((r for r in record.get("runs", []) if r["cell"] == cell and r["tag"] == "candidate0"), {})
        cell_metrics[cell] = {
            "frames": len(mse_list),
            "e_worst_mse": e_worst,
            "e_med_mse": e_med,
            "psnr_min_db": None if psnr_min is None else round(psnr_min, 3),
            "psnr_med_db": None if psnr_med is None else round(psnr_med, 3),
            "worst_frame_index": worst[1] if worst is not None else None,
            "audio_equal": cand0_row.get("audio_equal"),
            "frames_equal": cand0_row.get("frames_equal"),
            "frames_total": cand0_row.get("frames_total"),
            "change_vs_stock": record["cells"][cell]["change"],
            "increment_vs_incumbent": (record.get("increments") or {}).get(cell),
        }
    metrics_payload = {
        "round": record["round"],
        "tier": record["tier"],
        "candidate_commit": record["candidate_commit"],
        "opt_in_name": record.get("opt_in_name"),
        "opt_in_flags": record.get("opt_in_flags"),
        "default_exact_ok": record.get("default_exact_ok"),
        "self_deterministic": record.get("self_deterministic"),
        "cells": cell_metrics,
        "artifacts": artifacts,
    }
    metrics_bytes = (json.dumps(metrics_payload, indent=1, sort_keys=True) + "\n").encode()
    (pack / "metrics.json").write_bytes(metrics_bytes)
    pack_sha = hashlib.sha256(metrics_bytes).hexdigest()
    lines = [
        f"# Human Review Pack — `{record.get('opt_in_name')}` ({record['round']})",
        "",
        f"- **Tier:** `{record['tier']}`",
        f"- **Candidate commit:** `{record['candidate_commit']}`",
        f"- **Opt-in flags:** `{' '.join(record.get('opt_in_flags') or [])}`",
        f"- **Default path (no flags) bit-exact:** `{record.get('default_exact_ok')}`",
        f"- **Opt-in self-deterministic (pair 0 == pair 1):** `{record.get('self_deterministic')}`",
        f"- **Peak footprint:** `{record.get('max_footprint_gb')} GB`",
        f"- **Review pack SHA-256:** `{pack_sha}`",
        "",
        "## Cell metrics",
        "",
        "| cell | vs stock | vs incumbent | psnr_min (dB) | psnr_med (dB) | audio bit-exact |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for cell, cm in cell_metrics.items():
        inc_str = f"{cm['increment_vs_incumbent']:+.2%}" if isinstance(cm["increment_vs_incumbent"], float) else "—"
        lines.append(
            f"| `{cell}` | {cm['change_vs_stock']:+.2%} | {inc_str} | {cm['psnr_min_db']} | "
            f"{cm['psnr_med_db']} | `{cm['audio_equal']}` |"
        )
    lines += [
        "",
        "## Files to inspect",
        "",
        f"- Directory: `{pack}`",
        *[f"- `{name}`" for name in sorted(artifacts)],
        "",
        "## Approve or Reject",
        "",
        "```bash",
        f"python3 orchestrate/minimax_h3_judge.py --config ~/.config/enginetailor/minimax-h3-judge/judge.json "
        f"review --trial <TRIAL_NUM> --decision approve --note \"visual+audio checked\"",
        "```",
    ]
    (pack / "REVIEW-SUMMARY.md").write_text("\n".join(lines) + "\n")
    return {"path": str(pack), "sha256": pack_sha, "cells": cell_metrics, "artifacts": sorted(artifacts)}


def record_human_review(config: dict, trial: int, decision: str, note: str) -> dict:
    """Owner-only audit record upgrading PENDING_HUMAN_REVIEW -> ADMITTED_OPTIN or REJECTED_HUMAN."""
    if decision not in ("approve", "reject"):
        raise ValueError("decision must be 'approve' or 'reject'")
    ledger = _ledger_dir(config)
    with (ledger / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = read_trials(ledger)
        match = next((r for r in rows if r.get("trial") == trial), None)
        if match is None:
            raise ValueError(f"trial {trial} not found in ledger")
        if match.get("tier") not in OPTIN_TIERS:
            raise ValueError(f"trial {trial} is tier {match.get('tier')!r}, not an opt-in tier")
        if match.get("verdict") != "PENDING_HUMAN_REVIEW":
            raise ValueError(f"trial {trial} verdict is {match.get('verdict')!r}, not PENDING_HUMAN_REVIEW")
        pack = match.get("review_pack") or {}
        if not pack.get("sha256"):
            raise ValueError(f"trial {trial} has no review_pack sha256")
        entry = {
            "schema": HUMAN_REVIEW_SCHEMA,
            "utc": now(),
            "trial": trial,
            "round": match["round"],
            "tier": match["tier"],
            "candidate_commit": match["candidate_commit"],
            "candidate_vendor_tree": match.get("candidate_vendor_tree"),
            "opt_in_name": match.get("opt_in_name"),
            "opt_in_flags": match.get("opt_in_flags"),
            "review_pack_sha256": pack["sha256"],
            "decision": decision,
            "verdict": "ADMITTED_OPTIN" if decision == "approve" else "REJECTED_HUMAN",
            "note": str(note).strip()[:500],
            "config_sha256": config.get("_config_sha256"),
        }
        with (ledger / "human_reviews.jsonl").open("a") as stream:
            stream.write(json.dumps(entry, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    return entry


def flatten(record: dict) -> dict:
    row = {k: record.get(k) for k in CSV_FIELDS if ":" not in k}
    for cell, values in (record.get("cells") or {}).items():
        for metric in ("candidate_median_s", "baseline_median_s", "change", "exact_runs"):
            row[f"{cell}:{metric}"] = values.get(metric)
    return row


def append_trial(config: dict, record: dict) -> int:
    ledger = _ledger_dir(config)
    with (ledger / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        number = len(read_trials(ledger)) + 1
        record["trial"] = number
        with (ledger / "trials.jsonl").open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        table = ledger / "trials.csv"
        new = not table.exists()
        with table.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow(flatten(record))
    return number


def best(config: dict):
    ledger = _ledger_dir(config)
    rows = read_trials(ledger)
    full = [t for t in rows if t.get("tier") == "full" and t.get("verdict") == "ADMITTED"]
    admission = [t for t in rows if t.get("tier") == "admission" and t.get("verdict") == "ADMITTED"]
    reviews = read_human_reviews(ledger)
    latest_review = {}
    for rv in reviews:
        latest_review[rv["trial"]] = rv
    optin_approved = {}
    for t in rows:
        if t.get("tier") in OPTIN_TIERS and t.get("verdict") == "PENDING_HUMAN_REVIEW":
            rv = latest_review.get(t.get("trial"))
            if rv and rv.get("verdict") == "ADMITTED_OPTIN" and rv.get("review_pack_sha256") == (t.get("review_pack") or {}).get("sha256"):
                optin_approved[t.get("opt_in_name")] = {
                    "trial": t["trial"], "round": t["round"], "tier": t["tier"],
                    "candidate_commit": t["candidate_commit"], "opt_in_flags": t.get("opt_in_flags"),
                    "increments": t.get("increments"), "review_utc": rv["utc"], "note": rv.get("note"),
                }
    return {"full": min(full, key=lambda t: t["suite_candidate_s"]) if full else None,
            "admission": admission[-1] if admission else None,
            "optin": optin_approved}


# --------------------------------------------------------------------------- incumbent (admission tier)

def pairs_for(spec: dict, cell: str) -> int:
    return int(spec.get("cell_pairs", {}).get(cell, spec["pairs"]))


def increment(change: float, incumbent_change: float) -> float:
    """A candidate's change over the incumbent, both measured against the same pinned stock baseline."""
    return (1.0 + change) / (1.0 + incumbent_change) - 1.0


def vendor_tree(repo, commit: str) -> str:
    return git(repo, "rev-parse", f"{commit}:{VENDOR_REL}")


def verify_vendor_bytes(repo, checkout: Path, commit: str) -> None:
    """The checked-out vendored bytes must be the commit's blobs exactly (no attribute/filter expansion), so the
    vendored tree id identifies what is built (review 2026-11-28 #1)."""
    listing = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "-r", "-z", commit, "--", VENDOR_REL])
    expected = {}
    for entry in listing.decode().split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        mode, kind, blob = meta.split()
        if kind != "blob" or mode not in ("100644", "100755"):
            raise Refused(f"vendored entry {path} is not a regular file blob")
        expected[path] = blob
    root = Path(checkout)
    present = sorted(p.relative_to(root).as_posix() for p in (root / VENDOR_REL).rglob("*")
                     if p.is_file() or p.is_symlink())
    if set(present) != set(expected):
        raise Refused("the checked-out vendored tree does not hold exactly the commit's files")
    hashed = subprocess.run(["git", "-C", str(root), "hash-object", "--no-filters", "--stdin-paths"],
                            input="\n".join(present) + "\n", capture_output=True, text=True, check=True).stdout.split()
    if hashed != [expected[path] for path in present]:
        raise Refused("checked-out vendored bytes differ from the commit's blobs (attribute or filter expansion)")


# A candidate may not add process creation, session, dynamic loading, ObjC reflection, inline asm or token pasting
# anywhere in the vendored tree, nor touch the files that already spawn (open/ffmpeg). Escaping the run's process
# group needs one of these, and workers may edit only vendored C/ObjC/Metal (review 2026-11-28 r3).
SPAWN_FILES = ("h3_cli.c", "h3_ffmpeg.c", "h3_terminal.c")
_SPAWN_CALL = re.compile(
    r"\b(fork|vfork|posix_spawnp?|posix_spawnattr_\w+|exec[lv][pe]{0,2}|execvP|system|popen|setsid|setpgid|setpgrp|"
    r"daemon|dlopen|dlsym|NSAddImage|syscall|__syscall|ptrace|kill|killpg|task_for_pid|SMJobBless|LSOpen\w*|"
    r"CFBundleLoadExecutable|objc_msgSend\w*|objc_getClass|objc_lookUpClass|NSClassFromString|NSSelectorFromString|"
    r"sel_registerName|sel_getUid|class_getMethodImplementation|method_getImplementation)\s*\(")
_SPAWN_WORD = re.compile(r"NSTask|NSWorkspace|NSAppleScript|SMAppService|LaunchAgents|LaunchDaemons|launchctl|"
                         r"performSelector|##|__asm|\basm\b|\.app/|/bin/|/sbin/")


def refuse_process_apis(repo, base: str, candidate: str) -> None:
    changed = git(repo, "diff", "--name-only", base, candidate, "--", VENDOR_REL).splitlines()
    touched = sorted(p for p in changed if Path(p).name in SPAWN_FILES)
    if touched:
        raise Refused(f"candidate edits a process-spawning file ({touched}); needs manager review outside the judge")
    diff = subprocess.check_output(["git", "-C", str(repo), "diff", "--unified=0", "--no-color", base, candidate,
                                    "--", VENDOR_REL], text=True, errors="replace")
    for line in diff.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            match = _SPAWN_CALL.search(line) or _SPAWN_WORD.search(line)
            if match:
                raise Refused(f"candidate adds a process/session/loader construct {match.group(0)!r}: {line[:160]!r}")


def launch_agents_state() -> dict:
    """Names, sizes and mtimes in the user's and the system LaunchAgents directories (a tripwire)."""
    state = {}
    for root in (Path.home() / "Library" / "LaunchAgents", Path("/Library/LaunchAgents")):
        with contextlib.suppress(OSError):
            for entry in sorted(root.iterdir()):
                st = entry.lstat()
                state[str(entry)] = (st.st_size, st.st_mtime_ns)
    return state


def pair_median(values: dict) -> float:
    """The cell's decision statistic: the median of its per-pair changes (review 2026-11-28 #5)."""
    return statistics.median(values["pair_changes"])


def complete_admission_row(row: dict, baseline_commit: str) -> bool:
    return (row.get("tier") == "admission" and row.get("status") == "measured" and row.get("all_exact") is True
            and row.get("complete") is True and row.get("baseline_commit") == baseline_commit
            and set(row.get("cells") or {}) == set(TIERS["admission"]["cells"]))


def select_incumbent(rows: list, lane: str, tree: str, baseline_commit: str, before=None, voided=()):
    """The earliest complete exact ADMITTED row of the lane tip's tree (a merged winner; selected on success, so
    biased fast, never slow), else the earliest complete re-score of the lane tip commit itself. Trials the owner's
    config voids (an infrastructure fault, recorded in the infra log) are skipped."""
    eligible = [r for r in rows if complete_admission_row(r, baseline_commit) and isinstance(r.get("trial"), int)
                and (before is None or r["trial"] < before) and r["trial"] not in voided]
    admitted = [r for r in eligible if r.get("verdict") == "ADMITTED" and r.get("candidate_vendor_tree") == tree]
    if admitted:
        return min(admitted, key=lambda r: r["trial"])
    rescored = [r for r in eligible if r.get("candidate_commit") == lane]
    return min(rescored, key=lambda r: r["trial"]) if rescored else None


def incumbent_snapshot(row, lane: str, tree: str) -> dict:
    cells = TIERS["admission"]["cells"]
    if row is None:
        return {"kind": "stock", "trial": None, "commit": None, "lane_tip": lane, "vendor_tree": tree,
                "suite": 0.0, "cells": {c: 0.0 for c in cells}, "engine": None}
    return {"kind": "trial", "trial": row["trial"], "commit": row["candidate_commit"], "lane_tip": lane,
            "vendor_tree": tree, "suite": row["suite_change"], "cells": {c: pair_median(row["cells"][c]) for c in cells},
            "engine": [row.get("candidate_binary_sha256"), row.get("candidate_shader_sha256")]}


def resolve_incumbent(config: dict, lane: str, candidate: str) -> dict:
    """The lane tip's judged position; fails closed."""
    repo = config["repository"]
    if subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", lane, candidate],
                      capture_output=True).returncode:
        raise Refused("admission: the candidate does not descend from the current lane tip")
    tree = vendor_tree(repo, lane)
    row = select_incumbent(read_trials(_ledger_dir(config)), lane, tree, config["baseline_commit"],
                           voided=set(config.get("voided_trials") or ()))
    if row is not None or candidate == lane:
        return incumbent_snapshot(row, lane, tree)
    raise Refused("admission: the lane tip has no exact admission measurement; submit the lane tip itself first")


def admission_stop(incumbent: dict, runs: list, cell: str, pair: int, noise: dict, no_stop: bool):
    """Early stop after each pair (owner 2026-11-28 two-stage gate). Re-scores of the lane tip and the neutral tier
    run everything; a non-exact or failed candidate run always stops."""
    if not all(r["exact"] for r in runs if r["arm"].startswith("candidate")):
        return "a candidate run is not byte-identical to the frozen capture (or failed)"
    if no_stop:
        return None
    pcs = [c["real_s"] / b["real_s"] - 1.0 for c, b in zip(
        [r for r in runs if r["cell"] == cell and r["arm"] == "candidate"],
        [r for r in runs if r["cell"] == cell and r["arm"] == "baseline"])]
    last = pairs_for(TIERS["admission"], cell) - 1
    ref = incumbent["cells"][cell]
    if cell == ADMISSION_GAIN_CELL:
        step = increment(pcs[-1], ref)
        if step >= 0:
            return f"m4 pair {pair} {step:+.2%} over the incumbent: not faster"
        if pair == last and increment(statistics.median(pcs), ref) >= -noise["m4"]:
            return f"m4 {increment(statistics.median(pcs), ref):+.2%} over the incumbent within the {noise['m4']:.1%} bar"
    elif cell in ADMISSION_GUARD_CELLS and pair == last:
        guard = math.sqrt(2.0) * noise["cell"]
        step = increment(statistics.median(pcs), ref)
        if step > guard:
            return f"{cell} {step:+.2%} over the incumbent > +{guard:.2%}"
        if cell == ADMISSION_GUARD_CELLS[-1]:
            cand = sum(statistics.median(r["real_s"] for r in runs if r["cell"] == c and r["arm"] == "candidate")
                       for c in ADMISSION_GUARD_CELLS)
            base = sum(statistics.median(r["real_s"] for r in runs if r["cell"] == c and r["arm"] == "baseline")
                       for c in ADMISSION_GUARD_CELLS)
            step = increment(cand / base - 1.0, incumbent["suite"])
            if step > noise["cell"]:
                return f"22-frame suite {step:+.2%} over the incumbent > +{noise['cell']:.1%}"
    return None


def resolve_optin_incumbent(config: dict, lane: str, candidate: str) -> dict:
    """Resolve incumbent for opt-in tiers: latest admission incumbent if present, else stock anchored at lane tip."""
    repo = config["repository"]
    if subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", lane, candidate],
                      capture_output=True).returncode:
        raise Refused("optin: the candidate does not descend from the current lane tip")
    tree = vendor_tree(repo, lane)
    row = select_incumbent(read_trials(_ledger_dir(config)), lane, tree, config["baseline_commit"],
                           voided=set(config.get("voided_trials") or ()))
    return incumbent_snapshot(row, lane, tree)


def optin_stop(incumbent: dict, runs: list, default_checks: list, cell: str, pair: int, noise: dict):
    """Early stop for opt-in tiers: Layer S failure stops immediately; pair 0 not faster than incumbent or default stops early."""
    optin_cands = [r for r in runs if r["arm"] == "candidate"]
    if not all(r.get("sanity") is True for r in optin_cands):
        return "an opt-in candidate run failed Layer S sanity (or failed)"
    if cell == ADMISSION_GAIN_CELL:
        cands = [r for r in runs if r["cell"] == cell and r["arm"] == "candidate"]
        bases = [r for r in runs if r["cell"] == cell and r["arm"] == "baseline"]
        pcs = [c["real_s"] / b["real_s"] - 1.0 for c, b in zip(cands, bases)]
        ref = incumbent["cells"][cell]
        step = increment(pcs[-1], ref)
        if step >= 0:
            return f"m4 pair {pair} {step:+.2%} over the incumbent: not faster"
        def_m4 = next((r for r in default_checks if r["cell"] == cell and r.get("real_s")), None)
        if def_m4 is not None:
            vs_def = cands[-1]["real_s"] / def_m4["real_s"] - 1.0
            if vs_def >= 0:
                return f"m4 pair {pair} {vs_def:+.2%} vs default path: opt-in flag is not faster"
        last = pairs_for(TIERS["optin-screen"], cell) - 1
        if pair == last:
            med_step = increment(statistics.median(pcs), ref)
            if med_step >= -noise["m4"]:
                return f"m4 {med_step:+.2%} over the incumbent within the {noise['m4']:.1%} bar"
            if def_m4 is not None:
                med_vs_def = statistics.median(c["real_s"] for c in cands) / def_m4["real_s"] - 1.0
                if med_vs_def >= -noise["m4"]:
                    return f"m4 {med_vs_def:+.2%} vs default path within the {noise['m4']:.1%} bar"
    return None


def summarize(record: dict, tier: str, runs: list) -> None:
    """Per-cell medians and pair changes for every measured cell, the suite and (admission/milestone/optin) the
    increments over the incumbent; written into ``record``."""
    spec = TIERS[tier]
    for cell in spec["cells"]:
        cand = [r for r in runs if r["cell"] == cell and r["arm"] == "candidate"]
        base = [r for r in runs if r["cell"] == cell and r["arm"] == "baseline"]
        if cand and len(cand) == len(base) and all(r["real_s"] is not None for r in cand + base):
            record["cells"][cell] = cell_summary(cand, base)
    record["all_exact"] = all(r["exact"] for r in runs if r["arm"].startswith("candidate"))
    record["all_sanity"] = all(r.get("sanity", r.get("exact")) is True for r in runs if r["arm"].startswith("candidate"))
    suite_cells = ADMISSION_GUARD_CELLS if tier in ADMISSION_TIERS else spec["cells"]
    if all(c in record["cells"] for c in suite_cells):
        record["suite_candidate_s"] = sum(record["cells"][c]["candidate_median_s"] for c in suite_cells)
        record["suite_baseline_s"] = sum(record["cells"][c]["baseline_median_s"] for c in suite_cells)
        record["suite_change"] = record["suite_candidate_s"] / record["suite_baseline_s"] - 1.0
    inc = record.get("incumbent")
    if (tier in ADMISSION_TIERS or tier in OPTIN_TIERS or tier == "milestone") and inc:
        steps = {c: increment(pair_median(v), inc["cells"][c]) for c, v in record["cells"].items()}
        if tier in ADMISSION_TIERS:
            if "suite_change" in record:
                steps["suite"] = increment(record["suite_change"], inc["suite"])
        if tier in ADMISSION_TIERS or tier in OPTIN_TIERS:
            if ADMISSION_GAIN_CELL in record["cells"]:
                steps["gain_pairs"] = [increment(p, inc["cells"][ADMISSION_GAIN_CELL])
                                       for p in record["cells"][ADMISSION_GAIN_CELL]["pair_changes"]]
        record["increments"] = steps
        if ADMISSION_GAIN_CELL in steps:
            record["admission_change"] = steps[ADMISSION_GAIN_CELL]
    if tier in OPTIN_TIERS:
        defaults = record.get("default_checks") or []
        record["default_exact_ok"] = bool(defaults) and all(r.get("exact") is True for r in defaults)
        m4_cands = [r for r in runs if r["cell"] == ADMISSION_GAIN_CELL and r["arm"] == "candidate"]
        if len(m4_cands) >= 2:
            f0, a0 = m4_cands[0].get("frames_digest"), m4_cands[0].get("audio_pcm_f32le_sha256")
            record["self_deterministic"] = (
                bool(f0) and bool(a0)
                and all(r.get("frames_digest") == f0 and r.get("audio_pcm_f32le_sha256") == a0 for r in m4_cands[1:])
            )
        else:
            record["self_deterministic"] = None
        def_m4 = next((r for r in defaults if r["cell"] == ADMISSION_GAIN_CELL and r.get("real_s")), None)
        if def_m4 and ADMISSION_GAIN_CELL in record["cells"]:
            record["optin_vs_default_m4"] = round(
                record["cells"][ADMISSION_GAIN_CELL]["candidate_median_s"] / def_m4["real_s"] - 1.0, 6
            )


def prune_exact_frames(directory: Path, runs: list) -> dict:
    """After the ledger row and receipt exist: delete frames and decoded PCM of runs whose every frame and PCM
    equal the capture; keep mp4, record and logs. Never raises (review 2026-11-28 #4)."""
    report = {"pruned": 0, "kept": 0, "errors": []}
    for row in runs:
        if row.get("recorded_reference") is True:
            continue
        identical = (row.get("frames_total") and row.get("frames_equal") == row.get("frames_total")
                     and row.get("audio_equal") is True)
        if not identical:
            report["kept"] += 1
            continue
        run_dir = Path(directory) / "runs" / row["cell"] / row["tag"]
        try:
            shutil.rmtree(run_dir / "frames")
            (run_dir / "audio.f32le").unlink()
            report["pruned"] += 1
        except OSError as exc:
            report["errors"].append(f"{row['cell']}/{row['tag']}: {type(exc).__name__}: {exc}"[:200])
    return report


# --------------------------------------------------------------------------- trial

def freeze(config: dict, candidate: str, round_id: str):
    if not ROUND_RE.fullmatch(round_id):
        raise ValueError("invalid round identifier")
    resolved = git(config["repository"], "rev-parse", "--verify", candidate + "^{commit}")
    if not COMMIT_RE.fullmatch(resolved):
        raise ValueError("candidate must resolve to one commit")
    lane = git(config["repository"], "rev-parse", f"refs/heads/{config['lane_branch']}")
    if subprocess.run(["git", "-C", config["repository"], "merge-base", lane, resolved],
                      capture_output=True).returncode:
        raise Refused("candidate shares no history with the lane")
    directory = Path(config["evidence_root"]).resolve() / "trials" / round_id
    directory.mkdir(parents=True, exist_ok=False)
    checkout = directory / "checkout"
    subprocess.run(["git", "-C", config["repository"], "worktree", "add", "--detach", str(checkout), resolved],
                   check=True, capture_output=True)
    return directory, checkout, resolved, lane


def check_evaluators(config: dict, checkout: Path, lane: str) -> str:
    values = {}
    for path in config["evaluator_paths"]:
        ours = checkout / path
        if not ours.is_file():
            raise Refused(f"candidate removed a trusted evaluator: {path}")
        trusted = subprocess.check_output(["git", "-C", config["repository"], "show", f"{lane}:{path}"])
        if digest(ours) != hashlib.sha256(trusted).hexdigest():
            raise Refused(f"candidate changed a trusted evaluator: {path}")
        values[path] = digest(ours)
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def baseline_vendor(config: dict, build_mod) -> Path:
    """The pinned baseline sources, extracted once and verified by source digest."""
    target = Path(config["evidence_root"]).resolve() / "baseline" / config["baseline_commit"][:12]
    vendor = target / VENDOR_REL
    if not vendor.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        archive = target / "vendor.tar"
        with archive.open("wb") as stream:
            subprocess.run(["git", "-C", config["repository"], "archive", config["baseline_commit"], VENDOR_REL],
                           stdout=stream, check=True)
        with tarfile.open(archive) as tar:
            tar.extractall(target)
        archive.unlink()
    if build_mod.source_digest(vendor) != config["baseline_source_digest"]:
        raise Refused("baseline sources do not match the pinned baseline_source_digest")
    return vendor


def refuse_vendor_symlinks(checkout: Path) -> None:
    """A candidate's vendored tree must hold its sources itself.

    ``source_digest`` and ``copytree`` follow file symlinks, so a committed symlink would let the
    judge build and measure bytes that are not in the commit. Every path component down to
    ``vendor/h3c`` and every entry below it must be a regular file or directory.
    """
    path = checkout
    for part in Path(VENDOR_REL).parts:
        path = path / part
        if path.is_symlink():
            raise Refused(f"candidate path {path.relative_to(checkout)} is a symlink")
    for entry in path.rglob("*"):
        if entry.is_symlink():
            raise Refused(f"candidate vendored tree contains a symlink: {entry.relative_to(checkout)}")


def refuse_committed_products(build_mod, checkout: Path) -> None:
    """A file the build classifies as a product is skipped by the source digest and by the copy into the
    build tree, so a committed one would be invisible to ``candidate_source_digest``; refuse it."""
    for entry in (checkout / VENDOR_REL).rglob("*"):
        if entry.is_file() and build_mod._is_product(entry):
            raise Refused(f"candidate commits a build-product-named file: {entry.relative_to(checkout)}")


@contextlib.contextmanager
def arm_vendor_verification(build_mod, vendors: dict):
    """Check each arm's build against the vendored tree the judge built it from.

    ``runner.run_cell`` calls ``build.verify(record)``, whose default ``vendor`` is the *judging
    process's* checkout. That tree holds the baseline sources, so before this hook every candidate
    that edited ``vendor/h3c`` was refused before its first run (ledger trial 2,
    ``dit-load-prep-b-fast-1``) and only an unchanged engine could ever be measured. The judge picks
    both trees itself: the candidate's frozen checkout, and the baseline tree that
    ``baseline_vendor`` has already checked against ``baseline_source_digest``. So for the duration
    of a trial, ``build.verify`` checks each build against its own tree. Its other checks run
    unchanged (build tree digest, binary and shader sha256), and an unknown build is refused.
    Owner-delegated infra change, campaigns/minimax-h3-native-m5ultra/infra/20261127-judge-arm-vendor.md.
    """
    stock = build_mod.verify

    def verify(record: dict, vendor=None) -> None:
        own = vendors.get(record.get("binary"))
        if own is None:
            raise RuntimeError(f"build {record.get('binary')!r} is not one of this trial's two arms")
        stock(record, own)

    build_mod.verify = verify
    try:
        yield
    finally:
        build_mod.verify = stock


def _sha256_file(path: Path) -> str:
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            value.update(block)
    return value.hexdigest()


def _tree_state(root: Path) -> dict:
    """(type, size, mtime_ns, inode, links) of every entry below ``root``, without following links."""
    state = {}
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(base) / name
            st = os.lstat(path)
            state[path.relative_to(root).as_posix()] = (
                stat_kind(st.st_mode), st.st_size, st.st_mtime_ns, st.st_ino, st.st_nlink, st.st_ctime_ns)
    return state


def stat_kind(mode: int) -> str:
    import stat as _stat
    for test, kind in ((_stat.S_ISREG, "file"), (_stat.S_ISDIR, "dir"), (_stat.S_ISLNK, "symlink"),
                       (_stat.S_ISFIFO, "fifo"), (_stat.S_ISSOCK, "socket")):
        if test(mode):
            return kind
    return "other"


def _state_diff(before: dict, after: dict) -> list:
    return sorted({rel for rel in before.keys() | after.keys() if before.get(rel) != after.get(rel)})


class TreeGuard:
    """Snapshots of trees no measured run may change: both build trees and the model directory.

    A run that writes a product-named cache into its build tree, or anything into the model
    directory, would let a later run reuse work that the contract (one video per fresh process)
    requires every run to pay; checked after every run.
    """

    def __init__(self, roots: dict):
        self.roots = {name: Path(root) for name, root in roots.items()}
        self.state = {name: _tree_state(root) for name, root in self.roots.items()}

    def check(self, when: str) -> None:
        for name, root in self.roots.items():
            diff = _state_diff(self.state[name], _tree_state(root))
            if diff:
                raise Refused(f"{name} changed {when}: {diff[:5]}")


def _run_group(argv: list, cwd: Path, env: dict, timeout_s: float):
    """Run in its own session; on timeout, and after exit, kill whatever is left of the group."""
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, errors="replace", start_new_session=True)
    out = err = ""
    timed_out = False
    try:
        out, err = proc.communicate(timeout=max(1.0, timeout_s))
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if timed_out:
        try:
            out, err = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:  # a child left the group and still holds the pipes
            proc.kill()
            out, err = "", "pipes still held 30 s after the process-group kill"
    return proc.returncode, out or "", err or "", timed_out


_TIME_FIELDS = {"real_s": r"([\d.]+) real", "peak_footprint_bytes": r"(\d+)\s+peak memory footprint",
                "max_rss_bytes": r"(\d+)\s+maximum resident set size"}


def _time_report(text: str) -> dict:
    found = {}
    for key, pattern in _TIME_FIELDS.items():
        match = re.search(pattern, text)
        if match:
            found[key] = float(match.group(1)) if key == "real_s" else int(match.group(1))
    return found


def _artifact_name_ok(rel: str, entry: tuple) -> bool:
    kind, _, _, _, links, _ = entry
    return ("/" not in rel and kind == "file" and links == 1
            and ((rel.startswith("h3_prep_") and "." not in rel) or rel.endswith(".metallib")))


def prepare_candidate(contracts, cand_build: dict, directory: Path, max_bytes: int, sandbox: bool = False,
                      tools: dict | None = None) -> dict:
    """Run the candidate's optional offline preparation twice and require identical bytes.

    Protocol in campaigns/minimax-h3-native-m5ultra/infra/20261127-judge-prepare-step.md. Artifacts
    are top-level regular files named ``h3_prep_*`` (no dot) or ``*.metallib`` in the candidate's
    build tree. Both are build products to ``build.py``, so the source digest and ``build.verify``
    are untouched. Everything else is refused, and so is a repeat that does not rebuild the same bytes.
    """
    cwd = Path(cand_build["cwd"])
    model = Path(contracts.MODEL_DIR)
    model_before = _tree_state(model)
    before = _tree_state(cwd)
    argv = ["/usr/bin/time", "-l", cand_build["binary"], PREPARE_FLAG, "-d", str(model)]
    scratch = None
    if sandbox:  # the same OS confinement as the candidate's runs; writes only to its own build tree (r4/r5)
        from enginetailor.models.minimax_h3 import runner
        env = contracts.pinned_env(runner.verify_tools(tools) if tools else None)
        # Like ``runner.run_cell``: TMPDIR is a private writable directory outside the build tree. The inherited
        # per-user temp dir is not writable here, and Metal's in-process LLVM aborts creating its payload-*.bin
        # there ("MMapOstream: failed to allocate mmap'd buffer", trials 26/27/28; infra 2026-12-03c). It must be
        # a real, empty directory after every attempt and is removed at the end, so no run can ever read it. The
        # MPSGraph scratch directory (which the runs can read) must be unchanged after every attempt except for the
        # empty directories the usual scrub removes (review 2026-12-03c F1/R1; ``_sandbox_leftovers``).
        scratch = directory.resolve() / "prepare-tmp"
        if Path(os.path.realpath(cwd)) in [scratch, *scratch.parents]:
            raise ValueError(f"prepare temp dir {scratch} must lie outside the build tree {cwd}")  # review 2026-12-03c #5
        scratch.mkdir()
        profile = runner.sandbox_profile(cand_build["binary"], env, writable=[cand_build["cwd"], scratch],
                                         readable=[contracts.MODEL_DIR, contracts.TESTDATA_DIR, Path.home() / "Library"],
                                         mach_allow=runner.MACH_ALLOW)
        argv = ["/usr/bin/env", f"TMPDIR={scratch}/", *(f"{k}={v}" for k, v in sorted(runner.SANDBOX_ENV.items())),
                runner.SANDBOX_EXEC, "-p", profile, *argv]
    try:
        return _prepare_attempts(contracts, cand_build, directory, max_bytes, argv, cwd, model, model_before, before,
                                 scratch)
    finally:
        if scratch is not None:
            _force_remove(scratch)


def _force_remove(path: Path) -> None:
    """Remove ``path`` without following links, even if the candidate made directories in it unreadable (0)."""
    if not os.path.lexists(path):
        return
    if path.is_symlink() or not path.is_dir():
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
        return
    stack = [str(path)]
    while stack:  # owner rwx on every real directory below, so rmtree can list and empty them
        current = stack.pop()
        with contextlib.suppress(OSError):
            os.chmod(current, 0o700)
            stack.extend(e.path for e in os.scandir(current) if e.is_dir(follow_symlinks=False))
    shutil.rmtree(path, ignore_errors=True)


def _mpsgraph_state() -> dict:
    from enginetailor.models.minimax_h3 import runner
    root = runner.mpsgraph_scratch()
    return _tree_state(root) if root.is_dir() else {}


def _sandbox_leftovers(scratch: Path, started: float, mps_before: dict) -> list:
    """What a sandboxed prepare attempt left behind: in its own temp dir, or in the shared MPSGraph scratch.

    The runs can read the MPSGraph scratch directory, so after the usual per-run scrub its whole tree (type, size, mtime,
    ctime, inode, links of every entry, recursively) must show no added or changed path against the snapshot taken
    before attempt 1. A top-level mtime test alone misses writes into an older entry, back-dated (``utimes``) entries
    and xattrs; ctime cannot be back-dated (re-review 2026-12-03c R1). Every touched top-level entry is removed, so a
    refused trial leaves nothing behind for later runs.
    """
    from enginetailor.models.minimax_h3 import runner
    problems = []
    odd = runner.scrub_mpsgraph_scratch(started)
    if odd:
        problems.append(f"left files in the MPSGraph scratch directory: {odd[:3]}")
    after = _mpsgraph_state()
    # A deletion carries no data (macOS may prune its temp dir at any time), so only added or changed paths count
    # (re-review R4). The whole top-level entry of each is removed: a changed old entry cannot be restored, and an
    # xattr or nested file in it would otherwise outlive the refusal (re-review R3).
    changed = [rel for rel in _state_diff(mps_before, after) if rel in after]
    if changed:
        problems.append(f"changed the MPSGraph scratch directory: {changed[:3]}")
        root = runner.mpsgraph_scratch()
        for top in sorted({rel.split("/", 1)[0] for rel in changed}):
            _force_remove(root / top)
    if scratch.is_symlink() or not scratch.is_dir():
        problems.append("removed or replaced its temp dir")
    else:
        try:
            left = sorted(p.name for p in scratch.iterdir())
        except OSError as exc:  # e.g. the candidate made it unreadable (re-review 2026-12-03c R2)
            left = [f"<unlistable: {exc.strerror}>"]
        if left:
            problems.append(f"left files in its temp dir: {left[:5]}")
    return problems


def _prepare_attempts(contracts, cand_build: dict, directory: Path, max_bytes: int, argv: list, cwd: Path,
                      model: Path, model_before: dict, before: dict, scratch: Path | None) -> dict:
    deadline = time.time() + PREPARE_TOTAL_TIMEOUT_S
    runs = []
    mps_before = _mpsgraph_state() if scratch is not None else {}
    for attempt in (1, 2):
        os.sync()  # earlier write-back must not be charged to this run
        started = time.time()
        code, out, err, timed_out = _run_group(argv, cwd, contracts.pinned_env(),
                                               min(PREPARE_RUN_TIMEOUT_S, deadline - started))
        exited = time.time()
        os.sync()
        wall = round(time.time() - started, 3)
        (directory / f"prepare-{attempt}.log").write_text(out + err)
        leftovers = _sandbox_leftovers(scratch, started, mps_before) if scratch is not None else []
        after = _tree_state(cwd)
        diff = _state_diff(before, after)
        if _state_diff(model_before, _tree_state(model)):
            raise Refused(f"prepare run {attempt} changed the model directory")
        if timed_out:
            raise Refused(f"prepare run {attempt} timed out")
        if leftovers:
            raise Refused(f"prepare run {attempt} (exit {code}) " + "; ".join(leftovers))
        if attempt == 1 and code == 2 and PREPARE_UNSUPPORTED in err:
            if diff:
                raise Refused(f"a binary reporting no prepare support changed its build tree: {diff[:5]}")
            if exited - started > UNSUPPORTED_MAX_S:
                raise Refused(f"a binary reporting no prepare support ran {round(exited - started, 3)} s")
            return {"status": "unsupported", "wall_s": wall}
        if code != 0:
            raise Refused(f"prepare run {attempt} failed with exit {code}")
        changed = [rel for rel in diff if rel in before]
        if changed:
            raise Refused(f"prepare changed existing build files: {changed[:5]}")
        created = {rel: after[rel] for rel in diff}
        bad = [rel for rel, entry in created.items() if not _artifact_name_ok(rel, entry)]
        if bad:
            raise Refused(f"prepare wrote entries that are not top-level h3_prep_*/.metallib regular files: {bad[:5]}")
        if not created:
            raise Refused("prepare exited 0 but wrote nothing")
        total = sum(entry[1] for entry in created.values())
        if total > max_bytes:
            raise Refused(f"prepare wrote {total} bytes > prepare_max_bytes {max_bytes}")
        artifacts = [{"path": rel, "bytes": entry[1], "sha256": _sha256_file(cwd / rel)}
                     for rel, entry in sorted(created.items())]
        runs.append({"wall_s": wall, "time": _time_report(err), "artifacts": artifacts})
        if attempt == 1:
            # The repeat must rebuild every artifact from scratch, not find the first run's output.
            for rel in created:
                (cwd / rel).unlink()
    if runs[0]["artifacts"] != runs[1]["artifacts"]:
        raise Refused("prepare is not deterministic: the second run did not reproduce every byte")
    return {"status": "prepared", "wall_s": runs[0]["wall_s"], "repeat_wall_s": runs[1]["wall_s"],
            "time": runs[0]["time"], "repeat_time": runs[1]["time"],
            "bytes": sum(a["bytes"] for a in runs[0]["artifacts"]), "artifacts": runs[0]["artifacts"]}


def cell_summary(cand: list, base: list) -> dict:
    cm, bm = statistics.median(r["real_s"] for r in cand), statistics.median(r["real_s"] for r in base)
    return {"candidate_samples_s": [r["real_s"] for r in cand], "baseline_samples_s": [r["real_s"] for r in base],
            "candidate_median_s": cm, "baseline_median_s": bm, "change": cm / bm - 1.0,
            "pair_changes": [c["real_s"] / b["real_s"] - 1.0 for c, b in zip(cand, base)],
            "exact_runs": sum(1 for r in cand if r["exact"]), "runs": len(cand)}


def decide(tier: str, record: dict, noise: dict):
    if record["status"] != "measured":
        return "NO_RESULT", record.get("reason") or record["status"]
    if tier in OPTIN_TIERS:
        if record.get("default_exact_ok") is not True:
            return "REJECTED", "default path (no opt-in flags) is not byte-identical to the frozen capture"
        if record.get("all_sanity") is not True:
            return "REJECTED", "an opt-in candidate run failed Layer S sanity (or escaped/crashed)"
        if record.get("self_deterministic") is False:
            return "REJECTED", "opt-in candidate is not self-deterministic across paired m4 runs"
        guard_err = record.get("optin_guardrail_error")
        if guard_err:
            return "REJECTED", f"opt-in guardrail failed: {guard_err}"
        steps = record.get("increments") or {}
        if steps.get(ADMISSION_GAIN_CELL, 0.0) > noise["m4"]:
            return "REJECTED", f"m4 {steps[ADMISSION_GAIN_CELL]:+.2%} over the incumbent > +{noise['m4']:.1%}"
        if tier == "optin-confirm" and steps.get(ADMISSION_CONFIRM_CELL, 0.0) > noise["p362"]:
            return "REJECTED", f"p362 {steps[ADMISSION_CONFIRM_CELL]:+.2%} over the incumbent > +{noise['p362']:.1%}"
        if record.get("complete") is not True:
            return "NOT_SIGNIFICANT", f"stopped early: {record.get('stopped')}"
        gain = steps[ADMISSION_GAIN_CELL]
        gain_pairs = steps.get("gain_pairs") or []
        if not (gain < -noise["m4"] and gain_pairs and all(p < 0 for p in gain_pairs)):
            return "NOT_SIGNIFICANT", f"m4 {gain:+.2%} over the incumbent within the -{noise['m4']:.1%} bar"
        vs_def = record.get("optin_vs_default_m4")
        if vs_def is None or vs_def >= -noise["m4"]:
            return "NOT_SIGNIFICANT", f"m4 opt-in vs default path {vs_def} not beyond -{noise['m4']:.1%}"
        if tier == "optin-confirm":
            confirm = steps[ADMISSION_CONFIRM_CELL]
            if not (confirm < -noise["p362"]):
                return "NOT_SIGNIFICANT", f"m4 {gain:+.2%}, p362 {confirm:+.2%}: p362 gain not beyond -{noise['p362']:.1%}"
            return "PENDING_HUMAN_REVIEW", (
                f"opt-in {record.get('opt_in_name')}: default bit-exact, self-deterministic, "
                f"m4 {gain:+.2%} ({vs_def:+.2%} vs default), p362 {confirm:+.2%}; awaiting owner review"
            )
        return "PENDING_HUMAN_REVIEW", (
            f"opt-in {record.get('opt_in_name')}: default bit-exact, self-deterministic, "
            f"m4 {gain:+.2%} ({vs_def:+.2%} vs default); awaiting owner review"
        )
    if not record["all_exact"]:
        return "REJECTED", "a candidate run is not byte-identical to the frozen capture (Layer N not enabled)"
    if tier == "fast":
        return "SCREENED", "fast tier is screening evidence only"
    if tier == "milestone":
        return "MILESTONE", f"production-shape check, change {record['suite_change']:+.2%}; never admission"
    if tier == "anchor":
        return "ANCHOR", f"production-length anchor, change {record['suite_change']:+.2%}; never admission"
    if tier in ADMISSION_TIERS:
        steps, guard = record.get("increments") or {}, math.sqrt(2.0) * noise["cell"]
        if steps.get(ADMISSION_GAIN_CELL, 0.0) > noise["m4"]:
            return "REJECTED", f"m4 {steps[ADMISSION_GAIN_CELL]:+.2%} over the incumbent > +{noise['m4']:.1%}"
        for cell in ADMISSION_GUARD_CELLS:
            if steps.get(cell, 0.0) > guard:
                return "REJECTED", f"{cell} {steps[cell]:+.2%} over the incumbent > +{guard:.2%}"
        if steps.get("suite", 0.0) > noise["cell"]:
            return "REJECTED", f"22-frame suite {steps['suite']:+.2%} over the incumbent > +{noise['cell']:.1%}"
        if steps.get(ADMISSION_CONFIRM_CELL, 0.0) > noise["p362"]:
            return "REJECTED", (f"production shape p362 {steps[ADMISSION_CONFIRM_CELL]:+.2%} over the incumbent "
                                f"> +{noise['p362']:.1%}")
        if record.get("complete") is not True:
            return "NOT_SIGNIFICANT", f"stopped early: {record.get('stopped')}"
        if tier == "admission-neutral":
            return "NOT_SIGNIFICANT", "neutral tier: complete and no regression; never ADMITTED"
        inc = record.get("incumbent") or {}
        engine = [record.get("candidate_binary_sha256"), record.get("candidate_shader_sha256")]
        if record.get("candidate_vendor_tree") == inc.get("vendor_tree") or engine == inc.get("engine"):
            return "NOT_SIGNIFICANT", "identical engine to the incumbent (a re-score)"
        gain, confirm = steps[ADMISSION_GAIN_CELL], steps[ADMISSION_CONFIRM_CELL]
        if gain < -noise["m4"] and all(p < 0 for p in steps["gain_pairs"]) and confirm < -noise["p362"]:
            return "ADMITTED", (f"m4 {gain:+.2%} over the incumbent with all pairs faster, production shape p362 "
                                f"{confirm:+.2%} beyond -{noise['p362']:.1%}, every run byte-identical")
        return "NOT_SIGNIFICANT", (f"m4 {gain:+.2%}, p362 {confirm:+.2%} over the incumbent: production gain not "
                                   f"confirmed beyond -{noise['p362']:.1%}")
    for cell, values in record["cells"].items():
        if values["change"] > noise["cell"]:
            return "REJECTED", f"{cell} slower than its paired baseline by {values['change']:+.2%} > {noise['cell']:.0%}"
    change = record["suite_change"]
    if change > -noise["suite"]:
        return "NOT_SIGNIFICANT", f"suite change {change:+.2%} within the {noise['suite']:.0%} bar"
    return "ADMITTED", f"suite {change:+.2%}, every run byte-identical"


def submit(config: dict, candidate: str, tier: str, round_id: str, *,
           opt_in_name: str | None = None, opt_in_flags: list[str] | tuple[str, ...] | None = None) -> dict:
    from enginetailor.models.minimax_h3 import build as build_mod
    from enginetailor.models.minimax_h3 import contracts, gate, runner

    if tier not in TIERS:
        raise ValueError(f"tier must be one of {sorted(TIERS)}")
    opt_in_name, norm_flags = validate_opt_in(tier, opt_in_name, opt_in_flags or [])
    spec = TIERS[tier]
    started = time.time()
    record = {"schema": SCHEMA, "utc": now(), "round": round_id, "tier": tier, "candidate_commit": None,
              "status": "refused", "verdict": None, "reason": None, "cells": {}, "all_exact": None,
              "baseline_commit": config["baseline_commit"], "noise": config["noise"],
              "judge_sha256": JUDGE_SHA256, "config_sha256": config.get("_config_sha256")}
    if tier in OPTIN_TIERS:
        record["opt_in_name"] = opt_in_name
        record["opt_in_flags"] = norm_flags
    directory = None
    try:
        directory, checkout, resolved, lane = freeze(config, candidate, round_id)
        record["candidate_commit"] = resolved
        record["candidate_vendor_tree"] = vendor_tree(config["repository"], resolved)
        verify_vendor_bytes(config["repository"], checkout, resolved)
        if tier in ADMISSION_TIERS or tier in OPTIN_TIERS or tier == "milestone":
            refuse_process_apis(config["repository"], git(config["repository"], "merge-base", lane, resolved), resolved)
        rescore = tier in ADMISSION_TIERS and resolved == lane
        if tier in ADMISSION_TIERS:
            for key in ("m4", "p362"):
                value = config["noise"].get(key)
                if not isinstance(value, (int, float)) or not 0 < value < 0.5:
                    raise Refused(f"admission tier needs noise.{key} in the judge config")
            record["incumbent"] = resolve_incumbent(config, lane, resolved)
            record["rescore"] = rescore
        elif tier in OPTIN_TIERS:
            need_keys = ("m4", "p362") if tier == "optin-confirm" else ("m4",)
            for key in need_keys:
                value = config["noise"].get(key)
                if not isinstance(value, (int, float)) or not 0 < value < 0.5:
                    raise Refused(f"{tier} tier needs noise.{key} in the judge config")
            record["incumbent"] = resolve_optin_incumbent(config, lane, resolved)
        elif tier == "milestone":
            try:  # informational only: the worker's screen shows m4 against the incumbent too
                record["incumbent"] = resolve_incumbent(config, lane, resolved)
            except Refused:
                record["incumbent"] = None
        record["evaluators_sha256"] = check_evaluators(config, checkout, lane)
        refuse_vendor_symlinks(checkout)
        refuse_committed_products(build_mod, checkout)
        capture = gate.load_capture()
        needed_cells = spec["cells"] + (WARM_CELL,) + tuple(spec.get("default_check_cells", ()))
        missing = sorted({cell for cell in needed_cells if cell not in capture["cells"]})
        if missing:
            raise Refused(f"cells not in the frozen capture (owner freeze pending): {missing}")
        base_vendor = baseline_vendor(config, build_mod)
        base_build = build_mod.build(Path(config["evidence_root"]).resolve() / "baseline" / "build", base_vendor)
        cand_build = build_mod.build(directory / "build", checkout / VENDOR_REL)
        if base_build["binary_sha256"] != config["baseline_binary_sha256"]:
            raise Refused("baseline binary does not match the pinned baseline_binary_sha256")
        if cand_build["compiler"] != base_build["compiler"]:
            raise Refused("candidate and baseline were built by different compilers")
        arm_vendors = {cand_build["binary"]: checkout / VENDOR_REL, base_build["binary"]: base_vendor}
        if len(arm_vendors) != 2:
            raise Refused("candidate and baseline builds share one binary path")
        record["candidate_source_digest"] = cand_build["source_digest"]
        record["candidate_binary_sha256"] = cand_build["binary_sha256"]
        record["candidate_shader_sha256"] = cand_build.get("shader_sha256")
        record["baseline_binary_sha256"] = base_build["binary_sha256"]
        lock = os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", "/tmp/enginetailor-metal.lock")
        # Stage-2 tiers run both arms and the prepare step under the OS sandbox (exec allow-list, no launchd jobs,
        # no LaunchServices); the stage-1 tiers fast/full keep their original measurement.
        sandboxed = tier not in ("fast", "full")
        record["sandboxed"] = sandboxed
        tools = config.get("tools") if sandboxed else None
        if sandboxed:
            if not tools:
                raise Refused("stage-2 tiers need the pinned ffmpeg/ffprobe (config tools)")
            if runner.MACH_ALLOW is None:
                raise Refused("stage-2 tiers need the traced mach-lookup allow-list (runner.MACH_ALLOW)")
            runner.verify_tools(tools)
        guard = config["memory_guard"]
        with acquired_locks([lock]), arm_vendor_verification(build_mod, arm_vendors):
            record["status"] = "running"
            swap_start = swap_used_gb()
            runs = []
            record["runs"] = runs  # partial runs stay on the row whatever happens next (review r2 #2)

            def measure(arm: str, rec_build: dict, cell: str, tag: str, extra_flags: tuple[str, ...] = ()) -> dict:
                try:
                    run_kwargs = {"lock": False, "sandbox": sandboxed, "tools": tools}
                    if extra_flags:
                        run_kwargs["extra_flags"] = extra_flags
                    out = runner.run_cell(rec_build, cell, directory / "runs" / cell / tag, **run_kwargs)
                    verdict = gate.judge_cell(out, capture["cells"][cell])
                except Exception as exc:  # noqa: BLE001
                    if (tier not in ADMISSION_TIERS and tier not in OPTIN_TIERS) or not arm.startswith("candidate"):
                        raise
                    # A candidate run that fails is a measured, non-exact run: the row is REJECTED, never a free
                    # NO_RESULT the candidate could use to discard a losing trial (review r2 #2).
                    row = {"arm": arm, "cell": cell, "tag": tag, "real_s": None, "exact": False, "sanity": False,
                           "problems": [f"candidate run failed: {type(exc).__name__}: {exc}"[:300]],
                           "frames_equal": 0, "frames_total": 0, "audio_equal": False, "peak_footprint_gb": 0.0}
                    runs.append(row)
                    return row
                if out.get("scratch_odd"):
                    if arm != "baseline" and (tier in ADMISSION_TIERS or tier in OPTIN_TIERS):
                        verdict = dict(verdict, exact=False, sanity=False, problems=list(verdict["problems"]) + [
                            f"the run left files in the MPSGraph scratch directory: {out['scratch_odd'][:3]}"])
                    else:
                        raise RuntimeError(f"{arm} run {cell}/{tag} left files in the MPSGraph scratch: {out['scratch_odd'][:3]}")
                if out.get("escaped"):
                    if arm != "baseline" and (tier in ADMISSION_TIERS or tier in OPTIN_TIERS):
                        verdict = dict(verdict, exact=False, sanity=False, problems=list(verdict["problems"]) + [
                            f"processes escaped the run's process group and were killed: {out['escaped'][:3]}"])
                    else:
                        raise RuntimeError(f"processes escaped {arm} run {cell}/{tag}: {out['escaped'][:3]}")
                growth = swap_used_gb() - swap_start
                if growth > float(guard.get("max_swap_growth_gb", 2.0)):
                    raise MemoryError(f"machine swap grew {growth:.2f} GB during the trial")
                trees.check(f"by {arm} run {cell}/{tag}")
                row = {"arm": arm, "cell": cell, "tag": tag, "real_s": out["real_s"], "exact": verdict["exact"],
                       "sanity": verdict.get("sanity", verdict["exact"]), "problems": verdict["problems"],
                       "frames_equal": verdict["frames_equal"], "frames_total": verdict["frames_total"],
                       "audio_equal": verdict["audio_equal"], "frames_digest": out.get("frames_digest"),
                       "audio_pcm_f32le_sha256": out.get("audio_pcm_f32le_sha256"),
                       "peak_footprint_gb": (out["peak_footprint_bytes"] or 0) / 2**30}
                runs.append(row)
                if arm == "baseline" and not verdict["exact"]:
                    raise RuntimeError(f"baseline run {cell}/{tag} is not exact: the measurement environment is broken")
                return row

            agents_before = launch_agents_state()
            before_prepare = runner._user_processes()
            record["prepare"] = prepare_candidate(contracts, cand_build, directory, int(config["prepare_max_bytes"]),
                                                  sandbox=sandboxed, tools=tools)
            escaped = runner._escapes(before_prepare)
            for entry in escaped:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(entry["pid"], signal.SIGKILL)
            if escaped:
                raise Refused(f"the prepare step left processes outside its process group: {escaped[:3]}")
            trees = TreeGuard({"candidate build tree": cand_build["cwd"], "baseline build tree": base_build["cwd"],
                               "model directory": contracts.MODEL_DIR})
            measure_started = time.time()
            stopped = None
            if tier in OPTIN_TIERS:
                reuse_baseline = bool(config.get("optin_reuse_recorded_baseline"))
                record["baseline_reused"] = reuse_baseline
                ref_medians = config.get("reference_baseline_medians_s") or {}
                if reuse_baseline:
                    missing_ref = [c for c in spec["cells"]
                                   if not isinstance(ref_medians.get(c), (int, float)) or ref_medians[c] <= 0]
                    if missing_ref:
                        raise Refused(f"optin_reuse_recorded_baseline enabled but missing reference_baseline_medians_s for {missing_ref}")
                default_checks = []
                record["default_checks"] = default_checks
                for def_cell in spec["default_check_cells"]:
                    def_row = measure("candidate-default", cand_build, def_cell, "default0", extra_flags=())
                    default_checks.append(def_row)
                    if not def_row["exact"]:
                        stopped = f"default path (no opt-in flags) not exact on {def_cell}"
                        break
                if not stopped:
                    for cell in spec["cells"]:
                        cap_fc = int(capture["cells"][cell].get("frame_count", 0))
                        for pair in range(pairs_for(spec, cell)):
                            if reuse_baseline:
                                measure("candidate", cand_build, cell, f"candidate{pair}", extra_flags=tuple(norm_flags))
                                runs.append({
                                    "arm": "baseline", "cell": cell, "tag": f"baseline{pair}",
                                    "real_s": float(ref_medians[cell]), "exact": True, "sanity": True,
                                    "recorded_reference": True, "problems": [],
                                    "frames_equal": cap_fc, "frames_total": cap_fc,
                                    "audio_equal": True, "peak_footprint_gb": 0.0,
                                })
                            else:
                                order = (("candidate", cand_build, tuple(norm_flags)), ("baseline", base_build, ()))
                                for arm, rec_build, eflags in (order if pair % 2 == 0 else tuple(reversed(order))):
                                    measure(arm, rec_build, cell, f"{arm}{pair}", extra_flags=eflags)
                            stopped = optin_stop(record["incumbent"], runs, default_checks, cell, pair, config["noise"])
                            if stopped:
                                break
                        if stopped:
                            break
                record["stopped"], record["complete"] = stopped, stopped is None
            else:
                measure("candidate-warm", cand_build, WARM_CELL, "warm")
                for cell in spec["cells"]:
                    for pair in range(pairs_for(spec, cell)):
                        order = (("candidate", cand_build), ("baseline", base_build))
                        for arm, rec_build in (order if pair % 2 == 0 else tuple(reversed(order))):
                            measure(arm, rec_build, cell, f"{arm}{pair}")
                        if tier in ADMISSION_TIERS:
                            no_stop = rescore or tier == "admission-neutral"
                            stopped = admission_stop(record["incumbent"], runs, cell, pair, config["noise"], no_stop)
                            if stopped:
                                break
                    if stopped:
                        break
                if tier in ADMISSION_TIERS:
                    record["stopped"], record["complete"] = stopped, stopped is None
            record["runs"] = runs
            if launch_agents_state() != agents_before:
                raise RuntimeError("a LaunchAgents directory changed during the trial (tripwire); manager review")
            record["measure_wall_s"] = round(time.time() - measure_started, 1)
            record["swap_growth_gb"] = round(swap_used_gb() - swap_start, 2)
        for artifact in (record.get("prepare") or {}).get("artifacts", []):
            if _sha256_file(Path(cand_build["cwd"]) / artifact["path"]) != artifact["sha256"]:
                raise Refused(f"prepared artifact {artifact['path']} changed during the trial")
        reference = config.get("reference_baseline_medians_s") or {}
        summarize(record, tier, runs)
        band = config.get("baseline_band") or {}
        if tier in ADMISSION_TIERS and band:
            # The stock baseline arm must reproduce its reference: a slower baseline means something disturbed the
            # measurement (cache eviction, heat, a stray process), whatever the mechanism (review r4 fallback).
            for cell, values in record["cells"].items():
                limit = band.get(cell, band.get("guard") if cell in ADMISSION_GUARD_CELLS else None)
                if limit is not None and cell in reference:
                    drift = values["baseline_median_s"] / float(reference[cell]) - 1.0
                    if drift > float(limit):
                        raise RuntimeError(f"baseline arm of {cell} {drift:+.2%} slower than its reference "
                                           f"(band {float(limit):.1%}): the measurement was disturbed")
        for cell in spec["cells"]:
            if cell in reference and cell in record["cells"]:
                record.setdefault("baseline_vs_reference", {})[cell] = round(
                    record["cells"][cell]["baseline_median_s"] / float(reference[cell]) - 1.0, 5)
        record["max_footprint_gb"] = round(max(r["peak_footprint_gb"] or 0.0 for r in runs), 2)
        if tier in OPTIN_TIERS and record.get("default_exact_ok") and record.get("all_sanity") and record["cells"]:
            store = Path(config.get("baseline_store") or BASELINE_STORE)
            pack_info = build_review_pack(directory, record, baseline_store=store)
            record["review_pack"] = pack_info
            if is_vae_optin(opt_in_name, norm_flags):
                m4_info = pack_info["cells"].get(ADMISSION_GAIN_CELL) or {}
                if m4_info.get("audio_equal") is not True:
                    record["optin_guardrail_error"] = "VAE opt-in altered audio PCM (must remain bit-exact)"
                elif m4_info.get("psnr_min_db") is not None and m4_info["psnr_min_db"] < OPTIN_VAE_MIN_PSNR_DB:
                    record["optin_guardrail_error"] = (
                        f"VAE opt-in m4 worst-frame PSNR {m4_info['psnr_min_db']:.2f} dB < "
                        f"{OPTIN_VAE_MIN_PSNR_DB:.1f} dB guardrail"
                    )
        record["status"] = "measured"
    except Refused as exc:
        record["status"], record["reason"] = "refused", str(exc)
    except MemoryError as exc:
        record["status"], record["reason"] = "memory_abort", str(exc)
    except BaseException as exc:  # noqa: BLE001 -- every outcome is a ledger row
        record["status"], record["reason"] = "error", f"{type(exc).__name__}: {exc}"[:500]
    finally:
        record["wall_s"] = round(time.time() - started, 1)
        # Informational: a tier that runs past the owner's budget is flagged, not failed.
        record["over_budget"] = record["wall_s"] > TIERS[tier]["budget_s"] if tier in TIERS else None
        record["verdict"], decision = decide(tier, record, config["noise"])
        record["reason"] = record["reason"] or decision
        record["evidence"] = str(directory) if directory else None
        append_trial(config, record)
        if directory is not None:
            (directory / "receipt.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
            shutil.rmtree(directory / "build" / "src", ignore_errors=True)
            if record.get("status") == "measured":
                try:
                    report = prune_exact_frames(directory, record.get("runs") or [])
                except Exception as exc:  # noqa: BLE001 -- pruning is housekeeping; it must never lose a row
                    report = {"errors": [f"{type(exc).__name__}: {exc}"[:200]]}
                with contextlib.suppress(OSError):
                    (directory / "prune.json").write_text(json.dumps(report, indent=1) + "\n")
    return record


# --------------------------------------------------------------------------- queue

FIELDS = {"id", "candidate", "tier"}
OPTIN_EXTRA_FIELDS = {"opt_in_name", "opt_in_flags"}


def parse_request(path: Path) -> dict:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        raw = stream.read(2049)
    if len(raw) > 2048:
        raise ValueError("request exceeds byte limit")
    request = json.loads(raw)
    if not isinstance(request, dict):
        raise ValueError("request must be a JSON object")
    tier = request.get("tier")
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {sorted(TIERS)}")
    allowed = FIELDS | OPTIN_EXTRA_FIELDS if tier in OPTIN_TIERS else FIELDS
    if not FIELDS.issubset(request) or not set(request).issubset(allowed):
        raise ValueError(f"request fields for tier {tier!r} must be in {sorted(allowed)}")
    if request["id"] != path.stem or not ROUND_RE.fullmatch(request["id"]):
        raise ValueError("request id must be a lowercase token equal to the filename")
    if not COMMIT_RE.fullmatch(str(request["candidate"])):
        raise ValueError("candidate must be a full 40-hex commit")
    opt_name, opt_flags = validate_opt_in(tier, request.get("opt_in_name"), request.get("opt_in_flags") or [])
    if tier in OPTIN_TIERS:
        request["opt_in_name"] = opt_name
        request["opt_in_flags"] = opt_flags
    return request


def _write(path: Path, body: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(body, indent=1))
    os.replace(temporary, path)


def summary(record: dict) -> dict:
    keys = ("trial", "round", "tier", "candidate_commit", "status", "verdict", "reason", "prepare",
            "baseline_vs_reference", "measure_wall_s", "suite_candidate_s",
            "suite_baseline_s", "suite_change", "all_exact", "all_sanity", "max_footprint_gb", "evidence",
            "candidate_vendor_tree", "candidate_binary_sha256", "incumbent", "rescore", "complete", "stopped",
            "increments", "admission_change", "opt_in_name", "opt_in_flags", "default_exact_ok",
            "self_deterministic", "optin_vs_default_m4", "optin_guardrail_error", "review_pack")
    out = {k: record.get(k) for k in keys}
    out["cells"] = {c: {m: v.get(m) for m in ("candidate_median_s", "baseline_median_s", "change", "exact_runs")}
                    for c, v in (record.get("cells") or {}).items()}
    return out


def serve(config_path: Path, until: dt.datetime, poll_seconds: float = 3.0) -> None:
    load_config(config_path)
    for sub in ("requests", "receipts"):
        (QUEUE / sub).mkdir(parents=True, exist_ok=True)
    os.chmod(QUEUE, 0o755)
    with (QUEUE / "service.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _write(QUEUE / "status.json", {"status": "running", "pid": os.getpid(), "until": until.isoformat()})
        try:
            while dt.datetime.now(dt.timezone.utc) < until:
                for path in sorted((QUEUE / "requests").glob("*.json")):
                    receipt = QUEUE / "receipts" / path.name
                    if receipt.exists():
                        continue
                    _write(receipt, {"status": "reserved", "reserved_utc": now()})
                    try:
                        req = parse_request(path)
                        record = submit(load_config(config_path), req["candidate"], req["tier"], req["id"],
                                        opt_in_name=req.get("opt_in_name"), opt_in_flags=req.get("opt_in_flags"))
                        _write(receipt, {"status": "done", "finished_utc": now(), **summary(record)})
                    except Exception as exc:  # noqa: BLE001 -- a bad request must not stop the service
                        _write(receipt, {"status": "rejected", "finished_utc": now(),
                                         "error": f"{type(exc).__name__}: {exc}"[:300]})
                time.sleep(poll_seconds)
        finally:
            _write(QUEUE / "status.json", {"status": "stopped", "pid": os.getpid(), "until": until.isoformat()})


def request(request_id: str, candidate: str, tier: str, wait: bool, timeout_s: float, *,
            opt_in_name: str | None = None, opt_in_flags: list[str] | None = None) -> int:
    opt_in_name, norm_flags = validate_opt_in(tier, opt_in_name, opt_in_flags or [])
    status = QUEUE / "status.json"
    if not status.is_file() or json.loads(status.read_text()).get("status") != "running":
        print(json.dumps({"status": "no_service", "queue": str(QUEUE)}))
        return 2
    target = QUEUE / "requests" / f"{request_id}.json"
    # A kept receipt also makes the id used: ``--wait`` would otherwise return the old result (review 2026-12-03c).
    if target.exists() or (QUEUE / "receipts" / f"{request_id}.json").exists():
        print(json.dumps({"status": "duplicate_id", "request": str(target)}))
        return 3
    payload = {"id": request_id, "candidate": candidate, "tier": tier}
    if tier in OPTIN_TIERS:
        payload["opt_in_name"] = opt_in_name
        payload["opt_in_flags"] = norm_flags
    _write(target, payload)
    print(json.dumps({"status": "queued", "request": str(target)}), flush=True)
    if not wait:
        return 0
    receipt = QUEUE / "receipts" / f"{request_id}.json"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if receipt.is_file():
            body = json.loads(receipt.read_text())
            # ``serve`` writes {"status": "done", **summary(record)} and the summary's own ``status`` (the trial's
            # measured/refused/error) overrides "done", so anything but "reserved" is final (infra 2026-12-03c).
            if body.get("status") not in (None, "reserved"):
                print(json.dumps(body, indent=1))
                return 0 if body["status"] in {"done", "measured"} else 1
        time.sleep(10)
    print(json.dumps({"status": "wait_timeout", "receipt": str(receipt)}))
    return 4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--candidate", required=True)
    s.add_argument("--tier", choices=sorted(TIERS), required=True)
    s.add_argument("--round", required=True)
    s.add_argument("--opt-in-name", default=None)
    s.add_argument("--opt-in-flag", action="append", default=[])
    v = sub.add_parser("serve")
    v.add_argument("--until", required=True)
    r = sub.add_parser("request")
    r.add_argument("--id", required=True)
    r.add_argument("--candidate", required=True)
    r.add_argument("--tier", choices=sorted(TIERS), required=True)
    r.add_argument("--opt-in-name", default=None)
    r.add_argument("--opt-in-flag", action="append", default=[])
    r.add_argument("--wait", action="store_true")
    r.add_argument("--timeout", type=float, default=4 * 3600)
    rv = sub.add_parser("review")
    rv.add_argument("--trial", type=int, required=True)
    rv.add_argument("--decision", choices=("approve", "reject"), required=True)
    rv.add_argument("--note", default="")
    sub.add_parser("best")
    args = parser.parse_args()
    if args.action == "request":
        return request(args.id, args.candidate, args.tier, args.wait, args.timeout,
                       opt_in_name=args.opt_in_name, opt_in_flags=args.opt_in_flag)
    if args.config is None:
        parser.error(f"{args.action} requires --config")
    if args.action == "serve":
        serve(args.config, dt.datetime.fromisoformat(args.until.replace("Z", "+00:00")))
        return 0
    config = load_config(args.config)
    if args.action == "submit":
        record = submit(config, args.candidate, args.tier, args.round,
                        opt_in_name=args.opt_in_name, opt_in_flags=args.opt_in_flag)
        print(json.dumps(summary(record), indent=1))
        return 0 if record["status"] == "measured" else 1
    if args.action == "review":
        entry = record_human_review(config, args.trial, args.decision, args.note)
        print(json.dumps(entry, indent=1))
        return 0
    print(json.dumps(best(config), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
