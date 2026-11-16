#!/usr/bin/env python3
"""Jev / M4 `gated_delta` unit-price probe (round 95, issue #461).

Question
--------
Rounds 89/92 priced the GDN recurrence at **3.91 ms per unit** (18 GDN layers x
2 wavefront chunks = 36 units/request, 98.2 lane ms) and then excluded it from
the C3 ledger because it had **no measured floor**.  This probe measures that
floor with a reuse-first candidate: `mlx_vlm 0.7.11` already ships
`gated_delta_chunked`, a parallel chunked scan used on backends without a fused
kernel.  On Metal the production path (`gated_delta_update(use_kernel=True)`)
chooses `gated_delta_kernel`, whose packed kernel (`gated_delta_step_packed_btree`)
loops sequentially over T.

The probe times both implementations on the exact wavefront chunk shape
(B=1, T=1393, Hk=Hv=16, Dk=Dv=128; q/k/v fp16, g fp32, beta fp16, state fp32),
on synthetic tensors.  The op has no data-dependent branches; timing is
shape/dtype-bound.  It also reports the numerical delta and validates the
chunked path against the sequential ops reference at a short T.

Pre-registration
----------------
The decision rule lives in `runs/round95-gated-delta-price-20261117/META.md`,
was committed and pushed **before** the device run, and is implemented by
`price()` below.  This probe does not load the model, does not create/load ANE
programs, does not run a gate or bench, and does not write source.

Usage
-----
    # static check (default; no MLX import, no device):
    python3 probe/jev_gated_delta_price.py

    # device run (requires both Metal locks and the owner's swap gate):
    python3 orchestrate/lock_run.py \
        --lock /tmp/enginetailor-metal.lock \
        --lock ~/.cache/enginetailor/metal-measure.lock -- \
      /Users/haiyan-mini/Agent4Kernel/jev-m4-env/bin/python \
        probe/jev_gated_delta_price.py --run --execute \
        --out runs/round95-gated-delta-price-20261117/receipt.json

`--execute` is required in addition to `--run` so an accidental invocation
cannot start a Metal measurement.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOCKS = (
    "/tmp/enginetailor-metal.lock",
    str(Path.home() / ".cache/enginetailor/metal-measure.lock"),
)
JEV_PY = Path(os.environ.get("JEV_PY", "/Users/haiyan-mini/Agent4Kernel/jev-m4-env/bin/python"))
SITE = Path(os.environ.get("JEV_SITE", str(JEV_PY.parent.parent / "lib/python3.12/site-packages")))

# Row 655 wavefront chunk (K=2 of T=2786), MiniCPM-OCR-Jev config.
CHUNK = 1393
HEADS = 16          # linear_num_key_heads == linear_num_value_heads
DIM = 128           # linear_key_head_dim == linear_value_head_dim
GDN_LAYERS = 18     # 24 layers, every 4th is full attention
CHUNKS = 2
UNITS = GDN_LAYERS * CHUNKS  # 36
CHUNK_SIZES = (16, 32, 64, 128)

# Ledger constants from rounds 89/90/92 (measured, not re-derived here).
A2_GATED_DELTA_MEDIAN_MS = 3.91
LANE_SCALE = 0.69732
E2E_WALL_MS = 1803.5                 # row 655 text-forward wall (#442)
A4_LANE_MS = round(0.05 * E2E_WALL_MS, 3)   # 90.175: 5% of the wall
ENABLE_MIN_LANE_MS = 30.0            # rounds 93/94 candidate screen
MARGINAL_MIN_LANE_MS = 10.0

SWAP_LIMIT_MIB = 8192.0              # owner red line restated in rounds 94/95
SWAP_RED_LINE_MIB = 8192.0
WARM, ITERS = 5, 21


# ---------------------------------------------------------------------------
# Pure helpers (no MLX; importable by the CPU tests)
# ---------------------------------------------------------------------------

def parse_swap_used_mib(text: str) -> float:
    match = re.search(r"used = ([\d.]+)([MG])", text)
    if not match:
        raise ValueError(f"cannot parse swap usage: {text!r}")
    value, unit = float(match.group(1)), match.group(2)
    return value * (1024.0 if unit == "G" else 1.0)


def swap_allows(swap_used_mib: float, swap_limit_mib: float = SWAP_LIMIT_MIB) -> bool:
    """Owner red line is absolute; a caller may lower the per-run limit only."""
    if swap_limit_mib > SWAP_RED_LINE_MIB:
        raise ValueError(
            f"swap limit {swap_limit_mib:.0f} MiB exceeds the owner red line "
            f"{SWAP_RED_LINE_MIB:.0f} MiB"
        )
    return swap_used_mib <= swap_limit_mib


def classify(saved_lane_ms: float) -> str:
    """Pre-registered verdict buckets (META.md section 3)."""
    if saved_lane_ms < MARGINAL_MIN_LANE_MS:
        return "CLOSE"
    if saved_lane_ms < ENABLE_MIN_LANE_MS:
        return "MARGINAL"
    if saved_lane_ms < A4_LANE_MS:
        return "ENABLE-CLASS"
    return "A4-CLASS"


def price(kernel_ms: float, chunked_ms: float, units: int = UNITS,
          lane_scale: float = LANE_SCALE) -> dict:
    """Turn the two unit medians into the pre-registered ledger numbers."""
    saved_unit = kernel_ms - chunked_ms
    saved_raw = units * saved_unit
    saved_lane = saved_raw * lane_scale
    return {
        "kernel_ms": kernel_ms,
        "chunked_ms": chunked_ms,
        "saved_unit_ms": saved_unit,
        "units": units,
        "saved_raw_ms": saved_raw,
        "lane_scale": lane_scale,
        "saved_lane_ms": saved_lane,
        "e2e_projection_lane_ms": saved_lane,
        "a4_lane_ms": A4_LANE_MS,
        "enable_min_lane_ms": ENABLE_MIN_LANE_MS,
        "marginal_min_lane_ms": MARGINAL_MIN_LANE_MS,
        "a2_unit_ms": A2_GATED_DELTA_MEDIAN_MS,
        "a2_units_lane_ms": A2_GATED_DELTA_MEDIAN_MS * units * lane_scale,
        "verdict": classify(saved_lane),
    }


def median(values):
    return statistics.median(values) if values else None


# ---------------------------------------------------------------------------
# Host / static checks (no device)
# ---------------------------------------------------------------------------

def sh(argv):
    return subprocess.run(argv, capture_output=True, text=True, cwd=ROOT).stdout


def host_snapshot() -> dict:
    vm = sh(["/usr/bin/vm_stat"])
    swapouts = re.search(r"Swapouts:\s+(\d+)", vm)
    thermal = re.search(r"(\d+)\s*$", sh(["/usr/bin/notifyutil", "-g", "com.apple.system.thermalpressurelevel"]))
    return {
        "epoch": time.time(),
        "swapouts": int(swapouts.group(1)) if swapouts else None,
        "swap_used_mib": parse_swap_used_mib(sh(["/usr/sbin/sysctl", "-n", "vm.swapusage"])),
        "thermal": int(thermal.group(1)) if thermal else 0,
        "load": list(os.getloadavg()),
    }


def installed_version(site: Path, dist: str) -> str | None:
    matches = sorted(site.glob(f"{dist}-*.dist-info/METADATA"))
    if not matches:
        return None
    for line in matches[-1].read_text(errors="replace").splitlines():
        if line.startswith("Version:"):
            return line.split(":", 1)[1].strip()
    return None


def check_static(swap_limit_mib: float = SWAP_LIMIT_MIB) -> dict:
    checks, errors, warnings = {}, [], []

    def check(name, condition, detail=None, fatal=True):
        checks[name] = {"ok": bool(condition)}
        if not condition:
            if detail:
                checks[name]["detail"] = detail
            (errors if fatal else warnings).append(f"{name}: {detail}")

    for label, path in (("jev_python", JEV_PY), ("site_packages", SITE),
                        ("lock_run", ROOT / "orchestrate/lock_run.py")):
        check(label, path.exists(), str(path))
    if not SITE.is_dir():
        return {"schema": "enginetailor.jev-gated-delta-price.check.v1", "checks": checks,
                "errors": errors, "warnings": warnings, "ok": False}

    check("mlx_version", installed_version(SITE, "mlx") == "0.32.4",
          f"installed {installed_version(SITE, 'mlx')}, probe requires 0.32.4")
    check("mlx_vlm_version", installed_version(SITE, "mlx_vlm") == "0.7.11",
          f"installed {installed_version(SITE, 'mlx_vlm')}, probe requires 0.7.11")

    gd = SITE / "mlx_vlm/models/qwen3_5/gated_delta.py"
    check("gated_delta_module", gd.exists(), str(gd))
    source = gd.read_text(errors="replace") if gd.exists() else ""
    for symbol in ("gated_delta_kernel", "gated_delta_chunked", "gated_delta_ops",
                   "_compute_g_beta", "_make_gated_delta_packed_kernel", "_invert_unit_lower"):
        check(f"symbol_{symbol}", f"def {symbol}" in source, f"{symbol} missing from gated_delta.py")
    check("packed_kernel_loop", "gated_delta_step_packed_btree" in source,
          "packed sequential kernel marker missing")

    status = sh(["git", "status", "--porcelain", "--untracked-files=normal"]).strip()
    check("clean_checkout", not status, "uncommitted changes; commit the probe before a measurement",
          fatal=False)
    swap = parse_swap_used_mib(sh(["/usr/sbin/sysctl", "-n", "vm.swapusage"]))
    check("swap_gate", swap_allows(swap, swap_limit_mib),
          f"swap used {swap:.0f} MiB > owner gate {swap_limit_mib:.0f} MiB (do not run this round)",
          fatal=False)
    thermal = host_snapshot()["thermal"]
    check("thermal_gate", thermal == 0, f"thermal pressure {thermal} != 0", fatal=False)

    return {
        "schema": "enginetailor.jev-gated-delta-price.check.v1",
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "ok": not errors,
        "swap_used_mib": swap,
        "swap_limit_mib": swap_limit_mib,
        "swap_red_line_mib": SWAP_RED_LINE_MIB,
        "mlx_version": installed_version(SITE, "mlx"),
        "mlx_vlm_version": installed_version(SITE, "mlx_vlm"),
        "expected_run_command": (
            "python3 orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock "
            "--lock ~/.cache/enginetailor/metal-measure.lock -- "
            f"{JEV_PY} probe/jev_gated_delta_price.py --run --execute --out <receipt.json>"
        ),
    }


# ---------------------------------------------------------------------------
# Device arms (MLX imported lazily; never executed without --run --execute)
# ---------------------------------------------------------------------------

def _locks_held() -> list[str]:
    try:
        from orchestrate.lock_run import inherited_lock_fds
    except Exception:
        return []
    fds = inherited_lock_fds(LOCKS)
    if not fds:
        return []
    identities = {}
    for path in LOCKS:
        try:
            st = Path(path).expanduser().resolve().stat()
            identities[(st.st_dev, st.st_ino)] = path
        except FileNotFoundError:
            continue
    held = []
    for fd in fds:
        try:
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) in identities:
                held.append(identities[(st.st_dev, st.st_ino)])
        except OSError:
            pass
    return sorted(set(held))


def _build_tensors(mx, gd, zeros: bool = False) -> dict:
    if zeros:
        q = mx.zeros((1, CHUNK, HEADS, DIM), dtype=mx.float16)
        k = mx.zeros((1, CHUNK, HEADS, DIM), dtype=mx.float16)
        v = mx.zeros((1, CHUNK, HEADS, DIM), dtype=mx.float16)
        g = mx.ones((1, CHUNK, HEADS), dtype=mx.float32)
        beta = mx.zeros((1, CHUNK, HEADS), dtype=mx.float16)
    else:
        mx.random.seed(461)
        # Mimic the production `_normalize_qk` (L2/RMS-normalized q and k): raw
        # normal q/k make the delta-rule recurrence unstable and overflow to
        # NaN/Inf over 1393 steps, which is a property of the synthetic data,
        # not of either implementation.  Real GDN input is normalized here.
        inv_scale = DIM ** -0.5
        eps = 1e-6 / DIM
        q = (inv_scale**2) * mx.fast.rms_norm(
            mx.random.normal((1, CHUNK, HEADS, DIM)), None, eps
        ).astype(mx.float16)
        k = inv_scale * mx.fast.rms_norm(
            mx.random.normal((1, CHUNK, HEADS, DIM)), None, eps
        ).astype(mx.float16)
        v = mx.random.normal((1, CHUNK, HEADS, DIM)).astype(mx.float16)
        a = mx.random.normal((1, CHUNK, HEADS)).astype(mx.float16)
        b = mx.random.normal((1, CHUNK, HEADS)).astype(mx.float16)
        # Production A_log = log(uniform(0,16)); keep the same family but away
        # from exact zero so the decay g stays strictly positive.
        A_log = mx.log(mx.random.uniform(0.5, 4.0, (HEADS,)))
        dt_bias = mx.ones((HEADS,), dtype=mx.float32)
        g, beta = gd._compute_g_beta(A_log, a, b, dt_bias)
    state = mx.zeros((1, HEADS, DIM, DIM), dtype=mx.float32)
    mx.eval(q, k, v, g, beta, state)
    out = {"q": q, "k": k, "v": v, "g": g, "beta": beta, "state": state}
    if not zeros:
        out.update({"a": a, "b": b, "A_log": A_log, "dt_bias": dt_bias})
    return out


def _packed_conditions(t: dict) -> dict:
    g, state = t["g"], t["state"]
    return {
        "T_gt_1": CHUNK > 1,
        "mask_is_none": True,
        "g_ndim_is_3": g.ndim == 3,
        "Dk_128": DIM == 128,
        "Dv_mod_8": (DIM % 8) == 0,
        "g_float32": "float32" in str(g.dtype),
        "state_float32": "float32" in str(state.dtype),
    }


def _make_arms(mx, gd, t: dict, diagnose: bool = False) -> dict:
    q, k, v, g, beta, state = t["q"], t["k"], t["v"], t["g"], t["beta"], t["state"]

    def kernel():
        return gd.gated_delta_kernel(q, k, v, g, beta, state, None)

    arms = {"kernel": kernel}
    for c in CHUNK_SIZES:
        arms[f"chunked_C{c}"] = (
            lambda c=c: gd.gated_delta_chunked(q, k, v, g, beta, state, None, C=c)
        )
    if diagnose:
        # Diagnostic arms only; they do not enter the pre-registered price rule.
        all_true_mask = mx.ones((CHUNK,), dtype=mx.bool_)

        def masked_kernel():
            return gd.gated_delta_kernel(q, k, v, g, beta, state, all_true_mask)

        def production_update():
            return gd.gated_delta_update(
                q, k, v, t["a"], t["b"], t["A_log"], t["dt_bias"],
                state=state, mask=None, use_kernel=True,
            )

        arms["kernel_masked"] = masked_kernel
        arms["production_update"] = production_update
    return arms


def _eval_arrays(mx, fn):
    out = fn()
    if isinstance(out, (tuple, list)):
        mx.eval(*out)
    else:
        mx.eval(out)
    mx.synchronize()
    return out


def _time_interleaved(mx, arms: dict, warm: int = WARM, iters: int = ITERS,
                      burn_seconds: float = 0.0) -> dict:
    """Warm every arm, optionally burn in, then time two reversed passes.

    Round 94 found that a single sequential pass overestimates the first arm by
    3-23% (GPU clock ramp).  Interleaving every iteration and reversing the
    second pass removes the ordering bias; `burn_seconds` keeps the GPU at its
    steady clock before the first sample (the diagnostic addendum).
    """
    names = list(arms)
    for _ in range(warm):
        for name in names:
            _eval_arrays(mx, arms[name])
    if burn_seconds > 0:
        burn_arm = arms.get("kernel", arms[names[0]])
        deadline = time.perf_counter() + burn_seconds
        while time.perf_counter() < deadline:
            _eval_arrays(mx, burn_arm)

    samples = {name: [] for name in names}
    passes = []
    for order in (names, list(reversed(names))):
        for _ in range(iters):
            for name in order:
                t0 = time.perf_counter()
                _eval_arrays(mx, arms[name])
                samples[name].append(1e3 * (time.perf_counter() - t0))
        passes.append({
            "order": [n for n in order],
            "medians_ms": {n: statistics.median(samples[n][-iters:]) for n in names},
        })
    return {"samples_ms": samples,
            "medians_ms": {n: statistics.median(v) for n, v in samples.items()},
            "passes": passes}


def _rel_metrics(mx, candidate, reference) -> dict:
    """rel-RMSE and max|delta| of candidate against reference (float32 math)."""
    d = candidate.astype(mx.float32) - reference.astype(mx.float32)
    rms = float(mx.sqrt(mx.mean(d * d)))
    denom = float(mx.sqrt(mx.mean(reference.astype(mx.float32) ** 2)))
    max_abs = float(mx.max(mx.abs(d)))
    finite = all(x == x and x not in (float("inf"), float("-inf")) for x in (rms, denom, max_abs))
    return {
        "rel_rms": (rms / denom) if (denom and finite) else None,
        "max_abs": max_abs if finite else None,
        "nonfinite": not finite,
    }


def _numerics(mx, gd, t: dict) -> dict:
    q, k, v, g, beta, state = t["q"], t["k"], t["v"], t["g"], t["beta"], t["state"]
    ref_y, ref_state = gd.gated_delta_kernel(q, k, v, g, beta, state, None)
    mx.eval(ref_y, ref_state)
    out = {"vs_kernel": {}}
    for c in CHUNK_SIZES:
        y, s = gd.gated_delta_chunked(q, k, v, g, beta, state, None, C=c)
        mx.eval(y, s)
        out["vs_kernel"][f"C{c}"] = {
            "y": _rel_metrics(mx, y, ref_y),
            "state": _rel_metrics(mx, s, ref_state),
        }
        del y, s
        gc.collect()
        mx.clear_cache()

    # Short-T equivalence against the sequential ops reference.
    n = 128
    qt, kt, vt = q[:, :n], k[:, :n], v[:, :n]
    gt, bt, st0 = g[:, :n], beta[:, :n], state
    ops_y, ops_s = gd.gated_delta_ops(qt, kt, vt, gt, bt, st0, None)
    ker_y, ker_s = gd.gated_delta_kernel(qt, kt, vt, gt, bt, st0, None)
    ch_y, ch_s = gd.gated_delta_chunked(qt, kt, vt, gt, bt, st0, None, C=64)
    mx.eval(ops_y, ops_s, ker_y, ker_s, ch_y, ch_s)
    out["t128_vs_ops"] = {
        "kernel": {"y": _rel_metrics(mx, ker_y, ops_y),
                   "state": _rel_metrics(mx, ker_s, ops_s)},
        "chunked_C64": {"y": _rel_metrics(mx, ch_y, ops_y),
                        "state": _rel_metrics(mx, ch_s, ops_s)},
    }
    return out


def _code_commit() -> str:
    return sh(["git", "rev-parse", "HEAD"]).strip()


def _json_safe(value):
    """Replace non-finite floats (NaN/Inf) with None so the receipt is valid JSON.

    A non-finite number is a failed measurement, not data; the numeric section
    already records `nonfinite` per comparison.  This guard prevents a single
    bad arm from destroying the whole receipt.
    """
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _write_receipt(path: Path, value: dict) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite an existing receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text)


def run(args) -> int:
    if not args.execute:
        raise SystemExit("--run requires --execute as an explicit second confirmation")
    held = _locks_held()
    missing = [lock for lock in LOCKS if lock not in held]
    if missing:
        raise SystemExit(
            "both Metal locks must be held by an ancestor (orchestrate.lock_run); missing: "
            + ", ".join(missing)
        )
    limit = args.swap_limit_mib
    before = host_snapshot()
    if not swap_allows(before["swap_used_mib"], limit):
        raise SystemExit(
            f"owner swap gate not met: {before['swap_used_mib']:.0f} MiB > {limit:.0f} MiB"
        )
    if before["thermal"] != 0:
        raise SystemExit(f"thermal pressure {before['thermal']} != 0; do not measure")

    import mlx.core as mx
    from mlx_vlm.models.qwen3_5 import gated_delta as gd
    mx.set_cache_limit(1 << 30)

    receipt = {
        "schema": "enginetailor.jev-gated-delta-price.v1",
        "kind": "measurement-probe / operator-price",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commit": _code_commit(),
        "row": {"id": "655", "text_tokens": 2786, "chunk": CHUNK, "chunks": CHUNKS,
                "gdn_layers": GDN_LAYERS, "units": UNITS,
                "heads": HEADS, "key_dim": DIM, "value_dim": DIM},
        "environment": {
            "python": platform.python_version(),
            "macos": platform.mac_ver()[0],
            "machine": platform.machine(),
            "mlx": installed_version(SITE, "mlx"),
            "mlx_vlm": installed_version(SITE, "mlx_vlm"),
            "swap_limit_mib": limit,
            "swap_red_line_mib": SWAP_RED_LINE_MIB,
            "lane_scale": LANE_SCALE,
            "a2_gated_delta_median_ms": A2_GATED_DELTA_MEDIAN_MS,
            "a4_lane_ms": A4_LANE_MS,
            "warm": WARM,
            "iters": ITERS,
            "chunk_sizes": list(CHUNK_SIZES),
            "diagnose": bool(getattr(args, "diagnose", False)),
            "burn_seconds": float(getattr(args, "burn_seconds", 0.0) or 0.0),
        },
        "windows": [{"arm": "preflight", **before}],
        "packed_conditions": None,
        "arms": {},
        "zeros": {},
        "numerics": {},
        "price": None,
        "decision": None,
        "void_arms": [],
        "status": "running",
    }

    tensors = _build_tensors(mx, gd, zeros=False)
    receipt["packed_conditions"] = _packed_conditions(tensors)
    if not all(receipt["packed_conditions"].values()):
        raise SystemExit(f"production path would not use the packed kernel: {receipt['packed_conditions']}")

    arms = _make_arms(mx, gd, tensors, diagnose=getattr(args, "diagnose", False))
    t0 = time.perf_counter()
    timed = _time_interleaved(
        mx, arms, burn_seconds=float(getattr(args, "burn_seconds", 0.0) or 0.0)
    )
    receipt["arms"] = {
        "seconds": time.perf_counter() - t0,
        "samples_ms": timed["samples_ms"],
        "medians_ms": timed["medians_ms"],
        "passes": timed["passes"],
    }
    if getattr(args, "diagnose", False):
        med = timed["medians_ms"]
        receipt["diagnosis"] = {
            "kernel_masked_vs_kernel": (
                med["kernel_masked"] / med["kernel"] if med.get("kernel") else None
            ),
            "production_update_vs_kernel": (
                med["production_update"] / med["kernel"] if med.get("kernel") else None
            ),
            "note": "diagnostic only; the price rule uses kernel vs chunked_*",
        }
    receipt["windows"].append({"arm": "priced", **host_snapshot()})

    # Data-independence control: zeros tensors, kernel vs chunked_C64.
    zeros = _build_tensors(mx, gd, zeros=True)
    zeros_arms = {
        "kernel": lambda: gd.gated_delta_kernel(
            zeros["q"], zeros["k"], zeros["v"], zeros["g"], zeros["beta"], zeros["state"], None),
        "chunked_C64": lambda: gd.gated_delta_chunked(
            zeros["q"], zeros["k"], zeros["v"], zeros["g"], zeros["beta"], zeros["state"], None, C=64),
    }
    zeros_timed = _time_interleaved(mx, zeros_arms, warm=2, iters=7)
    receipt["zeros"] = {"medians_ms": zeros_timed["medians_ms"]}
    receipt["windows"].append({"arm": "zeros", **host_snapshot()})
    del zeros, zeros_arms
    gc.collect()
    mx.clear_cache()

    receipt["numerics"] = _numerics(mx, gd, tensors)
    receipt["windows"].append({"arm": "numerics", **host_snapshot()})

    best_name = min((n for n in receipt["arms"]["medians_ms"] if n.startswith("chunked")),
                    key=lambda n: receipt["arms"]["medians_ms"][n])
    kernel_med = receipt["arms"]["medians_ms"]["kernel"]
    chunked_med = receipt["arms"]["medians_ms"][best_name]
    receipt["price"] = price(kernel_med, chunked_med) | {
        "best_arm": best_name,
        "all_chunked_medians_ms": {n: v for n, v in receipt["arms"]["medians_ms"].items()
                                   if n.startswith("chunked")},
    }

    # R0 environment cross-check: kernel should reproduce A2's 3.91 ms (+-20%).
    lo, hi = 0.8 * A2_GATED_DELTA_MEDIAN_MS, 1.2 * A2_GATED_DELTA_MEDIAN_MS
    r0_ok = lo <= kernel_med <= hi
    receipt["price"]["r0_kernel_in_a2_band"] = bool(r0_ok)
    receipt["price"]["r0_band_ms"] = [lo, hi]

    # R1 numerical usability: best chunked vs kernel at full T; chunked vs ops at T=128.
    num = receipt["numerics"]
    best_c = best_name.split("_C")[1]
    full = num["vs_kernel"][f"C{best_c}"]
    short = num["t128_vs_ops"]["chunked_C64"]
    r1_ok = (
        full["y"]["rel_rms"] is not None and full["y"]["rel_rms"] <= 5e-3
        and full["state"]["rel_rms"] is not None and full["state"]["rel_rms"] <= 5e-3
        and short["y"]["rel_rms"] is not None and short["y"]["rel_rms"] <= 2e-3
        and short["state"]["rel_rms"] is not None and short["state"]["rel_rms"] <= 2e-3
    )
    receipt["price"]["r1_numerics_ok"] = bool(r1_ok)

    verdict = receipt["price"]["verdict"]
    if not r0_ok:
        verdict = "ENV-DRIFT"
    elif not r1_ok:
        verdict = "NUMERICS-FAIL"
    receipt["decision"] = {
        "verdict": verdict,
        "pre_registered": True,
        "rule": "saved_lane = 36 * (kernel_ms - best_chunked_ms) * 0.69732; "
                ">=90.2 A4-CLASS, 30-90.2 ENABLE-CLASS, 10-30 MARGINAL, <10 CLOSE",
        "r0_ok": bool(r0_ok),
        "r1_ok": bool(r1_ok),
    }

    after = host_snapshot()
    receipt["windows"].append({"arm": "postflight", **after})
    voids = []
    previous = None
    for window in receipt["windows"]:
        if previous is not None:
            if (window.get("swapouts") is not None and previous.get("swapouts") is not None
                    and window["swapouts"] > previous["swapouts"]):
                voids.append(window.get("arm"))
            if window.get("thermal", 0) > 0:
                voids.append(window.get("arm"))
        previous = window
    receipt["void_arms"] = sorted({v for v in voids if v})
    if receipt["void_arms"]:
        receipt["decision"]["verdict"] = "VOID"
        receipt["decision"]["reason"] = (
            "swapouts grew or thermal pressure appeared in: " + ", ".join(receipt["void_arms"])
        )
    receipt["status"] = "ok"
    _write_receipt(Path(args.out), receipt)

    print(json.dumps({k: receipt[k] for k in ("status", "price", "decision", "void_arms")},
                     indent=2, ensure_ascii=False))
    print(f"receipt: {args.out}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", action="store_true", help="execute the device probe")
    parser.add_argument("--execute", action="store_true", help="second confirmation required with --run")
    parser.add_argument("--out", type=Path, help="receipt path (required with --run)")
    parser.add_argument("--allow-dirty", action="store_true", help="skip the clean-checkout check")
    parser.add_argument("--diagnose", action="store_true",
                        help="add masked-kernel and production-update diagnostic arms (not part of the price rule)")
    parser.add_argument("--burn-seconds", type=float, default=0.0,
                        help="keep the GPU busy this long before the first timed sample (diagnostic addendum)")
    parser.add_argument(
        "--swap-limit-mib", type=float, default=SWAP_LIMIT_MIB,
        help=("per-run swap gate in MiB (default and owner red line: 8192). "
              "The red line cannot be raised."),
    )
    args = parser.parse_args(argv)
    if args.swap_limit_mib > SWAP_RED_LINE_MIB:
        raise SystemExit(
            f"--swap-limit-mib {args.swap_limit_mib:.0f} exceeds the owner red line "
            f"{SWAP_RED_LINE_MIB:.0f} MiB"
        )

    if not args.run:
        report = check_static(args.swap_limit_mib)
        if args.allow_dirty:
            report["checks"].pop("clean_checkout", None)
            report["warnings"] = [w for w in report["warnings"] if not w.startswith("clean_checkout")]
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["ok"] else 1

    if args.out is None:
        raise SystemExit("--run requires --out RECEIPT.json")
    if not args.allow_dirty and sh(["git", "status", "--porcelain", "--untracked-files=normal"]).strip():
        raise SystemExit("--run requires a clean committed checkout (or --allow-dirty)")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
