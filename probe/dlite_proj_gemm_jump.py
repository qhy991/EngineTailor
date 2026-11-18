#!/usr/bin/env python3
"""Single-operator probe of the Qwen3.5-4B verify projection GEMM M-jump (issue #533).

The contract is ``runs/dlite-proj-gemm-jump-20261118/META.md`` (committed and pushed before
any device run). This file implements it without changing a threshold:

* the seven layer shapes derived from the pinned config (no model weights, no T7 reads at
  run time), plus the tied lm_head reported separately;
* the M grid 1..32 including 13/14/15 to pin the boundary;
* the implementation ladder (a) production ``nn.Linear`` / (b) pre-transposed weight /
  (c1..c4) MLX-equivalent calls incl. the transposed orientation / (d8,d32) row padding /
  (e) isolated venv with MLX 0.32.4 / (f) a ``mx.fast.metal_kernel`` port of MLX's
  ``gemv_wide``;
* the timed unit is one *forward's worth* of calls for one shape (C calls, chained like
  #524's segment timing, one ``mx.eval`` per rep), 5 warm + 30 timed reps;
* numeric guards against an fp32 oracle, the #524 reconciliation, and the frozen verdict.

    python3 probe/dlite_proj_gemm_jump.py                      # plan; no MLX, no device
    python3 probe/dlite_proj_gemm_jump.py --check-config DIR/config.json
    python3 orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock \\
        --lock /tmp/enginetailor-metal.lock --acquire-order argument --acquire-timeout 600 -- \\
      <py> probe/dlite_proj_gemm_jump.py --window --execute --arm ladder --archive DIR
    python3 probe/dlite_proj_gemm_jump.py --summarize --archive DIR

``--window`` without ``--execute`` only prints the plan. The driver (``--window``) holds
one outer ``lock_run``; it starts each measured child through
``enginetailor.models.qwen35_dlite.window`` (preflight, heartbeat, hard limits).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = Path(__file__).resolve()

# ---------------------------------------------------------------------------
# Frozen constants (META sections 1-8). Tests mutate these to prove they bind.
# ---------------------------------------------------------------------------
CONFIG_SHA256 = "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670"
CONFIG_TEXT = {  # the text_config fields the shapes derive from
    "hidden_size": 2560,
    "intermediate_size": 9216,
    "num_attention_heads": 16,
    "head_dim": 256,
    "num_key_value_heads": 4,
    "num_hidden_layers": 32,
    "full_attention_interval": 4,
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "vocab_size": 248320,
    "tie_word_embeddings": True,
    "attn_output_gate": True,
}

M_GRID = (1, 4, 8, 10, 12, 13, 14, 15, 16, 20, 24, 32)
SHAPE_IDS = ("H", "F", "Q", "O", "Z", "KV", "AB")
SHAPE_ORDER = SHAPE_IDS
EXPECTED_SHAPES = {  # id -> (K, N, count)
    "H": (2560, 9216, 64),
    "F": (9216, 2560, 32),
    "Q": (2560, 8192, 32),
    "O": (4096, 2560, 32),
    "Z": (2560, 4096, 24),
    "KV": (2560, 1024, 16),
    "AB": (2560, 32, 48),
}
HEAD = {"id": "HEAD", "K": 2560, "N": 248320, "count": 1, "bytes": 2 * 2560 * 248320}

WARM, TIMED = 5, 30
BW_GBPS = 96.7                    # #488 C_bw_rw
TFLOP_S = 3.6266                  # #488 C_compute
POOL_TARGET_BYTES = 32 * 1024 * 1024   # >= M4 SLC scale, no weight reuse in cache

FIXABLE_MS = 85.0                 # 1.15 x 73.82
NOT_FIXED_MS = 110.7              # 1.5 x 73.82
SLOWDOWN_TOL = 1.05               # M in {1,4,8} bound for FIXABLE
RECON_TOL = 0.15
RECON_TARGET = {8: 76.1, 32: 131.35}   # #524 linear segment, ctx 512
NUM_FACTOR = 10.0
HEAD_NUM_TOL = 2e-2
NUM_MS = (8, 16, 32)
GLUE_MS = (8, 32)

ANCHOR_MAX_PCT = 3.0
UNSTABLE_DIFF = 0.05
RSS_CAP_MB = 2048.0
SWAP_GROWTH_MB = 512.0
DISK_MIN_GB = 8.0
PREFLIGHT_SWAP_MB = 3000.0
PREFLIGHT_MAX_LOAD = 4.0
PROCESS_TIMEOUT_S = 1200.0
ARM_BUDGET_S = {"ladder": 1200.0, "head": 180.0, "mlx0324": 360.0, "f": 1800.0,
                "capture": 60.0, "knobs": 1200.0, "prefill": 1200.0}

IMPL_ORDER = ("a", "c4", "b", "c1", "c2", "c3", "d8", "d32")
IMPL_ALL = IMPL_ORDER + ("e", "f", "gx")

# Round 122 (issue #540): the M>=16 knob probe is a separate arm. It reuses the
# frozen shape inventory and timing unit above, but has its own pre-registration
# (runs/dlite-proj-gemm-knobs-20261118/PLAN.md) and its own thresholds. The #533
# verdict constants stay untouched.
KNOB_M_GRID = (1, 4, 8, 12, 15, 16, 20, 32)   # a / c4 / ms switch points
KNOB_AT_LEAST_MS = 110.0                       # minimum useful M=16 projection
KNOB_STRONG_MS = 85.0                          # the #533 FIXABLE line
KNOB_SPLIT = (16,)                             # row split 15+1 measured at M=16 only
KNOB_IMPLS = ("a", "c4", "ms", "f", "gx", "s15")
KNOB_COMPOSITES = ("f-prod", "gx-prod", "f-sw", "gx-sw")

# Round 125 (issue #554): prefill's *real* M distribution. The measured #551
# prefill forwards are M=1 (final token), 77 (code-zh-fix boundary), 511 and 512
# (multi-chunk documents). The wider timing-weighted registered set adds the six
# short-case boundaries; M=8 is not a prefill value and is the decode guard the
# M switch must not contaminate. Weights are the registered timing-case weights
# of the forwards that carry each M (runs/dlite-prefill-m512-20261118/PLAN.md).
PREFILL_M_GRID = (1, 8, 77, 84, 88, 132, 171, 406, 511, 512)
PREFILL_WEIGHTS = {1: 1.0, 77: 0.075, 84: 0.075, 88: 0.075, 132: 0.1,
                   171: 0.1, 406: 0.075, 511: 0.5, 512: 5.1}
PREFILL_SELECTED_M = tuple(m for m in PREFILL_M_GRID if m >= 16)
PREFILL_WIN_PCT = 3.0          # c4 must beat a by this much on the M it would serve
PREFILL_EDGE_PCT = 3.0         # neither 511 nor 512 may regress by more than this
PREFILL_M8_MAX = 1.05          # M=8 contamination bound for the switch
PREFILL_WARM, PREFILL_TIMED = 3, 15
PREFILL_RSS_CAP_MB = 4096.0    # 512-row inputs need ~1 GB of distinct-row activations
IMPL_LABELS = {
    "a": "production nn.Linear (x @ w.T)",
    "b": "pre-transposed weight (x @ w_t)",
    "c1": "mx.addmm(zero bias, x, w.T)",
    "c2": "manual split-K, S=2",
    "c3": "manual split-K, S=4",
    "c4": "transposed orientation (w @ x.T).T + contiguous",
    "d8": "pad M to a multiple of 8",
    "d32": "pad M to a multiple of 32",
    "e": "production path under MLX 0.32.4 (isolated venv)",
    "f": "mx.fast.metal_kernel skinny GEMM (gemv_wide port, grid_x=1)",
    "gx": "same kernel with grid_x=ceil(M/5) (MLX's own chunk parallelism)",
    "ms": "M switch: production for M <= 15, transposed orientation for M >= 16",
    "s15": "row split at M=16: one 15-row call + one 1-row call (two weight streams)",
}
ARMS = {
    "ladder": (("ladder-fwd", "fwd"), ("ladder-rev", "rev")),
    "head": (("head-fwd", "fwd"), ("head-rev", "rev")),
    "mlx0324": (("mlx0324-fwd", "fwd"),),
    "f": (("f-fwd", "fwd"),),
    "capture": (("capture", "fwd"),),
    "knobs": (("knobs-fwd", "fwd"), ("knobs-rev", "rev")),
    "prefill": (("prefill-fwd", "fwd"), ("prefill-rev", "rev")),
}
GEMV_WIDE_MAX_M = 15              # MLX 0.32.3 gemv_wide_config: passes = ceil(M/5) <= 3


# ---------------------------------------------------------------------------
# Pure helpers (no MLX; exercised by tests/test_dlite_proj_gemm_jump.py)
# ---------------------------------------------------------------------------

def shapes_from_text_config(cfg):
    """Derive every nn.Linear shape of the 32 layers from text_config (META section 1)."""
    hidden = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    heads = cfg["num_attention_heads"]
    head_dim = cfg["head_dim"]
    kv_heads = cfg["num_key_value_heads"]
    layers = cfg["num_hidden_layers"]
    interval = cfg["full_attention_interval"]
    key_dim = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
    value_dim = cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"]
    n_fa = sum(1 for i in range(layers) if (i + 1) % interval == 0)
    n_gdn = layers - n_fa
    table = {}

    def add(k, n, count, name):
        row = table.setdefault((k, n), {"count": 0, "names": []})
        row["count"] += count
        row["names"].append(name)

    add(hidden, 2 * key_dim + value_dim, n_gdn, "linear_attn.in_proj_qkv")
    add(hidden, value_dim, n_gdn, "linear_attn.in_proj_z")
    add(hidden, cfg["linear_num_value_heads"], n_gdn, "linear_attn.in_proj_b")
    add(hidden, cfg["linear_num_value_heads"], n_gdn, "linear_attn.in_proj_a")
    add(value_dim, hidden, n_gdn, "linear_attn.out_proj")
    add(hidden, heads * head_dim * 2, n_fa, "self_attn.q_proj")
    add(hidden, kv_heads * head_dim, n_fa, "self_attn.k_proj")
    add(hidden, kv_heads * head_dim, n_fa, "self_attn.v_proj")
    add(heads * head_dim, hidden, n_fa, "self_attn.o_proj")
    add(hidden, inter, layers, "mlp.gate_proj")
    add(hidden, inter, layers, "mlp.up_proj")
    add(inter, hidden, layers, "mlp.down_proj")

    rows = []
    for shape_id in SHAPE_IDS:
        k, n, count = EXPECTED_SHAPES[shape_id]
        if (k, n) not in table:
            raise ValueError(f"config produced no {k}x{n} projection for {shape_id}")
        row = table[(k, n)]
        if row["count"] != count:
            raise ValueError(f"{shape_id}: config count {row['count']} != frozen {count}")
        rows.append({"id": shape_id, "K": k, "N": n, "count": row["count"],
                     "names": sorted(set(row["names"])), "bytes": 2 * k * n * row["count"]})
    if sum(r["count"] for r in rows) != 248:
        raise ValueError("expected 248 layer GEMMs")
    if sum(r["bytes"] for r in rows) != 7_138_181_120:
        raise ValueError("expected 7.138 GB of layer projection bytes")
    return rows


def frozen_shapes():
    return shapes_from_text_config(CONFIG_TEXT)


def head_shape():
    return dict(HEAD)


def weight_bytes(k, n):
    return 2 * k * n


def floor_ms(shape, m):
    """max(bytes / 96.7 GB/s, 2*m*K*N*count / 3.6266 TFLOP/s) in ms."""
    mem = shape["bytes"] / (BW_GBPS * 1e9) * 1e3
    flop = 2 * m * shape["K"] * shape["N"] * shape["count"] / (TFLOP_S * 1e12) * 1e3
    return max(mem, flop)


def aggregate_floor_ms(m):
    rows = frozen_shapes()
    total = sum(r["bytes"] for r in rows)
    mem = total / (BW_GBPS * 1e9) * 1e3
    flop = 2 * m * sum(r["K"] * r["N"] * r["count"] for r in rows) / (TFLOP_S * 1e12) * 1e3
    return max(mem, flop)


def pad_target(m, multiple):
    return int(math.ceil(m / multiple) * multiple)


def gemv_wide_passes(m):
    """MLX 0.32.3 gemv_wide_config: passes = (M + 4) / 5 (integer division)."""
    return (m + 4) // 5


def gemv_wide_eligible(m):
    """The wide-gemv route existed for M in [2, 15] in the installed MLX version."""
    return 2 <= m and gemv_wide_passes(m) <= 3


def arm_max_m(arm):
    """Largest row count the arm slices; inputs must be allocated with this many rows."""
    return max(PREFILL_M_GRID) if arm == "prefill" else max(M_GRID)


def arm_reps(arm):
    """(warm, timed) repetitions. Prefill rows are compute-bound and larger, so fewer."""
    return (PREFILL_WARM, PREFILL_TIMED) if arm == "prefill" else (WARM, TIMED)


def arm_numeric_ms(arm):
    """M values whose numeric guard is collected. Existing arms keep {8,16,32}."""
    return PREFILL_M_GRID if arm == "prefill" else NUM_MS


def arm_rss_cap_mb(arm):
    return PREFILL_RSS_CAP_MB if arm == "prefill" else RSS_CAP_MB


def split_ranges(k, splits):
    """Equal contiguous K splits: [round(i*K/S) for i in 0..S]."""
    edges = [int(round(i * k / splits)) for i in range(splits + 1)]
    if any(b <= a for a, b in zip(edges, edges[1:])) or edges[-1] != k:
        raise ValueError(f"bad split of K={k} into {splits}")
    return [(edges[i], edges[i + 1]) for i in range(splits)]


def pool_size(shape):
    per = weight_bytes(shape["K"], shape["N"])
    return min(shape["count"], max(2, int(math.ceil(POOL_TARGET_BYTES / per))))


def gbps(chain_ms, count, k, n):
    if chain_ms is None or chain_ms <= 0:
        return float("inf")
    return count * 2 * k * n / (chain_ms * 1e-3) / 1e9


def median_and_iqr(reps):
    ordered = sorted(reps)
    med = statistics.median(ordered)
    if len(ordered) >= 4:
        quart = len(ordered) // 4
        iqr = statistics.median(ordered[-quart:]) - statistics.median(ordered[:quart])
    else:
        iqr = 0.0
    return med, iqr


def point_value(values):
    """META section 4: mean of the direction medians; |diff| > 5% marks unstable."""
    clean = [v for v in values if v is not None]
    if not clean:
        return {"median_ms": None, "unstable": None, "values": list(values)}
    if len(clean) == 1:
        return {"median_ms": clean[0], "unstable": None, "values": list(values),
                "single_process": True}
    lo, hi = min(clean), max(clean)
    diff = (hi - lo) / lo if lo > 0 else None
    return {"median_ms": statistics.fmean(clean),
            "unstable": diff is not None and diff > UNSTABLE_DIFF,
            "diff": diff, "values": list(values)}


def points_from_receipts(receipts):
    """receipts: process receipts; -> {(impl, shape, M): value dict}."""
    by_key = {}
    for receipt in receipts:
        direction = receipt.get("direction")
        for point in receipt.get("points", []):
            key = (point["impl"], point["shape"], point["M"])
            by_key.setdefault(key, {}).setdefault(direction, []).append(point["chain_ms"])
    out = {}
    for key, per_dir in by_key.items():
        values = []
        for direction in ("fwd", "rev"):
            got = per_dir.get(direction)
            if got:
                values.append(got[-1])  # last attempt of that direction
        out[key] = point_value(values)
    return out


def aggregate(points, impl, m):
    total = 0.0
    for shape in SHAPE_ORDER:
        value = points.get((impl, shape, m))
        if value is None or value.get("median_ms") is None:
            return None
        total += value["median_ms"]
    return total


def reconcile(points):
    out = {}
    for m in (8, 32):
        value = aggregate(points, "a", m)
        target = RECON_TARGET[m]
        out[str(m)] = {"measured_ms": value, "target_ms": target,
                       "deviation": (value / target - 1.0) if value is not None else None}
    out["ok"] = all(out[str(m)]["deviation"] is not None
                    and abs(out[str(m)]["deviation"]) <= RECON_TOL for m in (8, 32))
    return out


def numeric_valid(rel, base_rel, factor=NUM_FACTOR):
    if rel is None or base_rel is None:
        return False
    if not (math.isfinite(rel) and math.isfinite(base_rel)):
        return False
    return base_rel > 0 and rel <= factor * base_rel


def decide(points, numeric):
    """META section 7. numeric: {(impl, shape, M): bool}."""
    complete, at32 = [], []
    for impl in IMPL_ALL:
        if aggregate(points, impl, 32) is None:
            continue
        at32.append(impl)
        if all(aggregate(points, impl, m) is not None for m in M_GRID):
            complete.append(impl)
    fixable = []
    for impl in complete:
        w32 = aggregate(points, impl, 32)
        if w32 is None or w32 > FIXABLE_MS:
            continue
        slower = False
        for m in (1, 4, 8):
            base = aggregate(points, "a", m)
            got = aggregate(points, impl, m)
            if base is None or got is None or got > SLOWDOWN_TOL * base:
                slower = True
                break
        guard = all(numeric.get((impl, shape, m), False)
                    for shape in SHAPE_ORDER for m in NUM_MS)
        if not slower and guard:
            fixable.append((w32, impl))
    if fixable:
        best = min(fixable)
        return {"label": "FIXABLE", "impl": best[1], "aggregate_32_ms": best[0],
                "gap_ms": best[0] - FIXABLE_MS, "complete": complete}
    if complete and set(complete) == set(IMPL_ALL) and all(
            (aggregate(points, impl, 32) or 0.0) >= NOT_FIXED_MS for impl in IMPL_ALL):
        return {"label": "NOT FIXED", "impl": None,
                "aggregate_32_ms": min(aggregate(points, i, 32) for i in IMPL_ALL),
                "complete": complete, "threshold_ms": NOT_FIXED_MS}
    best = None
    for impl in at32:
        w32 = aggregate(points, impl, 32)
        if w32 is not None and (best is None or w32 < best[0]):
            best = (w32, impl)
    return {"label": "PARTIAL", "impl": best[1] if best else None,
            "aggregate_32_ms": best[0] if best else None,
            "gap_ms": (best[0] - FIXABLE_MS) if best else None,
            "complete": complete, "measured_at_32": at32,
            "missing_full_grid": [i for i in IMPL_ALL if i not in complete]}


def _knob_impl_at(impl, m):
    """Concrete implementation a round-122 composite arm uses at row count m."""
    if impl in ("f-prod", "gx-prod"):
        return "a" if m <= 1 else ("f" if impl == "f-prod" else "gx")
    if impl in ("f-sw", "gx-sw"):
        return "a" if m <= 15 else ("f" if impl == "f-sw" else "gx")
    return impl


def knob_value(points, impl, m):
    return aggregate(points, _knob_impl_at(impl, m), m)


def knob_verdict(points, numeric):
    """PLAN section 7 of runs/dlite-proj-gemm-knobs-20261118 (frozen).

    ``numeric`` maps (impl, shape, M) -> bool for M in {8, 16, 32}.
    """
    arms = KNOB_IMPLS + KNOB_COMPOSITES
    base = {m: aggregate(points, "a", m) for m in (8, 16, 32)}
    rows = {}
    for impl in arms:
        w = {m: knob_value(points, impl, m) for m in (8, 16, 32)}
        if impl == "s15":
            # The split calls production for 15 rows and 1 row; it only has a
            # point at M=16, where the M<=8 contamination rule is the a path.
            w[8] = base[8]
        numeric_ok = all(
            knob_numeric_ok(numeric, impl, m) for m in ((16,) if impl == "s15" else (8, 16, 32)))
        contamination = (w[8] is not None and base[8] is not None
                         and w[8] <= SLOWDOWN_TOL * base[8])
        complete = all(w[m] is not None for m in (8, 16, 32))
        strong = bool(complete and contamination and numeric_ok
                      and w[16] <= KNOB_STRONG_MS and w[32] <= KNOB_STRONG_MS)
        at_least = bool(complete and contamination and numeric_ok
                        and w[16] <= KNOB_AT_LEAST_MS)
        rows[impl] = {"w": {str(m): w[m] for m in w if w[m] is not None},
                      "used_at": {str(m): _knob_impl_at(impl, m)
                                  for m in (8, 16, 32)},
                      "contamination_ok": contamination, "numeric_ok": numeric_ok,
                      "complete": complete, "strong": strong, "at_least": at_least}
    strong = [i for i in arms if rows[i]["strong"]]
    at_least = [i for i in arms if rows[i]["at_least"]
                and rows[i]["w"].get("16") is not None]
    improved = [i for i in arms
                if rows[i]["w"].get("16") is not None and base[16] is not None
                and rows[i]["w"]["16"] < base[16]]
    if strong:
        label = "KNOB-STRONG"
        best = min((rows[i]["w"]["16"], i) for i in strong)
    elif at_least:
        label = "KNOB-AT-LEAST"
        best = min((rows[i]["w"]["16"], i) for i in at_least)
    elif improved:
        label = "PARTIAL"
        best = min((rows[i]["w"]["16"], i) for i in improved)
    else:
        label, best = "NO KNOB", (None, None)
    return {"label": label, "impl": best[1], "best_16_ms": best[0],
            "baseline_a_16_ms": base[16], "strong_ms": KNOB_STRONG_MS,
            "at_least_ms": KNOB_AT_LEAST_MS, "arms": rows}


def knob_numeric_ok(numeric, impl, m):
    if m not in NUM_MS:
        return True
    concrete = _knob_impl_at(impl, m)
    return all(numeric.get((concrete, shape, m), False) for shape in SHAPE_ORDER)


# ---------------------------------------------------------------------------
# Round 125 prefill verdict (issue #554)
# ---------------------------------------------------------------------------

def prefill_weighted(points, impl, ms):
    """Weighted mean of the per-forward projection total over the given M values."""
    numerator = denominator = 0.0
    for m in ms:
        weight = PREFILL_WEIGHTS.get(m, 0.0)
        if weight <= 0:
            continue
        value = aggregate(points, impl, m)
        if value is None:
            return None
        numerator += weight * value
        denominator += weight
    return numerator / denominator if denominator else None


def _ratio(got, base):
    if got is None or base is None or base <= 0:
        return None
    return got / base


def prefill_metrics(points):
    """Per-forward weighted prefill projection cost for a measured points table."""
    all_m = [m for m, weight in PREFILL_WEIGHTS.items() if weight > 0]
    selected = list(PREFILL_SELECTED_M)
    a_selected = prefill_weighted(points, "a", selected)
    c4_selected = prefill_weighted(points, "c4", selected)
    a_all = prefill_weighted(points, "a", all_m)
    ms_all = prefill_weighted(points, "ms", all_m)
    if a_selected is None or c4_selected is None:
        selected_gain = None
    else:
        selected_gain = 1.0 - c4_selected / a_selected
    if a_all is None or ms_all is None:
        ms_gain = None
    else:
        ms_gain = 1.0 - ms_all / a_all
    m8_ratio = _ratio(aggregate(points, "ms", 8), aggregate(points, "a", 8))
    edge = {str(m): _ratio(aggregate(points, "c4", m), aggregate(points, "a", m))
            for m in (511, 512)}
    per_m = {}
    for m in PREFILL_M_GRID:
        base = aggregate(points, "a", m)
        per_m[str(m)] = {"a_ms": base,
                         "c4_ms": aggregate(points, "c4", m),
                         "ms_ms": aggregate(points, "ms", m),
                         "c4_ratio": _ratio(aggregate(points, "c4", m), base),
                         "weight": PREFILL_WEIGHTS.get(m, 0.0)}
    return {"a_selected_ms": a_selected, "c4_selected_ms": c4_selected,
            "selected_gain_pct": (selected_gain * 100.0) if selected_gain is not None else None,
            "a_all_ms": a_all, "ms_all_ms": ms_all,
            "ms_overall_gain_pct": (ms_gain * 100.0) if ms_gain is not None else None,
            "m8_ratio": m8_ratio, "edge_ratios": edge, "per_m": per_m,
            "selected_m": list(selected), "weights": dict(PREFILL_WEIGHTS)}


def prefill_verdict(points, numeric, directions=None):
    """Frozen section 3 rule of runs/dlite-prefill-m512-20261118/PLAN.md.

    ``numeric`` maps (impl, shape, M) -> bool for every impl/shape/M. ``directions``
    is one points table per process direction; when present, a WIN also needs the
    lever to be positive in every direction (no single-process noise win).
    """
    metrics = prefill_metrics(points)
    missing = []
    for impl in ("a", "c4", "ms"):
        for shape in SHAPE_ORDER:
            for m in PREFILL_M_GRID:
                if points.get((impl, shape, m), {}).get("median_ms") is None:
                    missing.append({"impl": impl, "shape": shape, "M": m})
    numeric_ok = all(numeric.get((impl, shape, m), False)
                     for impl in ("a", "c4", "ms")
                     for shape in SHAPE_ORDER for m in PREFILL_M_GRID)
    direction_gains = []
    for direction_points in directions or ():
        gain = prefill_metrics(direction_points)["selected_gain_pct"]
        direction_gains.append(gain)
    reasons = []
    if missing:
        reasons.append(f"missing {len(missing)} measured points")
    if metrics["selected_gain_pct"] is None:
        reasons.append("selected gain unavailable")
    elif metrics["selected_gain_pct"] < PREFILL_WIN_PCT:
        reasons.append(f"selected gain {metrics['selected_gain_pct']:.2f}% < "
                       f"{PREFILL_WIN_PCT:g}%")
    if metrics["m8_ratio"] is None or metrics["m8_ratio"] > PREFILL_M8_MAX:
        reasons.append(f"M=8 ratio {metrics['m8_ratio']} > {PREFILL_M8_MAX:g}")
    for m in (511, 512):
        ratio = metrics["edge_ratios"].get(str(m))
        if ratio is None or ratio > 1.0 + PREFILL_EDGE_PCT / 100.0:
            reasons.append(f"M={m} c4/a ratio {ratio} > {1.0 + PREFILL_EDGE_PCT / 100.0:g}")
    if not numeric_ok:
        reasons.append("numeric guard failed")
    if directions is not None and len(direction_gains) < 2:
        reasons.append(f"fewer than two measured directions: {len(direction_gains)}")
    if any(gain is None or gain <= 0 for gain in direction_gains):
        reasons.append(f"direction gains not positive: {direction_gains}")
    win = not reasons
    incomplete = bool(missing) or metrics["selected_gain_pct"] is None
    partial = (not win and not incomplete
               and metrics["selected_gain_pct"] >= PREFILL_WIN_PCT)
    label = ("INCOMPLETE" if incomplete
             else "PREFILL-WIN" if win else "PREFILL-PARTIAL" if partial else "PREFILL-CLOSE")
    return {"label": label, "reasons": reasons, "numeric_ok": numeric_ok,
            "direction_selected_gain_pct": direction_gains,
            "win_pct": PREFILL_WIN_PCT, "edge_pct": PREFILL_EDGE_PCT,
            "m8_max_ratio": PREFILL_M8_MAX, **metrics}


# ---------------------------------------------------------------------------
# Shape / point plans
# ---------------------------------------------------------------------------

def shape_rows(arm):
    if arm == "head":
        return [head_shape()]
    return frozen_shapes()


def plan_points(arm, direction):
    """Canonical point order; `rev` reverses the whole list (META section 8)."""
    rows = shape_rows(arm)
    points = []
    if arm in ("ladder", "head"):
        impls = IMPL_ORDER if arm == "ladder" else ("a",)
        for impl in impls:
            for shape in rows:
                for m in M_GRID:
                    points.append({"impl": impl, "shape": shape["id"], "M": m})
    elif arm == "mlx0324":
        for shape in rows:
            for m in M_GRID:
                points.append({"impl": "e", "shape": shape["id"], "M": m})
        for impl in IMPL_ORDER:
            if impl == "a":
                continue
            for shape in rows:
                for m in (8, 12, 15, 16, 32):
                    points.append({"impl": "e/" + impl, "shape": shape["id"], "M": m})
    elif arm == "f":
        for impl in ("f", "gx"):
            for shape in rows:
                for m in M_GRID:
                    points.append({"impl": impl, "shape": shape["id"], "M": m})
    elif arm == "knobs":
        for impl in ("a", "c4", "ms"):
            for shape in rows:
                for m in KNOB_M_GRID:
                    points.append({"impl": impl, "shape": shape["id"], "M": m})
        for impl in ("f", "gx"):
            for shape in rows:
                for m in M_GRID:
                    points.append({"impl": impl, "shape": shape["id"], "M": m})
        for shape in rows:
            for m in KNOB_SPLIT:
                points.append({"impl": "s15", "shape": shape["id"], "M": m})
    elif arm == "prefill":
        for impl in ("a", "c4", "ms"):
            for shape in rows:
                for m in PREFILL_M_GRID:
                    points.append({"impl": impl, "shape": shape["id"], "M": m})
    elif arm == "capture":
        points = []
    else:
        raise ValueError(f"unknown arm {arm!r}")
    if direction == "rev":
        points = list(reversed(points))
    return points


def plan_json():
    rows = frozen_shapes()
    return {
        "schema": "enginetailor.dlite_proj_gemm_jump.plan.v1",
        "issue": "#533",
        "config_sha256": CONFIG_SHA256,
        "shapes": rows,
        "head": head_shape(),
        "layer_bytes": sum(r["bytes"] for r in rows),
        "layer_calls": sum(r["count"] for r in rows),
        "all_bytes": sum(r["bytes"] for r in rows) + HEAD["bytes"],
        "m_grid": list(M_GRID),
        "impls": [{"id": impl, "label": IMPL_LABELS[impl]} for impl in IMPL_ALL],
        "floor_ms": {str(m): aggregate_floor_ms(m) for m in (1, 4, 8, 16, 32)},
        "fixable_ms": FIXABLE_MS,
        "not_fixed_ms": NOT_FIXED_MS,
        "reconciliation": RECON_TARGET,
        "pool": {r["id"]: pool_size(r) for r in rows},
        "gemv_wide_max_m": GEMV_WIDE_MAX_M,
        "gemv_wide_eligible_m": [m for m in M_GRID if gemv_wide_eligible(m)],
        "knobs": {"m_grid": list(KNOB_M_GRID), "split_m": list(KNOB_SPLIT),
                  "impls": list(KNOB_IMPLS), "composites": list(KNOB_COMPOSITES),
                  "at_least_ms": KNOB_AT_LEAST_MS, "strong_ms": KNOB_STRONG_MS},
        "prefill": {"m_grid": list(PREFILL_M_GRID), "weights": dict(PREFILL_WEIGHTS),
                    "selected_m": list(PREFILL_SELECTED_M),
                    "impls": ["a", "c4", "ms"],
                    "win_pct": PREFILL_WIN_PCT, "edge_pct": PREFILL_EDGE_PCT,
                    "m8_max_ratio": PREFILL_M8_MAX,
                    "warm": PREFILL_WARM, "timed": PREFILL_TIMED,
                    "rss_cap_mb": PREFILL_RSS_CAP_MB,
                    "numeric_m": list(PREFILL_M_GRID)},
        "arms": {arm: {"schedule": label_dirs, "budget_s": ARM_BUDGET_S[arm],
                       "points_per_process": len(plan_points(arm, "fwd"))}
                 for arm, label_dirs in ARMS.items()},
    }


# ---------------------------------------------------------------------------
# Child measurement (imports MLX)
# ---------------------------------------------------------------------------

_KERNEL_SOURCE = r"""
    // Port of MLX 0.32.3 mlx/backend/metal/kernels/gemv.h GemvWide (MIT), with
    // grid_x = 1 and the row-chunk loop kept inside the kernel so any M streams
    // the weight block once (rows are re-walked from cache).
    const int nv = 5;
    const int kl = 16;
    const int rows_per_simdgroup = 32 / kl;
    const int num_simdgroups = kl / 8;
    const int rows_per_tg = rows_per_simdgroup * num_simdgroups;
    const int in_vec_size = k_in;
    const int out_vec_size = n_out;
    const int rows = m_in;
    const int matrix_ld = ld_in;
    const int vector_ld = vld_in;

    const short k_lane = thread_index_in_simdgroup % kl;
    const short sg_row = thread_index_in_simdgroup / kl;
    const int out_row = threadgroup_position_in_grid.y * rows_per_tg
                        + rows_per_simdgroup * simdgroup_index_in_threadgroup + sg_row;
    const int row = min(out_row, out_vec_size - 1);
    const device T* wrow = mat + (int64_t)row * matrix_ld;
    const device vec<T, 4>* w4 = (const device vec<T, 4>*)wrow;
    const int n_v4 = in_vec_size / 4;
    const int n_main = n_v4 - n_v4 % (kl * 8);
    const device vec<T, 4>* x4 = (const device vec<T, 4>*)in_vec;
    const int x_ld4 = vector_ld / 4;
    const int n_chunks = (rows + nv - 1) / nv;

    for (int chunk = threadgroup_position_in_grid.x; chunk < n_chunks;
         chunk += threadgroups_per_grid.x) {
      const int vec0 = chunk * nv;
      int x_off4[nv];
      for (int v = 0; v < nv; v++) {
        x_off4[v] = min(vec0 + v, rows - 1) * x_ld4;
      }
      float result[nv] = {0};
      for (int base = 0; base < n_main; base += kl * 8) {
        vec<float, 4> wf[8];
        MLX_MTL_PRAGMA_UNROLL
        for (int i = 0; i < 8; i++) {
          wf[i] = vec<float, 4>(w4[base + i * kl + k_lane]);
        }
        MLX_MTL_PRAGMA_UNROLL
        for (int v = 0; v < nv; v++) {
          float acc = 0;
          MLX_MTL_PRAGMA_UNROLL
          for (int i = 0; i < 8; i++) {
            acc += dot(wf[i], vec<float, 4>(x4[x_off4[v] + base + i * kl + k_lane]));
          }
          result[v] += acc;
        }
      }
      for (int idx = n_main + k_lane; idx < n_v4; idx += kl) {
        vec<float, 4> wf = vec<float, 4>(w4[idx]);
        MLX_MTL_PRAGMA_UNROLL
        for (int v = 0; v < nv; v++) {
          result[v] += dot(wf, vec<float, 4>(x4[x_off4[v] + idx]));
        }
      }
      MLX_MTL_PRAGMA_UNROLL
      for (int v = 0; v < nv; v++) {
        MLX_MTL_PRAGMA_UNROLL
        for (ushort off = kl / 2; off >= 1; off >>= 1) {
          result[v] += simd_shuffle_down(result[v], off);
        }
      }
      if (k_lane == 0 && out_row < out_vec_size) {
        for (int v = 0; v < nv; v++) {
          if (vec0 + v < rows) {
            int64_t out_idx = (int64_t)(vec0 + v) * out_vec_size + out_row;
            out_vec[out_idx] = (T)result[v];
          }
        }
      }
    }
"""


class Runner:
    """All MLX-dependent work for one measured process."""

    def __init__(self, arm, direction, archive, out, cpu_only=False):
        import mlx.core as mx
        import mlx.nn as nn
        self.mx, self.nn = mx, nn
        self.arm, self.direction = arm, direction
        self.archive = Path(archive)
        self.out = Path(out)
        self.cpu_only = cpu_only
        if not cpu_only:
            self.mx.metal.set_cache_limit(1 << 27)
        self.pools = {}
        self.xs = {}
        self.splits = {}
        self.kernel = None
        self.max_m = arm_max_m(arm)
        self.warm, self.timed = arm_reps(arm)
        self.numeric_ms = set(arm_numeric_ms(arm))

    # -- setup ---------------------------------------------------------
    def pool(self, shape):
        sid = shape["id"]
        if sid in self.pools:
            return self.pools[sid]
        mx, nn = self.mx, self.nn
        k, n = shape["K"], shape["N"]
        scale = 1.0 / math.sqrt(k)
        pool = []
        for _ in range(pool_size(shape)):
            w = mx.random.uniform(low=-scale, high=scale, shape=(n, k), dtype=mx.bfloat16)
            mx.eval(w)
            entry = {"w": w}
            if sid == "HEAD":
                entry["call"] = (lambda x, w=w: x @ w.T)
            else:
                module = nn.Linear(k, n, bias=False)
                module.weight = w
                entry["call"] = module
                entry["wt"] = mx.contiguous(w.T)
                entry["bias0"] = mx.zeros((n,), dtype=mx.bfloat16)
                mx.eval(entry["wt"], entry["bias0"])
            pool.append(entry)
        self.pools[sid] = pool
        self.splits[sid] = {s: split_ranges(k, s) for s in (2, 4)}
        return pool

    def inputs(self, shape):
        """[C, maxM, K] distinct-row inputs (META section 3)."""
        mx = self.mx
        sid = shape["id"]
        if sid in self.xs:
            return self.xs[sid]
        x = mx.random.uniform(low=-1.0, high=1.0,
                              shape=(shape["count"], self.max_m, shape["K"]),
                              dtype=mx.bfloat16)
        mx.eval(x)
        self.xs[sid] = x
        return x

    def apply(self, impl, x, entry, shape):
        mx = self.mx
        sid = shape["id"]
        if impl in ("a", "e"):
            return entry["call"](x)
        if impl == "b":
            return x @ entry["wt"]
        if impl == "c1":
            return mx.addmm(entry["bias0"], x, entry["w"].T)
        if impl in ("c2", "c3"):
            parts = self.splits[sid][2 if impl == "c2" else 4]
            total = None
            for a, b in parts:
                part = x[:, a:b] @ entry["w"][:, a:b].T
                total = part if total is None else total + part
            return total
        if impl == "c4":
            return mx.contiguous((entry["w"] @ x.T).T)
        if impl == "ms":
            # Caller-side M switch: keep the fast gemv_wide route for M <= 15 and
            # use the transposed orientation for M >= 16 (no MLX source change).
            if x.shape[0] >= 16:
                return mx.contiguous((entry["w"] @ x.T).T)
            return entry["call"](x)
        if impl == "s15":
            # The Part-A padding/splitting knob, measured at M=16: one 15-row call
            # plus one 1-row call. Two full weight streams.
            if x.shape[0] != 16:
                raise ValueError("s15 is only defined at M=16")
            head = entry["call"](x[:15])
            tail = entry["call"](x[15:])
            return mx.concatenate([head, tail], axis=0)
        if impl in ("d8", "d32"):
            target = pad_target(x.shape[0], 8 if impl == "d8" else 32)
            if target == x.shape[0]:
                return x @ entry["w"].T
            pad = mx.zeros((target - x.shape[0], x.shape[1]), dtype=x.dtype)
            xp = mx.concatenate([x, pad], axis=0)
            return (xp @ entry["w"].T)[: x.shape[0]]
        if impl in ("f", "gx"):
            gx = 1 if impl == "f" else int(math.ceil(x.shape[0] / 5))
            return self.custom(x, entry, shape, gx=gx)
        raise ValueError(f"unknown impl {impl!r}")

    def custom(self, x, entry, shape, gx=1):
        mx = self.mx
        k, n = shape["K"], shape["N"]
        if self.kernel is None:
            self.kernel = mx.fast.metal_kernel(
                name="gemv_wide_knobs",
                input_names=["mat", "in_vec", "k_in", "n_out", "m_in", "ld_in", "vld_in"],
                output_names=["out_vec"],
                source=_KERNEL_SOURCE,
                header="#include <metal_simdgroup>\n",
            )
        m = x.shape[0]
        # The kernel reads `k_in[0]` etc. (device buffer indexing); Python ints are
        # bound as thread scalars, so pass one-element int32 arrays instead.
        cache = getattr(self, "scalar_args", None)
        if cache is None:
            cache = self.scalar_args = {}
        scalars = cache.get((k, n, m))
        if scalars is None:
            scalars = cache[(k, n, m)] = [mx.array([v], dtype=mx.int32) for v in (k, n, m, k, k)]
        return self.kernel(
            inputs=[entry["w"], x, *scalars],
            template=[("T", mx.bfloat16)],
            grid=(64 * gx, int(math.ceil(n / 4)), 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(m, n)],
            output_dtypes=[mx.bfloat16],
        )[0]

    # -- timing --------------------------------------------------------
    def chain(self, impl, shape, m):
        mx = self.mx
        pool = self.pool(shape)
        xs = self.inputs(shape)
        count = shape["count"]

        def step():
            prev = None
            for j in range(count):
                x = xs[j, :m]
                if prev is not None:
                    x = x + (prev[(0,) * prev.ndim] * 0).astype(x.dtype)
                prev = self.apply(impl, x, pool[j % len(pool)], shape)
            mx.eval(prev)
            return prev

        return _time_reps(mx, step, self.warm, self.timed)

    def glue(self, shape, m):
        mx = self.mx
        xs = self.inputs(shape)

        def step():
            prev = xs[0, :m]
            for j in range(1, shape["count"]):
                prev = xs[j, :m] + (prev[(0,) * prev.ndim] * 0).astype(prev.dtype)
            mx.eval(prev)
            return prev

        return _time_reps(mx, step, self.warm, self.timed)

    def anchor(self, shape, m, impl="a"):
        return median_and_iqr(self.chain(impl, shape, m)["reps_ms"])[0]

    # -- numeric guard -------------------------------------------------
    def numeric_point(self, impl, shape, m):
        mx = self.mx
        pool = self.pool(shape)
        x = self.inputs(shape)[0, :m]
        y = self.apply(impl, x, pool[0], shape)
        mx.eval(y)
        y = y.astype(mx.float32)
        base_y = self.apply("a", x, pool[0], shape)
        mx.eval(base_y)
        if shape["id"] == "HEAD":
            base = base_y.astype(mx.float32)
            num = float(mx.abs(y - base).max().item())
            den = float(mx.abs(base).max().item()) + 1e-30
            return {"rel": num / den, "mode": "vs_a", "max_abs": num}
        oracle = x.astype(mx.float32) @ pool[0]["w"].astype(mx.float32).T
        mx.eval(oracle)
        num = float(mx.abs(y - oracle).max().item())
        den = float(mx.abs(oracle).max().item()) + 1e-30
        return {"rel": num / den, "mode": "fp32", "max_abs": num}

    # -- process -------------------------------------------------------
    def write(self, receipt):
        self.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
        tmp.replace(self.out)

    def run(self):
        mx = self.mx
        started = time.time()
        rows = {r["id"]: r for r in shape_rows(self.arm)}
        receipt = {
            "schema": "enginetailor.dlite_proj_gemm_jump.process.v1",
            "arm": self.arm, "direction": self.direction,
            "started_at": _iso(), "m_grid": list(M_GRID), "warm": WARM, "timed": TIMED,
            "versions": _versions(mx), "host": _host_facts(),
            "commit": _git("rev-parse", "HEAD"), "branch": _git("branch", "--show-current"),
            "points": [], "glue": [], "numeric": [], "errors": [],
        }
        anchor_id = "HEAD" if self.arm == "head" else "H"
        anchor_shape = rows[anchor_id]
        receipt["anchor"] = {"shape": anchor_id, "M": 8, "impl": "a",
                             "before_ms": None, "after_ms": None, "drift": None}
        if self.arm == "capture":
            receipt["capture"] = self.capture(rows["H"])
            receipt["finished_at"] = _iso()
            receipt["elapsed_s"] = time.time() - started
            self.write(receipt)
            return receipt
        try:
            receipt["anchor"]["before_ms"] = self.anchor(anchor_shape, 8)
            for item in plan_points(self.arm, self.direction):
                try:
                    self.measure_point(item, rows[item["shape"]], receipt)
                except Exception as exc:  # one bad point must not lose the process
                    receipt["errors"].append({"impl": item["impl"], "shape": item["shape"],
                                              "M": item["M"],
                                              "error": f"{type(exc).__name__}: {exc}"})
                    self.write(receipt)
                    if self.arm == "f":
                        break
                self.write(receipt)
        finally:
            try:
                receipt["anchor"]["after_ms"] = self.anchor(anchor_shape, 8)
                receipt["anchor"]["drift"] = abs(
                    receipt["anchor"]["after_ms"] / receipt["anchor"]["before_ms"] - 1.0) * 100.0
            except Exception as exc:
                receipt["errors"].append({"anchor": f"{type(exc).__name__}: {exc}"})
            receipt["finished_at"] = _iso()
            receipt["elapsed_s"] = time.time() - started
            try:
                receipt["peak_mb"] = mx.metal.get_peak_memory() / (1024.0 * 1024.0)
            except Exception:
                pass
            self.write(receipt)
        return receipt

    def measure_point(self, item, shape, receipt):
        mx = self.mx
        impl, m = item["impl"], item["M"]
        if not self.cpu_only:
            mx.metal.reset_peak_memory()
        swap_before = _swapouts()
        timed = self.chain(impl, shape, m)
        med, iqr = median_and_iqr(timed["reps_ms"])
        receipt["points"].append({
            "impl": impl, "shape": shape["id"], "M": m,
            "chain_ms": med, "call_ms": med / shape["count"],
            "gbps": gbps(med, shape["count"], shape["K"], shape["N"]),
            "floor_ms": floor_ms(shape, m), "floor_fraction": med / floor_ms(shape, m),
            "iqr_ms": iqr, "reps_ms": timed["reps_ms"],
            "swapouts_before": swap_before, "swapouts_after": _swapouts(),
            "peak_mb": (mx.metal.get_peak_memory() / (1024.0 * 1024.0))
                       if not self.cpu_only else None,
        })
        if impl == "a" and m in GLUE_MS:
            gmed, _ = median_and_iqr(self.glue(shape, m)["reps_ms"])
            receipt["glue"].append({"shape": shape["id"], "M": m, "glue_ms": gmed})
        if m in self.numeric_ms:
            try:
                base = self.numeric_point("a", shape, m)["rel"]
                got = self.numeric_point(impl, shape, m)
                receipt["numeric"].append({"impl": impl, "shape": shape["id"], "M": m,
                                           "rel": got["rel"], "base_rel": base,
                                           "mode": got["mode"]})
            except Exception as exc:
                receipt.setdefault("numeric_errors", []).append(
                    {"impl": impl, "shape": shape["id"], "M": m,
                     "error": f"{type(exc).__name__}: {exc}"})

    def capture(self, shape):
        """Best-effort Metal capture of one GEMM at M=15 and M=16 (mechanism evidence)."""
        mx = self.mx
        out = self.archive / "capture"
        out.mkdir(parents=True, exist_ok=True)
        pool = self.pool(shape)
        x = self.inputs(shape)[0, :32]
        result = {}
        for m in (GEMV_WIDE_MAX_M, 16):
            path = out / f"H-m{m}.gputrace"
            entry = {"path": str(path), "kernels": [], "error": None}
            try:
                mx.eval(x[:m] @ pool[0]["w"].T)
                mx.metal.start_capture(str(path))
                mx.eval(x[:m] @ pool[0]["w"].T)
                mx.metal.stop_capture()
                entry["kernels"] = _trace_kernels(path)
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
                try:
                    mx.metal.stop_capture()
                except Exception:
                    pass
            result[f"m{m}"] = entry
        return result


def _time_reps(mx, step, warm=WARM, timed=TIMED):
    warm_ms, reps = [], []
    for i in range(warm + timed):
        mx.synchronize()
        t0 = time.perf_counter()
        step()
        mx.synchronize()
        dt = (time.perf_counter() - t0) * 1e3
        (warm_ms if i < warm else reps).append(dt)
    return {"warm_ms": warm_ms, "reps_ms": reps}


def _versions(mx):
    return {"mlx": getattr(mx, "__version__", None), "python": sys.version.split()[0],
            "executable": sys.executable, "mlx_lm": _dist_version("mlx-lm")}


def _dist_version(name):
    try:
        from importlib import metadata
        return metadata.version(name)
    except Exception:
        return None


def _sysctl():
    return "/usr/sbin/sysctl" if Path("/usr/sbin/sysctl").exists() else "sysctl"


def _run(cmd):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout if proc.returncode == 0 else None


def _swap_used_mb():
    match = re.search(r"used\s*=\s*([\d.]+)([MG])", _run([_sysctl(), "-n", "vm.swapusage"]) or "")
    if not match:
        return None
    return float(match.group(1)) * (1024.0 if match.group(2) == "G" else 1.0)


def _swapouts():
    match = re.search(r"Swapouts:\s+(\d+)", _run(["/usr/bin/vm_stat"]) or "")
    return int(match.group(1)) if match else None


def _load1():
    try:
        return float(os.getloadavg()[0])
    except (OSError, AttributeError):
        return None


def _host_facts():
    return {"swap_used_mb": _swap_used_mb(), "swapouts": _swapouts(), "load1": _load1(),
            "thermal": _thermal(), "checked_at": _iso()}


def _thermal():
    out = _run(["pmset", "-g", "therm"]) or ""
    match = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out)
    return 100 - int(match.group(1)) if match else None


def _trace_kernels(path):
    names = set()
    files = [path] if Path(path).is_file() else [p for p in Path(path).rglob("*") if p.is_file()]
    for item in files:
        for line in (_run(["/usr/bin/strings", "-a", str(item)]) or "").splitlines():
            names.update(re.findall(r"(?:gemv_wide|steel_gemm_[a-z]+|steel_gemm_fused|gemv)[A-Za-z0-9_]*",
                                    line))
    return sorted(names)[:80]


# ---------------------------------------------------------------------------
# Driver (one outer lock; one guarded child per direction)
# ---------------------------------------------------------------------------

def _git(*args):
    proc = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else None


def process_void_reasons(receipt, guard):
    reasons = []
    if guard.get("aborted_reason"):
        reasons.append("guard: " + guard["aborted_reason"])
    if guard.get("returncode") not in (0,):
        reasons.append(f"child returncode {guard.get('returncode')}")
    if receipt is None:
        reasons.append("no process receipt")
        return reasons
    if receipt.get("error"):
        reasons.append("child error: " + str(receipt["error"]))
    if receipt.get("arm") != "capture":
        if not receipt.get("points"):
            reasons.append("no measured points")
        drift = (receipt.get("anchor") or {}).get("drift")
        if drift is None:
            reasons.append("missing anchor")
        elif drift > ANCHOR_MAX_PCT:
            reasons.append(f"anchor drift {drift:.2f}% > {ANCHOR_MAX_PCT:g}%")
    elif not receipt.get("capture"):
        reasons.append("no capture result")
    return reasons


def drive(args):
    sys.path.insert(0, str(ROOT))
    from enginetailor.models.qwen35_dlite import window as window
    archive = Path(args.archive).expanduser().resolve()
    archive.mkdir(parents=True, exist_ok=True)
    arm = args.arm
    started = time.time()
    driver = {
        "schema": "enginetailor.dlite_proj_gemm_jump.window.v1",
        "arm": arm, "issue": "#533", "commit": _git("rev-parse", "HEAD"),
        "branch": _git("branch", "--show-current"),
        "dirty": [line for line in (_git("status", "--porcelain") or "").splitlines() if line],
        "python": args.python, "archive": str(archive), "started_at": _iso(),
        "budget_s": ARM_BUDGET_S[arm],
        "preflight": window.preflight(archive, disk_gb=DISK_MIN_GB, swap_mb=PREFLIGHT_SWAP_MB,
                                      max_load=PREFLIGHT_MAX_LOAD),
        "processes": [],
    }
    driver["preflight"]["uptime"] = _run(["uptime"])
    manifest = archive / f"window-{arm}.json"
    if not driver["preflight"]["ok"]:
        driver["outcome"] = "PREFLIGHT_FAIL"
        manifest.write_text(json.dumps(driver, indent=1, sort_keys=True) + "\n")
        print(json.dumps(driver["preflight"], indent=1, sort_keys=True))
        return 2
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    limits = window.Limits(timeout_s=PROCESS_TIMEOUT_S, rss_cap_mb=arm_rss_cap_mb(arm),
                           swap_growth_cap_mb=SWAP_GROWTH_MB, disk_min_gb=DISK_MIN_GB)
    for label, direction in ARMS[arm]:
        for attempt in ("", "-rerun"):
            remaining = ARM_BUDGET_S[arm] - (time.time() - started)
            if remaining < 45:
                driver["processes"].append({"label": label + attempt, "skipped": "arm budget"})
                break
            name = label + attempt
            out = archive / f"{name}.json"
            if out.exists():
                out.unlink()
            cmd = [args.python, str(PROBE), "--one", "--arm", arm, "--direction", direction,
                   "--archive", str(archive), "--out", str(out)]
            guard = window.run_guarded(cmd, cwd=ROOT, env=env, label=name,
                                       log_dir=archive / "guard", limits=limits, phase="run")
            receipt = None
            if out.exists():
                try:
                    receipt = json.loads(out.read_text())
                except Exception as exc:
                    receipt = {"error": f"unreadable receipt: {exc}"}
            void = process_void_reasons(receipt, guard)
            driver["processes"].append({"label": name, "direction": direction, "guard": guard,
                                        "receipt": out.name if out.exists() else None,
                                        "void": void,
                                        "points": len((receipt or {}).get("points", []))})
            manifest.write_text(json.dumps(driver, indent=1, sort_keys=True) + "\n")
            if not void:
                break
    driver["finished_at"] = _iso()
    driver["elapsed_s"] = time.time() - started
    driver["outcome"] = "OK" if any(not p.get("void") and not p.get("skipped")
                                    for p in driver["processes"]) else "NO_VALID_PROCESS"
    manifest.write_text(json.dumps(driver, indent=1, sort_keys=True) + "\n")
    return 0 if driver["outcome"] == "OK" else 2


def selftest():
    """CPU-only code-path check of the MLX-dependent measurement logic (no Metal)."""
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    runner = Runner("ladder", "fwd", "/tmp", "/tmp/dlite_jump_selftest.json", cpu_only=True)
    fake = {"id": "H", "K": 64, "N": 32, "count": 2, "bytes": 2 * 64 * 32 * 2}
    x = runner.inputs(fake)[0, :8]
    reference = runner.apply("a", x, runner.pool(fake)[0], fake)
    mx.eval(reference)
    ref = reference.astype(mx.float32)
    den = float(mx.abs(ref).max().item()) + 1e-30
    out = {"shape": fake, "impls": {}, "glue_ms": None}
    ok = True
    for impl in IMPL_ORDER + ("ms",):
        y = runner.apply(impl, x, runner.pool(fake)[0], fake)
        mx.eval(y)
        if tuple(y.shape) != tuple(reference.shape):
            out["impls"][impl] = {"error": f"shape {tuple(y.shape)} != {tuple(reference.shape)}"}
            ok = False
            continue
        rel = float(mx.abs(y.astype(mx.float32) - ref).max().item()) / den
        out["impls"][impl] = {"max_rel_vs_a": rel}
        ok = ok and rel <= 2e-2
    # Round-122 split knob exists only at M=16; check its code path on CPU.
    x16 = runner.inputs(fake)[0, :16]
    y16 = runner.apply("s15", x16, runner.pool(fake)[0], fake)
    ref16 = runner.apply("a", x16, runner.pool(fake)[0], fake)
    mx.eval(y16, ref16)
    den16 = float(mx.abs(ref16.astype(mx.float32)).max().item()) + 1e-30
    rel16 = float(mx.abs(y16.astype(mx.float32) - ref16.astype(mx.float32)).max().item()) / den16
    out["impls"]["s15"] = {"max_rel_vs_a": rel16, "M": 16}
    ok = ok and rel16 <= 2e-2
    glue = runner.glue(fake, 8)
    out["glue_ms"] = median_and_iqr(glue["reps_ms"])[0]
    timed = runner.chain("a", fake, 8)
    out["chain_ms"] = median_and_iqr(timed["reps_ms"])[0]
    out["numeric"] = runner.numeric_point("a", fake, 8)
    out["m_grid_len"] = len(M_GRID)
    print(json.dumps({"ok": ok, **out}, indent=1, sort_keys=True))
    return 0 if ok else 2


# ---------------------------------------------------------------------------
# Summarize (no MLX; recomputes summary.json from process receipts)
# ---------------------------------------------------------------------------

_IMPL_RANK = IMPL_ALL + KNOB_IMPLS + KNOB_COMPOSITES


def _impl_rank(impl):
    return _IMPL_RANK.index(impl) if impl in _IMPL_RANK else len(_IMPL_RANK)


def summarize(archive):
    archive = Path(archive).expanduser().resolve()
    receipts, arms = [], {}
    for path in sorted(archive.glob("window-*.json")):
        try:
            window = json.loads(path.read_text())
        except Exception:
            continue
        arm = window.get("arm")
        entry = arms.setdefault(arm, {"commit": window.get("commit"),
                                      "python": window.get("python"),
                                      "preflight_ok": (window.get("preflight") or {}).get("ok"),
                                      "processes": []})
        for proc in window.get("processes", []):
            item = {"label": proc.get("label"), "direction": proc.get("direction"),
                    "void": proc.get("void"), "receipt": proc.get("receipt")}
            entry["processes"].append(item)
            if proc.get("void") or not proc.get("receipt"):
                continue
            path = archive / proc["receipt"]
            if not path.exists():
                item["void"] = ["receipt missing at summarize time"]
                continue
            receipt = json.loads(path.read_text())
            receipt.setdefault("direction", proc.get("direction"))
            receipts.append(receipt)
        entry["valid_processes"] = sum(1 for p in entry["processes"]
                                       if not p.get("void") and p.get("receipt"))
    points = points_from_receipts(receipts)
    numeric, numeric_rows = {}, []
    for receipt in receipts:
        for row in receipt.get("numeric", []):
            ok = (row["rel"] <= HEAD_NUM_TOL) if row.get("mode") == "vs_a" \
                else numeric_valid(row["rel"], row["base_rel"])
            key = (row["impl"], row["shape"], row["M"])
            numeric[key] = numeric.get(key, True) and ok
            numeric_rows.append({**row, "valid": ok, "factor": NUM_FACTOR})
    aggregates = {}
    for impl in IMPL_ALL:
        for m in M_GRID:
            value = aggregate(points, impl, m)
            if value is not None:
                aggregates.setdefault(impl, {})[str(m)] = value
    prefill_receipts = [r for r in receipts if r.get("arm") == "prefill"]
    prefill_points = points_from_receipts(prefill_receipts) if prefill_receipts else {}
    prefill_aggregates = {}
    for impl in ("a", "c4", "ms"):
        for m in PREFILL_M_GRID:
            value = aggregate(prefill_points, impl, m)
            if value is not None:
                prefill_aggregates.setdefault(impl, {})[str(m)] = value
    prefill_directions = []
    for direction in ("fwd", "rev"):
        group = [r for r in prefill_receipts if r.get("direction") == direction]
        if group:
            prefill_directions.append(points_from_receipts(group))
    summary = {
        "schema": "enginetailor.dlite_proj_gemm_jump.summary.v1",
        "issue": "#533", "m_grid": list(M_GRID),
        "shapes": frozen_shapes(), "head": head_shape(),
        "floor_ms": {str(m): aggregate_floor_ms(m) for m in M_GRID},
        "aggregates": aggregates,
        "points": [
            {"impl": impl, "shape": shape, "M": m,
             "median_ms": points[(impl, shape, m)]["median_ms"],
             "unstable": points[(impl, shape, m)]["unstable"],
             "diff": points[(impl, shape, m)].get("diff"),
             "values": points[(impl, shape, m)]["values"]}
            for (impl, shape, m) in sorted(points, key=lambda k: (_impl_rank(k[0]), k[1], k[2]))
            if points[(impl, shape, m)]["median_ms"] is not None
        ],
        "numeric": numeric_rows,
        "numeric_valid": {f"{impl}|{shape}|{m}": ok for (impl, shape, m), ok in numeric.items()},
        "arms": arms, "generated_at": _iso(),
    }
    if "ladder" in arms:
        summary["reconciliation"] = reconcile(points)
        summary["verdict"] = decide(points, numeric)
    if "knobs" in arms:
        summary["knob_verdict"] = knob_verdict(points, numeric)
    if prefill_receipts:
        summary["prefill"] = {
            "m_grid": list(PREFILL_M_GRID), "weights": dict(PREFILL_WEIGHTS),
            "aggregates": prefill_aggregates,
            "verdict": prefill_verdict(prefill_points, numeric, prefill_directions),
        }
    path = archive / "summary.json"
    path.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"wrote": str(path),
                      "verdict": summary.get("verdict"),
                      "knob_verdict": summary.get("knob_verdict"),
                      "prefill_verdict": (summary.get("prefill") or {}).get("verdict"),
                      "reconciliation": summary.get("reconciliation"),
                      "aggregates": summary["aggregates"]}, indent=1, sort_keys=True))
    return 0


def check_config(path):
    path = Path(path).expanduser()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    cfg = json.loads(path.read_text())
    cfg = cfg.get("text_config", cfg)
    try:
        derived = shapes_from_text_config(cfg)
        ok, error = True, None
    except Exception as exc:
        derived, ok, error = None, False, f"{type(exc).__name__}: {exc}"
    print(json.dumps({"path": str(path), "sha256": digest, "frozen_sha256": CONFIG_SHA256,
                      "sha_match": digest == CONFIG_SHA256, "ok": ok, "error": error,
                      "derived": derived}, indent=1, sort_keys=True))
    return 0 if ok and digest == CONFIG_SHA256 else 2


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _iso():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plan", action="store_true", help="print the frozen plan (no MLX)")
    parser.add_argument("--check-config", metavar="CONFIG")
    parser.add_argument("--window", action="store_true", help="driver: one outer lock, guarded children")
    parser.add_argument("--one", action="store_true", help="measure one process (child)")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--selftest", action="store_true", help="CPU-only code-path check (no Metal)")
    parser.add_argument("--execute", action="store_true", help="required with --window for the device")
    parser.add_argument("--arm", default="ladder", choices=sorted(ARMS))
    parser.add_argument("--direction", default="fwd", choices=("fwd", "rev"))
    parser.add_argument("--archive")
    parser.add_argument("--out")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)

    if args.check_config:
        return check_config(args.check_config)
    if args.selftest:
        return selftest()
    if args.summarize:
        if not args.archive:
            parser.error("--summarize needs --archive")
        return summarize(args.archive)
    if args.one:
        if not args.archive or not args.out:
            parser.error("--one needs --archive and --out")
        receipt = Runner(args.arm, args.direction, args.archive, args.out).run()
        return 0
    if args.window:
        if not args.execute:
            print(json.dumps({"plan": plan_json(), "arm": args.arm,
                              "schedule": ARMS[args.arm],
                              "budget_s": ARM_BUDGET_S[args.arm]}, indent=1, sort_keys=True))
            return 0
        if not args.archive:
            parser.error("--window --execute needs --archive")
        return drive(args)
    print(json.dumps(plan_json(), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
