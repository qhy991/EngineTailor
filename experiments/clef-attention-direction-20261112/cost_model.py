#!/usr/bin/env python3
"""Round 46 attention cost model (CPU only; no device, no model load).

Calibrates the attention segment's internal split against the two measured
anchors from round 45 (T=480 and T=1850), then prices the same-math ceiling of
each attention path at the registered workload lengths.

Inputs are measured values only:
  * round 45 fenced window decomposition: attention 179.6 ms @ T=480,
    725.4 ms @ T=1850; natural wall 1552 / 5430 ms.
  * measured attainable BF16 GEMM peak on the same M4 / MLX 0.32.3: 3.609
    TFLOP/s (qwen-image round 8; must be re-measured by the probe).
  * registered length suite token counts: 367/400/405/434/448/853/1873/3514.

The one free parameter is the non-matmul residual at T=480 (`--other-480`,
default 10 ms: norms, RoPE, gate, input pad, launches over 8 layers). The
report brackets it at 5/10/20 ms; the SDPA term is insensitive to it because
the second anchor pins the quadratic component.

No timing is performed here. The script exists so the arithmetic in RESULT.md
is reproducible on CPU.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ANCHOR_T = (480.0, 1850.0)
ANCHOR_ATTN = (179.6, 725.4)       # ms, 8 attention layers, fenced window sums
ANCHOR_WALL = (1552.0, 5430.0)     # ms, natural request wall
PEAK_TFLOPS = 3.609                # measured attainable BF16 GEMM peak, same box
HIDDEN = 4096
PROJ_COLS = 8192 + 1024 + 1024 + 4096  # q(query+gate) + k + v + o per layer
Q_HEADS = 16
D_HEAD = 256
LAYERS = 8
REGISTERED_T = (448, 853, 1873, 3514)  # the four registered length strata
A_A_FLOOR = {                          # #309 ABBA A/A floor by stratum, wall %
    "0-511": 1.87,
    "512-1023": 1.64,
    "1024-2047": 1.38,
    "2048-4096": 0.81,
}


def pad64(t: float) -> int:
    return int(math.ceil(t / 64.0) * 64)


def proj_flops(t: float) -> float:
    """FLOPs of the four attention projection GEMMs, 8 layers."""
    return 2.0 * LAYERS * pad64(t) * HIDDEN * PROJ_COLS


def sdpa_flops(t: float) -> float:
    """Full QK^T + AV FLOPs, 8 layers. A causal kernel does ~half; both are
    reported so the convention is explicit."""
    return 4.0 * LAYERS * Q_HEADS * t * t * D_HEAD


def wall_model(t: float) -> float:
    """Linear fit through the two measured natural walls (approximate: the
    request wall is not exactly affine in T; used only for a wall share)."""
    slope = (ANCHOR_WALL[1] - ANCHOR_WALL[0]) / (ANCHOR_T[1] - ANCHOR_T[0])
    return ANCHOR_WALL[0] + slope * (t - ANCHOR_T[0])


def decompose(other_480: float) -> dict:
    t1, t2 = ANCHOR_T
    a1, a2 = ANCHOR_ATTN
    rm = pad64(t2) / pad64(t1)          # linear projection growth (padded rows)
    rq = (t2 / t1) ** 2                 # quadratic SDPA growth
    rl = t2 / t1                        # linear non-matmul growth
    p_plus_s = a1 - other_480
    # a2 = P*rm + S*rq + other_480*rl ; P = p_plus_s - S
    s1 = (a2 - other_480 * rl - rm * p_plus_s) / (rq - rm)
    p1 = p_plus_s - s1
    return {
        "other_480_ms": round(other_480, 3),
        "proj_480_ms": round(p1, 3),
        "sdpa_480_ms": round(s1, 3),
        "proj_1850_ms": round(p1 * rm, 3),
        "sdpa_1850_ms": round(s1 * rq, 3),
        "other_1850_ms": round(other_480 * rl, 3),
        "proj_eff_tflops": round(proj_flops(t1) / p1 / 1e9, 3),
        "sdpa_full_eff_tflops": round(sdpa_flops(t1) / s1 / 1e9, 3),
        "sdpa_causal_eff_tflops": round(sdpa_flops(t1) / 2.0 / s1 / 1e9, 3),
        "proj_occupancy": round(proj_flops(t1) / p1 / 1e9 / PEAK_TFLOPS, 3),
        "sdpa_occupancy": round(sdpa_flops(t1) / 2.0 / s1 / 1e9 / PEAK_TFLOPS, 3),
        "reconstructed_1850_ms": round(p1 * rm + s1 * rq + other_480 * rl, 1),
        "measured_1850_ms": ANCHOR_ATTN[1],
    }


def table(other_480: float) -> list[dict]:
    d = decompose(other_480)
    p1, s1, o1 = d["proj_480_ms"], d["sdpa_480_ms"], d["other_480_ms"]
    rows = []
    for t in sorted(set(REGISTERED_T) | set(int(x) for x in ANCHOR_T)):
        rm = pad64(t) / pad64(ANCHOR_T[0])
        p = p1 * rm
        s = s1 * (t / ANCHOR_T[0]) ** 2
        o = o1 * (t / ANCHOR_T[0])
        total = p + s + o
        wall = wall_model(t)
        if t in ANCHOR_T:
            wall = ANCHOR_WALL[ANCHOR_T.index(t)]
        p_share_wall = p / wall * 100.0
        s_share_wall = s / wall * 100.0
        a_share_wall = total / wall * 100.0
        proj_eff = proj_flops(t) / p / 1e9
        sdpa_real = sdpa_flops(t) / 2.0 / s / 1e9
        ceil_p = max(0.0, 1.0 - proj_eff / PEAK_TFLOPS) * p_share_wall
        ceil_s = max(0.0, 1.0 - sdpa_real / PEAK_TFLOPS) * s_share_wall
        rows.append({
            "T": t,
            "pad_M": pad64(t),
            "wall_ms_model": round(wall, 1),
            "attention_ms": round(total, 1),
            "attention_share_wall_pct": round(a_share_wall, 2),
            "proj_ms": round(p, 1),
            "sdpa_ms": round(s, 1),
            "other_ms": round(o, 1),
            "proj_share_attention_pct": round(p / total * 100.0, 1),
            "sdpa_share_attention_pct": round(s / total * 100.0, 1),
            "proj_share_wall_pct": round(p_share_wall, 2),
            "sdpa_share_wall_pct": round(s_share_wall, 2),
            "proj_eff_tflops": round(proj_eff, 2),
            "proj_occupancy_pct": round(proj_eff / PEAK_TFLOPS * 100.0, 1),
            "sdpa_real_eff_tflops": round(sdpa_real, 2),
            "sdpa_occupancy_pct": round(sdpa_real / PEAK_TFLOPS * 100.0, 1),
            "proj_ceiling_wall_pct": round(ceil_p, 2),
            "sdpa_ceiling_wall_pct": round(ceil_s, 2),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--other-480", type=float, default=10.0,
                    help="non-matmul residual at T=480 in ms (default 10)")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent / "cost_model.json")
    args = ap.parse_args()

    bracket = {str(o): decompose(o) for o in (5.0, 10.0, 20.0)}
    payload = {
        "inputs": {
            "anchor_attention_ms": dict(zip(map(str, ANCHOR_T), ANCHOR_ATTN)),
            "anchor_wall_ms": dict(zip(map(str, ANCHOR_T), ANCHOR_WALL)),
            "peak_tflops": PEAK_TFLOPS,
            "proj_cols_per_layer": PROJ_COLS,
            "q_heads": Q_HEADS,
            "head_dim": D_HEAD,
            "attention_layers": LAYERS,
            "registered_T": list(REGISTERED_T),
            "a_a_floor_wall_pct": A_A_FLOOR,
        },
        "decomposition_central": decompose(args.other_480),
        "decomposition_bracket": bracket,
        "table_central": table(args.other_480),
        "note": ("Modeled, not measured: no device run. The SDPA term is pinned "
                 "by the two-anchor growth ratio and is insensitive to the "
                 "residual; the projection efficiency follows from the residual "
                 "assumption. The probe in RESULT.md measures this split."),
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.out}")
    print(f"decomposition: {json.dumps(payload['decomposition_central'])}")
    cols = ["T", "pad_M", "attention_ms", "attention_share_wall_pct",
            "proj_share_attention_pct", "sdpa_share_attention_pct",
            "proj_occupancy_pct", "sdpa_occupancy_pct",
            "proj_ceiling_wall_pct", "sdpa_ceiling_wall_pct"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join(["---:"] * len(cols)) + "|")
    for r in payload["table_central"]:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")


if __name__ == "__main__":
    main()
