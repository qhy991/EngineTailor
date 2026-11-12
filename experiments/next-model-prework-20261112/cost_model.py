#!/usr/bin/env python3
"""CPU-only cost model for the round-47 next-model prework.

No model load, no Metal lock, no device measurement. Every constant below is
either read from the pinned target metadata in this repository or quoted from a
named archived receipt; the arithmetic here only makes those inputs comparable.

Usage: python3 cost_model.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math

GIB = 1 << 30
GB = 1_000_000_000

# --- measured anchors (named receipts) -------------------------------------
GPU_BF16_GEMM_PEAK_TFLOPS = 3.573   # Clef GDN inspection, same-shape BF16 GEMM
DRAM_STREAM_GBPS = 94.2             # MiniCPM5 #244, 4 GB streaming working set
ANE_RATE_TMAC = {                   # qwen-image round 25 / Clef programs
    "35MB": 6.13,
    "82MB": 5.36,
    "151MB": 3.85,
}
M4_HOST_GIB = 16.0

# --- Qwen3.5-4B + DLite, pinned config (851bf6e...) ------------------------
DLITE = dict(
    layers=32, gdn_layers=24, fa_layers=8,
    hidden=2560, inter=9216, vocab=248320,
    heads=16, kv_heads=4, head_dim=256,
    gdn_key_heads=16, gdn_value_heads=32, gdn_head_dim=128,
    draft_params=0.6e9,
)
# per-layer parameter arithmetic
mlp = 3 * DLITE["hidden"] * DLITE["inter"]
gdn = (DLITE["hidden"] * (DLITE["gdn_key_heads"] * DLITE["gdn_head_dim"] * 2
                          + DLITE["gdn_value_heads"] * DLITE["gdn_head_dim"])
       + DLITE["hidden"] * (DLITE["gdn_value_heads"] * DLITE["gdn_head_dim"])
       + 2 * DLITE["hidden"] * 32
       + (DLITE["gdn_value_heads"] * DLITE["gdn_head_dim"]) * DLITE["hidden"])
fa = (DLITE["hidden"] * (DLITE["heads"] * DLITE["head_dim"] * 2)
      + 2 * DLITE["hidden"] * (DLITE["kv_heads"] * DLITE["head_dim"])
      + (DLITE["heads"] * DLITE["head_dim"]) * DLITE["hidden"])
embed = DLITE["vocab"] * DLITE["hidden"]
params = (DLITE["gdn_layers"] * (mlp + gdn) + DLITE["fa_layers"] * (mlp + fa)
          + embed)
weights_bytes = params * 2
draft_bytes = DLITE["draft_params"] * 2
kv_bytes_per_token = 2 * DLITE["fa_layers"] * DLITE["kv_heads"] * DLITE["head_dim"] * 2


def dlite_prefill_flops(t: int) -> dict:
    # Prefill projects logits for the last row only, so the tied lm_head is one
    # row, not T rows: charge it once rather than 2*vocab*hidden*T.
    weight_gemm = 2 * (params - embed) * t + 2 * embed
    attn = 4 * DLITE["fa_layers"] * t * t * DLITE["heads"] * DLITE["head_dim"]
    return {"weight_gemm_tflop": weight_gemm / 1e12,
            "attention_tflop": attn / 1e12,
            "total_tflop": (weight_gemm + attn) / 1e12}


def dlite_ane_share(t: int, frac: float, rate_tmac: float) -> dict:
    """Idealised overlap: ANE runs `frac` of the MLP while the GPU runs the rest."""
    mlp_flop = 2 * (DLITE["gdn_layers"] + DLITE["fa_layers"]) * mlp * t
    gpu_only = dlite_prefill_flops(t)["total_tflop"]
    gpu_mlp = mlp_flop / 1e12 / GPU_BF16_GEMM_PEAK_TFLOPS
    gpu_non_mlp = gpu_only - mlp_flop / 1e12
    gpu_non_mlp_s = gpu_non_mlp / GPU_BF16_GEMM_PEAK_TFLOPS
    ane_s = (mlp_flop / 2) * frac / (rate_tmac * 1e12)
    wall = max(gpu_non_mlp_s + (1 - frac) * gpu_mlp, ane_s)
    base = gpu_only / GPU_BF16_GEMM_PEAK_TFLOPS
    return {"fraction": frac, "ane_s": ane_s, "gpu_non_mlp_s": gpu_non_mlp_s,
            "gpu_mlp_s": gpu_mlp, "wall_s": wall, "base_s": base,
            "prefill_gain": 1 - wall / base}


# --- timing cases: stock output length (reference/originals.json) and the
#     candidate's measured kept tokens/round (runs/dlite-compose) -----------
DLITE_TIMING = [
    # id, prompt tokens, stock output tokens, candidate kept/round, weight
    ("tool-zh-search", 407, 39, 1.90, 0.075),
    ("tool-en-route", 85, 23, 3.67, 0.075),
    ("code-zh-fix", 78, 18, 3.40, 0.075),
    ("code-en-test", 89, 79, 4.59, 0.075),
    ("retrieve-en-summary", 133, 75, 3.36, 0.100),
    ("history-zh-plan", 172, 50, 1.96, 0.100),
    ("qwen35_4b-agent-4096", 4096, 124, 4.56, 0.150),
    ("qwen35_4b-agent-8192", 8192, 126, 4.63, 0.150),
    ("qwen35_4b-documents-2048", 2048, 256, 2.74, 0.100),
    ("qwen35_4b-documents-8192", 8192, 256, 2.66, 0.100),
]
# measured round walls: documents-2K 157.7 ms, agent-8K 183.1 ms
ROUND_WALL = lambda t: max(130.0, 157.7 + (t - 2048) * (183.1 - 157.7) / 6144)


def dlite_case_split() -> dict:
    rows = []
    for cid, pt, out, kept, weight in DLITE_TIMING:
        rounds = math.ceil(out / kept)
        wall = ROUND_WALL(pt)
        decode = rounds * wall
        rows.append({"id": cid, "prompt": pt, "out": out, "kept": kept,
                     "rounds": rounds, "round_ms": round(wall, 1),
                     "decode_ms": round(decode, 1), "weight": weight})
    # second pass needs the measured total; keep totals in a sibling table
    totals = {
        "tool-zh-search": 3410.7, "tool-en-route": 1058.9,
        "code-zh-fix": 947.9, "code-en-test": 2383.3,
        "retrieve-en-summary": 3157.3, "history-zh-plan": 3526.1,
        "qwen35_4b-agent-4096": 13400.4, "qwen35_4b-agent-8192": 24391.8,
        "qwen35_4b-documents-2048": 16382.9, "qwen35_4b-documents-8192": 33536.1,
    }
    weighted_prefill = 0.0
    for r in rows:
        total = totals[r["id"]]
        prefill = max(0.0, total - r["decode_ms"])
        r["total_ms"] = total
        r["prefill_ms"] = round(prefill, 1)
        r["prefill_share"] = round(prefill / total, 3)
        weighted_prefill += r["weight"] * prefill / total
    return {"cases": rows, "weighted_prefill_share": round(weighted_prefill, 3)}


def dlite_memory() -> dict:
    out = {"weights_gib": weights_bytes / GIB, "draft_gib": draft_bytes / GIB,
           "kv_8k_gib": 8192 * kv_bytes_per_token / GIB,
           "kv_32k_gib": 32768 * kv_bytes_per_token / GIB,
           "kv_262k_gib": 262144 * kv_bytes_per_token / GIB}
    mlp_bytes = mlp * 2
    ane = {}
    for label, frac, precision in [("fp16_25", .25, 1.0), ("fp16_50", .50, 1.0),
                                   ("fp16_100", 1.0, 1.0), ("int8_50", .50, .5)]:
        prog_mb = mlp_bytes * frac * precision / 1e6
        wired_mb = 0.994 * prog_mb + 44.7
        ane[label] = {"program_mb": round(prog_mb, 1),
                      "wired_gib_32l": round(wired_mb * 32 / 1024, 2)}
    out["ane"] = ane
    return out


def minicpm5() -> dict:
    # 42 layers, hidden 2048, intermediate 6144, 16 Q / 2 KV; 4.0 GB BF16.
    step_gb = 4.5
    return {"layers": 42, "weights_gb": 4.0,
            "decode_step_gb": step_gb,
            "decode_dram_floor_ms": step_gb / DRAM_STREAM_GBPS * 1000,
            "prefix_reuse_oracle_pct": 7.19,
            "prefix_multi_turn_pct": 3.71,
            "prefix_system_pct": 2.27}


def qwen38() -> dict:
    weights = 55563006776
    kv = 2 * 16 * 4 * 256 * 2 * 262144
    return {"weights_gib": round(weights / GIB, 2),
            "kv_256k_gib": round(kv / GIB, 2),
            "min_host_gib": math.ceil((weights + kv) / GIB) + 8,
            "layers": 64, "fa_layers": 16}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    result = {
        "dlite": {
            "params_b": round(params / 1e9, 3),
            "weights_gib": round(weights_bytes / GIB, 2),
            "mlp_params_m": round(mlp / 1e6, 1),
            "gdn_params_m": round(gdn / 1e6, 1),
            "fa_params_m": round(fa / 1e6, 1),
            "prefill_8k": {k: round(v, 2) for k, v in dlite_prefill_flops(8192).items()},
            "prefill_32k": {k: round(v, 2) for k, v in dlite_prefill_flops(32768).items()},
            "ane_share_8k": [dlite_ane_share(8192, f, r) for f, r in
                             [(0.25, 6.13), (0.50, 5.36), (1.00, 3.85)]],
            "case_split": dlite_case_split(),
            "memory": dlite_memory(),
        },
        "minicpm5": minicpm5(),
        "qwen38": qwen38(),
        "anchors": {"gpu_bf16_gemm_peak_tflops": GPU_BF16_GEMM_PEAK_TFLOPS,
                    "dram_stream_gbps": DRAM_STREAM_GBPS,
                    "m4_host_gib": M4_HOST_GIB},
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.json:
        with open(args.json, "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
