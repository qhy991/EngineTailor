# SPDX-License-Identifier: Apache-2.0
"""TASK native-stage2-timeline-a: build timeline-summary.json (per-phase timing, roofline floors, gaps) from
inproc-prod.json (production env) and inproc-gpu1cb.json (one command buffer per eval). CPU only.
Usage: summarize.py RUN_DIR"""
import json
import statistics as st
import sys
from pathlib import Path

R = Path(sys.argv[1])
P = json.loads((R / "inproc-prod.json").read_text())
G = json.loads((R / "inproc-gpu1cb.json").read_text()) if (R / "inproc-gpu1cb.json").exists() else None
A = P["accounting"]
RF = P["roofline"]
BW = max(RF["copy_neg_bf16_4GiB"]["GBps_best"], RF["sum_bf16_4GiB"]["GBps_best"]) * 1e9
MM_BF16 = max(v["TFLOPs_best"] for k, v in RF.items() if k.startswith("matmul_bf16")) * 1e12
MM_EXP = max(v["TFLOPs_best"] for k, v in RF.items() if k.startswith("experts_prefill")) * 1e12
SDPA = RF["sdpa_q2048_kv100352_h24_kv8_d128"]["TFLOPs_best"] * 1e12
# unique-expert fraction of the L = 3 exact verify rows (s2u4-salvage/r0/price-verify.json, re-used, not re-measured)
UNIQ = {"e1k": 0.698, "e100k": 0.6764}
WIN = A["sliding_window"]
KVP = A["kv_bytes_per_pos_per_visit"]


def kv_bytes(ctx):
    return A["sliding_visits"] * min(ctx, WIN) * KVP + A["full_attention_visits"] * ctx * KVP


def verify_bytes(pid, ctx):
    d = {"dense": A["dense_bytes_per_token_pass"],
         "experts_unique_L3": 3 * UNIQ[pid] * A["expert_bytes_per_token_8of128"],
         "lm_head_verify": A["lm_head_bytes"], "kv_read": kv_bytes(ctx),
         "draft_module": A["draft_module_bytes"], "draft_lm_head": A["lm_head_bytes"]}
    d["total"] = sum(d.values())
    return d


def step_bytes(ctx):
    d = {"dense": A["dense_bytes_per_token_pass"], "experts_8": A["expert_bytes_per_token_8of128"],
         "lm_head": A["lm_head_bytes"], "kv_read": kv_bytes(ctx)}
    d["total"] = sum(d.values())
    return d


out = {"instrument": "in-process (xctrace blocked in worker seatbelt): production cycle split + one-command-buffer "
                     "encode/wait (MLX_MAX_OPS_PER_BUFFER = MLX_MAX_MB_PER_BUFFER = 1e6)",
       "commit": P["commit"], "achievable": {"bandwidth_GBps": BW / 1e9, "bf16_matmul_TFLOPs": MM_BF16 / 1e12,
                                            "expert_gather_qmm_prefill_TFLOPs": MM_EXP / 1e12,
                                            "sdpa_chunk_shape_TFLOPs": SDPA / 1e12},
       "accounting": {k: v for k, v in A.items() if k != "layers"}, "phases": {}}

for pid, key, ctx in (("e1k", "a_e1k_untraced", 1024 + 128), ("e100k", "b_e100k_untraced", 102400 + 64)):
    p = P["phases"][key]
    vb = verify_bytes(pid, ctx)
    floor_cycle = vb["total"] / BW
    sb = step_bytes(ctx)
    ph = {"context_mid": ctx, "prod": {k: p[k] for k in ("tpot_ms_minus_pause", "cycle_ms_median", "build_ms_median",
                                                          "encode_ms_median", "wait_ms_median", "host_ms_median",
                                                          "tokens_per_cycle", "cycles", "ttft_s", "tokens_sha")},
          "verify_cycle_bytes": vb, "verify_cycle_floor_ms": 1000 * floor_cycle,
          "per_token_floor_ms_at_measured_acceptance": 1000 * floor_cycle / p["tokens_per_cycle"],
          "mtp_off_step_bytes": sb, "mtp_off_step_floor_ms": 1000 * sb["total"] / BW,
          "wall_over_floor_cycle": p["cycle_ms_median"] / (1000 * floor_cycle)}
    if key == "a_e1k_untraced" and "a_e1k_repeat" in P["phases"]:
        ph["prod_repeat_cycle_ms_median"] = P["phases"]["a_e1k_repeat"]["cycle_ms_median"]
    if G is not None and key in G.get("phases", {}):
        g = G["phases"][key]
        gpu = g["wait_ms_median"]
        ph["gpu1cb"] = {k: g[k] for k in ("cycle_ms_median", "build_ms_median", "encode_ms_median", "wait_ms_median",
                                          "host_ms_median", "tokens_per_cycle", "tokens_sha")}
        ph["verify_gpu_ms"] = gpu
        ph["gpu_over_floor_verify_only"] = gpu / (1000 * (vb["total"] - vb["draft_module"] - vb["draft_lm_head"]) / BW)
        ph["gpu_busy_fraction_est"] = None  # filled below once draft GPU is known
        ph["host_encode_ms_1cb"] = g["encode_ms_median"]
        ph["one_cb_overhead_cycle_ms"] = g["cycle_ms_median"] - p["cycle_ms_median"]
    out["phases"][pid] = ph

c = P["phases"].get("c_e100k_prefill_chunk")
if c:
    rows = 2048
    S0 = 98304
    s_avg = S0 + rows / 2
    fl = {"dense": rows * A["dense_matmul_flops_per_token"], "experts": rows * A["expert_flops_per_token"],
          "attn_full": A["full_attention_visits"] * 4 * rows * s_avg * 24 * 128,
          "attn_sliding": A["sliding_visits"] * 4 * rows * WIN * 24 * 128}
    fl["total"] = sum(fl.values())
    by = {"experts_all": A["expert_bytes_all_experts_all_visits"], "dense": A["dense_bytes_per_token_pass"],
          "kv_read": A["full_attention_visits"] * (S0 + rows) * KVP + A["sliding_visits"] * (WIN + rows) * KVP}
    by["total"] = sum(by.values())
    t_comp = fl["dense"] / MM_BF16 + fl["experts"] / MM_EXP + (fl["attn_full"] + fl["attn_sliding"]) / SDPA
    t_comp_peak = fl["total"] / MM_BF16
    t_bytes = by["total"] / BW
    split = {s["i"]: s for s in c.get("split", [])}
    out["phases"]["e100k_prefill_chunk48"] = {
        "wall_ms": 1000 * c["chunk48_traced_s"], "neighbours_ms": [1000 * c["chunk47_s"], 1000 * c["chunk49_s"]],
        "split_ms": {k: 1000 * v for k, v in split.get(48, {}).items() if k != "i"},
        "flops": fl, "bytes": by, "floor_compute_ms_per_class_achievable": 1000 * t_comp,
        "floor_compute_ms_uniform_bf16_peak": 1000 * t_comp_peak, "floor_bytes_ms": 1000 * t_bytes,
        "floor_ms": 1000 * max(t_comp, t_bytes),
        "wall_over_floor": c["chunk48_traced_s"] / max(t_comp, t_bytes),
        "total_prefill_s_manual_loop": c["total_prefill_s"],
        "chunk_walls_ms_head": [round(1000 * x["wall_s"], 1) for x in c["chunks"][:3]],
        "chunk_walls_ms_tail": [round(1000 * x["wall_s"], 1) for x in c["chunks"][-4:]]}

AB = json.loads((R / "ablate1cb-e1k.json").read_text()) if (R / "ablate1cb-e1k.json").exists() else None
if AB is not None:
    d = AB["draft"]["gpu_ms"]
    out["ablation_e1k_1cb"] = AB
    lm_replay = 0.9889  # s2u4-salvage/r0/price-verify.json replay (the lm_head ablation is non-additive: -2.16 ms)
    e1 = out["phases"]["e1k"]
    e100 = out["phases"]["e100k"]
    ctx_delta = e100["verify_gpu_ms"] - e1["verify_gpu_ms"]
    cls = {"experts": AB["experts"]["gpu_delta_ms"], "dense_gemv": AB["dense"]["gpu_delta_ms"],
           "attention": AB["attn"]["gpu_delta_ms"], "lm_head_replay_s2u4": lm_replay}
    cls["residue_vs_serialized_real"] = AB["real"]["gpu_ms"] - sum(cls.values())
    floors = {"experts": e1["verify_cycle_bytes"]["experts_unique_L3"] / BW * 1e3,
              "dense_gemv": e1["verify_cycle_bytes"]["dense"] / BW * 1e3,
              "attention": e1["verify_cycle_bytes"]["kv_read"] / BW * 1e3,
              "lm_head_replay_s2u4": e1["verify_cycle_bytes"]["lm_head_verify"] / BW * 1e3}
    out["verify_gpu_classes_e1k_ms"] = cls
    out["verify_gpu_class_floor_e1k_ms"] = floors
    out["verify_attention_e100k_est_ms"] = AB["attn"]["gpu_delta_ms"] + ctx_delta
    out["verify_attention_e100k_floor_ms"] = e100["verify_cycle_bytes"]["kv_read"] / BW * 1e3
    for ph in (e1, e100):
        ph["draft_gpu_ms_e1k_1cb"] = d
        ph["gpu_busy_fraction_est"] = (ph["verify_gpu_ms"] + d) / ph["prod"]["cycle_ms_median"]
        ph["host_exposed_ms_est"] = ph["prod"]["cycle_ms_median"] - ph["verify_gpu_ms"] - d
        ph["gpu_over_floor_cycle"] = (ph["verify_gpu_ms"] + d) / ph["verify_cycle_floor_ms"]

(R / "timeline-summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
