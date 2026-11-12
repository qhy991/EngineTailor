#!/usr/bin/env python3
"""Round-47 GDN inspection analysis (issue #322). CPU-only; reads the probe JSONs.

Inputs
  forward-T480.json : coarse (one fence per slot) + fine (one fence per operator) passes
  micro-T480.json   : isolated / gpu-only / graph-build clocks, null-kernel launch, BF16 GEMM
                      ceiling, chunked-scan arms, recurrence T scaling

Attribution rule (fixed in runs/clef-gdn-inspection-20261112/META.md before measuring):

  the fine pass fences every operator, so relative to the coarse pass it carries one extra
  fence on each of (n_ops - 1) boundaries. `f` is solved from the run itself
  (sum(fine) - coarse) / (n_ops - 1) and cross-checked against the null kernel's
  isolated - gpu difference. Per-operator GPU cost is fine_i - f, rescaled so the sum equals
  the coarse one-fence slot.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

PROJ = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]
REC = ["recurrence"]
PREP = ["conv", "silu", "split_views", "rms_q", "scale_q", "rms_k", "scale_k",
        "g_beta", "state_zeros", "norm_rms", "norm_swiglu"]
VIEWS = ["z_reshape", "out_reshape"]
# GPU dispatches per operator, read from m4a012._g20_linear / create_gdn_core:
DISPATCH = {
    "in_proj_qkv": 5, "in_proj_z": 5, "out_proj": 5,   # pad + decode_lo + gemm_lo + decode_hi + gemm_hi
    "in_proj_b": 1, "in_proj_a": 1,                   # quantized_matmul (+ bias add fused by MLX)
    "z_reshape": 0, "split_views": 0, "out_reshape": 0,
    "conv": 1, "silu": 1, "rms_q": 1, "scale_q": 1, "rms_k": 1, "scale_k": 1,
    "g_beta": 1,          # @mx.compile(shapeless) elementwise chain
    "state_zeros": 1, "recurrence": 1,
    "norm_rms": 1, "norm_swiglu": 1,                  # @mx.compile(shapeless) swiGLU
}
# micro per-op keys that cover more than one fine operator
MICRO_COVERS = {"rms_pair": ["rms_q", "rms_k"], "scale_pair": ["scale_q", "scale_k"],
                "norm_pair": ["norm_rms", "norm_swiglu"]}


def median(values):
    return statistics.median(values)


def summarize(forward, micro):
    out = {}
    nat = [p["wall_ms"] for p in forward["natural"]]
    W = median(nat)
    out["wall_ms_median"] = W
    out["wall_ms_all"] = nat
    layers_n = len(forward["gdn_layers"])
    out["t_actual"] = forward["t_actual"]
    out["padded_rows"] = forward["padded_rows"]
    out["gdn_layers"] = layers_n

    # ---- coarse slots -----------------------------------------------------------
    rows = []
    for value in forward["coarse"].values():
        rows.extend(value if isinstance(value, list) else [])
    slot_rows = {}
    for r in rows:
        slot_rows.setdefault(r["slot"], []).append((r["layer"], r["ms"]))
    slots = {}
    for key, pairs in slot_rows.items():
        per_layer = {}
        for li, ms in pairs:
            per_layer.setdefault(li, []).append(ms)
        med = {li: median(v) for li, v in per_layer.items()}
        slots[key] = {"n": len(med), "sum_ms": round(sum(med.values()), 2),
                      "ms_per_layer_median": round(median(list(med.values())), 3),
                      "per_layer": {int(k): round(v, 4) for k, v in med.items()}}
    out["coarse_slots"] = slots
    accounted = sum(s["sum_ms"] for s in slots.values())
    out["coarse_accounted_ms"] = round(accounted, 2)
    out["coarse_residual_ms"] = round(W - accounted, 2)
    out["coarse_residual_pct"] = round(100 * (W - accounted) / W, 2)

    # ---- fine attribution -------------------------------------------------------
    fine = forward["fine"]
    ops = fine["ops"]
    by_layer = fine["by_layer"]
    gdn_coarse = slots["gdn"]["per_layer"]
    fences = []
    for li, rec in by_layer.items():
        s = sum(float(rec[op]) for op in ops)
        if int(li) in gdn_coarse:
            fences.append((s - gdn_coarse[int(li)]) / (len(ops) - 1))
    f = round(median(fences), 4)
    out["fence_ms_estimate"] = f
    out["fence_per_layer_spread"] = [round(x, 3) for x in fences]
    out["fence_from_micro_ms"] = round(
        micro["null_kernel"]["isolated_fenced_ms"] - micro["null_kernel"]["gpu_ms_per_launch"], 4)

    attributed = {}
    for op in ops:
        attributed[op] = median([float(rec[op]) for rec in by_layer.values()]) - f
    # views produce no dispatch: they carry no GPU cost and are excluded from the scale
    true_layer_sum = sum(v for k, v in attributed.items() if k not in VIEWS)
    slot = median(list(gdn_coarse.values()))
    scale = (slot - f) / true_layer_sum if true_layer_sum else 1.0
    attributed = {op: (0.0 if op in VIEWS else round(max(0.0, v) * scale, 4))
                  for op, v in attributed.items()}
    out["rescale"] = round(scale, 4)
    out["per_op_layer_ms"] = attributed

    def group(names):
        return round(sum(attributed[n] for n in names), 4)

    P_layer, R_layer = group(PROJ), group(REC)
    E_layer = group(PREP)
    out["groups"] = {
        "projections": {"ms_per_layer": P_layer, "ms_total": round(P_layer * layers_n, 1),
                        "pct_of_gdn": round(100 * P_layer / slot, 1),
                        "pct_of_wall": round(100 * P_layer * layers_n / W, 1),
                        "detail": {n: attributed[n] for n in PROJ}},
        "recurrence": {"ms_per_layer": R_layer, "ms_total": round(R_layer * layers_n, 1),
                       "pct_of_gdn": round(100 * R_layer / slot, 1),
                       "pct_of_wall": round(100 * R_layer * layers_n / W, 1)},
        "operand_prep": {"ms_per_layer": E_layer, "ms_total": round(E_layer * layers_n, 1),
                         "pct_of_gdn": round(100 * E_layer / slot, 1),
                         "pct_of_wall": round(100 * E_layer * layers_n / W, 1),
                         "detail": {n: attributed[n] for n in PREP + VIEWS}},
        "gdn_slot_fenced": {"ms_per_layer": round(slot, 3),
                            "ms_total": round(slot * layers_n, 1),
                            "pct_of_wall": round(100 * slot * layers_n / W, 1)},
        "chain_total_ms_per_layer": round(P_layer + R_layer + E_layer, 3),
    }

    # ---- scheduling / fixed overhead -------------------------------------------
    per_layer_dispatches = sum(DISPATCH[o] for o in ops)
    total_dispatches = per_layer_dispatches * layers_n
    launch = micro["null_kernel"]["gpu_ms_per_launch"]
    S = total_dispatches * launch
    out["scheduling"] = {
        "dispatch_ops_per_layer": len(ops), "dispatches_per_layer": per_layer_dispatches,
        "dispatches_per_request": total_dispatches,
        "null_launch_gpu_ms": launch,
        "null_isolated_fenced_ms": micro["null_kernel"]["isolated_fenced_ms"],
        "null_build_ms": micro["null_kernel"]["build_ms_per_call"],
        "fixed_overhead_ms": round(S, 3),
        "fixed_overhead_pct_of_wall": round(100 * S / W, 3),
        "fixed_overhead_pct_of_gdn": round(100 * S / slot / layers_n, 3),
        "gate_1_threshold_ms": round(0.10 * W, 1),
        "gate_1_pass": bool(S >= 0.10 * W),
    }
    # GPU-only per-op sum, an independent check on the coarse slot
    gpu_per_op = {}
    for key, rec in micro["per_op"].items():
        if key in ("shipped_core", "gdn_slot"):
            continue
        gpu_per_op[key] = rec["gpu_ms"]
    gpu_layer = 0.0
    for key, value in gpu_per_op.items():
        if key in MICRO_COVERS:
            gpu_layer += value
        else:
            gpu_layer += value
    out["scheduling"]["gpu_per_op_sum_per_layer"] = round(gpu_layer, 3)
    out["scheduling"]["coarse_slot_per_layer"] = round(slot, 3)
    out["scheduling"]["gpu_sum_over_slot"] = round(gpu_layer / slot, 3)
    out["micro_per_op"] = micro["per_op"]

    # ---- projection rate -------------------------------------------------------
    shape = forward["chain_shape"]
    hidden = shape["hidden"] * 8  # Q4 weight rows store K/8 uint32 words (group-64, 4-bit)
    out["hidden_elems"] = hidden
    flops_layer = 2 * out["padded_rows"] * hidden * (
        shape["in_proj_qkv_rows"] + shape["in_proj_z_rows"] + shape["out_proj_rows"])
    P_total = P_layer * layers_n
    ceil = micro["bf16_gemm_ceiling"]
    ceil_best = max(v["tflops"] for v in ceil.values())
    rate = flops_layer * layers_n / (P_total * 1e9)
    recoverable = P_total * (1 - rate / ceil_best)
    out["projection_rate"] = {
        "flops_per_layer_gflop": round(flops_layer / 1e9, 2),
        "flops_per_request_tflop": round(flops_layer * layers_n / 1e12, 3),
        "measured_tflops": round(rate, 3),
        "ceiling": ceil, "ceiling_tflops_best": ceil_best,
        "occupancy_vs_ceiling": round(rate / ceil_best, 4),
        "recoverable_ms": round(recoverable, 1),
        "recoverable_pct_of_wall": round(100 * recoverable / W, 1),
        "padding_waste_pct": round(100 * (1 - out["t_actual"] / out["padded_rows"]), 2),
        "gate_3_eligible": bool(P_total >= 0.90 * slot * layers_n
                                and rate / ceil_best <= 0.85
                                and recoverable >= 0.05 * W),
        "projection_share_of_slot": round(P_layer / slot, 4),
    }
    out["projection_rate"]["gate_4_stop"] = bool(
        not out["scheduling"]["gate_1_pass"]
        and R_layer * layers_n < 0.10 * (slot * layers_n)
        and rate / ceil_best > 0.85)

    # ---- chunked scan -----------------------------------------------------------
    rec_micro = micro["per_op"]["recurrence"]
    arms = []
    best = 0.0
    for arm in micro["chunked"]:
        if "error" in arm:
            arms.append(arm)
            continue
        speed = rec_micro["gpu_ms"] / arm["gpu_ms"] if arm["gpu_ms"] else 0
        isolated_speed = rec_micro["isolated_fenced_ms"] / arm["isolated_fenced_ms"]
        entry = dict(arm, speedup_vs_shipped_gpu=round(speed, 3),
                     speedup_vs_shipped_isolated=round(isolated_speed, 3))
        arms.append(entry)
        best = max(best, speed)
    out["chunked"] = {
        "shipped_recurrence": rec_micro, "arms": arms,
        "best_speedup_gpu": round(best, 3),
        "recursion_share_of_slot": round(R_layer / slot, 4),
        "gate_2_pass": bool(R_layer / slot >= 0.50 and best >= 2.0),
        "ceiling_ms_if_2x": round(R_layer * layers_n / 2, 2),
        "ceiling_pct_of_wall_if_2x": round(100 * (R_layer * layers_n / 2) / W, 2),
    }

    # ---- recurrence T scaling ---------------------------------------------------
    out["recurrence_scaling"] = micro.get("recurrence_scaling", [])
    for row in out["recurrence_scaling"]:
        row["us_per_step_gpu"] = round(1000 * row["gpu_ms"] / row["T"], 3)
        row["gflop_per_layer_est"] = round(6 * 32 * 128 * 128 * row["T"] / 1e9, 3)
        row["tflops_est"] = round(row["gflop_per_layer_est"] / row["gpu_ms"], 3)

    # ---- independent split from the micro GPU-only clocks ------------------------
    mp = micro["per_op"]
    P_micro = (mp["in_proj_qkv"]["gpu_ms"] + mp["in_proj_z"]["gpu_ms"]
               + mp["in_proj_b"]["gpu_ms"] + mp["in_proj_a"]["gpu_ms"] + mp["out_proj"]["gpu_ms"])
    R_micro = mp["recurrence"]["gpu_ms"]
    E_micro = mp["shipped_core"]["gpu_ms"] - R_micro
    slot_gpu = mp["gdn_slot"]["gpu_ms"]
    out["micro_groups"] = {
        "projections_ms_per_layer": round(P_micro, 3),
        "recurrence_ms_per_layer": round(R_micro, 3),
        "operand_prep_ms_per_layer": round(E_micro, 3),
        "gdn_slot_gpu_ms": round(slot_gpu, 3),
        "sum_over_slot": round((P_micro + R_micro + E_micro) / slot_gpu, 4),
        "shares_of_slot": {
            "projections": round(P_micro / slot_gpu, 4),
            "recurrence": round(R_micro / slot_gpu, 4),
            "operand_prep": round(E_micro / slot_gpu, 4)},
    }

    out["twin_validation"] = forward["twin_validation"], micro.get("twin_validation")
    out["guards"] = forward["guards"], micro["guards"]
    out["load"] = forward["load"], micro["load"]
    out["memory"] = forward.get("memory"), micro.get("memory")
    out["disk_free_gib"] = {"forward_start": forward.get("disk_free_gib_start"),
                            "forward_end": forward.get("disk_free_gib_end"),
                            "micro_start": micro.get("disk_start"), "micro_end": micro.get("disk_end")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forward", required=True)
    ap.add_argument("--micro", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    forward = json.loads(Path(args.forward).read_text())
    micro = json.loads(Path(args.micro).read_text())
    summary = summarize(forward, micro)
    Path(args.out).write_text(json.dumps(summary, indent=1, sort_keys=True))
    for key in ("groups", "scheduling", "projection_rate", "chunked", "recurrence_scaling",
                "fence_ms_estimate", "fence_from_micro_ms", "coarse_residual_pct"):
        print(f"--- {key}\n{json.dumps(summary[key], indent=1, sort_keys=True) if not isinstance(summary[key], float) else summary[key]}")


if __name__ == "__main__":
    main()
