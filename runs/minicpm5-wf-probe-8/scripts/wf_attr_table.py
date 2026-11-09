#!/usr/bin/env python3
"""Stage A — the per-layer attribution table (round 29 deliverable 1).

Four subcommands, run as separate processes so no stage's residency leaks into
another's measurement:

  oracle   FP64 oracle per layer on the captured production MLP inputs, plus
           the FP32 intermediate maxima the scale diagnostics need, plus the
           incumbent GPU BF16 MLP's rel-RMSE (MLX, no ANE involved).
  ane fp16 | ane int8
           one precision per process: load each layer's compiled program, run
           the capture through it in PAD tiles exactly as the wavefront feeds
           it (fixed 2**8 input scale), score against the saved oracle.
  merge    join the partials into attr-table.json with budget and x_budget
           per READING-RULES (budget = 1.05 x max(gpu_bf16, ane_fp16)).

The ANE subcommands load one program at a time and del+gc after scoring, so
wired pages track one program, not 42.
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, os.environ["WF_SCRIPTS"])
import probe_common as pc  # noqa: E402
from ane_program import PROGRAM_NAME, gpu_mlp_bf16  # noqa: E402

OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-attr8"))
CELL = "retrieve-en-exception"   # probe-1/probe-4's convention for the table
F16_MAX = 65504.0


def layer_rows(x32):
    """Tile row ranges exactly as the K=2 wavefront consumes this capture."""
    rows = x32.shape[0]
    return [(lo, min(lo + pc.PAD, rows)) for lo in range(0, rows, pc.PAD)]


def cmd_oracle():
    import mlx.core as mx
    pc.apply_resource_caps(mx)
    host0 = pc.host_state()
    npz = np.load(OUT / f"capture-all-{CELL}.npz")
    oracle_dir = OUT / "oracle"
    oracle_dir.mkdir(exist_ok=True)
    partial = {}
    for li in range(pc.NLAYERS):
        t0 = time.perf_counter()
        x32 = pc.bf16_bits_to_fp32(npz[f"L{li:02d}"])
        wbits = pc.load_layer_weights_bf16_bits(li)
        w32 = {k: pc.bf16_bits_to_fp32(v) for k, v in wbits.items()}
        want = pc.fp64_mlp(x32, w32)
        np.save(oracle_dir / f"L{li:02d}.npy", want)

        # FP32 intermediates for the scale diagnostics: what the FP16 program
        # must hold at each taped point, against the FP16 ceiling.
        g32 = x32 @ w32["gate_proj"].T
        u32 = x32 @ w32["up_proj"].T
        act32 = g32 / (1.0 + np.exp(-g32)) * u32
        gpu = gpu_mlp_bf16(mx, wbits, x32)
        partial[f"L{li:02d}"] = {
            "oracle_s": round(time.perf_counter() - t0, 2),
            "input_absmax": float(np.abs(x32).max()),
            "input_rms": float(np.sqrt((x32 ** 2).mean())),
            "x256_absmax": float(np.abs(x32).max() * 256.0),
            "g256_absmax": float(np.abs(g32).max() * 256.0),
            "u256_absmax": float(np.abs(u32).max() * 256.0),
            "act256_absmax": float(np.abs(act32).max() * 256.0),
            "gpu_bf16_rel_rmse": pc.rel_rmse(gpu, want),
        }
        if li % 10 == 0 or li == pc.NLAYERS - 1:
            print("ORACLE " + json.dumps({"layer": li,
                                          **{k: round(v, 6) for k, v in
                                             partial[f"L{li:02d}"].items()}}),
                  flush=True)
    (OUT / "attr-oracle.json").write_text(json.dumps(
        {"cell": CELL, "layers": partial,
         "device_stop_reason": pc.device_stop_reason(host0, pc.host_state())},
        indent=1, default=str) + "\n")
    print("ORACLE_JSON " + json.dumps({"layers": len(partial)}), flush=True)


def cmd_ane(precision):
    import coremltools as ct
    from coremltools.models import CompiledMLModel
    host0 = pc.host_state()
    npz = np.load(OUT / f"capture-all-{CELL}.npz")
    partial = {}
    for li in range(pc.NLAYERS):
        compiled = pc.cache_root() / (PROGRAM_NAME[precision].format(li=li, pad=pc.PAD)
                                      + ".mlmodelc")
        if not compiled.exists():
            raise SystemExit(f"{precision} layer {li}: {compiled} missing; "
                             "run the compile suite first")
        model = CompiledMLModel(str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE)
        x32 = pc.bf16_bits_to_fp32(npz[f"L{li:02d}"])
        want = np.load(OUT / "oracle" / f"L{li:02d}.npy")
        got = np.zeros((x32.shape[0], pc.HIDDEN), dtype=np.float32)
        for lo, hi in layer_rows(x32):
            # The wavefront's exact feed: rows x 2**8, cast FP16, NCHW tile.
            buf = np.zeros((pc.PAD, pc.HIDDEN), dtype=np.float32)
            buf[:hi - lo] = x32[lo:hi] * (2.0 ** 8)
            feed = np.ascontiguousarray(buf.T.astype(np.float16)).reshape(
                1, pc.HIDDEN, 1, pc.PAD)
            out = model.predict({"x": feed})
            got[lo:hi] = np.asarray(out["y"], dtype=np.float32)[0, :, 0, :hi - lo].T
        d = got.astype(np.float64) - want
        row_sq = (d ** 2).sum(axis=1)
        order = np.argsort(row_sq)[::-1]
        total_sq = row_sq.sum()
        rows_n = x32.shape[0]
        k1 = max(1, rows_n // 100)
        partial[f"L{li:02d}"] = {
            "rel_rmse": pc.rel_rmse(got, want),
            "worst_row_rel": float(np.max(np.sqrt(row_sq)
                                          / (np.linalg.norm(want, axis=1) + 1e-30))),
            "top1pct_rows_sq_share": float(row_sq[order[:k1]].sum() / total_sq),
            "top10pct_rows_sq_share": float(row_sq[order[:rows_n // 10]].sum() / total_sq),
            "out_absmax": float(np.abs(got).max()),
            "nan_count": int(np.isnan(got).sum()),
            "inf_count": int(np.isinf(got).sum()),
            "compiled_bytes": pc.dir_bytes(compiled),
        }
        print("ANE " + json.dumps({"precision": precision, "layer": li,
                                   **{k: (round(v, 8) if isinstance(v, float) else v)
                                      for k, v in partial[f"L{li:02d}"].items()}}),
              flush=True)
        del model
        gc.collect()
    (OUT / f"attr-{precision}.json").write_text(json.dumps(
        {"cell": CELL, "precision": precision, "layers": partial,
         "device_stop_reason": pc.device_stop_reason(host0, pc.host_state())},
        indent=1, default=str) + "\n")
    print("ANE_JSON " + json.dumps({"precision": precision,
                                    "layers": len(partial)}), flush=True)


def cmd_merge():
    oracle = json.loads((OUT / "attr-oracle.json").read_text())["layers"]
    table = {}
    for li in range(pc.NLAYERS):
        key = f"L{li:02d}"
        row = dict(oracle[key])
        for precision in ("fp16", "int8"):
            part = json.loads((OUT / f"attr-{precision}.json").read_text())["layers"]
            for k, v in part[key].items():
                row[f"ane_{precision}_{k}"] = v
        budget = 1.05 * max(row["gpu_bf16_rel_rmse"], row["ane_fp16_rel_rmse"])
        row["budget"] = budget
        row["x_budget"] = row["ane_int8_rel_rmse"] / budget
        row["fp16_x_budget"] = row["ane_fp16_rel_rmse"] / budget
        table[key] = row
    errs = np.array([r["x_budget"] for r in table.values()])
    summary = {
        "cell": CELL,
        "x_budget_median": float(np.median(errs)),
        "x_budget_max": float(errs.max()),
        "x_budget_worst_layer": max(table, key=lambda k: table[k]["x_budget"]),
        "x_budget_worst_to_median": float(errs.max() / np.median(errs)),
        "layers_over_budget": int((errs > 1.0).sum()),
        "layers_fp16_over_budget": int(sum(r["fp16_x_budget"] > 1.0
                                           for r in table.values())),
        "any_nan_inf": any(r["ane_int8_nan_count"] or r["ane_int8_inf_count"]
                           or r["ane_fp16_nan_count"] or r["ane_fp16_inf_count"]
                           for r in table.values()),
        "any_f16_ceiling_breach": any(
            max(r["x256_absmax"], r["g256_absmax"], r["u256_absmax"],
                r["act256_absmax"]) > F16_MAX for r in table.values()),
    }
    (OUT / "attr-table.json").write_text(json.dumps(
        {"cell": CELL, "summary": summary, "layers": table},
        indent=1, default=str) + "\n")
    print("ATTR_TABLE_JSON " + json.dumps(summary, default=str), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("oracle", "ane", "merge"):
        raise SystemExit("usage: wf_attr_table.py oracle | ane {fp16,int8} | merge")
    if sys.argv[1] == "oracle":
        cmd_oracle()
    elif sys.argv[1] == "ane":
        cmd_ane(sys.argv[2])
    else:
        cmd_merge()
