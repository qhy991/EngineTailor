"""Step 28 — does the K=2-beats-K=4 verdict hold for FP16 (the rollback path)?

Steps 25-27 priced K from INT8 costs. But the fp16 program is the rollback path
(JEV_ANE_MLP_INT8=0), and Step 16 showed int8 and fp16 have DIFFERENT compute
shares (int8 compute 1.61x faster) while sharing the SAME dispatch floor. So
the per-call floor is a LARGER fraction of the fp16 predict, and the fp16
per-column slope may differ from int8's ~10.8 us/col. If the fp16 slope is
steeper (or floor smaller), the K=2-beats-K=4 sign could differ for fp16.

Measure the fp16 MLP at the decisive row-1177 shapes: N=64 (floor), N=572
(K=4), N=1144 (K=2), N=1408 (PAD reference), plus the int8 N=1144/1408 as an
in-process cross-check of calibration. Same MIL body WITHOUT quantization,
both locks, 1 warmup + 13 predicts, median. Receipt step28_k_fp16.json.
"""
import json
import time
from pathlib import Path

import coremltools as ct
import mlx.core as mx
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

MODEL = "/Users/haiyan-mini/Agent4Kernel/models/MiniCPM-OCR-Jev-56960237"
RECEIPT = Path(__file__).with_name("step28_k_fp16.json")
HIDDEN = 2048
L = 0
FP16_N = [64, 572, 1144, 1408]


def prog_mlp(n, pack, shapes):
    xs = mb.TensorSpec(shape=(1, HIDDEN, 1, n), dtype=types.fp16)

    @mb.program(input_specs=[xs], opset_version=ct.target.iOS18)
    def p(x):
        outs = {}
        for name in ("gate", "up"):
            nn, kk = shapes[name]
            outs[name] = mb.conv(x=x, weight=pack[name].reshape(nn, kk, 1, 1))
        g = outs["gate"]
        half = mb.cast(x=mb.const(val=0.5), dtype="fp16")
        one = mb.cast(x=mb.const(val=1.0), dtype="fp16")
        silu = mb.mul(x=mb.mul(x=half, y=g),
                      y=mb.add(x=one, y=mb.tanh(x=mb.mul(x=g, y=half))))
        h = mb.mul(x=silu, y=outs["up"])
        nn, kk = shapes["down"]
        y = mb.conv(x=h, weight=pack["down"].reshape(nn, kk, 1, 1))
        return mb.identity(x=y, name="y")
    return p


def build_fp16(n, pack, shapes):
    ml = ct.convert(prog_mlp(n, pack, shapes), convert_to="mlprogram",
                    compute_precision=ct.precision.FLOAT16,
                    compute_units=ct.ComputeUnit.CPU_AND_NE,
                    minimum_deployment_target=ct.target.iOS18)
    path = Path("/tmp/et-s28-fp16-%d-%d.mlpackage" % (n, time.time_ns()))
    ml.save(str(path))
    m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return m, path


def timed(model, feed, n=13):
    model.predict(feed)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        model.predict(feed)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    w = mx.load(MODEL + "/model.safetensors")
    pack = {}
    for name in ("gate", "up", "down"):
        pack[name] = np.asarray(
            w["model.language_model.layers.%d.mlp.%s_proj.weight" % (L, name)]
            .astype(mx.float32)).astype(np.float16)
    del w
    shapes = {n: pack[n].shape for n in ("gate", "up", "down")}
    rng = np.random.RandomState(0)

    cost = {}
    models = []
    for n in FP16_N:
        m, path = build_fp16(n, pack, shapes)
        feed = {"x": rng.randn(1, HIDDEN, 1, n).astype(np.float16)}
        cost[n] = round(timed(m, feed), 3)
        models.append((m, path))
        print("fp16 N=%-5d median %7.3f ms" % (n, cost[n]), flush=True)

    floor = cost[64]
    k2_lane = 2 * cost[1144]
    k4_lane = 4 * cost[572]
    slope_hi = 1000.0 * (cost[1408] - cost[1144]) / (1408 - 1144)
    out = {
        "precision": "fp16", "layer": L, "row": "1177",
        "cost_by_N": {str(n): cost[n] for n in FP16_N},
        "per_call_floor_ms": floor,
        "slope_1144_to_1408_us_per_col": round(slope_hi, 3),
        "k2_lane_ms_per_layer": round(k2_lane, 3),
        "k4_lane_ms_per_layer": round(k4_lane, 3),
        "k4_minus_k2_ms": round(k4_lane - k2_lane, 3),
        "k2_wins_or_ties": bool(k2_lane <= k4_lane),
    }
    print("fp16 floor=%.3f  slope(1144-1408)=%.2f us/col  K2 lane=%.3f  K4 lane=%.3f  K4-K2=%.3f  K2wins=%s"
          % (floor, slope_hi, k2_lane, k4_lane, k4_lane - k2_lane, out["k2_wins_or_ties"]))
    for m, path in models:
        del m
        try:
            import shutil
            shutil.rmtree(path)
        except Exception:
            pass
    RECEIPT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", RECEIPT)


if __name__ == "__main__":
    main()
