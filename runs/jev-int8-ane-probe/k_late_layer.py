"""Step 26 — does the K=2-beats-K=4 result hold on a LATE layer? (close the L0 extrapolation)

Step 25 priced K in {2,3,4} from layer-0 costs and extrapolated per-request by
x24. The per-layer int8 timing is stable (Step 7/9: speedups 1.434-1.467 across
L0..L23), but the K>2 verdict rests on the per-call floor (~0.89 ms) which was
measured at L0 only. If a late layer's floor or per-column slope differs, the
K=2-beats-K=4 sign could in principle flip. Close that: measure the exact
Step-25 shapes for the decisive row 1177 (K=2 -> N=1144; K=4 -> N=572) plus the
N=64 floor on layer 23 (the worst case for layer-independence), same recipe,
both locks, 1 warmup + 13 predicts, median. If L23 reproduces
2*cost(1144) <= 4*cost(572) (K=2 wins or ties), the Step-25 conclusion is
layer-robust. Receipt step26_k_late_layer.json.
"""
import json
import time
from pathlib import Path

import coremltools as ct
import mlx.core as mx
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.optimize.coreml import (OpLinearQuantizerConfig,
                                         OptimizationConfig,
                                         linear_quantize_weights)

MODEL = "/Users/haiyan-mini/Agent4Kernel/models/MiniCPM-OCR-Jev-56960237"
RECEIPT = Path(__file__).with_name("step26_k_late_layer.json")
HIDDEN = 2048
L = 23
SHAPES_N = [64, 572, 1144]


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
    cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel"))

    cost = {}
    models = []
    for n in SHAPES_N:
        ml = ct.convert(prog_mlp(n, pack, shapes), convert_to="mlprogram",
                        compute_precision=ct.precision.FLOAT16,
                        compute_units=ct.ComputeUnit.CPU_AND_NE,
                        minimum_deployment_target=ct.target.iOS18)
        ml = linear_quantize_weights(ml, config=cfg, joint_compression=False)
        path = Path("/tmp/et-s26-%d-%d.mlpackage" % (n, time.time_ns()))
        ml.save(str(path))
        m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        feed = {"x": rng.randn(1, HIDDEN, 1, n).astype(np.float16)}
        m.predict(feed)
        ts = []
        for _ in range(13):
            t0 = time.perf_counter()
            m.predict(feed)
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        cost[n] = round(ts[len(ts) // 2], 3)
        models.append((m, path))
        print("L%d N=%-5d median %7.3f ms" % (L, n, cost[n]), flush=True)

    floor = cost[64]
    k2_lane = 2 * cost[1144]
    k4_lane = 4 * cost[572]
    out = {
        "layer": L, "row": "1177", "cost_by_N": {str(n): cost[n] for n in SHAPES_N},
        "per_call_floor_ms": floor,
        "k2_lane_ms_per_layer": round(k2_lane, 3),
        "k4_lane_ms_per_layer": round(k4_lane, 3),
        "k4_minus_k2_ms": round(k4_lane - k2_lane, 3),
        "k2_wins_or_ties": bool(k2_lane <= k4_lane),
    }
    print("floor=%.3f  K2 lane=%.3f  K4 lane=%.3f  K4-K2=%.3f  K2 wins=%s" %
          (floor, k2_lane, k4_lane, k4_lane - k2_lane, out["k2_wins_or_ties"]))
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
