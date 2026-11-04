"""Step 19 — right-sized-tile recovery curve (quantify the Step-18 lever).

Step 18 showed the MLP predict scales with columns when the graph is compiled
AT N (0.92 ms @N64 vs 12.06 ms @N1408 int8), whereas the deployed wavefront
compiles at the fixed PAD=1408 spec (flat ~12 ms regardless of active columns).
This measures the recovery curve: build the int8 MLP at input spec N for
N in {64, 128, 256, 384, 512, 768, 1024, 1408}, fill all N columns densely, and
time each (both locks, 1 warmup + 11 predicts, median). The slope is the true
per-column compute cost; the intercept is the per-call floor. Comparing
right-sized(N) vs fixed-1408 (~12 ms) at each N gives the recoverable overhead
a right-sized or bucketed tile would reclaim on short-column rows.

Layer 0, int8 (the admitted recipe). Receipt step19_rightsize.json.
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
RECEIPT = Path(__file__).with_name("step19_rightsize.json")
HIDDEN = 2048
L = 0
SWEEP = [64, 128, 256, 384, 512, 768, 1024, 1408]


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

    out = {"layer": L, "sweep": SWEEP, "int8": {}}
    for n in SWEEP:
        ml = ct.convert(prog_mlp(n, pack, shapes), convert_to="mlprogram",
                        compute_precision=ct.precision.FLOAT16,
                        compute_units=ct.ComputeUnit.CPU_AND_NE,
                        minimum_deployment_target=ct.target.iOS18)
        ml = linear_quantize_weights(ml, config=cfg, joint_compression=False)
        path = Path("/tmp/et-s19-%d-%d.mlpackage" % (n, time.time_ns()))
        ml.save(str(path))
        m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        feed = {"x": rng.randn(1, HIDDEN, 1, n).astype(np.float16)}
        m.predict(feed)
        ts = []
        for _ in range(11):
            t0 = time.perf_counter()
            m.predict(feed)
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        med = ts[len(ts) // 2]
        out["int8"][str(n)] = {"median_ms": round(med, 3),
                               "samples_ms": [round(t, 3) for t in ts]}
        print("int8 N=%-5d median %7.3f ms" % (n, med), flush=True)
        del m
        try:
            import shutil
            shutil.rmtree(path)
        except Exception:
            pass

    # least-squares fit median = intercept + slope*N
    ns = SWEEP
    ys = [out["int8"][str(n)]["median_ms"] for n in ns]
    nn = len(ns); sx = sum(ns); sy = sum(ys)
    sxx = sum(x * x for x in ns); sxy = sum(x * y for x, y in zip(ns, ys))
    slope = (nn * sxy - sx * sy) / (nn * sxx - sx * sx)
    intercept = (sy - slope * sx) / nn
    fixed1408 = out["int8"]["1408"]["median_ms"]
    out["fit"] = {"intercept_ms": round(intercept, 3),
                  "slope_us_per_col": round(1000 * slope, 3),
                  "fixed1408_ms": fixed1408,
                  "recoverable_ms": {str(n): round(fixed1408 - out["int8"][str(n)]["median_ms"], 3) for n in ns}}
    print("fit intercept %.3f ms  slope %.3f us/col  fixed1408 %.3f ms" %
          (intercept, 1000 * slope, fixed1408))
    RECEIPT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", RECEIPT)


if __name__ == "__main__":
    main()
