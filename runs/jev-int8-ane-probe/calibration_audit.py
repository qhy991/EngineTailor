"""Step 27 — cross-run calibration audit of the int8 N=1408 cost (and the slope).

The probe's own runs disagree on the SAME shape:
  Step 19 (rightsize_curve)   int8 N=1408 = 12.053 ms; fit 8.43 us/col
  Step 25 (k_sweep_pricing)   int8 N=1408 = 11.975 ms; cost(1408)-cost(1144)=2.78ms (10.5 us/col over 264 cols)
  Steps 7/11/15 (admitted wavefront program @ PAD=1408) = 12.05-12.10 ms
Same layer-0 recipe, same [1,2048,1,1408] shape. A 0.07-0.13 ms spread and two
different slopes. Which is the clean value, and is the slope 8.43 or 10.5
us/col? Audit in ONE locked process, interleaved to kill drift:
  - int8 N=1408 and N=1144, same script/session, interleaved per round, R=15
    rounds, samples stored, median + IQR + min.
  - Recompute the 1144->1408 slope from THESE medians.
This distinguishes run-to-run calibration drift (the honest expectation on a
shared SoC) from a real recipe/shape difference. Layer-0 int8, both locks.
Receipt step27_calibration.json.
"""
import json
import statistics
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
RECEIPT = Path(__file__).with_name("step27_calibration.json")
HIDDEN = 2048
L = 0
NS = [1144, 1408]
ROUNDS = 15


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

    models = {}
    for n in NS:
        ml = ct.convert(prog_mlp(n, pack, shapes), convert_to="mlprogram",
                        compute_precision=ct.precision.FLOAT16,
                        compute_units=ct.ComputeUnit.CPU_AND_NE,
                        minimum_deployment_target=ct.target.iOS18)
        ml = linear_quantize_weights(ml, config=cfg, joint_compression=False)
        path = Path("/tmp/et-s27-%d-%d.mlpackage" % (n, time.time_ns()))
        ml.save(str(path))
        m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        feed = {"x": rng.randn(1, HIDDEN, 1, n).astype(np.float16)}
        for _ in range(3):
            m.predict(feed)  # warm up thoroughly
        models[n] = (m, path, feed)

    samples = {n: [] for n in NS}
    for rnd in range(ROUNDS):
        for n in NS:
            t0 = time.perf_counter()
            models[n][0].predict(models[n][2])
            samples[n].append((time.perf_counter() - t0) * 1000.0)

    def summ(xs):
        xs = sorted(xs)
        return {"median": round(statistics.median(xs), 3),
                "min": round(xs[0], 3), "max": round(xs[-1], 3),
                "iqr": round(xs[(3 * len(xs)) // 4] - xs[len(xs) // 4], 3),
                "mean": round(sum(xs) / len(xs), 3)}

    out = {"ns": NS, "rounds": ROUNDS}
    for n in NS:
        out[str(n)] = summ(samples[n])
        out[str(n)]["samples_ms"] = [round(x, 3) for x in samples[n]]
    m1144 = out["1144"]["median"]; m1408 = out["1408"]["median"]
    slope = 1000.0 * (m1408 - m1144) / (1408 - 1144)
    out["median_1144"] = m1144
    out["median_1408"] = m1408
    out["delta_ms"] = round(m1408 - m1144, 3)
    out["slope_us_per_col"] = round(slope, 3)
    print("N=1144:", out["1144"])
    print("N=1408:", out["1408"])
    print("delta %.3f ms over 264 cols -> slope %.3f us/col" % (m1408 - m1144, slope))
    print("prior: step19 N1408=12.053 slope8.43; step25 N1408=11.975 slope~10.5; steps7/11/15=12.05-12.10")

    for n, (m, path, _) in models.items():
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
