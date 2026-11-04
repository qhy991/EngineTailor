"""Step 35 — same-program back-to-back composition: does 2x predict cost 2x single?

All K pricing (Steps 25/28/31) prices K=2 as TWO predicts on the SAME program
and assumes the pair costs 2x a single predict. Step 34 measured ~2%
interference across 24 DISTINCT programs; back-to-back calls on ONE program
could differ (weights already resident after call 1, pipeline drain/refill
between calls). Never measured directly.

Method (both locks): build ONE layer-0 MLP program per precision at PAD=1408
with layer-real weights. Warm 5 predicts. R=11 rounds per precision,
alternating: (a) median of 7 individually-timed single predicts; (b) one
wall-clock bracket around 2 back-to-back predicts (same program, same feed);
(c) one bracket around 3 back-to-back. Report ratio(2-call / 2x single) and
ratio(3-call / 3x single). ~1.0 => the K-pricing additivity assumption holds.
Receipt step35_same_program.json.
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
RECEIPT = Path(__file__).with_name("step35_same_program.json")
HIDDEN = 2048
PAD = 1408
ROUNDS = 11
SINGLE_REPS = 7


def prog_mlp(pack, shapes):
    xs = mb.TensorSpec(shape=(1, HIDDEN, 1, PAD), dtype=types.fp16)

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


def build(pack, shapes, cfg, tmp, tag):
    base = ct.convert(prog_mlp(pack, shapes), convert_to="mlprogram",
                      compute_precision=ct.precision.FLOAT16,
                      compute_units=ct.ComputeUnit.CPU_AND_NE,
                      minimum_deployment_target=ct.target.iOS18)
    out = {}
    p16 = tmp / ("%s-fp16.mlpackage" % tag)
    base.save(str(p16))
    out["fp16"] = ct.models.MLModel(str(p16), compute_units=ct.ComputeUnit.CPU_AND_NE)
    q = linear_quantize_weights(base, config=cfg, joint_compression=False)
    p8 = tmp / ("%s-int8.mlpackage" % tag)
    q.save(str(p8))
    out["int8"] = ct.models.MLModel(str(p8), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return out


def main():
    rng = np.random.default_rng(0)
    w = mx.load(MODEL + "/model.safetensors")
    cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel"))
    tmp = Path("/tmp/et-s35-progs")
    tmp.mkdir(parents=True, exist_ok=True)
    pack = {}
    for name in ("gate", "up", "down"):
        pack[name] = np.asarray(
            w["model.language_model.layers.0.mlp.%s_proj.weight" % name]
            .astype(mx.float32)).astype(np.float16)
    shapes = {n: pack[n].shape for n in ("gate", "up", "down")}
    del w
    models = build(pack, shapes, cfg, tmp, "L0")
    feed = (rng.standard_normal((1, HIDDEN, 1, PAD)) * 0.7).astype(np.float16)

    print("warming (5 predicts each precision)...", flush=True)
    for prec in ("int8", "fp16"):
        for _ in range(5):
            models[prec].predict({"x": feed})

    out = {"rounds": ROUNDS, "single_reps": SINGLE_REPS}
    for prec in ("int8", "fp16"):
        singles, doubles, triples = [], [], []
        for r in range(ROUNDS):
            ts = []
            for _ in range(SINGLE_REPS):
                t0 = time.perf_counter()
                models[prec].predict({"x": feed})
                ts.append((time.perf_counter() - t0) * 1e3)
            singles.append(statistics.median(ts))
            t0 = time.perf_counter()
            models[prec].predict({"x": feed})
            models[prec].predict({"x": feed})
            doubles.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
            for _ in range(3):
                models[prec].predict({"x": feed})
            triples.append((time.perf_counter() - t0) * 1e3)
        ms, md, mt = statistics.median(singles), statistics.median(doubles), statistics.median(triples)
        out[prec] = {
            "single_median_ms": round(ms, 3),
            "double_median_ms": round(md, 3),
            "triple_median_ms": round(mt, 3),
            "ratio_double_over_2x": round(md / (2 * ms), 4),
            "ratio_triple_over_3x": round(mt / (3 * ms), 4),
            "double_samples_ms": [round(d, 2) for d in doubles],
        }
        print("%s: single %.3f  double %.3f (%.4fx of 2x)  triple %.3f (%.4fx of 3x)" % (
            prec, ms, md, md / (2 * ms), mt, mt / (3 * ms)), flush=True)

    RECEIPT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", RECEIPT)


if __name__ == "__main__":
    main()
