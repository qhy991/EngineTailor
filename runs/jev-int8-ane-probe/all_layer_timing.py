"""Step 36 — per-layer timing audit across all 24 layers, both precisions.

The probe's weakest remaining link: Step 7 swept all 24 layers for SEMANTICS
(error bound generalizes), but per-layer TIMING exists only for a few layers
(L0, L22, Step 9's noisy-layer re-times). The claim "int8 is ~1.45x faster on
every layer" is an extrapolation for ~20 layers. Step 34 built all 48 programs
but recorded only aggregate sums. This step measures each layer's predict
latency for BOTH precisions, interleaved per round to cancel drift.

Method (both locks): build all 24 int8 + all 24 fp16 MLP programs at the
deployed PAD=1408 shape with layer-real weights. Warm each (3 predicts).
R=9 rounds; in each round, for each layer, time ISO_REPS=5 predicts per
precision (int8 then fp16, same feed pattern per layer). Per layer report
median int8, median fp16, ratio. Also report min/max/median ratio across
layers and the ratio of sums (cross-check vs Step 34's 1.454).
Receipt step36_all_layers.json.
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
RECEIPT = Path(__file__).with_name("step36_all_layers.json")
HIDDEN = 2048
PAD = 1408
LAYERS = 24
ROUNDS = 9
ISO_REPS = 5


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


def med_predict(m, feed, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        m.predict({"x": feed})
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def main():
    rng = np.random.default_rng(0)
    w = mx.load(MODEL + "/model.safetensors")
    cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel"))
    tmp = Path("/tmp/et-s36-progs")
    tmp.mkdir(parents=True, exist_ok=True)
    models = {"int8": [], "fp16": []}
    feeds = []
    print("building 24 layers x 2 precisions...", flush=True)
    for L in range(LAYERS):
        pack = {}
        for name in ("gate", "up", "down"):
            pack[name] = np.asarray(
                w["model.language_model.layers.%d.mlp.%s_proj.weight" % (L, name)]
                .astype(mx.float32)).astype(np.float16)
        shapes = {n: pack[n].shape for n in ("gate", "up", "down")}
        m = build(pack, shapes, cfg, tmp, "L%d" % L)
        models["int8"].append(m["int8"])
        models["fp16"].append(m["fp16"])
        feeds.append((rng.standard_normal((1, HIDDEN, 1, PAD)) * 0.7).astype(np.float16))
        if L % 6 == 5:
            print("  built through layer %d" % L, flush=True)
    del w

    print("warming all 48 programs...", flush=True)
    for prec in ("int8", "fp16"):
        for L in range(LAYERS):
            for _ in range(3):
                models[prec][L].predict({"x": feeds[L]})

    acc = {prec: [[] for _ in range(LAYERS)] for prec in ("int8", "fp16")}
    for r in range(ROUNDS):
        for L in range(LAYERS):
            for prec in ("int8", "fp16"):
                acc[prec][L].append(med_predict(models[prec][L], feeds[L], ISO_REPS))
        print("round %d done" % r, flush=True)

    layers = []
    ratios = []
    for L in range(LAYERS):
        mi = statistics.median(acc["int8"][L])
        mf = statistics.median(acc["fp16"][L])
        ratios.append(mf / mi)
        layers.append({"layer": L, "int8_ms": round(mi, 3), "fp16_ms": round(mf, 3),
                       "ratio_fp16_over_int8": round(mf / mi, 4)})
        print("L%02d  int8 %7.3f  fp16 %7.3f  ratio %.4f" % (L, mi, mf, mf / mi), flush=True)

    sum_i = sum(statistics.median(acc["int8"][L]) for L in range(LAYERS))
    sum_f = sum(statistics.median(acc["fp16"][L]) for L in range(LAYERS))
    out = {
        "rounds": ROUNDS, "iso_reps": ISO_REPS,
        "layers": layers,
        "ratio_min": round(min(ratios), 4),
        "ratio_max": round(max(ratios), 4),
        "ratio_median": round(statistics.median(ratios), 4),
        "sum_int8_ms": round(sum_i, 2),
        "sum_fp16_ms": round(sum_f, 2),
        "ratio_of_sums": round(sum_f / sum_i, 4),
    }
    print("ratio min %.4f  max %.4f  median %.4f  ratio-of-sums %.4f" % (
        min(ratios), max(ratios), statistics.median(ratios), sum_f / sum_i), flush=True)
    RECEIPT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", RECEIPT)


if __name__ == "__main__":
    main()
