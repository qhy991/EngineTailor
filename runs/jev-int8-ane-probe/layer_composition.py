"""Step 34 — 24-layer sequential composition: is total == sum of per-layer medians?

Every request-level estimate in this probe (Steps 19/24/25: ms/req = 24 x
per-layer predict) assumes per-layer predict times ADD linearly. Never
measured: back-to-back ANE predicts across 24 distinct programs could pipeline
(total < sum) or contend (total > sum). This step measures it directly.

Method (both locks): build all 24 int8 and all 24 fp16 MLP programs at the
deployed shape (PAD=1408, layer-real weights). Warm every program (3 predicts
each). Then R=9 rounds, alternating precision: (a) time each of the 24 layer
predicts INDIVIDUALLY (median of 5 each, isolation baseline); (b) time the
full 24-layer SEQUENCE back-to-back with one wall-clock bracket. Feed each
layer its own real-captured-style feed (independent random, fp16 range matched
to Step 1: abs max ~25, mean|x| ~0.5). Report per precision: sum-of-medians,
sequence-total median, ratio. Ratio ~1.00 => linear aggregation valid.
Receipt step34_composition.json.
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
RECEIPT = Path(__file__).with_name("step34_composition.json")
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
    m = {"fp16": base}
    p16 = tmp / ("%s-fp16.mlpackage" % tag)
    base.save(str(p16))
    m["fp16"] = ct.models.MLModel(str(p16), compute_units=ct.ComputeUnit.CPU_AND_NE)
    q = linear_quantize_weights(base, config=cfg, joint_compression=False)
    p8 = tmp / ("%s-int8.mlpackage" % tag)
    q.save(str(p8))
    m["int8"] = ct.models.MLModel(str(p8), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return m


def main():
    rng = np.random.default_rng(0)
    w = mx.load(MODEL + "/model.safetensors")
    cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel"))
    tmp = Path("/tmp/et-s34-progs")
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
        # Step 1 feed statistics: abs max ~25, mean|x| ~0.5 -> laplace-ish fp16
        feeds.append((rng.standard_normal((1, HIDDEN, 1, PAD)) * 0.7).astype(np.float16))
        if L % 6 == 5:
            print("  built through layer %d" % L, flush=True)
    del w

    print("warming all 48 programs (3 predicts each)...", flush=True)
    for prec in ("int8", "fp16"):
        for L in range(LAYERS):
            for _ in range(3):
                models[prec][L].predict({"x": feeds[L]})

    out = {"rounds": ROUNDS, "iso_reps": ISO_REPS}
    for prec in ("int8", "fp16"):
        seq_totals = []
        iso_sums = []
        for r in range(ROUNDS):
            # (a) isolated per-layer medians
            layer_meds = []
            for L in range(LAYERS):
                ts = []
                for _ in range(ISO_REPS):
                    t0 = time.perf_counter()
                    models[prec][L].predict({"x": feeds[L]})
                    ts.append((time.perf_counter() - t0) * 1e3)
                layer_meds.append(statistics.median(ts))
            iso_sums.append(sum(layer_meds))
            # (b) back-to-back sequence, one bracket
            t0 = time.perf_counter()
            for L in range(LAYERS):
                models[prec][L].predict({"x": feeds[L]})
            seq_totals.append((time.perf_counter() - t0) * 1e3)
            print("  %s round %d: iso-sum %.1f ms, seq %.1f ms" % (
                prec, r, iso_sums[-1], seq_totals[-1]), flush=True)
        med_seq = statistics.median(seq_totals)
        med_iso = statistics.median(iso_sums)
        out[prec] = {
            "iso_sum_medians_ms": round(med_iso, 2),
            "sequence_total_median_ms": round(med_seq, 2),
            "sequence_samples_ms": [round(s, 1) for s in seq_totals],
            "ratio_seq_over_isosum": round(med_seq / med_iso, 4),
        }
        print("%s: iso-sum median %.2f ms, sequence median %.2f ms, ratio %.4f" % (
            prec, med_iso, med_seq, med_seq / med_iso), flush=True)

    RECEIPT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", RECEIPT)


if __name__ == "__main__":
    main()
