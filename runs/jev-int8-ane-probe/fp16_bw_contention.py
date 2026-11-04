"""Step 37 — is the DRAM-bandwidth-contention mechanism precision-independent?

Steps 21/22 established (for INT8): under-load predict degradation is driven by
DRAM-bandwidth contention, not compute. But fp16 streams ~2x the weight bytes
per predict, so its bandwidth sensitivity should be >= int8's. If fp16's
degradation profile differs qualitatively (e.g. compute-sensitive too, or a
different curve shape), the mechanism conclusion does not generalize. Never
measured for fp16.

Method (both locks): ONE layer-0 MLP program per precision, at three compiled
shapes N in {64, 512, 1408} (floor-dominated, peak-degradation, deployed).
Background GPU load: a pure-bandwidth MLX kernel (large contiguous copy,
matching Step 22's saturating load) vs idle. R=9 rounds, interleaved
idle/bw per shape per precision. Report median predict ms and degradation
ratio (bw/idle) per (precision, N). If fp16 ratios >= int8's at each N and the
curve shape matches, the mechanism is precision-independent.
Receipt step37_fp16_bw.json.
"""
import json
import statistics
import time
import threading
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
RECEIPT = Path(__file__).with_name("step37_fp16_bw.json")
HIDDEN = 2048
SHAPES = [64, 512, 1408]
ROUNDS = 9
ISO_REPS = 5

_stop = threading.Event()


def bw_hog():
    # pure-bandwidth MLX load: big contiguous adds (read+write streams)
    a = mx.ones((256 * 1024 * 1024 // 4,), dtype=mx.float32)  # 256 MB
    b = mx.ones((256 * 1024 * 1024 // 4,), dtype=mx.float32)
    while not _stop.is_set():
        c = a + b
        mx.eval(c)


def prog_mlp(pack, shapes, n):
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


def build(pack, shapes, cfg, tmp, tag, n):
    base = ct.convert(prog_mlp(pack, shapes, n), convert_to="mlprogram",
                      compute_precision=ct.precision.FLOAT16,
                      compute_units=ct.ComputeUnit.CPU_AND_NE,
                      minimum_deployment_target=ct.target.iOS18)
    out = {}
    p16 = tmp / ("%s-fp16-N%d.mlpackage" % (tag, n))
    base.save(str(p16))
    out["fp16"] = ct.models.MLModel(str(p16), compute_units=ct.ComputeUnit.CPU_AND_NE)
    q = linear_quantize_weights(base, config=cfg, joint_compression=False)
    p8 = tmp / ("%s-int8-N%d.mlpackage" % (tag, n))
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
    tmp = Path("/tmp/et-s37-progs")
    tmp.mkdir(parents=True, exist_ok=True)
    pack = {}
    for name in ("gate", "up", "down"):
        pack[name] = np.asarray(
            w["model.language_model.layers.0.mlp.%s_proj.weight" % name]
            .astype(mx.float32)).astype(np.float16)
    shapes = {n: pack[n].shape for n in ("gate", "up", "down")}
    del w

    models = {}   # (prec, N) -> model
    feeds = {}    # N -> feed
    for n in SHAPES:
        m = build(pack, shapes, cfg, tmp, "L0", n)
        models[("int8", n)] = m["int8"]
        models[("fp16", n)] = m["fp16"]
        feeds[n] = (rng.standard_normal((1, HIDDEN, 1, n)) * 0.7).astype(np.float16)
        print("built N=%d" % n, flush=True)

    print("warming...", flush=True)
    for (prec, n), m in models.items():
        for _ in range(3):
            m.predict({"x": feeds[n]})

    # accumulate idle and bw medians per (prec, N), interleaved
    idle = {k: [] for k in models}
    bw = {k: [] for k in models}
    hog = None
    for r in range(ROUNDS):
        # idle half
        for n in SHAPES:
            for prec in ("int8", "fp16"):
                idle[(prec, n)].append(med_predict(models[(prec, n)], feeds[n], ISO_REPS))
        # bw half
        _stop.clear()
        hog = threading.Thread(target=bw_hog, daemon=True)
        hog.start()
        time.sleep(0.5)
        for n in SHAPES:
            for prec in ("int8", "fp16"):
                bw[(prec, n)].append(med_predict(models[(prec, n)], feeds[n], ISO_REPS))
        _stop.set()
        hog.join()
        print("round %d done" % r, flush=True)

    out = {"rounds": ROUNDS, "iso_reps": ISO_REPS, "shapes": SHAPES, "cells": []}
    for n in SHAPES:
        for prec in ("int8", "fp16"):
            mi = statistics.median(idle[(prec, n)])
            mb_ = statistics.median(bw[(prec, n)])
            out["cells"].append({
                "precision": prec, "N": n,
                "idle_ms": round(mi, 3), "bw_ms": round(mb_, 3),
                "ratio_bw_over_idle": round(mb_ / mi, 4),
            })
            print("%s N=%4d  idle %7.3f  bw %7.3f  ratio %.4f" % (prec, n, mi, mb_, mb_ / mi),
                  flush=True)

    RECEIPT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", RECEIPT)


if __name__ == "__main__":
    main()
