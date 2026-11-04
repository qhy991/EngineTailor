"""Step 17 — decompose the ~12 ms per-predict fixed overhead (Steps 12/13).

The column sweep showed predict cost is ~100% fixed (intercept ~12.05 ms int8,
~17.33 ms fp16, slope ~0). What IS that 12 ms? Decompose it by comparing, at
the SAME feed shape [1,2048,1,1408]:

  identity : single conv, weight=1 (fp16) -> minimal compute; cost ~= dispatch
  mlp      : full 3-conv MLP (int8 / fp16) -> dispatch + compute pipeline

run under CPU_AND_NE (ANE) and CPU_ONLY (pure-CPU floor). The identity-vs-mlp
gap on each unit is the compute-pipeline share; the identity cost itself is the
per-predict dispatch floor. Both locks; one warmup + 9 timed predicts each.

fp16 MLP body copied verbatim from build_int8.py (itself verbatim ane.py
_compile_program). int8 = same body + linear_quantize_weights per-channel.

Output: step17_overhead_decomp.json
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
RECEIPT = Path(__file__).with_name("step17_overhead_decomp.json")
PAD = 1408
HIDDEN = 2048
L = 0


def build_mlp_prog(pack, shapes):
    xspec = mb.TensorSpec(shape=(1, HIDDEN, 1, PAD), dtype=types.fp16)

    @mb.program(input_specs=[xspec], opset_version=ct.target.iOS18)
    def prog(x):
        outs = {}
        for name in ("gate", "up"):
            n, k = shapes[name]
            outs[name] = mb.conv(x=x, weight=pack[name].reshape(n, k, 1, 1))
        g = outs["gate"]
        half = mb.cast(x=mb.const(val=0.5), dtype="fp16")
        one = mb.cast(x=mb.const(val=1.0), dtype="fp16")
        silu = mb.mul(x=mb.mul(x=half, y=g),
                      y=mb.add(x=one, y=mb.tanh(x=mb.mul(x=g, y=half))))
        h = mb.mul(x=silu, y=outs["up"])
        n, k = shapes["down"]
        y = mb.conv(x=h, weight=pack["down"].reshape(n, k, 1, 1))
        return mb.identity(x=y, name="y")
    return prog


def build_identity_prog():
    w = np.ones((HIDDEN, HIDDEN, 1, 1), dtype=np.float16)  # (out,in,1,1) same footprint as a real conv
    xspec = mb.TensorSpec(shape=(1, HIDDEN, 1, PAD), dtype=types.fp16)

    @mb.program(input_specs=[xspec], opset_version=ct.target.iOS18)
    def prog(x):
        return mb.identity(x=mb.conv(x=x, weight=w), name="y")
    return prog


def convert(prog, units):
    return ct.convert(prog, convert_to="mlprogram",
                      compute_precision=ct.precision.FLOAT16,
                      compute_units=units,
                      minimum_deployment_target=ct.target.iOS18)


def load_timed(ml, units):
    path = Path("/tmp/et-s17-%d.mlpackage" % time.time_ns())
    ml.save(str(path))
    t0 = time.perf_counter()
    m = ct.models.MLModel(str(path), compute_units=units)
    return m, time.perf_counter() - t0, path


def time_predicts(model, feed, n=9):
    model.predict(feed)  # warmup
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        model.predict(feed)
        ts.append((time.perf_counter() - t0) * 1000.0)
    return ts


def main():
    w = mx.load(MODEL + "/model.safetensors")
    pack = {}
    for name in ("gate", "up", "down"):
        pack[name] = np.asarray(
            w["model.language_model.layers.%d.mlp.%s_proj.weight" % (L, name)]
            .astype(mx.float32)).astype(np.float16)
    del w
    shapes = {n: pack[n].shape for n in ("gate", "up", "down")}
    feed = {"x": np.random.RandomState(0).randn(1, HIDDEN, 1, PAD).astype(np.float16)}

    # pre-build the three programs once (fp16 MLP, int8 MLP, identity)
    fp16_ml = convert(build_mlp_prog(pack, shapes), ct.ComputeUnit.CPU_AND_NE)
    cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel"))
    int8_ml = linear_quantize_weights(fp16_ml, config=cfg, joint_compression=False)
    ident_ml = convert(build_identity_prog(), ct.ComputeUnit.CPU_AND_NE)

    out = {}
    cases = [
        ("identity", ident_ml), ("mlp_fp16", fp16_ml), ("mlp_int8", int8_ml),
    ]
    for label, ml in cases:
        for uname, units in (("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
                             ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY)):
            m, load_s, path = load_timed(ml, units)
            ts = time_predicts(m, feed)
            med = sorted(ts)[len(ts) // 2]
            key = "%s@%s" % (label, uname)
            out[key] = {"samples_ms": [round(t, 3) for t in ts],
                        "median_ms": round(med, 3),
                        "load_s": round(load_s, 3)}
            print("%-26s median %7.3f ms  load %5.2f s" % (key, med, load_s))
            del m
            try:
                import shutil
                shutil.rmtree(path)
            except Exception:
                pass

    d = {}
    for unit in ("CPU_AND_NE", "CPU_ONLY"):
        ident = out["identity@%s" % unit]["median_ms"]
        for p in ("mlp_int8", "mlp_fp16"):
            tot = out["%s@%s" % (p, unit)]["median_ms"]
            d["%s@%s" % (p, unit)] = {
                "total_ms": tot, "dispatch_floor_ms": ident,
                "compute_share_ms": round(tot - ident, 3),
                "compute_frac": round((tot - ident) / tot, 3) if tot else None,
            }
    out["_decomp"] = d
    RECEIPT.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", RECEIPT)


if __name__ == "__main__":
    main()
