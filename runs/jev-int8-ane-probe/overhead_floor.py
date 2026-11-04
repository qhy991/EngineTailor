"""Step 18 — true zero-compute per-call floor + conv-op cost scaling (ANE).

Step 17's "identity" control used weight = ones((2048,2048,1,1)) on a
[1,2048,1,1408] feed -> that is a DENSE conv: 2048*2048*1408 = 5.9e9 MACs, NOT
"~zero math". So the 2.88 ms "dispatch floor" included real conv compute and
the TRUE per-call floor is lower. This step measures:

  passthrough : y = identity(x)  (no conv) at the FULL shape -> pure call/IO
  identity conv : dense ones conv at N in {64, 1408} cols      -> call + conv-op
  mlp_int8    : the real program at N in {64, 1408} cols       -> call + pipeline

Separation:
  passthrough(N)                      = per-call CoreML invocation + fp16 IO
  identity(N) - passthrough(N)        = conv-op cost at N (compute + weight fetch)
  mlp(N)      - identity(N)           = extra MLP pipeline (3 convs + SiLU + int8 q/dq)

intermediate=6144, hidden=2048 -> identity(1408) = 2048*2048*1408*2 = 11.8 GFLOP;
mlp(1408) = (2048*6144*2 + 6144*2048)*1408*2 = 86.5 GFLOP. All CPU_AND_NE,
both locks, 1 warmup + 11 timed predicts, median. Output step18_floor.json.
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
RECEIPT = Path(__file__).with_name("step18_floor.json")
HIDDEN = 2048
INTER = 6144
L = 0


def prog_passthrough(n):
    xs = mb.TensorSpec(shape=(1, HIDDEN, 1, n), dtype=types.fp16)

    @mb.program(input_specs=[xs], opset_version=ct.target.iOS18)
    def p(x):
        return mb.identity(x=x, name="y")
    return p


def prog_identity_conv(n):
    w = np.ones((HIDDEN, HIDDEN, 1, 1), dtype=np.float16)
    xs = mb.TensorSpec(shape=(1, HIDDEN, 1, n), dtype=types.fp16)

    @mb.program(input_specs=[xs], opset_version=ct.target.iOS18)
    def p(x):
        return mb.identity(x=mb.conv(x=x, weight=w), name="y")
    return p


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


def convert(prog):
    return ct.convert(prog, convert_to="mlprogram",
                      compute_precision=ct.precision.FLOAT16,
                      compute_units=ct.ComputeUnit.CPU_AND_NE,
                      minimum_deployment_target=ct.target.iOS18)


def load(ml):
    path = Path("/tmp/et-s18-%d.mlpackage" % time.time_ns())
    ml.save(str(path))
    m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return m, path


def timed(model, feed, n=11):
    model.predict(feed)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        model.predict(feed)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2], ts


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

    out = {}
    for n in (64, 1408):
        feed = {"x": rng.randn(1, HIDDEN, 1, n).astype(np.float16)}
        # build
        ml_pass = convert(prog_passthrough(n))
        ml_id = convert(prog_identity_conv(n))
        ml_mlp_f = convert(prog_mlp(n, pack, shapes))
        ml_mlp_i = linear_quantize_weights(ml_mlp_f, config=cfg,
                                           joint_compression=False)
        for label, ml in (("passthrough", ml_pass), ("identity_conv", ml_id),
                          ("mlp_int8", ml_mlp_i), ("mlp_fp16", ml_mlp_f)):
            m, path = load(ml)
            med, ts = timed(m, feed)
            key = "%s@N%d" % (label, n)
            out[key] = {"median_ms": round(med, 3),
                        "samples_ms": [round(t, 3) for t in ts]}
            print("%-22s median %7.3f ms" % (key, med))
            del m
            try:
                import shutil
                shutil.rmtree(path)
            except Exception:
                pass

    # separation
    d = {}
    for n in (64, 1408):
        p = out["passthrough@N%d" % n]["median_ms"]
        ic = out["identity_conv@N%d" % n]["median_ms"]
        mi = out["mlp_int8@N%d" % n]["median_ms"]
        mf = out["mlp_fp16@N%d" % n]["median_ms"]
        d["N%d" % n] = {
            "call_io_floor_ms": p,
            "conv_op_ms": round(ic - p, 3),
            "mlp_int8_extra_over_conv_ms": round(mi - ic, 3),
            "mlp_fp16_extra_over_conv_ms": round(mf - ic, 3),
        }
    out["_separation"] = d
    RECEIPT.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", RECEIPT)


if __name__ == "__main__":
    main()
