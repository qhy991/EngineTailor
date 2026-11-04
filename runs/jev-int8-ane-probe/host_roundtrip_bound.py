"""Step 38 — price the host round-trip: upper bound of "keep MLP output GPU-resident".

The host-chain leftover idea: if the wavefront MLP output were kept GPU-resident
and the next chunk's feed never made a host round-trip, some per-chunk host cost
would vanish. Falsifier-first: measure the SIZE of that cost. If it's tiny vs
the predict lane, the idea dies without any enginetailor change.

Method (both locks): build ONE int8 layer-0 PAD=1408 program. Warm. Then
measure, per predict at the deployed shape [1,2048,1,1408]:
  (a) full predict + np.asarray(output)   -- includes output device->host copy
  (b) predict, DROP output                -- no output materialization on host
  (c) predict + np.asarray + feed-repack  -- (a) plus building the next chunk's
      feed: slice the output's first n columns and zero-pad into a fresh
      [1,2048,1,1408] contiguous fp16 array (the host round-trip the idea
      would eliminate)
R=13 rounds interleaved a/b/c. The deltas (a-b) = output copy cost, (c-a) =
feed-repack cost. Multiply by 24 layers x 2 chunks (K=2) for the request-level
upper bound. Receipt step38_host_roundtrip.json.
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
RECEIPT = Path(__file__).with_name("step38_host_roundtrip.json")
HIDDEN = 2048
PAD = 1408
ROUNDS = 13
REPS = 7
NLAYERS = 24
K = 2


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


def main():
    rng = np.random.default_rng(0)
    w = mx.load(MODEL + "/model.safetensors")
    cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel"))
    tmp = Path("/tmp/et-s38-progs")
    tmp.mkdir(parents=True, exist_ok=True)
    pack = {}
    for name in ("gate", "up", "down"):
        pack[name] = np.asarray(
            w["model.language_model.layers.0.mlp.%s_proj.weight" % name]
            .astype(mx.float32)).astype(np.float16)
    shapes = {n: pack[n].shape for n in ("gate", "up", "down")}
    del w
    base = ct.convert(prog_mlp(pack, shapes), convert_to="mlprogram",
                      compute_precision=ct.precision.FLOAT16,
                      compute_units=ct.ComputeUnit.CPU_AND_NE,
                      minimum_deployment_target=ct.target.iOS18)
    q = linear_quantize_weights(base, config=cfg, joint_compression=False)
    p8 = tmp / "L0-int8.mlpackage"
    q.save(str(p8))
    m = ct.models.MLModel(str(p8), compute_units=ct.ComputeUnit.CPU_AND_NE)
    feed = (rng.standard_normal((1, HIDDEN, 1, PAD)) * 0.7).astype(np.float16)

    for _ in range(5):
        m.predict({"x": feed})

    ta, tb, tc = [], [], []
    nchunk = PAD // 2
    for r in range(ROUNDS):
        # (a) full predict + materialize output
        ts = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            o = m.predict({"x": feed})
            arr = np.asarray(o["y"])
            ts.append((time.perf_counter() - t0) * 1e3)
        ta.append(statistics.median(ts))
        # (b) predict, drop output
        ts = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            m.predict({"x": feed})
            ts.append((time.perf_counter() - t0) * 1e3)
        tb.append(statistics.median(ts))
        # (c) predict + materialize + repack next feed
        ts = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            o = m.predict({"x": feed})
            arr = np.asarray(o["y"])
            newfeed = np.zeros((1, HIDDEN, 1, PAD), dtype=np.float16)
            newfeed[0, :, 0, :nchunk] = arr[0, :, 0, :nchunk]
            ts.append((time.perf_counter() - t0) * 1e3)
        tc.append(statistics.median(ts))

    ma, mb_, mc = statistics.median(ta), statistics.median(tb), statistics.median(tc)
    out_copy = ma - mb_
    repack = mc - ma
    roundtrip = mc - mb_
    calls = NLAYERS * K
    out = {
        "rounds": ROUNDS, "reps": REPS, "shape": [1, HIDDEN, 1, PAD],
        "a_predict_plus_copy_ms": round(ma, 3),
        "b_predict_drop_ms": round(mb_, 3),
        "c_predict_copy_repack_ms": round(mc, 3),
        "output_copy_ms": round(out_copy, 3),
        "feed_repack_ms": round(repack, 3),
        "host_roundtrip_ms": round(roundtrip, 3),
        "calls_per_request": calls,
        "request_level_roundtrip_ms": round(roundtrip * calls, 2),
        "samples": {"a": [round(x, 2) for x in ta],
                    "b": [round(x, 2) for x in tb],
                    "c": [round(x, 2) for x in tc]},
    }
    print("a (predict+copy)   %.3f ms" % ma, flush=True)
    print("b (predict drop)   %.3f ms" % mb_, flush=True)
    print("c (copy + repack)  %.3f ms" % mc, flush=True)
    print("output copy        %.3f ms/predict" % out_copy, flush=True)
    print("feed repack        %.3f ms/predict" % repack, flush=True)
    print("host round-trip    %.3f ms/predict  x%d calls = %.1f ms/request" % (
        roundtrip, calls, roundtrip * calls), flush=True)
    RECEIPT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", RECEIPT)


if __name__ == "__main__":
    main()
