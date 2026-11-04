"""Step 30 — fixed-vs-variable decomposition at the DEPLOYED shape, per precision.

Step 29's "floor" is the N=64 small-program floor. But the wavefront deploys a
FIXED PAD=1408 shape and zero-pads, so the operationally relevant floor for any
right-sized/bucketed design is the PURE PASSTHROUGH cost at N=1408 — what a
chunk pays even with ~0 real columns (IO + invocation, no conv). Combined with
the MLP cost, this separates:
   passthrough(N)            = per-call IO/invocation floor at shape N
   MLP(N) - passthrough(N)   = the conv+SiLU compute at shape N
Measure passthrough AND MLP (int8 and fp16) at N in {64, 1408} in ONE locked
process, interleaved, R=13, samples stored. This pins the true fixed overhead
at the deployed shape and the per-precision compute share, closing the loop on
Steps 17/18 (which measured passthrough only at 1408 and only fp16 MLP). Both
locks. Receipt step30_fixed_vs_variable.json.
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
RECEIPT = Path(__file__).with_name("step30_fixed_vs_variable.json")
HIDDEN = 2048
L = 0
NS = [64, 1408]
ROUNDS = 13


def prog_passthrough(n):
    xs = mb.TensorSpec(shape=(1, HIDDEN, 1, n), dtype=types.fp16)

    @mb.program(input_specs=[xs], opset_version=ct.target.iOS18)
    def p(x):
        return mb.identity(x=x, name="y")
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
        base = ct.convert(prog_mlp(n, pack, shapes), convert_to="mlprogram",
                          compute_precision=ct.precision.FLOAT16,
                          compute_units=ct.ComputeUnit.CPU_AND_NE,
                          minimum_deployment_target=ct.target.iOS18)
        variants = {
            "passthrough": ct.convert(prog_passthrough(n), convert_to="mlprogram",
                                      compute_precision=ct.precision.FLOAT16,
                                      compute_units=ct.ComputeUnit.CPU_AND_NE,
                                      minimum_deployment_target=ct.target.iOS18),
            "mlp_fp16": base,
            "mlp_int8": linear_quantize_weights(base, config=cfg, joint_compression=False),
        }
        for label, ml in variants.items():
            path = Path("/tmp/et-s30-%s-%d-%d.mlpackage" % (label, n, time.time_ns()))
            ml.save(str(path))
            m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
            feed = {"x": rng.randn(1, HIDDEN, 1, n).astype(np.float16)}
            for _ in range(3):
                m.predict(feed)
            models[(label, n)] = (m, path, feed)

    labels = ["passthrough", "mlp_int8", "mlp_fp16"]
    samples = {(l, n): [] for l in labels for n in NS}
    for rnd in range(ROUNDS):
        for n in NS:
            for l in labels:
                m, _, feed = models[(l, n)]
                t0 = time.perf_counter()
                m.predict(feed)
                samples[(l, n)].append((time.perf_counter() - t0) * 1000.0)

    out = {"ns": NS, "rounds": ROUNDS, "results": {}}
    print("%-6s %-12s %-12s %-12s" % ("N", "passthrough", "mlp_int8", "mlp_fp16"))
    for n in NS:
        row = {}
        line = "%-6d" % n
        for l in labels:
            md = round(statistics.median(samples[(l, n)]), 3)
            row[l] = md
            line += " %-12.3f" % md
        # decomposition
        row["int8_compute_share_ms"] = round(row["mlp_int8"] - row["passthrough"], 3)
        row["fp16_compute_share_ms"] = round(row["mlp_fp16"] - row["passthrough"], 3)
        row["int8_fixed_frac"] = round(row["passthrough"] / row["mlp_int8"], 3)
        row["fp16_fixed_frac"] = round(row["passthrough"] / row["mlp_fp16"], 3)
        out["results"][str(n)] = row
        print(line, flush=True)

    for n in NS:
        r = out["results"][str(n)]
        print("N=%d  floor=%.3f  int8 compute=%.3f (fixed %.0f%%)  fp16 compute=%.3f (fixed %.0f%%)" %
              (n, r["passthrough"], r["int8_compute_share_ms"], 100 * r["int8_fixed_frac"],
               r["fp16_compute_share_ms"], 100 * r["fp16_fixed_frac"]), flush=True)

    for key, (m, path, _) in models.items():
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
