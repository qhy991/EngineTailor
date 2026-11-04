"""Step 29 — same-process interleaved int8-vs-fp16 at the K-decisive shapes.

Step 28 measured the fp16 K-pricing in one process but compared it against the
int8 numbers from DIFFERENT runs (Steps 25/27). Step 27 established ~0.1 ms / <1%
run-to-run SoC noise, so a cross-run fp16/int8 ratio (and the relative K
verdict) carries that noise. This measures int8 AND fp16 at the three decisive
shapes (N=64 floor, N=572 = row-1177 K=4, N=1144 = row-1177 K=2, N=1408 = PAD)
in ONE locked process, interleaved per round (R=13), samples stored, median +
IQR. Reports per-precision per-shape medians, the int8/fp16 ratio at each shape
(same-process, so the ratio is drift-free), and the K=2-vs-K=4 lane comparison
for BOTH precisions from the same session. Layer 0. Both locks. Receipt
step29_fp16_int8_interleaved.json.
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
RECEIPT = Path(__file__).with_name("step29_fp16_int8_interleaved.json")
HIDDEN = 2048
L = 0
NS = [64, 572, 1144, 1408]
ROUNDS = 13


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

    models = {}  # (prec, n) -> (model, path, feed)
    for n in NS:
        base = ct.convert(prog_mlp(n, pack, shapes), convert_to="mlprogram",
                          compute_precision=ct.precision.FLOAT16,
                          compute_units=ct.ComputeUnit.CPU_AND_NE,
                          minimum_deployment_target=ct.target.iOS18)
        for prec, ml in (("fp16", base),
                         ("int8", linear_quantize_weights(base, config=cfg,
                                                          joint_compression=False))):
            path = Path("/tmp/et-s29-%s-%d-%d.mlpackage" % (prec, n, time.time_ns()))
            ml.save(str(path))
            m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
            feed = {"x": rng.randn(1, HIDDEN, 1, n).astype(np.float16)}
            for _ in range(3):
                m.predict(feed)
            models[(prec, n)] = (m, path, feed)

    samples = {(prec, n): [] for prec in ("int8", "fp16") for n in NS}
    for rnd in range(ROUNDS):
        for n in NS:
            for prec in ("int8", "fp16"):
                m, _, feed = models[(prec, n)]
                t0 = time.perf_counter()
                m.predict(feed)
                samples[(prec, n)].append((time.perf_counter() - t0) * 1000.0)

    def med(xs):
        return round(statistics.median(xs), 3)

    def iqr(xs):
        xs = sorted(xs)
        return round(xs[(3 * len(xs)) // 4] - xs[len(xs) // 4], 3)

    out = {"ns": NS, "rounds": ROUNDS, "int8": {}, "fp16": {}, "ratio_fp16_over_int8": {}}
    print("%-6s %-9s %-9s %-9s" % ("N", "int8_md", "fp16_md", "fp16/int8"))
    for n in NS:
        i8 = med(samples[("int8", n)]); f16 = med(samples[("fp16", n)])
        out["int8"][str(n)] = {"median_ms": i8, "iqr_ms": iqr(samples[("int8", n)]),
                               "samples_ms": [round(x, 3) for x in samples[("int8", n)]]}
        out["fp16"][str(n)] = {"median_ms": f16, "iqr_ms": iqr(samples[("fp16", n)]),
                               "samples_ms": [round(x, 3) for x in samples[("fp16", n)]]}
        out["ratio_fp16_over_int8"][str(n)] = round(f16 / i8, 3)
        print("%-6d %-9.3f %-9.3f %-9.3f" % (n, i8, f16, f16 / i8), flush=True)

    for prec in ("int8", "fp16"):
        k2 = 2 * out[prec]["1144"]["median_ms"]
        k4 = 4 * out[prec]["572"]["median_ms"]
        out[prec]["k2_lane_ms"] = round(k2, 3)
        out[prec]["k4_lane_ms"] = round(k4, 3)
        out[prec]["k4_minus_k2_ms"] = round(k4 - k2, 3)
        out[prec]["k2_wins_or_ties"] = bool(k2 <= k4)
        print("%s  K2 lane=%.3f  K4 lane=%.3f  K4-K2=%.3f  K2wins=%s" %
              (prec, k2, k4, k4 - k2, out[prec]["k2_wins_or_ties"]), flush=True)

    for (prec, n), (m, path, _) in models.items():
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
