"""Step 32 — does the int8 program's smaller footprint help under memory pressure?

The int8 program is ~half the bytes of fp16 (37.8 vs 75.5 MB per layer). On a
16 GB M4 running the model + GPU mixer + 24 ANE programs, smaller footprint
could mean less eviction / fewer page-ins under memory pressure — an
overlap-INDEPENDENT advantage (like disk and cold-start) that the lane-overlap
argument does not erode. This measures whether predict latency for int8 vs fp16
diverges as system memory pressure rises.

Method (both locks): build the layer-0 int8 + fp16 programs at PAD=1408. Warm
both. Then, in interleaved rounds, time predicts while a background thread
progressively allocates and touches large anonymous buffers to raise memory
pressure (0, ~4 GiB, ~8 GiB touched). Report per-precision median predict at
each pressure level (R=13 rounds each, samples stored). If int8 degrades less
than fp16 as pressure rises, that is a measured residency advantage; if both
degrade equally, the smaller footprint buys nothing steady-state at these
pressures. Receipt step32_residency.json.
"""
import json
import statistics
import threading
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
RECEIPT = Path(__file__).with_name("step32_residency.json")
HIDDEN = 2048
PAD = 1408
L = 0
ROUNDS = 13
PRESSURE_GIB = [0, 4, 8]

_hog = []
_hog_lock = threading.Lock()


def set_pressure(gib):
    with _hog_lock:
        target = int(gib * 256)  # 256 x 4MiB chunks per GiB
        while len(_hog) > target:
            _hog.pop()
        while len(_hog) < target:
            a = np.ones((4 * 1024 * 1024,), dtype=np.uint8)  # 4 MiB, touched
            _hog.append(a)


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

    base = ct.convert(prog_mlp(pack, shapes), convert_to="mlprogram",
                      compute_precision=ct.precision.FLOAT16,
                      compute_units=ct.ComputeUnit.CPU_AND_NE,
                      minimum_deployment_target=ct.target.iOS18)
    variants = {"fp16": base,
                "int8": linear_quantize_weights(base, config=cfg, joint_compression=False)}
    models = {}
    for prec, ml in variants.items():
        path = Path("/tmp/et-s32-%s-%d.mlpackage" % (prec, time.time_ns()))
        ml.save(str(path))
        m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        feed = {"x": rng.randn(1, HIDDEN, 1, PAD).astype(np.float16)}
        for _ in range(3):
            m.predict(feed)
        models[prec] = (m, path, feed)

    out = {"pressure_gib": PRESSURE_GIB, "rounds": ROUNDS, "int8": {}, "fp16": {}}
    for gib in PRESSURE_GIB:
        print("raising pressure to %d GiB..." % gib, flush=True)
        set_pressure(gib)
        time.sleep(1.0)
        samples = {"int8": [], "fp16": []}
        for rnd in range(ROUNDS):
            for prec in ("int8", "fp16"):
                m, _, feed = models[prec]
                t0 = time.perf_counter()
                m.predict(feed)
                samples[prec].append((time.perf_counter() - t0) * 1000.0)
        for prec in ("int8", "fp16"):
            md = round(statistics.median(samples[prec]), 3)
            out[prec][str(gib)] = {"median_ms": md,
                                   "samples_ms": [round(x, 3) for x in samples[prec]]}
        print("pressure %d GiB: int8 %.3f ms  fp16 %.3f ms" %
              (gib, out["int8"][str(gib)]["median_ms"], out["fp16"][str(gib)]["median_ms"]),
              flush=True)

    set_pressure(0)  # release the hog
    # degradation from 0 -> 8 GiB
    out["degradation_0_to_8"] = {
        "int8": round(out["int8"]["8"]["median_ms"] - out["int8"]["0"]["median_ms"], 3),
        "fp16": round(out["fp16"]["8"]["median_ms"] - out["fp16"]["0"]["median_ms"], 3),
    }
    print("degradation 0->8 GiB:", out["degradation_0_to_8"])

    for prec, (m, path, _) in models.items():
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
