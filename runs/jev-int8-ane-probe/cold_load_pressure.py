"""Step 33 — cold-load under memory pressure: does int8's half-size load faster when the cache is cold?

Step 15 measured the 24-program cold-load win (int8 9.57 vs fp16 14.51 s) with
a warm page cache. Step 32 showed a single RESIDENT program has no per-predict
int8 edge under pressure. The untested mechanism: under memory pressure the OS
evicts file-backed mlpackage pages, so a COLD load must re-fetch from disk —
where int8's half size (0.86 vs 1.73 GB across 24 programs) should pay off
MORE than in the warm-cache Step-15 measurement.

Method (both locks): build all 24 int8 and all 24 fp16 programs to a temp dir.
For each pressure level in {0, 6} GiB (background hog of touched anonymous
memory), drop the programs from the OS file cache by reading a large unrelated
file to flush, then time a FRESH ct.models.MLModel load of all 24 per
precision (model-load only, no predict). Repeat each (pressure, precision) 3x,
report median load time. If the int8-vs-fp16 cold-load gap GROWS with pressure,
the residency advantage strengthens under pressure; if it shrinks or stays,
the win is purely the warm-cache Step-15 figure. Receipt step33_cold_pressure.json.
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
RECEIPT = Path(__file__).with_name("step33_cold_pressure.json")
HIDDEN = 2048
PAD = 1408
LAYERS = 24
REPS = 3
PRESSURE_GIB = [0, 6]

_hog = []
_hog_lock = threading.Lock()


def set_pressure(gib):
    with _hog_lock:
        target = int(gib * 256)
        while len(_hog) > target:
            _hog.pop()
        while len(_hog) < target:
            _hog.append(np.ones((4 * 1024 * 1024,), dtype=np.uint8))


def flush_file_cache():
    # read a large unrelated region to push mlpackage pages out of cache
    buf = np.ones((2 * 1024 * 1024 * 1024,), dtype=np.uint8)
    buf[::4096] += 1
    _ = int(buf.sum())
    del buf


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


def build_all(weights, cfg):
    root = Path("/tmp/et-s33-progs-%d" % time.time_ns())
    root.mkdir(parents=True, exist_ok=True)
    for L in range(LAYERS):
        pack = {}
        for name in ("gate", "up", "down"):
            pack[name] = np.asarray(
                weights["model.language_model.layers.%d.mlp.%s_proj.weight" % (L, name)]
                .astype(mx.float32)).astype(np.float16)
        shapes = {n: pack[n].shape for n in ("gate", "up", "down")}
        base = ct.convert(prog_mlp(pack, shapes), convert_to="mlprogram",
                          compute_precision=ct.precision.FLOAT16,
                          compute_units=ct.ComputeUnit.CPU_AND_NE,
                          minimum_deployment_target=ct.target.iOS18)
        base.save(str(root / ("fp16-L%d.mlpackage" % L)))
        q = linear_quantize_weights(base, config=cfg, joint_compression=False)
        q.save(str(root / ("int8-L%d.mlpackage" % L)))
    return root


def cold_load(root, prec):
    # flush cache, then time loading all 24 fresh
    flush_file_cache()
    t0 = time.perf_counter()
    models = []
    for L in range(LAYERS):
        m = ct.models.MLModel(str(root / ("%s-L%d.mlpackage" % (prec, L))),
                              compute_units=ct.ComputeUnit.CPU_AND_NE)
        models.append(m)
    dt = time.perf_counter() - t0
    del models
    return dt


def main():
    w = mx.load(MODEL + "/model.safetensors")
    cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel"))
    print("building 24 int8 + 24 fp16 programs...", flush=True)
    root = build_all(w, cfg)
    del w
    print("built at", root, flush=True)

    out = {"pressure_gib": PRESSURE_GIB, "reps": REPS, "int8_s": {}, "fp16_s": {}}
    for gib in PRESSURE_GIB:
        print("setting pressure %d GiB" % gib, flush=True)
        set_pressure(gib)
        time.sleep(1.0)
        for prec in ("int8", "fp16"):
            times = []
            for rep in range(REPS):
                dt = cold_load(root, prec)
                times.append(round(dt, 3))
                print("  pressure %d  %s cold-load rep %d: %.3f s" % (gib, prec, rep, dt), flush=True)
            out["%s_s" % prec][str(gib)] = {"median_s": round(statistics.median(times), 3),
                                            "samples_s": times}

    set_pressure(0)
    out["gap_s"] = {g: round(out["fp16_s"][g]["median_s"] - out["int8_s"][g]["median_s"], 3)
                    for g in map(str, PRESSURE_GIB)}
    print("int8-vs-fp16 cold-load gap by pressure:", out["gap_s"])
    try:
        import shutil
        shutil.rmtree(root)
    except Exception:
        pass
    RECEIPT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", RECEIPT)


if __name__ == "__main__":
    main()
