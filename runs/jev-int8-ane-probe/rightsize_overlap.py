"""Step 20 — does the right-sized recovery survive GPU overlap? (the honest test)

Step 19 measured the int8 MLP column-scalable: fixed-1408 = 12.05 ms vs
right-sized(318) ~3.0 ms, projecting ~9 ms/layer (~215 ms/req) recoverable.
But this probe's own calibration lesson is that the ANE lane is ~85% HIDDEN
behind the GPU mixer lane — so the per-request EXPOSED saving could be far
smaller than the sum. Before Step 19's recovery becomes a lever, measure the
recovery under a concurrent GPU load that mimics the shipped schedule.

For N in {318, 704, 1408} (row-673 cols, K=4 PAD, K=2 PAD):
  idle    : ANE-only predict median (1 warmup + 11 predicts)
  gpu     : same, while a background MLX matmul loop saturates the GPU
The right-sized recovery R = fixed1408_median - rightN_median under each load.
If R_gpu ~ R_idle, the recovery is overlap-independent (a real lever). If
R_gpu << R_idle, the recovery is hidden behind the GPU lane and the per-request
EV is small (same lesson as int8).

GPU load: a daemon thread running repeated large MLX matmuls (mx.eval) for the
duration of the 'gpu' measurement. Both locks. Layer-0 int8 recipe. Receipt
step20_rightsize_overlap.json.
"""
import json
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
RECEIPT = Path(__file__).with_name("step20_rightsize_overlap.json")
HIDDEN = 2048
L = 0
SHAPES_N = [318, 704, 1408]

_gpu_stop = threading.Event()


def _gpu_worker():
    # saturate the GPU with repeated fp16 matmuls
    a = mx.random.normal((4096, 4096)).astype(mx.float16)
    b = mx.random.normal((4096, 4096)).astype(mx.float16)
    mx.eval(a, b)
    while not _gpu_stop.is_set():
        c = a @ b
        mx.eval(c)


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


def build(n, pack, shapes):
    ml = ct.convert(prog_mlp(n, pack, shapes), convert_to="mlprogram",
                    compute_precision=ct.precision.FLOAT16,
                    compute_units=ct.ComputeUnit.CPU_AND_NE,
                    minimum_deployment_target=ct.target.iOS18)
    cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel"))
    ml = linear_quantize_weights(ml, config=cfg, joint_compression=False)
    path = Path("/tmp/et-s20-%d-%d.mlpackage" % (n, time.time_ns()))
    ml.save(str(path))
    m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return m, path


def timed(model, feed, n=15):
    model.predict(feed)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        model.predict(feed)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]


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

    models = {}
    for n in SHAPES_N:
        m, path = build(n, pack, shapes)
        models[n] = (m, path, {"x": rng.randn(1, HIDDEN, 1, n).astype(np.float16)})

    out = {"shapes_n": SHAPES_N, "idle_ms": {}, "gpu_ms": {}}
    # ---- idle ----
    for n in SHAPES_N:
        m, _, feed = models[n]
        out["idle_ms"][str(n)] = round(timed(m, feed), 3)
        print("idle  N=%-5d median %7.3f ms" % (n, out["idle_ms"][str(n)]), flush=True)

    # ---- under GPU load ----
    _gpu_stop.clear()
    th = threading.Thread(target=_gpu_worker, daemon=True)
    th.start()
    time.sleep(1.0)  # let the GPU load spin up
    try:
        for n in SHAPES_N:
            m, _, feed = models[n]
            out["gpu_ms"][str(n)] = round(timed(m, feed), 3)
            print("gpu   N=%-5d median %7.3f ms" % (n, out["gpu_ms"][str(n)]), flush=True)
    finally:
        _gpu_stop.set()
        th.join(timeout=5)

    fixed = "1408"
    out["recovery_ms"] = {
        "idle": {n: round(out["idle_ms"][fixed] - out["idle_ms"][n], 3) for n in map(str, SHAPES_N)},
        "gpu": {n: round(out["gpu_ms"][fixed] - out["gpu_ms"][n], 3) for n in map(str, SHAPES_N)},
    }
    print("recovery idle:", out["recovery_ms"]["idle"])
    print("recovery gpu :", out["recovery_ms"]["gpu"])

    for n, (m, path, _) in models.items():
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
