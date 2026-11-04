"""Step 21 — what kind of GPU load degrades the big-tile ANE predict? (mechanism)

Step 20 found the fixed-1408 int8 tile degrades 11.59->18.72 ms (+62%) under a
large-matmul GPU load while the right-sized 318 tile barely moves (+7%). That
used ONE synthetic load (4096x4096 fp16 matmul). Before trusting "amplified by
overlap", characterize the interference: WHICH gpu load hurts the big tile?

Load variants (background daemon thread, MLX):
  idle       : no load (control)
  matmul     : 4096x4096 fp16 a@b  (compute/SM + weight-stream bandwidth)
  bandwidth  : read+scale a 1GiB fp32 buffer repeatedly (pure DRAM bandwidth)
  smallgemm  : 512x512 fp32 a@b    (SM occupancy, little bandwidth)
  copy       : mx.copy of a 256MiB buffer (GPU copy engines)

Measure the int8 ANE predict at N in {318, 1408} under each (1 warmup + 15
predicts, median, both locks). If `bandwidth` reproduces the +62% but
`smallgemm` does not, the mechanism is DRAM-bandwidth contention (the big tile
streams 0.86 GB of int8 weights + activations and competes with the mixer for
DRAM); if `smallgemm` also hurts, it is SM/scheduler contention. Layer-0 int8.
Receipt step21_interference.json.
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
RECEIPT = Path(__file__).with_name("step21_interference.json")
HIDDEN = 2048
L = 0
NS = [318, 1408]

_stop = threading.Event()


def _loop(fn):
    while not _stop.is_set():
        fn()


def load_matmul():
    a = mx.random.normal((4096, 4096)).astype(mx.float16)
    b = mx.random.normal((4096, 4096)).astype(mx.float16)
    mx.eval(a, b)
    return lambda: mx.eval(a @ b)


def load_bandwidth():
    a = mx.random.normal((268435456,)).astype(mx.float32)  # 1 GiB
    mx.eval(a)
    return lambda: mx.eval(a * 1.0000001)


def load_smallgemm():
    a = mx.random.normal((512, 512)).astype(mx.float32)
    b = mx.random.normal((512, 512)).astype(mx.float32)
    mx.eval(a, b)
    return lambda: mx.eval(a @ b)


def load_copy():
    a = mx.random.normal((67108864,)).astype(mx.float32)  # 256 MiB
    mx.eval(a)
    return lambda: mx.eval(mx.copy(a) if hasattr(mx, "copy") else a * 1.0)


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
    path = Path("/tmp/et-s21-%d-%d.mlpackage" % (n, time.time_ns()))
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
    for n in NS:
        m, path = build(n, pack, shapes)
        models[n] = (m, path, {"x": rng.randn(1, HIDDEN, 1, n).astype(np.float16)})

    variants = [("idle", None), ("matmul", load_matmul),
                ("bandwidth", load_bandwidth), ("smallgemm", load_smallgemm),
                ("copy", load_copy)]
    out = {"ns": NS, "results": {}}
    for vname, vfn in variants:
        th = None
        if vfn is not None:
            _stop.clear()
            fn = vfn()
            th = threading.Thread(target=_loop, args=(fn,), daemon=True)
            th.start()
            time.sleep(1.0)
        try:
            res = {}
            for n in NS:
                m, _, feed = models[n]
                res[str(n)] = round(timed(m, feed), 3)
            out["results"][vname] = res
            print("%-10s N318 %7.3f ms   N1408 %7.3f ms" %
                  (vname, res["318"], res["1408"]), flush=True)
        finally:
            if th is not None:
                _stop.set()
                th.join(timeout=5)

    # degradation vs idle
    deg = {}
    idle = out["results"]["idle"]
    for vname in ("matmul", "bandwidth", "smallgemm", "copy"):
        deg[vname] = {n: round(out["results"][vname][n] / idle[n], 3) for n in ("318", "1408")}
    out["degradation_ratio_vs_idle"] = deg
    print("degradation x idle:", deg)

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
