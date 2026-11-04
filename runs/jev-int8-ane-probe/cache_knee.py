"""Step 22 — where is the cache/bandwidth knee? (slopes of the right-size curve)

Step 21 claimed the right-sized tile "fits cache" while the 1408 tile is
DRAM-bound — asserted, not measured. Measure it via the SLOPE of the
right-size curve under two memory regimes:

  idle      : no GPU load  -> effective bandwidth is the ANE's own (cache+DRAM)
  bandwidth : saturating DRAM GPU load (1 GiB fp32 read+scale) -> forces DRAM
              contention on the streamed data

For each regime, time the int8 MLP at N in {64,128,256,384,512,768,1024,1408}
(dense feed, 1 warmup + 11 predicts, median, both locks) and fit
median = intercept + slope*N over a LOW window (N<=512) and a HIGH window
(N>=512). A tile that fits cache shows a small slope (per-column cost ~free);
a DRAM-bound tile shows a slope that grows under the bandwidth load. The N at
which idle and bandwidth slopes diverge is the working-set/cache knee.

Layer-0 int8. Receipt step22_cache_knee.json.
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
RECEIPT = Path(__file__).with_name("step22_cache_knee.json")
HIDDEN = 2048
L = 0
SWEEP = [64, 128, 256, 384, 512, 768, 1024, 1408]
LOW = [n for n in SWEEP if n <= 512]
HIGH = [n for n in SWEEP if n >= 512]

_stop = threading.Event()


def _bw_loop():
    a = mx.random.normal((268435456,)).astype(mx.float32)  # 1 GiB
    mx.eval(a)
    while not _stop.is_set():
        mx.eval(a * 1.0000001)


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


def fit(ns, ys):
    n = len(ns); sx = sum(ns); sy = sum(ys)
    sxx = sum(x * x for x in ns); sxy = sum(x * y for x, y in zip(ns, ys))
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    a = (sy - b * sx) / n
    return a, b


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
    for n in SWEEP:
        ml = ct.convert(prog_mlp(n, pack, shapes), convert_to="mlprogram",
                        compute_precision=ct.precision.FLOAT16,
                        compute_units=ct.ComputeUnit.CPU_AND_NE,
                        minimum_deployment_target=ct.target.iOS18)
        ml = linear_quantize_weights(ml, config=cfg, joint_compression=False)
        path = Path("/tmp/et-s22-%d-%d.mlpackage" % (n, time.time_ns()))
        ml.save(str(path))
        m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        models[n] = (m, path, {"x": rng.randn(1, HIDDEN, 1, n).astype(np.float16)})

    def run_regime():
        meds = {}
        for n in SWEEP:
            m, _, feed = models[n]
            m.predict(feed)
            ts = []
            for _ in range(11):
                t0 = time.perf_counter()
                m.predict(feed)
                ts.append((time.perf_counter() - t0) * 1000.0)
            ts.sort()
            meds[n] = ts[len(ts) // 2]
        return meds

    out = {"sweep": SWEEP}
    # idle
    idle = run_regime()
    out["idle_ms"] = {str(n): round(idle[n], 3) for n in SWEEP}
    # bandwidth
    _stop.clear()
    th = threading.Thread(target=_bw_loop, daemon=True)
    th.start()
    time.sleep(1.0)
    try:
        bw = run_regime()
    finally:
        _stop.set()
        th.join(timeout=5)
    out["bandwidth_ms"] = {str(n): round(bw[n], 3) for n in SWEEP}

    for regime, meds in (("idle", idle), ("bandwidth", bw)):
        print(regime, {n: round(meds[n], 3) for n in SWEEP})

    fits = {}
    for regime, meds in (("idle", idle), ("bandwidth", bw)):
        la, lb = fit(LOW, [meds[n] for n in LOW])
        ha, hb = fit(HIGH, [meds[n] for n in HIGH])
        fits[regime] = {
            "low": {"intercept_ms": round(la, 3), "slope_us_per_col": round(1000 * lb, 3)},
            "high": {"intercept_ms": round(ha, 3), "slope_us_per_col": round(1000 * hb, 3)},
        }
    out["fits"] = fits
    # degradation ratio per N
    out["deg_ratio"] = {str(n): round(bw[n] / idle[n], 3) for n in SWEEP}
    print("fits:", json.dumps(fits, indent=1))
    print("deg:", out["deg_ratio"])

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
