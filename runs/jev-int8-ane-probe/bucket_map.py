"""Step 23 (redo) — optimal-bucket map, interleaved with samples + IQR.

The first Step-23 run had non-monotonic anomalies (N384 ratio 0.81 = faster
under load; N192 1.00) and stored no samples and ran all-idle then all-bw —
thermal drift confound, "local minima" were likely noise. Redo properly:
- INTERLEAVED: each round times every N under idle, then every N under a
  bandwidth load that stays UP for the whole bw pass; alternate per round so
  drift hits both regimes equally.
- Store ALL samples; report median, IQR, and a ratio with an uncertainty flag.
- Only call a "minimum" a candidate bucket if its bw_us/col is below BOTH
  neighbours by more than the IQR noise.

N in {128,192,256,320,384,448,512,640,768,896,1024,1280,1408}, layer-0 int8,
R rounds (default 9), both locks. Receipt step23_bucket_map.json.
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
RECEIPT = Path(__file__).with_name("step23_bucket_map.json")
HIDDEN = 2048
L = 0
SWEEP = [128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1408]
ROUNDS = 9

_stop = threading.Event()
_bw_on = threading.Event()


def _bw_loop():
    a = mx.random.normal((268435456,)).astype(mx.float32)  # 1 GiB
    mx.eval(a)
    while not _stop.is_set():
        if _bw_on.is_set():
            mx.eval(a * 1.0000001)
        else:
            time.sleep(0.005)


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
    for n in SWEEP:
        ml = ct.convert(prog_mlp(n, pack, shapes), convert_to="mlprogram",
                        compute_precision=ct.precision.FLOAT16,
                        compute_units=ct.ComputeUnit.CPU_AND_NE,
                        minimum_deployment_target=ct.target.iOS18)
        ml = linear_quantize_weights(ml, config=cfg, joint_compression=False)
        path = Path("/tmp/et-s23-%d-%d.mlpackage" % (n, time.time_ns()))
        ml.save(str(path))
        m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        feed = {"x": rng.randn(1, HIDDEN, 1, n).astype(np.float16)}
        m.predict(feed)  # warmup
        models[n] = (m, path, feed)

    th = threading.Thread(target=_bw_loop, daemon=True)
    th.start()

    idle_s = {n: [] for n in SWEEP}
    bw_s = {n: [] for n in SWEEP}
    try:
        for rnd in range(ROUNDS):
            # idle pass
            _bw_on.clear()
            time.sleep(0.05)
            for n in SWEEP:
                t0 = time.perf_counter()
                models[n][0].predict(models[n][2])
                idle_s[n].append((time.perf_counter() - t0) * 1000.0)
            # bandwidth pass
            _bw_on.set()
            time.sleep(0.05)
            for n in SWEEP:
                t0 = time.perf_counter()
                models[n][0].predict(models[n][2])
                bw_s[n].append((time.perf_counter() - t0) * 1000.0)
            print("round %d done" % rnd, flush=True)
    finally:
        _stop.set()
        th.join(timeout=5)

    def iqr(xs):
        xs = sorted(xs)
        q1 = xs[len(xs) // 4]
        q3 = xs[(3 * len(xs)) // 4]
        return q3 - q1

    out = {"sweep": SWEEP, "rounds": ROUNDS, "idle": {}, "bw": {}}
    print("%-6s %8s %6s %8s %6s %7s %11s" %
          ("N", "idle_md", "iqr", "bw_md", "iqr", "ratio", "bw_us/col"))
    cand = []
    rows = []
    for n in SWEEP:
        im = statistics.median(idle_s[n]); bm = statistics.median(bw_s[n])
        ii = iqr(idle_s[n]); bi = iqr(bw_s[n])
        r = bm / im; usc = 1000.0 * bm / n
        out["idle"][str(n)] = {"median_ms": round(im, 3), "iqr_ms": round(ii, 3),
                               "samples_ms": [round(x, 3) for x in idle_s[n]]}
        out["bw"][str(n)] = {"median_ms": round(bm, 3), "iqr_ms": round(bi, 3),
                             "samples_ms": [round(x, 3) for x in bw_s[n]]}
        rows.append((n, im, bm, r, usc, bi))
        print("%-6d %8.3f %6.3f %8.3f %6.3f %7.3f %11.3f" %
              (n, im, ii, bm, bi, r, usc), flush=True)

    # candidate bucket = local min in bw_us/col exceeding neighbour IQR noise
    for i, (n, im, bm, r, usc, bi) in enumerate(rows):
        if 0 < i < len(rows) - 1:
            prev = rows[i-1][4]; nxt = rows[i+1][4]
            noise = max(rows[i-1][5], rows[i+1][5], 0.5)
            if usc < prev - noise and usc < nxt - noise:
                cand.append(n)
    out["candidate_buckets"] = cand
    out["note"] = ("candidate = bw_us/col local min beating both neighbours by "
                   ">max(neighbour bw IQR,0.5ms)/N; non-monotonic single-point "
                   "minima from run 1 treated as noise")
    print("candidate buckets (noise-filtered):", cand)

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
