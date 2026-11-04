"""Step 31 — per-chunk right-sizing vs one-PAD-family, K in {2,3,4,6}, MEASURED.

Steps 25-26 priced K assuming ane.py's one-PAD-family-per-K (every chunk pays
the max-chunk-len tile). But Steps 24/30 show right-sizing saves at small N, so
PER-CHUNK right-sizing (compile each chunk at its OWN column count) is a
distinct hybrid not yet priced. For a row split into K chunks, per-chunk
right-sizing costs sum(cost(len_k)); one-family costs K*cost(max_len). The
difference is the within-row len spread (small for equal splits) but the FLOOR
stacking (K x per-call floor) grows with K.

Measure the int8 MLP cost at every distinct chunk-len arising for K in
{2,3,4,6} across the 4 wavefront rows (1177, 1481, 655, 1196), plus N=64 floor,
both locks, 1 warmup + 13 predicts, median, layer 0. Then price:
  per_chunk(K) = sum_k cost(len_k)         (right-size each chunk)
  one_family(K) = K * cost(max_len)        (ane.py current)
  best(K) = min over the two
and report whether ANY (row, K) beats the K=2 one-family baseline (the deployed
config). Receipt step31_per_chunk.json.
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
RECEIPT = Path(__file__).with_name("step31_per_chunk.json")
HIDDEN = 2048
L = 0
ROWS = {"1177": 2288, "1481": 2676, "655": 2786, "1196": 2733}
KS = [2, 3, 4, 6]


def lens(K, T):
    b = [round(i * T / K) for i in range(K + 1)]
    return [b[k] - b[k - 1] for k in range(1, K + 1)]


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

    sizes = {64}
    rowlens = {}
    for rid, T in ROWS.items():
        for K in KS:
            ls = lens(K, T)
            rowlens[(rid, K)] = ls
            sizes.update(ls)
    sizes = sorted(sizes)

    cost = {}
    models = []
    for n in sizes:
        ml = ct.convert(prog_mlp(n, pack, shapes), convert_to="mlprogram",
                        compute_precision=ct.precision.FLOAT16,
                        compute_units=ct.ComputeUnit.CPU_AND_NE,
                        minimum_deployment_target=ct.target.iOS18)
        ml = linear_quantize_weights(ml, config=cfg, joint_compression=False)
        path = Path("/tmp/et-s31-%d-%d.mlpackage" % (n, time.time_ns()))
        ml.save(str(path))
        m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        feed = {"x": rng.randn(1, HIDDEN, 1, n).astype(np.float16)}
        m.predict(feed)
        ts = []
        for _ in range(13):
            t0 = time.perf_counter()
            m.predict(feed)
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        cost[n] = ts[len(ts) // 2]
        models.append((m, path))

    out = {"cost_by_N": {str(n): round(cost[n], 3) for n in sizes}, "rows": {}}
    print("costs:", {n: round(cost[n], 3) for n in sizes})
    print("%-6s %-3s %-22s %-12s %-12s %-10s" %
          ("row", "K", "lens", "per_chunk", "one_family", "vs K2base"))
    for rid, T in ROWS.items():
        k2base = 2 * cost[max(rowlens[(rid, 2)])]
        rres = {}
        for K in KS:
            ls = rowlens[(rid, K)]
            per_chunk = sum(cost[l] for l in ls)
            one_family = K * cost[max(ls)]
            best = min(per_chunk, one_family)
            rres[K] = {"lens": ls, "per_chunk_ms": round(per_chunk, 3),
                       "one_family_ms": round(one_family, 3),
                       "best_ms": round(best, 3),
                       "vs_k2base_ms": round(best - k2base, 3)}
            print("%-6s %-3d %-22s %-12.3f %-12.3f %-10.3f" %
                  (rid, K, str(ls), per_chunk, one_family, best - k2base), flush=True)
        rres["k2_baseline_ms"] = round(k2base, 3)
        out["rows"][rid] = {str(K): rres[K] for K in KS}

    for m, path in models:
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
