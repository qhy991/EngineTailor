"""Step 25 — price K in {2,3,4} per wavefront row with MEASURED per-shape costs.

Step 24 pointed to K>2 as the real lever but projected from the Step-19 linear
fit. This measures the actual int8 MLP cost at the exact per-chunk shapes K
would produce for each true wavefront row (1177, 1481, 655, 1196), for K in
{2,3,4}:

  lens(K, T) = differences of round(i*T/K), i=0..K   (ane.py's exact formula)
  per-chunk cost = measured int8 predict median at a program compiled at that
                   chunk's column count (ceil to a build size; we build the max
                   chunk len per (row,K) and also measure the K=2 PAD=1408
                   baseline).
  predict-lane time per layer = sum over chunks of cost(chunk_len)
  extra floor vs K=2 = (K-2) * measured_per_call_floor
  recovered vs K=2  = K2_lane - K_lane   (positive = K saves predict time)

Also measures the per-call floor directly (N=64 program median) to bound the
extra-dispatch cost of more chunks. The join/host overhead the jev-k-sweep task
measured is NOT re-measured here (host-side, not ANE); it is the remaining
term a cell must weigh. Both locks, 1 warmup + 13 predicts, median, layer 0.
Receipt step25_kpricing.json.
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
RECEIPT = Path(__file__).with_name("step25_kpricing.json")
HIDDEN = 2048
L = 0
PAD = 1408
ROWS = {"1177": 2288, "1481": 2676, "655": 2786, "1196": 2733}
KS = [2, 3, 4]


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


def build(n, pack, shapes, cfg):
    ml = ct.convert(prog_mlp(n, pack, shapes), convert_to="mlprogram",
                    compute_precision=ct.precision.FLOAT16,
                    compute_units=ct.ComputeUnit.CPU_AND_NE,
                    minimum_deployment_target=ct.target.iOS18)
    ml = linear_quantize_weights(ml, config=cfg, joint_compression=False)
    path = Path("/tmp/et-s25-%d-%d.mlpackage" % (n, time.time_ns()))
    ml.save(str(path))
    m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return m, path


def timed(model, feed, n=13):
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
    cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel"))

    # distinct build sizes: PAD baseline + each (row,K) max chunk len + N=64 floor
    sizes = {PAD, 64}
    rowlens = {}
    for rid, T in ROWS.items():
        for K in KS:
            ls = lens(K, T)
            rowlens[(rid, K)] = ls
            sizes.add(max(ls))
    sizes = sorted(sizes)

    cost = {}
    models = []
    for n in sizes:
        m, path = build(n, pack, shapes, cfg)
        feed = {"x": rng.randn(1, HIDDEN, 1, n).astype(np.float16)}
        cost[n] = round(timed(m, feed), 3)
        models.append((m, path))
        print("cost N=%-5d median %7.3f ms" % (n, cost[n]), flush=True)

    floor = cost[64]  # per-call floor proxy (smallest program)
    out = {"pad": PAD, "cost_by_N": {str(n): cost[n] for n in sizes},
           "per_call_floor_ms": floor, "rows": {}}
    print("\nper-call floor (N=64) = %.3f ms" % floor)
    print("%-6s %-3s %-18s %-12s %-12s %-14s" %
          ("row", "K", "chunk lens", "lane_ms/layer", "recov_vs_K2", "recov_req(24L)"))
    for rid, T in ROWS.items():
        rres = {}
        k2_lane = None
        for K in KS:
            ls = rowlens[(rid, K)]
            lane = sum(cost[max(ls)] for _ in [0])  # placeholder; compute properly below
            # cost each chunk at its own len's build (use the max-len build as the
            # tile that serves all chunks, ane.py uses ONE pad family per K)
            lane = sum(cost[max(ls)] for _ in ls)
            rres[K] = {"lens": ls, "lane_ms_per_layer": round(lane, 3)}
            if K == 2:
                k2_lane = lane
        for K in KS:
            rec = k2_lane - rres[K]["lane_ms_per_layer"]
            rres[K]["recovered_vs_K2_per_layer"] = round(rec, 3)
            rres[K]["recovered_vs_K2_per_request_24L"] = round(rec * 24, 1)
            print("%-6s %-3d %-18s %-12.3f %-12.3f %-14.1f" %
                  (rid, K, str(rres[K]["lens"]), rres[K]["lane_ms_per_layer"],
                   rec, rec * 24), flush=True)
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
