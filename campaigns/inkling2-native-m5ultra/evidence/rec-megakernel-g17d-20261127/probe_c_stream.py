#!/usr/bin/env python3
"""Probe C (manager, read-only): weight-streaming bandwidth vs number of threadgroups on g17d.

GEMV-shaped read: R rows x K=2304 fp16 (one simdgroup per row at a time, 16-byte loads, simd_sum), G threadgroups x 256
threads (8 simdgroups) stride over rows. Small G = a resident/persistent grid (rec's MoE uses 32-64 groups per layer);
large G = the one-row-per-simdgroup launch shape. Matrix 509.6 MB (no cache reuse) and 50.3 MB (one expert visit's
w13 bytes). GB/s from the best of 7 batches of 8 back-to-back launches. argv[1] = output JSON.
"""
import json
import sys
import time

import mlx.core as mx

K = 2304
SRC = r"""
    const uint G = __G__u, R = __R__u, KV = 2304u / 8u;
    const uint g = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const device uint4* wv = (const device uint4*)w;
    const device uint4* xv = (const device uint4*)x;
    for (uint row = g * 8u + sg; row < R; row += G * 8u) {
        float acc = 0.0f;
        for (uint k = lane; k < KV; k += 32u) {
            uint4 a = wv[row * KV + k], b = xv[k];
            half2 a0 = as_type<half2>(a.x), a1 = as_type<half2>(a.y), a2 = as_type<half2>(a.z), a3 = as_type<half2>(a.w);
            half2 b0 = as_type<half2>(b.x), b1 = as_type<half2>(b.y), b2 = as_type<half2>(b.z), b3 = as_type<half2>(b.w);
            acc += float(dot(a0, b0)) + float(dot(a1, b1)) + float(dot(a2, b2)) + float(dot(a3, b3));
        }
        acc = simd_sum(acc);
        if (lane == 0) y[row] = acc;
    }
"""
_k = {}


def kern(G, R):
    if (G, R) not in _k:
        _k[(G, R)] = mx.fast.metal_kernel(name=f"et_pc_{G}_{R}", input_names=["w", "x"], output_names=["y"],
                                          source=SRC.replace("__G__", str(G)).replace("__R__", str(R)),
                                          ensure_row_contiguous=True)
    return _k[(G, R)]


def main(argv):
    info = mx.device_info()
    out = {"device": info.get("device_name"), "arch": info.get("architecture"), "mlx": mx.__version__, "runs": []}
    print(out["device"], out["arch"], out["mlx"])
    x = mx.random.normal((K,)).astype(mx.float16)
    for R in (110592, 10920):
        ws = [mx.random.normal((R, K)).astype(mx.float16) for _ in range(3 if R < 50000 else 1)]
        mx.eval(x, *ws)
        nbytes = R * K * 2
        for G in (32, 64, 80, 160, 240, 320, 480, 640, 1280, 2560, R // 8):
            k = kern(G, R)
            best = 1e9
            for rep in range(7):
                mx.eval(mx.random.normal((1024, 1024)) @ mx.random.normal((1024, 1024)))
                t0 = time.perf_counter()
                ys = [k(inputs=[ws[i % len(ws)], x], output_shapes=[(R,)], output_dtypes=[mx.float32],
                        grid=(G * 256, 1, 1), threadgroup=(256, 1, 1))[0] for i in range(8)]
                mx.eval(*ys)
                best = min(best, (time.perf_counter() - t0) / 8)
            r = {"MB": round(nbytes / 1e6, 1), "G": G, "us_per_call": round(best * 1e6, 2), "GBps": round(nbytes / best / 1e9, 1)}
            out["runs"].append(r); print(json.dumps(r))
    if len(argv) > 1:
        json.dump(out, open(argv[1], "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv)
