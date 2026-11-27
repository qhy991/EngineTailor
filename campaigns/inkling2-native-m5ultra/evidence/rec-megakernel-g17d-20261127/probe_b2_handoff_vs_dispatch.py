#!/usr/bin/env python3
"""Probe B2 (manager, read-only): one activation handoff, resident grid vs dependent dispatch, same work, on g17d.

Work per step: every one of G threadgroups (256 threads) reads the whole W-word activation produced by the previous step
and writes its own W/G slice of the next one (value = function of what it read, so the chain is real).
  resident/<flavour>: one kernel, S steps, double-buffered, ONE device-atomic grid barrier per step;
                      flavour coherent = both sides through `device coherent(device) uint*`; atomic = relaxed atomics;
                      plain = incorrect across dies (speed reference only).
  dispatch:           S dependent mx.fast.metal_kernel launches in one evaluation (MLX inserts the dependency).
Cost per step = (T(S=200) - T(S=20)) / 180, median of 9 (min also kept). argv[1] = output JSON.
"""
import json
import statistics
import sys
import time

import mlx.core as mx

THREADS, CAP = 256, 4_000_000
RES = r"""
    device atomic_uint* ctl = (device atomic_uint*)control;
    const uint G = __G__u, S = __S__u, W = __W__u;
    const uint g = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x;
    threadgroup uint tg_abort; threadgroup uint red[256];
    uint bi = 0, errors = 0;
    const uint per = (W + G - 1u) / G, lo = min(g * per, W), hi = min(lo + per, W);
    for (uint s = 0; s < S; ++s) {
        device uint* src = buf + (s & 1u) * W;
        device uint* dst = buf + ((s + 1u) & 1u) * W;
        uint acc = 0;
        for (uint i = t; i < W; i += 256u) acc += __READ__;
        red[t] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint o = 128u; o > 0u; o >>= 1) { if (t < o) red[t] += red[t + o]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        uint total = red[0]; threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lo + t; i < hi; i += 256u) { uint v = total ^ i; __WRITE__ }
        __BARRIER__
    }
    errs[g * 256u + t] = errors;
"""
DIS = r"""
    const uint G = __G__u, W = __W__u;
    const uint g = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x;
    threadgroup uint red[256];
    const uint per = (W + G - 1u) / G, lo = min(g * per, W), hi = min(lo + per, W);
    uint acc = 0;
    for (uint i = t; i < W; i += 256u) acc += src[i];
    red[t] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = 128u; o > 0u; o >>= 1) { if (t < o) red[t] += red[t + o]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    uint total = red[0];
    for (uint i = lo + t; i < hi; i += 256u) dst[i] = total ^ i;
"""
BARRIER = r"""
    threadgroup_barrier(mem_flags::mem_device);
    if (t == 0) {
        tg_abort = 0u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_fetch_add_explicit(&ctl[0], 1u, memory_order_relaxed);
        uint goal = (bi + 1u) * G, spins = 0;
        while (atomic_load_explicit(&ctl[0], memory_order_relaxed) < goal) {
            if (atomic_load_explicit(&ctl[2], memory_order_relaxed) != 0u) { tg_abort = 1u; break; }
            if (++spins > __CAP__u) { atomic_store_explicit(&ctl[2], 1u, memory_order_relaxed); tg_abort = 1u; break; }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    bi++;
    if (tg_abort != 0u) { break; }
"""
C = "((device coherent(device) uint*)"
FL = {
    "plain": ("dst[i] = v;", "src[i]"),
    "coherent": (f"{C}dst)[i] = v;", f"{C}src)[i]"),
    "atomic": ("atomic_store_explicit(&((device atomic_uint*)dst)[i], v, memory_order_relaxed);",
               "atomic_load_explicit(&((device atomic_uint*)src)[i], memory_order_relaxed)"),
}
_k = {}


def res_kernel(fl, G, S, W):
    key = ("r", fl, G, S, W)
    if key not in _k:
        w, r = FL[fl]
        src = (RES.replace("__WRITE__", w).replace("__READ__", r).replace("__BARRIER__", BARRIER).replace("__G__", str(G))
               .replace("__S__", str(S)).replace("__W__", str(W)).replace("__CAP__", str(CAP)))
        _k[key] = mx.fast.metal_kernel(name=f"et_pb2_{fl}_{G}_{S}_{W}", input_names=["dummy"],
                                       output_names=["control", "buf", "errs"], source=src, ensure_row_contiguous=True)
    return _k[key]


def dis_kernel(G, W):
    key = ("d", G, W)
    if key not in _k:
        src = DIS.replace("__G__", str(G)).replace("__W__", str(W))
        _k[key] = mx.fast.metal_kernel(name=f"et_pb2_dis_{G}_{W}", input_names=["src"], output_names=["dst"],
                                       source=src, ensure_row_contiguous=True)
    return _k[key]


def run_res(fl, G, S, W):
    outs = res_kernel(fl, G, S, W)(inputs=[mx.zeros((1,), dtype=mx.uint32)],
                                  output_shapes=[(16,), (2 * W,), (G * 256,)], output_dtypes=[mx.uint32] * 3,
                                  grid=(G * THREADS, 1, 1), threadgroup=(THREADS, 1, 1), init_value=0)
    mx.eval(*outs)
    return int(outs[0].tolist()[2])


def run_dis(G, S, W, x0):
    k = dis_kernel(G, W)
    y = x0
    for _ in range(S):
        y = k(inputs=[y], output_shapes=[(W,)], output_dtypes=[mx.uint32], grid=(G * THREADS, 1, 1),
              threadgroup=(THREADS, 1, 1))[0]
    mx.eval(y)
    return 0


def per_step(fn, n=9):
    warm = mx.random.normal((2048, 2048))
    vals = []
    for _ in range(n):
        out = []
        for S in (200, 20):
            mx.eval(warm @ warm)
            t0 = time.perf_counter(); ab = fn(S); out.append(time.perf_counter() - t0)
            if ab:
                return None, None, True
        vals.append(1e6 * (out[0] - out[1]) / 180)
    return statistics.median(vals), min(vals), False


def main(argv):
    info = mx.device_info()
    out = {"device": info.get("device_name"), "arch": info.get("architecture"), "mlx": mx.__version__, "runs": []}
    print(out["device"], out["arch"], out["mlx"])
    for G in (80, 160):
        for W in (1152, 3456, 13824):
            x0 = mx.arange(W, dtype=mx.uint32); mx.eval(x0)
            for fl in ("dispatch", "coherent", "atomic", "plain"):
                fn = (lambda S, G=G, W=W, x0=x0: run_dis(G, S, W, x0)) if fl == "dispatch" else \
                     (lambda S, fl=fl, G=G, W=W: run_res(fl, G, S, W))
                fn(20)
                med, mn, ab = per_step(fn)
                r = {"G": G, "W_words": W, "KB": round(W * 4 / 1024, 1), "mode": fl if fl == "dispatch" else "resident/" + fl,
                     "us_per_step_median": None if med is None else round(med, 3),
                     "us_per_step_min": None if mn is None else round(mn, 3), "aborted": ab}
                out["runs"].append(r); print(json.dumps(r))
    if len(argv) > 1:
        json.dump(out, open(argv[1], "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv)
