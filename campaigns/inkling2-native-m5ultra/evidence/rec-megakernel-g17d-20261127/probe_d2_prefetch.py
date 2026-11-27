#!/usr/bin/env python3
"""Probe D (manager, read-only): can a resident grid hide the coherent handoff behind weight streaming on g17d?

A chain of S dependent GEMVs y_{s+1} = f(W_s x_s), W_s fp16 2304x2304 (10.6 MB, 16 rotating matrices = 170 MB, no reuse),
x_s = the previous step's full output (4.6 KB). Modes:
  dispatch            S dependent launches (G threadgroups, one simdgroup per row stride).
  resident/seq        one kernel, coherent(device) activation, ONE grid barrier per step; weights read after the barrier.
  resident/prefetch   same, but each simdgroup loads its rows of W_{s+1} into registers BEFORE waiting at the barrier.
  resident/nobarrier  no barrier and no dependency (incorrect): the pure streaming floor per step.
Cost per step = (min T(S=120) - min T(S=20)) / 100 over 11 interleaved repeats, graph built outside the timer. Checksums of dispatch and resident/seq|prefetch outputs
are compared (same arithmetic order) to confirm the resident chain is correct across the dies. argv[1] = output JSON.
"""
import json
import statistics
import sys
import time

import mlx.core as mx

K = N = 2304
M = 16
KV = K // 8          # uint4 per row
CAP = 4_000_000
COMMON = r"""
    const uint G = __G__u, KV = 288u, N = 2304u, M = 16u;
    const uint g = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint gs = g * 8u + sg, NS = G * 8u;
    const device uint4* wv = (const device uint4*)w;
"""
ROWDOT = r"""
inline float rowdot(const thread uint4* a, const threadgroup uint4* xs, uint lane) {
    float acc = 0.0f;
    for (uint j = 0; j < 9u; ++j) {
        uint4 u = a[j], b = xs[lane + 32u * j];
        acc += float(dot(as_type<half2>(u.x), as_type<half2>(b.x))) + float(dot(as_type<half2>(u.y), as_type<half2>(b.y)))
             + float(dot(as_type<half2>(u.z), as_type<half2>(b.z))) + float(dot(as_type<half2>(u.w), as_type<half2>(b.w)));
    }
    return simd_sum(acc);
}
"""
DIS = COMMON + r"""
    threadgroup uint4 xs[288];
    for (uint i = t; i < KV; i += 256u) xs[i] = ((const device uint4*)x)[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint m = step[0] % M;
    for (uint row = gs; row < N; row += NS) {
        uint4 a[9];
        for (uint j = 0; j < 9u; ++j) a[j] = wv[(m * N + row) * KV + lane + 32u * j];
        float v = rowdot(a, xs, lane);
        if (lane == 0) y[row] = half(clamp(v * 0.02f, -4.0f, 4.0f));
    }
"""
RES = COMMON + r"""
    device atomic_uint* ctl = (device atomic_uint*)control;
    threadgroup uint4 xs[288];
    threadgroup uint tg_abort;
    uint bi = 0;
    const uint S = __S__u;
    const uint RPS = (N + NS - 1u) / NS;      // rows per simdgroup (<= 2 here)
    uint4 pre[2][9];
    if (__PREFETCH__) {
        for (uint r = 0; r < RPS; ++r) { uint row = gs + r * NS; if (row < N) for (uint j = 0; j < 9u; ++j) pre[r][j] = wv[(0u * N + row) * KV + lane + 32u * j]; }
    }
    for (uint s = 0; s < S; ++s) {
        device coherent(device) uint4* src = (device coherent(device) uint4*)(act + (s & 1u) * N);
        device coherent(device) half* dst = (device coherent(device) half*)(act + ((s + 1u) & 1u) * N);
        for (uint i = t; i < KV; i += 256u) xs[i] = (s == 0u) ? ((const device uint4*)x)[i] : src[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = s % M;
        for (uint r = 0; r < RPS; ++r) {
            uint row = gs + r * NS;
            if (row < N) {
                uint4 a[9];
                if (__PREFETCH__) { for (uint j = 0; j < 9u; ++j) a[j] = pre[r][j]; }
                else { for (uint j = 0; j < 9u; ++j) a[j] = wv[(m * N + row) * KV + lane + 32u * j]; }
                float v = rowdot(a, xs, lane);
                if (lane == 0) dst[row] = half(clamp(v * 0.02f, -4.0f, 4.0f));
            }
        }
        if (__PREFETCH__ && s + 1u < S) {
            const uint mn = (s + 1u) % M;
            for (uint r = 0; r < RPS; ++r) { uint row = gs + r * NS; if (row < N) for (uint j = 0; j < 9u; ++j) pre[r][j] = wv[(mn * N + row) * KV + lane + 32u * j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (__BAR__) {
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
        }
    }
    if (g == 0) for (uint i = t; i < N; i += 256u) yout[i] = ((device coherent(device) half*)(act + (S & 1u) * N))[i];
"""
_k = {}


def dis_kernel(G):
    if ("d", G) not in _k:
        _k[("d", G)] = mx.fast.metal_kernel(name=f"et_pd_dis_{G}", input_names=["w", "x", "step"], output_names=["y"],
                                           header=ROWDOT, source=DIS.replace("__G__", str(G)), ensure_row_contiguous=True)
    return _k[("d", G)]


def res_kernel(G, S, prefetch, bar):
    key = ("r", G, S, prefetch, bar)
    if key not in _k:
        src = (RES.replace("__G__", str(G)).replace("__S__", str(S)).replace("__PREFETCH__", "true" if prefetch else "false")
               .replace("__BAR__", "true" if bar else "false").replace("__CAP__", str(CAP)))
        _k[key] = mx.fast.metal_kernel(name=f"et_pd_res_{G}_{S}_{int(prefetch)}_{int(bar)}", input_names=["w", "x"],
                                       output_names=["control", "act", "yout"], header=ROWDOT, source=src,
                                       ensure_row_contiguous=True)
    return _k[key]


_steps = None


def build_dis(G, S, W, x0):
    global _steps
    if _steps is None:
        _steps = [mx.array([s], dtype=mx.uint32) for s in range(200)]
        mx.eval(*_steps)
    k = dis_kernel(G)
    y = x0
    for s in range(S):
        y = k(inputs=[W, y, _steps[s]], output_shapes=[(N,)], output_dtypes=[mx.float16], grid=(G * 256, 1, 1),
              threadgroup=(256, 1, 1))[0]
    return [y], lambda outs: 0


def run_dis(G, S, W, x0):
    outs, _ = build_dis(G, S, W, x0)
    mx.eval(*outs)
    return outs[0], 0


def build_res(G, S, W, x0, prefetch, bar):
    outs = res_kernel(G, S, prefetch, bar)(inputs=[W, x0], output_shapes=[(16,), (2 * N,), (N,)],
                                           output_dtypes=[mx.uint32, mx.float16, mx.float16], grid=(G * 256, 1, 1),
                                           threadgroup=(256, 1, 1), init_value=0)
    return list(outs), lambda o: int(o[0].tolist()[2])


def run_res(G, S, W, x0, prefetch, bar):
    outs = res_kernel(G, S, prefetch, bar)(inputs=[W, x0], output_shapes=[(16,), (2 * N,), (N,)],
                                           output_dtypes=[mx.uint32, mx.float16, mx.float16], grid=(G * 256, 1, 1),
                                           threadgroup=(256, 1, 1), init_value=0)
    mx.eval(*outs)
    return outs[2], int(outs[0].tolist()[2])


def per_step(build, n=11):
    """build(S) -> (lazy outputs, abort_fn). Graph built outside the timer; per step = (min T120 - min T20) / 100."""
    warm = mx.random.normal((2048, 2048))
    best = {120: 1e9, 20: 1e9}
    for _ in range(n):
        for S in (120, 20):
            outs, abort = build(S)
            mx.eval(warm @ warm)
            t0 = time.perf_counter(); mx.eval(*outs); dt = time.perf_counter() - t0
            if abort(outs):
                return None, True
            best[S] = min(best[S], dt)
    return 1e6 * (best[120] - best[20]) / 100, False


def main(argv):
    info = mx.device_info()
    out = {"device": info.get("device_name"), "arch": info.get("architecture"), "mlx": mx.__version__,
           "bytes_per_step": N * K * 2, "runs": [], "checks": []}
    print(out["device"], out["arch"], out["mlx"])
    W = (mx.random.normal((M * N, K)) * 0.05).astype(mx.float16)
    x0 = mx.random.normal((K,)).astype(mx.float16)
    mx.eval(W, x0)
    for G in (144, 216, 288):
        ref, _ = run_dis(G, 40, W, x0)
        for pf in (False, True):
            got, ab = run_res(G, 40, W, x0, pf, True)
            same = (not ab) and bool(mx.array_equal(ref, got).item())
            c = {"G": G, "prefetch": pf, "aborted": ab, "array_equal_vs_dispatch_after_40_steps": same}
            out["checks"].append(c); print(json.dumps(c))
        modes = {"dispatch": lambda S, G=G: build_dis(G, S, W, x0),
                 "resident/seq": lambda S, G=G: build_res(G, S, W, x0, False, True),
                 "resident/prefetch": lambda S, G=G: build_res(G, S, W, x0, True, True),
                 "resident/nobarrier": lambda S, G=G: build_res(G, S, W, x0, False, False)}
        for name, build in modes.items():
            o, _ = build(20); mx.eval(*o)
            per, ab = per_step(build)
            r = {"G": G, "mode": name, "us_per_step": None if per is None else round(per, 2),
                 "GBps": None if not per else round(N * K * 2 / per / 1e3, 1), "aborted": ab}
            out["runs"].append(r); print(json.dumps(r))
    if len(argv) > 1:
        json.dump(out, open(argv[1], "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv)
