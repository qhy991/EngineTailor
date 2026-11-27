#!/usr/bin/env python3
"""Probe B (manager, read-only): cost of one cross-threadgroup activation handoff inside a resident grid on g17d.

G resident threadgroups x 256 threads run P phases. Phase = every group writes its W/G slice of an activation buffer
(write flavour), grid barrier, every group reads the WHOLE buffer (read flavour; the decode pattern: every worker needs
the full hidden vector) and checks it, grid barrier. Cost per phase = (T(P_long) - T(P_short)) / (P_long - P_short).
W = 0 measures the two barriers alone. Errors count stale reads (the plain/plain row is the incorrect speed reference).
Run under /tmp/enginetailor-metal.lock. argv[1] = output JSON.
"""
import json
import sys
import time

import mlx.core as mx

THREADS, CAP = 256, 4_000_000
SRC = r"""
    device atomic_uint* ctl = (device atomic_uint*)control;
    const uint G = __G__u, P = __P__u, W = __W__u;
    const uint g = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x;
    threadgroup uint tg_abort;
    uint errors = 0, bi = 0, acc = 0;
    const uint per = (W + G - 1u) / G, lo = min(g * per, W), hi = min(lo + per, W);
    for (uint p = 0; p < P; ++p) {
        for (uint i = lo + t; i < hi; i += 256u) { uint v = (p + 1u) * 2654435761u ^ i; __WRITE__ }
        __BARRIER__
        for (uint i = t; i < W; i += 256u) { uint v = __READ__; acc += v; if (v != ((p + 1u) * 2654435761u ^ i)) errors++; }
        __BARRIER__
    }
    errs[g * 256u + t] = errors;
    sink[g * 256u + t] = acc;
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
A = "(device atomic_uint*)act"
C = "((device coherent(device) uint*)act)"
VARIANTS = {
    "plain/plain": ("act[i] = v;", "act[i]"),
    "coherent/coherent": (f"{C}[i] = v;", f"{C}[i]"),
    "coherent/plain": (f"{C}[i] = v;", "act[i]"),
    "atomic/plain": (f"atomic_store_explicit(&({A})[i], v, memory_order_relaxed);", "act[i]"),
    "atomic/atomic": (f"atomic_store_explicit(&({A})[i], v, memory_order_relaxed);",
                      f"atomic_load_explicit(&({A})[i], memory_order_relaxed)"),
}
_cache = {}


def kernel(name, G, P, W):
    key = (name, G, P, W)
    if key not in _cache:
        w, r = VARIANTS[name]
        src = (SRC.replace("__WRITE__", w).replace("__READ__", r).replace("__BARRIER__", BARRIER)
               .replace("__G__", str(G)).replace("__P__", str(P)).replace("__W__", str(W)).replace("__CAP__", str(CAP)))
        _cache[key] = mx.fast.metal_kernel(name=f"et_pb_{name.replace('/', '_')}_{G}_{P}_{W}", input_names=["dummy"],
                                           output_names=["control", "act", "errs", "sink"], source=src,
                                           ensure_row_contiguous=True)
    return _cache[key]


def launch(name, G, P, W):
    k = kernel(name, G, P, W)
    outs = k(inputs=[mx.zeros((1,), dtype=mx.uint32)], output_shapes=[(16,), (max(W, 1),), (G * 256,), (G * 256,)],
             output_dtypes=[mx.uint32] * 4, grid=(G * THREADS, 1, 1), threadgroup=(THREADS, 1, 1), init_value=0)
    return outs


def timed(name, G, P, W, reps=7):
    best = 1e9
    last = None
    warm = mx.random.normal((2048, 2048))
    for _ in range(reps):
        mx.eval(warm @ warm)  # keep the GPU clock up (T11: P-state droop)
        t0 = time.perf_counter()
        last = launch(name, G, P, W)
        mx.eval(*last)
        best = min(best, time.perf_counter() - t0)
    ctl, _, errs, _ = last
    return best, int(ctl.tolist()[2]), int(errs.sum().item())


def main(argv):
    info = mx.device_info()
    out = {"device": info.get("device_name"), "arch": info.get("architecture"), "mlx": mx.__version__,
           "method": "per phase = (T(P=200)-T(P=20))/180; phase = write slice + barrier + read all + barrier", "runs": []}
    print(out["device"], out["arch"], out["mlx"])
    PL, PS = 200, 20
    for G in (80, 160):
        for W in (0, 1152, 3456, 13824, 27648):
            for name in VARIANTS:
                if W == 0 and name != "plain/plain":
                    continue
                tl, al, el = timed(name, G, PL, W)
                ts, as_, es = timed(name, G, PS, W)
                per = 1e6 * (tl - ts) / (PL - PS)
                r = {"G": G, "W_words": W, "KB": round(W * 4 / 1024, 1), "variant": name if W else "barriers only",
                     "us_per_phase": round(per, 3), "stale_reads": el, "aborted": al or as_}
                out["runs"].append(r)
                print(json.dumps(r))
    if len(argv) > 1:
        json.dump(out, open(argv[1], "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv)
