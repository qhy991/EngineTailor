#!/usr/bin/env python3
"""Probe A (manager, read-only): which write/read flavours make a cross-threadgroup handoff visible across the two dies
of applegpu_g17d inside ONE dispatch, and is the threadgroup -> die assignment stable?

Each of G threadgroups (256 threads) writes a phase-tagged word to slot[g]; after a monotonic device-atomic grid barrier
every thread t < G reads slot[t]. Variants change only the write and read flavour. For the plain variant the failing
(reader, owner) pairs give a two-sided partition ("die side" per group); it is recorded per repeat and per grid size.
Run under /tmp/enginetailor-metal.lock. argv[1] = output JSON.
"""
import json
import sys

import mlx.core as mx

THREADS, PHASES, CAP = 256, 20, 2_000_000
SRC = r"""
    device atomic_uint* ctl = (device atomic_uint*)control;
    const uint G = __G__u, P = __P__u;
    const uint g = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x;
    threadgroup uint tg_abort;
    uint errors = 0, bi = 0;
    for (uint p = 0; p < P; ++p) {
        uint mine = ((p + 1u) << 16) | g;
        if (t == 0) { __WRITE__ }
        __BARRIER__
        if (t < G) { uint seen = __READ__; if (seen != (((p + 1u) << 16) | t)) errors++; }
        __BARRIER__
    }
    if (t < G) pairs[g * G + t] = errors;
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
A = "(device atomic_uint*)slots"
VARIANTS = {
    "plain/plain": ("slots[g] = mine;", "slots[t]"),
    "atomic/atomic": (f"atomic_store_explicit(&({A})[g], mine, memory_order_relaxed);",
                      f"atomic_load_explicit(&({A})[t], memory_order_relaxed)"),
    "plain/atomic": ("slots[g] = mine;", f"atomic_load_explicit(&({A})[t], memory_order_relaxed)"),
    "atomic/plain": (f"atomic_store_explicit(&({A})[g], mine, memory_order_relaxed);", "slots[t]"),
    "coherent/coherent": ("((device coherent(device) uint*)slots)[g] = mine;",
                          "((device coherent(device) uint*)slots)[t]"),
    "atomic_xchg/plain": (f"atomic_exchange_explicit(&({A})[g], mine, memory_order_relaxed);", "slots[t]"),
    "plain/fetch_add0": ("slots[g] = mine;", f"atomic_fetch_add_explicit(&({A})[t], 0u, memory_order_relaxed)"),
}


def run(name, G):
    w, r = VARIANTS[name]
    src = (SRC.replace("__WRITE__", w).replace("__READ__", r).replace("__BARRIER__", BARRIER)
           .replace("__G__", str(G)).replace("__P__", str(PHASES)).replace("__CAP__", str(CAP)))
    k = mx.fast.metal_kernel(name=f"et_pa_{name.replace('/', '_')}_{G}", input_names=["dummy"],
                             output_names=["control", "slots", "pairs"], source=src, ensure_row_contiguous=True)
    outs = k(inputs=[mx.zeros((1,), dtype=mx.uint32)], output_shapes=[(16,), (G,), (G * G,)],
             output_dtypes=[mx.uint32] * 3, grid=(G * THREADS, 1, 1), threadgroup=(THREADS, 1, 1), init_value=0)
    mx.eval(*outs)
    ctl, _, pairs = outs
    err = pairs.reshape(G, G).tolist()
    fail = [[1 if err[a][b] else 0 for b in range(G)] for a in range(G)]
    side = [0 if fail[a] == fail[0] else 1 for a in range(G)]
    pred = [[1 if side[a] != side[b] else 0 for b in range(G)] for a in range(G)]
    return {"variant": name, "G": G, "aborted": int(ctl.tolist()[2]), "errors": sum(map(sum, err)),
            "checks": G * G * PHASES, "failing_pairs": sum(map(sum, fail)),
            "two_sided": fail == pred and len(set(side)) == 2, "side": side}


def main(argv):
    info = mx.device_info()
    out = {"device": info.get("device_name"), "arch": info.get("architecture"), "mlx": mx.__version__, "runs": []}
    print(out["device"], out["arch"], out["mlx"])
    for name in VARIANTS:
        for G in (16, 80, 160):
            for rep in range(3 if name == "plain/plain" else 1):
                try:
                    r = run(name, G)
                except Exception as exc:  # noqa: BLE001
                    r = {"variant": name, "G": G, "error": f"{type(exc).__name__}: {str(exc)[:600]}"}
                r["rep"] = rep
                out["runs"].append(r)
                short = {k: v for k, v in r.items() if k != "side"}
                print(json.dumps(short)[:700])
    # side stability for the plain variant
    sides = [r for r in out["runs"] if r.get("variant") == "plain/plain" and "side" in r]
    for G in (16, 80, 160):
        s = [r["side"] for r in sides if r["G"] == G]
        if s:
            runs = []
            cur, n = s[0][0], 0
            for v in s[0]:
                if v == cur:
                    n += 1
                else:
                    runs.append((cur, n)); cur, n = v, 1
            runs.append((cur, n))
            print(f"G={G}: reps identical={all(x == s[0] for x in s)}; side runs (side,len) of rep0: {runs[:40]}")
            out[f"side_runs_G{G}"] = runs
            out[f"side_stable_G{G}"] = all(x == s[0] for x in s)
    if len(argv) > 1:
        json.dump(out, open(argv[1], "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv)
