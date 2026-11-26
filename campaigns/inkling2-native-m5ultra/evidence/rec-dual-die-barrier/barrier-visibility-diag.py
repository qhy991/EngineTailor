#!/usr/bin/env python3
"""Diagnostic follow-up to barrier-correctness-probe.py (manager-authored, read-only).

The correctness probe found every barrier completing but ~50% of cross-group slot checks wrong for G >= 16 (0 at G = 8)
in both barrier flavours. This separates a probe bug from a cross-die visibility effect:

  mode  plain     slot written with a plain device store, read with a plain load (what a real kernel does)
        volatile  the same through a volatile device pointer
        atomic    slot written with atomic_store_explicit and read with atomic_load_explicit (relaxed), same fences

  For every (reader group, slot owner) pair it records mismatches and the observed phase lag (values encode the phase),
  then tests whether the failing pairs form a two-sided block structure (groups split into two sides, a read fails iff
  reader and owner are on different sides) -- the signature of two dies.

Monotonic barrier (rec resident flavour), fences on both sides, spin cap + abort word, fresh buffers per dispatch.
Run under the accelerator lock with ~/Research/ane-venv/bin/python3. Output JSON to argv[1].
"""

import json
import sys

import mlx.core as mx

THREADS = 256
PHASES = 50
SPIN_CAP = 2_000_000

SRC = r"""
    device atomic_uint* ctl = (device atomic_uint*)control;
    const uint G = __GRID__u;
    const uint P = __PHASES__u;
    const uint g = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    threadgroup uint tg_abort;
    uint errors = 0;
    uint max_lag = 0;
    uint barrier_index = 0;
    for (uint p = 0; p < P; ++p) {
        uint mine = ((p + 1u) << 16) | g;
        if (t == 0) {
            __WRITE__
        }
        __BARRIER__
        if (t < G) {
            uint seen = __READ__;
            uint expect = ((p + 1u) << 16) | t;
            if (seen != expect) {
                errors++;
                uint seen_p1 = seen >> 16;          // 0 = never written, else (phase + 1) seen
                uint lag = (p + 1u) - min(seen_p1, p + 1u);
                max_lag = max(max_lag, lag);
            }
        }
        __BARRIER__
    }
    if (t < G) {
        pairs[(g * G + t) * 2 + 0] = errors;
        pairs[(g * G + t) * 2 + 1] = max_lag;
    }
"""

BARRIER = r"""
    threadgroup_barrier(mem_flags::mem_device);
    if (t == 0) {
        tg_abort = 0u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_fetch_add_explicit(&ctl[0], 1u, memory_order_relaxed);
        uint goal = (barrier_index + 1u) * G;
        uint spins = 0;
        while (atomic_load_explicit(&ctl[0], memory_order_relaxed) < goal) {
            if (atomic_load_explicit(&ctl[2], memory_order_relaxed) != 0u) { tg_abort = 1u; break; }
            if (++spins > __CAP__u) { atomic_store_explicit(&ctl[2], 1u, memory_order_relaxed); tg_abort = 1u; break; }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    barrier_index++;
    if (tg_abort != 0u) { break; }
"""

MODES = {
    "plain": ("slots[g] = mine;", "slots[t]"),
    "volatile": ("((volatile device uint*)slots)[g] = mine;", "((volatile device uint*)slots)[t]"),
    "atomic": ("atomic_store_explicit(&((device atomic_uint*)slots)[g], mine, memory_order_relaxed);",
               "atomic_load_explicit(&((device atomic_uint*)slots)[t], memory_order_relaxed)"),
}


def run(mode, grid):
    write, read = MODES[mode]
    src = (SRC.replace("__WRITE__", write).replace("__READ__", read).replace("__BARRIER__", BARRIER)
           .replace("__GRID__", str(grid)).replace("__PHASES__", str(PHASES)).replace("__CAP__", str(SPIN_CAP)))
    kernel = mx.fast.metal_kernel(name=f"et_barrier_vis_{mode}_g{grid}", input_names=["control"],
                                  output_names=["slots", "pairs"], source=src, ensure_row_contiguous=True)
    control = mx.zeros((16,), dtype=mx.uint32)
    slots, pairs = kernel(inputs=[control], output_shapes=[(grid,), (grid * grid * 2,)],
                          output_dtypes=[mx.uint32, mx.uint32], grid=(grid * THREADS, 1, 1),
                          threadgroup=(THREADS, 1, 1), init_value=0)
    mx.eval(slots, pairs)
    m = pairs.reshape(grid, grid, 2).tolist()
    err = [[m[r][o][0] for o in range(grid)] for r in range(grid)]
    lag = max(m[r][o][1] for r in range(grid) for o in range(grid))
    total = sum(map(sum, err))
    failing = [[1 if err[r][o] else 0 for o in range(grid)] for r in range(grid)]
    # two-sided block test: side(r) = same failing row pattern as reader 0 -> side A
    side = [0 if failing[r] == failing[0] else 1 for r in range(grid)]
    predicted = [[1 if side[r] != side[o] else 0 for o in range(grid)] for r in range(grid)]
    block = failing == predicted and len(set(side)) == 2
    return {"mode": mode, "grid": grid, "errors": total, "checks": grid * grid * PHASES,
            "failing_pairs": sum(map(sum, failing)), "pairs": grid * grid, "max_phase_lag": lag,
            "two_sided_block": block, "side_sizes": [side.count(0), side.count(1)],
            "side_a_groups": [i for i, s in enumerate(side) if s == 0][:40]}


def main(argv):
    info = mx.device_info()
    out = {"device": info.get("device_name"), "architecture": info.get("architecture"), "mlx": mx.__version__,
           "phases": PHASES, "runs": []}
    print(f"device {out['device']} / {out['architecture']}  mlx {out['mlx']}")
    for mode in ("plain", "volatile", "atomic"):
        for grid in (8, 16, 80, 160):
            for rep in range(2):
                try:
                    r = run(mode, grid)
                except Exception as exc:  # noqa: BLE001
                    r = {"mode": mode, "grid": grid, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
                r["rep"] = rep
                print(json.dumps(r))
                out["runs"].append(r)
    if len(argv) > 1:
        with open(argv[1], "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
