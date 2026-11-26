#!/usr/bin/env python3
"""Cross-threadgroup barrier CORRECTNESS probe for the M5 Ultra (applegpu_g17d). Manager-authored.

Companion to the owner's completion probe (rec-barrier-probe.py, same directory). That probe asks whether a
single device-scope atomic arrival completes at a grid size; its own NOTE says completion is necessary but
not sufficient, because rec issue #19 on g17d is a *correctness* failure across ~300 barriers with memory
fences. This probe asks the sufficient question, in the shape rec's resident kernel uses:

    For P phases, every threadgroup writes a phase-dependent value to its own device slot, crosses a
    device-scope barrier (fence -> atomic arrive -> spin -> fence), then EVERY thread checks one other
    group's slot (thread t checks slot t, so every group checks every group, including groups on the
    other die). A second barrier separates the reads of phase p from the writes of phase p+1.

Two barrier flavours (both from rec):
    reset      rec's sync_all (megakernel.py:137-159): the last arriver resets the counter and bumps a
               phase word; the others spin until the phase word changes.
    monotonic  rec's resident variant (resident_optimizations.py:31-53): the counter never resets; a group
               waits until it reaches (barrier_index + 1) * G.

Safety: every spin is capped (SPIN_CAP) and sets an abort word that makes every group leave its loops, so a
broken barrier ends the dispatch in well under a second instead of hanging the GPU. Fresh control/slot
buffers per dispatch (MLX compile-time CSE can merge independently mutated semaphore buffers; rec
masked_sampling.py:55-56).

Run ONLY when the box is idle, under the campaign's accelerator lock:
    python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- \
        ~/Research/ane-venv/bin/python3 barrier-correctness-probe.py [out.json]

Read-only: no model, no engine code, no repository change. Output: one JSON summary (stdout and out.json).
"""

import json
import sys
import time

import mlx.core as mx

GRIDS = [8, 16, 32, 40, 64, 76, 80, 96, 128, 160]
THREADS = 256
PHASES = 300          # x2 barriers per phase = 600 barriers per dispatch (rec: ~300 per token step)
REPEATS = 3
SPIN_CAP = 2_000_000  # per barrier wait; hitting it sets the abort word

COMMON = r"""
    device atomic_uint* ctl = (device atomic_uint*)control;   // [0] arrive count, [1] phase word, [2] abort
    const uint G = __GRID__u;
    const uint P = __PHASES__u;
    const uint g = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    threadgroup uint tg_abort;
    uint errors = 0;
    uint max_spins = 0;
    uint barrier_index = 0;
"""

# One barrier, executed by every thread of the group; only tid 0 touches the atomics.
BARRIER_RESET = r"""
    threadgroup_barrier(mem_flags::mem_device);
    if (t == 0) {
        tg_abort = 0u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        uint my_phase = atomic_load_explicit(&ctl[1], memory_order_relaxed);
        uint arrived = atomic_fetch_add_explicit(&ctl[0], 1u, memory_order_relaxed) + 1u;
        uint spins = 0;
        if (arrived == G) {
            atomic_store_explicit(&ctl[0], 0u, memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_fetch_add_explicit(&ctl[1], 1u, memory_order_relaxed);
        } else {
            while (atomic_load_explicit(&ctl[1], memory_order_relaxed) == my_phase) {
                if (atomic_load_explicit(&ctl[2], memory_order_relaxed) != 0u) { tg_abort = 1u; break; }
                if (++spins > SPIN_CAPu) { atomic_store_explicit(&ctl[2], 1u, memory_order_relaxed); tg_abort = 1u; break; }
            }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        max_spins = max(max_spins, spins);
    }
    threadgroup_barrier(mem_flags::mem_device);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    barrier_index++;
    if (tg_abort != 0u) { break; }
"""

BARRIER_MONO = r"""
    threadgroup_barrier(mem_flags::mem_device);
    if (t == 0) {
        tg_abort = 0u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_fetch_add_explicit(&ctl[0], 1u, memory_order_relaxed);
        uint goal = (barrier_index + 1u) * G;
        uint spins = 0;
        while (atomic_load_explicit(&ctl[0], memory_order_relaxed) < goal) {
            if (atomic_load_explicit(&ctl[2], memory_order_relaxed) != 0u) { tg_abort = 1u; break; }
            if (++spins > SPIN_CAPu) { atomic_store_explicit(&ctl[2], 1u, memory_order_relaxed); tg_abort = 1u; break; }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        max_spins = max(max_spins, spins);
    }
    threadgroup_barrier(mem_flags::mem_device);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    barrier_index++;
    if (tg_abort != 0u) { break; }
"""

BODY = r"""
    for (uint p = 0; p < P; ++p) {
        if (t == 0) { slots[g] = p * 2654435761u + g * 40503u + 1u; }
        __BARRIER__
        if (t < G) {
            uint expect = p * 2654435761u + t * 40503u + 1u;
            if (slots[t] != expect) { errors++; }
        }
        __BARRIER__
    }
    stats[(g * THREADSu + t) * 3 + 0] = errors;
    stats[(g * THREADSu + t) * 3 + 1] = max_spins;
    stats[(g * THREADSu + t) * 3 + 2] = barrier_index;
"""


def build(flavour, grid, phases):
    barrier = BARRIER_RESET if flavour == "reset" else BARRIER_MONO
    src = (COMMON + BODY.replace("__BARRIER__", barrier))
    src = (src.replace("__GRID__", str(grid)).replace("__PHASES__", str(phases))
           .replace("SPIN_CAP", str(SPIN_CAP)).replace("THREADS", str(THREADS)))
    return mx.fast.metal_kernel(
        name=f"et_barrier_check_{flavour}_g{grid}_p{phases}",
        input_names=["control"],
        output_names=["slots", "stats"],
        source=src,
        ensure_row_contiguous=True,
    )


def run(flavour, grid, phases):
    kernel = build(flavour, grid, phases)
    control = mx.zeros((16,), dtype=mx.uint32)  # fresh every dispatch
    t0 = time.perf_counter()
    slots, stats = kernel(
        inputs=[control],
        output_shapes=[(max(grid, 1),), (grid * THREADS * 3,)],
        output_dtypes=[mx.uint32, mx.uint32],
        grid=(grid * THREADS, 1, 1),
        threadgroup=(THREADS, 1, 1),
        init_value=0,
    )
    mx.eval(slots, stats)
    wall = time.perf_counter() - t0
    s = stats.reshape(grid, THREADS, 3)
    errors = int(s[:, :, 0].sum().item())
    max_spins = int(s[:, 0, 1].max().item())
    barriers_done = s[:, 0, 2].tolist()
    expected = 2 * phases
    return {"flavour": flavour, "grid": grid, "phases": phases, "wall_s": wall,
            "errors": errors, "checks": grid * min(grid, THREADS) * phases,
            "max_spins": max_spins, "barriers_min": min(barriers_done), "barriers_expected": expected,
            "completed": min(barriers_done) == expected and errors == 0}


def main(argv):
    info = mx.device_info()
    out = {"device": info.get("device_name"), "architecture": info.get("architecture"), "mlx": mx.__version__,
           "threads_per_group": THREADS, "phases": PHASES, "repeats": REPEATS, "spin_cap": SPIN_CAP, "runs": []}
    print(f"device {out['device']} / {out['architecture']}  mlx {out['mlx']}")
    # warm compile + a zero-phase baseline per grid to subtract launch cost from the per-barrier time
    for flavour in ("reset", "monotonic"):
        for grid in GRIDS:
            try:
                base = min(run(flavour, grid, 1)["wall_s"] for _ in range(2))
                reps = [run(flavour, grid, PHASES) for _ in range(REPEATS)]
            except Exception as exc:  # noqa: BLE001 -- a build/launch failure is a result
                rec = {"flavour": flavour, "grid": grid, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
                print(json.dumps(rec))
                out["runs"].append(rec)
                continue
            best = min(r["wall_s"] for r in reps)
            rec = {"flavour": flavour, "grid": grid,
                   "completed_all": all(r["completed"] for r in reps),
                   "errors_total": sum(r["errors"] for r in reps),
                   "checks_total": sum(r["checks"] for r in reps),
                   "barriers_min": min(r["barriers_min"] for r in reps),
                   "barriers_expected": reps[0]["barriers_expected"],
                   "max_spins": max(r["max_spins"] for r in reps),
                   "us_per_barrier_best": 1e6 * max(best - base, 0.0) / (2 * PHASES - 2)}
            print(json.dumps(rec))
            out["runs"].append(rec)
    good = [r for r in out["runs"] if r.get("completed_all") and r.get("errors_total") == 0]
    bad = [r for r in out["runs"] if not (r.get("completed_all") and r.get("errors_total") == 0)]
    out["verdict"] = {"pass": [(r["flavour"], r["grid"]) for r in good],
                      "fail": [(r["flavour"], r["grid"], r.get("errors_total"), r.get("barriers_min"), r.get("error"))
                               for r in bad]}
    print(json.dumps(out["verdict"]))
    if len(argv) > 1:
        with open(argv[1], "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
