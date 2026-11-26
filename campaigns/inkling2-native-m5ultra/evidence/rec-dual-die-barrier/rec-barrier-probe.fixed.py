#!/usr/bin/env python3
"""Minimal cross-threadgroup barrier probe for the M5 Ultra (applegpu_g17d).

One question, for the EngineTailor inkling2-native-m5ultra campaign:

    rec (recursive-oss/rec) runs the WHOLE batch-1 token step as one
    mx.fast.metal_kernel dispatch, synchronised by device-scope atomics and
    a spin barrier over co-resident threadgroups (kernels/megakernel.py:137-159,
    ~300 barriers per step, all 49 layers). That design is the strongest
    known answer to our 936 barrier gaps (median 1.54 us) and our shader-free
    windows -- it removes them by construction rather than by tuning.

    But rec keys its device table on mx.device_info()["architecture"] and
    knows only applegpu_g16s (M4 Pro/Max) and applegpu_g17s (M5 Pro/Max)
    -- kernels/device.py:8,26-41 -- asserting exactly those at
    megakernel.py:991. Our box reports applegpu_g17d, and rec issue #19
    reports the resident kernel producing wrong results from the first MoE
    layer on that part (test_kernel_routing 518/518 subtests fail), while a
    single-die M4 Max passes validate_resident.py bit-exact at the SAME
    76/64/64 worker counts.

    So the blocker is not "can a Metal megakernel exist" (rec proves it can)
    but "does a device-scope atomic spin barrier behave correctly across the
    M5 Ultra's two dies". This script answers the second question with ~40
    lines instead of a model rewrite.

WHAT IT DOES
    For each grid size G it launches ONE dispatch of G threadgroups x 256
    threads. Every threadgroup's tid0 does atomic_fetch_add_explicit on a
    device counter; every tid0 then spins until the counter reaches G. If
    the barrier is sound, the counter reaches G in every run and the per-
    group spin counts are finite. The grid size where the counter STOPS
    reaching G is where co-residency breaks -- which is precisely the
    `workers` budget rec pins empirically (36 for M4 Pro/Max, 76 for M5 Max).

HOW TO RUN
    Run ONLY when the box is idle: this dispatches real GPU work and will
    perturb any live bandwidth measurement (the campaign has a measurement
    lock -- respect it).

        ~/Research/ane-venv/bin/python3 /tmp/rec-barrier-probe.py

    Optional: pass grid sizes, e.g. `... /tmp/rec-barrier-probe.py 32 40 76 96`

READING THE OUTPUT
    ok=True  reached==G everywhere -> co-residency held at that grid size
    ok=False counter stuck below G  -> co-residency broke (barrier precondition
                                      violated; rec's design needs an abort flag
                                      here, which is what its control[2] is for)
    max_spins is the barrier's own cost signal, in spin iterations -- the same
    quantity rec instruments per phase (megakernel.py:151).
"""

import sys

import mlx.core as mx

DEFAULT_GRIDS = [8, 16, 32, 36, 40, 64, 76, 96, 128, 160]
THREADS_PER_GROUP = 256  # rec uses threadgroup=(256,1,1)

# Mirrors the arrival half of rec's sync_all handshake (megakernel.py:137-159),
# reduced to a single phase. The (device atomic_uint*) cast is exactly what rec
# does at megakernel.py:828; without it MLX's prelude reports a confusing
# "no matching function for call to atomic_fetch_add_explicit" inside utils.h.
SOURCE = r"""
    device atomic_uint* ctl = (device atomic_uint*)control;
    uint g   = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;

    if (tid == 0) {
        atomic_fetch_add_explicit(ctl, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint spins = 0;
        while (atomic_load_explicit(ctl, memory_order_relaxed) < __GRID__u
               && spins < 200000000u) {
            ++spins;
        }
        spins_out[g * 2]     = spins;
        spins_out[g * 2 + 1] = atomic_load_explicit(ctl, memory_order_relaxed);
    }
"""


def probe(grid_size):
    """Dispatch one barrier at `grid_size` threadgroups. Returns a dict."""
    src = SOURCE.replace("__GRID__", str(grid_size))
    kernel = mx.fast.metal_kernel(
        name=f"probe_barrier_g{grid_size}",
        input_names=["control"],
        output_names=["spins_out"],
        source=src,
        ensure_row_contiguous=True,
    )
    # Fresh control buffer per run -- MLX's compile-time CSE has merged
    # independently mutated semaphore buffers before; rec hit the same trap
    # (kernels/masked_sampling.py:55-56) and allocates a new one every forward.
    control = mx.zeros((16,), dtype=mx.uint32)
    out = kernel(
        inputs=[control],
        output_shapes=[(grid_size * 2,)],
        output_dtypes=[mx.uint32],
        grid=(grid_size * THREADS_PER_GROUP, 1, 1),
        threadgroup=(THREADS_PER_GROUP, 1, 1),
    )[0]  # manager fix: mx.fast.metal_kernel returns a list of outputs
    mx.eval(out)
    spins = out[0::2].tolist()
    reached = out[1::2].tolist()
    return {
        "grid": grid_size,
        "reached_min": min(reached),
        "reached_max": max(reached),
        "complete": all(r >= grid_size for r in reached),
        "max_spins": max(spins),
        "min_spins": min(spins),
    }


def main(argv):
    grids = [int(a) for a in argv[1:]] or DEFAULT_GRIDS

    info = mx.device_info()
    print(f"device     : {info.get('device_name')} / {info.get('architecture')}")
    print(f"mlx        : {mx.__version__}")
    print(f"geometry   : {THREADS_PER_GROUP} threads/group, one dispatch per grid size")
    print()
    print(f"{'grid':>6}  {'complete':>8}  {'reached':>9}  {'max_spins':>12}  {'min_spins':>12}")
    print("-" * 56)

    verdict = []
    for g in grids:
        try:
            r = probe(g)
        except Exception as exc:  # noqa: BLE001 -- a build failure is a result
            print(f"{g:>6}  {'BUILD/LAUNCH FAILED':>8}  {type(exc).__name__}: {str(exc)[:120]}")
            verdict.append((g, False))
            continue
        print(
            f"{r['grid']:>6}  {str(r['complete']):>8}  "
            f"{r['reached_min']:>9}  {r['max_spins']:>12}  {r['min_spins']:>12}"
        )
        verdict.append((g, r["complete"]))

    print()
    ok = [g for g, c in verdict if c]
    bad = [g for g, c in verdict if not c]
    if ok:
        print(f"PASS  barrier completed at grid sizes: {ok}")
        print(f"      -> co-residency held up to G={max(ok)}; that is the candidate")
        print(f"         `workers` budget for a resident kernel on this part.")
    if bad:
        print(f"FAIL  barrier did NOT complete at: {bad}")
        print(f"      -> co-residency broke there. rec's design depends on every")
        print(f"         threadgroup being resident for the whole kernel, so this is")
        print(f"         the boundary the resident design must stay under.")
    if not bad:
        print()
        print("NOTE  Every grid size passed. That is necessary but NOT sufficient")
        print("      for rec's design: their failure (#19) is a CORRECTNESS failure")
        print("      across ~300 barriers and a memory fence, not a completion")
        print("      failure. Next step is the two-phase reset handshake, then a")
        print("      fence-ordered producer/consumer across the two dies.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
