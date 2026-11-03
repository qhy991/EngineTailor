# 42-program ANE residency: measured, not bounded

`runs/minicpm5-wf-probe-2/RESULT.md` closed the M4 wavefront cell on a clause it
computed rather than measured:

> Resident footprint of 42 programs. **Not measured; bounded at 2.95 GiB** by
> compiled size.

That bound is what blocks a measured prefill gain of −34.25% / −31.72%
(1749.7 / 1811.0 ms wavefront vs 2661.2 / 2652.5 ms production), so RESULT.md
named measuring it "the first step of any reopen". This is that measurement.

## Method

Each of MiniCPM5-2B's 42 layers gets its own fused FP16 MLP program (gate/up 1x1
convs 2048 -> 6144, SiLU, 2x3072 K-split down; `PAD`=1024, `s_in`=`s_down`=8),
built from that layer's real BF16 weights via probe-1's `build_program`. Two
passes on purpose:

1. **Compile pass**, one subprocess per layer (`wf_compile_all.py`). The 2-layer
   smoke run charged 329.2 MB to a layer that compiled in-process versus 2.55 MB
   to one that loaded from cache. That allocation is MIL compiler working set,
   not program residency, and mixing them inflated the smoke run's ratio to
   2.61 -- the same proxy error the measurement exists to correct.
2. **Load-only pass** in a clean process (`wf_program_residency.py`,
   `WF_LOAD_ONLY=1`), holding every program alive and reading mach
   `phys_footprint` after each load and predict.

Then a third script (`wf_system_residency.py`) reads system-wide page counts and
the ANE daemons' RSS around the same 42 programs, because the load-only pass
produced a number too small to be the weights (below).

All three ran under both host Metal locks. Host: M4 mini, 16.00 GiB, idle,
load1 2.7, no swap-out traffic and no thermal event across either run
(`device_stop: None`).

## Result 1: the task footprint is 1/8 of the bound

```
resident_mb_measured    373.44 MB
compiled_bound_mb      3024.80 MB   (42 x 75,517,159 B, all_same_size: true)
measured_over_bound        0.123
per_program_mb_mean       8.89 MB
```

Where it goes: 42 loads cost **7.1 MB of footprint in total**
(`delta_load_mb` 0.02-0.09 MB after the first), and 42 predicts cost
**366.25 MB** (8.05 MB each, flat). Loading is nearly free. A 72 MB program
cannot enter our address space for 0.17 MB, so the weights are not in our
footprint; `load_s` of 0.03-0.79 s says the same thing.

Against the **12 GiB per-process cap**, probe-2's number was 8x too high.

## Result 2: the machine pays 4.9 GB of wired memory

The weights had to be somewhere, and the two candidates have opposite
consequences: evictable file pages (nobody pays) or a daemon's address space
(the machine pays, off our ledger). Measured around the same 42 programs:

```
task phys_footprint      +371.1 MB
ANE daemon RSS             -3.4 MB   (aned +0.6, ANECompilerService 0.0,
                                      mediaanalysisd -4.0)
system wired_down       +4916.8 MB
system free            1771.9 -> 78.6 MB
swapouts                 1821360 -> 1821360  (unchanged)
```

Neither candidate. The weights become **wired** system memory: not swappable,
not compressible, not reclaimable under pressure. Attribution confirmed by
release -- after the process exits, wired returns to 1790 MB and free to
2156 MB.

So the real constraint is **4.9 GB of wired memory on a 16 GiB machine**, which
is 66% worse than the 2.95 GiB probe-2 assumed, and it binds against physical
RAM rather than the process cap. probe-2's STOP verdict was right; its stated
reason was wrong, and the error pointed the wrong way on both axes.

This matters for what a reopen may try. A footprint cap can be escaped by
splitting the engine across processes. Wired memory cannot: 4.9 GB of ANE
programs plus a 10.13 GiB MLX peak does not fit in 16 GiB in any process
arrangement. Any reopen has to shrink the programs themselves (int8 weights,
fewer resident layers, or load/evict per wavefront step), and the per-layer cost
to target is **117 MB wired per program**, not 72 MB compiled.

## Result 3: real per-layer weights do not change predict cost

probe-2's second unmeasured item: "Whether real per-layer weights change the
predict cost. Not measured; the shape is identical so the expectation is no,
which is a guess until run." Measured across all 42 layers, steady-state
(second predict):

```
min 9.54 ms   median 10.65 ms   max 14.23 ms   spread 49.2%
```

No trend with layer index, and the 42-program sweep costs 0.43 s total
(10.2 ms per program, matching the median). The expectation holds: the spread is
run-to-run noise on a ~10 ms call, not a weight effect.

## Not claimed

The 373 MB was measured in a process that does **not** also hold the 10.13 GiB
MLX engine. Adding the two separately measured numbers is exactly what probe-2
did wrong, so this receipt does not do it. What is measured end to end is the
wired figure, and that one is machine-wide by construction: 4.9 GB is gone from
the 16 GiB regardless of which process asks for the rest.

## Artifacts

- `/tmp/wf-residency/residency.json` -- per-layer rows, load-only pass
- `/tmp/wf-residency/system.json` -- before/after system and daemon attribution
- scripts: `wf_compile_all.py`, `wf_program_residency.py`, `wf_system_residency.py`
