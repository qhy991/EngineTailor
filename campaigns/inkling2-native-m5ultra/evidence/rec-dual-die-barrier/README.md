# Dual-die device-scope barrier probes on the M5 Ultra (applegpu_g17d) — result

Run 2026-11-26 15:09–15:11Z by the campaign manager, box idle (no lock holder, no model process, judge and capture services
idle, 80 GB free), each run under `/tmp/enginetailor-metal.lock`, interpreter `~/Research/ane-venv/bin/python3`
(MLX 0.32.4), device `Apple M5 Ultra / applegpu_g17d`. Context: owner note `../../OWNER-NOTE-20261126T1425-rec-analysis.md`.

## Verdict

1. **Barrier completion holds** at every grid size 8–160 threadgroups × 256 threads (owner's probe): co-residency is not
   the problem on this part.
2. **Cross-die data visibility through ordinary device memory does NOT hold inside one dispatch.** With plain (and
   volatile) stores/loads, a slot written by a threadgroup on one side is never seen by threadgroups on the other side for
   the whole dispatch (all 50 phases stale, reads return the pre-dispatch value), despite
   `atomic_thread_fence(mem_device, seq_cst, thread_scope_device)` on both sides of a completed atomic barrier. The failing
   (reader, owner) pairs form an exact two-sided block of equal halves (8|8 at G = 16, 40|40 at G = 80, 80|80 at G = 160),
   with groups assigned to sides in interleaved runs of 4–8 — the signature of the two dies. G = 8 fits on one side: 0 errors.
3. **Device atomics are coherent across the dies:** the same slots written with `atomic_store_explicit` and read with
   `atomic_load_explicit` (relaxed, same fences): **0 errors** at G = 8, 16, 80, 160.
4. **In-kernel barrier cost ≈ a dependent-dispatch gap:** monotonic 1.0–2.8 µs per barrier (1.4–1.9 µs at 16–128 groups),
   reset (`sync_all`) 2.5–5.0 µs — against the 1.54 µs median dependent-dispatch gap (Stage-4 T2). Even a correct megakernel
   would not save much per synchronization on this box.

**Consequence.** rec's resident design passes activations between phases through ordinary device memory; on g17d that data
does not cross the dies within the dispatch, which explains rec issue #19 (wrong from the first MoE layer, 518/518) while the
single-die M4 Max is bit-exact. A megakernel on this chip would have to route every cross-threadgroup exchange through
atomics (32-bit, slow for activations) or keep producer and consumer on the same die (no API to place threadgroups), and by
(4) it would buy little per barrier. **Not tested:** any MSL coherence qualifier or alternative buffer storage mode, which
might change (2).

**Our engine is not exposed:** its only in-dispatch cross-threadgroup exchange is the lm_head screen's candidate list
(`vendor/kernels.py` `_SCREEN_SELECT_SOURCE`: `atomic_fetch_add` + `atomic_store`, read in the next dispatch); every other
handoff crosses a dispatch boundary.

## Files

- `rec-brief-20261126.md`, `rec-barrier-probe.py` — owner's (sha256 in `owner-files.sha256`).
- `rec-barrier-probe.out.txt` — the owner's probe as written: every row "BUILD/LAUNCH FAILED: 'list' object has no attribute
  'tolist'" — a host-side bug (`mx.fast.metal_kernel` returns a list of outputs), not a barrier result.
- `rec-barrier-probe.fixed.py` + `rec-barrier-probe.fix.diff` (one line: `)[0]`) → `rec-barrier-probe.fixed.out.txt`.
- `barrier-correctness-probe.py` → `barrier-correctness.{json,out.txt}` (600 barriers per dispatch, reset and monotonic).
- `barrier-visibility-diag.py` → `barrier-visibility.{json,out.txt}` (plain / volatile / atomic slot access).

## Completion probe (owner's, fixed)

| grid | complete | max spins |
|---|---|---|
| 8 / 16 / 32 / 36 / 40 / 64 / 76 / 96 / 128 / 160 | all True | 1 / 1 / 2 / 4 / 10 / 4 / 6 / 6 / 4 / 4 |

## Correctness probe (600 barriers per dispatch, 3 repeats; every thread checks one other group's phase-tagged slot)

| flavour | grid | barriers done | errors / checks | max spins | µs per barrier (best) |
|---|---:|---|---|---:|---:|
| reset | 8 | 600/600 | 0 / 57,600 (0.0%) | 3 | 3.41 |
| reset | 16 | 600/600 | 115,200 / 230,400 (50.0%) | 11 | 3.24 |
| reset | 32 | 600/600 | 460,800 / 921,600 (50.0%) | 12 | 4.15 |
| reset | 40 | 600/600 | 720,000 / 1,440,000 (50.0%) | 5 | 3.96 |
| reset | 64 | 600/600 | 1,828,200 / 3,686,400 (49.6%) | 5 | 3.28 |
| reset | 76 | 600/600 | 2,592,000 / 5,198,400 (49.9%) | 12 | 4.23 |
| reset | 80 | 600/600 | 2,880,000 / 5,760,000 (50.0%) | 5 | 2.53 |
| reset | 96 | 600/600 | 4,144,288 / 8,294,400 (50.0%) | 49 | 3.70 |
| reset | 128 | 600/600 | 7,372,800 / 14,745,600 (50.0%) | 5 | 5.00 |
| reset | 160 | 600/600 | 11,520,000 / 23,040,000 (50.0%) | 13 | 3.37 |
| monotonic | 8 | 600/600 | 0 / 57,600 (0.0%) | 3 | 1.02 |
| monotonic | 16 | 600/600 | 115,200 / 230,400 (50.0%) | 3 | 1.37 |
| monotonic | 32 | 600/600 | 460,800 / 921,600 (50.0%) | 3 | 1.49 |
| monotonic | 40 | 600/600 | 720,000 / 1,440,000 (50.0%) | 3 | 1.43 |
| monotonic | 64 | 600/600 | 1,813,200 / 3,686,400 (49.2%) | 3 | 1.62 |
| monotonic | 76 | 600/600 | 2,592,000 / 5,198,400 (49.9%) | 3 | 1.53 |
| monotonic | 80 | 600/600 | 2,880,000 / 5,760,000 (50.0%) | 3 | 1.79 |
| monotonic | 96 | 600/600 | 4,147,200 / 8,294,400 (50.0%) | 31 | 1.94 |
| monotonic | 128 | 600/600 | 7,372,800 / 14,745,600 (50.0%) | 3 | 1.80 |
| monotonic | 160 | 600/600 | 11,520,000 / 23,040,000 (50.0%) | 4 | 2.83 |

## Visibility diagnostic (monotonic barrier, 50 phases; rep 0 shown, rep 1 identical)

| access | grid | errors / checks | failing pairs | max phase lag | two-sided block | side sizes |
|---|---:|---|---|---:|---|---|
| plain | 8 | 0 / 3,200 | 0/64 | 0 | False | 8 \| 0 |
| plain | 16 | 6,400 / 12,800 | 128/256 | 50 | True | 8 \| 8 |
| plain | 80 | 160,000 / 320,000 | 3200/6400 | 50 | True | 40 \| 40 |
| plain | 160 | 640,000 / 1,280,000 | 12800/25600 | 50 | True | 80 \| 80 |
| volatile | 8 | 0 / 3,200 | 0/64 | 0 | False | 8 \| 0 |
| volatile | 16 | 6,400 / 12,800 | 128/256 | 50 | True | 8 \| 8 |
| volatile | 80 | 160,000 / 320,000 | 3200/6400 | 50 | True | 40 \| 40 |
| volatile | 160 | 640,000 / 1,280,000 | 12800/25600 | 50 | True | 80 \| 80 |
| atomic | 8 | 0 / 3,200 | 0/64 | 0 | False | 8 \| 0 |
| atomic | 16 | 0 / 12,800 | 0/256 | 0 | False | 16 \| 0 |
| atomic | 80 | 0 / 320,000 | 0/6400 | 0 | False | 80 \| 0 |
| atomic | 160 | 0 / 1,280,000 | 0/25600 | 0 | False | 160 \| 0 |
