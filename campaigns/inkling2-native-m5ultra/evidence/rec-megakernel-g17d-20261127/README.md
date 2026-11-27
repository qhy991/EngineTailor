# rec megakernel on the dual-die M5 Ultra (applegpu_g17d): what is and is not possible (manager, 2026-11-27, read-only)

Owner request (chat, 2026-11-27): pull the rec repo and keep looking for optimization opportunities. Follows
`../rec-dual-die-barrier/README.md` (2026-11-26) and `../fusion-analysis-20261127/`.

Source read: `recursive-oss/rec` cloned to `~/Research/ext-rec-20261127/rec` (outside this repo), HEAD `0a4aea6` (v0.1.2,
2026-11-20) — the same commit as the owner's brief; no rec code was executed. Upstream state: issue #19 (g17d resident
kernel wrong from the first MoE layer) is open with no maintainer reply; draft PR #55 "Route M5 Ultra through native MLX
decoding" (author: not tested on an Ultra) closes it by **bypassing** the resident kernel on Ultra. Nobody upstream has a
fix.

All probes below: this repo's own code (`probe_*.py`), Apple M5 Ultra / applegpu_g17d, MLX 0.32.4
(`~/Research/ane-venv`), each run under `/tmp/enginetailor-metal.lock` via `orchestrate.lock_run`, GPU idle (utilization 0%).

## Verdict

1. **The dual-die correctness wall has a mechanism: MSL `coherent(device)`.** Declaring the exchanged buffer
   `device coherent(device) T*` on BOTH the writing and the reading side makes cross-threadgroup handoffs inside one
   dispatch correct across the dies: 0 errors in 512,000 checks at 160 groups (probe A), 0 stale reads at 4.5–108 KB
   (probe B), and a 40-step resident GEMV chain `array_equal` to the equivalent dependent-dispatch chain at 144/216/288
   groups (probes D/D2). Device atomics on both sides also work. Writer-side write-through alone is NOT enough once a
   reader re-reads a buffer (atomic or coherent write + plain read: 0 errors on single words, but millions of stale reads on
   bulk buffers, probe B). This very likely fixes rec #19 (its scratch is plain `device` memory); not reported upstream.
2. **Threadgroup → die placement is deterministic** per (grid size, group index): identical across repeats, alternating
   runs of 4 (G = 16), 8/4 (G = 80), 12/8 (G = 160) (probe A).
3. **Correct is not cheaper.** One correct handoff in a resident grid costs about what a dependent dispatch costs:
   - small activations (4.5 / 13.5 / 54 KB, every group reads all): resident+coherent vs dispatch medians within about
     ±30% either way, with much larger variance on the resident side (probe B2);
   - 10.6 MB GEMV chain (probe D2, graph built outside the timer, min-based): dispatch 19.3 / 18.7 / 20.4 µs per step vs
     resident sequential **16.1 / 17.9 / 19.9** µs at 144 / 216 / 288 groups (−16% / −4% / −3%); prefetching the next step's
     weights into registers before the barrier is SLOWER (22.6 / 19.4 / 22.8 µs, register pressure). The no-barrier
     (incorrect) streaming floor is 5–9 µs, so both designs pay ≈ 10 µs per dependent step on this size.
4. **A resident grid can stream at the roof, but only with enough groups.** 510 MB GEMV read: 160–640 groups × 256 threads
   reach 950–1050 GB/s (byte anchor 1089); rec's MoE team sizes (32–64 groups) reach only 400–630 GB/s on this part.
   50 MB (one w13 visit): best 843 GB/s at 240 groups ≈ our expert kernel (839 GB/s, 57.8 µs) (probe C).

## What this means for inkling2 (e1k verify cycle 15.78 ms; 1 ms per cycle = 14.3 suite s)

| lever | status after today | size |
|---|---|---|
| whole-cycle resident kernel (rec style) | **possible** (coherent(device)), speed unproven: per dependent step −0.5..−3.2 µs measured on synthetic chains | 932 in-buffer boundaries × 0.5–0.8 µs (216/288-group results) ≈ 0.47–0.75 ms ≈ 7–11 s; × 3.2 µs (144-group outlier) ≈ 43 s; requires rewriting ≈ 1642 exact primitives as one kernel |
| resident MoE visit (router → top-k → w13+SwiGLU → w2 → combine in one kernel) | the scaled test of the above; not built | ≤ 0.62 ms (8.9 s) upper; measured per-step gains suggest a fraction of it |
| top-k replicated into the w13 / combine prologues (rec's per-group routing) | needs no cross-group exchange → unaffected by the die question | ≤ 0.14–0.19 ms (2.0–2.7 s) |
| rec expert-team geometry (4–8 groups per expert) | starves the Ultra (32–64 groups: 400–630 GB/s) | negative |
| prefetch of next-stage weights before a barrier | naive register version slower | negative as tried |

Untested: prefetch into threadgroup memory or a cache-touch pass; a two-level (per-die, then cross-die) barrier using the
deterministic placement; the cost of coherent(device) on activations inside real projection / expert kernels.

## Files

`probe_a_coherence.py` → `probe_a.json` (flavours × grid sizes, die sides) · `probe_b_exchange.py` → `probe_b.json` (two
barriers per phase; superseded for timing by B2) · `probe_b2_handoff_vs_dispatch.py` → `probe_b2.json` ·
`probe_c_stream.py` → `probe_c.json` · `probe_d_prefetch.py` → `probe_d.json` (first timing included host graph build;
superseded) · `probe_d2_prefetch.py` → `probe_d2.json`.
