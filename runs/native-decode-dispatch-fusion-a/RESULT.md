---
slug: native-decode-dispatch-fusion-a
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 703.78
metric_after: 699.83
metric_direction: lower
metric_level: L2
gate_module: enginetailor.models.inkling2.gate
precision: mlx_affine_q4_mixed_bf16
recipe_outcomes: metal-shader-registration-history=NOT_APPLICABLE;metal-profiler-enablement-needs-recorded-device-evidence=HELD;mlx-lazy-node-construction-is-not-submission=HELD;rmsnorm-fused-kernel-substitution=NOT_APPLICABLE;fused-expert-glue-kernel-count-floor-sm87=DID_NOT_HOLD;decode-attention-at-floor-plus-math=HELD
direction_id: native-decode-dispatch-fusion
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The decode step is host/dispatch-bound (GPU busy ~15%, ~4087 kernel-launching primitives/step, ~4.5 µs host encode each), so the falsifier's bandwidth clause did not fire — but the cheapest exact dispatch cut (fusing the attention window glue into one compiled region) changes bf16 SDPA numerics whenever sv < window (fixed vs variable key count) and was slower, so no fused kernel was admitted; the candidate stays at Rung A, ~3.4% short of the 3% admission bar.
direction_evidence: RESULT.md,runs/native-decode-dispatch-fusion-a/attribution.md,runs/native-decode-dispatch-fusion-a/rung1/repro_assert.json
direction_reopen_trigger: A shape-stable variable-width (exact-sv) SDPA, or a source glue cut that removes dispatches without touching the compiled envelopes' numerics (e.g. hoisting the per-step Arange/mask constants measured at 104 dispatches/step) shown token-identical on the gate prompts.
summary: Rung-0 TTFT fix confirmed (e10k 2.85 s); Rung 1 timeline shows a host-bound decode step; Rung 2a fused whole-visit REJECTED on exactness+speed; no Rung-2 kernel admitted; STOP.
---

# RESULT — native-decode-dispatch-fusion-a

Candidate under test: the Rung-A composition (K presize + P pipelined decode +
compiled decode envelopes, `ae0be356`) plus the Rung-0 decode-only
`attn_res_mix` fix (`c785a589`), carried on branch HEAD `e177b7cf` (adds the
REJECTED Rung-2a variant, default OFF, behaviorally identical to `c785a589`).
MTP off, greedy, ignore_eos, in-process vendored oMLX 0.8.2 text engine.

## Rung 0 — the e10k TTFT regression (fixed, committed `c785a589`)

The compiled `attn_res_mix` wrapper was keyed on `partial_n.shape[1]`, so the
first e10k request re-traced it for every prefill chunk length (2048 per
chunk, the remainder, 1023): **18 fresh traces inside the first e10k
request**, TTFT 4.41 s vs 2.83 s eager (`rung0/repro_ttft.json`). Fix:
compile only for decode (`partial_n.shape[1] == 1`). After the fix
(`rung0/repro_ttft_fixed.json`): e1k TTFT 0.312 s, e10k TTFT **4.43 → 2.85 s**
with 0 new traces inside the requests (9 warmup traces at decode, shared).
Confirmed by the trusted judge fast **trial 5**: e10k TTFT **2.850 s**
(vs trial 4's 3.656 s regression; baseline 2.855 s → no TTFT regression).

## Rung 1 — the Metal timeline (evidence, `runs/.../attribution.md`)

**A fresh Metal System Trace is BLOCKED on this host revision.** `xctrace
record --attach <pid>` aborts (SIGABRT, exit −6,
`XRAugmentationManager.m:90`) for every template — Metal System Trace by
absolute path and standard templates alike — and template *names* fail with
"Cannot find template matching name". Repro: `rung1/repro_assert.py` →
`rung1/repro_assert.json` (xctrace 27.2 (27B52), macOS 27.2.1 (26B131); the
phase-0 trace was taken on macOS 27.0, so this is a host/toolchain
regression). `sudo` is not permitted to this worker; no fallback exists
within policy. The empty bundle is retained at `rung1/e1k/decode-e1k.trace`
(0 bytes) as the failed-capture record. Candidate steady-state decode measured
without the trace (n=63 steps, `rung1/e1k/receipt.json`): e1k TPOT 19.76–19.90
ms, e1k TTFT 0.311–0.314 s.

Attribution therefore combines (a) fresh candidate timings + the
decode-step census (`evidence/decode-step-census.md`: 4087 kernel-launching
primitives/step, 85/visit, 617 math) with (b) the preserved phase-0 Metal
System Trace analysis on the same host and model
(`runs/inkling2-mini-m5ultra-bringup/phase0/profile/analysis-v2.json`):
decode-1k GPU busy **14.2%**, decode-100k **15.1%**, p50 encoder 0.000 ms,
inter-buffer gaps ~0.02–0.06 s of a 5.3 s window — the 85% idle is *inside*
command buffers (host encodes the next tiny buffer slower than the GPU runs
the current one). Trace inflation at decode was ~11%, so it cannot explain
the 85%.

Price table (e1k, 19.76 ms step): math (Matmul 305, GatherQMM 96, SDPA 48,
CustomKernel 168 = 617) ≈ 2.5–3.0 ms GPU vs a ~1.7 ms weight-traffic floor;
the ~3470 glue primitives (956 AsType, 1012 fused-elementwise, 397 RMSNorm,
284 Concatenate, 621 Sum/Gather/elementwise, 104 Arange, 96 SliceUpdate) ≈
0.9 ms GPU but ≈ 18.4 ms host encode at ~4.5 µs each. **The step is
dispatch/host-bound** (GPU busy ~15%); falsifier clause 1 (math ≥ 70% of
wall) did **not** fire → proceeded to Rung 2. Full table and tooling record
in `runs/native-decode-dispatch-fusion-a/attribution.md`.

## Rung 2 — exact fused kernels (Rung 2a REJECTED, committed `55abb3e2` + `e177b7cf`)

One compiled region for the whole single-token decode visit: dynamic K/V
window slice + rel-band mask + banded-sink SDPA + `_step_post`, around an
eager in-place KV publish (`fused_glue.RUNTIME_FUSED_VISIT`). This is the
largest priced glue class reachable without touching math — the eager
per-step window slice, mask build and conv-state re-cuts (~35
dispatches/visit).

- **Chain replaced:** `_decode_attention`'s per-step `keys[:, :, lo:s]`
  slice, the rel-tail reversal + zero-fill (`Arange`+`Concatenate`+casts),
  the SDPA boundary and the `_step_post` conv-state re-cuts → one compiled
  region keyed by (visit signature, offset bucket of 64).
- **Op-level check:** the mask *values* are bit-identical to the eager
  `_decode_attention` mask (0.0 max abs diff, sliding and full windows, eager
  and compiled). **But** the fixed-size window (1024 keys sliding, the
  presized capacity for full visits) reads a different key count than the
  eager `sv`-wide window whenever `sv < window`, and MLX's masked SDPA rounds
  those splits differently in bf16: max abs diff **3.9e-3 at s=300, 2.0e-3 at
  s=700, 0.0 at s≥1024**.
- **Token identity (gate prompts, 128 tokens): FAIL** — greedy decode
  diverged from Rung A at **token 18** (cross-process, `mx.clear_cache()`
  between requests). Falsifier clause 4 fired. This is the exactness-first
  non-negotiable: greedy amplifies drift and a fused kernel must not change
  an astype/rounding point.
- **Paired samples:** fused e1k TPOT 20.8–21.2 ms vs Rung A 19.8–19.95 ms —
  SLOWER even with the numerics change (the dynamic `mx.slice` and the wider
  fixed-window SDPA cost more host time than the glue they removed).
  Falsifier clause 3 (paired gain not positive) also fired.

`fused_glue.RUNTIME_FUSED_VISIT` is **default OFF**; the variant and its
VERDICT docstrings are preserved in `vendor/fused_glue.py` and
`model_impl.py` (Rung A remains the candidate). A reopening variant needs a
shape-stable variable-width (exact-`sv`) SDPA.

## Judge trials (trusted, ledger `inkling2-native-judge-evidence`)

| trial | tier | commit | verdict | suite_s | note |
|---|---|---|---|---|---|
| 3 | full | `ae0be356` (Rung A) | NOT_SIGNIFICANT | 714.01 | prior best full, ≈3.4% short of the 682.67 s bar |
| 4 | fast | `f07d39d9` (K+P+RungA) | SCREENED | 117.74 | e10k TTFT regression 3.656 s (Rung 0 target) |
| 5 | fast | `c785a589` (Rung 0) | SCREENED | **116.87** | e10k TTFT fixed **2.850 s**; TPOT e1k 19.95 / e10k 20.40 / e100k 24.39 ms; 0 garbled |
| 6 | full | `55abb3e2` | NO_RESULT | — | judge-side error: fused_glue circular import (fixed in `e177b7cf`) |
| 7 | full | `e177b7cf` | NOT_SIGNIFICANT | **699.83** | 0 garbled; all-cell TTFT improved (−0.4% to −13.7%, no regression); suite gain **0.56%** (< the 3% bar) |

oMLX MTP-off baselines: quick 117.76 s, full 703.78 s. Admission needs full
suite < 682.67 s (>3% gain) with semantic PASS, 0 garbled, no cell TTFT
regression > 2%. Trial 7 (`e177b7cf`, Rung A + Rung 0 + REJECTED Rung-2a
default-OFF): suite **699.83 s** = 0.56% gain, all TTFT cells improved (e1k
−13.7%/−6.7%, e10k −8.9%/−8.6%, e100k −0.9%/−0.4% — the Rung-0 fix holds on
the full tier), 0 garbled, peak memory ≤ 43.3 GB (< 84 GB ceiling); per-cell
TPOT e1k 19.93–20.12 ms, e10k 20.34–20.41 ms, e100k 24.36–24.42 ms (decode
is content-noisy per cell; the suite total is the metric). This is ~0.56%
better than trial 3's 714.01 s (Rung A alone) — the Rung-0 TTFT fix's
contribution — but still well short of the 3% bar. The full-2 ledger receipt
was still being finalized by the judge service at report time; the numbers
above are read directly from the trial's `e2e.json` (`summary`, `comparison`)
and `semantic.log` (all faithful, 0 garbled), which the receipt aggregates.
The verdict class is NOT_SIGNIFICANT (0.56% < 3% admission, no TTFT
regression, 0 garbled) — same class as trial 3.

## Known infrastructure blocker (not this task's)

The independent verifier fails closed on every native candidate: the
registered gate (`enginetailor.models.inkling2.gate`) needs an oMLX server
(`evidence/VERIFICATION-BLOCKER-native.md`). Reported exactly; no
`omlx-server` was started. `gate: n/a` above records this — the gate cannot
run in the no-oMLX native lane; the judge's semantic arm is the admission
oracle per the task.

## Skills, recipes, wiki pages used

Skills: `metal-profile-report` (+ M5 notes), `enginetailor-profiling`,
`enginetailor-launch-graph`, `enginetailor-measurement-design` (+
`references/metal.md`), `enginetailor-acceptance`, `enginetailor-engine-design`.
Wiki (`mwiki query`): `fusion` (fusion & submission: small-op and
command-buffer overhead), `metal-profiling`, `runtime-measurement`,
`metal-capabilities`, `mlx-execution`.

Recipe outcomes (each classified once):
- `metal-shader-registration-history` = NOT_APPLICABLE (no fresh shader-timeline
  capture was possible; not a shader-name-registration question).
- `metal-profiler-enablement-needs-recorded-device-evidence` = HELD — fresh
  profiling needed recorded device evidence; the host's xctrace regression
  blocked it, and I did not fabricate numbers (recorded the failed capture).
- `mlx-lazy-node-construction-is-not-submission` = HELD — Rung A/P rely on
  explicit `mx.async_eval`/`mx.eval` boundaries; Rung 2a's in-envelope
  `slice_update` confirmed that graph construction is not in-place submission
  (donation mis-ordering probe).
- `rmsnorm-fused-kernel-substitution` = NOT_APPLICABLE (RMSNorm substitutions
  are inside the already-compiled Rung-A envelopes; not separately attacked).
- `fused-expert-glue-kernel-count-floor-sm87` = DID_NOT_HOLD for this target —
  its win needs the launch overhead already collapsed by graph capture and a
  numerics-safe fuse; here the glue fuse changed SDPA numerics and was slower.
- `decode-attention-at-floor-plus-math` = HELD — attention is at its floor
  plus math; the lever is dispatch count, not a faster attention kernel
  (consistent with the host-bound finding).

## Verdict and what would reopen

STOP. The mechanism (fewer, larger kernels via exact fused glue) was
**partially falsified**: the step is confirmed host/dispatch-bound (so the
premise holds), but the cheapest exact dispatch cut available is not
numerically exact under greedy decode and is slower, and no Rung-2 kernel was
admitted. This is "fell short while the premise held", not a clean
falsification of the dispatch-bound model. Positive component to carry
forward: **Rung 0** (e10k TTFT 4.43→2.85 s, committed `c785a589`, default
ON). Reopen triggers are in `direction_reopen_trigger` above.

The candidate's kill switches: `fused_glue.RUNTIME_FUSED_VISIT=False`
(Rung 2a, REJECTED), `model_impl.RUNTIME_S_COMPILED_DECODE=True` (Rung A),
`model_impl.RUNTIME_T_WHOLE_VISIT=False` (Rung B, REJECTED),
`native.RUNTIME_K_PRESIZE_KV=True`, `native.RUNTIME_P_PIPELINED_DECODE=True`,
`native.RUNTIME_W_WIRED_LIMIT=False`.

TASK-DONE native-decode-dispatch-fusion-a
