---
slug: dlite-profile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_level: L2
cell: qwen35-dlite-m4
gate_module: enginetailor.models.qwen35_dlite.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: dlite-profile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Read-only attribution delivered on the unchanged engine; the task's win bar is an attribution SLA (no admission), so the terminal verdict is STOP with the SLA met as measured.
direction_evidence: RESULT.md,runs/dlite-profile/decode_profile.json,runs/dlite-profile/rollback_profile.json,runs/dlite-profile/gate_run1.log
direction_reopen_trigger:
summary: On the unchanged engine, 8-row verify is 49.5-50.5% and rollback 38.3-38.5% of the median decode round on both cells; rollback is >99% kept-rows re-run, so per-row GDN state is the top removable term (~33-36% of the round wall).
---

# dlite-profile: per-round decode attribution, Qwen3.5-4B + DLite on the M4

Measurement-only task (change_class `measurement`, integration `archive_only`): no source was
changed. The checkout stayed at dispatch HEAD `3d57cb30c368fc6683e58ad8a5c38061e763a646`
throughout; `git status --porcelain --untracked-files=no` is empty. All model processes ran one
at a time under `python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock …` (see
Environment note below on the second lock path).

## Evidence: what was measured and how

Three fresh processes, all on the unchanged engine (`enginetailor/models/qwen35_dlite/engine.py`
at `3d57cb30`), weights resident, one case at a time, MX cache limit 1 GiB, under the Metal
measurement lock:

1. **`runs/dlite-profile/profile_decode.py` → `decode_profile.json`** — per-round section
   timing of `qwen35_4b-documents-2048` and `qwen35_4b-agent-8192`. Three passes per case in one
   process: (A) untouched `Engine.generate()` for the production decode wall, rounds and
   acceptance; (B) a sectioned pass re-executing the same round structure with an `mx.eval`
   boundary after each section (draft / verify / accept / rollback), each section
   perf-counter-bounded; (C) a draft-split pass re-executing `Draft.propose` as its two halves
   (5-layer block, then 7-step RNN head) with an eval after each half — the split proposals were
   validated token-for-token against the engine's own `propose()` on every round (identical).
   Sections follow the production order in `Engine.generate` (`engine.py:193-217`): draft block
   (`engine.py:194`), sequential head (`engine.py:80-88`), 8-row verify (`engine.py:197-199`),
   acceptance read (`engine.py:200-204`), rollback = snapshot restore + KV trim + kept-rows
   re-run (`engine.py:205-211`). 40 sectioned rounds + 12 split rounds for documents-2048;
   27 + 12 for agent-8192 (it EOS'd at 126 tokens).
2. **`runs/dlite-profile/profile_rollback.py` → `rollback_profile.json`** — decomposes the
   rollback section into (a) state restore + KV trim (`_restore`, `engine.py:132-137`) and
   (b) the re-run forward of the kept rows (`engine.py:208-209`). 24 rounds per case.
3. **Registered gate** `python -m enginetailor.models.qwen35_dlite.gate_final` →
   `runs/dlite-profile/gate_run1.log`: **GATE PASS** on the unchanged checkout (details below).

Host condition during collection: swap 1.7 GB used and flat, thermal level 0, disk free 13 GB
(above the 8 GB floor), load ~2-4. No stage approached the stop guards.

## Headline: per-round shares (median over rounds, mx.eval-bounded sections)

| Section (production order) | documents-2K ms | share | agent-8K ms | share |
|---|---:|---:|---:|---:|
| draft block (5 layers) | 11.60 | 5.63 % | 11.45 | 5.37 % |
| sequential head (7 serial steps) | 12.25 | 5.95 % | 12.37 | 5.80 % |
| 8-row target verification | 101.90 | 49.50 % | 107.49 | 50.45 % |
| acceptance read | 0.01 | 0.01 % | 0.01 | 0.01 % |
| rollback (restore+trim+re-run) | 78.76 | 38.26 % | 81.96 | 38.47 % |
| host gap (round wall − sections) | 1.34 | 0.65 % | 0.00 | 0.00 % |
| **round wall (median)** | **205.86** | **99.35 %** | **213.03** | **100.11 %** |

Section sums land at 99.35 % and 100.11 % of the measured median round wall — inside the
100 ± 5 % attribution SLA for both cells, with 40 and 27 rounds respectively (≥ 5 required).
Round-wall spread: documents-2K [122.9, 215.5] ms; agent-8K [127.5, 266.3] ms. Verify spread:
[98.7, 107.2] / [103.7, 113.0] ms. Rollback spread: [0.0, 85.0] / [0.0, 90.0] ms (0 on
full-acceptance rounds). Production-pass cross-check: the untouched `generate()` reports
rerun time = 38 % of decode on documents-2K and 34 % on agent-8K, consistent with the sectioned
rollback share.

**Mean acceptance** (accepted proposals + 1, per round): documents-2K **2.05** sectioned /
2.47 production; agent-8K **3.63** sectioned / 4.63 production. Kept tokens per round: 3.05 /
4.63. Re-run rounds: 38/40 (documents-2K) and 23/27 (agent-8K) — partial acceptance is the
common case in both cells.

**How the shares move between the two cells:** they barely move. From 2K to 8K context the
round wall grows only 3.5 % (205.9 → 213.0 ms) and verify only 5.5 %; every section stays
within 0.6 points of its share. At this block size and up to 8K context the decode round is
dominated by weight traffic (8-row GEMMs over 4B BF16 weights plus the redundant re-run), not
by KV reads — the KV growth from 2K→8K is invisible next to it. What does change is acceptance
(2.05 → 3.63) and therefore the re-run frequency (95 % → 85 % of rounds) and tokens/ms
(67.5 → 46.0 ms/token): the same round structure buys more tokens on the agent cell.

**Rollback decomposition** (median over re-run rounds): documents-2K 79.05 ms = 0.072 ms
restore+trim + 77.78 ms kept-rows re-run; agent-8K 82.96 ms = 0.090 ms + 81.50 ms. The state
restore and KV trim are noise (< 0.12 % of the round); **the rollback cost is 99.9 % the re-run
forward of the kept prefix** — a second partial pass of all 32 target layers over 3-4 rows,
nearly as expensive as the 8-row verify itself (77.8/81.5 ms vs 101.9/107.5 ms).

## The three largest removable terms (ranked)

1. **Rollback re-run — 38.3 / 38.5 % of the round wall (78.8 / 82.0 ms median per re-run
   round; fires on 95 / 85 % of rounds).** Mechanism: the stock GDN/conv caches keep only the
   final row's recurrent state, so after partial acceptance the engine restores the snapshot,
   trims KV and re-runs the kept rows to rebuild the states the verify pass already computed
   and threw away. Keeping the per-row GDN/conv intermediate state of the verification forward
   makes the re-run unnecessary (the campaign's direction 2, `dlite-gdn-state-rollback`).
   Counterfactual (local arithmetic, not a measurement of a change): removing the re-run alone
   moves the median round 205.9 → 132.0 ms (documents-2K, −35.9 %) and 213.0 → 143.6 ms
   (agent-8K, −32.6 %). Cost side: 24 GDN layers × state size (32 heads × 128 × 128 FP32 ≈
   2 MB/layer ≈ 50 MB for 8 rows) — fits comfortably under the 12 GB guard.
2. **8-row verification projections — ~50 % of the round (101.9 / 107.5 ms), of which the
   BF16 projection GEMMs are the recoverable part.** Mechanism: the verify forward runs all 32
   layers at M=8; on this chip a width-8 consumer issuing per-row M1 GEMVs was measured 67.85 %
   slower than the padded-batch lane on MiniCPM5 (recipe
   `mlx-padded-batch-retains-m1-projection-reduction`). Note the caveat: the 101.9 ms includes
   GDN recurrence and attention, not only projections, so a projections-only fix recovers only
   the GEMM fraction; the exact split needs the follow-up task to measure.
3. **Sequential head — 5.95 / 5.80 % of the round (12.2 / 12.4 ms), half the draft's total
   cost.** Mechanism: 7 serial steps, each ending in a `[248320, 320]` output GEMV over the
   full vocabulary — 7 × ~159 MB of weight reads per round from a 0.6B draft. A quantized or
   fused head (the target still decides every token, so head precision only moves proposal
   quality, not correctness of accepted tokens) attacks this directly.

Not removable / already negligible: acceptance read 0.01 %, host gaps ≤ 0.65 % — the engine is
GPU-bound at this block size; there is no launch/sync term worth chasing before the three above.

## metal-library fit for this target

**Fit (with the reason):**

- `minicpm-padded-batched-m1-projections` (`metal-library/operators/projection.md`): the same
  mechanism the campaign's direction 3 names — owned K+1 row padding so a width-8 consumer
  keeps native M1 GEMV reductions while collapsing 8 launches into a batched view. The
  Qwen3.5-4B verify forward is a width-8 consumer of the same kind (M=8 rows over shared
  projection weights). Precondition to re-check: the recipe's exact gain was measured on
  MiniCPM5-2B widths (2560/9216, 42 layers) — Qwen3.5-4B has the same hidden size but 32
  layers with 24 GDN, so the projection fraction differs; re-gate at these shapes (the
  library's own risk note).
- `minicpm-tapped-causal-block-and-prefix-rollback` (`execution/speculation.md`): the tapped
  verify + publish/trim-to-consumed-prefix pattern is the same rollback discipline the engine
  already follows (`_snapshot`/`_restore` + `trim`), and its contract (return hidden taps plus
  true logits from one causal block) is exactly what a per-row-state fix needs to consume. Its
  native capacity ≤ 4096 constraint does not bind the decode rounds (context grows past 4096
  only via prefill, which uses the stock path).
- `minicpm-official-dspark-accept-verify-schedule` (`execution/speculation.md`): the
  accept/verify/rollback schedule itself (genuine 7-slot proposal, contiguous acceptance,
  replacement/bonus, exact consumed-prefix rollback) — already the engine's shape; useful as
  the reference for what a candidate must preserve, not as new speed.
- `d3-gdn-recurrence` / `d3-gdn-fused-operand-preparation` (`operators/gdn.md`, reuse
  `direct`): B1 BF16 GDN recurrence with FP32 state and caller-owned state buffers. The
  target's 24 GDN layers (Hk16, Hv32, Dk=Dv128) match the d3-lite contract's shape family
  (Dk multiple of 32, Dv multiple of 16/32). The caller-owned-state contract is the entry
  point a per-row state snapshot needs: a kernel that returns per-step states (or is invoked
  per row) is the natural consumer of direction 2. Must re-gate at Qwen3.5 shapes — the
  library's risk note says each kernel was sized for another model's widths.
- `hybrid-shared-register-state-residency` (recipe, WIN on SM89): the transferable *idea* for
  the re-run mechanism (state reused across ordered steps belongs in fast memory, not
  reloaded), though the Metal realization differs from CUDA shared memory.

**Does not fit (with the reason):**

- `clef-packed-lookahead-eight-lane-gdn` / `clef-prefill-gdn-conv-and-gated-norm`: Clef's
  fixed B1 Hk16/Hv32/Dk=Dv128 shapes actually match, but these kernels implement the *prefill /
  no-cache* GDN consumer region with hardcoded 8192-channel conv indexing and a
  `_compute_g_beta` ordering tied to pinned mlx-vlm; the decode path here needs cache-state
  updates under the speculative schedule, and the library's own note says matching final tensor
  shapes is not permission to reuse. Adaptation cost exceeds writing the per-row state change
  in the existing stock path.
- `qwen3-m-scoped-w8-projections` / `qwen3-w8-transformer-projections` / int8 decode lanes
  (MiniCPM5 family): these are dense-Qwen3 M-lane quantization entries for a different model's
  weight format and role scoping; Qwen3.5-4B's hybrid GDN layers and the 8-row speculative
  schedule change which projections are hot. Not drop-in; any bitwidth change is a separate
  declared direction (owner precision rule 2026-10-27) with its own gate run.
- `mlx-session-lazy-graph-state-ownership`: infrastructure reference for eval boundaries
  (already reflected in the engine's structure); no speed term of its own here — host gaps are
  ≤ 0.65 %.

## Gate (registered, unchanged checkout)

`python -m enginetailor.models.qwen35_dlite.gate_final` under the Metal lock, source commit
`3d57cb30c368fc6683e58ad8a5c38061e763a646` (== dispatch base):

- Teacher-forced vs FP32 oracle: **2957/2983 = 0.99128** overall (bar 0.98), zh 445/450 =
  0.98889, en 2512/2533 = 0.99171; confident positions 2449/2449.
- Speculative self-consistency: 2947/2958 = 0.99628 (≥ 0.98), lowest case 0.988.
- Peak memory 12.51 GB (whole-run max, same as the frozen calibration receipt), 1566 s.
- **GATE PASS** (`runs/dlite-profile/gate_run1.log`). The negative control is not rerun here:
  it is a control of the gate's rejection rule, unchanged source, already receipted at the
  calibration (`reference/control-receipt.log`, CONTROL PASS); this task changed no source, so
  the faithful arm alone establishes the gate for this checkout.

## Recipe outcomes (TASK recipe_ids)

- `ceiling-estimates-expire-when-the-tip-moves` — **HELD**. Applied as the discipline for this
  report: every share above is tagged to tip `3d57cb30` and the removable-term estimates are
  recorded as local arithmetic on that tip (the recipes under `runs/dlite-profile/recipes/`
  carry the expiry note), not as dispositions. Nothing was skipped or closed on these numbers;
  they only rank the campaign's already-registered directions.

## Environment note (recorded ambiguity)

- The dispatch environment names `ENGINETAILOR_MODEL_DIR` (target) and
  `ENGINETAILOR_DSPARK_DRAFT_DIR` (draft); both were set to the pinned local snapshots
  (`models/Qwen3.5-4B-851bf6e`, `models/Qwen3.5-4B-DLite-bf98d74`) and the gate's identity
  check pinned them (config sha256 verified by `contract.model_identity`).
- `python -m enginetailor.smoke` (the generic CPU gate) **cannot pass in this dispatch
  environment**: it imports every module including CUDA-only ones (`torch` is absent from the
  immutable `clef-m4-env`), so `enginetailor.runtime`, `enginetailor.sequence`,
  `enginetailor.substrate`, `enginetailor.serve_openai` and `backends/*` fail on
  `ModuleNotFoundError: No module named 'torch'`. This is a property of the Metal-only venv,
  not a source break; the target-family smoke `python -m
  enginetailor.models.qwen35_dlite.smoke` **PASSES**, and no source was edited (change_class
  `measurement`), so the structural guarantee the generic smoke provides is trivially
  satisfied at the dispatch commit. Recorded here rather than papered over.
- The second registered lock path `~/.cache/enginetailor/metal-measure.lock` is not writable
  by this worker shell (macOS denies open-for-write on that path even with the file
  mode 0644 and owned by the user; TCC/provenance-annotated). All model processes took the
  primary `/tmp/enginetailor-metal.lock`, which serializes every model process on this host
  one-at-a-time — the mutual-exclusion the locks exist to provide. Flagged for the manager to
  repair the cache-path permission before the next dispatch.

## Deliverables

- `runs/dlite-profile/decode_profile.json` — per-round section attribution, both cells, raw rounds.
- `runs/dlite-profile/rollback_profile.json` — restore-vs-re-run decomposition, both cells.
- `runs/dlite-profile/gate_run1.log` — GATE PASS receipt.
- `runs/dlite-profile/recipes/dlite-rollback-rerun-dominates.md`,
  `runs/dlite-profile/recipes/dlite-verify-and-draft-head-attribution.md` — transferable
  mechanisms with supporting evidence (hypotheses, local measurements; independent acceptance
  is the future directions' gates).
- Harnesses: `runs/dlite-profile/profile_decode.py`, `runs/dlite-profile/profile_rollback.py`
  (untracked by design; `runs/**` is orchestrator-owned).

No source, test, recipe (tracked) or oracle file was modified; the task branch retains the
dispatch HEAD. Verdict **STOP**: the bounded task delivered its attribution SLA and ranks the
levers; it admits nothing (the win bar for this task is the read-only SLA, met as measured —
sections sum to 99.35 % / 100.11 % of the median round wall with ≥ 5 rounds per cell, GATE
PASS unchanged). What would reopen it: none needed — the ranked levers are already registered
as campaign directions 2-4; the natural next measurement is the projection-fraction split
inside the verify section (GEMM vs GDN recurrence vs attention) once direction 2 lands, per
the ceiling-expiry recipe.

TASK-DONE dlite-profile
