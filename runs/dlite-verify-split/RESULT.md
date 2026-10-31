---
slug: dlite-verify-split
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: weighted_request_ms
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: qwen35-dlite-m4
gate_module: enginetailor.models.qwen35_dlite.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;mlx-padded-batch-retains-m1-projection-reduction=HELD
direction_id: dlite-batched-verify-projections
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Read-only attribution SLA met at the post-rollback-removal tip: per-round sections sum to 99.98/100.01% on documents-2K/agent-8K, and the 8-row verify section splits into projection GEMMs ~56-59% of verify, GDN recurrence ~21-22%, full-attention proper ~8-12% and the lm_head GEMV ~11%; the task's win bar is an attribution SLA (no admission), so the terminal verdict is STOP with the SLA met and the padded-batch lane's precondition confirmed.
direction_evidence: RESULT.md,runs/dlite-verify-split/verify_split_profile.json,runs/dlite-verify-split/gate/gate_run1.log
direction_reopen_trigger:
summary: At tip 24addb7a (=3e26038e engine.py, GATE PASS 0.99128/zh 0.98889, self 2917/2917), the 8-row verify is 84.2/86.7% of the median decode round and splits into proj-GEMM ~47-50% of the round, GDN recurrence ~18%, attention proper ~7-11%, lm_head ~9-10%; state select is 0.2% and the rollback re-run is gone.
---

# dlite-verify-split: verify-section cost split at the post-rollback-removal tip

Measurement-only task (change_class `candidate` per contract, integration `archive_only`,
**no new source**): the only source change is the already-verified `3e26038e` engine.py
change, cherry-picked onto the dispatch base `2e4aa7b4` as new commit
**`24addb7acd85ad45481ce7ec94203aa6b97c363c`** on `task/dlite-verify-split` (HEAD attached,
`git diff 3e26038e 24addb7a -- enginetailor/models/qwen35_dlite/engine.py` is empty). No
admission claim is made. All model processes ran one at a time under
`python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock
~/.cache/enginetailor/metal-measure.lock` (both locks writable this dispatch).

## Stages and receipts (all bound to candidate 24addb7a vs dispatch base 2e4aa7b4)

1. **Apply** (17:0xZ): `git cherry-pick 3e26038e` → `24addb7a`, tracked tree clean, branch
   attached. The shared-`.git` provenance error first seen by earlier workers still prints
   (`packed-refs.lock: Operation not permitted`) but is non-blocking; commit and all git
   operations succeeded. Recorded as before.
2. **Smoke**: generic `python -m enginetailor.smoke` cannot pass in this Metal-only venv
   (torch absent — the known property of `clef-m4-env`, recorded in runs/dlite-profile);
   the target-family smoke `python -m enginetailor.models.qwen35_dlite.smoke` **PASSES**
   before and after every stage.
3. **Attribution harness**: `runs/dlite-verify-split/profile_decode.py` (the
   runs/dlite-profile harness adapted to the new round structure: the rollback re-run is
   gone, `_rollback` is the per-row state select; the verify forward additionally split
   into sub-stages). Smoke-validated before the full run.
4. **Measure** (17:18–17:22Z): both cells, one process, weights resident, MX cache limit
   1 GiB, under both Metal locks → `runs/dlite-verify-split/verify_split_profile.json`.
   80 sectioned + 12 split rounds on documents-2048; 67 + 12 on agent-8192 (≥ 5 required
   per cell). Host condition: thermal level 0, swap 1.7–1.8 GB flat, disk free 55 GB,
   load ~2.4 — no stop guard approached.
5. **Gate** (17:27–17:51Z): registered `python -m enginetailor.models.qwen35_dlite.gate_final`
   → `runs/dlite-verify-split/gate/gate_run1.log`: **GATE PASS**, teacher-forced
   2957/2983 = **0.99128** (zh 445/450 = 0.98889, en 2512/2533 = 0.99171, confident
   2449/2449), speculative self-consistency **2917/2917 = 1.0**, peak 12.75 GB, 1404 s,
   source_commit `24addb7a`. The counts are identical to the `3e26038e` receipts
   (dlite-rollback-apply gate), as expected for a byte-identical engine.

## Method

Three passes per case in one process (weights resident), production order
(`engine.py:276-299`):

- **A. production pass** — untouched `Engine.generate()` for the reference decode wall,
  rounds and acceptance.
- **B. sectioned pass** — the same round structure with an `mx.eval` boundary after each
  section (draft / verify / accept / state-select), each section perf-counter-bounded.
  Sections: draft block (first half of `Draft.propose`), sequential head (7 serial steps,
  `engine.py:80-98`), 8-row verify (`Target.forward`), acceptance read, state select
  (`_rollback`, `engine.py:288-293`).
- **C. verify-split pass** — the verify forward re-executed with an `mx.eval` boundary
  after each sub-stage: per FA layer {q/k/v/gate projections} and {attention proper};
  per GDN layer {in_proj_qkv/z/b/a projections} and {conv + recurrence + gated norm +
  out_proj}; per layer {MLP}; plus the final norm + lm_head. **The split forward's logits
  are bitwise-equal to `Target.forward`'s own** at the same cache state (validated on 4
  consecutive production rounds per case; the split pass advances the real cache
  identically, so subsequent rounds continue correctly).

Two instrumentation effects are measured and corrected for (the honest-read obligation):

1. **Eval-boundary overhead**: an instrumentation control (same arithmetic, same boundary
   count, no timing split) vs the plain `Target.forward` at the same mid-decode cache
   state gives +51.9 ms (documents-2K) / +55.0 ms (agent-8K) on a ~101/106 ms plain
   forward — the ~192 extra sync boundaries cost ≈50 % of the forward. The split pass's
   raw walls (152.4/161.8 ms median) carry exactly this inflation (the control reproduces
   153.3/161.1 ms).
2. **Position drift**: the verify wall grows ~0.9–1.1 ms/round with KV length (documents-2K:
   102 ms at round 0 → 160 ms at round 79; agent-8K: 108 → 165 ms over 67 rounds). The
   split rounds sit at round-start positions; the sectioned pass covers the whole decode.

Therefore the **sub-stage shares** (ratios — robust to both effects, stable across cells
and anchors) are the primary deliverable; absolute sub-stage milliseconds are reported
against two anchors (round-start plain forward; full-run sectioned median).

## Headline 1: per-round sections (median over rounds; SLA met)

| Section (production order) | documents-2K ms | share | agent-8K ms | share |
|---|---:|---:|---:|---:|
| draft block (5 layers) | 11.7 | 7.43 % | 11.5 | 6.28 % |
| sequential head (7 serial steps) | 12.8 | 8.09 % | 12.6 | 6.87 % |
| 8-row target verification | 132.8 | 84.21 % | 158.8 | 86.70 % |
| acceptance read | 0.007 | 0.00 % | 0.004 | 0.00 % |
| state select (`_rollback`) | 0.383 | 0.24 % | 0.279 | 0.15 % |
| host gap | 0.027 | 0.02 % | 0.0 | 0.00 % |
| **round wall (median)** | **157.7** | **99.98 %** | **183.1** | **100.01 %** |

Section sums land at **99.98 % and 100.01 %** of the measured median round wall — inside
the 100 ± 5 % attribution SLA, with 80 and 67 rounds (≥ 5 required). Round-wall spread:
documents-2K [127.4, 186.9] ms; agent-8K [133.4, 275.7] ms. Verify spread: [101.1, 159.9] /
[107.8, 175.9] ms. State-select spread over rolled rounds (78/80 and 63/67 — partial
acceptance remains the common case): [0.22, 1.47] / [0.23, 1.41] ms, median 0.42/0.31 ms.

**The old rollback section is gone.** At tip 3d57cb30 the rollback (restore + trim +
kept-rows re-run) was 78.8/82.0 ms and 38.3/38.5 % of the round; at this tip the entire
post-acceptance cost is the O(kept) state select at **0.2–0.4 ms (0.15–0.24 % of the
round)** — a ~200× reduction of that section, confirming the admitted −19.47 % request
gain from the mechanism side. Acceptance is unchanged in character: mean kept tokens
2.05/2.49 sectioned, 2.77/4.63 production (documents-2K/agent-8K; the agent cell EOS'd
at 125 tokens).

## Headline 2: the verify section split (the task's question)

Sub-stage shares of the verify wall (medians over 12 split rounds per cell; shares are
robust to instrumentation, see Method):

| Verify sub-stage | documents-2K share | agent-8K share |
|---|---:|---:|
| FA q/k/v/gate projections (4 layers) | 3.9 % | 4.7 % |
| **FA attention proper (SDPA over KV)** | **7.9 %** | **12.1 %** |
| GDN in_proj_qkv/z/b/a (24 layers) | 18.7 % | 14.8 % |
| **GDN recurrence (conv + kernel + norm + out_proj)** | **21.8 %** | **20.9 %** |
| MLP gate/up/down (32 layers) | 36.2 % | 36.8 % |
| final norm + lm_head GEMV | 11.5 % | 10.7 % |

Grouped as the task asks (projection GEMM / GDN recurrence / attention proper), with
absolute milliseconds at both anchors:

| Grouping | doc-2K (round-start anchor 101.4 ms) | doc-2K (full-run anchor 132.8 ms) | ag-8K (round-start 106.1 ms) | ag-8K (full-run 158.8 ms) |
|---|---:|---:|---:|---:|
| projection GEMMs (fa_proj+gdn_proj+MLP) | 59.6 ms / 58.8 % | 78.1 ms / 58.8 % | 59.7 ms / 56.3 % | 89.4 ms / 56.3 % |
| GDN recurrence | 22.1 ms / 21.8 % | 29.0 ms / 21.8 % | 22.2 ms / 20.9 % | 33.2 ms / 20.9 % |
| attention proper | 8.0 ms / 7.9 % | 10.5 ms / 7.9 % | 13.7 ms / 12.9 % | 19.2 ms / 12.1 % |
| lm_head | 11.6 ms / 11.5 % | 15.2 ms / 11.5 % | 11.3 ms / 10.7 % | 16.9 ms / 10.7 % |

As shares of the **whole round**: projection GEMMs ≈ **47–50 %**, GDN recurrence ≈
**18.1–18.4 %**, attention proper ≈ **6.7–10.5 %**, lm_head ≈ **9.3–9.6 %** (on top of
draft 13.2–14.5 % and state select 0.2 %).

Raw split-round spreads (12 rounds/cell, ms): doc-2K fa_proj [5.7, 6.3], fa_attn
[11.7, 19.2], gdn_proj [19.9, 33.0], gdn_rec [30.3, 38.7], mlp [52.4, 64.8], head
[17.2, 18.6]; ag-8K fa_proj [5.9, 8.6], fa_attn [17.3, 30.2], gdn_proj [20.8, 26.8],
gdn_rec [30.9, 36.3], mlp [56.9, 60.7], head [17.1, 18.2].

**Weight-traffic cross-check** (local arithmetic on the pinned config, hidden 2560,
intermediate 9216, 32 layers = 24 GDN + 4 FA, vocab 248320): one verify pass reads
≈6.85 GB of projection/MLP BF16 weights plus 1.27 GB of lm_head. The measured
proj+MLP sub-stage implies 115 GB/s effective at the round-start anchor (88 GB/s at the
full-run anchor) and the head 109–112 GB/s (84–75 GB/s) — i.e. both run at a large
fraction of this chip's practical BF16 streaming rate already, so the recoverable term is
GEMM efficiency at M=8 (tile shape, launch count, per-row GEMV folding), not bandwidth
headroom. This is exactly the regime the padded-batch lane addresses.

## The three largest removable terms (ranked, at this tip)

1. **Verify projection GEMMs — ~56–59 % of the verify wall, ≈47–50 % of the whole round.**
   M=8 GEMMs over 6.85 GB of shared weights per pass. Mechanism for the campaign's
   registered direction `dlite-batched-verify-projections`: the MiniCPM5 DSpark evidence
   (`mlx-padded-batch-retains-m1-projection-reduction`) showed a width-8 consumer issuing
   per-row M1 GEMVs was 67.85 % slower than the padded-batch lane on this same chip.
   **The lane's headroom citation still stands at the new tip**: the verify forward is a
   width-8 consumer of exactly that class, and the proj-GEMM share is now measured (not
   inferred) at ~47–50 % of the round — larger in round-share terms than the profile's old
   "~50 % verify with unknown GEMM fraction" caveat allowed. Standing caveat unchanged:
   the exact gain must be re-gated at these shapes (32 layers, 24 GDN + 4 FA, hidden
   2560, intermediate 9216 — same hidden size as MiniCPM5 but a different layer mix).
2. **GDN recurrence — ~21 % of verify, ≈18 % of the round (~22–33 ms).** The per-layer
   chain (conv1d, normalize_qk, the token-sequential `gated_delta_kernel`, gated RMSNorm,
   out_proj) is launch- and small-op-heavy across 24 layers at T=8; the recurrence kernel
   itself is not bandwidth-bound (its operand traffic is KBs). A fusion/launch-count lever
   (fewer boundaries per GDN layer, or a fused conv+normalize+recurrence step) attacks
   this without touching the kernel arithmetic.
3. **Sequential head + lm_head — together ≈17–20 % of the round.** The 7-step RNN head
   (12.6–12.8 ms, 7 × a [248320, 320] output GEMV over the 0.6B draft) and the target's
   own lm_head GEMV (11–17 ms, 1.27 GB read per verify pass). Both are large-vocabulary
   weight-streaming reads; a quantized or fused head attacks the draft side, and the
   verify lm_head could reuse a narrower-logits trick only with a correctness story (out
   of scope here).

Not removable / already negligible at this tip: **state select 0.15–0.24 %** (the old
38 % rollback section is dead), acceptance read 0.00 %, host gaps ≤ 0.02 % — the round is
GPU-bound end to end. Attention proper (7.9–12.1 % of verify) grows with context and
would eventually matter at 32K, but is third-order at these cells.

## Does the padded-batch lane's headroom citation still stand?

**Yes, with its standing caveat.** The citation needed (a) the verify section to still
dominate the round after the rollback removal — it does, more so (84.2/86.7 % vs the old
49.5/50.5 %, because the round shrank by the re-run); (b) the GEMM fraction of that
section to be large — now measured at ~56–59 %; (c) the consumer shape to match the
recipe's precondition — M=8 over shared projections, same class as the MiniCPM5 width-8
consumer the 67.85 % gain was measured on. The exact projection-layer mix differs
(24 GDN in_proj sets + 4 FA q/k/v sets + 32 MLPs vs MiniCPM5's 42 layers), so the
recipe's own risk note (re-gate at these shapes) remains the binding condition for any
implementation task. Local arithmetic ceiling (not a measurement of a change): removing
the proj-GEMM inefficiency entirely would bound the round at ~157.7 → ~79–99 ms
(documents-2K) — but per `ceiling-estimates-expire-when-the-tip-moves` this is a ranking
number only, not a claim.

## Decision-protocol record

- **MEMORY**: recipes INDEX + EXPERIENCE read for the speculative/GDN op-class. The two
  TASK recipe_ids judged: `ceiling-estimates-expire-when-the-tip-moves` = **HELD** (the
  old 49.50/50.45 % verify share was indeed dead at the new round structure; this task's
  fresh numbers replace them, and every ceiling here is again tagged to tip `24addb7a`);
  `mlx-padded-batch-retains-m1-projection-reduction` = **HELD** (its precondition — a
  width-8 consumer of shared projections whose per-row GEMV pattern is the cost — is
  confirmed by the measured ~56–59 % proj-GEMM share; no padded-batch or
  physical-bandwidth claim is made from this side).
- **EVIDENCE**: measurement task, no speedup coded. Skills read:
  `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md`,
  `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md` (the
  eval-boundary/one-eval-per-unit rule motivated the boundary-overhead control and the
  share-based reporting). No Neural Engine work → apple-ane not applicable. Metal
  KernelWiki queries (`mwiki query 'speculative decoding verify batched projection GEMM
  recurrence attribution'`, `'GEMM GEMV split-K MoE gather'`): pages `mlx-serving`,
  `llamacpp-serving`, `gemm-moe`, `msl-matrix` — `mlx-serving`/`llamacpp-serving`
  corroborate that speculative-decoding evidence must be whole-request with rollback
  semantics intact (this harness preserves them; the split pass is bitwise-validated);
  `gemm-moe`/`msl-matrix` shaped the proj-GEMM reading (shape-related candidates, no
  portable thresholds). No page changed the lever ranking. Top wall share (the "top
  kernel" for this report): the verify-forward GEMM chain at 84.2/86.7 % of the round,
  internally proj-GEMM-dominated.
- **HYPOTHESIS**: (1) the sectioned harness reproduces the new round structure within the
  100 ± 5 % SLA — confirmed (99.98/100.01 %); (2) the verify split is projection-dominated
  and the padded-batch precondition survives the tip move — confirmed (~56–59 % proj-GEMM
  share, both cells, both anchors).
- **TRY/JUDGE**: apply → smoke → harness (bitwise-validated) → measure → gate → RESULT.
  JUDGE = **STOP** (a completed diagnostic with no admission claim; the SLA is met).

## Why STOP

The task's win bar is the read-only attribution SLA (no admission, no new source beyond
the applied candidate): per-round eval-bounded shares summing to 100 ± 5 % of measured
decode time with ≥ 5 rounds per cell on documents-2K and agent-8K — **met** (99.98 %
and 100.01 %, 80 and 67 rounds, plus 12 split rounds each), with the verify section
internally split as required, and **GATE PASS on the committed candidate**. No source
beyond `3e26038e` was written, so there is nothing to admit: the terminal verdict is
STOP with the diagnostic delivered. What would "reopen" it is not evidence but a new
task: an implementation of the padded-batch/fused-projection lane on the verify path
(the campaign's registered direction `dlite-batched-verify-projections`), whose entry
condition — the measured proj-GEMM share and the surviving recipe precondition — this
task just established.

## Environment notes

- `ENGINETAILOR_MODEL_DIR` = the pinned local snapshot
  `models/Qwen3.5-4B-851bf6e`; draft = `models/Qwen3.5-4B-DLite-bf98d74` (the gate's
  identity check pinned both; config sha256 verified by `contract.model_identity`).
- Generic `python -m enginetailor.smoke` cannot pass in this Metal-only venv (torch
  absent; 109 CUDA-only import failures, all `ModuleNotFoundError: No module named
  'torch'` — same property recorded by runs/dlite-profile and dlite-rollback-apply). The
  target-family smoke `python -m enginetailor.models.qwen35_dlite.smoke` PASSES and was
  run before and after every stage. No source was edited beyond the single cherry-pick.
- The harness script lives at `runs/dlite-verify-split/profile_decode.py` (untracked,
  orchestrator-owned artifact per the delivery boundary); the transferable mechanism is
  recorded under `runs/dlite-verify-split/recipes/dlite-verify-section-split.md`.
- The shared-`.git` provenance-deny (`packed-refs.lock: Operation not permitted`) prints
  on git operations but blocks nothing; flagged for the manager as before.
- Host condition during collection: thermal level 0, swap 1.7–1.8 GB used and flat,
  disk free 55 GB, load ~2.4. Peak memory 12.75 GB (gate receipt), under the guard.
- All numbers above are bound to candidate `24addb7a` (= `3e26038e` engine.py) vs
  dispatch base `2e4aa7b4` from this single session; the only cross-referenced external
  numbers are the archived dlite-profile (old-tip shares, explicitly dead) and the
  dlite-rollback-apply admission bench (candidate case latencies used only to identify
  the measured cells), both cited as such.

## Deliverables

- `runs/dlite-verify-split/profile_decode.py` — the sectioned + verify-split harness
  (bitwise-validated against `Target.forward`).
- `runs/dlite-verify-split/verify_split_profile.json` — raw rounds, sub-stage walls,
  boundary-overhead controls, both cells.
- `runs/dlite-verify-split/gate/gate_run1.log` — GATE PASS receipt on `24addb7a`.
- `runs/dlite-verify-split/recipes/dlite-verify-section-split.md` — the transferable
  mechanism (hypothesis + local measurement; independent acceptance is the future
  direction's gate).
- `runs/dlite-verify-split/smoke_profile.json` / `smoke_profile.log` — harness
  smoke-validation receipts.

TASK-DONE dlite-verify-split
