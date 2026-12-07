---
slug: qwen4-apxinf-parity-fix
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: apxinf_ref_port_greedy_parity_tokens
metric_before: 1
metric_after: 1
metric_direction: higher
metric_level: L2
cell: null
gate_module: enginetailor.models.qwen4.gate_apxinf
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
recipe_outcomes: cross-backend-norm-rope-cast-parity=HELD;resolve-the-call-site-before-the-kernel-whitelist=HELD;exact-fusion-copies-the-stock-reduction-order=HELD;teacher-forced-tokens-do-not-freeze-stage-conditioning=HELD;mlx-explicit-state-compile-boundaries=HELD
direction_id: qwen4-apxinf-migrate
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Five arithmetic defects were localized and fixed by per-block intermediate comparison on an 8-token prompt, taking blocks 0-3 of the 40-layer stack to bit-exact trailing-mixer parity, but the first four blocks' exactness does not propagate: block 4's every part is bit-exact on a recorded input while its trailing-mixer capture still differs by 7.42e-2, and end-to-end free-running greedy parity at e1k is unchanged at 1 of 128, so the port is unfinished and the residual divergence is a carried-state or residual-composition seam rather than any op's arithmetic.
direction_evidence: RESULT.md,runs/qwen4-apxinf-parity-fix/evidence/block_sink_table.json,runs/qwen4-apxinf-parity-fix/evidence/ref_trace.json,runs/qwen4-apxinf-parity-fix/evidence/ref_block_inputs.json
direction_reopen_trigger: Re-dispatch with (1) a reference dump of the gated-delta recurrent state [1,32,128,128] and convolution state [1,3,8192] per token across an 8-token prefill, which the current instrument does not capture and which is the first candidate the evidence leaves open, and (2) a dump of the residual the reference's attention hyper-connection reads at each block, which the current per-block residual capture does not record: the family's per-block residual matches the reference through block 4 while the residual its hyper-connection reads differs by 8.79e-3 there, and the two candidate explanations for block 4's 7.42e-2 divergence cannot be separated without both. The five fixes in this task's commit 42e1ae27 must be carried forward; they are measured wins that took blocks 0-3 to bit-exact.
summary: Five arithmetic seams localized and fixed, taking blocks 0-3 to bit-exact per-block parity, but end-to-end free-running parity at e1k is still 1 of 128 with the residual divergence starting at block 4, so the port is parked rather than claimed.
---

# Qwen4-35B-A3B-FP8 reference decode path — localize and fix the residual parity divergence

## Outcome

**PARKED, not stopped.** Free-running greedy parity at e1k is still **1 of 128**
against the frozen capture, first mismatch at position 0. Per TASK.md §0.3 an
unfinished port must be reported `PARKED` so the direction stays dispatchable;
a `TESTED_STOP` here would terminally close `qwen4-apxinf-migrate`.

The independent gate passes on everything it can check:

```
GATE PASS: apxinf-qwen4 Stage-8 repo verified (branch=feat/metal-qwen4-native,
  commits_ahead=8, cleanliness=PASS, port_md=PRESENT, cargo_check=PASS)
CONTROL PASS: synthetic leak convicted (2 markers caught), faithful APXinf repo
  check PASS (branch=feat/metal-qwen4-native, commits_ahead=8, cleanliness=PASS)
```

`cargo check -p apxinf-model --features mlx` is green. The gate verifies
repository hygiene and compilation; it does **not** verify parity, so a GATE PASS
here is not a claim that the port works.

The task ran past its 150-minute hard-stop rule for a running 384/384 parity.
The rule's response is to stop and report exactly what was measured and what
diverges, which is what this document does.

## What was measured, and what it established

The instrument the previous task named as the only remaining step was built: a
**per-block intermediate trace on an 8-token prompt**. The reference's own
per-block residual, trailing-mixer capture and per-block parts are dumped; the
family's own trace is compared against them tensor by tensor. Eight tokens keeps
the dump to a few kilobytes and the comparison cheap, and the defects are
per-op seams that do not need a long context to appear.

On that prompt the first four blocks are now **bit-exact** — trailing-mixer
difference 0.0 at blocks 0, 1, 2 and 3. The first block whose capture differs is
**block 4**, at 7.42e-2.

### Five defects found and fixed

Each was measured against the reference's own intermediates, never inferred.

1. **Routed-expert route order.** Top-k must be selected in **descending**
   probability order and the eight weighted routes summed in that order. A
   composed `argpartition` selects the *same* experts with the *same* per-expert
   scores but leaves them ascending, so only the summation order differs —
   measured 1.95e-3 on the block output, a whole BF16 ULP on these values. A
   direct probe isolated this cleanly: same expert set, same per-expert scores,
   route sums differing by 1.95e-3, final output by 3.9e-3. Renormalization over
   the selected k also now runs in FP32 with one final rounding. After the fix
   the reference's indices and the family's indices match element for element
   and the block output is bit-exact.

2. **Rotary embedding rounding.** cos/sin stay FP32 and the rotation runs in
   FP32, rounded once when stored. Rounding cos/sin to the activation dtype
   first measured 3.1e-2 on the queries and 1.6e-2 on the keys; the FP32 form
   measures 0.0 on both.

3. **Query/key norm dtype.** The norm scale is FP32, so the fused norm promoted
   its result to FP32 and left the whole attention chain FP32 — visible directly
   in the trace as `attn.q_norm`/`attn.k_norm`/`attn.sdpa` carrying dtype F32
   where the reference carries BF16. Rounding the normalized value back to the
   activation dtype before the rotary embedding makes the queries, keys and
   attention output bit-exact.

4. **Attention mask.** The reference attends with **no mask** over a key/value
   view that already holds exactly this step's rows. A causal flag over a
   capacity-padded buffer measured 1.08 against the reference on identical
   queries, keys and values; `mask=None` over the live rows measures 0.0.

5. **Per-layer embedding convolution.** Each output row was read from a
   contiguous slice of the stacked tap windows, which reads window 0's last row
   and then the leading rows of the next few windows — a different convolution
   entirely, not a rounding seam. Reading each row at its own window's causal
   position makes the whole per-layer embedding block bit-exact: embeddings,
   keys, values, queries, gated values, normed values, convolution output and
   total all measure 0.0. This also retires the previous task's residual 0.011
   in that block, which was this defect.

### The residual defect, precisely

Every part of block 4, measured against a reference dump driven from the same
recorded residual, is **bit-exact**: the gated-delta projections, the depthwise
convolution, the normalized query/key/value, the recurrence output, the gated
norm, the output projection, the hyper-connection mix and injection, the routed
experts, and the residual the block writes. Its trailing-mixer capture still
differs by 7.42e-2, and end-to-end parity is unchanged at 1/128.

So the remaining divergence is **not** in any op's arithmetic on a given input.
It is in what a block carries between blocks, or in how the residual a block
receives is composed. Two candidates the evidence leaves open:

* the **gated-delta recurrent and convolution state** carried across the eight
  prefill tokens. A block dumped from a fresh cache reproduces the reference
  exactly; a warmed cache has not been isolated op by op.
* the **composition of the residual a block receives**. The reference's
  hyper-connection normalizes the residual *before* the previous block's pending
  write and returns the written residual as its passthrough. The family's
  per-block residual matches the reference at every block through block 4, but
  the residual its hyper-connection reads does not — 8.79e-3 at block 4 alone.
  Reordering the write to match measured **worse** (block 2's capture moved from
  0.0 to 1.80e-1), so the ordering is not simply inverted; the two candidates
  cannot be separated with the instrument as built.

## Parity measurement

```
window            : e1k
prompt tokens     : 1024
ttft              : 0.72s
decode            : 2.26s  tpot 17.818 ms
parity            : 1/128
first mismatch    : Some(0)
generated         : [220, 97852, 97622, 593, 220, 96025, 220, 18, 22, 220, ...]
reference         : [14569, 279, 2614, 20438, 13, 3054, 524, 884, 29611, 13, ...]
mlx active/peak   : 36.34 / 37.51 GiB
```

Free-running, not teacher-forced: each generated token is fed back, so a
recurrent-state divergence on the 30 gated-delta layers cannot be masked. No
teacher-forced pass is reported. e4k and e16k were not run — e1k diverges at
position 0, so the longer windows would not add information.

**The frozen baseline ruler was not recorded.** The task requires per-window
medians over at least five repeats at e1k/e4k/e16k. The run reached its time box
while localizing the residual divergence. The single-run numbers above are not a
ruler and must not be used as one for phases 8.2–8.4.

## Resource note

```
swap used 4694.38M before the final e1k probe
swap used 5829.06M at dispatch
```

Swap did not grow during this task, and the co-resident `apxinf serve` process
that invalidated the previous task on this target was absent. Residency is
healthy and measured: **36.20 GiB** after loading the whole checkpoint, inside
the 68 GB target and the 72 GB hard cap, with no BF16 expert copy and no
duplicate per-layer embedding table.

## Recipe outcomes

* **cross-backend-norm-rope-cast-parity — HELD.** This was the primary
  instrument and it did its job five times over. Comparing intermediates rather
  than final tokens found all five defects above; a final-token check would have
  reported a wrong but plausible model, and in the case of the per-layer
  embedding convolution would have reported a *structurally* different
  convolution as a 0.011 rounding seam.
* **resolve-the-call-site-before-the-kernel-whitelist — HELD.** The routed
  experts resolve at runtime to a shared-exponent 8-bit layout, and the attention
  path resolves to `mask=None` over a live-row view rather than a causal mask
  over a padded buffer. Reporting the requested representation would have been
  wrong by 0.02197 absolute; reporting a causal mask would have been wrong by
  1.08.
* **exact-fusion-copies-the-stock-reduction-order — HELD.** The route-order
  defect is exactly this recipe's subject: the same experts, the same per-expert
  scores, and a different reduction order, measured at 1.95e-3. Preserving the
  reference's descending order and its FP32 renormalization is what made the
  block bit-exact.
* **teacher-forced-tokens-do-not-freeze-stage-conditioning — HELD.** The
  comparison is free-running. No teacher-forced pass is reported.
* **mlx-explicit-state-compile-boundaries — HELD.** The 30 FP32 `[1,32,128,128]`
  recurrent states, 30 convolution states and the per-layer-embedding history
  are owned explicitly per request and released on reset. None of the five fixes
  touched the state layer.

## Skills and sources consulted

`enginetailor2apxinf` (and `references/metal.md`), `enginetailor-acceptance`,
`enginetailor-measurement-design`, `enginetailor-profiling`; on the target side
`skills/model-port-workflow/SKILL.md`, `doc/model-layer-architecture.md`,
`doc/adding-a-new-model.md`, `doc/mlx-backend.md`. The Metal KernelWiki was not
queried: this task's open questions were numerical rather than kernel-level, and
every defect was found by direct intermediate comparison. The reference
implementation's own sources were read directly for each fix — the fused router's
selection order, the fused attention preparation's rounding points, the
hyper-connection's write placement and the dilated convolution's tap layout.

Evidence: `runs/qwen4-apxinf-parity-fix/evidence/block_sink_table.json` (the
per-block localization table), `ref_trace.json` (the reference per-block trace),
`ref_block_inputs.json` (the reference's true per-block residuals),
`ref_attnfull3.json`, `ref_moe0.json`, `ref_gdn4.json`, `ref_hcinput4.json`,
`ref_hc4.json`.

TASK-DONE qwen4-apxinf-parity-fix
