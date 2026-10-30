---
slug: m1p-minicpm-int8-decode
verdict: FAIL
gate: FAIL
default_on: true
win_bar_met: false
strategic_merge: false
regressions: "gate_v2 error budget red on both FP32-oracle cells (rel-RMSE RMS 0.02879 / 0.02899 vs budget 0.02156 / 0.02116) although confident top-1 agreement is 1.0; registered bench produced 0 valid blocks (all 14 blocks void) and was stopped at the 110-minute wall cap with no verdict; semantic suite 1 regression (retrieve-en-summary lost the rubric-required follow-up)"
metric_name: decode_tpot_ms_documents_1024
metric_before: 37.75
metric_after: 23.79
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m1pro-ctx
gate_module: enginetailor.models.minicpm.gate_ane
precision: int8_g64
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=DID_NOT_HOLD
direction_id: m1p-minicpm-int8-decode
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: "On MiniCPM5-2B / M1 Pro, no int8_g64 role subset that moves a meaningful byte share clears gate_v2's frozen rel-RMSE budget at 1024/2048: BF16 0.01989/0.02034 passes, the smallest single role (output head) already measures 0.02173/0.02203, and the full lane 0.02879/0.02899, so the precision mechanism is falsified for this gate at group 64 / 8 bits."
direction_evidence: RESULT.md,runs/m1p-minicpm-int8-decode/gate/candidate-gate.txt,runs/m1p-minicpm-int8-decode/role-ladder.json,runs/m1p-minicpm-int8-decode/first-light.json
direction_reopen_trigger: "Reopen only with a gate-anchored path that changes the error budget rather than the role list: larger group (128) / higher effective precision for the sensitive roles, an error-feedback or mixed-precision (int8 MLP + BF16 head/attention) split re-priced against the same frozen anchors, or a re-anchored budget approved by the owner."
summary: "The M-scoped int8_g64 decode lane transfers mechanically (1.0 confident top-1, -37% 1K TPOT in first light, 2.39 GB packed) but fails MiniCPM5's frozen relative-RMSE budget for every role subset, so it is not admissible."
---

# MiniCPM5 M1 Pro — M-scoped int8_g64 decode lane

Declared precision: **int8_g64** (MLX affine, bits=8, group_size=64). Commit under test:
`cb2985a6` on `task/m1p-minicpm-int8-decode`, source-only change in
`enginetailor/models/minicpm/candidate.py`. The registered gate ran against that same
worktree content at HEAD `05e2b690` (receipt `source_commit`, clean diff = the commit).

## What was built (measured, not inferred)

`LocalSeams.install_int8(model)` quantizes every MLP projection (gate/up/down) to
`mx.quantize(w, group_size=64, bits=8, mode="affine")`, and, behind separate flags,
the attention q/k/v/o projections and the untied LM head. Dispatch is M-scoped: the
packed GEMV only when `tokens_per_forward <= 1`, BF16 above, so prefill stays
bit-exact. The int8 path is installed both in the compiled step body and as module
`__call__` overrides, because `LocalSeams(capacity=4096)` hands the 4K/8K cells to
native mlx_lm layers where the compiled body is not used.

Kill switches: `ENGINETAILOR_MINICPM_INT8=0` restores BF16 bit-exactly (unit-tested),
with role-level switches `..._INT8_ATTN=0` and `..._INT8_HEAD=0`.

Unit suite (5 tests, `runs/m1p-minicpm-int8-decode/unit/test_minicpm_candidate_int8.py`,
run from that path because `source_change_paths` admits only `candidate.py`): kill-switch
defaults, packing rejections, M-scoped dispatch and quantization landing, BF16 source
and parameter tree preserved, and `_prove_dispatch` rejecting a BF16-at-M=1 arm. All pass.
`python -m enginetailor.smoke` PASS before and after the change.

## Measured

### Decode realisation (microbench, `runs/.../scratch/gemv_realisation.py`)

| role | BF16 → int8 GEMV | note |
|---|---|---|
| q/o | 0.95× | int8 is slower at this shape |
| k/v | 1.12× | |
| mlp gate/up | 1.27× | |
| down | 1.22× | |
| output head | 2.14× | largest realised win |
| byte ratio | 1.882× | weighted expected 1.13× |

W8 realises ~86% of its byte cut here, below the recipe's 85–103% band but inside it.

### First light (same process, sequential arms, documents-1024)

`runs/m1p-minicpm-int8-decode/first-light.json`: BF16 **37.75 ms/token** →
int8 **23.79 ms/token**, ratio **0.630** (−37.0%), packed payload
**2,389,770,240 bytes**. This is a point measurement, not an admitted paired result.

### Resident bytes (measured, bench arm readiness)

| arm | peak RSS |
|---|---|
| baseline BF16 | 2,941,599,744 B |
| candidate int8 lane | 5,364,678,656 B (+2.42 GB) |
| mlx_lm floor | 5,344,182,272 B |

The candidate retains the BF16 weights for the M>1 path by design; the +2.42 GB matches
the 2.39 GB packed payload to within accounting noise.

### Registered bench — no verdict

`python -m enginetailor.models.minicpm.bench_longctx run --out runs/.../bench --primary tpot --baseline-ref main`
ran 14/14 blocks **contaminated** (void; load average was 5.52 at start with 841 MB swap
free) and was stopped at the 110-minute wall cap while the mlx blocks were running, at
08:34:47Z against the 08:57:55Z deadline. No `BENCH ADMIT`/`NO ADMIT` line and no result
JSON exist; the console is preserved at
`runs/m1p-minicpm-int8-decode/bench-host/console.txt` and the host snapshots beside it.
The per-block TTFT sums (≈50.8 s/arm across six cells) are identical within noise
between arms, consistent with M-scoping leaving prefill alone, but contaminated blocks
support no admission claim. **Deviation:** TASK stage 3 could not be completed; the
bench cannot admit a candidate whose gate is already red, and contamination made any
verdict unreachable in the budget.

### Gate — FAIL (`runs/.../gate/candidate-gate.txt`)

Rule 1(a) confident top-1: **agreement 1.0**, 103 and 89 confident positions, zero
confident flips. Rule 1(b) gate_v2 relative-RMSE budget:

| case | RMS | budget | worst | worst budget | passed |
|---|---|---|---|---|---|
| documents-1024 | 0.028790 | 0.021558 | 0.07599 | 0.11640 | no |
| documents-2048 | 0.028990 | 0.021161 | 0.06757 | 0.13471 | no |

`GATE FAIL`; `public_passes_anchors: true`; corrupt negative control rejected;
realistic negatives rejected. `CONTROL PASS` (`runs/.../gate/negative-control.txt`).
The harness is therefore sound — the candidate, not the judge, is red.

### De-scope ladder (`runs/.../role-ladder.json`, same gate, candidate rows only)

| roles quantized | RMS 1024 | RMS 2048 | vs budgets 0.02156 / 0.02116 |
|---|---|---|---|
| none (BF16 control) | 0.01989 | 0.02034 | pass |
| head only | 0.02173 | 0.02203 | fail |
| down only | 0.02182 | 0.02282 | fail |
| gate_up only | 0.02302 | 0.02194 | fail |
| attn only | 0.02503 | 0.02259 | fail |
| head + down | 0.02351 | 0.02435 | fail |
| head + MLP | 0.02509 | 0.02750 | fail |
| MLP only (separate gate run) | 0.02357 | 0.02616 | fail |
| MLP + head (separate gate run) | 0.02509 | 0.02750 | fail |
| full lane | 0.02879 | 0.02899 | fail |

The smallest role that carries a real byte share (the untied 130560×2048 output head)
already exceeds the budget; no de-scope step in TASK.md's ladder can produce a pass, so
the ordered de-scope (drop the tied table, then attention) was executed as a full
ladder rather than a single step.

### Semantic review (16-case control-plane suite, `runs/.../semantic/`)

14 identical, 1 equivalent, **1 regression**:

- `history-en-plan` — equivalent; whitespace only, destination
  `/workspace/atlas/docs/cache.md` and the offline step preserved.
- `retrieve-en-summary` — **regression**. Original third bullet: "Restored backup at
  10:12, search resumed, and validation is next." Candidate: "Restored backup at 10:12,
  search resumed at 10:15." Symptom, cause and recovery are preserved and nothing is
  contradicted, but the rubric-required follow-up (validate the index count before
  switching configurations) is dropped. Both arms also omit "no files were deleted",
  a shared omission and not an optimization regression.

Per the review policy a lost required answer element fails; the complete-answer review
therefore does not pass, independently of the numeric gate.

## Inferred (clearly separated)

- The 1K speedup should shrink with context: weights are a fixed per-token byte cost and
  KV grows with context, so at 8K the lane's best case is roughly the Qwen3 analogue
  (−13% suite TPOT). This was never admitted — the bench voided.
- The int8 error is dominated by the output head and the MLP, not attention: the head-only
  row already exceeds the budget while attention-only is the largest attention row.
  Consistent with a real-quantization RMS floor rather than an outlier: worst-position
  error stays inside budget while RMS does not — a broad, small bias.
- Group 64 / 8 bits leaves no headroom under this gate on this model; a coarser group
  would be worse, not better, so the reopen path must change the error budget (mixed
  precision leaving the head and MLP in BF16 leaves too few bytes to matter).

## VERDICT docstrings

- `LocalSeams.install_int8` (candidate.py): **FAIL for admission, WIN as a mechanism.**
  M-scoped int8_g64 dispatch is correct and fast (bit-exact BF16 prefill, −37% 1K TPOT,
  1.0 confident top-1) but the full lane's rel-RMSE 0.02879/0.02899 exceeds
  0.02156/0.02116, and every proper role subset fails too. Default-ON is kept in the
  committed source so the registered gate command reproduces GATE FAIL on this commit;
  it must not be merged to main. Rollback: `ENGINETAILOR_MINICPM_INT8=0`.
- MLP-only variant: **FAIL** (0.02357/0.02616).
- MLP+head variant: **FAIL** (0.02509/0.02750).
- Attention-only variant: **FAIL** (0.02503/0.02259).
- Head-only variant: **FAIL** (0.02173/0.02203).

## Concrete recommendation

Do not ship weight-only W8 for MiniCPM5 decode at this gate on this chip. The byte
cut is real (1.88×, 86% realised) and so is the speed (−37% at 1K), but the frozen
FP32-oracle error budget rejects every role subset — this is a precision-quality
result, not a performance or implementation result. A future lane should either keep
the head and MLP in BF16 and accept a much smaller byte win (measured here as still
over budget), or bring a re-anchored budget / a different quantizer (e.g. group 128
with error feedback, or a mixed-precision scheme with per-role error budgets) as a
new, separately dispatched direction.

TASK-DONE m1p-minicpm-int8-decode
