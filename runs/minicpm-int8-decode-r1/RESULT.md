---
slug: minicpm-int8-decode-r1
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none (registered TTFT guard no_cell_regression=true; largest per-cell TTFT shift -0.48% at documents-1024, inside the 1% MAX_CELL_SLOWDOWN allowance)
metric_name: equal_cell_tpot_ms_sum
metric_before: 331.662
metric_after: 323.144
metric_direction: lower
sla_target:
metric_level: L2
cell: 2
gate_module: enginetailor.models.minicpm.gate_ane
precision: int8_g64
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD
direction_id: minicpm-int8-decode
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The 36-layer M-scoped int8_g64 gate-projection lane is a stable paired TPOT win on the registered six-cell bench (10/10 uncontaminated blocks, HL +2.63%, one-sided exact Wilcoxon p=0.00098, TTFT guard clean) and the same tip passes gate_ane GATE PASS + CONTROL PASS and both complete-answer reviews, so the lane is admitted default-ON.
direction_evidence: RESULT.md,runs/minicpm-int8-decode-r1/bench/bench-longctx.json,runs/minicpm-int8-decode-r1/gate-tip.log,runs/minicpm-int8-decode-r1/gate-tip-control.log,runs/minicpm-int8-decode-r1/semantic/pairs.json,runs/minicpm-int8-decode-r1/six-originals-candidate.json,runs/minicpm-int8-decode-r1/six-originals-review.json
direction_reopen_trigger:
summary: The int8_g64 decode lane earned its admission verdict (-2.57% equal-cell TPOT sum, p=0.00098) and is integrated default-ON with the bit-exact BF16 rollback.
---

# MiniCPM5 int8_g64 decode lane — r1 admission

## What this task was

Recovery, not redesign. r0 (`task/minicpm-int8-decode`, tip `987e76bf`) built and
gate-qualified the lane, then its registered bench was SIGTERMed by the r0
session's inherited 90-minute Bash cap during MLX-floor block 3 of 3 after all
10 main blocks had completed uncontaminated; `bench_longctx` writes its report
only at process end, so no verdict existed. This r1 redrew that bench in full in
one invocation, completed the admission stages on its own tip, and applied the
campaign admission policy.

Tip measured by the bench: `987e76bf` (lane opt-in via `ENGINETAILOR_MINICPM_INT8=1`,
`dirty:false`). Final tip: **`02395733c68fa24fb74c4f7fb4e1a91379a3a3cc`** (default-ON
integration, one-line default resolution plus docstrings). See "Tip vs bench
evidence" below for the exact binding.

## EVIDENCE — registered bench (measured)

Command (one foreground invocation, both Metal locks held by the ancestor):

```
env ENGINETAILOR_MINICPM_INT8=1 python -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock -- \
  python -m enginetailor.models.minicpm.bench_longctx run \
  --out runs/minicpm-int8-decode-r1/bench --primary tpot --baseline-ref main
```

Registered defaults kept: `--blocks 10 --max-blocks 14 --mlx-blocks 3`. Result:
**BENCH ADMIT**, `valid_blocks 10/10`, `contaminated false`, `contended false`,
`tokens_ok true` (every arm produced 128 tokens and reproduced its warmup).
Baseline arm source `4661f92c` (main), candidate arm source `987e76bf`, one
engine resident at a time.

Paired verdict (ABBA/BAAB blocks, rank_stats timing_verdict):

| metric | HL workload gain | p (one-sided exact Wilcoxon) | guard |
|---|---|---|---|
| **TPOT (primary)** | **+2.628%** faster | **p_faster = 0.0009766** (2^-10) | no_cell_regression = true |
| TTFT (guard) | -0.171% (candidate slightly slower) | p_slower = 0.0967 | no_cell_regression = true |

Per-cell medians (10 blocks, ms):

| cell | TTFT base | TTFT cand | TTFT Δ | TPOT base | TPOT cand | TPOT Δ | TPOT cell p_faster |
|---|---|---|---|---|---|---|---|
| documents-1024 | 1274.92 | 1281.99 | -0.48% | 50.755 | 46.460 | **+9.40%** | 0.00098 |
| documents-2048 | 2706.13 | 2719.82 | -0.40% | 51.770 | 47.310 | **+9.48%** | 0.00098 |
| documents-4096 | 6012.69 | 6013.43 | -0.01% | 56.149 | 56.152 | -0.05% | 0.722 |
| documents-8192 | 14155.92 | 14199.25 | -0.35% | 58.734 | 58.625 | +0.33% | 0.216 |
| agent-4096 | 6057.27 | 6060.42 | +0.06% | 55.715 | 55.920 | -0.23% | 0.947 |
| agent-8192 | 14186.01 | 14207.34 | -0.19% | 58.539 | 58.677 | -0.19% | 0.947 |

Equal-cell sums (all six cells weighted 1): **TPOT 331.662 → 323.144 ms
(-2.57%)**, TTFT 44392.96 → 44482.25 ms (+0.20%, inside the guard's 1%
per-cell allowance; the two short cells' TTFT shifts are statistically
resolvable at -0.48%/-0.40% but far below the registered regression threshold).
The gain is the expected bandwidth effect: 424.7 MB less weight read per decode
token at the two cells where decode is purely weight-bound; at 4K/8K decode is
no longer weight-bound and the change is inside noise.

Per-cell candidate/MLX floor ratio (reported, never an admission bar):

| cell | TPOT ratio | TTFT ratio |
|---|---|---|
| documents-1024 | 0.933 | 0.982 |
| documents-2048 | 0.939 | 1.016 |
| documents-4096 | 1.085 | 1.019 |
| documents-8192 | 1.083 | 1.047 |
| agent-4096 | 1.082 | 1.038 |
| agent-8192 | 1.080 | 1.050 |

## EVIDENCE — gate (measured, final tip, lane default-ON, no env override)

`python -m enginetailor.models.minicpm.gate_ane --variant=candidate` →
**GATE PASS** at `02395733`, agreement **1.0** (103/89 confident positions),
documents-1024 rms 0.021167 / worst 0.056196 against 0.021558 / 0.116396,
documents-2048 rms 0.019845 / worst 0.041732 against 0.021161 / 0.134706.
`--negative-control` → **CONTROL PASS** (corrupt rejected, realistic negatives
rejected, public passes anchors). Identical numbers were obtained at `987e76bf`
with the explicit opt-in. (The four 4K/8K cells have no FP32 oracle by the
owner's 12 GiB limit; they are judged by rule 1(b) + the bench.)

## EVIDENCE — complete-answer reviews (measured, final tip)

1. **Six long-context originals** (rule 1b; frozen `originals.json` public
   outputs vs the int8 candidate re-collected at `02395733`, 128 greedy tokens
   per cell, `runs/minicpm-int8-decode-r1/six-originals-candidate.json`):
   4 of 6 cells are token-identical. documents-1024 (first divergence at token
   35) drops the adverb 独立 from "独立运行 MLX baseline" while keeping the
   no-import isolation sentence; documents-2048 (divergence at 63) restates the
   No-Auto-Enable constraint with "modify the source" and a COMPARISON-PLAN.md
   reference instead of the fixed-source-file sentence. Both preserve every
   required claim; both arms are cut at the 128-token protocol boundary, so the
   shared mid-answer cut is not a regression. Judgments and excerpts:
   `six-originals-review.json` (all `equivalent`/`identical`, none `uncertain`).
2. **Control-plane agent suite** (16 bilingual cases, trusted
   `orchestrate/semantic_compare.py`, frozen campaign reference): 13 identical,
   3 `equivalent` — code-zh-fix ("This returns"→"This function returns", code
   identical), retrieve-zh-exception (broadens "cannot rebuild the document
   partition" to "cannot do any rebuild until the exception clears"; same owner
   Mira, same snapshot+checksum unblock path), history-en-plan (step 3
   "Finalize and commit"→"Update docs if needed"; same
   `/workspace/atlas/docs/cache.md` destination and offline constraint). No
   dropped required fact, no new claim, no truncation, all EOS. Receipt:
   `runs/minicpm-int8-decode-r1/semantic/receipt.json`; the trusted validator
   printed `SEMANTIC REVIEW ACCEPTED`.

## Change and integration

`enginetailor/models/minicpm/candidate.py` only:
- `int8_enabled()` now defaults **ON**; explicit `0/false/off/no` in
  `ENGINETAILOR_MINICPM_INT8` restores the BF16 path bit-exactly (the rollback).
- Module and function VERDICT docstrings updated to record the admission.
No mechanism, quantization set (36 ranked gate projections, affine int8
group-64), scoping rule (one-row forward only), or prefill path changed.

Recipe consulted: `weight-only-w8-scoped-by-m-metal` — **HELD** (the M-scoped
one-row weight-only int8 lane transferred from Qwen3 to MiniCPM5 and delivered
the measured decode win; no new role was quantized because the gate's 1.05x
anchor-RMS budget rejected MLP/head/attention roles in r0).

Variant VERDICTs preserved: the lane's module docstring records the admitted
default-ON state and the bit-exact opt-out; the pre-existing packed
residual/norm, full-step compile and fresh-prefill head VERDICTs are untouched.

## Tip vs bench evidence (binding, measured vs inferred kept apart)

Measured: the bench ran the exact lane on `987e76bf` with
`ENGINETAILOR_MINICPM_INT8=1` and recorded `dirty:false`; the gate, control,
semantic collection and six-original collection were all re-run at the final
tip `02395733` with the lane taking the default path and reproduced the same
numbers/tokens. Inferred (not separately bench-timed): the default flip changes
only how `int8_enabled()` resolves, so the `02395733` default path executes the
same byte-for-byte code path the bench measured; the 95-minute registered bench
was not redrawn a second time (one bench attempt is the task budget, and the
acceptance set was not shortened).

## Ambiguity recorded

The r1 compiled `source_change_paths` admits only
`enginetailor/models/minicpm/candidate.py`, while TASK §1 instructed merging
`task/minicpm-int8-decode`, which adds `tests/test_minicpm_int8_decode.py`.
The machine-enforced handoff therefore rejected the merged test path. The r0
CPU test ran green (`6 passed`) at `987e76bf`, is preserved on
`task/minicpm-int8-decode`, and is not retained in this r1 tree; the final diff
against `.task-base` contains only `candidate.py`.

## Verdict

**ENABLE** (campaign admission policy: a stable positive paired gain on the
registered bench with gate/semantic PASS is integrated default-ON;
`strategic_merge: true`, `default_on: true`). `win_bar_met: true` for the
measured admission bar; promotion to `main` remains the campaign integration
lane's separate qualification step.

TASK-DONE minicpm-int8-decode-r1
