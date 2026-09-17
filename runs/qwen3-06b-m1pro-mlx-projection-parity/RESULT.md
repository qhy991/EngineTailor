---
slug: qwen3-06b-m1pro-mlx-projection-parity
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: public_candidate_batch_sequential_top1_agreement
metric_before: 62
metric_after: 62
metric_direction: higher
sla_target: 63
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: Three uniform projection remedies left frozen B4 at 62/64; public remains default and universal QKV fusion is strict-rejected.
---

# RESULT — Qwen3-0.6B M1 Pro MLX projection parity

## Verdict

**STOP.** The exact public baseline reproduced at main **126/128 PASS** and
sequential B4 **62/64 FAIL**. Three context-independent projection remedies
were exhausted within budget:

1. rank-2 row views for every stock projection;
2. explicit FP32 accumulation plus a BF16 boundary for separate Q/K/V;
3. the same explicit boundary for all projections, including O, gate/up/down,
   and the tied LM head.

Every remedy left B4 at **62/64 with the same two mismatch positions**. The
algebraic universal QKV alternative cannot qualify: strict held-out evidence
found non-bit-identical K and V outputs. No default changed, no gate-tailored
route was used, and no performance claim is made.

## Contract and target

`.task-contract.json` was read before `TASK.md`. It is a v1 contract with no
warnings or unknown fields, so there is no legacy ambiguity to resolve.

- Model: `Qwen/Qwen3-0.6B`
- Revision: `c1899de289a04d12100db370d81485cdf75e47ca`
- Hardware: Apple M1 Pro 14-core GPU, 16 GiB unified memory, Metal 4
- Precision: official BF16 weights
- Workload: B=1 greedy `/no_think`, prompt=512, output=128,
  max-context=2048; frozen sequential B4=4x16
- Primary metric: `public_candidate_batch_sequential_top1_agreement`, higher
  is better, one contract repeat
- Correctness SLA: at least 63/64 B4 comparisons (>=98%), main >=98%, Paris
  and split-prefill PASS, negative control convicted
- Budget: <=4 hours, <=3 uniform projection remedies, <=3 full positive gates

The shared venv was consumed without installation or stock source mutation:
Python 3.11.2, MLX 0.31.2, `mlx-lm` 0.31.3, PyTorch 2.12.1, Transformers
5.12.1. No CUDA probe, Nsight tool, or vendor install was run.

## Decision protocol

### 1. MEMORY

Consulted `recipes/INDEX.md`, `recipes/projection-weight-fusion.md`, and
`EXPERIENCE.md`.

- `projection-weight-fusion` is **CONDITIONAL** and held mechanistically:
  changing GEMM output width can change BF16 tiling/accumulation. It is not
  automatically algebraically strict.
- Exact-target history showed public `126/128 + 62/64`, universal QKV
  `125/128 + 64/64`, and gate/up `126/128 + 62/64`.
- `fused-qkv-short-context` was default-skipped as explicitly rejected,
  post-hoc gate-tailored routing.
- CUDA/FP8, attention, norm/RoPE, and cache recipes were skipped because their
  hardware or owned-seam preconditions did not hold.

The strict matrix below re-verifies `projection-weight-fusion` on a new target;
its existing `transfer:` record was extended instead of creating a duplicate
recipe.

### 2. EVIDENCE

Pre-edit and post-edit `python -m omoe.smoke` runs passed. The frozen positive
gate reproduced before any candidate work:

- main: **126/128 = 98.438% PASS**
- B4: **62/64 = 96.875% FAIL**, row counts `16/15/16/15`
- split-prefill: **2/2 PASS**
- Paris: PASS
- timing samples:
  `[13.889507, 14.052199, 14.047187, 14.157880, 13.915558]` ms/token
- median: `14.047187` ms/token; overall **GATE FAIL**

The mandated MLX wall profile is
`runs/profile/qwen3-06b-m1pro-mlx-projection-parity/baseline.json`.
For B=1, prompt=512, output=128, BF16, public candidate:

| Rank | Coarse synchronized wall role | Mean ms/token | Wall share |
|---:|---|---:|---:|
| 1 | `sync_wait_ms` | 10.061849 | 74.08% |
| 2 | `async_schedule_ms` | 2.583060 | 19.02% |
| 3 | `lazy_graph_build_ms` | 0.927664 | 6.83% |

The host/control zero-cost ceiling was 3.519885 ms/token (25.92%), excluding
`sync_wait_ms`. These are public-API synchronized wall roles, not GPU kernel
times, and do not authorize a latency claim. The correctness headroom owned by
this task remained exactly one recovered B4 comparison.

### 3. HYPOTHESES

1. **Rank hypothesis:** stock MLX issues rank-3 projection matmuls while the
   PyTorch oracle uses rank-2 rows; flattening all public projection inputs
   should recover at least one B4 mismatch without losing main agreement.
2. **Accumulation hypothesis:** if input rank is immaterial, explicit FP32
   accumulation followed by a BF16 projection boundary should reduce the
   cross-framework numerical difference. Q/K/V was tested first; the final
   permitted remedy broadened the same uniform contract to every projection.

Both claims were falsifiable, projection-only, uniform across prefill/decode,
and screened on the frozen teacher-forced trajectories.

### 4. TRY

The new variants are named entries in `MLX_VARIANTS`, default-OFF, and carry
one-block `VERDICT` docstrings. They use per-instance subclasses and restore
the stock classes on close.

| Variant | Main | Sequential B4 | Deciding evidence |
|---|---:|---:|---|
| `public` | 126/128 | 62/64 | frozen baseline |
| `rank2-projections` | 126/128 | 62/64 | unchanged rows/steps; REJECTED |
| `fp32-qkv-projections` | not spent | 62/64 | failed preregistered B4 filter; REJECTED |
| `fp32-all-projections` | not spent | 62/64 | failed preregistered B4 filter; REJECTED |

The last two full main/gate runs were intentionally not spent after their
unchanged 62/64 filter result: they could not meet the configured acceptance
gate. All three retained implementations also loaded through the real
`MlxRunner` and completed a 64-token prefill.

Historical retained diagnostics were not recounted as new remedies:

| Retained diagnostic | Main | B4 | Current qualification |
|---|---:|---:|---|
| `fused-qkv-all` | 125/128 | 64/64 | strict-rejected and main-red |
| `fused-gate-up-all` | 126/128 | 62/64 | strict, but no gate recovery |
| `fused-qkv-gate-up-all` | 125/128 | 64/64 | strict-rejected and main-red |
| `fused-qkv-short-context` | 126/128 | 64/64 | forbidden gate-tailored routing |

### 5. JUDGE

The decision is **STOP**, not ENABLE and not a partial merge. The candidate cap
was exhausted, no uniform remedy moved the primary metric, and the only
previously green composition is forbidden. Default remains `public`.

## Exact mismatch localization

The task-local artifact
`runs/profile/qwen3-06b-m1pro-mlx-projection-parity/public-mismatches.json`
uses the unchanged reference trajectories and enumerates predictions without
editing `omoe.gate_mlx`.

Main's two tolerated mismatches:

| Output step | Zero-based step | Context after | Reference token | Public token |
|---:|---:|---:|---:|---:|
| 7 | 6 | 518 | 323 | 46070 |
| 100 | 99 | 611 | 525 | 594 |

B4's two blocking mismatches:

| Human row | Output step | Zero-based step | Context after | Reference token | Public token |
|---:|---:|---:|---:|---:|---:|
| 2 | 13 | 12 | 76 | 32332 | 25070 |
| 4 | 5 | 4 | 68 | 12 | 12165 |

Rows 1 and 3 were 16/16. All three new remedies reproduced these same B4
locations.

## Strict and held-out projection matrix

The reproducible diagnostic is
`scratch/check_mlx_projection_parity.py`; its full artifact is
`runs/profile/qwen3-06b-m1pro-mlx-projection-parity/projection-boundary-matrix.json`.
It observes but never replaces candidate outputs.

Because `MlxSession.append_logits` holds back the final prompt token, the
preregistered prompt lengths exercise the following exact projection rows in
all 28 layers:

| Prompt length | Prefix projection rows | Held-back tail rows |
|---:|---:|---:|
| 64 | 63 | 1 |
| 127 | 126 | 1 |
| 128 | 127 | 1 |
| 129 | 128 | 1 |
| 512 | 511 | 1 |

All inputs are `[1, M, 1024]`. Q/K/V widths are `2048/1024/1024` (fused
`4096`); gate/up widths are `3072/3072` (fused `6144`).

| Component | Compared BF16 elements | Raw-bit mismatches | Max abs error | Strict |
|---|---:|---:|---:|---|
| Q | 55,050,240 | 0 | 0 | PASS |
| K | 27,525,120 | 3,214 | 0.25 | FAIL |
| V | 27,525,120 | 4,049 | 0.125 | FAIL |
| gate | 82,575,360 | 0 | 0 | PASS |
| up | 82,575,360 | 0 | 0 | PASS |

Therefore universal QKV and combined QKV+gate/up fusion fail the repository's
strict rule. Gate/up fusion is strict but already showed no B4 change. At each
held-out prompt boundary, the PyTorch reference and every retained variant
predicted token `16`; those one-step outcomes do not override the strict
failure or the full teacher-forced gate.

## Final positive gate and negative control

The exact positive command was run again after implementation:

```bash
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048
```

Final unchanged result:

- main **126/128 PASS**
- B4 **62/64 FAIL**
- split-prefill **2/2 PASS**
- Paris PASS
- samples
  `[13.915906, 13.669194, 14.007130, 13.679115, 13.724959]` ms/token
- median `13.724959` ms/token; overall **GATE FAIL**

The small timing movement is noise/context only; the contract declares no
latency claim.

The exact negative-control command added `--negative-control`. It produced
corrupted main **0/128 FAIL** and corrupted B4 **0/64 FAIL**, then printed:

`CONTROL PASS: deliberately rolled candidate logits were convicted by both teacher-forced stages`

## Validation, files, and provenance

- Final smoke: **PASS**
- Focused MLX tests: **18 passed**
- Maintained repository tests: **107 passed**, 14 existing PyTorch
  deprecation warnings
- `git diff --check`: PASS
- Oracle/gate/harness/benchmark semantics changed: **none**
- Shared venv/site-packages changed: **none**

Tracked task changes:

- `omoe/mlx_runner.py` — three default-OFF retained variants and safe
  per-instance installation/restoration
- `scratch/check_mlx_projection_parity.py` — strict task-local diagnostic
- `recipes/projection-weight-fusion.md` — new M1 Pro/MLX transfer evidence
- `runs/profile/qwen3-06b-m1pro-mlx-projection-parity/` — baseline profile,
  mismatch positions, and strict boundary matrix
- `RESULT.md`

SHA-256 provenance:

| Source/artifact | SHA-256 |
|---|---|
| `omoe/mlx_runner.py` | `1fbfaf5092e328a33badfdb0483c39d64a1cca590a33127389fd5674b41654d3` |
| `scratch/check_mlx_projection_parity.py` | `fc6aea0adab7ef248de8c2135f5536a96301f43c1e5425b7d2692ba6555b1e7b` |
| `recipes/projection-weight-fusion.md` | `27a312b2ec563a229fbb8741b48634b6a026dc68984dfe14e484b6b3ed308d12` |
| baseline profile | `96627ab2d7487ce9adde213226271abe19bc6c4343fe29129307cb16f392f9e2` |
| strict matrix | `ab7a34c8d4c1a4ea9d5fb0a2421e7ee7207f412763ef4480f9c6d50190b6325f` |
| mismatch positions | `5e079431716d4a669c893ea9b8724b44c7e2115a9006c1fe8aa65a29a1afb7b8` |
| stock `mlx_lm.models.qwen3` 0.31.3 | `2284df96ecb669109b281df4534470b18f285aa9a5e41735ad682f601f93c639` |
| stock MLX `Linear` 0.31.2 | `06bdb820a30aac7a9d666563335b633d668a1543c7fd7a55880718da7e2dc4de` |

Model snapshot manifest SHA-256:
`042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`
(7 files, 1,519,182,365 bytes, 311 BF16 tensors).

## Cost and reopen condition

Cost was approximately 25 minutes wall, three remedies, two full positive
default gates (baseline and final), zero full candidate gates after red
filters, one negative control, and no environment mutation. This is within all
pre-registered caps.

Reopen only after a projection-specific precondition flips: a public MLX
primitive/version exposes a materially different documented accumulation
contract, the exact K/V strict matrix becomes bit-identical, or a frozen
layer/role trace ties one blocking B4 flip to a uniform projection boundary
with a preregistered remedy. Without such evidence, rerunning fusion, rank
views, or FP32 boundaries would repeat a measured reject.

TASK-DONE qwen3-06b-m1pro-mlx-projection-parity
