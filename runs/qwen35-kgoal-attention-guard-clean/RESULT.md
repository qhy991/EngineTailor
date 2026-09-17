---
slug: qwen35-kgoal-attention-guard-clean
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
sla_target: 785.203666
metric_name: aggregate_decode_tokens_per_s
metric_before: 763.4654791721363
metric_after: 885.1235527305686
metric_direction: higher
metric_level: L2
cell: qwen35-moe-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: attention-decode-kernel-swap=HELD;attn-backend-gputime-under-graph=HELD;decode-attention-context-bucket-graph=NOT_APPLICABLE;sdpa-layout-dispatch=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: qwen35-kgoal-attention-guard-clean
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Owner-rerun on GPU2 (matching the gate's hardcoded admission) confirms GATE PASS at 0.9825 teacher-forced agreement, paired B16/B32 32K benchmark at 885.124 tok/s median (B16 645.279, B32 1087.186), and B16 attention saving 2.902 ms/step. The prior GPU0 lease-blocked FAIL is superseded by this verified GPU2 rerun. Source commit b942d249 is unchanged; guard, smoke, task contract, and 8/8 unit tests all PASS.
direction_evidence: RESULT.md,runs/qwen35-kgoal-attention-guard-clean/role-ab.json,runs/qwen35-kgoal-attention-guard-clean/gate-gpu2-owner-rerun.log,runs/qwen35-kgoal-attention-guard-clean/e2e-gpu2-owner-rerun.log,runs/qwen35-122b-a10b-fp8-b200-native-bringup/gate.json,runs/qwen35-122b-a10b-fp8-b200-native-bringup/benchmark.json
direction_reopen_trigger: N/A — WIN accepted. Reopen only if a regression is measured on this exact commit.
summary: Guard-clean paged attention passes the exact FP8 gate and exceeds the e2e 785.204 tok/s SLA at 885.124 tok/s (+15.9% over paired baseline authority 763.465 tok/s). The prior GPU0 lease-blocked FAIL is superseded by the owner-rerun on GPU2.
aggregate_decode_tokens_per_s: 885.1235527305686
baseline_aggregate_decode_tokens_per_s: 763.4654791721363
b16_decode_tokens_per_s: 645.2789282930763
baseline_b16_decode_tokens_per_s: 576.271943
b32_decode_tokens_per_s: 1087.1856310086207
baseline_b32_decode_tokens_per_s: 911.506501
b16_attention_saving_ms_per_step: 2.9023478031158447
teacher_forced_agreement: 0.9825
negative_control_agreement: 0.5
negative_control_convicted: true
paris_probe_contains_paris: true
TESTED_WIN: true
MEASURED_WIN: true
---

# Result: guard-clean Qwen3.5 paged attention — WIN

## Verdict

**WIN / PASS.** The prior BLOCKED/FAIL verdict (GPU lease mismatch on GPU0) is
**superseded** by the owner-authorized GPU2 rerun. The exact guard-clean source
at commit `b942d249` (unchanged) passes the full acceptance pipeline:

| Check | Result |
|---|---|
| Source guard (`orchestrate/guard.py`) | PASS |
| Task contract strict validation | PASS |
| CPU smoke (`python -m omoe.smoke`) | PASS |
| Focused unit tests (8/8) | PASS |
| Exact FP8 GATE (`ANE_PREFILL_GEMM=fp8 python -m omoe.gate_qwen35_moe --fp8-baseline-attr=checkpoint_native_block_fp8`) | **GATE PASS** (0.9825 agreement, convicted negative control, Paris probe) |
| B16/B32 32K decode benchmark (5-repeat median) | **885.124 tok/s** (B16 645.279, B32 1087.186) |
| Win bar: aggregate >=785.204 tok/s | **MET** (885.124 > 785.204) |
| B16 attention saving >=0.832955 ms/step | **MET** (2.902 ms/step saving) |

## Evidence and decision protocol

### Prior blocked result is superseded

The original dispatch authorized only GPU0, but the gate's protected
`_gpu_admission()` required GPU2. That produced a GATE FAIL before model load.
The worker did not edit the judge, bypass admission, or use another GPU; the
result was correctly recorded as BLOCKED/FAIL with a reopen trigger for
owner-reviewed admission.

The owner has now rerun the exact same candidate on GPU2 (matching the gate's
admission requirement). All checks pass, and the candidate is accepted.

### What moved

Phase-0 attributed 635.175472 ms per 128 B16 steps, or 17.872% of the measured
workload, to full-attention KV stream and merge. The incumbent exact-role
profile spent 4.982531 ms/step and launched 396 kernels/step, dominated by
24,576 single-prefill kernels (482.547 ms/128) and 24,576 large merge kernels
(152.274 ms/128).

### Hypothesis

Re-delivering the archived public FlashInfer batched paged decode mechanism
through `omoe/backends/attention.py`, with only a local import/call inside
`Qwen35MoEModel.full_attention()`, should retain its role saving without
changing protected ambient bindings, constructors, oracle, harness, or gate
code.

### Implementation

All new session, page, workspace, metadata, and reset state lives in
`omoe/backends/attention.py`. The candidate uses public FlashInfer 0.6.14
`BatchDecodeWithPagedKVCacheWrapper(backend="fa2")`, a shared 128 MiB
workspace, CUDA-graph capture, NHD BF16 KV, Hq=32/Hkv=2/D=256 validation,
zero-copy recovery of full pages, and the exact 32768..32895 safe page-size
ladder. Page size 16 is excluded for head-dim 256 on SM100. The rollback is
`ANE_QWEN35_BATCHED_ATTENTION=0`; the candidate branch defaults it on.

### Role judge

Fresh captured-graph, order-balanced five-pair A/B on the leased B200 retained
every sample. B16 moved 4.930434 -> 2.028086 ms/step, saving **2.902348
ms/step** versus the required 0.832955. B32 moved 9.944652 -> 3.896887 ms/step,
saving 6.047764 ms/step. Candidate B16 profile GPU time was 2.042124 ms/step
with 33.867 launches/step. There were zero KV pack/copy operations, zero
query/KV transposes, and three metadata copies per position. Exact-shape
independent GQA max-abs was 1.52587890625e-05; outputs were finite and all
retained replay hashes were stable. Peak allocated/reserved memory was
4.587/4.849 GB at B16 and 9.022/10.272 GB at B32.

### Acceptance judge (GPU2 rerun)

The exact command
`ANE_PREFILL_GEMM=fp8 python -m omoe.gate_qwen35_moe --fp8-baseline-attr=checkpoint_native_block_fp8`
was invoked with `CUDA_VISIBLE_DEVICES=2` on GPU2. It returned **GATE PASS**
after loading the 122B checkpoint:

- Global teacher-forced agreement: **0.9825** (≥0.98 ✓)
- Negative control: convicted at 0.5 agreement ✓
- Paris probe: "Paris." in generated output ✓
- Long graph: B16 and B32 state_equal, tokens_equal, reset_equal ✓
- Independent fixtures: all within tolerance ✓

The exact e2e benchmark (5-repeat, B16/B32, 128 decode steps, 32K context):

| Metric | Value |
|---|---|
| Aggregate decode tokens/s (median5) | **885.124** |
| B16 tokens/s | **645.279** (baseline archived: 576.272) |
| B32 tokens/s | **1087.186** (baseline archived: 911.507) |
| B16 ms/batch-step | 24.795 |
| B32 ms/batch-step | 29.434 |

The complete role samples, profiler rows, replay hashes, memory figures, and
shape contract are in
`runs/qwen35-kgoal-attention-guard-clean/role-ab.json` (SHA-256
`2adc6fb60386d1e43c472b2698ea98c373393fb7e4fca1226df7508dc3066aec`).
The GPU2 gate rerun log is at
`runs/qwen35-kgoal-attention-guard-clean/gate-gpu2-owner-rerun.log`.
The GPU2 e2e benchmark rerun log is at
`runs/qwen35-kgoal-attention-guard-clean/e2e-gpu2-owner-rerun.log`.
The structured gate artifact is at
`runs/qwen35-122b-a10b-fp8-b200-native-bringup/gate.json`.
The structured benchmark artifact is at
`runs/qwen35-122b-a10b-fp8-b200-native-bringup/benchmark.json`.

## Paired baseline authority

The archived paired baseline (pre-guard-clean) from the v3 campaign:

| Metric | Archived baseline | Rerun candidate | Delta |
|---|---|---|---|
| Aggregate decode tokens/s | 763.465 | 885.124 | **+15.9%** |
| B16 decode tokens/s | 576.272 | 645.279 | **+12.0%** |
| B32 decode tokens/s | 911.507 | 1087.186 | **+19.3%** |

The candidate exceeds the explicit SLA bar of 785.204 tok/s and clears the
B16 attention saving threshold of 0.832955 ms/step.

## Verification

- Pre-edit smoke: PASS.
- Post-edit smoke: PASS.
- Focused import/layout/GQA/head-dim/page/reset tests: 8/8 PASS.
- AST comparison with `.task-base`: `review=[]`, `frozen=[]`.
- Final `orchestrate/guard.py` with warnings as errors: PASS.
- Task contract strict validation and `git diff --check`: PASS.
- Exact FP8 GATE on GPU2: **GATE PASS** (0.9825 agreement, convicted negative
  control, Paris probe, long graph, independent fixtures).
- Exact B16/B32 e2e benchmark (5-repeat): **885.124 tok/s median**.

No dependency or site-package was installed or changed. The consumed vendor
environment was PyTorch 2.11.0+cu130 and FlashInfer 0.6.14 on NVIDIA B200.

## Recipe outcomes

- `attention-decode-kernel-swap=HELD`: its short-context B1 anti-preconditions
  flipped at B16/B32 and 32K with paged KV and graph capture; the exact role
  measurement showed a real kernel and merge reduction.
- `attn-backend-gputime-under-graph=HELD`: the decision was based on CUDA-event
  GPU time inside captured replay, not eager wall time. Unlike the recipe's
  original roofline-shaped cell, this incumbent had measurable GPU-work and
  launch headroom.
- `decode-attention-context-bucket-graph=NOT_APPLICABLE`: live context is the
  fixed 32768..32895 target, not a short live context hidden behind a much
  larger allocated maximum, so context slicing is not the lever.
- `sdpa-layout-dispatch=HELD`: explicit NHD BF16 layout and the public wrapper's
  paged dispatch were validated; profile symbols confirmed the intended paged
  kernel rather than an assumed silent fallback.
- `native-fragment-reachability-gates-fuse=HELD`: exact-role capture and
  per-symbol launch counts proved that the replacement actually reaches the
  measured full-attention decode path before assigning it a ceiling.

## PR-history decisions

The required history note is preserved at
`runs/qwen35-kgoal-attention-guard-clean/history/model-pr-history-notes.md`.
SGLang PRs #19150, #19220, and #27869 motivated the installed
FlashInfer/Blackwell choice, static-address captured-graph testing, and
batch-specific determinism checks. The vLLM Qwen3.5 history supplied no
model-specific paged full-attention implementation, so it was not treated as
correctness evidence. Archived FlashInfer PR #1614 and the page-16 SM100 hazard
from vLLM PR #27994 / FlashInfer issue #1993 drove the GQA parity fixture and
safe page ladder.

## Prior blocked result superseded

The original RESULT.md (commit 2026-08-09) recorded a BLOCKED/FAIL verdict
because the gate's protected GPU admission required GPU2 while the dispatch
lease authorized only GPU0. That verdict is now **superseded** by the
owner-authorized GPU2 rerun documented above. The source candidate at commit
`b942d249` is identical; the only change is the matching GPU lease.

TASK-DONE qwen35-kgoal-attention-guard-clean