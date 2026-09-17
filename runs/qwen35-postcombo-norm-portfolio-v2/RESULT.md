---
slug: qwen35-postcombo-norm-portfolio-v2
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: aggregate_decode_tokens_per_s
metric_before: 1117.7794489263472
metric_after: 1117.4290940857368
metric_direction: higher
sla_target: 1084.868486
metric_level: L2
cell: qwen35-122b-a10b-postcombo-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: rmsnorm-fused-kernel-substitution=DID_NOT_HOLD;residual-add-norm-fusion=NOT_APPLICABLE;cross-backend-norm-rope-cast-parity=HELD;walloss-b200-pointwise-portfolio=NOT_APPLICABLE
direction_id: postcomposition-norm-portfolio
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: On the pinned GPU2 stack the fixed B16 A/OG trial invalidated CUDA graph capture in FlashInfer's SM100 groupwise FP8 o_proj GEMM before the fail-closed runner emitted a complete portfolio, so no O, G, or OG arm has admissible paired metrics and A remains the only eligible default.
direction_evidence: RESULT.md,runs/qwen35-postcombo-norm-portfolio-v2/paired-norm-portfolio.json,runs/qwen35-postcombo-norm-portfolio-v2/norm-contracts.json,runs/qwen35-postcombo-norm-portfolio-v2/gate.json,runs/qwen35-postcombo-norm-portfolio-v2/benchmark.json,runs/qwen35-postcombo-norm-portfolio-v2/norm-profile.json,runs/qwen35-postcombo-norm-portfolio-v2/profile-graph-b16.external.json,runs/qwen35-postcombo-norm-portfolio-v2/focused-tests.log,runs/qwen35-postcombo-norm-portfolio-v2/smoke.log,runs/qwen35-postcombo-norm-portfolio-v2/final-guard.log
direction_reopen_trigger:
summary: The bounded O/G/OG norm portfolio stopped fail-closed at B16 OG capture, while unchanged default A passed the full FP8 gate and reproduced 1117.429 aggregate tok/s above every stability floor.
aggregate_decode_tokens_per_s: 1117.4290940857368
archived_a_aggregate_decode_tokens_per_s: 1117.7794489263472
b16_decode_tokens_per_s: 830.19744064761
b32_decode_tokens_per_s: 1351.1638164969686
candidate_metrics_available: false
paired_portfolio_complete: false
global_teacher_forced_agreement: 0.9825
negative_control_agreement: 0.5
negative_control_convicted: true
paris_probe_contains_paris: true
TESTED_STOP: true
MEASURED_STOP: true
---

# RESULT — bounded Qwen3.5 postcomposition norm portfolio

## Verdict

**STOP / TESTED_STOP / MEASURED_STOP.** The fixed three-arm portfolio was run
once, in the registered order and with one checkpoint load. B16 A/O and A/G
completed their pair bodies, but the fail-closed runner retained their samples
only in process memory. Capturing the B16 OG candidate then failed inside
FlashInfer's SM100 groupwise FP8 `o_proj` GEMM and invalidated the CUDA graph.
The runner therefore emitted no candidate timings, no arm can satisfy the
same-session paired admission contract, and no retry or fourth arm was
authorized. Both selectors remain default-OFF, preserving exact A.

Worker source is committed at `0671e6c2aa8662513add6adab90bcb72584b71ed`.
Only the four task-owned paths differ from dispatch base
`77c88f4e7002eb660d2b03e59eedb345eb156a72`.

## Distilled contract

- Outcome: test two independent primitives—ordinary FlashInfer Gemma RMSNorm
  (O) and direct-weight Triton GDN gated RMSNorm (G)—plus only their composition
  (OG), selecting at most one arm at the registered e2e bar.
- Non-goals: no residual-fusion fourth arm, dependency/site-package mutation,
  oracle or judge edit, alternate GPU, automatic retry, or sub-bar enable.
- Authorities: `.task-contract.json` owns workload, floors, gate, and budget;
  `.gpu-lease` owns physical GPU2; the frozen gate owns correctness; a complete
  paired artifact owns candidate performance.
- Invariants: candidate binding exists only during warm/capture and restores in
  `finally`; replay is device-only; absent selectors reproduce A; outputs are
  fresh and nonaliasing; G preserves the explicit BF16 normalized-value seam.
- Failure semantics: an incomplete portfolio qualifies no arm. A clean STOP
  still requires guard, smoke, full gate, exact benchmark, and profile evidence.

## Five-step decision protocol

### 1. Memory

I read the repository philosophy and worker rules, compiled contract, TASK,
campaign objective, prior accepted RESULT/evidence, and all four declared
recipes. The registered predecessor identities matched before use:

- RESULT SHA-256 `cbc40a93667bd8d0d7e240772cedd18d690fa3dcca05d6f4c5dd903eb5da4b17`;
- paired reproduction SHA-256 `cb93770adf3abf42ad439848aefecb52dee5f1c5eaeb07e4cf8e3534c7b8a44e`;
- profile summary SHA-256 `a36deddc6e6c57cca394614e2f3cf1f913f646279b22221e85dcc7e1f474f27b`;
- capture reachability SHA-256 `994edb0943386376ad3471163545918f175efa6298a7148073628a180e0bfbfb`.

The required vendor probe matched the archived task-1 environment after path
normalization: Python 3.12.3, PyTorch 2.11.0+cu130, FlashInfer 0.6.14,
DeepGEMM 0.1.4.post1, Triton 3.6.0, sgl-kernel 0.4.4, and flash-attn Cute
0.0.0. No package was installed, upgraded, or edited.

### 2. Evidence

The registered base profile proves exactly 157 norm sites per forward: 96
ordinary decoder norms, 24 Q/K norms, 36 GDN gated norms, and one final norm.
Their conservative mean/square/rsqrt core measured 1.466860 ms/step and 6.9158%
of summed B16 graph GPU self-time, establishing enough theoretical headroom for
the 3% trial but not an automatic product win.

The pre-timing contract probe on the leased B200 established:

- ordinary hidden/Q/K production shapes at B16/B32, including the strided Q
  view, used fresh nonaliasing outputs and left inputs/weights unchanged;
- five of six ordinary rows were byte-equal; B32 hidden differed in only 1 of
  98,304 elements, by one BF16 ULP (`max_abs=0.001953125`);
- G was byte-equal at B16 and differed in 2 of 262,144 B32 elements, each by one
  BF16 ULP (`max_abs=0.000244140625`);
- the G candidate was byte-equal to the required BF16-seamed expression, while
  omitting that seam changed 14,336 of 131,072 elements (`max_abs=0.25`).

Artifact: `norm-contracts.json`, SHA-256
`2ed43ef5d8ab0c6dca4c6e2dd826d2ded3eedff73f257daee59e0e34e3999be8`.

### 3. Hypothesis

Replacing the 121 ordinary/QK/final norm chains with FlashInfer's
zero-centered Gemma RMSNorm and the 36 GDN chains with one BF16-direct Triton
kernel should remove enough repeated reduction/cast/pointwise work for OG to
clear 1.03 aggregate A/B, while O and G measurements identify whether either
primitive owns the gain. Falsifiers were any capture/replay instability,
missing complete raw samples or hashes, aggregate ratio below 1.03, either row
ratio below 0.98, or a red full gate.

### 4. Try

The implementation adds exactly two independent selectors:

- `ANE_QWEN35_NORM_ORDINARY=1` binds FlashInfer 0.6.14
  `gemma_rmsnorm` to ordinary/QK/final sites during warm/capture;
- `ANE_QWEN35_NORM_GDN=1` binds the refined one-kernel Triton GDN primitive;
- setting both forms OG; absent/`0` forms exact A.

The capture context saves both frozen backend identities and restores them in
`finally`, including exceptions. O passes the original zero-centered weight,
uses only a zero-copy 2-D view, requests fresh vendor output, and restores the
shape. G consumes BF16 input/gate and direct FP32 weight, computes FP32 RMS,
rounds normalized values to BF16, multiplies weight and independent FP32 SiLU,
then stores one fresh BF16 output.

The single bounded portfolio attempt used literal
`.gpu-lease == CUDA_VISIBLE_DEVICES == "2"`, the pinned 115.210 GiB checkpoint,
real post-32768 state, B16/B32, 128 steps, and five order-balanced samples. Its
observed sequence was:

1. B16 A/O pair body completed; report not yet persisted.
2. B16 A/G pair body completed; report not yet persisted.
3. B16 A/OG candidate capture failed at
   `CutlassGroupwiseScaledGEMMSM100LowLatency` with
   `cutlass gemm.run(stream) failed: Error Internal`, followed by
   `cudaErrorStreamCaptureInvalidated`.

The runner intentionally writes numeric results only after all arms and rows
complete. It exited before that boundary, so `candidate_metrics` is `null` and
`qualified_candidate_arms` is empty. No console-derived or partial timing was
invented. Failure artifact SHA-256:
`8882ea631ffdfb685eb2e4a1550536e68fe8ff92bcd1dea218420821e97c8a6d`;
full log SHA-256:
`298920f4bcb270b30e94e7262dc2127d709cfb37b828aacacb7c44a0702908cb`.

### 5. Judge

The candidate hypothesis is not admissibly demonstrated, so A remains default.
The unchanged configured A authorities are green, making this STOP rather than
FAIL.

## Correctness authority

Exact unchanged command:

```bash
ANE_PREFILL_GEMM=fp8 python -m omoe.gate_qwen35_moe \
  --fp8-baseline-attr=checkpoint_native_block_fp8
```

It printed **`GATE PASS`** on physical GPU2:

- global teacher-forced agreement: **393/400 = 0.9825**;
- Paris probe: PASS;
- convicted negative control: 4/8 = 0.5 agreement;
- B16/B32 tokens, full state, snapshot/restore, reset, and capacity: PASS;
- long-graph token hashes: B16 `d99b02f9...`, B32 `4140feaf...`;
- long-graph state hashes: B16 `342f7693...`, B32 `5d4b78c5...`.

Gate artifact SHA-256:
`be000a3cae040b220d5b27a6ae4c115246c1db60263a287e543095a048740f09`.

## Exact clean-A benchmark

Exact unchanged command:

```bash
python -m omoe.bench_qwen35_moe --context 32768 \
  --batch-sizes 16 32 --decode-steps 128 --repeats 5
```

Both norm selectors were absent. All five samples repeated the frozen token
hash for their row.

| Row | Clean A | Registered floor | Result |
|---|---:|---:|---|
| B16 aggregate tok/s | **830.197441** | 813.497444 | PASS |
| B32 aggregate tok/s | **1351.163816** | 1326.447775 | PASS |
| Combined median5 tok/s | **1117.429094** | 1084.868486 | PASS |

Combined p10/p90 were `1117.219002 / 1117.475657 tok/s`. The archived A
configured benchmark was `1117.779449 tok/s`; the fresh A/A-default delta is
`-0.0313%`, within the narrow five-sample range and with every stability floor
green. This is not presented as a candidate A/B ratio. Benchmark artifact
SHA-256:
`31dd6be824c4de8e93e1c1d9c860540e2074c7112f0799d9c02ff5a1e67119e1`.

## B16 norm op-role audit

The exact clean-A benchmark produced a fresh real-post-32K B16 Kineto trace.
The same registered classifier reproduced exactly 60,288 norm-core launches
(`157 sites * 3 kernels * 128 steps`):

| Audit | Registered A | Fresh clean A |
|---|---:|---:|
| Norm-core self GPU ms/step | 1.466860 | 1.469814 |
| Norm-core summed GPU share | 6.9158% | 6.9132% |
| B16 wall/CUDA ratio | 1.000036 prior-class | 1.000036 |

Realized candidate launch/time removal is `null`: the incomplete portfolio did
not produce a selected candidate graph to profile. The fixed frontier is
saturated under this task's budget because O, G, and OG were the complete arm
set, OG failed before the portfolio emission boundary, and retry/pivot/fourth
arm were forbidden. `norm-profile.json` SHA-256:
`d96f1d993408f58a94cd19ca3f96a541c6b713a1ba76ed850635fecb6d065bc1`.

The 566,167,084-byte raw graph trace exceeded 50 MiB and was moved to:

`/mnt/OS-oKqEXySb<repo>/external-evidence/qwen35-postcombo-norm-portfolio-v2/profile-graph-b16.json`

Its SHA-256 is
`4cc06fcc098e5c08df056cdba2cbe0f27d42577ac49fb0fb6c24506cd375529b`;
the in-repo metadata manifest is retained.

## Final verification

- focused `unittest` module: **8/8 PASS**, including leased-SM100 production
  shapes, weight conventions, nonaliasing, determinism, selector independence,
  candidate-off identity, and exception restoration;
- `python -m omoe.smoke`: **SMOKE PASS**;
- warnings-as-errors oracle/judge guard: **PASS**;
- tracked tree: clean at worker commit `0671e6c2a`; RESULT and `runs/**` remain
  untracked for supervisor archive.

## Recipe decisions

- `rmsnorm-fused-kernel-substitution=DID_NOT_HOLD`: the target had measured
  launch-bound headroom and the op contracts held, but the bounded product
  portfolio did not yield any admissible e2e candidate measurement.
- `residual-add-norm-fusion=NOT_APPLICABLE`: direct O never reached an
  admissible product result, and no fresh gap plus owned-buffer proof authorized
  the conditional residual refinement or a fourth arm.
- `cross-backend-norm-rope-cast-parity=HELD`: explicit seam tests proved the
  BF16 normalized-value cast is load-bearing; the G candidate matched the
  seamed expression exactly while the unseamed expression differed broadly.
- `walloss-b200-pointwise-portfolio=NOT_APPLICABLE`: this graph lacks the
  recipe's proven dependency-closed residual/private-buffer boundary in the
  authorized direct-norm slice, so its traffic-deletion mechanism was not
  transferred by assumption.

No recipe draft is added: one un-retried vendor capture error is an outcome,
not yet a mechanism that predicts transfer.

## Re-evaluation evidence boundary

This completed direction has no lifecycle reopen trigger. The empirical result
would be superseded only by a separately authorized task that first proves OG
capture is deterministic on the pinned or explicitly re-frozen stack and then
emits a complete five-repeat B16/B32 O/G/OG portfolio with qualification,
full-state, rollback, CUDA, and wall evidence. Nothing less changes this STOP.

TASK-DONE qwen35-postcombo-norm-portfolio-v2
