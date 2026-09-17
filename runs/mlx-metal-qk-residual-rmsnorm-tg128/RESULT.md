---
slug: mlx-metal-qk-residual-rmsnorm-tg128
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 1.0
metric_after:
metric_direction: lower
sla_target: 0.950
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: residual-add-norm-fusion=DID_NOT_HOLD;compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE;cross-backend-norm-rope-cast-parity=HELD;qk-norm-rope-fusion-under-graph=HELD
stop_reason: STOP_MECHANISM accepted A=626 dispatches and candidate B=626, with zero residual custom calls and every replaced grid still present; formal product timing did not run
summary: fixed TG128 residual and non-QK RMSNorm candidate passed correctness but never reached the decode path; exact mechanism stayed 626 to 626, so product timing was suppressed and the candidate remains default-OFF
---

# RESULT — MLX Metal Q/K plus residual/RMSNorm TG128

## Verdict

**STOP_MECHANISM.** The fixed
`metal-qk-residual-rmsnorm-tg128` variant is preserved as **REJECTED and
default-OFF**. The accepted native default remains `metal-qk-norm-rope`.

The candidate passed the authoritative BF16 quality gate, but the decisive
structured mechanism trace found **626 accepted dispatches and 626 candidate
dispatches**, not the required 626→399 transition. Candidate B issued **zero**
residual/RMSNorm custom calls; all 56 old residual Adds and all 57 instances of
each old non-Q/K norm grid remained. The benchmark therefore stopped before
product timing, exactly as the frozen protocol required. There is no product
latency result and no speedup claim.

`regressions: none` means the accepted default was not changed. The candidate's
route-inactive mechanism failure is the terminal stop reason, not a shipped
default regression.

## Contract and target

`.task-contract.json` was read first and compiled as v2 with no warnings or
legacy ambiguity. The exact target was:

- model: `Qwen/Qwen3-0.6B` at
  `c1899de289a04d12100db370d81485cdf75e47ca`;
- hardware: Apple M1 Pro, 14-core `applegpu_g13s`, 16 GiB unified memory,
  Metal 4;
- workload: B=1 greedy no-think, prompt 512, output 128, max context 2048;
- accepted A: native `metal-qk-norm-rope`;
- candidate B: the one fixed
  `metal-qk-residual-rmsnorm-tg128` composition;
- primary metric: post-first product B/A, lower is better, six paired blocks,
  required ratio ≤0.950;
- physical lease: `CUDA_VISIBLE_DEVICES=0`, with every model/Metal command
  serialized by `flock /tmp/ane-m1pro-metal.lock`.

The immutable SoundMind environment reported Python 3.11.2, MLX 0.31.2,
mlx-lm 0.31.3, torch 2.12.1, transformers 5.12.1, tokenizers 0.22.2,
safetensors 0.8.0, and huggingface-hub 1.20.1. The seven-file model snapshot
was 1,519,182,365 bytes with manifest SHA-256
`042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`;
311 safetensor weights contained 751,632,384 BF16 elements, and the MLX
runtime exposed 310 BF16 parameter tensors.

No package, stock site-package, model, oracle, gate, harness, accepted
benchmark, existing fixture, profile tool, command-buffer policy, Q/K
geometry, QMV, KV, SDPA, MLP, or lm-head path was changed.

## Decision protocol

### 1. Memory and reuse

Consulted `recipes/INDEX.md`, `EXPERIENCE.md`, BACKLOG M4QR, CAMPAIGNS Cell 14,
the campaign objective/plan, and the archived results for:

- `mlx-metal-megakernel-lite`;
- `mlx-metal-megakernel-b4-parity-repair`;
- `mlx-metal-qk-norm-rope`;
- `mlx-megakernel-variance-forensics`.

The implementation reused the accepted Q/K installer and product A/B harness
structure. It also reused the proven width-1024 TG128/four-read Metal
reduction and the existing stage-counter interposer. No alternate geometry or
second candidate was created.

### 2. Evidence

The inherited accepted trace named the bottleneck before coding:

- 626 dispatches/token on current Q/K;
- 56 residual `vv_Addbfloat16` dispatches;
- 57 remaining non-Q/K RMSNorm chains, each consisting of copy, square,
  row-reduction, and epilogue dispatches;
- replacing those 284 dispatches with 57 fixed calls would remove 227 and
  target 399 dispatches/token.

At the inherited calibrated 2.908506 μs/dispatch, the structural ceiling was
0.660231 ms/token, or 9.204% of the 7.173209 ms/token accepted confirmation.
The pre-registered 65% realization was 0.429150 ms/token, or 5.983%, above the
fixed 5% bar. This evidence came from the required omoe-profiling workflow;
Nsight Systems and Nsight Compute were not applicable to this Metal target.

The largest protected roles in the accepted trace were W8 QMV at 169 calls,
Q/K custom at 28, SDPA at 28, and KV copy at 56.

### 3. Falsifiable hypothesis

Composing the accepted Q/K engine with one width-1024, TG128, four-read Metal
residual/RMSNorm call at each remaining seam would replace 56 residual Adds
plus 57 four-dispatch norm chains with 56 fused and one plain custom call. The
mechanism prediction was exactly 626→399 dispatches while preserving 28 Q/K
custom calls with identical signatures, 169 W8 QMV calls, 28 SDPA calls, and
56 KV-copy calls. If that exact mechanism held, the candidate was predicted
to clear the 5% product bar.

The selected levers were reuse and epilogue fusion. Bitwidth, layout, graph,
command-buffer policy, MTL4, function stitching, ICB, Q/K, QMV, KV, SDPA, MLP,
and lm-head levers were not tried.

### 4. Try

The preserved candidate:

- installs the exact accepted `metal-qk-norm-rope` path first;
- patches only the inner Qwen3 model call;
- admits only B=1, L=1, cached BF16 decode at width 1024 and epsilon `1e-6`;
- requires all 57 existing FP32 norm-weight memos;
- uses one TG128/four-read threadgroup-local reduction per row;
- returns both live BF16 residual and normalized BF16 activation;
- captures the complete current-QK path as fallback;
- exposes a residual-only kill switch;
- retains process-local active/fallback and kernel create/recompile/cache-miss
  counters.

The real width-1024 failure fixture was copied exactly from the proven
TG128/four-read source and passed byte equality for accepted sum
`0x42f5fc93`, RMS factor `0x4038aa8c`, residual BF16 bits, and normalized BF16
bits. Focused tests also cover routing predicates, the kill switch, accepted
Q/K composition, and product-harness validation.

### 5. Judge

The quality gate passed, but the exact pre-product mechanism did not. Per the
pre-registered rule that any mechanism miss is terminal, the decision is
**STOP**, not MERGED-PARTIAL and not another candidate. Formal product samples
were never admitted; default graduation, confirmation, and progress-board
measurement were therefore not run.

Reopen only under a new task with pre-product route evidence that the fixed
composition actually produces exactly 399 dispatches, 56 fused plus one plain
residual/RMSNorm calls, removes all replaced grids, and preserves every
protected call count. A gate timing fluctuation alone is not reopening
evidence.

## Fresh accepted baseline

Before candidate measurement, the accepted default
`metal-qk-norm-rope` product harness produced post-first samples:

`[10.904738, 11.068731, 10.830365, 11.221366, 11.741887] ms/token`

The median was **11.068731 ms/token**, with peak memory 2,457,325,252 bytes.
This isolated baseline is provenance only, not a paired product denominator.

The accepted positive gate passed:

- teacher-forced top-1: 127/128;
- sequential B4: 64/64;
- split-prefill: 2/2;
- Paris probe: PASS;
- timing samples:
  `[10.947111, 11.073957, 11.485007, 10.918730, 11.113148]`;
- median: 11.073957 ms/token;
- peak memory: 2,457,325,420 bytes.

The accepted negative control was convicted at 0/128 and 0/64.

## True-null instrumentation floor

The sole measured accepted-vs-accepted null used two clean long-lived child
processes, one model load per arm, warmup order ABBA, and timed block orders
ABBA/BAAB/ABBA/BAAB/ABBA/BAAB.

- A median post-first: 8.513863520 ms/token;
- B median post-first: 8.535731957 ms/token;
- headline B/A: **1.002568568**, inside [0.98, 1.02];
- block ratios:
  `[0.995992050, 1.037789013, 1.030568105, 1.002828346, 0.998570760, 1.007906396]`;
- population block-ratio CV: **1.586178%**, below 5%;
- TTFT B/A disclosure: 1.025054650;
- request-e2e B/A disclosure: 1.005051447;
- dynamic validation: PASS, all 28 requests validated (4 warmups and 24 timed).

Every required route, wrapper create/recompile/cache-miss, MLX allocator, Metal
pipeline, host memory, RSS, load-average, rusage, context-switch, and page-fault
field was present. The null status was `PASS_INSTRUMENT_FLOOR`.

Two pre-measurement launch-plumbing attempts failed before child readiness,
warmup, or any timed request: first on direct script import and then on a
relative interposer/evidence path. Those path-only faults consumed no protocol
draw. After correction, the one measured null above was the sole draw; no
sample was retried, deleted, reordered, regrouped, or redrawn.

## Candidate gate and control

The one candidate positive gate passed:

- teacher-forced top-1: **127/128** (99.219%);
- sequential B4: **64/64**;
- split-prefill: **2/2**;
- Paris probe: PASS;
- timing samples:
  `[10.731557, 10.635974, 10.700155, 10.689798, 10.657423]`;
- median: **10.689798 ms/token**;
- peak memory: 2,457,325,420 bytes.

The required candidate negative control was correctly convicted at **0/128**
and **0/64**, printing `CONTROL PASS`.

These gate timings are correctness-run disclosures. They are not process-
isolated paired product evidence and are not used as a performance claim.

## Decisive mechanism evidence

The sole formal invocation first ran its mandatory clean mechanism trace. The
stage-counter capability was valid, and both arms loaded the same model
manifest once.

| Frozen mechanism condition | Accepted A | Candidate B | Result |
|---|---:|---:|---|
| total dispatches | 626 | 626 | FAIL; required B=399 |
| Q/K custom calls | 28 | 28 | PASS |
| residual/RMSNorm custom calls | 0 | 0 | FAIL; required B=57 |
| fused/plain residual split | 0 / 0 | 0 / 0 | FAIL; required B=56 / 1 |
| W8 QMV | 169 | 169 | PASS |
| SDPA | 28 | 28 | PASS |
| KV copy | 56 | 56 | PASS |
| old residual Add | 56 | 56 | FAIL; required B=0 |
| old norm copy | 57 | 57 | FAIL; required B=0 |
| old norm square | 57 | 57 | FAIL; required B=0 |
| old norm row-sum | 57 | 57 | FAIL; required B=0 |
| old norm epilogue | 57 | 57 | FAIL; required B=0 |

The complete protected kernel multiset was unchanged, the Q/K signature count
was preserved 28→28, and both arms had the identical kernel-sequence SHA-256
`23268a23017fd379a5f1a830584a5ac726758205606b2098699833d5eefb826e`.
Those facts show candidate B executed the accepted path, not the proposed
residual composition.

The structured checks were:

- PASS: accepted exact 626, protected multiset unchanged, Q/K 28→28,
  W8 QMV 169, SDPA 28, KV copy 56;
- FAIL: candidate exact 399, residual custom 56+1, old Add 56→0, and every old
  non-Q/K norm grid 57→0.

The harness emitted `STOP_MECHANISM`, set `product` to null, and exited before
formal product timing.

## Product metric

**Not measured.** `metric_after` is intentionally empty. No post-first B/A
ratio, six-block effects, product CV, product TTFT ratio, product request-e2e
ratio, default-on confirmation, or product latency claim exists for this
candidate.

## Recipe outcomes

- `residual-add-norm-fusion=DID_NOT_HOLD`: the structural headroom and fixture
  preconditions existed, but the composed candidate did not reach the live
  decode seams, so the predicted fusion mechanism did not manifest.
- `compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE`: this fixed custom
  Metal candidate did not use or test the compile-fusion lever.
- `cross-backend-norm-rope-cast-parity=HELD`: the real BF16/FP32 boundary
  fixture was byte-identical and the full candidate quality gate passed.
- `qk-norm-rope-fusion-under-graph=HELD`: the accepted Q/K engine remained
  active with the same 28 custom calls and identical signatures in both arms.

No new recipe was drafted. The result is a task-specific route-inactivity
reject, while the transferable fusion, parity, and Q/K lessons are already
covered by the four consulted recipes.

## Verification and artifacts

Final repository checks:

- `python -m omoe.smoke`: PASS before edits and after every edit;
- focused pytest: **12 passed**;
- candidate and benchmark `py_compile`: PASS;
- `git diff --check`: PASS;
- reference oracle, gate, harness, and accepted benchmark semantics: unchanged.

Orchestrator-owned evidence remains ignored and uncommitted:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `mlx-qk-residual-rmsnorm-true-null.json` | 348,425 | `3ef80c88cfe8de3f10b3c4839de894e721f3086e270a3cb5a21631dd37106a19` |
| `mlx-qk-residual-rmsnorm-product-ab.json` | 703,268 | `2e2f7bc590f4a626a5d84d841b0dda229d3649499f984f2974c8378c1d95cf31` |
| `mlx-qk-residual-rmsnorm-mechanism.json` | 659,326 | `6c493c94469bcb02a3d9848f47a87cfbd267a93b0c1d1f65ef0229b2933172e9` |
| mechanism A JSONL | 152,582 | `5afc8c19766c91405d66d952680d580e56d967dadf32cbc35faec5dcc22012c0` |
| mechanism B JSONL | 152,738 | `825dd9ebcb39715aaaf690312e6c27703935f4650f551ae6035853c45d2285a7` |

Worker-owned source, tests, fixture, and benchmark tooling are committed
separately from this report and the evidence. The stage-counter vendor source
was reused unchanged, so it has no worker diff.

TASK-DONE mlx-metal-qk-residual-rmsnorm-tg128
