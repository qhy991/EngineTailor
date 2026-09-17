---
slug: mlx-metal-qk-residual-rmsnorm-live-seam
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 1.0
metric_after: 1.0487706534603263
metric_direction: lower
sla_target: 0.950
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: residual-add-norm-fusion=DID_NOT_HOLD;compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE;cross-backend-norm-rope-cast-parity=HELD;qk-norm-rope-fusion-under-graph=HELD
stop_reason: STOP_PRODUCT sole formal draw measured B/A 1.048771 with two adverse blocks and 8.238% population ratio CV; the candidate remains default-OFF
summary: packed-embedding routing and the exact 626-to-399 mechanism passed, but the sole formal product draw was 4.88% slower and incoherent, so the live-seam variant is rejected default-OFF
---

# RESULT — packed-embedding residual MegaKernel live-seam repair

## Verdict

**STOP_PRODUCT.** The route repair was correct and the intended kernel reached
the live decode seam, but the only formal product draw failed the fixed latency
bar. The accepted native default remains `metal-qk-norm-rope`; no default
promotion, confirmation draw, or progress record was legal.

The paired product result moved post-first latency from **7.730667 to
8.107697 ms/token**, B/A **1.048770653** (4.877% slower). Only four of six
block effects were negative and population block-ratio CV was **8.2379%**, so
the draw missed the required B/A `<=0.950`, six negative blocks, and CV
`<=3%`. TTFT B/A `1.010394` and request-e2e B/A `0.972102` passed their
guardrails, but they cannot rescue the failed primary metric.

`regressions: none` means the accepted default was not changed. The candidate's
measured default-OFF product result is the rejection, not a shipped regression.

## Contract and target

`.task-contract.json` compiled as strict v2 with no warnings:

- model: `Qwen/Qwen3-0.6B` at
  `c1899de289a04d12100db370d81485cdf75e47ca`;
- hardware: Apple M1 Pro, 14-core `applegpu_g13s`, 16 GiB unified memory,
  Metal 4;
- workload: B=1 greedy no-think, prompt 512, output 128, max context 2048;
- accepted A: native `metal-qk-norm-rope`;
- candidate B: exactly `metal-qk-residual-rmsnorm-live-seam`;
- primary metric: paired post-first B/A, lower is better, six blocks, win bar
  `<=0.950`;
- physical lease: `CUDA_VISIBLE_DEVICES=0`; every model or Metal command held
  `/tmp/ane-m1pro-metal.lock`.

The immutable SoundMind environment reported Python 3.11.2, MLX 0.31.2,
mlx-lm 0.31.3, torch 2.12.1, transformers 5.12.1, tokenizers 0.22.2,
safetensors 0.8.0, and huggingface-hub 1.20.1. The seven-file model snapshot
was 1,519,182,365 bytes with manifest SHA-256
`042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`;
it contained 311 BF16 safetensor weights with 751,632,384 elements, and the MLX
runtime exposed 310 BF16 parameter tensors.

No package, stock site-package, shared wheel, model snapshot, oracle, gate,
harness, accepted benchmark/profile, accepted fixture, command-buffer policy,
Q/K, QMV, KV, SDPA, mask, MLP, lm-head, MTL4, function-stitching, or ICB path
was changed.

## Five-step decision protocol

### 1. Memory

Consulted `recipes/INDEX.md`, all four task-declared recipes, `EXPERIENCE.md`,
BACKLOG M4QRR, CAMPAIGNS Cell 14, the campaign objective/plan, the accepted
`runs/mlx-metal-qk-norm-rope/RESULT.md`, the rejected
`runs/mlx-metal-qk-residual-rmsnorm-tg128/RESULT.md`, and commit `21b961f`.

Commit `21b961f` was restored unchanged as the separate rejected
`metal-qk-residual-rmsnorm-tg128` variant, its TG128/four-read body, real
fixture, counters, tests, and product instrument. The archived verdict was not
renamed or overwritten.

### 2. Evidence

The task-pinned actual-MLX trace named the bottleneck before coding:

- accepted graph: 626 dispatches/token;
- 56 residual Adds;
- 57 remaining non-Q/K RMSNorm chains of four dispatches each;
- replacing those 284 dispatches with 56 fused plus one plain call removes 227
  and targets 399.

At the inherited calibrated 2.908506 us/dispatch, the structural ceiling was
0.660231 ms/token, 9.204% of the 7.173209 ms/token accepted confirmation. The
pre-registered 65% realization projected 0.429150 ms/token, 5.983%, above the
5% admission bar. This actual Metal trace was the `omoe-profiling` authority;
CUDA-only Nsight tools were not applicable.

### 3. Falsifiable hypothesis

The archived candidate was route-inactive because it tested resident embedding
storage for BF16. Replacing only that check with the dtype and width of the
live gathered activation would yield exactly one active model call and 57
custom calls per eligible token, cut the graph from 626 to 399 while preserving
all protected roles, retain the full gate, and realize at least 5% paired e2e
latency.

The sole lever was the packed-embedding-aware live route into the already fixed
TG128/four-read fusion. No second predicate, geometry, candidate, partial
scope, or post-result tuning was tried.

### 4. Try

`omoe/mlx_candidate_metal_qk_residual_rmsnorm_live_seam.py` aliases the
preserved Metal body and wrapper verbatim. It keeps the same B=1/L=1,
width-1024, cache, epsilon, 57 norm-memo, accepted-QK composition, and residual
kill-switch predicates. Only after those cheap checks does it inspect the live
activation; the one BF16 gather is carried into the candidate model walk so it
is not evaluated twice. Every miss calls the captured complete current-QK
fallback with the original arguments.

The task-specific product runner separates the one pre-gate mechanism trace
from product timing, then the exact contract product command revalidates and
consumes that write-once artifact. This enforces the frozen route -> mechanism
-> gate/control -> product order without changing the inherited child,
warmup, ABBA/BAAB sampling, timing, stage-counter, or dynamic-field semantics.

### 5. Judge

Diagnosis, fixture, true-null, route, mechanism, positive gate, and negative
control all passed. The sole product draw then failed three primary checks.
The decision is therefore **STOP**, not WIN, ENABLE, MERGED-PARTIAL, or a next
candidate. The live-seam module contains a REJECTED/default-OFF VERDICT block
with the deciding e2e numbers; both it and the archived route-inactive variant
remain runnable.

Reopening requires a new owner-authorized task with a changed,
repository-backed precondition that predicts a coherent product result; an
unchanged redraw, more repetitions, sample deletion/regrouping, or threshold
change is not reopening evidence.

## Frozen execution evidence

### Initial smoke, baseline, gate, and control

Initial and after-edit `python -m omoe.smoke` runs passed.

The fresh accepted product baseline (`metal-qk-norm-rope`) produced post-first
samples:

`[8.154828, 7.480308, 7.249634, 7.196119, 7.199182] ms/token`

Median was **7.249634 ms/token**, median TTFT 235.315875 ms, median request e2e
1157.917042 ms, and peak MLX memory 2,457,327,308 bytes. This isolated baseline
is provenance, not the paired acceptance denominator.

The accepted positive gate passed:

- teacher-forced top-1: 127/128;
- sequential B4: 64/64;
- split-prefill: 2/2;
- Paris: PASS;
- timing samples:
  `[10.282042, 10.166547, 10.129428, 10.197511, 10.238416]`;
- median: 10.197511 ms/token.

The accepted negative control was exactly 0/128 and 0/64. Two non-TTY launch
invocations completed without preserving buffered verdict output; the same
unchanged gate was observed authoritatively in a PTY at exit status zero. No
candidate or formal A/B sample existed at that point.

### Actual-model diagnosis

At the real post-prefill eligible decode seam:

- embedding class: `mlx.nn.layers.quantized.QuantizedEmbedding`;
- resident packed weight dtype/shape: `uint32`, `[151936,256]`;
- gathered activation dtype/shape: BF16, `[1,1,1024]`;
- cache predicates: all true;
- accepted norm memos ready: 57/57;
- archived `_model_ready`: false;
- every archived predicate except resident-storage-is-BF16: true.

This proved the pre-registered diagnosis exactly. One setup probe passed the
inner model where the archived helper expects the outer wrapper, and a second
inspected memos before prefill; neither reached an eligible decode judgment.
The recorded eligible-decode probe above used the same diagnosis and no
alternate cause.

### Fixed fixture and focused tests

Both the archived and live-seam modules reproduced the real width-1024 fixture
byte-identically, including accepted sum `0x42f5fc93`, RMS factor
`0x4038aa8c`, residual BF16 bits, and normalized BF16 bits.

Focused coverage included both variant identities, fixed TG128/four-read
geometry, live packed-storage routing, full fallback identity, cache/shape/
dtype/epsilon/memo predicates, accepted-QK-first composition, counters,
residual kill switch, write-once mechanism reuse, and dynamic schemas:
**20 passed**.

### Accepted-vs-accepted true null

The sole null used two clean long-lived children, one model load per arm, two
warmups per arm, then `ABBA,BAAB,ABBA,BAAB,ABBA,BAAB`:

- A/B median post-first: 7.326953 / 7.278916 ms/token;
- headline B/A: **0.993443741**, inside `[0.98,1.02]`;
- block ratios:
  `[0.981142081, 0.987244880, 0.990619890, 1.000008133, 1.039114784, 0.998700612]`;
- population ratio CV: **1.887918%**, below 5%;
- dynamic validation: PASS, all 28 requests.

All route, wrapper create/recompile/cache-miss, Metal, MLX allocator, RSS,
host memory, load, rusage, context-switch, and page-fault fields were present.
No sample was restarted, retried, deleted, reordered, regrouped, or redrawn.

### Actual `mlx_lm.generate_step` route probe

The matched one-eligible-token deltas were exact:

| Condition | active model | fallback model | custom | fused | plain |
|---|---:|---:|---:|---:|---:|
| candidate active | 1 | 0 | 57 | 56 | 1 |
| residual kill switch | 0 | 1 | 0 | 0 | 0 |

The callable was the actual `mlx_lm.generate.generate_step` on the pinned
candidate runtime.

### Decisive mechanism trace

| Frozen condition | Accepted A | Candidate B | Result |
|---|---:|---:|---|
| total dispatches | 626 | 399 | PASS |
| command buffers | 13 | 9 | disclosure |
| counter GPU duration | 6.628333 ms | 5.859876 ms | disclosure |
| Q/K custom | 28 | 28 | PASS |
| residual custom fused/plain | 0 / 0 | 56 / 1 | PASS |
| W8 QMV | 169 | 169 | PASS |
| SDPA | 28 | 28 | PASS |
| KV copy | 56 | 56 | PASS |
| old residual Add | 56 | 0 | PASS |
| old norm copy/square/sum/epilogue | 57 each | 0 each | PASS |

The evaluator reported all ten checks true. This proves the route/mechanism;
the lower diagnostic GPU duration is not a product speed claim.

### Candidate gate and exact control

The candidate positive gate printed `GATE PASS`:

- teacher-forced top-1: **127/128**;
- sequential B4: **64/64**;
- split-prefill: **2/2**;
- Paris: PASS;
- timing samples:
  `[9.420514, 9.885167, 9.997808, 9.742282, 9.469496]`;
- median: **9.742282 ms/token**.

The exact contract negative control was convicted at **0/128 + 0/64** and
printed `CONTROL PASS`. Gate timings are correctness-run disclosures, not the
paired product decision.

## Sole formal product draw

The exact contract command consumed the passing null and pre-gate mechanism
artifact, then used two clean long-lived children, two warmups/arm, and the six
frozen blocks. All raw samples and 28 dynamic request records are preserved.

| Block | Order | A median | B median | B-A ms/token | B/A |
|---:|---|---:|---:|---:|---:|
| 0 | ABBA | 9.266652 | 7.975892 | -1.290760 | 0.860709113 |
| 1 | BAAB | 7.713319 | 7.555895 | -0.157424 | 0.979590600 |
| 2 | ABBA | 7.914808 | 8.652729 | +0.737922 | 1.093233040 |
| 3 | BAAB | 9.355130 | 8.327674 | -1.027455 | 0.890171980 |
| 4 | ABBA | 7.554357 | 7.379066 | -0.175291 | 0.976796082 |
| 5 | BAAB | 7.885259 | 8.207888 | +0.322630 | 1.040915579 |

Across all 12 timed samples per arm:

- post-first A/B: **7.730667158 / 8.107696846 ms/token**;
- delta: **+0.377029689 ms/token**;
- B/A: **1.048770653**;
- block-ratio population CV: **8.237930%**;
- negative blocks: **4/6**;
- TTFT A/B: 731.391791 / 738.993813 ms, ratio **1.010393911**;
- request-e2e A/B: 1763.581146 / 1714.380438 ms, ratio
  **0.972101818**;
- dynamic validation: PASS, all 28 requests.

Frozen product checks:

- B/A `<=0.950`: FAIL;
- all six effects negative: FAIL;
- population CV `<=3%`: FAIL;
- TTFT ratio `<=1.03`: PASS;
- request-e2e ratio `<=1.03`: PASS.

The artifact status is `STOP_PRODUCT`. Per contract, there was no retry,
redraw, default promotion, bare-default gate/control, confirmation, or progress
recorder invocation.

## Recipe outcomes

- `residual-add-norm-fusion=DID_NOT_HOLD`: the exact 227-dispatch fusion and
  route mechanism manifested, but the pre-registered e2e realization did not;
  the sole product draw was slower and incoherent.
- `compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE`: this task reused a
  fixed custom Metal kernel and did not try compiler fusion.
- `cross-backend-norm-rope-cast-parity=HELD`: exact fixture bits and the full
  127/128, 64/64, 2/2, Paris gate held across the new live route.
- `qk-norm-rope-fusion-under-graph=HELD`: the accepted Q/K composition remained
  active at the exact same 28 custom calls and protected signature; its warning
  that launch-count mechanism alone does not decide e2e was reinforced.

No new recipe was drafted: the transferable mechanism is already captured by
the conditional residual-fusion and Q/K-fusion recipes, so a new task-outcome
file would duplicate rather than generalize knowledge.

## Validation, commits, and artifacts

Final checks:

- `python -m omoe.smoke`: PASS;
- focused pytest: 20 passed;
- strict v2 task contract: PASS;
- `py_compile`: PASS;
- `git diff --check` and staged diff check: PASS;
- candidate gate/control: GATE PASS / CONTROL PASS;
- null/route/mechanism: PASS / PASS / PASS;
- sole formal product: STOP_PRODUCT.

Worker commits:

- `f28fc2bf45d612a7b596243ca92042ce622a156b` — restored preserved rejected
  variant from `21b961f`;
- `aaebc0744aa608939c77d0f0a83d6673172f060c` — distinct live-seam candidate,
  focused tests, and frozen phase separation;
- final tree: `19c453c8e13e850da7e156e176da360447191bf4`.

Main orchestrator-owned artifacts remain ignored/uncommitted:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| pre-edit baseline | 9,648 | `873e7675c840e1b7ee7fb8a9dae517cb4c2b96552b95a17df7314210a685e7b5` |
| true null | 348,216 | `8cf0ffa2cecf593b564643c721629c19fd03625f6b15e80a08a41815f10ad2a0` |
| mechanism | 538,754 | `6f8887349c868b9b861e830a9b02f4a6b035912140fa6a17260796354cb8eca4` |
| mechanism A JSONL | 152,611 | `f14d592ce09719a0a17ac8a486fd1e9ce4e5cf28b6da41dfb69b35bdb0d59564` |
| mechanism B JSONL | 95,771 | `0bc5bf1a508d07190d58a43361f2e78ef51039d5e3556af09f64183fbbc73033` |
| formal product | 916,268 | `29e89198aa5beec35871e10c7768576616cb58c5e61e27efb446a12fab60cabe` |

`RESULT.md` and all evidence remain outside both worker commits, as required.

TASK-DONE mlx-metal-qk-residual-rmsnorm-live-seam
