---
slug: mlx-metal-megakernel-lite
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: sequential B4 moved below the frozen 64/64 floor to 63/64
metric_name: synchronized_decode_ms_per_token
metric_before: 12.165633
metric_after: 11.132931
metric_direction: lower
sla_target:
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: residual-add-norm-fusion=HELD;compile-fusion-of-parity-mandated-seams=HELD;weight-only-w8-scoped-by-m-metal=HELD
stop_reason: GATE_REGRESSION
summary: The Metal residual-add/RMSNorm boundary cleared its census and probe parity but failed the frozen sequential-B4 correctness floor, so it remains registered default-OFF.
---

# RESULT — `mlx-metal-megakernel-lite`

## Verdict

**STOP — `GATE_REGRESSION`.** The candidate gate printed **GATE PASS** at main
127/128, split-prefill 2/2, and Paris, but this TASK has a stricter frozen
candidate floor: sequential B4 must remain **64/64**. The candidate measured
**63/64**, so the optimization is rejected even though its synchronized timing
was favorable. The negative control convicted at 0/128 and 0/64.

The candidate remains registered and default-OFF. `DEFAULT_MLX_VARIANT` is
unchanged at
`cached-norm-rope-gate-up-compiled-w8-scoped-lmhead`. The exact product A/B was
not run: correctness failed before the product timer, and the repository law
forbids using speed to rescue a wrong candidate.

## 1. Memory — recipes and prior attempts

The fresh work followed the retained history instead of replaying it:

- `residual-add-norm-fusion` — **HELD**. Its conditional precondition held:
  this MLX decode path exposes serialized launch/reduction wall. It authorized
  the residual-plus-norm boundary only after the fresh 5% census.
- `compile-fusion-of-parity-mandated-seams` — **HELD**. The accepted cast and
  operation order was copied exactly at the Python/MSL boundary; the later B4
  failure confirms why a microbench cannot replace the model gate for a
  hand-written reduction.
- `weight-only-w8-scoped-by-m-metal` — **HELD**. The candidate calls the
  existing `w8-lmhead` installer, which calls the accepted M-scoped W8 path;
  W8 `quantized_matmul` remains M=1-only for transformer projections and the
  tied-table policy is unchanged.

`EXPERIENCE.md` and `runs/mlx-w8-elementwise/RESULT.md` record the relevant
prior stop: 225/959 dispatches removed by `mx.compile`, but only about 3.7% e2e.
That result was mechanism evidence, not authorization; all gate math below is
fresh on this task base.

## 2. Evidence — fresh current-default census

Environment for every remaining command after dispatch clarification:

- venv: `$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv`
- `ANE_MODEL_DIR`: pinned Qwen3-0.6B snapshot at revision
  `c1899de289a04d12100db370d81485cdf75e47ca`
- `TMPDIR=/tmp/ane-qwen3-06b-m1pro-codex56-xhigh`
- dispatch lease: `CUDA_VISIBLE_DEVICES=1`
- every Metal command held `/tmp/ane-m1pro-metal.lock`
- MLX 0.31.2, mlx-lm 0.31.3; no install, upgrade, or stock-package mutation

`python -m omoe.smoke` passed before implementation and after every edit.

### 2.1 Synchronized default baseline

Command: protected `omoe.bench_mlx`, B=1, prompt 512, output 128,
max-context 2048, warmup 2, repeats 5, shipping native default.

- raw post-first ms/token: **[13.061804, 12.425261, 11.132522, 11.454626,
  12.165633]**
- median: **12.165633 ms/token** (82.199 token/s)
- peak MLX memory: **2,457,325,268 bytes**

Artifact: `evidence/current-default-baseline.log`.

### 2.2 Steady graph census

Instrument: `mx.export_to_dot` over four consecutive real lazy decode graphs,
using the view classification from `scripts/mlx_decode_roofline_probe.py`.
Step 1 is a KV-growth step at 1,074 non-view primitives; steps 2–4 reproduce at
**962** and are the steady result.

| primitive / role | steady count |
|---|---:|
| `QuantizedMatmul` (W8 qmm, including tied head) | **169** |
| `AsType` | **113** |
| `Square` | **113** |
| `Sum` | **113** |
| compiled norm epilogue | **113** |
| residual `Add` | **56** |
| compiled RoPE arithmetic | 56 |
| compiled SwiGLU | 28 |
| `ScaledDotProductAttention` | **28** |
| attention/cache bucket (`SDPA` + `SliceUpdate` + `Concatenate` + gathers) | **144** |
| all compiled primitives | 197 |
| tiny elementwise bucket | 452 |
| views / metadata | 593 |
| total graph primitives | 1,555 |
| **non-view primitives** | **962** |

The current tied-lm-head default accounts for the small difference from the
older 959-node citation: it has 169 `QuantizedMatmul`, plus a `Quantize` and
additional gather bookkeeping.

### 2.3 Dispatch, reductions, row counts, and ceiling

The unchanged roofline probe's dependent-chain calibration measured:

- **2.908506 us/dependent dispatch**, R2 **0.998530**
- 0.389673 us/op host graph construction, R2 0.997904
- 1.988892 us/op independent-fanout contrast

A direct queue-saturated screen of the exact current BF16-to-FP32 square/sum
prologues at all 113 real call shapes measured median **0.775500 ms**. Raw ms:
**[0.929042, 0.748000, 0.787750, 0.745416, 0.775500, 0.732958,
3.199750, 0.845041, 0.755292]**. Its CV is 76.18%, so it is disclosed as a
directly measurable but noisy envelope and was not added to the recoverable
ceiling. The current 56 residual-plus-norm boundaries measured median
**0.931500 ms**, raw **[0.955709, 1.040459, 0.931500, 0.819541, 0.751250,
0.744208, 0.742792, 3.205166, 1.000125]**, with the same limitation.

Row accounting per token:

- width 1024: **56 residual/norm rows**, plus one standalone initial norm row
- width 128: **448 Q rows + 224 K rows = 672 rows**, issued by 56 norm calls

One live residual/norm boundary currently has five non-view launches: `Add`,
`AsType`, `Square`, `Sum`, and compiled epilogue. The proposed kernel must keep
one launch and the same reduction, so the conservative no-implementation
ceiling removes only four dispatch slots per boundary:

`56 * 4 * 2.908506 us = 0.651505 ms/token`

`0.651505 / 12.165633 = 5.355%`

Therefore **5.355% >= 5.0%**, and Step 1 authorized exactly one Metal family.
The reduction compute was deliberately not counted as removable.

Artifacts: `evidence/current-default-census.{py,json,log}`.

## 3. Hypothesis

> A fixed-width, one-threadgroup-per-row `mx.fast.metal_kernel` that returns the
> live BF16 residual and oracle-ordered normalized output will collapse each
> five-launch residual/norm seam to one launch, keep main 127/128 and B4 64/64,
> and move the balanced product headline to B/A <= 0.950 with all six blocks
> negative and CV <=3%.

The latency mechanism appears real, but the correctness claim was falsified.

## 4. Try — one custom Metal family

`omoe/mlx_candidate_metal_megakernel_lite.py` adds one external candidate and
`omoe/mlx_runner.py` adds one registry entry. The implementation:

1. reuses `omoe.mlx_candidate_w8_lmhead.install` verbatim, preserving W8-by-M,
   compiled RoPE, attention, cache, and tied-lm-head behavior;
2. supports only widths 128 and 1024;
3. uses one threadgroup per row and no global atomic/barrier;
4. returns both BF16 residual and normalized output;
5. keeps the ordered BF16 add -> FP32 square/sum -> mean/epsilon/precise-rsqrt
   -> FP32 weight epilogue -> BF16 cast sequence; and
6. keeps W8 qmm, attention, RoPE/cache writes, and LM head as separate MLX
   kernels.

Static threadgroup memory is **128 bytes** (32 FP32 partials). The public
`mx.fast.metal_kernel` API exposes no compiled register-count report; source
uses one FP32 accumulator plus scalar temporaries. All four tested threadgroup
sizes (32/64/128/256) compiled and executed on the M1 Pro, establishing their
legality. No cross-threadgroup progress assumption exists.

### 4.1 Required byte-parity and timing matrix

Inputs used real final/K RMSNorm weights and epsilon 1e-6. Activations covered
signed zero, BF16 subnormals, cancellation pairs, and moderate large
magnitudes. Every cell returned all four checks byte-identical: live residual,
normalized output, plain residual copy, and plain normalized output.

Medians below are synchronized op-filter milliseconds; the following bracket
is the full 12-sample raw series.

- width-1024 decode `[1,1,1024]`
  - TG32 0.302416: [0.235625, 0.219500, 0.387625, 0.259500, 0.317291, 0.254333, 0.235417, 0.292333, 0.932041, 0.315041, 0.312500, 1.028709]
  - TG64 0.264083: [0.448875, 0.546542, 0.283125, 0.264833, 0.226000, 0.249792, 0.235584, 0.310292, 0.253625, 0.270292, 0.260666, 0.263333]
  - TG128 0.240312: [0.248375, 0.230917, 0.240250, 0.240375, 0.277625, 0.232083, 0.223375, 0.210875, 0.199542, 0.250708, 0.252542, 0.285917]
  - **TG256 0.205271 selected**: [0.228166, 0.240208, 0.296625, 0.236833, 0.272833, 0.211791, 0.198750, 0.188709, 0.193375, 0.193917, 0.186500, 0.196333]
- width-1024 prefill `[1,512,1024]`
  - TG32 0.308521: [0.277542, 0.310417, 0.301917, 0.306625, 0.313833, 0.302458, 0.305000, 0.292500, 0.357625, 0.332875, 0.337333, 0.318375]
  - TG64 0.370626: [0.386500, 0.349833, 0.362791, 0.371084, 0.378542, 0.454334, 0.381791, 0.344000, 0.382750, 0.353417, 0.338166, 0.370167]
  - TG128 0.307792: [0.394750, 0.313500, 0.272292, 0.308584, 0.394125, 0.310041, 0.285666, 0.263875, 0.284084, 0.307000, 0.298292, 0.333417]
  - **TG256 0.297438 selected**: [0.292208, 0.251041, 0.247459, 0.257750, 0.316833, 0.260708, 0.337500, 0.288334, 0.387292, 0.338916, 0.307000, 0.302667]
- width-128 decode `[1,1,128]`
  - TG32 0.290625: [0.280125, 0.378042, 0.440667, 0.453958, 0.420625, 0.301125, 0.333959, 0.205084, 0.206667, 0.179834, 0.201917, 0.227583]
  - TG64 0.238395: [0.238125, 0.239416, 0.232583, 0.220042, 0.218416, 0.209584, 0.229000, 0.262208, 0.301875, 0.247083, 0.256625, 0.238666]
  - TG128 0.280791: [2.610750, 0.361958, 0.423208, 0.329458, 0.245250, 0.237291, 0.209083, 0.251041, 0.217625, 0.242292, 0.366083, 0.310542]
  - **TG256 0.228417 selected**: [0.220500, 0.236583, 0.271083, 0.196834, 0.198000, 0.188584, 0.180541, 0.223000, 0.257375, 0.262375, 0.233833, 0.267167]
- width-128 prefill `[1,512,8,128]`
  - TG32 0.380084: [0.511542, 0.454084, 0.730291, 2.685083, 0.383542, 0.306166, 0.294334, 0.376625, 0.315833, 0.334500, 1.536000, 0.371583]
  - TG64 0.655083: [0.404750, 0.378500, 0.414375, 0.382292, 0.717625, 0.896208, 0.580208, 1.932417, 4.108375, 0.855667, 0.592541, 0.721375]
  - TG128 0.683250: [0.615375, 0.433333, 0.982416, 0.751125, 0.399500, 0.816083, 0.888292, 0.786791, 0.545208, 0.762833, 0.576542, 0.516583]
  - **TG256 0.330146 selected**: [0.253583, 0.333833, 0.309250, 0.369833, 0.381625, 0.341708, 0.621333, 0.322750, 0.319292, 0.374500, 0.326459, 0.310958]

The timings are noisy synchronized microbench filters, but TG256 has the best
median in all four shapes. No sample was removed or retried. Artifact:
`evidence/metal-megakernel-lite-microbench.{py,json,log}`.

## 5. Verify and judge

Focused tests: `7 passed` in
`tests/test_mlx_candidate_metal_megakernel_lite.py`. Final smoke: **PASS**.

Positive gate, exact target/workload:

| stage | result | task floor | verdict |
|---|---:|---:|---|
| teacher-forced main | **127/128** | >=127/128 | PASS |
| sequential B4 | **63/64** | **64/64** | **FAIL** |
| split-prefill | 2/2 | 2/2 | PASS |
| Paris | `Paris` | `Paris` | PASS |
| gate's configured threshold | `GATE PASS` | >=98% | PASS |

Candidate timing raw: **[10.914870, 10.961039, 11.165737, 13.598711,
11.132931]**, median **11.132931 ms/token**, 89.824 token/s, peak MLX memory
**2,415,689,836 bytes**. Against the fresh default baseline this is 0.915113
(-8.49%), but it is a cross-command diagnostic, not the unrun product metric.

Negative control: **0/128 + 0/64, CONTROL PASS**.

### Why no product A/B

The front-matter product command was intentionally not run. The pre-registered
verdict says `STOP GATE_REGRESSION` when any accepted correctness stage moves
below its floor, and the one law says to verify correctness before trusting a
speedup. Running the expensive product timer after B4 fell from required 64/64
to 63/64 could not make this candidate eligible and would violate that ordering.
Accordingly, product headline, six block ratios/CV, TTFT, request-e2e, and
product peak memory are **not measured** rather than fabricated.

### Mechanism and reopen evidence

The microbench proved byte identity only over its probe set. The B4 model gate
found a trajectory value outside that set where the hand-written reduction
schedule is observably different. The implementation is therefore retained as
a runnable rejected hypothesis, not promoted.

Reopen only when a future task supplies both:

1. the exact failing B4 activation and its MLX `Sum` output as a regression
   fixture; and
2. a custom reduction schedule byte-identical on that fixture before another
   positive gate is authorized.

Changing the bar, ignoring the B4 stage, or citing the favorable 11.132931
ms/token number does not reopen it.

## 6. Delivery

Worker-owned source paths only:

- `omoe/mlx_candidate_metal_megakernel_lite.py`
- `omoe/mlx_runner.py` (one additive registry entry)
- `tests/test_mlx_candidate_metal_megakernel_lite.py`

All evidence stays ignored under `evidence/`; root `RESULT.md` remains
uncommitted for the orchestrator. No `runs/**` artifact was created or changed.

TASK-DONE mlx-metal-megakernel-lite
