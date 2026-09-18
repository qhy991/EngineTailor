---
slug: mlx-affine-w6-qmm-search
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: best_stable_affine_w6_incremental_savings_fraction_of_current_decode
metric_before: 0.0
metric_after: 0.0
metric_direction: higher
sla_target: 0.05
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD;decode-m1-gemv-vs-e2e-hbm=HELD
summary: Native affine W6 produced no stable role at either group size, so frozen profile-authorized headroom is 0% and no model candidate is legal.
---

# STOP / PROFILE_UNSTABLE — native affine-W6 candidate search

## Outcome

The sole formal real-weight profile returned **STOP / PROFILE_UNSTABLE**.
None of the fourteen role/group cells passed the frozen combination of:

1. W6 faster than W8 in all five formal rounds; and
2. population CV of the five paired W6/W8 ratios at most 5%.

Observed ratio CVs ranged from **10.233656%** (`o_proj`, group 64) to
**52.343223%** (`lm_head`, group 128). Several cells also contained one or
more W6-slower rounds. Therefore both same-group stable scopes are empty, the
primary metric is exactly **0.0%** against a 5.0% bar, and the completed
profile pre-registered **zero** candidate policies.

TASK.md consequently forbids creating `w6-scope-a` or `w6-scope-b`, running a
candidate gate/control, or running product A/B. No W6 model variant was
attempted, no default changed, and no model-path source was edited.

The worker-owned artifact is the reproducible profiler
`scripts/mlx_w6_affine_profile.py`. Runtime evidence remains ignored and
uncommitted at `evidence/mlx-w6-affine-profile.json`.

## Contract and provenance

- Contract mode: v2; `.task-contract.json` warnings: none. There is no legacy
  ambiguity.
- Model: `Qwen/Qwen3-0.6B`, revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Resolved snapshot:
  `$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`.
- Snapshot manifest SHA-256:
  `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`
  (7 files, 1,519,182,365 bytes, 311 BF16 tensors / 751,632,384
  elements).
- Device: Apple M1 Pro, `applegpu_g13s`, 14-core GPU, 16 GiB unified
  memory.
- Frozen environment: Python 3.11.2, MLX 0.31.2, mlx-lm 0.31.3. No
  package or stock site-package was mutated.
- Default:
  `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead`.
- Accepted W8 policy: native affine, 8 bits, group size 64, transformer
  projections quantized at M=1, tied table quantized through
  `mlx.nn.QuantizedEmbedding`.
- Dispatch lease: `CUDA_VISIBLE_DEVICES=0`. No CUDA or vendor probe was run;
  every model/Metal command held `/tmp/ane-m1pro-metal.lock`.
- The formal profile consumed one profiler, one native-default median-of-5,
  one five-round W8/W6 sweep at each of two group sizes, zero model
  candidates, zero candidate gates, and zero product A/B runs.

## MEMORY — consulted recipes

`weight-only-w8-scoped-by-m-metal=HELD`.

The target still has the recipe's M=1, weight-bandwidth-sensitive decode shape,
and the accepted lane exposes the exact native group-64 W8 packed tensors. The
profile therefore reused those packs verbatim, preserved fused `gate_up` and
tied `lm_head` orientations, created W6 only from the same immutable BF16
checkpoint tensors, and measured realization instead of extrapolating from
nominal storage.

`decode-m1-gemv-vs-e2e-hbm=HELD`.

The ANTI lesson constrained the claim: isolated role timing is an admission
filter, not a product win. Every role was weighted by its real calls per decode
token, potential savings were divided by a same-session full decode wall, and
the frozen stability tests ran before candidate construction. No favorable
local median was promoted into a model claim.

No new recipe is drafted. This run observes unstable attribution but does not
identify a new causal mechanism that predicts transfer; padding the recipe
index with an outcome would weaken it.

## EVIDENCE — bottleneck and measured headroom

The profiling decision tree in `.agents/skills/omoe-profiling/SKILL.md` was
followed at the op-role altitude required by TASK.md. The existing first-party
roofline attribution named projection GEMVs as the byte-addressable bucket:
group-64 W8 projections cost **4.086558811 ms/token**, while affine storage
permits an 8.65% dispatch ceiling for W6. The fresh profile tested whether the
native W6 kernel realizes that nominal byte reduction stably.

The same-session native-default decode baseline used warmup 2 and five
synchronized samples:

```text
samples_ms_per_token =
  [11.695708331, 11.552531496, 11.414491803, 10.963558394, 11.085563976]
median = 11.414491803 ms/token
throughput = 87.607930098 token/s
peak memory = 2,457,325,268 bytes
```

At group size 64, the largest W8 microbench roles were fused `gate_up` at
**1.635646 ms/token (14.33% of the same-session wall)**, tied `lm_head` at
**1.163369 ms/token (10.19%)**, and `down` at **0.851837 ms/token (7.46%)**.
These are independent exact-role timings and are not asserted to sum into
product wall. Their purpose is to measure recoverable W8-to-W6 scope under the
frozen paired tests.

Every transformer role contains all 28 real layer calls; `lm_head` contains
its one real call. A timed pass queues enough complete role passes to move
approximately 2 GB, then divides by that queue multiplier. Inputs are
deterministic BF16 M=1 activations. Weights, layouts, orientations, shapes, and
call counts are the accepted real model's.

### Group size 64

| role | calls | W8 ms/token | W6 ms/token | Δ W8−W6 ms | W6/W8 ratios, rounds 1–5 | median ratio | pop. CV | stable |
|---|---:|---:|---:|---:|---|---:|---:|---|
| `q_proj` | 28 | 0.381586 | 0.364528 | +0.017058 | 0.960505, 1.255070, 0.751656, 1.000428, 0.950380 | 0.960505 | 16.356243% | no |
| `k_proj` | 28 | 0.178943 | 0.184282 | −0.005339 | 1.076079, 1.031295, 0.786208, 1.222721, 0.996427 | 1.031295 | 13.799177% | no |
| `v_proj` | 28 | 0.251581 | 0.241143 | +0.010438 | 0.987973, 0.955571, 0.818822, 0.882495, 1.149244 | 0.955571 | 11.664866% | no |
| `o_proj` | 28 | 0.542095 | 0.479500 | +0.062595 | 0.945266, 0.704516, 0.775539, 0.835617, 0.757519 | 0.775539 | 10.233656% | no |
| `gate_up` | 28 | 1.635646 | 1.332632 | +0.303014 | 0.687309, 0.862258, 0.921356, 0.825984, 1.000955 | 0.862258 | 12.158893% | no |
| `down` | 28 | 0.851837 | 0.730385 | +0.121452 | 0.601502, 0.718431, 1.200647, 0.846353, 0.918721 | 0.846353 | 23.709600% | no |
| `lm_head` | 1 | 1.163369 | 1.125792 | +0.037577 | 0.961337, 0.764635, 0.943302, 1.192087, 0.757457 | 0.943302 | 17.237077% | no |

| role | W8 packed bytes/token | W6 packed bytes/token | W8 GB/s at median | W6 GB/s at median |
|---|---:|---:|---:|---:|
| `q_proj` | 62,390,272 | 47,710,208 | 163.503 | 130.882 |
| `k_proj` | 31,195,136 | 23,855,104 | 174.330 | 129.449 |
| `v_proj` | 31,195,136 | 23,855,104 | 123.996 | 98.925 |
| `o_proj` | 62,390,272 | 47,710,208 | 115.091 | 99.500 |
| `gate_up` | 187,170,816 | 143,130,624 | 114.432 | 107.404 |
| `down` | 93,585,408 | 71,565,312 | 109.863 | 97.983 |
| `lm_head` | 165,306,368 | 126,410,752 | 142.093 | 112.286 |

Stable roles: none. Summed stable saving: **0.0 ms/token = 0.0%**.

### Group size 128

| role | calls | W8 ms/token | W6 ms/token | Δ W8−W6 ms | W6/W8 ratios, rounds 1–5 | median ratio | pop. CV | stable |
|---|---:|---:|---:|---:|---|---:|---:|---|
| `q_proj` | 28 | 0.450491 | 0.478664 | −0.028173 | 1.288392, 1.002754, 0.992894, 1.113986, 1.327249 | 1.113986 | 12.233226% | no |
| `k_proj` | 28 | 0.265792 | 0.194562 | +0.071230 | 0.732009, 0.695042, 0.777500, 0.961965, 1.032160 | 0.777500 | 15.832655% | no |
| `v_proj` | 28 | 0.243305 | 0.232818 | +0.010487 | 0.983822, 0.799786, 1.153150, 0.725352, 0.995014 | 0.983822 | 16.335027% | no |
| `o_proj` | 28 | 0.485139 | 0.496917 | −0.011778 | 0.985772, 1.178580, 0.696130, 1.129243, 1.115610 | 1.115610 | 17.091621% | no |
| `gate_up` | 28 | 1.557674 | 1.209458 | +0.348216 | 1.149913, 0.752521, 0.731573, 0.746256, 0.950705 | 0.752521 | 18.833746% | no |
| `down` | 28 | 0.677351 | 0.646979 | +0.030372 | 0.996721, 0.900547, 0.761507, 0.879213, 1.096352 | 0.900547 | 12.198020% | no |
| `lm_head` | 1 | 1.160571 | 1.132530 | +0.028041 | 0.949597, 0.756668, 1.885555, 1.671340, 0.312288 | 0.949597 | 52.343223% | no |

| role | W8 packed bytes/token | W6 packed bytes/token | W8 GB/s at median | W6 GB/s at median |
|---|---:|---:|---:|---:|
| `q_proj` | 60,555,264 | 45,875,200 | 134.421 | 95.840 |
| `k_proj` | 30,277,632 | 22,937,600 | 113.915 | 117.894 |
| `v_proj` | 30,277,632 | 22,937,600 | 124.443 | 98.522 |
| `o_proj` | 60,555,264 | 45,875,200 | 124.820 | 92.320 |
| `gate_up` | 181,665,792 | 137,625,600 | 116.626 | 113.791 |
| `down` | 90,832,896 | 68,812,800 | 134.100 | 106.360 |
| `lm_head` | 160,444,416 | 121,548,800 | 138.246 | 107.325 |

Stable roles: none. Summed stable saving: **0.0 ms/token = 0.0%**.

All five raw W8 and W6 milliseconds, paired savings, effective bandwidth
samples, queue multipliers, exact shapes, packed provenance, host snapshots,
and calculations are retained in the evidence JSON. No sample was removed and
the formal profile was not repeated.

## HYPOTHESIS

Falsifiable claim: native affine W6 will reduce realized packed-weight time
enough that at least one group size has a coherent role scope where every
included role beats W8 in all five rounds, each W6/W8 population CV is at most
5%, and the summed incremental saving is at least 5% of the same-session
default decode wall.

The claim was **falsified on stability** before magnitude could authorize a
scope. Raw favorable medians are not admissible because no role satisfies the
frozen paired test.

## TRY — sole formal profile

Exact command:

```text
flock /tmp/ane-m1pro-metal.lock python scripts/mlx_w6_affine_profile.py --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --prompt-tokens 512 --steps 128 --max-context 2048 --repeats 5 --group-sizes 64,128 --output evidence/mlx-w6-affine-profile.json
```

The profiler reused public MLX 0.31.2 `mx.quantize` and
`mx.quantized_matmul`; it wrote no custom Metal kernel. Group-64 W8 packs came
directly from the accepted runner. Group-128 W8 and all W6 packs came from the
same real BF16 weights. The tied BF16 table was loaded directly from the
immutable safetensors checkpoint because the accepted default correctly
releases its BF16 copy; dequantizing W8 into the W6 source would have measured
the wrong experiment.

## VERIFY — unchanged default authority

Pre-edit, post-edit, and final `python -m omoe.smoke` runs printed
`SMOKE PASS`. Static syntax, contract-parser, judge-unit, evidence-math,
and `git diff --check` audits also passed.

The configured unchanged default-path gate ran under the Metal lock:

```text
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx
```

Result:

- Teacher-forced top-1: **127/128 = 99.219%, PASS**
- Sequential B4: **64/64 = 100%, PASS**
- Split prefill: **2/2, PASS**
- Paris probe: **PASS**
- Timing samples:
  `11.363574, 11.223056, 11.769783, 10.832895, 10.583061 ms/token`
- Gate median: **11.223056 ms/token**
- Final authority: **GATE PASS**

This is a no-candidate default-path integrity check, not a W6 acceptance
result. The contract guardrail:

```text
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx --negative-control --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --prompt-tokens 512 --steps 128 --max-context 2048
```

convicted deliberately rolled logits at **0/128** teacher-forced and **0/64**
sequential batch: `CONTROL PASS`.

## JUDGE

**STOP / PROFILE_UNSTABLE.**

No candidate exists, so there is no candidate `VERDICT` docstring to register.
Creating a placeholder variant would violate Stage 1 and turn a rejected
profile into an unmeasured model experiment.

Evidence that would reopen the direction is a separately authorized task with
a measured precondition change, such as device-side per-role timing that
removes host scheduling attribution. It must retain all five formal rounds and
the same all-round sign, population-CV, same-session wall-share, full
gate/control, and balanced product criteria. This formal profile is not
retried, redrawn, or auto-respawned.

TASK-DONE mlx-affine-w6-qmm-search
