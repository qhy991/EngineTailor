---
slug: mlx-w4-mlp-gap-recensus
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: combined_gate_up_down_w4_incremental_savings_fraction_of_current_decode
metric_before: 0.0
metric_after: 0.08979815692850959
metric_direction: higher
sla_target: 0.05
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD;decode-m1-gemv-vs-e2e-hbm=HELD
summary: Native W4 showed 8.98% apparent MLP headroom, but the frozen five-round sign and CV stability criteria failed, so current-tip W4 headroom is not authorized.
---

# STOP / ATTRIBUTION_UNSTABLE — current-tip native W4 MLP gap recensus

## Outcome

The single pre-registered formal recensus is **STOP /
ATTRIBUTION_UNSTABLE**. Group sizes 64 and 128 both produced an apparent
combined W8-to-W4 `gate_up + down` saving above 5% of the same-session decode
wall, but neither group size passed the frozen stability gate:

- W4 was not faster than W8 in all five rounds for both roles.
- Every role's W4/W8 population CV was far above the required 5% (24.06% to
  48.41%).
- No sample was removed and no retry was run.

Therefore this run does **not** authorize a later custom Metal W4 consumer and
does **not** establish a mandatory stable native-W4 microbaseline. It makes no
product WIN or quality claim. The native model/default path is unchanged.

The durable measurement script is
`scripts/mlx_w4_mlp_gap_recensus.py`, committed as `cb094e9`. Runtime evidence
is preserved, ignored and uncommitted at
`evidence/mlx-w4-mlp-gap-recensus.json`.

## Contract and provenance

- Contract mode: v2; `.task-contract.json` warnings: none. There was no legacy
  ambiguity to resolve.
- Model: `Qwen/Qwen3-0.6B`, revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Resolved snapshot:
  `$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`.
- Snapshot manifest SHA-256:
  `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`
  (7 files, 1,519,182,365 bytes, BF16 checkpoint).
- Device: Apple M1 Pro, `applegpu_g13s`, 14-core GPU, 16 GiB unified memory.
- Frozen packages consumed without mutation: Python 3.11.2, MLX 0.31.2,
  mlx-lm 0.31.3.
- Default variant:
  `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead`.
- Accepted W8 policy confirmed from the runner: affine, 8 bits, group size 64,
  quantized only for `M <= 1`; 28 layers.
- Dispatch lease: `CUDA_VISIBLE_DEVICES=0`; no CUDA vendor probe was run.
- Formal-run host provenance: pre-run load averages
  `15.35 / 22.34 / 29.07`; post-run `11.14 / 20.78 / 28.31`. The raw
  `uptime` and `vm_stat` snapshots are retained in the JSON as disclosure only;
  they were not used for admission, deletion, or retry.
- Worker budget: approximately 15 minutes wall, zero model candidates, one new
  measurement script, one formal recensus, one positive gate, and one negative
  control; within the `<=3h` contract.

## MEMORY — consulted recipes

`weight-only-w8-scoped-by-m-metal=HELD`.

The target still satisfies the recipe's measured M=1 bandwidth regime, and the
accepted runner exposed the exact recipe-backed W8 policy: affine W8 at M=1,
BF16 at M>1, group size 64. The script consequently reused the accepted
group-64 packed tensors rather than inventing another layout, used the real
fused gate/up tensor, and measured W4 realization instead of projecting from
the byte ratio. The recipe's warning that W4 can be dequant-limited remains the
right decision rule, but this run's W4/W8 ratios were too unstable to quantify
that realization authoritatively.

`decode-m1-gemv-vs-e2e-hbm=HELD`.

Its ANTI lesson constrained the claim: isolated M=1 role timing is only a
microbenchmark ceiling. The script weighted all 28 real layer calls, divided
the role saving by a same-session product-wall baseline, and the final judge
remains `omoe.gate_mlx`. No local GEMV number was promoted into a product WIN
or used to justify custom-kernel implementation.

No new recipe was drafted: the formal outcome establishes instability on this
host/run, not a new mechanism that predicts transfer.

## EVIDENCE — measured bottleneck and headroom

The required profiling protocol was read from
`.agents/skills/omoe-profiling/SKILL.md`. The task contract explicitly reuses
the applicable current-model/hardware attribution rather than spending this
measurement budget on a redundant full profile:

- `runs/mlx-decode-roofline-attribution/RESULT.md` measured host graph build +
  submit at **10.407 ms/token (67.5%)** and all projection GEMVs at
  **7.314 ms/token (47.4%)**.
- The exact MLP byte roles are the fused `gate_up` tensor at
  **352,321,536 BF16 bytes/token** and `down` at
  **176,160,768 BF16 bytes/token**, each called 28 times.
- The cited prior W8-to-W4 ceiling was `0.400 + 0.224 = 0.624 ms/token`,
  **5.61%** of the then-current 11.117 ms/token wall. That was the measured
  recoverable share that justified this focused current-tip recensus.

The new script reused the protected `omoe.mlx_runner.benchmark_decode` for the
wall baseline and the accepted runner's real tensors for exact-shape role
timing. It did not edit any profile, benchmark, harness, gate, or oracle file.

## HYPOTHESIS

Falsifiable claim: for at least one of affine group sizes 64 or 128, native W4
will be faster than native W8 for both `gate_up` and `down` in all five
interleaved rounds; each role's W4/W8 population CV will be at most 5%; and the
combined incremental W8-to-W4 saving will be at least 5% of the same-session
native-default decode wall.

The hypothesis was **falsified on stability**, even though its raw magnitude
condition was observed.

## TRY — exact formal measurement

Command:

```text
flock /tmp/ane-m1pro-metal.lock python scripts/mlx_w4_mlp_gap_recensus.py --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --prompt-tokens 512 --steps 128 --max-context 2048 --repeats 5 --group-sizes 64,128 --output evidence/mlx-w4-mlp-gap-recensus.json
```

The one synchronized native-default baseline used warmup 2 and repeats 5:

```text
samples_ms_per_token =
  [15.970306433, 16.226076118, 15.979837929, 15.924828087, 15.042499016]
median = 15.970306433 ms/token
throughput = 62.616206157 token/s
```

Each role measurement used a deterministic BF16 M=1 activation and the exact
accepted real weights. `gate_up` retained the default's
`concat(gate_proj, up_proj, axis=0)` `[6144,1024]` layout; `down` used
`[1024,3072]`. Each reported role time already includes all **28 calls per
decode token**. A timed gate/up arm queued `6 * 28 = 168` matmuls and a timed
down arm queued `12 * 28 = 336`; the queue multiplier is divided back out.
Arms ran BF16, W8, W4 in that order for each of five rounds after one untimed
warm-up per arm.

### Group size 64

| role (28 calls/token) | BF16 ms/token, rounds 1–5 | W8 ms/token, rounds 1–5 | W4 ms/token, rounds 1–5 |
|---|---|---|---|
| `gate_up` | 3.083715, 3.491354, 3.284687, 3.600139, 3.832201 | 2.390493, 1.193208, 2.089792, 1.732035, 1.972062 | 1.379771, 2.085750, 1.407618, 1.286931, 1.415458 |
| `down` | 1.712118, 1.565562, 1.642615, 1.803760, 1.995813 | 1.163274, 1.531194, 1.449493, 1.161406, 1.376271 | 0.833802, 0.652038, 0.783938, 0.646945, 0.483753 |

| role | median BF16 ms | median W8 ms | median W4 ms | W4/W8 ratios, rounds 1–5 | ratio median | population CV | W4 faster all 5? |
|---|---:|---:|---:|---|---:|---:|---|
| `gate_up` | 3.491354 | 1.972062 | 1.407618 | 0.577191, **1.748018**, 0.673569, 0.743017, 0.717755 | 0.717755 | **48.409982%** | no |
| `down` | 1.712118 | 1.376271 | 0.652038 | 0.716772, 0.425836, 0.540836, 0.557035, 0.351496 | 0.540836 | **24.058416%** | yes |

Weighted median role saving:

```text
gate_up = 1.972062500 - 1.407618167 = 0.564444333 ms/token
down    = 1.376270833 - 0.652038167 = 0.724232667 ms/token
combined fraction
        = (0.564444333 + 0.724232667) / 15.970306433
        = 0.080692065 = 8.0692065%
```

Magnitude ≥5%: yes. Frozen sign/CV stability: **fail**.

### Group size 128

| role (28 calls/token) | BF16 ms/token, rounds 1–5 | W8 ms/token, rounds 1–5 | W4 ms/token, rounds 1–5 |
|---|---|---|---|
| `gate_up` | 3.033382, 3.551937, 3.351562, 3.848924, 3.782187 | 2.408923, 1.917132, 3.483965, 2.797062, 2.758681 | 1.248729, 2.285229, 1.039354, 1.601132, 2.044195 |
| `down` | 1.571316, 1.561847, 1.275163, 1.233746, 1.884226 | 1.449326, 1.124698, 1.138240, 1.136983, 0.948083 | 0.498587, 0.860427, 0.936340, 0.571049, 1.015688 |

| role | median BF16 ms | median W8 ms | median W4 ms | W4/W8 ratios, rounds 1–5 | ratio median | population CV | W4 faster all 5? |
|---|---:|---:|---:|---|---:|---:|---|
| `gate_up` | 3.551937 | 2.758681 | 1.601132 | 0.518376, **1.192004**, 0.298325, 0.572433, 0.741004 | 0.572433 | **45.052427%** | no |
| `down` | 1.561847 | 1.136983 | 0.860427 | 0.344013, 0.765029, 0.822621, 0.502249, **1.071306** | 0.765029 | **36.253019%** | no |

Weighted median role saving:

```text
gate_up = 2.758680500 - 1.601132000 = 1.157548500 ms/token
down    = 1.136982667 - 0.860427083 = 0.276555583 ms/token
combined fraction
        = (1.157548500 + 0.276555583) / 15.970306433
        = 0.089798157 = 8.9798157%
```

Magnitude ≥5%: yes. Frozen sign/CV stability: **fail**.

## VERIFY — unchanged acceptance authority

Initial, post-edit, and final `python -m omoe.smoke` runs all printed
`SMOKE PASS`.

Positive gate command:

```text
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx
```

Result:

- Teacher-forced top-1: **127/128 = 99.219%, PASS**
- Sequential B4: **64/64 = 100%, PASS**
- Split prefill: **2/2, PASS**
- Paris probe: **PASS**
- Timing samples:
  `16.033194, 15.364128, 15.369050, 15.425495, 15.498112 ms/token`
- Gate timing median: **15.425495 ms/token**
- Final authority: **GATE PASS**

Exact negative-control command:

```text
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx --negative-control --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --prompt-tokens 512 --steps 128 --max-context 2048
```

The deliberately rolled logits were convicted at **0/128** teacher-forced and
**0/64** sequential batch: `CONTROL PASS`.

The gate baseline moved from the same-session script's 15.970306 ms/token to
the later gate's 15.425495 ms/token; there is no candidate arm and therefore no
product before→after speedup. Both measurements run the unchanged native
default. Correctness remains exactly at the task's locked 127/128, 64/64, 2/2,
and Paris floor.

## JUDGE

**STOP / ATTRIBUTION_UNSTABLE.**

The raw 8.07% and 8.98% apparent savings cannot be accepted because the
pre-registered all-round sign and ≤5% population-CV conditions fail at both
group sizes. The correct action is to stop, not select the more favorable
group, delete an outlier, or rerun.

No model candidate was tried, so TASK.md explicitly waives a variant VERDICT
docstring. No default changed and no custom kernel was implemented.

Evidence that would reopen the direction: a separately authorized future
measurement with a changed, measured precondition—such as a device-side timing
facility that removes host scheduling attribution—must still retain all five
formal rounds and meet the same all-round sign, ≤5% per-role population-CV,
and ≥5% same-session decode-wall conditions. This task's formal run is not
retried or auto-respawned.

TASK-DONE mlx-w4-mlp-gap-recensus
