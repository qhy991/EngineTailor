---
slug: mlx-tip-default-gate-anchor
verdict: STOP
stop_reason: UNSTABLE_PRODUCT_AB
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: tip_default_direct_locked_product_post_first_ms_per_token
metric_before:
metric_after: 12.348367
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: tip default gemv-projection GATE PASSes (126/128, B4 63/64, split-prefill 2/2, Paris) with control convicted and bare-default path proven identical, and both absolute anchors are recorded — but the NULL product A/B could not run at all: commit 69c8fc5 makes omoe.bench_mlx_product_ab fail closed with "arm A unexpectedly installed an external candidate", so the campaign's acceptance instrument is inoperable and its noise floor is UNMEASURED.
---

# RESULT — gate + anchor the new tip default; calibrate the acceptance metric

**Verdict: STOP / `UNSTABLE_PRODUCT_AB`.** Win-bar conditions (1) and (2) are
met. Condition (3) — the null product A/B — **cannot be evaluated**, because the
A/B harness raises a fail-closed guard before taking a single measurement. This
is a measurement-surface finding and it is decisive: the campaign's 5% bar is
not merely uncalibrated, the instrument that would apply it does not currently
run at all.

This task changed **no source**. `git diff -- omoe/ tests/ scripts/` is empty;
only `RESULT.md` and new `evidence/` files were added.

## 0. Environment, tip, and one recorded ambiguity

| item | value |
|---|---|
| `git rev-parse HEAD` | `69c8fc59382776e417baaae9a3361a152dc9768c` |
| `DEFAULT_MLX_VARIANT` | `gemv-projection` (confirmed at runtime) |
| `python -m omoe.smoke` (before) | **PASS** |
| `python -m omoe.smoke` (after) | **PASS** |
| python / mlx / mlx-lm | 3.11.2 / 0.31.2 / 0.31.3 |
| transformers / torch | 5.12.1 / 2.12.1 |
| safetensors / tokenizers / hf-hub | 0.8.0 / 0.22.2 / 1.20.1 |
| `mx.device_info()` | Apple M1 Pro, `applegpu_g13s`, 17179869184 B memory, max working set 12713115648 B |
| model snapshot | `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` |
| snapshot manifest sha256 | `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840` |
| candidate module sha256 | `fefa87255ead4efc8b2c4bf548c0e32315a869ec75b135ca22e40acc4b0ece05` |

`omoe.smoke` reports `flashinfer SKIP (No module named 'flashinfer')` — expected
and correct on a Metal box; it is a CUDA-only op. Nothing was installed,
upgraded, or removed.

**Recorded ambiguity (dispatch env vs TASK.md).** The dispatch directive sets
`ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`, but this task's contract
target is `Qwen/Qwen3-0.6B`. `omoe/mlx_runner.py:resolve_snapshot` rejects that
combination outright:

```
ValueError: ANE_MODEL_DIR names a different repository than --model:
  '/mnt/OS-oKqEXySb/models/Qwen3-4B' != 'Qwen/Qwen3-0.6B'
```

The predecessor worker hit exactly this (inherited
`evidence/product-ab.config-error-prerun.log`). Per the directive's own
"honor TASK.md as the environment source of truth" clause, **every command in
this task ran with `ANE_MODEL_DIR` unset**; the 0.6B snapshot resolves from the
local HF cache at the pinned revision, so no download and no install was needed.
`TMPDIR` was set as directed. Flagging for the manager: the box-level 4B default
is incompatible with every 0.6B task and will keep costing workers a run.

**Inherited-evidence note.** `evidence/` already contained tracked artifacts from
the predecessor task (`ane-mlx-direct-gemv-remeasure`, commit `00a7fe1`):
`gate-positive.log`, `gate-negative-control.log`, `product-ab.json`,
`product-ab.stdout.log`, `host-load-{pre,post}.txt`,
`product-ab.config-error-prerun.log`. **None of those are mine.** All artifacts
from this task use distinct `tip-default-*` / `null-*` filenames so no
predecessor evidence was overwritten. All writes went to the worktree
`evidence/` only — never `runs/<slug>/` (the artifact-hygiene rule that
escalated M3G).

## 1. Gate on the tip default + negative control + bare-default path — PASS

All three invocations ran under `flock /tmp/ane-m1pro-metal.lock`; lock wait was
**0.03 s** each, so no other worker held the Metal device during the gates.

| stage | `--candidate-variant gemv-projection` | **bare default (no flag)** | `--negative-control` |
|---|---|---|---|
| main teacher-forced top-1 | **126/128** | **126/128** | **0/128** (FAIL, as required) |
| sequential B4 | **63/64** (98.438%) | **63/64** (98.438%) | **0/64** (FAIL, as required) |
| split-prefill equivalence | 2/2 | 2/2 | — |
| Paris probe | PASS (`The capital of France is **Paris**.`) | PASS (identical text) | — |
| verdict | **GATE PASS** | **GATE PASS** | **CONTROL PASS — convicted** |
| `candidate_ready variant=` | `gemv-projection` | `gemv-projection` | `gemv-projection` |
| gate-internal median ms/token | 18.222184 | 18.401817 | — |

**Condition (1) is met.** The bare-default invocation resolves to
`variant=gemv-projection` and produces counts *identical* to the explicit flag,
which is the direct proof the task asked for: the default gate path now gates
gemv-projection, and it gates it green. `main` is **not** shipping an
unverified default — the correctness half of the tip flip is sound.

Reference backend for all three: PyTorch/MPS, `validated_snapshot_dtype=BF16`.
Both teacher-forced stages convicted the deliberately rolled logits, so the gate
retains discriminating power on the tip default (it is not passing vacuously).

Evidence: `evidence/tip-default-gate-positive.log`,
`evidence/tip-default-gate-bare-default.log`,
`evidence/tip-default-gate-negative-control.log`.

## 2. Absolute anchors on the tip default (direct, locked, single-arm)

Two invocations, one each, both locked.

**`omoe.bench_mlx` (synchronized)** — `evidence/tip-default-bench-sync.log`

| metric | value |
|---|---|
| median synchronized ms/token | **15.477310** |
| samples | 15.487678, 15.384475, 15.477310, 15.383224, 15.685115 |
| sd / CV / spread | 0.123050 / **0.795%** / 1.951% |
| tokens/s | 64.611 |
| peak MLX memory | 2305331268 B (2.147 GiB) |

**`omoe.bench_mlx_product` (public `generate_step` product path)** —
`evidence/tip-default-product.json`, `evidence/tip-default-product.log`

| metric | value |
|---|---|
| **median post-first ms/token (primary metric)** | **12.348367** |
| samples | 12.348367, 12.415248, 12.346141, 12.264536, 12.757998 |
| sd / CV / spread | 0.192881 / **1.552%** / 3.996% |
| median TTFT ms | 235.932584 (CV 0.800%) |
| median e2e ms | 1804.175250 (CV 1.287%) |
| post-first tokens/s | 80.982 |
| peak MLX memory | 2305333316 B (2.147 GiB) |
| status | `MEASURED_CANDIDATE_PRODUCT_EXACT` |

**Condition (2) is met.** Placed against the required references:

| reference | ms/token | this tip (product 12.348 / sync 15.477) |
|---|---|---|
| Ollama 0.32.3 BF16 GGUF **exploratory** anchor | 20.081241 | product −38.5%, sync −22.9% |
| recorded `public` synchronized | 22.170 | sync −30.2% |
| recorded `gemv-projection` synchronized (predecessor) | 18.965 | sync **−18.4%** |

**These absolutes are an anchor and a sanity check, not a merge denominator —
stated explicitly as the task requires.** The decisive evidence for that caveat
is in the last row: the *same variant, same model, same revision, same box*
measured 18.965 ms/token synchronized in the predecessor campaign and 15.477
today. Nothing about the code changed; the host load did (predecessor pre-run
load average 23.01, this task's 15.74→14.55). An 18% swing in the absolute from
host contention alone, on an unchanged binary, is far larger than the campaign's
5% win bar. Cross-session absolutes on this workstation cannot arbitrate a
merge. This reconfirms M1P/M1R rather than contradicting them.

The Ollama 20.081241 figure is used **only** as an ordering reference and is
never an acceptance bar, per its exploratory status.

## 3. NULL product A/B — the instrument does not run (the finding)

The contract `benchmark_command` was run **once, verbatim**, under the lock
(lock wait 0.03 s; wall 7.89 s). It did not produce a ratio. It raised:

```
  File "omoe/bench_mlx_product_ab.py", line 780, in main
    pair = load_runtime_pair(
  File "omoe/bench_mlx_product_ab.py", line 400, in load_runtime_pair
    return validate_runtime_pair(pair)
  File "omoe/bench_mlx_product_ab.py", line 342, in validate_runtime_pair
    raise RuntimeError("arm A unexpectedly installed an external candidate")
RuntimeError: arm A unexpectedly installed an external candidate
```

`evidence/null-product-ab.json` **does not exist** — the process died before any
measurement, so there is no output file to report. Raw stdout:
`evidence/null-product-ab.stdout.log`.

### Required verbatim reporting

- **median block B/A ratio: UNMEASURED** — no block completed.
- **all five block ratios: UNMEASURED** — no block completed.
- **block CV: UNMEASURED.**
- **per-arm post-first ms/token: UNMEASURED.**
- host-load snapshots (provenance only, never gated):
  - PRE `2026-07-24T23:07:44Z` — load averages **15.74, 8.16, 6.50**
  - POST `2026-07-24T23:07:52Z` — load averages **14.55, 8.15, 6.51**
  - (`evidence/null-ab-host-load-pre.txt`, `evidence/null-ab-host-load-post.txt`)
- **did another worker hold the Metal lock?** No. Lock wait was 0.03 s on this
  run and on all five GPU invocations in this task, so contention played no part
  in any result here. The failure is not a contention artifact.

### Root cause — deterministic, structural, and not repairable by this task

Arm A is hard-wired to the tip default (`bench_mlx_product_ab.py:381` — the
exact line TASK.md flags):

```python
accepted = runtime_loader(snapshot, variant=DEFAULT_MLX_VARIANT)
```

`validate_runtime_pair` then enforces two invariants that commit `69c8fc5` made
**mutually unsatisfiable**:

```python
if pair.accepted.variant != DEFAULT_MLX_VARIANT:
    raise RuntimeError("arm A must be the accepted public variant")     # 310
...
if pair.accepted.runner.external_candidate_provenance is not None:
    raise RuntimeError("arm A unexpectedly installed an external candidate")  # 342
```

The first demands arm A **be** `DEFAULT_MLX_VARIANT`; the second demands it **not**
be an external candidate. Verified statically:

```
EXTERNAL_MLX_CANDIDATE_MODULES = {'gemv-projection': 'omoe.mlx_candidate_gemv_projection',
                                  'fusion': ..., 'attention-kv': ...}
DEFAULT_MLX_VARIANT = gemv-projection
default IS an external candidate -> True
```

Since the default *is* now a registered external candidate, no arm A can satisfy
both. Three consequences:

1. **This is not specific to the null case.** Arm A is loaded from
   `DEFAULT_MLX_VARIANT` regardless of `--candidate-variant`, and the failing
   check does not reference the candidate at all. **Every**
   `bench_mlx_product_ab` invocation on tip `69c8fc5` raises before measuring —
   for `fusion` and `attention-kv` too. The campaign's paired-A/B acceptance
   instrument is *inoperable*, not merely biased.
2. **There is no CLI escape.** The arg parser exposes `--model`, `--revision`,
   `--prompt-tokens`, `--steps`, `--max-context`, `--candidate-variant`,
   `--output`. There is **no `--accepted-variant`**; arm A is not configurable.
   No worker-side invocation can produce a valid A/B on this tip.
3. **The predecessor's 0.955886 is now irreproducible.** That measurement was
   `A=public, B=gemv-projection` (inherited `evidence/product-ab.stdout.log`,
   line 2). The flip changed arm A from `public` to `gemv-projection`, so the
   comparison that produced the campaign's headline ratio can no longer be
   expressed by this harness at all.

### Interpretation the task requires me to state

`|1 − median B/A|` is the floor below which this campaign cannot distinguish a
real effect. **That floor is currently UNMEASURED, and until it is measured the
5% win bar (B/A ≤ 0.950) is not safe to apply** — not because it is known to be
wrong, but because the instrument that would apply it does not execute. No
future WIN claim on this campaign can cite `bench_mlx_product_ab` until the
harness is repaired, and any WIN claim that does cite it should be treated as
unsupported.

**The one genuinely reassuring reading:** the harness failed **closed**. The
exact catastrophe TASK.md was written to catch — "arm A is wrong … every later
verdict is wrong in the same direction and nobody would notice" — did **not**
happen. The arm-A provenance guard (line 342) refused to measure a mis-specified pair rather
than silently returning a plausible, biased ratio. The measurement surface
behaved correctly under a tip change that invalidated its premise. The bug is
that the tip flip landed without updating the harness's model of what arm A is,
not that the harness is untrustworthy.

### Dispersion I *can* report — explicitly NOT the requested noise floor

For provenance only, the single-arm repeat dispersion measured today:

| series | CV | spread (max−min)/median |
|---|---|---|
| product post-first ms/token | 1.552% | 3.996% |
| product TTFT | 0.800% | 1.904% |
| product e2e | 1.287% | 3.272% |
| synchronized ms/token | 0.795% | 1.951% |
| gate-internal ms/token (flagged / bare) | 1.779% / 2.512% | 4.200% / 6.101% |

**This is not a substitute for the null A/B and must not be used as one.** It is
*within-invocation, single-arm* dispersion. It contains none of the effects the
null A/B exists to expose: arm ordering (ABBA/BAAB), warm-up asymmetry between
arms, cross-arm cache state, or structural paired-metric bias. A harness could
show 0.8% single-arm CV and still carry a 1.5% phantom paired effect. I did not
manufacture a substitute measurement, and the noise floor stays UNMEASURED.

I did **not** spend the one optional confirmation invocation. The failure is a
deterministic source-level guard, proven by reading the code and by a static
check of the registry; re-running would reproduce the identical exception and
buy nothing. Budget consumed: 1 null A/B (failed), 1 synchronized bench, 1
product bench, 1 positive gate, 1 negative control, 1 bare-default gate — all
within the contract's limits. Total wall well under the 2 h cap.

## 4. What would reopen this

The repair is a source change on the acceptance surface, which this
`change_class: measurement` task is forbidden to make. **Escalating to the
manager.** Any one of these reopens it:

1. **Teach the harness that the default may be an external candidate** — relax
   the line-342 invariant to "arm A's provenance must match `DEFAULT_MLX_VARIANT`"
   instead of "arm A must have no external provenance", keeping fail-closed
   behaviour for a genuinely mismatched arm A. This is the minimal fix and
   preserves the guard's intent.
2. **Add an explicit `--accepted-variant`** so arm A is declared at the call
   site rather than inferred from a module global — this also makes the
   predecessor's `A=public, B=gemv-projection` comparison expressible again, and
   removes the class of failure where a tip flip silently redefines every A/B.
3. **Revert `DEFAULT_MLX_VARIANT` to `public`** and keep gemv-projection
   default-OFF, restoring the harness's original premise. Note the correctness
   case for the flip is *proven green* by §1, so this would be a
   measurement-driven revert, not a correctness one.

After any of these, re-run this exact task: the null A/B must return
`|1 − median block B/A| ≤ 0.010` with all five ratios inside ±0.02 before the
campaign spends budget on speed candidates.

## 5. Variants

**None.** This is a `change_class: measurement`, read-only task; no variant was
authored, so there is no `VERDICT` docstring to record. `DEFAULT_MLX_VARIANT`
was not touched. No oracle, gate, harness, or fixture was edited.

## 6. Evidence index (all under worktree `evidence/`)

| file | contents |
|---|---|
| `env-manifest.txt` | python/mlx/mlx-lm/transformers/torch/safetensors/tokenizers/hf-hub, `mx.device_info()`, default variant, HEAD |
| `tip-default-gate-positive.log` | positive gate, `--candidate-variant gemv-projection` |
| `tip-default-gate-bare-default.log` | gate with **no** `--candidate-variant` (default-path proof) |
| `tip-default-gate-negative-control.log` | negative control, convicted |
| `tip-default-bench-sync.log` | `omoe.bench_mlx` synchronized anchor + BENCHMARK_JSON |
| `tip-default-product.json`, `.log` | `omoe.bench_mlx_product` absolute anchor (primary metric) |
| `null-product-ab.stdout.log` | the failed null A/B, full traceback (no `.json` — died pre-measurement) |
| `null-ab-host-load-pre.txt`, `-post.txt` | host-load provenance around the null A/B |

Pre-existing predecessor artifacts (`gate-positive.log`,
`gate-negative-control.log`, `product-ab.json`, `product-ab.stdout.log`,
`host-load-pre.txt`, `host-load-post.txt`,
`product-ab.config-error-prerun.log`) were left untouched.

TASK-DONE mlx-tip-default-gate-anchor
