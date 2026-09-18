---
slug: mlx-ab-instrument-repair
verdict: STOP
stop_reason: UNSTABLE_PRODUCT_AB
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: null_product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 1.0
metric_after: 1.001961
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: instrument repaired and gate bit-identical to the anchor, but the null A/B block dispersion breaches the contract's +/-0.02 per-block band in both runs (median is clean at 1.001961 / 1.000185)
---

# Instrument repaired; null median clean, per-block band not met

**Read this first.** Conditions (1) and (2) of the win bar are fully met — the
instrument runs unmodified and the gate is bit-identical to the anchor.
Condition (3) is a conjunction and its **second** clause fails: the median is
excellent but not all five block ratios land inside ±0.02, in either run. Per
the TASK's own verdict table that is `STOP / UNSTABLE_PRODUCT_AB`, not a
"close enough" ENABLE. **The packaging repair itself should still land** — see
[Recommendation](#recommendation-land-the-repair-separately-from-this-verdict).

## 1. The reproduced defect (verbatim)

On the unmodified tip `36e2c33`, `DEFAULT_MLX_VARIANT = "gemv-projection"`:

```
  File "omoe/bench_mlx_product_ab.py", line 400, in load_runtime_pair
    return validate_runtime_pair(pair)
  File "omoe/bench_mlx_product_ab.py", line 342, in validate_runtime_pair
    raise RuntimeError("arm A unexpectedly installed an external candidate")
RuntimeError: arm A unexpectedly installed an external candidate
```

Exit 1, no output JSON written. Raw: `evidence/product-ab.defect-repro.log`.
The campaign's entire acceptance surface was blocked on this.

## 2. The change — one file, additive

`git diff` touches **only** `omoe/mlx_runner.py` (+31/−1). No
`bench_*`/`gate_*`/`profile_*`/`harness.py`/`model.py`/fixture was opened for
write. `_variant_external_public_base` untouched; `gemv-projection` still
registered in `EXTERNAL_MLX_CANDIDATE_MODULES`.

1. New native spec `_variant_cached_norm_rope_gate_up()` =
   `_VariantSpec(oracle_rmsnorm=True, oracle_rope=True, cache_rope_tables=True,
   cache_norm_weight=True, fuse_gate_up=True)`, with a `VERDICT` docstring.
2. Registered as `"cached-norm-rope-gate-up"` in `MLX_VARIANTS` — **not** a key
   of `EXTERNAL_MLX_CANDIDATE_MODULES`, so arm A carries no
   `external_candidate_provenance`.
3. `DEFAULT_MLX_VARIANT = "cached-norm-rope-gate-up"`.

The arm-A invariant was **not** weakened, bypassed, or worked around — the
harness is unchanged and still rejects an external candidate on arm A. What
changed is that the accepted default is no longer *carried by* the staging
protocol meant for un-accepted code.

### Equivalence verified, not assumed

`_install_builtin_variant` under these flags installs
`_cached_weight_rmsnorm` on `[model.model.norm]` + per-layer
`input_layernorm / post_attention_layernorm / q_norm / k_norm`,
`_cached_table_rope` on per-layer `self_attn.rope`, and `_fused_gate_up_mlp` on
per-layer `mlp` — the *same three functions* on the *same instance sets* that
`omoe/mlx_candidate_gemv_projection.py`'s `_norm_instances` / `_rope_instances`
/ `_mlp_instances` patch. None of the three calls invokes `super()` (they fully
replace `__call__` and read only instance attributes), so stacking them over the
oracle-ordered base (arm B) and installing them directly (arm A) compute the
same values.

Cross-checked at runtime over both loaded models — `evidence/instrument-equivalence-check.log`:

```
DEFAULT_MLX_VARIANT = 'cached-norm-rope-gate-up'
is an external candidate key? False
gemv-projection still registered external? True
native arm external_candidate_provenance = None
instances compared: 169
__call__ identity mismatches native vs external: 0 []
native instances NOT carrying the expected reused call: 0 []
external instances NOT carrying the expected reused call: 0 []
STRUCTURAL EQUIVALENCE: PASS
```

## 3. Gate — bit-identical to the recorded anchor

`flock … python -m omoe.gate_mlx --model Qwen/Qwen3-0.6B --revision c1899de2… --prompt-tokens 512 --steps 128 --max-context 2048`

| stage | anchor (`mlx-tip-default-gate-anchor`) | this branch | |
|---|---|---|---|
| teacher-forced main | 126/128 = 98.438% | **126/128 = 98.438%** | identical |
| sequential B=4 | 63/64 = 98.438% | **63/64 = 98.438%** | identical |
| split-prefill equivalence | 2/2 (oracle_matches 2) | **2/2 (oracle_matches 2)** | identical |
| Paris probe | PASS | **PASS** (`The capital of France is **Paris**.`) | identical |
| negative control | 0/128, 0/64 convicted | **0/128, 0/64 convicted** | identical |
| `peak_memory_bytes` | 2305331268 | **2305331268** | byte-identical |
| variant string | `gemv-projection` | `cached-norm-rope-gate-up` | packaging only |

`GATE PASS top1=126/128`. Control: `CONTROL PASS: deliberately rolled candidate
logits were convicted by both teacher-forced stages`. Logs:
`evidence/gate-positive-repair.log`, `evidence/gate-negative-control-repair.log`.

No numerics changed. The identical `peak_memory_bytes` is an independent
signal that the same allocations happen in the same order.

Gate timing (`15.589446` ms/token here vs `18.977801` at the anchor) is **not**
a claim — different host load, and timing is not a gate criterion.

## 4. The null product A/B — the calibration

Instrument **ran unmodified to completion**, twice:
`status: MEASURED_PRODUCT_AB_EXACT`, `accepted_variant: cached-norm-rope-gate-up`,
`candidate_variant: gemv-projection`, `external_candidate_protocol_validated: true`.
Arm A and arm B are the same computation by construction, so the true ratio is
**1.000**.

### Primary run — `evidence/null-product-ab.json`

| block | order | B/A | Δ% | A ms/tok | B ms/tok |
|---|---|---|---|---|---|
| 0 | ABBA | 1.001961 | +0.196% | 12.376792 | 12.401063 |
| 1 | BAAB | 1.016569 | +1.657% | 12.301355 | 12.505178 |
| 2 | ABBA | 1.003794 | +0.379% | 12.420368 | 12.467488 |
| 3 | BAAB | **0.977182** | **−2.282%** | 12.736047 | 12.445439 | ← outside ±0.02 |
| 4 | ABBA | **0.977301** | **−2.270%** | 12.748065 | 12.458695 | ← outside ±0.02 |

- **median block B/A = 1.001961**, `|1 − median| = 0.001961` ✅ (bar ≤ 0.010)
- max `|1 − block|` = **0.022818** ❌ (bar ≤ 0.020), 2 of 5 blocks breach
- block **CV = 1.5700 %**, block mean 0.995361
- pooled (all-sample medians) 1.002882, +0.035699 ms/token
- arm A median post-first **12.386077**, arm B **12.421776** ms/token

### Confirmation run (the one budgeted extra) — `evidence/null-product-ab-confirm.json`

| block | order | B/A | Δ% | A ms/tok | B ms/tok |
|---|---|---|---|---|---|
| 0 | ABBA | 0.992445 | −0.755% | 12.363189 | 12.269788 |
| 1 | BAAB | 1.000185 | +0.019% | 12.334383 | 12.336666 |
| 2 | ABBA | 0.999054 | −0.095% | 12.339793 | 12.328124 |
| 3 | BAAB | **1.027326** | **+2.733%** | 12.290863 | 12.626719 | ← outside ±0.02 |
| 4 | ABBA | 1.002776 | +0.278% | 12.365453 | 12.399778 |

- **median block B/A = 1.000185**, `|1 − median| = 0.000185` ✅
- max `|1 − block|` = **0.027326** ❌, 1 of 5 blocks breaches
- block **CV = 1.1927 %**, block mean 1.004357
- pooled 1.000739, +0.009120 ms/token
- arm A median post-first **12.339793**, arm B **12.348912** ms/token

No outlier removal, no overwrite, no auto-retry. Both runs reported verbatim;
neither is averaged into the other. Combined 10-block median = 1.001073.

### Host-load provenance (never a gate)

| | load avg | Pageouts | Swapouts |
|---|---|---|---|
| primary pre | 5.82 5.41 5.80 | 184629 | 1249689 |
| primary post | 5.85 5.59 5.85 | 185133 | **1278009** |
| confirm pre | 5.07 5.41 5.77 | 185133 | 1278009 |
| confirm post | 4.93 5.29 5.70 | 185459 | 1278009 |

The primary run swapped out **+28,320 pages (~110 MiB)** and paged out +504
*during* the measurement. The confirmation run swapped out **0**. Another
worker was active on the box throughout (load ~5–6) — expected by design.

### What `|1 − median B/A|` means for this campaign

`|1 − median B/A|` is the floor below which this campaign **cannot** distinguish
a real effect. Measured: **0.0020** (primary) and **0.0002** (confirmation)
against a 5% bar (`B/A ≤ 0.950`) — a **~25×** and **~270×** margin on the
acceptance statistic. A phantom speedup for a no-op would bias every future
candidate in the same direction and no single-candidate run would reveal it.
**There is no such bias here:** across two independent runs the median sits on
either side of 1.000 and the outlier block **flips sign** (−2.28% then +2.73%).

## 5. My read: ordering, warm-up, or structural?

**Not structural.** The two arms are the same computation (§2, and 169/169
identical `__call__` objects). A structural bias would be one-signed and
reproducible; the outlier sign flipped between runs.

**Not warm-up.** Two warmups per arm precede block 0. The outliers are the
*late* blocks in the primary (3, 4) and a *middle* block in the confirmation (3).

**Not ordering.** Outliers appear in both `BAAB` (primary 3, confirm 3) and
`ABBA` (primary 4) blocks, and the two `BAAB` blocks of the primary run are the
two *extremes* (+1.66% and −2.28%) — ordering cannot produce both.

**It is host drift amplified by the block design.** In the primary run arm A's
per-block median drifts monotonically upward over the last three blocks
(12.420 → 12.736 → 12.748 ms/token) while arm B stays flat (~12.45), coincident
with the ~110 MiB of swap-out recorded above. Each block holds only **2 samples
per arm**, so a block ratio is a ratio of two 2-sample means; with ~1–2%
per-sample noise its expected dispersion is ~1.2–1.6% — exactly the measured CV.
A ±0.02 band on such a statistic is roughly a ±1.3σ gate, so **breaches are
expected at a non-trivial rate even from a perfect instrument**. That is why the
median-of-five is stable while individual blocks are not.

## 6. Follow-on I am NOT acting on (reported per TASK step 5)

`_variant_external_public_base` still returns `_variant_public()` (oracle
RMSNorm + RoPE only). Arm A is now native and carries, in addition, the
**memoized** seams and the **fused gate/up** MLP. So a *future* external
candidate built on that base would silently start without those three
behaviours, and its A/B would **understate** the candidate.

This did **not** affect the numbers above: `mlx_candidate_gemv_projection` is
self-contained — it installs `_cached_table_rope`, `_cached_weight_rmsnorm` and
`_fused_gate_up_mlp` itself — which is precisely why the null came out at
~1.000. That is an independent confirmation of the analysis.

**Recommendation (do not implement here):** require future external candidate
modules to be self-contained on the accepted base, as `gemv-projection` already
is. That is a documentation/protocol change with no behavioural risk, and it is
strictly safer than changing what `_variant_external_public_base` returns, which
would retroactively alter the base of archived candidates. The manager owns
scheduling this.

**Also observed, not acted on:** `_external_candidate_source_provenance` records
`"base_variant": DEFAULT_MLX_VARIANT`, so arm B's provenance now reads
`base_variant: "cached-norm-rope-gate-up"` while the factory actually used is
`_variant_external_public_base` (both visible in the same JSON). The field was
already wrong on the tip (it read `"gemv-projection"` for the gemv candidate);
my change does not introduce the defect but does move which wrong value it
prints. It is metadata only — no validator reads it — and fixing it is a third
edit outside this task's minimal scope.

## Recommendation: land the repair separately from this verdict

The `UNSTABLE_PRODUCT_AB` stop is about the **noise floor**, not about the
repair. Conditions (1) and (2) are met without qualification, and **reverting
`DEFAULT_MLX_VARIANT` re-instates the fail-closed defect that blocks every
acceptance decision in cell 11.** I recommend the manager land
`omoe/mlx_runner.py` as-is and treat the dispersion question as the follow-up:

1. **Land the packaging repair.** Gate bit-identical, control convicted,
   instrument operable, no numerics changed, no protected file touched.
2. **Decide the dispersion bar.** Either accept the median-of-five as the
   acceptance statistic (it is calibrated and unbiased: 0.0020 / 0.0002), or
   raise `samples_per_arm` in `omoe/bench_mlx_product_ab.py` so a block ratio
   is not a ratio of 2-sample means. The latter edits a protected file and is a
   manager decision.
3. **Re-run the null under lower memory pressure.** The primary run swapped
   ~110 MiB mid-measurement; the confirmation run swapped none and had the
   tighter CV (1.19% vs 1.57%).

Evidence that would reopen ENABLE: one null A/B with all five block ratios
inside ±0.02 and `|1 − median B/A| ≤ 0.010`, on this same unmodified
instrument. The confirmation run came within 0.0073 of that on its single
breaching block.

## This is a completed task, not an abandoned one

TASK.md defines **exactly three** terminal verdicts — `ENABLE`,
`STOP/INSTRUMENT_REPAIR_INFEASIBLE`, `STOP/UNSTABLE_PRODUCT_AB` — and its
closing instruction ("Commit `omoe/mlx_runner.py`, `RESULT.md`, and the raw
evidence JSON(s), then print the TASK-DONE line") sits after all three and is
**not conditioned on ENABLE**. It calls a STOP "a first-class outcome … worth
more than a fix that quietly changes what 'accepted' means". `TASK-DONE` below
therefore reports a finished task carrying a STOP verdict; it does **not**
claim the win bar was cleared. `win_bar_met: false` is the machine-readable
form of that.

The measurement budget is spent as specified — "Exactly ONE primary null
product A/B (+ ≤1 optional confirmation)" — so there is no remaining licence to
re-measure toward a passing band, and doing so would be the auto-retry the
noise budget forbids. The evidence is what it is: two runs, both clean at the
median, both breaching the per-block band.

**Conflict flagged for the supervisor.** The campaign addendum's generic STOP
guidance says "Keep the variant with a VERDICT docstring and env-gated OFF (no
default path change)." That does **not** apply here and must not be executed
mechanically: in this task the default path change *is* the repair, and
reverting it re-instates the fail-closed defect (§1) that blocks every
acceptance decision in cell 11. Hence `default_on: true` — behaviour is
unchanged and remains ON; only the packaging moved. `strategic_merge` is left
`false` because the addendum scopes that field to ENABLE; the merge
recommendation is deliberately prose, for a human, not an auto-merge trigger.

## Environment ambiguity (recorded per directive)

The dispatch directive exports `ANE_MODEL_DIR=$DATA/models/Qwen3-4B`,
but `.task-contract.json` targets `Qwen/Qwen3-0.6B`. `resolve_snapshot`
hard-rejects that mismatch. Per the directive's own clause that TASK.md is the
environment source of truth, `ANE_MODEL_DIR` was **unset** for every command;
the pinned snapshot `c1899de2…` resolved from the local HF cache. No install,
no upgrade, no download. Venv
`$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv` used unmodified
(python 3.11.2, mlx 0.31.2, mlx-lm 0.31.3, transformers 5.12.1).

## Budget and hygiene

- Wall: ~25 min (bar ≤3h). Source files changed: **1** (`omoe/mlx_runner.py`).
- GPU invocations, all under `flock /tmp/ane-m1pro-metal.lock`: 1 defect repro,
  1 structural equivalence check, 1 positive gate, 1 negative control,
  1 primary null A/B, 1 budgeted confirmation. Within budget.
- No sidecar, no admission wait, no host monitor, no
  `quiescent_metal_measure.py`, no `pip install`.
- `python -m omoe.smoke` → **SMOKE PASS** before and after the edit.
- All artifacts under the worktree `evidence/` only; nothing written to
  `runs/mlx-ab-instrument-repair/`.

TASK-DONE mlx-ab-instrument-repair
