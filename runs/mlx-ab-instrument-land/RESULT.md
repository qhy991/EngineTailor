---
slug: mlx-ab-instrument-land
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: null_product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 1.0
metric_after: 0.992908
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: instrument restored and operable, gate bit-identical to the anchor (126/128, 63/64, 2/2, Paris) with control convicted 0/128+0/64, null A/B median block B/A 0.992908 (|1-median| 0.0071 <= 0.010) at block CV 0.3976% (<= 3.0%)
---

# The A/B instrument lands: gate bit-identical, null median 0.9929, block CV 0.398%

All three ENABLE conditions are met on the primary run.

| Win-bar condition | Bar | Measured (primary) | |
|---|---|---|---|
| (1) `bench_mlx_product_ab` runs unmodified | completes | completed, `status=MEASURED_PRODUCT_AB_EXACT` | PASS |
| (2) gate identical to anchor + control convicted | 126/128, 63/64, 2/2, Paris; 0/128+0/64 | 126/128, 63/64, 2/2, Paris; 0/128+0/64 | PASS |
| (3a) \|1 − median block B/A\| | ≤ 0.010 | **0.007092** | PASS |
| (3b) block CV | ≤ 3.0% | **0.3976%** | PASS |

`win_bar_met: false` is correct and intended: this is not a latency claim. The
change is packaging only — the default's *behaviour* is unchanged and stays ON —
so it lands as `strategic_merge`. **Why it is a durable direction:** the campaign
has no acceptance surface at all without an operable product A/B, and `main`
currently ships an instrument that fails closed on arm A.

## 1. The source: restored bit-identically, not redesigned

```bash
git checkout task/mlx-ab-instrument-repair -- omoe/mlx_runner.py
```

Verified rather than assumed:

- worktree `omoe/mlx_runner.py` sha256 `7e2ad601…2ed6a` **==** the
  `task/mlx-ab-instrument-repair` blob sha256. Byte-identical.
- `git diff HEAD --stat` → `omoe/mlx_runner.py | 32 +++-`, **+31/−1, one file**.
  No `bench_*`, `gate_*`, `profile_*`, `harness.py`, `model.py`, or fixture was
  opened for write.
- `_variant_external_public_base` body sha256 is **identical to main's**
  (`8d454b0a…b594c`) — untouched, still `return _variant_public()`.
- `gemv-projection` is still registered in `EXTERNAL_MLX_CANDIDATE_MODULES`
  (`omoe/mlx_runner.py:51`).
- `DEFAULT_MLX_VARIANT = "cached-norm-rope-gate-up"` (`omoe/mlx_runner.py:46`) —
  a `MLX_VARIANTS` key that is **not** an `EXTERNAL_MLX_CANDIDATE_MODULES` key,
  so arm A carries no `external_candidate_provenance`.

The change is the additive one TASK.md specifies: new
`_variant_cached_norm_rope_gate_up()` spec (`oracle_rmsnorm`, `oracle_rope`,
`cache_rope_tables`, `cache_norm_weight`, `fuse_gate_up`) with its `VERDICT`
docstring, its `MLX_VARIANTS` registration, and the default flip. Nothing else.

The arm-A invariant was **not** weakened or bypassed — `omoe/bench_mlx_product_ab.py`
is unchanged and still rejects an external candidate on arm A. What moved is that
the accepted default is no longer *carried by* the staging protocol meant for
un-accepted code.

`python -m omoe.smoke` → **PASS** before measuring and again at close-out
(`evidence/smoke-pre.log`, `evidence/smoke-post.log`).

## 2. Gate + control: bit-identical to the anchor

One positive gate, one negative control, both under `flock`.

| Stage | Anchor | This run | |
|---|---|---|---|
| `teacher_forced` | 126/128 (98.438%) | **126/128 (98.438%)** | PASS |
| `batch_sequential` B4 | 63/64 (98.438%) | **63/64 (98.438%)** | PASS |
| `split_prefill_equivalence` | 2/2 full==incremental, 2/2 oracle | **2/2, 2/2** | PASS |
| `paris` | "The capital of France is **Paris**." | identical text | PASS |
| `negative_teacher_forced` | 0/128 | **0/128** | convicted |
| `negative_batch` | 0/64 | **0/64** | convicted |

```
GATE PASS top1=126/128 median_ms_per_token=18.213005
CONTROL PASS: deliberately rolled candidate logits were convicted by both teacher-forced stages
```

Raw: `evidence/gate-mlx-positive.log`, `evidence/gate-mlx-negative-control.log`.
Both logs now report `variant=cached-norm-rope-gate-up` where the anchor reported
`variant=gemv-projection` — that is the packaging move, and every judged count is
unchanged. **No deviation anywhere**, so `INSTRUMENT_REPAIR_INFEASIBLE` does not apply.

One non-judged difference worth recording: the gate's *timing* line reads
18.213 ms/token here vs 15.695 in the archived anchor (+16%). The gate's timing
block is not part of its verdict and not the task's metric, and the A/B run
minutes later measured 15.41 ms/token on the same arm — so this is host state
during that one gate invocation (the box was under memory pressure, see §5), not
a property of the restored source.

## 3. Null product A/B — the judged measurement

Primary run, executed once, no retry, no overwrite, no outlier removal
(`evidence/null-product-ab.json`):

| block | order | arm A ms/tok | arm B ms/tok | B/A | dev |
|---|---|---|---|---|---|
| 0 | ABBA | 15.408663 | 15.346276 | 0.995951 | −0.405% |
| 1 | BAAB | 15.401434 | 15.399562 | 0.999878 | −0.012% |
| 2 | ABBA | 15.426483 | 15.308239 | 0.992335 | −0.767% |
| 3 | BAAB | 15.387170 | 15.278042 | 0.992908 | −0.709% |
| 4 | ABBA | 15.613990 | 15.450075 | 0.989502 | −1.050% |

- **median block B/A = 0.992908**, \|1 − median\| = **0.007092** ≤ 0.010 → PASS
- **block CV = 0.3976%** ≤ 3.0% → PASS
- per-arm post-first medians: **A 15.410258**, **B 15.346276** ms/token;
  arm-median B/A = 0.995848 (B−A = −0.063983 ms/token)
- per-arm block CV: A 0.6093%, B 0.4512%
- `status: MEASURED_PRODUCT_AB_EXACT`; arm A `variant=cached-norm-rope-gate-up`
  role `accepted`, arm B `variant=gemv-projection` role `external_candidate`

The instrument ran **unmodified to completion** — condition (1) — and the two
packagings agree to within 0.7% at the median, which is the independent
cross-check the task wanted.

### Confirmation run (characterization only — the verdict is judged on the primary)

The contract budgets one confirmation; I spent it because all five primary blocks
shared the same sign, and I wanted to separate drift from a real offset
(`evidence/null-product-ab-confirm.json`):

| block | order | B/A | dev |
|---|---|---|---|
| 0 | ABBA | 0.993529 | −0.647% |
| 1 | BAAB | 0.999048 | −0.095% |
| 2 | ABBA | 0.995697 | −0.430% |
| 3 | BAAB | 0.974026 | **−2.597%** |
| 4 | ABBA | 0.993021 | −0.698% |

median **0.993529** (\|1 − median\| = 0.006471 ≤ 0.010), block CV **0.9904%** ≤ 3.0%.
Both bars pass again. Combined 10-block median **0.993275**, combined CV 0.7289%.

### The removed ±0.02 per-block band was indeed a specification error

Confirmation block 3 lands at **−2.597%** — outside ±0.02 — in a run whose block
CV is under 1% and which was measured **solo**. That is the decisive evidence: the
old band breaches even under the quietest conditions this campaign has achieved,
in one of two runs, while the judged median sits at 0.9935. Retiring it in favour
of `CV ≤ 3.0%` was correct, and this task reproduces the failure mode
independently rather than merely inheriting the predecessor's claim.

### An honest caveat the bar does not capture

Both of this session's medians read **B ≈ 0.7% faster** (−0.709%, −0.647%), while
both archived medians read B marginally *slower* (+0.196%, +0.018%). Across all
four sessions the median deviation has sd **0.4599%** and range **0.905%** — a
session-level term larger than the within-session block CV. So the block CV
understates run-to-run reproducibility. Within this run the effect is resolvable
(mean −0.589%, se 0.177%), and it survives order counterbalancing (ABBA blocks
−0.740%, BAAB −0.361%, counterbalanced −0.551%), so it is not purely position
drift. It stays comfortably inside the ≤0.010 bar, and the four-session sign
disagreement says the two packagings have no consistent ordering — but the
campaign should quote **±0.7–0.9%** as the instrument's practical session-level
resolution, not ±0.4%.

## 4. Provenance (recorded only, never used to gate)

`uptime` / `vm_stat` before and after each measurement:
`evidence/host-before.log`, `evidence/host-ab-before.log`,
`evidence/host-ab-after.log`, `evidence/host-after.log`.

Load average read 8.85 → 13.89 across the session with **zero** competing
`omoe`/`mlx`/`python` processes (`ps` swept; top consumer was `logd` at 1.6% CPU).
The box carries heavy compressor/swap history (1.05M pages compressed, 1.31M
swapouts, at one point only ~236 MB free). The load figure therefore reflects
memory pressure and blocked kernel threads, not competing compute.

## 5. Solo vs concurrent — what a second GPU worker costs in precision

The two archived runs were measured while a second worker held the same Metal
lock. This task measured solo. Same command, same model, same box.

| condition | block CV |
|---|---|
| concurrent (archived run 1) | 1.5700% |
| concurrent (archived run 2) | 1.1927% |
| **solo (this primary)** | **0.3976%** |
| **solo (this confirmation)** | **0.9904%** |

**The block CV drops.** Mean CV falls 1.3814% → 0.6940%, a **1.99× reduction**;
best-to-best it is **3.00×** (1.1927% → 0.3976%), worst-to-worst 1.59×.

Recommendation for future fan-outs: **do not overlap GPU measurement.** Running
solo roughly halves the noise floor on average and cuts it threefold at best,
and it is free — the lock already exists. The caveat is that solo is not
sufficient: the solo confirmation run (CV 0.9904%) is noisier than the
*concurrent* run 2 (CV 1.1927%) is far from, i.e. the distributions overlap, and
that run still produced a −2.6% block. Serialization removes a large, avoidable
noise term; it does not make the instrument quiet enough to trust a single block.

## 6. Minimum detectable effect

With block CV 0.3976% and n=5 blocks, the standard error on the mean block ratio
is 0.178%, so the 95% CI half-width is **≈0.49%** (t=2.776); at the confirmation's
CV 0.9904% it is ≈1.23%. Taking the more conservative session-level sd (0.4599%,
n=4) gives **≈0.73%**. So this instrument resolves **e2e effects of roughly
0.5–1.2%**, and should not be asked to adjudicate anything under ~1%.

The campaign's WIN bar is a 5% improvement (median B/A ≤ 0.950) — **4–10× the
instrument's resolution**. A true 5% win would be detected essentially every
time; the bar is safely above the noise floor.

## 7. The arm-B base asymmetry (reported, NOT implemented)

Confirmed by reading the restored source:

- arm A (`cached-norm-rope-gate-up`) = `oracle_rmsnorm`, `oracle_rope`,
  `cache_rope_tables`, `cache_norm_weight`, `fuse_gate_up`.
- arm B base = `_variant_external_public_base()` → `_variant_public()` =
  `oracle_rmsnorm`, `oracle_rope` **only** (`omoe/mlx_runner.py:400`).

Today this is harmless, and this run proves it: `gemv-projection`'s `install`
re-patches exactly the three things the public base omits (cached-weight RMSNorm,
cached-table RoPE, fused gate/up), which is why the null A/B reads 0.9929 rather
than a multi-percent gap.

It stops being harmless for the **next** external candidate. One that deepens a
different role — `fusion`, `attention-kv` — starts from `_variant_public()` and
therefore runs **without** the memoized norm/RoPE seams and the fused gate/up
that arm A carries. Arm B would be handicapped by exactly the accepted seams'
value, silently understating itself; a genuinely winning candidate could measure
as a regression.

**Recommendation (do not act on it here):** a separate task should make
`_variant_external_public_base` return the *accepted default* spec so external
candidates are measured against the accepted baseline and the A/B isolates the
candidate's own delta. It must be its own task because it changes the arm-B path
of a just-calibrated instrument: with the richer base, `gemv-projection` would
spec-install those three patches and then patch over them again. Since none of
the three calls `super()`, the second install replaces the first and the
computation should be unchanged — but "should be" is exactly the kind of claim
this campaign requires a re-run null A/B to settle. Per TASK.md §7 I am reporting
it only; `_variant_external_public_base` is byte-identical to main.

## 8. Environment ambiguity (recorded per the contract)

The dispatch directive exports `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`,
but this task targets `Qwen/Qwen3-0.6B`. `omoe/mlx_runner.py:resolve_snapshot`
hard-rejects that mismatch. Per the directive's own clause that TASK.md is the
environment source of truth, I **unset `ANE_MODEL_DIR`** for every command; the
pinned snapshot `c1899de2…` resolved from the local HF cache with no download and
no install. Nothing was installed, upgraded, or removed — env is
py 3.11.2 / mlx 0.31.2 / mlx-lm 0.31.3 / torch 2.12.1 / transformers 5.12.1,
unchanged.

## 9. Budget and compliance

One primary A/B + one confirmation, one positive gate, one negative control, two
smokes. No sidecar, no `quiescent_metal_measure.py`, no admission wait, no host
monitor, no auto-retry, no outlier removal, no output overwrite. Every
GPU-touching command ran under `flock /tmp/ane-m1pro-metal.lock`. All evidence
under the worktree `evidence/`; nothing written under `runs/<slug>/`; root
`RESULT.md` left untracked (`/RESULT.md` is gitignored by design and is not
force-added). Wall clock ≈25 min against a ≤2h budget.

## Variant VERDICTs

- `cached-norm-rope-gate-up` — **VERDICT (ACCEPTED DEFAULT)**: native packaging
  of the verified `gemv-projection` content. Gates 126/128 / 63/64 / 2/2 / Paris,
  bit-identical to the anchor; null A/B against the external packaging medians
  0.9929. Docstring carried in `omoe/mlx_runner.py`.
- `gemv-projection` — **VERDICT (retained, external arm B)**: kept registered in
  `EXTERNAL_MLX_CANDIDATE_MODULES` for archived reproducibility and as the A/B
  candidate arm. Not the default; not removed.

TASK-DONE mlx-ab-instrument-land
