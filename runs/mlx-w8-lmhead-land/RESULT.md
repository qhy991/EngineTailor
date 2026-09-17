---
slug: mlx-w8-lmhead-land
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 1.0
metric_after: 0.903283
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: w8-lmhead re-measured on the restored instrument — gate 127/128 and B4 64/64, two independent paired A/B medians 0.891348 and 0.903283 (1.193pp apart, 5/5 negative blocks each), synchronized 11.934547 ms/token beating the wall-token anchor by 22.08%.
---

# `w8-lmhead` — landed as a staged opt-in lane

All four win-bar conditions met. This is a **re-measurement, not a redesign**:
the candidate module was restored bit-identically and nothing about its bits,
group size, quantized roles, or `M` threshold was touched.

## THIS BRANCH CARRIES TWO CHANGES

Stated plainly because the owner integrates this branch and must know:

1. **The prerequisite native W8 graduation** — `omoe/mlx_runner.py` taken
   verbatim from `task/mlx-w8-scoped-native` (`8ff4a5e`), which was verified
   green but **unintegrated on the base**. Without it the product A/B cannot be
   constructed at all, so the measurement would have been impossible.
2. **The candidate itself** — `omoe/mlx_candidate_w8_lmhead.py` restored
   bit-identically from `task/mlx-w8-lm-head`, plus the one additive
   `EXTERNAL_MLX_CANDIDATE_MODULES` registry entry hand-applied on top.

`omoe/mlx_runner.py` was **never** taken from `task/mlx-w8-lm-head` (that
version predates the graduation and would have re-broken the A/B). Verified:

```
git diff task/mlx-w8-scoped-native -- omoe/mlx_runner.py
  @@ -60,6 +60,7 @@ EXTERNAL_MLX_CANDIDATE_MODULES: dict[str, str] = {
  +    "w8-lmhead": "omoe.mlx_candidate_w8_lmhead",
   }
  +1 -0                                    <- the additive registry entry, nothing else

git diff task/mlx-w8-lm-head -- omoe/mlx_candidate_w8_lmhead.py
  (empty)
sha256 = e90a893c2419dc0bf3330ce74dc337c413411eb436ed0d24ce9ff4d05d6f37e8   (both sides)
```

The graduation was taken **exactly as it is** — not re-derived, not re-tuned.

## Arm-A invariant check (printed before proceeding, as required)

```
DEFAULT_MLX_VARIANT              = cached-norm-rope-gate-up-compiled-w8-scoped
is key of EXTERNAL_MLX_CANDIDATE =  False
is a native MLX_VARIANTS spec    =  True
w8-lmhead registered             =  omoe.mlx_candidate_w8_lmhead
ARM-A INVARIANT CHECK: OK
```

The A/B did **not** die on arm A. Every A/B run below reports
`A = {"role": "accepted", "variant": "cached-norm-rope-gate-up-compiled-w8-scoped"}`
with no `external_candidate` block — the instrument is genuinely repaired.
`DEFAULT_MLX_VARIANT` was not changed by this task.

## Evidence — why this lane wins (mechanism, not assertion)

B=1 decode on this target is memory-bandwidth-bound GEMV: every step streams the
full weight set once. The archived weight census
(`task/mlx-w8-lm-head:evidence/census-w8-lmhead.json`) names the wall share
directly — after the scoped W8 lane quantizes the transformer roles, the tied
`embed_tokens`/`lm_head` table is **by far the largest remaining BF16 tensor**:

| tensor | bytes | share |
|---|---|---|
| `model.embed_tokens.weight` (tied lm_head, [151936, 1024]) | 311,164,928 BF16 | the single largest |
| next largest (`layers[n].mlp._omoe_gate_up_weight`) | 12,582,912 | **24.7× smaller** |

At B=1 that table is touched **twice per token** — the input gather and the tied
`lm_head.as_linear` GEMV over all 151936 rows. Halving its width is the last
large bandwidth lever available on this lane, and it is worth ~10% of decode.
Measured: 311.16 MB BF16 → 165.31 MB packed (155.58 MB weights + 9.72 MB
scales/biases) = **−145.86 MB**, exactly the predicted figure.

Note the table is quantized unconditionally (`scoped_by_m: false`), unlike the
transformer roles — which is why TTFT is reported below rather than assumed.

## Hypothesis (falsifiable)

*On the repaired instrument, the w8-lmhead lane reproduces its archived effect:
gate at or above the current default's anchor, and both independent paired A/B
runs land median block B/A ≤ 0.950 with five same-sign negative blocks.*
Falsified if either run misses 0.950, the two medians disagree by >5pp, or the
gate drops below 126/128 or 63/64.

**Not falsified.**

## 1. Gate + negative control — condition (1) MET

`evidence/gate-land-w8-lmhead.log`, `evidence/gate-land-w8-lmhead-negative-control.log`

| stage | measured | bar | verdict |
|---|---|---|---|
| teacher-forced main | **127/128** (99.219%) | ≥ 126/128 | PASS, **+1 over anchor** |
| batch sequential B4 | **64/64** (100.000%) | ≥ 63/64 | PASS, **+1 over anchor** |
| split-prefill equivalence | 2/2 (full == incremental, oracle 2/2) | 2/2 | PASS |
| Paris probe | `The capital of France is **Paris**.` | "Paris" | PASS |
| negative control | **0/128** and **0/64** convicted | 0 | CONTROL PASS |

```
GATE PASS top1=127/128 median_ms_per_token=10.885475
```

Reproduces the archive exactly (127/128, 64/64). No `QUALITY_RAZOR` cut; the
single authorized finer-group retry knob was not needed.

## 2. Two independent paired A/B runs — condition (2) MET

Both `flock`-serialized, DIRECT, no sidecar, no admission wait, no host monitor.
Harness schedule `ABBA, BAAB, ABBA, BAAB, ABBA`; 5 blocks, 10 samples/arm.

**Run 1** — `evidence/product-ab-land-run1.json` / `.log`

| block | order | B/A ratio | B−A (ms/token) |
|---|---|---|---|
| 0 | ABBA | 0.902614 | −0.843523 |
| 1 | BAAB | 0.897207 | −0.944399 |
| 2 | ABBA | 0.895783 | −0.923720 |
| 3 | BAAB | 0.869557 | −1.160338 |
| 4 | ABBA | 0.848596 | −1.372065 |

**median B/A = 0.891348** (−10.865% decode) · 5/5 same-sign negative · clears 0.950
arm A 8.728118 → arm B 7.779794 ms/token

**Run 2** — `evidence/product-ab-land-run2.json` / `.log`

| block | order | B/A ratio | B−A (ms/token) |
|---|---|---|---|
| 0 | ABBA | 0.914201 | −0.724691 |
| 1 | BAAB | 0.898236 | −0.861665 |
| 2 | ABBA | 0.901640 | −0.828667 |
| 3 | BAAB | 0.940982 | −0.497181 |
| 4 | ABBA | 0.860635 | −1.231474 |

**median B/A = 0.903283** (−9.672% decode) · 5/5 same-sign negative · clears 0.950
arm A 8.432320 → arm B 7.616774 ms/token

### Stability (owner ruling: median agreement across two runs)

```
run1 median B/A = 0.891348
run2 median B/A = 0.903283
|disagreement|  = 1.193 pp        bar: <= 5.00 pp     -> PASS
both clear 0.950: True
```

**1.193pp against a 5pp bar** — and well inside the instrument's own demonstrated
±2.6% per-run systematic. Note this is *far tighter* than the 4.89pp the NULL A/B
produced in `runs/mlx-w8-scoped-native/`, i.e. this candidate's effect is
resolved much more cleanly than the instrument's floor required. It also
reproduces the archive closely (archived 0.899144 / 0.904520 vs 0.891348 /
0.903283 here).

### Within-run block CV — INFORMATION ONLY, never a stop condition

| | arm A | arm B | ratio |
|---|---|---|---|
| run 1 | 2.248% | 2.808% | 2.604% |
| run 2 | 2.087% | 1.843% | 3.222% |

Reported per the owner ruling that replaced the CV clause the prior task
archived on. **No stop was taken on CV.**

### Host provenance around the runs

`evidence/provenance-land-ab-run1.txt`, `evidence/provenance-land-ab-run2.txt`

| point | load averages | pages free |
|---|---|---|
| pre-run1 | 5.92 7.39 7.12 | 81,097 |
| pre-run2 (post-run1) | 5.91 7.04 7.01 | 205,300 |
| post-run2 | 4.26 6.22 6.70 | 270,900 |

The host was **declining in load across the session** (5.92 → 4.26). Both runs
nonetheless agreed to 1.193pp, so the effect is not a drift artifact.

## 3. Synchronized bench vs both Q8 anchors — condition (3) MET

`evidence/bench-sync-land-w8-lmhead.log`

```
raw synchronized decode ms/token (5): [11.846681, 11.884945, 11.934547, 12.602284, 12.258558]
median synchronized decode ms/token: 11.934547
decode throughput: 83.790 tokens/s
peak MLX memory: 2457325268 bytes (2.289 GiB)
```

| anchor | value | ours | delta | beats? |
|---|---|---|---|---|
| **Q8 wall-token (like-for-like — the bar)** | 15.317 | 11.934547 | **−22.08%** | **YES** |
| Q8 eval-token (reported separately) | 14.030 | 11.934547 | −14.94% | yes |

Both are reported; neither was cherry-picked. The **like-for-like wall-token
anchor is the bar and it is cleared by 22.08%**.

**No cross-session speedup is claimed.** This absolute number (11.934547) is
slower than the archived 11.324284 for a candidate that is byte-identical — that
gap is host drift between sessions, exactly the trap TASK.md flags. The
trustworthy currency is the **paired ratio** in §2, which is same-session and
which is what this task rests on.

## 4. Peak memory — DISCLOSURE ONLY (never a stop)

| lane | peak MLX memory | source |
|---|---|---|
| `w8-lmhead` (candidate) | **2,457,325,268 B = 2457.33 MB** | this session, sync bench |
| `w8-lmhead` (candidate) | 2,457,325,436 B = 2457.33 MB | this session, gate |
| accepted default lane | 2,607.37 MB | archived isolated measurement |
| **delta** | **−150.04 MB** | |

This session's sync-bench peak is **byte-identical** to the archived
2,457,325,268 — a strong independent confirmation of a faithful restore. The
default-lane figure is the archived isolated measurement rather than a fresh
run, to stay inside the ≤1-synchronized-bench budget; memory is disclosure-only
and absolute memory (unlike latency) is stable across sessions on this box.

This lane **returns** bytes rather than spending them — it hands back more than
the +115.61 MB the scoped lane cost, which the owner had already converted from
a STOP into an allowance.

## 5. TTFT — measured, not assumed

The tied table is quantized unconditionally, so prefill was checked rather than
argued.

| | run 1 | run 2 |
|---|---|---|
| arm A median TTFT | 236.015 ms | 235.759 ms |
| arm B median TTFT | 272.416 ms | 237.013 ms |
| median-of-medians delta | +36.401 ms | **+1.254 ms** |
| median of per-block deltas | +38.938 ms | **−3.148 ms** |
| per-block delta range | −47.9 … +349.0 ms | −82.2 … +12.2 ms |

**TTFT is unmoved within noise, and the two runs straddle zero.** Run 1's +36 ms
median is driven by prefill outliers that are plainly host scheduling, not the
lane: run 1 block 2 measured arm **A** (the *unmodified* default) at 723.8 ms
against its own typical 235 ms. Run 2, on a quieter host, lands at +1.254 ms
median with a *negative* per-block median. Consistent with the archive's
"TTFT unmoved". TTFT is not a win-bar condition here.

## Judgement — ENABLE

All four win-bar conditions cleared, none marginally:

1. gate **127/128** and B4 **64/64** — one token *better* than the 126/128 / 63/64
   anchor, split-prefill 2/2, Paris, control convicted 0/128 + 0/64 ✓
2. both A/B medians **0.891348** and **0.903283** ≤ 0.950, **5/5 same-sign
   negative blocks each**, agreeing to **1.193pp** against a 5pp bar ✓
3. synchronized **11.934547** beats the like-for-like wall-token **15.317** by
   **−22.08%**; eval-token 14.030 reported separately (−14.94%) ✓
4. peak memory reported: **2457.33 MB**, −150.04 MB vs the default lane ✓

No `STOP SUBBAR` (neither run missed 0.950). No `STOP UNSTABLE_PRODUCT_AB`
(1.193pp ≪ 5pp). No `STOP QUALITY_RAZOR` (gate above the anchor).

Staged opt-in lane, **default-OFF**. `DEFAULT_MLX_VARIANT` untouched.

### On making this the default

The numbers justify it — this lane is strictly better than the current default on
gate, decode, *and* memory simultaneously, which no prior W8 lane on this target
managed. But per TASK.md I did **not** flip the default, and I recommend the
owner reach it by a **native graduation** (a `_VariantSpec` that imports from
`omoe.mlx_candidate_w8_lmhead`, exactly as
`_variant_cached_norm_rope_gate_up_compiled_w8_scoped` imports from
`omoe.mlx_candidate_w8_scoped`) rather than by promoting this external module.
Promoting an external candidate straight to `DEFAULT_MLX_VARIANT` has broken the
product A/B three times on this target: the harness forbids arm A from carrying
`external_candidate_provenance` while requiring registered externals to carry it.
The graduation this branch already brings in is the working template.

## Variants and their VERDICT docstrings

`omoe/mlx_candidate_w8_lmhead.py` carries its VERDICT block at line 81. It reads
**`STOP / UNSTABLE_PRODUCT_AB`** — the *prior* task's verdict, taken under the
within-run-CV clause the owner has since replaced.

**It was deliberately not edited**, for two reasons: TASK.md requires a
bit-identical restore, and the gate/bench evidence logs in this branch pin
`source_sha256 = e90a893c…`, which a docstring edit would invalidate. The
in-file verdict is therefore **stale and superseded by this RESULT (ENABLE)**.
Flagging it explicitly as a one-line follow-up for the owner at integration time.

## Deviations / ambiguities recorded

1. **`ANE_MODEL_DIR` conflict.** The dispatch environment sets
   `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B` (the box default), but this
   TASK targets `Qwen/Qwen3-0.6B`. With it set, every run dies in
   `resolve_snapshot`:
   `ValueError: ANE_MODEL_DIR names a different repository than --model`.
   Honoring TASK.md as the environment source of truth, `ANE_MODEL_DIR` was
   **unset** for all runs. Every log confirms the correct snapshot
   (`c1899de289a04d12100db370d81485cdf75e47ca`, manifest sha256
   `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`).
2. **A/B `--output` path.** The contract's literal `--output evidence/product-ab.json`
   names a file already tracked on the base from a prior task, and this task needs
   *two* runs. Written to `evidence/product-ab-land-run1.json` and
   `-run2.json` instead, to avoid clobbering archived evidence. All other flags
   are exactly as the contract specifies.
3. **`RESULT.md` left untracked**, per TASK.md ("leave RESULT.md at the worktree
   root UNTRACKED and never force-add it") and `.gitignore:9` (`/RESULT.md`),
   which take precedence over the generic campaign addendum line that says to
   commit it. `evidence/` is not ignored and was added normally, never with `-f`.
4. **Default-lane peak memory** is the archived isolated figure, not a fresh run
   — see §4 for why (≤1 synchronized bench budget; disclosure-only metric).

## Compliance

- `python -m omoe.smoke` → **PASS** before the edits and **PASS** after ✓
- every GPU command wrapped in `flock /tmp/ane-m1pro-metal.lock` ✓
- budget honored: 2 paired A/B runs, 1 positive gate, 1 negative control,
  1 synchronized bench ✓
- no sidecar, no `scripts/quiescent_metal_measure.py`, no admission wait, no
  background host monitor ✓
- `git diff` touches only the two declared paths; **no** edits to
  `omoe/bench_*`, `omoe/gate_*`, `omoe/profile_*`, `omoe/harness.py`,
  `omoe/model.py`, fixtures, or the oracle ✓
- no `pip install` / uninstall / upgrade; no `site-packages` mutation ✓
- nothing written under `runs/<slug>/`; evidence under the worktree `evidence/`
  only ✓
- `DEFAULT_MLX_VARIANT` unchanged; quantization not re-tuned; the prerequisite
  graduation not re-derived ✓
- wall time used: ~9 minutes against a ≤4h budget ✓

TASK-DONE mlx-w8-lmhead-land
