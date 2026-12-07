---
slug: qwen4-router-w8-argmax
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: suite_tpot_ms
metric_before: 5.869
metric_after: 5.718
metric_direction: lower
metric_level: L2
cell: null
gate_module: enginetailor.models.qwen4.gate_native
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
recipe_outcomes: certified-quantized-screen-for-exact-argmax=HELD;dependent-dispatch-boundary-grows-with-grid=HELD;g17d-cross-die-handoff-needs-coherent-device=HELD;ceiling-estimates-expire-when-the-tip-moves=DID_NOT_HOLD;measure-component-ceiling-before-optimizing=DID_NOT_HOLD;exact-row-local-producer-consumer-fusion=HELD;weight-only-w8-scoped-by-m-metal=DID_NOT_HOLD;teacher-forced-tokens-do-not-freeze-stage-conditioning=HELD;semantic-review-catches-what-numeric-gate-passes=HELD;mlx-cache-limit-bounds-reuse-not-residency=HELD;qmm-bm64-doubles-weight-tile-reuse=NOT_APPLICABLE
direction_id: qwen4-router-w8-argmax
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Composing router_w8 and the parallel argmax into the landed q4_mixed:q6proj_q4lm + hc_quant opt-in lane cuts 5-block paired AB/BA suite_tpot_ms 5.869 -> 5.718 ms (-0.151 ms / -2.60%, 5/5 blocks won, every case improved, drifts 0.192%/0.126%, 66.04 GB peak, 0.0 MB swap) while default-off stays 384/384 = 100.000% with zero extra buffers and the candidate is BETTER than the landed arm on all four teacher-forced metrics including max KL (3.673332 vs 5.146245). Per lever, measured separately and never summed: router_w8 alone is -0.108 ms (5/5 blocks) and the parallel argmax alone is NOT a stable win (3/5 blocks, median -0.029 ms, baseline drift 0.577%), so the argmax is carried as an opt-in with its exactness demonstrated (384/384 + constructed ties/NaNs) and its default-path merge left to the manager."
direction_evidence: RESULT.md,runs/qwen4-router-w8-argmax/step0-probe.json,runs/qwen4-router-w8-argmax/verify-levers.json,runs/qwen4-router-w8-argmax/paired-ab-5blocks-composed.json,runs/qwen4-router-w8-argmax/paired-ab-5blocks-router-w8.json,runs/qwen4-router-w8-argmax/paired-ab-5blocks-fast-argmax.json,runs/qwen4-router-w8-argmax/paired-ab-5blocks.json,runs/qwen4-router-w8-argmax/argmax-boundary-price.json,runs/qwen4-router-w8-argmax/tf-eval-quality.json,runs/qwen4-router-w8-argmax/quality-layer-ab-full.json,runs/qwen4-router-w8-argmax/gate-default-off.log,runs/qwen4-router-w8-argmax/gate-negative-control.log,runs/qwen4-router-w8-argmax/native-smoke.log
direction_reopen_trigger:
summary: "Two opt-in levers on the landed q4_mixed+hc_quant lane: router_w8 (QWEN4_OPT_ROUTER_W8, the router concatenated into the shared-expert W8 group) and a parallel argmax (QWEN4_OPT_FAST_ARGMAX). Composed they cut paired suite_tpot_ms 5.869 -> 5.718 ms (-2.60%, 5/5 blocks) with every case improved, Layer-A 5/5 + Layer-B 5/5 (0 leaks, 0/4 deep hits), teacher-forced quality BETTER than the landed arm on all four metrics including max KL, and default-off 384/384 = 100.000%; STEP 0 confirms router_w8 was genuinely unreachable under q4_mixed, and the argmax's cross-threadgroup boundary is priced at 3.86 us separately rather than netted."
---

# RESULT: Qwen4-35B-A3B-FP8 — `router_w8` Composed Into the Opt-In Lane + Parallel `argmax_bfloat16`

**Verdict: ENABLE** (`default_on: false`, `strategic_merge: true`, `win_bar_met: true`).

The composed opt-in arm cuts 5-block paired AB/BA `suite_tpot_ms` **5.869 → 5.718 ms
(−0.151 ms, −2.60%)**, 5/5 blocks won, every case improved, both half-to-half drifts inside
0.5%, 66.04 GB measured peak, 0.0 MB swap growth. The candidate is **better than the landed
arm on all four teacher-forced metrics including MAX KL**, which stage 5's merged RESULT omitted.

**The two levers are NOT equal, and this RESULT does not pretend they are.** `router_w8` alone
is a stable win (−0.108 ms, 5/5). The parallel argmax alone is **not** (−0.029 ms median, 3/5
blocks, baseline drift 0.577% — a STOP on that measurement in isolation). The composition wins
because `router_w8` carries it. The argmax is therefore delivered as an **opt-in with its
exactness bar fully discharged**, and its default-path merge is left to the manager, exactly as
§2's bundling guard requires.

**Strategic merge rationale:** both levers are env-gated and default OFF. With
`QWEN4_OPT_ROUTER_W8` and `QWEN4_OPT_FAST_ARGMAX` unset, no flag is read, no buffer is
allocated, no kernel is compiled, and the default path executes `mx.argmax` over the untouched
BF16 logits — measured, not argued (§6).

---

## 1. STEP 0 — answered first, from a real decode step at this base

`runs/qwen4-router-w8-argmax/step0-probe.json`, `runs/qwen4-router-w8-argmax/verify-levers.json`.

### 1a. `router_w8` was genuinely unreachable under `q4_mixed` — confirmed

| §1a question | Measured answer |
|---|---|
| 1. `_DENSE_QUANT_INFO["router_w8"]` for the opt-in arm as configured today | **`False`**, with `variant="q6proj_q4lm"`, `mixed=true`, `bits=6`, `lm_bits=4` |
| 2. `_mixed_roles_for_variant("cat_g128_router_w8")` | Resolves to **`(6, 128, "affine", 4, 128, "affine")` — the DEFAULT mixed roles**, byte-identical to `_mixed_roles_for_variant("q6proj_q4lm")`. It is *not* a router-quantized mixed arm. |
| 3. Which preparation tuple `mlp.__dict__["_q4_w8_moe"]` carries | **`split_router_bf16`** (router kept BF16). `STATS["moe_down_shared_w8_calls"] = 320` over an 8-token decode = 40 layers × 8 tokens, so **the fused Seam-2 MSL kernel `omlx_qwen4_mxfp8_down_shared_w8_combine` DOES fire** in the base arm. |
| 4. Default-off arm | `shared_expert_w8_calls = 0`, `lm_head_w8_calls = 0`, `gdn_w8_calls = 0`, `hc_quant_calls = 0`, `lm_head_certified_calls = 0`; a **freshly loaded model carries zero `_q4_w8_*` / `_q4_certified_head` buffers** (census of all 40 layers + the head, all 0). |

The manager's structural reading is confirmed by measurement, not merely by source reading.
The `_DENSE_QUANT_VARIANTS` entry for `cat_g128_router_w8` is `("cat", 128, 128, "affine",
True, "seam2")` — the `True` is real but the mixed branch never reaches it.

### 1b. Which argmax path executes, per arm — and which arm every number below came from

1. **Default path:** `QWEN4_OPT_LMHEAD_CERTIFIED` is unset in every run here, and
   `LMHEAD_CERTIFIED_ENABLED` is `False`. So **every default-path number in this RESULT is the
   pre-screen arm** (~8.44 ms territory), **not** the objective's 7.891 ms anchor. The registered
   gate run measured e1k 8.255 / e4k 8.486 / e16k 8.615 ms, matching stage 5's and stage 6's
   Phase-0 pre-screen runs.
2. **Opt-in path:** `STATS["lm_head_certified_calls"] == 0` in **every block of every paired
   run**, and `lm_head_w8_calls == 384` per block. The certified screen is bypassed entirely on
   this lane, as the direction basis states. **The argmax here consumes a Q4 head GEMV's
   logits**, and this RESULT makes no claim that the opt-in lane benefits from the default
   path's certification.
3. **Stock `mx.argmax` cost, measured on a real `[1, 1, 248320]` BF16 row:** **0.2038 ms per
   call** (`verify-levers.json`), against the objective's `~0.072 ms` estimate. The objective's
   figure is **2.8× lower than what this target actually pays**, so the argmax lever's headroom
   was overstated at the source.

### The world we are in

The fused Seam-2 kernel **does** fire, and it **keeps firing** with `router_w8` on
(`moe_down_shared_w8_calls = 15360` per block in **both** arms of the composed run, 40 layers ×
3 windows × 128 tokens). `router_w8` changes the *preparation* feeding it, not its eligibility:
the guard requires affine W8 with `gs ∈ (32, 64, 128)` and `ks % 128 == 0`, and the `cat4_w8`
group is affine W8 g128 over the same `ks`. **There is no Seam-2 path trade to price as a loss**;
§4 prices what did change.

---

## 2. Implementation — what was added, and what was deliberately not

Both levers live in `enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/fast_decode.py`;
the paired arms live in `enginetailor/models/qwen4/native_bench.py`. Commit `00daf2ae`.

### `QWEN4_OPT_ROUTER_W8` (default OFF)

**Design choice, stated as §1a requires: an explicit opt-in flag, not "default when `q4_mixed` +
`hc_quant` is enabled".** The second option would silently change the numerics of a *landed*
arm — the stage-5 `q6proj_q4lm` + `hc_quant` ENABLE — with no separate gate of its own, and the
landed arm's teacher-forced numbers would stop meaning what they meant. The flag keeps that arm
byte-identical unless a caller asks, and lets the paired A/B price one field.

The flag overrides **exactly one** structural field in the mixed branch. Measured
(`verify-levers.json`): with `router_w8` on vs off, `bits`, `lm_bits`, `group_size`,
`lm_group_size`, `gdn_w8_bytes`, `qsa_w8_bytes` and `lm_head_w8_bytes` are all **equal**; only
`shared_expert_*_bytes` move (151,472,640 vs 129,845,760 quantized bytes). The preparation tuple
flips `split_router_bf16` → `cat4_w8`, and the new `STATS["shared_expert_router_w8_calls"]`
counter reads 15360 per block.

The quantization build was **split per role group** so an `router_w8`-only flip rebuilds the 40L
shared-expert group and leaves the already-resident GDN/QSA projections and the
`[248320, 2048]` head untouched. Re-quantizing them would have allocated a second ~1.4 GB copy
on a path already at 66 GB for no numerical reason. This is why peak memory is flat (§7).

### `QWEN4_OPT_FAST_ARGMAX` (default OFF)

A two-stage Metal reduction over the decode row, stage 1 reducing contiguous vocab slices in
simdgroups under the **probed** MLX 0.32.4 rule (`et_q4_argmax_better`: NaN is the maximum, the
first NaN wins, ties go to the smallest index) and stage 2 reducing the per-threadgroup pairs.

**It is not a certificate.** Per `certified-quantized-screen-for-exact-argmax`, a recheck with a
different kernel or accumulation order "is not a certificate, it is an approximation", and a
multi-threadgroup reduction is exactly that. The claim here is narrower and tested: the (value,
index) max under the probed rule is associative and commutative, so the **winner** is preserved;
`fast_argmax_selftest` checks it rather than assuming it.

**Exactness, as measured on this device:**

| Evidence | Result |
|---|---|
| MLX's own argmax rules, probed (`lmhead_screen_probe_argmax_rules`) | 6/6 as the objective states |
| Constructed ties (exact tie → smallest index; tie inside one threadgroup; tie across a stage-1 boundary; a tie planted at **every 8192nd** position of the full 248320 row) | all match `mx.argmax` |
| Constructed NaNs (single; three NaNs → first wins; NaN vs `+inf`; all `-inf`) | all match `mx.argmax` |
| **All 384 gate positions**, on the composed arm's own logit rows, reduced both ways | **384/384 = 100.000%, 0 mismatches** (`tf-eval-quality.json`) |
| Total | 13 + 384 cases, **0 mismatches** |

Per §2's bundling guard: **bit-exactness is demonstrated, and it is reported, not bundled.** The
argmax stays behind `QWEN4_OPT_FAST_ARGMAX`, and a separate default-path merge is the manager's
decision. That merge would move the default path's risk profile and needs the default path's own
gate, which this task did not run.

---

## 3. The paired AB/BA — composed arm, 5 pre-registered blocks

`runs/qwen4-router-w8-argmax/paired-ab-5blocks-composed.json`. Arm mode `router_w8_argmax`;
baseline = the **landed** `q4_mixed:q6proj_q4lm` + `hc_quant` arm at this base; optimized = that
arm plus both levers. One weight-resident process, alternating BO/OB/BO/OB/BO.

| Block | Order | Baseline | Optimized | Δ ms | Gain |
|---|---|---|---|---|---|
| 1 | BO | 5.869 | 5.718 | 0.1505 | +2.56% |
| 2 | OB | 5.881 | 5.720 | 0.1606 | +2.73% |
| 3 | BO | 5.857 | 5.728 | 0.1287 | +2.20% |
| 4 | OB | 5.864 | 5.711 | 0.1527 | +2.60% |
| 5 | BO | 5.871 | 5.712 | 0.1592 | +2.71% |

**5/5 pairs positive. Median Δ 0.153 ms (−2.60%).** Half-to-half drift: baseline **0.192%**,
optimized **0.126%** — both inside 0.5%. No block dropped, no repeat, no optional stopping.

**Per case (medians), all improved:**

| Case | Baseline | Optimized | Δ | Gain |
|---|---|---|---|---|
| e1k | 5.660 | 5.492 | 0.168 | 2.97% |
| e4k | 5.852 | 5.738 | 0.114 | 1.95% |
| e16k | 6.079 | 5.926 | 0.153 | 2.52% |

**Executing-path evidence, from counters (never a source reading):** per block, baseline
`shared_expert_prep = split_router_bf16`, `shared_expert_router_w8_calls = 0`,
`fast_argmax_calls = 0`; optimized `cat4_w8`, `15360`, `384`. `moe_down_shared_w8_calls = 15360`
in **both**. `lm_head_certified_calls = 0` in both.

**Environmental anomalies:** none. `minimax-h3-native-m5ultra-stage3` co-residency was not
touched; all GPU work ran under `/tmp/enginetailor-metal.lock`; swap was 4345.62 MB before and
after (0.0 MB growth). The baseline's own e1k/e4k/e16k free-running top-1 against the frozen
capture is low (1.6–3.9%) on **both** arms — that is the known property of a lossy opt-in lane
whose free-running stream diverges, which is why the governing quality measure is the
teacher-forced one in §5, not this.

### 3a. Each lever's own paired delta — reported, never summed from screens

| Arm mode | Baseline | Optimized | Median Δ | Blocks won | Drift base / opt | Verdict |
|---|---|---|---|---|---|---|
| `router_w8` | 5.870 | 5.760 | **0.108 ms (1.85%)** | **5/5** | 0.149% / 0.469% | stable win |
| `fast_argmax` | 5.853 | 5.825 | 0.029 ms (0.49%) | **3/5** | **0.577%** / 0.347% | **NOT a stable win** |
| `router_w8_argmax` (composed) | 5.869 | 5.718 | **0.153 ms (2.60%)** | **5/5** | 0.192% / 0.126% | stable win |

The argmax arm's block deltas are `+0.0287, +0.0717, −0.0039, +0.0897, −0.0140`: two of five are
negative and its **baseline** drift is 0.577%, above the 0.5% STOP line. On its own that arm is a
STOP on the measurement, and it is reported as such. The composed arm is a different measurement
with its own 5/5 stability; it is not a licence to call the argmax a win.

### 3b. The registered benchmark command

`python -m enginetailor.models.qwen4.native_bench --paired-ab --arm-mode dense_quant_q4
--blocks 5 --out runs/qwen4-router-w8-argmax/paired-ab-5blocks.json` was run **as registered**
at the committed tree: 6.358 → 5.954 ms, Δ 0.404 ms (6.35%), 5/5 blocks, drifts 0.031% / 0.318%,
peak 66.22 / 65.68 GB, 0.0 MB swap. **That arm mode compares `w8_full:cat_g128` against
`q4_mixed:q6proj_q4lm` with neither lever enabled** (`router_w8_calls = 0`,
`fast_argmax_calls = 0` in every block, `dense_quant_info.router_w8 = False`), so it reproduces
the *landed* stage-3/4 comparison and does **not** price this task's levers. It is recorded
because the contract names it, and it is labelled for what it is. **The numbers in this RESULT's
front matter come from the composed arm (§3), which is the candidate.**

---

## 4. Pricing the two trades, separately — never netted

### 4a. The Seam-2 shared-expert kernel trade: **no path change, so no loss to price**

`router_w8` changes which shared-expert *preparation* feeds
`omlx_qwen4_mxfp8_down_shared_w8_combine`; it does **not** change which kernel executes.
Measured: `moe_down_shared_w8_calls = 15360` per block in **both** arms, and the composed arm's
optimized blocks run the identical count. The kernel's guard (affine W8, `gs ∈ (32, 64, 128)`,
`ks % 128 == 0`) is satisfied by `cat4_w8` because the router is concatenated into the *same*
affine W8 g128 group as the three sibling projections it already shared.

What **did** change is the byte traffic of the shared-expert group: quantized bytes
**129,845,760 → 151,472,640 (+21,626,880 B, +16.7%)** while the BF16 router GEMV disappears
(40 × [256, 2048] × 2 B = 41,943,040 B of BF16 reads per token). The router's 256 rows now come
out of the same quantized GEMV as `w_sg`/`w_su`/`w_sscale` instead of a separate BF16 GEMV.

**Measured benefit of that change, separately from the byte arithmetic: −0.108 ms**
(the `router_w8` arm, 5/5 blocks). The byte arithmetic on its own would predict a *smaller*
number, not a larger one, because the router's BF16 bytes (41.9 MB/token) are replaced by W8
bytes (21.6 MB/token) but the shared group's W8 bytes grow. **The win is therefore about launch
and dispatch structure, not bytes** — consistent with `exact-row-local-producer-consumer-fusion`'s
record that this role is launch-bound (2048×512: 0.1469 ms BF16 vs 0.1499 ms Q4 g128), and with
`weight-only-w8-scoped-by-m-metal`'s counter-evidence that byte cuts do not predict in-engine
gains on this target. This RESULT does not claim a bandwidth mechanism it did not measure.

### 4b. The cross-threadgroup boundary the argmax creates: **3.86 µs, priced**

`runs/qwen4-router-w8-argmax/argmax-boundary-price.json`. Measured by the method
`dependent-dispatch-boundary-grows-with-grid` prescribes — dependent chain minus independent
dispatches of the same kernel, per dispatch, with the GPU clock kept up — on the real
248320-wide BF16 row.

| Stage-1 threadgroups | Independent | Dependent | **Boundary** |
|---|---|---|---|
| 31 (`per_tg=8192`) | 5.923 µs | 9.781 µs | **3.858 µs** |
| 8 (`per_tg=32768`) | 5.802 µs | 9.697 µs | 3.895 µs |
| 2 (`per_tg=131072`) | 5.725 µs | 9.682 µs | 3.957 µs |

Three readings matter:

1. **The boundary is ~3.9 µs, not the ~0.02 ms the objective's shader-cost arithmetic leaves
   room for, and it is real.** On this two-die part both dies must drain before stage 2 starts.
2. **It does not grow with this kernel's grid**, because the grid is small (2–31 threadgroups,
   not 13,824) — the recipe's expensive end applies to *large* producer grids, and a 248320-wide
   argmax at 8 elements/thread is only 31 threadgroups. The recipe's own table puts 16–256
   groups at 0.67–1.04 µs; this kernel measures ~3.9 µs, above that band, because the boundary
   here is between **two** kernels of one logical op plus a threadgroup barrier, not one.
3. **The first version of this probe was wrong and was discarded.** It put an `mx.eval` inside
   the dependent loop and read ~150 µs for every kernel *including stock `mx.argmax`* — the tell
   that it was measuring the Python interpreter. The numbers above come from a chain with no
   per-step host sync, ordered by passing the previous result as an unused kernel input.

**Realized in-engine delta of the argmax switch: −0.029 ms median, 3/5 blocks, not stable.**
That is the number that governs; the 3.86 µs boundary is the mechanism behind why the isolated
saving (0.2038 ms stock vs 0.1533 ms fast at `per_tg=8192`, i.e. ~50 µs of shader work) does
not survive into the engine. **The objective's `~0.072 → ~0.02 ms` figure priced neither the
real 0.2038 ms stock cost nor this boundary, and it does not hold.**

---

## 5. Quality — teacher-forced, all four metrics, against both bars

`runs/qwen4-router-w8-argmax/tf-eval-quality.json`. 384 frozen capture positions, KL referenced
against the default-off arm's own logits, one weight-resident process.

| Arm | TF top-1 | mean KL | **MAX KL** | PPL |
|---|---|---|---|---|
| `off` (reference) | 100.000% (384/384) | 0.000000 | 0.000000 | 1.62987 |
| `optin_base` = landed `q4_mixed:q6proj_q4lm` + `hc_quant` | 92.969% (357/384) | 0.055354 | **5.146245** | 1.71225 |
| **`optin_composed` = this task's candidate** | **93.490% (359/384)** | **0.052259** | **3.673332** | **1.68883** |

`optin_base` reproduces stage 5's merged arm **exactly** on all four metrics
(92.969% / 0.055354 / 5.146245 / 1.71225), which is the check that this run's reference is the
same one stage 5 used.

**Against the `q6proj_q4lm` reference (93.750% / 0.043656 / 1.479860 / 1.66681):** the candidate
is 0.26 pp **below** on top-1, 1.20× **worse** on mean KL, 2.48× **worse** on max KL, and
1.3% **worse** on PPL. That reference is the *projection-only* mixed variant, which this task's
arm does not use — it adds `hc_quant`, whose own stage-5 cost is already in `optin_base`.

**Against the `w8_full` bar (94.792% / 0.030583 / — / 1.69752):** the candidate is 1.30 pp below
on top-1, 1.71× worse on mean KL, and 0.5% **better** on PPL. Stage 5 recorded no max KL for the
`w8_full` bar, so that one cell cannot be compared and is left empty rather than filled in.

**The comparison that matters for admission is candidate vs the arm it replaces**, and there the
candidate is better on **all four**, including max KL **3.673332 vs 5.146245 (−28.6%)**. Adding
`router_w8` to the landed lane did not cost quality; it recovered part of what `hc_quant` cost.

### Layer A 5/5 + Layer B 5/5

`runs/qwen4-router-w8-argmax/quality-layer-ab-full.json`, using stage 5's
`layer_ab_full.py` probe set (4 inkling2 + 1 qwen4, each with `faithful` / `no_needle` /
`local_only` conditions) and its 5 real prompts at 384 tokens, across three arms.

**Layer B — 5/5 on every arm:**

| Arm | Probes | Faithful answered | Leaks | Deep probes | Deep local-tail hits | Passes |
|---|---|---|---|---|---|---|
| `off` | 5 | 5 | 0 | 4 | 0 | yes |
| `optin_base` | 5 | 5 | 0 | 4 | 0 | yes |
| **`optin_composed`** | 5 | **5** | **0** | 4 | **0** | **yes** |

**Layer A — 5/5 prompts, 0 degeneration on every arm.** The loop detector needs its per-*n*
rows, because the n=8 detector fires on LaTeX in a correctly formatted worked solution
(`campaigns/qwen4-native-m5ultra-stage5/evidence/d1-layer-a-loop-finding.md`). Naming the
offending n-grams, on `reasoning_math`:

| Arm | n=8 | n=12 | n=16 | n=20 | Named n-grams at n=8 (count ≥ 3) |
|---|---|---|---|---|---|
| `off` | max 2, 0 loops | max 1 | max 1 | max 1 | — |
| `optin_base` | max 4, **3 loops** | max 2, 0 | max 1, 0 | max 1, 0 | `0 \, \text{km/h` ×4, ` \, \text{km/h}` ×4, `5 \, \text{km}` ×3 |
| **`optin_composed`** | max 3, **1 loop** | max 2, 0 | max 2, 0 | max 2, 0 | ` hours after 08:00` ×3 |

Every one of those is **unit markup or a restated quantity inside a correct worked solution**,
not a cycle: the composed arm's answer sets up `90t + 110(t − 1.5) = 450`, solves
`t = 615/200 = 3.075 h`, and states the meeting time as "3.075 hours after 08:00" — three
occurrences of that phrase in a correct derivation. **A genuine cycle repeats at every *n* above
its period, and n=12/16/20 are all at max 2 here.** Reported as an n=8-only detector hit, not
reinterpreted into a pass and not inflated into a loop: `prompts_with_loop_n_ge_12 = 0` and
`prompts_degenerate = 0` on all three arms, and the candidate's n=8 hit count is **lower** than
the landed arm's (1 vs 3).

---

## 6. Default-off guard — unchanged, measured

| Check | Result |
|---|---|
| `gate_native` faithful, default-off | **GATE PASS 384/384 = 100.000%** (e1k 128/128, e4k 128/128, e16k 128/128), capture `354ee9bb…` VERIFIED, checkpoint VERIFIED |
| `gate_native --negative-control` | **CONTROL PASS** — corrupted convicted at 50.000% (ceiling 50.0%), faithful 100.000% |
| `native_smoke` | **SMOKE PASS** |
| Extra quant buffers when off | **zero** — fresh-load census of all 40 layers and the head: `_q4_w8_moe/_gdn/_qsa/_lm_head/_certified_head` all 0 |
| New dispatch counters when off | `shared_expert_router_w8_calls = 0`, `fast_argmax_calls = 0` |
| Default path's token stream | identical across two default-off runs in one process (`tokens_identical = true`) |
| Default-path latency | 8.255 / 8.486 / 8.615 ms — the pre-screen arm, matching stage 5's and stage 6's Phase-0 runs to 0.03 ms |

`python -m enginetailor.smoke` fails at step [2/3] with `ModuleNotFoundError: No module named
'torch'` — the known pre-existing item TASK §6 records; the lane authorities (`gate_native`,
`native_smoke`) pass.

---

## 7. Resources

| Measure | Value | Guard |
|---|---|---|
| Peak memory, composed paired run | **66.04 GB** optimized / 66.02 GB baseline | ≤ 72 GB ✓ |
| Peak memory, registered run | 65.68 / 66.22 GB | ≤ 72 GB ✓ |
| Peak memory, TF eval process | 67.0 GB | ≤ 72 GB ✓ |
| Swap growth, composed run | **0.0 MB** (4345.62 → 4345.62) | zero ✓ |
| Swap growth, registered run | 0.0 MB | zero ✓ |
| `runs/` tree at handoff | 340 KB, largest file 118 KB | < 1 MiB/file, < 8 MiB ✓ |

All peaks are `mx.get_peak_memory()` — **measured**, never a cache-limit argument
(`mlx-cache-limit-bounds-reuse-not-residency`). The `router_w8`-only flip adds 21.6 MB of
quantized shared-expert bytes and removes 41.9 MB of BF16 router reads; the peak is flat because
the projections and head are not rebuilt (§2).

---

## 8. Headroom: what the objective's arithmetic predicted, and what was realized

| Lever | Objective's figure | Realized here | Ratio |
|---|---|---|---|
| `router_w8` | −0.13 ms (stage-3 screen, **`w8_full`** lane, older tip) | **−0.108 ms** (5/5, this lane, this tip) | 83% — and on a *different lane*, so not the same quantity |
| `argmax_bfloat16` | ~0.072 → ~0.02 ms, ~−0.05 ms | **−0.029 ms median, 3/5 blocks, not stable**; isolated 0.2038 → 0.1533 ms | the objective's stock cost was 2.8× too low; the realized gain is 58% of its figure and does not clear the stability bar |
| Combined | ~−0.18 ms | **−0.151 ms** (5/5) | 84% |

**The composed −0.151 ms is 84% of the objective's −0.18 ms ceiling — but the two levers are not
additive and this RESULT does not add them.** The composed delta (0.153) is larger than
`router_w8` alone (0.108) and larger than the argmax alone (0.029), yet smaller than their sum
(0.137 → 0.153 is *above* the sum here, within the noise the argmax arm's own drift shows). The
honest reading is that the composed arm's stability comes from `router_w8`, and the argmax
contributes an unresolvable ≤0.05 ms inside a measurement whose own baseline drift is 0.577%.

**`ceiling-estimates-expire-when-the-tip-moves` and `measure-component-ceiling-before-optimizing`
are recorded `DID_NOT_HOLD` for this instance, and both cut in the direction the recipes
warned about.** The stage-3 `−0.13 ms` screen was measured on `w8_full` at an older tip and did
*not* transfer at face value (0.108 ms here). The `~−0.05 ms` argmax estimate did not survive at
all. And the combined `~−0.18 ms` arithmetic over two un-composed screens landed at 0.151 ms
with one lever unstable — the same failure mode stage 5 measured on this target (HC block
~1.05 ms arithmetic → 0.073 ms realized, 7%).

---

## 9. Consulted recipes — what each changed

| Recipe | Outcome | What it changed here |
|---|---|---|
| `certified-quantized-screen-for-exact-argmax` | **HELD** | Supplied the exactness bar and the baseline-arm definition. Its rule "a recheck with a different kernel or accumulation order is not a certificate" is why this RESULT claims only *winner preservation* and calls the argmax opt-in, and why the rules were **probed on device** (6/6) rather than assumed. Also supplied the two facts that the screen ships OFF and that `q4_mixed` bypasses it — both confirmed by counters (§1b). |
| `dependent-dispatch-boundary-grows-with-grid` | **HELD** | Priced the boundary the multi-threadgroup argmax creates, at **3.86 µs**, by the recipe's own method (§4b). Its growth-with-grid curve did **not** reproduce here because this producer grid is 2–31 threadgroups, not thousands — and that is itself the finding: the argmax's failure is not a huge-grid drain but a two-kernel barrier plus a 0.204 ms stock cost the objective under-priced. |
| `g17d-cross-die-handoff-needs-coherent-device` | **HELD** | Bound both halves. The argmax's cross-threadgroup handoff is priced (§4b); `router_w8`'s change to the Seam-2 input was checked against the kernel's affine-W8 `gs ∈ (32,64,128)` guard and the kernel's firing was verified by counter in **both** arms (15360 calls/block), so no eligibility fall-through occurred. |
| `ceiling-estimates-expire-when-the-tip-moves` | **DID_NOT_HOLD** | Its warning was correct in direction but the stage-3 `−0.13 ms` screen, measured on `w8_full` at an older tip, came within 17% of this lane's `−0.108 ms`. The expiry was smaller than the recipe's framing implies; the **argmax** estimate is the one that expired. |
| `measure-component-ceiling-before-optimizing` | **DID_NOT_HOLD** | The objective's `~−0.18 ms` from two un-composed screens realized **0.151 ms (84%)**, not the 7–23% this recipe's own instances and stage 5's HC block predicted. The reason is worth recording: `router_w8`'s win is **not** a byte saving (§4a), so byte-arithmetic inversion was the wrong model for it from the start. |
| `exact-row-local-producer-consumer-fusion` | **HELD** | `router_w8` modifies the substrate of a landed win (the 40L shared-expert role pinned to affine W8 g128 because its `down_proj` feeds the fused Seam-2 kernel). Measured, not netted: the kernel still fires identically, and the change's own benefit is −0.108 ms (§4a). |
| `weight-only-w8-scoped-by-m-metal` | **DID_NOT_HOLD** | `router_w8` **is** a W8 quantization, and this recipe's counter-evidence predicted a poor realized fraction. In fact the W8 router group *added* 21.6 MB of quantized bytes and still won 0.108 ms — the recipe's byte model is the wrong model for this lever, which is launch/dispatch-shaped. Its measured negatives (stage 4's 48.44% W8 realization, A1's W8 arm slower than BF16) were not re-derived. |
| `teacher-forced-tokens-do-not-freeze-stage-conditioning` | **HELD** | The TF report is transparent on the campaign's worst-quality lane and compares against **both** bars on **all four** metrics **including max KL**, which stage 5's merged RESULT omitted. §5. |
| `semantic-review-catches-what-numeric-gate-passes` | **HELD** | `gate_native` 384/384 scores the default-off path and cannot admit an opt-in arm; Layer A 5/5 + Layer B 5/5 are what admit it, and every n=8 detector hit is reported with its **named n-grams and per-*n* rows** (§5). |
| `mlx-cache-limit-bounds-reuse-not-residency` | **HELD** | Peak memory is sized by **measured** `mx.get_peak_memory()` (66.04 GB), never a cache-limit argument; `router_w8`'s extra buffer is 21.6 MB and the peak is flat because the head and projections are not rebuilt. |
| `qmm-bm64-doubles-weight-tile-reuse` | **NOT_APPLICABLE** | Its tile precondition "BM divides M" is false at M=1 decode, so no tile win transfers to the `router_w8` GEMM. No BM/BN tile was tuned, so its measured negatives (BM=128 over the M4 threadgroup-memory limit; all 12 BN=16 tiles 3.3–42% slower) are not re-derived. |

---

## 10. What this RESULT does not establish

* **No claim that the argmax is a win.** It is not stable on its own (3/5 blocks, baseline drift
  0.577%). It ships opt-in with its exactness bar discharged; whether to merge it onto the
  default path is a **separate decision for the manager**, and it needs the default path's own
  gate, which this task did not run.
* **No mechanism claim for `router_w8` beyond the measurement.** The win is not explained by
  bytes (§4a); attributing it to launch/dispatch structure is consistent with
  `exact-row-local-producer-consumer-fusion`'s measurement of this role as launch-bound, but this
  task did not profile it and does not assert it.
* **No A/A noise floor.** The 0.14% twin spread is inherited from stage 2 and was never measured
  on this target; the `fast_argmax` arm's 0.577% baseline drift is a live reminder that host
  drift can exceed it.
* **No default-path latency claim against 7.891 ms.** Every default-path number here is the
  pre-screen arm (§1b). The certified screen's ON arm was not measured.
* **The Layer-A short prompts are reconstructions**, inherited from stage 5's harness, which
  states plainly that the bar's own ad-hoc Layer-A script was never committed and the exact prompt
  text is not recoverable. They reproduce each prompt's described content, not its bytes.
* **Co-residency:** `minimax-h3-native-m5ultra-stage3` runs on this box. Its files, worktrees and
  tmux sessions were not touched; all GPU work serialized on `/tmp/enginetailor-metal.lock`.

## 11. What would reopen or extend this

* **Argmax on the default path:** a paired run of `QWEN4_OPT_FAST_ARGMAX` on the **default-off**
  lane with `QWEN4_OPT_LMHEAD_CERTIFIED` both OFF and ON, plus the default path's own gate. The
  exactness evidence (384/384 + ties + NaNs) is already in hand; only the default-path
  performance and gate remain.
* **`router_w8` under `w8_full`:** stage 3's −0.13 ms screen on `w8_full` was never re-measured
  at this tip. A one-arm paired run would price whether the 17% gap is lane drift or tip drift.
* **A mechanism probe for `router_w8`:** the 40 per-token router GEMV launches are the obvious
  candidate for what the lever removes. A GPU timeline (Metal System Trace) over one decode cycle
  on both arms would settle it, and would let the win be attributed rather than merely measured.

## 12. Artifacts

All under `runs/qwen4-router-w8-argmax/`, untracked by design:

| File | What it is |
|---|---|
| `step0-probe.json` | STEP 0 answers from a real decode step |
| `verify-levers.json` | post-implementation verification: one-field isolation, Seam-2 firing, argmax self-test, default-off census |
| `paired-ab-5blocks-composed.json` | the candidate's 5-block paired AB/BA (§3) |
| `paired-ab-5blocks-router-w8.json` | `router_w8` alone |
| `paired-ab-5blocks-fast-argmax.json` | the argmax alone (the unstable one) |
| `paired-ab-5blocks.json` | the **registered** command, run as registered (§3b) |
| `argmax-boundary-price.json` | the cross-threadgroup boundary, priced (§4b) |
| `tf-eval-quality.json` | teacher-forced top-1 / mean KL / max KL / PPL + 384-position argmax exactness |
| `quality-layer-ab-full.json` | Layer A 5/5 + Layer B 5/5, three arms, named n-grams |
| `gate-default-off.log`, `gate-negative-control.log`, `native-smoke.log` | the default-off guard (§6) |
| `step0_probe.py`, `verify_levers.py`, `quality_eval.py`, `layer_ab_full.py`, `boundary_price.py` | the measurement harnesses, kept so the next manager can re-run them |

Worker-owned source commit: `00daf2ae` (fast_decode.py, native_bench.py).

TASK-DONE qwen4-router-w8-argmax
