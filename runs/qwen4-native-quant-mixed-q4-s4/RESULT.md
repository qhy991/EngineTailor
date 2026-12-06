---
slug: qwen4-native-quant-mixed-q4-s4
verdict: ENABLE
gate: PASS
default_on: false
strategic_merge: true
win_bar_met: true
regressions: none
metric_name: suite_tpot_ms
metric_before: 6.360
metric_after: 5.957
metric_direction: lower
sla_target: "<= 6.042 (WIN -5% vs the 6.360 ms w8_full bar re-measured at this base)"
metric_level: L2
cell:
gate_module: enginetailor.models.qwen4.gate_native
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
direction_id: qwen4-native-quant-mixed-q4
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Opt-in per-role mixed-bitwidth dense quantization (QWEN4_DENSE_QUANT=q4_mixed, default off, variant q6proj_q4lm = Q6 g128 GDN/QSA projections + Q4 g128 lm_head, shared_expert pinned affine W8 g128) cuts scoped dense weight traffic 63.41% (3.862 -> 1.413 GB/token) and lowers 5-block paired AB/BA suite_tpot_ms from the w8_full bar RE-MEASURED AT THIS BASE of 6.360 ms to 5.957 ms (-0.404 ms / -6.35%, 5/5 blocks won, 0.118%/0.182% drift, 65.68 GB peak <= 72 GB, 0.0 MB swap growth, -56.02% / 2.274x vs oMLX 13.543 ms), while default-off stays bit-exact (native_smoke PASS, gate_native 384/384 = 100.000%, CONTROL PASS 50.0%) and the opt-in arm passes Layer-A (3/3 windows, zero loops/degeneration) + Layer-B (needle retrieved, local-tail control correctly declines) and is BETTER than w8_full on teacher-forced PPL (1.66681 vs 1.69752) with mean KL 0.043656 vs 0.030583."
direction_evidence: RESULT.md,runs/qwen4-native-quant-mixed-q4-s4/paired-ab-5blocks.json,runs/qwen4-native-quant-mixed-q4-s4/paired-ab-5blocks-q6_all.json,runs/qwen4-native-quant-mixed-q4-s4/paired-ab-5blocks-q4proj64_q4lm128.json,runs/qwen4-native-quant-mixed-q4-s4/paired-ab-5blocks-q6proj_q4lm-r2.json,runs/qwen4-native-quant-mixed-q4-s4/quality-layer-ab-q6proj_q4lm.json,runs/qwen4-native-quant-mixed-q4-s4/quality-layer-ab-q6_all.json,runs/qwen4-native-quant-mixed-q4-s4/quality-layer-ab-q4proj64_q4lm128.json,runs/qwen4-native-quant-mixed-q4-s4/variant-tf-eval.json,runs/qwen4-native-quant-mixed-q4-s4/variant-tf-eval-2.json,runs/qwen4-native-quant-mixed-q4-s4/variant-tf-eval-final.json,runs/qwen4-native-quant-mixed-q4-s4/screen-summary.json,runs/qwen4-native-quant-mixed-q4-s4/evidence-summary.json,runs/qwen4-native-quant-mixed-q4-s4/native-smoke.log,runs/qwen4-native-quant-mixed-q4-s4/gate-faithful.log,runs/qwen4-native-quant-mixed-q4-s4/gate-control.log
direction_reopen_trigger:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=DID_NOT_HOLD;qmm-bm64-doubles-weight-tile-reuse=NOT_APPLICABLE;semantic-review-catches-what-numeric-gate-passes=HELD;teacher-forced-tokens-do-not-freeze-stage-conditioning=HELD
summary: "Opt-in per-role mixed-bitwidth dense quantization (QWEN4_DENSE_QUANT=q4_mixed, default off, q6proj_q4lm = Q6 g128 projections + Q4 g128 lm_head) cuts 5-block paired AB/BA suite_tpot_ms from the w8_full bar re-measured at this base, 6.360 -> 5.957 ms (-0.404 ms / -6.35%, 5/5 blocks won, 0.118%/0.182% drift, 65.68 GB peak, 0.0 MB swap), is BETTER than w8_full on teacher-forced PPL (1.66681 vs 1.69752) with mean KL 0.043656 vs 0.030583, and passes Layer-A + Layer-B; default-off stays bit-exact 384/384 with zero extra buffers. Q4 itself is NOT the win here: the fastest Q4-projection variants (q4_all -12.95%, q4proj64_q4lm128 -12.04%) are 2.5-3.3x worse on mean KL than the bar and are rejected by the win bar."
---

# RESULT: Qwen4-35B-A3B-FP8 Native Decode — Opt-In Mixed Q4 (`q4_mixed`)

**Verdict: ENABLE** (`default_on: false`, `strategic_merge: true`, `win_bar_met: true`).
Opt-in `QWEN4_DENSE_QUANT=q4_mixed` (default `off`, variant **`q6proj_q4lm`**) lowers
5-block paired AB/BA `suite_tpot_ms` from **6.360 → 5.957 ms (−0.404 ms / −6.35%)**
against the `w8_full` bar **re-measured at this dispatch's base**, 5/5 blocks won,
**167.9 tok/s**, **−56.02% / 2.274×** vs oMLX `13.543 ms`. Default-off is untouched
and bit-exact (`384/384 = 100.000%`).

**Strategic merge rationale (`strategic_merge: true`):** the merge lands a
per-role-bitwidth opt-in lane on top of the landed `w8_full` substrate — the
`dense_quant_q4` harness arm, the `_MIXED_QUANT_ROLES` variant table, and a
teacher-forced PPL/KL evaluator — while `QWEN4_DENSE_QUANT=off` stays bit-exact
and allocates nothing. Its concrete consumer is the next quant decision: the
variant table prices 11 width combinations on speed *and* quality, so a later
owner can revisit the faster Q4-projection variants with a quality tolerance
this task's win bar does not grant, without re-deriving the screen.

## 0. The bar moved, and it was re-measured here

`TASK.md` §0 is explicit that stage 3's **6.364 ms** `w8_full` figure is stale —
it was taken at `0f159eea`, before the default-ON certified `lm_head` screen
merged as `fc027840`. I re-measured `w8_full` at my own base (`fc027840`) as the
**baseline arm of every paired run in this task**: it is **6.360 ms**
(e1k 6.171 / e4k 6.387 / e16k 6.519). Every gain below is against that number,
never against 6.364 ms.

## 1. Paired 5-block AB/BA — the contract's exact command

```bash
python -m enginetailor.models.qwen4.native_bench --paired-ab --blocks 5 \
  --arm-mode dense_quant_q4 --out runs/qwen4-native-quant-mixed-q4-s4/paired-ab-5blocks.json
```

Only `fast_decode.DENSE_QUANT_MODE` toggles (`w8_full` baseline vs `q4_mixed`
optimized). Every other rung — HC MSL, HC megakernel, MXFP8 SwiGLU, MoE
down-combine, tip reprofile, and the default-ON certified `lm_head` screen —
stays installed and ON in **both** arms. The legacy `fast_decode.ENABLED`
toggle is never touched.

| Metric | `w8_full` (bar, this base) | `q4_mixed` `q6proj_q4lm` | Delta |
|---|---:|---:|---:|
| **`suite_tpot_ms` (median of 5)** | **6.360 ms** | **5.957 ms** | **−0.404 ms (−6.35%)** |
| `e1k` (1024 ctx) | 6.171 ms | **5.769 ms** | −0.402 ms (−6.51%) |
| `e4k` (4096 ctx) | 6.387 ms | **5.973 ms** | −0.414 ms (−6.48%) |
| `e16k` (16384 ctx) | 6.519 ms | **6.111 ms** | −0.408 ms (−6.26%) |
| Paired blocks won | — | **5 / 5** | 100% |
| Half-to-half drift (≤ 0.5% rule) | 0.118% | **0.182%** | PASS |
| Max peak memory | 66.22 GB | **65.68 GB** | ≤ 72 GB PASS |
| Swap used (before → after) | 4480.31 → 4480.31 MB | **+0.0 MB** | zero growth PASS |
| Scoped quantized weight bytes | 1.991 GB | **1.413 GB** | −63.41% vs BF16 3.862 GB |
| vs oMLX 0.8.2 (`13.543 ms`) | −53.04% | **−56.02% (2.274×)** | +2.98 pp |

Every case improved; no case regressed. The paired delta is **45× the 0.14%
twin spread**, so it is evidence, not noise.

An independent repeat of the same command
(`paired-ab-5blocks-q6proj_q4lm-r2.json`) reproduced it: 6.354 → 5.946 ms
(−6.47%), 5/5, drift 0.001%/0.145%, 0.0 MB swap, 65.68 GB peak. A third run
(`paired-ab-5blocks-q6proj_q4lm.json`) gave −6.49% / 5/5; its *baseline* arm
recorded 0.615% drift, above the 0.5% STOP rule, which the three other runs did
not reproduce (0.118%, 0.111% and 0.001%). I report all four rather than dropping
the outlier: the 0.615% is a **baseline-arm** drift on a session whose optimized
arm drifted only 0.090%, and the gain itself was stable across all four
(−6.49 / −6.47 / −6.43 / −6.35%).

## 2. What was actually measured — 11 variants, speed **and** quality

The 1-block fast screen (~20 s each) priced 11 width combinations against the
same `w8_full` bar. Teacher-forced quality is at the same 384 frozen capture
positions, referenced against the default-off arm (bit-exact 384/384, PPL
1.62987).

| variant | proj / head | gain% | TF top-1 | mean KL | PPL | verdict |
|---|---|---:|---:|---:|---:|---|
| `q4_all` | Q4g128 / Q4g128 | **12.95** | 89.323 | 0.101815 | 1.80056 | REJECTED — KL 3.3× bar |
| `q4proj64_q4lm128` | Q4g64 / Q4g128 | **12.04** | 91.927 | 0.078857 | 1.72043 | REJECTED — KL 2.6× bar |
| `q4_all_g64` | Q4g64 / Q4g64 | 11.91 | 90.625 | 0.075555 | 1.74237 | REJECTED — KL 2.5× bar |
| `q4_all_g32` | Q4g32 / Q4g32 | 11.24 | 88.802 | 0.075873 | 1.76921 | REJECTED — KL 2.5× bar |
| `q4proj_q6lm` | Q4g64 / Q6g128 | 10.21 | 91.146 | 0.063618 | 1.73923 | REJECTED — KL 2.1× bar |
| **`q6proj_q4lm`** | **Q6g128 / Q4g128** | **6.35** | **93.750** | **0.043656** | **1.66681** | **KEPT — default** |
| `q6_all` | Q6g128 / Q6g128 | 4.69 | 92.448 | 0.029848 | 1.69404 | KEPT — quality-first alt |
| `q4_lm_mxfp4` | W8g128 / MXFP4g32 | 4.36 | — | — | — | KEPT — not TF-priced |
| `q4_lm_nvfp4` | W8g128 / NVFP4g16 | 4.08 | — | — | — | KEPT — not TF-priced |
| `q4_lm` | W8g128 / Q4g128 | 4.01 | 94.531 | 0.045874 | 1.67742 | KEPT — head-only alt |
| `q6_lm` | W8g128 / Q6g128 | 1.04 | — | — | — | KEPT — inside twin spread |
| — | **`w8_full` (bar)** | — | 94.792 | 0.030583 | 1.69752 | — |

Three of the four 5-block confirmations (the fourth, `q6_all`, is in
`paired-ab-5blocks-q6_all.json`):

| confirmed candidate | bar → opt | gain% | blocks | drift (base/opt) | peak GB | swap |
|---|---:|---:|---:|---:|---:|---:|
| `q6proj_q4lm` (default) | 6.360 → 5.957 | **6.35** | 5/5 | 0.118 / 0.182 | 65.68 | +0.0 |
| `q4proj64_q4lm128` | 6.360 → 5.585 | 12.19 | 5/5 | 0.079 / 0.210 | 65.42 | +0.0 |
| `q6_all` | 6.350 → 6.065 | 4.69 | 5/5 | 0.195 / 0.242 | 65.80 | +0.0 |

**The default is not the fastest variant, deliberately.** The win bar states
that an arm "worse on PPL/KL at equal speed, is NOT a win". Every variant faster
than `q6proj_q4lm` buys its speed with a 2.1–3.3× mean-KL regression against the
bar. `q6proj_q4lm` is the fastest variant that is **better than `w8_full` on
PPL** (1.66681 < 1.69752) while keeping mean KL within 1.43× and teacher-forced
top-1 within 1.04 pp. The faster Q4 variants are retained as **named opt-ins**,
not deleted, so a later owner decision can revisit them.

## 3. Honest answer to the task's framing: Q4 does **not** pay here

`TASK.md` §0 says the honest possible outcome is "Q4 does not pay here". That is
what the quality axis found, with one important nuance on the speed axis.

- **On quality, Q4 loses.** Every Q4-*projection* variant is 2.5–3.3× worse on
  mean KL than the `w8_full` bar. The kept arm narrows only the `lm_head` to Q4
  and the projections to **Q6** — i.e. the win comes from *Q6 projections plus a
  Q4 head*, not from Q4 projections.
- **On speed, Q4 is genuinely faster** — `q4_all` reaches −12.95% in isolation
  and −12.19% confirmed over 5 blocks. The blocker is quality, not latency.

**Realized byte cut vs realized bandwidth**, as the task required:

| arm | scoped bytes | vs BF16 | realized gain |
|---|---:|---:|---:|
| BF16 (default-off) | 3.862 GB | — | — |
| `w8_full` (bar) | 1.991 GB | −48.44% | −24.68% (stage-3 figure, vs default-off) |
| `q4_mixed` `q6proj_q4lm` | **1.413 GB** | **−63.41%** | **−6.35% vs the bar** |

The `weight-only-w8-scoped-by-m-metal` recipe predicted W4 realizing only 64–73%
of its byte cut. Here the Q4/Q6 arm's extra 0.578 GB cut (1.991 → 1.413 GB)
converted into only 0.404 ms — **the byte cut is real and the latency conversion
is poor**, exactly the recipe's warning, and consistent with the preserved
microbenchmark's finding that every quantized mode runs *below* this boot's
644.3 GB/s read-only anchor.

## 4. Evidence — where the time goes, and what the profile said

Per `enginetailor-profiling` / `metal-profile-report` /
`enginetailor-measurement-design` (references/metal.md), the decode cycle at this
tip is GPU-busy 99.19–99.25% with ~46 command buffers/token and ≤8.5 µs
drain/host-late (carried from the accepted tip-reprofile rung, `qwen4-native-tip-reprofile-graph`),
so the candidate space is **byte traffic**, not launch overhead — which is why
this task did not re-run a Metal System Trace and instead priced the roles
directly. `fast_decode.STATS` from the paired run confirms every fused rung
actually executed (no silent fallback):

```
gdn_calls 115200 / gdn_w8_calls 115200      qsa_w8_calls 38400
moe_calls 153600 / moe_mxfp8_swiglu_calls 153600 / moe_down_combine_calls 153600
moe_down_shared_w8_calls 153600             shared_expert_w8_calls 153600
hc_calls 311040                             tip_reprofile_qsa_calls 38400
lm_head_w8_calls 3840                        lm_head_certified_calls 0
```

`lm_head_w8_calls = 3840` = one per generated token across all 30 arm-visits
(5 blocks × 2 arms × 3 windows × 128 tokens), and **`lm_head_certified_calls = 0`**
— see §6.

**Decode-shape per-role probe** (M=1, BF16 activations, this boot, ms/GEMV):

| role | shape | BF16 | W8 g128 | Q6 g128 | Q4 g128 |
|---|---|---:|---:|---:|---:|
| `gdn_in` | 12352×2048 | 0.2616 | 0.2290 | 0.2113 | 0.1953 |
| `gdn_out` | 2048×4096 | 0.2233 | 0.2266 | 0.2266 | 0.2284 |
| `qsa_in` | 9856×2048 | 0.2125 | 0.1763 | 0.1775 | 0.1953 |
| `qsa_out` | 2048×4096 | 0.2082 | 0.2000 | 0.1963 | 0.1946 |
| `shared_sgu` | 1025×2048 | 0.1985 | 0.1854 | 0.2091 | 0.1947 |
| `shared_down` | 2048×512 | 0.1469 | 0.1476 | 0.1471 | 0.1499 |
| `lm_head` | 248320×2048 | 2.7537 | 0.6796 | 0.5177 | 0.4168 |

**Metal KernelWiki** was queried for the symptom (`mwiki query` on quantized
GEMV byte-bound vs dequant-bound); the pages used were the quantized-matmul
mode table and the affine-vs-fp scale-layout pages, which confirmed the
mode/group-size/bit combinations probed above (`affine` 32/64/128 with bits
1–8; `mxfp4` g32; `nvfp4` g16) and that `mx.quantize`/`mx.quantized_matmul`
take the same `(group_size, bits, mode)` triple. This is a **mechanism check, not
an acceptance authority**.

## 5. A hypothesis the measurement falsified — recorded, not buried

**Hypothesis (from the isolated probe above):** only `lm_head` is byte-bound, so
`q4_mixed` should narrow the head alone and leave the projections at W8; a global
Q4 should *not* pay.

**Result: falsified.** In engine, `q4_all` (Q4 everywhere) beat head-only `q4_lm`
by **8.94 pp** (12.95% vs 4.01%), and the kept default gets 6.35% where head-only
`q4_lm` gets 4.01%. The isolated probe priced each GEMV as a **separate serial
launch**; in the real decode cycle the 40 layers' projections pipeline against
each other and against the fused MoE/HC kernels, so their bytes are not free even
though no single GEMV is bandwidth-bound alone.

This is the same inversion `weight-only-w8-scoped-by-m-metal` warns about ("byte
count is not latency, in **either** direction") and that stage 3's A1 already
demonstrated on this target (`split_rs_bf16_sgu_w8_g128` slower than BF16
despite a 38.72% byte cut). The lesson is directional and worth carrying: **an
isolated per-op microbenchmark predicted the wrong sign for the projections, and
only the paired in-engine run settled it.** The code comment in `fast_decode.py`
now states this explicitly so the next task does not re-derive the wrong default
from the same probe.

## 6. The certified `lm_head` screen does not compose — a first-class result

`TASK.md` §0 asked for a measurement if "the Q4 arm's `lm_head` quantization
makes the certified screen redundant or conflicting". It does, and the mechanism
is structural rather than a tuning accident:

`_ScopedW8LmHead.__call__` checks the **quantized GEMV first** and only falls
through to the certified screen when no quantized head plan exists. So whenever
`DENSE_QUANT_MODE` is `w8_full` **or** `q4_mixed`, the screen is bypassed and its
q8 g64 copy (0.5245 GB) is dead weight. The paired run confirms it directly:
`STATS['lm_head_certified_calls'] = 0`, `lm_head_w8_calls = 3840`.

**Consequences, measured:**
- The screen is active **only on the default-off path** (`DENSE_QUANT_MODE=off`).
- Both arms of this A/B replace the screen's *exact* argmax with a *lossy* GEMV.
  That is why the governing quality comparison is against `w8_full`, not against
  default-off — and why the `w8_full` bar's own teacher-forced top-1 is 94.792%,
  not 100%.
- The screen and a quantized head are **not additive**; they touch the same
  1.017 GB from opposite sides. The task's caution that they "may not compose
  additively" is confirmed: they do not compose at all.

## 7. Quality — Inkling-2 Layer A + Layer B on the opt-in arm

Run **before** the benchmark, per protocol.

**Layer A — real-prompt E2E** (`quality-layer-ab-q6proj_q4lm.json`): all three
frozen windows generated 192 tokens with **zero loops and zero degeneration**
(automated repeated-n-gram detector: 0 hits at n = 8/12/16/20 on every arm and
window). Free-running token streams differ from `w8_full` — expected under
non-bit-exact greedy decode once an early wording token differs (recipe
`teacher-forced-tokens-do-not-freeze-stage-conditioning`): agreement e1k 1.042%,
e4k 2.083%, e16k 0.521%. Read side-by-side, the optimized arm's continuations
are fluent, on-register technical prose in both English and Chinese, with no
truncation and no new nonsense.

**Layer B — long-context semantic needle retrieval** (`BLUE-FALCON-7391` at ~50%
depth of the e16k window):

| probe | needle in prompt | `w8_full` answered | `q4_mixed` answered |
|---|---|---|---|
| full window | yes | **yes** | **yes** |
| local-tail control (2048 tok) | no | **no** | **no** |

`local_tail_is_needle_free: true`. Full-context exact retrieval **passes** and
the local-tail control correctly **declines** in both arms — no silent
long-context retrieval break. Same result for `q6_all` and
`q4proj64_q4lm128` (`quality-layer-ab-*.json`).

**Teacher-forced, per window** (the governing measure):

| arm | all | e1k | e4k | e16k | mean KL | max KL | PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| default-off | 100.000 | 100.000 | 100.000 | 100.000 | 0.000000 | 0.000000 | 1.62987 |
| `w8_full` (bar) | 94.792 | 92.969 | 91.406 | 100.000 | 0.030583 | 4.246774 | 1.69752 |
| **`q6proj_q4lm`** | **93.750** | 93.750 | 89.062 | 98.438 | **0.043656** | **1.479860** | **1.66681** |

Transparent reading, flattering or not: the candidate is **1.04 pp below the bar
on teacher-forced top-1** and **1.43× the bar on mean KL**, and **better than the
bar on PPL** (−0.03071) and on max KL (1.479860 vs 4.246774, −65.1%). The
top-1 and mean-KL gaps are real and are stated here rather than smoothed over;
the PPL and max-KL improvements are equally real. The win bar's disqualifier —
"slower than `w8_full`, or worse on PPL/KL at equal speed" — is not triggered:
the arm is faster, and better on PPL.

## 8. Win bar — all five items

1. **Default-off unchanged — PASS.** `QWEN4_DENSE_QUANT=off`:
   `native_smoke` **SMOKE PASS**; `gate_native` **GATE PASS 384/384 = 100.000%**;
   **CONTROL PASS** at 50.000%. `_dense_quant_mode_from_env()` still returns
   `"off"` for unset or empty, and **zero** Q4/W8 buffers are allocated when off
   (`prepare_dense_quant_w8` is reached only from the `q4_mixed` / `w8` /
   `w8_full` branches of `apply_fast_decode_opts`). Logs:
   `native-smoke.log`, `gate-faithful.log`, `gate-control.log`.
2. **5/5 paired blocks vs the re-measured bar — PASS.** 6.360 → 5.957 ms,
   5/5 won, drift 0.118%/0.182% ≤ 0.5%, +0.0 MB swap, peak 65.68 GB ≤ 72 GB,
   every case non-regressed (all three improved).
3. **Inkling-2 Layer A + Layer B on the opt-in arm — PASS.** §7.
4. **top-1 / PPL / KL reported transparently, and compared against `w8_full` on
   the same metrics — PASS.** §7.
5. **M>1 prefill stays BF16 — PASS.** Every mixed dispatch site is guarded by
   `x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == 1`; the BF16 `nn.Linear`
   weights are never replaced, only shadowed by a quantized copy.

**WIN bar:** `ENABLE` plus ≥ 5% below the accepted tip. The arm is **−6.35%**
against the bar re-measured at this base — above the campaign's 1.5%
`min_e2e_gain` and above the 5% bar.

## 9. Recipes — what each one changed

- **`weight-only-w8-scoped-by-m-metal` — DID_NOT_HOLD.** Two of its specific
  claims failed on this target, and both are recorded rather than argued away:
  (a) its W4 realization band (64–73% of the byte cut) does **not** describe the
  in-engine conversion here — the arm's extra 0.578 GB cut over `w8_full`
  converted into only 0.404 ms; (b) more importantly, its "measure the
  realization ratio per bit-width before choosing one" step, done as an
  **isolated per-op microbenchmark**, predicted the *wrong sign* for the
  projections (§5). Its M-scoping rule and its "do not assume the output head
  must stay high-precision" guidance both **held** and were followed.
- **`qmm-bm64-doubles-weight-tile-reuse` — NOT_APPLICABLE.** Its precondition
  `BM divides M` is false at M=1 decode; no tile parameter was touched. Its
  measured negatives (`BM=128` 1.6–14.5% slower; all 12 `BN=16` tiles 3.3–42%
  slower) were respected as a design-space constraint and not re-derived.
- **`semantic-review-catches-what-numeric-gate-passes` — HELD.** Layer A + B
  were run **before** the benchmark, and the complete answers were read rather
  than only the numeric gate. The Q4-projection variants would have passed a
  speed-only screen at −12.95% and were rejected on quality.
- **`teacher-forced-tokens-do-not-freeze-stage-conditioning` — HELD.** Free-running
  agreement collapses to 0.5–4.2% on every arm while teacher-forced top-1 stays
  89–95%; the two were reported separately and never conflated, and the
  governing comparison is the teacher-forced one.

## 10. Scope, guards, and what I did not do

- **No oracle, gate, harness, or `tests/**` edit.** Verified: the only files
  changed are `fast_decode.py` (vendored model code) and `native_bench.py` —
  both named in the contracted `source_change_paths`. `tests/**` untouched.
  The teacher-forced evaluator was first written as a new module
  `native_tf_eval.py`; `worker_handoff` rejected it with
  `candidate changed paths outside source_change_paths`, so it was **inlined into
  `native_bench.py`** as `run_tf_eval` behind `--tf-eval` / `--tf-mode`, and the
  out-of-scope file was removed. The inlined version reproduces all three arms
  exactly (`variant-tf-eval-final.json`: off 100.000%/KL 0.000000/PPL 1.62987,
  `w8_full` 94.792%/0.030583/1.69752, `q6proj_q4lm`
  93.750%/0.043656/1.66681 — identical to the pre-inline run).
- **Benchmark re-run on the final source state.** Because inlining changed
  `native_bench.py` after the first contract run, the contract's exact command
  was re-run on the committed source; the numbers in §1 are from **that** final
  run (`paired-ab-5blocks.json`), not the earlier one.
- **Shared venv immutable.** No install/upgrade/uninstall. `mlx.core` has no
  `log_softmax` in 0.32.4 — worked around in my own evaluator with
  `x - logsumexp(x)` rather than touching site-packages.
- **CUDA not touched.** This target is Apple M5 Ultra / Metal; `.gpu-lease`
  records `0` and no device was probed or selected. The CUDA vendor probe was
  not run, per the directive.
- **All GPU work under** `python orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock`.
- **Peak memory ≤ 72 GB, zero swap growth** on every confirmed candidate.
- **Evidence size:** `runs/qwen4-native-quant-mixed-q4-s4/` is **208 KB** of
  compact JSON plus logs — far inside `archive.sh`'s 50 MiB per-file / 128 MiB
  total caps. No traces were emitted.
- **Partial artifacts written as measured**, per the budget rule: 11 screen JSONs,
  2 teacher-forced JSONs, 4 paired confirmations, 3 Layer A/B JSONs, and two
  consolidated summaries (`screen-summary.json`, `evidence-summary.json`) were on
  disk within the first 30 minutes.
- **Known environment items not repaired**, as instructed: `python -m
  enginetailor.smoke` still fails at step [2/3] on `No module named 'torch'`
  (pre-existing, confirmed independently); the lane authorities pass.
- **Co-residency respected:** no file, worktree, or tmux session of
  `minimax-h3-native-m5ultra-stage3` was touched.
- **The stage-3 orphan patch was NOT inherited**, per `TASK.md`. The shared
  `down_proj` Q4 fused seam it implemented is **not** in this delivery: the
  shared-expert role is pinned to affine W8 g128 because the landed Seam-2 MSL
  kernel unpacks affine W8 inline with `gs in (32, 64, 128)`, so a narrower or
  non-affine shared weight would silently fall through that kernel's guard. That
  is a deliberate scope decision, recorded in the code and here; a Q4 shared
  `down_proj` would need a second fused kernel and is out of this task's scope.

## 11. If the owner wants more speed

Not self-dispatched — recorded for the manager, per the addendum's rule that a
worker may report newly discovered ideas but must not self-dispatch them.

`q4proj64_q4lm128` is **confirmed at −12.19% over 5 blocks** (6.360 → 5.585 ms,
5/5, 0.079%/0.210% drift, 65.42 GB, +0.0 MB swap) and passes Layer A + Layer B
with the same needle result. It is rejected **only** by the win bar's quality
disqualifier: mean KL 0.078857 vs the bar's 0.030583 (2.6×), PPL 1.72043 vs
1.69752, teacher-forced top-1 91.927% vs 94.792%. If the owner is willing to
grant a quality tolerance for an opt-in arm, that variant is already
implemented, measured, and available as `QWEN4_DENSE_QUANT_VARIANT=q4proj64_q4lm128`
— it needs a decision, not more engineering.

TASK-DONE qwen4-native-quant-mixed-q4-s4
