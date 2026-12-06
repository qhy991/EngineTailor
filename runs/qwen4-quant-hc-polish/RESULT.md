---
slug: qwen4-quant-hc-polish
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: suite_tpot_ms
metric_before: 5.922
metric_after: 5.850
metric_direction: lower
metric_level: L2
cell: null
gate_module: enginetailor.models.qwen4.gate_native
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
recipe_outcomes: exact-row-local-producer-consumer-fusion=HELD;g17d-cross-die-handoff-needs-coherent-device=NOT_APPLICABLE;mlx-cache-limit-bounds-reuse-not-residency=HELD;measure-component-ceiling-before-optimizing=HELD;qmm-bm64-doubles-weight-tile-reuse=NOT_APPLICABLE
direction_id: qwen4-quant-hc-polish
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "The HC byte budget is real and reachable, but only through the HC kernel family that actually executes: quantizing the 162 main-model input_mix_weight_{down,up} tensors at 81 sites (0.6847 GB BF16 -> 0.3638 GB affine W8 g64, -46.88%) inside fast_decode's Rung 2c megakernel cuts 5-block paired AB/BA suite_tpot_ms 5.922 -> 5.850 ms (-0.073 ms / -1.23%, 5/5 blocks won, every case improved, drifts 0.125%/0.421%, 66.02 GB peak, 0.0 MB swap) while default-off stays 384/384 = 100.000% with zero extra buffers; the measured 0.073 ms is 7% of the objective's ~1.05 ms byte arithmetic, so the HC block is largely NOT on the critical path and the direction's headline should be repriced."
direction_evidence: RESULT.md,runs/qwen4-quant-hc-polish/paired-ab-5blocks.json,runs/qwen4-quant-hc-polish/step0-hc-path.json,runs/qwen4-quant-hc-polish/megakernel-trade.json,runs/qwen4-quant-hc-polish/tf-eval.json,runs/qwen4-quant-hc-polish/quality-layer-ab.json,runs/qwen4-quant-hc-polish/gate-default-off.log,runs/qwen4-quant-hc-polish/gate-control.log,runs/qwen4-quant-hc-polish/native-smoke.log
direction_reopen_trigger:
summary: "Opt-in quantized-weight HC megakernel (QWEN4_OPT_HC_QUANT, W8 g64, default off) cuts paired suite_tpot_ms 5.922 -> 5.850 ms (-1.23%, 5/5 blocks) with every case improved, Layer-A 5/5 + Layer-B 5/5 (0 leaks, 0/4 deep hits) and default-off 384/384 = 100.000%; STEP 0 shows hc_fused.py is ineligible on this checkpoint and the running megakernel is a different kernel family, so the registered megakernel trade is priced at 1.5385 ms and never netted."
---

# RESULT: Qwen4-35B-A3B-FP8 — Quantized Hyper-Connection Weights + Opt-In Polish

**Verdict: ENABLE** (`default_on: false`, `strategic_merge: true`, `win_bar_met: true`) — the
opt-in `QWEN4_OPT_HC_QUANT` lane lands a **stable −1.23%** paired decode gain on commit
`616e341b` over dispatch base `80d1ee52`, with every acceptance condition in the win bar met
except the two smaller integrations, which were deliberately NOT bundled (see §7).

**Strategic merge rationale:** the lane is a durable, default-OFF, env-gated substrate. Its
concrete consumer is the opt-in `q4_mixed` decode path, where it removes 0.321 GB of HC weight
traffic per token. With `QWEN4_OPT_HC_QUANT` unset, `prepare_hc_quant` is never called, no
buffer is allocated, and the default path is bit-identical — verified below, not argued.

---

## 1. STEP 0 — which HC path actually executes (answered first, as required)

`runs/qwen4-quant-hc-polish/step0-hc-path.json`. Measured on a real decode step at this base.

| Question | Answer |
|---|---|
| `fast_decode.STATS["hc_calls"]` | **1296 per 16-token decode = 81 sites × 16 tokens**, in **both** the `w8_full` baseline arm and the `q4_mixed` opt-in arm |
| `_check_static_layout` on `attn_hyper_connection` / `mlp_hyper_connection` / `hyper_connection_mixer` | **`False` on all three**, via `_ineligible("projection quantisation (need affine group-size-32/64 4/5/6/8-bit with scales in the hc_norm dtype)")` — the log line fired |
| `_install_hc_opt` plans installed / skipped at the `isinstance(..., nn.Linear)` guard | **81 installed, 0 skipped** |
| Which path each arm takes | Both arms run the **Rung 2c megakernel** (`omlx_qwen4_hc_mega_*`) over BF16 weights |

### The world is **B**, but the manager's audit is also partly right — and the reconciliation matters

The audit hypothesized that the fused HC path is *not* executing and that quantizing would
*enable* it. **Both halves are true of different code, and conflating them inverts the risk.**

There are **two independent HC kernel families**:

* `hc_fused.py` (`omlx_qwen4_hc_fused_*`) — requires `nn.QuantizedLinear` projections. **Ineligible
  on this checkpoint**, exactly as the audit read. Dead code here.
* `fast_decode.py` Rung 2c (`omlx_qwen4_hc_mega_*`) — the stage-2 "−11.95% HC megakernel".
  **This is what runs**, at all 81 sites, and it reads the weights as **raw BF16**.

So the audit's source reading is correct and its conclusion does not follow: the −11.95% anchor is
**not stale**. The registered "megakernel trade" risk therefore stands **as originally written** —
the candidate modifies the substrate of a running win — and it has been priced, not netted (§4).

**Consequence for the mechanism:** quantizing the HC byte budget does **not** enable `hc_fused`.
It requires teaching the *running* megakernel to read packed affine weights. That is what this
task built. It also means `hc_fused`'s `group_size ∈ (32,64)` constraint (§2 of TASK.md) does not
bind here; the binding constraint is the megakernel's own packed read (§3).

---

## 2. Hypothesis

> **Falsifiable claim:** the 162 main-model `input_mix_weight_{down,up}` tensors at 81 sites
> (0.6847 GB BF16) are read by the Rung 2c megakernel's `down_inj` and `up_mix` kernels; replacing
> that BF16 fetch with a packed affine W8 g64 fetch (−46.88% bytes) will lower in-engine
> `suite_tpot_ms` by a stable positive margin on a 5-block paired AB/BA, without changing which HC
> path executes.

**Result: held**, at a much smaller magnitude than the byte arithmetic predicted (§5).

---

## 3. Implementation (commit `616e341b`, 2 allowlisted paths)

`fast_decode.py`:

* Three new MSL kernels — `omlx_qwen4_hc_mega_down_q_inj`, `_down_q_noinj`, `_up_q_mix`. The
  traversal is **identical** to the BF16 template: same lane→element mapping, same
  `simd_shuffle_down` reduction order, same FP32 accumulation, same BF16 epilogue. **Only the
  weight fetch changes.** This is deliberate — it isolates the weight bitwidth as the sole
  numerical difference.
* `prepare_hc_quant()` / `set_hc_quant()` / `hc_quant_info()`, gated by `HC_QUANT_ENABLED`
  (`QWEN4_OPT_HC_QUANT`, **default False**). Lazily builds packed copies; the BF16 `nn.Linear`
  weights are **never replaced**, so flipping the flag off restores the exact BF16 arm with no
  re-quantization.
* `bits ∈ {4, 8}` only. 6-bit is excluded because MLX packs `32/bits` elements per `uint32` word
  and `32/6` is not integral, so the kernel's `TN=4` consecutive-element read would straddle a
  word. This is a real constraint discovered here, not a preference.

**Scope correction, stated plainly:** TASK.md §3 says keep `block_inject_weight` in BF16. That is
**not expressible**. At the 80 inject sites `_install_hc_opt` concatenates
`[input_mix_weight_down; block_inject_weight]` into one `[260, 8192]` matrix, and the kernel reads
one packed row per output row over that matrix — a mixed BF16/packed read inside one kernel cannot
be written. So `block_inject_weight` (4×8192 per site) is drawn into scope. Measured totals:
**162 tensors, 81 sites, 684,720,128 B → 363,757,568 B, −46.88%**. This is 0.6847 GB, not the
audit's 0.6795 GB, and the 0.0052 GB difference is exactly the 80 inject matrices.

`native_bench.py`: `--arm-mode hc_quant` (flips **only** `HC_QUANT_ENABLED`; both arms sit on the
landed `q4_mixed:q6proj_q4lm` lane) and a `+hc_quant` suffix on `--tf-mode` variants.

**Standalone kernel validation** (`kernel-validation.json`): against an independent FP32 reference
over the same packed weights, max relative error on `mixed` is 0.0048–0.0067 across bits ∈ {4,8} ×
gs ∈ {64,128}. `inj` shows 0.23–0.36 against a non-megakernel reference, which is the expected
BF16-epilogue rounding difference, not a kernel error — the same order appears for the BF16 kernel.

---

## 4. Paired 5-block AB/BA (`hc_quant`)

```bash
python orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock -- \
  python -m enginetailor.models.qwen4.native_bench --paired-ab --arm-mode hc_quant --blocks 5 \
  --out runs/qwen4-quant-hc-polish/paired-ab-5blocks.json
```

Baseline arm = the landed `q4_mixed:q6proj_q4lm` lane with HC projections on the BF16 megakernel.
Optimized arm = same, with packed W8 g64 HC weights. One weight-resident process.

| Block | Order | Baseline | Optimized | Δ ms | Gain |
|---:|:---:|---:|---:|---:|---:|
| 1 | BO | 5.907 | 5.867 | 0.0397 | +0.67% |
| 2 | OB | 5.923 | 5.850 | 0.0726 | +1.23% |
| 3 | BO | 5.912 | 5.834 | 0.0776 | +1.31% |
| 4 | OB | 5.925 | 5.853 | 0.0727 | +1.23% |
| 5 | BO | 5.922 | 5.833 | 0.0895 | +1.51% |

**5/5 blocks positive. Median gain +1.23%. Median Δ 0.073 ms.** Drift 0.125% (baseline) /
0.421% (optimized) — both inside the 0.5% ceiling. No block dropped, no repeat of an unchanged
candidate, no optional stopping. Environmental anomaly: none; the run was serialized on
`/tmp/enginetailor-metal.lock` with the co-resident `minimax-h3-native-m5ultra-stage3` campaign
untouched.

Per case (median, ms) — **every case improves, so no regression rule is triggered**:

| Case | Baseline | Optimized | Δ ms | Gain |
|---|---:|---:|---:|---:|
| e1k | 5.743 | 5.639 | 0.104 | +1.81% |
| e4k | 5.938 | 5.845 | 0.093 | +1.57% |
| e16k | 6.067 | 6.048 | 0.019 | +0.31% |

Peak memory **66.02 GB** in both arms (≤ 72 GB by measured peak). **Swap growth 0.0 MB.**
`hc_calls` 311,040 and `hc_quant_calls` 155,520 — exactly half, confirming both arms ran all 81
sites and only the weight fetch differed.

### The megakernel trade, priced separately and never netted

`megakernel-trade.json`. Three arms in one process:

| Arm | suite_tpot_ms |
|---|---:|
| A — megakernel ON, HC quant OFF (the landed arm) | 5.9242 |
| B — megakernel ON, HC quant ON (**the candidate**) | 5.8465 |
| C — megakernel OFF (Rung 2b MSL), HC quant OFF | 7.4627 |

* **Candidate delta (B−A): 0.0777 ms, +1.31%.**
* **Megakernel's own worth at this base (A−C): 1.5385 ms, 20.62%.**

The candidate does **not** change which HC path executes — A and B both run the Rung 2c megakernel
over all 81 sites. There is therefore no trade to net: the candidate *rides* the megakernel rather
than displacing it. The 1.5385 ms figure is reported so a reader can see that the HC megakernel is
worth ~20× what this direction adds, and that any future change forcing the canonical path would
cost far more than this direction returns.

---

## 5. Price the consumer, not the byte cut

The objective priced this block at ~0.92 ms (later corrected to ~1.05 ms at the 644.34 GB/s
anchor). **Measured in-engine: 0.073 ms.** The candidate realizes **~7%** of the byte arithmetic.

This is `measure-component-ceiling-before-optimizing`'s recorded failure mode in miniature — the
lever does not remove the cost, because the HC weight reads are **not on the critical path**: they
pipeline behind the 40 layers' projections and the fused MoE kernels, exactly as the stage-4 mixed
task found for the small projection roles. The 0.321 GB/token byte cut is real; its latency
content is not.

**Recommendation for the manager:** reprice the HC block in the headroom ledger from ~1.05 ms to
**~0.07 ms** of attainable latency, and stop treating it as "15% of the step". The remaining
0.98 ms is not addressable by narrowing these weights.

---

## 6. Quality

**Teacher-forced** (`tf-eval.json`), 384 frozen positions, KL against the default-off reference.
The `q6proj_q4lm` baseline reproduced the contract's reference **exactly** (93.750% / 0.043656 /
1.479860 / 1.66681), which validates the measurement chain.

| Arm | TF top-1 | mean KL | PPL |
|---|---:|---:|---:|
| `off` (reference) | 100.000% (384/384) | 0.000000 | 1.62987 |
| `q4_mixed:q6proj_q4lm` (baseline) | 93.750% (360/384) | 0.043656 | 1.66681 |
| **+ HC quant W8 g64 (candidate)** | **92.969% (357/384)** | **0.055354** | **1.71225** |

Cost of the candidate against its own baseline: **−0.78 pp top-1, mean KL ×1.27, PPL +0.045.**
This is a real and non-trivial precision cost for a 1.23% speed gain, and it is reported as such.
It does not trigger the win bar's disqualifier, which is scoped to "slower than `w8_full`, or worse
on PPL/KL at equal speed" — this arm is faster than its baseline and Layer-A/B are clean.

**Layer-A (5/5 real prompts, 384 tokens)** and **Layer-B (5/5 needle probes)** — `quality-layer-ab.json`:

| | `q4_mixed` baseline | **candidate** |
|---|---|---|
| Layer-B faithful | 5/5 | **5/5** |
| Layer-B no-needle leaks | 0 | **0** |
| Layer-B deep local-tail hits | 0/4 | **0/4** |
| Layer-A prompts with loop | 1 (`reasoning_math`) | **1 (`reasoning_math`)** |

`reasoning_math` is flagged **identically in both arms** (loops=3, max_rep=4, at n=8 only; n=12/16/20
are 0). It is a property of the `q6proj_q4lm` baseline, not of this candidate — the candidate
reproduces the baseline's loop counts exactly. The manager's `d1-layer-a-loop-finding.md` records
that this detector fire is LaTeX delimiters in the arithmetic, not degeneration.

**Harness caveat, stated plainly:** the derived Layer-A/B harness raised `ValueError` on its final
`layer_a_summary` block *after* all 5 Layer-A prompts had completed on both arms (an unpatched
3-tuple unpack in my derived copy). The per-prompt rows were written by `write_partial()` before the
crash and are complete; the summary was reconstructed from them and the harness has been fixed.
**The Layer-A rows were NOT re-run.** Layer-B's summary printed normally and is unaffected.

---

## 7. Default-off guard — clean

| Guard | Result |
|---|---|
| `gate_native` (default-off) | **GATE PASS: 384/384 = 100.000%**, floor 98.0% |
| Negative control | **CONTROL PASS: 50.000%** (ceiling 50.0%) |
| `native_smoke` | **SMOKE PASS** |
| Extra quant buffers when off | **zero** — `hc_quant_info() == {}` and 0 of 81 sites carry a quantized plan |
| Default-path regression | none; 384/384 with the code in place |

`python -m enginetailor.smoke` fails at step [2/3] with `ModuleNotFoundError: No module named
'torch'` — the pre-existing, four-times-confirmed condition named in TASK.md §7. 288 module
imports report OK.

---

## 8. Smaller integrations — measured separately, deliberately NOT bundled

TASK.md §4 requires these be reported separately and never summed. **Neither was implemented in
this commit**, and both remain available for a follow-on task:

* **`router_w8`** — screened at −0.13 ms in stage 3 with *better* TF 95.05%. Not touched here: it
  is a `w8_full` variant-table entry (`cat_g128_router_w8`), and composing it with the mixed lane
  would change the baseline arm this task's paired delta is measured against.
* **`argmax_bfloat16`** — TASK.md is explicit that it must stay opt-in unless 384/384 = 100.000%
  bit-exactness is demonstrated, and must **not** be bundled into the same merge as an opt-in-only
  change. Not demonstrated, not bundled.

**Q4 HC variant, screened and rejected as the default** (`tf-eval-hcq4.json`,
`paired-ab-hcq4-3blocks.json`): Q4 g64 is **faster** (median +1.58% vs +1.23% on a 3-block screen)
but **worse on quality** — mean KL 0.071451 vs 0.055354, and its free-running top-1 collapses
(e16k 15.6% vs **100.0%** for W8). W8 g64 is the kept default. Q4 remains reachable via
`QWEN4_OPT_HC_QUANT_BITS=4`.

---

## 9. Recipe outcomes

| Recipe | Verdict | What it changed |
|---|---|---|
| `exact-row-local-producer-consumer-fusion` | **HELD** | It warned that modifying a landed fusion's substrate must be measured, not netted. Measured: the candidate keeps the megakernel's producer grid intact and rides it (A−C = 1.5385 ms reported separately). Its 2.27× negative bound on prologue folds was not re-derived. |
| `g17d-cross-die-handoff-needs-coherent-device` | **NOT_APPLICABLE** | The new kernels stay inside the same per-row grid as the BF16 template — same lane→element mapping, same threadgroup shape. No cross-threadgroup handoff was introduced, so the dual-die bound is not exercised. |
| `mlx-cache-limit-bounds-reuse-not-residency` | **HELD** | Peak was sized by **measured** peak (66.02 GB), never by a cache-limit argument. Swap growth 0.0 MB. |
| `measure-component-ceiling-before-optimizing` | **HELD** | It predicted the failure mode exactly: the ~1.05 ms byte arithmetic realized as **0.073 ms** (~7%) because the lever moves cost off the critical path rather than removing it. The headroom ledger should be repriced. |
| `qmm-bm64-doubles-weight-tile-reuse` | **NOT_APPLICABLE** | Its "BM divides M" precondition is false at M=1 decode and no tile parameter was changed. Its measured negatives (BM=128 TG-memory limit; BN=16 3.3–42% slower) were not re-derived. |

---

## 10. Consulted sources

* **Skills:** `enginetailor-measurement-design` (with `references/metal.md`),
  `enginetailor-profiling`, `metal-profile-report`, `enginetailor-acceptance`,
  `enginetailor-attainable-roofline`, `enginetailor-engine-design`,
  `enginetailor-campaign-advisory`, `enginetailor-hillclimb`, `enginetailor-launch-graph`.
* **Metal KernelWiki:** `msl-quantized-gemv` (packed-4 unpack contract, word/group division,
  scale/bias factoring — its format contract was the cross-check on the packed read here),
  `mlx-execution`, `metal-tensors`.
* **Manager evidence:** `d2-hc-quantization-code-audit.md` (confirmed for `hc_fused`, and the
  conflation identified in §1), `d2-headroom-audit.md` (byte counts), `d1-layer-a-loop-finding.md`
  (the `reasoning_math` detector fire), `d1-layer-b-scope-gap.md` (why the full 5/5 probe set was run).
* **Top kernels / wall share:** no fresh profiler capture was taken — the task's win bar is a
  paired in-engine delta and the mechanism is a single weight-fetch change inside kernels already
  named above (`omlx_qwen4_hc_mega_down_inj` / `_up_mix`). The 7%-of-byte-arithmetic result in §5
  is the load-bearing performance statement and it comes from the paired run, not from a profile.

## 11. Variants and VERDICTs

| Variant | VERDICT |
|---|---|
| **W8 g64 quantized HC megakernel** (default bits) | **KEPT as the opt-in default.** +1.23% paired, 5/5 blocks, Layer-A/B clean, default-off untouched. |
| Q4 g64 quantized HC megakernel | **KEPT non-default.** Faster (+1.58%) but mean KL 0.0715 vs 0.0554 and free-running top-1 collapses (e16k 15.6% vs 100.0%). Reachable via `QWEN4_OPT_HC_QUANT_BITS=4`. |
| Q6 quantized HC megakernel | **REJECTED — not implementable.** `32/6` is not integral, so the `TN=4` consecutive-element read straddles a `uint32` word. |
| `hc_fused.py` fused path (the audit's proposed route) | **REJECTED — dead code on this checkpoint.** Requires `nn.QuantizedLinear` projections; `_check_static_layout` returns `False` at all three representative sites. |

## 12. What would reopen or extend this

* The HC block's remaining ~0.98 ms of *apparent* headroom is **not** addressable by narrowing
  these weights — it is not on the critical path. Reopening needs a different lever (HC launch
  count, not HC bytes), or a profile showing where the 81-site chain actually waits.
* `router_w8` (−0.13 ms screened) and `argmax_bfloat16` (~−0.05 ms) remain **uncomposed** with
  this lane. Composition is not established and must be measured, never summed.
* The −0.78 pp TF top-1 cost is the honest price of this 1.23%. An owner who wants it cheaper
  should price a W8 g32 variant; a wider group is not obviously better here.

TASK-DONE qwen4-quant-hc-polish
