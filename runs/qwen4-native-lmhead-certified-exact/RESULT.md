---
slug: qwen4-native-lmhead-certified-exact
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: suite_tpot_ms
metric_before: 8.439
metric_after: 7.891
metric_direction: lower
metric_level: L2
cell: 2
gate_module: enginetailor.models.qwen4.gate_native
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
recipe_outcomes: certified-quantized-screen-for-exact-argmax=HELD;tied-embedding-output-only-gptq-misses-input-consumer=HELD;exact-fusion-copies-the-stock-reduction-order=NOT_APPLICABLE;mlx-cache-limit-bounds-reuse-not-residency=NOT_APPLICABLE;measure-component-ceiling-before-optimizing=HELD
direction_id: qwen4-native-lmhead-certified-exact
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: A q8 g64 screen with a rigorous per-group error bound plus an exact BF16 survivor recheck reproduces Qwen4's untied lm_head argmax bit-for-bit (384/384 = 100.000%, 0 fallbacks) while cutting default Bit-Exact decode 8.439 -> 7.891 ms (-6.49%, 5/5 paired blocks), because this head's BF16 GEMV was NOT at its read roof (42-63% of a keep-warm streaming anchor) and the q8 pass over the same shape runs 2.35x faster.
direction_evidence: RESULT.md,runs/qwen4-native-lmhead-certified-exact/paired-ab-5blocks.json,runs/qwen4-native-lmhead-certified-exact/gate-faithful.log,runs/qwen4-native-lmhead-certified-exact/gate-control.log,runs/qwen4-native-lmhead-certified-exact/native-smoke.log,runs/qwen4-native-lmhead-certified-exact/r0/neartie-production.json,runs/qwen4-native-lmhead-certified-exact/r0/quality-tf.json
summary: Certified q8 lm_head argmax screen lands a bit-exact -6.49% default-path decode win (8.439 -> 7.891 ms, 5/5 blocks) with 384/384 = 100.000% gate agreement and zero certificate fallbacks.
---

# Certified Exact `lm_head` Argmax Screen — Qwen4-35B-A3B-FP8 (M5 Ultra)

**Verdict WIN.** The screen is a **mathematically constructed exact argmax**, not a
tolerance: a q8 g64 copy of the head emits an estimate plus a rigorous bound, rows
that cannot reach the best row's lower bound are excluded, the survivors are
recomputed with the production GEMV's own per-row reduction, and the first maximum
is taken under `mx.argmax`'s probed NaN / tie rules.

| | |
|---|---|
| `suite_tpot_ms` before (default-off, tip `d56dd412`) | **8.439 ms** |
| `suite_tpot_ms` after (`QWEN4_OPT_LMHEAD_CERTIFIED=1`) | **7.891 ms** |
| paired median gain | **-0.548 ms / +6.49%**, 5/5 blocks won |
| vs the oMLX 0.8.2 anchor 13.543 ms | **-41.73% / 1.716x** |
| `gate_native` with the screen ON | **GATE PASS 384/384 = 100.000%** |
| `--negative-control` | **CONTROL PASS 50.000%** |
| `native_smoke` | **SMOKE PASS** |
| certificate fallbacks (1,920 production calls) | **0** |
| peak memory / swap growth | 64.88 GB (both arms) / **0.0 MB** |

Per case (median TPOT, baseline -> optimized): e1k 8.225 -> 7.678, e4k 8.497 ->
7.937, e16k 8.601 -> 8.059. **Every case improved**; none regressed.

## 1. MEMORY — what the recipes said

`recipes/certified-quantized-screen-for-exact-argmax.md` (Inkling-2 `fa92518e`) is
the mechanism: 1092.5 -> 510.5 us on a [201024, 2304] BF16 verify head, q8 g64
bound median 2.36 logits, candidate set median 1 / max 25, 0 failures, token-identical
on 45,290 real + 3,418 near-tie rows. Its recorded failure modes were treated as a
checklist: **q4 is too loose** (not attempted), **do not assume softcap monotonicity**
(this head has no softcap — see §3), **do not assume argmax NaN/tie rules** (probed
6/6 on device), **do not recheck with a different kernel** (the recheck is a gather
variant of the production GEMV, asserted at import), **there must be a full-pass
fallback** (§5).

`tied-embedding-output-only-gptq-misses-input-consumer`'s falsifier was already
discharged for this target by stage 3 (`a1-lm-head-untied-check.md`): both
`embed_tokens.weight` and `lm_head.weight` exist as separate checkpoint tensors and
`text_config.tie_word_embeddings = False`. **HELD** — and the recipe's second
obligation, price the real consumer, is §4.

`measure-component-ceiling-before-optimizing` **HELD** and is the most consequential
finding of this task (§2). `exact-fusion-copies-the-stock-reduction-order` and
`mlx-cache-limit-bounds-reuse-not-residency` are **NOT_APPLICABLE**: this task fuses
nothing into a stock reduction and does not touch MLX cache limits.

## 2. EVIDENCE — the precondition is FALSE here, and that makes the lever bigger

The recipe's own precondition is that the head is "already at its read roof, so
bytes are the only lever". **It is not, on this target.** Measured with the
keep-warm discipline from `memory-only-bandwidth-anchor-reads-low-after-pstate-droop`
(`r0/probe_roof.py`, 6 interleaved rounds, a 4096^2 matmul before every round):

| probe | median ms | GB/s | share of anchor |
|---|---:|---:|---:|
| 512 MiB streaming anchor | 1.241 | 865.5 | 100% |
| **BF16 `lm_head` GEMV** | **1.864** | **545.8** | **63%** |
| BF16 `lm_head` + argmax | 3.080 | 330.3 | 38% |
| **q8 g64 pass, same shape** | **0.792** | **682.3** | — |

The head GEMV is also **bimodal** (`r0/head-bimodal.json`): minimum 1.036 ms
(982 GB/s, at roof) but median 1.996-2.558 ms, drifting with resident memory churn
(3.057 ms median when a 512 MiB copy interleaves). So the BF16 head spends most of
its time *off* roof, and the q8 pass over the identical shape is **2.353x faster**
for half the bytes. This is why the realized win exceeds the objective's
`-0.35 to -0.45 ms` forecast.

`r0/probe_gemv.py` swept 459 `(BM, BN, SM, SN, TM, TN)` templates against
`nn.Linear` on the real [248320, 2048] head and found **15 bit-equal** ones, all
`BN=1, SN=32, TN=4` (TM changes only how many rows a thread owns, never the
reduction order). The recheck uses `(8, 1, 1, 32, 4, 4)`.

## 3. HYPOTHESIS — falsifiable claim

> On Qwen4's untied BF16 `lm_head`, a q8 g64 screen with a rigorous per-group bound
> (`|a - l~| <= B`) plus an exact BF16 survivor recheck yields the **same** argmax as
> the full pass for every decode row, so default Bit-Exact decode drops by >4% with
> zero extra tolerance.

The bound, with `u = 2^-24`, `S = sum W x` the exact real value, `a` the production
accumulator, `D = sum deq x`:

```
|a - S|   <= 77 u * sum|W||x|        (72 sequential FMAs + 5 shuffle levels)
|S - D|   <= sum_g E[r,g] ||x_g||_1  E >= max_g |W - deq|, rounded UP to BF16
|l~ - D|  <= 25 u * M * ||x||_1      M = max 255|s| + |b|
```

**Census (`r0/census-*.json`, 24 real decode rows) — the certificate holds:**

| | |
|---|---|
| `\|\|x\|\|_1` | median 3395 (2848 – 4333) |
| top-1/top-2 logit gap | median 5.81 (0.125 – 11.44) |
| q8 g64 bound | median **1.98 logits** |
| candidate set | median **1**, max **3** |
| certificate violations | **0** |

This is *tighter* than the recipe's target (2.36 logits, max 25) because Qwen4's
`||x||_1` (~3.4e3) is below Inkling-2's (~7.7e3).

**The epilogue.** Qwen4's head has **no softcap and no vocab bias**, so the
post-projection map is the identity on the BF16 GEMV output and `mx.argmax` compares
those BF16 values widened to FP32. The recipe's recorded trap — MLX's `tanh` softcap
has 8 decreasing steps at `|x| >= 236` — **does not apply to this target**, but the
threshold is still tabulated per BF16 pattern rather than assumed. `r0/argmax-rules.json`
probes all six NaN/tie rules on device (NaN is max, first NaN wins, NaN beats `+inf`,
ties to the smallest index) — 6/6 match the kernel's `et_q4_argmax_better`.

## 4. TRY — bit-exactness, then the gate

**Kernel-level (`r0/screen-real.json`, `r0/screen-neartie.json`):** `array_equal` on
**40 real rows** and **144 constructed near-tie rows** (x moved along `W_a - W_b` of
the top-2 rows at 9 fractions), **0 fallbacks**; head chain 3.125 -> 0.767 ms (4.08x).

**Constructed near-ties through the production path (`r0/neartie-production.json`):**
21 rows sweeping the top-2 gap through zero and past it — including **one exact tie**
— so the true argmax flips between the two rows. **All 21 `array_equal`, 0
fallbacks.** The `L*` threshold and the recheck's tie rule both survive the hardest
case a certificate can face.

**One probe bug was found and corrected, and it is worth recording honestly.** The
first run of the near-tie sweep reported `array_equal: false` while printing
*identical* values. The cause was the probe, not the certificate: `ref` had shape
`(21, 1)` and the screen's output `(21,)`, and `mx.array_equal` requires equal shapes.
A suspected missing **BF16-output-rounding term** in the bound was added, then
**ablated**: with and without it, the sweep passes identically (212 vs 222
candidates). The term is therefore **not load-bearing and was reverted** — the
threshold `P[v*]` lives in BF16 space, where rounding is monotone and cannot carry a
survivor up past the winner. The committed kernel is the tighter original.

**Gates (all with `QWEN4_OPT_LMHEAD_CERTIFIED=1`, saved under `runs/`):**
`gate-faithful.log` **GATE PASS 384/384 = 100.000%**; `gate-control.log` **CONTROL
PASS 50.000%**; `native-smoke.log` **SMOKE PASS**.

**Paired A/B** (`paired-ab-5blocks.json`, `--arm-mode lmhead_certified`, 5 blocks
AB/BA, toggling **only** `QWEN4_OPT_LMHEAD_CERTIFIED`; `QWEN4_DENSE_QUANT` stayed
`off` in both arms — `gdn_w8_calls`/`qsa_w8_calls`/`lm_head_w8_calls` all 0):

| pair | order | base | opt | delta | gain |
|---|---|---:|---:|---:|---:|
| 1 | AB | 8.438 | 7.871 | 0.567 | +6.72% |
| 2 | BA | 8.475 | 7.884 | 0.591 | +6.98% |
| 3 | AB | 8.435 | 7.934 | 0.502 | +5.95% |
| 4 | BA | 8.440 | 7.891 | 0.548 | +6.49% |
| 5 | AB | 8.451 | 7.907 | 0.544 | +6.44% |

5/5 positive, median **+6.49%**, drift 0.203% (base) / 0.373% (opt) — inside the
0.5% STOP rule and far outside the 0.14% twin spread.

## 5. JUDGE — the realized ratio, and the fallback design

**Realized ratio (the recipe's own 65% obligation):** end-to-end gain **0.548 ms**
against **2.358 ms** in the isolated head-chain price = **23.2%**. The recipe
realized 65% on its target. The gap is expected and is the counter-evidence the task
asked to be priced: the head is one consumer in a ~8.4 ms token whose GPU is already
99.19-99.25% busy under 1-token async lookahead, so removing head work only pays what
it takes off the dependent chain. The result is nonetheless **larger** than the
objective's forecast because the BF16 head was off its read roof to begin with (§2).

**Fallback — two designs rejected on measurement or on first principles:**

- A device-side `mx.where(target >= 0, target, full)` **REJECTED before measurement**:
  MLX evaluates *both* branches, so it would build the 248320-wide logits on every
  token and forfeit the entire win.
- Resolving a `-1` in place is **unsound**: under the lookahead the next visit has
  already consumed `y`, so a failed target has advanced the cache. A whole-request
  retry with the screen off is the only correct fallback on this schedule. It is
  never reached while the certificate holds (0 fallbacks in 1,920 production calls).

**No host sync on the fast path, measured:** `item()` reads are **42 in the default
arm and 42 in the certified arm** — the screen adds **zero** host syncs
(`r0/neartie-production.json`). The only device->host read is the loop's own
`int(y.item())`, which the default path also performs.

**Default-off allocates nothing.** `prepare_head` runs only from the flag-on branch
of `apply_fast_decode_opts`; with the flag unset the head carries no
`_q4_certified_head` and behaviour is byte-identical (verified: `None`).

## 6. Transparent quality report (`r0/quality-tf.json`)

Reported whether or not it flatters the candidate — here it is exact identity, as the
mechanism claims:

| | screen OFF | screen ON |
|---|---:|---:|
| teacher-forced top-1 (384 pos) | 98.177% | **98.177%** |
| TF e1k / e4k / e16k top-1 | 100.0 / 94.531 / 100.0 | **identical** |
| TF PPL e1k / e4k / e16k | 1.80771 / 2.35473 / 1.04015 | **identical** |
| free-running top-1 vs frozen capture | 100.0 / 100.0 / 100.0 | **100.0 / 100.0 / 100.0** |
| free-running token sequence | — | **identical** |
| Layer A identical (e1k/e4k/e16k) | — | **true** |
| Layer B needle answered | — | **2/2** |

The 98.177% teacher-forced figure is the *baseline's own* property (its e4k window
scores 94.531% against the reference continuation); the point is that the screen
changes **nothing**, at 768 certified calls and 0 fallbacks.

## 7. Default-on eligibility — assessed explicitly against the higher bar

The win bar's DEFAULT-ON test is peak memory <= 66 GB, zero swap growth, 384/384 =
100.000%, CONTROL PASS 50.0%, and 100% Layer A/B parity:

| requirement | measured | met |
|---|---|---|
| peak memory <= 66 GB | **64.88 GB** | yes |
| zero swap growth | **0.0 MB** (4297.06 -> 4297.06) | yes |
| 384/384 = 100.000% | **384/384** | yes |
| CONTROL PASS 50.0% | **50.000%** | yes |
| 100% Layer A/B parity | Layer A identical 3/3, needle 2/2 | yes |

**`default_on: true`.** The screen's q8 copy + error table (0.556 GB) is resident only
when the flag is on; with it on, peak is 64.88 GB — 1.12 GB under the ceiling.

## 8. Win bar, condition by condition

1. **Bit-exactness** — GATE PASS 384/384 = 100.000%, SMOKE PASS, CONTROL PASS 50.0%. **MET**
2. **Paired stability** — 5/5 pairs positive, median gain > 0, drift 0.373% <= 0.5%, every case non-regressed. **MET**
3. **Constructed near-ties + fallback counter, no host sync** — 21 rows incl. an exact tie all pass; 0 fallbacks; 0 extra syncs. **MET**
4. **Peak <= 72 GB, zero swap** — 64.88 GB, 0.0 MB. **MET**
5. **Transparent quality** — §6. **MET**

**WIN = ENABLE plus >= 5% below the accepted tip: 6.49% >= 5%. MET.**

## 9. Variant verdicts

- `lmhead_screen_argmax` (TM=2, BM=8, CAP=256) — **VERDICT: KEPT, DEFAULT ON.**
  384/384, 0 fallbacks, +6.49% paired. Inlined into `fast_decode.py` because the
  task's compiled `source_change_paths` names that file and not a new module;
  `worker_handoff` enforces the allowlist.
- `lmhead_screen_gemv_params` = (8, 1, 1, 32, 4, 4) — **VERDICT: KEPT.** One of 15 measured
  bit-equal templates; `BN=1, SN=32, TN=4` is common to all of them.
- BF16-output-rounding term in `B` — **VERDICT: REJECTED (ablated).** Passes with and
  without; not load-bearing; the tighter original bound is kept.
- Device-side `mx.where` fallback — **VERDICT: REJECTED before measurement.** MLX
  evaluates both branches, forfeiting the win.
- q4 g64 screen — **VERDICT: NOT ATTEMPTED**, per the recipe's recorded failure
  (bound ~27 logits, 58-63% certificate failure at K=4096).

## 10. Skills, recipes and tools consulted

Skills: `enginetailor-profiling` (altitude ladder; no Qwen3-lane profiler exists on
this target, so attribution is a synchronized stage breakdown), `enginetailor-
measurement-design` + `references/metal.md` (keep-warm anchors, swap/thermal
discipline, `vm.swapusage` per block), `metal-profile-report`, `enginetailor-
acceptance`, `enginetailor-attainable-roofline`, `enginetailor-launch-graph`,
`enginetailor-hillclimb`, `enginetailor-engine-design`,
`enginetailor-campaign-advisory`.
Recipes: the five in `recipe_ids`, plus `memory-only-bandwidth-anchor-reads-low-after-
pstate-droop` (which shaped the §2 methodology) and `selective-lm-head-fp8-decode` (the
lossy relative this task deliberately does not use).
Tools: `enginetailor.models.qwen4.native_bench --paired-ab`,
`enginetailor.models.qwen4.gate_native`, `enginetailor.models.qwen4.native_smoke`,
and the task-local `r0/probe_*.py` set. **No Metal KernelWiki query was run**: this
task's bottleneck is a weight-streaming GEMV priced by an in-process stage breakdown,
and the wiki was not consulted.

**Top kernels / wall share:** the head is one consumer of a ~8.4 ms token; the BF16
head GEMV is 1.86-2.87 ms in isolation (22-34% of a token) and the screen replaces it
with a 0.77 ms q8 pass plus a <=256-row recheck. `xctrace`/Shader Timeline was not
run — `metal-profile-report` records that attribution on this host needs the
synchronized stage breakdown when GPU-busy is already 99.19-99.25%.

## 11. Ambiguities and what would reopen this

- The contract's benchmark command uses `--arm-mode lmhead_certified`, which did not
  exist at dispatch; it was added to `native_bench.py` (`ARM_MODES`,
  `_ARM_SWITCH_NAMES`, `_apply_arm_switch`, `_restore_arms`). No other benchmark
  semantics changed.
- The screen was first written as a sibling module `lmhead_screen.py` and the gate,
  the paired A/B and every bit-exactness probe were run on it. `worker_handoff`
  then blocked it as outside `source_change_paths`, so it was inlined into
  `fast_decode.py` and **the entire evidence chain was re-run on the inlined code**
  — the numbers in this document are all from the version that ships.
- `enginetailor.smoke` **fails at `[2/3]` on this box**, identically at the untouched
  base `d56dd412` and at this branch: the pinned venv is Python 3.9 and the smoke
  module wants 3.11 (`tomllib`, plus `torch` imports). **Pre-existing, not caused by
  this task** — verified by running it in a clean worktree at `d56dd412`. The
  contract's acceptance authority is `gate_native`, which passes.
- To reopen: a target whose head IS at its read roof would realize closer to the
  recipe's 65% ratio; a larger `||x||_1` (or a softcap epilogue) would widen the bound
  and could push candidate counts toward `CAP`, at which point the request-level
  retry would start to cost real time.

TASK-DONE qwen4-native-lmhead-certified-exact
