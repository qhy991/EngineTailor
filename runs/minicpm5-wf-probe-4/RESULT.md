---
slug: minicpm5-wf-probe-4
verdict: BLOCKED_ON_OWNER_GATE_DECISION
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: long_cell_prefill_latency_ms
metric_before: 2661.2
metric_after: 1592.8
metric_direction: lower
metric_level: L2
cell: 1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
direction_id: minicpm5-wf-prefill-transfer
direction_outcome: OPEN_BLOCKED
direction_reason_code: OWNER_DECISION_REQUIRED
direction_reason: probe-2's reopen trigger named four footprint designs. This probe tests two. A single dynamic-weight program is excluded on its own measurement: expressible (matmul accepts non-const operands where conv does not), placed entirely on the Neural Engine, lower error than the const-weight program, and 23.01 ms per predict against 11.08 ms, 2.08x, which converts the 34.25%/31.72% prefill gain into a 7.6%/11.2% regression. Quantized MLP weights are the opposite and are now the strongest candidate on this direction. Residency falls 116.3 -> 80.5 MB wired per program (6 distinct layers per precision, median of increments), so 42 programs are 3.301 GiB instead of 4.770. A warm int8 program predicts FASTER than fp16, 8.174 ms against 9.637 ms median over 60 interleaved samples each with disjoint distributions, because halving the weight bytes halves the bandwidth per predict; carried into probe-2's measured schedule that is -40.15%/-37.78% against the production prefill, better than fp16's -34.25%/-31.72%. The blocker is the registered gate: int8_all reads 427/433 top-1 against a 98% bar, missing by two Chinese tokens. Free-running semantic review of the same arm finds no factual error in 16 cases and two cases where int8 is MORE correct than the frozen oracle (code-zh-review's x=0 is the counterexample the rubric asks for and x=None is not; retrieve-zh-table preserves the owners the oracle drops), while the arm that PASSES the gate (int8_down, 431/433) is the one carrying a real rubric violation, a lost follow-up. The gate is not relaxed here. Amending it is an owner decision, stated with evidence and without recommendation in INT8-DECISION.md. An earlier revision of this receipt reported the op-level rel_rmse filter as the verdict and closed int8 on it; that was wrong in direction as well as severity.
direction_evidence: RESULT.md,INT8-DECISION.md,runs/minicpm5-wf-probe-4/evidence/timing.json,runs/minicpm5-wf-probe-4/evidence/gate-int8_all.json,runs/minicpm5-wf-probe-4/evidence/text-int8_all.json,runs/minicpm5-wf-probe-4/evidence/dynamic.json,runs/minicpm5-wf-probe-4/evidence/mixed.json,runs/minicpm5-wf-probe-4/evidence/numerics.json,runs/minicpm5-wf-probe-4/evidence/pair-fp16.json,runs/minicpm5-wf-probe-4/evidence/pair-int8.json
direction_reopen_trigger: Not a reopen trigger any more; this direction is open and blocked on one owner decision. Whether to amend the MiniCPM5 gate so int8_all can be admitted, on the stated ground that 98% teacher-forced top-1 measures trajectory identity against a frozen reference rather than semantic correctness. Two further measurements are owed regardless of that decision: a same-ledger whole-machine residency check (one process holding the MLX engine and all 42 programs, reading machine-wide page counts, since every fit criterion used so far is arithmetic across two accounting systems) and an end-to-end int8 ANE wavefront, since this probe's semantic evidence simulates the weight error in MLX while its timing measures real int8 programs on the ANE.
summary: Tests two of probe-2's four named footprint candidates. A dynamic-weight program is closed: expressible, fully on the Neural Engine, more accurate than the const program, and 2.08x per predict, turning +34% into a 7.6%/11.2% regression. Quantized MLP weights are the opposite and now lead this direction: residency 4.770 -> 3.301 GiB for 42 programs, and a warm int8 program predicts 15% FASTER than fp16 (8.174 vs 9.637 ms median, 60 samples each, disjoint distributions), which carries probe-2's measured schedule from -34.25%/-31.72% to -40.15%/-37.78%. Blocked only on the registered gate, which int8_all misses by two Chinese tokens at 427/433, while free-running semantic review of that same arm finds no factual error and two cases where it is more correct than the frozen oracle. Also records that the residency fit criterion this probe inherited mixes two accounting systems and should not be used, and that the op-level rel_rmse filter was reported as a verdict in an earlier revision and was wrong in direction.
---

# MiniCPM5-2B/M4 wavefront footprint candidates — RESULT

Archive-only. No runtime source changed. probe-2 closed the reopened
`minicpm5-wf-prefill-transfer` direction on residency and named four candidate
designs in its reopen trigger. probe-3 measured the residency and corrected its
attribution. This probe tests two of the four candidates.

| probe-2 candidate | status after this probe |
|---|---|
| int8 or palettized MLP weights | **open, and the gain is larger than fp16's** (§1, §2, §4, §5) |
| a swap-in schedule, k programs resident | closed by probe-3's load timing (`BACKLOG.md`) |
| a single dynamic-weight program | **closed here** (§3) |
| fewer wavefront layers by measured benefit | untested |

**The int8 row changed late in this probe and the change is the headline.** §2
reports `rel_rmse` against an FP64 oracle, which is the op-level fast filter;
reading it as the verdict was an error of mine, corrected in §4 by running the
registered gate and then free-running semantics. §5 then measured the one
number nobody had: a warm int8 program predicts **faster** than fp16, not
slower, so the memory it saves is not paid for in time. int8 now has two
measured results in its favour and one blocker, and the blocker is a gate
decision that belongs to the owner (`INT8-DECISION.md`).

## Environment

M4 mini, 16.00 GiB, idle, both host Metal locks held via `orchestrate.lock_run`.
Interpreter `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-ane-venv/bin/python`
for the residency and placement arms,
`/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python` for the gate arm.
coremltools 9.0. Model snapshot `f97400052a43d6…`. Inputs are probe-1's captured
real layer-20 activations (`capture-L20.npz`, 2029 rows BF16), oracle is
`probe_common.fp64_mlp` on the same stored weights.

## 1. Quantization does reduce wired residency

N **distinct** layers per precision, so each program is one the system has not
already mapped. An earlier revision of this script loaded N copies of one
program and measured 8.1 MB per instance; that figure is real but it measures
**sharing**, not cost, and a real engine needs 42 distinct programs.

| precision | per-program wired, median of increments | 42 programs |
|---|---|---|
| fp16 | 116.3 MB | 4.770 GiB |
| int8 per-channel | 80.5 MB | 3.302 GiB |

Reported as the median rather than the first-to-last slope: int8's increments
contain an outlier served from already-mapped pages (0.8 MB), and the slope
reads 63.9 MB/program, which would overstate the benefit by 26%.

Cross-check: probe-3 measured 117.1 MB/program cumulatively over 42 programs
against 116.3 MB here from per-program increments over 6. 0.7% agreement
between two methods.

Fitting a line through both precisions:

```
wired_per_program  ~=  0.994 x weight_MB  +  44.7 MB
```

The 44.7 MB is weight-independent — scheduling state, I/O buffers, descriptors.
That is why halving the weights saves only 30.8%, and why the overhead *ratio*
rises from 1.53x to 1.77x as weights shrink. Any weight-compression lever on
this path is bounded by that constant.

## 2. No quantization placement passes the op-level filter

Four arms on real captured activations against the frozen FP64 oracle. Budget
is the measurement-design anchor, `1.05 x max(incumbent, stock)`; the incumbent
GPU BF16 path measures 4.274e-3, so the budget is **4.488e-3**.

| arm | quantized | rel_rmse | x budget | filter | 42 programs |
|---|---|---|---|---|---|
| none (FP16) | nothing | 7.2232e-04 | 0.16 | pass | 4.769 GiB |
| `down_only` | 1/3 of weights | 9.1093e-03 | 2.03 | fail | 4.280 GiB |
| `gateup_only` | 2/3 of weights | 1.4760e-02 | 3.29 | fail | 3.790 GiB |
| `all` | everything | 1.7335e-02 | 3.86 | fail | 3.301 GiB |

Both known-answer controls behave, so the filter discriminates rather than
rejecting everything: FP16 passes at 0.16x, and a deliberately degraded
per-tensor quantization fails at 36x.

Error rises monotonically with how much is quantized while residency falls
monotonically. On the filter alone, no arm passes.

**That is not the verdict, and reporting it as one was my error.** This table is
the op-level fast filter — `rel_rmse` on one layer's MLP output against an FP64
oracle, which nominates candidates. Admission is decided by the registered
gate. §4 runs it, and it disagrees with this table both in severity and in
direction.

`gateup_only` initially read 1.076e-2, which would have been the most promising
row in the table. It was wrong. The MIL optimization pipeline fuses `conv_gate`
with the `inv_in` scaling `mul` that follows and renames the result `mul_0`, so
name-based selection matched only `conv_up` and quantized one projection while
reporting two. Caught by checking compiled size against expectation (11.99 MB
saved where gate+up must save 24 MB), fixed by selecting on weight shape
(gate/up are `(INTER, HIDDEN, 1, 1)`, down is `(HIDDEN, K, 1, 1)`) with a count
assertion. The corrected arm compiles to 50,376,558 bytes and is the row above.

## 3. A dynamic-weight program works, and costs 2.08x per predict

The one lever that needs no quantization and therefore raises no arithmetic
question: if the weights are a runtime **input**, 42 layers cost one program
plus a weight stream, and the per-layer arithmetic is unchanged. probe-3
measured the basis — a second instance of an already-mapped program wires
8.1 MB against 71.7 MB for the first.

Three things had to hold, each able to fail on its own:

| gate | result |
|---|---|
| expressible | **yes.** `conv` requires a const weight; `matmul` accepts two non-const operands. Converts in 0.1 s. |
| places on the Neural Engine | **yes.** All 3 matmuls plus every elementwise op on `MLNeuralEngineComputeDevice`, same as the const program's 4 convs. Nothing fell back to CPU. |
| worth it | **no.** |

```
arm       compiled bytes   steady predict   rel_rmse vs FP64
const        75,517,159         11.08 ms    7.2232e-04
dynamic           3,476         23.01 ms    6.2319e-04
                                   2.08x
```

The program really is 3476 bytes — the weights are genuinely out of it. And the
dynamic arm is *more* accurate than the const arm (6.23e-4 against 7.22e-4),
both far inside the budget, so this lever costs nothing in arithmetic.

It costs time. Carried into probe-2's measured schedule (83 ANE predicts per
cell, 1033.3 / 1058.3 ms of ANE time, prefill 1749.7 / 1811.0 ms against a
production prefill of 2661.2 / 2652.5 ms):

| cell | ANE total at 2.08x | prefill | vs production |
|---|---|---|---|
| retrieve-en-exception | 1033 → 2146 ms | 1749.7 → 2862 ms | **+7.6%** |
| retrieve-zh-exception | 1058 → 2198 ms | 1811.0 → 2950 ms | **+11.2%** |

Not a reduced gain. A regression. The schedule only beats the production
prefill because the ANE lane retires underneath the GPU attention, and at
23 ms per predict the ANE lane is no longer the fast side.

## 4. The registered gate, and then semantics, disagree with §2

The int8 weight error comes from quantizing the weights, not from executing on
the ANE, so it reproduces entirely in MLX: per-channel symmetric
quantize-dequantize of the chosen projections across all 42 layers, forward
path otherwise untouched. Every change is then attributable to the weight error
with no ANE, no residency and no schedule in the way.

**The registered gate** (`enginetailor.models.minicpm.gate`), teacher-forced
top-1 token agreement, ≥98% overall and ≥98% per language:

| arm | zh | en | overall | gate |
|---|---|---|---|---|
| baseline | 168/171 | 262/262 | 430/433 | PASS |
| `int8_down` | 170/171 | 261/262 | 431/433 | PASS |
| `int8_all` | 166/171 | 261/262 | 427/433 | **FAIL** |

`int8_all` misses by **two Chinese tokens**. `int8_down` passes and scores one
token *above* baseline, which is noise rather than accuracy — the perturbation
landed on a token baseline already had wrong. Negative control rejected on all
three arms.

Worth recording independently: **baseline's own Chinese margin is zero.**
168/171 against a pass floor of `ceil(0.98 × 171) = 168`. Any candidate that
moves one Chinese token the wrong way fails this gate whatever it does to
meaning.

**Free-running semantics**, which is the layer that can speak to meaning.
Greedy generation via `semantic_compare.greedy_answer` (the convention probe-1
used), decoded to text, read against each case's rubric:

| arm | token-identical | rubric violations found by reading |
|---|---|---|
| baseline | 13/16 | none (3 wording diffs, all zh, matching probe-1 verbatim) |
| `int8_down` | 14/16 | **one** |
| `int8_all` | 11/16 | **none, and two corrections of the frozen oracle** |

baseline reproducing probe-1's 13/16 and its three specific divergences
verbatim is the apparatus check: this harness is measuring what probe-1's did.

The one real defect is in the arm that **passes** the gate. `int8_down` on
`retrieve-en-summary`, whose rubric names four things to preserve including the
follow-up:

```
prompt     …in exactly three short bullets: …At 10:15 search worked again.
           The follow-up is to validate the index count before switching configurations.
frozen     - Restored backup at 10:12, search resumed, and validation is next.
int8_down  - Restored backup at 10:12, search resumed at 10:15.
```

The 10:15 is in the prompt, so nothing is fabricated — but the follow-up is
gone, spent on a timestamp inside the three-bullet budget. Top-1 agreement
cannot see this: under teacher forcing every step is fed the frozen correct
token, so a drift has no trajectory to grow along.

Meanwhile `int8_all`, which fails the gate, has no factual error in 16 cases,
and in two of them is **more correct than the frozen oracle**:

```
code-zh-review   rubric: Preserve distinction between None and other falsy
                 values with an appropriate counterexample.
  prompt   旧版 return x is None   新版 return not x … 给出一个反例输入
  frozen   反例输入：x = None   <- not a counterexample; both return True
  int8_all 反例输入：x = 0      <- 旧版 False, 新版 True. The rubric's case.

retrieve-zh-table  rubric: Preserve B/陈 and C/周 …
  prompt   仅列出未完成任务及负责人
  frozen   ["B", "C"]                                    <- owners dropped
  int8_all ["B=检查缓存，负责人陈","C=修复路径，负责人周"]   <- owners preserved
```

The gate scores both as mismatches, because its reference is the frozen
trajectory rather than the task. Its remaining three divergences
(`retrieve-zh-exception` clause order, `history-zh-plan` item order,
`history-en-plan` whitespace) are wording and formatting, and the first two also
diverge under baseline.

So on this corpus the two judgements are **inverted**: the arm that passes the
gate carries the semantic defect, and the arm that fails it carries none.

## 5. An int8 program predicts faster than fp16

The number the whole int8 plan rests on, and it had not been measured. probe-2
priced the schedule with an **fp16** program at 12.45 ms per predict. §1's
residency probes did record a predict time, but only the first per program —
56-63 ms, cold, against a ~10 ms steady state.

It matters because §3 is exactly how a memory lever dies: dynamic weights
saved everything and cost 2.08x per predict. Both precisions on the same
layer's weights, one program each, 12 rounds interleaved A/B/A/B with the
order rotated per round, 5 predicts per arm per round, cold predict discarded:

| arm | median | p10 | p90 | n | compiled |
|---|---|---|---|---|---|
| fp16 | **9.637 ms** | 9.417 | 9.932 | 60 | 75,517,159 B |
| int8 | **8.174 ms** | 7.927 | 8.405 | 60 | 37,802,092 B |

`int8/fp16 = 0.848`. The distributions **do not overlap**: fp16's minimum is
9.24 ms, int8's maximum 8.65 ms. Halving the weight bytes halves the bandwidth
each predict must pull, so quantization is a win on both axes here, which is the
opposite of §3.

Carried into probe-2's measured schedule:

| cell | ANE total | prefill | vs production |
|---|---|---|---|
| retrieve-en-exception | 1033.3 → 876.4 ms | 1749.7 → **1592.8 ms** | −34.25% → **−40.15%** |
| retrieve-zh-exception | 1058.3 → 897.7 ms | 1811.0 → **1650.4 ms** | −31.72% → **−37.78%** |

Host: load1 2.09 throughout, swap unchanged at 807.0 MB, free disk 32.54 →
32.15 GiB, `device_stop: None`.

## Where int8 stands

| requirement | status |
|---|---|
| 42 programs fit | **yes**, 3.301 GiB (same-ledger whole-machine check still owed, see below) |
| predict not slower | **15% faster**, disjoint distributions |
| registered gate | **FAIL**, 427/433, two Chinese tokens |

The first two are measured and favourable. The third is a gate decision and
belongs to the owner; `INT8-DECISION.md` states it with the evidence and
without a recommendation. The gate is not relaxed, bypassed, or reinterpreted
in this receipt.

## Correction: the fit criterion in §1 and §2 should not be used

The "42 programs fit / do not fit" column above compares against a headroom
figure of 4.12 GiB, computed as `16.00 GiB machine − 10.13 GiB MLX peak −
1.75 GiB baseline OS wired`. That subtraction is wrong, and I wrote it.

- **It mixes two accounting systems.** The 10.13 GiB is probe-1's bench
  `peak MLX memory`, what the MLX allocator charges a task. The 1.75 GiB is
  probe-3's post-exit `wired_down`, a kernel page count for the whole machine.
  Neither the difference nor the sum corresponds to anything observable.
- **The two terms were never measured together.** probe-3's RESULT.md has an
  explicit section refusing to add its 373 MB to the 10.13 GiB because adding
  two separately measured numbers is exactly probe-2's error. The fit criterion
  here commits the same class of error one probe later.

probe-2's own evidence does contain one same-ledger observation. That run held
the real 42-layer MLX forward **and** one ANE program, and read system pages
either side:

```
wired_down   2.15 -> 4.55 GiB   (+2.40)
free         4.09 -> 1.09 GiB
inactive     3.78 -> 4.20 GiB   (reclaimable, but anonymous dirty pages
                                 must route through the compressor first)
in compressor 2.51 -> 3.48 GiB
```

With **one** ANE program resident, wired is already 4.55 GiB and free is
1.09 GiB. 41 more programs at 117 MB is +4.68 GiB against 5.3 GiB of free plus
inactive, on a machine that began the run with 2.51 GiB already compressed.
Same-ledger, full fp16 residency is at the limit, not 0.65 GiB short of it.

**This does not change §2's conclusion.** `down_only` misses the op-level
filter by 2.03x and fails every version of the fit question, so the
quantization arms close on the filter alone, independent of the broken
criterion. The right replacement is one measurement, not better arithmetic: a
single process holding the MLX engine and all 42 programs, reading machine-wide
page counts. It needs the whole machine and is not run here.

## Not claimed

- **That int8 is admissible.** §4 and §5 are favourable and the registered gate
  says FAIL. Nothing here overrides it. The ANE/GPU overlap that makes the
  schedule work is probe-2's measured result (83 predicts per cell, 2.85/1.96 ms
  of residual attention wait), carried forward unchanged — this probe changed
  the per-predict cost, not the overlap.
- **That the §4 semantic result transfers to the ANE.** §4 simulates the weight
  error in MLX; §5 times real int8 programs on the ANE. Two different surfaces,
  and the ANE's accumulation order is not MLX's. The precision conclusion and
  the speed conclusion rest on different evidence and should be trusted
  separately. An int8 ANE wavefront has not been run end to end.
- **Statistical weight for §4.** 16 cases, 433 tokens, one run per arm. The two
  "more correct than the oracle" findings and the lost follow-up are single
  observations with no repeat.
- **That the dynamic-weight 2.08x is irreducible.** One shape, one tile, one
  layout (`matmul` on rank-3 against `conv` on NCHW rank-4). Whether the cost
  is the dynamic operand, the op choice, or the layout is not decomposed here.
- **int4 or per-group quantization.** Not measured. §1's fitted constant bounds
  what any of them can save: at zero weight bytes a program still wires
  44.7 MB, so 42 programs cannot go below 1.83 GiB on this path.
- **Any end-to-end timing.** §3 and §5 both carry one layer's predict into
  probe-2's measured schedule by arithmetic. No wavefront ran here.
