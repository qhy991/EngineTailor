---
slug: minicpm5-244-dspark-width
candidate_commit: 5353a28bbb2845376ce3920a9b86432975789520
verdict: NOMINATION
gate: NOT_RUN
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: decode_ms_per_decoded_token_median
metric_before: 52.52
metric_after: 33.01
metric_direction: lower
metric_level: L0
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark
precision: bf16
recipe_outcomes: speculative-acceptance-beats-the-bandwidth-wall=NEW
direction_id: minicpm5-244-dspark-width
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Verification width 4 (three proposals) is bit-exact to BF16 M=1 greedy on 128 of 128 case-repeats and is faster at request level than the shipped width 8, which diverges on 4 of 16 cases. No registered gate, control or bench was run, so this is a nomination and not an admission.
direction_evidence: RESULT.md
direction_reopen_trigger: An exact-tip registered gate_dspark + control + bench_dspark draw on a runtime that admits block_size != 7.
summary: DSpark acceptance is 2.063 per round at the shipped 7 proposals and 1.497 at 3; the 3-proposal arm is bit-exact and no slower, because the round cost falls faster than acceptance does.
---

# #244 — DSpark speculative decoding: acceptance, net benefit, and the
# verification width that keeps it bit-exact

**This is a read-only measurement nomination, not an admission.** No registered
gate, control or benchmark was drawn, no runtime source was changed, and the
width arms were measured through a devlocal reimplementation of the generate
loop rather than through the shipped `DSparkEngine`, which hard-rejects any
`block_size != 7`. Every number below is reproducible from the scripts named in
each section; none of them qualifies the capability.

## Scope and setup

Target MiniCPM5-2B BF16, revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52`,
one Apple M4 with 16 GiB unified memory, batch one, greedy, native chat
template, 4096-token context, 256-token output budget with real EOS. Workload is
the shipped 16-case `targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json`.
Drafter is the official `openbmb/MiniCPM5-2B-DSpark` snapshot, revision
`114a20fdbf53220712c7fbdd7dccddbf1dedebb4`, BF16, 5 layers, target taps
1/10/20/30/39, lookup disabled.

Base `origin/main` 5353a28, branch `agent/minicpm5-244-profile`. The device was
idle and exclusive. Every model process held both
`/tmp/enginetailor-metal.lock` and `~/.cache/enginetailor/metal-measure.lock`
through `orchestrate.lock_run`. Environment is
`devlocal/minicpm5-244-profile/venv`, built from
`environments/requirements-mac.lock`; `orchestrate.target_minicpm check`
returns PASS.

## 1. Why decode needed a lever at all

Weight volume read per decode step, from the safetensors header; the embedding
table is a row lookup and is excluded, everything else is read every step.

| | bytes | share |
|---|---:|---:|
| mlp_proj (126 tensors) | 3,170,893,824 | 70.5% |
| attn_proj (168 tensors) | 792,723,456 | 17.6% |
| lm_head | 534,773,760 | 11.9% |
| norms | 348,160 | 0.0% |
| **BF16 total** | **4,498,739,200** | |

With the shipped int8 gate lane the step reads **4,074,065,920 B**. Measured
streaming read at the volume decode actually moves: 1 GB 98.5 GB/s, 2 GB
101.0 GB/s, **4 GB 94.2 GB/s**.

| arm | reads/step | measured | achieved | attainment |
|---|---:|---:|---:|---:|
| public | 4.505 GB | 60.40 ms | 74.6 GB/s | 79.2% |
| candidate, switches off | 4.505 GB | 52.61 ms | 85.6 GB/s | 90.9% |
| **L1 default** | 4.080 GB | 46.84 ms | 87.1 GB/s | **92.5%** |

Isolated decode GEMVs sum to 48.19 ms/token = 99.0% of the streaming rate.
**Decode is bandwidth-bound within 8% of this machine's achievable DRAM rate.**
There is no rate left to win; the only decode lever is reading fewer bytes per
emitted token, which is what speculation does.

A caution on method that cost one wrong answer: an earlier probe timed one op
per `mx.eval` and reported decode GEMVs at 25–48 GB/s. That was the
command-buffer round trip (0.191 ms on an empty graph), not the kernel.
Chaining dependent ops inside one eval and taking the slope over chain length
gives the real per-kernel cost.

## 2. Acceptance on the registered comparison

`enginetailor.models.minicpm.bench_dspark`, 5 repeats × 16 cases per arm, free
running to real EOS, whole-suite warmup before each measured arm, mode order
alternating by repeat parity. OFF is `Engine(variant="candidate")` under ambient
environment, i.e. the shipped L1 default, which is the hardest baseline for ON.
Swapouts were flat across both runs.

Over all 80 ON rows: **710 rounds, 4,970 proposals offered, 1,465 accepted =
2.063 accepted per round, 29.5% of proposals, 3.014 decoded tokens per target
verification, 0 fallback calls.**

Per case the spread is the story, from 0.571 (`retrieve-zh-exception`) to 5.250
(`tool-en-route`).

| | OFF (L1 default) | ON | Δ |
|---|---:|---:|---:|
| suite prefill | 43,653 ms | 44,792 | +2.61% |
| suite decode | 95,446 ms | 71,639 | −24.94% |
| per decoded token | 46.33 ms | 33.48 | −27.75% |
| suite request | 139,100 ms | 116,431 | **−16.30%** |

TTFT rises because `DSparkEngine` builds its target with
`capture_hidden_taps=True` (dspark.py:218), so prefill also materializes and
concatenates five layer taps; that flag additionally forces
`pipeline_decode = False` (engine.py:197), so the ON arm gives up a shipped L1
win while competing against a baseline that keeps it.

A control run with `ENGINETAILOR_MINICPM_INT8=0` on both arms gives
**−21.19% request, −31.47% decode**, against a slower OFF baseline
(50.89 ms/token).

## 3. The byte model is right about the ranking and wrong about the margin

The brief's estimate priced the drafter at its 647 MB file size, ≈0.16 target
steps. That understates a round on two counts. The drafter has no output head of
its own: `Drafter.forward_block` ends in `self.target.model.lm_head(...)`, the
**shared** target head, 534.8 MB over 7 rows. And the 7 proposals are not free
picks from one logit set. Each applies `markov_head.markov_w2`, which
`dspark_contract` pins at **[130560, 256]**, so every proposal reads 66.8 MB and
the seven together cost more than the drafter body.

| | MB |
|---|---:|
| drafter body (5 layers + fc + norms) | 513.9 |
| shared target `lm_head`, 7 rows | 534.8 |
| `markov_w2` × 7 proposals | 467.9 |
| **draft round subtotal** | **1,516.6** = 0.372 L1 steps |
| target verify at M=8 (BF16; the int8 lane is M=1-scoped) | 4,498.7 |
| **round total** | **6,015.3** = **1.476 L1 steps** |

Break-even on bytes is a ≥ 0.476, and at a = 2.063 the prediction is −51.8% per
token. **Measured is −27.8%.** The gap is not acceptance; both speculative lanes
run below the rate their byte counts assume. Against the OFF arm's own
87.1 GB/s, verify costs 74.08 ms where 4,498.7 MB predicts 51.7 ms (+43%), and
draft costs 26.74 ms where 1,516.6 MB predicts 17.4 ms (+54%). The draft overrun
has a visible cause in `Drafter.propose`: the 7 proposals are a sequential
dependent loop, 7 serialized dispatches rather than one streamed read. Draft is
**26.5% of all non-prefill time**.

**Price the round in measured time, not in bytes.** In time the width-8 round
costs 1.905 width-1-tapped steps (100.07 / 52.52), so break-even is
**a ≥ 0.905**, not 0.476. That criterion predicts every per-case sign in the
registered comparison: the four cases below it are the four net losers
(+23.7%, +1.5%, +1.0%, −1.9%).

## 4. Greedy speculation is not bit-exact at the shipped width

`output_sha256` per case per arm, each arm perfectly stable across its own 5
repeats, so the divergence is deterministic and not sampling noise.

- Shipped default (int8 on): **13 of 16 identical**.
- Control (int8 off, both arms): **12 of 16**.

Turning int8 off made agreement *worse*, which refutes the obvious hypothesis
that the int8 lane alone explains it. Cross-running the hashes separates two
independent mechanisms:

| case | OFF int8 | OFF BF16 | ON int8 | ON BF16 |
|---|---|---|---|---|
| code-zh-fix | 3f0ba374 | **2a476bb8** | 3f0ba374 | 3f0ba374 |
| code-zh-review | e5e79a64 | e5e79a64 | **fce551d9** | fce551d9 |
| history-en-plan | 320b81e0 | **a65c0282** | a65c0282 | a65c0282 |
| retrieve-zh-exception | 24a09555 | **67dc2707** | 24a09555 | 24a09555 |
| retrieve-zh-table | 1f87c916 | 1f87c916 | **7246e5c9** | 7246e5c9 |
| the other 11 | all four columns equal | | | |

The ON arm is **bit-identical under both int8 settings on all 16 cases**, and
produces exactly 710 rounds, 1,465 accepted proposals and 2,140 decoded tokens
in both runs, so the switch is a confirmed no-op for ON and the control varies
exactly one thing. The int8 lane changes greedy output on **3 of 16 cases by
itself**. Against the BF16 M=1 reference, speculation differs on **4 of 16**.

### What the divergences say

Two are wording-level and semantically equivalent (`code-zh-fix`: "This returns"
versus "This function returns"; `retrieve-zh-exception`: same facts, ON widens
文档分区 to 任何). Two are substantive, and both favour ON:

- **`code-zh-review`.** Prompt asks for a counterexample to replacing
  `return x is None` with `return not x`. OFF answers `x = None`, which is not a
  counterexample (both return True). ON answers `x = 0`, which is one.
- **`retrieve-zh-table`.** Prompt asks for unfinished tasks **and their owners**.
  OFF returns `["B", "C"]` and drops the owners. ON returns both.

With n = 2 this is a coin flip at near-ties and is **not** a claim that
speculation improves quality. It does rule out the reading that speculation
degrades output, which matters for how the exactness question is framed.

## 5. Mechanism: verification row width, isolated from the drafter

`scripts/width_exactness_probe.py` removes DSpark entirely. One tapped engine,
one greedy trajectory, fed back first one row at a time and then in blocks.

| verification width | int8=0 (width alone) | int8=1 (shipped lane) |
|---:|---|---|
| 1 | **16/16** | **16/16** |
| 2 | **16/16** | 13/16 |
| 4 | **16/16** | 13/16 |
| 8 | 12/16 | 12/16 |

At int8=0 the diverging set at width 8 is **exactly the four cases the OFF/ON
comparison found**, with no proposals in the loop. Row width reproduces the
entire divergence on its own. The accept rule in `dspark.py` is exact by
construction — it keeps a proposal only when the target's own row predicts it —
so what fails is the rule's premise that the target is one function.

Widths 2 and 4 are bit-identical to one-row decoding, so this is not batching as
such. Something in the M=8 path differs from the M=2 and M=4 paths, which points
at a kernel or tiling switch at the top of that range rather than a reduction
order varying smoothly with M. **Which kernel is not identified here.**

### Why the int8 lane conflicts with any width above 1

Not a numerical interaction. `candidate.m_scoped_projection:109` dispatches on
the concrete traced shape:

```python
if quant is not None and x.ndim >= 2 and x.shape[1] == 1:
    return mx.quantized_matmul(...)   # affine int8 group-64
return fallback(x, weight)            # BF16
```

One row takes the int8 gate copy; every other row count takes BF16. The lane is
**structurally unreachable at M ≥ 2**, so a batched verifier and an M=1 int8
decoder compute different arithmetic no matter how the batch reduces. That is
why widths 2 and 4 at int8=1 lose precisely the three cases where int8 and BF16
differ from each other, and nothing else.

**Exactness has to name its reference.**

- Against **BF16 M=1**, the canonical greedy decode: reachable at width ≤ 4 with
  `ENGINETAILOR_MINICPM_INT8=0`. Both conditions required.
- Against the **shipped L1 default** (int8 at M=1): reachable at **no**
  speculative width. The int8 lane and speculative verification are mutually
  exclusive unless the lane is extended to M > 1.

Extending it is conceivable — widen the guard to `x.shape[1] <= 4` — and would
also cut verify bytes from 4,498.7 MB to about 4,074.1 MB. It is exact only if
`quantized_matmul` is row-wise identical at M=4 and M=1, which is the same
assumption that just failed for BF16 between M=4 and M=8. **Untested.**

## 6. The optimal proposal count is not the maximum proposal count

`scripts/spec_width_stable.py`: one engine, arms interleaved, order reversed on
odd repeats, 8 repeats × 16 cases per arm, `vm_stat` sampled around **every
arm-repeat**, cooldown armed after any swap. Statistic is decode milliseconds
per decoded token = (draft + verify) / decoded. Prefill is reported separately
and never amortized over decoded tokens.

**Memory accounting: Swapouts delta 0 across all 64 arm-repeats in both
configurations** (22,811,017 before and after). Per-arm-repeat Pageouts were 0
to 93; the whole-run Pageouts delta of 10,024 (int8=0) and 14 (int8=1) is
dominated by reference-building and warmup outside the measured arms. The
cooldown never fired.

**int8=0 — the configuration where bit-exactness is reachable:**

| width | acc/round | median | Q1 | Q3 | IQR | worst | range | exact |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | 0.000 | 52.52 | 51.51 | 53.65 | 2.14 | 53.92 | | **128/128** |
| 2 | 0.725 | 45.60 | 44.01 | 45.95 | 1.94 | 47.62 | | **128/128** |
| **4** | 1.497 | **33.01** | 32.69 | 33.34 | **0.65** | 33.41 | [32.28, 33.41] | **128/128** |
| 8 | 2.063 | 33.13 | 32.64 | 33.52 | 0.89 | 33.84 | [31.62, 33.84] | 96/128 |

**int8=1 (shipped lane):** w1 49.15 [IQR 1.12], w2 44.57 [1.74], w4 33.11
[0.80], w8 33.59 [0.36]; exact 128 / 104 / 104 / 96.

IQR at width 4 is 2.0% of median. Acceptance is **0.000 / 0.725 / 1.497 / 2.063
in every one of the 64 arm-repeats**, identical to three decimals across both
int8 settings, with the 7-proposal arm reproducing the registered bench's 2.063
exactly: greedy decoding on a fixed suite is deterministic, so acceptance is a
configuration fingerprint confirming each arm is real and the loop copy faithful.

### Per-round decomposition explains why width 4 wins

Medians over the 8 clean repeats, int8=0:

| width | draft/round | verify/round | round ms | tokens/round | ms/token |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.00 | 52.52 | 52.52 | 1.000 | 52.52 |
| 2 | 21.02 | 56.96 | 77.98 | 1.709 | 45.63 |
| **4** | 22.96 | 58.62 | **81.58** | 2.467 | **33.06** |
| 8 | 26.54 | 73.53 | **100.07** | 3.014 | 33.20 |

Width 8 accepts 1.38× more per round and pays 1.23× more per round. The four
extra rows very nearly cost what they return. Break-even against the width-1
tapped step:

| width | round cost | break-even a | measured a | margin |
|---:|---:|---:|---:|---:|
| 2 | 1.485 steps | 0.485 | 0.725 | 1.50× |
| **4** | **1.553** | **0.553** | **1.497** | **2.71×** |
| 8 | 1.905 | 0.905 | 2.063 | 2.28× |

Width 4 holds the widest margin of the three.

### Against the registered OFF arm

The width-1 row above is a **tapped** engine without `pipeline_decode`, so it is
an internal denominator, not the shipped baseline. Measured against the
registered `bench_dspark` OFF arm on the same suite:

| | vs OFF request (median) | worst repeat | vs OFF decode | exact |
|---|---:|---:|---:|---:|
| **int8=0, width 4** | **−24.4%** | **−23.3%** | −35.0% | **128/128** |
| int8=0, width 8 | −22.5% | −21.4% | −34.8% | 96/128 |
| int8=1, width 4 | −18.2% | −16.9% | −28.4% | 104/128 |
| int8=1, width 8 | −15.8% | −15.3% | −27.3% | 96/128 |

**Width 4 is faster than width 8 at request level in both configurations**,
while being the only one of the two that is bit-exact.

## 7. Dispersion: what an earlier reading got wrong, and why

An intermediate review compared `(draft+verify)/decoded` from one run against
`total_ms/decoded` from two others and saw a 50-point spread at the same arm.
Both statistics were present in the same JSON files; the spread was the mixture,
not the machine. Under one statistic the same arm reads 32.03 / 36.63 / 33.22 /
33.12 across four runs — a 14% spread, narrowing to 2.0% IQR once repeats are
the unit of dispersion.

`total_ms/decoded` cannot be compared across arms because it amortizes a
per-request prefill over decoded tokens, so it measures each case's
prompt-to-answer ratio more than its speed. Within one arm it spans 27.1
(`code-en-test`, 159 ms prefill / 44 tokens) to 141.9 (`retrieve-zh-exception`,
2823 ms prefill / 34 tokens), a 5.2× range from prompt shape alone; the
decode-only statistic spans 2.7× over the same cases.

Two genuine contaminations were found and are recorded rather than discarded.
One paired run swapped (**Swapouts +3,768,310**, against zero in every other
run) and cost about 3.4 ms/token at the 3-proposal arm. And the first
proposal-count scan ran each arm in its own sequential block, which let drift
land unevenly: its 7-proposal reading of 39.73 ms/token is an outlier against
33.1–33.6 in four independent paired runs, and its 3-proposal reading of 32.03
(−39.7% against its own width-1) is the optimistic end rather than the result.
**The conservative figures above supersede both.**

## Conservative statement

Clean-memory stable range for **3 proposals / verification width 4 / int8 off**:
**−23.3% to −24.4% on suite request, −34.5% to −35.0% on decode, with 128 of 128
case-repeats token-identical to BF16 M=1 greedy.** Worst single repeat is the
lower bound in each pair.

## What this does not establish

No registered `gate_dspark`, `control` or `bench_dspark` draw was made on these
width arms, so none of this is an admission and the default stays OFF at 7
proposals. The width arms ran through a devlocal copy of the generate loop, not
through `DSparkEngine`, which rejects `block_size != 7`; the copy is validated
only by reproducing the shipped arm's acceptance to three decimals. No hardware
receipt, no semantic review of the 16 complete answers under the new width, and
no claim about which Metal kernel changes behaviour between M=4 and M=8.

## Reproduction

```
devlocal/minicpm5-244-profile/scripts/dspark_arms.sh              # registered OFF/ON, 5 repeats
RUN=run2-int8off ENGINETAILOR_MINICPM_INT8=0 devlocal/.../dspark_arms.sh
devlocal/minicpm5-244-profile/scripts/width_arms.sh               # exactness at width 8
devlocal/minicpm5-244-profile/scripts/width_sweep.sh              # exactness at widths 1,2,4
devlocal/minicpm5-244-profile/scripts/spec_width_stable.sh        # 8-repeat timing + dispersion
devlocal/minicpm5-244-profile/scripts/diff_outputs.py             # decode the divergences
```

Artifacts stay under `devlocal/minicpm5-244-profile/` per AGENTS.md and are not
part of this commit.
