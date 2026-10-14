# MiniCPM5 on Apple M4: from DSpark support to a measured optimization

[Usage guide](../../README.md) · [简体中文](MINICPM5-M4-DSPARK.zh-CN.md) · [Earlier no-draft experiment](MINICPM5-M4.md) · [Framework comparison tables](../FRAMEWORK-COMPARISON.md)

This is a completed, evidence-backed case from **6–7 October 2026**. A manager
and isolated workers implemented official BF16 DSpark, found that the correct
first version was slower, then reduced its complete-answer latency through a
different native projection layout. Independent confirmation measured a **67.85%
median paired latency reduction**, comparing the old and new DSpark-ON sources.

The final engine passed exact-commit hardware qualification on Apple M4. DSpark
remains **manually selectable and OFF by default**: some requests get slower,
and the separate default-ON admission protocol was not completed. Search stopped
with 18 unresolved methods. The delivered version is qualified; the performance
frontier is incomplete.

![All twelve tasks, their evidence and actual decisions](../assets/minicpm-dspark-en.svg)

The figure includes every terminal task once. Support, profiles and read-only
qualification are not counted as performance gains. Values on different rows
come from different comparisons and cannot be added. The
[figure data](../assets/minicpm-dspark-data.json) binds its sources by SHA256;
the [renderer](../../scripts/render_minicpm_dspark_case.py) reproduces both languages
from durable archives without running a model.

## What was fixed before the experiment

The campaign was `minicpm5-m4-dspark-24h`, using the already qualified no-draft
engine from the [earlier experiment](MINICPM5-M4.md). This was a separately
identified DSpark experiment with its own frozen original answers and independent
reference trajectories. Earlier answers were not adopted as an unverified baseline.

| Dimension | Fixed scope |
|---|---|
| Target model | `openbmb/MiniCPM5-2B`, revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52` |
| Official drafter | `openbmb/MiniCPM5-2B-DSpark`, revision `114a20fdbf53220712c7fbdd7dccddbf1dedebb4`; BF16, five layers, seven proposals |
| Device and runtime | One Apple M4, 16 GiB unified memory; MLX 0.31.2, MLX-LM 0.31.3, macOS 27.0; pinned dependencies |
| Generation | BF16, batch 1; native chat template; greedy non-thinking; context ≤4096, output ≤256 or checkpoint EOS |
| Real workload | 16 bilingual requests in four equally weighted categories: tools, coding, retrieval/summary, conversation history |
| State | Fresh KV per request; no prefix reuse, lookup proposals or cached answers |
| Primary metric | Synchronized complete-request latency including prefill; per-case medians, then category-balanced geometric mean |
| Budget | 24-hour ceiling from 6 October 13:20:37 to 7 October 13:20:37; original source cutoff 7 October 11:20:37; one Metal measurement at a time |

All times here use **Asia/Shanghai (UTC+8)**. Generated tool calls were reviewed
as text, never executed. The suite is representative of this local-agent target,
not a general model-quality or agent leaderboard. See the
[objective](../../campaigns/minicpm5-m4-dspark-24h/OBJECTIVE.md),
[real questions](../../targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json) and
[frozen-original receipt](../../campaigns/minicpm5-m4-dspark-24h/original-output/receipt.json).

## How the work actually ran

```mermaid
flowchart TD
    P[Pin target, real questions, originals and budget] --> M[Persistent manager plans one bounded TASK]
    M --> W[Worker in an isolated worktree and session]
    W --> E[Candidate commit, full answers and raw timings]
    E --> S[Supervisor checks guard and independently verifies]
    S -->|Quality and stable gain pass| I[Integrate exact source into campaign]
    S -->|Failure or no admitted gain| A[Archive evidence; keep accepted source]
    I --> M
    A --> M
    I --> Q[Final exact-tip qualification]
    Q --> D[Promote, project target and qualify public entry on M4]
```

The manager selected directions and reviewed complete answer meanings; it did
not implement everything in one conversation. Each worker owned one compiled
contract, one `task/<slug>` worktree and one session. The deterministic supervisor
validated protected source, reran the registered checks and admitted eligible
source into `campaign/minicpm5-m4-dspark-24h`. The persistent campaign loop kept
the manager and supervisor live. All twelve terminal tasks were archived on main.

The run was not frictionless. Early work concentrated on support and correctness;
archive-size and trusted measurement gaps also delayed source trials. After four
tasks with no source latency-gain experiment, the owner requested an audit.
An [additive correction](../../campaigns/minicpm5-m4-dspark-24h/OWNER-PERFORMANCE-AMENDMENT-20261006.md)
made source performance the immediate next objective without rewriting old
contracts, references or deadlines. The manager then prepared a reviewed
old-ON/new-ON paired runner within a 60-minute bound and dispatched the first
performance task at 21:04 on 6 October. See the [actual plan](../../campaigns/minicpm5-m4-dspark-24h/PLAN.md).

Oversized tensor/capture evidence required verified external retention and compact
archives. Failed archive retries also inflated STOP events, requiring recorded
replanning and a later duplicate-counter correction. These were control-plane
problems, not additional failed optimization candidates. Original data and failed
attempts remained. This case shows useful optimization alongside real process costs.

## The experiments, including the rejected ones

The following six source latency rows use each worker's own complete fixed
old-ON/new-ON draw. They are not a cumulative progress curve. Rejected point
estimates are shown to explain the decision, not claimed as gains.

| # | Direction and archived report | Evidence | Decision |
|---|---|---|---|
| 1 | [Baseline and draft preparation](../../runs/minicpm-dspark-preparation/RESULT.md) | Original answers frozen; independent reference and official draft audited | Read-only preparation; no source gain |
| 2 | [First native DSpark](../../runs/minicpm-dspark-native-bringup/RESULT.md) | Chinese top-1 agreement 167/171 = 97.66%, below 98% | Correctness FAIL; source excluded |
| 3 | [Eight-row parity repair](../../runs/minicpm-dspark-block-parity/RESULT.md) | Chinese 168/171; state/semantic checks pass; ON costs 2.26× OFF | Capability ENABLE, default OFF; no speed claim |
| 4 | [Residual profile](../../runs/minicpm-dspark-residual-profile/RESULT.md) | Normal ON 3724.82 vs OFF 1670.62 ms; verification 82.24% of synchronized phase wall | Measurement complete; zero runtime candidates |
| 5 | [Residual/norm row batching](../../runs/minicpm-dspark-row-grid-batch/RESULT.md) | 3715.52 → 3662.07 ms, but one pair −0.96%; independent draw also fails | STOP; no integration |
| 6 | [Batched M1 projections](../../runs/minicpm-dspark-batched-m1-projections/RESULT.md) | 3599.82 → 1142.56 ms; both full five-pair draws pass | Performance ENABLE; integrated |
| 7 | [Whole official draft graph](../../runs/minicpm-dspark-official-draft-graph/RESULT.md) | 1102.46 → 1106.04 ms; two pairs slower | Stability STOP |
| 8 | [Tapped prefill graph](../../runs/minicpm-dspark-tapped-prefill-graph/RESULT.md) | 1098.27 → 1092.13 ms; one pair −1.95% | Stability STOP |
| 9 | [Native attention geometry](../../runs/minicpm-dspark-native-attention/RESULT.md) | 1097.66 → 1055.99 ms, but a Chinese code-review case is 15.81% slower | Per-case performance guard fails |
| 10 | [Markov subgraph](../../runs/minicpm-dspark-markov-subgraph/RESULT.md) | 1085.31 → 1093.14 ms; three pairs slower; one case +7.16% cost | Performance STOP |
| 11 | [Norm output padding](../../runs/minicpm-dspark-norm-padding-layout/RESULT.md) | Pre-edit screen: 4/12 positive pairs, median gain −0.14%; no runtime edit | Bounded feasibility STOP |
| 12 | [Final qualification](../../runs/minicpm-dspark-final-qualification/RESULT.md) | Exact source passes independent checks; 32 fresh answers and 640 comparison outputs reviewed | Successful read-only qualification |

There were **seven performance directions**, including the pre-edit feasibility
screen; six produced a source candidate with a complete source draw. Only one
performance change was adopted. The two recorded ENABLEs mean one support
admission and one performance admission. The registry's `wins=0` does not mean
zero benefit: this manual-ON task uses ENABLE despite exceeding the optional
5% label. A successful read-only task can end as STOP because it admits no source.

The first, rejected implementation even had a promising descriptive OFF/ON
measurement: 1566.05 → 1189.80 ms. That was a different comparison on incorrect
source, not an admitted speedup. Fixing quality made ON slower than OFF. Keeping
both results explains why correctness recovery and performance optimization
needed separate experiments rather than selecting the fastest-looking number.

## Why the accepted change worked

DSpark proposes seven tokens and verifies eight target rows, including the
current token. To recover BF16 correctness, the admitted first version kept
independent M1 projection reductions. That preserved quality but scheduled
each row separately inside the compiled 42-layer verification step.

The successful worker reused public MLX operations. It padded an owned vector
batch and supplied a strided view so native GEMV handled eight independent
rows together while retaining M1 arithmetic. Weights were shared rather than
duplicated; padding and copies stayed inside the timed graph. No custom GEMM,
quantization or request-specific routing was introduced.

An observer on the actual complete consumer recorded projection dispatches
**2360 → 295**; attention GEMMs stayed at 84. All 86 returned arrays—logits,
84 KV arrays and hidden taps—were bit-exact in that diagnostic. The observer was
excluded from acceptance timings and deployment. Dispatch count is mechanism
evidence, not proof of GPU duration, memory traffic or a physical ceiling.

| Exact-source comparison, ON before → ON after | Request metric | Median paired gain |
|---|---:|---:|
| Worker | 3599.82 → 1142.56 ms | 68.30% |
| Independent supervisor | 3532.72 → 1139.50 ms | **67.85%** |

The gain is the median of five paired reductions, not the ratio of the two
aggregate columns. Both draws passed every directional and per-case guard.
See the [independent receipt review](../../campaigns/minicpm5-m4-dspark-24h/measurement-review/BATCHED-M1-INDEPENDENT-RECEIPT-REVIEW-20261006.json)
and [conditional reusable recipe](../../recipes/mlx-padded-batch-retains-m1-projection-reduction.md).

## What counted as correctness and a stable gain

Original complete answers were frozen once for this experiment. Every candidate
used identical inputs and generation settings. An agent read complete pairs for
changed claims, omissions, refusals and truncation. Equivalent wording was allowed;
pre-existing original errors were recorded, not treated as factual gold.

Independent teacher-forced top-1 agreement had to reach **98% overall and in
each language** on the original trajectories. The final untapped OFF, tapped
single-token and eight-row paths each scored **430/433 overall, 262/262 English,
168/171 Chinese**. Separate corrupt-output controls scored 0/433. All 22 actual
state/content tests passed, covering acceptance, rejection, EOS, budgets,
cache/tap retention, context limits and fresh-request isolation.

Source performance used five prospectively fixed alternating AB/BA pairs.
Each arm was a fresh process running all 16 warmup questions, then all 16 measured
questions: 320 full output occurrences per draw. Every pair had to improve,
median gain had to be positive, and every case's candidate/base median ratio
had to be ≤1.03. An independent complete draw was required. There was no positive
effect-size floor, trimming, redraw or optional stopping after a failed pair.

The separate OFF/ON studies retained 640 outputs across normal-EOS and fixed64
protocols, including all warmups. Fixed64 deliberately continues past EOS;
its retained tails are diagnostics, not production answers or semantic equivalents
of normal-EOS output. Timing, output reviews, exact source, weights and input
hashes stay bound together. See the [registered task](../../runs/minicpm-dspark-batched-m1-projections/TASK.md).

## Final public measurements and the default decision

These are fresh measurements through the **delivered public entry**, separately
collected from the source-admission draw above. Each mode/protocol has 80 measured
requests and 80 warmup requests. Complete latency includes prefill; TTFT is time
to first token; TPOT is subsequent time per output token. TTFT/TPOT are medians
across measured requests, not the category-balanced request aggregate.

| Protocol and mode | Complete latency | TTFT | TPOT |
|---|---:|---:|---:|
| Normal EOS, OFF | 1569.50 ms | 210.52 ms | 54.22 ms/token |
| Normal EOS, ON | **1146.27 ms** | 223.04 ms | **34.12 ms/token** |
| Fixed64 diagnostic, OFF | 4048.21 ms | 245.61 ms | 56.46 ms/token |
| Fixed64 diagnostic, ON | 3585.02 ms | 257.09 ms | 45.56 ms/token |

Normal-EOS ON has **26.97% lower aggregate complete latency** than OFF in this
study, while TTFT increases. Chinese retrieval cases get slower: exception handling
4587.87 → 5365.12 ms and table extraction 500.61 → 694.00 ms. The two independent
40-arm default-ON admission studies were not performed or admitted. Therefore
the qualified engine keeps **OFF as default and ON as an explicit option**.

This campaign did not rerun SGLang or llama.cpp. Its 67.85% result compares two
EngineTailor DSpark-ON source versions; it is not a cross-framework advantage.
Earlier framework measurements belong to the [earlier case](MINICPM5-M4.md),
with their own source revisions and measurement scopes.

## How it ended, and what remains

| Milestone | Shanghai time |
|---|---|
| Original 24-hour window | 6 October 13:20:37 → 7 October 13:20:37 |
| First source performance dispatch | 6 October 21:04:05 |
| Accepted projection source integrated | 7 October 01:20:59 |
| Final source qualification independently green | 7 October 07:34:09 |
| Search stopped for delivery reserve | 7 October 07:35:57 |
| Exact public target hardware-qualified | 7 October 08:20:55 |

The campaign stopped **before the clock ceiling** to enter a recorded delivery
reserve after green final qualification. Delivery finished earlier than that
reserve estimated. It did not automatically return to source search. That is an
actual scheduling limitation of this run, not evidence that further gains are
impossible or that the full 24 hours were spent optimizing.

Final search status is `stopped_incomplete`. The registry retains 18 unresolved
methods, including sibling projection/activation fusion, invariant host work,
state/layout ownership and broader graph work. The closeout's delivery row was
subsequently fulfilled without rewriting its research snapshot. Coverage counts
are bookkeeping, not proof that all remaining hardware headroom is exhausted.
See the [search closeout](../../campaigns/minicpm5-m4-dspark-24h/SOURCE-SEARCH-CLOSEOUT-20261006.md)
and [final delivery report](../../campaigns/minicpm5-m4-dspark-24h/FINAL-DELIVERY-REPORT.md).

## Reproduce and inspect

The local qualified target is `df20140e26ea1ef0951747fa192a3891afa24845` on
`target/minicpm5-2b-m4-bf16-agent-v1`. The qualified campaign tip is
`a84f8e94aa2bf44733c1806be13b4b55ca7c8dd5`; promotion to main is
`d2c5e0ca50251577769d4dbf46dd6c6c2970e840`. This run performed **local publication**,
not a remote push. Obtain that commit before creating a separate checkout;
a remote branch name alone does not establish its exact contents or qualification.

From a checkout containing the commit:

```bash
git worktree add --detach ../minicpm5-dspark-case df20140e26ea1ef0951747fa192a3891afa24845
cd ../minicpm5-dspark-case
python3.14 -m venv .venv
.venv/bin/python -m pip install -r environments/requirements-mac.lock
.venv/bin/python run.py verify-source
.venv/bin/python run.py infer --snapshot /absolute/path/to/pinned/target \
  --mode dspark-on --draft-snapshot /absolute/path/to/pinned/official-draft \
  --prompt 'Explain in three sentences what a cache does.'
.venv/bin/python run.py status
```

Inference needs both pinned checkpoints for ON. Gates and benchmarks additionally
need the separately retained frozen oracle, selected with
`ENGINETAILOR_MINICPM_REFERENCE_CORPUS`; its SHA256 is
`8b46f1702cafb2f6bea4f66bad0be313ba40a6d9ce65165525d192c336617443`.
Follow the [complete setup and command guide](../../targets/minicpm5-2b-m4-bf16-agent-v1/DSPARK-USAGE.md)
for the Metal SDK, all public modes, validation commands and dependency pins.
No manager, model server or diagnostic observer is needed for inference.

Hardware qualification belongs to the exact commit and this M4 scope. Missing
qualification notes mean unverified locally; source hash checks alone do not
qualify another machine. Large raw captures and tensors are external, hash-bound
retained evidence; compact Git archives do not promise every raw buffer is in the
repository. Weights are separate, and upstream notices remain in the delivery.

To audit rather than rerun, start with the twelve linked reports, their TASKs,
raw comparisons and archived diffs. The [final state snapshot](../../campaigns/minicpm5-m4-dspark-24h/FINAL-STATE-SNAPSHOT.json)
binds the [green exact-target receipt](../../campaigns/minicpm5-m4-dspark-24h/delivery-qualification/df20140e26ea-1791330081352327000/reviewed-receipt-1791332455065490000.json).
Preparing a new campaign requires its own target contract, legal measurement
authority and bounded tasks; replaying a rejected draw is not a new experiment.
