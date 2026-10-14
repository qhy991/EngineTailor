# MiniCPM5 / Apple M4: an optimization experiment

[Back to usage guide](../../README.md) · [简体中文](MINICPM5-M4.zh-CN.md) · [Framework comparison tables](../FRAMEWORK-COMPARISON.md)

This report covers the closed initial 18-hour experiment and its authorized 24-hour continuation. Commands shown here run from the repository root unless they explicitly change directory.

The subsequent 6–7 October DSpark campaign has its own [case study](MINICPM5-M4-DSPARK.md).
This report preserves the earlier no-draft results and exact delivery commit.

EngineTailor lets an agent build, measure and deliver a complete inference engine
for a fixed **model, hardware, precision and workload**. Agents choose experiments
from evidence; deterministic tools enforce contracts, verification, integration,
archiving and publication. A run produces an engine, the evidence supporting that
version, and reusable knowledge for future runs. See [Philosophy](../PHILOSOPHY.md).

This case study describes a completed experiment. All times use
**Asia/Shanghai (UTC+8)**. Its measurements are specific to this target.

![All thirty archived MiniCPM experiments, measured gains and non-admission reasons](../assets/minicpm-search-en.svg)

## 1. Search completion, delivery qualification and Goal completion

The owner authorized an additional 24-hour stage after the initial 18-hour run.
A reviewed continuation contract preserved the original experiment identity,
frozen answers and historical results while adding a separately fixed clock.

| Event | Time / final state |
|---|---|
| Initial 18-hour stage | 4 October 2026, 18:54:24 → 5 October, 12:54:24 |
| Additional 24-hour budget | 5 October 2026, 13:05:52 → 6 October, 13:05:52 |
| Registered source-search cutoff | 6 October, 11:35:52; final 90 minutes reserved for qualification and delivery |
| Source search closed | 6 October, 11:36:10, `stopped_incomplete` |
| Exported version qualified on real M4 hardware | 6 October, 11:47:50, `hardware_qualified` |
| Manager Goal completed | 6 October, 12:04:23, `complete` |

**The stage ended and delivered a usable version; the optimization frontier is
still incomplete.** The 24 hours were a budget ceiling covering preparation,
experiments, verification and delivery. Goal completion records the fulfilled
delivery and honest closeout. It does not turn `stopped_incomplete` into a claim
of exhaustive search or a hardware limit. Seven registered directions and three
memory items remain unresolved.

Sources: [fixed continuation budget](../../campaigns/minicpm5-m4-agent-18h/continuation-24h/continuation-budget.json),
[final delivery report](../../campaigns/minicpm5-m4-agent-18h/continuation-24h/FINAL-DELIVERY-REPORT.md),
[actual Goal completion receipt](../../campaigns/minicpm5-m4-agent-18h/continuation-24h/FINAL-GOAL-OUTCOME.json).

## 2. Define the target before optimizing it

The target identity is `minicpm5-2b-m4-bf16-agent-v1`. The historical campaign name
remains `minicpm5-m4-agent-18h`; the continuation integrates on
`campaign/minicpm5-m4-agent-24h`. Renaming or restarting cannot reset its clock.

| Dimension | Fixed target |
|---|---|
| Inference model | `openbmb/MiniCPM5-2B`, revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52` |
| Hardware | One Apple M4 GPU, 16 GiB unified memory |
| Precision and stack | BF16; MLX 0.31.2 / MLX-LM 0.31.3, pinned dependencies and source hashes |
| Service shape | Single-request, batch-one interactive local-agent workload |
| Generation | Context ≤4096, output ≤256, native chat template, greedy non-thinking, checkpoint EOS |
| Real inputs | 16 bilingual requests in four equally weighted categories: tools, coding, retrieval/summary, conversation history |
| State policy | Fresh KV for every request, including prompts containing history |
| Primary admission metric | Synchronized request latency, including fresh prefill, on fixed original trajectories; per-case medians aggregated as category-balanced geometric means |

Generated tool calls are inspected, never executed. This representative suite is
not a general agent leaderboard. Quantization, drafting, different sampling or
cache policies need separately identified qualification. See the
[experiment configuration](../../targets/minicpm5-2b-m4-bf16-agent-v1/experiment.json)
and [objective](../../campaigns/minicpm5-m4-agent-18h/OBJECTIVE.md).

## 3. Control, execution and knowledge

| Part | Responsibility | Actual location |
|---|---|---|
| Experiment control | Target/budget, plans, retrieval, TASK compilation, dispatch, events, replanning, verification and delivery | `orchestrate/`, `campaigns/`, `tasks/`, `targets/` |
| Target inference engine | Weights, selected forward, KV state, prefill/decode schedule, compiled programs, sampling and synchronization | `enginetailor/models/minicpm/` in this case |
| Evidence and reusable knowledge | Raw measurements, full answers, rejected diffs, provenance, recipes and reopen conditions | `runs/`, `EXPERIENCE.md`, `recipes/`, `BACKLOG.md` |

Control decides the next experiment. Execution determines how this version
generates tokens. Managers, mutable research plans and experience retrieval stay
outside the token hot path. A target can call upstream MLX or other kernels
directly, without per-operation wrappers or a universal engine superclass.
HTTP client comparisons are a separate measurement scope.

The compilation boundary is
`TargetSpec → CapabilitySnapshot → ExecutionPlan → Exported Engine`: constraints,
observed capabilities, selected execution, then a deployable closure. A mutable
optimization plan is not an execution plan. This MiniCPM example binds its
selection through experiment contracts, concrete runtime source and a schema-3
delivery manifest. It does not establish a universal plan compiler for every
model. See the [actual source map](../../enginetailor/models/README.md).

## 4. Manager, supervisor, worker and persistent loop

```mermaid
flowchart TD
    U[Owner: model, hardware, workload, budget] --> C[Contract, environment, frozen originals]
    C --> M[Codex manager: read evidence, select direction, compile TASK]
    K[Upstream ecosystem, recipes, previous measurements] --> M
    M --> W[Isolated worker: one bounded experiment]
    W --> R[RESULT, source commit, full answers, raw measurements]
    R --> S[Deterministic supervisor: guard, independent verification, archive]
    S -->|Eligible WIN or ENABLE| I[Update campaign integration tip]
    S -->|STOP or FAIL| A[Preserve rejection evidence and retain tip]
    I --> M
    A --> M
    S --> K
    L[Persistent loop: liveness and observable Goal checks] -.-> M
    L -.-> S
    I --> Q[Final exact-tip qualification]
    Q --> P[Promote main, project target, qualify public entry on hardware]
```

| Role | Authority and responsibility | Boundary |
|---|---|---|
| Owner | Fixes the objective and budget; authorizes scope changes and continuations | Does not choose every routine next experiment |
| Codex manager | Reads compact events, profiles, recipes and intake; plans, compiles contracts, dispatches, reviews full meanings and replans | Cannot substitute its own speedup claim for independent verification |
| Worker | Runs one TASK in its own `task/<slug>` worktree and session; collects candidate, answers and measurements | Does not self-dispatch, alter the oracle or merge directly into main |
| Deterministic supervisor | Validates boundaries and evidence, independently reruns registered checks, integrates eligible source, archives and safely cleans up | Is not a manager proposing hypotheses; hash checks do not establish semantic equivalence |
| Persistent loop | Starts and maintains manager/supervisor, observes Goal and terminal state | Process liveness does not prove useful work or correctness |

Manager and worker launchers use Codex Goal as their persistent completion
contract. After terminal events the manager dispatches the next legal direction,
evidence-closes it or replans. Three consecutive STOPs produce `replan_required`
rather than blind fourth dispatch. Start with
`python -m enginetailor campaign start <name>`; a supervisor alone is not a live
optimization manager. See [campaign tools](../../orchestrate/campaign/README.md) and
[liveness rules](../../AGENTS.md#campaign-liveness--mandatory-for-long-running-optimization).

## 5. Branches, worktrees and resource isolation

| Branch | Content and ownership |
|---|---|
| `main` | Trusted infrastructure, evidence for every outcome, curated knowledge and final qualified target implementations |
| `base` | One-way generated minimal substrate with reviewed inventory; never developed on or merged back |
| `campaign/<name>` | Independently admitted source for one target, accumulating at a recorded integration tip |
| `task/<slug>` | One bounded experiment from the exact current campaign commit |
| `target/<target-id>` | Parentless, manifest-bound deployment closure; never a new experiment base |

The new MiniCPM target began with bring-up from `base`: an actual reference,
gate and runnable model path. Later workers start from the current accepted
campaign commit, not from base each time. Eligible source accumulates on the
campaign lane; rejected source stays in archived diffs. Only the qualified final
delta is promoted to main.

The additional stage used reviewed `qualified_continuation` authority: trusted
main tooling plus exact runtime Git blobs from the earlier qualified version.
It preserved old refs, counters, contracts and originals. Old qualification does
not qualify a new commit. See [continuation recovery](../../campaigns/minicpm5-m4-agent-18h/continuation-24h/RECOVERY-REVIEW.md)
and [lifecycle](../TARGET-LIFECYCLE.md).

Worktrees isolate source; sessions isolate task context; locks isolate device
measurements. The 16 GiB M4 allows one Metal model measurement at a time while
CPU preparation can proceed independently. Worker measurements, independent
confirmation and public qualification use the common Metal lock; do not nest
locks around an entry that already owns one. Broker-managed NVIDIA hosts use
`gpu-run`, with exclusive leases for performance measurements. Concurrency is
part of the target's resource policy, not a universal serial-only rule.

## 6. Turning a hypothesis into a verifiable TASK

The manager checks target, phase, direction and backlog eligibility, reads
measured bottlenecks, retrieves upstream solutions and recipes, and binds a
reviewed ecosystem intake. Logical counts or wall intervals do not establish
GPU busy time, physical launches or DRAM bandwidth.

The v2 TASK front matter compiles into `.task-contract.json`, fixing:

- Target, exact dispatch base, permitted source paths and change class.
- Complete benchmark command, inputs, stopping rules, metric direction and repeats.
- Registered gate, original corpus, semantic review, negative control and resource policy.
- Prospective stability rule, time/candidate budget, floor item, direction and intake digest.

The worker runs smoke, records the immutable baseline and changes the measured
consumer. Operator benchmarks filter ideas; complete-workload quality and
performance govern admission. Commit, full outputs, review, raw timings and
`RESULT.md` must bind to one another. The supervisor runs trusted guard checks
first: modified oracle/judge source invalidates every later speedup claim.

The initial same-source A/A calibration failed. Its raw data remained unchanged;
a [prospective timing amendment](../../campaigns/minicpm5-m4-agent-18h/measurement-review/TIMING-AMENDMENT-20261004.md)
introduced ten counterbalanced ABBA/BAAB quartets. A is the immutable baseline;
B is the candidate. Each arm is a fresh process with full-suite warmup followed
by all 16 measured cases. Each set contains 40 arms and 640 measured case rows;
worker and independent confirmation collect separate sets.

The statistical units are ten quartet log-ratios, not 640 independent rows.
Admission requires candidate/baseline ratio and its one-sided 95% upper bound
below one, no case regression above 3%, and all quality/resource rules passing.
Every sample remains; no outlier dropping or favorable redraw. The compiled TASK
is authoritative, and this protocol is not automatically suitable for every
hardware target. Any stable positive gain can be `ENABLE`, including below 1%;
5% is an optional major-WIN label, not a source-admission floor.

## 7. Independent numerical reference and frozen complete answers

| Reference | Purpose | Evidence |
|---|---|---|
| Independent Transformers/MPS trajectories | Compare per-step decisions under identical token histories | [reference/oracle.json](../../campaigns/minicpm5-m4-agent-18h/reference/oracle.json) |
| Original unoptimized MLX answers | Review whether an optimization introduces changed meaning | [original-output/original.json](../../campaigns/minicpm5-m4-agent-18h/original-output/original.json) |

Teacher-forced top-1 agreement drives both implementations along the same
reference trajectory, avoiding cascades after isolated rounding-related argmax
flips. This target requires at least 98% overall and per language. Deliberately
corrupt output must also be rejected by the negative control.

Semantic review reads complete original/candidate pairs for changed tool names,
arguments, paths, claims, omissions, refusals, formatting and damaging truncation.
Equivalent wording can pass; pre-existing model errors are recorded rather than
treated as new regressions. Originals never migrate to accepted candidate
answers. Unreviewed, uncertain or regressed cases block admission. Numerical
PASS cannot replace reading; semantic judgment cannot override a failed gate.

The semantic corpus stays fixed while each task's performance baseline is its
immutable dispatch base. New models, precision, drafting or generation protocols
need separately identified experiments and verified baselines. Final public
quality was 430/433 top-1, English 262/262, Chinese 168/171; corrupt control
0/433; all 16 complete answers identical to originals. This does not establish
that the model's original answers are all factually correct.

## 8. The concrete inference path

| Source/tool | Responsibility |
|---|---|
| [engine.py](../../enginetailor/models/minicpm/engine.py) | Model geometry/BF16, weight preparation, request-owned sessions, synchronization and release |
| [candidate.py](../../enginetailor/models/minicpm/candidate.py) | Admitted local, block and full-step compilation, last-position head and packed residual/norm, with explicit fallbacks |
| [reference.py](../../enginetailor/models/minicpm/reference.py) | Independent trajectory collection; research tooling outside the deployment hot path |
| [gate.py](../../enginetailor/models/minicpm/gate.py) / [bench.py](../../enginetailor/models/minicpm/bench.py) | Trusted numerical checks and synchronized fixed-trajectory measurement |

Weight and constant preparation is outside timing. Each session owns KV and
positions. Fresh prefill computes every decoder position and establishes all
42 layers' KV, then projects only the last position needed for the first token.
The compiled single-token decode step takes token, position and all KV arrays
explicitly, computes normalization, QKV, rotary positions, attention, residuals,
MLP and the output head, and returns updated state. Cache growth and unsupported
selected shapes follow the retained fallback. State publication, sampling and
synchronization remain explicit.

Local compilation, decoder-block compilation and complete decode-step
compilation are distinct scopes. Local fusion cannot close whole-step graph
coverage, and MLX compilation is not a claim of CUDA graph replay. Packed
residual/norm preserves BF16 rounding and cast order rather than changing the
mathematical judge to suit a fused kernel.

## 9. Every explored direction in one figure

The figure covers **all 30 unique terminal tasks** across the initial 18h and
additional 24h, marking the stage of each task. Five source changes were admitted;
12 source trials/screens were not admitted; 13 tasks calibrated, diagnosed or
qualified an unchanged implementation. They are not 30 independent optimizations.

Accepted bars show separate worker and independent-confirmation request gains
from the exact-source admission audit. Other rows preserve their actual scope:
quality failure, negative filters, memory retention, failed confidence bounds,
incomplete sets or read-only measurements. A positive point estimate without
passing stability is not an admitted gain. Missing measurements are not zero.
Warm-prefix ratios cannot stand in for cold-request improvements.

[Figure data and source hashes](../assets/minicpm-search-data.json) bind every row
to its archived result; [rendering script](../../scripts/render_minicpm_search.py) regenerates both languages.
SVG labels are embedded as paths for portable display; PNG previews are retained.

| Admitted mechanism | Independent request-latency reduction | Stage | Experiment |
|---|---:|---|---|
| Ordered local norm/rotary compilation | 3.494724% | Initial 18h | [RESULT](../../runs/minicpm-local-parity-compile/RESULT.md) |
| Explicit-state decoder-block compilation | 2.004731% | Initial 18h | [RESULT](../../runs/minicpm-decoder-block-compile/RESULT.md) |
| Complete decode-step compilation | 2.058834% | Initial 18h | [RESULT](../../runs/minicpm-full-step-compile/RESULT.md) |
| Last-position prefill vocabulary projection | 19.474603% | Additional 24h, WIN | [RESULT](../../runs/minicpm-prefill-last-position-head/RESULT.md) |
| Packed BF16 residual/norm buffer | 1.197644% | Additional 24h, ENABLE | [RESULT](../../runs/minicpm-packed-residual-ownership/RESULT.md) |

The last-position head illustrates the complete loop: the manager registered
the actual consumer's need for only final-position logits; the worker retained
all decoder positions and KV while reducing head rows; full correctness and
paired timing passed; independent confirmation measured 1967.26 → 1584.14 ms;
deterministic integration then admitted the source. The packed buffer measured
1591.93 → 1572.86 ms independently, a smaller stable gain eligible as ENABLE.
These different source-pair increments must not be added or multiplied into a
stock-to-final speedup.

Historical counters cover both stages: 31 dispatches, one WIN, four ENABLEs and
25 STOP/FAIL events, with 30 unique terminal task archives. Whole-prefill quality
failures, unsuccessful version upgrades, KV/attention/projection screens and
incomplete attribution stay in the evidence. Unexecuted 8-bit and history-token
proposal drafts are not implemented support or official DSpark.

[Run archives](../../runs/README.md) preserve raw evidence; [EXPERIENCE](../../EXPERIENCE.md)
records chronology; reviewed [recipes](../../recipes/INDEX.md) preserve transferable
mechanisms; [BACKLOG](../../BACKLOG.md) and campaign coverage retain measured reopen
conditions. WIN, ANTI and CONDITIONAL recipes help the next run reuse evidence
without retaining every rejected implementation as maintained runtime source.

## 10. From qualified source to a usable delivery

Source qualification proves an exact campaign tip. Deployment qualification
proves the exported closure through its public entry, without importing hidden
runtime dependencies from main.

1. Dispatch final read-only exact-tip qualification; independently verify and archive it.
2. Close search honestly and promote only the qualified target delta to main.
3. Review a schema-3 spec fixing source, tool provenance, dependencies, weights, workload and licenses.
4. Use `publish-target` to generate a parentless target branch; never hand-edit it.
5. Use `qualify-target` on real M4 through that commit's `run.py`: source verification, check, gate, control, bench, infer and full-answer comparison.
6. Archive the receipt/raw evidence on main; bind a qualification Git note to the exact target commit.

Final integration source: `df295dd7f4c309fb0e30315f81ece536c746c76e`.
Local delivery commit: `1dc682fcde3a80cd6917d0b06d124a79caa112aa`, 33 files.
It includes selected candidate execution, required checks, pins, documentation
and licenses, excluding managers, rejected trials, original-answer corpora and
weights. Publication was local, with no remote push. See [delivery contract](../TARGET-DELIVERY.md).

Base regeneration initially refused a new recipe inventory. The failure was
preserved; a reviewed inventory change and `recover-promotion-base` completed
recovery without bypassing the manifest or reapplying source. Packaging repair
did not grant unchecked runtime or hardware qualification.

| Final public-entry qualification measurement | Result |
|---|---:|
| Fixed-reference request latency including fresh prefill | 1577.84 ms |
| Time to first token | 291.54 ms |
| Decode time per token | 54.53 ms |
| Peak MLX allocation | 5,837,574,252 bytes, about 5.84 GB |

The timing aggregates use 16 cases × five repetitions, per-case medians and four
equally weighted categories; peak allocation is not process RSS. Fixed-reference
qualification, natural-EOS generation, HTTP comparisons and paired admission
have distinct protocols. Historical cross-backend/version/precision differences
can suggest hypotheses, not establish this source's causal gain. Evidence:
[public receipt](../../campaigns/minicpm5-m4-agent-18h/delivery-qualification/1dc682fcde3a-1791258138301832000/receipt.json)
and [independent review](../../campaigns/minicpm5-m4-agent-18h/continuation-24h/PUBLIC-ROOT-QUALIFICATION-REVIEW.md).

To inspect the exact local delivery, prepare the target README's environment and
pinned checkpoint, then:

```bash
git worktree add --detach ../minicpm5-m4-delivery 1dc682fcde3a80cd6917d0b06d124a79caa112aa
cd ../minicpm5-m4-delivery
python run.py status
python run.py check --snapshot /absolute/path/to/pinned/MiniCPM5-2B-snapshot
python run.py infer --snapshot /absolute/path/to/pinned/MiniCPM5-2B-snapshot \
  --prompt 'Explain the role of a cache in three sentences.'
```

Gate/control/bench also need the experiment's immutable external oracle, bound
by path and digest in the contract. See the
[reproduction record](../../campaigns/minicpm5-m4-agent-18h/continuation-24h/FINAL-DELIVERY-REPORT.md).
Preserve qualification notes when moving repositories; missing notes produce
`unverified_here`. README prose does not replace a qualification receipt.

## 11. Evidence navigation

| Question | Start here |
|---|---|
| Why these inputs, metrics and resource policies? | [OBJECTIVE](../../campaigns/minicpm5-m4-agent-18h/OBJECTIVE.md) and [experiment.json](../../targets/minicpm5-2b-m4-bf16-agent-v1/experiment.json) |
| How did the manager replan? | [24h PLAN](../../campaigns/minicpm5-m4-agent-18h/continuation-24h/PLAN.md) and [coverage](../../campaigns/minicpm5-m4-agent-18h/OPTIMIZATION-COVERAGE.md) |
| Which trials passed or failed, and why? | [Figure data](../assets/minicpm-search-data.json), each `runs/<slug>/RESULT.md`, raw timings, answers and exact diffs |
| Are admitted source pairs auditable? | [Recomputed admission chain](../../campaigns/minicpm5-m4-agent-18h/continuation-24h/CURRENT-ACCEPTED-ADMISSION-CHAIN-CPU-AUDIT.json) |
| Final execution, quality, identities and unresolved work? | [FINAL-DELIVERY-REPORT](../../campaigns/minicpm5-m4-agent-18h/continuation-24h/FINAL-DELIVERY-REPORT.md) |
| Why was this stage's Goal completed? | [FINAL-GOAL-OUTCOME](../../campaigns/minicpm5-m4-agent-18h/continuation-24h/FINAL-GOAL-OUTCOME.json) |

Machine state, events and tmux sessions support live operation. Committed
reports, exact receipts and run archives explain the experiment after temporary
branches and sessions are cleaned up. The new DSpark project has separate
contracts, budget and qualification; it cannot retroactively change this closed
stage into one that already supported official DSpark.
