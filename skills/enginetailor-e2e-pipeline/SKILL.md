---
name: enginetailor-e2e-pipeline
description: >-
  Manager playbook for driving a whole-model, end-to-end optimization campaign
  as an ordered pipeline: discover the real execution path, measure a baseline
  with per-module time shares, capture production shapes, build and admit
  frozen tasks, tune selected blocks then the whole layer then declared routes,
  integrate, and accept with paired A/B on the real serving path. Use when
  planning or replanning a campaign whose goal is an end-to-end speedup, when
  deciding which modules deserve a worker task, when ordering block/layer/route
  tasks, or when designing the final e2e acceptance (A/A noise floor, semantic
  quality judge, tail-latency rule, fast vs full suite). Adapted from the
  e2e-opt-agent controller. Does not start, renew or widen a campaign.
  Chinese asks: "端到端优化流程", "怎么切任务", "按占比选模块", "block/layer 顺序",
  "接回框架", "e2e 验收", "A/A 噪声底", "语义质量判官", "fast/full 套件".
---

# Drive an end-to-end campaign as a pipeline of evidence

The e2e-opt-agent controller ran one deterministic DAG per parallel layout:

```text
discover ─► baseline ─► capture ─► block.* (parallel) ─► layer ─► route.* ─► integrate ─► round ─► e2e
```

EngineTailor has no second scheduler. This skill maps each stage to an
existing manager primitive: a registered direction with `--depends-on`, a
bounded TASK with a `purpose`, a `record-experiment-plan`, and the supervisor's
independent verdict. The campaign lifecycle, floor checklist, dispatch
preflight and merge policy in `orchestrate/campaign/templates/MANAGER.md` stay
authoritative. Exact mapping: `references/stage-map.md`.

The one law carries over unchanged: **workers only change code; every number
that drives a decision is re-measured by a frozen tool the worker cannot edit.**
A worker's self-reported speedup is a claim, never an input to selection.

## 0. Before the first task: is the apparatus able to answer?

Plan the whole path, including the final acceptance, before any source
trial. On the reference run, e2e acceptance rejected 8 of 8 candidates. None of
the rejections came from speed. In each case the acceptance rule rejected the
baseline compared with itself. So:

1. Decide the final acceptance protocol now (section 6). Run it **A/A**
   (baseline vs baseline) as a `calibration` task before any `optimization`
   task. If A/A fails, the protocol is broken; fix it before spending tuning
   budget.
2. Run a **negative control** through the same protocol (a deliberately
   damaged candidate). It must be rejected. If it passes, the quality bar
   cannot see real defects.
3. Check that the minimum gain you plan against exceeds the measured
   restart-to-restart drift. On the reference run, a server restart drifted by
   0.2–1.0 % (median), 3.3 % (max), while the target gains were near 1 %. Such
   a gain needs a sequential rule with a declared sample cap. One more pair will
   not settle it.

## 1. discover — the real path, not the architecture diagram

A `diagnostic` task that reads the actual runtime source and records, with
source references:

- each rank-local module in a decoder layer (attention, MoE, dense FFN, …),
  its engine entry symbol and call signature, and whether it is tunable;
- collectives, rank groups and the tensor/state handoffs between modules;
- what the deployment really runs: speculation algorithm or `none`, graph
  capture mode, KV layout, precision, scheduler configuration.

A structural "not applicable" also needs a source proof. Do not use N/A to hide
an adapter failure. Freeze the deployment contract (weights, versions,
sampling, cache, quality and resource policy) as the A/B reference for every
later stage.

## 2. baseline — shares decide what gets a worker

Measure the unmodified serving path on the full batch × length matrix. Also
measure **each module's share of one step**, with a cited trace
(`enginetailor-profiling`, `metal-profile-report`, `nsys-enginetailor`).

Selection rule (the controller's, now the manager's):

- Give a dedicated block task only to modules whose measured share is at least
  the campaign's `min_e2e_share`. The reference run used 5 %. Cap the number of
  block tasks; the reference run used at most 4.
- Do not give the remaining modules separate tasks. Tune them inside the
  layer task.
- A module's share bounds its e2e gain. A 2× kernel on a 4 % module is at most
  2 % e2e. Write that ceiling into the direction's `--headroom-citation`.

Register each selected block as its own direction. Register `layer` with
`--depends-on` each block direction. Register each route with `--depends-on`
layer.

## 3. capture + task build — the task is a product with its own gate

Capture real requests through the real forward: per case and per module,
record phase, rank, dtype, KV layout, actual and padded M, and the KV length
range. Then build one frozen task per selected block, one for the layer, and
one per route. **Building a task is itself a bounded task**
(`purpose: calibration`). It must ship evidence before any tuning task is
dispatched:

| evidence | must show |
|---|---|
| precision | trusted oracle and version; tolerance derived from the baseline's own drift against the oracle; a negative control that deviates ≥5× the tolerance |
| workload | complete case → workload map; actual M, padding, lengths, skew, rank range; why these cells |
| dump | real request and forward source, capture hook, per-tensor manifest and hashes, replay result |
| smoke | the bench runs on the unmodified engine entry |
| noise | ≥2 repeated measurements; the keep threshold is not inside the noise |
| baseline table | per-case baseline timings that later candidates compare against |
| **fidelity** | per-segment bench time matches the same segment in the serving trace, with the same kernel set |

Fidelity is the row that the six broken bench versions lacked. Each one was
caught by a person reading source and traces. No rule caught any of them. See
`references/field-lessons.md` §1 before you admit a bench. Use
`enginetailor-measurement-design` and `docs/OPERATOR-TASK-DESIGN.md` for the
per-operator method; fill TASK §1d/§1e from this evidence.

## 4. block → layer → route — order, seeds and fallbacks

- **Block tasks** are single-device and rank-local. Independent block tasks are
  the natural `dispatch-many` fan-out when leases allow it.
- **Layer task**: the full layer with communication, residual/norm and
  cross-layer state. It takes the best *verified* block results as seeds. This
  is a soft dependency: a failed block falls back to the stock implementation
  and does not block the layer. In EngineTailor, that means the block direction
  ends in a terminal tested or justified-skip disposition. It does not need a
  WIN.
- **Route tasks**: deployment-declared paths such as the speculative draft or
  an extra head. They run after the layer, and only when discover showed the
  deployment uses them.
- Long, supervised worker sessions map to `worker_executor: hmz` with a
  manager-chosen flow and `hmz_max_cost`. Watch for idle churn: in one 6 h
  window, 28 sessions started and the last 20 left HEAD unchanged. Stop or
  change the flow after N sessions in a row with an unchanged HEAD. Do not let
  the deadline absorb them.

Never compose speedups from separate tasks. On the reference run, a single-layer
bench gain realized only 35–45 % of its value at the server, and gains did not
add. Every combination is a new candidate with its own measurement.

## 5. integrate + round — prove the plumbing is free first

Integration wires the best candidates back into the engine: route conditions,
fallback, weight ownership, plus launch and rollback commands that run from the
delivered checkout. Before measuring a real candidate:

- run an **identity candidate** (integration with the stock kernels) as A/A at
  the server. Integration must add no overhead and must not change numerics;
- for speculative/stateful routes, check full-round KV/state commits per case
  (verify, draft, accept and state-commit time, accepted tokens).

Integration and round measurements test **one fixed commit**. No edits during
measurement.

## 6. e2e acceptance — what the bar must look like

The final authority is the real serving path under the target load, not any
microbench. The protocol below survived real-hardware A/A. Bind the target's
registered gate to it (`enginetailor-acceptance`). Do not invent a gate command
the target does not register.

- **Order**: one session is one server start. Run ABBA or BAAB with equal
  repeats per arm. The first two sessions walk the matrix forward, the last two
  in reverse. Each matrix entry gets warmup waves, then measured waves.
- **Throughput**: per case, compare medians (B1+B2 pooled vs A1+A2 pooled).
  Gate the geomean over cases, and set a floor on every case.
- **Tail latency**: per case, take the ratio of median p99 values. Gate the
  geomean over cases, and set a per-case guard (the reference used +15 %, above
  the largest observed A/A case ratio). Never gate single sample pairs: in A/A,
  8–16 of 30 pairs failed a 3–5 % pairwise rule. TPOT is (last chunk − first
  chunk) / (tokens − 1) per request. Record inter-chunk p99 but do not gate on
  it, because one stall flips it.
- **Quality**: batched decode is not bit-reproducible, so byte identity can
  never hold. A blind judge, with pinned model, prompt and hash, compares
  meaning. The pairs are A1/A2 (the noise floor) and A1/B1, A2/B2, shuffled
  together with sides randomized. A malformed verdict is an error, never a
  pass. Pass iff `r_ab ≥ r_aa − d`, choice accuracy `acc_B ≥ acc_A − d`,
  truncation `trunc_B ≤ trunc_A + d`, and degenerate `deg_B ≤ deg_A`.
- **Cases must carry meaning**: real questions and passages, each passage fact
  with verbatim evidence, zlib ratio ≥ 0.20, and no line repeated more than 3
  times. Leave enough output-token budget for reasoning answers. With a 1k
  cap, 10 of 12 choice questions were truncated, so accuracy measured
  truncation.
- **What actually catches defects**: in the negative control, the deterministic
  choice-accuracy check rejected the damaged candidate. The judge's `r_ab`
  drop stayed inside tolerance. Keep the deterministic checks. Do not rely on
  the judge alone.
- **Suites**: `fast` (a few cases, a fixed quality subset) for iteration, with
  `final: false`. `full` (all cases, all quality items) runs **once** on the
  chosen candidate, with `final: true`. A fast-suite winner stays pending
  until full passes. Budget the full run (hours) in the final reserve.

## 7. Feedback loop per round

After each terminal event, record the review (`record-experiment-review`) with
the attribution: block-level gain, realized share at the layer, realized share
at the server. A large drop between levels is a fidelity finding. Make it a
direction of its own. Do not count it as a tuning failure. Re-profile after
every integrated win, because the shares changed and the block selection may
change. Prefer a discriminating diagnostic when causality is unknown
(`enginetailor-hillclimb`).

## Never

- Never select or rank on a worker-reported number.
- Never widen a tolerance so that a candidate passes. Derive tolerance only
  from the baseline's drift against itself.
- Never let the bench be re-tuned during tuning. A changed frozen path means
  the controller fails the task.
- Never call a fast-suite winner accepted.
- Never sum or chain speedups that were not measured together.
