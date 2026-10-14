---
slug: minicpm-astra-drafter-ffn-graph
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_performance_gain
precision: bf16
fp8_baseline_attr:
recipe_outcomes: mlx-shapeless-draft-geometry-partition=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-astra-renewal-drafter-ffn-graph
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete fixed-census proposal screen ratio 0.999063560068 has upper95 df4 1.000457480097, failing stable positive nomination before runtime edits.
direction_evidence: RESULT.md,runs/minicpm-astra-drafter-ffn-graph/screen-result.json,runs/minicpm-astra-drafter-ffn-graph/screen-audit.json,runs/minicpm-astra-drafter-ffn-graph/census.json
direction_reopen_trigger: A separately registered task with a demonstrated changed compiler or source precondition and a complete prospective consumer protocol; no unchanged redraw or partition sweep.
summary: Complete 20-arm pre-edit screen missed its fixed confidence bound; runtime unchanged, one authorized empty bookkeeping commit, no source admission.
---

## Decision and source

STOP under TASK's mandatory first-25-minute nomination rule. No runtime source
was edited, no alternative partition tried, and no sample discarded or redrawn.
This is failure to establish stable complete-consumer gain, not architectural
impossibility. Phase 1 and unresolved coverage remain incomplete. DSpark stays
default OFF. The complete working prototype received TESTED_STOP; no source
implementation or broader graph mechanism is declared complete or abandoned.

Dispatch base: `df22b0b8cf10bd820643a0b5325a33b53b99b32b`.
Final bookkeeping commit: `cefc108fda277f27d6ed046c4aed7c90733fbd7c`.
Both trees: `d71b0071da63053eee098a89e86465a2690148e3`. Base-to-final diff is
empty. Exactly one post-base empty commit is explicitly permitted by this TASK
for pre-edit STOP. It contains no source, helpers, recipes, RESULT or evidence
and is not a candidate implementation.

Unchanged `dspark.py` SHA256:
`7ae5b34d631a8ccef1df757943bca583f3b87d5ba6f691ce4389a9481c82136b`.
All measured runtime hashes are in `screen-manifest.json` below. The empty
commit changes Git metadata only; all measured bytes remain the dispatch base.

Dispatch clock starts 2026-10-08T11:47:41Z. Worker deadline remains
**2026-10-08T13:47:41Z**; screen cutoff is 12:12:41Z. The screen process exited
zero at **11:58:48.914827Z**, about 11m08s after dispatch. Its bounded wrapper
imposed 12:12:25Z including lock waits and cleanup. No clock was extended.

All evidence named below is under `runs/minicpm-astra-drafter-ffn-graph/` and
remains uncommitted, as does this report.

## Memory, evidence and hypothesis

Consulted PHILOSOPHY, ARCHITECTURE, recipes/INDEX.md, EXPERIENCE.md, both
registered recipes, the campaign's preparation/phase1-next-review/REVIEW.md,
skills/enginetailor-profiling/SKILL.md and installed Metal KernelWiki workflow,
residual-RMS and SwiGLU pages. Reused public installed MLX APIs. No CUDA vendor
probe, download, dependency installation or stock package edit was performed.

TASK's exact-source input-ready profile reaches post-attention norm and
gate/up/down in all five draft layers: 60/35 FFN sites on 12/7 proposals,
hidden shape [1,7,2048], profile SHA256
`b418c24f8ead77111d75fcfd544be327acb432dd499d4a8734d3d0da9d037d28`.
Extra profile barriers establish reachability, not additive production costs.
Physical GPU share is UNKNOWN; production recoverable lower bound is zero.
The proposed bottleneck was construction/dispatch at this reachable stateless
boundary. No physical kernel count, GPU-busy share or traffic claim is made.

Falsifiable hypothesis: installed mx.compile, composed around unchanged
h + mlp(post_attention_layernorm(h)) in each layer after immutable weight
preparation, reduces complete Drafter.propose latency with a five-quartet
one-sided95 upper ratio below 1. Only an untracked diagnostic replaced the
layer callable in memory. Native RMSNorm, three separate projections, nn.silu
arithmetic, preceding attention residual, context/RoPE/KV, observable
forward_block, seven shared-head rows, Markov chain, trim and Python list
readback remain native. Five fixed [1,7,2048] callables were created outside
timing; explicit original-expression fallback had zero hits. No source edit
or live variant was retained. The helper has a diagnostic-only VERDICT docstring.

- mlx-shapeless-draft-geometry-partition=HELD: preserve live geometry/state
  outside the stateless closure and do not equate callability/fidelity with
  gain. This screen was faithful but not statistically nominated. Historical
  whole-draft 1102.463257→1106.039520 ms and Markov-only
  1085.307835→1093.137131 ms remain rejects, neither retried. The older packed-M7
  primitive is not support for this different composed boundary.
- native-fragment-reachability-gates-fuse=HELD: require selected-path hits and
  complete-consumer timing, not flags or a faster leaf. Observed 1,560 layer hits
  per role across warmup/timing. No CUDA numeric ceiling was transferred.

No new recipe: this confirms existing cautions without isolating a new
generalizable cause of the small timing difference.

## Frozen census and consumer protocol

screen-manifest.json precedes capture/timing. census.json was frozen at
11:58:22.107020Z before A/B warmup. The unchanged manual-ON engine generated all
16 real answers with native template, normal EOS, max256 and fresh request KV.
Complete answers, tokens, finish reasons and stats remain in census.json;
screen-events.jsonl records all 142 actual proposal calls chronologically.

26 deterministic census members cover all16 first-fresh calls (actual incoming
context widths76–2032), first-reached retained widths1..8 (none absent), and both
reached nonempty growth boundaries2048→2292 and2048→2297. These are native draft
backing capacities: partial old capacity is trimmed before appending a256-row
block. They are not target capacities. Each frozen call appears once per arm;
multi-label members also enter each applicable predeclared stratum diagnostic.
The fixed hidden FFN extent7 is distinct from incoming context width.

Each invocation independently constructs KVCache owners and copies full backing
arrays into new MLX BF16 arrays, retaining step, offset, capacity, scratch and
retained content. No live-only cache.state setter is used. Every restored full
value hash is checked; owner IDs and all ten root shapes/dtypes/capacities are
recorded. Restoration and observation are outside timing. Native propose
timing includes block-token creation, all five layers, seven head and Markov
rows, device completion of tokens and ten KV roots, trim7 and Python readback.
No per-leaf barriers were added inside either arm.

Warmup: exactly A,B,A,B, each consuming the full census; sums731.125333,
704.984709,713.943122,727.750125 ms. First B call29.151375 ms includes first use
of all five compiled functions, not isolated compilation or globally cold
device cost. Traces reached [1,1,1,1,1] and never increased during warmed arms.
Measured schedule: ABBA,BAAB,ABBA,BAAB,ABBA. All20 arms and520 timed invocations
completed; including warmup624 invocations. No fallback or warmed retrace.

## Complete screen results

These are complete-proposal census sums, not registered complete-answer E2E
latencies. No screen metric is substituted for equal-category E2E acceptance.

| Measure | Value |
|---|---:|
| A geometric mean census sum | 706.971424832 ms |
| B geometric mean census sum | 706.309388559 ms |
| B/A geometric ratio | 0.999063560068 |
| One-sided Student-t95 upper, df4 | **1.000457480097** |
| Worst reached-stratum median ratio | 1.002642501421 |
| MLX allocator lifecycle peak | 6,633,426,062 bytes |
| All20 timed arms summed | 14,133.008130 ms |

Chronological quartet ratios: 1.000031714560,1.000825399183,0.999049675226,
0.998347191295,0.997068093061. The0.093644% point gain does not satisfy the fixed
confidence rule. No positive effect-size floor was imposed. All26 stratum
ratios and chronological arms are retained in screen-result.json and raw JSONL.

audit.py recomputes statistics/coverage on CPU from raw observations, with no
new model job. screen-audit.json is CPU_AUDIT_PASS: all624 proposal lists,
full-logit hashes and full-capacity KV output hashes match the corresponding
captured native call. Maximum logit/full-state absolute difference is zero.
All6,240 output roots, full restoration metadata, prefix preservation and trim
offsets pass. Identity is observed, not an invented BF16 acceptance threshold.
This worker-authored recomputation is not the supervisor's independent gate.

Preparation1313.881458 ms; complete capture22072.014209 ms; total restore/check
work2633.054788 ms; output observation4967.495487 ms; runner-close call1083.668750
ms, then process exit0. Paging is complete/monotonic: Swapins+21715,
Swapouts+68488. These system-wide page counters are telemetry, not a veto or
model-specific traffic. MLX peak is allocator peak, not whole-system RSS.

## Environment, acceptance boundary and handoff

Pinned Apple M4/16GiB, macOS27.0.1, Python3.14.3, MLX0.31.2/MLX-LM0.31.3 in the
specified immutable venv. Activation verified exact calibration environment,
base/candidate df22 and calibration SHA256
`c7ad6a004ff530a1a0f12e1af6ca0d2af78eda2e359101f375d1c8ff997ed1f5`.
No calibration redraw. Frozen-corpus checks passed; original remains SHA256
`118c1d5ea8abe079d31c3704b14bae22d34a6c563b257fb0ea45a2ade4640cc3`.
Model/draft identities and full source/input hashes are in the manifest.

One bounded model job used the common Metal lock exactly once through trusted
lock_run.py; run-screen.py used trusted _run_captured for timeout/cleanup.
screen-launch.json, screen-process-exit.json and full screen.log preserve the
command and terminal state. Caches/TMPDIR were external; no binary cache/model
arrays were written into evidence. Full-value hashes, complete capture outputs
and all raw observations remain. An accidentally created zero-byte
runs/minicicpm-unused-placeholder remains untouched/untracked under the user's
no-delete/no-move rule; it is not an input or measurement.

Smoke PASS before helper work and after edits: smoke-helper.log,
smoke-pre-screen.log, smoke-final.log. Trusted oracle guard PASS in guard.log.
An initial CPU contract check used the task's older registry and failed to
recognize the new gate (contract-check.log). The required trusted MAIN
controller validated the exact compiled contract (contract-check-trusted.log).
No judge/registry was changed; this is tooling-location resolution, not an
unknown legacy contract parameter. Compiled contract has no warnings.

Registered gate/control, full worker40, all32 canonical OFF/ON reviews,
all1280 actual-occurrence reviews and independent40 were **not run**. Those
complete acceptance sets/thresholds remain unchanged. TASK requires pre-edit
STOP when nomination fails and expressly permits this empty bookkeeping commit.
Thus gate is n/a; no E2E before→after numbers, fresh candidate semantic receipt,
independent PASS, integration or source-admission claim exists. Semantic review
requirement remains enabled; the supervisor's expected CPU refusal for missing
fresh review evidence must stay an honest verification failure, never PASS.
regressions:none means unchanged runtime and observed screen parity, not
unperformed E2E qualification. Capture answers are not a semantic-review receipt.

Reopen only through a new manager-registered task with demonstrated changed
source/compiler preconditions and complete prospective consumer evidence.
No unchanged redraw, alternate partition, packing sweep or saturation claim.

TASK-DONE minicpm-astra-drafter-ffn-graph
