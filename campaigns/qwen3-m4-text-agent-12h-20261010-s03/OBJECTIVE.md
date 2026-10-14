# Qwen3 M4 text-agent stage 03

## Authority and fixed clock

The owner authorized new text-agent evaluation and twelve hours of local M4 engine
optimization. Campaign `qwen3-m4-text-agent-12h-20261010-s03` uses the new target
`qwen3-06b-m4-bf16-text-agent32-v1`. This is a new workload experiment. Historical
real-QA and MiniCPM answers, measurements, qualification and counters stay separate.

The fixed start is 2026-10-09T23:57:01Z, source-search cutoff is
2026-10-10T09:57:01Z, and hard end is 2026-10-10T11:57:01Z. In China these are
October 10 at 07:57:01, 17:57:01 and 19:57:01. Preparation and queueing count.
Reserve the last two hours for exact-tip qualification, archive and delivery.
There is no automatic renewal. `CLOCK.json` records this authority; the initialized
campaign must also bind its committed original window through the supported
`bind-original-window` command before launch.

Use at most three worker sessions, all Codex `gpt-6-astra`, `xhigh`, `fast=0`,
with observable tracked Goal state. Use at most eighteen total dispatch attempts,
including diagnosis, recovery and qualification. Reserve at least one attempt
for final read-only qualification. Worker timeout is ninety minutes; each TASK
must also reserve independent verification before cutoff. Start with `campaign
start`; a supervisor alone is not a manager.

## Fixed target and scope

The owner prospectively approved fixed balanced round32 acceptance and phase-level
full212 evaluation in `OWNER-SCOPE-AMENDMENT.md`, before campaign initialization,
complete original corpus or any compiled TASK. The former full212-per-round
proposal remains archived. Measured context capability is still a prerequisite
for START. Read `preparation/CAPABILITY-FIRST.md` and the actual probe review;
declared 40960-token capacity does not demonstrate M4 execution.

Model is Qwen/Qwen3-0.6B revision
`c1899de289a04d12100db370d81485cdf75e47ca`, BF16, Apple M4 with 16 GiB unified
memory, macOS 27.0.1 arm64. Consume the pinned environment
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`, MLX 0.31.2 and
MLX-LM 0.31.3. Audit actual package/checkpoint hashes before collection.
No installation, dependency upgrade, weight conversion or precision change is
admitted. Reuse reviewed trusted-main runtime source through `--existing-target-ref`
at one exact main commit, recorded in bootstrap metadata after review.
Source adoption does not qualify this workload.

Use this exact compact workload string in intake and every TASK:

`text-agent-v1-b1-ctx32768-o1024; BF16; static-text; round32-phase212; perf8-four-lengths-zh-en; greedy-no-thinking; checkpointEOS; freshKV`

Freeze `targets/text-agent-eval-v1/suite.py materialize` output with all 212
instances: 32 bilingual seeds, sixteen families, natural short requests and
2K/8K/32K input bands at front/middle/end positions. Count the complete native
chat template. Per-case output allowance remains 256, 512 or 1024 tokens;
required total context must fit 32768. Batch and concurrency are one, generation
is greedy with thinking disabled, stopping uses checkpoint EOS, and every request
starts with fresh KV. Never truncate inputs, replace unsupported cases, shorten
outputs or silently alter settings. Requested 32K scope is not demonstrated
engine support or hardware qualification.

Round32 includes both languages for sixteen fixed family/bucket/position tuples,
filtered in manifest order: short/natural clarify, edit, extract, rewrite,
tool_recovery, tool_select and synthesis; 2K summary/middle, aggregate/front and
conflict/end; 8K memory/middle, temporal_abstention/front and untrusted_text/end;
32K semantic_retrieval/middle, join/front and policy/end. This yields 32 cases,
sixteen per language, and length counts 14/6/6/6. Perf8 is fully included. The six
short-only families do not gain invented long cases. This selection cannot change
after results to discard hard or failed cases.

This development suite has synthetic business-document distractors and static
tool decisions. Supplied history tests conversation reasoning. It does not execute
tools, browse, edit files or certify an autonomous agent. Closed-loop agent success
and complete task latency remain `not_evaluated`. Actual generated length determines
decode coverage; an output cap cannot prove it.

## Bootstrap, references and acceptance

The manager may start after reviewed startup preparation, the measured context
scope review and a bounded actual short-input inference smoke. Its first work is non-acceptance reference/capability
preparation at unchanged source. This work does not dispatch a compiled TASK or
modify runtime source. Full corpus completion is not a prerequisite for starting
the manager. All212 behavioral originals and round32 numerical originals must
finish before compiling its first trusted gate TASK or dispatching source candidates.

Preparation checks two short cases on both behavioral and numerical
paths, followed by bounded 2K, 8K and 32K capability checks. The independent MPS
oracle may materialize full-sequence logits at long input lengths, with a rough
31K-input logits allocation near 9.4 GB before attention and other state. This is
a risk estimate, not a measured allocation. Record actual memory/time before full
collection. Preserve OOM/timeout evidence and stop repeated failures; do not blindly
retry identical long cases. The requested long-context scope remains unqualified.
The owner's prospective round32 amendment changes validation frequency and coverage;
it does not certify capacity, erase failures or inherit old 2K qualification.

The short/2K full-oracle comparison and reviewed fixed-512-prompt-chunk adapter
are recorded in `preparation/MANAGER-HANDOFF.md` and `preparation/smoke/oracle-review.json`.
The adapter calls unchanged forward/cache semantics and is explicitly selected
for new numerical originals. It is not a fallback chosen after a failed case.
Its four-case comparison does not establish long-context fidelity; the complete
new independent numerical and semantic scope remains mandatory.

Before runtime-source trials, pin exact requests, manifest, separate answer keys,
template, generation/stopping settings, checkpoint and source. Freeze complete
original behavioral answers for all212 once from the unmodified selected seed,
plus independent numerical reference trajectories for fixed round32 through the
trusted reference selection. Retain
text, token IDs, finish reasons, counts, errors and provenance. The behavioral
reference selects unmodified MLX public execution, the independent numerical
oracle uses MPS, and the selected candidate/performance path uses MLX fusion.
Bind each role separately; do not call the fusion path the original oracle.
Never import old
real-QA originals or replace new originals with candidate answers. Incomplete
collection remains evidence; it cannot be labeled a complete baseline.

Report absolute task quality, engine fidelity and performance separately. Each
round reviews all32 candidate/reference pairs and rubric outputs completely.
Phase-level full212 candidate quality and behavioral-original comparison are a
separate report with all212 in the denominator, including failures, unsupported
lengths, truncation and unreviewed cases. Record reviewer, verdict, reason and
changed excerpts. Unchanged original factual errors remain capability failures,
not automatic optimization regressions. Unreviewed, uncertain or regressed meaning
blocks acceptance within its declared set. Do not claim each round has full212
numerical qualification or conceal incomplete phase-level evaluation.

The new trusted modules are `enginetailor.models.mlx.gate_agent_text` and
`enginetailor.models.mlx.gate_semantic_agent_text`. Their registration, negative
controls and source/evidence binding require independent review. Existing real-QA
gates do not qualify this scope. Teacher-forced top-1 agreement must remain at
least 98 percent overall, per language and per input-length bucket on the same
trusted trajectories. Report every case independently without requiring short
answers to be bit-exact or imposing a per-case 98-percent threshold.
Retain the corrupt-output negative control. All fixed32 numerical and semantic
cases must complete before round source admission. Unsupported, timeout or
incomplete round32 cases block acceptance. Phase212 evaluates full candidate
quality and behavioral comparison separately, not every-round numerical fidelity.

The approved performance subset is eight exact IDs listed in
`preparation/SCOPE-PROTOCOL.md`: short synthesis, 2K middle summary, 8K middle
memory and 32K middle semantic retrieval, each in Chinese and English. Six fixed
alternating AB/BA pairs produce twelve arms per draw. A source gain requires
all six paired aggregate ratios below one in both worker and independent draws.
Every case E2E median ratio and every defined per-length TTFT/TPOT median ratio
must be at most 1.03. Same-source A/A aggregate noise is at most 3 percent.
Enforce actual 16 GiB allocator limit. No positive effect-size floor applies;
five percent only labels a major WIN. No trimming, pooling, optional stopping,
favorable redraw or post-result case changes. Performance conclusions concern
these eight cases; full-212 timings are descriptive.

Use complete native-response timing with model load excluded. Freeze warmup,
tokenization, KV reset, phase handoff, complete materialization and EOS boundaries
in the trusted runner/gate before collection. Native timing is not HTTP or
complete-agent timing. Complete a read-only independent calibration before source
search. A failed calibration remains failed evidence and needs causal diagnosis.

## Search and engine design

Apply `enginetailor-engine-design`, `enginetailor-hillclimb`, the Metal KernelWiki
and applicable recipes. Record prospective plans before dispatch and reviews after
independent terminal events. Profile prefill, decode and handoff on this new workload.
Record local-subgraph, decoder-block and full decode-step graph execution separately.
Preserve casts, KV/history/offset semantics and state lifetime. For ownership,
schedule or graph changes compare two structurally different designs with measured
removable work, expected cost and falsifiers.

Reuse installed MLX/MLX-LM first. The new tuple's ecosystem intake admits bounded
reuse of installed pins, not upgrades or default source selection. SGLang remains
a separately recorded comparison candidate; old real-QA timings prove no advantage
here. Consult s01/s02 mechanisms and rejects. Reopen only with a changed precondition
and fresh measured headroom. Source trials live in dispatched `task/*` worktrees;
only independently verified eligible source enters the campaign lane. Three STOPs
require evidence-backed replan. Do not reset failures by renaming a hypothesis.

## Resource ownership and completion

All model loads, reference collection, correctness, benchmarks, profiles, services
and heavy accelerator compilation share
`/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`. Logical worker slots
0,1,2 share one physical M4. Never nest locks or remove another task's lease.
During timing pause sibling CPU tests, materialization, broad searches, hashing
and builds. Light reading/editing may overlap without contaminating measurements.
Preserve unrelated tracked/untracked work and other campaigns. Record process and
lease audit, outputs, raw timings, memory/thermal/background telemetry and costs.

Before cutoff reserve complete independent verification and final qualification
costs. Stop speculative work when they no longer fit. Finalize source search through
the supported lifecycle. Qualify the exact tip read-only, archive terminal tasks,
and promote/publish only after this amended scope passes. Keep final phase212
quality/behavioral evaluation separate from round32 numerical qualification, with
every unknown or failed case visible. Follow strict target delivery
and public hardware qualification. No remote push is authorized. If full scope
never qualifies, report incomplete scope and retain prior separate deliveries without
relabeling them. At hard deadline end model work and report unresolved coverage;
do not extend the stage or call incomplete search saturation.
