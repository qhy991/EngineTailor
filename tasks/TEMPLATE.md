---
task_contract_version: 2
change_class: candidate                     # candidate | measurement | protected_infrastructure
source_change_paths: "enginetailor/ops/{{OP}}.py,tests/test_{{OP}}.py"
integration_policy: automated               # automated | archive_only | owner_review
model: "{{MODEL}}"
hardware: "{{HARDWARE}}"
accelerator_count: 1                    # physical accelerators leased atomically
workload: "{{WORKLOAD}}"
primary_metric: "{{PRIMARY}}"
metric_direction: "{{DIRECTION}}"           # lower | higher
benchmark_command: "scripts/tip_board.sh --level L1 --cell {{CELL}} --dtype {{DTYPE}}"
benchmark_repeats: 5
guardrail_command: "scripts/tip_board.sh --level L2 --cell {{CELL}} --dtype {{DTYPE}} --gate"
noise_budget: "{{NOISE}}"
metric_level: L2
cell: "{{CELL}}"
campaign_phase: {{PHASE}}             # must equal campaign_state current phase
campaign_cell_status: OPEN            # dispatch is legal only for OPEN cells
backlog_id: {{BACKLOG_ID}}
backlog_status: ELIGIBLE               # dispatch is legal only for ELIGIBLE items
floor_item: "{{FLOOR_ITEM}}"           # exact current checklist id, e.g. 1.3 or 4.1
recipe_ids: "{{RECIPE_IDS}}"           # comma-separated existing recipes/INDEX.md ids
direction_id: "{{DIRECTION_ID}}"       # registered via campaign cli set-direction
direction_policy_version: 1            # new campaigns: direction outcome + coverage gate
lifecycle_policy_version: 1            # base -> campaign target lane -> strict target
target_id: "{{TARGET_ID}}"              # must equal campaign_state target_identity.id
ecosystem_policy_version: 1            # generic pre-campaign discovery/review gate
optimization_intake_path: "{{OPTIMIZATION_INTAKE_PATH}}"
optimization_intake_sha256: "{{OPTIMIZATION_INTAKE_SHA256}}"
ecosystem_candidate_ids: "{{ECOSYSTEM_CANDIDATE_IDS}}" # admitted ids used here, or none
win_bar: {{WIN_BAR}}                   # explicit acceptance rule: stable paired
                                       # positive-gain anchor for ENABLE, or a
                                       # numeric/external SLA for major WIN
                                       # No minimum gain % for ENABLE; require
                                       # predeclared stability + independent pairs
headroom_citation: {{HEADROOM}}
budget_limit: {{BUDGET}}
gate_module: {{GATE_MODULE}}          # e.g. enginetailor.gate, enginetailor.gate_qwen35
gate_command: "{{GATE_COMMAND}}"      # exact acceptance command; include fp8 env/attr
precision: {{PRECISION}}              # bf16 | fp8
fp8_baseline_attr: {{FP8_ATTR}}       # required for fp8 dual gate; blank for bf16
---

# TASK: Optimize {{MODEL}} on {{HARDWARE}} for {{WORKLOAD_NAME}}

Fill the {{placeholders}} and dispatch it through its target campaign. The
orchestrator pins the exact campaign commit, writes `TASK.md` into the task
worktree, and hands it to a worker subagent. Keep the method open; pin the
target hard.

## 1. Target (the task spec — fixed; do not change)
- Model:     {{MODEL}}            e.g. Qwen/Qwen3-4B (bf16, weights cached locally)
- Hardware:  {{HARDWARE}}         e.g. 1x NVIDIA B200
- Workload:  {{WORKLOAD}}         e.g. batch=1 chat, prompt ~64-256 tok, gen ~256 tok;
                                  prefill:decode ~= 1:8  ->  decode latency dominates.
- Success metric:  {{METRIC}}     e.g. graph-path decode ms/token (single sequence).
- Goal:      {{GOAL}}             e.g. ship a correctness-clean stable paired gain vs
                                  the immutable dispatch baseline, with the exact
                                  noise/pairing/directional rule stated in `win_bar`;
                                  optionally label a larger numeric/SLA result as WIN.
                                  (A4: the acceptance rule must be falsifiable — no
                                  open-ended "improve". `>=5%` is not an integration
                                  minimum.)
- Headroom:  {{HEADROOM}}         REQUIRED (EXPERIMENT §5c A4): the measured recoverable
                                  share this task attacks + its source, e.g. "gate_up
                                  1.58x ideal (runs/profile/<slug>/, measured:b200 peaks)".
                                  No calibrated citation -> do not dispatch.
- Budget:    {{BUDGET}}           REQUIRED (A4): e.g. one worker session, <=6h wall,
                                  <=5 candidates. Bar missed within budget -> record
                                  STOP in RESULT.md and finish; do NOT self-extend or
                                  pivot to a new goal — new levers go to BACKLOG.md.
- Out of scope: {{OUT_OF_SCOPE}}  e.g. throughput/batching, other models, training.

## 1b. Metric block (REQUIRED — the e2e ladder, `docs/METRIC-CONTRACT.md`)
The front matter is the machine source of truth for the campaign cell, exact
L1/L2 commands, metric direction, repeats, and noise budget. Do not restate a
different command in prose. `orchestrate/spawn.sh` validates it before creating
a worktree and writes `.task-contract.json`; the worker reads that file first.
`source_change_paths` is an exact comma-separated list, not a glob. Ordinary
campaign dispatch rejects protected benchmark/profile/judge paths before
leasing an accelerator; those require a separate Owner-review workflow.
The RESULT must echo the same `cell` / `metric_level`.

The optimization-intake fields are runtime-neutral. They must match the intake
registered on the campaign, and `ecosystem_candidate_ids` may name only
admitted trial candidates. Use `none` for a baseline/measurement task or when
the recorded search was offline/no-match/all-rejected; never omit the search.

- L1 = primary only; L2 = primary + guardrails + gate; L3 = full board (owner/phase-switch).
- **Accuracy (fp8 default-ON):** keep global top-1 ≥98% AND run the tip-relative
  diagnostic `ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.tip_agree --vs-tip --unset ENGINETAILOR_PREFILL_GEMM`
  (candidate stage-1 ≥ tip's). Neither replaces `python -m enginetailor.gate`.

## 1c. Phase and fusion hypothesis (fill for this experiment)

Use `skills/enginetailor-engine-design/SKILL.md`. Name the affected phase and
batch/query/KV shapes, measured bottleneck, selected implementation and expected
effect at the registered boundary. For autoregressive targets, distinguish
prefill, decode and their handoff; other targets name their actual stages.
For fusion, identify the producer/consumer region, work removed, added resource
and synchronization costs, relevant alternatives and falsifier. Cite the
prospective plan/evidence; keep estimates separate from measured results.
Explain which diagnostics test the mechanism and how the compiled contract
checks the full workload and applicable phase guardrails. No fusion proposal
is required when a different measured lever is selected.

## 2. Ground rules (non-negotiable)
- Work ONLY in this worktree. Never change the reference oracle (the reference
  path in model.py), harness.py, or the bench_*/profile tools — they are the judges.
- REUSE BEFORE YOU BUILD. Prefer wiring in an existing implementation (torch sdpa,
  FlashInfer, sgl-kernel, Triton, whole paths) over writing a kernel. Custom code
  must be justified by a measured gap.
- Every change passes the **teacher-forced top-1 agreement gate** (≥98%) before you
  claim any win. `python -m enginetailor.bench_graph` — it drives both the reference
  and your change on the SAME trajectory and compares per-step argmax, so a faithful
  fused kernel's rare 1-ULP flip is one isolated step, not a cascade. (Free-running
  token-identity is the WRONG bar — it fails even the correct engine over a long
  decode. Use `--strict` only for algebraically-identical changes like weight fusion.)
  Faster-but-wrong = a FAILED task. If verify says FAIL, debug it. Keep diffs surgical.

## 3. Infrastructure you must use (the judges)
- Structural floor:     python -m enginetailor.smoke    (CPU, seconds — run first and after every edit)
- Find the bottleneck:  python -m enginetailor.profile
  (then `python -m enginetailor.profile_ops`; nsys/ncu per `skills/enginetailor-profiling/SKILL.md`)
- Prefer reuse:         FlashInfer / sgl-kernel / torch backends before custom CUDA
- Vendor deepen OK:     patch DeepGEMM / FlashInfer / sgl JIT headers when APIs
  leave headroom — **only** under `vendor/` (or a documented editable pin);
  never mutate stock `site-packages`. Pin package version + path (+ vendor hash)
  in RESULT. See `docs/library-source-fusion.md` + floor G12.
- Env is pinned:        do **not** `pip install` / upgrade tip packages in-session.
  If imports fail, STOP and escalate. Phase 0 must have run
  `python scripts/probe_vendor_env.py --require` (attach or cite the report).
- HTTP serve tasks:     after the pinned accuracy checker, run
  `python scripts/probe_serve_path.py --url <server-url>
  --expect batched_graph_decode`. It sends an unfamiliar prompt and requires
  real graph request/replay counters to rise while eager decode stays unused.
- ACCEPTANCE GATE:      {{GATE_COMMAND}}   (must print GATE PASS —
  one command, one model load: teacher-forced top-1 ≥98% + "Paris" probe +
  batched/prefix regression + the metric as a median of 5 timing repeats)
- Debugging a red stage: the standalone judges (bench_graph / run_qwen3 / tour)
  isolate it; they are NOT a substitute for the gate.
- FIRST record the `main` baseline for {{METRIC}} with the gate, before any change.

## 4. The loop (repeat per candidate)
1. Reuse: wire in ONE candidate implementation.
2. Measure: bench vs baseline.
3. Verify: run the front matter `gate_command` → GATE PASS.
4. Keep or discard — log the number either way (including rejects).
5. Stop when the metric is hit, OR you've shown the path is at the roofline,
   OR the Budget is exhausted (then record STOP — new levers go to BACKLOG.md
   via your RESULT.md, not into an extended run).

## 5. Option space (reuse-first menu — edit for this target)
{{CANDIDATES — list implementations to try, cheapest -> hardest. For each: first
check the library is importable here; if not, note it and move on.}}

## 6. Report (write to RESULT.md)
- Target metric + measured `main` baseline.
- Each candidate: implementation, gate verdict (top-1 % / PASS-FAIL),
  before->after numbers — INCLUDE the rejects.
- Phase/fusion outcome: compare the predicted removable work with measured
  phase, handoff and full-workload results; explain added costs and unresolved
  attribution. Local improvement alone does not establish source admission.
- Winner: what shipped, which files, final number + speedup.
- Roofline note: near the hardware limit now, or is there more?
- The gate's environment manifest block (python/torch/cuda/GPU), pasted.
- Cost: wall-clock (`.task-started` -> now, UTC), candidates tried, gate runs.
- Recipes: ids consulted (held / didn't hold on this target); drafts written
  (or "none — no generalizable lesson").
- RESULT front matter must map every task `recipe_ids` entry in
  `recipe_outcomes`, using `id=HELD`, `id=DID_NOT_HOLD`, or
  `id=NOT_APPLICABLE` separated by semicolons. Handoff fails closed on a
  missing, extra, or unclassified recipe.
- RESULT front matter must also bind the conclusion to `direction_id` with
  `direction_outcome`, `direction_reason_code`, a concrete reason, and existing
  `direction_evidence`. For a novel manager-generated direction,
  `recipe_ids: none` is legal only when the registered direction carries a
  falsifiable hypothesis, falsifier, and headroom citation.
- Measured numbers only. No estimates.

## 7. Finish (completion protocol — the orchestrator polls for this)
When this bounded direction task is done (metric hit, falsifier triggered,
roofline shown, or task budget exhausted):
1. Commit your changes on this branch.
2. Write the full report from section 6 to `RESULT.md` in this directory.
3. Print, on its own line:  `TASK-DONE {{SLUG}}`

## 8. Environment
- {{HARDWARE}}, CUDA on. torch/safetensors/tokenizers installed. Weights cached.
- Anything loading the model = ~1-3 min/run. Run in FOREGROUND and WAIT.
- Run all commands from this repo root; the module is `enginetailor`.
