---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: measurement
source_change_paths: ""
integration_policy: archive_only
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "none: read-only Metal System Trace timeline under the accelerator lock; no judge request (exact-tip admission: native-final-qualification-s2d)"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "none"
direction_id: "native-stage2-timeline"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Read-only diagnostic (archive_only, verdict STOP): GATE PASS = an ADMITTED full-tier native judge trial on the exact integration tip e02a1307ba8f5c3a05f3eb4457152f2e6608d42a (judge admission: semantic PASS, 0 garbled, every cell TTFT <= 2% above the oMLX MTP-off baseline, suite gain > 3%, i.e. suite < 682.67 s) restated by gate_native_judge; deliverable = per-phase Metal timeline and roofline gap"
headroom_citation: "owner request (relayed 2026-11-25T03:31Z and again ~04:50Z: gap to roofline, decide whether to keep optimising); tip e02a1307 tree == 9207350d, judge trial 36 ADMITTED 431.88 s; evidence/s2u4-salvage/r0/price-verify.json (12.8 ms of 32.8 ms e100k verify unattributed); evidence/XRTRACE-VERIFICATION-manager-20261125.md"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 90
---

# TASK native-stage2-timeline-a: read-only Metal timeline of the Stage-2 tip (owner request)

**Read-only measurement** (`change_class: measurement`, `integration_policy: archive_only`).
- You write no source and make no commit.
- You do not submit a judge request: the tip's admission is recorded by `native-final-qualification-s2d` (exact tip) before this task. If that trial is not ADMITTED, the gate line is FAIL; write it as printed. The timeline deliverable does not depend on it.
- Flow: `ralph_loop`.

**This task is done only when all three hold:**
1. `RESULT.md` exists with valid front matter;
2. `RESULT.md` ends with `TASK-DONE native-stage2-timeline-a`;
3. `python -m orchestrate.campaign.worker_handoff --slug native-stage2-timeline-a` prints `HANDOFF READY`.

**Hard time box:** 90 min wall. Write RESULT by dispatch + 80 min at the latest, with whatever has been measured. If time runs short, the roofline table and the owner answer come before the confirm/correct table.

## 0. What to measure, and why

**This is a decision deliverable.** The owner asked for it directly, to see **the gap to roofline** per phase and decide
**whether to keep optimizing** this lane. The RESULT must answer that question with numbers and stated uncertainty.

Every Stage-2 attribution so far is in-process: forced-eval
walls, replays, and one-command-buffer encode-vs-wait timing. None has a Metal timeline check. Confirm or correct these
numbers:

| claim | source | value |
|---|---|---|
| The MTP verify cycle is GPU-paced | `campaigns/inkling2-native-m5ultra/evidence/s2u6-salvage/price-tail.json` | e1k: host encode ≈ 9 ms vs GPU ≈ 20 ms per verify |
| Unattributed in-chain time inside the e100k verify | `campaigns/inkling2-native-m5ultra/evidence/s2u4-salvage/r0/price-verify.json` | ≈ 12.8 ms of ≈ 32.8 ms (before units 6-8) |
| GPU cost per removed glue launch | `s2u6-salvage/worker-RESULT.md` | ≈ 1.2 µs |
| e100k prefill chunk (S ≈ 98k) | `campaigns/inkling2-native-m5ultra/evidence/s2u7b-salvage/worker-RESULT.md` | GPU-paced, ≈ 590 ms of GPU per chunk after the glue kernels |

## 1. Tooling (verified on this host; `campaigns/inkling2-native-m5ultra/evidence/XRTRACE-VERIFICATION-manager-20261125.md`)

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer   # required: system xcode-select is CommandLineTools
T="/Applications/Xcode.app/Contents/Applications/Instruments.app/Contents/Packages/GPU.instrdst/Contents/Templates/Metal System Trace.tracetemplate"
xctrace record --template "$T" --time-limit <N>s --output <path>.trace --attach <pid>
xctrace export --input <path>.trace --toc
xctrace export --input <path>.trace --xpath '/trace-toc/run/data/table[@schema="<schema>"]'
```

Load `skills/metal-profile-report/SKILL.md` (bounded CLI collection, explicit-schema export, M5 notes) and
`skills/enginetailor-profiling/SKILL.md`, and follow them.

## 2. Protocol

1. **One model process, under the accelerator lock.** Use `python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- <script>`
   with the engine interpreter: oMLX app CPython 3.11 + MLX 0.32.4 via `PYTHONHOME` / `PYTHONPATH`, as in previous tasks. It
   runs the tip's default path with **MTP on**.
   - The script loads the model and does an untimed warm-up.
   - It then prints its pid and waits for a trigger file before each measured phase:
     - (a) e1k request: decode ≈ 256 tokens;
     - (b) e100k request: prefill (not traced), then decode ≈ 128 tokens traced;
     - (c) one e100k prefill chunk at S ≈ 98k (traced).
   - Prompts come from `enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json`.
   - You attach `xctrace record --attach <pid>` (with `DEVELOPER_DIR` set) just before touching each trigger, with a time
     limit covering the phase.
   - Also run each phase once untraced, in the same process, to measure **trace overhead** (wall with vs without capture).
2. **Export and analyze.** Write explicit-schema exports and a summary JSON. Per phase:
   - GPU busy fraction of wall;
   - command buffers and encoders per verify cycle or decode step;
   - GPU time by kernel name, grouped into experts (`gather_qmm` / qmv / dedup kernel), dense gemv copies, attention (2-pass
     SDPA copy / NAX prefill kernel), fused glue custom kernels, remaining MLX elementwise/reduction kernels, draft, lm_head;
   - host gaps between command buffers.
3. **Compare** with the table in section 0: confirmed / corrected / not measurable, with the numbers. **Highest-value missing
   number:** the unattributed ≈ 12.8 ms of the ≈ 32.8 ms e100k verify (`s2u4-salvage/r0/price-verify.json`, before units
   6-8). Re-measure the e100k verify on this tip and attribute that residue by kernel or by host gap.
4. **Roofline.** In the same process, untraced, before the phases:
   - Measure **achievable memory bandwidth**: a large MLX bf16 copy and a sum reduction, ≥ 4 GB each, best of 5. Also
     measure **achievable matmul throughput** for one prefill-shaped `gather_qmm` / q4 matmul and one bf16 matmul.
   - Compute the **bytes a decode step and a verify cycle must move**: active expert weights + dense weights + lm_head + the
     KV / conv state read at e1k and e100k, from the loaded model's shapes and dtypes. Also compute the **FLOPs of one e100k
     prefill chunk**.
   - Floors:
     - decode step and verify cycle: floor = bytes / achievable bandwidth;
     - prefill chunk: floor = max(FLOPs / achievable matmul throughput, bytes / bandwidth).
   - Report the **gap = measured GPU time / floor**, and wall / floor, per phase. State the uncertainty, e.g. which bytes are
     assumed resident or reused.
5. **Evidence.** Traces are large (≈ 150 MB):
   - keep them **outside the worktree**, at `/Users/infini-studio/Research/inkling2-native-external-evidence/native-stage2-timeline-a/`;
   - put a sha256 + byte-size manifest under `runs/native-stage2-timeline-a/`;
   - keep every file under `runs/**` ≤ 50 MiB;
   - export summaries as JSON / CSV.

## 3. Boundaries

- Read-only:
  - no tracked-file edits and no commits (the handoff checks that the source tree equals the dispatch base);
  - no judge requests;
  - no installs, no sudo (do **not** run `xcode-select -s`; use `DEVELOPER_DIR`), no pushes. Never print credentials.
- One model process at a time, under the lock. Footprint ≤ 84 GB, swap growth ≤ 2 GB. Release the lock before writing RESULT.

## 4. RESULT.md

```bash
python3 -c "import sys; sys.path.insert(0,'.'); from orchestrate.campaign.collect import parse_front_matter as p; d=p(open('RESULT.md').read()); [print(k, '=', d.get(k)) for k in ('slug','verdict','gate','recipe_outcomes','direction_id','direction_outcome','direction_reason_code')]; assert all(d.get(k) for k in ('slug','verdict','direction_outcome')), 'FRONT MATTER BROKEN'"
```

**Front matter:**
- `slug: native-stage2-timeline-a`
- `verdict: STOP` (read-only diagnostic)
- `gate:`
  - Run `PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .`.
  - Write `PASS` if it prints GATE PASS: the qualification trial covers this exact commit. Otherwise `FAIL`.
- `default_on: false`, `win_bar_met: false`, `strategic_merge: false`, `regressions: none`
- `metric_name: suite_request_latency_s`, `metric_direction: lower`, `metric_level: L2`
- `recipe_outcomes: none`
- `direction_id: native-stage2-timeline`, `direction_outcome: TESTED_STOP`, `direction_reason_code: MEASURED_STOP`
- `direction_reason:` one sentence with the main finding
- `direction_evidence: RESULT.md,runs/native-stage2-timeline-a/timeline-summary.json`
- `summary:` one line

**Body:**
- the per-phase timeline table;
- the confirm / correct table vs section 0;
- trace overhead;
- **the roofline table:** phase | measured wall | measured GPU | floor | GPU/floor | wall/floor | assumptions;
- **the three largest GPU-time classes still open**, with ms per cycle or chunk. This is the input to the successor plan.
- **a one-paragraph answer to the owner's question:** where the remaining gap to roofline is (host, GPU kernel efficiency,
  or bytes), and whether further optimization of this lane is likely worth it, with a priced upper bound on the remaining
  suite gain.

**Then:** append `TASK-DONE native-stage2-timeline-a` as the last line and run
`python -m orchestrate.campaign.worker_handoff --slug native-stage2-timeline-a`.

<!-- WORKER_ADDENDUM -->

<!-- Appended to every campaign TASK.md by dispatch.py. Worker-facing. -->
## Campaign addendum — verdict contract, vendor rights, RESULT front-matter

You are a worker in a bounded campaign. A deterministic supervisor collects
your `RESULT.md` and performs the task's independent verification. The compiled
contract's `integration_policy` controls source admission: an `archive_only`
task cannot promote source, and `owner_review` does not grant automatic merging.
An eligible automated result enters the campaign integration lane; final
qualification and promotion to `main` are separate. Make your RESULT
machine-collectable.

Read `.task-contract.json` before this prose. Its exact target, benchmark,
metric direction/repeats, budget, and gate are the dispatch-time authority.
When it contains `optimization_intake`, its `selected_candidate_ids` are the
only pre-reviewed third-party candidates granted to this task. Admission means
"measure this bounded trial," not "use by default." Do not silently add a new
network-discovered dependency; report it for the manager's next focused
snapshot/intake revision.

### Current evidence and handoff

At each turn, reconcile the task's pinned inputs and dated amendments with the
latest trusted request/terminal receipts before acting on a prior handoff.
Follow `docs/AGENT-OPTIMIZATION.md#current-state-and-handoff` from the repository root:
keep measured facts, inferred causes, conditional forecasts and unknowns
distinct. Report coverage by exact candidate commit and workload case; do not
combine another commit's best size or shape result into this candidate's record.
Record the next decision and missing evidence without authorizing a new request
or overwriting historical outcomes. A handoff summary is a reading aid, not
the authority for request completion, remaining budget or source qualification.

### Skills and knowledge libraries

Before choosing a lever, open the repository skills that fit this task, and
query the knowledge library for this task's backend. `AGENTS.md` lists both
under "Knowledge sources every optimization agent uses". Use only the rows for
the backend this task targets, which its contract's `execution_platform` or
the `hardware` in `TASK.md` names. A skill name in your session listing is not
a reading. Wiki pages and recipes are hypotheses for this target, never
acceptance. List the skills, recipe ids and wiki page ids you used in
RESULT.md. Report a missing skill or library checkout as a missing capability.

### Machine-enforced delivery boundary

- Commit worker-owned source, tests, recipes, and reproducible vendored code.
- Keep root `RESULT.md` and all `runs/**` evidence present but
  **untracked/ignored**. Never use `git add -f` on them. The orchestrator
  archives both after independent verification.
- For a local CUDA allocator, use only the dispatch-owned `CUDA_VISIBLE_DEVICES`
  recorded in `.gpu-lease`. Do not probe for a “better” GPU or override it.
- On a broker-managed campaign, the worker shell is CPU-shielded at `-1`.
  Use `python -m orchestrate.campaign.broker --mode shared|exclusive
  --label <slug>-<phase> -- <exact command>` for every model load, CUDA gate,
  benchmark or profiler. Use `exclusive` for timing/profile; record each
  `gpuq-*` job id and terminal state. Only `gpu-run` grants device visibility.
  The `.gpu-lease` value `-1` is the CPU shield, not a GPU allocation.
  The broker wrapper forwards the pinned model path and the activated Python
  `PATH` explicitly. For task-local candidate flags, put `env KEY=VALUE`
  after the wrapper's `--`, inside the broker child command.
- After preparing the contract's required source/evidence state and final RESULT
  marker, run
  `python -m orchestrate.campaign.worker_handoff --slug <this-slug>`. Do not
  print completion in the TUI until it reports `HANDOFF READY`. Candidate tasks
  commit their source; read-only measurement tasks retain their dispatch HEAD.

### Verdict classes (put one in RESULT front-matter)

When `ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=1`, every terminal candidate must
also retain an original-versus-candidate output review. After committing the
candidate, run the trusted semantic comparison entry documented in
`docs/reproduction/MAC-SEMANTIC-COMPARE.md`, using
`ENGINETAILOR_SEMANTIC_BASELINE` as the frozen original,
`ENGINETAILOR_SEMANTIC_BASELINE_VARIANT` (default `public`) as its variant,
and `ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT` as the candidate variant. Store
evidence under `runs/<slug>/semantic/`. Read every answer pair and complete the
generated `review.json`: unchanged factual mistakes in the original are not
optimization regressions; changes in meaning, dropped material, new nonsense
or truncation require explanation and fail unless resolved. An uncertain pair
blocks acceptance. Quote differences and your reasoning in RESULT.md. Rerun
after any further source commit; stale evidence is rejected. The supervisor
checks the evidence binding and review completion before the unchanged numeric
gate; the review is the agent's judgment, not an independent semantic oracle.

- **WIN** — measured e2e clears the win bar on the default path. Requires a
  same-session paired A/B and `GATE PASS`. Set `default_on: true`,
  `win_bar_met: true`.
- **ENABLE** — either (a) a task-qualified stable paired positive E2E gain that
  misses the optional major-WIN bar, or (b) durable substrate (op-fusion
  scaffolding, an env-gated fuse, a vendor hook that unblocks a later role).
  Both require `GATE PASS`, smoke PASS, no oracle edits, no regression beyond
  noise, `strategic_merge: true`, and one sentence explaining the integration
  value. For (a), preserve every paired sample and apply the TASK's prospective
  stability rule; the path may be default-ON with explicit rollback. For (b),
  prefer a default-OFF kill switch and name its concrete consumer.
- **STOP** — the bounded task did not meet its acceptance rule. Distinguish a
  falsified mechanism from an inconclusive measurement or implementation block,
  and say what evidence would reopen it. Preserve the exact diff and evidence
  for archival. Routine rejects do not become permanent runtime variants.
- **FAIL** — gate/smoke/guard red. Do not claim a merge.

### Vendor / dependency source edits are ALLOWED and encouraged

If measurement shows the installed binary/API leaves headroom or blocks a
correct fuse, a task may allow patches to **DeepGEMM / FlashInfer / sgl-kernel /
Triton** and similar tip-path libraries. This addendum does not expand the
compiled `source_change_paths` allowlist. Report a needed out-of-scope edit for
a subsequent bounded task. Within the allowed paths, prefer a vendored/editable
pin under repo control so the merge is reproducible.
**Record the exact package + commit/hash in RESULT.** Upstream PR is optional.
The enginetailor **oracle / gate / harness** semantics remain protected, together
with every other path and input frozen by the task.

**Do not** `pip install` / upgrade tip packages in-session — the shared env is
pinned in Phase 0 (`python scripts/probe_vendor_env.py --require`). Missing
imports → STOP and escalate. Never mutate stock `site-packages`; deepen under
`vendor/` (see `docs/library-source-fusion.md`).

This also applies to a shared portable `ENGINETAILOR_VENV`: no worker may install,
uninstall, or upgrade even a small runtime dependency. Environment repair is a
single-owner Phase-0 action performed before parallel dispatch; after that the
manager re-freezes the package inventory and workers only consume it.

### Required RESULT.md front-matter (collected by the supervisor)

```
---
slug: <this-slug>
verdict: WIN | ENABLE | STOP | FAIL
gate: PASS | FAIL | n/a
default_on: true | false          # did you change the tip default path?
win_bar_met: true | false         # WIN only: measured bar cleared?
strategic_merge: true | false     # ENABLE only: durable substrate?
regressions: none                 # or a short description if any guardrail moved
metric_name: pp8k_ms              # the one headline metric you moved (optional)
metric_before: 52.95
metric_after: 51.40
metric_direction: lower            # lower latency | higher throughput
sla_target:                         # numeric absolute target, if TASK uses an SLA
metric_level: L2                    # default-ON WIN requires L2 or L3
cell: 2
gate_module: enginetailor.models.qwen3.gate              # copy the model-specific TASK authority
precision: bf16                     # fp8 requires fp8_baseline_attr below
fp8_baseline_attr:
recipe_outcomes: recipe-a=HELD;recipe-b=DID_NOT_HOLD
direction_id: native-gqa-attention
direction_outcome: TESTED_WIN | TESTED_STOP | TESTED_FAIL | PARKED | BLOCKED
direction_reason_code: MEASURED_WIN | MEASURED_STOP | CORRECTNESS_FAIL | IMPLEMENTATION_BLOCKED
direction_reason: one falsifiable, target-specific conclusion
direction_evidence: RESULT.md,runs/<slug>/paired-ab.json
direction_reopen_trigger:                 # required for PARKED/BLOCKED
summary: one-line observed outcome (no next-candidate recommendation)
---
```

Then the usual body: evidence (top kernels / wall share), hypothesis, the
paired A/B numbers, the concrete recommendation each consulted recipe changed,
and the `VERDICT` docstring for every variant. `recipe_outcomes` must classify
every id in TASK `recipe_ids` exactly once as `HELD`, `DID_NOT_HOLD`, or
`NOT_APPLICABLE`; worker handoff and the supervisor both enforce this before
verification. Finish with `TASK-DONE <slug>` as the exact final non-empty line
in `RESULT.md`.

The direction fields are mandatory when `.task-contract.json` declares
`direction_policy_version: 1`. They bind your conclusion to the exact
dispatch-time direction snapshot. A worker may report newly discovered ideas
in the body, but must not self-dispatch them; the manager decides whether to
register them as new autonomous directions.
