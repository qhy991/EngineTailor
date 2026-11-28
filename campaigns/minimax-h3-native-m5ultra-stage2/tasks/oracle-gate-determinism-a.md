---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 15
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: measurement
source_change_paths: ""
integration_policy: archive_only
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2 at production resolution, two-stage gate: screen m4-water-107 (1344x768x107 fl2va) x 3 pairs, guard the six 22-frame shots x 2 pairs, confirm p4-water-362 (1344x768x362 fl2va) x 1 pair; 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight at production resolution, one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner decisions 2026-11-28 (two-stage production gate): one admission trial runs m4-water-107 (s4-water at the production canvas 1344x768x107, frozen) x 3 pairs as the per-candidate screen, the six 22-frame shots of h3-cases.json x 2 pairs as a no-regression guard, then p4-water-362 (s4-water at production length 1344x768x362, frozen once by the owner) x 1 pair as the production-shape confirmation, sequentially with early stopping; every number is an increment over the incumbent lane tip", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric m4_generate_s = median of 3 paired pairs on m4-water-107, judged as an increment over the incumbent"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "m4-water-107", "role": "primary", "weight": 1.0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json milestone cell m4-water-107 (shot 4 at the production canvas, 107 frames; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 3 AB/BA/AB pairs, as an increment over the incumbent (median of pair changes): every pair below 0 and the median below -noise.m4 to continue; above +noise.m4 is REJECTED", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 107, "mode": "fl2va"} }, {"id": "s1-establish", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "p4-water-362", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json milestone cell p4-water-362 (shot 4 at production length; owner freeze pending)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 1 pair after the screen and guard pass, as an increment over the incumbent: below 0 confirms (ADMITTED); above +noise.p362 is REJECTED (production regression)", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 362, "mode": "fl2va"} }]}'
primary_metric: "m4_generate_s"
metric_direction: lower
benchmark_command: "python runs/oracle-gate-determinism-a/run_oracle.py --cells s2-conflict,m4-water-107 --out runs/oracle-gate-determinism-a/runs"
benchmark_repeats: 3
noise_budget: "not a latency task: the deliverable is oracle byte-determinism (2 fresh runs each on s2-conflict and m4-water-107, frames + PCM + every per-step dump), the oracle route check, frozen oracle/stock trajectories and the oracle cost ratio"
metric_level: L2
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-stage2-production-latency"
backlog_status: ELIGIBLE
floor_item: "0.5"
recipe_ids: "none"
direction_id: "oracle-gate-determinism"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "Read-only measurement (archive_only, verdict STOP, no judge request, no candidate). Decision anchor applied by the manager: the oracle-referenced gate proceeds to calibration (G2) only if the oracle route check passes (no int8 DiT GEMM or activation quantize under the oracle flags) and 2 fresh oracle runs are byte-identical in frames, PCM and every per-step dump on both s2-conflict and m4-water-107; otherwise the oracle is redefined or G stops. GATE is not applicable (no candidate)"
headroom_citation: "campaigns/minimax-h3-native-m5ultra/evidence/layer-t-calibration-a/worker-RESULT.md (against stock, faithful BF16 swaps 0.08-0.10 velocity rel-L2 vs a 2% harm at 0.06: no separation, because stock W8A8 is itself ~0.09 from BF16); campaigns/minimax-h3-native-m5ultra/evidence/p362-pricing-20261128.md (attention ~87% of p362: the lever the gate must admit)"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 150
---

# TASK oracle-gate-determinism-a: a deterministic BF16 oracle, its route check and frozen oracle references on s2 and m4

**Read-only measurement.** `change_class: measurement`, `integration_policy: archive_only`, flow `ralph_loop`.
- You commit nothing. Instrumentation is diagnostic patches and scripts under `runs/oracle-gate-determinism-a/`.
  Restore the vendored tree to the dispatch base before handoff.
- **Do not request any judge trial.**

**Done only when:**
1. the deliverables in §2 exist;
2. the oracle reference store and its manifest exist (§1 step 6);
3. `RESULT.md` exists **at the worktree root** (the handoff check reads it there), with valid front matter (`verdict: STOP`, `gate: FAIL`,
   `default_on: false`, `direction_id: oracle-gate-determinism`), and ends with `TASK-DONE oracle-gate-determinism-a`;
4. `git status --porcelain -- enginetailor/` is empty;
5. `python -m orchestrate.campaign.worker_handoff --slug oracle-gate-determinism-a` prints `HANDOFF READY`.

**Hard time box: 150 min.** Write RESULT by dispatch + 140 min. Mark anything missing as `not measured`.

## 0. Why (manager)

Stage 2 admits non-byte-identical kernels (int8 or flash attention) only through an **oracle-referenced gate**.
Owner decisions D4/D5 are in `campaigns/minimax-h3-native-m5ultra/OWNER-DECISION-20261128c-R1-and-delegations.md`.

Stage 1's Layer T failed because it measured candidates **against the stock path**
(`campaigns/minimax-h3-native-m5ultra/evidence/layer-t-calibration-a/worker-RESULT.md`):
- stock runs W8A8 int8 GEMMs, which sit ≈ 0.09 velocity rel-L2 away from their own BF16 fallbacks;
- so a more precise kernel looked as far off as a 2% harm.

The fix is a separate, more precise reference, the **oracle**:
- BF16 weights and activations for every DiT GEMM through the existing fallbacks `--use-slower-bf16-qkv`,
  `--use-slower-bf16-attention-output` and `--use-slower-bf16-mlp`;
- the existing BF16 attention.

Phase G2 then measures excess error = d(candidate, oracle) − d(stock, oracle). Before that, four facts are needed:
- the oracle must be **byte-deterministic** across fresh processes;
- it must **actually** take the BF16 routes (no silent int8 fallback);
- its per-step trajectory must be **frozen** as the teacher for M2;
- its **cost** must be known for G2's budget.

## 1. Method

**Worker-host facts from the previous task** (`campaigns/minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a/worker-RESULT.md` §7):
- `/bin/ps` cannot be executed in the worker confinement, so `runner.run_cell`'s escape guard fails before the
  model starts. Do not edit `runner.py`. In your driver script, before the first run, do
  `sys.path.insert(0, "/Users/infini-studio/Research/EngineTailor-internal/campaigns/minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a"); import ps_shim; ps_shim.install()`.
  This rebinds `runner._user_processes` to a read-only libproc enumerator.
- `runner`'s CLI `--cell` accepts only the six 22-frame cells. Call `runner.run_cell(...)` directly for
  `m4-water-107`.
- `MTLCommandBuffer.GPUStartTime/GPUEndTime` read 0 on this device. Time from `--profile` stage walls.
- `python -m enginetailor.smoke` fails in this venv (no torch; pre-existing). The lane smoke
  `python -m enginetailor.models.minimax_h3.smoke` is the one that must pass.


Read stage 1's Layer T RESULT §1. Its diagnostic patch `runs/layer-t-calibration-a/evidence/diag-tf.patch` (in
`h3_dit.c` only) has the knobs you need:
- `H3_DIAG_TF_DUMP=<dir>` writes per step k: `in-<k>.{v,a}` (latents before the forward) and `out-<k>.{v,a}`
  (velocity), as raw f32;
- `H3_DIAG_TF_LOAD=<dir>` teacher-forces from such a dump;
- `H3_DIAG_TF_PERTURB` is not needed here.

It requires `H3_CPU_SAMPLER=1`. Stage 1 showed that the CPU sampler runs the same `encode_forward` and is byte-exact
against the frozen capture. The seed's vendored tree equals stage 1's base (`fa12c653`), so the patch should apply.
If it does not, port it.

The oracle flag set is **O = `--use-slower-bf16-qkv --use-slower-bf16-attention-output --use-slower-bf16-mlp`**.
If reading `h3.c` / `h3_dit.c` / `h3_gpu.m` shows another flag is needed so that no int8 GEMM or int8 activation
quantize runs in the DiT, add it and say why. Do not add schedule knobs.

1. **Build** one diagnostic build: `python -m enginetailor.models.minimax_h3.build --out runs/oracle-gate-determinism-a/build-diag`
   with diag-tf applied. One `--enginetailor-prepare` prepared set.
2. **Route check** (s2, one run).
   - Also apply stage 1's census patch (`runs/kernel-census-a/evidence/census.patch`) for this one run, or use a
     separate census build.
   - List the kernel names of one denoise step under O.
   - Pass condition: no `*int8*` GEMM or int8-quantize kernel in the DiT step, and the BF16 GEMM/MPSGraph routes are
     present.
   - Report the step's kernel list and the step ms.
   - If O leaves an int8 path in place, that is a finding. Report exactly which call site, and use the strongest
     oracle the flags allow.
3. **Determinism** (through `runner.run_cell(..., extra_flags=O, env_overrides={"H3_CPU_SAMPLER": "1", "H3_DIAG_TF_DUMP": "<abs dir>"})`):
   - `s2-conflict` × 2 fresh oracle runs;
   - `m4-water-107` × 2 fresh oracle runs (≈ 10–11 min each).

   Compare every frame, the PCM and **every per-step dump file**, byte for byte.
4. **Stock trajectories.** One stock run each of `s2-conflict` and `m4-water-107`, with the same env (`H3_CPU_SAMPLER=1`
   + dump) and no flags.
   - Frames and PCM must equal the frozen capture (`runner` reports it).
   - These dumps are the d(stock, oracle) baseline for G2.
5. **Distances** (Python/numpy is fine).
   - Per step k, both modalities: rel-L2 and cosine of stock vs oracle, on the latent `in-k` (free-running drift)
     and on the velocity `out-k`.
   - Frame-level PSNR of stock vs oracle: all frames; report min, median and the first/middle/last frame.
6. **Oracle reference store.**
   - Copy each cell's oracle frames, PCM/MP4 and all dumps from run 1 into
     `~/Research/minimax-h3-oracle/v1/<cell>/`, and the stock dumps into `~/Research/minimax-h3-oracle/v1/stock/<cell>/`.
   - Then make it read-only (`chmod -R a-w`).
   - Write `runs/oracle-gate-determinism-a/oracle-manifest.json` with:
     - every file's relative path, bytes and sha256;
     - the build's `binary_sha256` and source digest, and the diag patch sha256;
     - the exact flags and env;
     - the cell ids, and the frozen-capture digests for the stock runs.
   - The p362 reference is **not** in this task (the owner freeze is pending); the manager schedules it later.
7. **Cost.** Process wall and denoise stage time of the oracle vs stock, at s2 and m4 (from these runs), plus the
   oracle's peak footprint.

## 2. Deliverables (RESULT, answer first)

1. Answer table:
   - route check pass/fail (int8 kernels left under O);
   - determinism (s2, m4): identical or not;
   - oracle cost ratio at m4;
   - the stock-vs-oracle distance summary (velocity rel-L2 max and median over steps; frame PSNR median).
2. The step kernel list under O versus stock (names, counts, ms).
3. Determinism evidence: digests of frames and PCM, and the dump file count and identity.
4. Per-step distance table (k = 0..19): latent and velocity rel-L2/cosine, video and audio, for s2 and m4.
5. The manifest path, store size and sha256 of the manifest.
6. Anything that would weaken the oracle as a reference for an int8- or flash-attention candidate. The D5 reopen
   trigger: "the oracle's own BF16-attention error is comparable to candidate deltas". Say what an op-level FP32
   attention check (G2's M4) needs to dump.

## 3. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`, `vendor/h3c/Makefile`,
    `vendor/h3c/tests/`;
  - `orchestrate/minimax_h3_judge.py`, the judge config, the reference store under
    `~/.config/enginetailor/minimax-h3-baselines/`.
- Restore `vendor/h3c` to the dispatch base before handoff.
- **GPU lock.** Run the model only through `runner.py`. Footprint ≤ 84 GB. Never run beside another model process.
- No schedule knobs (`--layers`, `--reuse`, `--core-reuse`, `--token-reduction`).
- Diagnostic stderr: one `h3 diag:` line per process. Never print error, failed, cannot, fatal or abort.
- No package installs. Do not push remote refs. No sudo. Never print credentials.
- Delete the prepared set and the per-run frame directories under `runs/` at the end. The store copy is the kept
  evidence.

## 4. Skills

Load and cite:
- `skills/enginetailor-acceptance/SKILL.md`, especially the continuous-output relerr and miscalibrated-bar sections;
- `skills/enginetailor-measurement-design/SKILL.md`, with `references/metal.md`;
- `skills/metal-profile-report/SKILL.md`;
- the Metal KernelWiki: `$ENGINETAILOR_METAL_KERNELWIKI/mwiki query 'MPSGraph bf16 determinism' --limit 5`.
  Cite the page ids.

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
