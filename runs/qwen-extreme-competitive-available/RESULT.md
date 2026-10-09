---
slug: qwen-extreme-competitive-available
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none introduced in EngineTailor; two peer station cases remain uncertain
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_before: 216.47584656801786
metric_after: 215.25754811883755
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-beat-sglang-same-day-board=HELD;feedback-rollout-gate-length-must-match-production=HELD
direction_id: qwen-extreme-competitive-anchor
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Full qualification and four peer pairs complete; semantic uncertainty and unavailable peer allocator peaks prevent definitive parity or superiority, with unchanged source and archive-only disposition.
direction_evidence: RESULT.md,runs/qwen-extreme-competitive-available/evidence/analysis.json,runs/qwen-extreme-competitive-available/peer/final-review-receipt.json,runs/qwen-extreme-competitive-available/peer/quality-review.json,runs/qwen-extreme-competitive-available/peer/resource-cleanup-review.json
direction_reopen_trigger: Manager-reviewed resolution of actual station-answer uncertainty and native peer allocator visibility under a new complete registered task; no identical favorable redraw or clock renewal.
summary: STOP/archive-only with worker GATE and CONTROL PASS, full40 and1920 joins, eight clean peer services and256 reviewed outputs; two uncertain peer cases and resource limits retained, zero source commits.
---

**STOP / archive only.** The exact registered worker qualification and control pass. The complete external study also ran, with every output reviewed and every owned service gone. This establishes a complete descriptive dataset; it does not establish all-case semantic/resource parity, statistical superiority or a source gain. Independent supervisor qualification/control and archive remain pending at handoff.


**Registered qualification evidence.** One exact benchmark invocation ran 02:28:31.482–02:41:44.402Z, exit 0. One exact negative-control invocation ran 02:41:52.747–02:42:15.770Z, exit 0. Full commands are below; execution JSON records the same argv as .task-contract.json. Neither was redrawn.

```sh
PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=qualify
PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=qualify --negative-control
```

| Check | Worker observation |
|---|---|
| Overall teacher-forced, both paths | 220/222 (99.099%), PASS |
| English, both paths | 112/113 (99.115%), PASS |
| Chinese, both paths | 108/109 (99.083%), PASS |
| Corrupt control, both paths | 0/222; EN 0/113; ZH 0/109; CONTROL PASS |
| Registered primary A → B | 216.475846568018 → 215.257548118838 ms |
| B/A and registered interval endpoints | 0.994372127568; [0.989042624256, 0.999730349161] |
| Maximum per-case median ratio | 1.024959865566 |
| Aggregate TTFT / TPOT ratios | 0.996980866657 / 0.996333415071 |
| Complete draw | 40 arms; ten fixed counterbalanced quartets |
| Complete reviewed occurrences | 640 warmup HTTP + 640 measured HTTP + 640 native = 1,920 |
| Actual allocator peaks | primary 1,348,834,536 bytes; quality 1,798,520,964 bytes; below 16 GiB |

Both labels execute identical df22 source. **The interval excludes 1 and the incidental summary field calibration_passed is false.** These facts remain in the raw summary; qualify mode does not apply the calibrate acceptance rule. This is neither a replacement calibration nor evidence of a source gain. No independent draw is implied by the worker gate field named independent_measured_answer_review; that field checks this worker draw’s 1,920 joins.

The draw is `/Users/haiyan-mini/Agent4Kernel/enginetailor-qwen-extreme-competitive-available/runs/qwen-extreme-competitive-available/realqa/qualify-1791512950374412000-16568`; receipt SHA256 `509b506970dc80c897e44f8a0f8a7ffe9c84b7089eedc1e59a1e0a6f8626a653`. `evidence/analysis.json`, `occurrence-review.json`, `lifecycle-analysis.json`, full gate/control logs and measurement JSON retain every metric and join. The separate CPU audit rehashed all 43 receipt artifacts, checked all 40 source/environment bindings and all full raw/token/prompt/finish joins. All 40 servers closed normally, with term-to-reap min/median/max 383.963/427.034/478.866 ms. Host swap counters are valid and nondecreasing; they remain host telemetry.

**External descriptive observations.** Peer collection ran 02:42:32.629–02:44:52.265Z (139.637 seconds), with 2,225.371 seconds left at launch, satisfying the full 1,200-second peer cap plus 600-second report reserve. All eight services ran the fixed order, all 256 warm/measured outputs were retained, and service lifetimes did not overlap. Per-question medians use exactly four measured samples; warmups are reviewed but excluded from timing reduction.

| Backend and retained versions | E2E ms | TTFT ms | TPOT ms | Visible tokens per full16 measured round |
|---|---:|---:|---:|---:|
| EngineTailor; MLX 0.31.2 / MLX-LM 0.31.3 | 217.111460846 | 48.995788729 | 15.624865942 | [195, 195, 195, 195] |
| SGLang BF16; MLX 0.32.3 / MLX-LM 0.32.0 | 198.336202407 | 44.857288193 | 14.444452888 | [202, 202, 202, 202] |

Both use the same official BF16 checkpoint, complete-answer HTTP boundary, native EOS, input IDs and fresh KV. Different retained software versions, differing answers and incomplete resource visibility remain material confounders. The numerical ordering is descriptive only; no confidence or superiority claim is inferred from four point estimates.

I read all 32 current full original/backend pairs with their questions and rubric. EngineTailor: 16 identical cases / 128 occurrences. SGLang: 13 identical, one equivalent, two uncertain cases. Across both backends, 232 occurrences are identical, eight equivalent and 16 uncertain. Every occurrence is joined; none is pending or silently accepted. `peer/pairs-reviewed.md`, `quality-review.json` and `occurrence-review.json` contain named individual judgments and full excerpts. The preserved review-pending.json is the pre-review template, superseded by the bound final review.

| Changed SGLang case | Full substantive change | Visible tokens ET → SG | Verdict |
|---|---|---:|---|
| platform | Original ends at “伦敦站出发”; peer adds “终点站是**霍格沃茨**”. The wrong departure and missing platform are original defects, while the added destination/station claim is unverified. | 16 → 26 | uncertain |
| platform-en | “The Hogwarts Express departs from the London Eye, platform 1.” becomes “The Hogwarts Express departs from the London Eye.” Removing the incorrect platform does not establish equivalent coverage of the question. | 14 → 10 | uncertain |
| voldemort-en | Adds “original” to the same incorrect Harry James Potter name. No new material assertion or lost content. | 12 → 13 | equivalent |

Every other full peer answer preserves its original claims, including original factual/grounding errors. All 256 responses finish with natural EOS/HTTP stop and zero cached tokens. The native visible totals are 195 ET versus 202 SG per round; EOS-inclusive stream totals are 211 versus 218. `peer/summary.json` retains each case’s exact native lengths, four raw timing samples, median/min/max and category aggregates. The shorter uncertain English station answer is not counted as a better-quality engine.

**Resource and cleanup limits.** All eight leader processes exit 0; no controller forced cleanup, no survivor and no overlapping service lifetime. Every SGLang log shows draining zero remaining requests, application shutdown and server completion, with no scheduler-straggler or SIGQUIT warning. The final live process scan found none of the eight owned groups. Start/health/request-end/termination/reap/end timestamps and complete logs are retained in `peer/jobs/` and `resource-cleanup-review.json`.

Actual peer MLX allocator peaks are unavailable. SGLang’s 11.8 GB wired-memory limit is a configured limit; its generic 0.00 GB baseline and zero allocation for the PyTorch KV stub do not measure MLX usage. The ET peer bridge also lacks native allocator reporting. Thus definitive resource parity is blocked. No RSS-derived estimate, hidden model instrumentation or vendor change was added. Before/after host swap data are retained for every job, with no zero-swap veto. SGLang’s unavailable Linux /dev/shm load-snapshot writer and optional unrelated-model import warnings remain in raw logs; the required Qwen MLX path, all requests and ordinary shutdown succeed. No package repair was attempted.

`peer/final-review-receipt.json` binds the complete plan, sample manifest, summary, answer reviews, all occurrence joins, resource review and final custody audits. It explicitly sets semantic/resource parity, statistical-superiority and source-gain claims to false. The failed external-parity conclusion is preserved; the numerical worker gate remains PASS.

This is a bounded read-only external-anchor task. HEAD and dispatch base remain df22b0b8cf10bd820643a0b5325a33b53b99b32b. Zero source candidates and zero commits are required. No runtime, reference, gate, harness, package, recipe, original corpus or controller state was edited. Scripts and observations are task-local untracked evidence. No live variant was added; existing VERDICT documentation is unchanged.

The earlier manager-bound 03:19:38Z handoff deadline governs, ahead of the dispatch-pinned 03:20:38Z outer deadline. Canonical semantic collection started 02:28:03.715638Z, with 51 min 34 s to the earlier deadline, satisfying the 47-minute reserve. Each stage rechecks actual flock availability. Model jobs serialize under /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock. The peer adapter rejects a start unless the full 20-minute cap plus 10-minute reporting reserve fits. No clock extension, shortened set, redraw or trimming.

Target: Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca, Apple M4/16 GiB, macOS 27.0.1/build 26A434, BF16, batch/concurrency 1, ctx2048/output160, greedy native no-thinking prompts, normal EOS and fresh KV. The 16 bilingual real questions span four equal categories. EngineTailor uses MLX 0.31.2/MLX-LM 0.31.3/Python 3.14.3 and SDK15.4; retained SGLang uses MLX 0.32.3/MLX-LM 0.32.0/Python 3.12.10. These software differences qualify every peer claim. No installs, upgrades, downloads, CUDA probe or device reselection.

Contract compilation matches every machine field, without legacy warnings. evidence/bindings-audit.json rehashes actual checkpoint and frozen files, retokenizes all 16 prompt/EOS inputs and validates source/controller/OS bindings and 41 ET package versions. It hashes 647 MLX/MLX-LM/Metal package files with applicable RECORD checks. runtime-inventory.json checks 280 runtime files against dispatch Git blobs. sglang-before.json hashes 16,101 distribution-listed non-pyc files across six packages and 5,319 editable source files, checks the historical source subset and retokenizes all 16 prompts. Retained SGLang source is an archive extraction at 734cf3cf3b9201a5beb104649acd29f05edcd1e5 without .git.

Frozen original SHA256: 2965375d2082ef7727b677ab1cfe7a35e45c2d9ed6a3b2f4d0038ede9a179144. Suite: 502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a. Inputs: 92442b1598e3a6974da9c79b96d111a6cb5124138e9c2ba1c9bcec54ceff261b. Originals were never regenerated. Current hashes establish current custody; version labels do not establish historical byte equality.

Read PHILOSOPHY/ARCHITECTURE, contract/TASK, campaign OBJECTIVE/PLAN, owner concurrency amendment, peer preflight and dispatch window. Consulted recipe INDEX/EXPERIENCE, repository profiling skill and Metal KernelWiki measurement guidance. Both declared recipes are HELD as method discipline: decode-beat-sglang-same-day-board requires a current comparable anchor, without transferring CUDA timings or discard rules; feedback-rollout-gate-length-must-match-production requires full trajectories. No new runtime mechanism or recipe.

Hypothesis: unchanged exact-source EngineTailor passes complete registered qualification/control and frozen-answer joins; a single four-round ET/SG collection either supplies every declared occurrence with explicit quality/resource/cleanup evidence or preserves its precise failure. Point estimates cannot qualify source or certify parity when semantics/resources remain uncertain.

Calibration archive d8d67051 and CALIBRATION-INDEPENDENT-AUDIT.json establish the independent prerequisite. Prior peer archive cd9a3271 had 117 occupied probes, no canonical draw and independent missing-semantic FAIL; it remains untouched. Newly observed actual resource release authorized this task. No expired waiter was executed.

Existing source-bound profile is cited, not rerun: calibration decode construction median 2.755291 ms and eval 14.626625 ms; complete final-norm/head/logits/argmax 3.6070215 ms native versus 3.6164585 ms same-expression compiled. These are perturbed/API walls, not physical GPU busy or additive removable time. Zero KV growth and 896 full-KV equalities are historical current-source observations. Local and decoder-block compilation exist; full-step graph coverage remains unresolved. This measurement task makes no source-headroom claim.

Initial smoke passed. A later smoke invocation with PYTHONSAFEPATH=1 failed local module resolution before import; smoke-before.log preserves it. Clearing safe-path only for local CPU python -m commands resolved the invocation; smoke-corrected.log passes. Absolute model collectors retain inherited PYTHONSAFEPATH=1. Oracle guard passes. No model draw was retried.

I read all 16 complete canonical answer pairs, prompts and rubrics. Complete token/text/raw-text/EOS outputs match. Named reviews retain original errors: Chinese house says 魔法部; Chinese station is wrong and lacks a platform; English station says London Eye/platform1; both Voldemort names are wrong; both false-premise answers affirm Slytherin; Chinese Ron reasoning is wrong; English breakfast asserts unsupported information and omits Draco. These are original defects. Trusted --check-review prints SEMANTIC REVIEW ACCEPTED.

Peer common.py remains byte-identical at 02f0299ff16f5604fdd79250557034bd61e3455b6e598510f5a3ce4c5826ebd3. Full runner/bridge and diffs were read before execution. The archived adapter binds df22/current originals, two backends, four ET/SG, SG/ET, ET/SG, SG/ET pairs, 16 warmup plus 16 measured requests per fresh service, reversed cases on odd rounds. Client token parsing, requests and clock remain unchanged. Leader-only SIGTERM precedes up-to-90-second cleanup; forced/nonzero exits remain failures. new-deadline.diff adds only the earlier admission reserve.

Peer E2E includes delivery/final response and excludes load, warmup, tokenization and lock wait. Reduction is median of four per question, geomean within each category, equal-weight geomean across four categories. TTFT/TPOT and native visible/stream output lengths remain separate. Every warmup/measured payload requires a full-answer review and join. Shorter uncertain answers cannot establish an equal-quality advantage. Native metadata/logs and host swap telemetry are retained; RSS cannot substitute for allocator accounting. ET bridge lacks per-service allocator reporting, preventing definitive resource parity.

Supervisor independent qualification/control and archive remain pending at worker handoff. No source admission, campaign closure, target publication or saturation claim. Reopening an inconclusive claim requires an evidence-backed changed condition or resolved semantic/resource/shutdown limit and a newly registered complete task; never a favorable unchanged redraw.


Final custody: `evidence/bindings-final.json` rehashes the runtime, controller, checkpoint, frozen corpus and ET package bytes; `sglang-final.json` rehashes all 16,101 package and 5,319 source files. `peer/resource-cleanup-review.json` also verifies the complete source filename inventory and resolved editable-source alias. All are unchanged. Final guard and semantic-review checks are in `guard-handoff.log` and `semantic-handoff.log`; final smoke and supported worker handoff are retained beside them. RESULT.md and every task run artifact remain untracked. There are no worker-owned source changes to commit, and HEAD must remain at dispatch base.

Supervisor still owns its independent full40, corrupt control, full-answer/binding audit and archive. The manager decides phase0 disposition; this worker neither closes coverage nor self-dispatches. STOP/archive-only is mandatory regardless of external ordering.

TASK-DONE qwen-extreme-competitive-available
