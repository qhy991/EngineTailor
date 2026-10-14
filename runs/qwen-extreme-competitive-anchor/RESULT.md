---
slug: qwen-extreme-competitive-anchor
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: unmeasured; no source change
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-beat-sglang-same-day-board=NOT_APPLICABLE;feedback-rollout-gate-length-must-match-production=NOT_APPLICABLE
direction_id: qwen-extreme-competitive-anchor
direction_outcome: BLOCKED
direction_reason_code: DEPENDENCY_UNAVAILABLE
direction_reason: External APXInf service retained the common Metal lock through the bounded wait; complete registered model collection could not fit the remaining worker budget and reporting reserve.
direction_evidence: RESULT.md,runs/qwen-extreme-competitive-anchor/evidence/blocked-collection.json,runs/qwen-extreme-competitive-anchor/evidence/lock-observations.jsonl,runs/qwen-extreme-competitive-anchor/evidence/controller-semantic-recovery.json
direction_reopen_trigger: Manager registers a new bounded task after legal common-lock availability and enough budget for full qualification/control, four complete peer pairs, full semantic review, independent verification and archive; no self-dispatch or extension of this task.
summary: STOP/archive-only with resource-and-budget BLOCKED disposition; zero model draws, unchanged df22, preflight and final custody PASS; quality/performance acceptance remains unachieved.
---

**STOP / BLOCKED, gate n/a, archive only. Acceptance is NOT achieved.** The external APXInf service kept the shared Metal lock occupied through the predeclared02:12Z latest-start bound. The waiter terminated with exit2, without launching a model. The controller explicitly instructed terminal resource/budget-blocked handoff after its02:12:18Z observation. No late draw was started. Supervisor disposition and archive remain pending; no current-task quality, performance, source admission, speedup, statistical superiority, phase closure or final qualification is claimed.

The task is measurement-only and archive-only. HEAD is the immutable dispatch commit df22b0b8cf10bd820643a0b5325a33b53b99b32b; zero source commits are required. No worker-owned runtime, test, recipe or variant change exists to commit. RESULT and every runs artifact remain untracked/ignored for supervisor custody. No package, oracle, frozen corpus, historical report or controller source is changed.

The earlier controller handoff bound02:40:38Z governs, within the launcher02:41:14Z hard deadline. Last ten minutes remain reserved for reporting and supervisor polling. All lock waiting counts. The model is the official Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca on one Apple M4/16GiB, current macOS27.0.1/build26A434, BF16, B1/concurrency1, ctx2048/output160, natural EOS, exact no-thinking greedy template, fresh KV, unchanged16 bilingual real questions/four equal categories.

CPU smoke and trusted oracle guard pass. Strict task compilation matches every machine target/argv/environment/metric/repeat/quality/budget/noise field; no legacy ambiguity. Actual checkpoint/frozen artifacts and all16 prompt IDs match adoption. Current runtime inventory verifies280 exact dispatch Git blobs. ET package audit preserves647 MLX/MLX-LM/Metal installed-file hashes and41 package versions; the ET environment remains MLX0.31.2/MLX-LM0.31.3/Python3.14.3/SDK15.4. SGLang remains MLX0.32.3/MLX-LM0.32.0/Python3.12.10. Its source is an archive extraction, not a Git checkout: all4139 previously audited Python files match the retained734cf3cf3b9201a5beb104649acd29f05edcd1e5 archive-source audit. Current inventory additionally covers5319 non-pyc source files and all distribution-listed non-pyc files of six relevant packages. Both tokenizers reproduce all16 prompts. Version labels alone are not used to establish byte identity.

Frozen original SHA2562965375d2082ef7727b677ab1cfe7a35e45c2d9ed6a3b2f4d0038ede9a179144; suite502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a. Originals have not been regenerated.

The reused peer client is byte-identical, SHA25602f0299ff16f5604fdd79250557034bd61e3455b6e598510f5a3ce4c5826ebd3. Complete runner/bridge diffs and a pre-execution review are retained. Adapter changes bind this source/corpus, exactly four counterbalanced ET/SG pairs, native metadata/whole-host swap observations and leader-first bounded shutdown. Requests, EOS, token streaming and the complete-answer HTTP clock are unchanged. No model instrumentation is added. Missing allocator visibility blocks definitive resource parity; RSS is not an allocator substitute.

Hypothesis: the unchanged selected source passes registered full40 qualification, bilingual teacher forcing, corrupt control and complete-answer review; a complete fixed peer study can supply descriptive observations with all semantic, resource and shutdown limits preserved. This is not a source-speedup hypothesis. The supplied current-source profile from archived calibration supplies the evidence context: instrumented decode construction2.755291ms and eval14.626625ms; complete native norm/head/logits/argmax median3.6070215ms versus same-expression compile3.6164585ms. These perturbed API wall measurements do not establish additive recoverable device time or a new optimization lever. No new profile/model trial is substituted for the registered task.

Consulted recipes/INDEX and EXPERIENCE, both registered recipes, the repository profiling skill and Metal measurement guidance. Same-day comparator and full-trajectory disciplines guided the preserved method and refusal to shorten the sets, without transferring CUDA timings, old discard rules or Oasis thresholds. Both structured recipe outcomes are NOT_APPLICABLE because resource blockage prevented any model measurement; neither mechanism was tested, confirmed or rejected. No new recipe is justified by read-only measurement, and existing VERDICT documentation remains untouched.

Preserved precollection failures: first smoke invocation under PYTHONSAFEPATH omitted the repository import path; corrected PYTHONPATH for module-only smoke passed without dependency change. The semantic collector's nonblocking lock refused the existing APXInf owner at01:48:23Z before preflight/model load and wrote only a failed receipt. The controller preserved it byte-identically in semantic-lock-failed-20261009T014823Z and released canonical semantic; evidence/controller-semantic-recovery.json binds custody. Subsequent waiter probes actual flock availability before one canonical attempt, never nests the collector's lock. CPU SGLang audit attempts first assumed a Git checkout, then a question field in the input-ID file; their logs/scripts remain, and v3 correctly checks archive-bound source and suite questions. No model draw was repeated or forgiven.


The actual retained SGLang source archive was also independently rehashed to9ca0df8a70c6d15035c00d140dae01bb651a018cf9e9895bf7a60c656a12d088, matching the historical archive pin. All4154 Python members in that archive match installed source bytes. This strengthens source custody; it is not a model-quality result. See evidence/sglang-archive-audit.json.

## Exact terminal evidence and complete missing sets

`evidence/blocked-collection.json` preserves the unchanged registered benchmark and control commands, source/contract hashes, observed lock ownership, wait bound and full counts. `lock-observations.jsonl` contains117 actual flock probes from01:51:14 to02:11:59, all occupied. Another actual probe at02:13:42 remained occupied. The initial collector refusal was01:48:23; controller observation at02:12:18 also confirmed wrapper84169/server30482 live and canonical semantic absent. `external-lock-owner-at-stop.txt` records the live unrelated wrapper. Its lifetime is not permission to terminate it; it was untouched.

The planned peer cap20minutes, observed complete qualification13m30s, semantic/control/review/setup margin and final10minutes for reporting/polling could not fit after the persistent resource wait. The predeclared latest primary-start cutoff was02:12Z; the waiter exited2 at approximately02:12:09 after its last sleep, with no model invocation after the cutoff. The manager subsequently prohibited any late draw. The task deadline was never extended, and no acceptance set was reduced.

| Required evidence | This task's terminal state |
|---|---|
| Current semantic candidate and16 complete pair reviews | UNRUN; canonical semantic directory absent. Frozen originals verified, not regenerated. |
| Exact qualify benchmark command once | UNRUN; zero invocations, zero of40 arms. |
| Complete qualification output joins | Missing0/1920 collected/reviewed; required640 warmHTTP+640 measuredHTTP+640 native unchanged. |
| Teacher forcing overall, EN and ZH | UNRUN; no current numerical PASS. |
| Exact corrupt control command once | UNRUN; no current CONTROL PASS. |
| Primary before → after | Unmeasured → unmeasured; no numeric value fabricated or inherited. |
| Supplemental peer study | UNRUN; zero of8 services, zero of256 warm/measured occurrences; four fixed pairs remain the requirement. |
| Peer E2E / TTFT / TPOT / native output lengths | Unmeasured; no aggregate or ordering claim. |
| Peer complete-answer review and station uncertainty | Unmeasured; no old verdict inherited and no shorter-answer advantage claimed. |
| Allocator/resource parity | Unmeasured; preflight source/version inventory is not runtime allocation evidence. |
| Owned service cleanup | Zero owned model/services started, zero remain; no forced or nonzero model job forgiven. |
| Supervisor independent full40/control/review | Not performed for this task at worker handoff; prior calibration is separate evidence. |

This is an unstarted collection caused by unavailable shared resources and finite task budget, **not a tested mechanism rejection or a numerical failure**. The previously archived calibration remains a prerequisite only and is not relabeled as current qualification. No precision/template/stopping/rubric/input/output-length changes, sample trimming, favorable redraw, shortened peer/primary set, package repair, CUDA probe, GPU reselection or competing scheduler occurred.

## Final custody and handoff

Final `smoke-handoff.log` is SMOKE PASS; `guard-handoff.log` is guard PASS. `bindings-final.json` rechecks all280 runtime blobs,647 ET package files,7 checkpoint files,7 frozen artifacts, trusted producers, contract, platform and versions: unchanged. `sglang-final.json` rechecks16101 distribution-listed non-pyc files and5319 editable source files against this task's initial inventory: unchanged. The controller-preserved failed semantic receipt remains byte-identical. HEAD equals dispatch base df22; tracked diff and source commit list are empty. No worker-owned source exists to commit; measurement policy explicitly requires zero commits. RESULT and runs evidence remain untracked/ignored.

All failed CPU preflight scripts/logs are retained. Some ordinary batched preparation commands were rejected before execution by a tool hook that could not statically resolve script/copy targets; explicit paths and separate calls completed the same read-only preparation. This was not a model failure or an environment repair. A read-only attempt to request CLI events help found that subcommand unavailable; supported status/notification and final handoff are used instead.

Reopen requires a manager-registered new bounded task after legal lock availability, with sufficient time for both complete studies, all current-answer reviews, independent verification and archival. This task does not self-dispatch, close the direction, declare saturation or renew any clock.

TASK-DONE qwen-extreme-competitive-anchor
