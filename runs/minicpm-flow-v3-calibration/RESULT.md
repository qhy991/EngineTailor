---
slug: minicpm-flow-v3-calibration
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
execution_inconclusive: true
execution_cleanup_complete: true
regressions: unmeasured; no source changes
metric_name: equal_category_geomean_request_latency_ms
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_v2_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE
direction_id: minicpm-flow-v3-calibration
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Trusted semantic collector cannot open the required common Metal lock in this worker execution context; no model or timing run started.
direction_evidence: RESULT.md,runs/minicpm-flow-v3-calibration/semantic/receipt.json,runs/minicpm-flow-v3-calibration/semantic-collection.log,runs/minicpm-flow-v3-calibration/closeout-state.json
direction_reopen_trigger: Controller establishes authorized worker access to the same common Metal lock and reconciles the failed semantic output directory, original deadline and remaining full protocol before any resume.
summary: Read-only calibration blocked before model execution by EPERM opening the mandatory Metal lock; source unchanged and CPU smokes PASS.
---

The calibration hypothesis was not tested. The trusted semantic collector failed at `2026-10-18T15:02:15.344006+00:00` while opening `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`:

```text
[Errno 1] Operation not permitted: '/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock'
SEMANTIC COLLECTION FAILED
```

The authoritative failure is [semantic/receipt.json](runs/minicpm-flow-v3-calibration/semantic/receipt.json). The process returned 1. Its entire retained output is [semantic-collection.log](runs/minicpm-flow-v3-calibration/semantic-collection.log). The collector acquires this lock before importing the Metal runtime and launching model workers, as shown in `orchestrate/semantic_compare.py:524-566`. No model job or resident model was created by this turn. No permission change, alternate lock, collection retry, gate, control, benchmark, or profile followed the failure. Stable blocker identity is `worker-metal-lock-eperm`.

## Exact scope and starting state

Branch `task/minicpm-flow-v3-calibration`, HEAD and `.task-base` are all bound to `c936261e6cb732e91acbf24ca3b0bdb1f07e6247`. The controller's integration head and dispatched base agree. Tracked and staged diffs are empty. No commit was made, as this measurement contract requires. Existing variants and oracle bytes remain unchanged.

Target remains MiniCPM5-2B revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, BF16, Apple M4, one accelerator, batch one, context at most 4096 and output at most 256, all 16 bilingual requests in four equal-weight categories, native greedy non-thinking generation, normal EOS and fresh KV. DSpark stays OFF. The frozen originals remain at the controller's `campaigns/minicpm5-m4-flowtest-20261018/original-output`; their completed receipt binds the original commit above. They were not regenerated or modified.

The trusted submission preflight was executed from this worker's permissions using the controller's `orchestrate.campaign.hmz_executor.submission_preflight(Path.cwd())`. It returned `not_configured`, matching the dispatch receipt. There is no `trusted-judge.json` and no external evaluator best action to query. The controller campaign state supplies the admitted seed and current integration head; this is not a fresh numerical verification. No locally observed candidate was promoted to best. See [initial-state.json](runs/minicpm-flow-v3-calibration/initial-state.json) and [worker-preflight.json](runs/minicpm-flow-v3-calibration/worker-preflight.json).

The campaign and task were both `running` at the start and at the read-only trusted status query at `2026-10-18T15:08:48Z`. No previous `runs/LATEST.md`, prior handoff, or caller closure marker existed at initial inspection. This report does not close the campaign or create its closure marker. The supervisor owns terminal reconciliation and archival.

## Evidence and missing coverage

| Required stage | Observed result |
|---|---|
| Initial `python -m enginetailor.smoke` | PASS, observed in tool output before any evidence writes. Optional CUDA-only dependencies were skipped by the smoke tool on this Metal target. |
| Registered MiniCPM CPU smoke | PASS before collection and at closeout. |
| Final CPU smoke | PASS; complete retained [log](runs/minicpm-flow-v3-calibration/smoke-final.log). |
| Final MiniCPM CPU smoke | PASS; retained [log](runs/minicpm-flow-v3-calibration/minicpm-smoke.log). |
| CPU host check | M4 Mac16,10, 16 GiB, 10 GPU cores, macOS 27.0.1, thermal pressure 0, zero swapouts and swap used, no listed heavy process, common lock had no listed holder. This does not prove lock access. |
| Installed versions | MLX 0.31.2, mlx-lm 0.31.3, torch 2.12.1, transformers 5.4.0. No environment mutation. |
| Complete semantic output pairs | 0 of 16 collected or reviewed. No semantic verdict exists. |
| Composed numerical/calibration gate | Not invoked; neither GATE PASS nor GATE FAIL observed. |
| Separate negative control | Not invoked; no CONTROL PASS. |
| Paired v3 A/A | 0 quartets, 0 arms, no per-case latency, TTFT, TPOT, peak-memory or contamination observations. |
| Admission power | Not run because no A/A receipt exists. No adapter or measurement code was changed. |
| Optional stock profile | Not run because the common lock is inaccessible. Top kernels, wall shares and recoverable headroom remain unmeasured. |
| Independent verification | Not performed by this worker and not claimed. |

Host observations are retained in [host-check.json](runs/minicpm-flow-v3-calibration/host-check.json). CPU smoke is structural evidence only. Metric before and after are both unavailable, not zero. There is no speedup, quality pass, timing usability result, final qualification or scientific saturation claim.

## Hypothesis, memory and decision

The sole hypothesis was the contract's unchanged-candidate, current-boot A/A usability after each arm warms the complete suite. Registered rejection, environment-unusable evidence or quality/review failure would falsify usability for this draw. The observed access failure instead leaves it untested. No source lever or candidate was authorized or attempted.

Consulted `recipes/INDEX.md`, MiniCPM entries in `EXPERIENCE.md`, and `recipes/growing-window-ramp-cost-is-first-touch.md`. The recipe's per-arm full-shape warmup lesson supports preserving the registered collector. Its CUDA first-touch cause is not established on Metal, and this blocked run supplies no measurement of it. `NOT_APPLICABLE` describes the empirical outcome of this run, not rejection of the warmup lesson. Previously rejected source mechanisms were not retried.

Read the required measurement-design skill and its Metal reference, engine-design skill, hillclimb skill, and profiling skill from dispatch Git source `c936261e6cb732e91acbf24ca3b0bdb1f07e6247` at:

- `skills/enginetailor-measurement-design/SKILL.md`
- `skills/enginetailor-measurement-design/references/metal.md`
- `skills/enginetailor-engine-design/SKILL.md`
- `skills/enginetailor-hillclimb/SKILL.md`
- `skills/enginetailor-profiling/SKILL.md`

Also read the controller campaign OBJECTIVE and repository instruction, philosophy, architecture, contribution and handoff documents. The compiled contract contains no legacy warnings or unresolved benchmark fields. The exact benchmark remains `python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=1`, lower is better. Only the trusted composed calibration gate can decide this task. Pstack's measurement and decision-trail guidance was applied within the task's read-only, single-action boundary. Its background delegation workflows were not used because the user prohibits background agents.

An operational preparation lesson, explicitly separated from timing evidence and independent acceptance, is retained in [recipes/worker-lock-access-precedes-collection.md](runs/minicpm-flow-v3-calibration/recipes/worker-lock-access-precedes-collection.md). The [decision trail](runs/minicpm-flow-v3-calibration/decisions.tsv) and [checklist](runs/minicpm-flow-v3-calibration/todo.md) preserve the blocked stages. No reusable runtime recipe was committed.

## Commands, cost and handoff

All Python commands used the immutable `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv` and `PYTHONNOUSERSITE=1`. Absolute scripts also used `PYTHONSAFEPATH=1` and an explicit task-root `PYTHONPATH`, except the documented controller preflight/status import. The model and TMPDIR values matched the dispatch prompt. No CUDA vendor probe was run, and `CUDA_VISIBLE_DEVICES` was never overridden.

The collection command, executed exactly once from this worktree, was:

```sh
python /Users/haiyan-mini/Agent4Kernel/et-flowtest-20261018/EngineTailor/orchestrate/semantic_compare.py \
  --runtime minicpm-mlx --candidate-worktree "$PWD" \
  --suite /Users/haiyan-mini/Agent4Kernel/et-flowtest-20261018/EngineTailor/targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json \
  --baseline c936261e6cb732e91acbf24ca3b0bdb1f07e6247 \
  --baseline-variant public --candidate-variant candidate \
  --reference /Users/haiyan-mini/Agent4Kernel/et-flowtest-20261018/EngineTailor/campaigns/minicpm5-m4-flowtest-20261018/original-output \
  --snapshot "$ENGINETAILOR_MODEL_DIR" \
  --output runs/minicpm-flow-v3-calibration/semantic
```

Other execution commands were `python -m enginetailor.smoke`, `python -m enginetailor.models.minicpm.smoke`, and `python skills/enginetailor-measurement-design/scripts/host_check.py --python /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python --output runs/minicpm-flow-v3-calibration/host-check.json`. The controller read-only status query was `python -m enginetailor campaign status --name minicpm5-m4-flowtest-20261018 --manager-json`; it returned 0, with output in [campaign-status.log](runs/minicpm-flow-v3-calibration/campaign-status.log).

At the closeout snapshot `2026-10-18T15:09:18.905629Z`, 888.906 seconds had elapsed since dispatch at 14:54:30Z. The absolute deadline remains `2026-10-18T16:54:30Z`. The sole semantic attempt's receipt spans 0.000198 seconds; this is the failed collection span, not model time or total setup time. One semantic invocation was spent, zero composed calibration draws and zero negative-control invocations were spent. All partial data remains in place. See [closeout-state.json](runs/minicpm-flow-v3-calibration/closeout-state.json).

Reopen only after the controller establishes permitted access to the same common lock from the actual worker execution context and handles the existing failed semantic directory without losing its evidence. The collector uses `exist_ok=False`, so a blind retry at the same output path cannot proceed. This worker cannot move or delete that failed evidence. Any resume must reconcile trusted terminal state and preserve the original deadline and complete registered acceptance set. No retry, new experiment or clock extension is authorized by this report.

The GitHub Project README query through `gh api graphql` returned HTTP 403, API rate limit exceeded. Tracking metadata could not be read or updated from this worker. No issue, PR, source or publication was created. This tracking limitation is separate from the measured lock-access failure.

The required round record uses outcome `blocked`, candidate `enginetailor/models/minicpm/engine.py`, parent seed `c936261e6cb732e91acbf24ca3b0bdb1f07e6247` and blocker `worker-metal-lock-eperm`. The worker handoff check follows report completion; its output is retained separately. This is an execution-inconclusive STOP, not a passing calibration.

TASK-DONE minicpm-flow-v3-calibration
