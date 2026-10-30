---
slug: minicpm-flow21-v3-calibration-r3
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
direction_id: minicpm-flow21-v3-calibration
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The registered composed calibration cannot enter its timing stage in this worker context because the trusted paired collector runs git worktree add with cwd fixed at the controller root and the Humanize fence denies writes to the controller git worktrees directory; no quartet or arm was ever collected.
direction_evidence: RESULT.md,runs/minicpm-flow21-v3-calibration-r3/gate-v2-final.log,runs/minicpm-flow21-v3-calibration-r3/gate-v2-final/paired-calibrate-1792547890522595000/receipt.json,runs/minicpm-flow21-v3-calibration-r3/control.log,runs/minicpm-flow21-v3-calibration-r3/semantic/receipt.json
direction_reopen_trigger: Owner or root grants this worker execution context write access to the controller .git/worktrees path used by paired.py, or the trusted collector is changed to create its detached worktrees under the dispatch worktree or TMPDIR, and the supervisor then re-dispatches a fresh calibration with an unspent draw while preserving these failed run directories as evidence.
summary: Read-only calibration stopped before any timing arm; numerics and all 16 semantic pairs pass, CONTROL PASS is captured, and the registered gate exits GATE ERROR on an EPERM creating the trusted paired collector worktree.
---

The calibration hypothesis was not tested. Every stage that does not require the
paired collector ran and passed; the timing stage died before the first arm, so
there is no A/A noise distribution, no per-quartet gain, and no latency, TTFT,
TPOT or memory sample from the registered protocol.

The authoritative failure is the timing receipt of gate invocation 3,
[receipt.json](runs/minicpm-flow21-v3-calibration-r3/gate-v2-final/paired-calibrate-1792547890522595000/receipt.json).
It records `status: failed`, `arms: []`, `quartets: []`, and

```text
CalledProcessError: Command '['git', 'worktree', 'add', '--detach',
'.../gate-v2-final/paired-calibrate-1792547890522595000/source-A',
'206ec958faf76750c183b90ba3dfad38ae36ba69']' returned non-zero exit status 128.
```

The collector's stderr in [gate-v2-final-run3.log](runs/minicpm-flow21-v3-calibration-r3/gate-v2-final-run3.log) is

```text
Preparing worktree (detached HEAD 206ec958)
fatal: could not create directory of '.git/worktrees/source-A': Operation not permitted
```

The gate then printed `GATE ERROR` and exited 2. Numerics had already passed all
sixteen cases and the semantic review had already been accepted in the same
invocation. Stable blocker identity is
`worker-seatbelt-denies-controller-git-worktrees`.

## Exact scope and starting state

Branch `task/minicpm-flow21-v3-calibration-r3`, HEAD and `.task-base` are both
`206ec958faf76750c183b90ba3dfad38ae36ba69`. No commit was created, as this
read-only measurement contract requires. `git status --porcelain
--untracked-files=no` is empty at closeout; no tracked source, judge, harness,
frozen input, recipe, TASK or contract file was edited. No variant was added or
changed, so every existing variant keeps its VERDICT docstring. The reference
oracle and anchors were not edited or recaptured.

Target remains `openbmb/MiniCPM5-2B` revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, original BF16 checkpoint from the
inherited snapshot, Apple M4, one accelerator, batch one, context at most 4096
and output at most 256, all sixteen bilingual requests in four equal-weight
categories, native greedy non-thinking template, normal EOS, fresh KV for every
request, generated tool calls as text, DSpark OFF. The frozen originals are the
trusted controller's `campaigns/minicpm5-m4-flowtest-20261021/original-output`
at original commit `206ec958faf76750c183b90ba3dfad38ae36ba69`; they were reused,
not regenerated.

The trusted FP32 oracle payload was the one recaptured under the owner's dated
amendment. Both numerical invocations in this run report
`oracle_content_sha256=2883ef8ab2ba6caca7bf13ff88ca44c832c19f33c40e5c8a4046c1850a93cb30`
with `passed: true`, so the amendment's exact-content condition is satisfied
here. The oracle file itself was not modified.

## Stage evidence

| Required stage | Observed result |
|---|---|
| Initial `python -m enginetailor.smoke` | PASS. [log](runs/minicpm-flow21-v3-calibration-r3/smoke-initial.log) |
| Registered MiniCPM CPU smoke | PASS before model work. [log](runs/minicpm-flow21-v3-calibration-r3/minicpm-smoke.log) |
| Common-lock usability probe | PASS; `lock_run.py -- true` acquired and released the lock and wrote no output. [log](runs/minicpm-flow21-v3-calibration-r3/lock-usability.log) |
| CPU host check | M4 Mac16,10, 16 GiB, 10 GPU cores, macOS 27.0.1, thermal pressure 0, zero swapouts. [json](runs/minicpm-flow21-v3-calibration-r3/host-check.json) |
| Installed versions | Python 3.14.3, MLX 0.31.2, mlx-lm 0.31.3, torch 2.12.1, transformers 5.4.0, numpy 2.4.3. No environment mutation. [log](runs/minicpm-flow21-v3-calibration-r3/initial-state.log) |
| Semantic collection and review | 16 of 16 complete original/candidate pairs collected, all reviewed, all `identical`; `--check-review` ACCEPTED. [receipt](runs/minicpm-flow21-v3-calibration-r3/semantic/receipt.json) |
| Registered composed calibration | Invoked three times; every invocation was GATE ERROR or stopped before timing, with zero arms. Details below. |
| Separate negative control | PASS. [log](runs/minicpm-flow21-v3-calibration-r3/control.log) |
| Paired A/A timing | 0 valid quartets, 0 arms, 0 per-case timing rows. Not usable. |
| Admission power | Not computable; there are no retained A/A blocks for the existing script and no adapter was created. The actual receipt paths are named above. |
| Optional stock profile | Completed on two cases; diagnostic only. [json](runs/minicpm-flow21-v3-calibration-r3/stock-profile.json) |
| Final CPU smoke and MiniCPM smoke | PASS at closeout. [log](runs/minicpm-flow21-v3-calibration-r3/smoke-final.log) and [log](runs/minicpm-flow21-v3-calibration-r3/minicpm-smoke-final.log) |
| Independent verification | Not performed by this worker and not claimed. |

## Gate invocations and why timing could not run

All invocations used the trusted controller runner under the common outer lock,
with the immutable `gate_command` selected by the runner:

```sh
python <controller>/orchestrate/lock_run.py \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  python <controller>/orchestrate/acceptance_runner.py <worktree>
```

1. **01:48:40Z, no clone staging.** The runner invoked the controller's gate
   with `--runtime-worktree <this worktree>`. Semantic review was accepted;
   numerics passed; `paired.run` failed at once in `git worktree add` with the
   EPERM above. `GATE ERROR`, exit 2. [log](runs/minicpm-flow21-v3-calibration-r3/gate-v2-final.log),
   [receipt](runs/minicpm-flow21-v3-calibration-r3/gate-v2-final/paired-calibrate-1792547393899250000/receipt.json).
2. **01:56:28Z, clone staging, invalid.** I had staged a shared clone under
   TMPDIR and replaced its `runs/` with a symlink to the real worktree. That
   removed tracked `runs/**` files from the clone, so the semantic check
   correctly rejected the evidence with `candidate must have clean committed
   tracked files`. No numerical or timing stage ran. `GATE FAIL`, exit 1. This
   is a self-inflicted staging error, not a model or gate judgment. It is
   retained in [gate-v2-final-run2.log](runs/minicpm-flow21-v3-calibration-r3/gate-v2-final-run2.log).
3. **01:56:56Z, clone repaired.** I restored the clone's tracked `runs/` tree and
   symlinked only `runs/<slug>`. Semantic review was accepted; numerics passed
   all sixteen cases; `paired.run` again failed at the same `git worktree add`
   with the same EPERM, this time from the trusted controller module. `GATE
   ERROR`, exit 2. [log](runs/minicpm-flow21-v3-calibration-r3/gate-v2-final-run3.log),
   [receipt](runs/minicpm-flow21-v3-calibration-r3/gate-v2-final/paired-calibrate-1792547890522595000/receipt.json).

Why no fourth path was taken: `paired.py` derives `ROOT` from its own trusted
module location and calls `git("worktree","add",...)` with the default
`cwd=ROOT`. `gate_v2_final` imports `paired` from the trusted controller root,
so `--runtime-worktree` cannot redirect that call; the clone experiment in
invocation 3 proves it. The worktree's `.git` is a file pointing at the
controller's common git directory, so even running the collector from the
dispatch worktree would write its administrative data to the same denied path.
Editing the collector, redirecting `GIT_DIR`, or running a modified gate copy
would either change trusted harness semantics or hide the sandbox denial, and
the campaign instructions forbid working around an incident that way. The
blocker is therefore structural and needs owner/root action.

No timing samples exist in any invocation: both retained receipts have empty
`arms` and `quartets` arrays. The contract admits one composed calibration draw
and forbids a redraw. Because no arm was drawn in any attempt, this report treats
the draw as unspent, matching the archived r2 precedent for a gate that failed
before its first paired arm. No failed measurement was redrawn. All three
invocations and their logs are retained unchanged.

## Numerics and semantic evidence

The numerical stage (`gate_v2`) passed in invocation 1, invocation 3, and the
negative control: all 16 cases `passed: true`, no confident-position flips, all
oracle comparisons finite, `corrupt_rejected: true`,
`public_passes_anchors: true`, `realistic_negatives_rejected: true`. V1
continuity, reported only, is en 262/262 (1.000) and zh 168/171 (0.9825). The
gate module hash was `1cfb248c9f6977714e978b4af95758dbb7e1a6ddab7d2b01c8f52381fd4f1a1c`
and the bound runtime source commit was `206ec958faf76750c183b90ba3dfad38ae36ba69`
in every invocation. The numerics payload records its own `source_commit` as
`5067d0706210e39fe53acdc0ab0eb3d7d708cded`; that is reported verbatim, not
interpreted.

The semantic collector ran exactly once, at 01:47Z, against this worktree's
candidate variant and the frozen originals. `semantic/receipt.json` is
`completed`; `pairs.json` sha256 is
`eedbab5eaaf0f1ea9d5d6367b5bbe9a7606336b97353dad8cb2aec676197dd4b`. A named
reviewer (flame-chase first chaser, deepseek-v4.1-flash-1017) read all sixteen
complete pairs and classified every one `identical`, including unchanged
original mistakes, with the files, tool calls, code, retrieval facts, language,
finish reason, token counts and truncation checked. `--check-review` returned
`SEMANTIC REVIEW ACCEPTED` in [semantic-check.log](runs/minicpm-flow21-v3-calibration-r3/semantic-check.log)
and again inside gate invocations 1 and 3.

## Control

The separate negative control ran at 02:02:34Z through the same trusted runner
and common outer lock, against the repaired clone at the same commit. It printed
`CONTROL PASS`: the corrupt candidate and both realistic degradations were
rejected while the public anchors passed. It ran no timing, as specified. See
[control.log](runs/minicpm-flow21-v3-calibration-r3/control.log).

## Optional stock profile

Run at 02:04Z under the common lock, stock public variant, two cases, with
section barriers. These are instrumented diagnostic envelopes, not candidate
shares, not removable time and not acceptance evidence:

| case | prompt tokens | prefill ms | median decode ms | host-construction share | decoder-only prefill ms | full-lm-head prefill ms | peak bytes |
|---|---|---|---|---|---|---|---|
| tool-zh-search | 342 | 945.79 | 52.42 | 3.76% | 456.68 | 55.71 | 5,363,043,108 |
| retrieve-en-exception | 2029 | 2937.68 | 53.72 | 3.61% | 2629.53 | 313.77 | 6,270,284,908 |

The first decode step of the first case is an outlier (`evaluate_readback_ms`
120.5 ms against about 50-59 ms for the rest); medians are reported above. The
profile is retained at [stock-profile.json](runs/minicpm-flow21-v3-calibration-r3/stock-profile.json)
and [stock-profile.log](runs/minicpm-flow21-v3-calibration-r3/stock-profile.log).
It supplies no current-candidate speed claim.

## Hypothesis, recipe and memory

The sole hypothesis was the contract's unchanged-candidate A/A usability on the
current boot. The observed failure leaves it untested; it is neither falsified
nor supported. No source lever or candidate was authorized or attempted, so
there is no held or rejected optimization mechanism to record.

Consulted `recipes/INDEX.md`, the MiniCPM entries in `EXPERIENCE.md`, and
`recipes/growing-window-ramp-cost-is-first-touch.md`, plus the required skills
listed in TASK section 1e from dispatch Git source
`206ec958faf76750c183b90ba3dfad38ae36ba69`. The recipe is classified
`NOT_APPLICABLE` because no paired arm ran: the run produced no empirical test
of its prewarm lesson, and this report does not claim its CUDA first-touch cause
on Metal. The prewarm lesson itself (each arm warms the complete suite once
before its measured pass) remains part of the registered collector and was not
changed. Previously rejected source mechanisms were not retried.

The trusted submission preflight returned `not_configured` as at dispatch
([submission-preflight.json](runs/minicpm-flow21-v3-calibration-r3/humanize/submission-preflight.json));
there was no external evaluator best action to query. No locally observed
candidate was promoted to best. The dispatch base remains the only measured
source state.

## Cost, cleanup and handoff

Dispatch was at 01:44:28Z and the pinned deadline is 03:44:27Z. The work in this
report occupied about 31 minutes: CPU checks and lock probe at 01:47Z, semantic
collection and review at 01:47-01:48Z, gate invocations at 01:48-01:58Z, control
at 02:02-02:03Z, stock profile at 02:04Z, closeout smokes at about 02:13Z. Well
under the 120-minute worker wall, with report time reserved.

All model jobs ran under the one common Metal lock; the lock was never nested.
At closeout the recorded worker job PIDs (24790, 28392, 28611, 31813) are gone
and no model is resident. The humanize worker process (22516) is the controller
of this session, not a model job. At 02:10Z the common lock file was held by
PID 31749, whose working directory is `/Users/haiyan-mini/Agent4Kernel/mlx-model-baselines`;
that process is not one of this worker's recorded jobs. This worker did not
signal, inspect further, or interfere with it; the observation is recorded in
[closeout-cleanup.log](runs/minicpm-flow21-v3-calibration-r3/closeout-cleanup.log)
because the campaign expects one measurement owner.

No package was installed, upgraded or removed; the shared venv and stock
site-packages were not mutated. No CUDA vendor probe ran and
`CUDA_VISIBLE_DEVICES` was never overridden; the lease value is `0`. No
downloads, oracle captures or anchor freezes occurred. The temporary shared
clone used for the staging experiment lives only under TMPDIR and is not archive
payload; its setup is recorded in
[gate-repo-setup.log](runs/minicpm-flow21-v3-calibration-r3/gate-repo-setup.log).

The required round record uses outcome `blocked`, candidate
`enginetailor/models/minicpm/engine.py`, evidence
`runs/minicpm-flow21-v3-calibration-r3/gate-v2-final/paired-calibrate-1792547890522595000/receipt.json`,
parent seed `206ec958faf76750c183b90ba3dfad38ae36ba69`, and blocker
`worker-seatbelt-denies-controller-git-worktrees`. The worker handoff check
follows this report; its output is retained separately.

## Reopen trigger

Reopen only when the trusted controller establishes that this worker execution
context may write the controller `.git/worktrees` path that `paired.py` uses,
or when the trusted collector is changed to place its detached worktrees in an
allowed directory. Preserve the failed `gate-v2-final` directories and every log
above. A resume must not reuse a spent draw unless root confirms this draw is
unspent, must not edit the gate or oracle, and must still run the complete
registered acceptance set on the unchanged dispatch HEAD. No retry, new
experiment or clock extension is authorized by this report.

TASK-DONE minicpm-flow21-v3-calibration-r3
