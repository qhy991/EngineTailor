---
slug: minicpm-astra-os2701-calibration
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: A/A calibration incomplete after outer SIGINT; no complete performance acceptance result
metric_name: equal_category_geomean_request_latency_ms
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_performance_final
precision: bf16
recipe_outcomes: feedback-rollout-gate-length-must-match-production=HELD;cross-backend-norm-rope-cast-parity=HELD;autoregressive-rollout-compounds-fusion-drift=NOT_APPLICABLE
direction_id: minicpm-astra-os2701-calibration
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The sole unchanged-source ON A/A attempt terminated on outer signal 2 after17of40 arms; trusted reducer refuses the incomplete set despite own quality/control and complete32 canonical semantic reviews passing.
direction_evidence: RESULT.md,runs/minicpm-astra-os2701-calibration/aa-incomplete-audit.json,runs/minicpm-astra-os2701-calibration/aa.log,runs/minicpm-astra-os2701-calibration/quality-audit.json,runs/minicpm-astra-os2701-calibration/partial-occurrence-review.json
direction_reopen_trigger: Manager must identify and resolve the external interruption and obtain explicit authority for a separately registered replacement; this failed draw must never be resumed, redrawn, or relabeled complete by this worker.
summary: Archive-only STOP with quality/control PASS,32 canonical answers reviewed and544 actual outputs reviewed; full40 calibration is incomplete and admits no source, gain, default-ON or floor transfer.
---

The bounded task ends **STOP, calibration incomplete**. The registered quality
gate and corrupt-output control pass, but the single prospective A/A draw
terminated after **17 of40 arms**. Its log reports `acceptance runner: FAIL —
outer signal 2` and `source arm failed; preserve every emitted raw observation;
no redraw`. The process exited1 at2026-10-08T01:25:43.788114Z. No complete
`aa.json` or `PERFORMANCE_SOURCE_MEASUREMENT_JSON` receipt was produced.
The cause of the signal is not established. At inspection, the supervisor
still recorded this worker as running with the original02:30:20Z deadline;
there was no campaign abort event. This is not evidence of a numerical
regression, statistical failure, timeout, or a new source defect.

TASK.md explicitly requires preservation and an honest incomplete result when
the one draw fails. No redraw, appended replacement arms, trimming, optional
stopping, shortened acceptance set, clock extension, or source trial followed.
The required set remains40 arms/ten counterbalanced ABBA/BAAB quartets and1280
outputs. **736 required occurrences are absent**, so this result cannot satisfy
floor0.2 calibration or admit a later source comparison. The trusted reducer
was run on the preserved17-arm prefix and refused it with:
`source study requires explicit OFF/ON and forty complete sixteen-case arms`.
No favorable statistic from the prefix replaces that refusal.

## Source, environment and command binding

HEAD and `.task-base` are both
`df22b0b8cf10bd820643a0b5325a33b53b99b32b` on
`task/minicpm-astra-os2701-calibration`. Tracked source and index diffs are empty;
there are zero source edits, source candidates, or commits. The measurement
contract has no permitted source paths. All helpers and evidence remain
untracked/ignored under `runs/minicpm-astra-os2701-calibration/`; this report is
uncommitted. No controller campaign state was written, and no task was dispatched.

The target remains MiniCPM5-2B revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, official BF16 DSpark revision
`114a20fdbf53220712c7fbdd7dccddbf1dedebb4`, Apple M4/16GiB,
BF16 batch1/ctx4096/output256, the same sixteen bilingual real questions and
four equal categories, native greedy nonthinking template, fresh KV and natural
EOS. Manual ON retains seven genuine proposals, lookup=False and default OFF.
No CUDA probe, device selection, package install, checkpoint download, precision
change, profiling, or kernel optimization was attempted.

Trusted MAIN `performance_contract.require_frozen()` passed before collection
and in the final audit. Frozen original SHA is
`118c1d5ea8abe079d31c3704b14bae22d34a6c563b257fb0ea45a2ade4640cc3`;
numerical oracle SHA is
`0af8bbe9316a9b72df0d69a1ddc830bc355c8dca8947b03a857efa598d29090c`.
`integrity-before.json` and `integrity-after.json` match for all577 installed
MLX/MLX-LM source/extension/header/shader files, all41 package versions,
source, producer and corpus hashes, and the dispatch-owned CUDA_VISIBLE_DEVICES=0.
The venv remains `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`,
Python3.14.3, MLX0.31.2 and MLX-LM0.31.3, on
`macOS-27.0.1-arm64-arm-64bit-Mach-O`. No environment repair was performed.

The compiled contract has warnings=[] but its benchmark argv/string retains
only the lock-run prefix; TASK.md's folded continuation supplies the required
child command. This ambiguity was resolved from the immutable TASK without
editing it or the compiled contract. The executed single benchmark was:

```sh
python -P /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python -P /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/minicpm/bench_performance_pair.py --runtime-worktree . --selection=on --calibrate --output runs/minicpm-astra-os2701-calibration/aa.json
```

`python` resolved to the pinned venv. Every model job acquired the same common
Metal lock once: acceptance runner wrapped once, semantic collector owning its
lock, benchmark wrapped once. No other heavy job ran alongside the draw.
Absolute scripts used safe-path locally; local uninstalled `python -m` calls
did not inherit a global safe-path setting. The exact argv/timestamps are in
`collection-events.jsonl` and `continuation-events.jsonl`.

Dispatch was01:00:20Z; immutable worker deadline is02:30:20Z. Collection used
an earlier02:19:20Z cutoff to reserve11 minutes for reporting and handoff.
The attempted draw ran01:10:00.963562Z–01:25:43.788114Z. Its interruption was
well before both cutoffs. The original deadline was never changed.

## Quality and complete canonical meaning checks

Trusted MAIN acceptance_runner executed the exact registered faithful and
negative-control commands against this worktree. The gate printed **GATE PASS**;
the corrupt-output run printed **CONTROL PASS**.

| Path | Overall | English | Chinese | Corrupt control |
|---|---:|---:|---:|---:|
| Untapped OFF |430/433 =99.307159%|262/262 =100%|168/171 =98.245614%|0/433|
| Tapped T1 |430/433 =99.307159%|262/262 =100%|168/171 =98.245614%|0/433|
| Multirow block |430/433 =99.307159%|262/262 =100%|168/171 =98.245614%|0/433|

All22 state edges are present in both raw runs, including accepted-prefix0/3/7,
replacement/bonus/model-derived EOS, budgets1..9, fresh/reversed/repeated
request isolation, valid4096 span and overflow rejection. Raw evidence is
`gate.log`, `control.log` and the source/authority-bound `quality-audit.json`.
This registered gate checks quality; its PASS does not certify a paired study.

The first ON semantic launch failed before candidate inference because `-P`
on the parent was not inherited by its child Python: the documented local
profile.py shadowing surfaced as an AutoTokenizer import error. A CPU import
check with local PYTHONSAFEPATH=1 succeeded without changing dependencies.
The failed collection is retained byte-for-byte in `semantic/failed-import/`.
The fresh successful collection is retained in `semantic/recovered/`; exact
successful collector artifacts were copied to the required `semantic/` names,
with hashes and old/new provenance in `semantic-recovery-copy-manifest.json`.
The original failed log also remains at `semantic/candidate.log`; the successful
full log is `semantic/recovered/candidate.log`. No frozen original was rewritten,
and no timed A/A arm existed at the time of this launch recovery.

I read all32 complete original/candidate pairs and recorded named fresh
judgments in `semantic/review.json` and `semantic-off/review.json`.
OFF has16 exact matches. ON has12 exact matches and four non-regressing changes:

| Case | Original excerpt → ON excerpt | Judgment |
|---|---|---|
|code-zh-fix|“This returns a new sorted list” → “This function returns a new sorted list”|Same sorted(items) code and non-mutation claim.|
|code-zh-review|“反例输入：x = None。” → “反例输入：x = 0。”|The original erroneous equivalence claim remains;0 is a valid distinguishing counterexample, improving the prior ineffective None example. The remaining error is not labeled correct.|
|retrieve-zh-exception|“无法进行文档分区的重建” → “目前无法进行任何重建操作，直到该异常解除”|Both retain Mira, restored snapshot/checksum requirements and the input's no-rebuild-until-clear restriction.|
|retrieve-zh-table|`["B", "C"]` → `["B=检查缓存，负责人陈","C=修复路径，负责人周"]`|Retains exactly incomplete B/C and fills in the task descriptions and owners requested by the prompt; remains JSON without extra prose.|

All canonical answers finish with EOS. Existing mistakes, including dry_run=false,
the false equivalence claim, ignored Chinese directory correction and incomplete
paths/plans, were explicitly distinguished from newly introduced regressions.
Full answers, tokens, finish reasons, prompts, hashes, reasons and changed-answer
assessments remain in the paired artifacts. Both trusted --check-review commands
passed; see `review-on-check.log` and `review-off-check.log`.

## Failed calibration evidence and actual-output review

`aa.log` retains the whole attempt, stdout/stderr, all17 complete arm records,
all544 occurrence payloads, both raw row representations and the terminal error.
`aa-partial.json` is an explicitly **incomplete CPU extraction**, never a
substitute for the absent collector-produced `aa.json`. It retains all17 arms
in order: four full quartets plus the first base arm of quartet4. No partial
next-arm answer was emitted.

All544 actual outputs—272 warmup and272 measured—map by exact complete
token/text/finish payload and source-bound identity to16 fully read canonical
answers. `partial-occurrence-review.json` retains the16 unique original/output
pairs, actual named verdicts, hashes and all544 ordered quartet/position/role/
warmup occurrence mappings. The trusted full-payload review validator accepted
this coverage of **observed outputs only**. It makes no claim for the736 missing
outputs. `aa-incomplete-audit.json` records the trusted40-arm reducer refusal.

Registered before→after latency, paired ratio, confidence interval, per-case
ratios and aggregate TTFT/proxyTPOT guard results are **unavailable**. They were
not inferred from a shortened study. Individual completed-arm request metrics
range1050.221180–1153.068415ms and are retained only as partial diagnostics;
these are not a calibrated comparison or speedup. Internal TTFT and the
completion-normalized TPOT proxy remain explicitly distinct from emission/HTTP
metrics.

Observed lifecycle peak is6,631,591,054 bytes, below16GiB. Retained whole-host
swap counters are valid and nondecreasing: Swapins218866→323968 and
Swapouts643292→741513. Paging increases were preserved as telemetry and did
not cause a quiet-window or zero-swap veto. These observations cover the17
collected arms only, not the missing23.

## Memory, checks and disposition

Consulted recipes/INDEX.md, EXPERIENCE.md, the three registered recipes, and
the current campaign OBJECTIVE/PLAN and CALIBRATION-TRANSFER-AUDIT.json.
The falsifiable hypothesis was that SAME-source manual ON would satisfy the
prospective A/A interval-containing1, absolute median deviation<=0.03, every
case ratio<=1.03, defined TTFT/proxyTPOT ratios<=1.03 and memory/telemetry rules
after the OS change. It remains unestablished because the draw is incomplete.
The measured bottleneck motivating this task is the environment-proof mismatch,
not a kernel headroom claim. TASK forbids profiling and source optimization;
no generic Qwen/CUDA profiling workflow was substituted.

- `feedback-rollout-gate-length-must-match-production=HELD` at measurement-policy
  scope: natural EOS/max256 and full state checks were retained, and17 arms
  were explicitly refused as a replacement for the required40. This is not a
  new shape-changing kernel result.
- `cross-backend-norm-rope-cast-parity=HELD` at preservation/requalification
  scope: the selected BF16 cast/order source is unchanged and all three paths
  pass the current-environment oracle gate. No isolated cast fix or transferable
  new kernel gain is claimed.
- `autoregressive-rollout-compounds-fusion-drift=NOT_APPLICABLE` as a mechanism
  experiment: no fusion, reassociation or other source rounding change was
  attempted. Its warning informed retaining independent numerical and complete
  observed-answer checks rather than treating free-running identity as the gate.

Initial and final CPU smoke pass. Final persistent evidence is
`smoke-final.log`; trusted oracle guard passes in `guard-final.log`.
Trusted MAIN task-contract verification passes in `contract-check-trusted.log`.
Earlier local contract-check attempts used the older dispatch-base registry or
an absolute script without its package root; their failed logs are preserved
but are not the registered controller authority. No judge or registry was edited.

No new generalizable source mechanism was tested, so no recipe or source commit
is fabricated. Default remains OFF. No calibration transfer, source qualification,
gain admission, target delivery, or scientific closure is claimed. Reopening
requires a manager decision under fresh explicit authority after diagnosing the
interruption; the current task may not redraw. The worker finishes the required
failure-preservation/report/handoff path within the original deadline.

TASK-DONE minicpm-astra-os2701-calibration
