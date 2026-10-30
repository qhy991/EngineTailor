---
slug: minicpm-metal-direct-clock-canary
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: valid_public_command_buffer_clock_records
metric_after: 8
metric_direction: higher
metric_level: L1
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: mixed
fp8_baseline_attr:
recipe_outcomes:
candidate_commit: 705aa2a639c2903e4fa2becb5fdd6475c8214ac3
direction_id: minicpm-metal-direct-clock-canary
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: All eight synthetic public-clock records are valid and incumbent quality passed; the archive-only diagnostic admits no source and establishes no model attribution.
direction_evidence: RESULT.md,runs/minicpm-metal-direct-clock-canary/clock/result.json,runs/minicpm-metal-direct-clock-canary/clock-independent-audit.json,runs/minicpm-metal-direct-clock-canary/semantic/receipt.json,runs/minicpm-metal-direct-clock-canary/resource-cleanup.json
direction_reopen_trigger: Only a separately reviewed and registered bounded production-observer task may establish real-model attribution; no redraw of this consumed synthetic canary.
summary: Synthetic public clock readiness succeeds at eight of eight records with incumbent gate control and fresh sixteen-case semantic review green; STOP and archive only.
---

The single registered synthetic canary succeeded: ready=true, returncode=0,
valid_records=8, expected_samples=8. Separate CPU inspection of every raw record
also finds eight valid, zero missing and zero zero-clock records. All samples
completed with status4, finite output, positive ordered GPU clocks, exactly
recomputed spans and host containment even without tolerance slack. Probe and
driver stderr are empty.

Disposition is the mandated STOP / measurement / archive_only, default_on:false,
strategic_merge:false. The readiness SLA is met; win_bar_met remains false
because this task requires STOP and admits no source/WIN. Candidate equals
dispatch705aa2a639c2903e4fa2becb5fdd6475c8214ac3. No source/test/runtime-recipe,
tracking or report-only commit was made. The source remains qualified and the
broader research incomplete. model_bottleneck_attributed=false.

## Authority, clock and trusted incumbent

Read .task-contract.json first, then TASK.md and AGENTS.md. V2 has no legacy
warnings or unknown benchmark fields. Fixed target is MiniCPM5-2B / Apple M4 /
longctx-v1-b1-ctx8320-o128. The intake's older agent-v1 metadata does not replace
that workload. The separate fresh16-agent suite retains ctx4096/o256.

Original deadline remains **2026-10-29T05:37:10Z**, including setup, lock waits,
collection, report and supervisor-observed handoff. No clock/count reset.
Canary ran05:11:09.844Z..05:11:10.727Z; model checks ran sequentially
05:11:22.935Z..05:13:07.915Z. Reporting retains ample reserve for a supervisor poll.

Trusted submission_preflight ran from this worker's permissions and returned
not_configured: trusted-judge.json is absent, so no external evaluator best
action exists. This is not called preflight PASS. Current trusted campaign
integration_head705aa was reconciled with its exact independently green compose-2
qualification: status=complete, green=true, returncode=0,
source_tools_unchanged=true. Both raw-stream hashes were checked.
trusted-preflight.json and verified-incumbent.json retain this reconciliation.
runs/LATEST.md and prior runs/handoffs were absent at entry; trusted controller
receipts and archived handoffs supplied the history.

Read CONTRIBUTING, PHILOSOPHY and ARCHITECTURE. TASK explicitly makes local
controller TRACKING.md sufficient and forbids remote issue/Project/PR/push and
root tracking changes. That task-specific boundary was followed.

## Memory, evidence and hypothesis before execution

Skimmed recipes/INDEX.md and relevant MiniCPM/Metal EXPERIENCE entries; read
REPLAN-AFTER-THREE-STOPS.md, public-metal-clock-api.md, CPU review and its actual
preparation job/result/acknowledged handoff. The prior STOP chain includes a
successful qualification; it is not three equivalent failed speedup draws or
scientific saturation. Rejected GQA/window1 trials were not redrawn.

Consulted metal-shader-registration-history: NOT_APPLICABLE because this task
has no Instruments capture, raw PC samples or name-recovery preconditions.
Its requirement for real attribution prevented treating compile/help/clock
availability as shader evidence. Compiled recipe_ids=[] requires no structured
recipe outcome for this undeclared consultation.

Applied enginetailor-profiling, measurement-design and its Metal reference,
metal-profile-report with collection/analysis, and acceptance. The prior
Instruments route aborted in XRAugmentationManager before capture/export after
successful corrected-input compilation. Its deeper cause remains unisolated.

Top model kernels, wall share, physical bandwidth/clocks, model GPU-busy and
recoverable headroom remain **unknown**. Qwen/CUDA tools and the CUDA vendor
probe are inapplicable. This is a distinct readiness diagnostic, not a model
speedup experiment or successful model profile.

One lever: reuse the immutable reviewed binary's public post-completion
GPUStartTime/GPUEndTime API. hypothesis.md predates execution: all eight fixed
sequential synthetic4MiB buffers must yield completed, positive finite GPU
host-clock records inside independent host bounds under this worker fence.
Any missing/zero/nonfinite/status/bound failure falsifies readiness; no retry.
Both exact Python helper and Swift source were inspected first, never edited,
recompiled, replaced or rerun.

## One exact canary and provenance

Executed compiled benchmark repeats=1, direction=higher, using pinned absolute
ENGINETAILOR_PYTHON inside orchestrate.lock_run holding BOTH
/tmp/enginetailor-metal.lock and
/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock:

~~~text
python /Users/haiyan-mini/Agent4Kernel/et-minicpm5-ane-ctx/EngineTailor/campaigns/minicpm5-m4-decode-20261029/preparation/direct_clock_readiness.py --binary /private/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/minicpm5-probe-cpu-mcf1d506/st_probe --binary-sha256 ed150f21783b8dbe6d44d0660cfb6203b49e2b9d7ee60bcf2339704025e0983b --out runs/minicpm-metal-direct-clock-canary/clock --expected-commit 705aa2a639c2903e4fa2becb5fdd6475c8214ac3 --samples 8
~~~

clock-driver.json preserves interpreter/argv/PID/start/end. Both locks were free
before launch. No model was loaded by this job; lsof found no snapshot holders,
and prior archived cleanup reported no retained model. The exact helper/binary
ran once. All raw timestamp records and stdout/stderr remain in clock/.
clock-independent-audit.json recomputes status, finite/order/span, sample order
and strict host bounds without GPU execution or a new acceptance rule.

Recorded external/preparation content bindings in input-bindings.json, verified
before and after collection:

- direct_clock_readiness.py: d4bf490fbd7fac5b1b104e8d1baadadfb462c6a393fac93dca2ad51ac842640a
- direct_command_buffer_clock.swift: b5e0d92c7d95fceee7dd0b68c6f24277ec11b84d3ff1690ebe2c4ee24b596684
- public-metal-clock-api.md: db180619f3e19a05e6d9dab42507e51210ce97c10a9cdd16c10745ab2aa0d416
- metal-direct-clock-cpu-review.json: b3d0b803a7f87987df90ffbee5b609073568f700c15433d8ff25325024fecab0
- job.json: d6771c17c0d8fadcef83ca3e064bdaab5114e145e1c8fa9af713d7baea2b3899
- result.json: f2add1bfd7b0266650893cbfb4f3718596801a6053f2807cca06b07f181b84fd
- handoff.json: 6755b280c4e017874f2660b91bb6e231a08f97aee88aff2e5c5315764d4d0ef8
- st_probe: ed150f21783b8dbe6d44d0660cfb6203b49e2b9d7ee60bcf2339704025e0983b

The manager acknowledgement binds the successful CPU preparation result/review;
that preparation proved compilation only. This worker run supplies actual
synthetic API readiness. The manager-owned external binary is retained untouched.

There was no measured before-count baseline, so no artificial0->8 comparison.
The absolute metric is8/8 against the prospective8-record requirement. No model
benchmark or model speed before/after values are reported. Command-buffer spans
are not shader time, model GPU-busy, physical traffic, host-idle proof or
removable end-to-end cost.

## Incumbent quality and environment

Initial smoke ran first and passed. Logged initial/final smoke and initial/final
trusted source guard all PASS. No oracle/judge/target source changed. All45 pins
match immutable environment-ane.lock: Python3.13.3, MLX0.31.2, MLX-LM0.31.3.
Model SDKROOT remains /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk.
No environment/package/site-packages/global SDK/fence/permission changes,
install/download or CUDA visibility override occurred.

After the one canary, ran unchanged commands once each under both locks:

~~~text
python -m enginetailor.models.minicpm.gate_ane --variant=candidate
python -m enginetailor.models.minicpm.gate_ane --variant=candidate --negative-control
~~~

**GATE PASS**, **CONTROL PASS**. Confident-position agreement1.0 overall/en,
103 positions at1K and89 at2K, zero confident flips. Candidate relative-RMSE
0.021166676717740182/0.019844648415486745; worst-position error
0.056196421816700516/0.04173214645315714. Public passes frozen anchors; both
realistic degradations and corruption are rejected. This gate covers its two
oracle-covered cells, not a new long-context FP32 guarantee.

Cited existing exact705aa six-cell/full-answer qualification and four-long-cell
diagnostic rather than rerunning the registered model benchmark. Trusted
long-numeric-completeness-resolution records512 finite checked positions,
511 top1 matches and all four reference arrays finite/hash-valid, with no new
threshold. Controller references:
campaigns/minicpm5-m4-decode-20261029/independent-verification/minicpm-decode-compose-2/20261029T035440.975408Z-1b637df2/receipt.json
and runs/minicpm-decode-compose-2/evidence/long-diagnostic.json.
verified-incumbent.json binds the provenance.

## Fresh semantic collection and complete review

The absolute trusted semantic_compare.py collected this candidate afresh on
705aa versus frozenbc6f948b11d3a3ce76e40cfae7a9d59bff08ad46/public. The original
corpus was reused unchanged, not regenerated. Same fixed16-agent suite/prompt
IDs, greedy non-thinking, ctx4096, maximum256 tokens, checkpoint EOS.

Archived resource monitor and inherited-FD semantic adapter were reused as
documented in artifact-reuse.json: output slug, original task deadline and
canary-receipt precondition are the only adaptations. Both locks remain held;
the adapter uses the inherited canonical descriptor rather than reopening the
already-held lock path. No trusted collector/tool source was changed.

Reviewer **Codex /root worker minicpm-metal-direct-clock-canary** read every
complete pair and all three changed-case prompts:13 identical,3 equivalent,
zero pending/uncertain/regression. All16 finish at EOS, zero replacement
characters/unexpected controls. Differences:

- code-zh-fix: same return sorted(items) function. Original “This returns a new
  sorted list without modifying the original.” adds only “function” after
  “This”. Behavior and no-mutation claim are unchanged.
- retrieve-zh-exception: “目前由于该异常未解除，无法进行文档分区的重建。”
  becomes “目前无法进行任何重建操作，直到该异常解除。” Mira and restored-snapshot/
  checksum conditions are preserved. The supplied local-index exception
  explicitly says “Do not rebuild while this exception remains open”, so this
  wording introduces no new restriction beyond that rule.
- history-en-plan: “3. Finalize and commit.” becomes “3. Update docs if needed.”
  Both retain review, offline validation and /workspace/atlas/docs/cache.md.
  Committing was not requested, so removing that unsolicited step loses no
  requirement. Neither explicitly restates proposal-before-edit; that omission
  already existed in the original.

Identical code-zh-review's contradiction and code-en-fix's imprecise description
remain original model errors, not introduced regressions. This is relative
semantic judgment, not factual certification of the originals.

Full output/token pairs, corpus/suite/settings/source binding and structured
review are retained in semantic/. Trusted --check-review prints
**SEMANTIC REVIEW ACCEPTED**, saved in semantic-validation.log. It validates
binding/coverage, not the independent truth of agent semantic judgment.

## Resources, cleanup and decision

Preserved12GiB per-process footprint,4GiB swap-growth,8GiB disk guards and
original deadline/report reserve. All three stages exit0 with no resource stop.
Maximum observed process footprint 9157170312 bytes; swap growth0MiB;
minimum free disk 45741137920 bytes; maximum thermal pressure0. No owned process
or descendant remains. Both locks are verified released; no raw clock-directory
holder remains. quality-stages.json and resource-cleanup.json retain samples
and cleanup results. No failed evidence was replaced or removed.

All report/evidence stays present and ignored/untracked. No runtime variant
was introduced, so no new VERDICT docstring applies. Transferable local
observation is saved with hypothesis, evidence and independent-acceptance limits
under runs/minicpm-metal-direct-clock-canary/recipes/public-command-buffer-clock-readiness.md,
not added to the live recipe portfolio.

STOP ends this completed archive-only task. Synthetic clock access is supported;
production physical/common profiling coverage remains incomplete. Only a new
manager-reviewed/registered bounded production observer can establish real-model
timestamp/source/step attribution while preserving graph/state/numerics and
existing lock/resource/deadline rules. This report grants no new trial, capture,
source promotion or saturation claim.

TASK-DONE minicpm-metal-direct-clock-canary
