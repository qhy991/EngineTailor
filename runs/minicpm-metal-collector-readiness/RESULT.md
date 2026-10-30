---
slug: minicpm-metal-collector-readiness
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
candidate_commit: 705aa2a639c2903e4fa2becb5fdd6475c8214ac3
dispatch_commit: 705aa2a639c2903e4fa2becb5fdd6475c8214ac3
metric_name: synthetic_shader_interval_rows
metric_direction: higher
metric_level: L1
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: mixed
fp8_baseline_attr:
recipe_outcomes: metal-shader-registration-history=NOT_APPLICABLE
direction_id: minicpm-metal-collector-readiness
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The one fixed attempt compiles and binds its template successfully, but xctrace record aborts in XRAugmentationManager preflight with returncode -6, leaving no valid capture or export.
direction_evidence: RESULT.md,runs/minicpm-metal-collector-readiness/collector/result.json,runs/minicpm-metal-collector-readiness/collector/record.stderr,runs/minicpm-metal-collector-readiness/resource-cleanup.json,runs/minicpm-metal-collector-readiness/semantic/receipt.json
direction_reopen_trigger: A separately reviewed collector must demonstrate working bounded capture and named parsed shader intervals within the existing worker fence; any further attempt requires a newly registered task, without redrawing this spent attempt or changing the original clock.
summary: Archive-only STOP; matched helper inputs compile, Instruments record aborts, unchanged705aa incumbent gate/control and fresh16-case semantic review pass.
---

# Collector readiness STOP; unchanged incumbent remains qualified

Exactly one registered synthetic canary was attempted. Swift compilation and
task-local template binding succeeded, but Instruments aborted before producing
a valid capture. No export or usable shader interval table exists. The target
remains **705aa2a639c2903e4fa2becb5fdd6475c8214ac3**, equal to dispatch HEAD.
No source, test, runtime variant, oracle, gate, stock package or tracked recipe
was changed or committed. This measurement/archive_only task admits no source
and changes no default. No model performance gain is claimed.

## Authority, verified incumbent and environment

The compiled v2 contract was read first, followed by TASK.md and repository
instructions. Its authoritative target is MiniCPM5-2B snapshot
f97400052a43d642bbc6e9975e2397e3ae6a6b52, Apple M4/16GiB,
longctx-v1-b1-ctx8320-o128; the metric is synthetic_shader_interval_rows,
higher, one repeat. Contract warnings are empty: no legacy unknown was filled
by guesswork. The nested ecosystem intake retains agent-v1 metadata; that does
not expand this read-only longctx consumer's task or authorize a model benchmark.

The original dispatch deadline remains **2026-10-29T05:15:04Z**, including setup,
lock waits, collection, review, reporting and supervisor-observed handoff.
The 35-minute allowance was not extended or restarted. The campaign's separate
original end10:52:17Z is not a worker extension. This one canary ran from
04:42:19.493160Z to04:42:22.479728Z; incumbent quality collection ran sequentially
from04:44:36Z to04:46:21Z. No failed trial was redrawn.

The trusted worker-side submission preflight was invoked under these execution
permissions and returned **not_configured**: trusted-judge.json is absent, so
there is no external evaluator best action to call. This is not labeled a
preflight PASS. Instead, the controller's current integration_head was reconciled
with the independently green exact-tip compose qualification and its immutable
receipt/hash/raw stdout/stderr. It verifies705aa, rather than assuming HEAD is
best. See verified-incumbent.json. runs/LATEST.md and runs/handoffs did not exist
at entry; trusted current campaign records and archived compose evidence were
used instead of inventing a prior handoff.

The exact runtime interpreter is
/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-ane-venv/bin/python,
Python3.13.3, MLX0.31.2/MLX-LM0.31.3. Model SDKROOT remains
/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk throughout. The helper alone
receives DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer and its existing
MacOSX27.0.sdk, with private writable caches in a fresh task-owned TMPDIR directory.
No global xcode-select change, install, download, venv mutation, CUDA vendor probe,
GPU selection or CUDA_VISIBLE_DEVICES override occurred.

CPU-only doctor ran from this worker's own permissions with explicit full Xcode:
all six tool-start/help probes exit0 and all stderr files are empty. Xcode is27.0,
build27A266a. Its successful template listing does not itself prove a record can
start. host_check's default-toolchain note saying xctrace unavailable is narrower
than this explicit-Xcode evidence; neither result is silently substituted for
capture success. Host, doctor, helper input digests and trusted CPU-preparation
review bindings are preserved under this run. The controller's CPU-only
preparation job/result/handoff and review were read before collection.

## Memory, hypothesis and one measured attempt

Read recipes/INDEX.md, relevant MiniCPM EXPERIENCE entries, the
metal-shader-registration-history recipe, Metal profiling collection/analysis/
shader-timeline references, measurement-design and its Metal reference, and the
profiling skill. Earlier failed collector evidence was consumed. No old model
candidate, timing draw or capture was repeated. The newly reviewed input repair
is a combined matched-SDK/private-cache change, not isolated root-cause proof.

The falsifiable readiness claim is that these existing helper inputs permit the
same installed four-second probe to compile under this worker fence; working
capture and named-row export are separate required observations. Public Xcode
and Metal APIs, the existing Swift probe and existing template binder were reused.
No kernel speedup lever was authorized or implemented. Model top kernels, wall
share, physical bandwidth/clocks and recoverable headroom remain **unknown**.
See hypothesis.md and the archive-only mechanism note under recipes/.

The benchmark argv below was run once with the pinned absolute interpreter,
inside the standard orchestrate.lock_run owner holding BOTH
/tmp/enginetailor-metal.lock and ~/.cache/enginetailor/metal-measure.lock:

```text
python /Users/haiyan-mini/Agent4Kernel/et-minicpm5-ane-ctx/EngineTailor/campaigns/minicpm5-m4-decode-20261029/preparation/metal_collector_readiness.py --out runs/minicpm-metal-collector-readiness/collector --expected-commit 705aa2a639c2903e4fa2becb5fdd6475c8214ac3 --developer-dir /Applications/Xcode.app/Contents/Developer --helper-sdk /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.0.sdk --work-seconds 4 --window-seconds 10
```

| Readiness stage | Actual observation |
|---|---|
| tool_starts | true; xctrace template listing exits0 in0.678s |
| compile | PASS; exits0 in1.919s, binary exists, compiler stdout/stderr empty |
| template binding | PASS; exits0 in0.043s; current registry4294968810 replaces stale4294969679; only counterdeviceinternal/shaderprofiler changed |
| record | FAIL; returncode-6 (SIGABRT) in0.329s; not a timeout |
| capture_valid | false; no trace exists |
| export_parsed | false; exports were not run without a valid capture |
| named_probe_seen | false; unavailable, not evidence of absent executed GPU work |
| shader_interval_rows | helper records0 as its initialized unavailable-data sentinel; no table was collected |
| bottleneck_attributed / ready | false / false |

The complete record stderr is:

```text
Assertion failed: (_coreForNextRun != core), function -[XRAugmentationManager resetAnalysisCoreForPreflight:], file XRAugmentationManager.m, line 90.
```

Every subprocess stdout/stderr and exit status was inspected, including zero-exit
stderr. The helper itself exits0 after preserving the failed readiness result;
that is not a successful capture. No parsed before/after row metric or model
latency comparison is available, so none is invented. Empty export data cannot
establish GPU idle time, shader cost, a physical ceiling or hardware impossibility.

The consulted recipe's name-recovery mechanism is NOT_APPLICABLE because its
required valid capture/raw-PC-sample preconditions were never reached. Its
requirement for actual named rows prevented a false success based on help or
compile alone. No new runtime variant exists, so no VERDICT docstring is required.

## Incumbent correctness, independently separate from readiness

Initial, post-script and final CPU smoke PASS; initial and final trusted source
guards PASS. The fixed registered model commands ran once each under both locks,
using the model's original SDK/environment:

```text
python -m enginetailor.models.minicpm.gate_ane --variant=candidate
python -m enginetailor.models.minicpm.gate_ane --variant=candidate --negative-control
```

They print **GATE PASS** and **CONTROL PASS**, respectively. Confident-position
agreement is1.0 overall/en:103 positions at1K and89 at2K, zero confident flips.
Candidate relative-RMSE is0.021166676717740182 at1K and0.019844648415486745 at2K;
worst-position values0.056196421816700516 and0.04173214645315714. The public
passes frozen anchors; 2x-public-error, public-x1.03 and corrupt output are rejected.
These two oracle-covered short cells do not newly establish an FP32 long-context
quality guarantee.

The unchanged current-tip four-long-cell/512-position numerical diagnostic and
full six-case qualification already exist in the independently verified compose
archive. Controller long-numeric-completeness-resolution.json records511/512
top1 matches and finite per-position errors, without a new threshold. These exact
705aa results are cited in verified-incumbent.json; the six-cell model benchmark
was not rerun and its historical performance numbers are not this canary's metric.

Fresh trusted absolute semantic_compare collection ran on705aa against the
unchanged original bc6f948b11d3a3ce76e40cfae7a9d59bff08ad46/public corpus, using
the fixed16-agent suite, candidate variant, greedy non-thinking,256-token maximum,
4096 context and checkpoint EOS. The archived inherited-lock adapter was reused
with only the task output directory/docstring changed, preserving both locks
without reopening them. artifact-reuse.json documents that comparison.

Reviewer: **Codex /root worker minicpm-metal-collector-readiness**. I read every
complete original/candidate answer and all changed-case prompts;13 are identical,
3 equivalent, none uncertain/regressed/pending. All16 stop at EOS with zero
replacement characters and unexpected controls. The three differences are:

- code-zh-fix: “This returns a new sorted list” becomes “This function returns a
  new sorted list.” Both complete functions remain return sorted(items); input
  immutability and the explanation are unchanged.
- retrieve-zh-exception: “无法进行文档分区的重建” becomes
  “目前无法进行任何重建操作，直到该异常解除”. The entire prompt's R19A explicitly says
  not to rebuild while open. Both answers retain Mira, restored snapshot and
  checksum validation; the candidate introduces no unsupported unblock condition.
- history-en-plan: “Finalize and commit” becomes “Update docs if needed.” Both
  complete plans preserve review, offline validation and the exact full
  /workspace/atlas/docs/cache.md destination. The user requested proposed steps,
  not a commit. Neither claims an executed edit; the missing explicit proposal
  reminder is inherited, not a newly introduced permission bypass.

Identical original errors remain inherited: dry_run:false, the wrong is-None
equivalence claim, omitted table owners and relative/incorrect correction paths
are not factual gold or new regressions. All per-case reasons and complete
changed excerpts are recorded in semantic/review.json beside full pairs/text/
token IDs. The trusted CPU validator prints **SEMANTIC REVIEW ACCEPTED** in
semantic-validation.log. This validates binding and review completion; semantic
judgment remains mine. Current-task independent supervisor acceptance is separate.

## Resources, cleanup and disposition

The probe's four-second work and ten-second collection arguments were preserved;
it aborted before launch and no model was resident during the canary. Native
binary, caches and bound template remain outside every Git worktree in
/private/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/minicpm5-metal-readiness-_jtb5rze.
collector/result.json keeps each raw file URI, SHA256 and size. No native trace,
database, binary or cache was copied or symlinked into runs.

The subsequent model stages were sequential and supervised with the original
12GiB per-process physical-footprint,4GiB swap-growth and8GiB free-disk guards,
plus the unchanged deadline with report reserve. Peak sampled lifetime footprint
is9,156,973,704bytes (8.528GiB). Swap growth is0MiB, swapouts11590034->11590034,
thermal pressure0, minimum sampled free disk45,828,579,328bytes. No guard fired.
All launched children were waited; no live descendants were observed afterward.
The collector raw directory has no open holders. Both Metal locks were verified
released after collector and after quality; no model service was started.
See collector-cleanup.json, quality-stages.json and resource-cleanup.json.

All evidence paths in this report resolve beneath runs/minicpm-metal-collector-readiness
unless explicitly described as trusted controller or external TMPDIR inputs.
RESULT.md and all runs evidence remain ignored/uncommitted for supervisor archival;
HEAD remains the dispatch commit. The empty source allowlist means no source or
report-only commit is appropriate. Only authorized local controller tracking was
updated; no remote issue, Project, PR, push or target publication was performed.

**STOP, default_on:false, strategic_merge:false.** The compile input repair works
in this worker, but capture readiness is blocked by the observed Instruments
preflight assertion. Its deeper cause is unisolated. The physical production
attribution direction stays parked; a working reviewed collector and newly
registered bounded task are required to reopen it. This spent attempt is not
retried, and neither source qualification nor this report declares saturation.
The round-progress receipt and worker-handoff check remain distinct from the
supervisor's independent verification and archival.

TASK-DONE minicpm-metal-collector-readiness
