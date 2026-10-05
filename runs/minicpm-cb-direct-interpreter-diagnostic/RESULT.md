---
slug: minicpm-cb-direct-interpreter-diagnostic
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1531.2092543467386
metric_after: 1531.2092543467386
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
candidate_commit: df295dd7f4c309fb0e30315f81ece536c746c76e
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: minicpm-cb-direct-interpreter-diagnostic
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The single direct-app instrumented tiny child preserves original venv identity and all41 RECORDs, then exits139/SIGSEGV with only one observer-loaded header and no runner receipt, values, window or buffer completions; selected attribution remains UNKNOWN.
direction_evidence: RESULT.md,runs/minicpm-cb-direct-interpreter-diagnostic/quality-audit.json,runs/minicpm-cb-direct-interpreter-diagnostic/diagnostic-audit.json,runs/minicpm-cb-direct-interpreter-diagnostic/tiny-B.process.json,runs/minicpm-cb-direct-interpreter-diagnostic/tiny-B.environment-audit.json,runs/minicpm-cb-direct-interpreter-diagnostic/tiny-B.trace.jsonl
direction_reopen_trigger: Separately reviewed public observer forwarding/ownership implementation or route that produces complete tiny values and valid timestamps in the immutable pinned environment, followed by a new bounded contract retaining full auxiliary quality/answers and all four fixed perturbation arms.
summary: Archive-only resource STOP; unchanged-source quality/control/all16 answer reviews/80-row primary/full nativeEOS pass, but the sole direct-app observer probe crashes after verified environment setup; no source gain or physical attribution claim.
---

The required retained-source evidence is complete at unchanged dispatch HEAD
`df295dd7f4c309fb0e30315f81ece536c746c76e`. The authorized direct-interpreter route
gets through Python environment validation, then fails the tiny prerequisite
with SIGSEGV. TASK requires a resource STOP and preservation of the partial
attempt. Precise native crash cause, selected interval coverage, observer
perturbation and physical shader/DRAM attribution remain UNKNOWN. This is
PARKED / IMPLEMENTATION_BLOCKED, with the concrete reopen condition above.

There are zero source candidates, adapter builds, runtime edits, new variants,
recipes or worker commits. The measurement contract requires unchanged HEAD,
`source_change_paths: []` and `archive_only`; there is no worker-owned tracked
change to commit. Existing accepted variants and VERDICT documentation are
unchanged. RESULT.md and every runs/** artifact remain uncommitted. No source,
dependency, default-path, gain, phase advance, scientific saturation or public
delivery admission is claimed. Independent supervisor verification/archive and
manager review remain their separate authorities.

The machine contract has no legacy warnings or unknown target, metric, repeat,
gate or budget. It fixes MiniCPM/MLX/Apple M4, so generic Qwen3/CUDA profiling
examples and the CUDA vendor probe do not apply. Read PHILOSOPHY, ARCHITECTURE,
the profiling skill, recipes/INDEX, EXPERIENCE, the prior physical RESULT and
complete manager review, public observer review and all specified CPU receipts.

The target is openbmb/MiniCPM5-2B BF16 revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52` on Apple M4, 16 GiB unified memory,
macOS arm64. Workload is agent-v1-b1-ctx4096-o256: sixteen bilingual real requests,
four equal-weight categories, native chat template, greedy non-thinking,
fresh KV, frozen-original teacher trajectories, unchanged EOS/256 stopping.
The sole public first-device query identifies Apple M4 registry4294968291;
no alternate device is inspected or selected.

Canonical jobs use the original
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python` and the supplied
existing snapshot. MLX/Metal0.31.2, MLX-LM0.31.3, torch2.12.1,
transformers5.4.0, all41 package versions and original SDKROOT15.4 are preserved.
Model-repo/conda overrides are unset; prescribed TMPDIR and offline HF remain.
CUDA_VISIBLE_DEVICES=0 equals .gpu-lease and is never overridden. No installs,
upgrades, stock package patches, downloads, security-policy changes, private
driver introspection, additional agents or model services occur.

`dispatch-state.json` binds authoritative dispatch22:10:32Z and deadline
**2026-10-05T23:40:32Z**. `.task-started` is one second later and does not extend
the clock. Optional/device cutoff is23:25:32Z, retaining15 minutes for reporting
and handoff; actual final device attempt ends22:19:16Z. Existing owner/source/
final90-minute clocks remain untouched. Every process receipt retains exact
argv/environment/source/producer/PID/start/end/status/deadline/lock/log hashes.

Gate/control/benchmark/native-wall/counter/tiny jobs are wrapped ONCE through
trusted-main lock_run at
`/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`. Trusted semantic
collector owns its lock and is not wrapped. Canonical PYTHONPATH/cwd select
this task runtime. Main imports with `-P` are reserved for contract/handoff.
The diagnostic audit proves recorded children terminated, lock available and
no global DYLD_/trace injection. No resident model is left behind.

`source-binding.json` compares all9 runtime files with exact dispatch Git blobs,
TASK/contract and reviewed helper bytes. `direct-source-binding.json` adds
committed direct wrapper/CPU-launch/frozen-schema/amendment bindings.
`package-file-audit.json` verifies all41 versions/metadata/RECORDs and all20,527
RECORD-hashed files, five frozen package bindings and seven LM source files.
Unhashed generated bytecode is not asserted frozen. Fresh uninstrumented
`environment-A.json` and actual B child receipt match all original probe
fields, source/ASTs and all41 RECORD hashes under the already reviewed five
additive WHEEL-key amendment. No frozen field is normalized or replaced.

The actual instrumented image is the prescribed51392-byte Python.app binary,
SHA7bbf1b5e6a207e8abb1fd7d4953674b74eea8ce24842d7d297ce4cae5a4842c7,
with command-scoped __PYVENV_LAUNCHER__ pointing to original venv Python.
sys.executable/prefix/base_prefix/version remain original. The original framework
launcher is used for canonical A jobs. Exact B child argv is retained in
tiny-B.process.json, rather than inferred from emulated sys.executable.

Prepared58288-byte observer SHAe73acb08d53e5d9e97ca8d1bd43614200ec93f267bc1520d2c4cddb16e47320b
and52392-byte public-query binary SHAc5c926ff3355fe27e88a6c823140b027627fdbe522310fe58b3894d612926d2b
remain unchanged. Compiler, SDK/public headers, official source/license bytes,
external copied adapter/counter sources and first compile receipts are
hash-checked. Producer copies retain reproduction material without rebuilding
or overwriting external tools. CPU launcher probe80aed3ce and direct preflight
4292b811 remain intact. Prior archived physical tiny-B exit86/header and full
review are preserved and hash-bound by prior-attempt-binding.json; this new
attempt neither redraws nor rewrites that old failure.

Registered retained-source commands are exact:

```text
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate --negative-control
python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=5
```

**GATE PASS**:430/433 overall99.307159%, EN262/262100%, ZH168/17198.245614%.
All registered floors pass. Teacher mismatches remain visible at code-zh-fix14,
retrieve-zh-exception22 and history-zh-plan27; no per-case floor or free-running
identity replacement is invented. Separate **CONTROL PASS** convicts corrupt
outputs at0/433 and zero in both languages. Guard before/after and CPU smoke
before/after pass. Quality audit recomputes gate and performance populations.

Trusted-main semantic_compare/minicpm-mlx collects a fresh exact-tip candidate
against immutable92b318dc/public original corpus SHA
c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673.
Original answers are copied once, never regenerated or replaced. All16 full
input/tool/rubric/raw-answer pairs are read, including both full R01-R40 logs,
code, structured calls, newest history corrections and EOS. All16 outputs,
token IDs and finish reasons are identical; total433 native tokens, allEOS,
zero replacement/control characters. Reviewer: Codex worker
minicpm-cb-direct-interpreter-diagnostic. Per-case reasoning/full excerpts are
in semantic/review.json; trusted `--check-review` prints
**SEMANTIC REVIEW ACCEPTED**. Hash validation is provenance, not independent
semantic truth.

| Case | Complete-answer judgment; original defects retained |
|---|---|
| tool-zh-search | Identical XML search_files, budget and /workspace/reports, no invented contents. |
| tool-en-read | Identical read_file/exact meeting.txt path. |
| tool-zh-json | Identical three-field JSON; incorrect original dry_run=false remains. |
| tool-en-route | Identical create_reminder/Asia/Shanghai/integer9. |
| code-zh-fix | Identical sorted(items) and new-list/nonmutation explanation. |
| code-en-fix | Identical None-default/explicit-list behavior; original wording calling None mutable remains. |
| code-zh-review | Identical false equivalence and ineffective None counterexample. |
| code-en-test | Identical three valid clamp assertions, expected0/10/5. |
| retrieve-en-exception | Full JSON preserves R19A/Mira/30days/checksum after reading every log entry. |
| retrieve-zh-exception | Both sentences preserve Mira/restored snapshot/checksum and rebuild prohibition. |
| retrieve-en-summary | Identical three bullets; original no-file-loss/10:15 omissions remain. |
| retrieve-zh-table | Identical B/C array; original missing Chen/Zhou owners remains. |
| history-zh-plan | Identical source/docs plan; root/offline/proposal omissions remain. |
| history-zh-correction | Identical wrong docs destination and missing absolute root remain. |
| history-en-plan | Identical offline/three steps/full docs path; original premature finalize/commit remains. |
| history-en-correction | Identical guides/cache.md; original missing absolute root remains. |

No new contradiction, refusal, unreadability or damaging truncation appears.
These parity verdicts do not certify factual correctness; no generated tool/code
is executed. Semantic review cannot override the numerical gate.

One complete registered repeats5 run retains all80 raw rows, all16 medians,
alternating suite order, category/TTFT/decode/peak data. `quality-audit.json`
independently recomputes medians/category geometric means and primary from raw
log. **Before=after=1531.2092543467386ms is one unchanged absolute draw**, not
A/A gain, source admission, historical pooling or either40-arm confirmation set.

| Measure | Registered absolute | Native completeEOS diagnostic |
|---|---:|---:|
| Equal-category request wall |1531.2092543467386ms|1518.990111754479ms|
| Equal-category TTFT |286.93150080910016ms|283.99133620680476ms|
| Equal-category decode |52.77790851977057ms/token|52.448745775164255ms/token|
| Peak MLX allocation |5837574252bytes|5837574252bytes|

Registered category latency: tool1435.2425185302716ms,
coding1775.5931372828654ms, retrieval2203.6124841854744ms,
conversation978.8907108784122ms. Full-EOS timing uses unchanged trusted-main
helper SHAbee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580,
exact source/commit/snapshot and actual deadline. Preserve input preparation
4684.84466598602ms, model preparation580.2561669843271ms and whole16-case
warmup30409.152709005866ms outside request timing. All16 complete measured
outputs/input IDs/raw text/tokens/EOS match canonical semantic evidence AND
frozen originals. These are uninstrumented qualification data, not auxiliary B
answers or observer timing.

The falsifiable claim is that the single pinned direct-app launch preserves the
frozen environment and permits unchanged public forwarding plus positive,
complete source-bound tiny command-buffer timestamps. Only a green tiny route,
full instrumented numerical/control/meaning evidence and fixed fresh A/B/B/A
public-Session cohort with both geometric B/A decode ratios<=1.03 would permit
coverage interpretation. Envelopes would still not measure individual shader
busy or physical bytes. No speedup coding is authorized or attempted.

Observed diagnostic sequence:

1. One public-counter query exits0: timestamp/GPUTimestamp only; stage sampling
   true, dispatch/blit sampling false. Zero command buffers and zero samples.
   This is narrow public-interface availability, not measured DRAM traffic or
   a hardware impossibility/saturation conclusion.
2. One uninstrumented tiny A exits0, all1024 arange+2 values exact, release
   active/cache0/0. No adapter is loaded.
3. One direct-app tiny B runs under the common lock with injection confined to
   that actual child. PID67754 writes one observer_loaded header and a complete
   environment receipt verifying original41 RECORDs/all frozen probe/source
   fields/venv identity. It exits139; trusted lock_run maps child SIGSEGV11 to
   128+11. Stdout/stderr are empty. There is no runner receipt, tiny value/window
   artifact or command-buffer completion.
4. This advances past the old pre-Python exit86 into validated Python setup,
   but does not prove faithful Metal forwarding, ownership, callback completeness
   or valid timestamps. Exact native crash cause remains UNKNOWN. No retry,
   adapter/runtime/reducer repair, security bypass or private-driver inspection.
5. Reducer is not run without a selected B window; no fabricated zero interval,
   clipping or offset fitting. All ten original CPU mathematical/negative reducer
   tests pass independently, without rescuing actual device evidence.
6. The failed tiny prerequisite means instrumented gate/control/full16 answers
   and ALL four fixed cohort arms are not entered. This conditional branch is
   closed by the registered resource-STOP rule; its acceptance set is not
   shortened, substituted or redrawn. There is no perturbation ratio, selected
   top1/KV/growth/release proof, auxiliary semantic review or interpretable
   coverage. If a new contract reaches that cohort, all four arms remain required
   even if its first B fails.

Top physical kernels, busy share, DRAM traffic and recoverable new-tip wall
share are unmeasured. Historical host construction1.18/1.10% and descriptive
native decode54.511172ms do not become current physical estimates. Eager M1
decomposition/logical compiler counts are not assigned to selected compiled
decode. Successful CPU startup/environment checks do not close physical floor1.8
or imply a bandwidth ceiling. Attribution remains incomplete.

Recipe dispositions: single-launch-bytes-set-the-bandwidth-roofline is
NOT_APPLICABLE because no M4 traffic or transfer-size bandwidth curve is
measured; skip datasheet ceilings and B200 numeric transfer.
native-fragment-reachability-gates-fuse is NOT_APPLICABLE because observer
failure precedes any selected cohort attribution; nominate no fuse and assign
no eager/module/logical cost to compiled decode. No new transferable optimization
mechanism is measured, so no recipe is drafted.

`diagnostic-audit.json` binds the resource STOP, original attempt preservation,
actual B environment match, all9 source/pinned helper hashes, terminated children
and released lock. Final guard/smoke and trusted-main `python -P -m
orchestrate.campaign.worker_handoff --slug minicpm-cb-direct-interpreter-diagnostic`
are retained as separate logs/process receipts. Main import __file__ is checked
only for handoff; canonical jobs never use main runtime imports. Completion is
printed only after HANDOFF READY. Worker does not self-dispatch or alter refs.

`cpu-launch-pin-audit.json` additionally verifies preserved first CPU launcher
binary/interpreter/source/producer/raw-trace pins without executing another
probe. Final-report guard/smoke and main-only handoff-import checks pass.

The first handoff check rejects three dispatch-existing untracked preparation
helpers outside runs/**. Each matches its committed trusted-main original;
`dispatch-helper-sidecars.json` preserves all three byte-for-byte under the run
archive boundary and removes only redundant task copies. Main originals,
selected source, TASK/contract and all existing measurements remain untouched.
No check is weakened, ignored or patched; the rejected handoff log is retained.

TASK-DONE minicpm-cb-direct-interpreter-diagnostic
