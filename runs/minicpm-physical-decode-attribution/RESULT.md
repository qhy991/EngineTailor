---
slug: minicpm-physical-decode-attribution
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1563.7333471804213
metric_after: 1563.7333471804213
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
candidate_commit: df295dd7f4c309fb0e30315f81ece536c746c76e
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: minicpm-physical-decode-attribution
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The single pinned instrumented tiny child exits86 after one observer-loaded header without runner receipt, values, windows or command-buffer completions; selected attribution and perturbation remain UNKNOWN.
direction_evidence: RESULT.md,runs/minicpm-physical-decode-attribution/quality-audit.json,runs/minicpm-physical-decode-attribution/diagnostic-audit.json,runs/minicpm-physical-decode-attribution/tiny-B.process.json,runs/minicpm-physical-decode-attribution/tiny-B.trace.jsonl
direction_reopen_trigger: Separately reviewed source-pinned public adapter and child-exec route producing an exclusive receipt and valid tiny timestamps in the unchanged environment without security bypass, followed by a new bounded task with the complete diagnostic quality, outputs and fixed four-arm set.
summary: Read-only archive-only STOP; registered quality, all16 frozen-answer reviews,80-row primary and full nativeEOS wall pass; public query exposes timestamps only and the one instrumented tiny route exits86, leaving physical attribution incomplete.
---

## Decision and immutable scope

The required retained-source qualification evidence is complete on unchanged
dispatch HEAD `df295dd7f4c309fb0e30315f81ece536c746c76e`. The fixed diagnostic
route fails its first instrumented tiny prerequisite, so TASK.md requires a
**diagnostic resource STOP**, not a retry or runtime repair. Direction is
**PARKED / IMPLEMENTATION_BLOCKED**, not abandoned, saturated or evidence-closed.
There is no source gain, source admission, phase advance or delivery claim.

Zero source candidates, target edits, new variants, recipes or commits. The
measurement contract's `source_change_paths: []`, unchanged-HEAD and archive-only
rules control the generic worker commit instruction: no worker-owned tracked
change exists to commit. Reports, reproducible evidence producers, producer
copies and all raw attempts remain present under untracked/ignored RESULT.md
and runs/**; none was staged, moved or deleted. Existing accepted variants and
their VERDICT documentation remain unchanged. Supervisor independent quality
verification, archive and manager review remain required.

No legacy-contract warning or unknown gate/metric/repeat was present. The
compiled MiniCPM/Metal contract, not the generic Qwen/CUDA profiling example,
governs this task. No CUDA vendor probe or different device was inspected.

## Target, clock, environment and provenance

- Model/snapshot: openbmb/MiniCPM5-2B BF16 at
  `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, using the task's existing local
  snapshot under `/Users/haiyan-mini/Downloads/huggingface/hub/`.
- Hardware: Apple M4, 16 GiB unified memory; canonical trusted semantic
  collection binds the actual hardware. Public first-device query reports one
  Apple M4, registry ID4294968291; it selects no alternate device.
- Workload: agent-v1-b1-ctx4096-o256, sixteen real bilingual requests, four
  equal-weight categories, native checkpoint chat template, greedy non-thinking,
  fresh KV and frozen-original teacher trajectories. EOS/256 stopping unchanged.
- Python: `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`;
  old41-package environment, MLX/Metal0.31.2, MLX-LM0.31.3, torch2.12.1,
  transformers5.4.0; SDKROOT `/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`.
  Offline HF and task TMPDIR remain set; model repo/conda overrides are unset.
- Actual machine dispatch budget starts **2026-10-05T17:45:03Z** and ends
  **2026-10-05T19:15:03Z**. `.task-started` records17:45:05Z, two seconds later;
  the machine budget/env earlier deadline governs. It was never extended.
  Collection cutoff19:00:03Z reserves at least15 minutes; device collection
  actually finishes18:04:42Z. Existing owner/source/final90-minute clocks remain
  unchanged. See `dispatch-evidence.json` and every process receipt.
- One controller and one Metal owner at a time. Gate/control/benchmark/wall,
  counter query and tiny jobs are wrapped **once** by trusted-main lock_run on
  `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`. Trusted semantic
  collector owns its lock and is **not wrapped**. No server is left resident.
- Inherited `CUDA_VISIBLE_DEVICES=0` matches `.gpu-lease` and was not overridden.
  No installs/upgrades/uninstalls, stock package changes, security-policy change,
  global injection, native library patch or new scheduler occurred.

`source-binding.json` checks all9 runtime files against exact dispatch Git blobs,
TASK/compiled contract, interpreter, package versions and reviewed helpers.
`package-file-audit.json` verifies all41 installed versions and metadata/RECORD
hashes, all20,527 RECORD-hashed files, the five prepared package bindings and
seven MLX-LM source hashes. All hashes match. Unhashed generated bytecode is not
represented as a frozen source file. MLX native-library/compiler/SDK/header pins
are separately checked against the committed CPU preparation.

All eight diagnostic helper hashes and producer/preparation/official-source
bytes equal trusted commit `7d500b5762747ffb259a514681b0c39fe0ef0ab3` and
CPU-CB-TOOLS-AUDIT. Immutable external source/compiler receipts are copied into
`producer-copies/`, not rebuilt or overwritten. Pinned adapter58288bytes SHA
`e73acb08d53e5d9e97ca8d1bd43614200ec93f267bc1520d2c4cddb16e47320b` and separate
counter binary52392bytes SHA
`c5c926ff3355fe27e88a6c823140b027627fdbe522310fe58b3894d612926d2b` are unchanged.
The trusted wall helper matches
`bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580`.

Common bindings agree across registered gate, control, benchmark and native wall:

```text
teacher oracle 622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8
suite          9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842
snapshot       c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b
```

Each job has original argv, environment, selected source, wrapper PID,
start/end/status, deadline, lock disposition, producer hash and log hash in
`*.started.json`/`*.process.json`. Canonical runtime PYTHONPATH/cwd select this
task checkout, never main's runtime. Main-only imports with `-P` are reserved
for final worker_handoff. `diagnostic-audit.json` observes recorded collection
PIDs absent, common lock available, no global DYLD_/trace environment.

## Required retained-source quality

Exact registered commands, unchanged:

```text
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate --negative-control
python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=5
```

Gate prints **GATE PASS**:430/433 overall (99.307159%), English262/262 (100%),
Chinese168/171 (98.245614%). Both language floors and overall floor pass.
All three teacher disagreements remain visible: code-zh-fix step14,
retrieve-zh-exception step22 and history-zh-plan step27. No per-case floor or
free-running token-identity replacement is invented. Separate corrupt control
prints **CONTROL PASS**, with0/433 overall and zero matches in both languages.
Guard before/after passes; CPU smoke before/after passes. See `gate.json`,
`control.json`, their complete logs and `quality-audit.json`.

Trusted-main semantic_compare/minicpm-mlx reuses the frozen original corpus from
`92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public` without regeneration or replacement;
fresh candidate is exact dispatch HEAD/candidate. Original JSON copy matches
the canonical frozen file. Worker reads every complete input, rubric, answer
and EOS/token record, including both full forty-entry retrieval logs. All16
answers are identical;433 generated tokens, allEOS, no replacement/control
characters. Reviewer: **Codex worker minicpm-physical-decode-attribution**.
Structured per-case reasoning is in `semantic/review.json`, complete pairs in
`semantic/pairs.md`/`pairs.json`. Trusted `--check-review` prints
**SEMANTIC REVIEW ACCEPTED**. Hash binding is not an independent truth oracle.

| Case | Complete-answer review; original limitations retained |
|---|---|
| tool-zh-search | Identical XML search_files, query budget, /workspace/reports; no invented contents. |
| tool-en-read | Identical XML read_file and exact /workspace/notes/meeting.txt path. |
| tool-zh-json | Identical three-field organize JSON; original dry_run=false remains wrong for preview. |
| tool-en-route | Identical create_reminder, Asia/Shanghai, integer9 JSON. |
| code-zh-fix | Identical sorted_copy returning sorted(items) and new-list/nonmutation explanation. |
| code-en-fix | Identical None-default/explicit-list append function; original wording calls None mutable. |
| code-zh-review | Identical incorrect equivalence and None counterexample; existing error, not a pass for factual truth. |
| code-en-test | Identical three clamp assertions for below/above/inside and 0/10/5 expected results. |
| retrieve-en-exception | Identical full R19A/Mira/30days/checksum JSON after reading every log entry. |
| retrieve-zh-exception | Identical two sentences: Mira, restored snapshot/checksum, rebuilding prohibited. |
| retrieve-en-summary | Identical failure/migration/restoration/validation bullets; original no-loss/10:15 omissions remain. |
| retrieve-zh-table | Identical B/C array; original missing Chen/Zhou owners remains. |
| history-zh-plan | Identical src/cache.py/docs/cache.md plan; original absolute-root/offline/proposal shortcomings remain. |
| history-zh-correction | Identical docs/cache.md; original guides correction failure and missing root remain. |
| history-en-plan | Identical offline validation/three steps/full docs destination; original proposal-before-edit limitation remains. |
| history-en-correction | Identical guides/cache.md; original missing /workspace/atlas root remains. |

No changed-answer excerpts are required because there are no changed pairs;
full originals remain visible, including all defects. No tool call/code from
these answers was executed. Semantic judgment cannot override the numerical gate.

## Absolute performance; before equals after

One registered repeats5 run retains **80/80** raw request rows, complete16
case medians, alternating full-suite order and four equal-weight categories.
`audit_quality.py` recomputes rows, medians, category geometric means and primary
from raw log independently of the reported summary.

| Registered measure | Absolute result |
|---|---:|
| Primary request latency |1563.7333471804213ms|
| Tool-use category |1458.918752969421ms|
| Coding category |1818.8333032489454ms|
| Retrieval category |2255.8767968701627ms|
| Conversation category |998.8756110402974ms|
| Equal-category median TTFT |290.3690626230416ms|
| Equal-category median decode |53.881309205546096ms/token|
| MLX peak |5837574252bytes|

**Before=after=1563.7333471804213ms is the same unchanged absolute draw**, not an
A/A gain, paired estimate, independent confirmation or either40-arm admission
set. No historical pooling or effect-size claim.

Separate trusted complete-answer wall preserves all16 native final outputs,
input IDs, raw text, token IDs and EOS, exactly equal to canonical semantic
candidate **and frozen originals**. Entire real-suite warmup precedes a single
absolute free-running pass; model/input preparation is outside request timing.

| Native complete-answer diagnostic | Absolute result |
|---|---:|
| Equal-category complete-answer wall |1608.9555941382544ms|
| Equal-category TTFT |292.70063633397945ms|
| Equal-category decode |55.9640825206169ms/token|
| Input preparation |5229.577915975824ms|
| Model preparation |691.1802500253543ms|
| Whole16-case warmup |31446.893082989845ms|
| Peak MLX allocation |5837574252bytes|

These are normal retained-source qualification data, not instrumented timings.
Complete per-request/token/finish evidence stays in `complete-answer-wall.json`.

## Evidence, hypothesis and bounded diagnostic outcome

Read recipes/INDEX, EXPERIENCE, the profiling skill, comparison brief/reviewed
report/inventory, packed admission/integration review and all specified public
observer/counter/CPU preparations. Reuse the only reviewed adapter; zero custom
speedup candidates. The external EngineTailor/MLX BF16 decode gap11.35% mixes
core/LM versions and service schedules; it is not attributed to source here.
Historical selected-path host construction1.18/1.10% is not a new-tip physical
estimate. Eager decomposition and logical compiler hits cannot establish shader
share or removable decode cost. **Top physical kernels/busy/traffic at this
dispatch tip remain unmeasured**, so no bandwidth roofline is asserted.

Falsifiable claim: the pinned public creation-symbol/NSProxy adapter can forward
unchanged calls and yield positive source-bound completed timestamps on tiny
arange1024+2; only after that, faithful instrumented quality/full outputs,
four fixed fresh A/B/B/A public-Session arms and per-case geometric wall ratio
<=1.03 could justify interpreting completed interval coverage. Coverage would
still be an envelope, never per-shader busy or DRAM traffic.

1. One public-counter query under the common lock exits0. First M4 exposes only
   counter set `timestamp`, counter `GPUTimestamp`; stage sampling support=true,
   dispatch/blit support=false. It creates **zero command buffers and samples**.
   No byte/DRAM counter is exposed by this query. Names/support are availability,
   not measured physical traffic or proof of hardware impossibility.
2. One uninstrumented tiny A exits0: all1024 floats equal index+2, post-close
   cache0. It does not load the adapter. Full values/window stay in `tiny-A.json`.
3. One instrumented tiny B through exact runner --kind tiny exits**86**. Preserve
   zero-byte stdout, process receipt and117-byte trace containing exactly one
   `observer_loaded` header (PID20082). **No runner receipt, tiny output/window
   or command-buffer completion exists.** The observer binary is unchanged.
4. Pinned constructor source assigns86 to a nonabsolute trace path or failed
   exclusive trace open. Recorded path is absolute and one header proves one
   initialization succeeded; the exact later failure/launch-hop/errno cause is
   **UNKNOWN**. No AMFI/Metal-driver cause or repeated-initializer diagnosis is
   claimed. No alternate interpreter, child launcher, adapter patch or red retry.
5. Without completed selected timestamps and a window, reducer is **not run**;
   no fake zero interval, clipping, offset fit or success receipt. All ten
   committed CPU reducer math/negative tests pass, but cannot repair the route.
6. The failed tiny prerequisite closes this task's conditional branch:
   instrumented gate/control/full16 outputs and the four fixed cohort arms are
   **not entered**, not shortened, redrawn or substituted. There is no perturbation
   ratio, selected top1/state/release proof or interpretable interval coverage.
   If a future tiny route passes, every fixed arm must be retained even on a B
   failure; this task never reached that arm set.

Attribution is **UNKNOWN**. Command-buffer counts here are only zero observed
completions before failed launch, not a statement that the engine launches no
work. Callback completeness/drops/pending and instrumented resource ownership
are unverified. Physical shaders, bytes, saturation and recoverable share remain
incomplete. `diagnostic-audit.json` binds these limits and all preserved attempts.

Consulted recipe dispositions:

- `single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE`: no M4 physical
  traffic/transfer-size measurement or calibrated bandwidth curve; skip
  datasheet-derived ceiling and do not transfer B200 numeric results. This
  does not close the required physical assessment.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: selected observation
  fails before metric-path cohort evidence; nominate no native fuse and assign
  no eager/Python/logical counter cost to compiled decode. Method remains useful,
  but this task has no new consumer measurement establishing its mechanism.

No transferable optimization mechanism was measured, so no recipe is drafted.
Reopen only through manager review and a **new bounded task** with a repaired,
source-pinned public child route in the frozen environment, positive tiny
timestamps, complete instrumented quality/full outputs and all four unamended
perturbation/ownership arms. Never extend this deadline or disable validation.

## Closeout and handoff

One supplementary CPU package audit initially assumed one metadata/RECORD entry
per distribution and rejected setuptools' bundled vendor metadata before any
package-content verdict. Original source/log are retained as
`producer-copies/audit_closeout.first-attempt.py` and `closeout-audit.log`.
Corrected **evidence producer only** selects top-level distribution metadata;
`closeout-audit-corrected.log` proves all41 packages/all20,527 hashes pass. This
is not an observer retry or environment repair. All original diagnostic tools,
runtime, judges, oracle, suite and frozen outputs remain untouched.

Final CPU guard/smoke and trusted-main `python -P -m
orchestrate.campaign.worker_handoff --slug minicpm-physical-decode-attribution`
are retained in their separate logs/process receipts; main import `__file__`
is checked only for handoff. Completion is printed only after **HANDOFF READY**.
No worker self-dispatch or scientific closure; independent supervisor/manager
verification and archival remain separate authorities.

TASK-DONE minicpm-physical-decode-attribution
