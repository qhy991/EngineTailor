---
slug: minicpm-cb-forwarded-device-diagnostic
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1563.9839792284279
metric_after: 1563.9839792284279
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
candidate_commit: df295dd7f4c309fb0e30315f81ece536c746c76e
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: minicpm-cb-forwarded-device-diagnostic
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The single forwarded direct-app tiny B child preserves the original environment but the unchanged probe loads the old observer descriptor and fails its active-observer assertion before MLX import; zero completed buffers and no B values or windows leave device attribution UNKNOWN.
direction_evidence: RESULT.md,runs/minicpm-cb-forwarded-device-diagnostic/quality-audit.json,runs/minicpm-cb-forwarded-device-diagnostic/diagnostic-audit.json,runs/minicpm-cb-forwarded-device-diagnostic/tiny-B.process.json,runs/minicpm-cb-forwarded-device-diagnostic/tiny-B.log,runs/minicpm-cb-forwarded-device-diagnostic/tiny-B.runner.json,runs/minicpm-cb-forwarded-device-diagnostic/fixed-diagnostic-plan.json
direction_reopen_trigger: Manager-reviewed complete descriptor and consumer binding to one forwarded active binary in the unchanged immutable environment, then a new bounded task retaining tiny route, auxiliary gate/control, all16 complete meanings, public ownership and all four fixed ABBA arms.
summary: Archive-only resource STOP; unchanged-source gate/control, all16 frozen-answer reviews,80-row primary and complete nativeEOS pass; sole instrumented tiny route fails before Metal workload, without repair or retry.
---

The required retained-source evidence is complete at unchanged dispatch HEAD
`df295dd7f4c309fb0e30315f81ece536c746c76e`. The one authorized forwarded-device
route fails its tiny prerequisite with ordinary exit1/AssertionError. This
contract requires resource STOP and preservation of the partial attempt.
Direction is PARKED / IMPLEMENTATION_BLOCKED. Actual forwarding on Metal,
selected command-buffer coverage, perturbation, shader busy, physical DRAM
traffic and resource ownership remain UNKNOWN. No source/dependency admission,
gain, memory ceiling, phase advance, saturation or delivery is claimed.

There are zero target-source edits, candidates, adapter edits/builds, runtime
fixes, new variants, recipes or worker commits. The measurement contract requires
HEAD equal `.task-base`, `source_change_paths: []`, and `archive_only`; no
worker-owned tracked change exists to commit. Existing accepted implementations,
rollback selections and VERDICT documentation are preserved. RESULT.md and all
runs/** remain present and uncommitted. Independent supervisor verification,
archive and manager review are separate authorities. The worker does not
self-dispatch, mutate refs, launch a campaign or certify final qualification.

The machine contract has no warnings or unknown target, metric, repeats, gate
or budget. Read PHILOSOPHY, ARCHITECTURE, TASK/contract, recipes/INDEX,
EXPERIENCE, the repository profiling skill, both named recipes, complete
FORWARDED-CB-CPU-REVIEW, PUBLIC-CB-OBSERVER-REVIEW and historical manager profile
and launcher reviews. MiniCPM/MLX/Metal governs this task; generic Qwen3/CUDA
commands and the CUDA vendor probe do not apply. No alternate GPU is inspected
or selected, no package installation or stock site-packages mutation occurs.

`dispatch-state.json` records actual dispatch **2026-10-06T00:46:47Z** and fixed
deadline **2026-10-06T02:16:47Z**. `.task-started` is one second later and does
not extend the clock. Optional cutoff is02:01:47Z, retaining15 minutes and at
least one supervisor poll for handoff. The last device attempt ends01:01:35Z.
The owner source cutoff03:35:52Z, hard end05:05:52Z and final90-minute reservation
are unchanged. Every process receipt retains exact argv/environment/source,
producer hash, PID/start/end/status/deadline/lock and log hash.

Target is openbmb/MiniCPM5-2B BF16 revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, Apple M4/16GiB unified memory,
agent-v1-b1-ctx4096-o256. All sixteen bilingual real requests, four equally
weighted categories, native chat template, greedy non-thinking, fresh KV,
frozen reference trajectories and EOS/256 stopping rules are unchanged.
Canonical jobs use original venv Python at
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`, prescribed
existing offline snapshot/TMPDIR and SDKROOT15.4. MLX/Metal0.31.2,
MLX-LM0.31.3, torch2.12.1, transformers5.4.0 and all41 accepted package pins are
preserved. Model-repo/conda overrides are unset. CUDA_VISIBLE_DEVICES=0 matches
`.gpu-lease` throughout. No services or resident models are left behind.

Gate, corrupt control, benchmark, native-wall and tiny jobs each use ONE
trusted-main lock_run parent with
`/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`. Trusted semantic
collection owns its lock and is never wrapped or injected. Canonical PYTHONPATH
and cwd select this task runtime; trusted-main imports with `-P` are reserved
for contract/handoff. The diagnostic audit confirms all recorded children and
actual B PID terminated, the lock is available and global injection is absent.

`source-binding.json` checks all9 runtime bytes against exact dispatch Git
blobs, TASK/contract, reviewed helper/main Git bytes, compiler/SDK/public-header/
official-source/native-library/build pins. All126 reviewed producer/raw-source
copies are preserved, including complete owned recursion and CPU fake-symbol
evidence, original and forwarded adapter sources/receipts and licenses.
Descriptor SHAa288e880, source85516896 and the57600-byte binary9b5f2ccc match the
contract. No new compilation or CPU fake-symbol experiment was executed.
`prior-attempt-binding.json` preserves prior failed86/139 artifacts and checks
the original and forwarded external binaries/build sources/compile receipts
without overwriting them. `public-counter-220-binding.json` binds the actual
archived220 query; no query is executed in this task. Available timestamp names
and zero collected samples do not measure physical traffic or a ceiling. The
extra historical direct-query copy is explicitly identified in that binding;
its filename is not authoritative provenance.

`package-file-audit.json` verifies all41 package versions/metadata/RECORDs and
all20,527 RECORD-hashed files against installed declared hashes, five frozen
package bindings and seven LM source/AST bindings. Unhashed generated bytecode
is not claimed frozen. `environment-before.json` and `environment-after.json`
compare all41 RECORDs, all166 MLX-LM Python source hashes, all9 runtime files and
frozen corpora exactly. The original probe schema is preserved using the
already reviewed five-additive-WHEEL-key amendment. Fresh direct-app
environment-only control equals CPU preflight03478ac4, and actual B equals that
fresh control for all original fields/41 RECORDs. Its image is the prescribed
Python.app SHA7bbf1b5e; command-scoped __PYVENV_LAUNCHER__ preserves original
sys.executable/prefix/base_prefix. Canonical A still uses the original launcher.

The exact registered commands and retained results are:

| Evidence | Command / result |
|---|---|
| Gate | `python -m enginetailor.models.minicpm.gate --candidate-variant=candidate`; GATE PASS,430/433=99.307159%; EN262/262=100%; ZH168/171=98.245614%. |
| Corrupt control | Same command plus `--negative-control`; CONTROL PASS,0/433, both languages0. Faithful gate also convicts its in-process corrupt scorer. |
| Semantic | Trusted-main semantic_compare/minicpm-mlx with original92b318dc/public, candidate unchanged HEAD/candidate, pinned suite/snapshot/frozen reference; SEMANTIC REVIEW ACCEPTED. |
| Primary | `python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=5`; all80 raw rows, five alternating full-suite passes, all16 case medians/four equal categories. |
| Complete nativeEOS | Trusted-main measure_complete_answers.py SHAbee2534b with this worktree/exact HEAD/snapshot/output and original deadline; all16 complete final outputs/433 tokens equal frozen originals and canonical semantic evidence. |
| Guard/smoke | Initial and post-diagnostic guard PASS; required CPU smoke checkpoints PASS. All10 committed reducer mathematical/negative checks PASS. |

Canonical `gate.json` preserves all433-position comparisons and the three
mismatch steps: code-zh-fix14, retrieve-zh-exception22, history-zh-plan27. Overall
and each-language thresholds pass; no per-case floor was substituted and no
sample or acceptance set was shortened. Numerical authority remains separate
from the meaning review.

One absolute registered benchmark draw gives **before=after1563.983979ms**.
This is the SAME unchanged-source draw, not an A/A gain or a paired admission.
Category request latencies are coding1809.921254ms, conversation1009.427368ms,
retrieval2256.853018ms and tool_use1451.079374ms. Equal-category TTFT is
290.060968ms and decode53.890293ms/token; peak5,837,574,252bytes. All80 complete
rows include category/TTFT/decode/peak provenance in benchmark.json/log.
`quality-audit.json` independently recomputes every median/category/primary
from those rows; no trimming, pooling, redraw or adjusted threshold occurs.

The separate one-pass native complete-answer wall is1580.217552ms;
TTFT290.921393ms, decode54.403454ms/token and peak5,837,574,252bytes. Input
preparation5034.068375ms, model preparation989.997833ms and whole16-request
warmup32182.574000ms remain separate. It measures all complete free-running
answers through native decoding/EOS, not frozen-teacher primary or source gain.
All16 prompts/raw text/text/token IDs/finish reasons match the semantic
candidate and frozen original byte-for-byte, with no replacement/control
characters. Complete output pairs and per-case timings remain in the evidence.

Reviewer is Codex worker /root, task/minicpm-cb-forwarded-device-diagnostic.
Read every full input/rubric and raw paired answer, including complete R01-R40
retrieval logs, XML calls, JSON, code and full conversation/path constraints.
All16 judgments are identical, with per-case assessment/reason/excerpts in
semantic/review.json. Generated calls and code were not executed.

| Case | Meaning judgment relative to frozen original |
|---|---|
| tool-zh-search | Identical search_files/budget//workspace/reports native XML; no invented contents. |
| tool-en-read | Identical read_file and exact /workspace/notes/meeting.txt native XML. |
| tool-zh-json | Identical three-key organize JSON; original dry_run=false preview error remains visible. |
| tool-en-route | Identical create_reminder/Asia/Shanghai/integer9 JSON. |
| code-zh-fix | Identical sorted(items) function/input immutability and fresh-list explanation. |
| code-en-fix | Identical None-default/list allocation and supplied-list behavior; original explanation incorrectly calls None mutable. |
| code-zh-review | Identical wrong equivalence claim and x=None counterexample; original factual error is preserved. |
| code-en-test | Identical three valid below/above/inside clamp assertions. |
| retrieve-en-exception | Identical R19A/Mira/30days/checksum-pass extraction after complete log review. |
| retrieve-zh-exception | Identical owner/restored snapshot/checksum validation/rebuild prohibition. |
| retrieve-en-summary | Identical symptom/migration/restore/follow-up bullets; original no-loss/10:15 omissions remain. |
| retrieve-zh-table | Identical B,C array; original missing owners陈/周 remains. |
| history-zh-plan | Identical src/cache.py/docs/cache.md steps; original relative path and implicit constraints remain. |
| history-zh-correction | Identical wrong docs/cache.md despite guides correction, with original root omission. |
| history-en-plan | Identical offline validation/three steps/full docs destination; original proposal-before-edit limitation remains. |
| history-en-correction | Identical guides/cache.md; original missing root remains. |

Frozen originals are never regenerated or progressively replaced. Copied
original SHA is
`c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673`.
These meanings preserve original behavior and errors, not factual gold answers.
Trusted check-review validates fresh exact-commit source, inputs/model/generation,
all artifact hashes and complete identified review; it is not an independent
semantic truth oracle.

Falsifiable diagnostic hypothesis: the reviewed two-site direct forwarding
binary and actual-app startup route will yield one fresh tiny observation with
all1024 expected values and positive completed timestamps, then tolerate the
prospectively fixed full-Session observer set with per-case geometric B/A<=1.03.
Reuse is exclusively the prepared public adapter/wrapper/runner/probe/reducer;
zero custom runtime or adapter code is attempted. Required retained quality
precedes device execution; no profiler or diagnostic replaces acceptance.

Uninstrumented tiny A exits0 and returns all1024 exact arange+2 values, with
ordinary post-close active/cache0/0. Instrumented B uses the prescribed direct
app, forwarded descriptor/library9b5f2ccc and fresh exclusive absolute trace,
wrapped once through the original Python lock parent. B actual PID77292 and
lock parent77291 are recorded. Wrapper environment validation succeeds; runner
verifies the forwarded binary is active and removes DYLD_*/trace environment
before Git/provenance descendants, then executes the unchanged tiny helper in
that SAME process.

That helper still reads **CPU-CB-OBSERVER-PREPARATION.json**, not the forwarded
descriptor, and ctypes.CDLL loads the original old adapter as well. stderr
explicitly identifies both content-addressed libraries and four duplicate
proxy-class warnings. It then raises AssertionError at
`assert library.et_cb_trace_active() == 1`, before `import mlx.core as mx`.
This source/log/receipt linkage localizes a consumer-descriptor mismatch; it
does not test or falsify the new forwarding implementation on Metal. No private
driver inspection, security bypass, descriptor rewrite or second attempt occurs.

The B runner receipt records program_status1/AssertionError, exactly one
observer_loaded header, **zero completed buffers**, and no values/window file.
Its callback-drain Boolean is true on an empty set; that is not observed-work
quality or timestamp PASS. No selected reducer is run without a window; no
zero timing, clipping, offset fit or fabricated coverage is substituted.
The full auxiliary gate/control/16 answers and all four fixed A1/B1/B2/A2 arms
are **NOT_ENTERED_PREREQUISITE_FAILED**, individually visible in
diagnostic-audit.json and the preregistered fixed-diagnostic-plan.json. This
follows the contract's tiny-failure STOP branch; no admitted set is shortened,
replaced, trimmed or redrawn. Perturbation ratio is unavailable, not1.0. State,
capacity/growth/release equivalence and selected attribution remain unverified.
Both40-arm source-admission sets stay mandatory for any future adoption.

The top physical kernels/wall share at this exact tip remain unmeasured. Old
source-bound construction shares1.18/1.10percent and native decode54.511172ms
are historical descriptive evidence, not a new-tip recoverable estimate. Eager
M1 decomposition, logical compiler hit counts and public counter availability
are not assigned to physical compiled decode cost. Even valid public
command-buffer envelopes could include device gaps and would not be individual
shader busy or physical traffic. Floor1.8/headroom and source/public final
qualification remain unresolved.

Recipe dispositions: single-launch-bytes-set-the-bandwidth-roofline is
NOT_APPLICABLE because no M4 physical traffic or size-matched attainable
bandwidth curve is measured; skip datasheet ceilings and B200 numeric transfer.
native-fragment-reachability-gates-fuse is NOT_APPLICABLE because the failed
observer prerequisite provides no selected-path physical reachability/cost
measurement; nominate no fuse or attribute eager/module cost to compiled decode.
No measured transferable optimization mechanism warrants a new recipe.

`diagnostic-audit.json` validates unchanged source/environment/tools/corpora,
full retained qualification, exact failure linkage, historical custody,
terminated children and released common lock. Reopen only after manager review
of complete active-binary consumer binding and a separately bounded contract
retaining all auxiliary quality/meaning/ownership/four-arm obligations. Final
guard/smoke, trusted-main import __file__ check, worker_handoff receipt and a
supervisor-state poll are retained separately. Completion is printed only
after HANDOFF READY; neither this STOP nor handoff certifies delivery.

TASK-DONE minicpm-cb-forwarded-device-diagnostic
