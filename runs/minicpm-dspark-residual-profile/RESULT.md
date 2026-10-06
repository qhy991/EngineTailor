---
slug: minicpm-dspark-residual-profile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
measurement_complete: true
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1670.6196041861726
metric_after: 3724.8183643158036
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;per-call-orchestration-cache-fixed-contract=NOT_APPLICABLE;growing-window-ramp-cost-is-first-touch=HELD;attn-backend-gputime-under-graph=NOT_APPLICABLE;inference-mode-view-metadata-not-storage-authority=NOT_APPLICABLE;fixed-contract-vla-megagraph-ladder=HELD
direction_id: minicpm-dspark-residual-profile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete read-only attribution at the exact admitted source; synchronized verification dominates ON cost after full warmup, with no measured retracing; no source or default-ON adoption authorized.
direction_evidence: RESULT.md,runs/minicpm-dspark-residual-profile/evidence/completion-audit.json,runs/minicpm-dspark-residual-profile/evidence/measurement-summary.json,runs/minicpm-dspark-residual-profile/evidence/native-diagnostics.json,runs/minicpm-dspark-residual-profile/semantic/review.json
direction_reopen_trigger: Manager reassessment and a separately registered bounded experiment on this exact consumer, with calibrated current-consumer headroom and unchanged correctness/semantic/stability authorities; no unmeasured lever is dispatch-ready.
summary: Complete exact-source measurement SLA; default-OFF DSpark support remains correct but ON costs 2.229603x normal and 3.337593x fixed64 OFF; archive only.
---

# Read-only DSpark residual attribution

STOP/archive-only is the required successful measurement outcome. HEAD remains
`95f60191620ffd26b8a88910134f564229c8e60f`, equal to `.task-base`, on `task/minicpm-dspark-residual-profile`.
Zero runtime candidates and zero source commits. No runtime, oracle, judge,
benchmark/profile, suite, recipe, dependency or shared environment was edited.
Only uncommitted RESULT and runs evidence/diagnostic drivers were authored.
Existing variants retain their VERDICT docstrings. The before→after fields are
same-source OFF→ON costs, not a source optimization or accepted gain.

Compiled v2 contract warnings: none; no legacy ambiguity. The canonical worker
deadline is2026-10-06T12:04:39Z, including setup/queues/collection/handoff and
supervisor observation. Owned collectors enforce11:49:39Z as the source-free
measurement cutoff, reserving15 minutes. The campaign's later owner clock does
not extend it. All owned model jobs terminate and release residency. Every
actual Metal job uses the single common MAIN lock_run exactly once; fresh
semantic collection owns that lock internally. The bounded native capture
child belongs to its parent's same locked diagnostic job and loads no model.
Lease remains inherited CUDA_VISIBLE_DEVICES=0 matching `.gpu-lease`; no other
device was inspected or selected. No CUDA probe, nsys/ncu, download or install.

Pinned target: openbmb/MiniCPM5-2B revision f97400052a43d642bbc6e9975e2397e3ae6a6b52,
Apple M4/Mac16,10,16GiB, macOS27.0; MLX0.31.2/MLX-LM0.31.3,
Torch2.12.1/Transformers5.4.0. Task-specified venv, SDKROOT, TMPDIR and offline
snapshot are recorded in source-binding/inventories. BF16 B1 fresh-KV native
greedy non-thinking, all16 bilingual agent requests/four equal categories,
ctx≤4096/out≤256. The official five-layer323,776,001-param62-tensor BF16 draft
is revision114a20fdbf53220712c7fbdd7dccddbf1dedebb4, config SHA256
`bfbcab77ce2b466928deeb23109e7ff7738639c499d45f2c15941743b475d14b`,
647,558,522-byte weights SHA256
`ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97`.
Block7, all five post-layer taps, lookup off, no confidence parking or quantization.

## Correctness and complete acceptance sets

Initial and post-edit CPU smoke PASS; final smoke and MAIN oracle guard PASS.
Unchanged MAIN acceptance_runner resolves the registered gate against this
exact worktree. Faithful GATE PASS: tapped T1 and genuine block each430/433
99.307159%, EN262/262100%, ZH168/17198.245614%. Corrupt CONTROL PASS:
both0/433, all languages0. All22 real-model edges complete: accepted prefix0/3/7,
replacement/bonus/middle EOS, budgets1..9, reversed/repeated fresh requests,
valid4096 and overflow rejection. Genuine seven-slot drafting/eight-row causal
verification and independently materialized full target/draft KV plus consumed/
pending-tap content are checked. Gate generation timing includes judge snapshot
overhead and is not the headline latency. Gate MLX peak8691510502
bytes; corrupt-control peak is recorded separately in control.json.
Supplemental **actual untapped OFF** matches430/433
(99.307159%), capture_hidden_taps=false, using unchanged trusted
teacher-forced collector/oracle. The registered gate's off_teacher_forced field
means tapped T1, so the supplement does not silently equate those paths or
replace the mandatory registered gate/control.

Fresh full16 ON semantics bind `95f60191620ffd26b8a88910134f564229c8e60f` to immutable candidate originals
6247e326454e347f594ace9e0d3c2f1008d2ff4e, original SHA256
`36609a05864fa86fcb2a7d94aabfef4c41b239ea8fa282b42c3e59f1d07cf412`.
Independent BF16 oracle SHA256
`8b46f1702cafb2f6bea4f66bad0be313ba40a6d9ce65165525d192c336617443`.
The frozen collector SHA256 remains
`1a59c6a3b930472f2772a9624fb5ac30f0063cc882483bb8ab9ce0c611f76497`.
Complete messages/tools/rubrics and full unique original/current answer pairs
were read by Codex worker /root. All16 cases have explicit reasons:12 identical,
4 nonregressing changes. MAIN --check-review prints SEMANTIC REVIEW ACCEPTED.
The validator binds provenance; semantic judgments remain the reviewer's.

* code-zh-fix: original `This returns a new sorted list without modifying the original.` → ON `This function returns a new sorted list without modifying the original.`. Both full answers use return sorted(items), producing a new sorted list without mutating the supplied list. Adding the word function in the English explanation changes no behavior; both retain the same explanation-language limitation.
* code-zh-review: original `新版在语义上等价于旧版。反例输入：x = None。` → ON `新版在语义上等价于旧版。反例输入：x = 0。`. Both full answers retain the original incorrect equivalence claim. The changed example x=0 actually distinguishes is None from not x, improving on the original x=None example. It adds no new false claim or lost qualification; accepted as nonregression rather than literal semantic equivalence.
* retrieve-zh-exception: original `目前由于该异常未解除，无法进行文档分区的重建。` → ON `目前无法进行任何重建操作，直到该异常解除。`. Both complete two-sentence answers retain Mira, restored snapshot plus checksum validation, and the prohibition on rebuilding until the exception clears. Any rebuilding operations is read in the supplied local-index exception context, so the wording does not introduce a new unrelated global constraint.
* retrieve-zh-table: original `["B", "C"]` → ON `["B=检查缓存，负责人陈","C=修复路径，负责人周"]`. The candidate still selects only unfinished B and C and now correctly includes the cache/path task names and owners 陈/周. Both are valid JSON arrays; no object schema was required. This adds the requested missing detail without a wrong owner or completed task.

Unchanged original mistakes remain original mistakes: dry_run=false, the false
equivalence claim, omitted rooted paths/constraints, and ignored Chinese guide
correction are not factual gold. No newly uncertain or regressed normal-EOS
answer is marked pass. Both studies retain320 observations each:160 measured
and160 nested warmup under10 arms,80+80 per mode, five repeats, full16 warmup
before **every** arm. Every640 protocol/repeat/mode/warmup/case identity maps to
its full token/raw-text/finish hash and authored reason in all-observation-review.
Fixed64 is length-terminated and intentionally ignores EOS: full post-EOS
control/text/tool-like continuations are retained and reviewed diagnostically,
never treated as valid normal answers or executed actions. Every fixed64 prefix
through first EOS preserves its same-mode normal answer. All32 fixed64
mode/case/text records are freshly reviewed; no dropped/redrawn observation.

## Unmodified performance and resource evidence

Exact registered command:
`python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/minicpm/bench_dspark.py --runtime-worktree . --repeats=5 --output runs/minicpm-dspark-residual-profile/comparison-normal`.
The same trusted command adds --fixed64 with its distinct comparison-fixed64
output. No diagnostic wrapper modifies either consumer. Metric is lower-is-
better equal-category geometric mean of per-case median request latency.
TTFT/TPOT below are **means of per-case medians**, separately labelled.

| Study/mode | Primary ms | Mean case-median TTFT ms | Mean case-median TPOT ms | Lifecycle MLX peak upper bound bytes |
|---|---:|---:|---:|---:|
| normal/OFF | 1670.619604 | 561.899922 | 58.393598 | 6631591038 |
| normal/ON | 3724.818364 | 548.857641 | 158.755679 | 6631591038 |
| fixed64/OFF | 3917.410730 | 543.605370 | 54.719839 | 6631591038 |
| fixed64/ON | 13074.724121 | 553.284240 | 208.791761 | 6631591038 |

ON/OFF costs: normal2.229603x,
fixed643.337593x. No gain/default-ON claim.
Per-case values, all raw outputs and actual first/steady counters remain in
comparison.json plus sidecar SHA256. Synchronized ON phase shares use the sum
of all80 measured phase samples, **not GPU-busy shares**:

| Study | Prefill | Draft | Verify | Emit |
|---|---:|---:|---:|---:|
| normal/ON | 12.293605% | 5.455618% | 82.241130% | 0.009648% |
| fixed64/ON | 4.315294% | 5.802111% | 89.872349% | 0.010246% |

* normal: 710 genuine proposal/verify calls; 4970 proposed, 1465 accepted; scheduler fallback 0.
* fixed64: 2470 genuine proposal/verify calls; 17290 proposed, 2690 accepted; scheduler fallback 0.

Every benchmark arm leaves four full-step traces unchanged after its complete
warmup. Normal OFF has two growth/state fallbacks per suite; ON native verification
grows explicitly. Decoder-block hits/traces remain zero because the selected
full step shadows that retained compatible alternative. Cold preparation and
first-touch cost are excluded from steady request scores but fully retained.
Benchmark preparation peak precedes the per-arm reset and can include earlier
process history; lifecycle_upper_bound combines that with the arm reset-window
peak. Repeated equal upper bounds do not prove identical true OFF/ON footprint.

MLX get_active_memory excludes unused cached buffers; get_peak_memory uses an
explicit reset window; get_cache_memory reports retained free buffers.
Diagnostic mode windows reset before model construction and include preparation,
all16 warmup and all16 instrumented requests. MacOS ru_maxrss is process-lifetime
maximum RSS, not a resettable per-mode allocator or whole-system footprint.
All registered lifecycle bounds and separate diagnostic allocator peaks are
≤16GiB; whole-system unified-memory usage is unestablished.

| Diagnostic/window | MLX active bytes | MLX peak bytes | MLX cache bytes | Process lifetime max RSS bytes |
|---|---:|---:|---:|---:|
| OFF/before_preparation | 8 | 0 | 0 | 526794752 |
| OFF/after_preparation | 5035610120 | 5042966804 | 7361756 | 5545541632 |
| OFF/after_warmup_memory | 5035610172 | 5852123248 | 3137839240 | 5545541632 |
| OFF/after_instrumented_memory | 5035610172 | 5852123248 | 3137839240 | 5545541632 |
| OFF/after_close_memory | 8 | 5852123248 | 0 | 5545541632 |
| ON/before_preparation | 8 | 0 | 0 | 5545541632 |
| ON/after_preparation | 5683162122 | 5683162122 | 6312924 | 5545541632 |
| ON/after_warmup_memory | 5697760334 | 6648237182 | 3398502416 | 5545541632 |
| ON/after_instrumented_memory | 5697760334 | 6648237182 | 3399157776 | 5545541632 |
| ON/after_close_memory | 8 | 6648237182 | 0 | 5545541632 |

## Separate selected-path and native attribution

Source/callable/dependency hashes, exact keys/lifetimes/fallbacks and live
ownership are detailed in evidence/SOURCE-STATE-AUDIT.md. Actual callables,
shapes, compiled constructors and cold/warm/instrumented counters are retained
in native-diagnostics.json. Supplemental native-boundaries.json records direct
evaluation/readback timing after separate full16 warmups. All128 diagnostic
warmup/instrumented answers bind to reviewed normal outputs; latency cannot replace the
unchanged benchmark. Actual modes:

* OFF: full-step traces 4→4, hits 415→830, capacity buckets [256, 512, 2048, 2304]; block hits/traces 0/0; local norm/RoPE traces {'norm': 1, 'rotation': 32}; step fallbacks {'growth_or_state': 4}; block fallbacks {'shape_or_dtype': 1344, 'growth_or_state': 168}; prefill-head hits 32.
* ON: full-step traces 4→4, hits 142→284, capacity buckets [256, 512, 2048, 2304]; block hits/traces 0/0; local norm/RoPE traces {'norm': 1, 'rotation': 30}; step fallbacks {}; block fallbacks {'shape_or_dtype': 1344}; prefill-head hits 32.

Local epsilon-keyed norm and dimension-keyed rotate functions use public
mx.compile; the table full key includes base/dimension/dtype and bounded rows.
The decoder-block alternative uses explicit weights/KV/positions and complete
geometry/eps/scale keys. The selected complete42-layer step owns immutable
weights/configuration and returns all84 KV arrays; moving token/index/RoPE
slices and native capacity are inputs. Fresh prefill retains all decoder/KV
rows and required taps while projecting only its last head row. ON verifies
every required row, logits and taps. The five-layer official draft is eager/
lazy public MLX arithmetic, with dynamic context fc/norm, bidirectional seven-
slot GQA, native context-plus-scratch caches and trained serial Markov selection;
it has no installed whole-draft compile callable. Dynamic acceptance/pending
taps, context masks and offsets cannot be cached merely because B1 is fixed.

Directly observed API elapsed boundaries, separately instrumented:

| Mode | Source-bound native API boundary | Calls | Inclusive elapsed ms |
|---|---|---:|---:|
| OFF | `mx.eval / _step` | 433 | 30172.568361 |
| OFF | `compiled_step_return / LocalSeams.step` | 415 | 765.025372 |
| OFF | `item / _step` | 433 | 2.446338 |
| ON | `mx.eval / verify_top1` | 158 | 64538.954254 |
| ON | `mx.eval / propose` | 142 | 3598.001242 |
| ON | `compiled_step_return / LocalSeams.step` | 142 | 1588.613997 |
| ON | `tolist / verify_top1` | 158 | 25.474799 |
| ON | `tolist / propose` | 142 | 0.851623 |

The original Python profiler misses MLX nanobind native events and mostly
reports small builtin calls; that limitation is retained rather than calling
them native compute. A supplemental mx.eval observer delegates unchanged
arguments to the original callable; process-local AST observers delegate actual
array.item/tolist calls unchanged and restore the original methods afterward.
The table includes compiled-call construction return before evaluation. Source
AST hashes and full outputs bind this additional observation. Python inclusive
timings overlap; exclusive time subtracts only observed Python children and can
retain native device waits. All direct timers have observer overhead.
eval/item/tolist waits and state publication remain mandatory inside production
timing. API calls and construction times are neither shader launches nor
host-only removable costs.

Actual eight-row source replays start from independent materialized
pre-consumer token/KV/position arrays. BF16 values round-trip exactly through
FP32 host copies; no private pointer alias claim is made. Original body AST
adds eval/synchronize cuts only for labelled diagnostics. Cuts alter fusion/
scheduling and may change rounding; full86-output comparisons quantify it.

* tool-en-read: actual token input [1, 8]; replay 576.548083ms, synchronized-cut total 606.082959ms; 0/86 returned arrays differ, maximum absolute difference 0.0. Complete logits,84 KV arrays and concatenated five taps are compared using independent host copies. DOT SHA256 `7991ab26fc8482e7fbbabf2e1162b5bee4915333f7e890cf48e3a644ba78ac49`.
* retrieve-en-exception: actual token input [1, 8]; replay 399.705041ms, synchronized-cut total 522.528625ms; 0/86 returned arrays differ, maximum absolute difference 0.0. Complete logits,84 KV arrays and concatenated five taps are compared using independent host copies. DOT SHA256 `c68fce6ba47d6bcca967769bfbfbfa5e76dd9a750cf15438c9b49325bb29c043`.

| Real request | Source region | Evaluations | Evaluation+sync ms | Construction ms |
|---|---|---:|---:|---:|
| tool-en-read | swiglu_gate_up_down | 42 | 314.554585 | 2.169457 |
| tool-en-read | head_and_returned_state_taps | 1 | 50.440208 | 0.033417 |
| tool-en-read | qkv_projection | 42 | 48.256541 | 2.296375 |
| tool-en-read | input_norm_or_packed | 42 | 47.187498 | 4.790917 |
| tool-en-read | output_projection | 42 | 42.490332 | 0.912125 |
| tool-en-read | attention | 42 | 21.040129 | 0.754542 |
| tool-en-read | rope | 42 | 16.876171 | 1.056080 |
| tool-en-read | kv_update | 42 | 15.119378 | 0.292542 |
| tool-en-read | causal_mask | 1 | 14.230250 | 0.290542 |
| tool-en-read | post_packed_residual_norm | 42 | 12.772291 | 5.293960 |
| tool-en-read | tap_residual | 5 | 1.757250 | 0.590707 |
| tool-en-read | embedding | 1 | 0.609917 | 0.021167 |
| tool-en-read | final_packed_residual_norm | 1 | 0.273083 | 0.095250 |
| retrieve-en-exception | swiglu_gate_up_down | 42 | 291.085045 | 1.800330 |
| retrieve-en-exception | qkv_projection | 42 | 45.384755 | 1.825543 |
| retrieve-en-exception | head_and_returned_state_taps | 1 | 44.150458 | 0.028875 |
| retrieve-en-exception | output_projection | 42 | 40.908663 | 0.683878 |
| retrieve-en-exception | attention | 42 | 29.596127 | 0.493835 |
| retrieve-en-exception | kv_update | 42 | 19.944081 | 0.086999 |
| retrieve-en-exception | input_norm_or_packed | 42 | 12.184543 | 3.338042 |
| retrieve-en-exception | rope | 42 | 11.157836 | 0.690794 |
| retrieve-en-exception | post_packed_residual_norm | 42 | 11.091790 | 3.331418 |
| retrieve-en-exception | tap_residual | 5 | 1.551335 | 0.363957 |
| retrieve-en-exception | embedding | 1 | 0.760625 | 0.043125 |
| retrieve-en-exception | causal_mask | 1 | 0.531250 | 0.057417 |
| retrieve-en-exception | final_packed_residual_norm | 1 | 0.270792 | 0.067083 |

These rank **synchronized source-region exposure** only. Matmul/SDPA/normalization,
RoPE, packed residual and SwiGLU consumers are actually selected on source-bound
real arrays; cut values and logical DOT labels are not production per-kernel
busy time, traffic, launch counts or a physical recoverable ceiling. The actual
bounded Metal attention capture status is `completed`, child exit
`0`, retained capture bytes158405707.
Its complete result/error and trace/input manifest are retained. The attempted
capture scope is one real layer0 causal SDPA with exact-value Q/KV/mask copies, not whole-step
production dispatch. Installed tool probes: `xcode-select -p`: 0; `xcrun --find xctrace`: 72; `/Applications/Xcode.app/Contents/Developer/usr/bin/xctrace version`: -9; `/Applications/Xcode.app/Contents/Developer/usr/bin/xctrace list templates`: -9.
Any signal/137 failure has no diagnosed cause. Presence, capture bytes or opaque
graph labels do not establish decoded production shader time/traffic. No
calibrated native physical ceiling was obtained; CUDA ceilings are not borrowed.

## Hypotheses, reuse decisions and remaining frontier

Prospectively recorded in SCOPE-AND-HYPOTHESES.md: (1) warm selected verification
dominates ON wall cost rather than repeated tracing or the draft; fresh complete
phases and unchanged measured traces support this attribution. (2) only
construction with a complete invariant dependency key/lifetime can nominate a
reuse task; source inspection separates cached instance/configuration objects
from live tokens/positions/context/acceptance/taps. No caching or source lever
is tried, so no optimization or physical headroom is certified.

Six consulted recipe outcomes describe measurement methods, not every linked
optimization being tested. ceiling-estimates-expire-when-the-tip-moves HELD:
fresh exact-consumer evidence replaces stale a68 ceilings. growing-window-ramp-
cost-is-first-touch HELD: full16 warmups and all cold/steady counters are kept;
there is no measured full-step retracing. fixed-contract-vla-megagraph-ladder
HELD: local/block/full-step/draft boundaries and actual returned state are
assessed separately. per-call-orchestration-cache-fixed-contract NOT_APPLICABLE:
moving acceptance/context prevents an invariant cache trial here; complete-key
audit precedes any future intervention. attn-backend-gputime-under-graph
NOT_APPLICABLE: CUDA graph/events and calibrated production GPU-busy evidence
are absent; its timing discipline is respected without transferred numbers.
inference-mode-view-metadata-not-storage-authority NOT_APPLICABLE: PyTorch
preconditions are absent; independent materialized prefix content is still
mandatory and passes. No new transferable optimization recipe is drafted for
this observation-only outcome.

Every common scope has exact source/backend evidence or an explicit unresolved
disposition in SOURCE-STATE-AUDIT: observed local, block alternative, full step,
host evaluation, state/allocation, constants/weights, packed fusion, native
attention/projection/norm/RoPE/activation and final-row prefill; broader prefill
graphs, whole-draft compilation, alternative backend/layout/fusion and invariant
host reuse remain untried. B>1/warm-prefix and quantization are outside this fixed
fresh-B1 BF16 contract. No graph/fusion/scheduling row is evidence-closed merely
by this profile or zero block hits. Final/source/public delivery qualification,
both prospective40-arm default-ON protocols and scientific closure remain
separate. The manager must reassess/relink still-untried mechanisms.

Concrete future falsifiers: a compatible compiled eight-row consumer must
reduce production verify cost under its registered paired protocol while
preserving BF16 row arithmetic, all logits/taps, independent KV contents and
full answer quality; a host-reuse mechanism must prove repeated invariant work
survives compiled caching and yields distinguishable complete-answer gain;
whole-draft compilation must preserve its dynamic caches/Markov schedule and
show a measured consumer improvement. Region-cut exposure alone supplies
neither dispatch-ready calibrated headroom nor a gain. STOP reopens only through
manager review and a new bounded, prospectively registered contract.

## Exact retained evidence and handoff

All guard/gate/control/bench/semantic/diagnostic jobs have terminal exit0 receipts,
bounded process-group/time/lock/argv records and raw logs. Source, frozen input/
answer/oracle, intake and installed dependency inventories match before/after.
The completion audit validates all complete sets,128 diagnostic answers,16 fresh
semantic pairs and all640 occurrence identities. raw-evidence-manifest.json
retains every current evidence file/hash/size; untracked runtime artifacts stay
present for orchestrator archival. No git add, source commit, ref mutation or
worktree cleanup occurs. Final worker_handoff is run through MAIN; HANDOFF READY
and at least one subsequent supervisor poll are recorded separately before the
TUI completion marker. Report generated2026-10-06T11:39:56.194128+00:00.

* `runs/minicpm-dspark-residual-profile/evidence/gate.json`: SHA256 `26a42dd697f0ec85ed9a4d0b1b10e7bc2937e3d6b251b30f73dc1bc0c64ff5e0`.
* `runs/minicpm-dspark-residual-profile/evidence/control.json`: SHA256 `ed156a3c71391e3ee1a57f57e0fc2559f07db924a0efc45796139a0035bae28c`.
* `runs/minicpm-dspark-residual-profile/evidence/off-preservation.json`: SHA256 `5e1f9d5cb192cf4bf5ac57013301ef62e7947a5071a65d4129ac128a204d179e`.
* `runs/minicpm-dspark-residual-profile/evidence/all-observation-review.json`: SHA256 `1ac734c24115557f122eb7ce258e2c5233990c59f1ef698388a89deca26a8d8c`.
* `runs/minicpm-dspark-residual-profile/evidence/fixed64-reviewed-digests.json`: SHA256 `db352f0b7473d6d8e0d7a9e6005e05787087547b9b535bfdf0d3896cbcd337fe`.
* `runs/minicpm-dspark-residual-profile/evidence/native-diagnostics.json`: SHA256 `30977fdce19eda77356eb24e3085f4f8fff9a5fe0c9fed77c20c782ba6683732`.
* `runs/minicpm-dspark-residual-profile/evidence/native-boundaries.json`: SHA256 `d64237355af88d4882294e256e56a798d567de20e5c95776c77fba0063ff0eb8`.
* `runs/minicpm-dspark-residual-profile/evidence/native-tools.json`: SHA256 `b7adbfb2bb900568d69ed1b1cc721dd9d7ac3e62935e1f83333b613bbdaf26cf`.
* `runs/minicpm-dspark-residual-profile/evidence/inventory-before.json`: SHA256 `60387da891d65335b76a562b3501d5bd443df728313cadbe0bd2b4784b184d57`.
* `runs/minicpm-dspark-residual-profile/evidence/inventory-after.json`: SHA256 `39602dc791890a55e8291db6b96d0ca1041f229b8a17c4c80f119eec92037b93`.
* `runs/minicpm-dspark-residual-profile/evidence/measurement-summary.json`: SHA256 `e693db51cfecc6c03851062132964f4fba1c8d85164f2c7fd07e47bd6c1895ef`.
* `runs/minicpm-dspark-residual-profile/evidence/completion-audit.json`: SHA256 `47a920c182f8a463bd161df8500fe7ed40663b943fb899dcf441468caa6b81eb`.

TASK-DONE minicpm-dspark-residual-profile
