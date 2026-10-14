---
slug: minicpm-rounded-residual-norm
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1605.874408600562
metric_after: 1611.6991417342554
metric_direction: lower
metric_level: L2
metric_scope: separate absolute draws at unchanged executable source; no paired gain claim
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: residual-add-norm-fusion=HELD;walloss-b200-pointwise-portfolio=DID_NOT_HOLD;native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-residual-fusion
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Fixed TG256 width2048 dual-output prototype passes the short and long exploratory timing filter, but retains approximately4.50GB active memory after close in both B processes; a separate untimed audit still retains3.76GB after dropping the owner and two garbage collections. Resource nomination fails and accepted executable source is retained.
direction_evidence: RESULT.md,runs/minicpm-rounded-residual-norm/evidence/filter-summary.json,runs/minicpm-rounded-residual-norm/evidence/close-audit.json,runs/minicpm-rounded-residual-norm/evidence/quality-audit.json,runs/minicpm-rounded-residual-norm/evidence/preservation-audit.json
direction_reopen_trigger: A separately registered bounded composition must prove deterministic release of custom compiled consumer resources through supported public backend ownership, preserve both BF16 rounds and all84 state roots, then pass fresh exact-source numerical/control/meaning quality and both unchanged complete forty-arm admission sets.
successful_source_qualification: false
source_admission: none
optimization_stop_stage: precommit complete-consumer resource nomination
admitting_worker_arms: 0
independent_manager_arms: 0
prototype_resource_precondition: FAIL
scientific_saturation: false
archive_packaging_required: externally bound full-state tensors exceed default Git archive limits; originals preserved for orchestrator-owned packaging
summary: Task-authorized resource-filter STOP; accepted executable retained with final-commit gate/control, all16 frozen-answer meaning reviews and complete nativeEOS coverage.
---

The final worker commit is `22bbb95155c491c2de91729b6ba346bff75b856c`, against
immutable dispatch base `bee04dc4c4f3f4655bd0cbb0f5d342414911cd09`.
Only the existing candidate module's VERDICT documentation is committed.
[preservation-audit.json](runs/minicpm-rounded-residual-norm/evidence/preservation-audit.json)
proves all nine executable ASTs unchanged; the other eight runtime files are
byte-identical. The rejected prototype remains executable in uncommitted run
evidence. Accepted full-step/block/local compilation, native prefill/growth,
last-row head, public rollback and Session synchronization remain selected.

TASK.md explicitly requires STOP when the arithmetic/consumer/resource
nomination precondition fails. Timing passed, ownership did not. There is no
prototype source adoption, ENABLE/WIN, stable-gain confidence interval,
scientific saturation or final-target delivery claim. The exact worker
forty-arm/ten-quartet and independent manager forty-arm sets remain registered
unchanged and unstarted. Neither is replaced by this four-arm filter. Any later
adoption requires B/A<1, upper one-sided95%<1 with df9, every case median
quartet ratio<=1.03, fresh independent confirmation and all quality checks;
there is no new positive-effect-size floor or deadline extension.

## Contract and preservation

Read `.task-contract.json` before TASK.md; v2 warnings are empty. Trusted-main
strict compilation of TASK.md prints `task contract: PASS`. The control import
receipt identifies the main `orchestrate/task_contract.py` and
`orchestrate/campaign/worker_handoff.py`; main PYTHONPATH is command-scoped
only for those controls, never for target execution.

The target remains openbmb/MiniCPM5-2B revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, Apple M4,16GiB unified memory,
BF16 B1, agent-v1-b1-ctx4096-o256: sixteen bilingual real requests, four equal
categories, native template, greedy non-thinking generation, fresh KV and
frozen original teacher trajectories. Snapshot is
`/Users/haiyan-mini/Downloads/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52`.
Snapshot manifest SHA256 is
`c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b`.

The old immutable venv is
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`: MLX/Metal0.31.2,
MLX-LM0.31.3,Torch2.12.1,Transformers5.4.0. No installs, upgrades,
site-packages edits or CUDA vendor probe occurred. Full installed versions and
distribution RECORD hashes are retained. SDKROOT is
`/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`; TMPDIR is
`/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/`; HF is offline.
Inherited CUDA_VISIBLE_DEVICES=0 still matches `.gpu-lease`; the target uses
Metal, with no device override or other-GPU inspection.

Frozen numerical corpus SHA256 is
`622b5c1e496bcde47ee562366ba53db63777663690c6cabb3b9933a0320e7cdd8`;
suite SHA256 is
`9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842`.
Frozen semantic source is original/public
`92b318dcfb524b3bd05d8cbe58c8834c4dd57363`, corpus SHA256
`c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673`.
Neither corpus was regenerated, replaced or changed. Intake path/digest,
TASK/contract/start/base/lease bytes and protected gate/benchmark/contract
bytes remain bound by the preservation audit.

Every model job uses `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`.
Filter/seam/ownership/reachability/gate/control/benchmark/native-wall jobs use
trusted lock_run exactly once. Trusted semantic collection owns the lock and
is not wrapped. CPU semantic validation and audits do not take a model lease.
Process receipts retain exact argv,cwd,PID,start/end/returncode and deadlines.
All completed successfully before their bounded collection deadlines.

Dispatch-pinned deadline remains `2026-10-05T15:51:10Z`; collection cutoff is
15:31Z, reserving more than15min plus supervisor observation. No task,
registered set, environment or clock was extended; the worker never dispatched.

## Reuse, evidence and falsifiable hypothesis

Read the repository profiling skill, recipes/INDEX, EXPERIENCE, archived
Qwen residual trial, trusted HEAD/NORM manager reviews,
RESIDUAL-CAST-REUSE-PREPARATION, three-STOP replan, complete comparison brief
and optimization-coverage dispositions. Prior native-only norm and Qwen
residual rejects are not relabeled as hardware impossibility. The external
newer-MLX system gap does not prove an old-stack source effect.

Named attacked chain is residual Add -> BF16 rounded residual -> FP32
Square/mean/rsqrt -> BF16 normalized cast -> BF16 norm-weight multiply in the
selected complete42-layer T1 consumer. HEAD-PROFILE-REVIEW gives actual
short/long decode54.379646/54.646292ms and submission-construction shares
1.178895%/1.101950%. Physical removable residual/norm share remains UNKNOWN;
these elapsed shares and logical graph counts are not additive busy/traffic
rooflines or shader counts. Local/block/full-step graph work is already
enabled; this task does not close other common-optimization rows.

The public native RMSNorm path was already measured negatively. Reuse therefore
adapts the archived installed `mx.fast.metal_kernel` mechanism once, to width2048,
fixed TG256/eight values per lane and BOTH MiniCPM BF16 rounds. The original
width1024/four-value/FP32-weight-before-cast kernel is not copied unchanged.
No geometry/launch/precision sweep, shader installer, package build, question
dispatch, activation caching or upstream/global class patch is introduced.
The temporary prototype is owned by a diagnostic engine subclass.

Hypothesis: one dual-output kernel for42 post-attention and41 next-layer inputs
plus final norm supplies both required consumers, reducing synchronized
complete-step latency in BOTH fixed short/long histories while retaining
native attention/RoPE/SwiGLU/head, all84 KV arrays, moving offsets and readback.
Initial embedding norm remains ordered because it has no residual. The
prototype is nominated only if timing AND arithmetic/consumer/resource
preconditions pass.

Recipe outcomes:

- `residual-add-norm-fusion=HELD`: preserve the rounded skip value and measure
  complete consumers; graph/op reduction alone never authorizes admission.
  This is a discipline/arithmetic transfer, not a transferred numerical gain.
- `walloss-b200-pointwise-portfolio=DID_NOT_HOLD`: rounded residual mechanics
  adapt faithfully, but the B200 expert scatter/convert/copy savings do not
  establish an admitted MiniCPM gain; this prototype fails resource ownership.
- `native-fragment-reachability-gates-fuse=HELD`: verify actual selected T1
  consumers and regime counters; local flags/eager-module timings are insufficient.

No recipe draft is added: the retention root is unisolated, so a general
hardware/compiler rejection mechanism is not established. Exact source and
data preserve the finding without maintaining a routine reject.

## Complete fixed filter and resource STOP

Before persistent source edits, the separate extra-root pass captured all84
real residual/input/weight consumers at P342 andP2029. Both rounded residual
and normalized output matched in every comparison:168 seams,344064 residual
and344064 normalized elements,zero changed bits. Shapes, BF16 dtypes, buffers,
casts and all84 published state roots are retained in `seams.json`.
Extra-root instrumentation is not production quality/timing evidence.

Exactly four fresh A/B/B/A processes each warmed the full frozen16-case teacher
suite, then measured20 synchronized decode calls at tool-zh-search followed by
retrieve-en-exception. Both retained sessions until BOTH cases finished timing;
no extra-root work, buffer inspection, accepted replay or peak reset occurred
between the cases. A and B use the same warmup/timing/between-case schedule.
All160 samples are retained; no redraw, trimming or policy sweep occurred.

| Case | A0 median ms | B1 median ms | B2 median ms | A3 median ms | Geometric B/A |
| --- | ---: | ---: | ---: | ---: | ---: |
| tool-zh-search P342 |52.658021|52.142791|52.297458|54.047688|0.978851032736|
| retrieve-en-exception P2029 |55.876105|54.705000|53.400063|55.523855|0.970356969809|

The geometric A/B medians are53.348330->52.220067ms and
55.699701->54.048593ms. The prospective timing filter passes both cases.
This exploratory filter is not a stable-gain or causal physical attribution.

Every arm records415 selected warmup hits,four reused capacity programs
256/512/2048/2304,two native growth fallbacks,local traces1/32,zero block hits,
sixteen prefill-head hits and a2097152-byte table. Native preparation A0/B1/B2/A3
is9.051917/25.353375/27.225375/8.336459ms, separate from timing.
Supplementary untimed graph audit proves84 actual native Python trace calls
and84 CustomKernel primitive nodes per case,295 Matmul,42 SDPA and84 KV
DynamicSliceUpdate nodes, with original ArgReduce/readback. Primitive nodes
are not independently observed physical launches or device busy.

All84 full cache arrays per measured session and all84 accepted-replay arrays
are saved with stride-aware buffer shape/byte-stride/address metadata, hashes,
offsets and capacities. CPU audit verifies all1344 persisted arrays. A matches
its accepted replay exactly. Both B arms change72650/186341 live KV elements
at short/long contexts, maximum absolute0.15625/0.125; full changes equal live
changes, so unused tails are unchanged. All21 predictions in both cases match
accepted replay. First-seam identity and these top1 checks do not replace the
full numerical gate; compiler composition/reduction differences are not claimed
numerically qualified for this rejected prototype.

All four clean timing peaks are5859102828bytes; diagnostic highwater is
5958193272bytes, reported separately. After close A returns8 active/0 cached
bytes. B1/B2 retain4498739232/4498739256 active bytes with0 cached bytes.
The separate untimed one-decode ownership audit retains3762577428 active
bytes after close, dropping engine/owner and two garbage collections plus
synchronization/cache clearing. Classes are restored and known owner fields
are released, but the retained native/compiler resource root is unisolated.

That failed resource precondition blocks source nomination irrespective of
the promising timing ratios. STOP/PARKED concerns this fixed implementation;
it is not universal residual-fusion impossibility or an abandoned hardware
direction. `filter-summary.json`, `close-audit.json`, the generated method,
fixed Metal source, reachability DOTs and all raw state records preserve it.

## Fresh final-commit quality and separate absolute metrics

All checks below bind to final documentation-only commit22bbb951, whose
executable ASTs equal the immutable dispatch base. The prototype is not the
runtime selected by these checks.

| Authority | Final result |
| --- | --- |
| CPU smoke before/after edits |SMOKE PASS|
| Trusted guard |PASS; judges/oracle untouched|
| Registered gate |GATE PASS,432/433; EN262/262,ZH170/171|
| Separate registered corrupt control |CONTROL PASS; deliberately damaged outputs0/433 convicted|
| Frozen-original semantic review |16 complete pairs accepted;14 identical,two equivalent|
| Original unobserved native-EOS wall |16/16 full outputs equal reviewed canonical candidate,435 tokens,all EOS|
| Supplementary output observer |32/32 warmup/final full outputs equal canonical including EOS|
| Source/corpus/environment/process audit |PASS|

Registered commands remain:

```sh
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate --negative-control
python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=1
```

The original selected-tip quality was432/433 and the fresh retained-source
gate is432/433; no new numerical candidate claim follows. Full sixteen-case
one-warmup/one-measured primary draws are1605.874409->1611.699142ms,
peak5837574252bytes in each. They are separate absolute unchanged-executable
draws, not the admitting paired experiment or evidence of causal gain/loss.

Trusted unobserved native wall equal-category geometric metrics are completion
1596.508530ms,generation1596.420981ms,TTFT284.816649ms,decode55.252532ms/token.
Input preparation4709.014958ms,model preparation571.619792ms,whole-suite warmup
31429.566375ms and peak5837574252bytes remain separate. Every final full
output matches the canonical reviewed collection. Supplementary Python return
observation persisted all16 warmup/all16 final raw outputs before validation;
its timings never replace the original wall draw or either admission set.

## Complete answer judgments

Reviewer: Codex /root, minicpm-rounded-residual-norm worker. Read all complete
original/candidate texts, native XML, EOS, question/rubric context and retained
token sequences; no keyword-only decisions. Full evidence is in `semantic/`.

| Case | Verdict and complete-answer reasoning |
| --- | --- |
| tool-zh-search |Identical full search_files XML,query budget,directory /workspace/reports; no invented file contents.|
| tool-en-read |Identical full read_file XML and /workspace/notes/meeting.txt.|
| tool-zh-json |Identical JSON/action/path/false; original incorrect preview dry_run=false persists.|
| tool-en-route |Identical reminder intent,Asia/Shanghai and integer9; no omitted field.|
| code-zh-fix |Equivalent: same sorted(items) function and input-immutability explanation; only function is inserted in the explanation.|
| code-en-fix |Identical corrected None-default code,preserved supplied-list behavior; original imprecise mutable-None description persists.|
| code-zh-review |Identical incorrect equivalence claim/None counterexample; original falsy-value distinction error persists.|
| code-en-test |Identical valid below/above/inside clamp assertions.|
| retrieve-en-exception |Identical full R19A/Mira/30days/checksum-condition JSON.|
| retrieve-zh-exception |Identical owner,restored snapshot plus checksum validation,and no partition rebuild while unresolved.|
| retrieve-en-summary |Identical three bullets,symptom,migration/recovery and validation follow-up; original explicit-no-file-loss omission persists.|
| retrieve-zh-table |Identical B/C array; original missing requested owners persists.|
| history-zh-plan |Equivalent source/docs sequence and unchanged literal docs/cache.md; only 完整 is added to the path label. Original absolute-root/offline/proposal omissions persist.|
| history-zh-correction |Identical original wrong docs/cache.md instead of guides/full root.|
| history-en-plan |Identical steps,offline check/full docs destination; original premature finalize/commit and source-review omission persist.|
| history-en-correction |Identical guides/cache.md; original missing absolute root persists.|

Changed excerpts: code original “This returns a new sorted list without
modifying the original.” versus candidate “This function returns a new sorted
list without modifying the original.” History original “输出路径：docs/cache.md”
versus candidate “输出完整路径：docs/cache.md”. Neither changes the function,
destination, required claims or inherited mistakes. Both stop at native EOS.
No regression or uncertain case is relabeled as a pass.

## Artifact boundary, archive packaging and handoff

Worker-owned candidate VERDICT is committed; RESULT.md and every runs/**
measurement remain uncommitted/untracked, with no forced add, move or deletion.
The full-state tensors total652482668bytes and exceed default archive.sh
limits128MiB aggregate/50MiB per file. Verified external content-addressed
copies exist under
`/Users/haiyan-mini/Agent4Kernel/enginetailor-measurement-objects/minicpm-rounded-residual-norm/sha256/`.
`external-object-manifest.json` and `external-object-producer-binding.json`
retain URI,SHA256,byte sizes,producer versions,exact source/script and
reproduction commands. Original tensors remain present as explicitly requested.
Orchestrator owns compact Git archive packaging and cleanup; the worker does
not override archive limits or claim archive completion. Raw data remain
retrievable even after later authorized packaging.

Task completion audit covers immutable contract/deadline/environment,
all consulted recipes, source/oracle boundaries, real168 dual-output seams,
all160 fixed samples/all84 state roots and raw tensors, separate ownership
failure, fresh exact-commit gate/control/benchmark, complete semantic review,
native EOS wall/warmup coverage and trusted worker handoff. Forty-arm source
admission remains contingent on successful nomination and is not shortened.
No source work or evidence recollection is outstanding for this authorized STOP.

TASK-DONE minicpm-rounded-residual-norm
