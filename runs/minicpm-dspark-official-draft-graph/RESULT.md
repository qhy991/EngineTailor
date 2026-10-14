---
slug: minicpm-dspark-official-draft-graph
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: registered performance stability anchor missed; numerical/state/normal-answer checks passed
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1102.463256783833
metric_after: 1106.0395200160424
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark_gain
precision: bf16
fp8_baseline_attr:
recipe_outcomes: minicpm-prefill-last-position-head=NOT_APPLICABLE;prefill-bucket-graph-capture=NOT_APPLICABLE;iterative-denoise-graph-replay=DID_NOT_HOLD;fixed-contract-vla-megagraph-ladder=HELD;torch-compile-fusion-reopens-graph-replay-stop=NOT_APPLICABLE
direction_id: minicpm-dspark-draft-graph
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete official proposal compilation passed quality/state/control and full normal-answer review, but two of five fixed worker source pairs were slower; every-pair-positive stability rule failed.
direction_evidence: RESULT.md,runs/minicpm-dspark-official-draft-graph/source-pair.json,runs/minicpm-dspark-official-draft-graph/source-pair-review.json,runs/minicpm-dspark-official-draft-graph/evidence/final-evidence-summary.json,runs/minicpm-dspark-official-draft-graph/evidence/comparison-reviews.json
direction_reopen_trigger: A changed compiled lowering or state-publication/projection mechanism with measured real-body headroom and preserved live geometry, followed by a newly bounded complete quality/control/semantic and independently confirmed every-pair-positive source draw; unchanged-source redraw is not a reopen.
summary: Official full-proposal MLX compilation was faithful but failed its complete registered source-gain anchor; archive STOP only, default OFF.
---

STOP. The authoritative registered gate printed GATE FAIL because the performance
anchor failed. Its numerical/state subgate passed. The separate corrupt-output
control printed CONTROL PASS and the trusted semantic review accepted all16 cases.
No source integration, support-only ENABLE, default-ON admission or target delivery
is claimed. The trial remains only on the isolated task branch for archival.

Target and binding: Apple M4/16GiB/macOS arm64, BF16, B1, ctx4096, normal EOS
max256, greedy non-thinking, fresh KV; sixteen bilingual real requests in four
equal-weight categories and the native checkpoint template. Target revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`; official DSpark revision
`114a20fdbf53220712c7fbdd7dccddbf1dedebb4`, 62 BF16 tensors/323776001 parameters,
seven proposals/eight verification rows, target taps[1,10,20,30,39], lookup OFF.
Dispatch base `a84f8e94aa2bf44733c1806be13b4b55ca7c8dd5`; measured candidate `54c03097fcda119cb2669dc8aa102010b12c838d`.
Only `enginetailor/models/minicpm/dspark.py` changed (one runtime commit).
Original corpus SHA `36609a05864fa86fcb2a7d94aabfef4c41b239ea8fa282b42c3e59f1d07cf412` and reference SHA
`8b46f1702cafb2f6bea4f66bad0be313ba40a6d9ce65165525d192c336617443` were preserved. The v2 contract has no legacy
warnings or unresolved parameters. Both variants retain VERDICT docstrings.

Evidence before optimization: read the profiling skill, recipes/INDEX and
EXPERIENCE, all five full declared recipes, objective/owner amendment, trusted API,
paired-source design and source-gain policy. The admitted base's ten runtime files
were byte-identical to measured b98f0229406b21f90cec12744521d81010e29ae7, validated
in source-environment-bindings.json/base-git-blobs.txt/profile-source-equality.diff.
The source-bound 80-request phase account exposes draft16.157723%, prefill37.489169%
and verify46.296119% of inclusive normal request wall; fixed64 draft21.580771%.
These are phase exposures, not GPU busy or recoverable speedup ceilings. M4 uses
MLX/Metal; no CUDA vendor probe, Qwen gate, nsys/ncu or another GPU was invoked.

Hypothesis1: compile the complete official proposal using installed public
MLX0.31.2, including context fc/hidden norm, shared embedding, all five native
bidirectional GQA/MLP/norm layers, full seven-row shared head and the full Markov
chain. The claim is a stable lower manual-ON normal-EOS request latency on the
exact source-pair rule while preserving correctness and live state. One
non-positive pair, case ratio>1.03 or any quality/state/semantic failure falsifies
admission. There is no positive effect-size floor.

Within the first25min, real-weight/nonzero-context probes established full-body
callability and moving-prefix feasibility. Initial probes exposed a tokenizer
BatchEncoding conversion error, unsupported shapeless Slice shape inference,
then incorrect logits/proposals when one shapeless trace crossed empty/nonempty
prefixes or context lengths. All attempts are preserved. A probe's FEASIBILITY
PASS marker means callability; its false equality fields remain failures. The
compiler lowering cause was not independently isolated, and no broad graph
impossibility is inferred.

The final graph separates fresh and nonempty prefixes and keys by context length.
Fresh graphs are shape-specialized; retained graphs vary only nonempty valid-prefix
length. Live RoPE offset is an int32 array, and ten native KV arrays expose exactly
the current valid prefix. The pure body returns ten new context/scratch KV arrays;
native update_and_fetch, allocation/growth, eval/readback and trim(7) remain outside.
Take replaces the unsupported static Slice selection. No invalid padded slots,
content memoization, reduced head rows, altered weights, causal draft mask,
no-draft fallback or changed package is used. A source AST audit confirms unchanged
generation/acceptance/EOS/budget/trim/pending-tap schedule except three read-only
diagnostic statements. All five selected target OFF mechanisms remain unchanged.

The separate real-input fidelity diagnostic matched eager proposals on102/102
sampled calls and every one of the ten retained KV arrays bit-for-bit, with23
traces/79 evaluated compiled reuse calls and zero fallback. Its7189752564-byte
MLX peak includes two diagnostic drafters sharing one target. This is fidelity
evidence, not latency admission or a free-running token-identity language gate.

Registered measurement: exact `python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/acceptance_runner.py .`,
using safe-path trusted MAIN imports under its common Metal lock. Five fresh-process
alternating AB/BA pairs; every arm's full ordered16 untimed warmup plus full16
measured normal-EOS requests retained. No trimming, redraw, omitted warmup, subset
acceptance or optional stopping.

| Pair | Order | Base ms | Candidate ms | Gain |
|---|---|---:|---:|---:|
| 0 | base → candidate | 1096.671248 | 1114.493833 | -1.625153% |
| 1 | candidate → base | 1111.683607 | 1103.400842 | +0.745065% |
| 2 | base → candidate | 1120.741975 | 1155.940304 | -3.140627% |
| 3 | candidate → base | 1098.620417 | 1093.325792 | +0.481934% |
| 4 | base → candidate | 1094.426945 | 1093.126249 | +0.118847% |

Aggregate equal-category geomean of case medians: 1102.463257 → 1106.039520ms,
a 0.324388% regression. Median paired gain +0.118847%;
every-pair-positive=false. Worst per-case median ratio is
`code-en-test`=1.029696441213, within1.03; all16
ratios are in source-pair.json. The two negative pairs alone block admission.
A positive point estimate/median cannot override this prospective rule. No fresh
independent draw or independent320 ledger is claimed; those are supervisor duties
before any eligible integration, and this worker candidate is ineligible.

Quality on this exact commit: untapped OFF, tapped T1 and block7 teacher forcing
each430/433=99.307159% overall, EN262/262=100%, ZH168/171=98.245614%; all registered
floors pass. All22 state checks passed: accepted prefixes0/3/7, replacement/bonus
EOS, budgets1..9, model-derived EOS slots0/1/3/7, fresh reverse/repeat, valid4096
span and overflow rejection. Forced state fixtures remain separate from genuine
proposal runs. The separately invoked exact `acceptance_runner.py . --negative-control`
rejected corruption: all three teacher-forced paths0/433, control_passed=true.
Its normal generated answers were also fully reviewed;32 auxiliary gate/control
answers reused exact source/payload-hash decisions in quality-output-review.json.
In this complete source draw, every case's full normal token/text/finish hash is
also identical between base manual-ON and candidate manual-ON, including warmups.
This observed identity is diagnostic, not a replacement for teacher forcing.

Full semantic evidence: fresh16 original/ON pairs in semantic/, complete pinned
messages/tools/rubrics and all full decoded pairs read by Codex worker /root.
Twelve are identical; four are non-regressing changes with full excerpts and
case-specific reasoning. code-zh-fix adds “function”; code-zh-review changes
“x = None” to “x = 0”, a real distinguishing counterexample while retaining the
original erroneous equivalence claim; retrieve-zh-exception retains Mira and the
snapshot/checksum unblock plus rebuild prohibition; retrieve-zh-table changes
`["B", "C"]` to `["B=检查缓存，负责人陈","C=修复路径，负责人周"]`, adding correct
source-supported ownership. The original dry_run=false error, wrong docs path,
relative-path omissions and other original reasoning/constraint errors were
explicitly recorded rather than called optimization failures. No uncertain or
unreviewed normal answer was labeled a pass. Trusted --check-review accepted.

The separate source-pair-review.json binds all320 ordered role/source/repeat/case/
warmup occurrences, full original/candidate token/text/finish payloads, named
decisions and exact raw artifact hash (32 unique source-bound payloads). The
comparison-reviews.json binds another640 occurrences, full16 warmup per arm,
both OFF/ON modes/all5 repeats in both completed studies, producer/source/corpus
hashes and named full decisions. Exact repeated payloads reuse already-read
decisions by case/source/output hash. Fresh16 + source320 + comparison640 =976
required reviewed outputs, plus the separate32 auxiliary quality outputs.

Both comparison studies are descriptive and explicitly speed_admission=false.
They compare OFF versus ON on the candidate source and cannot establish this
graph's incremental gain or change default OFF. Every fixed64 row retains all64
tokens/finish=length, including post-EOS text. All first-EOS prefixes exactly bind
previously reviewed normal answers. Full tails contain repeated delimiters,
repeated/fabricated prompts or tool/code fragments, sometimes truncated at64.
These are named diagnostic decisions, not accepted normal responses; no generated
instruction/tool fragment was executed. Raw tails were never truncated for review.

| Study | Mode | Request geomean ms | Request TTFT median ms | Request TPOT median ms |
|---|---|---:|---:|---:|
| normal EOS max256 | OFF | 1526.528420 | 207.032854 | 52.446627 |
| normal EOS max256 | ON | 1094.988044 | 213.325083 | 32.874926 |
| fixed64 diagnostic | OFF | 3820.439838 | 208.373375 | 53.289557 |
| fixed64 diagnostic | ON | 3345.622138 | 218.193146 | 43.634198 |

TTFT/TPOT medians above cover80 measured rows per mode. Detailed cases, phase
timings, proposal/acceptance counters and complete warmups remain in raw studies.
Inclusive measured phase sums divided by actual request wall (not exclusive
device time or a physical bottleneck attribution):

- source base: prefill 37.933408%, draft 15.999239%, verify 46.006432%, emit 0.025035%.
- source candidate: prefill 38.200187%, draft 15.849185%, verify 45.885617%, emit 0.025867%.
- normal OFF: prefill 27.465635%, draft 0.000000%, verify 72.519709%, emit 0.000000%.
- normal ON: prefill 38.352868%, draft 15.821150%, verify 45.767523%, emit 0.025457%.
- fixed64 OFF: prefill 13.341089%, draft 0.000000%, verify 86.649552%, emit 0.000000%.
- fixed64 ON: prefill 15.402504%, draft 21.501362%, verify 63.036410%, emit 0.034869%.

Graph audit validates every candidate/ON occurrence's dispatch/evaluated-proposal
delta equals genuine proposal_calls, proposed_tokens=7*calls, completed reuse
hits=calls minus Python traces, and zero fallback. All measured trace deltas are0.
Source arms finish23 traces: fresh context lengths[76, 77, 83, 89, 91, 100, 126, 168, 169, 181, 183, 338, 342, 2029, 2032],
retained context lengths[1, 2, 3, 4, 5, 6, 7, 8]; exact prefix length is
live, native256-slot cache growth stays external. Source cold evaluated proposal
cost range795.160753..2546.297835ms
is recorded separately from warm measurement. Preparation peaks/model preparation
and before/after compiler counters are present in every raw arm; current draft
counters are cumulative row before/after fields. “Executable hits” means evaluated
public compiled calls without Python retrace, never physical kernel launches.

| Candidate/ON observations audited | Rows | Lifecycle MLX peak upper bound bytes |
|---|---:|---:|
| source candidate | 160 | 6631591932 |
| normal comparison ON | 160 | 6631591932 |
| fixed64 comparison ON | 160 | 6631591932 |

All graph/arm MLX lifecycle upper bounds include preparation and stay<=17179869184
bytes. Active/cache/peak scopes and maxima are retained in final-evidence-summary
and raw rows. MLX allocator peaks do not establish whole-system footprint.

Hypothesis2, exploratory filter only: concatenate official gate/up weights to
reduce paired MLP projection dispatches inside a compiled M7 body. Tested actual
first-real-input post-attention hidden values, all five layers,20 alternating
operator repetitions, exact BF16 outputs/max_abs0. Original→packed mediansms:
layer0 1.671083→1.696313; layer1 1.399437→1.390083; layer2 1.369375→1.381980;
layer3 1.378437→1.377729; layer4 1.370730→1.385813. No consistent improvement;
not nominated for a second runtime version or an acceptance claim. Every packed
weight is50331648 bytes; probe peak5987011750. This flat filter does not prove all
MLP/projection mechanisms impossible. The task's STOP is determined by the complete
registered graph source-pair draw, not by this filter.

Recipe decisions:

- minicpm-prefill-last-position-head — NOT_APPLICABLE to seven required draft
  rows; it prevented unauthorized cropping. Existing selected prefill narrowing
  and complete target KV/taps were preserved.
- prefill-bucket-graph-capture — NOT_APPLICABLE as a CUDA/stable-address prefill
  implementation here. Its warmup/cold-lifecycle distinction informed full16
  warmups and preparation accounting; no capture or CUDA result was transferred.
- iterative-denoise-graph-replay — DID_NOT_HOLD as an E2E speedup on this live
  prefix/context draft. Explicit array/state boundaries informed the genuine
  full-body trial, but fixed-shape CUDA replay/bit identity is a different
  mechanism; the complete source gain failed.
- fixed-contract-vla-megagraph-ladder — HELD as a bounded decision procedure:
  distinguish selected target local/block/full-step graphs from this complete
  draft graph, retain cold/state/output boundaries, and stop this coarsening
  when the exact paired discriminator fails. No VLA effect size was transferred.
- torch-compile-fusion-reopens-graph-replay-stop — NOT_APPLICABLE to installed
  MLX/Metal as an Inductor/CUDA implementation. Its separation of compilation
  from replay prevented treating this STOP as all graph/fusion saturation.

A CONDITIONAL geometry/fidelity recipe draft is retained as evidence/recipe-draft.md
for manager curation. Tested lesson: successful shapeless callability alone does
not prove live geometry fidelity; partition and explicit arrays need actual
full-state diagnostics and end-to-end gates. Allowed source_change_paths contains
only dspark.py, so no recipe/test path was committed. Routine reject source should
stay in the archived diff, not the maintained portfolio. Remaining physical
traffic/lowering or state-publication opportunities are unmeasured here; no
roofline, calibrated recoverable ceiling or scientific saturation is asserted.
Reopen only on changed mechanism/preconditions and measured real-body headroom,
then a new legal complete gate/paired protocol, not a redraw of this result.

Environment: immutable `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`,
MLX0.31.2/MLX-LM0.31.3/torch2.12.1/transformers5.4.0, SDKROOT MacOSX15.4.sdk,
model path from TASK/user and official cached draft. CUDA_VISIBLE_DEVICES=0
matches .gpu-lease unchanged (Metal target); no other device inspection/selection.
Every model job used the single MAIN lock_run Metal lock; semantic adapter owned
its lock. No environment/package/stock-site-packages edits. All53 installed
distribution RECORD hashes unchanged. Final source/runtime, TASK/contract, frozen
corpus/reference and artifact bindings passed final-integrity-audit.json.
Initial and after-edit smoke passed, and final smoke passed. MAIN guard and
trusted safe-path task-integrity checks passed. An initial older local-registry
check reported unknown gate; the corrected trusted MAIN check passed with
unchanged TASK/contract. A first derived integrity-audit inventory check mistakenly
searched only top-level41 RECORD files; recursive lookup includes the12 unchanged
setuptools vendor records and passed all53. That audit error and correction are
retained in integrity-audit-first-attempt.txt. Failed feasibility/check attempts
are preserved.

Cost: dispatch17:31:20Z; report prepared2026-10-06T18:28:24.121464+00:00; elapsed
57.069min before final handoff. Immutable deadline
20:31:20Z,180min, never extended;15min handoff reserve remains. One committed
runtime version of maximum2, one complete registered source-gain run, one
separate control, one fresh semantic collection and two full comparison studies.
Exact commands/start/end/elapsed/exits/raw log hashes are in collection-receipts.
All source was committed before final collection. RESULT.md and every runs/**
artifact remain present and uncommitted; no cleanup, ref mutation or remote push.
Final worker_handoff must report READY before TUI completion. The supervisor's
next observation/independent disposition remains controller-owned.

Core artifact hashes (full ledger payloads remain in the files):

- `runs/minicpm-dspark-official-draft-graph/source-pair.json`: `f1edf034bec2d72ce42aedf9615becfeed06e3dbea7801f9ae98300f44f4c352`
- `runs/minicpm-dspark-official-draft-graph/source-pair-review.json`: `c49211dc2d4cec2ac068875b9b02878bb5ba5f0c1a4eec71c46c3b8f08da18c5`
- `runs/minicpm-dspark-official-draft-graph/semantic/candidate.json`: `f7ac588d362a546eca16f164683ed05767f84748a497e83d81229004fed3416a`
- `runs/minicpm-dspark-official-draft-graph/semantic/review.json`: `c3ed554302e3afdacc6918fc3726f855884bf21ed270ad0cb7917179a4656610`
- `runs/minicpm-dspark-official-draft-graph/comparison-normal/comparison.json`: `b065cd6ada504de3e2804ab96bce197d8d8358bf5ec723f777208ee43e374cda`
- `runs/minicpm-dspark-official-draft-graph/comparison-fixed64/comparison.json`: `26ea55e2225e96457f8103d539777f810f97a0540469dadf3093dab886ee2c8c`
- `runs/minicpm-dspark-official-draft-graph/evidence/comparison-reviews.json`: `a6151d567c98d5574f6ec1cf08337a7e1f10cd264e1b8ec3520070c7101eb5c9`
- `runs/minicpm-dspark-official-draft-graph/evidence/gate.json`: `c540150844c1d2e5b01e7787ed44b884751399f86326f3c7eabc5fd7c6b831c9`
- `runs/minicpm-dspark-official-draft-graph/evidence/control.json`: `a72ffc2b704476347eae7fd45ad14f77895a2435ef768058c797b8816d5b5f6e`
- `runs/minicpm-dspark-official-draft-graph/evidence/collection-receipts.json`: `c132369f6d388937a8151c462bce72fd3ca8f3aca9f013a40638046eab3d520f`
- `runs/minicpm-dspark-official-draft-graph/evidence/final-evidence-summary.json`: `334ed014114c549afdc94a252ea6e4f298165469da0ef7bbe202b0e1551163e8`
- `runs/minicpm-dspark-official-draft-graph/evidence/source-environment-bindings.json`: `cec60a852cc43b13c365b26ac77c6882a35f2562d718716668b809d9fc4c4b4c`
- `runs/minicpm-dspark-official-draft-graph/evidence/generation-ast-audit.json`: `46375d9df3ac330a6cc44fc12a0f4b5f9a2aed33ca6a630d61f5186bbd5f37d8`
- `runs/minicpm-dspark-official-draft-graph/evidence/quality-output-review.json`: `55588cffd34129e649f9bc995106096178cb21dda891ef6e4c5992d6231ca570`
- `runs/minicpm-dspark-official-draft-graph/evidence/mlp-packing-probe-summary.json`: `24b1979c2d43cbdd4525e4c5ebf582c33df4850e90fdc5b92f718ac4ba427978`

TASK-DONE minicpm-dspark-official-draft-graph
