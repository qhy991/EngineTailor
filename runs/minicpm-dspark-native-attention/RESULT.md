---
slug: minicpm-dspark-native-attention
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: code-zh-review candidate/base latency ratio1.158107779 exceeds1.03
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1097.6556303485029
metric_after: 1055.9944496359753
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark_gain
precision: bf16
fp8_baseline_attr:
recipe_outcomes: sdpa-layout-dispatch=HELD;attention-decode-kernel-swap=NOT_APPLICABLE;attn-backend-gputime-under-graph=HELD;walloss-native-gqa-fixed-attention=NOT_APPLICABLE;attention-tile-quantization-not-bandwidth=HELD
direction_id: minicpm-dspark-native-attention
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Native GQA4 reaches compiled short-query vector SDPA and passes quality but code-zh-review requires11 rather than9 verify cycles and regresses15.810778percent, violating the fixed1.03 case guard
direction_evidence: runs/minicpm-dspark-native-attention/source-pair.json,runs/minicpm-dspark-native-attention/evidence/source-cost.json,runs/minicpm-dspark-native-attention/evidence/gate.log,runs/minicpm-dspark-native-attention/evidence/completion-audit.json
direction_reopen_trigger: A new source-bound implementation preserves full bilingual quality, meanings, state and resource guards and satisfies all five positive pairs plus every-case<=1.03 in both complete independent draws; do not redraw this source or relax the guard
summary: One committed public native-SDPA geometry candidate; complete worker draw GATE FAIL due to Chinese code-review latency guard, with default OFF and all raw collections/reviews preserved
---

STOP. The sole candidate `01d96687840e288a443bfa2878385d682b2709aa` changes only
`enginetailor/models/minicpm/candidate.py` from immutable admitted dispatch base
`a84f8e94aa2bf44733c1806be13b4b55ca7c8dd5`. The complete registered worker gate ended with **GATE FAIL**,
exit1: all five aggregate pairs improved, but the fixed per-case guard rejected
`code-zh-review`. No source admission, default-ON change, support-only merge,
independent confirmation, target qualification or scientific saturation is claimed.
The trial source remains on its task branch for exact archived reconstruction;
it should not enter the accepted runtime. There was one committed runtime version,
no redraw and no second candidate after the falsifier fired.

The machine contract is version2 with no legacy warnings or unknown metric,
direction, repeats, target, gate or budget. TASK explicitly routes the gate absent
in this older worker seed through the absolute trusted MAIN acceptance runner;
the reference/judges were never copied into editable runtime or changed. Read
`.task-contract.json` first, then TASK, PHILOSOPHY, ARCHITECTURE, the profiling skill,
recipe index, relevant EXPERIENCE and all five recipes. Worker scope is the single
source path above; report, diagnostics, review ledgers and every runs artifact are
orchestrator-owned and remain untracked. No canonical recipe/INDEX edit was made
because that would exceed the compiled path allowlist.

The fixed target is MiniCPM5-2B revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, Apple M4/16GiB, BF16,
agent-v1 batch1/context4096/output256: ordered16 bilingual real requests, four
equal-weight categories, native greedy non-thinking template, fresh KV and normal
EOS. The official BF16 draft is revision
`114a20fdbf53220712c7fbdd7dccddbf1dedebb4`, 62 tensors/323776001 parameters,
weight SHA256 `ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97`,
seven genuine proposal slots/eight verify rows and five unchanged post-layer taps.
Lookup remains OFF. Both the official eager draft and all five adopted mechanisms,
cache ownership, acceptance/trim/EOS/budget scheduling and full-step compilation
remain unchanged.

Pinned execution used
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`, MLX0.31.2,
MLX-LM0.31.3, SDK
`/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`, the instructed model
snapshot/TMPDIR and MAIN lock
`/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock` for every Metal job.
The semantic adapter owns that same lock and was not double-wrapped. No CUDA probe,
GPU selection, CUDA_VISIBLE_DEVICES override, package install or site-packages/JIT
vendor mutation occurred. The task's physical lease stays0. A read-only pip-list
attempt found no installed pip; importlib.metadata captured the unchanged41-package
inventory without repair. Environment/input/source pins and20 unchanged byte
bindings are in `evidence/environment-and-source-before-collection.json` and the
completion audit. The native observer was preloaded only for its diagnostic child,
never quality, source pairs, semantic inference or either comparison study.

Memory and hypothesis:

| Consulted recipe | Outcome and concrete decision |
|---|---|
| sdpa-layout-dispatch | HELD: inspect the installed selector, reshape supported public geometry, and prove the actual selected pipeline instead of trusting the API name. |
| attention-decode-kernel-swap | NOT_APPLICABLE to its CUDA B1 kernel/capture numbers: retain its default-skip for those swaps; this experiment targets the admitted MLX short-block selector and proves whole-consumer compatibility. No CUDA share or ceiling transfers. |
| attn-backend-gputime-under-graph | HELD as measurement discipline: keep preparation, copies, head restoration and evaluation inside the complete compiled request; no eager-op launch saving or isolated kernel-speed claim. Its historical effect-size floor is not this task's rule. |
| walloss-native-gqa-fixed-attention | NOT_APPLICABLE to FA2 causal substitution: padded capacity and moving live-offset boolean masks cannot be replaced by bottom-right causal mode. Retain shared two-head KV storage and the exact mask. |
| attention-tile-quantization-not-bandwidth | HELD as evidence discipline: selector/pipeline geometry establishes a route; counts do not establish physical busy, bandwidth, occupancy, roofline or a recoverable45.6percent attention ceiling. Its CUDA binary limitation is not imported into MLX. |

EXPERIENCE and the task's source-bound memory excluded the rejected tapped-prefill
trial; admitted a84 remained baseline. Before the speedup edit, the real-weight
baseline fully evaluated logits, all84 KV arrays and five taps at width8
(`evidence/baseline.json/.log`,20:03:54–20:03:55UTC). The pinned admitted-base
profile exposes **45.629063589percent inclusive verification wall at1098.266309ms**
request latency, as cited by the contract and `evidence/hypothesis.json`; this is
an execution region, not isolated attention or removable physical headroom. The
selected MLX0.31.2 source predicate is rows*GQA<=32 for rows<=8, so original16:2
GQA8 widths5..8 fall back. The full consumer had84 attention GEMMs at width8.
This is a Metal target; Qwen/CUDA nsys/ncu tools would measure the wrong path.

The falsifiable claim was: split each native KV group into Q[2,4,rows,128],
broadcast that group's K/V to[2,1,capacity,128], call installed public fast SDPA
twice, restore original16-head order, and thereby reach vector SDPA inside the
compiled42-layer verification consumer while retaining the fixed gates and
stable per-case request gains in both full draws. Selection is uniform
capture_taps plus rows5..8 and supported shape, with admitted rollback for1..4,
untapped OFF and unsupported geometry. No content/token/answer-dependent routing,
KV-head expansion, precision/scale change or custom attention kernel was added.

Feasibility and actual lowering:

`evidence/feasibility-complete-v1.json/.log` evaluates20 complete real-weight
consumers: widths1..8 on tool-en-read and retrieve-zh-table contexts, nonzero
offsets338/100, capacities512/256, growth at255 and a valid near4096 path at4088.
The growth/long contexts use meaningful repository text. All86 outputs per
consumer are retained, including complete logits, all84 native cache arrays and
all five taps. First20min feasibility finished20:06:00UTC. Widths1..4 match every
array exactly;5..8 change84/86 arrays (logits/taps and82 later-layer KV arrays),
max logit delta0.734375 and tap delta1.0. Every top1 diagnostic comparison and
every retained KV prefix is exact. Margins and all array hashes/differences are
recorded; this filter is not numerical acceptance. Peak5,982,130,616bytes.

The first diagnostic attempt requested eight tokens from a seven-token frozen
Chinese answer and failed late. Its raw `feasibility-v1.json/.log` and exact
`feasibility-initial.py` hash are retained. Only the diagnostic's input builder
was repaired to use the real prompt-final token plus answer; it did not alter
runtime, oracle, generation protocol or a timing draw. Both attempts are preserved.

`evidence/observer-v1.log/.json` and `observer-dispatch.json` bind transparent
observer source, dylib, build, pipeline counts and launch geometry. The observer
ran before the candidate commit, with candidate source SHA256
`7931fc346f5da2b569c5dd0a1f3fbef77c7bf860f0cf24edaa694b1e3d9ebca5`,
identical to that committed later. Full evaluated width8 base records42 QK plus42
PV GEMMs; candidate records84
`sdpa_vector_bfloat16_t_128_128_boolmask_qnt_nc_nosinks` launches
(groups8x8x1, threadgroup1024x1x1). The filter also records295 projection GEMVs;
379 filtered events in each path are not all-kernel counts. Copies/glue and
physical GPU duration were not measured by this observer. No opaque capture or
Metal buffer snapshot was created, deleted or substituted.

The prospective rule and exact source measurement:

Run once, with the pinned environment and common lock:

```text
python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/acceptance_runner.py .
python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/acceptance_runner.py . --negative-control
```

`evidence/gate.log` preserves one complete SOURCE_PAIR_MEASUREMENT_JSON and all320
ordered row frames; `source-pair.json` is the exact derived frame. Each of ten
fresh-process arms has the ordered16-case warmup and16 measured cases. All five
AB/BA pairs and all preparation/warmup/cold compiler/resource observations remain.
The fixed rule requires each positive pair, positive median and every case median
candidate/base<=1.03; a fresh independent supervisor five-pair confirmation is
also mandatory for admission. No positive effect-size floor was invented.

| Pair | Order | Admitted base ON ms | Candidate ON ms | Gain |
|---|---|---:|---:|---:|
| 1 | AB | 1088.990220 | 1058.430958 | 2.806202% |
| 2 | BA | 1078.511479 | 1055.105086 | 2.170250% |
| 3 | AB | 1098.111552 | 1050.778706 | 4.310386% |
| 4 | BA | 1117.672656 | 1064.867715 | 4.724544% |
| 5 | AB | 1091.159357 | 1052.937686 | 3.502850% |

Median paired gain is **3.502849540percent**. The registered
aggregate of per-case medians is **1097.655630349->1055.994449636ms**; this differs from
the median of pair gains. The complete per-case medians are:

| Case | Base ms | Candidate ms | Candidate/base | <=1.03 |
|---|---:|---:|---:|---|
| tool-zh-search | 1651.080125 | 1632.170292 | 0.988546993 | pass |
| tool-en-read | 1249.704708 | 1247.326042 | 0.998096618 | pass |
| tool-zh-json | 538.705292 | 537.806792 | 0.998332112 | pass |
| tool-en-route | 533.528291 | 535.333958 | 1.003384388 | pass |
| code-zh-fix | 722.228000 | 624.356416 | 0.864486583 | pass |
| code-en-fix | 1479.217917 | 1470.776458 | 0.994293296 | pass |
| code-zh-review | 1015.835792 | 1176.447333 | 1.158107779 | FAIL |
| code-en-test | 914.486292 | 916.398792 | 1.002091338 | pass |
| retrieve-en-exception | 3561.604958 | 3528.125375 | 0.990599861 | pass |
| retrieve-zh-exception | 5179.470584 | 5145.445292 | 0.993430739 | pass |
| retrieve-en-summary | 1604.033250 | 1609.226542 | 1.003237646 | pass |
| retrieve-zh-table | 651.699708 | 364.409708 | 0.559168131 | pass |
| history-zh-plan | 1184.580292 | 1193.564250 | 1.007584085 | pass |
| history-zh-correction | 443.786000 | 437.896542 | 0.986729058 | pass |
| history-en-plan | 1674.618375 | 1674.243583 | 0.999776193 | pass |
| history-en-correction | 444.447375 | 442.326875 | 0.995228906 | pass |

The single failing case is not an optional outlier. Every measured base
code-zh-review arm emits21 tokens, accepts11 proposals and needs9 verification
calls; every candidate arm emits20, accepts8 and needs11 calls. Median inclusive
verify638.778959->758.820250ms and draft220.049917->265.524542ms overcome the
derived verify average70.975440->68.983659ms/call. This is consistent with changed
hidden-tap arithmetic changing proposal acceptance and request scheduling, not
an isolated attention-time proof. `evidence/source_cost.py` and `source-cost.json`
bind the full draw and retain every case's cycle counts, lengths and phases.
Base inclusive phases are prefill38.126522/draft16.013532/verify45.803719percent;
candidate38.643546/16.125174/45.174912percent. Retrieve-zh-table also changes18
tokens/five calls to7/two calls,651.699708->364.409708ms, so the aggregate natural-EOS
gain must not be labeled a fixed-output hardware speedup.

Numerical, state, control and resource results:

All actual untapped OFF, tappedT1 and block7 teacher-forced paths pass
**430/433=99.307159percent**, EN262/262=100percent and
ZH168/171=98.245614percent against the immutable trajectories. All22 content/state
edges pass: accepted prefixes0/3/7, replacement and bonus EOS, budgets1..9,
model-derived EOS slots, reversed/repeated fresh requests, valid4096 span and
overflow rejection. Genuine official proposals, exact retained cache content,
trim/publication and offsets are preserved. The separate corrupt control reports
**CONTROL PASS**,0/433 agreement on all three actual paths and no source-pair
timing (`source_pair:null`). Its `passed:false` describes the corrupt numerical
candidate, while `control_passed:true` is the expected control success. Raw final
frames are `evidence/gate-result.json` and `control-result.json` beside their
complete stdout. The quality lifecycle peak is8,689,806,582bytes; source-arm
lifecycle peaks are6,631,591,054base/6,631,591,038candidate, with preparation
recorded separately. Both full comparison studies validate all lifecycle peaks
under16GiB. Guard PASS and smoke PASS precede measurement and follow each edit;
final checks are `evidence/guard-final.log` and `smoke-final.log`.

Complete answer review:

The frozen original SHA256 is
`36609a05864fa86fcb2a7d94aabfef4c41b239ea8fa282b42c3e59f1d07cf412`,
oracle `8b46f1702cafb2f6bea4f66bad0be313ba40a6d9ce65165525d192c336617443`,
suite `9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842`.
They were never regenerated or progressively replaced. The trusted absolute
`gate_semantic_dspark.py` adapter collected fresh16 ON answers with explicit
baseline6247e326454e347f594ace9e0d3c2f1008d2ff4e/candidate, dspark-on selection,
original reference, suite, both snapshots and timeout600. `semantic/request.json`
and `evidence/semantic-collection-process.json` retain exact arguments;
`semantic/receipt.json` binds complete inputs, answer pairs and provenance.
The named reviewer is Codex bounded worker /root on2026-10-06. All full16
messages/tools/rubrics and original/candidate answers were read. All fresh
candidate payloads are exactly original tokens/text/EOS. `semantic/review.json`
records substantive case reasoning; CPU-only trusted `--check-review` reports
SEMANTIC REVIEW ACCEPTED in `evidence/semantic-review-check.log` without inference
or timing redraw.

`source-pair-review.json` binds all320 source-arm occurrences with role, source,
repeat, case and warmup identity, using32 fully read source/case payload decisions.
Candidate16 equal original; admitted base differs in four cases. Complete changed
texts and reasons are retained in `evidence/read-normal-catalog.json`, including:
code-zh-fix adds only “function”; code-zh-review retains the false equivalence
claim but changes the counterexample from None to0; retrieve-zh-exception keeps
Mira/restore/checksum/blocker meaning; retrieve-zh-table improves the original
`["B", "C"]` with correct owners/tasks for B/陈 and C/周. Candidate restores the
frozen original's None error and missing owners; those admitted-ON improvements
are not hidden. Acceptance compares to the frozen experiment originals rather
than silently redefining them as factual gold or replacing them with admitted ON.
Other inherited dry_run, None-prose, absolute-root and latest-guides errors are
explicitly documented, not mislabeled as new regressions.

Both additional trusted `bench_dspark.py --runtime-worktree <worker> --repeats 5`
studies completed all ten alternating OFF/ON arms with full16 warmup per arm;
normal mode uses EOS256, and fixed adds `--fixed64`. The exact executable and
lock-prefixed arguments are in their process records. Their complete raw JSON,
producer/checkpoint/input hashes and SHA256 sidecars remain in
`comparison-normal/` and `comparison-fixed64/`.

| Diagnostic comparison | OFF ms | ON ms | Full preserved occurrence count |
|---|---:|---:|---|
| normal EOS max256 | 1525.073732 | 1062.495975 | 160 measured + 160 warmup |
| fixed64 diagnostic | 3777.073024 | 3682.313310 | 160 measured + 160 warmup |

Normal `comparison-review.json` covers320 occurrences with16 exact-original
payload decisions. Fixed64 review covers320 occurrences with16 full64-token
diagnostic decisions, preserving all tokens/raw text/length finishes and every
post-EOS tail. Every fixed payload begins with the full normal original and its
EOS, and OFF/ON complete tails match exactly. Tails include duplicate tool calls,
delimiter junk, repeated incorrect prose, invented user fragments and truncated
code_executor XML/import text; no generated action/code was executed. Full tails
were read and kept as **diagnostic**, not natural-response semantic passes.
`evidence/read-fixed64-catalog.json` whitelists only explicitly read full hashes;
unknown output blocks reuse. All **320 source +640 comparison occurrences** are
bound by exact complete payload decisions and revalidated by trusted CPU helpers.
The candidate's fresh16 semantic collection is additional, not a substitute for
these960 occurrence reviews. No manager/independent320 review is claimed here;
it belongs to the supervisor's fresh preserved draw and admission authority.

Elapsed collection and final boundary:

| Job | Start UTC | End UTC | Wall seconds including lock wait | Exit |
|---|---|---|---:|---:|
| control | 2026-10-06T20:08:38.760539+00:00 | 2026-10-06T20:20:22.881935+00:00 | 704.124 | 0 |
| semantic-collection | 2026-10-06T20:20:22.888818+00:00 | 2026-10-06T20:20:58.636391+00:00 | 35.748 | 0 |
| comparison-normal | 2026-10-06T20:20:58.636774+00:00 | 2026-10-06T20:30:08.975136+00:00 | 550.343 | 0 |
| comparison-fixed64 | 2026-10-06T20:30:08.975711+00:00 | 2026-10-06T20:50:52.059573+00:00 | 1243.087 | 0 |

The gate terminal was observed20:19:13UTC, exit1, tool session57822;
`evidence/gate-live-observation.json` and `gate-process-terminal.json` retain the
process observations. Control's704.124seconds includes its wait on the running
gate; summed overlapping spans are not elapsed campaign wall. Controller
`evidence/collect_remaining.py/.log` keeps separate terminal process receipts
and stops by21:46:32UTC if needed, preserving the dispatch deadline
**2026-10-06T22:01:32Z** and15min handoff reserve. This report was written only
after every full collection/review and completion audit, at
2026-10-06T20:51:46.896823+00:00. No clock was extended,
acceptance set shortened, anomalous row trimmed or same-source study redrawn.

`evidence/completion-audit.json` revalidates exact source/input/environment pins,
one sole-path commit, no tracked/staged dirt, raw stream/frame identity, all960
occurrences, corpus/producer/source/review binding, complete quality/control/state
sets, all resources and diagnostic source/observer bindings. The bounded
`evidence/artifact-manifest.json` retains SHA256 and byte count for every artifact
present at the audit. `evidence/candidate.diff` preserves the exact source delta.
The source helper retains a VERDICT docstring explaining uniform selection,
fallback and full gate authority; these final STOP numbers are in this immutable
report rather than changing candidate bytes after collection.

A transferable conditional mechanism draft is preserved at
`evidence/recipe-drafts/speculative-attention-arithmetic-changes-cycle-count.md`:
native attention arithmetic can pass top1/meaning/state gates while changing
hidden-tap-conditioned acceptance and cycle count enough to fail a guarded case.
Canonical recipe curation remains the manager's responsibility under the single
worker-source allowlist. This is a measured STOP, not evidence that native short
attention is impossible on M4. Reopen only with a new source-bound implementation
that satisfies the unchanged bilingual quality, all state/control/resource/meaning
checks and every-case1.03 guard in both complete five-pair stability draws.
Neither another draw of this rejected source nor a relaxed threshold would reopen
this result. The supervisor owns independent verification, archive and safe
cleanup; the worker does not dispatch, integrate, publish, remove data or mutate refs.

TASK-DONE minicpm-dspark-native-attention
