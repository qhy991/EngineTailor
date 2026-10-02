---
slug: m4-residual-norm-fusion
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: synchronized_decode_ms_per_token
metric_before: 17.023816268
metric_after: 17.212648622
metric_direction: lower
metric_level: L2
cell: m4-bf16-p512-o128
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: residual-add-norm-fusion=HELD;walloss-b200-pointwise-portfolio=DID_NOT_HOLD;cross-backend-norm-rope-cast-parity=HELD
direction_id: m4-residual-norm-fusion
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: All three bounded residual/norm trials failed the registered all-positive five-block paired gain rule on the synchronized M4 workload.
direction_evidence: RESULT.md,runs/m4-residual-norm-fusion/paired-trial1.json,runs/m4-residual-norm-fusion/paired-trial2.json,runs/m4-residual-norm-fusion/paired-trial3.json,runs/m4-residual-norm-fusion/metal-probe.json
direction_reopen_trigger: A measured residual/norm implementation with lower target dispatch cost and a fresh five-block alternating comparison meeting the unchanged >=1% all-positive gain and quality rule.
summary: Three gate-correct residual/norm trials failed latency admission; accepted dispatch-base runtime restored with complete evidence.
---


# Result: STOP — accepted runtime retained

Final worker HEAD: `e39cb97f4cfcd880c3c13d8db21ff7f4c852a1ee`. Immutable baseline A: `f9bc6092bff8cc8ed0192c4042d3785f299fa031`.
The only committed change is the fusion module's VERDICT documentation. Its executable AST is identical to the dispatch base; no rejected kernel, extra switch or block path remains live. `source-bindings.json` proves that restoration and pins every prototype's exact source hash. Front-matter before/after numbers describe rejected trial 3, not the final restored runtime or an accepted gain.

## Contract and budget

Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca; Apple M4 GPU, 16 GiB unified memory, macOS arm64; BF16 batch 1, P512/O128, max context 2048, greedy non-thinking. Metric is synchronized_decode_ms_per_token, lower is better; prefill emits output token 1, with 127 subsequent tokens timed. Every gate arm has two warmups and five timing repeats. Contract v2 has no warnings or legacy ambiguity.
Environment: /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv; pinned local checkpoint /Users/haiyan-mini/Downloads/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca; TMPDIR /var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/. MLX 0.31.2 and mlx-lm 0.31.3 were consumed unchanged. CUDA_VISIBLE_DEVICES stayed at the dispatch .gpu-lease value 0. Every model-bearing gate, probe and profiler used orchestrate.lock_run with the shared Metal lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock; the trusted semantic collector acquired that lock internally. This is a Metal target, so CUDA/Nsight/vendor probes and CUDA broker job IDs do not apply. No installation, model/dependency download, site-packages mutation, oracle edit or self-dispatch occurred.
Budget: start 2026-10-02T12:20:22+00:00; report closure 2026-10-02T13:19:23.005426+00:00, 59.017 minutes of the 60-minute wall allowance. Three of three candidate trials used; the candidate cap closes this task. No fourth trial or budget extension was attempted.

## MEMORY and measured consumer

Read docs/PHILOSOPHY.md, docs/ARCHITECTURE.md, .task-contract.json, TASK.md, recipes/INDEX.md, all three declared recipes, EXPERIENCE.md (empty projected ledger), and skills/enginetailor-profiling/SKILL.md before source optimization. The registered MLX profiler was used instead of the unrelated CUDA Qwen3 tooling. The M1 asynchronous residual trial's STOP was not reused as an M4 result; its requirement to judge launch cuts by the target E2E protocol was retained.
Immutable dispatch-base smoke passed. The exact gate `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion` passed 220/222 (Chinese 108/109, English 112/113), initial median 17.164067 ms/token, peak MLX allocation 1,798,520,916 bytes.
Fresh baseline `python -m enginetailor.models.mlx.profile --mlx-variant fusion --output runs/m4-residual-norm-fusion/profile-base.json` measured steady median 18.112811 ms/token. Its barriered diagnostic ledger was submission 8.710807 ms/token (47.04%), sync wait 8.052729 (43.49%) and graph build 1.747078 (9.44%). The 10.463674 ms/token host/control zero-cost ceiling excludes sync wait and is not local headroom or GPU-busy attribution. Raw samples and scope are in profile-base.json; this unpaired profile is not an admission measurement.
The actual reachable post-attention consumer occurs 28 times per decode at (1,1,1024): BF16 residual Add -> FP32 AsType -> Square -> Sum -> compiled FP32 norm epilogue/final BF16 cast. consumer_probe.py captured real layer inputs before editing. Its all-28 independent seam median was 0.602125 ms (graph build 0.069541, submission 0.200791, wait 0.336916), with in-forward add build 0.010663 and norm build 0.061167 ms. This standalone wall footprint is a diagnostic ceiling, not summed GPU-busy or a promised recovery. The complete baseline decode graph had 1,099 non-view primitives; graph primitives are not exact Metal dispatch counts.

## HYPOTHESIS -> TRY -> JUDGE

Prospective admission was never changed: five same-session AB/BA alternating blocks, every paired gain >0, median paired gain >=1% for ENABLE and >=5% for WIN, with unchanged quality. The baseline fusion implementation at f9bc609 includes the prior accepted compilation gain; that gain was not counted again. Each trial's collector held one continuous Metal lock across its fixed session, restored the exact source for each arm, and ran smoke after every restoration before the unchanged gate. All 30 arms passed 220/222 with unchanged language totals.

| Trial | Lever | Median A (ms/token) | Median B (ms/token) | Median paired gain | Positive blocks | Verdict |
|---|---|---:|---:|---:|---:|---|
| 1 | Narrow mx.compile residual/post-norm | 17.170623 | 17.119849 | 0.338159% | 3/5 | STOP |
| 2 | Wider unchanged MLP plus two residual/norm consumers | 19.376983 | 19.571076 | -0.601949% | 1/5 | STOP |
| 3 | Direct TG256 Metal decode residual/norm | 17.023816 | 17.212649 | -1.047063% | 1/5 | STOP |

Trial 1 reused installed mx.compile around the BF16 add and ordered norm, returning the rounded residual for the later skip. Install probes used all 28 real post-norm weights at lengths 1,511,512. Its actual 84 captured seam pairs were bit-identical, and private-class/memo cleanup passed. The full graph fell only 1,099 -> 1,071: one primitive per layer, not the hypothesized two. Its same-session local diagnostic was 0.488500 -> 0.480459 ms for all 28 independent seams. The expected E2E leverage was not established; no larger gain was inferred from the initial local ceiling.
Trial 2 widened compilation to the existing post-attention MLP calls and the next residual/norm consumer without changing projection calls, masks, cache offsets/update order or generation. Full-consumer bit probes at lengths 1,511,512 and 84 actual consumers passed; cleanup passed. The full graph remained 1,071 primitives and the paired latency result failed. This composition was discarded.
Trial 3 was earned by the measured installed-compiler gap. It reused the installed MLX Metal JIT API and the existing candidate_metal_qk_norm_rope.py/installed row-reduction pattern: TG256, four consecutive values per thread, FP32 SIMD reduction, precise rsqrt, FP32 weight multiply and final BF16 cast. The intermediate residual was explicitly rounded to BF16 and returned. Only real decode (1,1,1024) was eligible; original compiled prefill and Q/K norm/RoPE remained selected. All 57 ordinary norm install probes were bit-identical. The actual 224 decoded seams preserved residual bits; two normalized elements differed, maximum absolute error 0.00390625 (one BF16 ULP). Direct hidden-output and supplied-embedding checks at lengths 1,16,64,511,512 were exact. Private classes and candidate-owned memo/kernel state restored cleanly.
Its full graph contained 56 CustomKernel nodes and fell 1,099 -> 875 non-view primitives (-224, -20.382%). Nevertheless four paired signs were negative and the median gain was -1.047063%. A later unpaired profile measured 17.244537 ms/token, submission 8.437846, sync wait 9.582781 and graph build 1.785427 ms/token; these diagnostic draws do not override the paired failure or identify exact GPU-busy costs. Launch reduction alone did not buy admission on this workload.

### Complete paired medians

Gain = 100*(A-B)/A. Arm medians and median paired gain are distinct statistics. All raw five-sample arrays, ordering, timestamps, full correctness records and source hashes are retained in paired-trial{1,2,3}.json and their individual gate logs. No block or timing sample was removed.

| Trial | Block/order | A median | B median | Gain % |
|---|---|---:|---:|---:|
| 1 | 1 AB | 18.261533 | 17.119849 | 6.251852 |
| 1 | 2 BA | 17.042530 | 17.357682 | -1.849214 |
| 1 | 3 AB | 17.306954 | 17.036701 | 1.561528 |
| 1 | 4 BA | 17.059858 | 17.151889 | -0.539458 |
| 1 | 5 AB | 17.170623 | 17.112559 | 0.338159 |
| 2 | 1 AB | 18.561533 | 19.571076 | -5.438895 |
| 2 | 2 BA | 19.565542 | 19.427251 | 0.706809 |
| 2 | 3 AB | 19.331574 | 19.447941 | -0.601949 |
| 2 | 4 BA | 19.376983 | 19.671528 | -1.520073 |
| 2 | 5 AB | 19.690462 | 19.739786 | -0.250501 |
| 3 | 1 AB | 16.782351 | 17.217783 | -2.594585 |
| 3 | 2 BA | 16.885216 | 17.217686 | -1.969001 |
| 3 | 3 AB | 17.127250 | 17.212649 | -0.498615 |
| 3 | 4 BA | 17.142390 | 17.114664 | 0.161736 |
| 3 | 5 AB | 17.023816 | 17.202066 | -1.047063 |

### Final trial raw timing samples

Each row is the full registered five-repeat sample vector in ms/token; arm warmup is 2.

- Block 1 A: 17.116283465, 17.074368110, 16.782350724, 16.768518378, 16.559211945
- Block 1 B: 17.161922898, 17.176507874, 17.375151244, 17.217783142, 17.237990811
- Block 2 B: 17.159525913, 17.209636811, 17.326193898, 17.217685693, 17.241615811
- Block 2 A: 16.801398299, 17.068309709, 16.858077756, 16.885215551, 16.928836283
- Block 3 A: 17.107363512, 16.993269354, 17.157314961, 17.127249669, 17.187536087
- Block 3 B: 16.944421591, 16.934643701, 17.212648622, 17.252362205, 17.307247370
- Block 4 B: 17.319241142, 16.922843181, 17.203850394, 17.114664370, 17.091300850
- Block 4 A: 17.120766732, 17.277943567, 17.142389764, 16.988560039, 17.163412724
- Block 5 A: 16.440122047, 16.910732937, 17.023816268, 17.278898953, 17.126371394
- Block 5 B: 17.226627299, 17.202066276, 16.876306102, 17.083240157, 17.394166016

## Final source, gate/control and memory

Final HEAD e39cb97f4cfcd880c3c13d8db21ff7f4c852a1ee commits only the declared fusion source's VERDICT documentation. Final tracked inputs are clean, the runtime AST matches the exact dispatch base, and no oracle/loader/runner/runtime/variant/gate/fixture/profiler/control-plane source changed. Exact trial sources and diffs are retained in trial{1,2,3}-candidate.source.txt and trial{1,2,3}.diff, with SHA256 bindings in source-bindings.json. Routine rejects were removed from live runtime. Smoke passed before editing, after every candidate/source restoration and after the final source edit. Final guard passed.
After the final commit, the exact registered gate printed GATE PASS 220/222, Chinese 108/109 and English 112/113. Final restored-source timing median is 19.491576110 ms/token, with samples 19.469603677, 19.986887795, 19.491576110, 19.404655189, 19.518458661. This is a current qualification draw, not a speedup against the earlier unpaired baseline. gate-final.log retains the complete command output and measurement JSON.
The exact negative-control command `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion --negative-control` printed CONTROL PASS: aggregate 0/222, Chinese 0/109, English 0/113. See control-final.log.
| State | Peak MLX allocation bytes |
|---|---:|
| Dispatch-base gate | 1,798,520,916 |
| Trial 1 gate | 1,822,146,780 |
| Trial 2 gate | 1,820,051,260 |
| Trial 3 gate | 1,798,520,916 |
| Final restored-source gate | 1,798,520,916 |

Counters describe MLX allocation, not total unified-memory use or a CUDA VRAM estimate. The rejected trial setup/cache costs are not retained.

## Source-bound semantic review

Used the trusted absolute /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/semantic_compare.py after the last source commit, explicitly passing ENGINETAILOR_SEMANTIC_REFERENCE. Original is frozen 2187626ed736bf0e5aa41369e69228b080f20f92/public; candidate is final HEAD/fusion. All sixteen complete pairs and EOS/length/character records were read. Every text/token/stop output is identical; all finish on EOS, without replacements or unexpected controls. review.json identifies Codex and records complete excerpts plus per-case assessments. SEMANTIC REVIEW ACCEPTED validates the final source/checkpoint/fixture/worker binding and completed review.
Examples of preserved original errors: both Chinese house answers say `霍格沃茨的**魔法部**。`; both Chinese Voldemort answers say `Albus Dumbledore`; both English platform answers say `The Hogwarts Express departs from the London Eye, platform 1.`; both English unknown-context answers say `Harry and Ron both ate breakfast.` These are unchanged original errors, not new optimization regressions. Correct school/retrieval and English reasoning answers are also preserved in full. No output difference, new loss, nonsense, damaging truncation or uncertainty remains.
The first collection failed because the final numeric checks still held the Metal lock; no model outputs were collected by that attempt. Its exact failed receipt remains at semantic/failed-lock-attempt.receipt.json and the failure log is retained. A new collection completed at semantic/completed/. Its immutable evidence and structured review were validated there and copied byte-for-byte to semantic/ for the supervisor's fixed path; the completed nested bundle is also preserved. semantic/publication.json binds both receipts and semantic-review.log proves validation at the canonical path. No artifact was moved or deleted. This review qualifies the final restored implementation, not the rejected prototypes.

## Recipe outcomes and direction

- residual-add-norm-fusion=HELD: its conditional warning is confirmed. Local graph cuts, including the large third-trial cut, did not authorize a stable target E2E gain; the earlier M1 product reject was kept distinct from this measured M4 result.
- walloss-b200-pointwise-portfolio=DID_NOT_HOLD: its BF16-rounded residual/FP32 norm mechanism was reused correctly, but the large expert scatter/convert/copy traffic savings are absent from this dense width-1024 seam. The transferable arithmetic did not reproduce its profitable E2E result here.
- cross-backend-norm-rope-cast-parity=HELD: FP32 reduction/weight and final BF16 cast order were retained. Norm/RoPE accepted state and cleanup stayed owned by the same instances; final gate counts and complete original outputs remained unchanged.
No new recipe is drafted: the observed lesson is already the residual-add-norm-fusion transfer's requirement to separate local launch savings from stable E2E gains. This is TESTED_STOP, not evidence that the direction is hardware-impossible or abandoned. Reopen only when a measured installed or candidate implementation has lower target dispatch cost and then passes a fresh bounded all-positive >=1% paired rule plus unchanged numerical and semantic quality; further experiments belong to the manager's new contract.

RESULT.md and all runs/** artifacts remain uncommitted/ignored for supervisor archival. Only worker-owned source is committed. No integration or latency WIN/ENABLE is claimed.

TASK-DONE m4-residual-norm-fusion
