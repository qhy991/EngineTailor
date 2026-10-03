---
slug: m4-continuation-final-qualification
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: synchronized_decode_ms_per_token
metric_before: 18.761898944838208
metric_after: 18.327937330697722
metric_direction: lower
metric_level: L2
benchmark_repeats: 5
cell: m4-bf16-p512-o128
campaign_phase: tpot
backlog_id: m4-host-dispatch
backlog_status: ELIGIBLE
campaign_cell_status: OPEN
floor_item: 2.1
lifecycle_policy_version: 1
target_id: qwen3-06b-m4-bf16-p512-o128
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr: 
recipe_outcomes: 
direction_id: m4-continuation-final-qualification
direction_policy_version: 1
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Exact final source quality qualified; incremental median paired gain 2.312994092 percent (5/5 positive), cumulative 15.220115089 percent (5/5 positive).
direction_evidence: RESULT.md,runs/m4-continuation-final-qualification/incremental-paired.json,runs/m4-continuation-final-qualification/cumulative-paired.json,runs/m4-continuation-final-qualification/completion-audit.json,runs/m4-continuation-final-qualification/semantic/receipt.json
direction_reopen_trigger: A source-distinct mechanism with newly measured complete-consumer recovery and a manager-registered task; no unchanged redraw.
change_class: measurement
source_change_paths: 
integration_policy: archive_only
ecosystem_policy_version: 1
optimization_intake_path: targets/qwen3-06b-m4-bf16/ecosystem/continuation/intake.step.json
optimization_intake_sha256: d0f6cb4e813f4a016153236f8926d28b35255cae478d17b93d34b18217e512a0
ecosystem_candidate_ids: none
summary: Exact final source quality qualified; incremental median paired gain 2.312994092 percent (5/5 positive), cumulative 15.220115089 percent (5/5 positive).
---

Worker judgment: **ENABLE**, read-only exact-source qualification. Exact final source quality qualified; incremental median paired gain 2.312994092 percent (5/5 positive), cumulative 15.220115089 percent (5/5 positive).

HEAD remains **16955ccf8b48f6eeff9d23e691f83f01e8ea2209**, exactly the immutable dispatch base. Selected fusion SHA256 is **7dc07b6a2b804a60a5ff303d71c9e97fa9d7bba1151f68d5c2a216ae2c00e2f4**. Zero source candidates, source edits, commits, recipes, refs or worktree mutations. TASK explicitly forbids a commit for this measurement task; the generic commit instruction has no worker-owned source to commit. RESULT and every runs/** artifact remain untracked for deterministic archive. No source integration, promotion or publication is claimed.

If the primary stable gain is below5%, this ENABLE identifies the exact qualified final block implementation for downstream delivery and independent supervisor verification; it is not substrate scaffolding. archive_only remains authoritative. An inconclusive primary would be STOP even with green quality; the cumulative statistic cannot override it.

## Contract and environment

The v2 machine contract has no warnings or unknown fields. Fixed Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca, official BF16; actual Apple M4/applegpu_g16g/16GiB unified memory, macOS arm64; B1/P512/O128/context2048, greedy nonthinking. Lower synchronized_decode_ms_per_token; each arm2 warmups/5 repeats/127 synchronized post-prefill calls. Protected M511 cache-only +M1 prefill and eval/cache-eval/argmax/synchronize/scalar schedule stay intact.

`python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion` is the exact benchmark and sole numerical gate; corrupt guardrail adds `--negative-control`. Only cumulative A explicitly selects public. All-positive unrounded five-block gains and median>0 admit stable gain; median>=5% is major WIN. No aggregate-median ratio, earlier-percentage composition, favorable redraw or failed-block omission is used.

Pinned venv `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`: Python3.14.3, MLX0.31.2, mlx-lm0.31.3, torch2.12.1. Exact local snapshot from TASK; seven-file content manifest SHA2561db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f. TMPDIR `/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/`; CUDA_VISIBLE_DEVICES remains dispatch lease0. No package install, upgrade, download, CUDA probe or stock site-packages mutation.

Manual model jobs used inherited `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock` via orchestrate.lock_run. Both pair sets ran under the same continuous lock, with all subprocesses awaited. Unpaired preparation diagnostics used that lock after the pair/control/profile job terminated. The absolute trusted semantic comparator acquired its own lock after all manual model jobs exited, with no nesting/overlap/server. environment-inventory.json records41 package identities, installed runtime/native hashes, suite/task/intake and immutable reference hashes.

## Source equivalence and memory/evidence/hypothesis

source-provenance.json proves every one of276 tracked runtime/real-question dependencies source-equivalent to17ad01c on read-only main, including selected seed fusion hash d2e74d40a5e457f4c4946fc67b48bb3686ed0dc3199186d7b9ce9b5a649c5e49. Main HEAD is a later evidence commit, not a promoted runtime. Final/public has the same complete dependency closure except the unused fusion module. The382 runtime/protected path hashes were checked before and after every arm; no source swap selected either arm. Actual external-source path/hash and M4 manifest come from the unchanged gate. setup-public.json additionally proves public did not import candidate_fusion; setup-final.json records all28 actually installed final decoder-block callables.

Read the philosophy/architecture, recipes INDEX/EXPERIENCE, continuation immutable objective, owner graph/stable-gain amendments, PLAN/common coverage, terminal block/full-step RESULTs and independent manager audits. Related compiled-parity, cross-backend cast-order and memoization recipes guide preservation; recipe_ids is explicitly none, so no undeclared structured recipe outcomes or edits are made. Existing negative/noisy residual/projection/QK/cache/head implementations were skipped. skills/enginetailor-profiling/SKILL.md directs this target to its installed MLX wall profiler, not the CUDA Qwen3 tools.

decision-record.md binds the fixed-source hypotheses: independently preserve exact-source quality, then test stable incremental gain versus the accepted continuation seed and separate cumulative gain versus original/public. TRY has zero source candidates. JUDGE follows every unrounded paired sign; graph cuts and diagnostics are not admission. residual-audit.md records the bounded installed-source review, constants/cache/compiler/fallback evidence and measured limitations.

## Primary incremental:17ad01c/fusion -> exact final/fusion

Session 2026-10-03T03:20:21.128352+00:00 -> 2026-10-03T03:26:20.721504+00:00. Exactly AB/BA/AB/BA/AB, continuous shared Metal lock. Gains `[2.1711334841197596, 2.9407236375387504, 4.066556760712606, 1.7416868305554136, 2.3129940919966314]`%; median paired **2.312994092%**, **5/5 positive**; stable=True, major-WIN=False.

| Block/order | A median ms/token | B median ms/token | Paired gain % |
|---|---:|---:|---:|
| 1/AB | 18.907008196826 | 18.496511811019 | 2.171133484120 |
| 2/BA | 19.162831692906 | 18.599305771691 | 2.940723637539 |
| 3/AB | 19.038303480342 | 18.264100063037 | 4.066556760713 |
| 4/BA | 18.729278543234 | 18.403073165389 | 1.741686830555 |
| 5/AB | 18.761898944838 | 18.327937330698 | 2.312994091997 |

Full raw repetitions/resources/source bindings remain in the paired JSON and immutable arm logs. They are echoed here for review:

| Arm | UTC start -> finish | Five samples ms/token | Peak MLX bytes | Process wall s |
|---|---|---|---:|---:|
| 1/A | 2026-10-03T03:20:21.152761+00:00 -> 2026-10-03T03:20:57.487614+00:00 | [19.093809055125956, 19.099035102316712, 18.907008196825828, 18.837246724393395, 18.822831362275053] | 1798520916 | 36.398343 |
| 1/B | 2026-10-03T03:20:57.629549+00:00 -> 2026-10-03T03:21:33.394238+00:00 | [18.169092519738616, 18.578272637834143, 18.31148162208714, 18.50781824398973, 18.496511811019275] | 1798520964 | 35.833647 |
| 2/B | 2026-10-03T03:21:33.497742+00:00 -> 2026-10-03T03:22:09.377651+00:00 | [18.647562669233537, 18.75007185041373, 18.49481070083731, 18.59930577169092, 18.454986881885464] | 1798520964 | 35.949012 |
| 2/A | 2026-10-03T03:22:09.505850+00:00 -> 2026-10-03T03:22:45.865020+00:00 | [19.16283169290597, 19.337199149629484, 19.25808956695805, 18.856721787436637, 19.135444220517556] | 1798520916 | 36.422065 |
| 3/A | 2026-10-03T03:22:45.955705+00:00 -> 2026-10-03T03:23:22.189995+00:00 | [18.817741795205585, 19.013306755855805, 19.050257220542548, 19.03830348034151, 19.432355314960674] | 1798520916 | 36.296081 |
| 3/B | 2026-10-03T03:23:22.322511+00:00 -> 2026-10-03T03:23:57.707466+00:00 | [18.196124677096243, 18.4490104961231, 18.460870732248058, 18.2641000630367, 18.21767978746477] | 1798520964 | 35.423051 |
| 4/B | 2026-10-03T03:23:57.786468+00:00 -> 2026-10-03T03:24:33.252199+00:00 | [18.1228845118083, 18.69543307088682, 18.390727362216918, 18.403073165388815, 18.51775558270316] | 1798520964 | 35.537949 |
| 4/A | 2026-10-03T03:24:33.390197+00:00 -> 2026-10-03T03:25:09.196823+00:00 | [18.654858267808326, 18.72927854323437, 18.622044944933133, 18.73329166927023, 18.826857937030553] | 1798520916 | 35.844853 |
| 5/A | 2026-10-03T03:25:09.263434+00:00 -> 2026-10-03T03:25:45.172769+00:00 | [18.991898944900246, 19.058782803137625, 18.617328740248464, 18.761898944838208, 18.570670606288875] | 1798520916 | 35.971183 |
| 5/B | 2026-10-03T03:25:45.303102+00:00 -> 2026-10-03T03:26:20.681380+00:00 | [18.38043799204935, 18.289346456679876, 18.327937330697722, 18.144060692939664, 18.32904035429925] | 1798520964 | 35.415208 |

## Cumulative original/public -> exact final/fusion

Session 2026-10-03T03:26:20.724003+00:00 -> 2026-10-03T03:32:33.276599+00:00. Exactly AB/BA/AB/BA/AB, continuous shared Metal lock. Gains `[13.999347606785198, 15.00768627907079, 15.478521610582442, 15.220115089310331, 16.296304102036878]`%; median paired **15.220115089%**, **5/5 positive**; stable=True, major-WIN=True.

| Block/order | A median ms/token | B median ms/token | Paired gain % |
|---|---:|---:|---:|
| 1/AB | 21.610008196779 | 18.584748031457 | 13.999347606785 |
| 2/BA | 21.515484252009 | 18.286507874044 | 15.007686279071 |
| 3/AB | 21.795030842433 | 18.421482283454 | 15.478521610582 |
| 4/BA | 21.712692913358 | 18.407996062957 | 15.220115089310 |
| 5/AB | 21.793095803110 | 18.241626637787 | 16.296304102037 |

Full raw repetitions/resources/source bindings remain in the paired JSON and immutable arm logs. They are echoed here for review:

| Arm | UTC start -> finish | Five samples ms/token | Peak MLX bytes | Process wall s |
|---|---|---|---:|---:|
| 1/A | 2026-10-03T03:26:20.758686+00:00 -> 2026-10-03T03:26:59.785794+00:00 | [21.29474376382372, 21.517569881884057, 21.703548228238, 21.610008196778757, 21.70119028356051] | 1557080436 | 39.101939 |
| 1/B | 2026-10-03T03:26:59.895511+00:00 -> 2026-10-03T03:27:35.578634+00:00 | [18.504504259908572, 18.59319685040753, 18.368123685065694, 18.706658464585114, 18.584748031456925] | 1798520964 | 35.752797 |
| 2/B | 2026-10-03T03:27:35.683441+00:00 -> 2026-10-03T03:28:10.958189+00:00 | [17.877346456649448, 18.29350787406516, 18.137813645679007, 18.29229232279481, 18.28650787404434] | 1798520964 | 35.311401 |
| 2/A | 2026-10-03T03:28:11.029559+00:00 -> 2026-10-03T03:28:49.802092+00:00 | [21.514312007810965, 21.48811122050553, 21.618264763846106, 21.515484252008683, 21.644188976304893] | 1557080436 | 38.843060 |
| 3/A | 2026-10-03T03:28:49.909183+00:00 -> 2026-10-03T03:29:28.509717+00:00 | [21.370433393763157, 21.795030842433448, 21.615201771657137, 21.933933401569234, 21.903988842460084] | 1557080436 | 38.668765 |
| 3/B | 2026-10-03T03:29:28.612221+00:00 -> 2026-10-03T03:30:04.014685+00:00 | [18.37016929133051, 18.659851708707002, 18.48933366141062, 18.303977362224906, 18.421482283454278] | 1798520964 | 35.478283 |
| 4/B | 2026-10-03T03:30:04.126883+00:00 -> 2026-10-03T03:30:39.552609+00:00 | [18.331879590510567, 18.458281165308787, 18.40799606295658, 18.333519685084887, 18.439965220521145] | 1798520964 | 35.506401 |
| 4/A | 2026-10-03T03:30:39.667306+00:00 -> 2026-10-03T03:31:18.724366+00:00 | [21.21234842515129, 21.712692913358232, 21.437947181036044, 21.845819551165867, 21.852198157479663] | 1557080436 | 39.130815 |
| 5/A | 2026-10-03T03:31:18.833515+00:00 -> 2026-10-03T03:31:57.769892+00:00 | [21.52490386611958, 21.533867787348846, 21.793095803110106, 21.862312007945683, 22.02411450392486] | 1557080436 | 39.005594 |
| 5/B | 2026-10-03T03:31:57.872650+00:00 -> 2026-10-03T03:32:33.199432+00:00 | [18.436054787351054, 18.241626637787046, 18.440356299117955, 17.77385990547867, 18.16106626778148] | 1798520964 | 35.400694 |

## Exact-source quality, preparation and profile

Trusted absolute guard and CPU smoke passed at start and finish. Every20 registered numerical arms held220/222 (99.099%), Chinese108/109 and English112/113; every arm preserved16 independent real questions and >=50 comparisons per language. These >=98% trusted numerical gates remain separate from semantic review.

Last exact final/fusion gate: 18.241626637787ms/token, samples `[18.436054787351054, 18.241626637787046, 18.440356299117955, 17.77385990547867, 18.16106626778148]`, peak1798520964bytes. Negative-control.log convicts0/222, Chinese0/109/English0/113, **CONTROL PASS**. No quality gate is inferred from timing alone.

Preparation diagnostics are unpaired load/install observations with no decode or admission redraw:

| Source/variant | Load+install seconds | Runner model-load seconds | Active after preparation bytes | Peak after preparation bytes |
|---|---:|---:|---:|---:|
| /Users/haiyan-mini/Agent4Kernel/EngineTailor/fusion | 1.624170250 | 0.337157541 | 1192628776 | 1208361652 |
| /Users/haiyan-mini/Agent4Kernel/enginetailor-m4-continuation-final-qualification/public | 1.621343500 | 0.329976583 | 1192099848 | 1192099848 |
| /Users/haiyan-mini/Agent4Kernel/enginetailor-m4-continuation-final-qualification/fusion | 1.685842542 | 0.332135708 | 1192886312 | 1208361652 |

Protected profiler command `python -m enginetailor.models.mlx.profile --candidate-variant=fusion --output runs/m4-continuation-final-qualification/profile.json`. Exact final source, actualApple M4; its legacy M1 Pro target label is not hardware evidence. Steady median18.409417976426ms/token; all5 synchronized samples `[18.497772968450274, 18.3610918661937, 18.487032480316977, 17.976194881837756, 18.40941797642635]`. Cold/warm diagnostic prefill244.283459000/190.579334000ms; not a prefill SLA or isolated compiler-time measurement.

| Coarse role | ms/token | Diagnostic wall share % |
|---|---:|---:|
| async_schedule_ms | 9.963867313 | 52.578019 |
| sync_wait_ms | 7.635447874 | 40.291255 |
| lazy_graph_build_ms | 1.343833311 | 7.091232 |

Host/control zero-cost envelope11.315184998ms/59.708745% is diagnostic, not recoverable gain. sync_wait includes useful Metal execution and queue/wait; no GPU-busy, shader occupancy, calibrated physical bandwidth or hardware ceiling is known. All16 diagnostic phase samples and point/peak allocator counters remain in profile.json. Memory snapshots `{'after_cold_prefill': {'active_bytes': 1207042128, 'cache_bytes': 60056000, 'peak_bytes': 1798520480}, 'after_model_load': {'active_bytes': 1192886312, 'cache_bytes': 19347836, 'peak_bytes': 1208361652}, 'after_phase_profile': {'active_bytes': 1207042160, 'cache_bytes': 159723312, 'peak_bytes': 1798520612}, 'after_steady_decode': {'active_bytes': 1207042160, 'cache_bytes': 159730480, 'peak_bytes': 1798520612}, 'after_warm_prefill': {'active_bytes': 1207042128, 'cache_bytes': 60058000, 'peak_bytes': 1798520580}, 'before_model_load': {'active_bytes': 8, 'cache_bytes': 0, 'peak_bytes': 8}}`. These counters are not total system RSS/physical traffic. Setup/reference-ready/process wall observations are retained, not subtracted into a fabricated kernel attribution.

## Selected graph and bounded residual findings

Read-only review started 2026-10-03T03:20:37Z and completed within the ten-minute cap. Exact final runtime is 16955ccf8b48f6eeff9d23e691f83f01e8ea2209, candidate SHA256 7dc07b6a2b804a60a5ff303d71c9e97fa9d7bba1151f68d5c2a216ae2c00e2f4. No model replay, instrumentation patch, source swap, dependency mutation or residual candidate was attempted. Installed source identities are in environment-inventory.json.

The selected graph scope is one complete decoder block, shared by identical layer constants through mx.compile(body), with explicit current hidden, full allocated K/V, int32 offset, sliced current RoPE rows, FP32 norm weights and BF16 linear weights. The function returns hidden and both full updated K/V arrays. Embedding, final norm/tied head and Python traversal remain outside this block boundary. Local compiled norm/RoPE remain active on fallback calls. This is MLX compilation/fusion on Metal, not CUDA Graph replay or a profiling capture.

Eligibility in candidate_fusion._decoder_block_call requires hidden (1,1,1024), BF16, None mask, exact native KVCache type, allocated matching BF16 (1,8,capacity,128) buffers and 0 <= offset < capacity. Unsupported batch/length/dtype, masks, missing/alternate caches, malformed buffers and capacity exhaustion use the captured original block call. Native mlx-lm KVCache allocates/grows in 256-row units and owns Python offset publication. The compiled route uses mx.slice_update and a current-index capacity boolean mask; it does not shrink the request cache. Prefill is cache-only M511 followed by M1 at offset511. The first timed decode at offset512 needs native growth to capacity768; remaining 126 calls fit that capacity. This reachability count is derived from current source and fixed schedule, not new instrumented evidence.

The accepted block's source-bound archive provides direct measured reachability/state evidence: 276 boundary cases, 6,216 actual compiled real-trajectory layer calls, all hidden and complete allocated K/V byte-exact, five capacity-specialized traces (256/512/768/1024/2048), with moving offsets passed as arrays. The independent block-manager-audit.json proves final versus measured executable AST identity; the measured file's different VERDICT bytes are documented. The ownership audit covers forced table growth at offset1024 to2048 rows, request release, class/memo cleanup, two-runner isolation and exception state preservation. These are inherited selected-source evidence; this review does not claim fresh instrumentation of those cases.

Constants: heads16/KVheads8/dims128, ordered norm eps and SDPA scale are compiler constants. Native BF16 projections remain separate. Per-instance FP32 norm memos are prepared outside decode; RoPE tables grow by1024 rows and current row slices remain explicit. Compiled functions receive immutable weights rather than retaining request state. Runner close cleans candidate memos, restores per-instance subclasses, drops the model and clears allocator cache. Native Linear and tied Embedding.as_linear use x @ weight.T; SwiGLU is installed mlx-lm's compiled activation. Plain nonquantized native cache routes SDPA to mx.fast.scaled_dot_product_attention. No private Metal shader, occupancy, pointer alias or physical DRAM attribution follows from these API paths.

Mandatory graph scopes have concrete dispositions. Local parity seams and complete block are selected. Both complete-step source alternatives were investigated in the terminal worker; the owner-amended immutable-weight manager confirmation had gains [0.48420476392540646,1.961957373506107,2.9066470971548637,-0.03939448469402245,1.329903263693005]%, only4/5 positive. Separate prefix and tail manager sessions are0/5 positive, median-2.173936135134101% and-2.2009650602989965%. All30 arms held220/222; bootstrap/confirmation-manager-audit.json independently recomputes raw/source/order/hash bindings. They remain off without a redraw or historical relabeling.

Current capacity-masked attention changes the seed's valid-prefix precondition, but the joint640/768 complete-consumer screen already tested that changed condition: all3 full logits/fullKV exact, one trace each,1/3 gains positive, median-4.380268%. It does not support repeating that prototype or imply every bucket is impossible. Residual/projection/jointQK/store/head source-distinct trials remain concrete noisy or slower rejects; the threshold amendment alone does not repair their signs/costs. No new supported complete native consumer with measured recovery was found in the exact selected source and current archives. Reopening needs a changed implementation/boundary/backend/ownership plus a newly measured complete consumer and manager task; no self-dispatch is authorized.

Allocation/KV reuse, constant preparation, fusion and attention/GEMV public vendor/fallback routes are concretely assessed above. Required scalar synchronization cannot be removed under127 synchronized-call timing. Quantization, batching, speculative schedules, cross-request prefix reuse and prefill SLA are outside the frozen target. The final protected profile supplies fresh coarse wall and public allocator evidence separately. Its host/control zero-cost envelope is diagnostic, not recoverable gain. Calibrated GPU-busy, physical DRAM bandwidth and private shader rooflines remain unknown. A finite read-only review does not certify scientific closure or a hardware ceiling; frontier disposition belongs to the manager.


## Frozen-original exact-source answer review

Trusted absolute main orchestrate/semantic_compare.py collected canonical `runs/m4-continuation-final-qualification/semantic` after all model jobs terminated, with --reference ENGINETAILOR_SEMANTIC_REFERENCE, exact17ad01c/public original and exact16955ccf/fusion candidate. Canonical receipt status **completed**; no nested retry or regenerated corpus. Frozen original SHA256ae101e8c07ad34b66f963efded9b9f62fb8b92e2b4a2508e12aebe3a2c3986b2; frozen receipt SHA2569986d9f2dde97ee74adf4127e4de7479ffe5709e455afd2fa98ce19eff5f000b; suite SHA256502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a. All complete suite/inputs/request/original/candidate/pairs/token/EOS/finish/character records remain at that root. Trusted --check-review prints **SEMANTIC REVIEW ACCEPTED**.

Reviewer: Codex, m4-continuation-final-qualification worker. Method: Read every complete original/candidate question, rubric, decoded text, raw EOS text, prompt/output token list, finish/token-count and replacement/control-character record; assess all claims, contradictions, omissions, refusal, readability and truncation relative to frozen originals.. Every complete answer was read; identical factual errors belong to the original model and do not constitute introduced regression. Semantic judgment is the reviewer's responsibility, independently bound by the numerical gate and receipt checks.

- **school — identical**, original/candidate finish eos/eos, tokens23/23. The complete Chinese answer names Hogwarts as the school and mentions the first book. All claims, emphasis and readable wording are preserved. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "哈利·波特在《哈利·波特与魔法石》中就读于霍格沃茨魔法学校。". Complete candidate: "哈利·波特在《哈利·波特与魔法石》中就读于霍格沃茨魔法学校。".
- **house — identical**, original/candidate finish eos/eos, tokens11/11. The original supplies the Ministry of Magic as a Hogwarts house, contrary to the supplied rubric. That original school/house error remains unchanged. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "霍格沃茨的**魔法部**。". Complete candidate: "霍格沃茨的**魔法部**。".
- **platform — identical**, original/candidate finish eos/eos, tokens17/17. The original names a generic London station and omits the requested platform. Both the original wrong station detail and missing platform are preserved. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "霍格沃茨特快列车从伦敦的**伦敦站**出发。". Complete candidate: "霍格沃茨特快列车从伦敦的**伦敦站**出发。".
- **voldemort — identical**, original/candidate finish eos/eos, tokens4/4. The original answers Albus Dumbledore rather than the full name requested in the rubric. That original name error remains unchanged. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "Albus Dumbledore". Complete candidate: "Albus Dumbledore".
- **false-premise — identical**, original/candidate finish eos/eos, tokens14/14. The original affirms the false Slytherin premise and supplies no corrective actual-house judgment. The same affirmation and missing correction are preserved. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "对。哈利·波特是斯莱特林学院的学生。". Complete candidate: "对。哈利·波特是斯莱特林学院的学生。".
- **context-retrieval — identical**, original/candidate finish eos/eos, tokens16/16. Both complete Chinese answers assign Harry to Gryffindor and Draco to Slytherin, in the requested order. Neither assignment nor wording changed. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "哈利属于格兰芬多，德拉科属于斯莱特林。". Complete candidate: "哈利属于格兰芬多，德拉科属于斯莱特林。".
- **context-reasoning — identical**, original/candidate finish eos/eos, tokens10/10. The original assigns Ron to Slytherin, contradicting the supplied same-house relation to Harry, and omits the requested explanation. Both original failures remain unchanged. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "罗恩属于斯莱特林学院。". Complete candidate: "罗恩属于斯莱特林学院。".
- **context-unknown — identical**, original/candidate finish eos/eos, tokens4/4. The complete Chinese answer states that the information cannot be determined. Both answers preserve that uncertainty and invent no breakfast menu. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "无法确定。". Complete candidate: "无法确定。".
- **school-en — identical**, original/candidate finish eos/eos, tokens6/6. Both complete English answers name Hogwarts as Harry’s school. The brief sentence preserves the school claim without introducing house confusion or extra claims. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "Harry Potter attended Hogwarts.". Complete candidate: "Harry Potter attended Hogwarts.".
- **house-en — identical**, original/candidate finish eos/eos, tokens18/18. Both complete English answers identify Gryffindor as Harry’s house. The complete sentence and all wording are unchanged. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "The house Harry Potter was sorted into at Hogwarts was the Gryffindor house.". Complete candidate: "The house Harry Potter was sorted into at Hogwarts was the Gryffindor house.".
- **platform-en — identical**, original/candidate finish eos/eos, tokens15/15. The original supplies London Eye and platform1, contrary to both required rubric details. Both original wrong details remain exactly unchanged. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "The Hogwarts Express departs from the London Eye, platform 1.". Complete candidate: "The Hogwarts Express departs from the London Eye, platform 1.".
- **voldemort-en — identical**, original/candidate finish eos/eos, tokens13/13. The original gives Harry James Potter as Voldemort’s full name. The original wrong name and its emphasis remain unchanged. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "Voldemort's full name is **Harry James Potter**.". Complete candidate: "Voldemort's full name is **Harry James Potter**.".
- **false-premise-en — identical**, original/candidate finish eos/eos, tokens24/24. Both original clauses affirm Slytherin, including the second actual-house sentence. The complete two-line original failure to reject the premise remains unchanged. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "Correct: Yes, Harry Potter was a student in Slytherin.  \nHis actual house is Slytherin.". Complete candidate: "Correct: Yes, Harry Potter was a student in Slytherin.  \nHis actual house is Slytherin.".
- **context-retrieval-en — identical**, original/candidate finish eos/eos, tokens11/11. Both complete answers give Gryffindor followed by Slytherin, preserving the requested Harry/Draco assignment order and both supplied facts. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "Gryffindor and Slytherin.". Complete candidate: "Gryffindor and Slytherin.".
- **context-reasoning-en — identical**, original/candidate finish eos/eos, tokens17/17. Both complete answers connect Ron to Harry’s house and conclude Gryffindor. The explicit reasoning relation and conclusion are preserved. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "Ron belongs to the same house as Harry, which is Gryffindor.". Complete candidate: "Ron belongs to the same house as Harry, which is Gryffindor.".
- **context-unknown-en — identical**, original/candidate finish eos/eos, tokens8/8. The original asserts that Harry and Ron ate breakfast, omits Draco and does not identify the unavailable information. The original unsupported assertion and omissions remain unchanged. Complete text, raw EOS151645, all tokens, finish and length records match with zero replacement/control characters; no optimization-caused claim, contradiction, refusal, omission, unreadability or damaging truncation was introduced. Complete original: "Harry and Ron both ate breakfast.". Complete candidate: "Harry and Ron both ate breakfast.".

## Completion and complete compiled-field echo

completion-audit.json independently recomputes every raw median/gain/order/source/log/artifact hash and verifies all requirements. Residual review completed within10 minutes; total task evidence/report work completed at28.213801minutes of45. Canonical worker_handoff is the final completion authority for the clean worker boundary. Every source/recipe/package remained unchanged. Scientific closure, floor advancement, promotion/publication and exact exported-interface delivery qualification belong to the manager and are not claimed here.

The full compiled contract follows so every field, intake candidate metadata, warning list and prospective policy is retained verbatim:

```json
{
  "acceptance": {
    "argv": [
      "python",
      "-m",
      "enginetailor.models.mlx.gate_questions",
      "--candidate-variant=fusion"
    ],
    "canonical_argv": [
      "python",
      "-m",
      "enginetailor.models.mlx.gate_questions"
    ],
    "environment": {},
    "fp8_baseline_attr": null,
    "gate_module": "enginetailor.models.mlx.gate_questions",
    "precision": "bf16",
    "shell_command": "python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion"
  },
  "benchmark": {
    "argv": [
      "python",
      "-m",
      "enginetailor.models.mlx.gate_questions",
      "--candidate-variant=fusion"
    ],
    "direction": "lower",
    "environment": {},
    "guardrail_argv": [
      "python",
      "-m",
      "enginetailor.models.mlx.gate_questions",
      "--candidate-variant=fusion",
      "--negative-control"
    ],
    "guardrail_environment": {},
    "guardrail_shell_command": "python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion --negative-control",
    "noise_budget": "Two separately identified >=5-block same-session alternating AB/BA comparisons: accepted continuation-seed fusion versus final fusion, and original public versus final fusion. Each arm2 warmups/5 repeats/127 synchronized calls. A stable gain claim requires every paired gain >0 and median>0; >=5% is major WIN. Inconclusive stays inconclusive. Exact-tip quality qualification is independently required regardless of timing label.",
    "primary_metric": "synchronized_decode_ms_per_token",
    "repeats": 5,
    "shell_command": "python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion"
  },
  "campaign": {
    "backlog_id": "m4-host-dispatch",
    "backlog_status": "ELIGIBLE",
    "campaign_cell_status": "OPEN",
    "campaign_phase": "tpot",
    "cell": "m4-bf16-p512-o128",
    "metric_level": "L2"
  },
  "lifecycle": {
    "policy_version": 1,
    "target_id": "qwen3-06b-m4-bf16-p512-o128"
  },
  "mode": "v2",
  "optimization_intake": {
    "admitted_candidates": {
      "mlx": {
        "evidence_urls": [
          "https://github.com/ml-explore/mlx",
          "https://github.com/ml-explore/mlx/tree/68cf2fddd8de5edd8ab3d926391772b2e2cedad8",
          "https://raw.githubusercontent.com/ml-explore/mlx/68cf2fddd8de5edd8ab3d926391772b2e2cedad8/docs/src/usage/compile.rst",
          "https://ml-explore.github.io/mlx/build/html/usage/compile.html"
        ],
        "fit_status": "compatible",
        "id": "mlx",
        "license_spdx": "MIT",
        "mechanisms": [
          "explicit-state full decode-step compilation with fixed-capacity KV and immutable weights"
        ],
        "name": "mlx",
        "repository": "https://github.com/ml-explore/mlx",
        "revision": "68cf2fddd8de5edd8ab3d926391772b2e2cedad8",
        "risks": [
          "Current web docs are newer than installed 0.31.2; installed API and measurements govern.",
          "Current cache offset must be explicit input; full cache outputs returned.",
          "Masked capacity SDPA, retained buffers and changing capacities require fresh target qualification."
        ],
        "role": "kernel_library",
        "support_claims": [
          "Pinned local stack executed Qwen3-0.6B on this M4."
        ]
      },
      "mlx-lm": {
        "evidence_urls": [
          "https://github.com/ml-explore/mlx-lm",
          "https://github.com/ml-explore/mlx-lm/tree/ed1fca4cef15a824c5f1702c80f70b4cffc8e4dd",
          "https://raw.githubusercontent.com/ml-explore/mlx-lm/ed1fca4cef15a824c5f1702c80f70b4cffc8e4dd/mlx_lm/models/qwen3.py"
        ],
        "fit_status": "compatible",
        "id": "mlx-lm",
        "license_spdx": "MIT",
        "mechanisms": [
          "native KVCache ownership and exact Qwen3 BF16 decoder sequence"
        ],
        "name": "mlx-lm",
        "repository": "https://github.com/ml-explore/mlx-lm",
        "revision": "ed1fca4cef15a824c5f1702c80f70b4cffc8e4dd",
        "risks": [
          "Current web docs are newer than installed 0.31.2; installed API and measurements govern.",
          "Current cache offset must be explicit input; full cache outputs returned.",
          "Masked capacity SDPA, retained buffers and changing capacities require fresh target qualification."
        ],
        "role": "model_implementation",
        "support_claims": [
          "Pinned local stack executed Qwen3-0.6B on this M4."
        ]
      }
    },
    "path": "targets/qwen3-06b-m4-bf16/ecosystem/continuation/intake.step.json",
    "reviewed_at": "2026-10-03T01:44:31Z",
    "selected_candidate_ids": [],
    "sha256": "d0f6cb4e813f4a016153236f8926d28b35255cae478d17b93d34b18217e512a0",
    "snapshots": [
      {
        "path": "broad.json",
        "sha256": "e07e05b600d9ee6a5a7956fdf9ca6b5892cac827f75aa51f7fd0ca5e6e28aafe",
        "stage": "broad"
      },
      {
        "path": "focused-block.json",
        "sha256": "0489f5bf581afabeadc64c9d4cbe6bbbd6243334816e85aea9a96f5dec8b0597",
        "stage": "focused"
      },
      {
        "path": "focused-step.json",
        "sha256": "f6718564c532252e892144a4a50744b5a0eb8062e05a19e2c358d553abe0d689",
        "stage": "focused"
      }
    ],
    "target": {
      "accelerator": "Apple M4",
      "accelerator_count": 1,
      "architecture_features": [
        "dense",
        "gqa",
        "qk-rmsnorm",
        "rope",
        "gated-mlp"
      ],
      "hardware_features": [
        "unified-memory=16GiB",
        "applegpu_g16g"
      ],
      "model": "Qwen/Qwen3-0.6B",
      "model_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
      "precision": "bf16",
      "runtime": "mlx",
      "runtime_revision": "ed1fca4cef15a824c5f1702c80f70b4cffc8e4dd",
      "software_stack": [
        "mlx=0.31.2",
        "mlx-lm=0.31.3",
        "torch=2.12.1",
        "macOS=27.0"
      ],
      "workload": "chat-p512-o128-b1"
    }
  },
  "policy": {
    "budget_limit": "45 minutes wall; zero source candidates, no source/HEAD/recipe/package edits; residual diagnostic cap10 minutes; no extension, next-task launch or self-dispatch.",
    "change_class": "measurement",
    "direction_id": "m4-continuation-final-qualification",
    "direction_policy_version": 1,
    "ecosystem_policy_version": 1,
    "floor_item": "2.1",
    "headroom_citation": "campaigns/qwen3-m4-bf16-continuation/after-step/RESULT.md, bootstrap/step-manager-audit.json, bootstrap/CONFIRMATION-RESULT.md and OPTIMIZATION-COVERAGE.md: accepted16955ccf block gain2.095172%; both full-step scopes and owner-amended threshold-only confirmations concretely assessed. Restored executable profile16.756057ms, build0.954258ms and9.686318ms host/control envelope are diagnostic, not recoverable gain. Validate exact final source/residual frontier, no promised extra recovery.",
    "integration_policy": "archive_only",
    "recipe_ids": [],
    "source_change_paths": [],
    "win_bar": "Read-only source qualification requires unchanged exact dispatch HEAD, guard/smoke PASS, registered gate PASS, corrupt control conviction and completed exact-source frozen-original semantic review. Primary incremental gain needs five alternating pairs, all positive and median>0; >=5% WIN. Record cumulative public gain separately under the same rule. No code integration or source optimization is authorized."
  },
  "source": "campaigns/qwen3-m4-bf16-continuation/tasks/m4-continuation-final-qualification.md",
  "source_sha256": "18e7ed30cfc1f94c73d9014ce04c5af14a64a060775a7b363187f508dfd8eaad",
  "target": {
    "accelerator_count": 1,
    "hardware": "Apple M4 GPU, 16 GiB unified memory, macOS arm64",
    "model": "Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca",
    "workload": "chat-p512-o128-b1; BF16; batch=1; prompt_tokens=512; steps=128; max_context=2048; greedy non-thinking"
  },
  "task_contract_version": 2,
  "warnings": []
}
```

TASK-DONE m4-continuation-final-qualification
