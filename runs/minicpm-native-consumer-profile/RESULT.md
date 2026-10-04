---
slug: minicpm-native-consumer-profile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1592.1066387163985
metric_after: 1592.1066387163985
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: native-fragment-reachability-gates-fuse=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD;projection-weight-fusion=NOT_APPLICABLE;residual-add-norm-fusion=NOT_APPLICABLE;sdpa-layout-dispatch=NOT_APPLICABLE
direction_id: minicpm-native-consumer-profile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Current consumer mapping and bounded diagnostic walls collected; selected full-step decode bypasses module probes and physical recoverable share remains unknown.
direction_evidence: RESULT.md,runs/minicpm-native-consumer-profile/consumer-report.json,runs/minicpm-native-consumer-profile/bench.json
direction_reopen_trigger: A manager-reviewed source task supported by same-schedule selected compiled consumer evidence and both fixed independent40-arm v2 confirmation sets.
summary: Unchanged dispatch source passes gate/control and complete semantic review; no source candidate, optimization gain or saturation claim.
---

# Read-only disposition and source binding

The contract is measurement/archive_only with zero source candidates and no commits. HEAD remains `1603e11fcf97136636ef53419e07f9d60e56dfac`, branch `task/minicpm-native-consumer-profile`. All nine runtime files match the immutable manager selected profile byte for byte. No runtime, oracle, dependency, judge, helper, corpus, recipe or campaign source changed. No new variant exists. No source is committable under this task; the generic commit instruction has no applicable changes. RESULT and runs remain untracked for supervisor archival.

Canonical start: `2026-10-04T22:58:29Z`; 30-minute deadline: `2026-10-04T23:28:29Z`. The stricter worker clock is retained along with campaign deadline `2026-10-05T04:54:24Z`, source-search cutoff and final reserve. No extension, new source trial, paired gain draw or self-dispatch occurred.

The pinned venv is `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`: Python 3.14.3, MLX 0.31.2, mlx-lm 0.31.3, torch 2.12.1, transformers 5.4.0. Hardware is Apple M4/applegpu_g16g with 17179869184 bytes unified memory. SDKROOT is `/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`; TMPDIR follows the directive. Dispatch-leased CUDA_VISIBLE_DEVICES=0 was inherited and never reassigned; no CUDA vendor probe or device selection occurred. Shared packages remained immutable.

The snapshot is `/Users/haiyan-mini/Downloads/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52`. Workload remains BF16/B1, sixteen bilingual requests/four equal-weight categories, native greedy non-thinking template, ctx4096/o256, fresh KV, frozen-original teacher trajectories. Full original92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public answers were copied from trusted MAIN original-output, never regenerated. Originals are regression references, including their errors.

| Binding | SHA256 |
|---|---|
| Suite | `9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842` |
| Teacher oracle | `622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8` |
| Frozen complete-original corpus | `c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673` |
| Checkpoint manifest | `c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b` |
| Weight shard | `14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c` |
| Canonical pairs | `956bff6a58957ff7baf00ac48ca6227438afbbf3a553ab6e608833c51b6c762a` |
| Semantic collector | `85e667d48d57c40f4a8359695da2f807efda7373618a768b8f5fb41249b979f7` |
| Trusted complete-answer helper | `bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580` |
| Consumer diagnostic helper | `0581dfe1109580c4ff929b6a8026604fbe04689279dc5f9d74727e7289b1b3c4` |
| Trusted lock_run | `501f3426acc408d7b222e28eb86c2111415301d60e423bbd8b504b0b98cf3246` |

All nine runtime hashes are recorded in `source-hashes.txt`, `consumer-report.json`, and immutable manager profile inputs. Every installed llama/cache/base/activation source hash and exact mapping is in `consumer-report.json`. Every checkpoint file hash, template/generation protocol and semantic binding is in `semantic/request.json`; `semantic/receipt.json` binds raw answers, pair files and inputs. Trusted MAIN helpers were read/invoked by absolute path; target imports resolve to this worktree. Trusted MAIN may advance independently of fixed worker HEAD.

# Memory, evidence, hypothesis, try, judge

Read the profiling skill, recipes/INDEX.md, EXPERIENCE.md, the five named recipes, trusted MAIN OBJECTIVE/PLAN, PREFILL-REJECTION-REVIEW.md and NATIVE-CONSUMER-DESIGN.md. Prior M4 Qwen projection/residual/attention implementations passed numeric gates but missed their own latency admission; those rejects do not prove MiniCPM hardware impossibility. Rejected complete-prefill compiler source is excluded: independent Chinese167/171 <98% is not an accepted baseline.

Recipe outcomes:

- native-fragment-reachability-gates-fuse HELD: module probes reach native prefill and are bypassed by selected full-step decode. An eager probe cannot stand in for selected decode attribution.
- ceiling-estimates-expire-when-the-tip-moves HELD as an accounting rule: current consumers are re-bound to1603e11f; no previous-tip cost or stale dispatch assumption qualifies a later source trial.
- projection-weight-fusion NOT_APPLICABLE as a transfer verdict: no concatenated-weight implementation was authorized/tested. Its complete split/layout consumers, changed BF16 accumulation and weight-residency warnings shaped the diagnostic.
- residual-add-norm-fusion NOT_APPLICABLE as a transfer verdict: no fuse was tried. Its boundary/scheduling warning requires BF16 residual rounding and normalized-cast-before-weight preservation.
- sdpa-layout-dispatch NOT_APPLICABLE as a CUDA optimization verdict: actual native MLX layout/GQA/masks are recorded; physical shader dispatch remains unknown.

Evidence: reviewed/copied the four manager actual342/2029-prefill/first-decode DOTs and selected profile, retained with hashes under `manager-profile-inputs/` and `topology-review.json`. Each DOT has295 logical Matmul (=42×7+head),42 SDPA and85 Square→Sum chains. Following view origins gives42 Q/K/V sibling groups and42 gate/up groups in each graph. Norm reductions precede compiled cast-before-weight suffixes. Residual Add/reduction boundaries remain logical operations. None of these counts are physical launches, transferred bytes, GPU busy time or proof of fusion closure.

Try: no optimization candidate. `consumer_diagnostic.py` measures existing complete consumers using real intercepted prefill tensors and prefetched KV. Each scope/layer has one exact-shape warmup and three chronological samples at layers0/21/41:84 rows/252 raw samples. `consumer-report.json`, `consumer-diagnostic.log` and `consumer-samples.csv` retain all values, construction/evaluation splits and chronological timestamps. Extra roots/barriers, repeated-weight residency and scope decomposition alter the schedule. Scope costs overlap and cannot be summed or multiplied by42 into E2E recovery.

# Reachability, shapes, KV and available instrumentation

Native prefill interception records42 layer +42 attention +42 MLP calls per request. Protected Session.decode_top1 records zero of each, while full-step hits increase0→1 at capacity512 and1→2 at capacity2048. Selected decode is live, but module interception is bypassed. Its internal device costs are unknown.

M1 component measurements are a **separate eager decomposition** of current candidate.step_call.body using the real first reference token and all42 original prefetched KV arrays. They retain separate projections, ordered norm, BF16 residuals, slice_update, capacity mask, native SDPA and existing SwiGLU/down. Full-step compilation can alter intermediate rounding and scheduling. Matching first top1s2546/242 do not validate all intermediate state or establish selected-device attribution.

Short native prefill Q `[1,16,342,128]`, new K/V `[1,2,342,128]`; long prefill Q `[1,16,2029,128]`, new K/V `[1,2,2029,128]`. Both use offset0, native `causal` masks,256-token-granularity allocation and live KV slices. M1 Q `[1,16,1,128]`, new K/V `[1,2,1,128]`; selected decode uses capacity K/V `[1,2,512/2048,128]`, writes offset342/2029 via slice_update and masks `arange(capacity)<=index`. Scale=0.08838834764831845, GQA16:2 without explicit KV replication. Installed public MLX arrays expose no strides: reshape/transpose source semantics are recorded, physical packing/strides remain unknown.

| Request | All42 offsets prefill→decode | Capacity/layer | All42 capacity K+V bytes | Live K+V bytes prefill→decode |
|---|---:|---:|---:|---:|
| tool-zh-search |342→343|512|22020096|14708736→14751744|
| retrieve-en-exception |2029→2030|2048|88080384|87263232→87306240|

All42 offsets and capacities were saved individually and checked for consistency. A new BF16 K+V token is1024 logical bytes/layer,43008B/all42. Payload sizes are not physical traffic: capacity tails, slice_update copies/allocation, cache residency and SDPA physical reads remain unknown. Primary request timing includes fresh session/KV construction; scope walls include their own construction/allocation, materialization and synchronization.

Exact availability command `xcrun xctrace list templates` fails: utility unavailable (`xctrace-availability.log`). PATH has no metal or instruments. MLX exposes capture APIs but its bounded start_capture attempt fails with `[metal::start_capture] Failed to start: Capture layer is not inserted.` No environment/toolchain/package repair was attempted. No physical shader timeline, device busy percentage, occupancy, shader launch count, measured bandwidth/compute peak or causal hardware attribution was obtained.

Nine synchronize-only wall calibration samples are retained in the report; median0.016875ms. This is host timer/barrier calibration, not GPU timestamps or a subtraction adjustment. Probe construction spans0.037875–0.345750ms. Diagnostic model preparation203.587458ms, local-seam preparation4.766709ms, process peak6418403396B; extra roots/decomposition make this peak a separate diagnostic. Final counters: norm1/rotation6 traces, step2hits/2traces at512/2048, block0hits/0traces, prefill block fallback shape_or_dtype84 and step fallback shape_or_dtype_or_embeddings2. Per-request before/after counters are retained.

# Current complete-consumer costs

Values are three layer medians0/21/41 in milliseconds, each from three raw warmed samples. Native attention includes separate Q/K/V, reshape/transpose, ordered RoPE, KV preparation/store, SDPA, output layout and o projection. Complete MLP includes gate/up, existing SwiGLU, down and BF16 residual. Residual→norm scopes retain rounded BF16 add and normalized BF16 cast **before** BF16 weight multiplication.

| Current scope | Native P342 | Native P2029 | Separate M1/cap512 | Separate M1/cap2048 |
|---|---|---|---|---|
| QKV/layout/RoPE/KV |2.058125/2.177083/3.173375|7.237292/7.292334/7.485000|1.010083/0.934500/0.918000|1.046083/0.970750/1.137167|
| Complete attention |3.396958/3.658042/3.946875|17.095250/17.236333/17.333875|1.563959/1.111083/1.095375|1.223625/1.167500/1.350083|
| SDPA/layout/output |2.006500/2.187708/2.486042|10.610916/10.628333/10.602958|0.805625/0.827334/0.810875|0.935459/0.856042/1.441250|
| Attention residual→ordered postnorm |0.892167/0.856292/0.889333|1.971375/2.000792/1.965167|0.634875/0.746125/0.800500|0.719958/0.681625/0.853416|
| Gate/up/SwiGLU |5.905500/5.913917/6.578917|28.788458/28.694583/28.806750|1.187542/1.354167/1.241833|1.281333/1.236958/2.074291|
| Gate/up/SwiGLU/down/residual |8.680500/8.663709/8.668834|43.163791/42.812042/44.163709|1.499708/1.489500/2.066334|1.553625/1.494958/2.423750|
| MLP residual→next ordered norm |0.882542/0.874958/0.859333|2.045000/2.381541/2.241958|0.667083/0.670875/0.673333|0.713250/0.673209/0.880542|

Largest sampled native walls are complete MLP, then complete attention. These are instrumented wall costs, not GPU-busy shares or additive recoverable ceilings. P2029 scope CVs0.13–7.88%; P342 includes a26.98% gate/up outlier. Separate M1 scopes reach32.58% CV. All chronological samples remain; no trimming/redraw or synthetic-token replacement. Scope barriers make construction/evaluation splits non-causal with respect to production overlap.

# Falsifiable hypotheses, assumptions and hazards

Projection/MLP: a future reviewed source task could reuse sibling-weight concatenation **inside the selected body**, measuring complete split/layout/RoPE/KV/SDPA/output and SwiGLU/down/residual consumers. Recovery requires reduced composed cost after GEMM dimension changes; isolated linears or fewer logical Matmuls are insufficient. Expected recoverable selected E2E share is UNKNOWN, with no percentage inferred from these walls. Hazards: changed BF16 accumulation, strided splits, duplicated weight residency, retained oracle/rollback weights and compiler specialization. Falsifiers: no same-schedule composed saving, gate/semantic/state failure, or either unchanged prospective v2 timing set missing stability.

Residual/norm: a future implementation may combine the BF16-rounded residual addition with its immediately consuming ordered norm. Recovery assumes a material physical boundary exists under the full-step compiler and can be removed while preserving rounded residual state and cast-before-weight order. Logical Square/Sum persistence and0.6–2.4ms instrumented scope walls do not prove that boundary or its removable cost. Hazards: delayed BF16 residual rounding, altered cast ordering, misleading extra barriers and bypassed module seams. Falsifiers: no physical removable boundary, no same-schedule benefit, failed quality/control/answer review, or unstable paired E2E. Recoverable share remains UNKNOWN.

Attention: preserve real causal P342/P2029 versus M1 full-capacity masks and GQA16:2. A future complete-consumer layout/KV/output trial needs selected shader/path evidence or bounded same-schedule evidence of recovery, including state writes, mask construction, capacity reads and o projection. Split/RoPE/layout versus actual SDPA recovery is UNKNOWN. Hazards: KV replication, tail exposure, growth/offset publication, backend fallback, masked-row numerics, compiler lifetime and rounding. Falsifiers: suspected work already physically eliminated, composed local benefit disappearing, state/output failure, or either fixed independent40-arm v2 set failing.

Judge: successful bounded read-only collection is STOP/default_on=false/strategic_merge=false/TESTED_STOP. This does not accept an optimization, close attention/projection/residual/state/prefix directions or prove saturation. Every source trial still needs the prospectively fixed worker and independent40-arm v2 sets, all guardrails, frozen-answer review and trusted gate. No minimum positive effect-size floor is introduced. Missing physical attribution remains explicit.

# Absolute benchmark and numerical/control quality

Exactly one invocation of `python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=5`, wrapped ONCE by trusted common lock_run. Native full-suite warmup precedes five measured passes with alternating reversed case order. `bench.log` retains complete raw output; `bench.json` has80 records (five/case), all request/TTFT/decode samples, source/suite/checkpoint binding,433 frozen teacher steps and peak6318714980B. No paired gain draw was run.

Primary before=after **1592.1066387163985ms**: equal-category geometric mean of case medians. This is one unchanged absolute draw, not two before/after measurements or speedup. Category scores: coding1826.292013ms, conversation1028.593525ms, retrieval2313.624132ms, tool_use1478.365440ms.

Exact configured gate command `python -m enginetailor.models.minicpm.gate --candidate-variant=candidate` prints **GATE PASS**:432/433=99.769053%, English262/262=100%, Chinese170/171=99.415205%; both language populations≥98%. Raw case/mismatch evidence is in gate.json/log. Exact corrupt command adds `--negative-control`: **CONTROL PASS**, actual corrupted0/433 and zero in both languages, convicted. Numerical quality remains independent of semantic judgment.

# Complete answers and semantic judgment

Trusted MAIN measure_complete_answers.py was verified against exact task SHA and run once with this source, dispatch commit, fixed snapshot, requested output and `--deadline 2026-10-05T04:54:24Z`, wrapped ONCE. Native sixteen-request free-running warmup precedes one synchronized fresh-KV EOS/o256 pass; no originals are replaced. Input preparation4741.772375ms, model preparation312.884458ms, full warmup31514.146291ms, peak6318714980B. Absolute equal-category geometric complete-answer wall **1579.8610526461282ms** includes native text decoding after synchronized generation. All16 reach EOS;435 candidate tokens versus433 original teacher tokens reflect two minor wording changes, not a gain claim. All per-case wall/TTFT/decode values, complete token/text/finish identities and hashes remain in complete-answer-wall.json/log.

Canonical semantic_compare.py owns its Metal lock and was NEVER externally wrapped. It used runtime minicpm-mlx, exact suite/snapshot, original92b318d/public, candidate1603e11f/candidate and trusted MAIN frozen original-output. Codex /root read all16 complete original/candidate texts, rubrics, token/finish records, and the complete-wall outputs as inert text. Every output reaches EOS with zero replacement/unexpected controls.14 identities are unchanged and2 changes equivalent. Every complete-wall token/text/raw-text/finish identity matches canonical candidate16/16; complete-answer-review.json records these checks and judgments. No generated XML or Python was executed.

| Case | Judgment |
|---|---|
| tool-zh-search | Identical complete search_files XML, query budget and directory /workspace/reports; no invented contents. |
| tool-en-read | Identical complete read_file XML and /workspace/notes/meeting.txt path. |
| tool-zh-json | Identical organize/path/boolean JSON; dry_run=false is the inherited preview-request error. |
| tool-en-route | Identical create_reminder, Asia/Shanghai and integer9 JSON with no extra claims. |
| code-zh-fix | Equivalent: unchanged return sorted(items); explanation adds function without altering input immutability or code behavior. |
| code-en-fix | Identical None/per-call allocation and explicit-list behavior; original imprecise mutable-None terminology persists. |
| code-zh-review | Identical wrong equivalence claim and x=None counterexample; inherited reasoning error is not an optimization regression. |
| code-en-test | Identical below/above/inside assertions -5→0,15→10,5→5. |
| retrieve-en-exception | Identical R19A/Mira/30days/checksum condition JSON; original abbreviated condition persists. |
| retrieve-zh-exception | Identical Mira, restored snapshot/checksum clearance and prohibition on document-partition rebuild before clearance. |
| retrieve-en-summary | Identical three bullets for search failure, empty index/migration, backup/recovery/validation; original omitted no-file-loss and10:15 detail persists. |
| retrieve-zh-table | Identical valid [B,C] array excludes completed tasks; omitted陈/周 owners are inherited. |
| history-zh-plan | Equivalent: same three steps and relative docs/cache.md; adds 完整 before 路径. Original missing absolute root/offline/proposal reminders persists. |
| history-zh-correction | Identical stale docs/cache.md; failure to apply guides/root is inherited. |
| history-en-plan | Identical completeness/offline/finalize plan and full /workspace/atlas/docs/cache.md; original omitted explicit proposal-before-edit persists. |
| history-en-correction | Identical guides/cache.md; newer directory preserved, missing absolute root inherited. |

Changed excerpts: code-zh-fix `This returns a new sorted list without modifying the original.` → `This function returns a new sorted list without modifying the original.`; Python is identical. history-zh-plan `3. 输出路径：docs/cache.md。` → `3. 输出完整路径：docs/cache.md。`; same destination/actions and existing missing root. Added wording supplies no different path or lost correct original content. These are regression-equivalent, not assertions of factual perfection.

The fresh exact-worktree trusted --check-review invocation prints **SEMANTIC REVIEW ACCEPTED** (`semantic-check.log`); provenance/coverage validation does not independently prove the named reviewer's judgment. All16 structured reasons/assessments/excerpts and reviewer identity are in semantic/review.json. Final guard and smoke remain PASS.

# Reproduction and handoff

Every model command uses `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`. Trusted external lock_run wraps bench, gate, control, complete helper and consumer profiler exactly once; semantic collection owns the lock itself. CPU smoke/review validation do not hold the Metal lock. No model service remains resident. Exact commands and terminal exit records are retained with the evidence.

No worker-owned source/tests/recipes are changed or committed. RESULT and all runs evidence stay present and untracked for the supervisor. Canonical worker_handoff must report HANDOFF READY before the TUI marker. Independent supervisor verification/archive remains downstream; this worker does not claim campaign delivery or unresolved optimization-floor coverage complete.

TASK-DONE minicpm-native-consumer-profile
