---
slug: m4-decoder-block-compile
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: synchronized_decode_ms_per_token
metric_before: 19.16927033858869
metric_after: 18.722515417341743
metric_direction: lower
metric_level: L2
benchmark_repeats: 5
cell: m4-bf16-p512-o128
campaign_phase: tpot
backlog_id: m4-decoder-block-state
backlog_status: ELIGIBLE
campaign_cell_status: OPEN
floor_item: 2.1
lifecycle_policy_version: 1
target_id: qwen3-06b-m4-bf16-p512-o128
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=HELD;cross-backend-norm-rope-cast-parity=HELD;parity-seam-table-memoization=HELD
direction_id: m4-decoder-block-state
direction_policy_version: 1
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Complete explicit-state BF16 decoder block qualifies the unchanged all-positive five-block paired rule at median gain 2.095171507 percent with byte-exact hidden and KV state and identical frozen answers.
direction_evidence: RESULT.md,runs/m4-decoder-block-compile/evidence/trial1/paired.json,runs/m4-decoder-block-compile/evidence/trial1-audit.json,runs/m4-decoder-block-compile/evidence/trial1-ownership.json,runs/m4-decoder-block-compile/evidence/final-gate.log,runs/m4-decoder-block-compile/evidence/semantic-review.log
direction_reopen_trigger:
optimization_intake_path: targets/qwen3-06b-m4-bf16/ecosystem/continuation/intake.block.json
optimization_intake_sha256: d7aeb7f1982ca513295f0096b5ed77cd7613f045d39a4e70e860a882c57b035f
ecosystem_candidate_ids: mlx,mlx-lm
summary: Complete explicit-state block enables a 2.095172 percent median paired synchronized decode gain; all five pairs positive, gate 220/222 unchanged and all sixteen original answer pairs identical.
---

Worker judgment: **ENABLE**. The source is eligible for the supervisor's independent verification. The engineering gain exceeds the predeclared one-percent anchor; the optional five-percent major-WIN bar is not met. Direction TESTED_WIN records the successful direction, while the source verdict remains ENABLE. Only candidate_fusion.py is committed.

Final candidate `59ca708e2eccf67e0803df1c6ea7bc01e2164d30` on `task/m4-decoder-block-compile`; immutable A is `17ad01cccdca497ba1f3459bb64081dee8c860a9/fusion`. The inherited public-to-fusion gain is not counted as continuation progress. B adds the full block boundary to the already accepted compiled parity seams. Median arm medians are **19.169270339 -> 18.722515417 ms/token**. Admission uses the median of the five within-block gains, **2.095171507%**, with **5/5 positive**. The ratio of aggregate arm medians is 2.330578647%, a different statistic that does not replace the paired rule.

## Contract and environment

Machine contract v2 has no warnings or unknown fields. Exact target: Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca, Apple M4/applegpu_g16g/16 GiB unified memory, macOS27.0 arm64, BF16. Fixed workload chat-p512-o128-b1, batch1/prompt512/output128/context2048, greedy non-thinking. Each arm has two warmups/five repeats/127 synchronized post-prefill decode calls. Prefill retains the unchanged M511 cache-only then M1 schedule.

Benchmark and sole gate authority: `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`. Direction is lower; corrupt guardrail adds `--negative-control`. Prospective acceptance: five same-session alternating AB/BA blocks, every paired gain strictly positive and median>=1% for ENABLE, >=5% for WIN; numerical and semantic preservation required. The rule, repetitions and workload were never changed.

Environment: `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`, MLX0.31.2/mlx-lm0.31.3/torch2.12.1/Python3.14.3. Local checkpoint `/Users/haiyan-mini/Downloads/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`; seven-file snapshot manifest SHA2561db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f. TMPDIR is `/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/`. CUDA_VISIBLE_DEVICES remains the .gpu-lease value0. Metal work used the shared `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock` through orchestrate.lock_run; the paired collector held one continuous lock across all ten arms. The trusted comparator owns its own lock and began after gate/control/profile jobs terminated. CUDA vendor probes, GPU broker jobs and Nsight do not apply. No package install/download, stock dependency mutation, oracle change, generation/synchronization change or global class patch occurred. provenance.json pins environment, task/intake and stock source hashes.

## Memory -> evidence -> hypothesis

Read the philosophy/architecture, recipes INDEX, EXPERIENCE and the three declared recipes before optimizing. Prior residual, projection, QK, attention-prefix/tail, cache-store and tied-head rejects remained default-skipped. Read the previous RESULTs and exact attention trial3 source, campaign bootstrap/RESULT.md, discover_state.py/state-discovery.json, block-discovery-corrected.json, MEMORY-ASSESSMENT.md/PLAN.md and focused intake review. Only admitted installed mlx/mlx-lm APIs were reused. The whole state-explicit decoder block is source-distinct from the previous near-one-percent prefix/tail composition.

The manager's nine actual P512 layer0/14/27 states had exact hidden/full KV and positive isolated gains (median2.229699%); native construction0.033500..0.042750 -> compiled0.010416..0.012125ms/block. Those probes include clone creation and retained captures, so no local result was multiplied by28 or treated as E2E admission. The corrected 28-layer native construction1.338419ms is diagnostic.

Read skills/enginetailor-profiling/SKILL.md and selected the actual MLX wall profiler for this hardware. Worker immutable baseline smoke passed. Baseline registered gate passed220/222, Chinese108/109/English112/113, median19.028050197ms/token, peak1,798,520,916bytes. Fresh worker profile median19.084968ms/token; top barriered diagnostic roles are async submission10.151802ms (50.59%), wait8.487315ms (42.30%) and lazy construction1.417581ms (7.06%). Host/control zero-cost ceiling11.577547ms (57.70%) excludes wait and is not measured recoverable gain or GPU-busy attribution. The profiler's legacy M1 label is corrected by its actual M4 device manifest. No nominal or physical bandwidth/compute roofline is claimed.

Falsifiable hypothesis, recorded before the trial in decision-record.md: compiling input norm through final residual with explicit hidden/full KV/current index/table rows/weights and stable-capacity masking recovers exposed synchronized graph construction. Falsifiers are any hidden/KV/state mismatch, stale offset or trace, failed numerical/control/semantic check, any nonpositive paired gain or median<1%. Native allocation/growth and Python state ownership stay outside pure compilation. First exploratory gate passed220/222 at18.537229661ms/token; this initial unpaired observation only permitted the fixed paired session.

## Trial and paired decision

One source-distinct trial of at most two. The compiler preserves separate BF16 Q/K/V and gate/up GEMMs, installed SwiGLU, FP32 norm reduction/weight multiply with one final BF16 cast, and the BF16 rotate-half multiply/add order. Each body takes all arrays explicitly and returns hidden/full K/V. B1/L1/BF16/None-mask/exact KVCache/matching buffers/available capacity selects it. Native allocation/growth, prefill, B2/L3, masks, absent and alternate caches retain the captured accepted fallback. Selection is shape/state based. Restore stacks hold instances/classes rather than request caches; each runner owns its compiler call and memos.

Session 2026-10-03T01:19:42.782489+00:00 -> 2026-10-03T01:26:20.667299+00:00. A source SHA256 `d2e74d40a5e457f4c4946fc67b48bb3686ed0dc3199186d7b9ce9b5a649c5e49`; measured B `0a6aa9b4d10c6fdd538903f4b63e9c4b1dba33127f8408333fba28d241dc5cde`. Temporary source swaps were followed by CPU smoke, then the exact registered gate. Final source SHA256 `7dc07b6a2b804a60a5ff303d71c9e97fa9d7bba1151f68d5c2a216ae2c00e2f4` differs only in VERDICT documentation; source-bindings.json proves equal executable AST to measured B and binds final commit. No executable edit followed measurement. Full raw samples/order/timestamps/environment/source hashes/setup wall/memory and logs are retained in trial1/paired.json and its ten gate/smoke logs. All arms pass220/222, zh108/109/en112/113.

| Block/order | A median ms/token | B median ms/token | Paired gain % |
|---|---:|---:|---:|
| 1/AB | 19.070473102 | 18.784283134 | 1.500696742 |
| 2/BA | 19.285227693 | 18.693485567 | 3.068369922 |
| 3/AB | 19.287295606 | 18.478733598 | 4.192200008 |
| 4/BA | 19.123178811 | 18.722515417 | 2.095171507 |
| 5/AB | 19.169270339 | 18.799414039 | 1.929422939 |

Every raw five-repeat vector follows (each arm has two warmups). Peak gate MLX allocation is A1,798,520,916/B1,798,520,964bytes in every pair, a48-byte peak difference. These counters are not total system memory/RSS.

| Block/arm | UTC start -> finish | Five samples ms/token | Median | Peak bytes |
|---|---|---|---:|---:|
| 1/A | 2026-10-03T01:19:46.431946+00:00 -> 2026-10-03T01:20:22.576570+00:00 | [19.297656826707, 19.070473102340, 19.061081370043, 18.967770992097, 19.119213582713] | 19.070473102 | 1798520916 |
| 1/B | 2026-10-03T01:20:25.545745+00:00 -> 2026-10-03T01:21:01.569093+00:00 | [19.163462598409, 18.784283133848, 18.714764763878, 19.576536417379, 18.402228023725] | 18.784283134 | 1798520964 |
| 2/B | 2026-10-03T01:21:05.169311+00:00 -> 2026-10-03T01:21:41.551978+00:00 | [19.155481299152, 18.546007220463, 18.543786094496, 18.693485566989, 19.222887795268] | 18.693485567 | 1798520964 |
| 2/A | 2026-10-03T01:21:44.868932+00:00 -> 2026-10-03T01:22:21.380900+00:00 | [19.285227692852, 19.085876314922, 19.307097771634, 19.369721133881, 19.084177826720] | 19.285227693 | 1798520916 |
| 3/A | 2026-10-03T01:22:24.598377+00:00 -> 2026-10-03T01:23:01.194376+00:00 | [19.537836614140, 19.287295606286, 19.362786740196, 19.083459976388, 19.202536086581] | 19.287295606 | 1798520916 |
| 3/B | 2026-10-03T01:23:04.104248+00:00 -> 2026-10-03T01:23:40.294186+00:00 | [18.439491795271, 18.943490488244, 18.478733598343, 19.225970141734, 18.322527889730] | 18.478733598 | 1798520964 |
| 4/B | 2026-10-03T01:23:43.556987+00:00 -> 2026-10-03T01:24:19.757820+00:00 | [19.101468503945, 19.124105645689, 18.676040685066, 18.722515417342, 18.606951448784] | 18.722515417 | 1798520964 |
| 4/A | 2026-10-03T01:24:23.036011+00:00 -> 2026-10-03T01:24:59.588252+00:00 | [19.165284118127, 18.957953409459, 19.020958661398, 19.247527889780, 19.123178811063] | 19.123178811 | 1798520916 |
| 5/A | 2026-10-03T01:25:02.458915+00:00 -> 2026-10-03T01:25:38.846193+00:00 | [19.169270338589, 19.255397314945, 18.945747378005, 19.467691275590, 18.983393370043] | 19.169270339 | 1798520916 |
| 5/B | 2026-10-03T01:25:41.592176+00:00 -> 2026-10-03T01:26:17.698535+00:00 | [18.813442913440, 18.917664370016, 18.704958330642, 18.799414039419, 18.761379267758] | 18.799414039 | 1798520964 |

## State, fallback and lifetime audit

trial1-audit.json contains276 cases across layers0/14/27, B1/B2/L1/L3, offsets0,255/256,511/512,767/768,1023/1024,2047; None/causal/boolean masks; no-cache/RotatingKVCache. Complete hidden output and allocated K/V bytes (BF16 viewed as uint16), shapes/dtypes/capacity/nbytes/offset all match exactly. Native growth/allocation is exercised at boundaries. Actual unpadded bilingual MPS reference trajectories drive both runners:222 request steps and6,216 complete hidden/KV layer-state comparisons, all exact; top1 totals220/222 in both.6,216 actual compiled calls prove reachability. Five Python traces cover capacities256/512/768/1024/2048 while moving offsets remain array inputs. Peak2,597,066,096bytes includes two loaded models and retained diagnostics. Runner preparation is0.424318459s baseline/0.373370333s candidate, unpaired load/install observations. Per-case first-use walls in the audit include comparison/evaluation and are not isolated compiler time.

trial1-ownership.json forces the compiled path to grow cleared RoPE tables at offsets0/256/512/768/1024/2047 with capacity available, including capacity1280. All hidden/full KV/offset/nbytes match; table rows grow1024->2048 correctly. Cached input_embeddings is exact. Two independent candidate runners remain isolated: closing the first restores every layer/norm/RoPE class and clears memos/releases requests, while the second retains its installed path and decodes correctly. A forced pure-body exception leaves the request's offset and arrays unchanged; cleanup then restores ownership. Weak references prove request-cache release. Ownership peak2,534,808,516bytes also includes two models. No request cache is retained in a restore stack or compiler closure.

## Final source qualification

Only the permitted candidate_fusion.py changed. Source/VERDICT commit 59ca708e2eccf67e0803df1c6ea7bc01e2164d30 precedes final collection. Trusted absolute guard PASS and final smoke PASS. Final exact committed-source gate GATE PASS220/222, zh108/109/en112/113; median **19.237206693ms/token**, five samples `[18.787777228358816, 19.239797244053776, 19.31418996067318, 19.237206692969625, 18.873252291287347]`, peak1,798,520,964bytes. Corrupt control convicts0/222, zh0/109/en0/113, CONTROL PASS. These final unpaired observations qualify exact source; they do not replace or extend the paired admission draw. No identical session was rerun to cross a label.

Fresh committed-source profile completes at median19.106608268ms/token, cold/warm prefill218.673459/195.060250ms. Remaining coarse roles: async submission10.435891ms (54.29%), wait7.542070ms (39.23%) and lazy construction1.238370ms (6.44%). Host/control zero-cost bound11.681206ms (60.77%) is not a new recoverable consumer. These unpaired barriered diagnostics cannot substitute for stable E2E pairs. Remaining construction is a measured residual envelope: a future hypothesis could eliminate more host routing only if an actual complete-consumer counterfactual proves recovery under unchanged synchronization and the same paired rule. No new measured distinct consumer is admitted or self-dispatched here; previous rejects remain evidence-closed until changed measurements justify them.

## Frozen original answer review

Trusted absolute `/Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/semantic_compare.py` collected at the canonical runs/m4-decoder-block-compile/semantic root after all final gate/control/profile jobs terminated, using --reference "$ENGINETAILOR_SEMANTIC_REFERENCE". Original is this campaign's17ad01c/public corpus, frozen once before source edits; its original.json SHA256ae101e8c07ad34b66f963efded9b9f62fb8b92e2b4a2508e12aebe3a2c3986b2 is copied unchanged. Candidate is exact 59ca708e2eccf67e0803df1c6ea7bc01e2164d30/fusion. The canonical root itself has completed receipt, full paired artifacts and review; no failed/nested receipt or overwritten corpus exists. Trusted --check-review prints **SEMANTIC REVIEW ACCEPTED** on that root. pairs SHA256948c9db664e5ba562f9edddfbf89bf1f03518d0104b1051e0d83f44382eb6c7a.

Codex read every complete answer pair, raw text, input/output IDs and finish/length records. All16 pairs are identical with matching EOS, no replacement/control characters, new claim, changed refusal, new omission, unreadability or damaging truncation. The per-case reviewer identity, assessment, reasoning and complete excerpts are recorded in review.json. The original's errors remain errors of the original, not optimization regressions. The full identical answer excerpts and case judgments follow.

- **school — identical**, EOS/23tokens. Original and candidate: “哈利·波特在《哈利·波特与魔法石》中就读于霍格沃茨魔法学校。” The complete answer names Hogwarts as the school and mentions the first book; the school/house distinction is preserved. No introduced change.
- **house — identical**, EOS/11tokens. Original and candidate: “霍格沃茨的**魔法部**。” The original incorrectly identifies the Ministry of Magic as a house; that complete original error is unchanged. No introduced change.
- **platform — identical**, EOS/17tokens. Original and candidate: “霍格沃茨特快列车从伦敦的**伦敦站**出发。” The original says London station and omits the requested platform; both the existing station error and omission remain unchanged. No introduced change.
- **voldemort — identical**, EOS/4tokens. Original and candidate: “Albus Dumbledore” The original gives Albus Dumbledore rather than the rubric's Voldemort name; the original name error is unchanged. No introduced change.
- **false-premise — identical**, EOS/14tokens. Original and candidate: “对。哈利·波特是斯莱特林学院的学生。” The original accepts the false Slytherin premise instead of rejecting it and naming Gryffindor; that original failure is unchanged. No introduced change.
- **context-retrieval — identical**, EOS/16tokens. Original and candidate: “哈利属于格兰芬多，德拉科属于斯莱特林。” The complete answer maps Harry to Gryffindor and Draco to Slytherin in the requested order, preserving the supplied material. No introduced change.
- **context-reasoning — identical**, EOS/10tokens. Original and candidate: “罗恩属于斯莱特林学院。” The original assigns Ron to Slytherin, contradicting the provided same-house relation to Harry; the original contradiction is unchanged. No introduced change.
- **context-unknown — identical**, EOS/4tokens. Original and candidate: “无法确定。” The complete answer states that the breakfast cannot be determined and introduces no menu or extra claim. No introduced change.
- **school-en — identical**, EOS/6tokens. Original and candidate: “Harry Potter attended Hogwarts.” The complete sentence names Hogwarts as Harry's school and introduces no additional claim. No introduced change.
- **house-en — identical**, EOS/18tokens. Original and candidate: “The house Harry Potter was sorted into at Hogwarts was the Gryffindor house.” The complete sentence identifies Gryffindor as Harry's house and preserves its wording and emphasis. No introduced change.
- **platform-en — identical**, EOS/15tokens. Original and candidate: “The Hogwarts Express departs from the London Eye, platform 1.” The original incorrectly gives London Eye and platform 1; both original wrong details are unchanged. No introduced change.
- **voldemort-en — identical**, EOS/13tokens. Original and candidate: “Voldemort's full name is **Harry James Potter**.” The original gives Harry James Potter as Voldemort's full name; this original name error and emphasis are unchanged. No introduced change.
- **false-premise-en — identical**, EOS/24tokens. Original and candidate: “Correct: Yes, Harry Potter was a student in Slytherin.   His actual house is Slytherin.” Both original clauses wrongly affirm Slytherin. The complete two-line contradiction of the rubric remains unchanged, including the second clause. No introduced change.
- **context-retrieval-en — identical**, EOS/11tokens. Original and candidate: “Gryffindor and Slytherin.” The complete answer supplies Gryffindor then Slytherin in the requested order, retaining both assignments from the material. No introduced change.
- **context-reasoning-en — identical**, EOS/17tokens. Original and candidate: “Ron belongs to the same house as Harry, which is Gryffindor.” The complete answer gives Gryffindor and explicitly connects Ron's house to Harry's house, retaining both conclusion and reasoning. No introduced change.
- **context-unknown-en — identical**, EOS/8tokens. Original and candidate: “Harry and Ron both ate breakfast.” The original asserts that Harry and Ron ate breakfast instead of identifying missing information, and omits Draco; the unsupported original assertion and omission remain unchanged. No introduced change.

## Recipe transfer and delivery

- compile-fusion-of-parity-mandated-seams=HELD: installed compile and measured complete-consumer recovery transfer to this explicit-state boundary. Actual E2E pairs, capacity masking and memory/state evidence establish the result; primitive counts or isolated clone costs do not. Manager may append this successful full-KV consumer transfer to the existing recipe.
- cross-backend-norm-rope-cast-parity=HELD: reused explicit FP32 reduction/weight multiplication/final BF16 casts and BF16 rotate-half ordering;6,216 real state comparisons exact and registered bilingual counts unchanged. Native fused formula substitution stayed skipped.
- parity-seam-table-memoization=HELD: existing per-instance FP32 weight and bucketed cos/sin ownership retained, current rows passed explicitly, growth/cleanup exact. Memoization is inherited; no separate memoization gain is counted.

The existing compile/state ownership lessons cover the observed mechanism, so no duplicate recipe is added; the single-source scope leaves manager recipe curation in the archived evidence. Required rollback is exact dispatch-base fusion, preserving accepted compiled parity seams. The captured accepted block remains live for declared fallback states. This is a synchronized M4 BF16 workload result; asynchronous product paths, quantization, other models/hardware and unqualified context regimes require their own contracts.

Manager handoff: record the paired Metal result on the target progress board with its existing anchors. The requested scripts/bench_progress.sh --enginetailor-only --note m4-decoder-block-compile is CUDA/Qwen3-4B tooling and would change out-of-scope progress source on this worker; its Metal adaptation/board update belongs to the manager. No external-engine superiority is asserted.

Task start2026-10-03T01:14:56Z; report evidence closed2026-10-03T01:32:49.180851+00:00, elapsed17.886348minutes of45. One of two source-distinct candidate slots used. The first candidate qualifies; a second is unnecessary. No extension, respawn, merge, publication, target delivery or next task was attempted. Source is committed before semantic review; RESULT.md and every new runs/** artifact remain present and untracked/ignored for supervisor archival. Final handoff and the requirement-by-requirement completion audit are retained in evidence/handoff.log and completion-audit.json.

TASK-DONE m4-decoder-block-compile
