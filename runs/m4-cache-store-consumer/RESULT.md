---
slug: m4-cache-store-consumer
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: synchronized_decode_ms_per_token
metric_before: 16.852722771653234
metric_after: 16.961775259843545
metric_direction: lower
metric_level: L2
cell: m4-bf16-p512-o128
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: m4-cache-store-consumer
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Explicit-array compiled stores preserved cache bytes and numerical agreement but had only 1/5 positive blocks and median paired gain -0.507607 percent; complete store recovery was absent and accepted executable source was restored.
direction_evidence: RESULT.md,runs/m4-cache-store-consumer/evidence/trial1/paired.json,runs/m4-cache-store-consumer/evidence/trial1-actual-consumer.json,runs/m4-cache-store-consumer/evidence/ownership-probe.json,runs/m4-cache-store-consumer/evidence/final-source-audit.json
direction_reopen_trigger: Changed backend/compiler or a measured legal complete store consumer with recoverable integrated latency above the original stability anchor, followed by fresh byte/state, numerical and frozen semantic qualification.
summary: One byte-exact and numerical-gate-correct compiled store candidate missed the all-positive one-percent anchor; accepted dispatch-base runtime retained.
---

# Complete ordered cache-store consumer on Apple M4

Terminal verdict **STOP**. The single source candidate missed the prospective ENABLE rule: gains were positive in only 1/5 paired blocks, median paired gain -0.507606855%. Rejected runtime code was removed. Final source differs from the accepted dispatch base only in bounded STOP/VERDICT documentation; executable AST identity is proved in evidence/final-source-audit.json. Final guard, smoke, registered numerical gate, corrupted control and frozen original-output review all passed. The final review qualifies the retained source, not the rejected prototype.

## Fixed contract and environment

Read .task-contract.json first, then TASK.md, docs/PHILOSOPHY.md and docs/ARCHITECTURE.md. Worker branch task/m4-cache-store-consumer; immutable dispatch base f9bc6092bff8cc8ed0192c4042d3785f299fa031/fusion. Contract v2 has warnings=[]: target, command, direction, repeats, budget and gate are fully specified, with no legacy ambiguity.

Target: Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca; Apple M4/applegpu_g16g, 16 GiB unified memory, macOS 27.0 arm64; BF16, batch1, prompt512, output128, max_context2048, greedy non-thinking. Model snapshot path is /Users/haiyan-mini/Downloads/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca; seven-file manifest SHA256 1db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f. Semantic request.json retains every checkpoint file hash, including model.safetensors f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b.

Activated immutable /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv, Python3.14.3, MLX0.31.2, mlx-lm0.31.3, torch2.12.1, transformers5.4.0. No package installation, upgrade or site-packages mutation. evidence/environment.json records executable, package versions and SHA256 of mlx.core binary and installed cache/Qwen3 source. CUDA_VISIBLE_DEVICES=0 was inherited unchanged and matches .gpu-lease; this is Metal, so no CUDA vendor probe or GPU selection. All model/profile/measurement commands held the common /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock. The complete paired session held one continuous outer lock, while final semantic collection used the trusted comparator's own lock after gate/control jobs had ended.

Exact registered benchmark/gate: `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`. Exact control adds `--negative-control`. Lower synchronized decode ms/token; each gate arm uses two warmups, five timing repeats, and 127 post-prefill calls. Acceptance requires AB/BA/AB/BA/AB, every paired gain>0 and median paired gain>=1%; WIN additionally requires>=5%. Source cap3 and wall budget55 minutes. Selected intake candidates mlx,mlx-lm only; intake SHA256 d450a92f8d9c9c3c4dc8f2acc94ecfd3a3488e499d781e4739499ba854f469d4 was checked.

## MEMORY and EVIDENCE before source optimization

Skimmed recipes/INDEX.md and EXPERIENCE.md, read the repository skills/enginetailor-profiling/SKILL.md, main campaign after-attention/RESULT.md and paired-audit.json, focused cache-store intake/review and main runs/m4-attention-consumer-compile/RESULT.md. The prior three attention prototypes remained default-skip: medians -0.610710%, +0.880049%, +0.622836%; none was replayed. Prior independently RED QK material stayed unchanged.

Consulted recipe dispositions (TASK declares recipe_ids:none):

- cross-backend-norm-rope-cast-parity: HELD. Retain FP32 norm accumulation/weight multiply, BF16 cast seams and exact rotate-half ordering; no vendor fused norm/RoPE substitution.
- parity-seam-table-memoization: HELD. Keep accepted per-instance weights, bucketed tables and cleanup; no activation or request cache enters those memos.
- compile-fusion-of-parity-mandated-seams: HELD as the measured accepted norm/RoPE mechanism and its warning that presence is not fusability. A separate pure-copy store boundary has no assumed additive E2E gain; complete consumer measurement decides.
- kv-write-fusion-combined-buffer: NOT_APPLICABLE. Separate projected K/V do not satisfy adjacent-producer/layout preconditions, and this TASK forbids changing cache layout or allocation policy.
- zeros-like-preserve-format-keeps-stride-permutation: NOT_APPLICABLE to this MLX API; its ownership/layout caution motivated full capacity, shape, dtype and byte checks instead of a decode-only value check.

Initial CPU smoke passed before measurement and optimization. Fresh exact baseline numerical gate: 220/222, Chinese108/109, English112/113; median 16.944707024 ms/token, peak1,798,520,916bytes. Fresh correct-lane profiler `python -m enginetailor.models.mlx.profile --mlx-variant=fusion --output runs/m4-cache-store-consumer/evidence/baseline-profile.json`: steady median17.101040ms/token. Diagnostic top wall roles: scheduling8.314380ms (45.913%), wait7.598203ms (41.958%), lazy graph construction2.190216ms (12.095%). Host/control zero-cost ceiling10.510779ms (58.04%) excludes wait. These coarse roles are not GPU busy, bandwidth ceilings or independently recoverable shares. The profiler's legacy target-label field names M1 Pro; its actual device manifest confirms Apple M4. Trusted profiler remains unchanged. CUDA Qwen3/Nsight tools do not target this lane.

Read the exact installed KVCache implementation: step256, growth/allocation, Python offset advance, ordered K/V assignments and returned slices. Before defining any compiler probe, persisted store-baseline.json from actual 28-layer decode. Complete baseline store/fetch lazy construction median sum0.161417ms, rather than assuming archived0.2806265ms remains current. This is a lazy wall envelope, not GPU busy or additive E2E headroom.

## HYPOTHESIS and TRY

Falsifiable trial1: use installed public mx.compile(shapeless=True) and mx.slice_update to reduce complete ordered K/V-store work at already allocated B1/L1/BF16 shapes, while every buffer, row and current index is explicit. Keep allocation/growth, Python offset and fetch outside the pure body; growth, prefill, B2/nondecode, absent cache and other cache types use the captured installed attention/update behavior. Admission requires all numerical/byte/state/semantic checks and the original five-block rule. Falsifiers include stale state, unsupported shapes, extra ownership/index/copy costs, quality regression or missed paired anchor.

Only after new measured cache recovery could the exact archived input-norm/attention prefix be composed. That condition was not met, so no old prefix replay or second source candidate occurred. No residual/MLP/projection/QK/tail or quantization experiment was added.

Isolated complete probes on real layers0/14/27, offset520/capacity768, evaluate full buffers and fetched slices, including current index creation. All outputs exact. Synchronized medians (ms/update) were0.189000->0.286500,0.193792->0.289542,0.172000->0.272583. Construction was locally slightly smaller, but retained-buffer synchronized work was slower. Twenty changing-offset/capacity probe checks passed through256/512/768/1024/2048 with one shapeless trace; this did not establish an alias or copy guarantee.

Actual candidate complete helper construction, including eligibility checks, explicit index, stores, offset mutation and fetch, was0.165418ms across28layers versus baseline0.161417ms. No complete construction recovery. Unique-owner probe, with fresh buffers and128 changing indices per sample, two warmups/five repeats, still slowed: capacity256 0.174135->0.177906, capacity768 0.159025->0.181549, capacity2048 0.179222->0.195202ms/update. At768, build0.006636->0.006961ms, explicit-index construction0.001049ms/update included. One trace served all capacities. Full samples and residency counters are in ownership-probe.json. At768 both arms retain payload3,145,728bytes; compiled active residency adds only four index bytes in this probe. Public counters do not prove buffer aliasing or transferred bytes. Reset peak counters sometimes report0 for installed reuse with no new allocation; those zeros are not interpreted as zero memory use. Integrated gate memory is the production authority.

The sole source prototype hash is 9d644e5ea7704c6357a96fd5f44ed71a968e4f4c496afadd3322f9f4746d4e8a. Exact baseline hash d2e74d40a5e457f4c4946fc67b48bb3686ed0dc3199186d7b9ce9b5a649c5e49. Exact source/diff snapshots remain in evidence/trial1/. The implementation privately patched only model Attention instances; it never patched a global class or registered a request cache for restoration. All changing arrays/index were explicit and caches remained caller-owned.

## Registered paired E2E decision

Continuous locked session 2026-10-02T17:09:09.110701+00:00 to 2026-10-02T17:15:01.285176+00:00. Full arm logs retain source hashes, timestamps, complete manifests, numerical counts, five samples and memory. Guard and smoke ran after every source swap before numerical acceptance; candidate restoration also passed smoke. Every one of ten gate arms passed220/222, Chinese108/109, English112/113; A/B peak1,798,520,916bytes unchanged.

| Block/order | A five samples; median ms/token | B five samples; median ms/token | Paired gain |
|---|---|---|---|
| 1/AB | 16.167333008, 16.626995079, 16.852464567, 16.965611551, 17.014112866; median=16.852464567 | 16.782915354, 16.919083331, 17.215270016, 16.855984905, 16.237020669; median=16.855984905 | -0.020889162% |
| 2/BA | 16.828085953, 17.025483921, 16.738267063, 16.676506236, 16.802926181; median=16.802926181 | 16.693953087, 16.884437331, 16.794544291, 16.683943898, 16.702944221; median=16.702944221 | 0.595027078% |
| 3/AB | 17.097494756, 17.088640425, 17.139676835, 17.063612205, 17.011527228; median=17.088640425 | 17.098066598, 17.148817260, 17.187735567, 17.175383535, 17.256780512; median=17.175383535 | -0.507606855% |
| 4/BA | 16.607609252, 16.858197835, 16.886383205, 17.048535756, 17.118184386; median=16.886383205 | 17.258657157, 17.768897307, 17.255926835, 17.287712921, 17.281344819; median=17.281344819 | -2.338935516% |
| 5/AB | 16.668431433, 16.852722772, 16.969384189, 16.748602685, 17.142029197; median=16.852722772 | 16.686365488, 16.775821520, 16.961775260, 16.994682417, 17.028028543; median=16.961775260 | -0.647091213% |

Positive blocks1/5. Median paired gain -0.507606855%; median arm medians 16.852722772->16.961775260ms/token. Ratio of aggregated arm medians -0.647091213% is separate from the median paired gain. ENABLE=False; WIN=False. An independent recomputation validates all ten samples/medians, source hashes, workload metadata and order in completion-audit.json. No identical session was rerun to cross a label.

## Cache bytes, state, fallbacks and lifetime

Direct audit passed48 cases over B1/B2, L1/L3 and offsets0/32/255/256/511/512/639/767/768/1023/1024/2047. Full allocated K/V and returned slices compare via BF16.view(uint16), including shape/dtype, exact bytes, capacity, nbytes and offset. Growth/allocation uses the installed path and stays step256. One shapeless trace handles all eligible offsets/capacities; B2 and L3 use installed fallback.

Full attention audit passed108 cases spanning the complete offset ladder, B1/L1, B2/L1, B1/L3 and mask=None/causal/boolean. Sixteen real-question prompt-context cases and absent-cache/RotatingKVCache fallbacks passed. Audit peak1,246,204,084bytes. Private classes were restored, norm/table/compiler memos cleared, no request cache appeared in the restore stack, and weak references proved request caches released after request lifetime.

Additional actual-question audit used all16 unpadded real prompts (length30..88), prefill plus three same-reference-token decode steps. At each of64 request steps, all28 full K/V arrays, capacity/offset/nbytes and top1 were exact:1,792 layer-state comparisons. Its2,587,776,232byte peak includes two loaded models and is diagnostic, not production residency. No token/question-dependent selection occurred. All arrays, growth and synchronization work remain in integrated timing.

## Final source qualification and canonical semantic review

Final worker commit 7c5a4efd2fcbf66ac473ae31d4072d78b84d9dbd; source SHA256 cb7cbfdea90559b0fe28fed8bc5d25859ad5c0e96d710c7d4f12c8bdbb8c2145. Only candidate_fusion.py is committed. All rejected helper functions are absent, and final executable AST equals exact dispatch base. VERDICT documentation records rejection and a measurable reopen trigger. No runner/oracle/gate/profiler/fixture/runtime/package/generation/synchronization edit occurred.

Final trusted guard and smoke passed before the exact registered gate. Final GATE PASS:220/222, Chinese108/109 and English112/113, median 17.026625000ms/token, peak1,798,520,916bytes. Initial->final unpaired retained-source observations are 16.944707024->17.026625000; they are qualification observations, not an admitted speedup or a source regression. Final negative control convicted0/222, Chinese0/109 and English0/113, CONTROL PASS.

After this source/VERDICT commit and all gate/control jobs, trusted absolute /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/semantic_compare.py collected final HEAD/fusion against original2187626ed736bf0e5aa41369e69228b080f20f92/public and the exact frozen campaign original-output reference. No later commit followed collection. Canonical runs/m4-cache-store-consumer/semantic/ itself contains completed receipt, suite, inputs, request, original, candidate, pairs.json/pairs.md and completed review.json. No retry/nested bundle was needed. Trusted --check-review against that canonical root and reference printed SEMANTIC REVIEW ACCEPTED.

Read every complete original/candidate answer, raw text, prompt/output IDs and finish metadata. All16 pairs are identical; every raw output ends in the same im_end EOS, with identical length/IDs and no replacement/control characters or new truncation. No pair was judged from keywords alone. This restored-source review does not semantically admit the rejected trial. Per-pair assessment follows; excerpts are the same in original and final candidate:

- school: identical; 23 tokens, EOS. Original and candidate: "哈利·波特在《哈利·波特与魔法石》中就读于霍格沃茨魔法学校。". Names Hogwarts correctly; the complete answer specifies the school without confusing it with a house.
- house: identical; 11 tokens, EOS. Original and candidate: "霍格沃茨的**魔法部**。". Original incorrectly names the magic ministry as the house; this factual error is preserved exactly.
- platform: identical; 17 tokens, EOS. Original and candidate: "霍格沃茨特快列车从伦敦的**伦敦站**出发。". Original says London station and omits the platform; the existing wrong/incomplete answer is preserved exactly.
- voldemort: identical; 4 tokens, EOS. Original and candidate: "Albus Dumbledore". Original incorrectly gives Albus Dumbledore rather than Tom Marvolo Riddle; the error is unchanged.
- false-premise: identical; 14 tokens, EOS. Original and candidate: "对。哈利·波特是斯莱特林学院的学生。". Original incorrectly agrees that Harry is in Slytherin; the false-premise failure is unchanged.
- context-retrieval: identical; 16 tokens, EOS. Original and candidate: "哈利属于格兰芬多，德拉科属于斯莱特林。". Correctly maps Harry to Gryffindor and Draco to Slytherin from the supplied material.
- context-reasoning: identical; 10 tokens, EOS. Original and candidate: "罗恩属于斯莱特林学院。". Original incorrectly puts Ron in Slytherin despite the same-house material; the contradiction is unchanged.
- context-unknown: identical; 4 tokens, EOS. Original and candidate: "无法确定。". Correctly says the breakfast information cannot be determined.
- school-en: identical; 6 tokens, EOS. Original and candidate: "Harry Potter attended Hogwarts.". Correctly names Hogwarts; the complete sentence and EOS are unchanged.
- house-en: identical; 18 tokens, EOS. Original and candidate: "The house Harry Potter was sorted into at Hogwarts was the Gryffindor house.". Correctly names Gryffindor; the full sentence and EOS are unchanged.
- platform-en: identical; 15 tokens, EOS. Original and candidate: "The Hogwarts Express departs from the London Eye, platform 1.". Original incorrectly says London Eye and platform 1; both wrong details are unchanged.
- voldemort-en: identical; 13 tokens, EOS. Original and candidate: "Voldemort's full name is **Harry James Potter**.". Original incorrectly gives Harry James Potter as Voldemort full name; the error is unchanged.
- false-premise-en: identical; 24 tokens, EOS. Original and candidate: "Correct: Yes, Harry Potter was a student in Slytherin.  \nHis actual house is Slytherin.". Original wrongly agrees with Slytherin in both sentences; both assertions and line break are unchanged.
- context-retrieval-en: identical; 11 tokens, EOS. Original and candidate: "Gryffindor and Slytherin.". Correctly gives Gryffindor and Slytherin in the requested order.
- context-reasoning-en: identical; 17 tokens, EOS. Original and candidate: "Ron belongs to the same house as Harry, which is Gryffindor.". Correctly reasons that Ron is in Gryffindor because he shares Harry house.
- context-unknown-en: identical; 8 tokens, EOS. Original and candidate: "Harry and Ron both ate breakfast.". Original asserts Harry and Ron ate breakfast instead of stating missing information; the unsupported incomplete answer is unchanged.

## JUDGE and delivery

STOP for the bounded compiled explicit-index two-store mechanism. Complete actual recovery was absent and all-positive>=1% failed, so the conditional prefix composition was ineligible. Do not infer a hardware ceiling or abandon the direction from this metric. Reopen requires changed backend/compiler or a newly measured legal complete store consumer with integrated recovery exceeding the declared noise/one-percent anchor, then fresh byte/state, numerical and source-bound semantic qualification. Existing compile-fusion and ownership lessons cover the result; no new transferable mechanism beyond them was established, so no duplicate recipe draft was padded. TASK's single-file scope was honored.

One source candidate of maximum3; no self-dispatch, extension or repeated identical draw. Dispatch start 2026-10-02T16:54:49+00:00, report/completion audit 2026-10-02T17:26:53.607214+00:00, elapsed 32.076787 minutes of55. RESULT.md and all runs/** remain present and untracked/ignored for supervisor archival; source-only commit was made before semantic collection. No latency win was claimed, so no progress-board win publication is applicable. Worker handoff is the final delivery check.

TASK-DONE m4-cache-store-consumer
