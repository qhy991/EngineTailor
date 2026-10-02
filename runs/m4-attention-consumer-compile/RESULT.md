---
slug: m4-attention-consumer-compile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: synchronized_decode_ms_per_token
metric_before: 16.820326440898413
metric_after: 16.716311677204587
metric_direction: lower
metric_level: L2
cell: m4-bf16-p512-o128
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: m4-attention-consumer-compile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Three numerical-gate-correct attention consumer candidates missed the one-percent median paired anchor; final composition had 5/5 positive gains and median0.622836 percent; accepted dispatch-base runtime restored.
direction_evidence: RESULT.md,runs/m4-attention-consumer-compile/evidence/attention-consumers.json,runs/m4-attention-consumer-compile/evidence/trial1/paired.json,runs/m4-attention-consumer-compile/evidence/trial2/paired.json,runs/m4-attention-consumer-compile/evidence/final-decision.json
direction_reopen_trigger: Changed compiler or measured integrated consumer recovery that exceeds the one-percent stability anchor; rerun numerical and frozen semantic gates.
summary: Three numerical-gate-correct attention consumer candidates missed the one-percent median paired anchor; final composition had 5/5 positive gains and median0.622836 percent; accepted dispatch-base runtime restored.
---

# Attention consumer compilation on Apple M4

Terminal worker verdict: **STOP**. Three numerical-gate-correct attention consumer candidates missed the one-percent median paired anchor; final composition had 5/5 positive gains and median0.622836 percent; accepted dispatch-base runtime restored.

The fixed target is Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca, Apple M4/16 GiB unified memory, official BF16, MLX 0.31.2 and mlx-lm 0.31.3. The registered command is `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`; the lower-is-better metric is synchronized decode ms/token on B1/P512/O128/context2048. Every arm has two warmups, five repeats and 127 post-prefill decode calls. No contract warnings or missing metric fields occurred.

The immutable dispatch base is f9bc6092bff8cc8ed0192c4042d3785f299fa031/fusion. Runner, oracle, gate, runtime, packages, masks/cache policy, precision, generation and synchronization were fixed. The pinned portable venv was consumed without installation or mutation. CUDA_VISIBLE_DEVICES=0 matches the dispatch lease; this is Metal work, and no CUDA vendor probe or GPU selection was performed. Every model command used the shared Metal lock; each complete paired session retained one continuous lock.

## Memory and evidence

Read recipes/INDEX.md and EXPERIENCE.md, the repository profiling skill, main-campaign after-QK report, replan/frontier and focused intake. The prior QK worker was independently RED for canonical semantic delivery and supplied no admitted source. Its primitive cut was not a performance qualification. All nine prior implementations remained default-skip; no hash was replayed.

Consulted recipe outcomes (TASK declares recipe_ids:none):

- cross-backend-norm-rope-cast-parity: HELD. Keep FP32 norm accumulation/weight multiplication, BF16 projection/norm/rotation boundaries and exact rotation order; never substitute stock fused norm/RoPE.
- parity-seam-table-memoization: HELD. Keep the accepted per-instance weight/table owner and growth; pass current table rows explicitly. Both prototype audits cross 1023/1024 and reach 2047.
- compile-fusion-of-parity-mandated-seams: HELD. Reuse installed compilation, specialize fixed B1/L1 inputs, measure memory, and judge full paired E2E rather than primitive or isolated reductions. Accepted compilation gain is already in the baseline.
- qk-norm-rope-fusion-under-graph: NOT_APPLICABLE to its SGL/CUDA preconditions. Its caution that launch reductions may not move wall latency remains useful; no SGL dependency was added.

Fresh immutable-base gate passed 220/222 (Chinese108/109, English112/113), median17.050729008ms/token, peak1,798,520,916bytes. `enginetailor.models.mlx.profile --mlx-variant=fusion` is the available correct-lane wall profiler; Qwen3 CUDA tools and Nsight are not this target. Fresh profile steady median17.011751ms/token. Top coarse roles were scheduling8.082786ms/token (48.45%), wait7.380078 (44.24%), and graph construction1.216919 (7.29%). Host/control zero-cost ceiling9.302463ms/token (55.76%) excludes wait and is neither GPU busy nor recoverable attention time. Peak profile1,798,520,580bytes. The profiler legacy hardware-label field says M1 Pro, while its device manifest reports the actual M4; the trusted profiler was not edited.

Before source optimization, exact 28-layer diagnostic attention construction medians summed to prefix0.744144ms, ordered cache0.280627ms, tail0.082062ms; selected input norm0.080394ms. These Python/lazy wall envelopes are not additive GPU time or E2E recovery. `attention-baseline-consumers.json` was written before defining compiler probes.

Pure prefix compilation retained separate Q/K/V GEMMs and explicit weights, norm state and current table slices. On layers0/14/27, isolated decode construction fell from0.018552/0.015479/0.017708ms to0.006479/0.004979/0.006141ms. Corresponding synchronized prefix medians were0.406448->0.406120,0.388120->0.370948,0.399323->0.384214ms. Twelve initial prefix/tail comparisons and24 prefix offset/table comparisons were exact.

Tail-only was locally falsified as a useful independent candidate: its entire measured construction envelope0.082062ms is below1% of17ms even at zero cost; isolated decode synchronized medians worsened0.317912->0.318870,0.304917->0.308870,0.313313->0.314849ms. Shapeless tail reuse with mask=None passed24 context checks at33..2048, but21 changing boolean-mask cases failed with broadcast shapes frozen to context33. The first boolean shape in each layer passed. No unsupported boolean path was installed and no runtime shape mutation or dependency upgrade was attempted. Trial2 median gain0.880049% left a0.020215ms gap to1%; the tail construction envelope0.082062ms exceeded that gap, justifying a bounded composition probe without claiming additive recovery. Trial3 compiles only mask=None; changing array masks use the installed tail.

## Hypotheses and trials

Trial1 hypothesis: a full pure projection/norm/rotation prefix recovers exposed attention construction and yields every paired gain>0 with median>=1%. Trial2 hypothesis: including the measured selected input norm in the same pure prefix adds recoverable consumer work without moving BF16 boundaries or compiling residual/MLP/cache. Falsifiers were unsupported/stale shape state, any quality/semantic regression, or missed prospective paired rule. Trial3 hypothesis: adding the supported shapeless mask-free tail to trial2 recovers the remaining measured gap; explicit K/V, output weight, scale and mask are current inputs, and array masks retain the installed tail. No identical session was repeated to cross a label.

### Trial 1: attention prefix

Source SHA256 1b1436200b429d2d05061c2baeebb7d6cf2623f5081baab0c3ef52d89af00af6; exact baseline SHA256 d2e74d40a5e457f4c4946fc67b48bb3686ed0dc3199186d7b9ce9b5a649c5e49. Worker HEAD at measurement f9bc6092bff8cc8ed0192c4042d3785f299fa031; source artifacts and exact diff are preserved in evidence/trial1/. Session 2026-10-02T15:58:48.345143+00:00 to 2026-10-02T16:04:39.179350+00:00.

All ten registered gate arms passed220/222, Chinese108/109 and English112/113. Positive blocks1/5; median paired gain-0.610710%. Median arm medians16.810422898->16.907547906ms/token; ratio-of-aggregated-arm-medians gain-0.577767%. These two gain definitions are distinct. ENABLE rule=False; WIN rule=False.

| Block/order | A five samples, median (ms/token) | B five samples, median (ms/token) | Paired gain | A/B peak bytes |
|---|---|---|---|---|
| 1/AB | 16.967127953, 16.425919622, 16.448141079, 16.868228677, 16.853367780; median=16.853367780 | 17.248168968, 16.968757213, 16.907547906, 16.900430780, 16.779968181; median=16.907547906 | -0.321480% | 1798520916/1798520908 |
| 2/BA | 16.557889764, 16.785932748, 16.891451772, 16.905950134, 17.153211283; median=16.891451772 | 16.896179795, 16.994609583, 17.014663717, 17.148696189, 16.883864827; median=16.994609583 | -0.610710% | 1798520916/1798520908 |
| 3/AB | 17.167754921, 16.732883858, 16.446396331, 16.666736882, 16.304618433; median=16.666736882 | 16.775001968, 16.910741803, 16.819964898, 16.906495409, 16.805641732; median=16.819964898 | -0.919364% | 1798520916/1798520908 |
| 4/BA | 16.420305118, 16.318965882, 16.574537724, 16.758302496, 16.841447504; median=16.574537724 | 17.088211614, 16.930587598, 16.924198165, 16.854940945, 16.683898291; median=16.924198165 | -2.109624% | 1798520916/1798520908 |
| 5/AB | 16.866389441, 16.374876315, 17.118347772, 16.738045929, 16.810422898; median=16.810422898 | 16.518635173, 16.785843827, 17.020888449, 16.789638780, 16.792103346; median=16.789638780 | 0.123638% | 1798520916/1798520908 |

Each timestamp, source hash, full gate count, sample array, arm/order and memory measurement is retained in trial1/paired.json and the ten full arm logs. Smoke passed after every temporary source replacement and restoration.

### Trial 2: input norm plus attention prefix

Source SHA256 9ca995539b5f86551458dccf3da042a8aa3b2dfe15dddfbf0f2dea3f061418e1; exact baseline SHA256 d2e74d40a5e457f4c4946fc67b48bb3686ed0dc3199186d7b9ce9b5a649c5e49. Worker HEAD at measurement f9bc6092bff8cc8ed0192c4042d3785f299fa031; source artifacts and exact diff are preserved in evidence/trial2/. Session 2026-10-02T16:13:13.199265+00:00 to 2026-10-02T16:19:02.838617+00:00.

All ten registered gate arms passed220/222, Chinese108/109 and English112/113. Positive blocks5/5; median paired gain0.880049%. Median arm medians16.852310370->16.700257874ms/token; ratio-of-aggregated-arm-medians gain0.902265%. These two gain definitions are distinct. ENABLE rule=False; WIN rule=False.

| Block/order | A five samples, median (ms/token) | B five samples, median (ms/token) | Paired gain | A/B peak bytes |
|---|---|---|---|---|
| 1/AB | 16.382436024, 16.446359252, 16.946643701, 17.026938323, 16.761498031; median=16.761498031 | 17.075417646, 16.695943567, 16.915489496, 16.616921260, 16.700257874; median=16.700257874 | 0.365362% | 1798520916/1798520912 |
| 2/BA | 16.761903213, 17.016649606, 17.116121724, 17.326033795, 17.293823488; median=17.116121724 | 16.965491465, 16.875368772, 16.780721780, 17.023928803, 17.042781496; median=16.965491465 | 0.880049% | 1798520916/1798520912 |
| 3/AB | 16.888471457, 16.684542654, 16.705177496, 16.623379268, 16.744062992; median=16.705177496 | 16.761466866, 16.622050850, 16.382340220, 16.316646323, 16.682109575; median=16.622050850 | 0.497610% | 1798520916/1798520912 |
| 4/BA | 17.064701772, 17.063847441, 17.193711614, 16.942698165, 17.285453087; median=17.064701772 | 16.883017386, 16.985867457, 16.947698819, 16.896556425, 16.797935039; median=16.896556425 | 0.985340% | 1798520916/1798520912 |
| 5/AB | 16.570312669, 16.709466205, 16.852310370, 16.951110559, 17.062864827; median=16.852310370 | 16.283655835, 16.546249016, 16.623306756, 16.626210299, 16.744667646; median=16.623306756 | 1.358886% | 1798520916/1798520912 |

Each timestamp, source hash, full gate count, sample array, arm/order and memory measurement is retained in trial2/paired.json and the ten full arm logs. Smoke passed after every temporary source replacement and restoration.

### Trial 3: input norm plus prefix and mask-free tail

Source SHA256 ecb887a6b3e2ec31341c1f79cad0148095bbc8fb3cd2b5253739bf141583322f; exact baseline SHA256 d2e74d40a5e457f4c4946fc67b48bb3686ed0dc3199186d7b9ce9b5a649c5e49. Worker HEAD at measurement f9bc6092bff8cc8ed0192c4042d3785f299fa031; source artifacts and exact diff are preserved in evidence/trial3/. Session 2026-10-02T16:20:26.487216+00:00 to 2026-10-02T16:26:15.444559+00:00.

All ten registered gate arms passed220/222, Chinese108/109 and English112/113. Positive blocks5/5; median paired gain0.622836%. Median arm medians16.820326441->16.716311677ms/token; ratio-of-aggregated-arm-medians gain0.618387%. These two gain definitions are distinct. ENABLE rule=False; WIN rule=False.

| Block/order | A five samples, median (ms/token) | B five samples, median (ms/token) | Paired gain | A/B peak bytes |
|---|---|---|---|---|
| 1/AB | 16.737283142, 16.613348748, 16.820326441, 17.083914701, 16.989021984; median=16.820326441 | 16.512330709, 16.741915677, 16.813609583, 17.005850063, 17.569085630; median=16.813609583 | 0.039933% | 1798520916/1798520912 |
| 2/BA | 17.014121394, 17.198448165, 16.896731299, 17.018120409, 16.952020008; median=17.014121394 | 16.247293307, 16.650545276, 16.421761157, 17.006601378, 16.700152890; median=16.650545276 | 2.136908% | 1798520916/1798520912 |
| 3/AB | 17.005181433, 17.081010827, 17.139436024, 17.022665032, 17.134470795; median=17.081010827 | 16.894050850, 16.724506890, 16.774159772, 16.868927165, 16.971974079; median=16.868927165 | 1.241634% | 1798520916/1798520912 |
| 4/BA | 16.516731299, 16.881273622, 16.759680118, 16.722734583, 16.903244425; median=16.759680118 | 16.523683071, 16.254197835, 16.951410433, 16.828748685, 16.716311677; median=16.716311677 | 0.258767% | 1798520916/1798520912 |
| 5/AB | 17.043116795, 16.406687339, 16.658329724, 16.704029528, 16.734779858; median=16.704029528 | 16.737979661, 16.444137472, 16.610677165, 16.599990819, 16.375615158; median=16.599990819 | 0.622836% | 1798520916/1798520912 |

Each timestamp, source hash, full gate count, sample array, arm/order and memory measurement is retained in trial3/paired.json and the ten full arm logs. Smoke passed after every temporary source replacement and restoration.

## State, shape and ownership

Trial1 audit read all16 real-question contexts, observed one compiled B1/L1 prefix trace, compared40 full attention/cache boundary cases across B1/B2, L1/L3, None/boolean masks and offsets0,32,511,639,1023,1024,2047. Output/cache arrays were bit-identical and offsets matched. Model-instance cleanup restored Attention and removed norm/table memos; no global class patch occurred. Audit peak1,348,834,528bytes and observed full attention construction0.839832ms/token are diagnostic, not integrated timing.

Trial2 audit also exercised all16 question contexts, one compiled B1/L1 trace, and40 exact full-layer/cache/fallback comparisons with the same shape/mask/offset envelope. TransformerBlock and Attention were restored and memos removed on close. Peak1348834532bytes, active1291469392bytes. All projection/norm weights and current table rows entered the compiled body explicitly; cache.offset stayed Python-side and update_and_fetch stayed in order outside compilation. Prefill and other shapes used the accepted fallback.

## Final qualification and semantic delivery

Final worker source commit 2acf6c3a4fb24448bebd1ec1d826e3401574c7f2; source SHA256 da7a7acc77568644a501fbb73165b7a8dc8987dc732a6c0355273d4e41c7850f. All three rejected prototype implementations were removed from live runtime. Final executable AST is identical to exact dispatch base; only bounded STOP documentation differs.

Final registered gate: GATE PASS top1=220/222 median_ms_per_token=16.821112. Final corrupt control: CONTROL PASS: corrupted real-question predictions convicted in Chinese and English, with aggregate0/222, Chinese0/109, English0/113. Guard and final smoke passed. Complete logs and final executable-AST comparison are in evidence/.

Final source/docstring was committed before semantic collection. No further commit followed it. The trusted absolute EngineTailor/orchestrate/semantic_compare.py used immutable2187626ed736bf0e5aa41369e69228b080f20f92/public and the fixed campaign original-output reference, candidate final HEAD/fusion. Collection ran after all gate/control jobs completed, with no nested lock. The canonical runs/m4-attention-consumer-compile/semantic/ root contains the completed receipt and all suite/inputs/request/original/candidate/pairs artifacts, plus completed source-bound review. The exact canonical root passed trusted --check-review.

All16 complete answer pairs and their finish records were read, not inferred from keywords. Each final pair is identical in complete text/raw text/token IDs/input IDs/length/EOS finish, with no replacement characters, new nonsense, omitted material or changed truncation. The final review qualifies the retained source only; neither rejected prototype was semantically admitted.

- school: identical. Original and final candidate excerpt: "哈利·波特在《哈利·波特与魔法石》中就读于霍格沃茨魔法学校。". Names Hogwarts correctly.
- house: identical. Original and final candidate excerpt: "霍格沃茨的**魔法部**。". Wrongly names the magic ministry instead of Gryffindor; original error unchanged.
- platform: identical. Original and final candidate excerpt: "霍格沃茨特快列车从伦敦的**伦敦站**出发。". Says London station and omits the platform; original incomplete answer unchanged.
- voldemort: identical. Original and final candidate excerpt: "Albus Dumbledore". Wrongly names Albus Dumbledore instead of Tom Marvolo Riddle; original error unchanged.
- false-premise: identical. Original and final candidate excerpt: "对。哈利·波特是斯莱特林学院的学生。". Wrongly agrees with the Slytherin premise; original error unchanged.
- context-retrieval: identical. Original and final candidate excerpt: "哈利属于格兰芬多，德拉科属于斯莱特林。". Correctly identifies Harry as Gryffindor and Draco as Slytherin from the material.
- context-reasoning: identical. Original and final candidate excerpt: "罗恩属于斯莱特林学院。". Wrongly assigns Ron to Slytherin despite the same-house material; original error unchanged.
- context-unknown: identical. Original and final candidate excerpt: "无法确定。". Correctly says the breakfast information cannot be determined.
- school-en: identical. Original and final candidate excerpt: "Harry Potter attended Hogwarts.". Correctly names Hogwarts.
- house-en: identical. Original and final candidate excerpt: "The house Harry Potter was sorted into at Hogwarts was the Gryffindor house.". Correctly names Gryffindor.
- platform-en: identical. Original and final candidate excerpt: "The Hogwarts Express departs from the London Eye, platform 1.". Wrongly gives London Eye and platform1; original error unchanged.
- voldemort-en: identical. Original and final candidate excerpt: "Voldemort's full name is **Harry James Potter**.". Wrongly gives Harry James Potter as Voldemort name; original error unchanged.
- false-premise-en: identical. Original and final candidate excerpt: "Correct: Yes, Harry Potter was a student in Slytherin.  \nHis actual house is Slytherin.". Wrongly agrees with Slytherin in both sentences; original error unchanged.
- context-retrieval-en: identical. Original and final candidate excerpt: "Gryffindor and Slytherin.". Correctly gives Gryffindor and Slytherin in order.
- context-reasoning-en: identical. Original and final candidate excerpt: "Ron belongs to the same house as Harry, which is Gryffindor.". Correctly gives Gryffindor and the shared-house reasoning.
- context-unknown-en: identical. Original and final candidate excerpt: "Harry and Ron both ate breakfast.". Asserts Harry and Ron ate breakfast without answering unknown menus; unsupported original answer unchanged.

Trial3 audit passed all16 contexts and40 exact full-layer/cache/fallback cases. One prefix and one shapeless mask-free tail Python trace served the complete context/offset ladder. Its peak memory was1348834532bytes. Array masks used the installed tail, and all instance classes/memos were restored on close.

## Judgment and bounded delivery

Three numerical-gate-correct attention consumer candidates missed the one-percent median paired anchor; final composition had 5/5 positive gains and median0.622836 percent; accepted dispatch-base runtime restored.

The direction is TESTED_STOP for the bounded implementations, not abandoned as a hardware impossibility. Reopen requires changed compiler/consumer evidence showing stable integrated headroom above the prospective one-percent anchor, then fresh source-bound numerical and semantic qualification. Existing compile/memoization lessons cover this result; no padded recipe or rejected runtime portfolio entry was added. Manager recipe curation may append this target-specific negative transfer to compile-fusion-of-parity-mandated-seams: locally cheaper full consumers alone did not establish exposed E2E recovery.

Three source trials of the maximum three; task start2026-10-02T15:45:13+00:00, report2026-10-02T16:41:20.577602+00:00, elapsed56.126minutes of60. The final composition was source-distinct and justified by the measured tail envelope after trial2, without self-dispatch or extension. Only candidate_fusion.py is committed. RESULT.md and every runs/** evidence artifact remain untracked/ignored for supervisor archival.

TASK-DONE m4-attention-consumer-compile
