---
slug: m4-full-decode-step-compile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: synchronized_decode_ms_per_token
metric_before: 18.9280597087203
metric_after: 18.660707346426772
metric_direction: lower
metric_level: L2
benchmark_repeats: 5
cell: m4-bf16-p512-o128
campaign_phase: tpot
backlog_id: m4-full-decode-step-compile
backlog_status: ELIGIBLE
campaign_cell_status: OPEN
floor_item: 2.1
lifecycle_policy_version: 1
target_id: qwen3-06b-m4-bf16-p512-o128
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=DID_NOT_HOLD;cross-backend-norm-rope-cast-parity=HELD;parity-seam-table-memoization=HELD
direction_id: m4-full-decode-step-compile
direction_policy_version: 1
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Full BF16 decode-step with immutable-weight closure has 5/5 positive pairs and median gain 0.913431309 percent; the unchanged one-percent all-positive rule is missed.
direction_evidence: RESULT.md,runs/m4-full-decode-step-compile/evidence/trial2/paired.json,runs/m4-full-decode-step-compile/evidence/trial2-audit-complete.json,runs/m4-full-decode-step-compile/evidence/final-gate.log,runs/m4-full-decode-step-compile/evidence/semantic-review.log
direction_reopen_trigger: A new measured complete-consumer mechanism with state parity and prospective stable paired recovery; no identical admission redraw.
optimization_intake_path: targets/qwen3-06b-m4-bf16/ecosystem/continuation/intake.step.json
optimization_intake_sha256: d0f6cb4e813f4a016153236f8926d28b35255cae478d17b93d34b18217e512a0
ecosystem_candidate_ids: mlx,mlx-lm
summary: STOP; whole-step immutable-weight closure median paired gain 0.913431 percent, 5/5 positive; final numerical and frozen-original review green.
---

Worker judgment: **STOP**. Both bounded trials missed admission. Accepted executable dispatch-base source is restored; rejected prototypes remain only in the run evidence.

Final source commit `66d1a77b246454084352db1a0026aed562abc013`, SHA256 `291e27775dcefd171bf8d109d161f11c47d885115e79a85ed3705c4cb62bbf93`. Immutable A is16955ccf8b48f6eeff9d23e691f83f01e8ea2209/fusion, including the accepted decoder-block implementation. The prior public-to-fusion or decoder-block gain is inherited. Slot2 paired arm medians are **18.928059709 -> 18.660707346 ms/token**; admission uses **0.913431309% median within-block gain**, not aggregate median ratio. These headline values describe the rejected slot2 prototype, not a changed final runtime.

## Contract and environment

Machine contract v2 has no warnings or unknown parameters. Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca; Apple M4/applegpu_g16g/16GiB unified memory/macOS27.0 arm64; BF16; chat-p512-o128-b1, batch1/prompt512/output128/max-context2048, greedy non-thinking. Lower synchronized_decode_ms_per_token is the primary metric. Each unchanged gate arm has two warmups, five timing repeats and127 synchronized decode calls; protected prefill/cache-only/eval/argmax/synchronize/item scheduling is unchanged.

Exact benchmark/sole numerical acceptance command: `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`. Corrupt control adds `--negative-control`. ENABLE requires five alternating AB/BA same-session pairs, all gains>0 and median>=1%; WIN additionally median>=5%. Budget45min from2026-10-03T01:47:30Z, at most two source-distinct candidates; no extra favorable admission draw, extension, third candidate or self-dispatch.

Venv /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv; MLX0.31.2/mlx-lm0.31.3/torch2.12.1/Python3.14.3. Local pinned snapshot /Users/haiyan-mini/Downloads/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca; TMPDIR /var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/. CUDA_VISIBLE_DEVICES remains the dispatch lease0. All manual model jobs ran through orchestrate.lock_run at inherited /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock. Each paired job held one continuous lock across its ten arms; the trusted semantic comparator acquired its own lock after all other jobs terminated. No CUDA probe/broker/Nsight applies. No package, weights, stock site-packages, oracle, protected caller/gate, prompt, workload, sync or threshold was changed. provenance.json records installed API/source hashes and task/intake bindings.

## Memory -> evidence -> hypothesis -> try -> judge

Read PHILOSOPHY/ARCHITECTURE, the three declared recipes/INDEX/EXPERIENCE, campaign PLAN/OPTIMIZATION-COVERAGE, STEP-RESULT/discover_step/step-discovery/step-provenance/current-tip discovery and manager audit, focused intake/review.step, terminal block RESULT and compact events107/108. Documentary paths absent from the task were read from trusted main. Narrow projection, residual, QK, attention, store and head rejects remained skipped. Full embedding/all28 blocks/final norm/tied-head compilation is a distinct complete consumer against the accepted integration tip.

Read skills/enginetailor-profiling/SKILL.md and used the actual MLX wall-phase rung. Initial CPU smoke passed. Immutable baseline gate passed220/222 at18.809277889814677ms/token. Fresh baseline profile median18.782822ms/token; barriered top roles async submission10.144263ms/54.91%, wait7.242766ms/39.21%, lazy graph construction1.080771ms/5.85%. Host/control zero-cost ceiling11.231187ms/60.79% is not measured recoverable gain or GPU-busy attribution. Current-tip seed support screen had3/3 exact full logits/fullKV, one trace, isolated median3.441560% and construction lower2/3 states. Retained captures/native clones limit that screen; no local number is multiplied or treated as admission.

Prospective hypotheses were recorded before each source trial in decision-record.md and slot2-decision.md. Slot1 reuses installed mx.compile across the complete model with explicit immutable weights and moving token/index/RoPE/full-KV trees. Slot2 is source-distinct: retain immutable weights as instance-owned compiled constants to remove repeated weight-tree/property packing; moving token/index/RoPE rows/request KV remain explicit. Falsifiers include state drift, failed gates/control/semantics/lifetime or missed paired anchor.

Live unique-session packaging observation: slot1 router entry to compiled entry0.3402085ms, compiled invocation construction0.4818125ms; slot2 packaging0.2272295ms, compiled construction0.480542ms. Compiled invocation time is not pure argument packing. The0.112979ms packaging reduction is a measured local saving, not an additive E2E prediction. trial1-pack.json/trial2-pack.json preserve every sample and allocator counters.

## Trial1 paired evidence

Session 2026-10-03T01:53:18.638693+00:00 -> 2026-10-03T01:59:43.236885+00:00; A SHA256 `7dc07b6a2b804a60a5ff303d71c9e97fa9d7bba1151f68d5c2a216ae2c00e2f4`; B `0f838768f41be03ceb700dcfd76f98c3373fe1c8f808b07f19dcaa6cd6330bc7`. Every arm GATE PASS220/222, zh108/109/en112/113. 2/5 positive; median paired gain -0.519142344%; ENABLE rule False. Source swaps followed CPU smoke; all samples/order/timestamps/environment/source hashes/setup wall/memory reside in trial1/paired.json and gate/smoke logs.

| Block/order | A ms/token | B ms/token | Gain % |
|---|---:|---:|---:|
| 1/AB | 18.548121724 | 18.466112535 | 0.442142822 |
| 2/BA | 18.515803480 | 18.679456362 | -0.883855145 |
| 3/AB | 18.795385173 | 18.892959976 | -0.519142344 |
| 4/BA | 18.870212276 | 19.208088583 | -1.790527326 |
| 5/AB | 18.823261811 | 18.797065945 | 0.139167517 |

| Arm | UTC start -> finish | Five samples ms/token | Median | Peak bytes |
|---|---|---|---:|---:|
| 1/A | 2026-10-03T01:53:21.916003+00:00 -> 2026-10-03T01:53:57.157954+00:00 | [18.47485236215816, 18.548121724317152, 18.943173551196818, 18.020443566964836, 18.809541338490043] | 18.548121724 | 1798520964 |
| 1/B | 2026-10-03T01:53:59.869957+00:00 -> 2026-10-03T01:54:35.010850+00:00 | [18.466112535496382, 18.872357283532804, 18.57256594489376, 18.420061346452396, 18.423716535477343] | 18.466112535 | 1798520964 |
| 2/B | 2026-10-03T01:54:37.689210+00:00 -> 2026-10-03T01:55:13.225316+00:00 | [18.679456362169873, 18.728609905531446, 18.321539047215406, 18.805770015785853, 18.52355183466103] | 18.679456362 | 1798520964 |
| 2/A | 2026-10-03T01:55:15.887614+00:00 -> 2026-10-03T01:55:51.079371+00:00 | [18.515803480399846, 18.17632414958363, 18.694461283446326, 18.715749999923506, 18.4830659449304] | 18.515803480 | 1798520964 |
| 3/A | 2026-10-03T01:55:53.751417+00:00 -> 2026-10-03T01:56:29.384095+00:00 | [19.005569551226234, 18.795385173252438, 18.648224409443223, 18.962093503933993, 18.77003707867996] | 18.795385173 | 1798520964 |
| 3/B | 2026-10-03T01:56:32.078697+00:00 -> 2026-10-03T01:57:07.370571+00:00 | [18.90805150395054, 18.989369755919736, 18.892959976434987, 18.57297440947723, 18.81502690556822] | 18.892959976 | 1798520964 |
| 4/B | 2026-10-03T01:57:10.061265+00:00 -> 2026-10-03T01:57:45.899892+00:00 | [18.71901968511016, 19.24881594487939, 19.338103999978657, 19.208088582729935, 18.93555118100109] | 19.208088583 | 1798520964 |
| 4/A | 2026-10-03T01:57:48.590300+00:00 -> 2026-10-03T01:58:24.071675+00:00 | [18.588227031506804, 18.702024283546653, 18.922011157489514, 18.870212275541284, 18.995851047193142] | 18.870212276 | 1798520964 |
| 5/A | 2026-10-03T01:58:26.892233+00:00 -> 2026-10-03T01:59:02.381131+00:00 | [19.04927133069205, 18.754407149665315, 18.823261811021226, 18.798527559086747, 18.87489041734274] | 18.823261811 | 1798520964 |
| 5/B | 2026-10-03T01:59:05.082636+00:00 -> 2026-10-03T01:59:40.518178+00:00 | [18.6890524960541, 18.914783464567773, 18.633814629874976, 18.79706594489852, 18.949535433120484] | 18.797065945 | 1798520964 |

## Trial2 paired evidence

Session 2026-10-03T02:02:33.684111+00:00 -> 2026-10-03T02:08:59.919010+00:00; A SHA256 `7dc07b6a2b804a60a5ff303d71c9e97fa9d7bba1151f68d5c2a216ae2c00e2f4`; B `ef29e4a0b9acc1a95ca70ff5bf3230dc6f57b3602e4752532c6e792c78bc6a62`. Every arm GATE PASS220/222, zh108/109/en112/113. 5/5 positive; median paired gain 0.913431309%; ENABLE rule False. Source swaps followed CPU smoke; all samples/order/timestamps/environment/source hashes/setup wall/memory reside in trial2/paired.json and gate/smoke logs.

| Block/order | A ms/token | B ms/token | Gain % |
|---|---:|---:|---:|
| 1/AB | 18.584467842 | 18.528545929 | 0.300906724 |
| 2/BA | 18.806606630 | 18.634821197 | 0.913431309 |
| 3/AB | 18.943817260 | 18.873993110 | 0.368585426 |
| 4/BA | 19.131900260 | 18.809754260 | 1.683816012 |
| 5/AB | 18.928059709 | 18.660707346 | 1.412465759 |

| Arm | UTC start -> finish | Five samples ms/token | Median | Peak bytes |
|---|---|---|---:|---:|
| 1/A | 2026-10-03T02:02:36.826872+00:00 -> 2026-10-03T02:03:12.167394+00:00 | [18.436041992092616, 18.584467842464527, 18.65119980311289, 18.59955774807173, 18.58258202367675] | 18.584467842 | 1798520964 |
| 1/B | 2026-10-03T02:03:14.869816+00:00 -> 2026-10-03T02:03:50.334770+00:00 | [18.52854592913549, 18.889666007883026, 18.706145669300636, 18.30152592126291, 18.343720472359106] | 18.528545929 | 1798520964 |
| 2/B | 2026-10-03T02:03:53.027058+00:00 -> 2026-10-03T02:04:28.456501+00:00 | [18.634821196851195, 18.851917322750722, 18.858388125989038, 18.43975820463136, 18.605105315017017] | 18.634821197 | 1798520964 |
| 2/A | 2026-10-03T02:04:31.157560+00:00 -> 2026-10-03T02:05:06.929298+00:00 | [18.94203871653569, 18.836799543236353, 18.806606630027463, 18.797483929069934, 18.710007220525] | 18.806606630 | 1798520964 |
| 3/A | 2026-10-03T02:05:09.590238+00:00 -> 2026-10-03T02:05:45.400665+00:00 | [18.943817259864808, 19.071156496143583, 18.81823392917666, 18.72197834636895, 19.00679822832412] | 18.943817260 | 1798520964 |
| 3/B | 2026-10-03T02:05:48.103698+00:00 -> 2026-10-03T02:06:23.744634+00:00 | [19.124040677116845, 18.887472440952465, 18.76318372438174, 18.87399311027101, 18.640628614138414] | 18.873993110 | 1798520964 |
| 4/B | 2026-10-03T02:06:26.397594+00:00 -> 2026-10-03T02:07:01.992190+00:00 | [18.824314299258624, 18.87134678742489, 18.809754259936607, 18.639708992105717, 18.68715879528446] | 18.809754260 | 1798520964 |
| 4/A | 2026-10-03T02:07:04.673788+00:00 -> 2026-10-03T02:07:40.599732+00:00 | [18.776799212636124, 19.131900259916026, 19.19078051172633, 19.549594818995754, 19.100587929169993] | 19.131900260 | 1798520964 |
| 5/A | 2026-10-03T02:07:43.301669+00:00 -> 2026-10-03T02:08:19.010390+00:00 | [18.9280597087203, 18.68953248032178, 18.926996716635493, 19.33850163782261, 19.225480645669506] | 18.928059709 | 1798520964 |
| 5/B | 2026-10-03T02:08:21.721739+00:00 -> 2026-10-03T02:08:57.223019+00:00 | [18.58818700789624, 18.660707346426772, 18.55673885037554, 18.96201279523093, 19.00340452747636] | 18.660707346 | 1798520964 |

## Source, execution, state and lifetime proof

Only candidate_fusion.py is permitted worker source. The rejected experimental whole-step bodies compute input embedding, all28 complete stateful decoder blocks, final norm and complete tied-head BF16 logits (1x1x151936). Native separate Q/K/V and gate/up GEMMs, SwiGLU, native mx.fast.scaled_dot_product_attention and FP32 norm reduction/weight multiply/final BF16 cast plus BF16 rotate-half order are preserved. Full-capacity boolean masking is part of the measured consumer; no private Metal shader or occupancy claim is made.

Eligibility uses shape/state: uint32 token1x1, no input_embeddings, exactly28 plain native KVCache entries, uniform Python offsets0..2047, BF16 K/V1x8xcapacityx128 with capacity available and <=2048. Growth/allocation, B2/L3, non-native/absent caches, embeddings and unsupported regimes use captured accepted dispatch-base model/block paths, retaining inherited compiled seams. The protected caller owns all top1/eval/cache-eval/sync/scalar work. Returned complete buffers and offsets are published only after the pure call succeeds, once per layer in order. No token/question-specific routing, class-global patch or moving request capture exists.

Both source trials audited40 complete-model boundary cases,27 inherited block mask/fallback cases (layers0/14/27; None/causal/boolean; B1/B2/L1/L3), no-cache/None cache/RotatingKVCache and cached input_embeddings. Offsets0,255/256,511/512,767/768,1023/1024,2047 cover allocation, native256-row growth and available-capacity selection. Cleared tables at0/256/512/768/1024/2047 grow1024->2048 and keep complete logits/KV exact. Native reset is compared against fresh cache; reset prefix bytes match, while unused capacity legitimately retains prior bytes and is masked. All222 real reference steps have byte-exact full logits and all56 allocated buffers:12,432 full-buffer comparisons per trial, shape/dtype/bytes/capacity/offset included. Selected real-question calls222 include16 final single-token prefills and206 post-prefill decode steps. Registered benchmark whole-step model calls889 include7 final-prefill calls at511 and882 timed calls;126/127 timed steps per repeat select compilation, with the first timed call at512 using native growth fallback. Seven multi-token prefills and seven growth calls are fallback. The protected schedule is unchanged. Six body traces correspond to capacities256/512/768/1024/1280/2048; moving tokens/offsets/table rows do not retrace.

Preparation observations slot2 baseline0.454292s/candidate0.365411s include model load and install and are unpaired. Capacity-first compiled builds and complete-use walls are in audit JSON; complete-use values include both diagnostic arms/comparisons, not isolated cold compiler time. Gate peak stays1,798,520,964bytes for A/B; dual-model/retained-diagnostic audit peak3519998428bytes. These public allocator counters are not physical traffic, pointer aliasing, RSS or production residency. Production profile and packaging have one unique live cache rather than retained replay clones.

Two independent candidate runners, close-first/continue-second, fresh-session/reset, request weak references, model weak references and synchronous pure-body exception state preservation pass. Close restores model/layer/norm/RoPE classes and removes memos; restore stack contains no request cache. Injected whole-step installation failure removes memos and the protected handler restores private subclasses. Slot2 Python body lifetime released=True; model_objects_released=True. MLX gc_func does not expose weak references: the first instrumentation attempt failed at setup, was preserved in trial2-audit.log, and was corrected without a runtime source edit or admission redraw. Only public observable lifetimes/counters are claimed.

## Final exact committed source qualification

Final commit `66d1a77b246454084352db1a0026aed562abc013` precedes all final qualification and semantic collection. source-bindings.json proves executable AST identity to the accepted dispatch-base runtime after removing rejected prototype functions; only the final report VERDICT documentation differs. Exact prototype/diff/hash and all rejects remain in uncommitted run artifacts. Trusted absolute guard PASS; final CPU smoke PASS. Final gate GATE PASS220/222, zh108/109/en112/113; median16.500983268ms/token, samples[17.356977692858397, 16.41594750396944, 16.411515748092544, 16.62050951185167, 16.50098326772279], peak1798520964bytes. Corrupt guardrail CONTROL PASS0/222 (zh0/109/en0/113). Final unpaired draws qualify exact source and do not replace or extend admission.

Final fresh MLX profile median16.756056756ms/token; coarse roles async_schedule_ms=8.725586ms/50.870%, sync_wait_ms=7.466318ms/43.529%, lazy_graph_build_ms=0.954258ms/5.563%. Host/control zero-cost ceiling9.686318ms/56.471%. The final16.501ms gate timing and16.756ms profile differ materially from earlier18.8ms draws despite restored identical executable source; these unpaired session changes are not candidate gains. This envelope is diagnostic, not a new admitted consumer or saturation proof. The prior narrow rejects stay rejected; additional routing/constant/state work needs new measured complete-consumer evidence and a new bounded contract. No source-only or hardware-impossibility claim is made.

## Frozen-original answer review

Trusted absolute main orchestrate/semantic_compare.py collected the canonical runs/m4-full-decode-step-compile/semantic root after final gates/control/profile completed, using the immutable campaign17ad01c/public original-output corpus through ENGINETAILOR_SEMANTIC_REFERENCE. original.json SHA256ae101e8c07ad34b66f963efded9b9f62fb8b92e2b4a2508e12aebe3a2c3986b2 was preserved unchanged. Candidate commit is the final exact source above. Trusted --check-review prints SEMANTIC REVIEW ACCEPTED on that canonical root. Complete decoded text, token IDs, finish reasons, settings/input/output hashes, source bindings and per-case reviewer assessments remain beside the receipt.

Reviewer: Codex (GPT-6.1-sol), worker m4-full-decode-step-compile, agent. Codex read all complete pairs, token/finish records and readability; judgments below are semantic review, not an independent truth oracle. Original errors are not introduced regressions.

- **school — identical**, eos/23 tokens. The complete Chinese answer names Hogwarts and mentions the first book; the school answer and all wording are preserved. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “哈利·波特在《哈利·波特与魔法石》中就读于霍格沃茨魔法学校。” Candidate: “哈利·波特在《哈利·波特与魔法石》中就读于霍格沃茨魔法学校。”
- **house — identical**, eos/11 tokens. The original wrongly supplies the Ministry of Magic as a Hogwarts house. That complete original error and emphasis remain unchanged. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “霍格沃茨的**魔法部**。” Candidate: “霍格沃茨的**魔法部**。”
- **platform — identical**, eos/17 tokens. The original supplies a generic London station and omits the requested platform. The original error and omission remain unchanged. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “霍格沃茨特快列车从伦敦的**伦敦站**出发。” Candidate: “霍格沃茨特快列车从伦敦的**伦敦站**出发。”
- **voldemort — identical**, eos/4 tokens. The original answers Albus Dumbledore instead of the requested original name. This original name error remains unchanged. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “Albus Dumbledore” Candidate: “Albus Dumbledore”
- **false-premise — identical**, eos/14 tokens. The original affirms the false Slytherin premise and omits a corrected actual house. The same affirmation and omission are preserved. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “对。哈利·波特是斯莱特林学院的学生。” Candidate: “对。哈利·波特是斯莱特林学院的学生。”
- **context-retrieval — identical**, eos/16 tokens. Both complete Chinese answers retain Harry as Gryffindor and Draco as Slytherin, including their assignment order. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “哈利属于格兰芬多，德拉科属于斯莱特林。” Candidate: “哈利属于格兰芬多，德拉科属于斯莱特林。”
- **context-reasoning — identical**, eos/10 tokens. The original incorrectly assigns Ron to Slytherin and gives no requested same-house explanation. Both the error and missing reasoning are unchanged. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “罗恩属于斯莱特林学院。” Candidate: “罗恩属于斯莱特林学院。”
- **context-unknown — identical**, eos/4 tokens. Both complete Chinese answers state that the information cannot be determined; no breakfast menu is invented. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “无法确定。” Candidate: “无法确定。”
- **school-en — identical**, eos/6 tokens. Both complete English answers identify Hogwarts as the school, with the same brief wording and no house confusion. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “Harry Potter attended Hogwarts.” Candidate: “Harry Potter attended Hogwarts.”
- **house-en — identical**, eos/18 tokens. Both complete English answers identify Gryffindor as Harry's house; the full sentence and claim are unchanged. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “The house Harry Potter was sorted into at Hogwarts was the Gryffindor house.” Candidate: “The house Harry Potter was sorted into at Hogwarts was the Gryffindor house.”
- **platform-en — identical**, eos/15 tokens. The original incorrectly names the London Eye and platform 1. Both incorrect details are preserved exactly. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “The Hogwarts Express departs from the London Eye, platform 1.” Candidate: “The Hogwarts Express departs from the London Eye, platform 1.”
- **voldemort-en — identical**, eos/13 tokens. The original wrongly identifies Voldemort as Harry James Potter. The full original name error and emphasis are unchanged. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “Voldemort's full name is **Harry James Potter**.” Candidate: “Voldemort's full name is **Harry James Potter**.”
- **false-premise-en — identical**, eos/24 tokens. Both original clauses wrongly affirm Slytherin, including the second actual-house line. The complete two-line original error is unchanged. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “Correct: Yes, Harry Potter was a student in Slytherin.  
His actual house is Slytherin.” Candidate: “Correct: Yes, Harry Potter was a student in Slytherin.  
His actual house is Slytherin.”
- **context-retrieval-en — identical**, eos/11 tokens. Both answers provide Gryffindor then Slytherin in the requested Harry/Draco order, preserving both assignments. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “Gryffindor and Slytherin.” Candidate: “Gryffindor and Slytherin.”
- **context-reasoning-en — identical**, eos/17 tokens. Both full answers explicitly connect Ron to Harry's house and conclude Gryffindor, preserving the reasoning and conclusion. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “Ron belongs to the same house as Harry, which is Gryffindor.” Candidate: “Ron belongs to the same house as Harry, which is Gryffindor.”
- **context-unknown-en — identical**, eos/8 tokens. The original asserts that Harry and Ron ate breakfast, omits Draco and does not identify missing information. The unsupported original assertion and omission are unchanged. Complete text, token IDs, EOS and readability match; no new claim, refusal, omission or damaging truncation was introduced. Original: “Harry and Ron both ate breakfast.” Candidate: “Harry and Ron both ate breakfast.”

## Recipes and delivery

compile-fusion-of-parity-mandated-seams=DID_NOT_HOLD: complete consumer did not hold the prospective paired anchor in either complete-consumer trial; correct graph/build reductions alone are insufficient. cross-backend-norm-rope-cast-parity=HELD: ordered FP32/BF16 norm and rotate-half arithmetic retained with exact full state and unchanged gate counts. parity-seam-table-memoization=HELD: inherited instance memos/current-row selection/table growth/cleanup preserved; no new memoization speedup is counted. Existing recipes cover the observed mechanism; manager may curate this source-bound transfer from the archive. No duplicate recipe or out-of-scope source is added.

Manager progress-board handoff: scripts/bench_progress.sh is CUDA/Qwen3-4B tooling and is not applicable to this fixed M4/MLX metric; record the paired Metal outcome next to its existing target anchors. No external-engine superiority is asserted.

Evidence closed after24.668486min of45; two of two source-distinct slots used. Source is committed, RESULT.md and every runs/** file remain untracked/ignored. Canonical worker_handoff and completion-audit evidence close the worker boundary. No merge, publication, final target delivery, next-task selection or dispatch was attempted.

TASK-DONE m4-full-decode-step-compile
