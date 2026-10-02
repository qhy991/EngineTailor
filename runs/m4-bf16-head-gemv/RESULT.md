---
slug: m4-bf16-head-gemv
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: synchronized_decode_ms_per_token
metric_before: 16.684985889775465
metric_after: 16.772311354307163
metric_direction: lower
metric_level: L2
cell: m4-bf16-p512-o128
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: m4-bf16-head-gemv
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: One BF16 full-logits row-reduction prototype lacked useful complete-consumer gain on eight actual warmed states; median paired consumer gain -4.237872 percent and only 1/8 positive, so the TASK first-filter STOP applies and accepted executable source was restored.
direction_evidence: RESULT.md,runs/m4-bf16-head-gemv/evidence/consumer-cast/consumer-filter.json,runs/m4-bf16-head-gemv/evidence/prototype-cast.diff,runs/m4-bf16-head-gemv/evidence/final-source-audit.json,runs/m4-bf16-head-gemv/evidence/final-checks.json
direction_reopen_trigger: A changed implementation or backend with measured useful complete native-versus-new full-logits consumer recovery, followed by fresh prospective paired E2E, numerical, ownership/fallback and frozen-original semantic qualification.
summary: Bounded BF16 tied-head consumer trial stopped at the permitted first filter; accepted compiled norm/RoPE runtime retained and final gate/control/original-output review passed.
---

Terminal **STOP**, not an admitted optimization. The one custom full-logits consumer was slower in seven of eight actual warmed states, so TASK.md's explicit first-filter stop rule applied. No production output-projection installation, second kernel/tile, tuning portfolio or prototype E2E acceptance was attempted. Rejected helpers are absent from final runtime. Final worker commit `4c2df2ebeab4675d759a06e43a4b7714be90ddd6` contains only 19 lines of STOP/VERDICT documentation in the authorized candidate_fusion.py; executable AST identity with immutable dispatch base is proved. All final checks qualify the restored accepted executable path only.

Read .task-contract.json first, then TASK.md, docs/PHILOSOPHY.md and docs/ARCHITECTURE.md. Branch task/m4-bf16-head-gemv; dispatch base f9bc6092bff8cc8ed0192c4042d3785f299fa031. Contract v2 warnings=[]; no legacy ambiguity. The required manager replan and after-qualification report were absent from the task's projected campaign inventory, so they were read directly, without edits, from /Users/haiyan-mini/Agent4Kernel/EngineTailor/campaigns/qwen3-m4-bf16-opt/. Read the task-local focused BF16 head review and verified intake SHA256 4d863db3d7c4c5be2f3115e349aeeed67aff46af2762cde281596e73b17b80ec. Only admitted mlx/MLX-LM APIs were used.

Fixed target is Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca, Apple M4/applegpu_g16g, 16 GiB unified memory, BF16 B1/P512/O128/context2048, greedy non-thinking. Used the immutable /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv and the specified local checkpoint snapshot; Python3.14, MLX0.31.2, mlx-lm0.31.3, torch2.12.1, transformers5.4.0. TMPDIR was the supplied macOS path. Inherited CUDA_VISIBLE_DEVICES=0 matches .gpu-lease; no device selection, CUDA vendor probe, package operation or stock site-packages mutation. All model jobs held /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock through trusted lock_run.py; final semantic collection held its own trusted lock after the gate/control job finished. This is the locally allocated Metal lane, not a broker-managed CUDA campaign. Source/environment/intake bindings are in evidence/final-source-audit.json; canonical semantic request.json binds all checkpoint contents.

Exact registered gate/benchmark: `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`; exact corrupt control adds `--negative-control`. Lower synchronized_decode_ms_per_token, two warmups/five repeats, 127 timed calls after P512 prefill. An eligible source would need at least AB/BA/AB/BA/AB in one continuous lock, all paired gains positive and median >=1%; WIN adds >=5%. Those acceptance draws were not made because the TASK explicitly permits first-filter STOP for flat/costly consumers. No isolated timing or preserved argmax is substituted for the gate.

MEMORY: skimmed recipes/INDEX.md and EXPERIENCE.md, including the trusted current ledger. Prior projection fusion, attention consumer and cache-store STOPs remained skipped. Consulted the following dispositions (TASK declares recipe_ids:none):

- compile-fusion-of-parity-mandated-seams: HELD for retaining the accepted compiled norm/RoPE seams and its warning that kernel/role counts do not imply additive E2E gain. No seam edit.
- cross-backend-norm-rope-cast-parity: HELD as the cast/order constraint; all accepted norm/RoPE arithmetic stays byte-equivalent.
- parity-seam-table-memoization: HELD as the per-instance owner and activation-free memo constraint; its INDEX/compile references informed the initial trial and the full recipe was read during final audit. No new runtime input-dependent memo or table.
- single-launch-bytes-set-the-bandwidth-roofline: HELD as measurement discipline; no datasheet bandwidth or divided copy-traffic ceiling. This Metal run does not claim transfer of its CUDA quantitative results.
- decode-m1-gemv-vs-e2e-hbm: NOT_APPLICABLE to its already-CUDA-graphed body preconditions; its isolated-versus-E2E warning was retained. This is a distinct Metal tied-head consumer, not a rerun of body GEMV trials.
- tied-embedding-output-only-gptq-misses-input-consumer: NOT_APPLICABLE to its quantization preconditions; its two-consumer ownership warning required leaving input lookup and tied table unchanged.

EVIDENCE: read skills/enginetailor-profiling/SKILL.md before coding. Its lane availability rule directs this task to MLX/Metal consumers, not CUDA Qwen3/Nsight tools. Archived exact-tip profile reported 16.813068 ms/token and a coarse host/control upper envelope 9.802037 ms/57.38%, excluding wait; that is neither GPU-busy nor realized recovery. Archived actual role inventory had 197 BF16 M1 projections, with the largest single lawful consumer being native tied-head BF16 input(1,1,1024), tied weight(151936,1024), all-BF16 full logits. Complete native hot/sweep walls were 3.654750/3.518750 ms. Those barriered role walls are not additive E2E shares or physical DRAM traffic. This new trial measured that complete consumer directly rather than inventing a hardware ceiling. Fresh immutable registered base gate passed220/222, Chinese108/109, English112/113; median16.684985890 ms/token and production peak1,798,520,916bytes.

HYPOTHESIS: one installed public mx.fast.metal_kernel row reduction, one 32-lane SIMD group per full vocabulary row, 128 threads/group, K1024 accumulated in FP32 with one final BF16 cast, could reduce native complete full-logits output wall enough to warrant the prospective E2E protocol. All 151,936 rows remain materialized, and the argmax caller is unchanged. Explicit current input and immutable original table are arguments; there is no prepacking, duplicate full table, quantization, public-class patch or generation/synchronization change. The native Embedding.as_linear is baseline/fallback.

TRY: initial CPU smoke and trusted guard passed before measurement. The sole source prototype was placed only in authorized candidate_fusion.py as exploratory helpers, with no production installation. Smoke passed after this edit. Its first compile failed because the installed BF16 Metal type requires an explicit output conversion; compile-failure.log and prototype.diff preserve that attempt. Only `bfloat16_t(total)` was added, without changing the kernel/tile; smoke passed again. Corrected exact source hash94c7ba19f381bd3f6b7e61133367b195f38b0a048e35cea5ee7089347bf82ca6, source and diff are preserved in prototype-source.py/prototype-cast.diff. Native capture and complete-consumer filter used the corrected source, not a second candidate.

Captured two consecutive warmed native decode states from each of school/house/school-en/house-en, using real immutable weights and unpadded frozen question prompts. An object-specific transparent as_linear delegate recorded the actual final hidden array and called captured native behavior; try/finally restored its class before every consumer measurement. consumer-cast/consumer-filter.json retains question/prompt IDs, decode input/output tokens, offsets, source/environment hashes and capture provenance. BF16 actual inputs are saved in captured-inputs.safetensors; every native/prototype full BF16 output is saved in full-logits.safetensors. Each arm uses two warmups/five new-output repeats with explicit eval and synchronization; first-use compilation is separately retained. New outputs are requested every call; allocator recycling is allowed. Construction, eval/launch, sync, output shape/dtype and raw timing arrays are recorded.

| Actual warmed state | Native median ms | Prototype median ms | Consumer gain |
|---|---:|---:|---:|
| school decode0 | 3.556958 | 3.970375 | -11.622769% |
| school decode1 | 3.890500 | 3.798875 | +2.355096% |
| house decode0 | 3.442416 | 3.597000 | -4.490567% |
| house decode1 | 3.519833 | 3.619667 | -2.836328% |
| school-en decode0 | 3.494541 | 3.619125 | -3.565103% |
| school-en decode1 | 3.507667 | 3.664166 | -4.461626% |
| house-en decode0 | 3.492042 | 3.641500 | -4.279960% |
| house-en decode1 | 3.485666 | 3.631917 | -4.195784% |

Median arm medians3.501104->3.6367085ms; median paired state gain-4.237871755%, positive1/8. These state pairs were a fixed native-then-prototype exploratory filter, not alternating E2E acceptance blocks. No favorable extra draws were added. Construction sample medians0.002584->0.0025415ms, eval medians3.420708->3.5704375ms, sync medians0.069896->0.073583ms. First native/prototype use3.639625->101.035541ms includes prototype JIT. All outputs(1,1,151936)/BF16 and finite, argmax matches8/8, maximum absolute error0.03125, RMS errors0.000011236..0.000140419, exact fractions0.999894679..0.999973655. Local rounding checks are not model quality acceptance.

Consumer diagnostic peak1,214,530,728bytes; active1,212,661,912, cached32,855,496. This retains captured inputs and full diagnostic output pairs; it is not production prototype residency. Tied table identity/shape/dtype are preserved and no duplicate/prepack exists. The filter finished2026-10-02T18:18:21Z, less than five minutes after task start18:13:27Z, well inside the ten-minute first-filter cap. It ran in3.210649seconds. No source extension or self-dispatch occurred.

JUDGE: lack of useful complete-consumer recovery satisfies the TASK first-filter STOP. This does not label the hardware impossible or establish E2E rejection of every head implementation. No newly installed as_linear exists, so the conditional new-installation two-runner, fallback shape and exception-cleanup qualification stage was not entered; native shape handling remains inherited. Removed both rejected helpers and retained exact source/diffs in the archive evidence. Final live source differs only in the bounded STOP docstring; executable AST equals dispatch base, including existing private norm/RoPE installation/cleanup. No new request input/cache or table is retained by runtime. No new mechanism beyond existing calibration/ownership lessons was established, so no recipe padding.

Final source qualification: smoke PASS after restoration, trusted guard PASS, registered GATE PASS220/222 (zh108/109, en112/113), negative CONTROL PASS0/222 (zh0/109, en0/113). Final samples[16.577163055,16.772311354,16.696028866,16.826992780,16.894729000], median16.772311354ms/token. Initial samples[16.684985890,16.829418961,16.683691598,16.296231622,17.003680772], median16.684985890. These before->after observations qualify the same retained executable source and are unpaired; they are not a speedup/regression claim or prototype acceptance. Production peak remains1,798,520,916bytes. final-checks.json binds exact commands, source commit/hash, timestamps and return codes.

After the final source commit and finished gate/control jobs, trusted absolute main semantic_compare.py collected canonical runs/m4-bf16-head-gemv/semantic against frozen original2187626ed736bf0e5aa41369e69228b080f20f92/public and ENGINETAILOR_SEMANTIC_REFERENCE. Candidate is4c2df2e/fusion. Receipt completed; all seven artifact hashes recomputed. Read all sixteen complete original/candidate answers, raw text, full prompt/output IDs, EOS/finish records and readability metadata. All16 outputs are exactly identical, end with checkpoint im_end EOS, and contain no replacement/control characters or new truncation. Filled identified reviewer, full excerpts and assessments in review.json. Canonical trusted --check-review printed SEMANTIC REVIEW ACCEPTED. No later source commit follows collection. This review qualifies only the restored executable path, not the rejected head prototype.

Full answer judgments are in semantic/review.json and evidence/answer-review.log. Examples of unchanged errors: both house answers say "霍格沃茨的**魔法部**。"; both platform-en answers say "The Hogwarts Express departs from the London Eye, platform 1."; both false-premise-en answers affirm Slytherin in both sentences. Chinese context-reasoning still incorrectly assigns Ron to Slytherin; English context-unknown still says "Harry and Ron both ate breakfast." and omits Draco. Correct school, retrieval and English Ron reasoning answers are likewise preserved fully. These original errors are not new optimization regressions; no pair was accepted using keywords alone.

Reopen only with measured useful recovery for a lawful full-logits complete consumer under changed implementation/backend conditions, then run the original prospective alternating paired E2E, numerical, ownership/fallback and source-bound original-output review. No hardware saturation, physical-traffic ceiling, free-running identity gate substitute, strategic ENABLE or newly qualified speedup is claimed.

Delivery: worker-owned source documentation committed; RESULT.md and all runs/** remain ignored/uncommitted for supervisor archive. Exact prototype, compilation failure, captured inputs/full logits, raw timings, gate/control logs, final source audit and canonical semantic receipt are present. Final handoff is checked after this report marker.

TASK-DONE m4-bf16-head-gemv
