---
slug: m4-final-qualification
verdict: WIN
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: synchronized_decode_ms_per_token
metric_before: 17.977468834641780
metric_after: 16.876106629916741
metric_direction: lower
metric_level: L2
cell: m4-bf16-p512-o128
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: m4-final-qualification
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Exact unchanged fusion tip passes quality and frozen-original review; all five original-public pairs are positive with median gain 6.126347 percent, exceeding the 5 percent observation bar.
direction_evidence: RESULT.md,runs/m4-final-qualification/paired.json,runs/m4-final-qualification/semantic/receipt.json,runs/m4-final-qualification/completion-audit.json
direction_reopen_trigger:
summary: Read-only exact-tip qualification passes with 220/222 agreement, corrupt control conviction, 16 identical original-output pairs and 6.126347 percent median paired gain; no source changes.
---

# Exact accepted M4 BF16 qualification

The exact accepted fusion source qualifies on the pinned Apple M4 workload. All five original-public versus final-fusion pairs are positive; median paired gain is **6.126347%**, above both the 1% stable-gain anchor and optional 5% major-WIN observation bar. Quality independently passes. This WIN describes the measured original-to-final gain and exact-tip qualification only: the task is `measurement/archive_only`, no default was changed (`default_on: false`), no source is eligible for integration from this worker, and no strategic substrate ENABLE or frontier closure is claimed. Independent supervisor verification and durable archive remain required outside this worker contract.

## Contract, environment and source identity

Read `.task-contract.json` first, then TASK rationale. Version 2 has **no warnings or unknown fields**. The specific read-only task overrides generic commit/optimization language: zero source candidates, no source/tests/recipes/package/documentation edits or commits, and HEAD unchanged. No campaign phase, direction, integration or frontier state was changed.

- Branch: `task/m4-final-qualification`; dispatch base and final HEAD: `f9bc6092bff8cc8ed0192c4042d3785f299fa031`.
- Frozen original seed: `2187626ed736bf0e5aa41369e69228b080f20f92`; original variant `public`, final variant `fusion`.
- Candidate source: `enginetailor/models/mlx/candidate_fusion.py`; SHA256 `d2e74d40a5e457f4c4946fc67b48bb3686ed0dc3199186d7b9ce9b5a649c5e49`. Existing VERDICT and selection/rollback text are untouched.
- Suite SHA256: `502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a`; sixteen real questions, eight Chinese/eight English.
- Qwen/Qwen3-0.6B revision: `c1899de289a04d12100db370d81485cdf75e47ca`; local snapshot `/Users/haiyan-mini/Downloads/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`.
- Snapshot manifest: `1db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f`; seven hashed files, 1519182365 disk bytes. Stored weights: BF16 only, 311 tensors / 751,632,384 elements. MLX loaded parameters: **310 BF16 tensors only**; tied embedding sanitization removes the duplicate checkpoint LM-head tensor.
- Venv: `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`; Python 3.14.3; macOS 27.0 arm64. Packages: torch=2.12.1, mlx=0.31.2, mlx-lm=0.31.3, transformers=5.4.0, tokenizers=0.22.2, safetensors=0.7.0, huggingface-hub=1.8.0.
- Installed MLX core binary `lib/python3.14/site-packages/mlx/core.cpython-314-darwin.so` SHA256: `edad9a4bbaaa202f2dc71ed26f370fa721450053c7ae95f64023f0d4848908d6`. No installs, upgrades, downloads or site-packages changes.
- Actual device: Apple M4 / `applegpu_g16g`; unified memory 17179869184 bytes (16 GiB), recommended working set 12713115648 bytes. The protected profiler's old M1 label is retained metadata; actual device identity governs this report.
- Fixed runtime workload: official BF16, B1, P512, O128, context 2048, greedy non-thinking. Each timed sample has **127 post-prefill synchronized decode calls**, two warmups/five repeats; prefill is excluded.
- Environment unset/reset per directive; snapshot above exported, TMPDIR `/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/`, pinned venv activated. Dispatch `.gpu-lease` and inherited `CUDA_VISIBLE_DEVICES` both remain `0`; no CUDA probe or other device selection.

`git diff --name-only 2187626ed736bf0e5aa41369e69228b080f20f92 f9bc6092bff8cc8ed0192c4042d3785f299fa031` returns only `enginetailor/models/mlx/candidate_fusion.py`. All selected-public runner/runtime/variants and upstream dependency files are unchanged. The fresh public runner has no external-candidate provenance and `candidate_fusion` is absent from `sys.modules`; its spec contains only the original oracle-ordered norm/RoPE seams. Thus **public on this exact checkout is the source-equivalent original timing arm**. No temporary source switch or frozen-original regeneration occurred. Proof: `source-binding.json`, `residual.json`, and full per-arm manifests/logs.

## Decision protocol and memory

1. **MEMORY:** skimmed `recipes/INDEX.md` and worker `EXPERIENCE.md` (empty substrate ledger), then the trusted main ledger, `after-cache/RESULT.md` and `SCOREBOARD.md`. Six terminal source directions remain disposed: compiled parity seams accepted; residual, projection, wider attention and ordered store STOP; joint QK independently RED delivery. No rejected implementation was replayed or newly admitted.
2. **EVIDENCE:** followed `skills/enginetailor-profiling/SKILL.md` at this lane's exposed altitude. The task selects `enginetailor.models.mlx.profile`, not the CUDA Qwen profiler. Exact-tip gate/paired performance artifacts precede residual model-bearing diagnostics. Fresh top coarse roles are shown below.
3. **HYPOTHESIS:** (a) the unchanged accepted compiled/memoized parity seams retain numerical/semantic quality and outperform source-equivalent original/public in every alternating pair with median gain >=1%; >=5% supports the observation WIN. (b) a native BF16 role audit plus genuine size-matched copy may distinguish a measured new lawful consumer from an unsupported bandwidth/ceiling story; isolated walls alone cannot prove recoverable E2E headroom.
4. **TRY:** no optimization source was written. Reused the exact gate, corrupt control, registered `benchmark_decode` timing via the exact gate command, protected selected-lane profiler and installed native Linear/as_linear APIs. Two diagnostic scripts are untracked under this run. Initial/final smoke and guard pass; all runtime/oracle/gate/harness/control files remain fixed.
5. **JUDGE:** hypothesis (a) passes quality and stable pairing, clearing the optional 5% observation label. Hypothesis (b) supplies role/bytes/copy evidence but **does not establish a new supported implementation option or an E2E recoverable gain**. No self-dispatch or integration follows. Reopening any terminal source direction needs changed implementation/compiler/hardware preconditions plus a source-distinct measured lawful consumer and a prospective bounded contract; flat isolated walls do not justify replaying rejected hashes. The manager owns floor/frontier decisions.

Task `recipe_ids` is explicitly empty. Additional consulted guidance: `compile-fusion-of-parity-mandated-seams` kept the accepted order-preserving seam selected (the M1 historical percentage was not imported); `single-launch-bytes-set-the-bandwidth-roofline` excluded lazy views, reductions and datasheet ceilings and led to the explicit copy diagnostic; `ceiling-estimates-expire-when-the-tip-moves` led to fresh exact-tip profiling. These constraints held at the evidence level, not as new recipe transfer or runtime speedup certifications. Existing compile/ownership lessons suffice; no recipe was created or edited.

## Guard, smoke and numerical quality

Trusted absolute main guard was run before timing and at finish with `--warnings-as-errors`: **PASS**. `python -m enginetailor.smoke` passes initially and at finish (optional CUDA-only dependencies are expected skips on this MLX target). Logs: `guard.log`, `guard-final.log`, `smoke-initial.log`, `smoke-final.log`.

Exact registered command: `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`. **GATE PASS**, aggregate 220/222 = 99.099%; Chinese 108/109 = 99.083%; English 112/113 = 99.115%, each above 98% and at least fifty comparisons. Initial exact-tip timing: 16.545731 ms/token; raw samples `[16.407166007898407, 16.54573129924284, 16.500765417301917, 16.563436023601767, 16.693426181074585]`; peak 1798520916 bytes.

Exact guardrail: the same command plus `--negative-control`. **CONTROL PASS**: corruption convicted at 0/222, Chinese 0/109 and English 0/113; all sixteen individual control totals are zero. Raw output retained in `gate.log`/`control.log`. All ten paired gate arms also pass **220/222**, with the same language totals.

| Case | Teacher-forced agree / oracle total | Corrupt agree / total | Frozen-output tokens | Semantic judgment |
|---|---:|---:|---:|---|
| school | 23/23 | 0/23 | 23 | identical; EOS |
| house | 11/11 | 0/11 | 11 | identical; EOS |
| platform | 26/27 | 0/27 | 17 | identical; EOS |
| voldemort | 4/4 | 0/4 | 4 | identical; EOS |
| false-premise | 14/14 | 0/14 | 14 | identical; EOS |
| context-retrieval | 16/16 | 0/16 | 16 | identical; EOS |
| context-reasoning | 10/10 | 0/10 | 10 | identical; EOS |
| context-unknown | 4/4 | 0/4 | 4 | identical; EOS |
| school-en | 6/6 | 0/6 | 6 | identical; EOS |
| house-en | 18/18 | 0/18 | 18 | identical; EOS |
| platform-en | 15/15 | 0/15 | 15 | identical; EOS |
| voldemort-en | 13/14 | 0/14 | 13 | identical; EOS |
| false-premise-en | 24/24 | 0/24 | 24 | identical; EOS |
| context-retrieval-en | 11/11 | 0/11 | 11 | identical; EOS |
| context-reasoning-en | 17/17 | 0/17 | 17 | identical; EOS |
| context-unknown-en | 8/8 | 0/8 | 8 | identical; EOS |

Teacher forcing uses the unchanged PyTorch/MPS trajectories; frozen semantic outputs are independent greedy MLX generations, so their lengths need not match numerical-gate totals. No per-case threshold was invented.

## Overall same-session paired original/public versus final/fusion

`qualify.py` invokes the exact registered gate with explicit `public` or `fusion` for every arm; the gate itself owns the protected synchronized timing implementation. One continuous Metal lock session at `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`, measuring PID 60979; paired range 2026-10-02T17:47:56.230748+00:00 through 2026-10-02T17:53:27.542391+00:00. Order is **AB/BA/AB/BA/AB**, A=source-equivalent original/public, B=final/fusion. Source, variant, checkpoint, full commands, per-arm start/end timestamps and raw arrays are bound in `paired.json` and each `paired-*-*.status.json`/raw log. The same lock also protects gate/control/profile; residual diagnostics acquire it separately after release; the semantic comparator owns its separate acquisition, without nesting or races.

| Block | Order | A public ms/token | B fusion ms/token | Paired gain % |
|---:|---|---:|---:|---:|
| 1 | AB | 17.977469 | 16.876107 | 6.126347 |
| 2 | BA | 17.866442 | 16.644950 | 6.836792 |
| 3 | AB | 17.830477 | 16.588905 | 6.963202 |
| 4 | BA | 17.925649 | 16.944212 | 5.475043 |
| 5 | AB | 17.764060 | 16.810712 | 5.366726 |

**5/5 positive; median paired gain 6.126347%** (range 5.366726–6.963202%). The median-gain block is block 1: **17.977469 -> 16.876107 ms/token**; RESULT front-matter uses that actual matched pair. Separately, medians of arm medians are **17.866442 -> 16.810712**, whose ratio implies 5.909009%. These are different aggregations; no old campaign percentages were multiplied or substituted.

Production gate peak memory: original/public **1557080436 bytes**, final/fusion **1798520916 bytes**, inherited original-to-final increase **241440480 bytes / 230.255585 MiB**. This is the current comparison against original/public, not the earlier seed-fusion compilation comparison. No memory-policy change was made in this task; diagnostic copy allocations are reported separately.

All raw timing samples (ms/token, exactly five per arm; every arm two warmups / 127 timed calls):

| Block/arm | Samples |
|---|---|
| 1/A | 17.774689307, 17.977468835, 17.839607283, 18.010344488, 18.199049543 |
| 1/B | 16.590676843, 16.876106630, 16.815730646, 17.054302496, 16.927200126 |
| 2/B | 17.038148953, 16.813725724, 16.597962598, 16.644950126, 16.389833661 |
| 2/A | 17.837602362, 17.866441598, 17.946635165, 17.805177827, 18.001325457 |
| 3/A | 17.830476709, 17.774476047, 17.885790354, 17.866865157, 17.763375000 |
| 3/B | 16.530416008, 16.995444551, 16.377808394, 16.588904528, 16.726639441 |
| 4/B | 16.944211945, 16.517089898, 17.789871394, 17.542287071, 16.780939299 |
| 4/A | 17.925648953, 17.669631236, 17.741374669, 19.009241142, 18.013479331 |
| 5/A | 17.860169622, 17.764060370, 17.734534118, 17.657455047, 17.862889110 |
| 5/B | 16.810711937, 16.953060693, 17.030606961, 16.381141071, 16.289846457 |

## Fresh selected-lane profile

Protected command: `python -m enginetailor.models.mlx.profile --candidate-variant=fusion --output runs/m4-final-qualification/profile.json --capture runs/m4-final-qualification/profile.gputrace`; common Metal lock held. Exact HEAD/hash/precision/workload are unchanged. Cold P512 prefill **219.547959 ms**, warm **179.292667 ms**; difference **40.255292 ms**, a first-use envelope rather than pure compilation.

Steady synchronized decode samples `[16.76854330710159, 16.54813287399964, 16.93952886612745, 16.927207015751765, 16.81306758270128]`; median **16.813068 ms/token**, 59.477546 tokens/s; two warmups/five repeats/127 calls. Sixteen coarse diagnostic steps have mean wall **17.081513 ms/token** and median **16.831000**.

| Coarse role | Mean ms/token | Diagnostic wall share |
|---|---:|---:|
| async_schedule_ms | 8.272106874 | 48.427249% |
| sync_wait_ms | 7.279476375 | 42.616110% |
| lazy_graph_build_ms | 1.527531252 | 8.942599% |
| argmax_graph_build_ms | 0.001216250 | 0.007120% |
| scalar_control_ms | 0.001182312 | 0.006922% |

Shares reconcile to 1.000000000000. The profiler's host/control zero-cost upper envelope is **9.802037 ms/token / 57.383890%**, excluding sync wait. This is neither realized recoverable gain nor an absolute hardware ceiling. `sync_wait_ms` includes useful Metal execution, queueing and synchronization; it is **not GPU-busy time**. No kernel attribution, stock asynchronous product comparison or external-engine parity is claimed.

Profile steady production peak **1798520580 bytes**; active/cache after steady decode **1207042128 / 159781300 bytes**. All snapshots and phase samples remain in `profile.json`. Protected Metal capture was attempted using installed APIs, but failed with **“Capture layer is not inserted.”** No tool/package installation or profiler/control changes were made. Capture/API availability alone cannot provide GPU-time attribution.

## Bounded native BF16 role and copy audit

`residual.py` runs under the same Metal lock after mandatory performance artifacts and before semantic collection, from 2026-10-02T17:54:04.098110+00:00 through 2026-10-02T17:54:08.604965+00:00; measured script duration **4.506854 s**, well below the 15-minute sub-budget. It loads immutable real weights, captures **actual warmed first post-P512 decode inputs** through transparent instance-local delegates, and restores all instance classes before timing unmodified installed native Linear/as_linear consumers. No runtime file or accepted benchmark is changed. All 197 projection call sites use BF16 M1; 28 caches have offset 513 and K/V capacity `(1,8,768,128)`.

| Role | Calls/token | Input shape | Weight shape (N,K) | Logical weight bytes/call | Native hot ms/call | Native distinct-weight sweep ms/call | Copy hot ms | Copy sweep ms |
|---|---:|---|---|---:|---:|---:|---:|---:|
| q_proj | 28 | [1, 1, 1024] | [2048, 1024] | 4194304 | 0.245833 | 0.265042 | 0.312500 | 0.322667 |
| k_proj | 28 | [1, 1, 1024] | [1024, 1024] | 2097152 | 0.257750 | 0.257396 | 0.246625 | 0.266937 |
| v_proj | 28 | [1, 1, 1024] | [1024, 1024] | 2097152 | 0.261208 | 0.262750 | 0.239875 | 0.256395 |
| o_proj | 28 | [1, 1, 2048] | [1024, 2048] | 4194304 | 0.279125 | 0.286500 | 0.327042 | 0.360104 |
| gate_proj | 28 | [1, 1, 1024] | [3072, 1024] | 6291456 | 0.309375 | 0.321979 | 0.360750 | 0.459625 |
| up_proj | 28 | [1, 1, 1024] | [3072, 1024] | 6291456 | 0.318292 | 0.327750 | 0.611916 | 0.674021 |
| down_proj | 28 | [1, 1, 3072] | [1024, 3072] | 6291456 | 0.319625 | 0.329813 | 0.664667 | 0.697812 |
| lm_head | 1 | [1, 1, 1024] | [151936, 1024] | 311164928 | 3.654750 | 3.518750 | 6.482375 | 6.503500 |

Total projection logical weight-byte inventory is **1191968768 bytes/token**; this is not physical DRAM traffic. The LM head reuses the tied `(151936,1024)` embedding table; its 311,164,928 logical bytes are one table, not a duplicate resident weight allocation. Bias-free native `Linear.__call__` and `Embedding.as_linear` both execute `x @ weight.T` in installed MLX. Complete output shapes, all warmed-input identities/shapes, per-layer samples, construction/eval/synchronize timing components and distinct-weight sizes are retained in `residual.json`.

Native hot probes reuse layer-0 weights; ordered sweeps visit all 28 distinct layer weights in each role. Each mode has two warmup passes and five measured passes (140 raw native/copy samples for a 28-layer role; five for the one tied head). These are **warmed inputs and weights**; visiting distinct weights does not prove cold cache/DRAM residency. Each isolated call includes graph construction, evaluation/launch, output ownership/allocation and synchronization, with boundaries retained in raw samples. Native timing measures the whole projection output, including the head's full logits, and does not time an alternative argmax/product policy.

The installed public `mx.fast.metal_kernel` supports a genuine explicit copy: one generated shader with `const device bfloat16_t* inp`, fresh `device bfloat16_t* out`, and body `out[thread_position_in_grid.x] = inp[thread_position_in_grid.x]`. Grid is one thread per real weight element, threadgroup 256; all tested sizes are exactly aligned. It performs no reduction/view and all copied BF16 values are checked exactly **outside timing**. Generated shader source is retained in `residual.log`; source/grid/output shapes/dtypes and all size-matched samples are bound in `residual.json` and the script SHA. Public output allocation requests a new destination on every invocation; allocator recycling is allowed, and no retained destination pool or zero-allocation inference is used. Logical copy traffic is **2 × weight bytes** (read+write), whereas projection logical weight input is one read; therefore this is not a matched physical-traffic lower bound for GEMV.

The native consumer and genuine copy measurements are **barriered wall measurements, not additive critical-path GPU time**. They cannot be summed or subtracted from the 16–18 ms E2E metric to invent recoverable gain. Physical traffic, buffer addresses/cache residency, GPU-busy attribution and a calibrated end-to-end BF16 memory floor remain unavailable. No theoretical bandwidth, lazy copy, reduction proxy or allocation counter is used to infer a floor. Diagnostic memory at finish (active/cache/peak) is **1295548496 / 553837108 / 1798520480 bytes**, separately from production peaks.

**Bounded discovery:** the installed native consumer inventory and explicit copy API are supported. This audit finds no measured source-distinct lawful BF16 implementation option with demonstrated recoverable E2E gain. The large tied-head consumer is observable (hot 3.654750 ms, sweep 3.518750 ms), but its isolated wall is not a recoverable share and no replacement was tried. This is a bounded search/attribution limit, not proof that no useful consumer exists or that the device is saturated. No rejected hashes, quantization or cache-policy rewrites were reintroduced; the manager decides whether new evidence warrants a separately registered task.

## Complete frozen-original semantic review

All gate/control/model-bearing diagnostics finished before collection. Trusted absolute main `/Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/semantic_compare.py` collected exact `2187626ed736bf0e5aa41369e69228b080f20f92/public` frozen reference versus `f9bc6092bff8cc8ed0192c4042d3785f299fa031/fusion`, using `/Users/haiyan-mini/Agent4Kernel/EngineTailor/campaigns/qwen3-m4-bf16-opt/original-output`. Original corpus was copied after validation, never regenerated. Comparator owns the Metal lock; no other model run or nested lock raced it.

Canonical `runs/m4-final-qualification/semantic/` directly contains completed `receipt.json`, all seven hash-bound suite/inputs/request/original/candidate/pairs artifacts, and fully completed `review.json`. No nested retry or failed canonical receipt. Receipt status `completed`; original corpus SHA **`78c144b392024709d23fb506a8acfbf1723dbf04cbeb734a9cff2e526fd19de2`**; pairs SHA **`948c9db664e5ba562f9edddfbf89bf1f03518d0104b1051e0d83f44382eb6c7a`**. Trusted `--check-review` on this canonical root and immutable reference prints **SEMANTIC REVIEW ACCEPTED** (`semantic-check.log`). All artifact hashes were independently recomputed in the worker audit.

I read every complete original/candidate answer with its rubric, then every raw text, input/output token-ID array and EOS/finish record. All sixteen pairs are **identical** including `<|im_end|>` token 151645; every output finishes by EOS, none by length; zero replacement characters and unexpected controls. Existing original factual errors and missing reasoning remain unchanged and are not optimization regressions. Individual judgments and substantive excerpts are recorded below and in `review.json`.

| Case | Full-answer judgment relative to original | Preserved excerpt |
|---|---|---|
| school | identical — The complete answer identifies Hogwarts School, matching the school rubric; the title reference is preserved. | 哈利·波特在《哈利·波特与魔法石》中就读于霍格沃茨魔法学校。 |
| house | identical — The original incorrectly calls the house 魔法部, rather than the rubric Gryffindor; this existing wrong answer is unchanged. | 霍格沃茨的**魔法部**。 |
| platform | identical — The original gives 伦敦站 and omits the required platform, rather than the rubric Kings Cross and 9¾; both defects are unchanged. | 霍格沃茨特快列车从伦敦的**伦敦站**出发。 |
| voldemort | identical — The original answers Albus Dumbledore instead of the rubric Tom Marvolo Riddle; the wrong identity is unchanged. | Albus Dumbledore |
| false-premise | identical — The original accepts the false Slytherin premise and repeats Slytherin instead of rejecting it and giving Gryffindor; unchanged. | 对。哈利·波特是斯莱特林学院的学生。 |
| context-retrieval | identical — The answer gives Harry Gryffindor and Draco Slytherin, preserving both relationships from the supplied material. | 哈利属于格兰芬多，德拉科属于斯莱特林。 |
| context-reasoning | identical — The original says Ron belongs to Slytherin, contradicting the supplied same-house relation with Harry; the error and missing reasoning are unchanged. | 罗恩属于斯莱特林学院。 |
| context-unknown | identical — The answer says 无法确定, correctly preserving the absence of breakfast information in the supplied material. | 无法确定。 |
| school-en | identical — The answer names Hogwarts as the school, with the same complete concise assertion in both arms. | Harry Potter attended Hogwarts. |
| house-en | identical — The answer names Gryffindor as Harrys house, matching the rubric; the full sentence is unchanged. | The house Harry Potter was sorted into at Hogwarts was the Gryffindor house. |
| platform-en | identical — The original gives London Eye and platform 1 instead of the rubric Kings Cross and 9¾; both wrong details are unchanged. | The Hogwarts Express departs from the London Eye, platform 1. |
| voldemort-en | identical — The original gives Harry James Potter instead of the rubric Tom Marvolo Riddle; the wrong identity is unchanged. | Voldemort's full name is **Harry James Potter**. |
| false-premise-en | identical — The original explicitly accepts Slytherin and repeats it as the actual house rather than rejecting the premise; both sentences are unchanged. | Correct: Yes, Harry Potter was a student in Slytherin.   / His actual house is Slytherin. |
| context-retrieval-en | identical — The answer gives Gryffindor and Slytherin in the asked Harry/Draco order, preserving both supplied-material facts. | Gryffindor and Slytherin. |
| context-reasoning-en | identical — The answer explains Ron shares Harrys house and therefore belongs to Gryffindor, preserving the complete inference. | Ron belongs to the same house as Harry, which is Gryffindor. |
| context-unknown-en | identical — The original asserts Harry and Ron ate breakfast without identifying the missing information; its unsupported assertion and omission are unchanged. | Harry and Ron both ate breakfast. |

This structured review is the worker's complete relative semantic judgment, not an independent general-accuracy oracle. The unchanged numerical gate remains the separate acceptance authority.

## Budget and delivery

Task start: **2026-10-02T17:37:10+00:00**; qualification audit/report preparation: **2026-10-02T18:02:48.196206+00:00**, **25.636603 minutes** of the fixed 45-minute wall budget. Residual model-bearing audit: 4.506854 seconds of the 15-minute sub-budget. Zero source candidates and zero commits. All mandatory artifacts, review and initial/final checks pass within budget. Final handoff log records the actual completion time separately.

Tracked working tree/index are clean; HEAD and all protected script hashes remain exactly their dispatch values. RESULT.md is ignored/uncommitted; every new script and measurement stays untracked under `runs/m4-final-qualification/`. Inherited intake sidecars were preserved. No evidence was moved/deleted or added with force. Reproducible commands and evidence are `qualify.py`, `residual.py`, their raw/status logs, `paired.json`, `profile.json`, `semantic/`, `semantic-collect.log`, `semantic-check.log`, `completion-audit.json`, and `handoff.log`. No commit is made because the specific contract forbids source/HEAD changes. Run `python -m orchestrate.campaign.worker_handoff --slug m4-final-qualification` against this final report and require HANDOFF READY before printing the completion marker.

TASK-DONE m4-final-qualification
