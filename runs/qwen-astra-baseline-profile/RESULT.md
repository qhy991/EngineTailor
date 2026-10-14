---
slug: qwen-astra-baseline-profile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none introduced; same-source calibration only
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_before: 229.01166266563197
metric_after: 230.0017303909085
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
fp8_baseline_attr:
recipe_outcomes: feedback-rollout-gate-length-must-match-production=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: qwen-astra-calibration
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Unchanged-source full40 calibration and complete semantic/numerical/control checks pass; no source candidate or gain is claimed and independent supervisor full40 remains required.
direction_evidence: RESULT.md,runs/qwen-astra-baseline-profile/analysis.json,runs/qwen-astra-baseline-profile/gate.log,runs/qwen-astra-baseline-profile/control.log,runs/qwen-astra-baseline-profile/occurrence-review.json,runs/qwen-astra-baseline-profile/profile-analysis.json
direction_reopen_trigger: Manager proceeds only after independent same-source full40 confirmation; any source experiment needs its own bounded contract and complete quality/meaning/worker40/independent40 evidence.
summary: Complete passing worker calibration and focused profiles on immutable df22b0b8; archive only, zero source changes and zero admitted gain.
---

## Outcome and exact authority

**STOP / TESTED_STOP, archive only.** Worker quality, corrupt control, semantic review, all40 arms and all1920 primary answer joins PASS. This is A/A calibration, not optimization admission. HEAD remains exactly `df22b0b8cf10bd820643a0b5325a33b53b99b32b` and equals `.task-base`; no runtime, oracle, environment, dependency, source/test/recipe commit or variant change. Existing VERDICT docstrings are untouched. RESULT.md and every runs/** artifact remain uncommitted for supervisor custody.

Read `.task-contract.json` before TASK.md, then PHILOSOPHY/ARCHITECTURE, controller campaign OBJECTIVE/PLAN/OPTIMIZATION-COVERAGE, original adoption and bridge integration/review receipts. Contract v2 has warnings=[]; no legacy ambiguity. Target is Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca, Apple M4/applegpu_g16g,16GiB, MLX0.31.2/MLX-LM0.31.3, selected fusion, BF16, fixed16 bilingual real questions/four equal categories, B1/concurrency1, context2048, max160 new tokens, exact no-thinking chat template, greedy normal checkpoint EOS, fresh request KV. Prompt lengths30–88, all actual answers finish at EOS. No shortened acceptance set.

Used immutable `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv` and the task-pinned local checkpoint/TMPDIR. Inherited CUDA_VISIBLE_DEVICES=0 matches `.gpu-lease`; no CUDA command, device selection, vendor probe or package mutation. All model jobs used the one common `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`: semantic adapter and archived diagnostic scripts own their lock; benchmark/control use the exact wrapper below, with no nesting. No resident model between jobs or parallel model/build. CPU-only binding audit rehashed actual checkpoint files, all frozen artifacts, ten runtime source blobs, intake/controller, all41 installed package versions and retokenized all16 prompts. See `runs/qwen-astra-baseline-profile/bindings-audit.json`.

Exact benchmark, invoked **once**:

```sh
PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=calibrate
```

Exact guardrail is that command plus `--negative-control`, invoked once. Absolute controller bench SHA256 `0bdc5fd84557341670deacdf7532d9da145fddf6d763963230f10b5758370be3`; trusted gate SHA256 `84427409118efcb4c479513a7d40b3e7fecc92f2de03ca526aea027cea31c6c6`. The old worktree gate was not substituted.

## Invocation history and preserved failure

Dispatch began15:14:23Z; hard deadline remains2026-10-07T16:44:22Z, without extension. Initial semantic parent invocation omitted PYTHONSAFEPATH, so adjacent profile.py shadowed stdlib profile through torch/cProfile before candidate/model collection. The pinned venv's ordinary AutoTokenizer import succeeds: this was an invocation error, not missing packages. No installation or collector edit occurred. Controller atomically preserved all6 failed files with identical hashes/sizes in `semantic-import-failed-20261007T151710Z`, released canonical semantic/, and explicitly directed recovery. `controller-semantic-recovery.json` preserves the custody receipt; both import diagnostic logs remain. The worker did not move/delete any evidence.

Recovered semantic collection ran15:43:06.324729–15:43:18.284295Z using PYTHONSAFEPATH=1 inherited by the child. Canonical full review then passed. The single benchmark began **15:49:55Z** and ended **16:03:33Z**, exit0. `gate-started.txt`, `gate-finished.txt`, the sole calibrate directory and controller-observed process lstart for83753/83757/83758 bind this history. My earlier compact message saying15:36UTC was a reporting error, **not a prior invocation or draw**. No restart, trimming, redraw or forgiven exit. Control start/finish and exit0 are separately recorded in control-*.txt.

## Complete quality, meaning and calibration

Frozen original JSON SHA256 remains `2965375d2082ef7727b677ab1cfe7a35e45c2d9ed6a3b2f4d0038ede9a179144`; suite `502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a`; semantic inputs `92442b1598e3a6974da9c79b96d111a6cb5124138e9c2ba1c9bcec54ceff261b`. No original regenerated or replaced. Canonical semantic receipt, complete pairs/text/token IDs and identified case-specific review are in semantic/. I read every complete original/candidate pair and prompt/rubric, checking claims, contradictions, omissions, false premises, grounding, readability, refusals and truncation. All16 are identical, EOS terminated, with no replacement/control characters. Examples of preserved original errors: Chinese house says 魔法部; English platform says London Eye/platform1; both Voldemort names are wrong; both false-premise answers affirm Slytherin; Chinese Ron inference is wrong; English breakfast answer makes unsupported claims and omits Draco. These are baseline errors, not introduced regressions. Correct retrieval/English reasoning and Chinese unknown-information responses remain complete. No changed-answer excerpts are needed; review.json nevertheless includes full excerpts and individual assessments for all16. Trusted `--check-review` prints SEMANTIC REVIEW ACCEPTED.

| Check | Exact result |
|---|---|
| Teacher-forced overall |220/222 =99.099%, PASS|
| Chinese |108/109 =99.083%, PASS|
| English |112/113 =99.115%, PASS|
| Corrupt control |0/222; zh0/109,en0/113; CONTROL PASS|
| Registered same-source primary |229.011662666 →230.001730391ms|
| Candidate/base ratio |1.004323219673|
| Registered df9 t interval endpoints |0.999256965420,1.009415159943; contains1|
| Largest per-case median ratio |1.016604360382, below1.03|
| Aggregate TTFT |53.077270430 →53.264744924ms; ratio1.003532105036|
| Aggregate TPOT |16.381138591 →16.407793205ms; ratio1.001627152763|
| Full arm coverage |40/40, ten alternating ABBA/BAAB quartets|
| Full primary answers |1920/1920 =640 warmupHTTP+640 measuredHTTP+640 native|

Primary values above are the gate's geometric means across arm scores, distinct from its category score of per-case medians. Every per-case and quartet ratio remains in summary.json; no favorable samples selected. The sole directory is `realqa/calibrate-1791388235630071000-83758`, receipt SHA256 `e45903fc6a12a5f1656a77db22e44e4052e3ea8090ce7c3a17b4990547af1ea6`. `gate.log`, `gate-measurement.json`, `control.log`, `control-measurement.json`, `analysis.json` and raw arms preserve complete telemetry and source/environment/protocol bindings.

Trusted gate joined all1920 primary occurrences to the exact reviewed output. Additional CPU audit verified receipt artifact hashes and every full prompt/token/raw-text/finish join, plus32 plain/instrumented native and1 consumer answer: **1953 occurrences across16 unique complete answers** in occurrence-review.json. Numerical reference trajectories remain independently recorded; semantic joins do not replace teacher forcing.

All40 server leaders exit0. Lifecycle term-to-reap min/median/max405.340/461.032/515.346ms, with full termination, runner-close, source-validation and reap events retained in lifecycle-analysis.json and raw logs. Group cleanup occurs after successful leader exit and is not a forgiven SIGKILL. Primary max allocator1,348,834,536bytes; quality including fixed-shape diagnostic max1,798,520,964bytes, all below16GiB. Host counters are valid nonnegative/nondecreasing; swap is telemetry only. No OOM, timeout or nonzero model exit in completed jobs.

## Reuse, measured path and limits

Consulted recipes/INDEX.md and EXPERIENCE.md, repository profiling skill, Metal KernelWiki measurement/MSL pages, installed0.31.2 fast.pyi, prior profile scripts and `runs/m4-bf16-head-gemv/RESULT.md`. Recipe outcomes: feedback-rollout-gate-length-must-match-production **HELD** as full declared output/trajectory discipline; ceiling-estimates-expire-when-the-tip-moves **HELD** as fresh source-bound attribution rather than importing old absolute headroom. Their original CUDA/Oasis numerical effects are not transferred. Prior rejected row-per-SIMD head, projection/residual fusion and unchanged full-step confirmation are not retried. No new recipe is warranted for this measurement-only result.

Reused archived native_diagnostic.py with only current worktree destination updated; consumer_diagnostic_v2.py is byte-identical. Hashes/adaptation are in evidence/profile-adaptation.json. The native script retains an explicitly documented historical failure-reason literal; current gate evidence supersedes that label. A separate complete-head wrapper executes the unchanged consumer observer once and adds a bounded public mx.compile comparison without changing selected runtime. Three warmup pairs and ten alternating-order measured pairs retain every construction/eval/sync sample, first-use compiler cost and full-output bit comparison. These diagnostics are **not acceptance draws or runtime candidates**.

Selected scopes:

- **Local:** compiled ordered RMSNorm/RoPE and cached FP32 norm weights/BF16 RoPE tables are selected. Preparation observes four RMSNorm body traces (width1024/128, lengths1/512) and two RoPE body traces. Arithmetic preserves FP32 square/mean/rsqrt/weight multiplication before final BF16 norm cast and the existing RoPE BF16 stages.
- **Block:** explicit hidden/K/V/int32 offset/weights feed the complete compiled decoder body;28 private wrappers installed. Observed6356 block calls include448 public prefix fallbacks and5908 eligible single-token calls. Actual KV is BF16[1,8,256,128], hidden[1,1,1024],16Q/8KV heads, dim128; mask compares capacity arange to the dynamic index.448 initial cache allocations, zero growth;896 entire KV arrays and offsets bit-match plain execution. Final offsets35–95; RoPE table capacity1024. No decoder-body retrace occurred in instrumented requests after each preceding plain request warmed the same shapes. First plain decoder trace count is unobserved; source creation count1 does not establish physical kernel count.
- **Full step:** source still leaves embedding, block wrappers/host offsets, final norm/head, argmax and eval/sync/item outside one compiled step. Full-step compilation is not enabled or declared saturated. The compiler-only complete-head diagnostic below is a local boundary, not whole-step qualification.

Instrumented195 decode samples have median construction2.771792ms, eval14.982000ms, sync0.061958ms and scalar readback0.002083ms. Array creation median0.002792ms; argmax construction0.002000ms. Instrumented prefix means: model construction26.305695ms, cache eval28.339570ms, sync0.053857ms, allocator clear0.957635ms; final-prompt-token total mean17.897578ms. Instrumented runner preparation6248.4935ms includes model load/install/parity checks. Python tracing visibly adds frontend overhead; these are API walls, **not physical GPU busy, idle gap, kernel counts or additive recoverable model shares**. Prefix N−1 uses cache-only evaluation, so lazily constructed final norm/head are dead for that stage; deleting them is not a measured device saving. Per-request state is fresh; no cache reuse across requests. Native observer peak1,380,734,184bytes, final cached0bytes; it retains2,097,528bytes of diagnostic arrays after runner close, released on process exit.

| Real selected consumer | Median completion ms |
|---|---:|
| Ordered compiled M1 final norm |0.1655415|
| Native BF16 tied head |3.5578335|
| Ordered norm + native head |3.5348755|
| Prefix residual + ordered norm, both outputs |0.1892085|
| Same prefix expression fully compiled, both outputs |0.1883330|
| Prefix native gate/up projections |0.3786250 /0.3735830|
| Complete norm/head/full logits/argmax native |3.9790000|
| Same complete expression mx.compile |3.8257085|

Both compiler comparisons preserve all captured output bits; complete-head diagnostic peak1,287,015,232bytes. Input is the real first question's **final prompt token**, not a sampled steady decode state. M1 hidden strides[1024,1024,1]; tied W[151936,1024] strides[1024,1],311,164,928bytes; prefix[1,31,1024] strides[31744,1024,1]. Transpose views/output temporaries are inside measured expressions; no prepacking or promoted-F32 weight baseline. Nonadditive norm/head timings illustrate the limits. No physical bandwidth, occupancy, register or spill measurements exist.

## One falsifiable next MSL nomination

Nominate a **fixed M1 BF16 full-logits head with TM8/BM4**, SN32/SM1/TN4: four SIMD groups ×eight output rows,128 threads,32 outputs/group. This differs from the old rejected one-row/SIMD32 kernel (median consumer gain−4.237872%,1/8 positive) **and** the v0.31.2 native source-inferred TM4/BM8 configuration (eight groups×four rows,256 threads,32 outputs/group). Multiple rows/SIMD alone is not novel. The specific hypothesis is that doubling per-lane independent row accumulators while halving SIMD groups for the same32 outputs amortizes vector loads, address/control work and non-accumulator state. All weight bytes and output reductions remain required; greater register lifetime/spills or lower concurrency can negate any benefit. This is untested, not asserted faster.

Retain native adjacent-K order: each lane consumes4 consecutive values per128-wide step and the same FP32 accumulation plus shuffle-down16/8/4/2/1 reduction, final BF16 logit cast, original ordered norm, tied embedding lookup and unchanged argmax. Preserve all151936 logits. Actual K1024 and N151936 divide the stated tiles; unsupported strides/shapes/tails retain native fallback. No duplicate table, transpose materialization, precision change, cached output or work moved outside client timing. Compare the complete norm/head/argmax consumer against **both** selected native and the public same-expression compiler baseline, including any conversion, temporary and first-use costs, on multiple real warmed states under a prospective fixed filter. The observed3.557834ms head wall is only an isolated ceiling envelope; true recoverable model/device time is unknown. A flat/slower consumer, changed meaning/numerics/state, or failed worker40/independent40 rejects the trial. No positive effect-size floor is invented.

Upstream [v0.31.2 GEMV source](https://raw.githubusercontent.com/ml-explore/mlx/v0.31.2/mlx/backend/metal/kernels/gemv.metal) was retrieved and hashed6590b892cb13af0d8be90a4b0e27d6f6cc49c3a93854cd4f2fe3c92b5fbd446c in evidence/native-gemv-v0.31.2.metal. Native tile selection is inferred from version-tag matmul.cpp and actual layout, not observed installed binary dispatch. An attempted exact-intake-commit GEMV URL returned a cache miss; it does not establish the tag's immutable commit. No new dependency/intake admission was made. Installed public fast.metal_kernel accepts source/header, ensure_row_contiguous and atomic_outputs; no compile_options or M5 API was assumed. Source selection/dispatch belongs to the manager after independent calibration, not this worker.

## Completion boundary

CPU smoke passed initially and after evidence authoring; trusted oracle guard passed. Final smoke/guard/binding audit and worker_handoff are recorded beside this report. No worker-owned source exists to commit, as required for this zero-source measurement task. The complete worker measurement is ready for archive. **Supervisor independent full40 is pending at handoff** and is mandatory before phase completion; the worker's gate field named independent_measured_answer_review refers to this draw's1920 joins and is not a second draw. No final source qualification, delivery, saturation or speed admission is claimed. Physical profiling and first-plain block compilation counts remain explicitly unmeasured diagnostic limits, not substitutes for acceptance. Preserve all failed and successful evidence.

TASK-DONE qwen-astra-baseline-profile
