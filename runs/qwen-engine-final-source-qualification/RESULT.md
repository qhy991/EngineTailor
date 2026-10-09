---
slug: qwen-engine-final-source-qualification
candidate_commit: d77067686dc74e8a7481c1455f15aabdab9e5021
base_commit: d77067686dc74e8a7481c1455f15aabdab9e5021
change_class: measurement
integration_policy: archive_only
verdict: STOP
gate: PASS
successful_source_qualification: true
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_before: 213.1665518127681
metric_after: 214.40834922930142
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
recipe_outcomes: none
direction_id: qwen-engine-final-source-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Read-only final source qualification; no source-gain admission is requested.
direction_evidence: RESULT.md,runs/qwen-engine-final-source-qualification/qualify.log
direction_reopen_trigger: Only a separately registered manager task with new evidence and budget can reopen source work.
summary: Exact unchanged dispatch source passes full worker qualification, corrupt control, complete semantic joins, provenance and cleanup; independent supervisor verification remains required.
---

This archive-only task qualifies the unchanged dispatch commit. No runtime,
oracle, test, recipe, package, reference corpus, or other branch is edited or
committed. The rejected 60aadb1e source and decode_schedule.py are excluded.
There are zero source candidates and zero worker commits. RESULT.md and all
runs/** artifacts remain uncommitted for the supervisor.

The contract is v2 with no legacy warnings. Its exact Metal realQA authority,
ten counterbalanced ABBA/BAAB quartets, 40 fresh-process arms, and all 1,920
complete warm HTTP, measured HTTP, and native answers are required. There is no
gain threshold or A/A interval test in qualify mode. All descriptive intervals,
gain/calibration flags, per-case ratios, and TTFT/TPOT flags are retained.
The task deadline is 2026-10-09T20:13:39Z and is not extended. The final ten
minutes are reserved for report, handoff, and supervisor observation.

The reference model is Qwen/Qwen3-0.6B at
c1899de289a04d12100db370d81485cdf75e47ca, on Apple M4 with 16 GiB unified memory.
The workload retains all 16 bilingual questions, four equally weighted
categories, BF16, batch/concurrency 1, context 2048, output limit 160, native
no-thinking template, greedy generation, checkpoint EOS, and fresh request KV.

The selected implementation is the accepted standalone MlxRunner fusion path.
engine.py imports prefill_schedule.LazyPrefillSession; fusion enables its async
prefix by default. The registered selected_stream consumes
Session.prefill_top1/decode_top1. The inherited top1 boundary evaluates logits
and all cache roots, synchronizes, and reads the scalar. kernels.install retains
the accepted local RMSNorm/RoPE and decoder-block compilation. This is no claim
of full-step graph completion or physical overlap. The full source selection and
execution evidence are listed below.

Before collection, trusted guard and task-root safe-path CPU smoke passed.
provenance-before.json records all 289 importable repository runtime blobs,
including prefill_schedule.py, plus installed package files, checkpoint files,
trusted producers, suite, task contract, environment, and frozen-corpus hashes.
The pinned environment is enginetailor-mac-venv, SDK 15.4, PYTHONNOUSERSITE=1,
MLX 0.31.2, mlx-lm 0.31.3, torch 2.12.1. No CUDA probe or package mutation was
performed. The dispatch-owned CUDA_VISIBLE_DEVICES=0 is preserved; this task's
model commands use the common Metal lock.

The registered gate_semantic_realqa adapter collected fresh candidate answers
against the unchanged df22b0b8cf10bd820643a0b5325a33b53b99b32b frozen originals,
with runtime mlx-m4 and fusion/fusion. The original corpus was reused, not
regenerated. The named Codex worker read every complete original/candidate
pair and prompt. All 16 outputs, token IDs, EOS finishes, and character
diagnostics are identical. Each case has its own substantive reason in
semantic/review.json; semantic/pairs.md retains all full pairs. The trusted
--check-review printed SEMANTIC REVIEW ACCEPTED.

The review preserves the original model's errors. Chinese house names the
Ministry of Magic; Chinese platform omits the platform and claims a London
station; both Voldemort answers give wrong names; both false-premise answers
accept Slytherin; Chinese context reasoning also says Slytherin. English
platform says London Eye/platform 1, and English unknown-context asserts that
Harry and Ron ate breakfast without support. None is a newly introduced error.
No answer changed, so there are no changed-answer excerpts to explain. All
unchanged text remains available in the full pairs.

Memory consultation covered recipes/INDEX.md and EXPERIENCE.md, including the
accepted M4 compilation history and the prior realQA calibration failure.
Consulted mlx-padded-batch-retains-m1-projection-reduction and
compile-fusion-of-parity-mandated-seams. Their scheduling/arithmetic and
compiler-scope cautions apply; no new speed transfer is tested. The contract
declares recipe_ids: none, so there is no new recipe outcome or recipe draft.
The final-source decision and yield-recovery terminal audit were read on trusted
main. They exclude the failed confirmation candidate and preserve the five STOPs,
stale planning binding, unresolved common mechanisms, and unknown physical
GPU/copy/traffic attribution. No supplemental profiling, optimization, or
source hypothesis is authorized. The falsifiable qualification claim is that
the exact accepted source still satisfies the registered quality, complete
meaning, resource, and cleanup requirements.

This worker result does not assert independent verification, campaign source
promotion, search saturation, or public hardware delivery. The supervisor must
repeat the complete authority and archive its own green evidence before
finalization. Existing delivery f09c886f remains historical. No target is
published and no campaign state is changed by this worker.

The exact registered benchmark ran once and printed GATE PASS. Its registered corrupt control ran once and printed CONTROL PASS. Both exited 0.

```sh
PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=qualify
PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=qualify --negative-control
```

Both model commands ran through the common Metal lock. Semantic collection used the registered adapter's own common-lock context without a nested lock. No additional model experiment ran.

| Numerical authority | Original session | Selected stream |
|---|---:|---:|
| Overall | 220/222 = 99.0991% | 220/222 = 99.0991% |
| Chinese | 108/109 = 99.0826% | 108/109 = 99.0826% |
| English | 112/113 = 99.1150% | 112/113 = 99.1150% |
| Corrupt control overall | 0/222 | 0/222 |
| Corrupt control Chinese | 0/109 | 0/109 |
| Corrupt control English | 0/113 | 0/113 |

The primary equal-category complete-answer E2E metric was 213.166551812768 → 214.408349229301 ms. Candidate/base ratio 1.005825479682 has retained one-sided 95% lower/upper endpoints 0.998498941070 and 1.013205777158, Student t df=9. This is an unchanged-source fluctuation, not source-gain admission.

| Diagnostic | Base | Candidate | Ratio | Flag |
|---|---:|---:|---:|---|
| ttft_ms | 45.024355257 | 45.171059827 | 1.003258338056 | passed=True; availability_matches=True |
| tpot_ms | 15.792440765 | 15.823574649 | 1.001971442190 | passed=True; availability_matches=True |

Preserved flags: stable_positive_gain=False; gain_passed=False; calibration_passed=True; case_guard_passed=True. Qualify mode imposes no new gain or A/A threshold. All raw samples, ten quartet ratios, case/quartet ratios and intervals remain in the original summary and completion audit.

| Case | Median quartet candidate/base ratio |
|---|---:|
| school | 0.986628563288 |
| house | 1.017596836412 |
| platform | 1.004721770320 |
| voldemort | 1.008671463345 |
| false-premise | 1.003041639482 |
| context-retrieval | 1.009867891132 |
| context-reasoning | 1.007263616945 |
| context-unknown | 1.000187657173 |
| school-en | 0.996830851173 |
| house-en | 1.000657147881 |
| platform-en | 0.995844063600 |
| voldemort-en | 1.002755453834 |
| false-premise-en | 1.002108127052 |
| context-retrieval-en | 1.003341451250 |
| context-reasoning-en | 0.996158517910 |
| context-unknown-en | 1.001702652936 |

All 40 arms completed in the prospectively fixed order. The worker audit rehashed all 43 draw artifacts and checked 640 warm HTTP, 640 measured HTTP, and 640 native occurrences against the exact full reviewed payloads. Every occurrence reached natural checkpoint EOS. All HTTP responses included DONE/closure and zero cached tokens. No output was shortened, trimmed, dropped, or redrawn.

Qualify mode uses the identical source for both arms and the trusted gate explicitly joins both to the one current candidate semantic collection. A separate accepted-base semantic collection is therefore unnecessary. The semantic request binds the registered adapter's current worker hash, original df22 commit, exact candidate, and immutable reference receipt. No historical evidence or request was copied or repaired.

The maximum paired allocator peak was 1,351,636,200 bytes; numerical collection peaked at 1,798,520,964 bytes; control peaked at 1,351,455,976 bytes. Every phase stayed below the enforced 17,179,869,184-byte acceptance limit. The unchanged host swap telemetry is retained in full, including nonzero historical usage and any increases; all counters were valid and nondecreasing. Host swap is not attributed to this process.

All 40 services logged HTTP close, runner close, source validation, and exit code 0 before the supervisor's residual process-group cleanup. Every recorded service PID was absent at the final audit. The common Metal lock was released. There is no resident worker model service.

Post-collection smoke and trusted guard both passed. The audit found exact before/after equality for all 289 repository runtime blobs, every inventoried package/checkpoint/frozen-reference file, trusted producers, task/suite hashes, environment, source HEAD, and dispatch base. Full inventories are in provenance-before.json and provenance-after.json.

Selected source files and adjacent reference/support closure are bound below. The complete 289-file inventory, Git blob identities in every arm, installed package file inventories, and checkpoint manifest retain the wider import closure.

| Source file | SHA-256 |
|---|---|
| `enginetailor/models/mlx/contracts.py` | `95e3ca533ab36a25a88452aa10779ac1288fae2cd8f8c816477b01542e0c1e84` |
| `enginetailor/models/mlx/m4/__init__.py` | `81c1cfa074a89870ae6d6e359fed2e26119b26b5d452a5582e06dbfe3fb2444c` |
| `enginetailor/models/mlx/m4/engine.py` | `7f5058910fb38c8a8f1c5650806037f67209da3489c933cdd9401ad0be6014ea` |
| `enginetailor/models/mlx/m4/kernels.py` | `a8c9a33bfc7a63ee7b29d3900a6f5c154d5a43c985848d1a2f0cad6abd72f976` |
| `enginetailor/models/mlx/m4/prefill_schedule.py` | `2b14dfbf5791230c9335fc9decfa8d9ce8517d66876a6d44fead3c5b2ca98f3b` |
| `enginetailor/models/mlx/m4/reference.py` | `0066891c853cc74b50a0bad603a830c6dca3810608f57efddbed73f6abe81b94` |
| `enginetailor/models/mlx/m4/runtime.py` | `d02bb56f886b1ad5bcf44434946407e15ed168a889c8b98f59274c6f02a91e37` |
| `enginetailor/models/mlx/m4/support.py` | `584b3cd5b59988f98cdabc812f2943760908ea8c8a58a1312d7dba589998f01f` |
| `enginetailor/models/mlx/snapshot.py` | `7d59eef113f966f9ec105ec1648649898d40db2fb1dc2adfaa6ed439e46a67c7` |

Execution records assert fusion and Session.prefill_top1/decode_top1 in semantic collection, numerical collection and every timed/native arm. The session class resolves to LazyPrefillSession through the exact bound engine constructor and new_session branch: fusion enables _lazy_prefill, no override is present, and trusted child environments strip task selectors. Qwen3 has no make_cache override; native make_prompt_cache creates fresh KVCache entries. All frozen prompts contain 30–88 tokens, within the accepted 2–513-token async-prefix range. The prefix uses native multi-token execution with accepted local seams; final-token/decode calls use the installed supported decoder-block path. This source-plus-execution proof does not claim separately instrumented internal kernel counts or whole-step graph capture.

| Evidence binding | SHA-256 |
|---|---|
| Full40 receipt | `b3386c1633de6b3b51ff8aeaea33479f8b3cdf9fe3e38a8eea43e2bd0fbd1a37` |
| Candidate semantic receipt | `26aac30f05a8ddc20c616fb3e442cccf5b108927ae122b7d1be7a3a2430ab005` |
| Complete semantic review | `7e6d4c45948bfc8ccd8c9c7c4cf1381e86aaf072d29b78ea076e4242132b4e6c` |
| Frozen original answers | `2965375d2082ef7727b677ab1cfe7a35e45c2d9ed6a3b2f4d0038ede9a179144` |
| Frozen original request | `9b4b709fa8bdc6ba2582779b6325875a11bde9225e70132fe9a959b06852a1f7` |
| Frozen original receipt | `84bea5b41fe71215c3bf92e8979c1251d6591b2303f124ddf506a72827fc9448` |
| Checkpoint manifest | `1db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f` |
| Semantic rendered inputs/settings | `92442b1598e3a6974da9c79b96d111a6cb5124138e9c2ba1c9bcec54ceff261b` |
| Suite | `502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a` |
| Semantic adapter | `b667f01dffec1d089149b4cb9769ca4924b1f99ec5e86b49813d7b64392d870e` |
| Tokenizer template/config | `d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101` |
| Completion audit | `a6cb2709cbb22818fb46693ea9a446c1b6f996b2419d3fe1bdbd807e6da8313b` |

The before/after provenance inventories also hash every trusted gate, benchmark, historical oracle/collector, lock wrapper, guard, and handoff producer. Gate logs retain the full numerical trajectories and exact package/hardware identities.

Observed costs below use the log creation time through its last write, including setup and lock wait within each invocation. They are elapsed costs, not GPU-busy measurements.

| Phase | Start UTC | End UTC | Elapsed seconds |
|---|---|---|---:|
| semantic-collection.log | 2026-10-09T19:31:00.969810+00:00 | 2026-10-09T19:31:13.046792+00:00 | 12.077 |
| qualify.log | 2026-10-09T19:31:58.857861+00:00 | 2026-10-09T19:45:26.560323+00:00 | 807.702 |
| control.log | 2026-10-09T19:45:41.400832+00:00 | 2026-10-09T19:46:04.467752+00:00 | 23.067 |
| smoke-before.log | 2026-10-09T19:29:32.375849+00:00 | 2026-10-09T19:29:36.287078+00:00 | 3.911 |
| smoke-after.log | 2026-10-09T19:46:15.706749+00:00 | 2026-10-09T19:46:18.423830+00:00 | 2.717 |

Worker dispatch start: 2026-10-09T19:28:42+00:00. Report finalized: 2026-10-09T19:47:59.281853+00:00; elapsed 19.288 minutes. The deadline remains 2026-10-09T20:13:39Z. Independent repeat/archive time is not charged as a completed worker result.

The worker recommends archive-only STOP with successful_source_qualification=true. No source integration or new speedup is requested. Reopening optimization requires a separately registered manager direction with new evidence, its full acceptance set, and budget; this same-source timing cannot reopen a failed candidate.

Primary evidence is under runs/qwen-engine-final-source-qualification/: qualify.log, control.log, semantic/pairs.md, semantic/review.json, semantic-check.log, realqa/qualify-1791574358120531000-25169/, completion-audit.json, provenance-before.json, provenance-after.json, smoke-before.log, smoke-after.log, guard-before.log and guard-after.log. Handoff output is retained in handoff.log. The report and evidence are untracked/ignored, and HEAD remains the immutable dispatch base.

TASK-DONE qwen-engine-final-source-qualification
