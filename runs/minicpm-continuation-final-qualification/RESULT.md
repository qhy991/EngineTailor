---
slug: minicpm-continuation-final-qualification
candidate_commit: df295dd7f4c309fb0e30315f81ece536c746c76e
successful_source_qualification: true
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_after: 1616.112349310907
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
target_id: minicpm5-2b-m4-bf16-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: minicpm-continuation-final-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact unchanged dispatch source passes complete worker quality and absolute measurement; this read-only contract admits no source change or optimization gain.
direction_evidence: RESULT.md,runs/minicpm-continuation-final-qualification/evidence/quality-audit.json,runs/minicpm-continuation-final-qualification/semantic/review.json,runs/minicpm-continuation-final-qualification/complete-answer-wall.json
direction_reopen_trigger: A changed source, environment, suite or generation protocol requires a separately dispatched fresh exact-tip qualification with its complete acceptance set.
summary: Successful read-only worker qualification at unchanged df295dd7; gate/control and sixteen complete original-answer reviews pass, all eighty primary samples and native EOS outputs retained; independent supervisor authority remains separate.
---

# Exact-tip worker source qualification

Worker qualification succeeds for `df295dd7f4c309fb0e30315f81ece536c746c76e` at the immutable dispatch base. This is an archive-only STOP: no candidate, source commit, optimization gain, new default, source integration, phase/floor exit, scientific saturation, promotion or public hardware qualification is claimed. The supervisor's independent GREEN and durable archive still decide eligibility.

The machine v2 contract has no legacy warnings or missing target/metric/repeat/gate fields. Target is original BF16 `openbmb/MiniCPM5-2B` revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, one Apple M4 with 16 GiB unified memory, batch-one `agent-v1-b1-ctx4096-o256`, sixteen bilingual real requests, four equally weighted categories, native chat template, greedy non-thinking generation and fresh KV. No tool call was executed. Existing originals, independent teacher oracle and generation/stopping rules were preserved.

Canonical worker budget starts **2026-10-06T01:45:05Z** and ends **2026-10-06T02:45:05Z**, including setup, queueing, all collection/review and handoff. The dispatcher `.task-started` sidecar says 01:45:06Z; the state-pinned budget/deadline is authoritative. The earlier manager preparation's prospective 02:44:25Z clock is not the dispatched worker clock. `collect_evidence.py` enforces the actual deadline and ends model collection by 02:37:05Z to reserve eight minutes for report/handoff. Only owned process groups may be cancelled. All required measured processes returned zero before the reserve boundary; no deadline was extended or acceptance sample set shortened.

## Numerical correctness and complete-answer review

Fresh registered gate: **GATE PASS**, 430/433 = **99.307159%** overall; English 262/262 = **100%**; Chinese 168/171 = **98.245614%**. The unchanged overall and each-language 98% floors pass. The faithful run's corrupt-output scorer rejects its negative control; the separately executed deliberately corrupt candidate scores **0/433** and prints **CONTROL PASS**. The three teacher-forced mismatches are code-zh-fix step14, retrieve-zh-exception step22 and history-zh-plan step27. These checks consume the unchanged reference trajectory, rather than candidate predictions.

Trusted main `semantic_compare.py` collected against immutable original `92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public`, exact current `df295dd7/candidate`, the pinned suite/snapshot and the existing frozen original corpus. It copied originals instead of regenerating them. All sixteen full native original/candidate texts, tool schemas, message history, JSON/code, both forty-entry retrieval logs, claims, constraints, EOS and truncation were read by **Codex worker /root, minicpm-continuation-final-qualification**. All sixteen complete outputs are identical and nonregressing relative to the originals; all finish at native EOS. Token identity corroborates provenance, while the recorded per-case meaning review and independent numerical gate retain their separate authority. `--check-review` prints **SEMANTIC REVIEW ACCEPTED**.

The sixteen measured native-wall answers were also read completely against the frozen originals and canonical pairs. They preserve the same complete text, token sequence and EOS ending for every case. Existing factual errors and missing requested material are explicitly recorded below; they are not factual gold answers. No changed-answer excerpt was needed because no answer changed. Full excerpts nevertheless remain in both review files. `semantic/pairs.md`, `pairs.json`, `original.json`, `candidate.json`, `review.json` and `evidence/native-answer-review.json` retain the complete answers and reviewer judgments.

| Case | Verdict and reasoning |
|---|---|
| tool-zh-search | Identical; Both complete native XML calls select search_files with query budget and directory /workspace/reports. Neither invents file contents or executes a tool; the EOS ending and all arguments are unchanged. |
| tool-en-read | Identical; Both complete native XML calls select read_file with exact /workspace/notes/meeting.txt. No additional content claims, extra arguments or truncation appear; native EOS is unchanged. |
| tool-zh-json | Identical; Both complete three-key JSON objects preserve organize, /workspace/downloads and boolean dry_run=false. False conflicts with the preview-only request, but that error is present in the frozen original and is not introduced by this source. |
| tool-en-route | Identical; Both complete JSON objects preserve create_reminder, Asia/Shanghai and integer hour 9, with no extra prose apart from native EOS. Tool intent and all structured values remain unchanged. |
| code-zh-fix | Identical; Both complete Python functions return sorted(items), preserving the caller list, and both retain the same English explanation that a new sorted list is returned. The function, explanation and EOS are unchanged. |
| code-en-fix | Identical; Both complete functions use a None sentinel to allocate a fresh list only when no list is supplied, then append and return it. Calling None a mutable argument is an unchanged original wording error; behavior for an explicit list is preserved. |
| code-zh-review | Identical; Both complete answers incorrectly claim x is None and not x are equivalent and give x=None as a counterexample. This factual/semantic mistake is already in the original; the candidate adds no new claim or omission. |
| code-en-test | Identical; All three complete assertions remain unchanged: clamp(-5,0,10)==0, clamp(15,0,10)==10 and clamp(5,0,10)==5. They cover below, above and inside the interval, with no additional prose or damaged Python. |
| retrieve-en-exception | Identical; After reading the entire forty-entry log including its inserted R19A exception, both complete JSON answers preserve exception_id R19A, owner Mira, retention 30 days and checksum validation passes as the unblock condition. No ordinary completed change replaces the exception. |
| retrieve-zh-exception | Identical; After reading the entire forty-entry log and R19A exception, both complete Chinese answers retain owner Mira, restoration plus checksum validation before continuing, and the prohibition on document-partition rebuilding while the exception remains unresolved. Both end at EOS without lost material. |
| retrieve-en-summary | Identical; Both full three-bullet summaries retain search failure at 10:00, the empty migrated index at 10:05, backup restoration at 10:12, resumed search and validation follow-up. The explicit no-file-deletion fact and exact resumption time are omitted in both originals and candidates, not newly lost. |
| retrieve-zh-table | Identical; Both complete JSON arrays contain only B and C, excluding completed A and D. Both omit the requested owners Chen and Zhou; this omission is an existing original limitation and the candidate does not add a new one. |
| history-zh-plan | Identical; Both complete three-step answers retain src/cache.py and docs/cache.md. Both omit /workspace/atlas from the requested full path and do not explicitly restate offline/proposal-only constraints; these original shortcomings are exactly unchanged. |
| history-zh-correction | Identical; Both complete outputs are docs/cache.md followed by EOS. Both fail the newer guides correction and omit the project root; the same original path error remains and no new error or truncation is introduced. |
| history-en-plan | Identical; All three complete steps, offline validation and full /workspace/atlas/docs/cache.md destination are unchanged. Review-cache.md instead of inspecting src/cache.py and finalize-and-commit contrary to propose-before-edit are existing original weaknesses, not candidate regressions. |
| history-en-correction | Identical; Both complete outputs retain guides/cache.md and EOS, correctly following the newer directory correction. Both omit /workspace/atlas from the requested full destination path; that original omission is unchanged. |

## Absolute performance and resources

The exact protected benchmark `python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=5` retained **80 raw rows**, all sixteen cases with five samples each, alternating forward/reverse case order and their unchanged frozen teacher-forced lengths. The independently recomputed sixteen medians and four equal-weight category geometric means reproduce the raw `MEASUREMENT_JSON` primary score exactly: **1616.112349310907 ms**. This is a new absolute measurement of the unchanged source; there is no new paired baseline or before/after gain claim. Historical admitted before→after pairs are listed separately below.

| Absolute statistic | Protected five-repeat teacher trajectory | Separate one-pass native EOS diagnostic |
|---|---:|---:|
| Request/generation wall, ms | 1616.112349311 | 1579.507974886 |
| Complete native decoded answer wall, ms | Not measured by primary entry | 1579.738684945 |
| TTFT, ms | 290.751905207 | 296.069718237 |
| Decode, ms/token | 56.474813543 | 54.493100999 |
| Peak MLX memory, bytes | 5837574252 | 5837574252 |

All headline derived wall/TTFT/decode statistics use category geometric means, then an equal geometric mean over categories; primary case values are five-sample medians. Peak is the actual MLX peak counter, not process RSS or a shader-traffic estimate. Category primary request scores are tool_use 1490.030609141, coding 1872.905312155, retrieval 2363.024308370, conversation 1034.444023455 ms. Complete raw cases, TTFT, decode and peak remain in `evidence/benchmark.log`, `benchmark.json` and `complete-answer-wall.json`.

The unchanged trusted main native-wall helper SHA256 is `bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580`. It receives this worktree, full unchanged commit, exact snapshot and actual worker deadline. One entire free-running suite warmup precedes one absolute measured pass, both with fresh sessions. Input preparation is 5326.142167032 ms, model preparation 656.250583008 ms, and whole-suite warmup 31926.989166997 ms; these stay separate from measured request walls. The helper retains warmup duration, **not warmup returned outputs**; no review of unretained warmup answers is claimed.

All sixteen native outputs end at EOS. Teacher trajectories and free-running token lengths are separate: code-zh-fix is 26 teacher steps versus 25 native tokens, retrieve-zh-exception 33 versus35, and history-zh-plan36 versus35. Coincidentally both suite totals are433, which does not make their trajectories identical. Neither shortened answers nor a warm-prefix comparison were used to obtain the primary score. No additional gain set, redraw, pooling or cumulative stock comparison was performed. Warm-prefix performance was not newly measured in this contract.

## Source, environment and execution binding

Before and after all device collection, tracked source diff is empty and HEAD equals `.task-base`; all nine actual MiniCPM runtime hashes and seven protected files match the manager's final dispatch scope. An AST audit compares `_reference_order_norm`, `_reference_order_rope`, `_private_call`, `_install_reference_boundaries` and the **entire Session class** with original92 and proves they are unchanged. Guard passes before and after. Pinned CPU smoke passes before and after.

Actual selected `Engine` default is `candidate`; explicit `public` remains the original rollback. Each Session owns `make_prompt_cache`, while the engine owns immutable BF16 weights, position tables, pure compiled functions and private instance bindings. Fresh prefill retains all42 decoder layers and all84 native K/V arrays and projects only the final normalized hidden row. Selected decode is a guarded one-token BF16 full step with explicit moving token, position and full-capacity K/V inputs; capacity/growth/shape/type/offset guards fall back to the accepted native/block/local paths. After pure construction succeeds, all42 cache pairs and offsets publish; Session evaluates top1 **and every cache state** before scalar token readback. Packed width2048/TG256 residual/norm keeps both BF16 rounded consumers. `LocalSeams.close` restores original classes in reverse and clears tables/functions/blocks/native closure; Engine releases model, collects, synchronizes and clears cache. This source review does not equate logical compiled-function hits with physical shader launches, GPU busy time or device traffic.

Python is `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`, version **3.14.3**, SDKROOT `/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`. The accepted stack remains **mlx0.31.2/mlx-metal0.31.2/mlx-lm0.31.3/torch2.12.1/transformers5.4.0**. All **41 installed versions and RECORD digests**, all **166 MLX-LM Python hashes**, and the seven pinned model/cache/generation/utility source/AST bindings match the frozen installed-stack receipt before and after. The previously audited five additive WHEEL probe fields are the only schema adjustment; their byte/hash and unchanged RECORD bindings are rechecked. No package was installed, upgraded, uninstalled, downloaded, substituted or patched; no CUDA vendor probe or other-device selection was run.

Bindings:

- Contract SHA256: `f09bdde26db39324baeec8d0cc04c2a8f8f0f9fa4d12bd38bf14c46e90c4b91c`.
- Canonical TASK SHA256: `09b93909bbf4a94e6cd320da15fdca2fb638a626da6e0905d6e9ee2fcaf51960`.
- Suite SHA256: `9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842`.
- Teacher oracle SHA256: `622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8`.
- Frozen original output SHA256: `c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673`.
- Original receipt SHA256: `4bcfb2553c3a653425f0ca26444ffa49f418ffce06876933d2b3805eb23f702d`.
- Snapshot manifest SHA256: `c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b`.

`environment-before.json` and `environment-after.json` retain every hash, version and snapshot-file record. Each owned quality/performance command has exact argv, cwd, PID, selected runtime, source/task/contract bindings, start/end, zero return code, deadline and raw-log digest in its `*.started.json`/`*.process.json`. Gate, corrupt control, benchmark and native wall each use exactly one common `orchestrate.lock_run` wrapper on `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`. Semantic collection owns that lock internally and was never wrapped; CPU guard, smoke and review validation own none. All model execution imports the task runtime, while canonical handoff alone uses command-scoped main control imports with Python `-P`; its exact `__file__` is verified in `handoff-import.log`.

## Existing source admissions remain immutable

`evidence/source-audit.json` verifies the current final-scope/preparation/admission-chain/preceding ROOT review hashes, **873 immutable archive-file hashes**, all nine measured-candidate→integration Git blob joins for each admission, and both separate complete40-arm receipt summaries per admitted source pair. The retained manager chain audit covers ten sets,400 arms and6400 raw rows. This worker preserves those existing source-bound admissions rather than drawing new timing sets or claiming to have re-measured them. The copied manager evidence is under `evidence/pinned-manager-evidence/`; exact original receipt digests and summaries remain in `source-audit.json`.

| Existing admitted source pair | Worker before→after, ms | Worker B/A; upper95% | Independent before→after, ms | Independent B/A; upper95% |
|---|---:|---:|---:|---:|
| minicpm-local-parity-compile (`92b318dc`→`bac1d330`; integration `b2b69a71`) | 1730.547688877→1687.309261518 | 0.975014599345; 0.979815145236 | 1741.740575673→1680.871552878 | 0.965052761791; 0.972366721948 |
| minicpm-decoder-block-compile (`b2b69a71`→`a2f600c9`; integration `f83f2432`) | 1655.756134689→1621.655048664 | 0.979404523825; 0.983880568033 | 1637.895668153→1605.060261215 | 0.979952687112; 0.986432569990 |
| minicpm-full-step-compile (`f83f2432`→`8dd4e62b`; integration `1603e11f`) | 1608.678822378→1576.422664753 | 0.979948665217; 0.981769510163 | 1589.264219190→1556.543901076 | 0.979411656213; 0.986437789812 |
| minicpm-prefill-last-position-head (`a1c78e9a`→`34b65bb4`; integration `bee04dc4`) | 1976.221445886→1615.893265696 | 0.817668115615; 0.862130196617 | 1967.256589439→1584.141177553 | 0.805253969440; 0.858678261264 |
| minicpm-packed-residual-ownership (`bee04dc4`→`68d5dc05`; integration `df295dd7`) | 1593.658160821→1581.002280969 | 0.992058598159; 0.998876441538 | 1591.930388043→1572.864727552 | 0.988023558923; 0.991804374618 |

Each historical gain belongs to its own immutable baseline/candidate pair, complete prospective paired protocol and separate independent confirmation. Effects are neither added nor multiplied into a campaign gain. The a1c78e9a continuation seed is a reviewed nine-file byte bridge to previously qualified1603, not a regenerated original or claimed Git ancestry replacement. Existing full reviews/numerical verification retain their own authority. See the original run archives for local parity, block, full-step, last-position head and packed residual ownership, plus the preserved `ACCEPTED-SPEEDUP-SCOPE.md`.

## Scope, memory and bounded handoff

Recipes/INDEX.md and EXPERIENCE.md were skimmed for MiniCPM/MLX local compilation, graph boundaries, prefill head and residual ownership, including prior failed whole-prefill and non-admitting projection/version screens. They prevent a repeated optimization trial here. The compiled `recipe_ids=[]`, `selected_candidate_ids=[]`, `change_class=measurement`, `source_change_paths=[]` and zero source-candidate budget authorize qualification only; no new optimization lever, profiling sweep or recipe write was introduced. Falsifiable qualification proposition: the independently admitted unchanged tip still passes the complete real-input numerical/semantic contract and produces a complete source-bound absolute workload record. The observed evidence supports that proposition; it cannot establish a hardware ceiling, explain physical decode traffic, close unresolved optimization directions or certify saturation.

Canonical handoff rejects untracked executable inputs outside runs. Three inherited, redundant **non-runtime diagnostic helper copies** were preserved byte-for-byte under newly created `evidence/dispatch-helper-sidecars/`, with exact matching trusted-main originals and a hash manifest, then only those untracked redundant campaign copies were removed. This repeats the documented preceding worker closeout. No runtime/judge/source-portfolio bytes, main originals, existing RESULT or runs artifacts were moved, removed or edited. All new driver/audit/review code is task evidence under runs and remains uncommitted; there is **no worker-owned runtime/test/recipe delta to commit** in this exact-base measurement contract. Root RESULT and every new runs artifact remain untracked/ignored for the supervisor archive. No branch/ref, environment, campaign state or public delivery was mutated.

Canonical worker_handoff invocation and result are retained in `evidence/handoff.log` and `handoff.process.json`; supervisor observation is recorded separately without altering campaign state. The manager/supervisor must independently verify/archive/review this exact worker result, then use the supported source-search closeout/promotion/public qualification paths. Those stages, owner source cutoff03:35:52Z, hard owner end05:05:52Z and scientific status remain separate. Source search is incomplete. Any later source change requires fresh qualification; this worker neither self-dispatches nor publishes.

TASK-DONE minicpm-continuation-final-qualification
