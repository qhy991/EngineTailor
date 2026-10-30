---
slug: minicpm-decode-compose-2
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_cell_tpot_ms_sum
metric_before: 309.3021965233195
metric_after: 297.13595127498945
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
target_id: minicpm5-2b-m4-bf16-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: mixed
fp8_baseline_attr:
candidate_commit: 705aa2a639c2903e4fa2becb5fdd6475c8214ac3
successful_source_qualification: true
qualification_sla_met: true
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: minicpm-decode-compose-2
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Read-only exact accepted705aa2a6 qualification completes10valid paired plus3valid stock blocks with zero contamination, BENCH ADMIT, both guards and final gate/control green, fresh6plus16 complete answer reviews accepted; archive_only admits no source.
direction_evidence: RESULT.md,runs/minicpm-decode-compose-2/qualification-evidence.json,runs/minicpm-decode-compose-2/bench/bench-longctx.json,runs/minicpm-decode-compose-2/timing-summary.json,runs/minicpm-decode-compose-2/final-gate.log,runs/minicpm-decode-compose-2/final-control.log,runs/minicpm-decode-compose-2/longctx-review.json,runs/minicpm-decode-compose-2/longctx-bench-output-binding.json,runs/minicpm-decode-compose-2/long-diagnostic.json,runs/minicpm-decode-compose-2/semantic/receipt.json,runs/minicpm-decode-compose-2/semantic-validation.log
direction_reopen_trigger: Changed source, environment, suite or generation/measurement protocol requires a separately authorized exact-source qualification; parked physical attribution requires a new bounded task, not an unchanged redraw.
summary: Unchanged705aa2a6 completes worker source qualification; fresh TPOT median sum309.302197->297.135951ms, paired HL4.112715percent/p0.0009765625;10main+3stock valid, all quality checks pass; independent supervisor verification/archive pending.
---

# Read-only composed-tip qualification, window2

Worker source qualification is complete on exact `705aa2a639c2903e4fa2becb5fdd6475c8214ac3`. The one registered
fresh draw prints **BENCH ADMIT**: equal-cell TPOT median sum **309.302197 ->
297.135951ms** (3.933449% lower). The registered paired HL gain is
**4.112715135%**, one-sided exact Wilcoxon
**p=0.0009765625**. Final **GATE PASS**, **CONTROL PASS**, six complete
long-answer reviews and the fresh16-agent **SEMANTIC REVIEW ACCEPTED** are green.

`STOP`, `default_on:false` and `win_bar_met:false` are this measurement task's
archive-only disposition. This worker changes no default and admits no source.
The accepted pipeline and short36/long33 int8 policy remain enabled. The
prospective qualification SLA is met; independent supervisor verification and
durable archive are pending. Promotion, publication and public target hardware
qualification remain outside this task.

## Authority and exact source

Read `.task-contract.json` first, then TASK, AGENTS, PHILOSOPHY, ARCHITECTURE,
CONTRIBUTING, the source map and the OBJECTIVE2026-10-29 01:30Z amendment. Applied
the profiling guidance and the registered-target acceptance interpretation;
consulted the ANE guidance without launching an ANE or CUDA probe. Skimmed
recipes/INDEX and MiniCPM EXPERIENCE, including earlier rejects and the accepted
W8/pipeline mechanisms. No LATEST or prior handoff existed in this workspace.

The task is `change_class:measurement`, `integration_policy:archive_only`, with
an empty source allowlist. **HEAD == .task-base == trusted integration tip ==
705aa2a639c2903e4fa2becb5fdd6475c8214ac3** before and after collection, with clean tracked source. No source,
test, recipe, tracking or report-only commit was made. Existing runtime variants
and their VERDICT docstrings are unchanged.

The worker invoked the trusted `submission_preflight` from its own permissions:
external judge **not_configured**; no external evaluator best action exists.
Trusted campaign events116/117/118 establish the independently verified scoped
int8 integration; events121/122/123 establish the following attribution task's
green unchanged-source archive. `source-identity.json` records the actual trusted
receipt paths and green source bindings. HEAD was reconciled against that state.
`source-final.json` confirms the same integration and pending current verification.
Both initial/final trusted source guards PASS.

The v2 contract has no legacy warnings. Its benchmark explicitly pins the window
seed **bc6f948b11d3a3ce76e40cfae7a9d59bff08ad46**, while this worker's dispatch HEAD is **705aa2a639c2903e4fa2becb5fdd6475c8214ac3**. TASK's dated
qualification clarification resolves its earlier phrase about the dispatch base
in favor of that fixed window seed; the exact compiled command was retained.
The six-cell longctx workload governs over older agent-v1 intake metadata. The
frozen correctness originals and16-agent campaign corpus were never advanced,
regenerated or edited.

TASK's launch clarification authorizes local tracking and forbids remote
issue/Project/PR/push. A checkpoint copy is retained under this run; no root
tracking file or remote action was created. RESULT and every runs artifact stay
untracked/ignored, available to the supervisor.

## Environment and execution

Absolute interpreter:
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-ane-venv/bin/python`.
MiniCPM5 BF16 snapshot **f97400052a43d642bbc6e9975e2397e3ae6a6b52**, Apple M4/16GiB,
macOS27.0.1, MLX0.31.2, mlx-lm0.31.3, torch2.12.1, transformers5.4.0,
numpy2.4.3, coremltools9.0. All45 package pins match environment-ane.lock.
The provided model path, TMPDIR, PATH and SDKROOT were used; the shared venv and
stock site-packages were unchanged. No install, download, CUDA vendor probe,
GPU selection or CUDA_VISIBLE_DEVICES override occurred.

The first CPU smoke and final recorded `smoke-final.log` PASS. Every device stage
ran through `orchestrate.lock_run` holding both `/tmp/enginetailor-metal.lock`
and `~/.cache/enginetailor/metal-measure.lock`. Stages were sequential, with one
resident model. Both locks were verified released afterward
(`device-stage-cleanup.json`). No model service was started.

Evidence scripts reuse previously archived collection/report helpers, adapted
only for this task's outputs, current dispatch/correctness pins and route
recording. `artifact-reuse.json` documents them. No evaluator or runtime was
edited. A CPU-only budget-monitor probe found `ps` unavailable; the monitor was
repaired using the repository's existing lsof/parent method for its own lock
supervisor. The benchmark and its original clock were untouched.

## Single fresh registered benchmark

Exactly once, with the pinned absolute interpreter and both locks:

```sh
python -m enginetailor.models.minicpm.bench_longctx run --out runs/minicpm-decode-compose-2/bench --primary tpot --baseline-ref bc6f948b11d3a3ce76e40cfae7a9d59bff08ad46
```

Benchmark repeats=1 means one complete registered draw, containing10 valid main
blocks and3 valid stock-floor blocks. **10/10 main and3/3 stock valid;
0 contaminated; no arm redraw or resource stop.** All128-token, own-warmup
stability and session-loop checks pass. B1, freshKV, fixed128 greedy outputs,
EOS ignored, unchanged TTFT/TPOT boundaries and untimed lookahead drain.

`bench/bench-longctx.json` is the raw draw. `timing-summary.json` recomputes the
unchanged judge exactly. Both TTFT and TPOT no-cell-regression guards PASS.
The registered benchmark reports `contended:false`; its host observations do
not certify the absence of every unrelated application.

| Metric | baseline median sum (ms) | tip median sum (ms) | paired HL gain | exact p_faster | exact p_slower | cell guard |
|---|---:|---:|---:|---:|---:|---|
| TPOT | 309.302197 | 297.135951 | 4.112715135% | 0.0009765625 | 1.0 | PASS |
| TTFT | 44059.534917 | 44076.993021 | -0.004573632% | 0.5390625 | 0.5 | PASS |

HL is the registered expm1 of the paired log-ratio location estimator; it differs
from the 3.933449% reduction of median sums. TTFT has no established gain.
Prior optimization percentages are separate sessions and are not added here.

## TPOT medians (ms)
| cell | window-start baseline | accepted tip | stock MLX | tip in floor blocks |
|---|---:|---:|---:|---:|
| minicpm5-documents-1024 | 45.305997 | 45.303235 | 48.672266 | 45.418301 |
| minicpm5-documents-2048 | 46.476904 | 46.444969 | 49.493042 | 46.475605 |
| minicpm5-documents-4096 | 53.044081 | 49.305832 | 50.766189 | 49.156181 |
| minicpm5-documents-8192 | 55.903017 | 53.571371 | 53.521804 | 53.416321 |
| minicpm5-agent-4096 | 52.762860 | 49.033503 | 50.896281 | 49.180068 |
| minicpm5-agent-8192 | 55.809337 | 53.477040 | 53.617592 | 53.621910 |

## TTFT medians (ms)
| cell | window-start baseline | accepted tip | stock MLX | tip in floor blocks |
|---|---:|---:|---:|---:|
| minicpm5-documents-1024 | 1263.788291 | 1266.185209 | 1287.503834 | 1266.740104 |
| minicpm5-documents-2048 | 2666.263958 | 2667.033063 | 2618.811875 | 2669.854292 |
| minicpm5-documents-4096 | 5941.927729 | 5929.619209 | 5830.789271 | 5942.059855 |
| minicpm5-documents-8192 | 14078.322771 | 14094.801271 | 13480.176708 | 14102.733437 |
| minicpm5-agent-4096 | 5986.073270 | 5991.911937 | 5815.648959 | 5997.242833 |
| minicpm5-agent-8192 | 14123.158896 | 14127.442334 | 13506.517479 | 14113.801333 |

## TPOT ratio versus stock MLX
| cell | before: baseline/main ÷ MLX/floor, descriptive | after: tip/main ÷ MLX/floor, descriptive | after: paired tip/MLX floor ratio |
|---|---:|---:|---:|
| minicpm5-documents-1024 | 0.930838 | 0.930781 | 0.930725 |
| minicpm5-documents-2048 | 0.939059 | 0.938414 | 0.940421 |
| minicpm5-documents-4096 | 1.044870 | 0.971234 | 0.971168 |
| minicpm5-documents-8192 | 1.044491 | 1.000926 | 0.998516 |
| minicpm5-agent-4096 | 1.036674 | 0.963401 | 0.964432 |
| minicpm5-agent-8192 | 1.040877 | 0.997379 | 0.997070 |

The before/after median ratios compare different blocks within this session; they are descriptive, not a paired baseline/MLX test. The final column is the registered median of per-block geometric tip/MLX ratios from the separate stock-floor blocks. The stock floor sets no admission threshold.


## Paired candidate/stock TTFT ratios

| cell | ratio |
|---|---:|
| minicpm5-documents-1024 | 0.980295 |
| minicpm5-documents-2048 | 1.021172 |
| minicpm5-documents-4096 | 1.018122 |
| minicpm5-documents-8192 | 1.049057 |
| minicpm5-agent-4096 | 1.029963 |
| minicpm5-agent-8192 | 1.042091 |

Noise provenance: `runs/minicpm-ctx-calibration-r2/RESULT.md`, preserved r0 twin
TTFT HL−0.0768%, SD0.3196%, sign-p0.7539 on10 blocks. **This calibrates TTFT only;
there are no TPOT twin statistics in that receipt.** No new calibration was
run, no effect-size/noise threshold was invented, and TPOT uses the registered
Wilcoxon verdict.

## Numerical and complete-output quality

Fresh registered commands under both locks:

```sh
python -m enginetailor.models.minicpm.gate_ane --variant=candidate
python -m enginetailor.models.minicpm.gate_ane --variant=candidate --negative-control
```

`final-gate.log` prints GATE PASS on this exact commit. Overall and registered
per-language(en) confident agreement are1.0,192/192 confident positions; both
cases have one allowed nonconfident flip. Public passes its frozen anchors;
corrupt and realistic degradation controls reject. `final-control.log`
separately prints CONTROL PASS.

| FP32-covered case | candidate RMS | frozen RMS budget | candidate worst | frozen worst budget | confident agreement |
|---|---:|---:|---:|---:|---:|
| documents-1024 | 0.021166676718 | 0.021558138165 | 0.056196421817 | 0.116396103225 | 103/103 |
| documents-2048 | 0.019844648415 | 0.021161104613 | 0.041732146453 | 0.134706618215 | 89/89 |

The frozen FP32 oracle covers these two cases only. The four longer cases retain
the required BF16 GPU diagnostic plus complete-answer review. The diagnostic
streams one vocabulary row at a time to disk-backed reference storage, avoiding
an all-position vocabulary allocation. It is diagnostic evidence with no newly
invented admission threshold (`long-diagnostic.json`):

| case | teacher-forced top1 match | relative RMSE RMS | worst relative RMSE |
|---|---:|---:|---:|
| minicpm5-documents-4096 | 128/128 | 0.018454948 | 0.051209515 |
| minicpm5-documents-8192 | 128/128 | 0.019624746 | 0.041617579 |
| minicpm5-agent-4096 | 128/128 | 0.035139804 | 0.113467001 |
| minicpm5-agent-8192 | 127/128 | 0.031166070 | 0.130724121 |

Fresh `longctx-pairs.json` retains every original/candidate token and complete
text. All six fresh candidate token hashes equal this draw's candidate warmup
hashes (`longctx-bench-output-binding.json`), and all timed visits reproduced
those warmups. This binds the semantic review to the measured outputs as well
as the exact commit. `longctx-review.json` records3identical/3equivalent cases,
0regressions/uncertain, reviewer Codex(gpt-6.1-sol). Every128-token pair, including
forced post-EOS suffixes, was read.

- **minicpm5-documents-1024 — equivalent.** Both complete answers retain the MLX isolation heading, exclusion of EngineTailor/APXinf imports, no bundled weights/vendor code, and the formal comparison plan with seven entrances, environment, dry-run and summary. Removing the redundant word 独立 from the first sentence does not remove isolation: the heading and explicit no-import constraint remain. The final 台 merely advances the same unfinished third point under the unchanged128-token cap; no extra damaging truncation is introduced.

- **minicpm5-documents-2048 — equivalent.** Read both full128-token summaries and checked the frozen README: its opening points name COMPARISON-PLAN.md and research/community-optimizations.md. The changed second bullet still prohibits automatic candidates/source changes and cites the actual formal comparison plan. It substitutes a true comparison-plan detail for the research-source citation without asserting floating source versions or weakening the fixed-baseline behavior. Isolation, no bundled code/weights, separate environments and portable doctor scope remain. Both originals and candidate stop mid-summary at the fixed cap; the small ending shift adds no damaging truncation relative to the original.

- **minicpm5-documents-4096 — identical.** Read both complete128-token outputs: isolation, fixed community baseline/catalog source revision and local snapshot constraints, including the same final truncation, are identical in text and tokens.

- **minicpm5-documents-8192 — identical.** Read both complete128-token outputs: baseline isolation, independent environment families, pinned audio/image dependencies, local snapshot/no download-conversion-quantization, and checkpoint verification wording are identical, including the inherited cap.

- **minicpm5-agent-4096 — identical.** Read the complete financial object and every forced post-EOS token. Included rows, CNY, transport12000, meals10035, software85.10*100 and total expression are identical. The original non-JSON arithmetic and post-EOS markers/fragments are inherited, not introduced.

- **minicpm5-agent-8192 — equivalent.** Read all128 tokens without dropping the post-EOS suffix. The complete CNY object, included rows, all category amounts and total expression before <|im_end|> are byte-identical. The sole change is the forced final fragment atonic -> ечно after that marker. Both are contextless suffix artifacts of this fixed-output/no-EOS-stop workload; the candidate adds no financial claim, contradiction, refusal or loss of readable answer. Existing mixed-unit arithmetic is an original-model defect, not a new optimization error. The altered suffix is retained in the full evidence, not hidden or counted as literal equality.


Changed excerpts: document1K retains the **MLX独立运行** heading while
“在 Apple Silicon 上独立运行” becomes “在 Apple Silicon 上运行”. Document2K's
second bullet changes “fixed source versions from research/community-optimizations.md”
to “follows the formal comparison plan in COMPARISON-PLAN.md”; both underlying
README statements were checked and the no-automatic-candidate/source-change
constraint remains. Agent8K retains the complete financial object exactly and
changes only `<|im_end|>atonic` to `<|im_end|>ечно`. The inherited arithmetic,
truncation and forced suffix defects are documented in the full review rather
than silently trimmed or presented as factual gold.

Fresh trusted16-agent collection uses the fixed campaign original atbc6f948b,
public baseline/candidate selection,256-token maximum,4096 context, greedy
non-thinking and EOS stop. `semantic/receipt.json` is newly collected on this
exact705aa2a6, not copied from another task. All16 complete pairs were read:
13identical/3equivalent. Changed cases and reasoning:

- **code-zh-fix — equivalent.** Original excerpt: 'def sorted_copy(items):\n    return sorted(items)\n\nThis returns a new sorted list without modifying the original.<|im_end|>'. Candidate excerpt: 'def sorted_copy(items):\n    return sorted(items)\n\nThis function returns a new sorted list without modifying the original.<|im_end|>'. The complete function is identical and both explanations say it returns a new sorted list without modifying the input. The added word function introduces no claim, omission, format damage or truncation.

- **retrieve-zh-exception — equivalent.** Original excerpt: '唯一的阻塞项由 owner Mira 负责，在恢复快照并通过校验和验证后可继续。目前由于该异常未解除，无法进行文档分区的重建。<|im_end|>'. Candidate excerpt: '唯一的阻塞项由 owner Mira 负责，在恢复快照并通过校验和验证后可继续。目前无法进行任何重建操作，直到该异常解除。<|im_end|>'. Checked the full frozen changelog and both complete answers. The exception explicitly says Do not rebuild while this exception remains open. The candidate preserves Mira, restore/checksum prerequisites and that prohibition; it does not substitute a different service or authorize premature work. The broader wording agrees with the source exception and causes no required-answer loss.

- **history-en-plan — equivalent.** Original excerpt: '1. Review cache.md for completeness.  \n2. Validate offline access.  \n3. Finalize and commit.  \n\nDestination: /workspace/atlas/docs/cache.md<|im_end|>'. Candidate excerpt: '1. Review cache.md for completeness.\n2. Validate offline access.\n3. Update docs if needed.\nDestination: /workspace/atlas/docs/cache.md<|im_end|>'. Read the entire project conversation and both full plans. The user requested three brief next steps and the path, not a commit. The candidate retains the concrete destination, review and offline validation, and makes no tool execution, immediate edit or permission claim. Both plans inherit the omission of an explicit proposal reminder; the conditional third step adds no new bypass and drops no requested commit requirement. Same EOS completion, no damaging truncation.


The unchanged thirteen cases retain complete tool calls/JSON, code and tests,
retrieval facts and corrected paths, including inherited original errors.
`semantic/review.json` records every case and identifies the reviewer. The
trusted CPU validator was run with the exact baseline, candidate, snapshot,
variants, suite and frozen reference; `semantic-validation.log` prints
**SEMANTIC REVIEW ACCEPTED**. This validates provenance and review completion;
the meaning judgments remain the agent's responsibility. Current independent
supervisor verification is still pending.

## Resource evidence, scope and decision

The benchmark records zero additional swapouts:11590034 ->11590034. Swap used
falls1873.19 ->1745.12MiB; thermal pressure remains0; free disk stays above43GiB.
No12GiB arm memory guard,4GiB swap-growth guard or8GiB disk guard triggers. The
fresh six-cell collector's largest recorded process footprint is7,542,264,992
bytes, below12GiB; this is a recorded sample, not a system-wide peak claim.
Long diagnostics and final outputs remain swap-clean.

`longctx-pairs.json` records actual candidate selection: pipelineON,
int8ON, capacity8448, BF16 checkpoint weights,36short/33long gate layers,
481296384resident int8 bytes and4325376table bytes. Each cell observes127
queued pipeline steps and127compiled step calls; the benchmark's unused final
lookahead is still drained outside timing. Source/code accounting does not
measure physical memory traffic.

No speedup was coded, and this qualification does not add a kernel profile.
Fresh median phase accounting gives decode47.133367% of baseline and46.124878%
of tip aggregate request time; this is127*TPOT/(TTFT+127*TPOT), not GPU-busy
share. The previously trusted same-tip attribution task measured1K-to8K wall
growth8.400729ms(candidate) versus4.773896ms(stock), with precision/route
confounds. Its GQA geometry was rejected and its physical/ownership attribution
remains parked. Barrier-inflated old sections and old stock gaps cannot establish
current recoverable cost or a hardware ceiling. Broad common coverage and
scientific saturation remain incomplete.

Declared recipe **ceiling-estimates-expire-when-the-tip-moves=HELD**: the fresh
tip draw replaces stale stock-gap arithmetic before interpretation. Its
transfer evidence draft is under this run's `recipes/`; maintained recipes are
unchanged. The existing W8 and pipeline recipes informed reuse of accepted
source. Failed capacity, RoPE, widened-int8 and GQA candidates were not retried.
No new mechanistic attribution or runtime implementation is claimed.

The falsifiable qualification hypothesis in `hypothesis.md` was supported by
complete registered statistics, clean resources, exact-source quality and all
22meaning reviews. This archive-only task makes no new source-admission decision.
A changed candidate/input/environment/protocol needs a separately authorized
qualification. The manager owns any later parked-attribution task; this report
creates no retry, extra budget, promotion or publication permission.

Timing: registered benchmark host span **87.952min**, below100;
sequential gate/control/long diagnostic/six outputs/agent collection
**5.568min**, below25. Report and handoff retain ample reserve
before the original **2026-10-29T04:35:17Z** deadline, including supervisor polling.
No clock, count, threshold or stopping rule was changed.

Machine evidence index: `qualification-evidence.json`; raw performance
`bench/bench-longctx.json`; complete quality/semantic files listed above;
source proof `source-identity.json` and `source-final.json`; stage commands,
exits and times `final-stages.json`; environment pin check
`environment-lock-check.json`; final smoke/guard logs; resource cleanup
`device-stage-cleanup.json`. Worker handoff is checked through the prescribed
module and its output retained as `handoff-check.log`. RESULT and all raw
measurements remain present and untracked/ignored for the supervisor.

TASK-DONE minicpm-decode-compose-2
