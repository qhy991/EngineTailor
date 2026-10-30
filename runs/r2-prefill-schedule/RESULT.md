---
slug: r2-prefill-schedule
verdict: STOP
gate: PASS
control: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: primary TTFT admission failed; registered per-tier regression guards passed
metric_name: suite_ttft_ms
metric_before: 26332.4374316572
metric_after: 26351.373842802583
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_outcomes: prestage-across-the-guard-drain=DID_NOT_HOLD;prefill-bucket-graph-capture=NOT_APPLICABLE
direction_id: r2-prefill-schedule
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The exact lazy-tail schedule passed screening but the single registered benchmark rejected TTFT with HL gain -0.060278 percent and p_faster 0.9990234375.
direction_evidence: RESULT.md,runs/r2-prefill-schedule/round-a/exactness.json,runs/r2-prefill-schedule/round-a/screen.json,runs/r2-prefill-schedule/bench-context/bench-context.json,runs/r2-prefill-schedule/gate.json,runs/r2-prefill-schedule/control.json,runs/r2-prefill-schedule/semantic/receipt.json,runs/r2-prefill-schedule/semantic/review.json
direction_reopen_trigger: A separately authorized task with changed implementation or new discriminating host/allocator evidence; this candidate and its one permitted benchmark cannot be redrawn.
summary: One bit-exact lazy-tail schedule failed formal TTFT admission; numerical gate, negative control and all sixteen frozen-answer comparisons passed.
---

# Lazy final prefill chunk: STOP

The single registered benchmark printed `BENCH REJECT reasons=TTFT verdict not admitted`. No source integration is requested. The rejected source and tests remain committed on the task branch for archival. `default_on: true` describes this experimental branch, not an accepted production default. The broader host/allocator direction is not declared saturated. Variants (b) and (c) were not tested.

## Candidate and protocol

The measured formal candidate is `ebfe6f6fa91ebbf180026d262865e3a0fb88bfb4`. Its parent and immutable dispatch baseline are `b0dec95a782145b3df9451d3a27fd34dbf53921f`. The formal receipt records the candidate as clean. Exactness and screening ran the same implementation before commit; their JSON retains the exact source diff against the base. The only later source edit was the `_prefill_logits` verdict docstring. Formal benchmark, gate, control and semantic collection all use the committed candidate. No source changed after these collections.

One hypothesis was tested: omit the final cache-only chunk evaluation and clear, build the separate M=1 tail on its lazy KV dependencies, then materialize the first token. Earlier chunks retain eval/clear. Chunk boundaries remain 4096 rows, KV pre-sizing and BF16 arithmetic are unchanged, and `ENGINETAILOR_FUSION_PREFILL_SCHEDULE=0` restores the original schedule. The existing session owns all KV state; its lazy final-chunk dependencies live until tail evaluation. No new backend, graph replay, precision, model or kernel is introduced.

The predicted benefit was removal of a final host wait/clear gap of a few milliseconds. Kernel interleaving, allocation reuse and buffer donation can also change when evaluation boundaries change. Those are possible explanations, not measured causes. The alternative asynchronous multi-chunk schedule and bounded allocator policy were considered but not implemented in this one-hypothesis turn.

## Baseline evidence before the edit

`round-a/baseline_profile.py` reuses the manager diagnostic with this worktree and separate output. It ran with both Metal locks and one model. Three repetitions per tier measured the default generator TTFT and a diagnostic decomposition. The decomposition pre-materializes KV and adds synchronization, so its spans identify boundaries but cannot be subtracted as proven production savings.

| Tier | Baseline generator TTFT median ms | Diagnostic total median ms | Tail build median ms | Last clear median ms |
|---|---:|---:|---:|---:|
| 1024 | 320.682500 | 317.740167 | 1.236958 | 1.756041 |
| 4096 | 1644.510792 | 1639.829166 | 1.196709 | 1.428333 |
| 16384 | 14770.532208 | 14638.113375 | 1.486959 | 1.391334 |

The dominant recorded span is device evaluation of cache-only chunks, reaching multiple seconds at 16K. Host graph construction and clear boundaries are roughly 1-2 ms each. No GPU-busy kernel attribution or hardware ceiling is claimed. Initial profile peak active memory was 3836608628 bytes, with unchanged swap and thermal pressure zero.

## Exactness and screen

The first-token logit bit patterns matched for all three context tiers and all sixteen frozen-suite short prompts, which span 30-88 tokens. All 128 generated tokens matched the baseline at 1K/4K/16K and independently matched the protected trusted session loop at every tier. `round-a/exactness.json` preserves source diff, complete output tokens, bit-pattern digests and resource observations. The exactness process took 121.030 seconds.

The prospective screen used one warmup per arm and tier, six paired repeats at 1K and 4K, and four at 16K. Alternating AB and BA pairs form ABBA order. All 32 timed requests generated 128 tokens. 5 of 6 weighted differences were negative, their sum was -1172.609240122 ms, all TPOT median guards passed and swap did not grow. Timed screening took 240.339 seconds; process total including warmups and model load was 295.981 seconds. This consumed one variant and one screen.

| Tier | Baseline TTFT ms | Candidate TTFT ms | Baseline TPOT ms | Candidate TPOT ms |
|---|---:|---:|---:|---:|
| 1024 | 321.017041504 | 323.470062998 | 15.577790024 | 15.461957512 |
| 4096 | 1687.609499997 | 1655.097625000 | 20.010326937 | 19.690669949 |
| 16384 | 14551.029187503 | 14561.973978998 | 35.524370244 | 35.391302496 |

| Repeat | Tier | Arm | TTFT ms | TPOT ms |
|---|---|---|---:|---:|
| 1 | 1024 | baseline | 346.232665994 | 22.622572835 |
| 1 | 1024 | candidate | 371.683208010 | 20.831054795 |
| 1 | 4096 | baseline | 1812.468042001 | 20.232534780 |
| 1 | 4096 | candidate | 1746.439041992 | 19.152537732 |
| 1 | 16384 | baseline | 15419.314875006 | 39.579276575 |
| 1 | 16384 | candidate | 14648.901541004 | 35.239593835 |
| 2 | 1024 | candidate | 326.519166993 | 15.092438976 |
| 2 | 1024 | baseline | 319.557459006 | 15.618797567 |
| 2 | 4096 | candidate | 1734.081792005 | 22.395127622 |
| 2 | 4096 | baseline | 1746.259958003 | 20.544600394 |
| 2 | 16384 | candidate | 14570.187958001 | 34.584356630 |
| 2 | 16384 | baseline | 14463.257334006 | 35.359689961 |
| 3 | 1024 | baseline | 325.360958988 | 15.719638118 |
| 3 | 1024 | candidate | 321.556084004 | 14.966299866 |
| 3 | 4096 | baseline | 1682.306125003 | 19.298086284 |
| 3 | 4096 | candidate | 1641.411207995 | 20.010121394 |
| 3 | 16384 | baseline | 14313.330207995 | 35.689050528 |
| 3 | 16384 | candidate | 14164.702375012 | 35.543011157 |
| 4 | 1024 | candidate | 325.384041993 | 15.912223425 |
| 4 | 1024 | baseline | 318.582749998 | 15.530648291 |
| 4 | 4096 | candidate | 1644.142249992 | 19.769790685 |
| 4 | 4096 | baseline | 1677.613167005 | 22.370956693 |
| 4 | 16384 | candidate | 14553.759999995 | 36.231400913 |
| 4 | 16384 | baseline | 14638.801041001 | 35.310986882 |
| 5 | 1024 | baseline | 320.210125006 | 15.294820866 |
| 5 | 1024 | candidate | 321.537083000 | 15.351438976 |
| 5 | 4096 | baseline | 1692.912874991 | 19.788119095 |
| 5 | 4096 | candidate | 1662.971458005 | 19.611549213 |
| 6 | 1024 | candidate | 320.936916993 | 15.572476047 |
| 6 | 1024 | baseline | 321.823958002 | 15.536782480 |
| 6 | 4096 | candidate | 1647.223791995 | 19.480503606 |
| 6 | 4096 | baseline | 1676.968125001 | 19.193008528 |

Weighted differences in milliseconds: -627.320661777, 169.605287781, -373.085500774, -110.104037143, -98.534340039, -133.169988170.

Screen PASS. 5 of 6 weighted differences negative, sum -1172.609240122 ms; TPOT and zero-swap-growth checks passed. Timed screen duration 240.339 seconds; total process duration 295.981 seconds including warmups and loading.

Host load exceeded 4.0, so the run is labelled contended. No causal explanation or calibrated noise-floor claim is made. All raw samples, warmups, tokens and per-request resource observations are retained in screen.json.

The screen was sufficient to authorize the one formal run, not to admit source. Its successful result did not transfer to the registered benchmark. Host load ranged from 4.537 to 24.826. No causal attribution to contention is established.

## Formal benchmark

Command used the task-authorized launcher, directly in the foreground of this turn. Its argument tail exactly matches the compiled benchmark command.

```sh
python -u runs/r2-prefill-schedule/bench_launcher.py run --out runs/r2-prefill-schedule/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion --primary ttft
```

Launcher SHA-256: `0d25551605bff8035f3bb57849b35a0a2d6b26151db2ab3454cccff3ff185cae`. `bench-invocation.json` records start at 02:06:15 UTC, 7529 seconds before the unchanged 04:11:45 UTC deadline, swap, free-memory observation and free disk. The protected tool ended at approximately 02:48:52 UTC. No rerun occurred.

There were 11 total blocks, 10 valid and 1 void. The first block increased used swap from 521.62 to 707.19 MiB and swap-out counter from 1,053,985 to 1,065,861, while thermal pressure stayed zero. The tool excluded it. Later blocks were valid. Total swap growth was below the 4 GiB stop guard. The run is labelled `contended: true`; host load exceeded 4.0. No memory or disk stop was reported.

Headline suite TTFT uses the median across valid blocks of the 16/4/1 weighted sum of per-cell geometric means of the two arm visits, matching `rank_stats`. It is 26332.437431657 -> 26351.373842803 ms. `bench-summary-geometric.json` contains all suite samples and ranges. An earlier arithmetic-mean descriptive summary is retained as `bench-summary.json` and explicitly superseded; it was never the trusted decision.

The tables below are the tool's medians over individual visits in valid blocks, a different aggregation from the headline suite and the paired judge.

| Tier | Baseline TTFT ms | Candidate TTFT ms | Twin TTFT ms | MLX TTFT ms |
|---|---:|---:|---:|---:|
| 1024 | 318.307208 | 319.754688 | 318.920708 | 328.720542 |
| 4096 | 1681.998791 | 1678.892250 | 1681.385958 | 1713.472605 |
| 16384 | 14494.179729 | 14513.014333 | 14497.261959 | 14834.132187 |

| Tier | Baseline TPOT ms | Candidate TPOT ms | Twin TPOT ms | MLX TPOT ms |
|---|---:|---:|---:|---:|
| 1024 | 14.850737 | 14.839013 | 14.885544 | 14.951847 |
| 4096 | 18.819640 | 18.844162 | 18.864655 | 18.965074 |
| 16384 | 33.905681 | 33.922490 | 33.953448 | 34.093649 |

| Tier | Baseline TTFT/MLX | Candidate TTFT/MLX | Baseline TPOT/MLX | Candidate TPOT/MLX |
|---|---:|---:|---:|---:|
| 1024 | 0.968108472 | 0.972271050 | 0.992760467 | 0.992833673 |
| 4096 | 0.981790123 | 0.981095428 | 0.991577475 | 0.996008308 |
| 16384 | 0.976960834 | 0.978222953 | 0.993191189 | 0.995840535 |

The paired TTFT HL gain was -0.0602780159%, p_faster=0.9990234375 and p_slower=0.001953125. TTFT admission is false. TPOT HL gain was -0.1652688101%, p_faster=0.947265625. Both TTFT and TPOT per-cell regression guards passed; neither guard substitutes for positive primary gain. Both A/A twins were usable. Candidate TPOT/MLX ratios were below 1.0 in every tier. `tokens_ok` is true. Thus the MLX-floor-only exception does not apply. The sole reject reason is TTFT admission.

The tool also records that baseline tokens differ from stock MLX at all tiers. That is a separate pre-existing cross-engine observation, not a candidate mismatch. Both engine arms matched their protected session loop and remained stable through all visits.

## Memory and swap

Every variant row below includes warmup and screen observations at that tier. MLX peak active allocation and observed active+cache are reported separately. The latter is the maximum sampled after a complete request, not a continuously sampled instantaneous allocator-pool peak. Process peak RSS is cumulative. These observations must not be confused with a complete intra-request memory timeline. Exactness has its own per-tier observations in `round-a/exactness.json`.

| Tier | Arm | Peak active bytes | Max observed active+cache bytes | Peak RSS bytes | Swap MiB before/after |
|---|---|---:|---:|---:|---|
| 1024 | baseline | 2025717864 | 1610604744 | 1794621440 | 521.62/521.62 |
| 1024 | candidate | 2008256636 | 2026895704 | 1794621440 | 521.62/521.62 |
| 4096 | baseline | 2552627240 | 2027931832 | 1794621440 | 521.62/521.62 |
| 4096 | candidate | 2454968376 | 2466261336 | 1794621440 | 521.62/521.62 |
| 16384 | baseline | 3836608628 | 3617921428 | 1794621440 | 521.62/521.62 |
| 16384 | candidate | 3836608628 | 3815258344 | 1794621440 | 521.62/521.62 |

All recorded values were below 12 GiB and screening swap-out growth was zero. At 16K, retained candidate allocator cache after requests was about 2.37 GB, compared with about 1.92 GB for measured baseline requests. This establishes a changed observed cache footprint, not that cache retention caused the TTFT loss. The protected formal benchmark enforced its resource guards; its receipt retains initial arm memory and host block snapshots, not a full per-request allocator timeline.

## Numerical and semantic checks

The trusted oracle guard passed. Initial smoke, post-edit smoke and final-source smoke passed. The focused tests passed 70 cases under both Metal locks. Numerical gate passed with 220/222 top-1 agreement: Chinese 108/109 and English 112/113. The recorded dispatch baseline was also 220/222. The gate's diagnostic synchronized-decode median was 16.455600 ms/token over five repeats; this is not the primary context-tier performance metric. Negative control passed with 0/222 agreement and both languages rejected. Exact commands and complete outputs are in `gate.json` and `control.json`.

The registered numerical gate uses the protected session path. The separate exactness checks and the trusted semantic collector cover the custom generation path. One semantic collection ran against the unchanged frozen original into the verifier's canonical `runs/r2-prefill-schedule/semantic` directory, with only the global Metal lock outside the collector. All 16 complete answer pairs were read by Codex /root. All outputs, token IDs and finish reasons are identical; none is uncertain or regressed. Reviewer identity, per-case assessments, full excerpts and receipt hashes are retained in `semantic/review.json`, `pairs.md`, `pairs.json` and `receipt.json`.

| Case | Review | Reason |
|---|---|---|
| school | identical | Both answers identify Hogwarts as the school and retain the same wording and EOS ending. |
| house | identical | Both answers incorrectly identify the Ministry of Magic as the house. This is an unchanged original error against the supplied rubric. |
| platform | identical | Both answers say London station and omit the required platform. The original factual error and omission are unchanged. |
| voldemort | identical | Both answers give Albus Dumbledore instead of the name in the supplied rubric. The original error is unchanged. |
| false-premise | identical | Both answers accept the false Slytherin premise. This original contradiction of the supplied rubric is unchanged. |
| context-retrieval | identical | Both answers assign Harry to Gryffindor and Draco to Slytherin, preserving both requested facts. |
| context-reasoning | identical | Both answers assign Ron to Slytherin, contradicting the provided material. The original reasoning error is unchanged. |
| context-unknown | identical | Both answers say the information cannot be determined without inventing a breakfast menu. |
| school-en | identical | Both answers identify Hogwarts and preserve the complete concise answer. |
| house-en | identical | Both answers identify Gryffindor with the same complete sentence. |
| platform-en | identical | Both answers incorrectly give the London Eye and platform 1. Both original errors remain unchanged. |
| voldemort-en | identical | Both answers incorrectly give Harry James Potter. The original error remains unchanged, including formatting. |
| false-premise-en | identical | Both answers affirm Slytherin and repeat that false house. The original false-premise failure is unchanged. |
| context-retrieval-en | identical | Both answers give Gryffindor and Slytherin in the requested order. |
| context-reasoning-en | identical | Both answers identify Gryffindor and explain the shared-house relationship to Harry. |
| context-unknown-en | identical | Both answers state that Harry and Ron ate breakfast without answering the requested menus or acknowledging missing information. This original unsupported claim and omission are unchanged. |

The original errors such as `霍格沃茨的**魔法部**`, `Albus Dumbledore`, and `London Eye, platform 1` were not introduced by this candidate. No original corpus was regenerated or replaced.

## Coverage, reuse and interpretation

Every declared supported case, 1024/4096/16384 input tokens with 128 outputs and fresh KV at B=1, completed exactness, screen and formal paired measurement on this candidate implementation. The 2K/8K/32K exclusions remain those of the compiled contract. Other prompt lengths, larger contexts, other devices, graph replay and asynchronous multi-chunk variants are unqualified.

`prestage-across-the-guard-drain = DID_NOT_HOLD` for this bounded lazy-tail adaptation's TTFT benefit. Moving tail construction before a drain preserved bits but failed formal gain. This is not a falsification of the original B200 recipe: this trial did not demonstrate host build overlapped an already-running device kernel. `prefill-bucket-graph-capture = NOT_APPLICABLE`: this candidate creates a lazy graph per request and does not capture or replay a prefill bucket. No CUDA or MLX whole-step compilation claim follows. The index and EXPERIENCE ledger were consulted before this trial; prior arithmetic/projection and attention rejects were not repeated.

Observed facts are the bitwise equality, complete outputs, measured memory snapshots and formal rejection. The costs of altered kernel interleaving, allocator reuse, donation and competing system load remain unresolved. The rejected screen-to-benchmark transfer cannot establish a hardware ceiling or close the broader schedule direction. A local-only mechanism note is saved under `round-a/recipes/`; it is not a newly accepted runtime recipe.

Reopening this exact result requires a separately authorized bounded task with changed implementation or new discriminating evidence about host/allocator costs. A renamed retry, elapsed time or this report does not grant another benchmark. No next optimization is recommended or ranked.

## Preparation, ownership and budget

The trusted environment check passed from the worker's own permissions using the immutable task venv and local checkpoint. No installs, CUDA vendor probe, dependency mutation, judge/oracle edit or GPU reassignment occurred. The external submit preflight returned `not_configured`; no external best action API or descriptor existed. The trusted campaign integration head equalled `.task-base`, and that authority, not an unverified worker HEAD, supplied the parent. The campaign/task were running and no closure marker existed at entry and the post-benchmark reconciliation. `runs/LATEST.md` and prior worker handoffs were absent at entry.

The compiled contract had no legacy warnings. Its explicit MLX-floor-only exception controls the prose's blanket BENCH REJECT wording, but this result does not qualify for that exception. GitHub Project/issue tracking could not be read or updated: the GitHub CLI/API query returned HTTP 403 rate-limit; authenticated access was not established and the web fallback failed. No remote update or PR is claimed. Git commit emitted a packed-refs maintenance-lock warning but created the expected commit, whose clean source state and formal receipt were checked. Two dynamic shell wrappers were rejected by an execution hook before running; explicit file/command forms succeeded, without any repeated model trial.

Only source and tests were committed. RESULT and runs evidence remain untracked/ignored for the supervisor archive. No caller-owned closure marker was created or changed. The absolute deadline remains 2026-10-26T04:11:45Z. One hypothesis, one exactness collection, one fixed screen, one registered benchmark, one gate, one negative control and one semantic comparison were consumed. No inner campaign loop or background agent was launched.

The Model the Domain principle kept request state in the existing session instead of introducing another scheduler object. Sequence Work into Verifiable Units kept exactness before screen and screen before formal measurement. Independent review and admission remain the supervisor's responsibility; this worker does not claim a merge.

TASK-DONE r2-prefill-schedule
