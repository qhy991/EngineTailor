---
slug: r2-prefill-tail-merge-r2
verdict: STOP
gate: n/a
default_on: true
win_bar_met: false
strategic_merge: false
regressions: Screen median TPOT at 1K increased 0.623497 percent, above the 0.5 percent screen guard; registered gate and benchmark not run.
metric_name: suite_ttft_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_ids: none
recipe_outcomes: none
direction_id: r2-prefill-tail-merge
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The sole complete screen had only 2 of 6 negative weighted TTFT differences, positive sum 648.824273 ms, and a 1K TPOT median regression of 0.623497 percent; the registered benchmark prerequisite failed.
direction_evidence: RESULT.md,runs/r2-prefill-tail-merge-r2/screen.json,runs/r2-prefill-tail-merge-r2/numerics.json,runs/r2-prefill-tail-merge-r2/semantic/review.json
direction_reopen_trigger: A manager-reviewed new bounded package with a materially changed implementation or evidence explaining and correcting the lost whole-request benefit; no unchanged screen redraw, benchmark retry or deadline extension is authorized.
summary: One reused tail-merge candidate passed smoke, 82 focused tests, source guard, local numerics and frozen-answer review, then failed the prescribed paired screen; STOP with no registered benchmark or source admission.
---

# Tail merge failed its prescribed screen

Candidate `57351ef241e251f3982a63d50adf3772478fc89e` is committed on `task/r2-prefill-tail-merge-r2` for archival. Only `enginetailor/models/mlx/candidate_fusion.py` and `tests/test_mlx_candidate_fusion.py` changed. The experimental branch defaults to tail merge; `ENGINETAILOR_FUSION_PREFILL_TAIL=0` restores the dispatch implementation. This STOP does not admit source, establish a speedup, or close the direction scientifically.

The screen completed all 32 timed requests and six warm-ups in 273.325 seconds under both Metal locks. The screen rule failed in three ways: 2 rather than at least 5 negative weighted differences; positive rather than negative summed difference; and the 1K TPOT median exceeded the 0.5% guard. The task therefore forbids a registered benchmark. The gate and negative control were not run after this terminal screen rejection, and neither PASS is claimed.

## Authority, state and preparation

The compiled v2 contract has no legacy warnings or unresolved benchmark ambiguity. Fixed target is Qwen3-0.6B BF16 revision c1899de289a04d12100db370d81485cdf75e47ca on one Apple M4, 16 GB, B1, real-document 1024/4096/16384-token inputs and 128 greedy output tokens. The benchmark primary is lower `suite_ttft_ms`, with at least 10 valid blocks and the registered 16/4/1 weighting. The absolute deadline remains 2026-10-26T08:27:30Z. This turn tested one hypothesis and one candidate, with no inner campaign loop or background agent.

At entry, the trusted campaign and task were running, no closure marker existed, and no `runs/LATEST.md` or prior round handoff existed in this new workspace. `.task-base` and campaign integration HEAD both identified `12f417ac73cf119dd906272d4d6043b48d0a9c56`. The previous CPU/GPU split's independent receipt, `campaigns/qwen3-m4-ctx-20261026-r2/independent-verification/r2-prefill-cpu-gpu-split/20261026T042403.442272Z-bf93d022/receipt.json` in the main checkout, records complete, returncode 0 and unchanged tools. The dispatch base includes that integrated runtime and the owner amendments. No unverified worker HEAD was adopted as incumbent.

The trusted own-permission submission preflight returned `not_configured`; there is no `trusted-judge.json` and no evaluator best action for this package. The trusted local environment preflight passed with Apple M4 and 17179869184 memory bytes. `preflight.json` retains the package pins and observed environment. No installs, weight changes, stock package edits, CUDA probe or GPU selection occurred. `.gpu-lease` remains 0.

GitHub Project policy/tracking was unavailable: `gh api graphql` returned HTTP 403 rate limiting, and the supplied Project page failed to fetch. The remotes identify a local repository and disabled push target. No issue, PR or project checkpoint is claimed, and no credential value was printed or saved. This is an unresolved metadata limitation.

The first baseline script invocation failed before loading a model because its script directory did not expose the repository package. Running the same script with `PYTHONPATH=.` corrected this local invocation. This was not a missing installed dependency; the environment preflight and CPU smoke passed without repairs. The commit command printed a packed-refs lock permission error but successfully created the candidate commit; HEAD and clean tracked state were checked afterward.

## Evidence and hypothesis

Read the repository profiling and engine-design skills, selected runtime and installed Qwen3 model, `recipes/INDEX.md`, `EXPERIENCE.md`, prior tail-merge evidence and the trusted predecessor receipt. The installed model's body includes final normalization, and its tied output head uses `embed_tokens.as_linear`. The selected fusion installation does not add a different head wrapper.

The fresh pre-edit diagnostic `baseline_profile.py` ran the unchanged dispatch selection with one warmed barriered decomposition per tier, under `/tmp/enginetailor-metal.lock` and `~/.cache/enginetailor/metal-measure.lock`. Extra barriers distinguish this evidence from production timing. It identifies the repeated 28-layer M=1 tail as the attacked cost; no shader-level attribution or physical bandwidth ceiling is claimed.

| Input tokens | Cache-only chunk rows | Chunk evaluation sum ms | Tail build ms | Tail evaluation ms |
| --- | --- | --- | --- | --- |
| 1024 | 1023 | 299.350750 | 1.224500 | 15.622541 |
| 4096 | 4095 | 1575.439333 | 1.356083 | 30.932834 |
| 16384 | 4096, 4096, 4096, 4095 | 13305.871624 | 1.236541 | 42.582375 |

The manager forecast of roughly 1.0–1.5% weighted TTFT improvement was a hypothesis. The candidate adds the final prompt token to the last chunk, at most 4096 rows, and projects only the normalized final row. Earlier chunks remain cache-only. KV capacity, ownership, BF16 precision, CPU split, token accounting and decode schedule are retained. Its competing design is the exact separate-tail rollback. The source changes the last chunk from 1023/4095/4095 rows to 1024/4096/4096 rows, so saved isolated tail time need not equal whole-request benefit.

Model the Domain kept state in the existing session. Sequence Work into Verifiable Units put fresh baseline, smoke/tests, numerics, committed-source semantics and timing in order. The user's single-chaser boundary overrides skill delegation and PR workflows. No self-review is represented as independent acceptance.

Consulted `minicpm-prefill-last-position-head` for the consumed-row head pattern. Its earlier Qwen3 transfer failed a per-case rule, so it supplies a mechanism rather than acceptance. Consulted `mlx-row-pruning-shape-fidelity` for shape-dependent rounding risk, which required the explicit logits and complete-output comparisons. Earlier rejected schedule/CPU-split-tune trials were not redrawn. Contract `recipe_ids` remains none; the local evidence-bound note under `recipes/` in this run is not a promoted runtime recipe.

## Fresh numerical and tier-output evidence

`numerics.py` used the same BF16 runner, prompt and fresh cache capacity for tip and candidate, selecting the tail policy with its kill switch. All 19 first-token choices matched. These local measurements preceded the source commit; `numerics-binding.json` records that no runtime changed between collection and commit. The semantic collection and screen bind the committed candidate directly.

| Case | Input tokens | Maximum absolute logit deviation | Tip top-1 | Candidate top-1 |
| --- | --- | --- | --- | --- |
| 1024 | 1024 | 0.375 | 16 | 16 |
| 4096 | 4096 | 0.625 | 16 | 16 |
| 16384 | 16384 | 0.25 | 785 | 785 |
| school | 32 | 0.28125 | 112597 | 112597 |
| house | 37 | 0.375 | 104681 | 104681 |
| platform | 40 | 0.1875 | 104681 | 104681 |
| voldemort | 34 | 0.25 | 2101 | 2101 |
| false-premise | 50 | 0.25 | 32664 | 32664 |
| context-retrieval | 70 | 0.25 | 112597 | 112597 |
| context-reasoning | 68 | 0.1875 | 100349 | 100349 |
| context-unknown | 79 | 0.25 | 101068 | 101068 |
| school-en | 30 | 0.28125 | 41298 | 41298 |
| house-en | 31 | 0.31640625 | 785 | 785 |
| platform-en | 34 | 0.421875 | 785 | 785 |
| voldemort-en | 32 | 0.36328125 | 53 | 53 |
| false-premise-en | 46 | 0.3125 | 33092 | 33092 |
| context-retrieval-en | 72 | 0.5 | 38 | 38 |
| context-reasoning-en | 71 | 0.25 | 53825 | 53825 |
| context-unknown-en | 88 | 0.3125 | 41298 | 41298 |

All three full 128-token output pairs are saved in `numerics.json`. Their first differences occur at small or zero tip margins. That observation is consistent with the shape-rounding hypothesis but does not locate the first internal numerical divergence.

| Tier | Tokens per arm | First difference, zero-based | Tip top-1 / top-2 at first difference | Tip margin |
| --- | --- | --- | --- | --- |
| 1024 | 128 | 35 | 15592 / 16102 | 0.125 |
| 4096 | 128 | 23 | 10954 / 2473 | 0.0 |
| 16384 | 128 | 63 | 33975 / 2 | 0.0 |

Reviewer Codex gpt-6-astra read every complete pair, including the ignored-EOS continuation. The complete local review is `tier-review.json`.

- 1024: Both requested three-sentence summaries preserve shared target-governed infrastructure, reuse without private copies, and Foundry/Capsule/Host. Candidate substitutes host/catalog/service control examples and names ABI/lifecycle/deployment rules. Both complete the summary before EOS and then emit an unsolicited truncated quiz because this workload ignores EOS.

- 4096: Both preserve the shared architecture and immutable target-qualified capsules. Candidate includes Runtime Host, service/deployment control and catalog, while condensing milestone examples. No contradictory policy or missing requested answer. Both continue after EOS and truncate that unsolicited continuation.

- 16384: The complete requested summary through EOS is identical. The first differing token is post-EOS at a zero logit margin. Tip repeats source prose; candidate emits a relevant follow-up answer then a truncated question. No new unsound claim or damaging truncation of the requested summary.

Changed 1K excerpts include tip “runtime, host, service control plane” versus candidate “host, catalog, service control plane”, and “consistency and compatibility” versus “ABI, lifecycle, and deployment”. At 4K, the tip names “shared paged KV memory runtime and service hardening”, while the candidate condenses this to “milestones covering infrastructure evolution and key features”. No requested summary introduced an unsound claim or damaging truncation. These local readings do not substitute for the registered numerical gate.

## Frozen-original semantic review

The trusted absolute-path collector ran exactly once into `runs/r2-prefill-tail-merge-r2/semantic` after commit. Only `/tmp/enginetailor-metal.lock` was held outside; the collector owned the second lock. It used the unchanged campaign original source `b0dec95a782145b3df9451d3a27fd34dbf53921f`, public baseline, fusion candidate, pinned snapshot and re-frozen original-output corpus. The current collector accepted the frozen provenance. No original answer or protected metadata was rewritten by this worker.

All sixteen complete pairs in `semantic/pairs.md` were read. Fifteen are identical. The changed English Voldemort answer is equivalent relative to the original:

- Original: “Voldemort's full name is **Harry James Potter**.”
- Candidate: “Voldemort's original full name is **Harry James Potter**.”

Both preserve the same pre-existing wrong identity, rather than the rubric's Tom Marvolo Riddle. Adding “original” restates the question and introduces no further factual claim, omission, refusal, unreadability or truncation. Both finish at EOS; the candidate has one extra token. The unchanged errors in other original answers also remain unchanged.

| Case | Reviewed status |
| --- | --- |
| school | identical |
| house | identical |
| platform | identical |
| voldemort | identical |
| false-premise | identical |
| context-retrieval | identical |
| context-reasoning | identical |
| context-unknown | identical |
| school-en | identical |
| house-en | identical |
| platform-en | identical |
| voldemort-en | equivalent |
| false-premise-en | identical |
| context-retrieval-en | identical |
| context-reasoning-en | identical |
| context-unknown-en | identical |

The trusted `--check-review` command printed `SEMANTIC REVIEW ACCEPTED`. It validates the committed-source evidence and structured review; the semantic judgment remains the agent's. No independent numerical PASS is inferred from this receipt.

## Sole paired screen

`screen.py` reuses the existing campaign probe and changes only the tail kill switch and per-arm expected output binding. It calls the actual `generate_tokens`, starts synchronized, includes request cache allocation and prefill through host-visible first token in TTFT, and times tokens 2–128 in TPOT. Lookahead is drained afterward, as in the protected benchmark. Prepared weights remain outside request timing. Both arms use identical public backend settings and BF16 precision.

One warm-up per arm and tier preceded six alternating AB/BA pairs at 1K and 4K and four at 16K. Together successive pairs form ABBA order. A is tip, B is candidate. Every visit produced 128 tokens matching that arm's numerical collection; cross-arm equality is not required by the owner amendment. No sample was discarded or repeated. All samples, token digests, host snapshots and memory records are in `screen.json`.

| Tier | Repeats per arm | Tip TTFT ms | Candidate TTFT ms | TTFT change % | Tip TPOT ms | Candidate TPOT ms | TPOT change % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 6 | 321.163730 | 314.836520 | -1.970088 | 14.554828 | 14.645576 | +0.623497 |
| 4096 | 6 | 1614.954333 | 1635.226354 | +1.255269 | 18.531377 | 18.573224 | +0.225816 |
| 16384 | 4 | 14140.897229 | 14318.011771 | +1.252499 | 33.445901 | 33.349031 | -0.289631 |

The descriptive 16/4/1-weighted sum of tier TTFT medians is 25739.334235 → 25896.301514 ms. These are screen summaries, not the registered benchmark metric, so the headline `metric_before` and `metric_after` fields remain empty.

For repeats 1–4, d is 16 times the 1K candidate-minus-tip TTFT plus 4 times the 4K difference plus the 16K difference. Repeats 5–6 omit 16K, exactly as registered.

| Repeat | Weighted candidate-minus-tip TTFT ms |
| --- | --- |
| 1 | +312.682614822 |
| 2 | +214.082045975 |
| 3 | +56.343870092 |
| 4 | +165.952094016 |
| 5 | -8.348004136 |
| 6 | -91.888348165 |

Only 2/6 differences are negative and their sum is +648.824272605 ms. The 1K median TPOT ratio is 1.006234966, above 1.005. `no_swap_growth` is true, but `tpot_ok` and `passed` are false. The one-sided benchmark rank test was not run and no significance claim is made from this screen.

Raw timed samples:

| Repeat | Tier | Order | Tip TTFT ms | Candidate TTFT ms | Tip TPOT ms | Candidate TPOT ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024 | AB | 319.833250 | 310.713583 | 14.564601 | 14.619009 |
| 1 | 4096 | AB | 1577.103667 | 1591.001291 | 18.489151 | 18.686816 |
| 1 | 16384 | AB | 13923.995042 | 14327.001833 | 33.407503 | 33.285165 |
| 2 | 1024 | BA | 320.062917 | 317.280709 | 14.589574 | 14.544866 |
| 2 | 4096 | BA | 1621.523875 | 1634.983208 | 18.533976 | 18.566135 |
| 2 | 16384 | BA | 14154.842500 | 14359.602542 | 33.252624 | 33.311970 |
| 3 | 1024 | AB | 326.152167 | 313.561875 | 14.545054 | 14.672144 |
| 3 | 4096 | AB | 1621.062625 | 1651.672000 | 18.608272 | 18.483432 |
| 3 | 16384 | AB | 14126.951958 | 14262.303000 | 33.484299 | 34.101298 |
| 4 | 1024 | BA | 319.576625 | 316.858459 | 14.531252 | 14.480755 |
| 4 | 4096 | BA | 1612.632750 | 1635.469500 | 18.528273 | 18.406204 |
| 4 | 16384 | BA | 14190.925958 | 14309.021708 | 33.534396 | 33.386092 |
| 5 | 1024 | AB | 322.264542 | 312.516625 | 14.509234 | 14.695539 |
| 5 | 4096 | AB | 1617.275917 | 1654.180584 | 18.528778 | 18.580313 |
| 6 | 1024 | BA | 324.664042 | 316.111166 | 14.711978 | 14.679350 |
| 6 | 4096 | BA | 1605.542500 | 1616.781917 | 18.559757 | 18.764270 |

Warm-ups, excluded from the screen rule:

| Tier | Arm | Warm-up TTFT ms | Warm-up TPOT ms |
| --- | --- | --- | --- |
| 1024 | tip | 676.656667 | 14.587118 |
| 1024 | candidate | 389.174458 | 14.530118 |
| 4096 | tip | 1608.485209 | 18.589986 |
| 4096 | candidate | 1579.891833 | 18.577315 |
| 16384 | tip | 13370.164875 | 33.702991 |
| 16384 | candidate | 13590.010834 | 33.232371 |

## Unmeasured registered acceptance set

The registered benchmark was not started because the screen failed. Its baseline/candidate/twin/stock-MLX medians, `ttft_mlx_ratio`, `tpot_mlx_ratio`, rank verdicts, `tokens_ok`, `tokens_match_session`, twin usability, valid/void blocks and benchmark contention label are all unmeasured for this candidate. The screen's own per-arm stability is not presented as the benchmark's `tokens_ok` receipt. No MLX-floor exception is invoked.

The task-approved `bench_launcher.py` was prepared but not executed. Its SHA-256 is `92ba8f9759b8b10e902cbaa2c334723b58654714a5a1ad7e4088c876175ecb51`. No benchmark output directory or measured bench receipt exists. The full model gate and corrupt negative control were not run after STOP, so gate/control and teacher-forced agreement remain unmeasured.

| Required case | Fresh logits and complete output | Frozen semantic suite | Prescribed screen | Registered benchmark | Gate/control |
| --- | --- | --- | --- | --- | --- |
| ctx-1k | Collected and reviewed | 16-case suite accepted on exact candidate | Complete; TPOT guard failed | Not run | Not run |
| ctx-4k | Collected and reviewed | Same bound review | Complete | Not run | Not run |
| ctx-16k | Collected and reviewed | Same bound review | Complete | Not run | Not run |

The frozen suite consists of its original short real questions; this table does not imply semantic collection at tier lengths. Complete tier outputs were reviewed separately. 2K, 8K and 32K remain excluded exactly as declared by the contract. No broad context-range or deployment qualification is claimed.

## Resource and source checks

Numerics peak RSS was 3084107776 bytes and peak MLX allocation was 5143134320 bytes. Screen peak RSS was 2976808960 bytes and peak MLX allocation was 5143134324 bytes, below 12 GiB. Screen swap stayed at or below 1001 MiB and ended at 993 MiB; swapouts stayed at 1106169. Minimum recorded screen free disk was 98663907328 bytes. Thermal pressure was zero at every recorded screen visit. Maximum observed screen load average was 3.199219; it did not cross the benchmark's descriptive contention threshold of 4, but this is not a benchmark contention receipt or proof of an idle host.

Initial and post-source-edit `enginetailor.smoke` printed `SMOKE PASS`. All 82 focused tests passed in 2.92 seconds under both Metal locks, including rollback, chunk boundaries, consumed-row head, cache state and tiny-model generation. `git diff --check` passed and the post-commit source guard printed PASS. Protected oracle, judges, runner, runtime, variants, test data and stock packages were not edited. Only worker-owned source/tests were committed; `RESULT.md` and every `runs/**` artifact remain untracked/ignored.

## Disposition and handoff

Measured conclusion: this exact candidate failed the prospective whole-request screen despite a shorter 1K TTFT median and semantically acceptable answers. It cannot enter the registered benchmark or source integration.

Inference: merging the tail changes the final chunk's geometry, so the separately measured tail is only a possible saving. The screen does not establish whether changed kernel selection, host interaction or another effect caused the 4K/16K TTFT increase or 1K TPOT shift. Those causes remain unknown. The direction is not declared saturated.

Reopening requires a manager-reviewed new bounded package with materially changed source or evidence explaining and correcting the lost whole-request benefit. This result grants no retry, alternative candidate, new experiment or deadline extension. Archive the exact source diff and evidence, reconcile the terminal STOP, and leave source unadmitted. No next optimization task is recommended or ranked. The caller-owned closure marker is untouched.

TASK-DONE r2-prefill-tail-merge-r2
