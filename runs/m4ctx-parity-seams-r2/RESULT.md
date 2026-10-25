---
slug: m4ctx-parity-seams-r2
verdict: STOP
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_tpot_ms
metric_before: 73.68894652359799
metric_after: 69.21708038384898
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_outcomes: cross-backend-norm-rope-cast-parity=HELD;compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE;qk-norm-rope-fusion-under-graph=NOT_APPLICABLE;decode-retirement-overlap-device-feedback=HELD
direction_id: m4ctx-parity-seams-pipelined
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The sole registered benchmark failed TPOT A/A twin calibration despite positive paired candidate gain and passing quality checks.
direction_evidence: RESULT.md,runs/m4ctx-parity-seams-r2/bench-context/bench-context.json,runs/m4ctx-parity-seams-r2/gate.json,runs/m4ctx-parity-seams-r2/control.json,runs/m4ctx-parity-seams-r2/semantic/receipt.json,runs/m4ctx-parity-seams-r2/semantic/review.json
direction_reopen_trigger: Separately authorized evidence that resolves the calibration failure and a new prospectively fixed trial with usable A/A twins and all quality guards; this spent trial must remain rejected.
summary: STOP because TPOT twin calibration failed; gate 220/222, corrupted control 0/222, and all 16 frozen answers identical.
---

# Final result

STOP. The sole registered benchmark measured a 6.413624% Hodges-Lehmann paired TPOT gain, but its TPOT A/A twin was unusable. The floor-only waiver cannot waive that failure. No source admission, integration, deployment, independent acceptance, or campaign closure is claimed. The mechanism remains inconclusive under this apparatus calibration; this is not evidence that it cannot help.

The committed worker candidate is `5715eccb46b46eef82567b0c7ffb6b29ed4c196d`. The dispatch comparison and still-trusted integration parent is `bce1c8167b2e0b3f4a5379c93dc95e5fb8d8aada`. Only `candidate_fusion.py`, `fusion_kernels.py`, and `tests/test_mlx_candidate_fusion.py` differ from that parent. They are Git-blob-identical to authorized candidate C at `8885ee759b3dad7127f04ac3a98a6eb121cf2b12`. Source remained unchanged through the benchmark, gate, control and semantic collection. `default_on: true` describes this task branch's selected fusion path, not an admitted default on main.

The compiled v2 contract has no warnings or unresolved target, command, metric, repeat, budget or gate ambiguity. This is Qwen3-0.6B BF16 revision c1899de289a04d12100db370d81485cdf75e47ca on one Apple M4, 16 GiB. The workload has real-document prompts of exactly 1024, 4096 and 16384 tokens, 128 greedy output tokens, B1 and fresh request KV. The immutable deadline is 2026-10-25T16:16:53Z.

## Evidence, hypothesis and selection

The source-bound baseline profile in `runs/m4ctx-parity-seams-r2/baseline-profile.json` used `enginetailor.models.mlx.profile --candidate-variant fusion --prompt-tokens 1024 --steps 128 --max-context 32768`. It measured synchronized decode at 17.180773 ms/token. Diagnostic wall roles were 68.08% sync wait, 26.89% async scheduling and 5.00% graph construction. These are barriered wall observations, not exact GPU kernel shares, additive recoverable headroom, or a hardware ceiling. Its actual device manifest is Apple M4 despite inherited M1 Pro wording in the profiler's target text.

The bounded hypothesis was that one shared, pre-sized immutable BF16 cosine/sine tuple through offset 16511 would remove request-time growth while preserving the runner's arithmetic. The task required comparison with reused candidate C, which already combined exact native parity seams, token-only asynchronous generation, and 2048-token cache-only prefill. The screen nominated the sizing fix only if its sum of tier TPOT medians improved over C without a TTFT median regression above 1%.

The fix built 17,408 rows shared by all 28 RoPE instances. Install cost was 92.797916 ms and 8,912,896 added active bytes. It passed all 1,183 real-activation seam comparisons and all six public-token checks. The screen took 325.477804 seconds, below the 900-second device budget. It used six samples per arm at 1K and 4K and two at 16K. The sum of tier TPOT medians was 73.804442 ms for dispatch base, 69.411791 ms for C, and 69.444323 ms for the sizing fix. The fix was 0.046868% slower than C, neutral at this scale. Following TASK 1c, the worker restored C unchanged. Both candidate screens are spent.

Raw samples, warmups, tokens, installation timing and resources remain in `runs/m4ctx-parity-seams-r2/screen.json`. Selection is in `selection.json`; the full per-arm table is in `ROUND.md`. A CPU smoke run briefly overlapped part of the 4K screen, and 16K has only two pairs. All samples were retained. These limitations preclude an admitted speedup from the screen. The rejected sizing files and exact patch remain under `rejected-sizing/` for archival.

The shared-storage mechanism draft remains at `runs/m4ctx-parity-seams-r2/recipes/shared-position-table-warm-lifetime.md`. It distinguishes a local memory observation from an inferred warm-cache explanation and independent acceptance. The final C retains 249,561,088 table bytes after the largest tier, compared with the sizing trial's 8,912,896 bytes. This is retained table storage, not a measured reduction in whole-process peak RSS. No new causal recipe is inferred from the unexplained twin asymmetry.

## Sole registered benchmark

The exact registered arguments ran through the TASK 1d launcher, in the foreground of one chaser turn. The launcher only replaced ancestor discovery as authorized; the protected benchmark was unchanged. Launcher SHA256 is `aa95b7428d989e2d40d6290054626f6ba46e9b9efa536b1725af81da9931bf59`.

```sh
python runs/m4ctx-parity-seams-r2/bench_launcher.py run --out runs/m4ctx-parity-seams-r2/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion
```

`round2-bench-command.json` binds its arguments, exit code 0 and full output. `bench-context/bench-context.json` is the protected raw receipt. All 10 attempted ABBA/BAAB blocks were valid. No block was dropped, contaminated or redrawn. The host receipt duration was 2425.493 seconds. Swap growth was 20.06 MiB, thermal pressure was nominal, `contended=false`, and there was no resource stop.

Verbatim terminal verdict:

```text
BENCH REJECT reasons=candidate TPOT slower than MLX at 1024,4096,16384; A/A twin unusable
```

`tpot.admitted=true`, paired workload gain=0.06413623610786323, exact one-sided p=0.0009765625, and no TPOT tier regression. `ttft.no_cell_regression=true`, `ttft_twin.usable=true`, and `tokens_ok=true`. However, `tpot_twin.usable=false`. The failing 4096 twin cell has p_faster=0.0048828125, below the fixed 0.05/8=0.00625 calibration threshold. Its median gain is only 0.211659%, but the registered rule has no effect-size waiver. The cause is unknown. The owner amendment waives only MLX-floor rejection, so it cannot admit this run.

The front-matter before/after numbers are medians of the ten block-level sums of tier TPOT arm medians, 73.688946524 to 69.217080384 ms. Baseline range is 69.311672571..74.132890579 ms and candidate range is 65.890813807..69.608513291 ms. These descriptive medians are distinct from the paired Hodges-Lehmann statistic. Their derived block values are in `round3-suite-summary.json`; raw measurements remain in the protected receipt.

Per-request medians across valid timed visits follow. Each arm has 20 visits per tier. Block-arm statistics use a different aggregation.

| Tier | Arm | TPOT ms | TTFT ms |
|---|---|---:|---:|
| 1024 | baseline | 16.722536252 | 326.011145999 |
| 1024 | candidate | 15.055503122 | 325.239874999 |
| 1024 | twin | 16.719170606 | 326.048875002 |
| 1024 | mlx | 15.021618602 | 329.758687998 |
| 4096 | baseline | 20.707825953 | 1777.087750001 |
| 4096 | candidate | 19.159745571 | 1718.353499999 |
| 4096 | twin | 20.587939795 | 1770.610271002 |
| 4096 | mlx | 19.045647799 | 1725.717666999 |
| 16384 | baseline | 36.268856795 | 15557.996562500 |
| 16384 | candidate | 34.781839075 | 14847.778312502 |
| 16384 | twin | 36.172270177 | 15564.990145500 |
| 16384 | mlx | 34.275987535 | 14890.908166501 |

The following ratios are medians of within-block arm-to-MLX ratios.

| Tier | Base TPOT/MLX | Candidate TPOT/MLX | Base TTFT/MLX | Candidate TTFT/MLX |
|---|---:|---:|---:|---:|
| 1024 | 1.113232880447 | 1.001910376538 | 0.987969193833 | 0.986773693391 |
| 4096 | 1.086695153665 | 1.003874605873 | 1.029381038727 | 0.994562114947 |
| 16384 | 1.055769819262 | 1.017445750888 | 1.045370914047 | 0.997384726019 |

## Exactness and registered quality

The unchanged final candidate passed 1,183 captured seam calls with zero bit mismatches, all 28 layers plus final norm. `final-c/exactness-summary.json` records per-shape calls and mismatch counts for 1023/2047/2048-token prefill chunks, one-token prefill and decode at the three context tiers. `final-c/exactness.json` retains full evidence. `final-c/tokens.json` records 128-token equality to public for both the session loop and `generate_tokens` at all three tiers. These prior measurements were checked for source binding and were not redrawn.

This final turn ran the remaining registered quality sequence on the same commit, each model process under both Metal locks. The gate returned `GATE PASS top1=220/222 median_ms_per_token=16.113891`. Chinese is 108/109, English 112/113, aggregate 99.099%. The diagnostic P512 synchronized timing samples were 16.224133858, 16.113890748, 16.253803150, 15.962305118 and 16.056117126 ms/token, with two warmups and five repeats. Peak MLX memory was 1,647,182,056 bytes. This P512 timing is not the registered three-tier metric and has no same-command baseline draw in this task; no gain is inferred from comparison with the 1K profile.

The negative control returned `CONTROL PASS`, convicting all corrupted predictions at 0/222, Chinese 0/109 and English 0/113. Full source-bound command receipts are `gate.json` and `control.json`. No oracle or gate edits, dependency installation, CUDA vendor probe, device selection change, or stock site-package mutation occurred. The gate printed the existing optional CUDA DeepGEMM fallback warning while its MPS/MLX path completed successfully; no required target dependency was missing.

## Frozen-original semantic review

The trusted `orchestrate/semantic_compare.py` collected against the campaign's frozen `original-output`, using runtime `mlx-m4ctx`, baseline public and candidate fusion. It did not regenerate the originals. Collection and CPU review-check commands are in `semantic-command.json` and `semantic-check.json`. The latter returned `SEMANTIC REVIEW ACCEPTED`.

Reviewer Codex /root read every complete original/candidate pair, including existing wrong answers, omissions and unsupported claims. All 16 pairs have identical text, token IDs and EOS finish reasons, with zero replacement characters or unexpected controls. The complete pair-specific judgments and excerpts are in `semantic/review.json`. Existing errors include the Chinese house answer naming 魔法部, both station answers, both Voldemort names, both false-premise answers, Chinese Ron reasoning, and the English breakfast answer. They remain original errors, not optimization regressions. In the previously sensitive Chinese platform case, both outputs are exactly `霍格沃茨特快列车从伦敦的**伦敦站**出发。`; no destination claim was introduced. No pair is uncertain, pending or regressed. Semantic review is an agent judgment and does not override the numerical or performance gate.

Frozen original JSON SHA256 is `f6ac662ace80412bce28e927b87f6c3186cbafe56365b6975fe081d6284c85b8`. Full pair JSON SHA256 is `948c9db664e5ba562f9edddfbf89bf1f03518d0104b1051e0d83f44382eb6c7a`. `semantic/receipt.json` binds the input, suite, original, candidate and pair artifacts. The trusted check validates the model, source and generation bindings.

## Recipe outcomes and scope

- `cross-backend-norm-rope-cast-parity=HELD`. Retain uniform oracle cast/order semantics. Final seam bits, bilingual gate and all frozen answers preserve the intended correctness mechanism. This does not admit performance.
- `compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE`. No new compiler-boundary experiment was authorized or run. The selected native parity kernels retain the compiled parity fallback. No isolated compiler gain is claimed.
- `qk-norm-rope-fusion-under-graph=NOT_APPLICABLE`. No joint QK fusion or CUDA graph trial occurred. Prior rejected transfers remained skipped.
- `decode-retirement-overlap-device-feedback=HELD`. Reused token-only asynchronous device feedback preserves all tested outputs. This is reuse/correctness evidence; the combined candidate does not isolate the generator gain or transfer a CUDA host-gap magnitude.

The additional `parity-seam-table-memoization` memory motivated the sizing trial. Its arithmetic and storage reuse held locally, but warm latency did not improve. No rejected sizing code remains live. All inherited variants have VERDICT docstrings. Their provisional historical wording and older 1,014-call count do not supersede the current 1,183-call receipts or this STOP verdict. Source is frozen to preserve exact benchmark and semantic binding.

## Execution and handoff

Round 1 performed the sizing hypothesis, round 2 spent the sole registered benchmark, and this turn completed one bounded quality-and-terminal-report action. No timing trial or candidate was redrawn. The initial smoke passed; the existing source-bound final checks also include 40 focused tests and guard PASS. This turn reruns smoke after report edits before the final worker handoff. The source guard receipt is `guard-final.json`; final smoke and handoff receipts are retained under this run.

The worker's own trusted submission preflight returned `not_configured`; `trusted-judge.json` is absent, so no external evaluator best action exists. The current trusted campaign state at turn start was running with no accepted successor, result or closure marker. The comparison parent remains the integration commit above, never unverified HEAD. Receipts are `round3-preflight.json` and `round3-trusted-status.json`.

GitHub Project tracking remains unavailable because the authenticated CLI/API attempt returned HTTP403 rate limiting, matching prior rounds. No issue or checkpoint update was claimed. This terminal worker action does not create a PR or publish source. Reports, semantic review, run measurements and the local recipe draft remain untracked/ignored. Worker-owned source and tests were already committed before all final measurements.

The poteto-mode Session pickup and Perf issue checks preserved spent trials. Prove It Works required actual receipts and source binding before accepting inherited claims. Benchmark checklist kept the calibration rejection decisive. The decision log is `decisions.tsv`. Cross-model trail review and delegation were skipped under the user's one-chaser, no-background-agent rule; independent verification belongs to the deterministic supervisor.

Reopening requires separately authorized preparation that resolves the A/A failure and new calibrated evidence under a new bounded contract. This is a reopen condition, not a next-task recommendation or permission to repeat this run. The original deadline and frozen references remain unchanged. Only root or the trusted service may write `campaign.closed`.

TASK-DONE m4ctx-parity-seams-r2
