---
slug: r2-prefill-cpu-split-tune
verdict: STOP
gate: n/a
default_on: true
win_bar_met: false
strategic_merge: false
regressions: fixed paired screen failed; no registered acceptance established
metric_name: suite_ttft_ms
metric_before: 25671.330694480275
metric_after: 25618.279124006222
metric_direction: lower
metric_source: prescribed_same_process_screen_only_not_registered_benchmark
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_ids: none
direction_id: r2-prefill-cpu-split-tune
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Shared-cast candidate failed fixed screen with 4 of 6 negative weighted differences and positive total difference.
direction_evidence: RESULT.md,runs/r2-prefill-cpu-split-tune/r02/numerics-screen.json,runs/r2-prefill-cpu-split-tune/calibration/calibrate.json
direction_reopen_trigger: New owner-authorized source-bound evidence under a separately registered protocol; no retry is authorized by this result.
summary: Exact numerical parity passed but the sole prescribed screen rejected shared casts; no registered benchmark or quality acceptance claimed.
---

# Shared-cast refinement stopped at its fixed screen

The sole combined candidate failed TASK section 1d. Four of six weighted TTFT differences were negative, below the required five, and their sum was +142.195600 ms rather than negative. All numerical checks passed. Every tier's median TPOT ratio stayed below 1.005 and swap did not grow. The screen therefore requires STOP without a registered benchmark. No benchmark, gate, negative control or semantic collection was run after rejection. No gain is admitted and no candidate source is eligible for integration.

The front-matter numbers are the 16/4/1-weighted sums of the separate arm medians from the screening requests only. They are not registered benchmark measurements. Their apparent improvement does not override the prospectively fixed paired rule.

## Source, environment and scope

Fixed target is Qwen/Qwen3-0.6B BF16 revision c1899de289a04d12100db370d81485cdf75e47ca on one Apple M4 with 16 GB unified memory. Registered workload remains 1024, 4096 and 16384 real-document input tokens, 128 greedy output tokens, batch and concurrency one, fresh KV. Excluded input lengths remain 2048, 8192 and 32768 for the contract's recorded reasons. No quantization or precision substitution occurred.

Dispatch base and latest independently verified campaign best are efc82492f0b11d13af848b25d1f3dc5017c1df5f. The prior verify/merge receipt is recorded in calibration/preflight.json. This session independently read the trusted campaign state and ran submission_preflight from its own permissions. The external judge is not configured, so no external best action or external PASS is claimed. The target-specific reproduce_campaign preflight passed against optimization-r2.json with the immutable prepared Mac venv. No dependency was installed, removed or changed.

The measured candidate is 3c94dd7a6b3bce3b0e7899a57fe451cacae1fb28. Final worker commit is 3a9574de3753bdd82f814af435fff51f1a232408. The later commit changes only the helper's VERDICT docstring. r02/source-binding.json verifies equal executable ASTs after removing docstrings and an unchanged test blob. This is source binding, not independent acceptance. Only candidate_fusion.py and its allowed test file changed. default_on means the rejected task-branch candidate was on during its test; it does not mean campaign integration or publication. Both worker-owned changes are committed. RESULT.md and all runs evidence remain untracked or ignored.

Initial and post-edit smoke passed. All 70 fusion tests passed in 2.82 seconds under both Metal locks. The first file-based diagnostic launch exited before a model load because the repository was absent from sys.path. Relaunch with PYTHONPATH=. selected the existing local package. This was an invocation correction, not a missing installed dependency, numerical retry or screen rerun. Git printed a packed-refs.lock permission error during commits but returned zero; rev-parse, show and clean tracked status confirmed both commits.

GitHub Project README access failed with HTTP 403 rate-limit. No successful tracking read, issue lookup, metadata write or PR is claimed. This continuing campaign's metadata reconciliation remains with the manager. Contract version 2 has no legacy warnings or unresolved benchmark/metric/budget ambiguity.

## Evidence and hypothesis

Before source edits, this worker read the profiling and engine-design skills, recipes/INDEX.md, EXPERIENCE.md, projection-weight-fusion, the prior split RESULT, the campaign plan and the prior round's real dependent-chain calibration. The historical attribution puts GEMMs near 63% of 4K TTFT and 30% of 16K TTFT, with causal SDPA near 68% at 16K. Those figures motivate the lever and are not a new gain or hardware ceiling.

The prior round's barriered boundaries at 4096 rows were o 771.210 ms, down 212.994 ms and gate 204.413 ms in a 1677.520 ms instrumented path. At 1023 rows they were o 96.728, down 67.727 and gate 63.845 ms in 395.882 ms. These are synchronization boundaries; o includes attention waiting. They are not additive GPU-busy GEMM attribution. The calibration's non-instrumented paired complete-chain timings are the selection evidence.

Hypothesis was that one FP32 CPU input cast across q/k/v and one across gate/up would reduce full-request TTFT while preserving every result. At M>=4095, the candidate retains 25% CPU columns, public MLX CPU-stream FP32 matmul, one BF16 round and unchanged GPU prefix/concatenation. Threshold, fractions, generation schedule, KV, norms, RoPE and attention arithmetic stay fixed. BF16-input CPU matmul was not tried, so no new accumulation claim for that alternative is made.

Model the Domain scoped one cast to each layer's sibling group and identical source object. The final sibling releases the group, and runner cleanup releases any remainder. A second design would replace attention and MLP forward bodies to pass a cast explicitly. The closure design preserved their existing execution order with a smaller source change. ENGINETAILOR_FUSION_CPU_SHARED_CAST=0 restores independent casts for the paired screen. ENGINETAILOR_FUSION_CPU_SPLIT=0 retains the GPU-only rollback. Sequence Work into Verifiable Units put smoke and tests before exact numerics and numerics before the prescribed screen. No background agent or inner campaign loop ran; the user required one native chaser action. No independent agent review is claimed.

The projection-weight-fusion recipe's M4 concatenation rejects remained skipped because their reopen preconditions did not change. No concatenation, fraction redraw or lower-threshold candidate was introduced. TASK recipe_ids remains none. Local transferable notes live under r02/recipes and are not accepted public recipes.

## Calibration selection, prior round and spent once

The complete 46-cell calibration took 588.230 seconds under both locks, below its 720-second limit. Every cell used five alternating pairs on real prompt prefixes through the dependent 28-layer path. All measured cache states matched the tip. Full samples and configuration maps remain in calibration/calibrate.json. It was not rerun this turn. Shared casts at 4096 rows had 4/5 paired wins; lower-row splitting and changed fractions did not justify a new setting. The selected candidate keeps T=4095 and 25% columns. This table describes exploratory calibration, not acceptance.


Each row has five measured pairs. Ratios below are medians of candidate/baseline within each pair. Raw ordered samples and effective column maps are in calibrate.json. Ranges are per-arm min..max. All rows have exact 28-layer KV parity.

| Rows | Refinement | Baseline median [range] ms | Candidate median [range] ms | Median paired ratio | Faster pairs |
|---:|---|---:|---:|---:|---:|
| 1023 | shared-cast-vs-unshared25 | 314.763083 [297.698875..324.529833] | 303.964709 [302.324958..321.325000] | 0.999740388 | 3/5 |
| 4096 | shared-cast-vs-unshared25 | 1521.116834 [1475.709375..1534.966000] | 1505.527083 [1496.132209..1514.727917] | 0.989751115 | 4/5 |
| 1023 | split25-vs-tip | 300.377833 [299.499084..300.836583] | 310.983583 [309.163375..323.257666] | 1.035308032 | 0/5 |
| 1023 | q-fraction-0.20-vs-tip | 301.879375 [299.243833..305.449917] | 319.325292 [315.124584..321.749875] | 1.052303036 | 0/5 |
| 1023 | q-fraction-0.30-vs-tip | 302.372000 [302.211958..302.987709] | 319.386542 [313.551542..332.189333] | 1.055082106 | 0/5 |
| 1023 | q-fraction-0.33-vs-tip | 302.541500 [302.056583..306.655084] | 324.931667 [316.282250..328.892000] | 1.072514421 | 0/5 |
| 1023 | k-fraction-0.20-vs-tip | 307.401584 [305.452250..316.890208] | 334.494041 [315.520416..381.851792] | 1.090602890 | 0/5 |
| 1023 | k-fraction-0.30-vs-tip | 316.562958 [314.445792..318.971417] | 331.225250 [318.338542..346.829333] | 1.041371065 | 0/5 |
| 1023 | k-fraction-0.33-vs-tip | 317.807292 [317.394709..323.076333] | 337.301292 [317.742500..368.360625] | 1.049096929 | 0/5 |
| 1023 | v-fraction-0.20-vs-tip | 320.220291 [317.290750..323.658584] | 319.753500 [314.553917..329.206166] | 0.993194094 | 3/5 |
| 1023 | v-fraction-0.30-vs-tip | 324.316208 [322.975667..327.836750] | 352.650125 [328.576792..386.980208] | 1.090105346 | 0/5 |
| 1023 | v-fraction-0.33-vs-tip | 323.657500 [322.258041..325.848375] | 335.618791 [326.676375..345.425291] | 1.041459788 | 0/5 |
| 1023 | o-fraction-0.20-vs-tip | 323.803542 [322.192208..323.936084] | 331.069084 [321.083417..373.023667] | 1.022438118 | 2/5 |
| 1023 | o-fraction-0.30-vs-tip | 322.780375 [322.059500..325.568750] | 336.559583 [323.251250..348.086625] | 1.033758870 | 0/5 |
| 1023 | o-fraction-0.33-vs-tip | 322.982375 [321.405875..324.271750] | 332.830541 [325.958542..347.797667] | 1.029465689 | 0/5 |
| 1023 | gate-fraction-0.20-vs-tip | 323.397291 [321.918250..324.050500] | 330.971792 [323.355208..337.123792] | 1.025002172 | 1/5 |
| 1023 | gate-fraction-0.30-vs-tip | 320.440292 [320.086541..321.730458] | 328.436875 [322.983250..347.152583] | 1.020844831 | 0/5 |
| 1023 | gate-fraction-0.33-vs-tip | 322.698708 [320.564125..322.899458] | 332.765042 [324.767833..340.831208] | 1.030553114 | 0/5 |
| 1023 | up-fraction-0.20-vs-tip | 323.121625 [321.508167..324.694958] | 329.402167 [322.986958..347.989792] | 1.019437083 | 0/5 |
| 1023 | up-fraction-0.30-vs-tip | 323.605333 [321.358709..324.833375] | 336.450083 [329.209583..348.701584] | 1.035762052 | 0/5 |
| 1023 | up-fraction-0.33-vs-tip | 322.733500 [321.747750..324.027500] | 340.876958 [328.975417..404.488333] | 1.053243974 | 0/5 |
| 1023 | down-fraction-0.20-vs-tip | 322.305291 [321.370292..322.654958] | 321.735083 [318.061834..336.884291] | 1.001135111 | 2/5 |
| 1023 | down-fraction-0.30-vs-tip | 323.901416 [321.354750..326.238958] | 341.849625 [331.766250..356.716875] | 1.055213022 | 0/5 |
| 1023 | down-fraction-0.33-vs-tip | 320.549542 [318.776833..324.407792] | 344.009416 [335.429833..357.485625] | 1.073186422 | 0/5 |
| 4096 | split25-vs-tip | 1602.912375 [1578.700292..1616.821166] | 1603.956959 [1599.282000..1618.604583] | 1.001113229 | 0/5 |
| 4096 | q-fraction-0.20-vs-tip | 1605.488000 [1570.352000..1618.664416] | 1601.613458 [1599.950166..1609.227250] | 0.999620854 | 3/5 |
| 4096 | q-fraction-0.30-vs-tip | 1606.204292 [1573.217292..1612.474584] | 1604.927709 [1596.806125..1616.946708] | 0.999205218 | 3/5 |
| 4096 | q-fraction-0.33-vs-tip | 1608.681583 [1577.443084..1621.168000] | 1613.236667 [1600.705250..1617.513167] | 1.002831563 | 2/5 |
| 4096 | k-fraction-0.20-vs-tip | 1612.053792 [1566.883375..1627.309875] | 1606.924042 [1604.772708..1614.075083] | 1.001253861 | 2/5 |
| 4096 | k-fraction-0.30-vs-tip | 1606.068541 [1563.951375..1607.867334] | 1616.030166 [1605.433750..1624.885000] | 1.005076807 | 1/5 |
| 4096 | k-fraction-0.33-vs-tip | 1598.516292 [1567.726875..1609.125542] | 1617.366959 [1603.035375..1624.668750] | 1.009961920 | 1/5 |
| 4096 | v-fraction-0.20-vs-tip | 1606.253875 [1569.601542..1615.282208] | 1597.410333 [1589.527042..1603.975125] | 0.995268485 | 4/5 |
| 4096 | v-fraction-0.30-vs-tip | 1627.349416 [1597.232417..1659.523292] | 1616.238958 [1606.741042..1677.350333] | 1.005681200 | 1/5 |
| 4096 | v-fraction-0.33-vs-tip | 1589.177583 [1552.633500..1596.258750] | 1604.346167 [1600.044458..1615.124125] | 1.011818494 | 0/5 |
| 4096 | o-fraction-0.20-vs-tip | 1586.138875 [1563.291958..1588.128917] | 1586.592916 [1579.221958..1594.853708] | 1.004176810 | 1/5 |
| 4096 | o-fraction-0.30-vs-tip | 1582.857166 [1555.649917..1591.872167] | 1595.407917 [1582.576875..1598.397583] | 1.007929175 | 1/5 |
| 4096 | o-fraction-0.33-vs-tip | 1586.455250 [1546.450334..1592.009000] | 1602.461791 [1600.809791..1608.155750] | 1.010089500 | 0/5 |
| 4096 | gate-fraction-0.20-vs-tip | 1602.620667 [1551.417333..1643.659208] | 1605.629792 [1591.870709..1608.690000] | 0.997244903 | 4/5 |
| 4096 | gate-fraction-0.30-vs-tip | 1580.474583 [1553.665750..1586.846334] | 1580.724250 [1577.003500..1591.401166] | 1.000990096 | 2/5 |
| 4096 | gate-fraction-0.33-vs-tip | 1587.875417 [1558.625834..1590.413083] | 1579.078333 [1566.202041..1583.694166] | 0.993799915 | 3/5 |
| 4096 | up-fraction-0.20-vs-tip | 1584.334292 [1551.990000..1587.732875] | 1593.494917 [1588.165416..1600.761708] | 1.008205935 | 0/5 |
| 4096 | up-fraction-0.30-vs-tip | 1608.163375 [1554.621333..1611.408083] | 1590.101334 [1581.802584..1676.794916] | 0.990232301 | 3/5 |
| 4096 | up-fraction-0.33-vs-tip | 1589.421584 [1572.157042..1598.696708] | 1592.852625 [1577.840500..1608.492375] | 0.999093142 | 3/5 |
| 4096 | down-fraction-0.20-vs-tip | 1587.150209 [1557.498584..1590.421500] | 1583.362917 [1579.147625..1591.209875] | 0.998903297 | 4/5 |
| 4096 | down-fraction-0.30-vs-tip | 1582.825750 [1555.466625..1587.586292] | 1591.729625 [1584.590958..1597.938875] | 1.006520958 | 1/5 |
| 4096 | down-fraction-0.33-vs-tip | 1574.336750 [1548.231375..1582.174083] | 1602.335625 [1600.767458..1615.334916] | 1.016999328 | 0/5 |

Columns are rounded to 64. Requested 20% at output width 1024 gives 256 CPU columns, identical to 25%; k/v/o/down 20% cells are duplicate effective configurations. They remain spent observations, not independent candidate wins or permission for a redraw. Requested 20/25/30/33% gives CPU counts q=448/512/640/704, k/v/o/down=256/256/320/384, gate/up=640/768/960/1024.

## Exact numerical collection

r02/numerics-screen.json records 392 joined projection checks, seven roles at every one of 28 layers at both 4095 and 4096 rows, using real document-prefix activations through the complete dependent model. Every candidate joined output matched both the tip's independent-cast expression and GPU-only projection bit for bit. The final layer's logits were evaluated, so final-layer MLP work was not pruned. There was no first numerical difference.

At each of 1K, 4K and 16K, first-token logits matched both the tip and the trusted 512-row session loop bit for bit. Every one of 128 generated tokens matched all three paths. All 16 frozen short prompts' first-token logits matched the tip. Their complete semantic outputs were not collected in this rejected round. Explicit FP32 CPU operands and FP32 accumulation are retained; no BF16 CPU-input replacement was introduced.

The frozen original corpus was read, never regenerated or overwritten. Its original.json SHA-256 was ae54f1fce08f7867502055597744cacbe26b43c66f8552b945b9132e332bb354. The corpus remains bound to original source b0dec95a782145b3df9451d3a27fd34dbf53921f. Numerical equality in this diagnostic is not a substitute for the registered gate or complete semantic comparison.

| Required case | Joined projection bits | First logits vs tip and trusted loop | 128 generated tokens vs both | Registered benchmark | Quality/semantic qualification |
|---|---|---|---|---|---|
| ctx-1k | Split excluded at 1023 rows | Exact | Exact | Unmeasured | Unmeasured |
| ctx-4k | All 196 at 4095 rows exact | Exact | Exact | Unmeasured | Unmeasured |
| ctx-16k | All 196 at 4096 rows exact | Exact | Exact | Unmeasured | Unmeasured |
| 16 frozen short prompts | Split excluded | All exact vs tip | Not collected in this action | Not applicable | Semantic comparison unrun |

## Prescribed screening requests

The screen used one warm-up per arm and tier, fresh KV and full 128-token requests. Each tier used ABBA blocks, reversing to BAAB on the next block. There were six samples per arm at 1K and 4K and four at 16K. A synchronized start, host first token, host last token and untimed lookahead drain match the registered timing boundaries. Both arms used the same process and resident weights. Every warm-up and sample reproduced the exact checked tokens. The screen took 271.029 seconds, below its 1200-second device budget.

| Tier | Samples per arm | Tip TTFT median [range] ms | Candidate TTFT median [range] ms | Tip TPOT median [range] ms | Candidate TPOT median [range] ms | Candidate/tip TPOT |
|---:|---:|---|---|---|---|---:|
| 1024 | 6 | 319.536042 [318.332167..319.814250] | 319.449604 [317.494125..320.305916] | 14.554291 [14.444766..14.707340] | 14.567731 [14.471227..14.680607] | 1.000923482 |
| 4096 | 6 | 1603.105792 [1581.894084..1619.944875] | 1600.088917 [1573.906416..1687.209750] | 18.638570 [18.488454..18.654793] | 18.581841 [18.479648..19.295524] | 0.996956392 |
| 16384 | 4 | 14146.330854 [14098.226875..14196.004583] | 14106.729792 [14082.940750..14218.027625] | 33.418937 [33.133810..33.470252] | 33.517104 [33.289363..33.576431] | 1.002937471 |

Raw samples are ordered by occurrence within each arm. The JSON retains global ABBA positions and block numbers. No sample was excluded or redrawn.

| Tier | Arm | TTFT samples ms | TPOT samples ms |
|---:|---|---|---|
| 1024 | tip | 318.332167, 318.343583, 319.434667, 319.778166, 319.637417, 319.814250 | 14.539972, 14.444766, 14.568610, 14.610216, 14.707340, 14.539537 |
| 1024 | candidate | 319.727125, 319.020458, 317.494125, 319.287000, 320.305916, 319.612208 | 14.490986, 14.549751, 14.471227, 14.680607, 14.585711, 14.617612 |
| 4096 | tip | 1593.608208, 1595.584459, 1581.894084, 1619.944875, 1617.802333, 1610.627125 | 18.591334, 18.625738, 18.654793, 18.653582, 18.488454, 18.651402 |
| 4096 | candidate | 1687.209750, 1619.469750, 1573.906416, 1592.903167, 1607.274667, 1591.936208 | 19.278658, 19.295524, 18.479648, 18.577070, 18.523746, 18.586613 |
| 16384 | tip | 14098.226875, 14118.417417, 14174.244292, 14196.004583 | 33.470252, 33.410850, 33.427024, 33.133810 |
| 16384 | candidate | 14218.027625, 14082.940750, 14120.768584, 14092.691000 | 33.530484, 33.576431, 33.503723, 33.289363 |

For r=1..4, d_r includes 16 times the 1K candidate-minus-tip TTFT, four times 4K and one time 16K. For r=5..6 it includes only the 1K and 4K terms.

| Repeat | Weighted difference ms | Negative |
|---:|---:|---|
| 1 | 516.526245992 | false |
| 2 | 70.894496792 | false |
| 3 | -116.475052244 | true |
| 4 | -219.339070885 | true |
| 5 | -31.414679892 | true |
| 6 | -77.996340056 | true |

Four negative differences fail the required five. Sum d_r = 142.195599707 ms fails the required negative sum. Median TPOT changes were +0.092348%, -0.304361% and +0.293747% at 1K, 4K and 16K, within the +0.5% screen limit. Swap did not grow. Numerics, token identity, TPOT and resource conditions cannot override either failed TTFT condition.

The 4K candidate samples 1687.210 and 1619.470 ms and the first 16K candidate sample 14218.028 ms are retained. A CPU-only smoke check ran briefly while the screen was in progress after an evidence-sidecar edit. Its overlap with individual samples is not timestamp-bound. Host drift or contention could explain some dispersion, but this trial does not establish that cause. No registered benchmark was run and no screen retry is authorized. The measured conclusion is failure of the prospective screen, not proof that shared casts can never help.

## Registered acceptance remains unmeasured

The pinned command remains `python -m enginetailor.models.mlx.bench_context run --out runs/r2-prefill-cpu-split-tune/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion --primary ttft`. It was not launched because the screen failed. No permitted benchmark launcher was created or executed, so there is no launcher hash. Exactly zero registered bench attempts were spent, and the STOP rule forbids launching one for this candidate. There are no valid or void benchmark blocks, twin verdicts, rank-statistic admission, contended benchmark label or MLX ratios to report.

| Tier | Baseline TTFT/TPOT | Candidate TTFT/TPOT | Twin TTFT/TPOT | MLX TTFT/TPOT | ttft_mlx_ratio baseline/candidate | tpot_mlx_ratio baseline/candidate | Twin usability and verdict |
|---:|---|---|---|---|---|---|---|
| 1024 | Unmeasured | Unmeasured | Unmeasured | Unmeasured | Unmeasured | Unmeasured | Unmeasured |
| 4096 | Unmeasured | Unmeasured | Unmeasured | Unmeasured | Unmeasured | Unmeasured | Unmeasured |
| 16384 | Unmeasured | Unmeasured | Unmeasured | Unmeasured | Unmeasured | Unmeasured | Unmeasured |

The gate command `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`, its `--negative-control` invocation and frozen-answer semantic collection were not run after screening STOP. No GATE PASS, CONTROL PASS or semantic PASS is invented. There is no hardware qualification or broad workload performance claim. The existing independent verification of the predecessor remains historical evidence for that predecessor only.

## Resources and accounting

The model collection held /tmp/enginetailor-metal.lock and ~/.cache/enginetailor/metal-measure.lock for its entire process, exited zero and closed its runner. One model was resident at a time. This round's numerical collection plus screen took 411.337 seconds. The same process reused weights between its two arms as prescribed; no model remains resident between steps.

Peak RSS was 3950526464 bytes. Observed MLX peak allocation was 5143134324 bytes. Final MLX active/cache bytes were 2542665736/0. A separate current RSS measurement was not collected. The memory guard checked peak RSS and active+cache after requests against 12 GiB. Swap used went from 1137 to 1121 MB and swapout count stayed 1106169. Thermal pressure remained zero and final free disk was 98747703296 bytes. No guard aborted the action.

Prior calibration peak RSS was 3978706944 bytes and MLX peak allocation 5158862864 bytes, with final active/cache 3474849800/740311048 bytes. Those are prior-round diagnostic resources, not this candidate's request measurement. Both rounds stayed below the 12 GiB limit, with no swapout growth.

Spent actions are one calibration, one combined runtime candidate, one exact numerical collection and one 6/6/4 screen. No fraction, threshold, input precision, numerical check or screen was retuned or redrawn. The original deadline remains 2026-10-26T06:57:49Z. One hypothesis was tested this native turn, without an inner campaign loop or background agent.

## Disposition and uncertainty

STOP is a measured rejection under the fixed rule. The exact candidate diff and measurements stay available for the supervisor to archive; routine rejected code must not enter the campaign integration lane. The predecessor remains the verified best. This result does not close the campaign frontier or the common optimization floor. Reopening would require separate owner-authorized, source-bound evidence under a newly registered protocol. This report authorizes no retry, next candidate, deadline extension or altered threshold.

Measured facts are exact numerical parity, retained paired samples, fixed-screen failure and resource compliance. The local medians and prior calibration are observations. A cause for the timing dispersion and a registered benchmark effect remain unknown. Source binding proves provenance only. Independent review and archive are supervisor responsibilities.

TASK-DONE r2-prefill-cpu-split-tune
