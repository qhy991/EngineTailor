---
slug: r2-prefill-cpu-gpu-split
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_ttft_ms
metric_before: 26342.716511597155
metric_after: 25856.190259219846
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_outcomes: none
direction_id: r2-prefill-cpu-gpu-split
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: One fixed 25 percent CPU column split at M >= 4095 obtained BENCH ADMIT with 1.835533 percent HL TTFT gain, usable twins, no tier regression, exact tier tokens, gate/control PASS and sixteen identical frozen answers.
direction_evidence: RESULT.md,runs/r2-prefill-cpu-gpu-split/calibrate.json,runs/r2-prefill-cpu-gpu-split/numerics.json,runs/r2-prefill-cpu-gpu-split/screen.json,runs/r2-prefill-cpu-gpu-split/bench-context/bench-context.json,runs/r2-prefill-cpu-gpu-split/gate.json,runs/r2-prefill-cpu-gpu-split/control.json,runs/r2-prefill-cpu-gpu-split/semantic/review.json
summary: Worker ENABLE for the exact M4 BF16 context workload; independent supervisor verification remains required before source integration.
---

# CPU and GPU prefill column split

The one registered benchmark printed BENCH ADMIT on 76dd94b74c3eb3a9e159a830ee2102fd50c8306e. Ten valid blocks and two void blocks completed in one foreground run. The paired TTFT Hodges-Lehmann gain is 1.835533203 percent, p=0.0009765625. Both twins are usable, both metrics have no tier regression, and tokens_ok=true. GATE PASS, CONTROL PASS and the complete frozen-answer review pass. This supports a worker ENABLE below the optional 5 percent WIN label. Independent verification, integration, final qualification and target delivery are not claimed.

Integration value is a measured same-precision TTFT reduction on the declared 4K/16K workload, with an explicit GPU rollback and unchanged short-shape arithmetic. No dependency or native extension was added.

## Starting point, evidence and hypothesis

Dispatch base and trusted campaign integration_head both were b0dec95a782145b3df9451d3a27fd34dbf53921f. The manager's PHASE0-SYNTHESIS.md binds its runtime to the previously verified f6691d81 implementation. No trusted-judge.json or external evaluator best API is configured here; the own-permission submission preflight returned not_configured, not PASS. The trusted reproduce_campaign check against optimization-r2.json passed using the immutable prepared venv after correcting invocation path/configuration and setting ENGINETAILOR_VENV. No package was changed.

Before coding, the worker read recipes/INDEX.md, relevant EXPERIENCE.md history, the first r2 concat RESULT, the profiling and engine-design skills, PHASE0-SYNTHESIS.md, REPLAN-1.md and both manager CPU/GPU probe implementations. The manager measured projection GEMMs at about 63 percent of 4K TTFT and 30 percent of 16K TTFT; causal SDPA was about 68 percent at 16K. Its M4096 dependent chain improved 394.7 to 350.3 ms with a 25 percent CPU share, while M1024 lost. These manager measurements motivated the hypothesis; they are not this candidate's accepted effect.

Hypothesis: public MLX CPU-stream FP32 GEMM can compute a fixed fraction of output columns while the GPU handles the rest, recovering some large-prefill critical-path time without changing generated tokens. Calibration below selected one candidate, q/k/v/o and gate/up/down at all 28 layers, CPU fraction 0.25 and threshold T=4095. The threshold covers the actual 4095/4096-row chunks and excludes shorter schedules where the manager's dependent-chain probe lost, despite local M1024 microbench gains.

At install, private per-instance calls retain prepared BF16 GPU prefixes and FP32 CPU suffixes while preserving original BF16 weights. Calls concatenate the BF16 outputs for unchanged Q/K seams, KV, SDPA, swiglu and residual consumers. The runner owns class restoration, model lifetime and request KV. ENGINETAILOR_FUSION_CPU_SPLIT=0 at construction skips split installation; on an installed runner it selects the original projection, as used by the same-process screen. Decode and M<T use the original arithmetic. The existing projection hook was chosen over duplicating attention/MLP forwards so cache ownership stays in the existing model.

Model the Domain kept prepared weights with the installed callable. Sequence Work into Verifiable Units put calibration, numerical checks, screening and the registered benchmark in that order. Skill-requested background delegation was skipped under the user's explicit single-chaser instruction; no independent agent review is claimed.

Numerics and screen used the executable runtime committed as 9b718fc095541b703e18c2eaafc943b92dae99f2. Final commit 76dd94b74c3eb3a9e159a830ee2102fd50c8306e changes only the new VERDICT docstring. source-binding.json confirms equality of executable ASTs after removing docstrings. The benchmark, gate/control and semantic collection all bind to the final commit. A local KerSor hook rejected a reporting helper with computed Git targets; explicit targets resolved that reporting issue without rerunning measurements.

## Calibration, exploratory only

calibrate.py reuses the manager probe's public MLX split expression. Real layer-0 activations came from a 4096-row chunk. Each cell had one warm-up per arm and six alternating paired samples, retained in calibrate.json. Timers include graph construction, evaluation, concatenation and synchronization; prepared weights are outside op timing, as they are outside request timing. Calibration took 7.696 seconds under both locks, below 600 seconds. Every tested layer-0 output had zero max absolute deviation. These are local measurements, not admission.

| Projection | Rows | CPU fraction | GPU columns | GPU-only ms | Split ms | Split/GPU |
|---|---:|---:|---:|---:|---:|---:|
| q | 1024 | 0.125 | 1792 | 1.411417 | 1.317000 | 0.933105 |
| q | 1024 | 0.250 | 1536 | 1.420395 | 1.337646 | 0.941742 |
| q | 4095 | 0.125 | 1792 | 4.916438 | 4.943980 | 1.005602 |
| q | 4095 | 0.250 | 1536 | 4.873396 | 4.188979 | 0.859561 |
| q | 4096 | 0.125 | 1792 | 4.878875 | 4.804395 | 0.984734 |
| q | 4096 | 0.250 | 1536 | 4.872521 | 4.225729 | 0.867257 |
| k | 1024 | 0.125 | 896 | 0.834042 | 0.779834 | 0.935006 |
| k | 1024 | 0.250 | 768 | 0.815812 | 0.710667 | 0.871116 |
| k | 4095 | 0.125 | 896 | 2.608855 | 2.547666 | 0.976546 |
| k | 4095 | 0.250 | 768 | 2.591896 | 2.268791 | 0.875340 |
| k | 4096 | 0.125 | 896 | 2.620417 | 2.538313 | 0.968668 |
| k | 4096 | 0.250 | 768 | 2.584667 | 2.280687 | 0.882391 |
| v | 1024 | 0.125 | 896 | 0.825708 | 0.785416 | 0.951203 |
| v | 1024 | 0.250 | 768 | 0.821667 | 0.707729 | 0.861334 |
| v | 4095 | 0.125 | 896 | 2.573479 | 2.528792 | 0.982636 |
| v | 4095 | 0.250 | 768 | 2.722730 | 2.345833 | 0.861574 |
| v | 4096 | 0.125 | 896 | 2.722521 | 2.646708 | 0.972154 |
| v | 4096 | 0.250 | 768 | 2.749833 | 2.408917 | 0.876023 |
| o | 1024 | 0.125 | 896 | 1.581521 | 1.422104 | 0.899200 |
| o | 1024 | 0.250 | 768 | 1.616084 | 1.291833 | 0.799360 |
| o | 4095 | 0.125 | 896 | 5.445896 | 5.361354 | 0.984476 |
| o | 4095 | 0.250 | 768 | 4.847729 | 4.128521 | 0.851640 |
| o | 4096 | 0.125 | 896 | 5.452458 | 4.543771 | 0.833344 |
| o | 4096 | 0.250 | 768 | 5.278042 | 3.935958 | 0.745723 |
| gate | 1024 | 0.125 | 2688 | 1.999167 | 1.874854 | 0.937818 |
| gate | 1024 | 0.250 | 2304 | 2.033375 | 1.706958 | 0.839470 |
| gate | 4095 | 0.125 | 2688 | 7.236583 | 7.049500 | 0.974148 |
| gate | 4095 | 0.250 | 2304 | 7.377750 | 6.587937 | 0.892947 |
| gate | 4096 | 0.125 | 2688 | 7.347104 | 7.008917 | 0.953970 |
| gate | 4096 | 0.250 | 2304 | 7.477000 | 6.130501 | 0.819914 |
| up | 1024 | 0.125 | 2688 | 2.001479 | 1.874584 | 0.936599 |
| up | 1024 | 0.250 | 2304 | 1.999625 | 1.694250 | 0.847284 |
| up | 4095 | 0.125 | 2688 | 7.415708 | 7.133313 | 0.961919 |
| up | 4095 | 0.250 | 2304 | 7.396416 | 6.077062 | 0.821623 |
| up | 4096 | 0.125 | 2688 | 7.215334 | 7.175104 | 0.994424 |
| up | 4096 | 0.250 | 2304 | 7.232833 | 6.787104 | 0.938374 |
| down | 1024 | 0.125 | 896 | 2.235812 | 1.880333 | 0.841007 |
| down | 1024 | 0.250 | 768 | 2.131396 | 1.677458 | 0.787024 |
| down | 4095 | 0.125 | 896 | 7.730625 | 6.903833 | 0.893050 |
| down | 4095 | 0.250 | 768 | 7.257417 | 5.996312 | 0.826232 |
| down | 4096 | 0.125 | 896 | 7.772479 | 6.816771 | 0.877039 |
| down | 4096 | 0.250 | 768 | 7.729833 | 6.089271 | 0.787762 |

## Numerical checks

numerics.json retains all 196 per-GEMM comparisons at 4096 rows across all 28 layers. Each joined output was bit-identical to the full GPU projection on the same real activation. Max absolute and max relative errors were zero in every row. Relative error is max(abs(candidate-reference)/max(abs(reference),1e-8)). Both CPU operands are explicitly FP32 on mx.cpu, matmul accumulates FP32, then rounds once to BF16. Stored model weights, boundary activations and KV remain BF16. No quantization or lower-precision substitution occurs.

At 1K, 4K and 16K, first-token logits were bit-identical to the tip and all 128 generated tokens matched both the tip generator and the trusted 512-row session loop. No differing token position or top-two margin exists to report. All sixteen frozen short prompts also had identical first-token logits with the switch on/off. This proves the measured inputs/shapes only, not universal CPU/GPU bit equivalence.

## Paired screen

screen.json retains six warm-ups and all 32 timed requests. One warm-up per arm/tier preceded six AB/BA pairs at 1K/4K and four at 16K. Weighted candidate-minus-tip differences were:

140.198632, -428.051424, -455.842506, -639.631416, -300.135000, -285.696008 ms.

Five of six were negative, sum=-1969.157722 ms. All tier median TPOT ratios were <=1.005 and swap did not grow. Screen time was 277.831 seconds, below 1200 seconds. CPU smoke/report preparation overlapped early screen samples; all samples were retained without retry. This limitation is recorded in bench-preflight.json. The later registered benchmark ran without concurrent worker computation and supplies the admitted effect.

| Repeat | Input tokens | Arm | TTFT ms | TPOT ms |
|---|---:|---|---:|---:|
| 1 | 1024 | tip | 318.618958001 | 14.830474740 |
| 1 | 1024 | candidate | 319.793292001 | 14.797664039 |
| 1 | 4096 | tip | 1648.987209002 | 18.853608591 |
| 1 | 4096 | candidate | 1707.797833005 | 19.340921260 |
| 1 | 16384 | tip | 14450.543083003 | 33.903508858 |
| 1 | 16384 | candidate | 14336.709875002 | 33.714613850 |
| 2 | 1024 | candidate | 322.037332997 | 14.746452756 |
| 2 | 1024 | tip | 319.346249991 | 14.907036748 |
| 2 | 4096 | candidate | 1636.736040993 | 19.009144685 |
| 2 | 4096 | tip | 1691.279749997 | 18.873773622 |
| 2 | 16384 | candidate | 14262.096791994 | 33.759707016 |
| 2 | 16384 | tip | 14515.030707989 | 33.965285110 |
| 3 | 1024 | tip | 318.510166995 | 14.806615488 |
| 3 | 1024 | candidate | 320.652957991 | 14.782591866 |
| 3 | 4096 | tip | 1666.650540996 | 18.883054795 |
| 3 | 4096 | candidate | 1592.783417000 | 18.809892386 |
| 3 | 16384 | tip | 14462.028000009 | 33.879804795 |
| 3 | 16384 | candidate | 14267.369334004 | 34.068102031 |
| 4 | 1024 | candidate | 319.841124990 | 14.809407803 |
| 4 | 1024 | tip | 321.171750009 | 14.842136811 |
| 4 | 4096 | candidate | 1616.537124995 | 18.759772961 |
| 4 | 4096 | tip | 1680.798999994 | 18.741829071 |
| 4 | 16384 | candidate | 14158.645459000 | 33.898811346 |
| 4 | 16384 | tip | 14519.939375008 | 33.773431433 |
| 5 | 1024 | tip | 320.538917003 | 14.796703740 |
| 5 | 1024 | candidate | 319.584292010 | 15.043174535 |
| 5 | 4096 | tip | 1698.029082996 | 19.129160433 |
| 5 | 4096 | candidate | 1626.813833005 | 18.771789701 |
| 6 | 1024 | candidate | 321.388208002 | 14.862816276 |
| 6 | 1024 | tip | 318.413667002 | 14.802256559 |
| 6 | 4096 | candidate | 1599.685374997 | 18.732334976 |
| 6 | 4096 | tip | 1683.007540996 | 18.750896654 |

## Registered benchmark

```sh
python -u runs/r2-prefill-cpu-gpu-split/bench_launcher.py run --out runs/r2-prefill-cpu-gpu-split/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion --primary ttft
```

The TASK-authorized launcher only replaces _ancestors with the directly launched PID. It ran without an outer lock; the benchmark owned both locks. PYTHONPATH=. makes the launcher importable, while the benchmark strips that variable from its isolated source-bound arms. Launcher SHA-256 is 92ba8f9759b8b10e902cbaa2c334723b58654714a5a1ad7e4088c876175ecb51. It started at 2026-10-26T03:29:15.886445+00:00 with 134.185 minutes left, exceeding the required 65 minutes. The run took 46.018 minutes. No background cross-turn run or rerun occurred.

Headline before/after are medians of the ten valid block suite totals. Each block uses the geometric mean of the arm's two visits per tier, followed by the 16/4/1 weighted sum, matching rank_stats aggregation. Values are 26342.716511597 to 25856.190259220 ms. The HL gain is a separate statistic over paired log ratios. Summing the displayed per-tier visit medians instead yields 26313.547224956 to 25892.413958434 ms; that alternate aggregation is not the headline.

Table medians are the persisted per-tier visit medians. MLX ratios are medians of per-block ratios and need not equal ratios of these medians.

| Tier | Arm | TTFT ms | TPOT ms | ttft_mlx_ratio | tpot_mlx_ratio |
|---|---|---:|---:|---:|---:|
| 1024 | baseline | 318.630895497 | 14.776148949 | 0.965997748 | 0.992707469 |
| 1024 | candidate | 318.978062496 | 14.788251965 | 0.967140390 | 0.991385639 |
| 1024 | twin | 318.718541508 | 14.766694224 | n/a | n/a |
| 1024 | mlx | 329.740771005 | 14.884178311 | n/a | n/a |
| 4096 | baseline | 1682.141646001 | 18.769563319 | 0.984765659 | 0.993694171 |
| 4096 | candidate | 1650.873937499 | 18.785736220 | 0.957978831 | 0.994358141 |
| 4096 | twin | 1680.532187507 | 18.767761153 | n/a | n/a |
| 4096 | mlx | 1709.782083002 | 18.913326280 | n/a | n/a |
| 16384 | baseline | 14486.886312996 | 33.789675197 | 0.972933447 | 0.995120662 |
| 16384 | candidate | 14185.269208501 | 33.780872870 | 0.950598275 | 0.992463777 |
| 16384 | twin | 14481.735771005 | 33.824022634 | n/a | n/a |
| 16384 | mlx | 14910.161020998 | 33.989511484 | n/a | n/a |

TTFT admitted=true, no_cell_regression=true, HL gain=1.835533203 percent, p_faster=0.0009765625. TPOT no_cell_regression=true, HL gain=0.191884240 percent, p_faster=0.0068359375. TTFT twin usable=true, gain=-0.011003628 percent, p=0.5390625. TPOT twin usable=true, gain=0.103253508 percent, p=0.1611328125. The reasons list is empty. No MLX-floor exception or rejection relabeling was used. contended=false.

tokens_ok=true means engine trajectories are stable and match their trusted session loops. Pre-bench checks additionally prove candidate-versus-tip identity. The benchmark separately reports baseline-versus-stock-MLX token equality false at all tiers. Stock MLX is the timing comparator, not the numerical oracle; no stock-output equivalence is claimed.

## Resources and coverage

Installation active memory was 1192099848 bytes for baseline and 2293104648 for candidate. The measured addition, 1101004800 bytes, equals GPU BF16 prefixes 660602880 plus CPU FP32 suffixes 440401920. Original weights remain resident. Candidate installation peak RSS was 2191491072 bytes. The numerical run observed peak RSS 3986718720 and peak MLX allocation 5143756912 bytes. The screen observed 2921775104 RSS and 5166202932 MLX peak bytes. These are cumulative process peaks, not per-tier peaks. The final-commit P512 gate separately reports peak_memory_bytes=2701000848.

The registered benchmark checks the 12 GiB RSS/active-plus-cache limit on every arm reply and completed without a memory error. Its protected timed_visit drops per-request memory fields before persistence; exact benchmark per-request peaks are therefore unavailable and are not inferred from installation counters.

Benchmark swap used grew 675.19 to 1169.00 MB, below the 4 GiB stop limit. Block 5 saw 21876 additional swap-out pages and 325.81 MB used-swap growth; block 9 saw 8448 pages and 36.00 MB. Both were automatically voided and preserved. Ten other blocks were valid. Recorded thermal pressure was zero. Free disk was 98913177600 bytes at start and 98894798848 at end, above 8 GiB. bench-preflight.json records vm_stat immediately before launch.

All supported 1024/4096/16384-token cases completed numerical checks and the registered benchmark with 128 generated tokens, B1, concurrency one and fresh KV. TTFT includes prefill, cache creation and first-token handoff. TPOT covers the remaining 127 tokens with lookahead drained as specified. Fixed 2K/8K workload exclusions and the historical 32K capacity exclusion remain unchanged; those cases are unmeasured here. No broad hardware qualification is claimed.

## Gate and frozen-answer review

The registered gate command was python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion. It printed GATE PASS 220/222, Chinese 108/109 and English 112/113, matching prior-tip counts. Adding --negative-control printed CONTROL PASS at 0/222. Exact commands, final commit, results and exit codes are retained in gate.json/control.json. The P512 engineering timing samples were 16.137620732, 15.978351055, 15.604654528, 15.893685362, 16.170719158 ms/token, median 15.978351055. This is not the registered TTFT metric. The protected reference emitted its optional CUDA deep_gemm fallback warning; required MLX/MPS dependencies passed preflight and no package was installed.

The trusted collector ran exactly once at runs/r2-prefill-cpu-gpu-split/semantic, holding only the /tmp Metal lock outside and taking the measurement lock internally. Frozen originals were reused without regeneration. Codex /root read all sixteen complete pairs and EOS records, checking claims, contradictions, omissions, refusals, readability and truncation. All outputs are identical; original factual errors remain unchanged. The trusted validator printed SEMANTIC REVIEW ACCEPTED. That validates binding/coverage, while the semantic judgment remains the reviewer's responsibility.

| Case | Verdict | Review |
|---|---|---|
| school | identical | The complete Hogwarts answer is unchanged. No optimization-induced change or damaging truncation. |
| house | identical | The original Ministry answer conflicts with the supplied house rubric; the same error is preserved. No optimization-induced change or damaging truncation. |
| platform | identical | The original London-station answer omits the platform and conflicts with the supplied rubric; unchanged. No optimization-induced change or damaging truncation. |
| voldemort | identical | The original Albus Dumbledore answer conflicts with the supplied rubric; unchanged. No optimization-induced change or damaging truncation. |
| false-premise | identical | The original accepts the Slytherin premise; unchanged. No optimization-induced change or damaging truncation. |
| context-retrieval | identical | Both house assignments from the supplied material are unchanged. No optimization-induced change or damaging truncation. |
| context-reasoning | identical | The original assigns Ron to Slytherin against the supplied material; unchanged. No optimization-induced change or damaging truncation. |
| context-unknown | identical | The complete cannot-determine response is unchanged. No optimization-induced change or damaging truncation. |
| school-en | identical | The complete Hogwarts answer is unchanged. No optimization-induced change or damaging truncation. |
| house-en | identical | The complete Gryffindor answer is unchanged. No optimization-induced change or damaging truncation. |
| platform-en | identical | The original London Eye/platform 1 answer conflicts with the supplied rubric; unchanged. No optimization-induced change or damaging truncation. |
| voldemort-en | identical | The original Harry James Potter answer conflicts with the supplied rubric; unchanged. No optimization-induced change or damaging truncation. |
| false-premise-en | identical | The original accepts the Slytherin premise twice; unchanged. No optimization-induced change or damaging truncation. |
| context-retrieval-en | identical | Both house assignments from the supplied material are unchanged. No optimization-induced change or damaging truncation. |
| context-reasoning-en | identical | The complete same-house reasoning and Gryffindor answer are unchanged. No optimization-induced change or damaging truncation. |
| context-unknown-en | identical | The original asserts breakfast without support from the supplied material; unchanged. No optimization-induced change or damaging truncation. |

Trusted evidence hashes:

- suite.json: 502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a
- inputs.json: 92442b1598e3a6974da9c79b96d111a6cb5124138e9c2ba1c9bcec54ceff261b
- request.json: 3f4ad2c9b349209af9920e66585a80dbe4ecb8ee804f96c69f941b02bd4f8d65
- original.json: ae54f1fce08f7867502055597744cacbe26b43c66f8552b945b9132e332bb354
- candidate.json: 8ce2c973e63f276aecb2cd97b45dd3447a235a616cd5ac8806f5303c7d93ea42
- pairs.json: 948c9db664e5ba562f9edddfbf89bf1f03518d0104b1051e0d83f44382eb6c7a
- pairs.md: 8ca1581e306ca28547834ecc8280d63ccc0828717011468364adf69cfb67c506

## Lessons, limits and handoff

projection-weight-fusion was consulted and the previously rejected concatenation mechanism was skipped. This is a separately authorized CPU-stream direction. resident-dense-layer-gain-needs-model-lifetime-bound motivated residency accounting; its Q4 image-model speed result is not transferred. The TASK declares recipe_ids=none. A conditional mechanism draft under this run's recipes directory separates local evidence from pending independent acceptance. No root recipes/INDEX.md was edited because the source allowlist contains only the candidate, fusion kernels and candidate tests.

Measured facts are the numerical, paired timing and quality results above. Concurrent CPU work recovering part of the large-prefill critical path is the mechanism inference; no hardware timeline independently isolates that contribution. The difference between op and E2E gains could include joins and existing sibling overlap, but those costs were not separately attributed. Equality on these inputs does not guarantee all-input bit equivalence. Added residency and observed swap activity are material constraints.

Smoke passed before runtime changes and after each runtime edit; focused tests passed 69/69 under both locks. The final oracle guard passed. Only two allowlisted source/test files differ from base. All worker-owned changes were committed before final benchmark and semantic collection. RESULT.md, HANDOFF.md and runs evidence remain untracked/ignored. Git commit emitted a packed-refs.lock maintenance warning, but both commits and their HEADs were verified. GitHub Project README retrieval returned HTTP403 rate-limit; no issue/PR/tracking write is claimed. This metadata blocker is left for the manager. The compiled contract has no legacy warnings. No oracle, judge, installed package, frozen answer or closure marker changed.

Exactly one split candidate, one calibration, one screen, one registered benchmark, one gate/control pair and one semantic collection were spent. The absolute deadline remains 2026-10-26T05:43:27Z. The worker stops after handoff. Next action is independent supervisor verification and archival of this exact commit/evidence, then its admission decision. No new worker experiment, retry, direction ranking, target promotion or delivery is authorized here.

TASK-DONE r2-prefill-cpu-gpu-split
