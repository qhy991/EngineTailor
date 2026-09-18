---
slug: llama31-b200-serve-terminal-saturation-audit
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "B=1 TG timing did not requalify: both initial medians exceeded accepted-tip x1.01 and final TG@4096 was noise-invalid; product source is unchanged, so no code regression is attributed"
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 3232.5236149813236
metric_after: 3232.5236149813236
metric_status: diagnostic_only_invalid_board
metric_direction: higher
sla_target:
parity_ratio_target: 0.99
metric_level: L2
cell: 10
gate_stage1: 127/128
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
integration_policy: archive_only
terminal_finding: BENCH_INVALID
recipe_outcomes: decode-body-fp8-layer-mask=NOT_APPLICABLE;decode-retirement-overlap-device-feedback=HELD;kv-write-fusion-combined-buffer=HELD;sse-delivery-async-native-gil-decontention=HELD
summary: "Current-tip source and non-timing guardrails are clean, but the sole framework-pair retry budget could not produce two valid opposite-order pairs; archive the complete board without a performance conclusion."
---

# LS21 Llama-3.1-8B B200 terminal saturation audit

## Outcome

**STOP. The terminal finding is `BENCH_INVALID`.** Pair 1's first omoe arm
had a 6.341% retained span, so the complete `omoe -> SGLang` pair was
preserved and retried once. That retry was valid. The reverse-order
`SGLang -> omoe` pair then had a 6.493% omoe span. The one whole-pair retry
had already been consumed, so the preregistered rule required timing to stop.

All allowed samples are preserved: one excluded global-prewarm sequence,
18 arm warmup clients, and 30 retained clients across six measured arms.
Every retained client had zero failed requests. Accuracy, omoe serve path,
default attestation, immutable source, oracle/judge guard, smoke, faithful
gate, negative-control conviction, exclusive-device checks, shutdown,
port-clear, and GPU-idle checks passed. The B=1 TG timing guard did not
requalify and is reported separately below.

No valid pooled framework result exists, so this report makes **no throughput,
parity, or regression conclusion**. The equal front-matter values are the
selected 10+10-sample current-tip omoe diagnostic median solely for campaign
indexing; they are not acceptance evidence. This measurement-only task tried
zero optimization candidates, changed zero product/vendor/source files,
changed no default, and recommends no new consumer.

## Five-step decision record

1. **Memory.** Read the campaign objective and plan, LS18R, LS19, LS19C, the
   accepted decode-FP8 and wider-role results, the metric/floor contracts,
   tip scoreboard, and all four declared recipes.
2. **Evidence.** Revalidated task/source provenance, guard, smoke, faithful
   and control gates, TG timing, exact current defaults, then ran the fixed
   opposite-order c16 board with the sole allowed whole-pair retry.
3. **Hypothesis.** The unchanged tip might either meet the 0.99x SGLang anchor
   on a fresh valid board or confirm that LS19/LS19C exhausted every
   guard-safe mechanism with at least 5% conservative ideal headroom.
4. **Try.** Measurement only. A task-local controller reused the archived
   board protocol, held the outer host lock, and started a fresh exact server
   for every arm. No candidate, NCU run, or routine nsys recapture was allowed.
5. **Judge.** The board exhausted its retry budget before producing two valid
   opposite-order pairs. The contract therefore stops at `BENCH_INVALID`;
   diagnostic ratios cannot decide parity or reopen an unnamed mechanism.

## Target, source provenance, and environment

| Item | Recorded value |
|---|---|
| Model | `meta-llama/Llama-3.1-8B-Instruct` |
| Weights | `$HOME/ane-data/models/Llama-3.1-8B-Instruct` |
| Workload | OpenAI HTTP continuous batch, capacity/concurrency 16, duration 20 s, max tokens 128, temperature 0, distinct prompts |
| Product task base / measured HEAD | `396a531dc4d9e1498934257ce39056b3bfed4b79` / same |
| Final worker handoff commit | `727dd5e899ff63a500b93e8ec6efd853b1cb9203` (administrative empty commit) |
| Base / measured / handoff tree | `8bdee56c9312f099db0f264f6710b0f2556835e3` for all three |
| Branch product diff | empty from `.task-base` through handoff commit |
| Task source hash | `e4d0ff0037b0c5e3755183d7ea0e32f561166904094e97f7d762027859dcfaa6`, equal to compiled contract |
| GPU lease | physical index 2 only; `CUDA_VISIBLE_DEVICES=2` |
| GPU | NVIDIA B200, sm_100, 183359 MiB |
| UUID / driver | `sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7` / 610.43.02 |
| Python / environment | 3.12.13 / conda `sglang` |
| Torch / CUDA | 2.11.0+cu130 / 13.0 |
| SGLang / FlashInfer | 0.5.15 / 0.6.12 |
| DeepGEMM / Triton / sgl-kernel | 0.1.4 / 3.6.0 / 0.4.4 |
| Initial load average | 66.62 / 62.62 / 54.35 |
| Final load average | 44.14 / 42.16 / 44.51 |
| Final cleanup | port 18133 clear; GPU memory/utilization 0; no compute application |

Package locations and source-tier policy are recorded verbatim in
`evidence/baseline/vendor-env.md`; the machine-readable environment is in
`evidence/baseline/environment_manifest.log`. No package was installed or
upgraded, no site package was mutated, and no vendor source was deepened.

The archived provenance was independently tied to this tip:

| Run | Worker / archive commit | RESULT SHA-256 | Relationship to current product |
|---|---|---|---|
| LS19 | `772742f579f14423a6561c6671bcf073f8b47867` / `b8ddff40efa277ee1bc70881628d85c749f43f7b` | `7871e719a0788ff413263cb05b7abeef29c9ff98acdc0d2b2198eafa1961d3ec` | verified current-tip mechanism audit |
| LS19C | `65fb676ecce0c2d0868cace624433d4821b21ccf` / `396a531dc4d9e1498934257ce39056b3bfed4b79` | `afdd49fcb0dcffaf3580c90a78aae37c3c2937af9cfd2a18e128600f8919d918` | worker commit is not an ancestor; candidate remained unmerged |

LS19C changed only `omoe/backends/nongemm_fusion.py`,
`omoe/model_llama.py`, and its test. The current product blobs equal the task
base (`f34b2b20…` and `850ca0da…`) and differ from LS19C's candidate blobs
(`cfa9bdc1…` and `93ffc35f…`). The producer-store selector is absent from the
current product, proving that the archived candidate did not silently enter
this measurement.

## Guardrails

| Check | Result | Measured evidence |
|---|---:|---|
| compiled task contract | PASS | v2 strict validation before and after measurement |
| oracle/judge guard | PASS | initial and final: judges and oracle untouched |
| CPU smoke | PASS | initial, after controller creation, and final |
| faithful Llama gate | PASS | B=1 127/128 = 99.2%; B=4 64/64 = 100%; prefix-KV PASS; Paris PASS |
| faithful gate timing diagnostic | PASS | eager decode 4.76 ms/token, median 5, min 4.72, max 4.80 |
| negative control | CONVICTED / PASS | B=1 114/128 = 89.1%; B=4 59/64 = 92.2% |
| board accuracy | PASS | all six measured arms passed; zero transport errors |
| omoe model-backed path | PASS | all three omoe arms observed `batched_graph_decode`; eager decode stayed off |
| defaults and rollback attestation | PASS | all three fresh omoe arms matched the expected sanitized-default record |
| source immutability | PASS | base, measured, and final tree identical; product diff empty |
| lease/exclusivity/cleanup | PASS | competing host-lock acquire returned 1; every arm began idle and ended port-clear/GPU-idle |
| B=1 TG timing | NOT REQUALIFIED | full raw attempts below; final 4096 run also exceeded the noise budget |

The faithful and negative-control gates ran under the host-wide lock. The
front-matter `gate: PASS` refers to that teacher-forced acceptance authority,
not to the separately invalid timing board.

### B=1 TG timing evidence

Accepted LS18R medians and x1.01 limits were 4.912253640 / 4.961376177
ms/token at K=4096 and 5.081743930 / 5.132561369 ms/token at K=8192.

| Attempt / context | Five samples (ms/token) | Median | Span | Noise | Against x1.01 |
|---|---|---:|---:|---:|---:|
| initial K=4096 | 4.985539, 4.875609, 4.852455, 5.056803, 5.041444 | 4.985539 | 0.204347 ms | PASS | FAIL |
| initial K=8192 | 5.136626, 5.244301, 5.157303, 5.186803, 5.094456 | 5.157303 | 0.149845 ms | PASS | FAIL |
| final K=4096 | 4.891541, 4.960255, 5.249473, 5.008592, 5.008635 | 5.008592 | 0.357932 ms | FAIL (>0.300) | not qualified |
| final K=8192 | 5.162573, 5.203470, 5.164325, 5.173736, 5.142955 | 5.164325 | 0.060515 ms | PASS | FAIL |

The product tree is byte-identical to the accepted task base, so these timing
observations are not attributed to a code change. They agree with the
framework-board evidence that this host session was not stable enough for a
new performance claim. No outlier was dropped and no extra timing sample was
taken.

## Current defaults and rollback policy

Every fresh omoe arm returned `/health` status `ok`, architecture `llama`,
mode `cbatch`, capacity 16, and serve path `batched_graph_decode`. Batched
prefill, G=1 prefill, pad buckets, decode retirement overlap, batch RoPE,
attention scaling with buckets 256/512/1024/2048, and asynchronous SSE
delivery were all active.

| Policy item | Current-tip attestation | Rollback / disposition |
|---|---|---|
| decode GEMM FP8 master | default ON | `ANE_LLAMA_DECODE_GEMM_FP8=0` restored BF16 and disabled FP8 in a sanitized subprocess |
| FP8 backend | effective `deepgemm` | backend selector remains `ANE_LLAMA_DECODE_FP8_BACKEND` |
| FP8 roles | exactly `gate_up,down` | `o_proj` and `qkv` excluded |
| LS18R non-GEMM bundle | master and availability true; combined-KV true, rejected SwiGLU false, fused-add-norm true | `ANE_LLAMA_DECODE_NONGEMM_FUSION=0` |
| effective RoPE/KV path | `ls18r_inplace_qkv` | accepted exact fallback remains in product |
| retirement overlap | default ON | `ANE_SERVE_DECODE_RETIRE_OVERLAP=0` |
| async SSE delivery | default ON | `ANE_SERVE_SSE_ASYNC_DELIVERY=0` |
| LS19C producer store | default OFF and implementation absent | archived only; no live selector on tip |

The recommended role policy remains `gate_up,down` only. The accepted FP8
implementation measured +7.24% pooled c16 with B=16 top-1 98.71% and retained
the BF16 master rollback. Widening to `o_proj` measured 4.5221 -> 4.5490
ms/step (negative saving 0.0269 ms; projected -0.47% c16), and widening
through `qkv` measured 4.5887 ms/step (negative saving 0.0665 ms; projected
-1.17%); neither widen arm was faster in any of 12 rounds. Both wider roles
were faithful at B=16, so device time—not accuracy—is the terminal blocker.

## Exact framework-board protocol

One task-local controller held
`/tmp/ane-b200-serve-c16-host.lock` across the complete board. A competing
nonblocking acquire returned 1. The fixed VibeSys argv from the contract was
executed inside that already-held outer lock; the redundant inner `flock`
token was omitted to avoid self-deadlock. Each arm used a fresh exact server:

- omoe: `python -m omoe.serve_openai --arch llama --host 127.0.0.1
  --port 18133 --capacity 16 --max-len 2048`
- SGLang: `python -m sglang.launch_server --model-path "$ANE_MODEL_DIR"
  --host 127.0.0.1 --port 18133 --dtype bfloat16
  --mem-fraction-static 0.8 --trust-remote-code --disable-radix-cache`

The one excluded global-prewarm omoe server sequence ran three discarded
clients at 1599.141, 2871.852, and 3103.153 output tok/s. For every measured
arm the controller proved the leased GPU idle, recorded launch/version/UUID
and load, ran accuracy (plus omoe path/default probes), discarded exactly
three warmups, retained exactly five literal JSON clients, shut down the
server, and proved both port-clear and no GPU compute process.

### Arm validity, warmups, and lifecycle checks

| Arm | Three excluded warmups (output tok/s) | Five retained output tok/s | Median | Span | Valid |
|---|---|---|---:|---:|---:|
| `pair1_attempt0_slot0_omoe` | 1836.589, 2847.754, 3216.299 | 3230.987, 3095.099, 3300.094, 3232.715, 3236.625 | 3232.715 | 6.341% | **NO** |
| `pair1_attempt0_slot1_sglang` | 4109.427, 4168.069, 4096.993 | 4179.108, 4115.967, 4183.841, 4116.882, 4176.132 | 4176.132 | 1.625% | yes |
| `pair1_attempt1_slot0_omoe` | 1691.282, 2882.941, 3231.264 | 3166.259, 3206.876, 3297.644, 3280.443, 3258.172 | 3258.172 | 4.032% | yes |
| `pair1_attempt1_slot1_sglang` | 4092.653, 4155.449, 4104.076 | 4151.937, 4086.410, 4133.091, 4090.765, 4140.665 | 4133.091 | 1.585% | yes |
| `pair2_attempt0_slot0_sglang` | 4010.552, 4171.756, 4155.182 | 4160.111, 4105.779, 4169.748, 4100.428, 4144.232 | 4144.232 | 1.673% | yes |
| `pair2_attempt0_slot1_omoe` | 1615.849, 2632.328, 3140.789 | 3202.921, 3123.309, 3204.117, 3278.895, 3331.338 | 3204.117 | 6.493% | **NO** |

| Arm | Load average start -> end | Accuracy | Path/default | Failed | Port/GPU cleanup |
|---|---|---:|---:|---:|---:|
| `pair1_attempt0_slot0_omoe` | 42.01/50.41/53.00 -> 42.18/47.21/51.31 | PASS | PASS/PASS | 0 | PASS |
| `pair1_attempt0_slot1_sglang` | 42.18/47.21/51.31 -> 42.99/44.78/49.42 | PASS | n/a | 0 | PASS |
| `pair1_attempt1_slot0_omoe` | 42.99/44.78/49.42 -> 40.63/42.90/47.79 | PASS | PASS/PASS | 0 | PASS |
| `pair1_attempt1_slot1_sglang` | 40.63/42.90/47.79 -> 41.66/42.28/46.49 | PASS | n/a | 0 | PASS |
| `pair2_attempt0_slot0_sglang` | 41.66/42.28/46.49 -> 40.65/41.79/45.40 | PASS | n/a | 0 | PASS |
| `pair2_attempt0_slot1_omoe` | 40.65/41.79/45.40 -> 42.13/42.18/44.87 | PASS | PASS/PASS | 0 | PASS |

The accuracy checker reported no transport errors. The selected omoe arms had
sentinel/known-answer/determinism rates 1.0/0.875/1.0; selected SGLang arms
were 1.0/1.0/1.0. Exact result JSONs for every arm are preserved beside the
client samples.

### Every retained client sample

Units are output tokens/s, requests/s, and milliseconds. Values below are
rendered to three decimals; the untouched literal JSONs retain full precision.

| Arm | n | Output tok/s | Req/s | Done | Fail | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | E2E p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pair1_attempt0_slot0_omoe` | 1 | 3230.987 | 25.242 | 512 | 0 | 89.323 | 515.443 | 4.095 | 5.075 | 1009.353 |
| `pair1_attempt0_slot0_omoe` | 2 | 3095.099 | 24.180 | 496 | 0 | 105.998 | 551.336 | 4.026 | 4.979 | 1052.136 |
| `pair1_attempt0_slot0_omoe` | 3 | 3300.094 | 25.782 | 528 | 0 | 84.642 | 196.116 | 4.102 | 5.019 | 708.146 |
| `pair1_attempt0_slot0_omoe` | 4 | 3232.715 | 25.256 | 512 | 0 | 86.198 | 501.004 | 4.081 | 7.533 | 1026.040 |
| `pair1_attempt0_slot0_omoe` | 5 | 3236.625 | 25.286 | 512 | 0 | 92.115 | 535.032 | 4.010 | 7.291 | 1024.180 |
| `pair1_attempt0_slot1_sglang` | 1 | 4179.108 | 32.649 | 656 | 0 | 41.125 | 59.241 | 3.493 | 3.592 | 502.827 |
| `pair1_attempt0_slot1_sglang` | 2 | 4115.967 | 32.156 | 651 | 0 | 39.443 | 527.886 | 3.497 | 3.619 | 602.670 |
| `pair1_attempt0_slot1_sglang` | 3 | 4183.841 | 32.686 | 656 | 0 | 40.490 | 54.162 | 3.493 | 3.597 | 499.079 |
| `pair1_attempt0_slot1_sglang` | 4 | 4116.882 | 32.163 | 656 | 0 | 39.703 | 353.488 | 3.496 | 3.622 | 795.528 |
| `pair1_attempt0_slot1_sglang` | 5 | 4176.132 | 32.626 | 656 | 0 | 40.732 | 57.087 | 3.494 | 3.596 | 499.371 |
| `pair1_attempt1_slot0_omoe` | 1 | 3166.259 | 24.736 | 496 | 0 | 83.721 | 421.577 | 4.229 | 5.379 | 934.396 |
| `pair1_attempt1_slot0_omoe` | 2 | 3206.876 | 25.054 | 513 | 0 | 74.969 | 169.775 | 4.225 | 5.018 | 709.548 |
| `pair1_attempt1_slot0_omoe` | 3 | 3297.644 | 25.763 | 528 | 0 | 77.844 | 163.507 | 4.190 | 4.964 | 679.021 |
| `pair1_attempt1_slot0_omoe` | 4 | 3280.443 | 25.628 | 528 | 0 | 77.090 | 186.346 | 4.197 | 5.021 | 706.094 |
| `pair1_attempt1_slot0_omoe` | 5 | 3258.172 | 25.454 | 512 | 0 | 81.378 | 368.923 | 4.143 | 4.937 | 859.984 |
| `pair1_attempt1_slot1_sglang` | 1 | 4151.937 | 32.437 | 656 | 0 | 42.360 | 61.885 | 3.503 | 3.609 | 505.071 |
| `pair1_attempt1_slot1_sglang` | 2 | 4086.410 | 31.925 | 647 | 0 | 42.641 | 406.208 | 3.504 | 3.684 | 844.120 |
| `pair1_attempt1_slot1_sglang` | 3 | 4133.091 | 32.290 | 656 | 0 | 44.223 | 65.660 | 3.500 | 3.611 | 511.008 |
| `pair1_attempt1_slot1_sglang` | 4 | 4090.765 | 31.959 | 641 | 0 | 41.546 | 385.559 | 3.498 | 3.604 | 834.665 |
| `pair1_attempt1_slot1_sglang` | 5 | 4140.665 | 32.349 | 656 | 0 | 43.479 | 63.907 | 3.499 | 3.603 | 508.074 |
| `pair2_attempt0_slot0_sglang` | 1 | 4160.111 | 32.501 | 656 | 0 | 42.067 | 61.324 | 3.496 | 3.598 | 506.132 |
| `pair2_attempt0_slot0_sglang` | 2 | 4105.779 | 32.076 | 657 | 0 | 41.563 | 332.127 | 3.505 | 3.635 | 781.364 |
| `pair2_attempt0_slot0_sglang` | 3 | 4169.748 | 32.576 | 656 | 0 | 41.682 | 52.572 | 3.497 | 3.594 | 501.567 |
| `pair2_attempt0_slot0_sglang` | 4 | 4100.428 | 32.035 | 647 | 0 | 41.361 | 391.003 | 3.500 | 3.643 | 832.596 |
| `pair2_attempt0_slot0_sglang` | 5 | 4144.232 | 32.377 | 656 | 0 | 43.247 | 63.576 | 3.498 | 3.602 | 508.363 |
| `pair2_attempt0_slot1_omoe` | 1 | 3202.921 | 25.023 | 512 | 0 | 90.988 | 473.948 | 4.122 | 5.340 | 941.069 |
| `pair2_attempt0_slot1_omoe` | 2 | 3123.309 | 24.401 | 496 | 0 | 102.643 | 495.613 | 4.050 | 7.057 | 990.382 |
| `pair2_attempt0_slot1_omoe` | 3 | 3204.117 | 25.032 | 512 | 0 | 94.196 | 494.567 | 4.053 | 7.079 | 966.473 |
| `pair2_attempt0_slot1_omoe` | 4 | 3278.895 | 25.616 | 528 | 0 | 85.868 | 193.646 | 4.112 | 5.016 | 699.657 |
| `pair2_attempt0_slot1_omoe` | 5 | 3331.338 | 26.026 | 528 | 0 | 73.294 | 421.240 | 4.027 | 6.783 | 906.193 |

### Arm medians and pair decisions

| Arm | Output tok/s | Req/s | Done/fail | TTFT p50/p99 | TPOT p50/p99 | E2E p99 | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| p1 attempt0 omoe | 3232.715 | 25.256 | 512/0 | 89.323/515.443 | 4.081/5.075 | 1024.180 | no |
| p1 attempt0 SGLang | 4176.132 | 32.626 | 656/0 | 40.490/59.241 | 3.494/3.597 | 502.827 | yes |
| p1 retry omoe | 3258.172 | 25.454 | 513/0 | 77.844/186.346 | 4.197/5.018 | 709.548 | yes |
| p1 retry SGLang | 4133.091 | 32.290 | 656/0 | 42.641/65.660 | 3.500/3.609 | 511.008 | yes |
| p2 SGLang | 4144.232 | 32.377 | 656/0 | 41.682/63.576 | 3.498/3.602 | 508.363 | yes |
| p2 omoe | 3204.117 | 25.032 | 512/0 | 90.988/473.948 | 4.053/6.783 | 941.069 | no |

| Pair | Status | omoe/SGLang | Exact-parity uplift | 0.99x uplift | Decision |
|---|---:|---:|---:|---:|---|
| p1 attempt0, omoe -> SGLang | invalid | 0.774093x nominal | 29.183% nominal | 27.892% nominal | preserve whole pair; consume sole retry |
| p1 retry, omoe -> SGLang | valid | 0.788313x | 26.853% | 25.585% | retain as selected p1 |
| p2, SGLang -> omoe | invalid | 0.773151x nominal | 29.341% nominal | 28.047% nominal | stop; no retry budget remains |

There is no contract-valid pooled row because p2 is invalid. For transparent
indexing only, pooling the selected p1 retry with p2 gives:

| Framework | n | Output tok/s | Req/s | Done/fail | TTFT p50/p99 | TPOT p50/p99 | E2E p99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| omoe diagnostic | 10 | 3232.5236149813236 | 25.25409074204159 | 512.5/0 | 82.549701/395.081594 | 4.132121/5.180255 | 883.088520 |
| SGLang diagnostic | 10 | 4136.878231373458 | 32.31936118260514 | 656/0 | 42.213675/64.783588 | 3.499140/3.606773 | 509.685325 |

The diagnostic-only ratio is 0.7813920145x. Its arithmetic gaps are
904.354616 tok/s (27.976737%) to exact parity and 862.985834 tok/s
(26.696969%) to 0.99x, but those values **must not be used as a performance
finding or headroom citation** because one constituent pair is invalid.

## Reconciliation with LS19 and LS19C

LS19's valid board measured 3464.807245 omoe versus 4171.2003 SGLang
(0.83064994x; 19.1838% uplift to 0.99x). Relative to it, this run's invalid
diagnostic medians drifted -6.7041% for omoe and -0.8228% for SGLang. The
omoe drift cannot be interpreted as a product regression: current source and
defaults are identical, two omoe arms exceeded the 5% span limit, and load
averages ranged roughly 40-53 during arms versus LS19's stable
40.74/41.24/42.08 -> 41.35/41.45/42.02. This is evidence of an incomparable
timing session, not a causal attribution.

The unchanged source, exact `batched_graph_decode` path, and matching defaults
do not contradict LS19. Following the profiling workflow, its warmed nsys
capture remains the applicable timeline evidence; a new nsys run would add
noise without changing the product hypothesis. LS19 measured stable graph
cadence p50 3.707946 ms and true GPU-idle p50 0.193072 ms, with 0 ms
prefill/decode overlap. No NCU or new nsys was run.

The ceilings below are conservative, non-additive, and are never summed:

| Mechanism | LS19 measured cap | Conservative ideal | Terminal current-tip disposition |
|---|---:|---:|---|
| combined-KV scatter fused into producer | 5.3491% served wall | 5.6514% | LS19C removed all 32 scatters and improved focused time 3.528434 -> 3.276312 ms/step, a 0.252122 ms / 7.1454% focused saving; its c16 pair1 was valid at +9.646%, but reverse-order retry remained invalid with only +4.0229% nominal, so it failed exact acceptance and remains unmerged/default-OFF |
| prefill/decode overlap | 3.9189% wall | 4.0788% | below 5%; current capture showed zero overlap but only 0.193072 ms stable true-idle p50 |
| scheduler/process isolation | 3.9189% wall | 4.0788% | below 5%; required graph-correlated waits excluded |
| paged/exact-length attention | 2.5601% wall | 2.6274% | below 5% after actual K=256 padding discount |
| LS20 exact G>=2 B12/T12/C256 leaf | 2.0637% wall | 2.1072% | remains `BLOCKED`; below 5% |
| async SSE live residual | 0.2921% wall | 0.2929% | already default-ON and consumed |

LS19's raw decode-role table also showed a nominal 5.0745% ideal SwiGLU
pointwise ceiling, but the exact archived arm scored 97.93% teacher-forced
top-1, below the 98% guard, so it is not a guard-safe mechanism and is not
reopened. Broader FP8 roles remain ineligible because the served M=16
whole-step deltas for `o_proj` and `qkv` are negative, as recorded above.
Thus LS19C terminally judged the only measured guard-safe mechanism that
cleared 5%; every other named current-tip mechanism is below the floor or
guard-red. The invalid SGLang gap is not converted into an unnamed lever.

## Recipe outcomes

- `decode-body-fp8-layer-mask=NOT_APPLICABLE`: the recipe addresses an
  sm_120/B=1/M=1 layer-mask recovery regime. This B200 c16/M=16 tip already
  accepts all-layer `gate_up,down` FP8, so no mask is needed. Its warning to
  regate composed roles was respected by retaining the verified c16 evidence.
- `decode-retirement-overlap-device-feedback=HELD`: retirement overlap is
  still default-ON with an explicit rollback. The recipe's original
  millisecond-scale host gap was consumed; LS19's residual true-idle p50 is
  only 0.193072 ms, so there is no 5% reopening condition.
- `kv-write-fusion-combined-buffer=HELD`: the current combined contiguous
  buffer and in-place RoPE preconditions still hold. LS19C directly tested
  the producer continuation and removed all scatters, but the exact e2e board
  failed its acceptance contract, so the implementation remains archived.
- `sse-delivery-async-native-gil-decontention=HELD`: asynchronous SSE delivery
  remains default-ON with rollback. Its live residual is only 0.2921%, so the
  mechanism remains consumed rather than a new candidate.

No recipe draft was added: this run reverified existing mechanisms and
measurement-validity rules but produced no new generalizable mechanism.

## Cost and artifact index

- Worker start: 2026-07-28T06:04:19Z.
- Measurement completion: 2026-07-28T06:40:33Z (36 minutes 14 seconds).
- Total optimization candidates / product variants: 0 / 0.
- Model-backed acceptance gates: one faithful and one negative control.
- Framework work: one excluded global-prewarm sequence; six measured arms;
  18 discarded arm warmups; 30 retained clients; one whole-pair retry.
- Profiling: reused LS19's verified warmed nsys evidence; 0 new nsys, 0 NCU.
- Task-local evidence: 176 files, approximately 4.7 MiB.
- Source/vendor/default/shared-ledger edits: 0 / 0 / 0 / 0.

Key task-local artifacts, all intentionally untracked for archive-only
collection:

- `runs/llama31-b200-serve-terminal-saturation-audit/evidence/board/board_summary.json`
  — complete controller record, launch argv, health/default/accuracy/path,
  warmups, literal retained JSONs, cleanup, retry, and terminal decision.
- `runs/llama31-b200-serve-terminal-saturation-audit/evidence/board_analysis.json`
  — independently checked arm, pair, and diagnostic-pool calculations.
- `runs/llama31-b200-serve-terminal-saturation-audit/evidence/provenance.json`
  — base/tree/blob, archived commit, and RESULT-hash proof.
- `runs/llama31-b200-serve-terminal-saturation-audit/evidence/tg_analysis.json`
  — accepted limits and both raw TG attempts.
- `runs/llama31-b200-serve-terminal-saturation-audit/evidence/baseline/`
  — contract, guard, smoke, gate/control, environment, vendor, GPU, load,
  final port, and final product-diff evidence.
- `runs/llama31-b200-serve-terminal-saturation-audit/controller.py`
  — task-local measurement helper; no product import path or default changed.

The manager should archive this complete invalid board and use the task's
special `STOP / BENCH_INVALID` path. It should not refresh a performance
scoreboard from the diagnostic values or dispatch a candidate from this run.

TASK-DONE llama31-b200-serve-terminal-saturation-audit
