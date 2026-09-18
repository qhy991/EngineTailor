---
slug: qwen3-4b-b200-serve-g1-prefill-fast
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 3143.611672787911
metric_after: 3960.861536351178
metric_direction: higher
sla_target:
metric_level: L2
cell: 9
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: "gemm-swiglu-epilogue-fusion=NOT_APPLICABLE;sdpa-layout-dispatch=HELD"
summary: "Qwen G=1 reuse cut the isolated CUDA-event span from 30.707 to 9.128 ms and raised pooled c16 throughput 26.00%, but candidate medians reproduced 10.19% apart after the sole retry, so the variant remains default-OFF."
---

# Qwen3-4B B200 HTTP G=1 prefill consumer

## Verdict

STOP. The single permitted candidate was implemented faithfully and its
isolated mechanism, correctness, service accuracy, route, gate, control,
rollback, and final PP/TG guards are green. It is not accepted as a default
optimization because the candidate medians in the sole complete A/B retry
differed by 10.195%, exceeding the preregistered 5% reproducibility limit.

The Qwen selector therefore remains default-OFF. The retained named variant is
available only through `ANE_SERVE_QWEN_G1_PREFILL=1`; explicit
`ANE_SERVE_QWEN_G1_PREFILL=0` selects the exact existing `model.forward`
rollback.

## Fixed target and environment

- Model: `Qwen/Qwen3-4B`, weights
  `$DATA/models/Qwen3-4B`.
- Workload: OpenAI HTTP continuous batch, capacity 16, max length 2048;
  pinned VibeSys distinct prompts, concurrency 16, duration 20 seconds,
  max tokens 128, temperature 0.
- Precision: BF16.
- Lease: only `CUDA_VISIBLE_DEVICES=2`, physical GPU UUID
  `sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7`, NVIDIA B200, `sm_100`.
  The GPU showed 0 MiB and 0% utilization before the experiment.
- Dispatch base: `080245edaa0d323179cfbc8feca0cd53cf107752`.
- Worker commit: `0cb546d` (`Keep Qwen G1 prefill candidate env-gated`).
- Environment: conda `sglang`; Python 3.12.13; PyTorch
  2.11.0+cu130; CUDA 13.0.
- Pinned packages: FlashInfer 0.6.12, DeepGEMM 0.1.4, Triton 3.6.0,
  `sgl_kernel` 0.4.4, SGLang 0.5.15, and installed FA4/CuTe sources.
  No package was installed, upgraded, or edited.
- Initial host load average was 68.18 / 51.79 / 48.24. The shared-host
  load remained variable, so every required GPU/serving authority acquired
  `/tmp/ane-b200-serve-c16-host.lock` independently.

## Evidence and hypothesis

The preregistered headroom was:

- Current-tip Qwen c16: 2882.1 tok/s versus same-session SGLang
  5579.2 tok/s.
- Eager prefill: 52.5% of c16 wall; decode graph replay: 47.5%.
- G=1 admission: 70.8% of groups and 46.4% of rows.
- About 140k eager launches and 3.23 seconds of stream synchronization in
  7.79 seconds.
- The analogous accepted Llama consumer reduced its weighted G=1 admission
  span from 33.100 to 16.330 ms and improved c16 by 5.25%.

The only tested hypothesis was the task-prescribed reuse of the existing
`BatchedGraphDecoder.prefill_slot(..., use_forward_prefill=...)` seam for the
Qwen HTTP G=1 consumer. No scheduler, admission, bucket, process, decode,
quantization, kernel, vendor, or dependency candidate was attempted.

## Recipe consultation

- `gemm-swiglu-epilogue-fusion=NOT_APPLICABLE`: its long-M DeepGEMM
  SwiGLU regime requires M/T at least 2048, while the pinned prompt lengths
  are 1–62. The reusable early-shape-guard lesson held, but the recipe's
  optimization regime was not applicable to this consumer.
- `sdpa-layout-dispatch=HELD`: the accepted `forward_prefill` composition
  already uses the required four-dimensional causal/GQA SDPA layout. Reusing
  that path preserved the known-good attention dispatch without a new
  attention implementation.

No new recipe was drafted: the reusable mechanism was already covered by the
consulted recipes, while the terminal c16 instability is a target-specific
outcome rather than a new transferable mechanism.

## Implementation and rollback

Changed worker-owned files:

- `omoe/serve_openai.py`
  - Added an arch-scoped `use_qwen_g1_prefill` consumer selector.
  - Routed only `_prefill_one` through the existing `prefill_slot` boolean.
  - Added truthful `qwen_g1_prefill` startup and `/health` reporting.
  - Kept the Qwen environment default at `"0"` and recorded the measured
    `KEPT; STOP/default-OFF` verdict.
- `scratch/check_qwen_g1_prefill.py`
  - Added the focused real-consumer correctness and mechanism checker.

`omoe/graph_decode.py`, `omoe/model.py`, `omoe/gate.py`, `omoe/harness.py`,
all benchmark/profile judges, and all fixtures are unchanged. With
`ANE_SERVE_QWEN_G1_PREFILL=0`, `_prefill_one` passes
`use_forward_prefill=False`; the pre-existing `prefill_slot` branch invokes
`model.forward`. Focused call counters confirmed:

- Rollback delta: `forward=1`, `forward_prefill=0`.
- Candidate delta: `forward=0`, `forward_prefill=1`.

The generic `prefill_slot` default remains false. Qwen G>=2 uniform/padded
prefill and all decode paths are untouched. The existing Llama selector and
its default are unchanged.

## Untouched baseline

All baseline authorities ran before source edits:

- `python -m omoe.smoke`: PASS.
- Locked positive gate: PASS.
  - B=1 top-1: 126/128 = 98.4%.
  - Distinct B16: 507/512 = 99.0%.
  - Distinct B64: 2040/2048 = 99.6%.
  - Batched prefill B16/T128: 509/512 = 99.4%.
  - Paris, batched decode, prefix cache, and qk-backend checks: PASS.
  - Graph decode: 2.71 ms/token.
- Locked negative control: CONTROL PASS.
  - B=1 19/128 = 14.8%; B16 63/512 = 12.3%;
    B64 294/2048 = 14.4%; batched prefill 62/512 = 12.1%.
- Baseline HTTP accuracy: PASS, with six sentinel checks, seven of eight
  known-answer checks, four of four determinism checks, and zero transport
  errors.
- Baseline serve-path attestation: PASS, four real graph replays and zero
  eager decode calls.

Baseline PP/TG medians and retained samples:

| Row | Median ms | Five retained samples, ms |
|---|---:|---|
| PP@4096 | 27.257890 | 25.781609, 26.846544, 27.257890, 27.680256, 28.269203 |
| PP@8192 | 62.687359 | 61.855470, 62.065344, 62.687359, 63.755152, 64.853717 |
| TG@4096 | 2.670278 | 2.669960, 2.670059, 2.670278, 2.671410, 2.671906 |
| TG@8192 | 2.812397 | 2.802870, 2.803182, 2.812397, 2.814632, 2.815250 |

## Focused consumer correctness

The exact locked full checker and the committed-tree correctness-only checker
both PASSed.

Pinned VibeSys token lengths were
`[5, 11, 13, 5, 33, 62, 11, 12, 1, 9, 11, 8, 55]`, with histogram
`{1:1, 5:2, 8:1, 9:1, 11:3, 12:1, 13:1, 33:1, 55:1, 62:1}` and median 11.

Teacher-forced results, with the same reference trajectory driving both arms:

| Prompt length | Comparisons/arm | Rollback hits | Candidate hits |
|---:|---:|---:|---:|
| 1 | 129 | 127 (98.45%) | 127 (98.45%) |
| 2 | 129 | 125 (96.90%) | 128 (99.22%) |
| 11 | 129 | 129 (100%) | 129 (100%) |
| 62 | 129 | 128 (99.22%) | 127 (98.45%) |
| **Aggregate** | **516** | **509 (98.64%)** | **511 (99.03%)** |

The aggregate per-arm authority clears the required 98% bar. The T=1 first
token was the expected isolated rounding flip: rollback/oracle token 1 versus
candidate token 27. It did not cascade because continuation was
teacher-forced.

Real slots 0, 1, 5, 6, 14, and 15 covered zero, nonzero, reused, and high
slots at lengths 1, 2, 11, and 62. In every case:

- Returned prompt length and token range were valid.
- Selected-slot K/V rows matched the corresponding direct arm.
- Stale tails and unrelated slots remained unchanged.
- Real G>=2 uniform `[11, 11]` and padded `[5, 8]` prefill paths were valid.
- Synthetic scheduler invariants confirmed unchanged uniform/padded dispatch,
  EOS retirement, length retirement/reuse, and Llama routing.

## Isolated G=1 mechanism profile

The exact locked profile used two warmups and five alternating-order measured
repeats per shape. Each span included the same model call, temporary KV cache,
and selected-slot mirror.

| T | Pool count | Rollback wall ms | Candidate wall ms | Rollback event ms | Candidate event ms | First token agrees |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 1 | 29.273714 | 9.180515 | 29.220703 | 9.119168 | no |
| 5 | 2 | 31.207958 | 9.429498 | 31.130112 | 9.378464 | yes |
| 8 | 1 | 31.519690 | 9.516786 | 31.469152 | 9.463424 | yes |
| 9 | 1 | 31.444067 | 9.293949 | 31.377695 | 9.245920 | yes |
| 11 | 3 | 29.791895 | 9.036257 | 29.739424 | 8.995808 | yes |
| 12 | 1 | 30.894639 | 8.963114 | 30.840864 | 8.911712 | yes |
| 13 | 1 | 30.765946 | 9.166886 | 30.723104 | 9.115520 | yes |
| 33 | 1 | 30.878941 | 8.829790 | 30.803265 | 8.779648 | yes |
| 55 | 1 | 31.390832 | 9.209257 | 31.337215 | 9.158976 | yes |
| 62 | 1 | 31.989533 | 9.183821 | 31.936832 | 9.128256 | yes |
| **Weighted** | **13** | **30.765305** | **9.177837** | **30.706717** | **9.128229** | — |

Weighted saving was 21.587468 ms wall and 21.578489 ms CUDA-event. Both
directions are consistent with the c16 throughput improvement.

## Exact c16 A/B

Every arm restarted the server, attested all required health fields, ran the
locked accuracy checker and serve-path probe, discarded exactly one warmup,
retained all five literal benchmark JSONs, shut down, and returned the leased
GPU idle. All 40 retained requests-series measurements across both complete
attempts had zero failed requests.

For all eight arms:

- Health reported `arch=qwen3`, `mode=cbatch`, capacity 16,
  `serve_path=batched_graph_decode`, the requested Qwen selector value,
  attention scaling ON, retirement overlap ON, async SSE ON, pad bucket ON,
  and batched prefill ON.
- Accuracy reported sentinel 1.0, known-answer 0.875, determinism 1.0,
  `passed=true`, and zero transport errors.
- Serve-path reported four graph replays, one graph request, zero eager
  decode calls, and valid response shape.

### Attempt 1 — invalid as a whole

Order was OFF→ON, then ON→OFF.

| Arm | Discarded warmup tok/s | Five retained tok/s | Median tok/s |
|---|---:|---|---:|
| Pair 1 OFF | 1429.696147 | 2501.761423, 2917.222836, 2889.421498, 2917.746090, 3095.378707 | 2917.222836 |
| Pair 1 ON | 2041.760719 | 3413.217465, 4210.121382, 4350.296027, 4030.913381, 4246.499576 | 4210.121382 |
| Pair 2 ON | 2306.452484 | 3846.407977, 4145.872247, 4130.456380, 3955.499776, 3954.323118 | 3955.499776 |
| Pair 2 OFF | 1608.367580 | 2820.935459, 2794.406860, 3106.696148, 3200.842381, 3213.577147 | 3106.696148 |

- Pair 1: +44.319499%.
- Pair 2: +27.321746%.
- Pooled median: 2917.484463→4080.684880 tok/s, +39.869978%.
- OFF median reproduction: 6.494989%, red.
- ON median reproduction: 6.437154%, red.

Attempt 1 was discarded in full under the preregistered rule. No individual
sample was rerun. Pair 1 OFF completed all locked accuracy/path/benchmark
commands; its post-measurement locked health request was left waiting behind
another campaign's whole-server lock, so the identical direct health
attestation was saved as `health-final-unlocked.json` before clean shutdown.
This did not replace or alter a benchmark sample.

### Sole complete retry — decisive result

Order was again OFF→ON, then ON→OFF.

| Arm | Discarded warmup tok/s | Five retained tok/s | Median tok/s |
|---|---:|---|---:|
| Pair 1 OFF | 1731.726609 | 3024.516993, 3165.159808, 3136.344759, 3157.988141, 3089.343566 | 3136.344759 |
| Pair 1 ON | 2104.501138 | 3318.213771, 3905.173893, 3736.578005, 3826.205191, 3903.133653 | 3826.205191 |
| Pair 2 ON | 2412.739215 | 4016.549180, 4224.808569, 4214.333892, 4216.281541, 4291.049961 | 4216.281541 |
| Pair 2 OFF | 1626.654670 | 2929.179760, 2899.888729, 3194.747305, 3150.878587, 3168.630436 | 3150.878587 |

- Pair 1: 3136.344759→3826.205191 tok/s, +21.995682%.
- Pair 2: 3150.878587→4216.281541 tok/s, +33.812885%.
- Pooled median: 3143.611673→3960.861536 tok/s, +25.997163%.
- OFF median reproduction: 0.463400%, green.
- ON median reproduction: 10.194862%, red versus the 5% limit.
- Failed requests: zero in every retained JSON.

Retry final admission counters also demonstrated real mixed traffic:

| Arm | Final groups / batched | Final rows / batched |
|---|---:|---:|
| Pair 1 OFF | 1791 / 548 | 2759 / 1516 |
| Pair 1 ON | 2240 / 637 | 3337 / 1734 |
| Pair 2 ON | 2590 / 684 | 3735 / 1829 |
| Pair 2 OFF | 1768 / 532 | 2711 / 1475 |

The two pair gains and pooled gain exceed 5%, but the retry's candidate
reproduction bar fails. The one whole retry allowance is exhausted; no sample
or arm was selectively replaced.

## Final committed-tree authorities

All commands below ran at committed worker HEAD `0cb546d`:

- `python -m omoe.smoke`: SMOKE PASS.
- Locked `python -m omoe.gate 128`: GATE PASS.
  - Top-1 126/128 = 98.4%.
  - Distinct B16 507/512, B64 2040/2048, batched prefill 509/512.
  - Paris, qk-backend, batched decode, and prefix checks PASS.
  - Graph decode median 2.70 ms/token.
- Locked calibrated negative control: CONTROL PASS.
  - Top-1 19/128; B16 63/512; B64 294/2048;
    batched prefill 62/512.
- Locked focused correctness-only checker: PASS,
  rollback 509/516 and candidate 511/516.
- Oracle guard with warnings as errors:
  `guard: PASS — judges and oracle untouched by this branch.`

Authoritative committed-tree PP/TG comparison:

| Row | Baseline ms | Final ms | Delta ms | Delta % | Allowed regression | Result |
|---|---:|---:|---:|---:|---:|:---:|
| PP@4096 | 27.257890 | 27.401211 | +0.143321 | +0.5258% | 0.300 ms | PASS |
| PP@8192 | 62.687359 | 62.265315 | -0.422044 | -0.6733% | 0.626874 ms | PASS |
| TG@4096 | 2.670278 | 2.670291 | +0.000012 | +0.0005% | 0.300 ms | PASS |
| TG@8192 | 2.812397 | 2.814381 | +0.001984 | +0.0706% | 0.300 ms | PASS |

Final retained PP/TG samples:

- PP@4096:
  25.514478, 26.387395, 27.401211, 27.442593, 27.632751 ms.
- PP@8192:
  58.608892, 61.283415, 62.265315, 63.593112, 64.250164 ms.
- TG@4096:
  2.669495, 2.669953, 2.670291, 2.670293, 2.671800 ms.
- TG@8192:
  2.802393, 2.805694, 2.814381, 2.815189, 2.816446 ms.

An earlier precommit diagnostic produced PP@4096 28.227161 ms, outside the
guardrail; it was retained in the run evidence. The task's required
authoritative run on the committed candidate tree is the complete four-row
run above, and all its rows pass. The direct PP/TG source path is unchanged by
this branch.

## Cost and terminal state

- One optimization candidate, exactly as budgeted.
- One complete initial A/B and the single permitted complete invalid-A/B
  retry: 8 server arms, 8 discarded warmups, and 40 retained benchmark JSONs.
- Eight HTTP accuracy runs and eight serve-path attestations.
- Full isolated per-shape profile plus committed-tree correctness replay.
- Untouched baseline and committed-tree smoke/gate/control/PP-TG authorities.
- Worker wall interval began 2026-07-28 01:31 UTC and completed in under two
  hours; most idle time was fair queueing behind the shared host lock.
- Final source inputs are committed. `RESULT.md` and `runs/**` remain
  uncommitted for supervisor archival.

TASK-DONE qwen3-4b-b200-serve-g1-prefill-fast
