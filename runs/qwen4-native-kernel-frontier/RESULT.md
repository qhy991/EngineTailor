---
slug: qwen4-native-kernel-frontier
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_tpot_ms
metric_before: 10.881
metric_after: 10.704
metric_direction: lower
sla_target: "<= 10.33 (WIN) / <= 9.50 (stretch)"
metric_level: L2
cell:
gate_module: enginetailor.models.qwen4.gate_native
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
recipe_outcomes: exact-fusion-copies-the-stock-reduction-order=DID_NOT_HOLD;exact-row-local-producer-consumer-fusion=NOT_APPLICABLE;exact-latency-fixes-for-tiny-gemv-kernels=NOT_APPLICABLE;exact-fp32-gemv-from-bf16-weight-copy=NOT_APPLICABLE;exact-gemv-wide-multivector-one-pass=NOT_APPLICABLE;mlx-compiled-decode-exact-primitive-cuts=HELD;mlx-int-index-is-gather-use-views=NOT_APPLICABLE;moe-sorted-combine-one-kernel-bit-exact=NOT_APPLICABLE;g17d-cross-die-handoff-needs-coherent-device=NOT_APPLICABLE;metal-shader-table-drops-dispatches=HELD
direction_id: qwen4-native-kernel-frontier
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "One bit-exact Metal launch per Hyper-Connection site for the deferred residual write plus its FP32 cast is worth -1.63% suite_tpot_ms (10.881 -> 10.704); reimplementing mx.fast.rms_norm's FP32 reduction order in a custom kernel is not yet reproducible, so a write+norm megakernel is not exact."
direction_evidence: RESULT.md,runs/qwen4-native-kernel-frontier/paired-ab-5blocks.json
direction_reopen_trigger: "A transcribable mx.fast.rms_norm thread/simd reduction mapping (or an MLX build whose rms kernel order is known) would let the write+norm megakernel drop 3 more dispatches/site; the same blocker gates the MoE-expert GEMV, which is the largest over-floor kernel."
summary: "Rung 6 (`QWEN4_OPT_HC_MSL`, default ON) fuses the Hyper-Connection residual write and its FP32 cast into one bit-exact Metal launch per site: 5-block paired AB/BA suite_tpot_ms 10.881 -> 10.704 ms (-1.63%), 5/5 blocks won, 384/384 = 100.000% top-1 -- ENABLE, WIN bar (-5%) not met."
---

# RESULT: Qwen4-35B-A3B-FP8 Native Decode — Round 2 Bit-Exact Custom Kernel Frontier (M5 Ultra)

**Verdict: ENABLE** — a stable, bit-exact, paired-positive E2E gain that misses the
optional 5% WIN bar. Every acceptance prerequisite is green: `native_smoke`
SMOKE PASS, `gate_native` **GATE PASS 384/384 = 100.000%**, `gate_native
--negative-control` CONTROL PASS (50.0%), 5/5 paired AB/BA blocks won, 0.14%
block spread (<= 0.5%), zero peak-memory growth.

**Anchor:** `main` tip `997e9cbd` — `suite_tpot_ms = 10.881 ms`, `-19.66%` vs oMLX
`13.543 ms`, `384/384` exact. **After Rung 6:** `10.704 ms`, `384/384` exact,
`-1.63%` vs the anchor, `-20.96%` vs oMLX.

## 1. Headline paired A/B/BA (5 interleaved blocks, `BO/OB/BO/OB/BO`)

Evidence: `runs/qwen4-native-kernel-frontier/paired-ab-5blocks.json` (in-process
toggle of `fast_decode.ENABLED`, zero weight mutation, under
`/tmp/enginetailor-metal.lock`).

| Metric | Anchor `997e9cbd` | Rung 6 (`QWEN4_OPT_HC_MSL=1`) | Delta |
|---|---:|---:|---:|
| **`suite_tpot_ms`** | **10.881 ms** | **10.704 ms** | **-0.177 ms (-1.63%)** |
| `e1k` (1024 ctx) | 10.434 ms | **10.265 ms** | -1.62% |
| `e4k` (4096 ctx) | 11.002 ms | **10.802 ms** | -1.82% |
| `e16k` (16384 ctx) | 11.209 ms | **11.040 ms** | -1.51% |
| Paired blocks won | — | **5 / 5** | — |
| Min top-1, all blocks | 100.0% | **100.0% (384/384)** | bit-exact |
| Max peak memory | 64.37 GB | **64.37 GB** | **+0.00 GB** (no swap growth) |
| vs oMLX 0.8.2 (13.543 ms) | -19.66% | **-20.96%** | — |

Per-block optimized `suite_tpot_ms`: `10.7043 / 10.6940 / 10.7021 / 10.7086 /
10.7067` — total spread **0.14%**, far inside the calibrated 0.5% drift rule.
The in-process baseline arm is unchanged (`14.199 ms`, `-24.63%` toggle gain),
which isolates the delta to Rung 6 alone.

## 2. Acceptance gates

```
python -m enginetailor.models.qwen4.native_smoke
  SMOKE PASS: qwen4 native lane windows=e1k,e4k,e16k tokens=1024,4096,16384
  precision=fp8 capture=pinned revision=7e689cc8aa16 vendor=<repo>/vendor/.../qwen4_exp/__init__.py

ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.gate_native \
  --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8
  GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED
  (e1k 128/128, e4k 128/128, e16k 128/128)

... --negative-control
  CONTROL PASS: corrupted outputs convicted at 50.000% top-1 (ceiling 50.0%), faithful run at 100.000%
```

`python -m enginetailor.smoke` is **RED in this shared venv and was RED before any
edit of mine** (see §7): it eager-imports `torch` from `enginetailor/harness.py`
during step `[2/3]` and the portable venv has no `torch`. That is an
environment limitation, not a regression; the task's declared gate
(`gate_native`) and `native_smoke` both pass. The worker may not repair a
frozen `ENGINETAILOR_VENV`.

## 3. EVIDENCE — where the decode cycle actually goes

### 3.1 Wall vs GPU (the decisive first measurement)

| Mode | `e1k` (`suite_tpot_ms`) |
|---|---:|
| `QWEN4_PIPELINED=1` (production) | **10.434 ms** |
| `--no-pipeline` (one `mx.eval` per token) | 11.107 ms |

Difference 0.67 ms/token => the CPU graph-build leg is ~0.67 ms and the **GPU leg
is ~10.4 ms**: the engine is **GPU-bound**, not host-bound. `mx.async_eval`
lookahead hides essentially all of the host work.

### 3.2 Occupancy (command-buffer intervals, `metal-profile-report` rule)

`python -m enginetailor.headroom capture --attach <pid> --time-limit 10` on a
live decode process (`runs/qwen4-native-kernel-frontier/trace-attach/`):

| quantity | value |
|---|---:|
| GPU occupancy (`metal-gpu-intervals` union) | **89.4%** (9.30 s of 10.40 s) |
| command buffers / interval | **95 003** in 10.4 s (~320 / token) |
| median command-buffer GPU span | **22.1 µs** |
| idle causes | submit->start after a drain 48.7%, host-late 38.2%, queued stall 13.1% |
| drains / cold start | 2 017; median **276 µs** to restart |

GPU busy 89.4% is *command-buffer occupancy*; the headroom report's own limit
says "a buffer running a chain of small dependent kernels counts as fully busy
even at low bandwidth". The engine is saturated by **work submission**, not by
bytes.

### 3.3 Kernel attribution (named shader timeline)

`headroom capture --launch` with the bound shader-timeline template records
**397 231 named rows** (`trace-launch3`, decode window `[18.80 s, 37.92 s]`
pinned by epoch markers written by the probe). Named kernels switching off the
load phase:

| kernel | per-token (sampled ms) | stage |
|---|---:|---|
| `mxfp8_gather_qmv_fast_bfloat16_t_gs_32_b_8` | 1.380 | MoE routed experts (top-8, MXFP8) |
| `gemv_bfloat16_bm8_bn1_sm1_sn32_tm4_tn4` | 1.154 | dense BF16 GEMV (large N) |
| `gemv_bfloat16_bm4_bn1_…` | 0.573 | dense BF16 GEMV |
| `gemv_bfloat16_bm1_bn8_…` | 0.278 | dense BF16 GEMV (small N) |
| `custom_kernel_omlx_qwen4_gdn_decode_step` | 0.273 | GDN (30 layers) |
| `custom_kernel_omlx_qwen35_moe_router_softmax_topk_row` | 0.172 | MoE router |
| `rmsfloat32` | 0.116 | HC grouped RMS norm |
| `col_reduce_small_1_reduce_sum` | 0.113 | HC stream mean |
| `sdpa_vector_2pass_2` | 0.097 | QSA (10 layers) |
| `argmax_bfloat16` | 0.066 | greedy sample |
| `v_Sigmoidbfloat16bfloat16` | 0.064 | HC inject gate |
| `custom_kernel_omlx_qwen4_attn_prep_qk` | 0.037 | QSA prologue |
| `custom_kernel_omlx_qwen35_moe_combine_row` | 0.028 | MoE combine |
| pointwise `CV2*`/`vv_*`/`v_copy*` fusions | ~0.27 | HC / MoE epilogues |

Method: the 12-chunk and 4-chunk launch traces share the identical load phase, so
their per-name `sum_ns` difference divided by the 1016 extra counted tokens is a
pure decode budget (prefill kernels are the `qmm_bm32_bn64` / `steel_gemm_bm128_bn64`
`M>1` GEMM class and are not in the `M=1` rows above).

### 3.4 Direct microbenchmarks (in-engine, real weights)

| op | bytes | time | achieved |
|---|---:|---:|---:|
| MoE `gate_up` gathered GEMV (8 experts, [1024,2048]) | 17.3 MB | 30.0 µs | **577 GB/s** |
| same shape, 8 separate dense `quantized_matmul` calls | 17.3 MB | 67.4 µs | worse |
| BF16 [1024,2048] dense matmul (reference) | 4.19 MB | 5.6 µs | 755 GB/s |
| empty launch floor | — | 2.4 µs | — |

The **MoE routed-expert gather** is ~58% of the 1088.7 GB/s warm anchor and the
single largest over-floor kernel (byte floor 0.95 ms/token, i.e. ~0.85–2.0 ms of
recoverable headroom). The dense GEMV class (4.39 GB/token) runs at ~91% of the
anchor, i.e. it is already at the streaming floor.

### 3.5 Rung ablation (1 block, `e1k`, base 10.434 ms)

| rung off | `suite_tpot_ms` | value of the rung |
|---|---:|---:|
| `QWEN4_OPT_PLE=0` | 11.060 | +0.626 ms |
| `QWEN4_OPT_GDN=0` | 11.251 | +0.817 ms |
| `QWEN4_OPT_MOE=0` | 10.953 | +0.519 ms |
| `QWEN4_OPT_HC=0` | 10.693 | +0.259 ms |
| `QWEN4_OPT_ATTN=0` | 10.480 | +0.046 ms |
| `QWEN4_FAST_DECODE=0` | 12.967 | +2.533 ms |

### 3.6 Scheduling sweep (1 block, `e1k`): no lever

`MLX_MAX_OPS_PER_BUFFER` 100 / 250, `MLX_MAX_MB_PER_BUFFER=1`, and
`QWEN4_EAGER_EVERY` 1/2/4/6/8/12/16/20/40 were all measured. Best
(`EAGER_EVERY=16`) was 10.359 ms = **-0.1%**, inside the 0.15% screen noise;
`EAGER_EVERY=40` regressed to 11.174 ms. Command-buffer packing is not the
lever.

## 4. HYPOTHESIS and the lever chosen

> **Falsifiable claim.** The Hyper-Connection sites (81/token) are the largest
> fused cluster of dependent elementwise dispatches. Fusing the deferred residual
> write `written = bf16(hyper + bf16(branch * gate))` together with its FP32 `y`
> cast into **one** Metal launch (leaving `mx.fast.rms_norm` with MLX) removes one
> dispatch per site — 81/token — while remaining bit-exact, because it
> reimplements no reduction. Predicted ≈ 81 × 1.6 µs ≈ 0.13 ms/token.

Result: **-0.177 ms/token** (`-1.63%`) — the prediction held, slightly exceeded.

The lever is the `exact-fusion-*` family plus `mlx-compiled-decode-exact-primitive-cuts`:
keep MLX's primitives (so no reduction order is ever transcribed), fuse only the
elementwise border around each primitive, and give the launch a threadgroup that
actually occupies the GPU.

## 5. Candidate log (every variant keeps a VERDICT)

| # | candidate | kill switch | exact? | measured | verdict |
|---|---|---|---|---|---|
| **CH1** | **HC write + FP32 cast in one launch, `_HC_NORM_THREADS = 1024`** | `QWEN4_OPT_HC_MSL` (ON) | **yes** (gate 384/384, top-1 100.0% all blocks) | **-0.177 ms, 5/5 blocks** | **KEPT** |
| CH2 | HC write + grouped RMS norm + FP32 scale + BF16 round in one launch | — | **no** | `gate_native` **10.2%** top-1 | REJECTED |
| CH3 | CH1 at `_HC_NORM_THREADS` 64 / 256 | — | yes | 10.911 / 10.412 ms | REJECTED (64 is -0.48 ms SLOWER, 256 neutral) |
| CH4 | scheduling knobs (§3.6) | env | yes | best -0.1% | REJECTED (noise) |

**CH2 detail (the real blocker).** A single kernel doing write + RMS + scale +
round replaces three dependent dispatches. Its FP32 accumulator matched MLX's
`mx.fast.rms_norm` on 6/6 random tensors at `NT=64` and `NT=128`, but on harder
trials (magnitudes 1e2/1e3/1e-2/1e-3) `NT=256` mismatched **14/200**, `NT=64`
mismatched **1/40**, `NT=128` **2/40** — ~5% of trials at 1 ULP. In the engine
only **14 of 972 sites** diverged, always in `mixed` (never `written`, never
`inj`): a 1-ULP `normed` error is rounded away inside the following BF16 GEMV
(`combined`, hence `inj`, still matched) but propagates **unrounded** through
`streams` into `mx.mean(mix * streams)`. That is enough to flip tokens.
In-engine dual-run evidence: `MISMATCH #171 … arg0 shape=(1,1,2048) nbad=21/2048
maxdiff=0.00390625`. **Conclusion: a bit-exact write+norm megakernel needs
MLX's exact rms thread/simd mapping transcribed first** (recipe
`exact-fusion-copies-the-stock-reduction-order` -> DID_NOT_HOLD).

## 6. Skills, recipes and kernel-wiki pages used

- Skills: `enginetailor-profiling` (wall-vs-GPU first),
  `metal-profile-report` (+ `references/metal.md`, `references/headroom-report.md`),
  `enginetailor-measurement-design` (+ `references/metal.md`), `enginetailor-launch-graph`.
- Recipe ids: `exact-fusion-copies-the-stock-reduction-order`,
  `mlx-compiled-decode-exact-primitive-cuts`, `metal-shader-table-drops-dispatches`.
- Metal KernelWiki (`~/src/metal-kernelwiki/mwiki query`): `mlx-async-evaluation` (MLX
  evaluation-boundary cost), `fusion` (small-op and command-buffer overhead),
  `msl-gemv` (GEMV lane partition / reduction order — the reason the rms order matters),
  `mlx-deployment`, `gemm-moe`, `metal-profiling`. CPU-only queries.
- Tools: `python -m enginetailor headroom {capture,report}`,
  `skills/metal-profile-report/scripts/shader_timeline_probe.sh`
  (**available=true**, 1133 named rows), `orchestrate/lock_run.py`.

## 7. Environment notes and ambiguities

1. **`python -m enginetailor.smoke` is RED in this frozen venv** (step `[2/3]`
   raises `ModuleNotFoundError: No module named 'torch'` from
   `enginetailor/harness.py`). It is RED on the unmodified anchor too — a
   pre-existing portability gap, not a candidate regression. The campaign gate
   (`gate_native`) and the lane smoke (`native_smoke`) are the authorities here
   and both pass. A worker may not install into the shared venv.
2. `.task-contract.json` carried **no warnings**; target, benchmark, repeats,
   budget and gate were all present, so nothing had to be resolved from prose.
3. The engine's `--no-pipeline` Leg 0 in Qwen4 is the **1-token async lookahead**,
   not a CUDA graph: `MLX_MAX_OPS_PER_BUFFER` is a real knob but not a lever (§3.6).
4. `headroom capture --attach` yields occupancy but **zero shader rows** (pipelines
   were created before the attach); named kernels require `--launch`. Both traces
   are kept under `runs/qwen4-native-kernel-frontier/`.

## 8. Reopen triggers

1. **MLX `mx.fast.rms_norm` mapping known** -> re-run CH2 (write+norm megakernel,
   expected 3 fewer dispatches/site ≈ -0.4 ms) and, with the same skill, the MoE
   expert GEMV.
2. **MoE routed-expert GEMV** (`mxfp8_gather_qmv_fast`, ~1.8 ms/token at 577 GB/s
   vs a 0.95 ms byte floor) is the largest measured over-floor kernel; a bit-exact
   MXFP8 `qmv` that reaches >=800 GB/s is worth ~1 ms/token.
3. Block-level: the 320-command-buffers/token regularity says a **megakernel that
   merges a whole HC site** (or a whole layer) is the only structural route to the
   remaining 10.6% idle and the ~5 ms dispatch overhead; it needs (1).

TASK-DONE qwen4-native-kernel-frontier
