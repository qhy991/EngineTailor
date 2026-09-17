---
slug: mlx-decode-roofline-attribution
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: decode_shape_quantized_gemv_speedup_over_bf16
metric_before: 1.0
metric_after: 2.493
metric_direction: higher
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: decode runs at 82.0 GB/s = 42.9% of the measured 191.2 GB/s achieved roofline; the GEMVs are bandwidth-bound at M=1 but 57.1% of the step is non-byte work — 1353 of ~1748 kernels/token are tiny elementwise ops and the host spends 10.4/15.4 ms building and submitting them.
---

# Attribution of the 3× decode-vs-bandwidth gap — Qwen3-0.6B / M1 Pro / MLX B=1

**Headline (all measured on this box, this session, under `flock /tmp/ane-m1pro-metal.lock`):**

| quantity | measured |
|---|---|
| achieved sustained bandwidth | **191.2 GB/s** (median; best sample 193.0) — BF16 M=1 GEMV `1×4096 @ 4096×4096` |
| per-dispatch overhead (dependent chain) | **2.963 µs/kernel**, R² **0.9998**, fixed 0.277 ms/eval; host graph build 0.362 µs/op (R² 0.9995); independent fan-out floor 2.524 µs |
| bytes / decode token | **1265.5 MB** = weights 1192.1 + KV 73.4 @ ctx 640 |
| dispatches / decode token | **1748 non-view .. 3466 total** graph primitives (matmul 169, attn/cache 198, compiled 28, **tiny elementwise 1353**, views 1718) |
| predicted vs measured ms/token | predicted **12.075 .. 17.165**, measured **15.427** (independent `omoe.bench_mlx` 15.564, gate 15.695) |
| decode vs achieved roofline | **42.9%** — decode streams at **82.0 GB/s** against 191.2 GB/s achievable |
| interleaved W8 / W4 decode-shape GEMV ratios (gs=64) | **W8 1.59–1.93** vs 1.882 byte reduction; **W4 2.26–2.60** vs 3.556 byte reduction |

**Lever class authorized, in one sentence:** cut bytes with **role-scoped W8** — measured ceiling **3.23 ms/token = 20.9% of the decode step** (all roles), **15.7%** transformer-only, **5.2%** lm_head-only — and cut dispatches with **order-preserving `mx.compile` fusion of the parity-mandated RMSNorm/RoPE seams**, whose provably-counted floor is 339 kernels = 1.00 ms = **6.5%** of the step and whose full elementwise bucket is 4.01 ms = **26.0%**.

> **These are microbenchmark ceilings, NOT a product win and NOT a quality result.**
> No `gate_mlx` claim about a quantized model is made or implied. Whether any of
> this is gate-passable at ≥98% top-1 is a separate, later question this task
> does not pre-judge. Nothing was optimized, no default changed, no variant
> registered — this branch ships one measurement script.

---

## 0. Protocol, memory, and scope

**MEMORY.** `recipes/INDEX.md` consulted for this op-class (`gemm.projection`,
`e2e.pipeline`, `rmsnorm`):

| recipe | verdict | held on this target? |
|---|---|---|
| `projection-weight-fusion` (CONDITIONAL, 1.28× at decode-M) | **held, and explained** — the campaign's own gate/up fusion measured only −1.8% isolated; this probe says why: the fused GEMV reads the *same* bytes, and the GEMV was already at 153 GB/s of a 191 GB/s roofline. Fusion buys a dispatch, not bytes. |
| `blockscaled-fp8-scope-by-M` (CONDITIONAL) | **method reused** — role scoping is reported for all three scopes (all / transformer-only / lm_head-only) exactly as that recipe prescribes. |
| `parity-seam-table-memoization` (WIN, −6.3% MLX decode) | **held** — memoization already removed the recomputation; what remains is the *kernel count* of the oracle-ordered seams, which this probe counts. |
| `cross-backend-norm-rope-cast-parity` (WIN) | **constrains the dispatch lever** — the oracle-ordered RMSNorm is what makes B4 pass 63/64. The dispatch lever must therefore *fuse* that order, not replace it with `mx.fast.rms_norm`. |
| `rmsnorm-fused-kernel-substitution` (WIN, launch-bound) | **reopened by this evidence** on the MLX path (see §6). |
| `attention-decode-kernel-swap` (ANTI) | skipped — preconditions unchanged; attention is 198 of 1748 kernels here. |

`EXPERIENCE.md` M3G is the direct predecessor: it found "GPU-work at B=1 is thin"
and closed decode at +4.41% having tested only host-dispatch levers. **This probe
does not contradict it — it completes it:** M3G could not see that the GEMVs are
already at 80–95% of the device roofline *and* that 57% of the step is non-byte
work, because it had no device calibration and no dispatch count.

**EVIDENCE step.** `skills/omoe-profiling/SKILL.md` routes wall-gap questions to
`omoe.profile_mlx`; the phase decomposition it produces is used here verbatim via
the protected `MlxSession.profile_decode_top1`, and the wall metric via the
protected `benchmark_decode` / `omoe.bench_mlx`. No protected module was edited
(`git diff` against the task base touches nothing under `omoe/`).

**Contract ambiguity recorded (as instructed).** The dispatch prompt exports
`ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`. That path does not exist on
this box and names a *different* repo than the contract's `Qwen/Qwen3-0.6B`;
`omoe.mlx_runner.resolve_snapshot` raises on it by design. `TASK.md` is the
environment source of truth, so every command in this RESULT ran with
`ANE_MODEL_DIR` **unset**, resolving the pinned snapshot from the HF cache at
revision `c1899de289a04d12100db370d81485cdf75e47ca`, manifest
`042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`. No other
contract field was ambiguous.

---

## 1. Device calibration — measured, not assumed

### 1a. Achieved sustained bandwidth: **191.2 GB/s**

Deep-queued so the GPU, not the host, is the limiter. Denominator policy: the
**median** of the highest-median shape, never the global max — inflating this
number is the one direction the measurement must not err in.

| kernel | shape | queued reps | median GB/s | best GB/s |
|---|---|---|---|---|
| gemv M=1 bf16 | `1×4096 @ 4096×4096` | 30 | **191.2** | 191.9 |
| gemv M=1 bf16 | `1×8192 @ 8192×32768` | 2 | 181.1 | 193.0 |
| gemv M=1 bf16 | `1×8192 @ 8192×8192` | 8 | 166.1 | 169.0 |
| gemv M=1 bf16 | `1×4096 @ 4096×8192` | 15 | 164.9 | 169.5 |
| gemv M=1 bf16 | `1×8192 @ 8192×16384` | 4 | 157.6 | 168.5 |
| copy (`x+1`) bf16 | 128 Mi elems, 2× traffic | 2 | 174.4 | 176.2 |
| copy (`x+1`) bf16 | 64 Mi elems, 2× traffic | 4 | 173.9 | 175.6 |
| reduce sum bf16 | 128 Mi elems | 4 | 134.8 | 136.1 |
| reduce sum bf16 | 64 Mi elems | 8 | 104.4 | 104.9 |

The spec-sheet 200 GB/s was **never used as a divisor**. It turns out to be close
(191.2 = 96% of it), so the headroom citation's ~6.35 ms floor was directionally
right — but it is now *measured*, and the reduce kernel shows the device does not
reach it on every access pattern.

### 1b. Per-dispatch overhead: **2.963 µs/dependent kernel** (R² 0.9998)

Dependent chain (`y = y + one`, 32-element fp32), N = 1 → 1024, three trials each,
first sample dropped. Host lazy-graph build is fitted separately from eval because
MLX splits exactly that way.

| N | eval ms | µs/op | build ms | build µs/op |
|---|---|---|---|---|
| 1 | 0.225 | 225.37 | 0.003 | 3.29 |
| 16 | 0.310 | 19.38 | 0.009 | 0.54 |
| 64 | 0.491 | 7.67 | 0.025 | 0.39 |
| 256 | 1.017 | 3.97 | 0.095 | 0.37 |
| 1024 | 3.315 | 3.24 | 0.375 | 0.37 |

Fit over N ≥ 16: **eval slope 2.963 µs/dispatch, intercept 0.277 ms, R² 0.9998**;
**build slope 0.362 µs/op, R² 0.9995**. An independent fan-out of 1024 identical
trivial kernels costs **2.524 µs/kernel** — i.e. even with perfect pipelining MLX
cannot issue a kernel on this box for less than ~2.5 µs. Both numbers are
properties of this M1 Pro and are reusable; they are the reason the script is
worth merging.

---

## 2. Per-token byte and dispatch budget

### Weight bytes by role, read off the loaded MLX parameters

| role | shape | tensors | MB/token |
|---|---|---|---|
| q_proj | 2048×1024 | 28 | 117.44 |
| k_proj | 1024×1024 | 28 | 58.72 |
| v_proj | 1024×1024 | 28 | 58.72 |
| o_proj | 1024×2048 | 28 | 117.44 |
| gate_proj | 3072×1024 | 28 | 176.16 |
| up_proj | 3072×1024 | 28 | 176.16 |
| down_proj | 1024×3072 | 28 | 176.16 |
| norms | 128 | 113 | 0.13 |
| embed_tokens (tied lm_head) | 151936×1024 | 1 | 311.16 |
| **total** | | **310** | **1192.10** |

**Verified against the measurement:** the runtime reports
`active_bytes = 1,192,099,848` after load; the byte model gives
1,192,099,840 — a **−8 byte** discrepancy (the `Full`-materialized eps scalars).
The model does not disagree with the measurement.

*Checkpoint-vs-runtime note:* the safetensors header carries 751,632,384 BF16
elements (1.503 GB) because the checkpoint stores `lm_head.weight` separately;
`mlx-lm` drops it under `tie_word_embeddings`, leaving 596.05M unique params.

**Does the tip default's fused gate/up change the count? No.** `gemv-projection`
materializes `concat(gate, up)` → `[6144, 1024]` and reads *that* instead of the
two originals: identical bytes, one dispatch instead of two, **+352.3 MB
resident** (visible as the 2.147 GiB gate peak vs 1.192 GB active).

**KV bytes/token:** 28 layers × 2 × 8 kv-heads × 128 × ctx × 2 B →
**58.72 MB @ ctx 512**, 66.06 MB @ 576, **73.40 MB @ 640**. The reconcile uses
ctx 640 (end of the timed window, conservative for the bytes side).

**Total per decode token: 1265.5 MB.**

### Dispatch count: **1748 .. 3466**, by exporting the real graph

Method: `mx.export_to_dot` over the *un-evaluated* decode-step graph — the exact
graph `top1` evaluates (`argmax(logits)` plus every mutated KV cache entry) —
then histogram the primitive nodes. MLX issues one Metal kernel per non-view
primitive when not under `mx.compile`.

| bucket | count |
|---|---|
| weight matmul (`Matmul`) | 169 = 28×6 + lm_head |
| attention & cache (`SDPA` 28, `Concatenate` 112, `SliceUpdate` 56, `Gather`, `ArgReduce`) | 198 |
| compiled/fused (`CompiledSigmoid…Multiply`, i.e. mlx-lm's SwiGLU) | 28 |
| **tiny elementwise** (`Multiply` 451, `AsType` 226, `Add` 225, `Square` 113, `Sum` 113, `Rsqrt` 113, `Negative` 56, `Full` 56) | **1353** |
| view/metadata (`Broadcast` 620, `Slice` 336, `Transpose` 281, `Flatten`/`Unflatten` 338, `Reshape` 112, `Split` 28, `Squeeze` 3) | 1718 |
| **total primitives** | **3466** |

**Confidence: MEDIUM-HIGH on the interval, not on a point value.** `AsType` is
counted as a *real* kernel (a cast reads and writes); `Transpose` is counted as a
view (MLX consumes a transposed matmul operand strided) and is the least certain
member. **Independent cross-check:** measured `lazy_graph_build_ms` 1.871 ÷ 3466
nodes = **0.540 µs/node** versus the calibrated **0.362 µs/op** for building one
MLX op from Python → a factor of **1.49**, i.e. the counted node population
explains the measured host build time to within ordinary `nn.Module` Python
overhead. The count is the right order of magnitude.

---

## 3. Reconcile: predicted vs measured

**Measured decode (three independent protected measurements, same session):**

| source | ms/token |
|---|---|
| probe, in-process `benchmark_decode` (warmup 2, repeats 5) | **15.427** (samples 15.427 / 15.936 / 15.448 / 15.374 / 15.368) |
| `python -m omoe.bench_mlx --candidate-variant gemv-projection` | **15.564** (samples 15.489 / 15.564 / 15.983 / 15.457 / 15.601) |
| `python -m omoe.gate_mlx` timing block | **15.695** |
| `profile_decode_top1` phase total | **15.050** |

Spread across the four figures is 4.3% (15.050–15.695) — consistent with a
contended box; no arm is cherry-picked.

**Phase split (median of steady steps, protected `profile_decode_top1`):**

| phase | ms | share |
|---|---|---|
| `lazy_graph_build_ms` (host builds the graph) | 1.871 | 12.1% |
| `async_schedule_ms` (host submits it) | **8.536** | **55.3%** |
| `sync_wait_ms` (GPU tail after submit) | 4.638 | 30.1% |
| total | 15.050 | |

`1.871 + 8.536 + 4.638 = 15.045` vs the benchmark's 15.427 → the two independent
protected measurements close on each other to **+2.5%**. That is the *measured*
reconciliation; what follows is the *attribution*.

**Modelled prediction:**

```
predicted = fixed_per_eval + bytes/achieved_bandwidth + dispatches × µs_per_dispatch
          = 0.277 ms + 1265.5 MB / 191.2 GB/s + [1748 .. 3466] × 2.963 µs
          = 0.277 + 6.619 + [5.179 .. 10.270]
          = 12.075 .. 17.165 ms/token          measured: 15.427 ms/token
```

The measurement sits **inside** the interval. Residual at the non-view (lower)
bound: **+3.352 ms (+21.7%)**; at the all-primitives (upper) bound: **−1.738 ms
(−11.3%)**. The lower-bound residual is largely the term the formula omits —
adding the *measured* host graph build (1.871 ms) gives 13.95 ms and shrinks the
residual to **1.48 ms (9.6%)**, attributable to view primitives that are not
actually free and to per-kernel costs above the trivial-kernel floor.

### The largest bucket, named

| bucket | ms/token | % of step | kind |
|---|---|---|---|
| **host graph build + submit** (`lazy_graph_build` + `async_schedule`) | **10.407** | **67.5%** | **measured** |
| bytes at achieved bandwidth | 6.619 | 42.9% | modelled |
| GPU tail after submit (`sync_wait`) | 4.638 | 30.1% | measured |
| tiny-elementwise kernel dispatch (1353 × 2.963 µs) | 4.009 | 26.0% | modelled |
| projection GEMVs, queue-saturated, BF16 (§4 sum) | 7.314 | 47.4% | measured |
| matmul + attention + compiled dispatch (395 × 2.963 µs) | 1.170 | 7.6% | modelled |
| fixed per-step submit + sync | 0.277 | 1.8% | modelled |

The measured host buckets and the modelled GPU byte term **overlap** — `async_eval`
submits while the GPU already runs — so they do not sum to the step. `sync_wait` is
only the GPU tail left over after the host stopped submitting.

**Not explained by bytes: 8.808 ms = 57.1% of the step.** The dispatch model
accounts for 5.456 ms of that 8.808 (elementwise 4.009 + heavy 1.170 + fixed 0.277).

### Which row of the TASK table does the evidence support?

**Both — but at different levels, and the distinction is the whole finding.**

* **The GEMVs are bytes-bound.** In a saturated queue on real weights, BF16
  projections sustain **153–181 GB/s** — 80–95% of the device's 191.2 GB/s
  achieved roofline — and W8 delivers **85–103% of its byte reduction** (§4).
  There is no meaningful occupancy deficit *inside* a decode-shaped GEMV.
* **The decode step is dispatch-bound.** The step as executed streams at
  **82.0 GB/s = 42.9% of the achieved roofline**. It is not that the GEMVs are
  slow; it is that **only 6.6 ms of a 15.4 ms step is byte traffic at all**. The
  step issues ~1748 real kernels, **1353 of them tiny elementwise ops over one
  token's 2–12 KB activation**, and the host spends **10.4 ms (67.5%)** building
  and submitting them.

So row 1 of the TASK table describes the GEMVs; row 2 describes the step. The
campaign's `sync_wait`-heavy citation and this run's `async_schedule`-heavy split
are two views of the same thing: per-kernel cost × kernel count, not memory.

### Direct GPU-time attribution — attempted, abandoned inside the time box

`/usr/bin/xctrace` is on PATH but is a shim: `xcode-select -p` reports
`/Library/Developer/CommandLineTools`, and `xctrace list templates` fails with
*"tool 'xctrace' requires Xcode"*. `mx.metal.start_capture` writes a `.gputrace`
that only Xcode can open. Installing Xcode is not permitted inside a worker.
**Abandoned after ~5 minutes** (time box was 45). Recorded in the artifact as
`metal_capture_attempt`. Sections 1+2+4 answer the question without it: the
queue-saturated timing *is* a GPU-side measurement, since the graph is built
outside the timed region and only `mx.eval` + `mx.synchronize` is timed.

---

## 4. The discriminator — interleaved BF16 vs W8 vs W4 at decode shapes

Real per-layer weights from the pinned snapshot (28 tensors per role, walked
once per timed "pass" — exactly one decode token's traffic for that role, so no
weight can sit in cache across repeats). Arms run **round-robin, interleaved,
5 rounds**; judged on **per-round ratios**. `mx.quantize` group_size **64 (MLX
default)** and **128 (alternative)**.

### group_size = 64 — byte reductions W8 1.882×, W4 3.556×

| role | shape (M=1) | W8 median | CV | W4 median | CV | W8 / byte-ratio | W4 / byte-ratio | GB/s bf16 → w8 → w4 |
|---|---|---|---|---|---|---|---|---|
| q_proj | `1×1024 @ 1024×2048` | **1.855** | 3.4% | **2.521** | 1.7% | 99% | 71% | 159.7 → 159.8 → 114.0 |
| k_proj | `1×1024 @ 1024×1024` | 1.748 | 2.6% | 2.445 | 3.9% | 93% | 69% | 161.2 → 150.4 → 109.0 |
| v_proj | `1×1024 @ 1024×1024` | 1.934 | 4.0% | 2.259 | 4.2% | 103% | 64% | 175.9 → 182.9 → 111.4 |
| o_proj | `1×2048 @ 2048×1024` | 1.763 | 4.0% | 2.444 | 5.5% | 94% | 69% | 161.7 → 150.4 → 112.4 |
| gate_up fused | `1×1024 @ 1024×6144` | 1.594 | 9.1% | 2.293 | **19.7%** | 85% | 65% | 153.4 → 141.7 → 107.6 |
| down_proj | `1×3072 @ 3072×1024` | 1.631 | 8.0% | 2.597 | 8.9% | 87% | 73% | 154.7 → 141.0 → 112.6 |
| lm_head | `1×1024 @ 1024×151936` | 1.873 | 8.2% | 2.517 | 7.7% | 99% | 71% | 181.0 → 180.0 → 127.1 |

**Every per-round ratio** (5 rounds, in order):

| role | bf16/w8 per round | bf16/w4 per round |
|---|---|---|
| q_proj | 1.903, 1.855, 1.834, 1.926, 1.765 | 2.566, 2.546, 2.472, 2.473, 2.521 |
| k_proj | 1.838, 1.817, 1.743, 1.741, 1.748 | 2.549, 2.445, 2.385, 2.453, 2.291 |
| v_proj | 2.053, 1.934, 1.958, 1.837, 1.924 | 2.315, 2.259, 2.253, 2.088, 2.325 |
| o_proj | 1.798, 1.807, 1.634, 1.730, 1.763 | 2.541, 2.738, 2.444, 2.441, 2.395 |
| gate_up | 1.594, 1.877, 1.588, 1.542, 1.825 | 2.197, 2.734, 2.293, 2.649, **1.598** |
| down_proj | 1.631, 1.785, 1.515, 1.620, 1.845 | 2.607, 2.597, 2.132, 2.712, 2.551 |
| lm_head | 1.873, 1.893, 1.883, 1.639, 1.600 | 2.542, 2.522, 2.517, 2.230, 2.162 |

No outlier removal, no retry beyond the declared 5 rounds. The one high-CV cell
(gate_up W4, 19.7%) is driven by a single contended round (1.598); its median is
in line with every other role and is reported as measured.

### group_size = 128 — byte reductions W8 1.939×, W4 3.765×

Medians: q 1.866/2.350, k 2.035/2.220, v 1.921/2.198, o 1.801/2.619,
gate_up 1.879/2.365, down 1.728/2.418, lm_head 1.919/2.535 (W8/W4). Aggregate
all-roles **W8 1.827×, W4 2.431×**. Larger groups pay fewer scale bytes and help
W8 slightly (1.827 vs 1.790) while W4 loses a little (2.431 vs 2.493) — the W4
kernel is not scale-byte-limited. `down_proj` at gs=128 had a contended round
(CV 23.8%) and is reported as measured.

### Interpretation

* **W8 tracks the byte reduction (85–103%)** and sustains essentially the BF16
  bandwidth (141–183 GB/s). At M=1 the projection GEMV is genuinely
  **bandwidth-bound**, and W8 converts bytes into time nearly 1:1. This is the
  measured refutation of "maybe the GEMVs are just occupancy-starved".
* **W4 delivers only 64–73% of its 3.556× byte reduction.** Its effective
  bandwidth collapses to **107–127 GB/s** versus BF16's 153–181. W4 is not
  byte-limited — it is **dequant-limited**: the 4-bit kernel cannot keep the
  memory system saturated. So W4's extra 1.7× of byte cutting buys only ~1.35×
  more time than W8.
* Consequence for Phase 2: **W8 is the efficient point of the bytes lever on this
  device**, and W4's advantage over W8 (2.49× vs 1.79× aggregate) is far smaller
  than its byte advantage suggests.

### Model-level ceilings (fraction of the 15.427 ms measured decode step)

| scope | W8 saved | as % of step | W4 saved | as % of step |
|---|---|---|---|---|
| all roles | 3.228 ms | **20.92%** | 4.381 ms | **28.40%** |
| transformer only (lm_head left BF16) | 2.427 ms | **15.73%** | 3.350 ms | **21.71%** |
| lm_head only | 0.801 ms | **5.19%** | 1.031 ms | **6.68%** |

**Realizability caveat, stated because it matters more than the headline.** These
are savings in *GPU* time. The step is host-bound: only **4.638 ms** of GPU time
is exposed (`sync_wait`); the rest already hides under the 8.536 ms submit. So a
bytes lever can recover **at most the exposed tail**. W4's 4.381 ms saving is just
under that 4.638 ms tail and W8's 3.228 ms is comfortably inside it — both are
*plausibly* realizable, but past that point the step becomes purely
host-dispatch-bound at ~10.4 ms/token and further byte cutting buys nothing. Any
Phase-2 quantization task must pair a bytes lever with a dispatch lever or it
will stall at ~10–11 ms/token.

---

## 5. Verdict against the win bar

The win bar's four requirements, each met with a measured number:

| requirement | delivered |
|---|---|
| (a) device calibration — achieved bandwidth **and** per-dispatch overhead, measured | 191.2 GB/s; 2.963 µs/dispatch (R² 0.9998) |
| (b) per-decode-token byte **and** dispatch budget | 1265.5 MB; 1748..3466 dispatches, method + confidence stated |
| (c) predicted vs measured with the residual named and quantified | 12.075..17.165 vs 15.427; residual +3.352 ms (+21.7%) at the lower bound, 1.48 ms (9.6%) once the measured host build term is added; **largest bucket = host graph build + submit, 10.407 ms = 67.5%** |
| (d) interleaved W8/W4 ratios per role incl. lm_head | §4, all 5 rounds per arm per role, both group sizes |

`STOP CLOSED_ROOFLINE` is **not** available: it requires decode ≥85% of the
achieved-bandwidth roofline **and** no dispatch bucket reaching 5%. Measured
decode is at **42.9%** of the roofline and the dispatch buckets are **26.0%**
(modelled elementwise) / **67.5%** (measured host). `ATTRIBUTION_UNRESOLVED` is
also not available: the bandwidth sweep is stable, the dispatch fit is
R² = 0.9998, and 13 of 14 role×bitwidth ratio sets have CV ≤ 9.1%.

**→ `verdict: ENABLE`.** Both Phase-2 lever classes are authorized with measured
ceilings ≥5% of the decode step.

---

## 6. What Phase 2 should do, with numbers

1. **Bytes lever — role-scoped W8, not W4.** Ceiling 3.23 ms = **20.9%** of the
   step (all roles), 2.43 ms = 15.7% transformer-only, 0.80 ms = 5.2%
   lm_head-only. W8 is the efficient point (85–103% of byte reduction realized vs
   W4's 64–73%). `recipes/blockscaled-fp8-scope-by-M` is the scoping precedent.
   **Not yet a merge argument:** every number here is bandwidth, not accuracy —
   the ≥98% top-1 question is untouched by this task.
2. **Dispatch lever — order-preserving fusion of the parity seams.** 1353 of
   ~1748 real kernels per token are tiny elementwise ops; at 2.963 µs each that
   bucket is **4.009 ms = 26.0%** of the step. Its provable core: `Square`,
   `Sum`, and `Rsqrt` appear **exactly 113 times each** — 1:1 with the model's
   113 RMSNorm instances — so ≥339 kernels (**1.00 ms = 6.5%**) are the
   oracle-ordered RMSNorm's own reduction chain, and with their `Multiply` /
   `Add` / `AsType` companions the norm bucket is plausibly ~1000 kernels
   (~3.0 ms ≈ 19%).
   **The lever is `mx.compile`, not `mx.fast.rms_norm`.** Reverting to the native
   norm is exactly what `public` does, and `public` fails B4 at 62/64
   (`cross-backend-norm-rope-cast-parity`) — do not re-litigate it. But this very
   graph proves MLX will collapse a compiled subgraph into one primitive:
   mlx-lm's SwiGLU appears as a single
   `CompiledSigmoidBroadcastBroadcastMultiplyBroadcastBroadcastMultiply` node,
   28 of them. Wrapping the *oracle-ordered* seam in `mx.compile` preserves the
   operation order and arithmetic while collapsing ~9 primitives into 1.
   That reopens `recipes/rmsnorm-fused-kernel-substitution` on the MLX path.
3. **Do not spend Phase 2 on more host-dispatch memoization or on wider GEMV
   fusion.** M3G already showed memoization's residue is thin, and this probe
   shows why wider GEMVs cannot help: the fused gate/up reads identical bytes and
   the GEMV was already at 153 GB/s of a 191 GB/s roofline. The remaining
   dispatch cost is *kernel count*, not kernel width.
4. **Ceiling on the whole programme.** Even perfect byte-cutting plus perfect
   dispatch-cutting cannot go below the bytes floor: **6.619 ms/token** at BF16,
   or **~3.7 ms/token** if all weights were W8. Today's 15.427 ms is 2.33× the
   BF16 floor.

---

## 7. Close-out

| check | result |
|---|---|
| `python -m omoe.smoke` before | **PASS** |
| `python -m omoe.smoke` after | **PASS** |
| `flock … python -m omoe.gate_mlx --model Qwen/Qwen3-0.6B --revision c1899de… --prompt-tokens 512 --steps 128 --max-context 2048` | **GATE PASS** — teacher-forced 126/128 = 98.438%, batch-sequential 63/64 = 98.438%, split-prefill 2/2, "Paris" probe PASS, median 15.695 ms/token (`evidence/gate-mlx-positive.log`) |
| `flock … python -m omoe.gate_mlx --negative-control …` | **CONTROL PASS** — rolled logits convicted 0/128 and 0/64 (`evidence/gate-mlx-negative-control.log`) |
| `git diff <task-base> -- omoe/` | **empty** — no protected module touched |
| files changed | `scripts/mlx_decode_roofline_probe.py` (new), `RESULT.md`, `evidence/` only |
| `runs/<slug>/` written | **no** — all artifacts under the worktree `evidence/` |
| variants registered / defaults changed | **none**; `DEFAULT_MLX_VARIANT` untouched |
| pip install / upgrade | **none** |
| GPU commands outside `flock` | **none** |
| wall | ~30 min of the ≤4 h budget; probe run itself 24.4 s |

The gate and control are unchanged by this branch **by construction** — proving
that is the point. Their numbers are recorded so a later reader can see the tip
was green at the moment the attribution was taken.

**Host provenance (never a gate):** pre `load averages: 4.05 5.79 6.05`, post
`3.60 5.55 5.95`, uptime 22:42. A second worker held
`/tmp/ane-m1pro-metal.lock` during this session, as the contract expects; every
GPU command waited for it.

**Variants with a VERDICT docstring:** none exist — this task ships no variant by
design. The shipped probe carries its VERDICT in its module docstring.

**Artifacts**

| file | contents |
|---|---|
| `evidence/decode-roofline.json` | full machine-readable artifact: calibration curves, dispatch sweep + fits, byte budget by role, primitive histogram, phase split, every per-round ratio, ceilings, reconcile, verdict |
| `evidence/gate-mlx-positive.log` | GATE PASS transcript |
| `evidence/gate-mlx-negative-control.log` | CONTROL PASS transcript |
| `evidence/bench-mlx-tip-default.log` | independent `omoe.bench_mlx` tip-default decode cross-check (15.564 ms/token) |
| `scripts/mlx_decode_roofline_probe.py` | the probe; `--output` regenerates everything above |

**What would reopen or overturn this.** A GPU-timeline instrument (full Xcode /
Instruments, or an MLX build exposing Metal command-buffer GPU timestamps) would
replace the modelled dispatch term with a directly measured GPU-busy figure and
could move the 26.0% elementwise bucket in either direction. Nothing here is
sensitive to that: the bytes floor (6.619 ms), the roofline fraction (42.9%), the
kernel count, and every W8/W4 ratio are all measured, not inferred.

TASK-DONE mlx-decode-roofline-attribution
