---
slug: qwen3-b200-native-decode-floor-attribution
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: qwen3_bf16_c16_graph_decode_ms_per_tok
metric_before: 2.6249
metric_after: 2.6249
metric_direction: lower
sla_target:
metric_level: L2
cell: native-qwen3-b200-fuse
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: closure-inventory-reachability-probe=HELD;native-fragment-reachability-gates-fuse=HELD;decode-m1-gemv-vs-e2e-hbm=HELD;decode-gemm-flashinfer-tail=NOT_APPLICABLE;attention-decode-kernel-swap=HELD;decode-attention-context-bucket-graph=NOT_APPLICABLE
summary: Measurement-only current-tip Phase-2 decode floor attribution; refreshed B=1 role shares (unchanged vs tip-20260718) and resolved the profile_ops "other" bucket at B16 via one nsys graph-node capture; every >=5% recoverable role is a weight-streaming GEMM already falsified by an unchanged historical STOP, so NO follow-on qualifies -> STOP, product path unchanged.
---

# STOP — current-tip Phase-2 native decode floor attribution (0 optimization candidates)

**Verdict: STOP.** This is the measurement task the directive specifies: `default_on:
false`, `win_bar_met: false`, `strategic_merge: false`, `sla_target:` blank. The
measurement cycle is complete, the product path is byte-unchanged, and **no follow-on
implementation qualifies** — every role with a ≥5% recoverable graph-decode ceiling is a
weight-streaming projection GEMM whose every known gate-safe mechanism is already
falsified by an unchanged historical STOP (decode-m1-gemv ANTI, tg-weight-only STOP,
gemm-headroom STOP). One additive read-only evidence helper (`scratch/nsys_decode_roles.py`)
was committed; nothing on the dispatch/execution path changed.

Wall budget: session start 2026-07-25T14:09Z, all measurement done by ~14:45Z (~36 min GPU
work, well under the ≤3h cap). Runs used: 1 gate + 1 negative control, 1 front-matter B16
bench (+1 ledger split), 1 B=1 TG guard, 1 `omoe.profile`, 1 `omoe.profile_ops --regime
decode`, **1 nsys capture** (authorized — see §2.3), 1 `closure_inventory`, 1
`native_fragment --reachability`. No ncu. 0 optimization candidates.

## 0. Environment / provenance / exclusivity

- Box: 1× NVIDIA B200 sm_100, CUDA 13.x; conda env `sglang`; python 3.12.13, torch
  2.11.0+cu130; flashinfer-python 0.6.12, sglang 0.5.15, triton 3.6.0 (unchanged pinned
  tip — no pip install/upgrade in-session).
- Model: `$DATA/models/Qwen3-4B` (`ANE_MODEL_DIR`), BF16. Config: hidden 2560,
  32 q-heads / 8 kv-heads × head_dim 128, intermediate 9728, 36 layers, vocab 151936.
- `.task-base` = `a1e8f95` (HEAD is a direct descendant; the one worker commit is the
  additive helper below).
- **GPU lease honored**: `CUDA_VISIBLE_DEVICES=3` (`.gpu-lease`), physical GPU
  `sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`. GPU3 was verified **idle (0 MiB, 0%)** before
  every timed block and re-checked after each; it stayed clean for the whole session. A
  foreign vibesys process lived on GPU0 (and transient jobs on GPU2) throughout — never on
  the leased GPU3, so no block was discarded. I never inspected/selected another GPU for
  work; the all-GPU `nvidia-smi` reads are the required exclusivity audit only.

`.task-contract.json` `warnings: []` — target/benchmark/metric/repeats/gate all resolved
directly from the contract; no legacy-contract ambiguity to record.

## 1. Reproduce unchanged-tip correctness and walls (all native flags OFF)

`python -m omoe.smoke` → **PASS** (all imports + op harness; every recipe schema `OK`
incl. `native-fragment-reachability-gates-fuse`). `runs/…/smoke.log`.

### 1a. Gate + negative control (acceptance authority) — `runs/…/gate*.log`

`python -m omoe.gate 128` → **GATE PASS**, all 8 stages:

| stage | result |
|---|---|
| [1] top-1 agreement | **126/128 = 98.4%** (bar 98%) PASS |
| [2] distinct-B16 | 507/512 = 99.0% PASS |
| [3] distinct-B64 | 2040/2048 = 99.6% PASS |
| [4] batched-prefill-B16-T128 | 509/512 = 99.4% PASS |
| [5] qk-backend toggle | sgl-fused 99.6% / separate 99.4% PASS |
| [6] "Paris" probe | contains **"Paris"** PASS |
| [7] batched decode identical | PASS |
| [8] prefix cache | PASS |
| stage-5 graph decode | **2.73 ms/tok** median of 5 (min 2.72 / max 2.73), 366.7 tok/s |

`python -m omoe.gate 128 --negative-control` → **CONTROL PASS** — the gate convicts the
deliberately-broken kernels: top-1 → 19/128 = 14.8%, distinct-B16 12.3%, distinct-B64
14.4%, batched-prefill 12.1% (all REJECTED).

### 1b. Front-matter B16 distinct-decode benchmark (primary metric, all 5 samples) — `runs/…/bench_b16.json`

Exact front-matter command (native flags OFF, `ANE_MLP_BACKEND=flashinfer-swiglu`,
`--repeats 5 --warmup 2 --json`):

| shape | ms/step (median) | min / max | tok/s | distinct | identical_batch | bucket_graphs | this vs r4 tip |
|---|---|---|---|---|---|---|---|
| **B16 64→256** (primary) | **2.6249** | 2.6231 / 2.6274 | 6095.5 | true | false | **0** | 2.6208 → **+0.16%** |
| B16 2048→64 | 3.4418 | 3.3290 / 3.6622 | 4648.7 | true | false | **0** | 3.4326 → +0.27% |

Both reproduce current tip within the 1% guardrail. Primary metric
`qwen3_bf16_c16_graph_decode_ms_per_tok` = **2.6249** (metric_before == metric_after; no
product change). `bucket_graphs=0` for both — the context-bucket graph lever is inactive on
this path (see §4, recipe 6).

**Wall vs GPU-busy at B16** (ledger, full-step vs bare graph-replay) — `runs/…/bench_b16_ledger.log`:

| shape | full-step ms | replay-only ms | host gap ms | host gap % |
|---|---|---|---|---|
| B16 64→256 | 2.623 | 2.617 | 0.005 | 0.2% |
| B16 2048→64 | 3.445 | 3.367 | 0.078 | 2.3% |

The B16 graph-decode step is **GPU-bound** (host gap ≤2.3%): wall ≈ GPU-busy under the
graph. So the altitude for B16 is op-role GPU time, not a wall/GPU launch gap.

### 1c. B=1 TG@4k/8k floor guard (median of 5) — `runs/…/tg_guard_b1.json`

`python -m omoe.bench_pp_tg --arch qwen3 --tg-only --depths 4096,8192 --n-gen 128 --repeats
5 --warmup 2 --engine omoe --no-record --json`:

| depth | ms/step | min / max | tok/s | eff BW | vs tip (ne-p0 / tg-probe) |
|---|---|---|---|---|---|
| 4096 | **2.6876** | 2.6860 / 2.6905 | 372.1 | 3511 GB/s | 2.678 / 2.673 → **+0.36% / +0.54%** |
| 8192 | **2.8274** | 2.8233 / 2.8343 | 353.7 | 3551 GB/s | 2.818 / 2.811 → +0.33% / +0.58% |

Both floor guards within 1% and <0.3 ms of tip. This is a floor guard, not reopened cell-1
optimization.

## 2. Profile at the correct altitude

Followed `omoe-profiling`: wall→GPU first (`omoe.profile`), op-role second
(`omoe.profile_ops`), nsys only for the residual graph-node ambiguity.

### 2.1 Wall vs GPU-busy (`omoe.profile 128`, B=1 eager) — `runs/…/profile_wall.log`

wall 422.11 ms/tok, GPU-busy 14.84 ms, launch overhead 407.28 ms = **96% of wall (GPU
idle)**, ~4661 kernels/token. B=1 **eager** decode is launch-bound — which is exactly why
the product path is a CUDA graph. Under the graph the launch gap collapses (§1b: B16 host
gap ≤2.3%; B=1 graph wall 2.69 ms vs eager sum-of-kernels 14.8 ms), so the remaining story
is GPU-execution op-role time, addressed in §2.2–2.3.

### 2.2 B=1 decode op-roles (`omoe.profile_ops --regime decode`, b200 calibration) — `runs/…/profile_ops/…/decode.json`

GPU-busy 3.102 ms/step (eager graph-body, coverage 84%), grounded on measured peaks HBM
7037 GB/s / bf16 1622 TFLOP/s / ridge 231. **Refreshes the stale tip-20260718 shares and
confirms them unchanged** (GPU-busy 3.121→3.102 ms; every share within ~1pp):

| role | ms/step | share | %peak | headroom | **zero-cost e2e ceiling** (recoverable) | bound |
|---|---|---|---|---|---|---|
| mlp.gate_up | 0.8084 | 26.07% | 63% | 1.6x | **9.64%** | memory |
| mlp.down | 0.5122 | 16.52% | 50% | 2.0x | **8.31%** | memory |
| attn.o_proj | 0.3238 | 10.44% | 33% | 3.0x | **6.98%** | memory |
| attn.core | 0.2997 | 9.66% | 0.9% | 107.4x | 9.58% (phantom — see note) | memory |
| attn.qkv_proj | 0.2933 | 9.46% | 55% | 1.8x | 4.27% | memory |
| lm_head | 0.1268 | 4.09% | 87% | 1.1x | 0.52% | memory (near floor) |
| rmsnorm | 0.2278 | 7.35% | — | — | 7.35% | launch/overhead |
| other | 0.5094 | 16.42% | — | — | 16.42% | launch/overhead |

Decode reads ~all 8.045 GB of weights once per token (gate_up 3586 MB, down 1793 MB, qkv
1133 MB, o 755 MB, lm_head 778 MB across 36 layers) → **memory/weight-streaming-bound**.
attn.core's 107x "headroom" is a **phantom**: at short context KV bytes are tiny, so the
0.30 ms is a fixed-cost/latency-bound SDPA kernel (0.9% of the KV roofline), not
BW-recoverable (profile_ops note; attention-decode-kernel-swap §4).

**The `rmsnorm`(7.35%)+`other`(16.42%) = 23.8% is not decode-idle time** — profile_ops only
labels roles whose eager entry points it patches; in the captured decode graph body
q/k-norm+RoPE, SwiGLU, KV-store, residual-add and sampling do not route through those entry
points and collapse into `other`. That is the one named residual ambiguity, resolved next.

### 2.3 B16 graph-node roles (one nsys capture) — `runs/…/nsys_b16_64x256.nsys-rep`, `runs/…/nsys_decode_roles.txt`

`omoe.profile`/`profile_ops` are B=1-eager and cannot attribute the **B16 graph-decode
graph nodes** nor decompose the 23.8% `other`+`rmsnorm` bucket — the named attribution
ambiguity that authorizes exactly one nsys capture. Captured the primary B16 64→256 shape,
`-t cuda,nvtx --cuda-graph-trace=node` (expands the replayed graph into individual kernels;
256 `cudaGraphLaunch` = ~255 decode steps confirmed via `cuda_api_sum`). Kernels bucketed
to Phase-2 roles by the committed read-only summarizer `scratch/nsys_decode_roles.py`
(share = kernel time / decode-kernel sum; the single prefill pass is separated by its
low-instance 2-CTA tiles):

| Phase-2 role | kernel (sm_100 tip) | inst/capture | share of decode | ms/step |
|---|---|---|---|---|
| GEMM gate_up (192x16 tile) | `nvjet_sm100_tst_192x16…TNT` | 9288 (36×258) | **22.0%** | 0.648 |
| GEMM qkv+o (split-K) | `nvjet…64x16…splitK_TNT` + `cublasLt::splitKreduce` | 18576+18576 | **29.6%** | 0.869 |
| GEMM down (64x16 tile) | `nvjet_sm100_tst_64x16…TNT` | 9288 | **9.3%** | 0.273 |
| lm_head | `nvjet_sm100_tst_384x16…TNT` (1/step) | 262 | **4.5%** | 0.131 |
| **add-RMSNorm** (both residual sites) | flashinfer `FusedAddRMSNormKernel` (2/layer) | 18576 | **10.0%** | 0.293 |
| attn.core | cuDNN `native_sdpa_sm100_flash_fprop` | 9288 | **9.3%** | 0.275 |
| **SwiGLU** | flashinfer `act_and_mul<silu>` | 9432 | **5.8%** | 0.170 |
| **q/k-norm + RoPE** | trt-llm `fusedQKNormRopeKernel` | 9288 | **4.0%** | 0.117 |
| **KV-store** | aten `index_copy` (`index_elementwise`) | 9288 | **4.0%** | 0.118 |
| bookkeeping (pos/mask/cat) | aten elementwise + `CatArrayBatchedCopy` | ~2400 | **1.0%** | 0.030 |
| **greedy sampling** | aten `ArgMaxOps reduce` (1/step) | 256 | **0.4%** | 0.011 |
| final RMSNorm (pre-lm_head) | flashinfer `RMSNormKernel` (1/step) | 262 | **0.1%** | 0.003 |
| **embedding gather** | aten `vectorized_gather` (1/step) | 262 | **0.1%** | 0.002 |

Decode sum-of-kernels = 2.939 ms/step (naive, no overlap; the warm-graph wall pipelines to
2.617 ms — §1b). **The B16 decomposition is consistent with B=1**: aggregate decode GEMM
65.3% (B16) vs projection+lm_head 66.6% (B=1); attn.core 9.3% vs 9.66%; and the B=1
`other`+`rmsnorm` (23.8%) resolves into **add-RMSNorm 10.0% + SwiGLU 5.8% + qk-norm/RoPE
4.0% + KV-store 4.0% + bookkeeping 1.0% + sampling 0.4% + final-norm 0.1% + embed 0.1%**.
Decode is weight-streaming-bound, so per-role shares are batch-invariant (B16 step 2.62 ms ≈
B=1 step 2.73 ms). Note: at B16 the GEMM tiles do not map 1:1 to projections (qkv+o share the
split-K bucket); the authoritative per-projection split with rooflines is the B=1 table (§2.2).

### Complete Phase-2 decode operator table (all required roles; call site + editable seam + native reach)

| Phase-2 role | tensor shape /layer (B=16) | nodes/step | GPU share (B=1 / B16) | roofline class · zero-cost ceiling | current impl (near B200 floor?) | editable seam (no `omoe/model.py` edit) | native impl? reached? |
|---|---|---|---|---|---|---|---|
| embedding | gather [16,2560] from [151936,2560] | 1 | —/0.1% | launch/mem, ~0 | aten index_gather | none clean | no / n/a |
| qkv proj | [16,2560]×[2560,6144] | 36 | 9.5%/(in 29.6%) | memory · 4.27% | cuBLAS bf16 (55% peak) | `ANE_B1_FP8_DG_ROLES` (fp8, B=1) | no / — |
| q/k-norm+RoPE+KV write | q[16,32,128] k/v[16,8,128] | 36 | (in other)/4.0%+4.0% | launch/mem · ~0 under graph | trt-llm fusedQKNormRope + aten index_copy | `sgl_jit_qk_fuse`; `OMOE_QKNORM/ROPE_STORE/KVSTORE_NATIVE` | **yes / NO decode (0 calls, prefill-only)** |
| decode attention | q[16,32,128]·KV[16,ctx,8,128] | 36 | 9.66%/9.3% | memory(phantom) · 9.58%* | cuDNN flash SDPA (fat, latency-bound short-ctx) | attn backend env | partial (ops/attention selftest) / — |
| o proj | [16,4096]×[4096,2560] | 36 | 10.4%/(in 29.6%) | memory · 6.98% | cuBLAS bf16 (33% peak) | decode GEMM backend | no / — |
| add-RMSNorm ×2 (input + post-attn residual) | [16,2560] | 72 | 7.35%(rmsnorm)/10.0% | launch/mem · ~0 under graph | flashinfer FusedAddRMSNorm | `ANE_BP_SGL_ADD_NORM`; `OMOE_RMSNORM_NATIVE_A/B` | **yes / NO decode (0 calls, prefill-only)** |
| gate_up | [16,2560]×[2560,19456] | 36 | 26.07%/22.0% | memory · **9.64%** | cuBLAS bf16 (63% peak) | `ANE_MLP_BACKEND`, fp8_dg roles | no / — |
| SwiGLU | [16,19456]→[16,9728] | 36 | (in other)/5.8% | launch/mem · ~0 under graph | flashinfer silu_and_mul | `ANE_MLP_BACKEND` (native-swiglu) | **yes / YES decode (144 calls)** |
| down | [16,9728]×[9728,2560] | 36 | 16.52%/9.3% | memory · **8.31%** | cuBLAS bf16 (50% peak) | decode GEMM backend | no / — |
| lm_head | [16,2560]×[2560,151936] | 1 | 4.09%/4.5% | memory · 0.52% (near floor) | cuBLAS bf16 (87% peak) | selective-lm-head-fp8 (B=1) | no / — |
| greedy sampling / device feedback | argmax [16,151936]→[16] | 1 | (in other)/0.4% | launch, ~0 | aten argmax | none clean | no / n/a |

\* attn.core ceiling is a phantom at the measured short/tight context — see §2.2 note and §4 recipe 5.

## 3. Dependency and native-closure accounting

`python -m omoe.tools.closure_inventory` (clean-child sys.modules + /proc/self/maps + CUDA
profiler over boot+serve+decode+prefill) — `runs/…/closure-inventory.{json,md}`.
Reproduced: **78 dists, 8.7661 GiB non-weight** (9,412,547,029 B); weight bytes 8,044,982,000
(7.492 GiB, reported separately). Runtime probe available.

**Installed vs reached by class** (the build/startup/steady split):

| class | dists | bytes | MiB | reached during… |
|---|---:|---:|---:|---|
| build-only | 5 | 382,594,505 | 364.9 | build only (never at runtime) |
| startup-only | 31 | 2,007,415,104 | 1914.4 | import/startup, not steady decode |
| steady-state | 27 | 6,968,465,187 | 6645.6 | **the decode hot path** |
| unreached | 15 | 54,072,233 | 51.6 | never |
| absent-optional | 1 | 0 | 0.0 | — |

**Installed vs reached by dependency group:**

| group | installed MiB | dists | steady / startup / build / unreached (MiB) |
|---|---:|---:|---|
| CUDA runtime libs (cublas/cudnn/cufft/cusolver/cusparse/nccl/cutlass-dsl/nvrtc/nvjitlink…) | 3135.6 | 25 | 3120.0 / 13.9 / 0.0 / 1.7 |
| FlashInfer (cubin + python) | 1844.8 | 3 | 0.0 / **1844.8** / 0.0 / 0.0 |
| SGLang / sgl-kernel / tvm-ffi | 1768.0 | 3 | 1731.5 / 8.4 / 0.0 / 28.1 |
| PyTorch | 1084.2 | 1 | 1084.2 / 0.0 / 0.0 / 0.0 |
| Triton | 638.1 | 1 | 638.1 / 0.0 / 0.0 / 0.0 |
| CUDA JIT/toolchain (nvvm/nvcc/tileiras/ninja/cuda-toolkit) | 364.9 | 6 | 0.0 / 0.0 / **364.9** / 0.0 |
| other | 141.0 | 40 | 71.9 / 47.4 / 0.0 / 21.8 |
| merged native op libs (`native/**/*.so`) | **0.29** | 6 | 0.29 (only swiglu reached) / — / — / — |

- **Bytes already removable because Phase-1 AOT preconditions hold** = the runtime-JIT
  toolchain named by the closure recipe: **373.2 MiB installed** (nvvm 140.1 + nvcc 134.1 +
  tileiras 90.4 [build] + tvm-ffi 8.4 [startup] + ninja 0.4) **+ 1.9 MiB c16 JIT cache**.
  `nvrtc` 217.5 + `nvjitlink` 94.3 stay mapped in steady-state decode and are **honestly
  excluded** (not recoverable). This 373.2 MiB is the exact before/after rootfs delta a
  Phase-1 consumer (AOT-compile the four SGL JIT ops) would unlock — a **projected removal,
  not a claimed floor exit**, and it is a Phase-1 (`path_bringup`) item, not this Phase-2 task.
- **Bytes still required by each missing Phase-2 decode role** = the entire 6645.6 MiB
  steady-state group: GEMMs → cuBLAS(Lt) + torch; attn.core → cuDNN flash; add-RMSNorm /
  SwiGLU / final-norm → flashinfer + sgl-kernel; q/k-norm+RoPE → trt-llm (sgl-kernel);
  KV-store / sampling / embed → torch aten. None is removable in Phase-2 without a native,
  oracle-passing reimplementation of that role (the Phase-2 exit criteria), and only
  native-SwiGLU is reached today.
- **Startup-only vs steady-state**: FlashInfer's 1844.8 MiB (cubins) is startup-only (loaded
  then unmapped); the 6645.6 MiB steady-state set is what the decode step actually binds.

**Native-fragment reachability** (`native_fragment --reachability`, all native flags ON) —
`runs/…/reachability.json`. Confirms the current decode call matrix, **unchanged vs r4**;
fail-closed by positive counts (a `NativeUnavailable` would FAIL, not be silently counted):

| native op | graph-decode calls | prefill-seam calls | on the decode metric? |
|---|---:|---:|---|
| **swiglu** | **144** | 0 | **YES** |
| qknorm | 0 | 144 | no (prefill-only) |
| rope_store | 0 | 144 | no (prefill-only) |
| kvstore | 0 | 144 | no (prefill-only) |
| rmsnorm_a / rmsnorm_b (add-RMSNorm) | 0 | 288 / 288 | no (prefill-only) |

An enabled flag is **not** a native call: 5 of 6 merged native ops have **zero** decode
calls; only native-SwiGLU reaches decode. A flag-only path must not be ranked (recipe 2).

## 4. Historical-precondition decisions (which still hold)

All remain valid on current tip; **no measured current-tip condition flipped**, so no closed
lever is reopened (and the budget forbids retrying the last three regardless):

1. **qk-norm+RoPE *decode* fuse ≈ 0% ceiling** — HOLDS. Reachability (§3) still shows
   qknorm/rope_store = 0 decode calls; the fuse cannot touch the graph-decode metric.
2. **Prefill qk-norm+RoPE AOT fuse = STOP (+8.16%)** — HOLDS unchanged (the JIT-fused tip
   library is faster; native add-RMSNorm bundle caps it ≈+3% even at kernel parity).
3. **W8/W4 weight-only decode = STOP** — HOLDS. W4 fails the gate (121/128 = 94.5%); W8 is
   gate-green but the dequant-GEMV is 2.2–3.6 TB/s vs cuBLAS 5–6 TB/s → +0.016 ms/step. My
   fresh §2.2 numbers reconfirm cuBLAS bf16 GEMV is already 55–87% of HBM peak on the
   large roles, so the byte-save cannot convert to time for the numerically-safe bitwidth.
4. **decode-m1-gemv ANTI** — HOLDS. §2.2/§2.3 confirm decode is weight-streaming-bound and
   the projections are already 33–87% of the memory roofline under the graph.
5. **attention-decode-kernel-swap ANTI** — HOLDS. attn.core is short-context latency-bound
   (0.9% of KV roofline, 107x phantom headroom); no paged-KV / long-ctx / non-graph
   precondition flipped.

## 5. Follow-on decision — ranked ≤3 seams, **nominate NONE** (closure argument)

Ranked by `fresh zero-cost e2e ceiling × guard-clean reachability × dependency bytes`:

| rank | seam | fresh ceiling (of B16 wall 2.6249 ms) | exact seam? | falsified by unchanged STOP? | qualifies? |
|---|---|---|---|---|---|
| 1 | mlp.gate_up GEMM | 9.64% (B=1 roofline) | backend env, no model edit | **YES** — decode-m1-gemv ANTI + tg-weight-only STOP + gemm-headroom STOP | **NO** (fails test 3) |
| 2 | mlp.down GEMM | 8.31% | backend env | **YES** — same three | **NO** (fails test 3) |
| 3 | attn.o_proj GEMM | 6.98% | backend env | **YES** — same three | **NO** (fails test 3) |
| — | attn.core (context bucket) | ~0% on the measured metric | serve-layer (product path) | precondition unmet (below) | **NO** |
| — | runtime-JIT toolchain dep | 373.2 MiB (Phase-1, not a decode role) | Phase-1 AOT | n/a — no owner SLA | **NO** |

The nomination test requires **all four** of: (1) fresh ceiling ≥5% of the B16 wall; (2) an
exact backend/native/vendor seam without editing `omoe/model.py` or any judge; (3) no
unchanged historical STOP falsifies the same mechanism; (4) stays Phase `tpot`/BF16/
default-OFF until gated. **Every ≥5% role fails test 3**: the only roles with a ≥5%
recoverable ceiling are the weight-streaming projection GEMMs (gate_up/down/o_proj), and
every gate-safe mechanism to close that roofline gap on a batch-1/16 CUDA-graph decode path
is already a measured STOP — a faster isolated GEMV does not compose to e2e (decode-m1-gemv),
lower-bitwidth weight-only either fails the gate (W4) or is BW-starved (W8), and cuBLAS bf16
is already near the roofline. The non-GEMM roles that are *not* falsified (add-RMSNorm 10%,
SwiGLU 5.8%, qk-norm/RoPE 4%, KV-store 4%) are launch-bound elementwise ops that are
**already fused and already inside the CUDA graph**, so their recoverable ceiling under the
graph is ~0 (the win would be GPU-exec/traffic, and their inter-op traffic ≈ hidden-state
82 KB/layer vs ≥200 MB/layer weight reads → <2%); a native decode prelude that re-homed
them is the *reopen trigger* for recipe 2, not a present ≥5% seam, and only native-SwiGLU is
even reachable today.

**Closure argument (cell stays OPEN; park this measurement, do not implement).** The
Phase-2 native decode operator table is now complete and current on tip: decode is
65% weight-streaming GEMM + 10% add-RMSNorm + 9% latency-bound attention + ~20%
already-fused/graphed elementwise, all near their measured B200 floors under the graph, and
the only headroom lives behind an unchanged STOP. GEMM or decode-attention implementation
does **not** clear the objective-authorized precondition (a fresh, guard-clean ≥5% seam), so
neither may enter native-fuse scope now.

**Reopen triggers** (any one flips a specific lever back to ELIGIBLE):
- a **BW-bound Marlin-class M=1/16 W4/W8A16 GEMV** reaching ~HBM peak at ¼–½ bytes → the
  gate-green W8 (98.4%) would clear ≥5% on gate_up/down (reopens decode-m1-gemv / weight-only);
- a tip change that routes native qk-norm/RoPE/KV/add-RMSNorm into the **decode** graph (a
  native decode prelude) → their decode ceiling becomes non-zero (reopens recipe 2);
- **paged KV, long context, or batch ≫16** moving attention onto the critical path (KV bytes
  scale batch×context) → reopens attention-decode-kernel-swap / context-bucket;
- the campaign **retargets the primary metric to a fixed-max_len serving wall** (not the
  tightly-sized `bench_distinct_decode`, where max_len = input+output+8 ≈ live context) →
  decode-attention-context-bucket-graph's precondition (live ctx ≪ max_len) becomes true and
  it is the pre-existing WIN lever to evaluate;
- an **owner-stated dependency SLA** on rootfs bytes → the 373.2 MiB runtime-JIT toolchain
  removal (Phase-1 AOT) becomes an authorized consumer.

## 6. Recipe outcomes (every TASK `recipe_id` classified exactly once)

- **closure-inventory-reachability-probe = HELD** — governs dependency byte accounting; I
  reused its exporter-closure resolver + clean-child reachability and reproduced the
  build/startup/steady split and the 373.2 MiB + 1.9 MiB seam. It *names* the seam; removal
  is a later phase — honored (no removal claimed).
- **native-fragment-reachability-gates-fuse = HELD** — forbids ranking a flag-only path.
  Reachability by **count** (swiglu 144 decode; other five 0) held exactly; I ranked no
  seam on flag state, and the qk-norm/RoPE decode-fuse stays ~0% ceiling.
- **decode-m1-gemv-vs-e2e-hbm = HELD** — required an e2e byte/share argument, not isolated
  GEMV speed. The fresh attribution confirms decode is HBM/weight-streaming-bound (65% GEMM,
  33–87% of roofline under the graph), so a faster isolated GEMV would not compose to e2e; I
  used the shares as a filter and dispatched no GEMV arm.
- **decode-gemm-flashinfer-tail = NOT_APPLICABLE** — a CONDITIONAL FlashInfer decode-GEMM
  role map validated on qwen3.5-2b / sm_120 with `flashinfer-down` failing top-1; default
  stays torch. This is a measurement-only task (0 candidates), no same-session e2e was run,
  and no fresh precondition established a winning role map on qwen3-4b/B200 — so it is not
  applicable here (its governing razor for these GEMMs is decode-m1-gemv, above).
- **attention-decode-kernel-swap = HELD** (ANTI) — the KV-vs-weights arithmetic held: at the
  measured short/tight context attn.core is 0.9% of the KV roofline (latency-bound, 107x
  phantom headroom, ~9% share) and the fast decode kernels remain graph-capture-incompatible;
  no paged-KV/long-ctx/non-graph precondition flipped, so no swap was dispatched.
- **decode-attention-context-bucket-graph = NOT_APPLICABLE** — a distinct whole-graph/context
  WIN lever (not a kernel swap). Its precondition *live context ≪ max_len* is **not met by
  the configured metric**: `bench_distinct_decode` sizes max_len = input+output+8 ≈ live
  context (`bucket_graphs=0`), so on the fixed B16 graph-decode wall its ceiling is ~0. It
  becomes applicable only if the campaign retargets to a fixed-max_len serving metric
  (recorded as a §5 reopen trigger); not implemented (no product change).

## 7. Delivery boundary + variant

- **Worker-owned commit**: one additive, read-only evidence helper
  `scratch/nsys_decode_roles.py` (a direct child of `.task-base`). It parses an
  already-captured nsys `cuda_gpu_kern_sum` CSV into Phase-2 decode roles so the B16
  graph-node table (§2.3) can be built — the existing profilers are B=1-eager and cannot
  emit it. It dispatches nothing, launches no kernel, imports no engine code, and changes no
  default path; its module docstring carries the `VERDICT` (measurement-only). No other
  source/oracle/gate/harness/benchmark/model/backend/native/vendor file changed.
- **Untracked (orchestrator-owned)**: this `RESULT.md` (git-ignored via `/RESULT.md`) and all
  `runs/qwen3-b200-native-decode-floor-attribution/**` evidence are present but untracked; no
  `git add -f`.
- **GPU lease** `CUDA_VISIBLE_DEVICES=3` honored throughout; no foreign process ever entered
  GPU3. Vendor env unchanged (no pip install/upgrade). No phase advance; cell stays OPEN.

TASK-DONE qwen3-b200-native-decode-floor-attribution
