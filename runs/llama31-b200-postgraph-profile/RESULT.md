---
slug: llama31-b200-postgraph-profile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: tg4k_graph_tip_ms_per_token
metric_before: 4.743682671687566
metric_after: 4.401755422804854
metric_direction: lower
metric_level: L3
cell: 1
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: post-graph residual profile and fresh SGLang anchor
---

# RESULT — Post-graph Llama TPOT profile and same-day SGLang anchor

## Verdict

**STOP — measurement task complete; no optimization candidate was attempted and
the default path is unchanged.** The fresh graph-tip wall is 4.402 ms/token at
TG4k and 4.506 ms/token at TG8k. Same-GPU SGLang 0.5.15 is 4.385 and 4.490
ms/token: omoe trails by only 0.016 ms/token at each depth, well inside the
declared 0.3 ms noise allowance.

**NEXT ELIGIBLE: RoPE/KV-store**

The exact reusable seam—not the broad heuristic role—is 320 PyTorch kernels per
token for Q/K RoPE plus K/V `index_copy_`. It costs **0.652 ms/token at 4k** and
**0.656 ms/token at 8k**. The pinned SGLang 0.5.15 source already exposes
`sglang.jit_kernel.rope.apply_rope_inplace_with_kvcache`, which performs Q/K
RoPE and K/V cache store in one kernel per layer. The replacement may cost at
most 0.432/0.431 ms/token and still recover the required 5% of clean wall, so
this is a plausible executable candidate rather than a zero-cost ceiling.

This report does not call the whole engine decision parity because the measured
fusion seam remains eligible. It does not claim the front-matter
4.744 -> 4.402 record change as a candidate speedup: those are the archived
accepted graph-WIN value and a later unpaired same-path measurement.

## Five-step decision record

### 1. Memory

Read `PHILOSOPHY.md`, `AGENTS.md`, `TASK.md`, `EXPERIENCE.md`,
`recipes/INDEX.md`, the `omoe-profiling` and `nsys-omoe` skills, the pinned
vendor report at `runs/llama31-8b-b200/vendor-env.md`, and
`docs/library-source-fusion.md` before measurement.

Recipe conclusions:

- `attention-decode-kernel-swap` — the short-context criticality precondition
  partly flips at 8k: SDPA grows from 0.239 to 0.353 ms/token. It is still only
  4.95%/7.22% of instrumented wall, would need an implausibly large fraction of
  its own 4k cost to clear 5% e2e, and the static-graph `kv_len` capturability
  wall remains. **ANTI still holds.**
- `residual-add-norm-fusion` — norm is 0.159/0.161 ms/token and the largest
  residual-add symbol is 0.135/0.134. Their zero-cost sum is not a plausible
  recovery; the recipe's post-graph result was only about 0.16 ms. **Its
  worthwhile precondition does not hold.**
- `qk-norm-rope-fusion-under-graph` — Llama has no Q/K RMSNorm, so that exact
  fusion does not apply. Its warning does transfer: graph replay removes host
  launch residence, not the execution of hundreds of tiny kernels. Here the
  native RoPE plus store chain itself is 0.65 ms/token, so the precondition
  flips for **RoPE+store**, not Q/K norm.
- `projection-weight-fusion` — already present as `qkv_w` and `gate_up_w`.
  GEMM remains 2.79 ms/token, but there is no measured alternative with
  recoverable headroom; rewriting the already-fused projections is not
  justified. **Held as already applied.**
- `kv-write-fusion-combined-buffer` — separate K/V writes and adjacent K/V in
  packed QKV are present. The recipe's store-only saving is too small alone,
  but its mechanism strengthens the source-available RoPE+store candidate.

No new recipe is drafted: this run revalidates the existing post-graph fusion
lesson and identifies a model-family port of an already-known API.

### 2. Evidence

The clean graph path is GPU-execution dominated: node traces show 4.362/4.481
ms/token of kernels, 0.009/0.009 ms/token of device memcpy, and 90.7%/91.9%
summed GPU-active share at 4k/8k. Each token submits one graph and executes 879
device kernels; 878 kernels are graph nodes. GEMM is the largest broad role but
is flat with context and already uses fused projection weights. SDPA explains
almost all 4k->8k growth. RoPE/KV-store is context-flat and source-fusible.

### 3. Hypothesis

If the residual is primarily unavoidable GEMM plus graph-contained execution,
then a same-day SGLang anchor should no longer show the provisional 5.7%/8.4%
gap, and only a role with both measured execution cost and an existing
lower-work implementation should be nominated.

Falsifiers were a fresh SGLang gap of at least 5%, no plausible role capable of
recovering 5%, foreign work on the leased GPU, unstable clean-wall samples, or
a red unchanged-tip gate.

### 4. Try

This task authorized **zero optimization candidates**. The only new code is a
focused measurement driver, an exclusivity wrapper, and a deterministic SQLite
trace reducer under `runs/profile/llama31-b200-postgraph-profile/`. No model,
engine, harness, oracle, gate, benchmark, dependency, or default was edited.

The retained driver calls public `Llama.forward_fast`, asserts
`ANE_LLAMA_DECODE` is absent, finishes prefill/lazy graph capture and 64 trace
warm replays before `cudaProfilerStart()`, resets the graph/cache cursor to the
requested depth, and keeps setup outside steady-state timing.

### 5. Judge

- Both clean-wall shapes meet the sample contract: seven 64-step blocks, every
  sample retained, and span <=0.3 ms.
- Both corrected node traces contain 16 post-warmup steps after 64 graph
  replays, preserve `.nsys-rep`, SQLite, and `nsys stats`, and passed the GPU
  ownership monitor.
- Both SGLang anchors ran sequentially after omoe capture processes exited and
  retain their complete logs plus `RESULT_JSON`.
- `python -m omoe.gate_llama 128`: **GATE PASS**, 126/128 = 98.4%; B=4 64/64,
  prefix reuse identical, Paris probe PASS.
- `python -m omoe.gate_llama 128 --negative-control`: **CONTROL PASS**; the
  broken path was rejected at 114/128 (B=1) and 59/64 (B=4).
- `python -m omoe.smoke`: **SMOKE PASS** before measurement, after scratch-code
  edits, and in the final report state.

Decision: STOP this measurement run and budget the one reuse-first port below.

## Environment and exclusivity

All accepted evidence used conda environment `sglang`, Python 3.12.13,
PyTorch 2.11.0+cu130, CUDA 13.0, BF16, SGLang 0.5.15, FlashInfer 0.6.12, and
NVIDIA B200 sm_100. No package was installed or changed. The model was the
pinned local path:

`$HOME/ane-data/models/Llama-3.1-8B-Instruct`

Every accepted wall, trace, anchor, gate, and control run used physical GPU 1,
UUID `sha256:2e6b38ab064dc71498f6c23737ea4783d292d59f717055f015b6ac4b643945b0`. All seven exclusivity records
show empty pre/post compute-app lists, zero foreign-PID events, matching UUIDs,
and child return code zero. Peak observed memory was 25,010 MiB for clean omoe
wall, 25,022/26,918 MiB for the traces, 154,164/154,156 MiB for SGLang, and
23,596/23,506 MiB for gate/control. Work on other physical GPUs was excluded
from the ownership decision as specified.

## Clean graph-tip wall

Setup, capture, and replay warmup are excluded from every sample.

| depth | archived accepted graph WIN | fresh median | min | max | span | noise result |
|---|---:|---:|---:|---:|---:|---|
| TG4k | 4.743683 | **4.401755** | 4.393735 | 4.415013 | 0.021278 | PASS (<=0.3 ms and <=0.5%) |
| TG8k | 4.899582 | **4.506246** | 4.498255 | 4.674576 | 0.176320 | PASS (<=0.3 ms) |

Raw 4k samples, ms/token:

`[4.401755423, 4.407008280, 4.393734953, 4.396939625, 4.415013078, 4.413778001, 4.399114157]`

Raw 8k samples, ms/token:

`[4.504749344, 4.504361157, 4.498255345, 4.507471125, 4.513122187, 4.674575797, 4.506246469]`

| depth | prefill setup | capture + first replay | 3 extra warm replays | total setup |
|---|---:|---:|---:|---:|
| 4k | 2084.987 ms | 722.579 ms | 13.326 ms | 2820.893 ms |
| 8k | 1249.476 ms | 503.607 ms | 13.568 ms | 1766.651 ms |

The accepted graph-WIN PP guardrails were inherited, not rerun: PP4k median
62.697947 ms and PP8k median 129.579271 ms. Their archived seven-sample spans
were 3.071 and 2.986 ms, respectively; this decode-only measurement makes no
new PP regression claim.

## Nsight Systems timeline

Node tracing adds 0.415 ms/token at 4k and 0.382 ms/token at 8k relative to the
clean medians. Therefore the clean wall is the headline metric; role percentages
below use each trace's own instrumented wall.

| metric, per token | 4k | 8k |
|---|---:|---:|
| instrumented wall | 4.817205 ms | 4.888203 ms |
| summed GPU kernels | 4.361925 ms | 4.480934 ms |
| summed GPU memcpy | 0.009456 ms | 0.009260 ms |
| summed GPU-active | 4.371381 ms (90.75%) | 4.490194 ms (91.86%) |
| wall minus summed active | 0.445824 ms | 0.398009 ms |
| internal device-envelope gaps | 0.351958 ms | 0.302574 ms |
| CUDA streams observed | 2 | 2 |
| `cudaGraphLaunch` | 1/token | 1/token |
| device kernels | 879/token | 879/token |
| graph-node kernels | 878/token, 4.321313 ms | 878/token, 4.439930 ms |
| outside-graph kernels | 1/token, 0.040612 ms | 1/token, 0.041004 ms |

The only outside-graph kernel is token argmax. All GPU memcpys are also outside
the graph: 2 H2D/token (0.003656/0.003608 ms), 1 D2H/token
(0.004512/0.004386 ms), and 1 D2D/token (0.001288/0.001266 ms). The two streams
do not expose useful overlap headroom. CUDA API residence is not additive to
GPU work: stream synchronization (4.220/4.346 ms/token) mostly waits for graph
completion; graph launch itself occupies 0.266/0.218 ms/token of traced host
runtime.

### Ranked residual roles and 4k->8k growth

The ceiling is deliberately the impossible zero-cost ceiling. Eligibility in
the last column instead asks whether an executable implementation can recover
at least 0.220 ms at 4k or 0.225 ms at 8k (5% of clean wall).

| rank | role | 4k ms (% trace wall) | 8k ms (% trace wall) | growth | decision |
|---:|---|---:|---:|---:|---|
| 1 | GEMM | 2.797541 (58.07%) | 2.794022 (57.16%) | -0.003519 (-0.13%) | Zero-cost ceiling is large, but projections are already fused and no implementation headroom is demonstrated; not eligible. |
| 2 | RoPE/mask/pointwise | 0.696385 (14.46%) | 0.697101 (14.26%) | +0.000716 (+0.10%) | Broad bucket is not actionable; its exact RoPE subset joins K/V store below. |
| 3 | K/V index/copy | 0.272740 (5.66%) | 0.278042 (5.69%) | +0.005302 (+1.94%) | Store alone is marginal; RoPE+store is eligible. |
| 4 | SDPA | 0.238524 (4.95%) | 0.352870 (7.22%) | +0.114346 (+47.94%) | Depth-sensitive, but 4k ceiling barely reaches the bar and reusable swaps remain graph-blocked; not eligible. |
| 5 | lm_head + argmax | 0.197788 (4.11%) | 0.197978 (4.05%) | +0.000190 (+0.10%) | Zero-cost ceiling below bar; not eligible. |
| 6 | norm | 0.158948 (3.30%) | 0.160922 (3.29%) | +0.001974 (+1.24%) | Zero-cost ceiling below bar; not eligible. |

The reducer classifies demangled symbols conservatively; for example, the
rotate-half `CatArrayBatchedCopy` lands in the broad copy role. Source inspection
and exact-symbol aggregation isolate the executable recommendation:

| exact operation | calls/token | 4k ms | 8k ms |
|---|---:|---:|---:|
| Q/K BF16 RoPE multiply (`MulFunctor<float>`) | 128 | 0.284320 | 0.280996 |
| rotate-half concatenate (`CatArrayBatchedCopy`) | 64 | 0.123330 | 0.123146 |
| rotate-half negate | 64 | 0.109176 | 0.111962 |
| K/V `index_copy_` store | 64 | 0.135438 | 0.140176 |
| **RoPE + K/V-store seam** | **320** | **0.652263** | **0.656279** |

### Top 10 demangled kernel symbols

The same ten symbols occupy both top-ten sets; SDPA moves from rank 6 at 4k to
rank 4 at 8k. Full unabridged demangled names are retained in each analysis
JSON and `nsys stats` CSV.

| 4k rank | demangled symbol (identifying form) | calls/token | 4k ms (% wall) | 8k ms (% wall) |
|---:|---|---:|---:|---:|
| 1 | `nvjet_sm100_tst_128x8_64x12_2x1_v_bz_splitK_TNT` | 32 | 1.221098 (25.35%) | 1.228588 (25.13%) |
| 2 | `nvjet_sm100_tst_64x8_64x16_4x1_v_bz_splitK_TNT` | 64 | 0.934757 (19.40%) | 0.926917 (18.96%) |
| 3 | `nvjet_sm100_tst_64x8_64x16_4x1_v_bz_TNT` | 32 | 0.357381 (7.42%) | 0.354502 (7.25%) |
| 4 | `at::native::elementwise_kernel<...MulFunctor<float>...>` | 128 | 0.284320 (5.90%) | 0.280996 (5.75%) |
| 5 | `cublasLt::splitKreduce_kernel<...bf16...>` | 96 | 0.284306 (5.90%) | 0.284015 (5.81%) |
| 6 | `cudnn_generated_fort_native_sdpa_sm100_flash_fprop...` | 32 | 0.238524 (4.95%) | 0.352870 (7.22%) |
| 7 | `flashinfer...RMSNormKernel...bf16...` | 65 | 0.158948 (3.30%) | 0.160922 (3.29%) |
| 8 | `nvjet_sm100_tst_128x8_64x12_2x1_v_bz_TNT` | 1 | 0.157176 (3.26%) | 0.156974 (3.21%) |
| 9 | `at::native::index_elementwise_kernel<...index_copy_kernel_impl...>` | 64 | 0.135438 (2.81%) | 0.140176 (2.87%) |
| 10 | `at::native::vectorized_elementwise_kernel<...CUDAFunctor_add...>` | 128 | 0.134666 (2.80%) | 0.133936 (2.74%) |

NCU was not run. The large GEMM numbers are raw occupancy, not demonstrated
recoverable share: QKV and gate/up projection fusion is already present, the
GEMM role is flat with context, and the whole-engine same-day anchor is within
noise. The nominated multi-op fusion is already decided at the timeline/source
level. Any future attempt to tune an nvjet family must first be a separately
budgeted NCU task with an implementation-level headroom hypothesis.

## Same-day SGLang anchors

SGLang ran after both omoe capture processes exited, sequentially on the same
physical GPU and model path. `bfloat16` was accepted by the installed CLI.

| depth | omoe graph-tip median | SGLang 0.5.15 `RESULT_JSON` | omoe - SGLang | comparison |
|---|---:|---:|---:|---|
| 4k + 64 output | 4.401755 ms/token | 4.385269 ms/token | +0.016487 ms (+0.376%) | within 0.3 ms noise |
| 8k + 64 output | 4.506246 ms/token | 4.489926 ms/token | +0.016320 ms (+0.363%) | within 0.3 ms noise |

The logs also report SGLang prefill latency of 45.941977 ms at 4k and
96.800862 ms at 8k. Those are retained outputs, not this task's PP guardrail.

## Separately budgeted recommendation

Proposed task: `llama31-b200-rope-kvstore-port`.

- Target: B=1 BF16 graph TG4k and TG8k on the same Llama/B200 workload.
- Reuse first: wire pinned
  `sglang.jit_kernel.rope.apply_rope_inplace_with_kvcache` into
  `Llama.forward_static`; do not write a custom kernel unless the stock JIT API
  proves incompatible. Build an exact Llama-3 float32 cos/sin cache and retain
  the current path as a named variant/kill switch.
- Headroom citation: 320 kernels and 0.652263/0.656279 ms/token measured for the
  replaceable chain. A fused implementation <=0.432175/0.430967 ms/token clears
  the 5% clean-wall bar.
- Budget: one exclusive-GPU session, <=90 minutes, **one candidate**. Require
  smoke before/after, graph capture, paired seven-by-64-step A/B at both depths,
  `omoe.gate_llama 128`, and negative control. STOP if correctness/capture fails
  or paired recovery is <0.220088/<0.225312 ms/token at 4k/8k.

## Reproduction

All commands ran from this worktree after `conda activate sglang`:

```bash
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=$HOME/ane-llama31-b200-postgraph-profile
export ANE_MODEL_DIR=$HOME/ane-data/models/Llama-3.1-8B-Instruct
export TMPDIR=$HOME/ane-data/tmp
unset ANE_LLAMA_DECODE
PY=$HOME/miniconda3/envs/sglang/bin/python
OUT=runs/profile/llama31-b200-postgraph-profile

python -m omoe.smoke

$PY "$OUT/run_exclusive.py" --physical-index 1 \
  --evidence "$OUT/wall-exclusivity.json" --log "$OUT/wall.log" -- \
  python "$OUT/trace_llama_decode.py" --mode timing \
  --depth 4096,8192 --decode-steps 64 --warm-replays 4 --repeats 7 \
  --json-out "$OUT/wall.json"

for DEPTH in 4096 8192; do
  LABEL=tg$((DEPTH / 1024))k
  $PY "$OUT/run_exclusive.py" --physical-index 1 \
    --evidence "$OUT/${LABEL}-exclusivity.json" \
    --log "$OUT/${LABEL}-profile.log" -- \
    nsys profile -o "$OUT/$LABEL" --force-overwrite=true \
    --trace=cuda,nvtx,osrt --sample=none --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    $PY "$OUT/trace_llama_decode.py" --mode trace --depth "$DEPTH" \
    --trace-steps 16 --warm-replays 64 \
    --json-out "$OUT/${LABEL}-meta.json"

  nsys export --type=sqlite --force-overwrite=true \
    --output="$OUT/${LABEL}.sqlite" "$OUT/${LABEL}.nsys-rep"
  nsys stats \
    --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_sum,osrt_sum \
    --format csv --output "$OUT/$LABEL" --force-overwrite true \
    --filter-nvtx steady_decode "$OUT/${LABEL}.sqlite"
  python "$OUT/analyze_trace.py" --sqlite "$OUT/${LABEL}.sqlite" \
    --trace-meta "$OUT/${LABEL}-meta.json" \
    --out "$OUT/${LABEL}-analysis.json"
done

$PY "$OUT/run_exclusive.py" --physical-index 1 \
  --evidence "$OUT/sglang4k-exclusivity.json" --log "$OUT/sglang4k.log" -- \
  python measure_sglang.py --model "$ANE_MODEL_DIR" --batch 1 \
  --input-len 4096 --output-len 64 --dtype bfloat16 --mem-fraction-static 0.8
$PY "$OUT/run_exclusive.py" --physical-index 1 \
  --evidence "$OUT/sglang8k-exclusivity.json" --log "$OUT/sglang8k.log" -- \
  python measure_sglang.py --model "$ANE_MODEL_DIR" --batch 1 \
  --input-len 8192 --output-len 64 --dtype bfloat16 --mem-fraction-static 0.8

$PY "$OUT/run_exclusive.py" --physical-index 1 \
  --evidence "$OUT/gate-exclusivity.json" --log "$OUT/gate.log" -- \
  python -m omoe.gate_llama 128
$PY "$OUT/run_exclusive.py" --physical-index 1 \
  --evidence "$OUT/negative-control-exclusivity.json" \
  --log "$OUT/negative-control.log" -- \
  python -m omoe.gate_llama 128 --negative-control
```

The accepted GPU runs were additionally enclosed by
`flock -x /tmp/ane-b200-gpu-1.lock`; the PID/UUID monitor, rather than the lock
alone, is the acceptance authority.

## Artifacts and scope audit

- Focused code: `trace_llama_decode.py`, `run_exclusive.py`,
  `analyze_trace.py`.
- Clean wall: `wall.json`, `wall.log`, `wall-exclusivity.json`.
- Per depth: `.nsys-rep`, exported `.sqlite`, five `nsys stats` CSVs, short
  metadata, summarized analysis JSON, profile log, and exclusivity JSON.
- Anchors and authority: full `sglang4k.log`, `sglang8k.log`, `gate.log`,
  `negative-control.log`, plus four matching exclusivity records.
- No environment-bearing raw Nsight JSON export was created. No variant was
  attempted, so no variant entry or `VERDICT` docstring is required.
- Cost: one exclusive-GPU session within the two-hour budget; two wall shapes,
  two final bounded traces, two sequential anchors, one gate, one control, and
  zero optimization candidates.

TASK-DONE llama31-b200-postgraph-profile
