---
slug: llama31-b200-pp-attribution
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: pp4k_tip_ms
metric_before: 58.99
metric_after:
metric_direction: lower
metric_level: L3
cell: 8
gate_module: omoe.gate_llama
precision: bf16
summary: fresh Llama B=1 BF16 PP@4k/8k attribution + same-day SGLang PP anchor; launch-vs-compute fork = COMPUTE-BOUND (GPU busy 96.7/99.0%); omoe 1.25/1.27x slower than SGLang; NEXT ELIGIBLE = MLP SwiGLU epilogue fusion (Phase-3)
---

# RESULT — Llama-3.1-8B B=1 BF16 prefill (PP@4k/8k) attribution + fresh SGLang anchor

**Task:** `llama31-b200-pp-attribution` (Phase-3 opening measurement for the
reopened PP scope of cell 8). Measurement-only: no speedup authorized, defaults
unchanged. Worker `claude-opus-4-8[1m]`, 2026-07-22.

## TL;DR — the fork

- **PP is COMPUTE-BOUND, not launch/sync-bound.** Exclusive Nsight Systems over a
  single profiled prefill forward: **GPU busy 96.7 % @4k, 99.0 % @8k**; wall-vs-busy
  gap only **1.99 ms (3.3 %) @4k, 1.27 ms (1.0 %) @8k**; single stream, one
  host-sync. → the next lever is **Phase-3 (epilogue/fusion/GEMM)**, *not* a
  Phase-1 bucketed-graph / launch-hygiene lever. (Contrast decode, which was
  launch-bound at 32 % busy and where the CUDA-graph adapter was the win.)
- **Not parity.** Fresh same-day SGLang 0.5.15 bf16 warm prefill = **47.10 ms @4k
  / 98.74 ms @8k** (fully exclusive, 0 foreign events). omoe tip PP (exclusive,
  gc-off) = **58.99 / 124.98 ms** → **1.25x / 1.27x slower** (shipped-bench path
  63.89 / 131.92 ms → 1.36x / 1.34x). Recoverable to parity ≈ **11.9 ms (20 %) /
  26.2 ms (21 %)**.
- **`NEXT ELIGIBLE: gemm_gate_up` (MLP SwiGLU epilogue fusion) — Phase-3 (compute-bound).**

## 1. Evidence contract

- **Exclusivity.** Every timing/trace/anchor sample carries a per-run PID/UUID
  monitor record. The shared box is saturated by sibling harnesses (a `glm52`
  DeepEP job bursting all 4 GPUs together every ~30–60 s, plus `vibesys`
  qwen3-fp8 single-GPU co-tenants), so a minutes-long lease was impossible.
  Accepted samples were certified exclusive one of two ways: (a) whole-process
  monitor `valid=True` with **0 foreign events, empty before/after** (SGLang
  anchors, nsys traces), or (b) **per-rep** exclusivity gating — my PID alone on
  the physical GPU immediately before AND after each timed forward (§3.1); reps
  overlapping a burst are retained in JSON but excluded from the clean median
  (PP/TG walls). GPU: `NVIDIA B200 sm_100`, physical GPU2
  `sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7`.
- **Smoke** PASS (CPU, pre-work). **Vendor env** re-probed green — torch
  2.11.0+cu130, flashinfer 0.6.12, deep_gemm 0.1.4, triton 3.6.0, sgl_kernel
  0.4.4, sglang 0.5.15, flash_attn.cute — `runs/llama31-b200-pp-attribution/vendor-env.md`;
  cites `runs/llama31-8b-b200/vendor-env.md`. No installs / no package changes.
- **Never edited** the oracle, `gate_llama`, `harness.py`, `bench_llama.py`,
  fixtures, the core model, or the graph engine (`git status` on `omoe/`,
  `measure_sglang.py`, `scripts/`, `tests/` is empty). All new code is scratch
  under `runs/llama31-b200-pp-attribution/`.

## 2. Fresh tip PP wall + TG guardrail

Dispatched path confirmed: default `Llama.forward_fast` with T>1 falls to
`forward_fast_eager` — fused flashinfer RMSNorm + causal-SDPA (`enable_gqa`) +
fused-QKV / fused gate_up GEMMs, prefill **not** CUDA-graph captured. The
attention backend that actually fires is **cuDNN flash**
(`cudnn_generated_fort_native_sdpa_sm100_flash_fprop_f16`) — the fast path is
dispatched, no silent MATH/mask fallback.

| metric | omoe exclusive (gc-off, per-rep gated) | omoe shipped bench `--path fast` | SGLang 0.5.15 warm | omoe/SGLang |
|---|---:|---:|---:|---:|
| PP@4096 (ms) | **58.99** (9/9 clean) | 63.89 | **47.10** | 1.25x / (1.36x bench) |
| PP@8192 (ms) | **124.98** (9/9 clean) | 131.92 | **98.74** | 1.27x / (1.34x bench) |
| TG@4096 (ms/tok, graph guardrail) | **4.472** (7/7, span 0.028, noise✓) | — | 4.39 (postgraph) | — |
| TG@8192 (ms/tok, graph guardrail) | **4.593** (7/7, span 0.075, noise✓) | — | 4.49 (postgraph) | — |

Notes:
- The **median is rock-stable** across ~8 runs (contended or not): 58.99–63.89 @4k,
  124.98–131.92 @8k, matching Phase-0 provisional 63.32 / 132.53 (shipped bench).
- The shipped `bench_llama --require-noise` span budget (≤0.5 %/0.3 ms on a *single*
  63 ms forward) was **not met** on this box: even 9/9 verified-exclusive gc-off
  reps span ~1.0/2.4 ms (~1.8 %), which is B200 clock-boost jitter across a single
  large forward, unavoidable without locking clocks (root, and it would perturb
  the sibling harnesses — not done on a shared box). Confirmation that this is
  jitter, not contention: the TG guardrail (per-token *averaged* over 64 graph
  steps) passes the same budget cleanly (span 0.028/0.075 ms). The **median**,
  which drives the attribution, is stable to <0.5 %.
- The gc-off exclusive wall (59.0/125.0) is the fair methodology match to
  SGLang's warm clean `prefill_latency`; the shipped-bench path sits ~7 % higher
  (63.9/131.9) — that delta is host-side (python/gc) in the serving loop, **not**
  GPU launch residence (the trace shows GPU busy ≥96.7 %).

## 3. Attribution — bounded exclusive Nsight Systems, one profiled prefill per depth

Driver: `trace_prefill.py` (real `forward_fast`, NVTX role tags via annotation-only
wrapping of the leaf callables the model already calls — numerics unchanged; each
GPU kernel attributed to its role by correlationId → launching runtime API →
enclosing NVTX range). Both traces certified exclusive (`profiled_window_exclusive=True`).

| depth | nvtx wall | GPU busy | wall−busy gap | kernels | streams | host-sync |
|---|---:|---:|---:|---:|---:|---:|
| 4096 | 61.07 ms | **96.7 %** | 1.99 ms (3.3 %) | 715 | 1 | 1 |
| 8192 | 127.21 ms | **99.0 %** | 1.27 ms (1.0 %) | 715 | 1 | 1 |

### Role totals + 4k→8k growth (the launch-vs-compute and linear-vs-quadratic reads)

| role | 4k ms (% wall) | 8k ms (% wall) | growth | scaling |
|---|---:|---:|---:|---|
| gemm_gate_up | 17.61 (28.8 %) | 35.47 (27.9 %) | 2.01x | linear |
| unattributed_pointwise¹ | 10.84 (17.7 %) | 22.08 (17.4 %) | 2.04x | linear |
| gemm_down | 9.16 (15.0 %) | 19.51 (15.3 %) | 2.13x | linear |
| rope | 7.87 (12.9 %) | 16.52 (13.0 %) | 2.10x | linear |
| gemm_qkv | 4.10 (6.7 %) | 7.82 (6.1 %) | 1.91x | linear |
| **sdpa_prefill (cuDNN flash)** | 3.23 (5.3 %) | 12.22 (9.6 %) | **3.78x** | **quadratic** |
| gemm_o | 2.62 (4.3 %) | 5.06 (4.0 %) | 1.93x | linear |
| gemm_lm_head | 2.39 (3.9 %) | 4.85 (3.8 %) | 2.03x | linear |
| rmsnorm (fused flashinfer) | 0.75 (1.2 %) | 1.54 (1.2 %) | 2.04x | linear |
| kv_store | 0.41 (0.7 %) | 0.74 (0.6 %) | 1.80x | linear |

¹ `unattributed_pointwise` = SwiGLU activation (`silu(gate)*up`, the single
biggest kernel here ≈ 5.0/10.2 ms), residual adds, embedding gather, chunk/view —
the ops not wrapped in a role NVTX range. Coarse name-class cross-check:
GEMM ≈ 58 %, rope+pointwise ≈ 26 %, SDPA 6.5→10.8 %, index/copy ≈ 5.4 %.

Only **SDPA scales quadratically** (3.78x for a 2x depth); every GEMM, RoPE,
pointwise, norm and KV role scales ~linearly (~2x). So at longer prefill the
attention share grows and the MLP/GEMM share slowly shrinks, but at 4k/8k the
MLP (gate_up + silu·up + down) still dominates.

## 4. Decision — ranked residual + one verdict line

Recoverable = a *plausible non-zeroing* implementation, sized against the omoe
tip wall (58.99/124.98 ms). Bar: ≥5 % e2e **or** ≥1 ms, and there is a real gap
to close (omoe is 1.25/1.27x the fresh SGLang anchor — the overall gap clears the bar).

| rank | role | recoverable (4k / 8k) | reuse-first candidate | phase | eligible |
|---|---|---:|---|---|---|
| 1 | **gemm_gate_up + silu·up** | ~5.7 / 12.0 ms (≈9.6 %) | SwiGLU epilogue fusion — `recipes/gemm-swiglu-epilogue-fusion` (WIN −9.6 % bf16 prefill, DEFAULT-ON on Qwen); port `omoe.backends.dg_swiglu` into Llama `forward_fast` prefill | **3** | **YES** |
| 2 | rope | ~4–5 / 9–11 ms (≈8 %) | fused `apply_rope` (sgl-kernel / flashinfer) replacing the 320-kernel cat+mul+add reference | 3 | YES |
| 3 | gemm_lm_head | ~2.4 / 4.8 ms (3.8–3.9 %) | last-token slice on the generation path (keep full logits for the teacher-forced gate) | 3 | YES (≥1 ms) |
| 4 | gemm_down + residual add | ~1–2 ms | residual-add epilogue fuse (`recipes/residual-add-norm-fusion`, CONDITIONAL) | 3 | marginal |
| — | sdpa_prefill | ~0 | already cuDNN-flash near-roofline; FA4≈cuDNN GPU-time (ANTI `attn-backend-gputime-under-graph`) | — | no |
| — | gemm_qkv / gemm_o | ~0 | irreducible bf16 GEMM; blockscaled-fp8 ANTI at B=1 (scope separately) | — | no |
| — | rmsnorm / kv_store | ~0 | already fused / minimal | — | no |
| — | **Phase-1 launch hygiene** | ≤2 ms (<5 %, shrinks with depth) | bucketed prefill graph — **precondition FAILS**: busy ≥96.7 %, gap 1–3 %, 1 stream, 1 sync | 1 | **no** |

Recipe preconditions checked on the fresh tip:
- `prefill-bucket-graph-capture` (WIN for short TTFT): **does not hold** here —
  the eager PP wall carries no launch/sync gap to recover (busy ≥96.7 %).
- `gemm-swiglu-epilogue-fusion` (WIN): **holds** — gate_up→silu·up→down is the
  top share (28.8 %+), the baseline gate_up GEMM is cuBLAS (`nvjet_sm100…`) so a
  header-JIT GEMM ≈ cuBLAS at M=4096/8192 is the one precondition to confirm.
- lm_head last-token slice: **holds** — lm_head runs over all 4k/8k positions
  (n=1 GEMM, 2.39/4.85 ms) but only the last token's logits feed generation.
- `sdpa-layout-dispatch` (WIN): **holds** — cuDNN-flash causal + `enable_gqa` is
  dispatched, no MATH fallback.
- `blockscaled-fp8-scope-by-M` / `fp8-b1-stage1-razor-rejects-faithful-fusion`
  (ANTI at B=1): noted as scoped fp8 candidates only; not default-ON here.

### VERDICT

**`NEXT ELIGIBLE: gemm_gate_up` — MLP SwiGLU epilogue fusion — Phase-3 (compute-bound).**

Recommended separate optimization task (do not code here):
- **Lever:** port `gemm-swiglu-epilogue-fusion` (silu(gate)·up fused into the
  gate_up GEMM epilogue, writing only the intermediate) into Llama
  `forward_fast` prefill via `omoe.backends.dg_swiglu` (DeepGEMM/SGL header-JIT).
- **Headroom citation:** gate_up = 28.8 %/27.9 % wall (17.61/35.47 ms) + the
  silu·up pointwise (~5.0/10.2 ms), recipe-measured −9.6 % bf16 prefill ≈
  5.7 ms @4k / 12.0 ms @8k recoverable; the omoe→SGLang gap is 11.9/26.2 ms.
- **Budget:** one exclusive-GPU session ≤2 h, ≤2 candidates (fused-epilogue GEMM
  vs a two-kernel silu·up fuse fallback); accept only on `omoe.gate_llama 128`
  + negative control with the TG@4k/8k −1 % guardrail (4.472/4.593 ms/tok) held.
- **First precondition to verify:** DeepGEMM/header-JIT bf16 GEMM ≈ `nvjet`
  cuBLAS at M=4096/8192 (the recipe's stated requirement).

This does **not** re-litigate the closed TG parity, and does **not** claim PP
parity — it opens the reopened PP scope with the compute-bound fork resolved.

## 5. Reproduction

```bash
export ANE_MODEL_DIR=$HOME/ane-data/models/Llama-3.1-8B-Instruct
export ANE_MODEL_REPO=meta-llama/Llama-3.1-8B-Instruct
export TMPDIR=$HOME/ane-data/tmp
conda activate sglang
export PYTHONPATH=$PWD
OUT=runs/llama31-b200-pp-attribution

python -m omoe.smoke
python scripts/probe_vendor_env.py --require --out $OUT/vendor-env.md
# fresh tip PP wall (per-rep exclusivity-gated, gc-off) + shipped-bench cross-check
CUDA_VISIBLE_DEVICES=<free> python $OUT/pp_wall_exclusive.py --depths 4096,8192 --target-clean 9 --json-out $OUT/pp-wall-clean.json
python -m omoe.bench_llama --pp 4096,8192 --tg "" --repeats 7 --require-noise --json-out $OUT/pp-raw.json
# TG graph guardrail (per-rep gated)
CUDA_VISIBLE_DEVICES=<free> python $OUT/tg_wall_exclusive.py --depths 4096,8192 --target-clean 7 --json-out $OUT/tg-wall-clean.json
# bounded exclusive prefill trace per depth (retries until the profiled window is exclusive)
bash $OUT/nsys_trace.sh 4096 40 ; bash $OUT/nsys_trace.sh 8192 40
# fresh same-day SGLang PP anchors (sequential, after omoe capture exits)
CUDA_VISIBLE_DEVICES=<free> python $OUT/run_exclusive.py --physical-index <p> --evidence $OUT/sglang4k-exclusivity.json --log $OUT/sglang4k.log -- \
  python measure_sglang.py --model "$ANE_MODEL_DIR" --batch 1 --input-len 4096 --output-len 8 --dtype bfloat16 --mem-fraction-static 0.8
# ... input-len 8192 ...
python -m omoe.gate_llama 128
python -m omoe.gate_llama 128 --negative-control
```

## 6. Acceptance authority (unchanged tip)

- `omoe.gate_llama 128`: **GATE PASS** — top-1 126/128 = 98.4 % (bar 98 %), B=4
  64/64 = 100 %, prefix KV reuse PASS, "Paris" probe PASS, eager decode 4.72 ms/tok.
- `omoe.gate_llama 128 --negative-control`: **CONTROL PASS** — B=1 broken kernel
  rejected 114/128 = 89.1 %, B=4 rejected 59/64 = 92.2 %. Both controls convict.

## 7. Artifacts (under `runs/llama31-b200-pp-attribution/`)

- Scratch code: `pp_wall_exclusive.py`, `tg_wall_exclusive.py`, `trace_prefill.py`,
  `analyze_prefill.py`, `run_exclusive.py`, `lease_run.sh`, `nsys_trace.sh`.
- Walls: `pp-wall-clean.json`, `pp-raw.json`, `tg-wall-clean.json`.
- Per depth: `ppNk-analysis.json`, `ppNk-meta.json`, `ppNk-profile.log`, four
  `ppNk_*_nvtx=prefill.csv` (nsys stats). Raw `.nsys-rep`/`.sqlite` are preserved
  on disk but **gitignored** — they embed `TARGET_INFO_SYSTEM_ENV`.
- Anchors/authority: `sglang{4k,8k}.log` + `*-exclusivity.json` (valid=True),
  `gate.log`, `negative-control.log`.
- `vendor-env.md`.

**STOP** — measurement-only; defaults unchanged; supervisor archives the raw
dataset (excluded from the sub-bar optimization counter).

TASK-DONE llama31-b200-pp-attribution
