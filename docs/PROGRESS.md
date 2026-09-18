# PROGRESS — omoe vs production anchors

Append-only optimization ladder. Every omoe update that claims a
latency win should re-run `scripts/bench_progress.sh` and land a new row
in [`progress.jsonl`](progress.jsonl). This file is regenerated from that
ledger — do not hand-edit the tables.

## How to re-measure

```bash
conda activate ane
# full ladder (omoe configs + SGLang + vLLM):
scripts/bench_progress.sh
# after a kernel-only change (skip external anchors):
scripts/bench_progress.sh --omoe-only
# refresh production anchors only:
scripts/bench_progress.sh --anchors-only
# multi-shape matrix (omoe + anchors):
scripts/bench_progress.sh --matrix
# quick execution check:
ANE_PROGRESS_BATCHES=1 ANE_PROGRESS_SHAPES=64:4 ANE_PREFILL_LENS=64 \
  ANE_PROGRESS_REPEATS=1 ANE_PROGRESS_WARMUP=1 \
  ANE_SGLANG_EXTRA_ARGS='--cuda-graph-bs-decode 1 --cuda-graph-bs-prefill 64' \
  scripts/bench_progress.sh --matrix --dry-run
```

Shape (default): Qwen3-4B, batch=1, gate `@128` for omoe,
external anchors `input=64 / output=256`, bf16, same GPU.
Matrix mode adds explicit per-row `batch/input_len/output_len` metadata.

## Latest snapshot

**20260728T224538Z** · git `65e2c7b` · `NVIDIA B200` · model `$DATA/models/Qwen3-4B`

Note: qwen3-4b-b200-serve-two-graph-r2

| stack | config | ms/tok | tok/s | vs best anchor | gate | version |
|---|---|---:|---:|---:|---|---|
| omoe | sdpa | 3.77 | 265.4 | — | PASS | 2.11.0+cu130 |
| omoe | fi_norm | 2.68 | 373.0 | — | PASS | 2.11.0+cu130 |
| omoe | fi_both | 2.87 | 348.5 | — | FAIL | 2.11.0+cu130 |

## History (all runs)

| date | git | omoe sdpa | omoe fi_norm | omoe fi_both | vLLM | SGLang | note |
|---|---|---:|---:|---:|---:|---:|---|
| 20260728 2245Z | `65e2c7b` | 3.77 | 2.68 | 2.87 | — | — | qwen3-4b-b200-serve-two-graph-r2 (single) |
| 2026-07-24 | `f6fa4cd` | — | — | — | — | — | omoe ANE_QWEN35_DECODE_LM_HEAD=bf16 (fair bf16 peer) (matrix) |
| 2026-07-24 | `f6fa4cd` | — | — | — | — | — | omoe tip default (lm_head fp8+top4+dot) vs SGLang dual-board day (matrix) |
| 20260723 1733Z | `6722b47` | 3.95 | 2.73 | 2.91 | — | — | llama31-b200-serve-g1-prefill-fast (single) |
| 2026-07-22 | `472dd34` | — | — | — | — | — | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 (matrix) |
| 2026-07-22 | `472dd34` | — | — | — | — | — | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 (matrix) |
| 2026-07-22 | `8cf7816` | — | — | — | — | — | swiglu-fi (matrix) |
| 2026-07-22 | `8cf7816` | — | — | — | — | — | swiglu-ref (matrix) |
| 2026-07-22 | `08bda37` | — | — | — | — | — | role-select-down-12-23 (matrix) |
| 2026-07-22 | `08bda37` | — | — | — | — | — | role-select-auto-linear (matrix) |
| 2026-07-22 | `08bda37` | — | — | — | — | — | role-select-auto-even (matrix) |
| 2026-07-22 | `08bda37` | — | — | — | — | — | role-select-auto-all (matrix) |
| 2026-07-22 | `08bda37` | — | — | — | — | — | role-select-bf16 (matrix) |
| 2026-07-22 | `08bda37` | — | — | — | — | — | down-12-23 (matrix) |
| 2026-07-22 | `08bda37` | — | — | — | — | — | auto-gate-up (matrix) |
| 2026-07-22 | `08bda37` | — | — | — | — | — | bf16-base (matrix) |
| 2026-07-20 | `aa6f153` | — | — | — | — | — | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 (matrix) |
| 2026-07-20 | `aa6f153` | — | — | — | — | 3.35 | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 (matrix) |
| 2026-07-20 | `aa6f153` | — | — | — | — | — | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 (matrix) |
| 2026-07-20 | `aa6f153` | — | — | — | — | 3.04 | bench_pp_tg arch=qwen35 depths=[4096, 8192] n_gen=128 (matrix) |
| 20260719 0210Z | `633b78f` | 3.94 | 2.71 | 2.89 | — | — | qwen3-4b-b200-fp8-epilogue-numerics (single) |
| 2026-07-17 | `64e0631` | — | — | — | — | — | qwen35-lmhead-bf16-fallback (matrix) |
| 2026-07-17 | `64e0631` | — | — | — | — | — | qwen35-lmhead-fp8-topk4 (matrix) |
| 2026-07-17 | `64e0631` | — | — | — | — | — | qwen35-lmhead-fp8-baseline (matrix) |
| 2026-07-17 | `4fddcd8` | — | — | — | — | — | qwen35-prefill-residual-baseline (matrix) |
| 2026-07-17 | `a990447` | — | — | — | — | — | qwen35-gdn-flashinfer-final (matrix) |
| 2026-07-17 | `a990447` | — | — | — | — | — | qwen35-gdn-flashinfer-baseline (matrix) |
| 2026-07-17 | `?` | — | — | — | — | — | Pin nvidia-cutlass-dsl==4.5.3 so FlashInfer GDN sm_120a emits PTX 8.8 (not 9.3); fixes cudaErrorUnsupportedPtxVersion on driver 595/CUDA 13.2. smoke PASS. (single) |
| 2026-07-17 | `6ccc1f6` | — | — | — | — | — | prefill-fp8-short-auto (matrix) |
| 2026-07-17 | `6ccc1f6` | — | — | — | — | — | prefill-fp8-short-bf16 (matrix) |
| 2026-07-17 | `6ccc1f6` | — | — | — | — | — | prefill-fp8-auto-mlp-gate-up (matrix) |
| 2026-07-17 | `6ccc1f6` | — | — | — | — | — | prefill-fp8-baseline (matrix) |
| 2026-07-17 | `04d1d0f` | — | — | — | — | — | prefill-bucket-after (matrix) |
| 2026-07-17 | `04d1d0f` | — | — | — | — | — | prefill-bucket-baseline (matrix) |
| 2026-07-17 | `7d9db50` | — | — | — | — | — | b200-transplant-swiglu-optin (matrix) |
| 2026-07-17 | `7d9db50` | — | — | — | — | — | b200-transplant-after (matrix) |
| 2026-07-17 | `7d9db50` | — | — | — | — | — | b200-transplant-baseline (matrix) |
| 2026-07-17 | `dc400a0` | — | — | — | — | — | pp non-aligned 4000 vs power2 4096 (matrix) |
| 2026-07-17 | `dc400a0` | — | — | — | — | — | post-fix h2h: salt/trial + splitK NaN guard; omoe-graph (matrix) |
| 2026-07-17 | `dc400a0` | — | — | — | — | — | CLEAN rebaseline: unique salt/trial; no concurrent GPU load (matrix) |
| 2026-07-17 | `dc400a0` | — | — | — | — | — | rebaseline: unique salt per trial (no PP cache pollution) (matrix) |
| 2026-07-16 | `b82c5b0` | — | — | — | — | 3.43 | bench_pp_tg arch=qwen3 depths=[3000, 5000, 8000] n_gen=128 (matrix) |
| 2026-07-16 | `b82c5b0` | — | — | — | — | 5.35 | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 (matrix) |
| 2026-07-16 | `b82c5b0` | — | — | — | — | 3.56 | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 (matrix) |
| 2026-07-16 | `b82c5b0` | — | — | — | — | 3.33 | bench_pp_tg arch=qwen35 depths=[4096, 8192] n_gen=128 (matrix) |
| 2026-07-16 | `50d64b1` | — | — | — | — | — | qwen3-4b-war-peace-serving-metrics (matrix) |
| 2026-07-16 | `50d64b1` | — | — | — | — | 3.49 | qwen3-4b-pp-tg-8k (matrix) |
| 2026-07-16 | `35f9200` | — | — | — | — | — | in-graph argmax (sync-free generate) (matrix) |
| 2026-07-16 | `6d4d77c` | — | — | — | — | — | split-K flash-decode 8k confirm (matrix) |
| 2026-07-16 | `6d4d77c` | — | — | — | — | — | split-K flash-decode attention (matrix) |
| 2026-07-16 | `4cf6498` | — | — | — | — | — | flash-decode attention (matrix) |
| 2026-07-16 | `89db226` | — | — | — | — | — | 4k confirm omoe vs ollama edge (matrix) |
| 2026-07-16 | `89db226` | — | — | — | — | — | fused rmsnorm_gated (GDN) + flashinfer norms (matrix) |
| 2026-07-16 | `e1e4d4e` | — | — | — | — | — | flashinfer gemma_rmsnorm swap (static path) (matrix) |
| 2026-07-16 | `2a9728c` | — | — | — | — | — | GDN fused 8k tighten (matrix) |
| 2026-07-16 | `2a9728c` | — | — | — | — | — | GDN fused A/B tighten (matrix) |
| 2026-07-16 | `2a9728c` | — | — | — | — | — | GDN Triton fused recurrent decode (matrix) |
| 2026-07-16 | `90fd2bd` | — | — | — | — | — | graph manual-GQA attn (bmm, no repeat_interleave, fp32 softmax) (matrix) |
| 2026-07-16 | `4f32332` | — | — | — | — | — | graph enable_gqa (drop repeat_interleave) (matrix) |
| 2026-07-16 | `6118fc7` | — | — | — | — | — | graph-decode CUDA-graph vs eager vs ollama (fixed mode key) (matrix) |
| 2026-07-16 | `6118fc7` | — | — | — | — | — | graph-decode CUDA-graph vs eager vs ollama (matrix) |
| 2026-07-16 | `50d64b1` | — | — | — | — | — | GPU vs GPU ollama-std after user install (matrix) |
| 2026-07-16 | `50d64b1` | — | — | — | — | — | ollama-std Hello-world pack; Ollama CPU on WSL (matrix) |
| 2026-07-16 | `50d64b1` | — | — | — | — | — | ollama-std; Hello-world pack; Ollama CPU on WSL (matrix) |
| 2026-07-16 | `50d64b1` | — | — | — | — | — | ollama-std timers; Ollama may be CPU on this WSL (matrix) |
| 2026-07-16 | `50d64b1` | — | — | — | — | — | ollama-std vs omoe Qwen3.5-2B 4k/8k (matrix) |
| 2026-07-16 | `50d64b1` | — | — | — | — | — | pp-tg-4k8k Qwen3.5-2B rtx5070 (matrix) |
| 2026-07-16 | `53acc0b` | — | — | — | — | — | omoe-vs-sglang-20260716-prefill-matrix (matrix) |
| 2026-07-16 | `53acc0b` | — | — | — | — | 3.28 | omoe-vs-sglang-20260716-fair-decode (matrix) |
| 20260714 2014Z | `829bd29` | — | — | — | 2.54 | — | qwen3-4b-b200-vllm-decode-coverage-corrected (matrix) |
| 20260714 2010Z | `829bd29` | — | — | — | 2.56 | — | qwen3-4b-b200-vllm-decode-coverage-no-prefix-cache (matrix) |
| 20260714 2007Z | `829bd29` | — | — | — | — | — | qwen3-4b-b200-vllm-ttft-coverage (matrix) |
| 20260714 1959Z | `829bd29` | — | — | — | 2.57 | — | qwen3-4b-b200-coverage-matrix-vllm (matrix) |
| 20260714 1939Z | `9787361` | — | — | — | — | 3.44 | qwen3-4b-b200-coverage-matrix (matrix) |
| 20260714 1847Z | `9107b12` | — | — | — | — | — | qwen3-4b-b200-long-prefill-ttft (matrix) |
| 20260714 1326Z | `cb4d67e` | 5.01 | 2.78 | 2.93 | — | — | qwen3-4b-b200-prefill-ttft (single) |
| 2026-07-12 | `seed` | 5.18 | 3.31 | 3.45 | 2.44 | 2.55 | seed from 2026-07-12 B300 calibration (sdpa / fi_norm / fi_both + vLLM + SGLang) (single) |

## Current shape coverage

Latest successful row per shape/stack. Decode is ms/step; prefill is total TTFT/prefill ms.

| shape | omoe | SGLang | vLLM | best | status |
|---|---:|---:|---:|---|---|
| prefill B=1 in=25 | 3.24 ms | — | — | omoe | missing SGLang/vLLM |
| decode B=1 in=25 out=1600 | 2.79 ms/step | — | — | omoe | missing SGLang/vLLM |
| prefill B=1 in=64 | 3.25 ms | 7.14 ms | 8.56 ms | omoe | covered |
| prefill B=16 in=64 | 474.10 ms | 9.20 ms | — | SGLang | missing vLLM |
| prefill B=64 in=64 | 1612.89 ms | 28.60 ms | — | SGLang | missing vLLM |
| decode B=1 in=64 out=128 | — | — | — | — | missing omoe/SGLang/vLLM |
| decode B=1 in=64 out=256 | 2.65 ms/step | 3.28 ms/step | 2.54 ms/step | vLLM | covered |
| decode B=16 in=64 out=256 | 2.99 ms/step | 3.09 ms/step | 2.56 ms/step | vLLM | covered |
| decode B=64 in=64 out=256 | 3.48 ms/step | 3.92 ms/step | 3.12 ms/step | vLLM | covered |
| prefill B=1 in=128 | 3.63 ms | 6.65 ms | — | omoe | missing vLLM |
| prefill B=16 in=128 | 464.49 ms | 14.56 ms | — | SGLang | missing vLLM |
| prefill B=64 in=128 | 1876.49 ms | 51.64 ms | — | SGLang | missing vLLM |
| prefill B=1 in=256 | 4.25 ms | 7.80 ms | — | omoe | missing vLLM |
| prefill B=16 in=256 | 470.10 ms | 26.49 ms | — | SGLang | missing vLLM |
| prefill B=64 in=256 | 1912.76 ms | 100.75 ms | — | SGLang | missing vLLM |
| prefill B=1 in=2048 | 18.01 ms | 15.44 ms | 21.86 ms | SGLang | covered |
| prefill B=16 in=2048 | 581.39 ms | 212.91 ms | — | SGLang | missing vLLM |
| prefill B=64 in=2048 | 2326.06 ms | 875.45 ms | — | SGLang | missing vLLM |
| decode B=1 in=2048 out=64 | 2.75 ms/step | 3.10 ms/step | 2.73 ms/step | vLLM | covered |
| decode B=16 in=2048 out=64 | 3.63 ms/step | 4.06 ms/step | 3.09 ms/step | vLLM | covered |
| decode B=64 in=2048 out=64 | 6.20 ms/step | 6.59 ms/step | 5.03 ms/step | vLLM | covered |
| prefill B=1 in=3000 | 21.64 ms | 21.83 ms | — | omoe | missing vLLM |
| decode B=1 in=3000 out=128 | 2.79 ms/step | 3.43 ms/step | — | omoe | missing vLLM |
| prefill B=1 in=4000 | 1072.47 ms | — | — | omoe | missing SGLang/vLLM |
| prefill B=1 in=4096 | 23.74 ms | 31.92 ms | 36.88 ms | omoe | covered |
| prefill B=16 in=4096 | 1208.94 ms | 455.05 ms | — | SGLang | missing vLLM |
| prefill B=64 in=4096 | 4833.06 ms | 1862.36 ms | — | SGLang | missing vLLM |
| decode B=1 in=4096 out=128 | 2.67 ms/step | 3.35 ms/step | — | omoe | missing vLLM |
| decode B=1 in=4096 out=32 | — | — | — | — | missing omoe/SGLang/vLLM |
| decode B=1 in=4096 out=64 | 3.08 ms/step | — | — | omoe | missing SGLang/vLLM |
| prefill B=1 in=5000 | 38.32 ms | 36.38 ms | — | SGLang | missing vLLM |
| decode B=1 in=5000 out=128 | 2.87 ms/step | 4.01 ms/step | — | omoe | missing vLLM |
| prefill B=1 in=8000 | 67.30 ms | 69.47 ms | — | omoe | missing vLLM |
| decode B=1 in=8000 out=128 | 2.96 ms/step | 3.32 ms/step | — | omoe | missing vLLM |
| prefill B=1 in=8192 | 53.16 ms | 67.14 ms | — | omoe | missing vLLM |
| decode B=1 in=8192 out=128 | 2.80 ms/step | 3.48 ms/step | — | omoe | missing vLLM |

## Matrix history (all shape rows)

This table is the stable shape-by-shape ledger for optimization progress. Rows are append-only through `docs/progress.jsonl`; `gate=not-run` means the timing harness did not itself run the acceptance gate for that row.

| date | git | note | shape | stack | config | metric | tok/s | gate | version |
|---|---|---|---|---|---|---:|---:|---|---|
| 2026-07-24 | `f6fa4cd` | omoe ANE_QWEN35_DECODE_LM_HEAD=bf16 (fair bf16 peer) | prefill B=1 in=4096 | omoe-graph | ollama_std | 524.34 ms | 7811.8 | n/a | 2.13.0+cu130 |
| 2026-07-24 | `f6fa4cd` | omoe ANE_QWEN35_DECODE_LM_HEAD=bf16 (fair bf16 peer) | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 14.06 ms/step | 71.1 | n/a | 2.13.0+cu130 |
| 2026-07-24 | `f6fa4cd` | omoe tip default (lm_head fp8+top4+dot) vs SGLang dual-board day | prefill B=1 in=4096 | omoe-graph | ollama_std | 519.12 ms | 7890.3 | n/a | 2.13.0+cu130 |
| 2026-07-24 | `f6fa4cd` | omoe tip default (lm_head fp8+top4+dot) vs SGLang dual-board day | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 13.01 ms/step | 76.9 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `472dd34` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=4096 | omoe | graph | 23.74 ms | 172569.1 | n/a | 2.11.0+cu130 |
| 2026-07-22 | `472dd34` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=4096 out=128 | omoe | graph | 2.67 ms/step | 374.7 | n/a | 2.11.0+cu130 |
| 2026-07-22 | `472dd34` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=8192 | omoe | graph | 53.16 ms | 154090.0 | n/a | 2.11.0+cu130 |
| 2026-07-22 | `472dd34` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=8192 out=128 | omoe | graph | 2.80 ms/step | 357.8 | n/a | 2.11.0+cu130 |
| 2026-07-22 | `472dd34` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=4096 | omoe | graph | 28.24 ms | 145028.7 | n/a | 2.11.0+cu130 |
| 2026-07-22 | `472dd34` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=4096 out=128 | omoe | graph | 2.69 ms/step | 371.5 | n/a | 2.11.0+cu130 |
| 2026-07-22 | `472dd34` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=8192 | omoe | graph | 63.82 ms | 128358.5 | n/a | 2.11.0+cu130 |
| 2026-07-22 | `472dd34` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=8192 out=128 | omoe | graph | 2.83 ms/step | 353.5 | n/a | 2.11.0+cu130 |
| 2026-07-22 | `8cf7816` | swiglu-fi | prefill B=1 in=4096 | omoe-graph | ollama_std | 600.06 ms | 6826.0 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `8cf7816` | swiglu-fi | decode B=1 in=4096 out=32 | omoe-graph | ollama_std | 13.22 ms/step | 75.6 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `8cf7816` | swiglu-ref | prefill B=1 in=4096 | omoe-graph | ollama_std | 587.79 ms | 6968.5 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `8cf7816` | swiglu-ref | decode B=1 in=4096 out=32 | omoe-graph | ollama_std | 13.40 ms/step | 74.7 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | role-select-down-12-23 | prefill B=1 in=4096 | omoe-graph | ollama_std | 560.48 ms | 7308.1 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | role-select-down-12-23 | decode B=1 in=4096 out=64 | omoe-graph | ollama_std | 13.05 ms/step | 76.6 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | role-select-auto-linear | prefill B=1 in=4096 | omoe-graph | ollama_std | 512.05 ms | 7999.2 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | role-select-auto-linear | decode B=1 in=4096 out=64 | omoe-graph | ollama_std | 13.55 ms/step | 73.8 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | role-select-auto-even | prefill B=1 in=4096 | omoe-graph | ollama_std | 554.75 ms | 7383.5 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | role-select-auto-even | decode B=1 in=4096 out=64 | omoe-graph | ollama_std | 15.06 ms/step | 66.4 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | role-select-auto-all | prefill B=1 in=4096 | omoe-graph | ollama_std | 488.09 ms | 8392.0 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | role-select-auto-all | decode B=1 in=4096 out=64 | omoe-graph | ollama_std | 13.09 ms/step | 76.4 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | role-select-bf16 | prefill B=1 in=4096 | omoe-graph | ollama_std | 554.63 ms | 7385.1 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | role-select-bf16 | decode B=1 in=4096 out=64 | omoe-graph | ollama_std | 13.34 ms/step | 75.0 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | down-12-23 | prefill B=1 in=4096 | omoe-graph | ollama_std | 547.56 ms | 7480.4 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | down-12-23 | decode B=1 in=4096 out=64 | omoe-graph | ollama_std | 12.96 ms/step | 77.2 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | auto-gate-up | prefill B=1 in=4096 | omoe-graph | ollama_std | 2632.89 ms | 1555.7 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | auto-gate-up | decode B=1 in=4096 out=64 | omoe-graph | ollama_std | 14.56 ms/step | 68.7 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | bf16-base | prefill B=1 in=4096 | omoe-graph | ollama_std | 545.15 ms | 7513.5 | n/a | 2.13.0+cu130 |
| 2026-07-22 | `08bda37` | bf16-base | decode B=1 in=4096 out=64 | omoe-graph | ollama_std | 13.06 ms/step | 76.6 | n/a | 2.13.0+cu130 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=4096 | omoe | graph | 25.77 ms | 158966.1 | n/a | 2.11.0+cu130 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=4096 out=128 | omoe | graph | 2.69 ms/step | 372.0 | n/a | 2.11.0+cu130 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=8192 | omoe | graph | 56.92 ms | 143928.5 | n/a | 2.11.0+cu130 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=8192 out=128 | omoe | graph | 2.82 ms/step | 354.5 | n/a | 2.11.0+cu130 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=4096 | sglang | default | 31.92 ms | 128321.9 | n/a | 0.5.15 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=4096 out=128 | sglang | default | 3.35 ms/step | 298.2 | n/a | 0.5.15 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=8192 | sglang | default | 67.14 ms | 122007.5 | n/a | 0.5.15 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=8192 out=128 | sglang | default | 3.48 ms/step | 287.7 | n/a | 0.5.15 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=4096 | omoe | graph | 31.13 ms | 131586.5 | n/a | 2.11.0+cu130 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=4096 out=1 | sglang | default | — | — | n/a | — |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=4096 out=128 | omoe | graph | 2.67 ms/step | 373.9 | n/a | 2.11.0+cu130 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=4096 out=128 | sglang | default | — | — | n/a | — |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=8192 | omoe | graph | 69.25 ms | 118292.0 | n/a | 2.11.0+cu130 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=8192 out=1 | sglang | default | — | — | n/a | — |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=8192 out=128 | omoe | graph | 2.90 ms/step | 345.0 | n/a | 2.11.0+cu130 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=8192 out=128 | sglang | default | — | — | n/a | — |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen35 depths=[4096, 8192] n_gen=128 | prefill B=1 in=4096 | sglang | default | 32.84 ms | 124727.8 | n/a | 0.5.15 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen35 depths=[4096, 8192] n_gen=128 | decode B=1 in=4096 out=128 | sglang | default | 3.04 ms/step | 328.6 | n/a | 0.5.15 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen35 depths=[4096, 8192] n_gen=128 | prefill B=1 in=8192 | sglang | default | 45.67 ms | 179360.1 | n/a | 0.5.15 |
| 2026-07-20 | `aa6f153` | bench_pp_tg arch=qwen35 depths=[4096, 8192] n_gen=128 | decode B=1 in=8192 out=128 | sglang | default | 3.31 ms/step | 302.0 | n/a | 0.5.15 |
| 2026-07-17 | `64e0631` | qwen35-lmhead-bf16-fallback | prefill B=1 in=4096 | omoe-graph | ollama_std | 491.38 ms | 8335.7 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `64e0631` | qwen35-lmhead-bf16-fallback | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 13.20 ms/step | 75.8 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `64e0631` | qwen35-lmhead-bf16-fallback | prefill B=1 in=8192 | omoe-graph | ollama_std | 980.87 ms | 8351.7 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `64e0631` | qwen35-lmhead-bf16-fallback | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 13.92 ms/step | 71.9 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-topk4 | prefill B=1 in=4096 | ollama | ollama_std | 972.82 ms | 4210.4 | n/a | ollama |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-topk4 | prefill B=1 in=4096 | omoe-graph | ollama_std | 496.43 ms | 8251.0 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-topk4 | decode B=1 in=4096 out=128 | ollama | ollama_std | 15.13 ms/step | 66.1 | n/a | ollama |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-topk4 | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 11.88 ms/step | 84.2 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-topk4 | prefill B=1 in=8192 | ollama | ollama_std | 2050.02 ms | 3996.1 | n/a | ollama |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-topk4 | prefill B=1 in=8192 | omoe-graph | ollama_std | 984.45 ms | 8321.4 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-topk4 | decode B=1 in=8192 out=128 | ollama | ollama_std | 14.71 ms/step | 68.0 | n/a | ollama |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-topk4 | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 12.30 ms/step | 81.3 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-baseline | prefill B=1 in=4096 | ollama | ollama_std | 955.20 ms | 4288.1 | n/a | ollama |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-baseline | prefill B=1 in=4096 | omoe-graph | ollama_std | 474.97 ms | 8623.7 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-baseline | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.41 ms/step | 69.4 | n/a | ollama |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-baseline | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 12.90 ms/step | 77.5 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-baseline | prefill B=1 in=8192 | ollama | ollama_std | 1996.08 ms | 4104.0 | n/a | ollama |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-baseline | prefill B=1 in=8192 | omoe-graph | ollama_std | 974.47 ms | 8406.6 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-baseline | decode B=1 in=8192 out=128 | ollama | ollama_std | 14.37 ms/step | 69.6 | n/a | ollama |
| 2026-07-17 | `64e0631` | qwen35-lmhead-fp8-baseline | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 13.64 ms/step | 73.3 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `4fddcd8` | qwen35-prefill-residual-baseline | prefill B=1 in=4096 | ollama | ollama_std | 986.02 ms | 4154.1 | n/a | ollama |
| 2026-07-17 | `4fddcd8` | qwen35-prefill-residual-baseline | prefill B=1 in=4096 | omoe-graph | ollama_std | 421.06 ms | 9727.7 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `4fddcd8` | qwen35-prefill-residual-baseline | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.16 ms/step | 70.6 | n/a | ollama |
| 2026-07-17 | `4fddcd8` | qwen35-prefill-residual-baseline | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 13.02 ms/step | 76.8 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `4fddcd8` | qwen35-prefill-residual-baseline | prefill B=1 in=8192 | ollama | ollama_std | 1873.81 ms | 4371.8 | n/a | ollama |
| 2026-07-17 | `4fddcd8` | qwen35-prefill-residual-baseline | prefill B=1 in=8192 | omoe-graph | ollama_std | 850.96 ms | 9626.8 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `4fddcd8` | qwen35-prefill-residual-baseline | decode B=1 in=8192 out=128 | ollama | ollama_std | 14.53 ms/step | 68.8 | n/a | ollama |
| 2026-07-17 | `4fddcd8` | qwen35-prefill-residual-baseline | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 13.24 ms/step | 75.5 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-final | prefill B=1 in=4096 | ollama | ollama_std | 950.91 ms | 4307.5 | n/a | ollama |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-final | prefill B=1 in=4096 | omoe-graph | ollama_std | 425.83 ms | 9618.9 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-final | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.37 ms/step | 69.6 | n/a | ollama |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-final | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 13.06 ms/step | 76.5 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-final | prefill B=1 in=8192 | ollama | ollama_std | 1900.62 ms | 4310.2 | n/a | ollama |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-final | prefill B=1 in=8192 | omoe-graph | ollama_std | 857.67 ms | 9551.5 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-final | decode B=1 in=8192 out=128 | ollama | ollama_std | 14.66 ms/step | 68.2 | n/a | ollama |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-final | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 13.27 ms/step | 75.3 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-baseline | prefill B=1 in=4096 | ollama | ollama_std | 939.61 ms | 4359.3 | n/a | ollama |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-baseline | prefill B=1 in=4096 | omoe-graph | ollama_std | 575.56 ms | 7116.6 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-baseline | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.16 ms/step | 70.6 | n/a | ollama |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-baseline | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 12.92 ms/step | 77.4 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-baseline | prefill B=1 in=8192 | ollama | ollama_std | 1875.74 ms | 4367.3 | n/a | ollama |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-baseline | prefill B=1 in=8192 | omoe-graph | ollama_std | 1246.26 ms | 6573.3 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-baseline | decode B=1 in=8192 out=128 | ollama | ollama_std | 13.99 ms/step | 71.5 | n/a | ollama |
| 2026-07-17 | `a990447` | qwen35-gdn-flashinfer-baseline | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 13.16 ms/step | 76.0 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-short-auto | prefill B=1 in=64 | omoe-graph | ollama_std | 28.87 ms | 2217.0 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-short-auto | decode B=1 in=64 out=128 | omoe-graph | ollama_std | 12.24 ms/step | 81.7 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-short-bf16 | prefill B=1 in=64 | omoe-graph | ollama_std | 29.26 ms | 2187.0 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-short-bf16 | decode B=1 in=64 out=128 | omoe-graph | ollama_std | 12.23 ms/step | 81.8 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-auto-mlp-gate-up | prefill B=1 in=4096 | ollama | ollama_std | 915.51 ms | 4474.0 | n/a | ollama |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-auto-mlp-gate-up | prefill B=1 in=4096 | omoe-graph | ollama_std | 575.39 ms | 7118.6 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-auto-mlp-gate-up | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.07 ms/step | 71.1 | n/a | ollama |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-auto-mlp-gate-up | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 13.31 ms/step | 75.1 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-auto-mlp-gate-up | prefill B=1 in=8192 | ollama | ollama_std | 1898.19 ms | 4315.7 | n/a | ollama |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-auto-mlp-gate-up | prefill B=1 in=8192 | omoe-graph | ollama_std | 1228.25 ms | 6669.7 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-auto-mlp-gate-up | decode B=1 in=8192 out=128 | ollama | ollama_std | 14.66 ms/step | 68.2 | n/a | ollama |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-auto-mlp-gate-up | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 12.76 ms/step | 78.4 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-baseline | prefill B=1 in=4096 | ollama | ollama_std | 902.98 ms | 4536.1 | n/a | ollama |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-baseline | prefill B=1 in=4096 | omoe-graph | ollama_std | 612.75 ms | 6684.6 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-baseline | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.11 ms/step | 70.9 | n/a | ollama |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-baseline | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 13.09 ms/step | 76.4 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-baseline | prefill B=1 in=8192 | ollama | ollama_std | 1846.96 ms | 4435.4 | n/a | ollama |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-baseline | prefill B=1 in=8192 | omoe-graph | ollama_std | 1336.46 ms | 6129.6 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-baseline | decode B=1 in=8192 out=128 | ollama | ollama_std | 14.45 ms/step | 69.2 | n/a | ollama |
| 2026-07-17 | `6ccc1f6` | prefill-fp8-baseline | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 13.56 ms/step | 73.8 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `04d1d0f` | prefill-bucket-after | prefill B=1 in=4096 | ollama | ollama_std | 951.98 ms | 4302.6 | n/a | ollama |
| 2026-07-17 | `04d1d0f` | prefill-bucket-after | prefill B=1 in=4096 | omoe-graph | ollama_std | 619.52 ms | 6611.6 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `04d1d0f` | prefill-bucket-after | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.52 ms/step | 68.9 | n/a | ollama |
| 2026-07-17 | `04d1d0f` | prefill-bucket-after | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 13.20 ms/step | 75.8 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `04d1d0f` | prefill-bucket-after | prefill B=1 in=8192 | ollama | ollama_std | 1818.80 ms | 4504.1 | n/a | ollama |
| 2026-07-17 | `04d1d0f` | prefill-bucket-after | prefill B=1 in=8192 | omoe-graph | ollama_std | 1376.44 ms | 5951.6 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `04d1d0f` | prefill-bucket-after | decode B=1 in=8192 out=128 | ollama | ollama_std | 14.67 ms/step | 68.1 | n/a | ollama |
| 2026-07-17 | `04d1d0f` | prefill-bucket-after | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 13.44 ms/step | 74.4 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `04d1d0f` | prefill-bucket-baseline | prefill B=1 in=4096 | ollama | ollama_std | 912.12 ms | 4490.6 | n/a | ollama |
| 2026-07-17 | `04d1d0f` | prefill-bucket-baseline | prefill B=1 in=4096 | omoe-graph | ollama_std | 805.45 ms | 5085.4 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `04d1d0f` | prefill-bucket-baseline | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.39 ms/step | 69.5 | n/a | ollama |
| 2026-07-17 | `04d1d0f` | prefill-bucket-baseline | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 13.29 ms/step | 75.2 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `04d1d0f` | prefill-bucket-baseline | prefill B=1 in=8192 | ollama | ollama_std | 1900.55 ms | 4310.3 | n/a | ollama |
| 2026-07-17 | `04d1d0f` | prefill-bucket-baseline | prefill B=1 in=8192 | omoe-graph | ollama_std | 1715.62 ms | 4774.9 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `04d1d0f` | prefill-bucket-baseline | decode B=1 in=8192 out=128 | ollama | ollama_std | 14.94 ms/step | 66.9 | n/a | ollama |
| 2026-07-17 | `04d1d0f` | prefill-bucket-baseline | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 13.51 ms/step | 74.0 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `7d9db50` | b200-transplant-swiglu-optin | prefill B=1 in=4096 | omoe-graph | ollama_std | 787.01 ms | 5204.5 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `7d9db50` | b200-transplant-swiglu-optin | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 13.25 ms/step | 75.5 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `7d9db50` | b200-transplant-swiglu-optin | prefill B=1 in=8192 | omoe-graph | ollama_std | 1661.77 ms | 4929.7 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `7d9db50` | b200-transplant-swiglu-optin | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 13.67 ms/step | 73.2 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `7d9db50` | b200-transplant-after | prefill B=1 in=4096 | ollama | ollama_std | 959.82 ms | 4267.5 | n/a | ollama |
| 2026-07-17 | `7d9db50` | b200-transplant-after | prefill B=1 in=4096 | omoe-graph | ollama_std | 823.09 ms | 4976.4 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `7d9db50` | b200-transplant-after | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.72 ms/step | 67.9 | n/a | ollama |
| 2026-07-17 | `7d9db50` | b200-transplant-after | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 13.35 ms/step | 74.9 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `7d9db50` | b200-transplant-after | prefill B=1 in=8192 | ollama | ollama_std | 1879.74 ms | 4358.0 | n/a | ollama |
| 2026-07-17 | `7d9db50` | b200-transplant-after | prefill B=1 in=8192 | omoe-graph | ollama_std | 1648.71 ms | 4968.7 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `7d9db50` | b200-transplant-after | decode B=1 in=8192 out=128 | ollama | ollama_std | 15.26 ms/step | 65.5 | n/a | ollama |
| 2026-07-17 | `7d9db50` | b200-transplant-after | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 13.57 ms/step | 73.7 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `7d9db50` | b200-transplant-baseline | prefill B=1 in=4096 | ollama | ollama_std | 934.26 ms | 4384.2 | n/a | ollama |
| 2026-07-17 | `7d9db50` | b200-transplant-baseline | prefill B=1 in=4096 | omoe-graph | ollama_std | 1002.18 ms | 4087.1 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `7d9db50` | b200-transplant-baseline | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.88 ms/step | 67.2 | n/a | ollama |
| 2026-07-17 | `7d9db50` | b200-transplant-baseline | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 13.55 ms/step | 73.8 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `7d9db50` | b200-transplant-baseline | prefill B=1 in=8192 | ollama | ollama_std | 1829.22 ms | 4478.4 | n/a | ollama |
| 2026-07-17 | `7d9db50` | b200-transplant-baseline | prefill B=1 in=8192 | omoe-graph | ollama_std | 2448.33 ms | 3346.0 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `7d9db50` | b200-transplant-baseline | decode B=1 in=8192 out=128 | ollama | ollama_std | 15.45 ms/step | 64.7 | n/a | ollama |
| 2026-07-17 | `7d9db50` | b200-transplant-baseline | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 14.37 ms/step | 69.6 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `dc400a0` | pp non-aligned 4000 vs power2 4096 | prefill B=1 in=4000 | omoe | eager_hybrid | 1072.47 ms | 3729.7 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `dc400a0` | pp non-aligned 4000 vs power2 4096 | prefill B=1 in=4096 | omoe | eager_hybrid | 1125.23 ms | 3640.1 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `dc400a0` | post-fix h2h: salt/trial + splitK NaN guard; omoe-graph | prefill B=1 in=4096 | ollama | ollama_std | 904.72 ms | 4527.4 | n/a | ollama |
| 2026-07-17 | `dc400a0` | post-fix h2h: salt/trial + splitK NaN guard; omoe-graph | prefill B=1 in=4096 | omoe-graph | ollama_std | 1046.19 ms | 3915.2 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `dc400a0` | post-fix h2h: salt/trial + splitK NaN guard; omoe-graph | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.89 ms/step | 67.2 | n/a | ollama |
| 2026-07-17 | `dc400a0` | post-fix h2h: salt/trial + splitK NaN guard; omoe-graph | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 13.45 ms/step | 74.3 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `dc400a0` | post-fix h2h: salt/trial + splitK NaN guard; omoe-graph | prefill B=1 in=8192 | ollama | ollama_std | 1935.76 ms | 4231.9 | n/a | ollama |
| 2026-07-17 | `dc400a0` | post-fix h2h: salt/trial + splitK NaN guard; omoe-graph | prefill B=1 in=8192 | omoe-graph | ollama_std | 2302.23 ms | 3558.3 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `dc400a0` | post-fix h2h: salt/trial + splitK NaN guard; omoe-graph | decode B=1 in=8192 out=128 | ollama | ollama_std | 15.25 ms/step | 65.6 | n/a | ollama |
| 2026-07-17 | `dc400a0` | post-fix h2h: salt/trial + splitK NaN guard; omoe-graph | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 14.17 ms/step | 70.6 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `dc400a0` | CLEAN rebaseline: unique salt/trial; no concurrent GPU load | prefill B=1 in=4096 | ollama | ollama_std | 976.00 ms | 4196.7 | n/a | ollama |
| 2026-07-17 | `dc400a0` | CLEAN rebaseline: unique salt/trial; no concurrent GPU load | decode B=1 in=4096 out=128 | ollama | ollama_std | 15.06 ms/step | 66.4 | n/a | ollama |
| 2026-07-17 | `dc400a0` | CLEAN rebaseline: unique salt/trial; no concurrent GPU load | prefill B=1 in=8192 | ollama | ollama_std | 1906.25 ms | 4297.4 | n/a | ollama |
| 2026-07-17 | `dc400a0` | CLEAN rebaseline: unique salt/trial; no concurrent GPU load | decode B=1 in=8192 out=128 | ollama | ollama_std | 15.07 ms/step | 66.4 | n/a | ollama |
| 2026-07-17 | `dc400a0` | rebaseline: unique salt per trial (no PP cache pollution) | prefill B=1 in=4096 | ollama | ollama_std | 2396.75 ms | 1709.0 | n/a | ollama |
| 2026-07-17 | `dc400a0` | rebaseline: unique salt per trial (no PP cache pollution) | prefill B=1 in=4096 | omoe | ollama_std | 1088.24 ms | 3763.9 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `dc400a0` | rebaseline: unique salt per trial (no PP cache pollution) | decode B=1 in=4096 out=128 | ollama | ollama_std | 40.70 ms/step | 24.6 | n/a | ollama |
| 2026-07-17 | `dc400a0` | rebaseline: unique salt per trial (no PP cache pollution) | decode B=1 in=4096 out=128 | omoe | ollama_std | 34.42 ms/step | 29.0 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `dc400a0` | rebaseline: unique salt per trial (no PP cache pollution) | prefill B=1 in=8192 | ollama | ollama_std | 6336.63 ms | 1292.8 | n/a | ollama |
| 2026-07-17 | `dc400a0` | rebaseline: unique salt per trial (no PP cache pollution) | prefill B=1 in=8192 | omoe | ollama_std | 2680.78 ms | 3055.8 | n/a | 2.13.0+cu130 |
| 2026-07-17 | `dc400a0` | rebaseline: unique salt per trial (no PP cache pollution) | decode B=1 in=8192 out=128 | ollama | ollama_std | 45.74 ms/step | 21.9 | n/a | ollama |
| 2026-07-17 | `dc400a0` | rebaseline: unique salt per trial (no PP cache pollution) | decode B=1 in=8192 out=128 | omoe | ollama_std | 35.45 ms/step | 28.2 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[3000, 5000, 8000] n_gen=128 | prefill B=1 in=3000 | omoe | graph | 21.64 ms | 138638.5 | n/a | 2.11.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[3000, 5000, 8000] n_gen=128 | prefill B=1 in=3000 | sglang | default | 21.83 ms | 137432.5 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[3000, 5000, 8000] n_gen=128 | decode B=1 in=3000 out=128 | omoe | graph | 2.81 ms/step | 356.5 | n/a | 2.11.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[3000, 5000, 8000] n_gen=128 | decode B=1 in=3000 out=128 | sglang | default | 3.43 ms/step | 291.4 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[3000, 5000, 8000] n_gen=128 | prefill B=1 in=5000 | omoe | graph | 38.32 ms | 130494.8 | n/a | 2.11.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[3000, 5000, 8000] n_gen=128 | prefill B=1 in=5000 | sglang | default | 36.38 ms | 137419.6 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[3000, 5000, 8000] n_gen=128 | decode B=1 in=5000 out=128 | omoe | graph | 2.93 ms/step | 341.8 | n/a | 2.11.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[3000, 5000, 8000] n_gen=128 | decode B=1 in=5000 out=128 | sglang | default | 4.01 ms/step | 249.7 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[3000, 5000, 8000] n_gen=128 | prefill B=1 in=8000 | omoe | graph | 67.30 ms | 118869.2 | n/a | 2.11.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[3000, 5000, 8000] n_gen=128 | prefill B=1 in=8000 | sglang | default | 69.47 ms | 115153.2 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[3000, 5000, 8000] n_gen=128 | decode B=1 in=8000 out=128 | omoe | graph | 3.00 ms/step | 333.3 | n/a | 2.11.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[3000, 5000, 8000] n_gen=128 | decode B=1 in=8000 out=128 | sglang | default | 3.32 ms/step | 300.9 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=4096 | omoe | graph | 30.43 ms | 134606.6 | n/a | 2.11.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=4096 | sglang | default | 29.57 ms | 138531.2 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=4096 out=128 | omoe | graph | 2.99 ms/step | 334.3 | n/a | 2.11.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=4096 out=128 | sglang | default | 5.35 ms/step | 186.8 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=8192 | omoe | graph | 68.12 ms | 120256.7 | n/a | 2.11.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=8192 | sglang | default | 65.46 ms | 125142.8 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=8192 out=128 | omoe | graph | 3.13 ms/step | 319.8 | n/a | 2.11.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=8192 out=128 | sglang | default | 7.47 ms/step | 133.9 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=4096 | omoe | graph | 37.89 ms | 108115.0 | n/a | 2.11.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=4096 | sglang | default | 29.17 ms | 140403.0 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=4096 out=128 | omoe | graph | 2.83 ms/step | 352.8 | n/a | 2.11.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=4096 out=128 | sglang | default | 3.56 ms/step | 281.0 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=8192 | omoe | graph | 83.06 ms | 98621.6 | n/a | 2.11.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | prefill B=1 in=8192 | sglang | default | 63.40 ms | 129220.2 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=8192 out=128 | omoe | graph | 2.98 ms/step | 335.8 | n/a | 2.11.0+cu130 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen3 depths=[4096, 8192] n_gen=128 | decode B=1 in=8192 out=128 | sglang | default | 3.24 ms/step | 308.5 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen35 depths=[4096, 8192] n_gen=128 | prefill B=1 in=4096 | sglang | default | 47.26 ms | 86675.3 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen35 depths=[4096, 8192] n_gen=128 | decode B=1 in=4096 out=128 | sglang | default | 3.33 ms/step | 300.7 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen35 depths=[4096, 8192] n_gen=128 | prefill B=1 in=8192 | sglang | default | 44.53 ms | 183959.1 | n/a | 0.5.15 |
| 2026-07-16 | `b82c5b0` | bench_pp_tg arch=qwen35 depths=[4096, 8192] n_gen=128 | decode B=1 in=8192 out=128 | sglang | default | 3.40 ms/step | 294.5 | n/a | 0.5.15 |
| 2026-07-16 | `50d64b1` | qwen3-4b-war-peace-serving-metrics | prefill B=1 in=25 | omoe | serving_graph_ignore_eos | 3.26 ms | 7678.1 | not-run | — |
| 2026-07-16 | `50d64b1` | qwen3-4b-war-peace-serving-metrics | prefill B=1 in=25 | omoe | serving_graph_eos | 3.24 ms | 7722.4 | not-run | — |
| 2026-07-16 | `50d64b1` | qwen3-4b-war-peace-serving-metrics | decode B=1 in=25 out=1600 | omoe | serving_graph_ignore_eos | 2.80 ms/step | 356.8 | not-run | — |
| 2026-07-16 | `50d64b1` | qwen3-4b-war-peace-serving-metrics | decode B=1 in=25 out=1600 | omoe | serving_graph_eos | 2.79 ms/step | 357.8 | not-run | — |
| 2026-07-16 | `50d64b1` | qwen3-4b-pp-tg-8k | prefill B=1 in=3000 | omoe | graph_prefill | 27.36 ms | 109634.8 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `50d64b1` | qwen3-4b-pp-tg-8k | prefill B=1 in=3000 | sglang | default | 22.55 ms | 133066.2 | n/a | 0.5.15 |
| 2026-07-16 | `50d64b1` | qwen3-4b-pp-tg-8k | decode B=1 in=3000 out=128 | omoe | batched_graph | 2.79 ms/step | 358.3 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `50d64b1` | qwen3-4b-pp-tg-8k | decode B=1 in=3000 out=128 | sglang | default | 3.49 ms/step | 286.7 | n/a | 0.5.15 |
| 2026-07-16 | `50d64b1` | qwen3-4b-pp-tg-8k | prefill B=1 in=5000 | omoe | graph_prefill | 48.82 ms | 102422.5 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `50d64b1` | qwen3-4b-pp-tg-8k | prefill B=1 in=5000 | sglang | default | 36.85 ms | 135692.3 | n/a | 0.5.15 |
| 2026-07-16 | `50d64b1` | qwen3-4b-pp-tg-8k | decode B=1 in=5000 out=128 | omoe | batched_graph | 2.87 ms/step | 348.6 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `50d64b1` | qwen3-4b-pp-tg-8k | decode B=1 in=5000 out=128 | sglang | default | 3.51 ms/step | 284.7 | n/a | 0.5.15 |
| 2026-07-16 | `50d64b1` | qwen3-4b-pp-tg-8k | prefill B=1 in=8000 | omoe | graph_prefill | 82.28 ms | 97226.6 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `50d64b1` | qwen3-4b-pp-tg-8k | prefill B=1 in=8000 | sglang | default | 63.45 ms | 126088.9 | n/a | 0.5.15 |
| 2026-07-16 | `50d64b1` | qwen3-4b-pp-tg-8k | decode B=1 in=8000 out=128 | omoe | batched_graph | 2.96 ms/step | 337.8 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `50d64b1` | qwen3-4b-pp-tg-8k | decode B=1 in=8000 out=128 | sglang | default | 3.79 ms/step | 263.9 | n/a | 0.5.15 |
| 2026-07-16 | `35f9200` | in-graph argmax (sync-free generate) | prefill B=1 in=4096 | ollama | ollama_std | 366.17 ms | 11186.2 | n/a | ollama |
| 2026-07-16 | `35f9200` | in-graph argmax (sync-free generate) | prefill B=1 in=4096 | omoe-graph | ollama_std | 1090.05 ms | 3757.6 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `35f9200` | in-graph argmax (sync-free generate) | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.88 ms/step | 67.2 | n/a | ollama |
| 2026-07-16 | `35f9200` | in-graph argmax (sync-free generate) | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 13.97 ms/step | 71.6 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `35f9200` | in-graph argmax (sync-free generate) | prefill B=1 in=8192 | ollama | ollama_std | 389.45 ms | 21035.0 | n/a | ollama |
| 2026-07-16 | `35f9200` | in-graph argmax (sync-free generate) | prefill B=1 in=8192 | omoe-graph | ollama_std | 2406.17 ms | 3404.6 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `35f9200` | in-graph argmax (sync-free generate) | decode B=1 in=8192 out=128 | ollama | ollama_std | 15.24 ms/step | 65.6 | n/a | ollama |
| 2026-07-16 | `35f9200` | in-graph argmax (sync-free generate) | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 14.57 ms/step | 68.6 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6d4d77c` | split-K flash-decode 8k confirm | prefill B=1 in=8192 | ollama | ollama_std | 377.60 ms | 21694.8 | n/a | ollama |
| 2026-07-16 | `6d4d77c` | split-K flash-decode 8k confirm | prefill B=1 in=8192 | omoe-graph | ollama_std | 2575.58 ms | 3180.6 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6d4d77c` | split-K flash-decode 8k confirm | decode B=1 in=8192 out=128 | ollama | ollama_std | 15.08 ms/step | 66.3 | n/a | ollama |
| 2026-07-16 | `6d4d77c` | split-K flash-decode 8k confirm | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 14.89 ms/step | 67.2 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6d4d77c` | split-K flash-decode attention | prefill B=1 in=4096 | ollama | ollama_std | 382.10 ms | 10719.7 | n/a | ollama |
| 2026-07-16 | `6d4d77c` | split-K flash-decode attention | prefill B=1 in=4096 | omoe-graph | ollama_std | 1024.70 ms | 3997.3 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6d4d77c` | split-K flash-decode attention | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.45 ms/step | 69.2 | n/a | ollama |
| 2026-07-16 | `6d4d77c` | split-K flash-decode attention | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 13.99 ms/step | 71.5 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6d4d77c` | split-K flash-decode attention | prefill B=1 in=8192 | ollama | ollama_std | 391.04 ms | 20949.3 | n/a | ollama |
| 2026-07-16 | `6d4d77c` | split-K flash-decode attention | prefill B=1 in=8192 | omoe-graph | ollama_std | 2579.00 ms | 3176.4 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6d4d77c` | split-K flash-decode attention | decode B=1 in=8192 out=128 | ollama | ollama_std | 14.60 ms/step | 68.5 | n/a | ollama |
| 2026-07-16 | `6d4d77c` | split-K flash-decode attention | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 15.05 ms/step | 66.4 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `4cf6498` | flash-decode attention | prefill B=1 in=4096 | ollama | ollama_std | 353.41 ms | 11589.8 | n/a | ollama |
| 2026-07-16 | `4cf6498` | flash-decode attention | prefill B=1 in=4096 | omoe-graph | ollama_std | 1050.44 ms | 3899.3 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `4cf6498` | flash-decode attention | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.93 ms/step | 67.0 | n/a | ollama |
| 2026-07-16 | `4cf6498` | flash-decode attention | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 16.61 ms/step | 60.2 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `4cf6498` | flash-decode attention | prefill B=1 in=8192 | ollama | ollama_std | 375.42 ms | 21820.7 | n/a | ollama |
| 2026-07-16 | `4cf6498` | flash-decode attention | prefill B=1 in=8192 | omoe-graph | ollama_std | 2467.04 ms | 3320.6 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `4cf6498` | flash-decode attention | decode B=1 in=8192 out=128 | ollama | ollama_std | 14.98 ms/step | 66.7 | n/a | ollama |
| 2026-07-16 | `4cf6498` | flash-decode attention | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 19.09 ms/step | 52.4 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `89db226` | 4k confirm omoe vs ollama edge | prefill B=1 in=4096 | ollama | ollama_std | 369.51 ms | 11084.9 | n/a | ollama |
| 2026-07-16 | `89db226` | 4k confirm omoe vs ollama edge | prefill B=1 in=4096 | omoe-graph | ollama_std | 1120.31 ms | 3656.1 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `89db226` | 4k confirm omoe vs ollama edge | decode B=1 in=4096 out=128 | ollama | ollama_std | 15.10 ms/step | 66.2 | n/a | ollama |
| 2026-07-16 | `89db226` | 4k confirm omoe vs ollama edge | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 14.96 ms/step | 66.9 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `89db226` | fused rmsnorm_gated (GDN) + flashinfer norms | prefill B=1 in=4096 | ollama | ollama_std | 362.94 ms | 11285.8 | n/a | ollama |
| 2026-07-16 | `89db226` | fused rmsnorm_gated (GDN) + flashinfer norms | prefill B=1 in=4096 | omoe-graph | ollama_std | 1062.39 ms | 3855.5 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `89db226` | fused rmsnorm_gated (GDN) + flashinfer norms | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.95 ms/step | 66.9 | n/a | ollama |
| 2026-07-16 | `89db226` | fused rmsnorm_gated (GDN) + flashinfer norms | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 14.78 ms/step | 67.7 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `89db226` | fused rmsnorm_gated (GDN) + flashinfer norms | prefill B=1 in=8192 | ollama | ollama_std | 372.36 ms | 22000.3 | n/a | ollama |
| 2026-07-16 | `89db226` | fused rmsnorm_gated (GDN) + flashinfer norms | prefill B=1 in=8192 | omoe-graph | ollama_std | 2613.32 ms | 3134.7 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `89db226` | fused rmsnorm_gated (GDN) + flashinfer norms | decode B=1 in=8192 out=128 | ollama | ollama_std | 15.22 ms/step | 65.7 | n/a | ollama |
| 2026-07-16 | `89db226` | fused rmsnorm_gated (GDN) + flashinfer norms | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 16.02 ms/step | 62.4 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `e1e4d4e` | flashinfer gemma_rmsnorm swap (static path) | prefill B=1 in=4096 | omoe-graph | ollama_std | 1031.99 ms | 3969.0 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `e1e4d4e` | flashinfer gemma_rmsnorm swap (static path) | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 14.91 ms/step | 67.1 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `e1e4d4e` | flashinfer gemma_rmsnorm swap (static path) | prefill B=1 in=8192 | omoe-graph | ollama_std | 2523.97 ms | 3245.7 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `e1e4d4e` | flashinfer gemma_rmsnorm swap (static path) | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 16.32 ms/step | 61.3 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `2a9728c` | GDN fused 8k tighten | prefill B=1 in=8192 | omoe-graph | ollama_std | 2566.88 ms | 3191.4 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `2a9728c` | GDN fused 8k tighten | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 17.42 ms/step | 57.4 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `2a9728c` | GDN fused A/B tighten | prefill B=1 in=4096 | omoe-graph | ollama_std | 1043.30 ms | 3926.0 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `2a9728c` | GDN fused A/B tighten | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 15.92 ms/step | 62.8 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `2a9728c` | GDN Triton fused recurrent decode | prefill B=1 in=4096 | ollama | ollama_std | 386.70 ms | 10592.2 | n/a | ollama |
| 2026-07-16 | `2a9728c` | GDN Triton fused recurrent decode | prefill B=1 in=4096 | omoe-graph | ollama_std | 1057.34 ms | 3873.9 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `2a9728c` | GDN Triton fused recurrent decode | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.67 ms/step | 68.2 | n/a | ollama |
| 2026-07-16 | `2a9728c` | GDN Triton fused recurrent decode | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 16.01 ms/step | 62.5 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `2a9728c` | GDN Triton fused recurrent decode | prefill B=1 in=8192 | ollama | ollama_std | 380.59 ms | 21524.3 | n/a | ollama |
| 2026-07-16 | `2a9728c` | GDN Triton fused recurrent decode | prefill B=1 in=8192 | omoe-graph | ollama_std | 2619.55 ms | 3127.3 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `2a9728c` | GDN Triton fused recurrent decode | decode B=1 in=8192 out=128 | ollama | ollama_std | 15.38 ms/step | 65.0 | n/a | ollama |
| 2026-07-16 | `2a9728c` | GDN Triton fused recurrent decode | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 17.59 ms/step | 56.8 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `90fd2bd` | graph manual-GQA attn (bmm, no repeat_interleave, fp32 softmax) | prefill B=1 in=4096 | ollama | ollama_std | 368.81 ms | 11105.9 | n/a | ollama |
| 2026-07-16 | `90fd2bd` | graph manual-GQA attn (bmm, no repeat_interleave, fp32 softmax) | prefill B=1 in=4096 | omoe-graph | ollama_std | 1067.39 ms | 3837.4 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `90fd2bd` | graph manual-GQA attn (bmm, no repeat_interleave, fp32 softmax) | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.91 ms/step | 67.1 | n/a | ollama |
| 2026-07-16 | `90fd2bd` | graph manual-GQA attn (bmm, no repeat_interleave, fp32 softmax) | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 16.21 ms/step | 61.7 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `90fd2bd` | graph manual-GQA attn (bmm, no repeat_interleave, fp32 softmax) | prefill B=1 in=8192 | ollama | ollama_std | 377.03 ms | 21727.9 | n/a | ollama |
| 2026-07-16 | `90fd2bd` | graph manual-GQA attn (bmm, no repeat_interleave, fp32 softmax) | prefill B=1 in=8192 | omoe-graph | ollama_std | 2564.83 ms | 3194.0 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `90fd2bd` | graph manual-GQA attn (bmm, no repeat_interleave, fp32 softmax) | decode B=1 in=8192 out=128 | ollama | ollama_std | 15.20 ms/step | 65.8 | n/a | ollama |
| 2026-07-16 | `90fd2bd` | graph manual-GQA attn (bmm, no repeat_interleave, fp32 softmax) | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 17.34 ms/step | 57.7 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `4f32332` | graph enable_gqa (drop repeat_interleave) | prefill B=1 in=4096 | ollama | ollama_std | 339.90 ms | 12050.5 | n/a | ollama |
| 2026-07-16 | `4f32332` | graph enable_gqa (drop repeat_interleave) | prefill B=1 in=4096 | omoe-graph | ollama_std | 979.12 ms | 4183.4 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `4f32332` | graph enable_gqa (drop repeat_interleave) | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.46 ms/step | 69.2 | n/a | ollama |
| 2026-07-16 | `4f32332` | graph enable_gqa (drop repeat_interleave) | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 19.44 ms/step | 51.5 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `4f32332` | graph enable_gqa (drop repeat_interleave) | prefill B=1 in=8192 | ollama | ollama_std | 357.95 ms | 22885.6 | n/a | ollama |
| 2026-07-16 | `4f32332` | graph enable_gqa (drop repeat_interleave) | prefill B=1 in=8192 | omoe-graph | ollama_std | 2284.31 ms | 3586.2 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `4f32332` | graph enable_gqa (drop repeat_interleave) | decode B=1 in=8192 out=128 | ollama | ollama_std | 13.82 ms/step | 72.4 | n/a | ollama |
| 2026-07-16 | `4f32332` | graph enable_gqa (drop repeat_interleave) | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 24.08 ms/step | 41.5 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama (fixed mode key) | prefill B=1 in=4096 | ollama | ollama_std | 349.01 ms | 11736.2 | n/a | ollama |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama (fixed mode key) | prefill B=1 in=4096 | omoe | ollama_std | 1004.89 ms | 4076.1 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama (fixed mode key) | prefill B=1 in=4096 | omoe-graph | ollama_std | 989.96 ms | 4137.5 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama (fixed mode key) | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.56 ms/step | 68.7 | n/a | ollama |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama (fixed mode key) | decode B=1 in=4096 out=128 | omoe | ollama_std | 29.09 ms/step | 34.4 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama (fixed mode key) | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 17.86 ms/step | 56.0 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama (fixed mode key) | prefill B=1 in=8192 | ollama | ollama_std | 356.60 ms | 22972.3 | n/a | ollama |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama (fixed mode key) | prefill B=1 in=8192 | omoe | ollama_std | 2568.85 ms | 3189.0 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama (fixed mode key) | prefill B=1 in=8192 | omoe-graph | ollama_std | 2361.91 ms | 3468.4 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama (fixed mode key) | decode B=1 in=8192 out=128 | ollama | ollama_std | 13.86 ms/step | 72.2 | n/a | ollama |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama (fixed mode key) | decode B=1 in=8192 out=128 | omoe | ollama_std | 33.99 ms/step | 29.4 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama (fixed mode key) | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 23.33 ms/step | 42.9 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama | prefill B=1 in=4096 | ollama | ollama_std | 342.44 ms | 11961.3 | n/a | ollama |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama | prefill B=1 in=4096 | omoe | ollama_std | 982.21 ms | 4170.2 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama | prefill B=1 in=4096 | omoe-graph | ollama_std | 1000.13 ms | 4095.5 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.43 ms/step | 69.3 | n/a | ollama |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama | decode B=1 in=4096 out=128 | omoe | ollama_std | 29.65 ms/step | 33.7 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama | decode B=1 in=4096 out=128 | omoe-graph | ollama_std | 18.61 ms/step | 53.7 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama | prefill B=1 in=8192 | ollama | ollama_std | 348.92 ms | 23477.9 | n/a | ollama |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama | prefill B=1 in=8192 | omoe | ollama_std | 2452.72 ms | 3340.0 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama | prefill B=1 in=8192 | omoe-graph | ollama_std | 2361.37 ms | 3469.2 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama | decode B=1 in=8192 out=128 | ollama | ollama_std | 13.92 ms/step | 71.8 | n/a | ollama |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama | decode B=1 in=8192 out=128 | omoe | ollama_std | 32.86 ms/step | 30.4 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `6118fc7` | graph-decode CUDA-graph vs eager vs ollama | decode B=1 in=8192 out=128 | omoe-graph | ollama_std | 24.19 ms/step | 41.3 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | GPU vs GPU ollama-std after user install | prefill B=1 in=4096 | ollama | ollama_std | 350.22 ms | 11695.5 | n/a | ollama |
| 2026-07-16 | `50d64b1` | GPU vs GPU ollama-std after user install | prefill B=1 in=4096 | omoe | ollama_std | 1046.81 ms | 3912.8 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | GPU vs GPU ollama-std after user install | decode B=1 in=4096 out=128 | ollama | ollama_std | 14.63 ms/step | 68.3 | n/a | ollama |
| 2026-07-16 | `50d64b1` | GPU vs GPU ollama-std after user install | decode B=1 in=4096 out=128 | omoe | ollama_std | 30.47 ms/step | 32.8 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | GPU vs GPU ollama-std after user install | prefill B=1 in=8192 | ollama | ollama_std | 349.04 ms | 23470.2 | n/a | ollama |
| 2026-07-16 | `50d64b1` | GPU vs GPU ollama-std after user install | prefill B=1 in=8192 | omoe | ollama_std | 2608.12 ms | 3141.0 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | GPU vs GPU ollama-std after user install | decode B=1 in=8192 out=128 | ollama | ollama_std | 15.07 ms/step | 66.3 | n/a | ollama |
| 2026-07-16 | `50d64b1` | GPU vs GPU ollama-std after user install | decode B=1 in=8192 out=128 | omoe | ollama_std | 34.77 ms/step | 28.8 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std Hello-world pack; Ollama CPU on WSL | prefill B=1 in=4096 | ollama | ollama_std | 13388.74 ms | 305.9 | n/a | ollama |
| 2026-07-16 | `50d64b1` | ollama-std Hello-world pack; Ollama CPU on WSL | prefill B=1 in=4096 | omoe | ollama_std | 978.89 ms | 4184.3 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std Hello-world pack; Ollama CPU on WSL | decode B=1 in=4096 out=128 | ollama | ollama_std | 81.63 ms/step | 12.3 | n/a | ollama |
| 2026-07-16 | `50d64b1` | ollama-std Hello-world pack; Ollama CPU on WSL | decode B=1 in=4096 out=128 | omoe | ollama_std | 30.63 ms/step | 32.6 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std Hello-world pack; Ollama CPU on WSL | prefill B=1 in=8192 | ollama | ollama_std | 15180.22 ms | 539.6 | n/a | ollama |
| 2026-07-16 | `50d64b1` | ollama-std Hello-world pack; Ollama CPU on WSL | prefill B=1 in=8192 | omoe | ollama_std | 2436.79 ms | 3361.8 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std Hello-world pack; Ollama CPU on WSL | decode B=1 in=8192 out=128 | ollama | ollama_std | 87.01 ms/step | 11.5 | n/a | ollama |
| 2026-07-16 | `50d64b1` | ollama-std Hello-world pack; Ollama CPU on WSL | decode B=1 in=8192 out=128 | omoe | ollama_std | 32.13 ms/step | 31.1 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std; Hello-world pack; Ollama CPU on WSL | prefill B=1 in=4096 | omoe | ollama_std | 1027.22 ms | 3987.5 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std; Hello-world pack; Ollama CPU on WSL | decode B=1 in=4096 out=128 | omoe | ollama_std | 29.84 ms/step | 33.5 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std; Hello-world pack; Ollama CPU on WSL | prefill B=1 in=8192 | omoe | ollama_std | 2496.20 ms | 3281.8 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std; Hello-world pack; Ollama CPU on WSL | decode B=1 in=8192 out=128 | omoe | ollama_std | 32.52 ms/step | 30.7 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std timers; Ollama may be CPU on this WSL | prefill B=1 in=4096 | omoe | ollama_std | 983.72 ms | 4163.8 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std timers; Ollama may be CPU on this WSL | decode B=1 in=4096 out=128 | omoe | ollama_std | 29.55 ms/step | 33.8 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std timers; Ollama may be CPU on this WSL | prefill B=1 in=8192 | omoe | ollama_std | 2463.30 ms | 3325.6 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std timers; Ollama may be CPU on this WSL | decode B=1 in=8192 out=128 | omoe | ollama_std | 31.33 ms/step | 31.9 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std vs omoe Qwen3.5-2B 4k/8k | prefill B=1 in=4096 | omoe | ollama_std | 1019.82 ms | 4016.4 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std vs omoe Qwen3.5-2B 4k/8k | decode B=1 in=4096 out=128 | omoe | ollama_std | 30.29 ms/step | 33.0 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std vs omoe Qwen3.5-2B 4k/8k | prefill B=1 in=8192 | omoe | ollama_std | 2557.91 ms | 3202.6 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | ollama-std vs omoe Qwen3.5-2B 4k/8k | decode B=1 in=8192 out=128 | omoe | ollama_std | 32.10 ms/step | 31.2 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | pp-tg-4k8k Qwen3.5-2B rtx5070 | prefill B=1 in=4096 | omoe | eager_hybrid | 946.56 ms | 4327.3 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | pp-tg-4k8k Qwen3.5-2B rtx5070 | decode B=1 in=4096 out=128 | omoe | eager_hybrid | 29.31 ms/step | 34.1 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | pp-tg-4k8k Qwen3.5-2B rtx5070 | prefill B=1 in=8192 | omoe | eager_hybrid | 2402.71 ms | 3409.5 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `50d64b1` | pp-tg-4k8k Qwen3.5-2B rtx5070 | decode B=1 in=8192 out=128 | omoe | eager_hybrid | 31.16 ms/step | 32.1 | n/a | 2.13.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=1 in=64 | omoe | graph_prefill | 3.25 ms | 19692.4 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=1 in=64 | sglang | one_batch | 7.14 ms | 8959.5 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=1 in=128 | omoe | graph_prefill | 3.63 ms | 35219.1 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=1 in=128 | sglang | one_batch | 6.65 ms | 19243.8 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=1 in=256 | omoe | graph_prefill | 4.25 ms | 60257.5 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=1 in=256 | sglang | one_batch | 7.80 ms | 32810.7 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=1 in=2048 | omoe | graph_prefill | 18.01 ms | 113705.0 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=1 in=2048 | sglang | one_batch | 15.44 ms | 132615.5 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=1 in=4096 | omoe | graph_prefill | 38.46 ms | 106488.6 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=1 in=4096 | sglang | one_batch | 30.20 ms | 135644.3 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=16 in=64 | omoe | batched_eager_prefill | 474.10 ms | 2159.9 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=16 in=64 | sglang | one_batch | 9.20 ms | 111287.1 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=16 in=128 | omoe | batched_eager_prefill | 464.49 ms | 4409.1 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=16 in=128 | sglang | one_batch | 14.56 ms | 140701.9 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=16 in=256 | omoe | batched_eager_prefill | 470.10 ms | 8713.0 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=16 in=256 | sglang | one_batch | 26.49 ms | 154619.0 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=16 in=2048 | omoe | batched_eager_prefill | 581.39 ms | 56361.7 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=16 in=2048 | sglang | one_batch | 212.91 ms | 153904.5 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=16 in=4096 | omoe | batched_eager_prefill | 1208.94 ms | 54209.4 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=16 in=4096 | sglang | one_batch | 455.05 ms | 144020.7 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=64 in=64 | omoe | batched_eager_prefill | 1612.89 ms | 2539.5 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=64 in=64 | sglang | one_batch | 28.60 ms | 143217.4 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=64 in=128 | omoe | batched_eager_prefill | 1876.49 ms | 4365.6 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=64 in=128 | sglang | one_batch | 51.64 ms | 158633.3 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=64 in=256 | omoe | batched_eager_prefill | 1912.76 ms | 8565.6 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=64 in=256 | sglang | one_batch | 100.75 ms | 162612.8 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=64 in=2048 | omoe | batched_eager_prefill | 2326.06 ms | 56349.5 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=64 in=2048 | sglang | one_batch | 875.45 ms | 149719.0 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=64 in=4096 | omoe | batched_eager_prefill | 4833.06 ms | 54239.8 | not-run | 2.11.0+cu130 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-prefill-matrix | prefill B=64 in=4096 | sglang | one_batch | 1862.36 ms | 140759.4 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=1 in=64 out=256 | omoe | fair_distinct_decode | 2.67 ms/step | 375.1 | — | — |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=1 in=64 out=256 | omoe | fair_distinct_decode+flashinfer_swiglu | 2.65 ms/step | 378.0 | — | — |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=1 in=64 out=256 | sglang | one_batch_distinct | 3.28 ms/step | 304.9 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=1 in=2048 out=64 | omoe | fair_distinct_decode | 2.78 ms/step | 359.7 | — | — |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=1 in=2048 out=64 | omoe | fair_distinct_decode+flashinfer_swiglu | 2.75 ms/step | 363.9 | — | — |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=1 in=2048 out=64 | sglang | one_batch_distinct | 3.10 ms/step | 322.9 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=16 in=64 out=256 | omoe | fair_distinct_decode | 3.15 ms/step | 5081.1 | — | — |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=16 in=64 out=256 | omoe | fair_distinct_decode+flashinfer_swiglu | 2.99 ms/step | 5350.7 | — | — |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=16 in=64 out=256 | sglang | one_batch_distinct | 3.09 ms/step | 5175.4 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=16 in=2048 out=64 | omoe | fair_distinct_decode | 3.79 ms/step | 4222.5 | — | — |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=16 in=2048 out=64 | omoe | fair_distinct_decode+flashinfer_swiglu | 3.63 ms/step | 4411.5 | — | — |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=16 in=2048 out=64 | sglang | one_batch_distinct | 4.06 ms/step | 3941.0 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=64 in=64 out=256 | omoe | fair_distinct_decode | 3.64 ms/step | 17596.7 | — | — |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=64 in=64 out=256 | omoe | fair_distinct_decode+flashinfer_swiglu | 3.48 ms/step | 18407.2 | — | — |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=64 in=64 out=256 | sglang | one_batch_distinct | 3.92 ms/step | 16344.2 | n/a | 0.5.15 |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=64 in=2048 out=64 | omoe | fair_distinct_decode | 6.35 ms/step | 10071.6 | — | — |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=64 in=2048 out=64 | omoe | fair_distinct_decode+flashinfer_swiglu | 6.20 ms/step | 10316.6 | — | — |
| 2026-07-16 | `53acc0b` | omoe-vs-sglang-20260716-fair-decode | decode B=64 in=2048 out=64 | sglang | one_batch_distinct | 6.59 ms/step | 9716.5 | n/a | 0.5.15 |
| 20260714 2014Z | `829bd29` | qwen3-4b-b200-vllm-decode-coverage-corrected | decode B=1 in=64 out=256 | vllm | default | 2.54 ms/step | 393.3 | n/a | 0.25.0 |
| 20260714 2014Z | `829bd29` | qwen3-4b-b200-vllm-decode-coverage-corrected | decode B=1 in=2048 out=64 | vllm | default | 2.73 ms/step | 365.8 | n/a | 0.25.0 |
| 20260714 2014Z | `829bd29` | qwen3-4b-b200-vllm-decode-coverage-corrected | decode B=16 in=64 out=256 | vllm | default | 2.56 ms/step | 6243.5 | n/a | 0.25.0 |
| 20260714 2014Z | `829bd29` | qwen3-4b-b200-vllm-decode-coverage-corrected | decode B=16 in=2048 out=64 | vllm | default | 3.09 ms/step | 5184.6 | n/a | 0.25.0 |
| 20260714 2014Z | `829bd29` | qwen3-4b-b200-vllm-decode-coverage-corrected | decode B=64 in=64 out=256 | vllm | default | 3.12 ms/step | 20481.5 | n/a | 0.25.0 |
| 20260714 2014Z | `829bd29` | qwen3-4b-b200-vllm-decode-coverage-corrected | decode B=64 in=2048 out=64 | vllm | default | 5.03 ms/step | 12732.1 | n/a | 0.25.0 |
| 20260714 2010Z | `829bd29` | qwen3-4b-b200-vllm-decode-coverage-no-prefix-cache | decode B=1 in=64 out=256 | vllm | default | 2.56 ms/step | 390.0 | n/a | 0.25.0 |
| 20260714 2010Z | `829bd29` | qwen3-4b-b200-vllm-decode-coverage-no-prefix-cache | decode B=1 in=2048 out=64 | vllm | default | 2.86 ms/step | 349.4 | n/a | 0.25.0 |
| 20260714 2010Z | `829bd29` | qwen3-4b-b200-vllm-decode-coverage-no-prefix-cache | decode B=16 in=64 out=256 | vllm | default | 2.63 ms/step | 6089.4 | n/a | 0.25.0 |
| 20260714 2010Z | `829bd29` | qwen3-4b-b200-vllm-decode-coverage-no-prefix-cache | decode B=16 in=2048 out=64 | vllm | default | 6.76 ms/step | 2366.4 | n/a | 0.25.0 |
| 20260714 2010Z | `829bd29` | qwen3-4b-b200-vllm-decode-coverage-no-prefix-cache | decode B=64 in=64 out=256 | vllm | default | 3.19 ms/step | 20036.7 | n/a | 0.25.0 |
| 20260714 2010Z | `829bd29` | qwen3-4b-b200-vllm-decode-coverage-no-prefix-cache | decode B=64 in=2048 out=64 | vllm | default | 19.87 ms/step | 3221.2 | n/a | 0.25.0 |
| 20260714 2007Z | `829bd29` | qwen3-4b-b200-vllm-ttft-coverage | prefill B=1 in=64 | vllm | default | 8.56 ms | 7473.3 | n/a | 0.25.0 |
| 20260714 2007Z | `829bd29` | qwen3-4b-b200-vllm-ttft-coverage | prefill B=1 in=2048 | vllm | default | 21.86 ms | 93669.4 | n/a | 0.25.0 |
| 20260714 2007Z | `829bd29` | qwen3-4b-b200-vllm-ttft-coverage | prefill B=1 in=4096 | vllm | default | 36.88 ms | 111052.9 | n/a | 0.25.0 |
| 20260714 1959Z | `829bd29` | qwen3-4b-b200-coverage-matrix-vllm | decode B=1 in=64 out=256 | vllm | default | 2.57 ms/step | 389.6 | n/a | 0.25.0 |
| 20260714 1959Z | `829bd29` | qwen3-4b-b200-coverage-matrix-vllm | decode B=1 in=2048 out=64 | vllm | default | 3.30 ms/step | 303.3 | n/a | 0.25.0 |
| 20260714 1959Z | `829bd29` | qwen3-4b-b200-coverage-matrix-vllm | decode B=16 in=64 out=256 | vllm | default | 2.59 ms/step | 6183.2 | n/a | 0.25.0 |
| 20260714 1959Z | `829bd29` | qwen3-4b-b200-coverage-matrix-vllm | decode B=16 in=2048 out=64 | vllm | default | 3.11 ms/step | 5138.7 | n/a | 0.25.0 |
| 20260714 1959Z | `829bd29` | qwen3-4b-b200-coverage-matrix-vllm | decode B=64 in=64 out=256 | vllm | default | 3.14 ms/step | 20406.1 | n/a | 0.25.0 |
| 20260714 1959Z | `829bd29` | qwen3-4b-b200-coverage-matrix-vllm | decode B=64 in=2048 out=64 | vllm | default | 5.01 ms/step | 12780.3 | n/a | 0.25.0 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | prefill B=1 in=64 | omoe | graph_prefill | 3.23 ms | 19812.2 | not-run | 2.11.0+cu130 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | prefill B=1 in=64 | sglang | default | 24.71 ms | 2590.4 | n/a | 0.5.15 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=1 in=64 out=256 | omoe | batched_graph | 2.91 ms/step | 343.9 | not-run | 2.11.0+cu130 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=1 in=64 out=256 | vllm | default | SKIP | — | n/a | — |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=1 in=64 out=256 | sglang | default | 3.44 ms/step | 290.4 | n/a | 0.5.15 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | prefill B=1 in=2048 | omoe | graph_prefill | 19.19 ms | 106749.4 | not-run | 2.11.0+cu130 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | prefill B=1 in=2048 | sglang | default | 26.12 ms | 78409.0 | n/a | 0.5.15 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=1 in=2048 out=64 | omoe | batched_graph | 3.02 ms/step | 331.0 | not-run | 2.11.0+cu130 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=1 in=2048 out=64 | vllm | default | SKIP | — | n/a | — |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=1 in=2048 out=64 | sglang | default | 3.63 ms/step | 275.5 | n/a | 0.5.15 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | prefill B=1 in=4096 | omoe | graph_prefill | 38.79 ms | 105601.1 | not-run | 2.11.0+cu130 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | prefill B=16 in=64 | sglang | default | 25.37 ms | 40354.7 | n/a | 0.5.15 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=16 in=64 out=256 | omoe | batched_graph | 3.36 ms/step | 4755.1 | not-run | 2.11.0+cu130 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=16 in=64 out=256 | vllm | default | SKIP | — | n/a | — |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=16 in=64 out=256 | sglang | default | 3.43 ms/step | 4659.1 | n/a | 0.5.15 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | prefill B=16 in=2048 | sglang | default | 210.43 ms | 155720.8 | n/a | 0.5.15 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=16 in=2048 out=64 | omoe | batched_graph | 4.07 ms/step | 3927.4 | not-run | 2.11.0+cu130 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=16 in=2048 out=64 | vllm | default | SKIP | — | n/a | — |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=16 in=2048 out=64 | sglang | default | 4.01 ms/step | 3992.8 | n/a | 0.5.15 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | prefill B=64 in=64 | sglang | default | 28.92 ms | 141619.5 | n/a | 0.5.15 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=64 in=64 out=256 | omoe | batched_graph | 4.04 ms/step | 15854.1 | not-run | 2.11.0+cu130 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=64 in=64 out=256 | vllm | default | SKIP | — | n/a | — |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=64 in=64 out=256 | sglang | default | 3.63 ms/step | 17653.2 | n/a | 0.5.15 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | prefill B=64 in=2048 | sglang | default | 872.84 ms | 150167.7 | n/a | 0.5.15 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=64 in=2048 out=64 | omoe | batched_graph | 6.63 ms/step | 9658.8 | not-run | 2.11.0+cu130 |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=64 in=2048 out=64 | vllm | default | SKIP | — | n/a | — |
| 20260714 1939Z | `9787361` | qwen3-4b-b200-coverage-matrix | decode B=64 in=2048 out=64 | sglang | default | 6.11 ms/step | 10481.0 | n/a | 0.5.15 |
| 20260714 1847Z | `9107b12` | qwen3-4b-b200-long-prefill-ttft | prefill B=1 in=2048 | omoe | graph_prefill | 19.22 ms | 106570.6 | not-run | 2.11.0+cu130 |
| 20260714 1847Z | `9107b12` | qwen3-4b-b200-long-prefill-ttft | decode B=1 in=2048 out=64 | omoe | batched_graph | 3.02 ms/step | 330.7 | not-run | 2.11.0+cu130 |
| 20260714 1847Z | `9107b12` | qwen3-4b-b200-long-prefill-ttft | prefill B=1 in=4096 | omoe | graph_prefill | 37.88 ms | 108140.6 | not-run | 2.11.0+cu130 |
| 20260714 1847Z | `9107b12` | qwen3-4b-b200-long-prefill-ttft | decode B=1 in=4096 out=64 | omoe | batched_graph | 3.08 ms/step | 324.6 | not-run | 2.11.0+cu130 |

## Checklist (after each omoe update)

- [ ] `python -m omoe.models.qwen3.gate 128` PASS on the candidate config
- [ ] `python -m omoe.models.qwen3.gate --negative-control` → CONTROL PASS
- [ ] `scripts/bench_progress.sh --omoe-only` (or full) appended a row
- [ ] `scripts/bench_progress.sh --matrix` for shape-sensitive claims
- [ ] Latest snapshot shows ms/tok vs SGLang/vLLM (target: close the gap)
- [ ] EXPERIENCE.md line if this was a dispatched task outcome

Raw ledger: [`progress.jsonl`](progress.jsonl). Calibration context:
[`CALIBRATION.md`](CALIBRATION.md).
