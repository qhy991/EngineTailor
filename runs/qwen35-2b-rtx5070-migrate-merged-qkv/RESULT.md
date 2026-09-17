# RESULT — qwen35-2b-rtx5070-migrate-merged-qkv

**Date:** 2026-07-22  
**Tip:** `8cf7816`  
**Verdict:** **STOP** — merged QKV GEMM is **flat/regress** vs split on Qwen3.5 shapes; no stride-generic SGL consumer on tip (prelude fused path N/A under partial RoPE).

## Evidence

### Microbench (`scratch/bench_merged_qkv_gemm.py`, CUDA-event style host timer)
Qwen3.5 full-attn: K=2048, 6 layers.

| M | Nq | split ms | merged ms | +3×contig | Δ merged−split |
|---:|---:|---:|---:|---:|---:|
| 4096 | 2048 | 1.614 | 1.623 | 1.845 | **+0.05** |
| 8192 | 2048 | (log) | | | ~flat |
| 4096 | **4096** (q_gate) | 2.675 | 2.756 | 3.087 | **+0.48** |
| 8192 | 4096 | (log) | | | regress |

Merge alone does not win; forcing `.contiguous()` for FI-style consumers eats more.

### Consumer dependency
- Tip `model_qwen35.py`: no SGL prelude flags at archive time on this branch.
- Prelude sibling: fused `rope_store` **FAIL** (`rope_dim` 64 ≠ head 256).
- Inventory: merged-QKV **WAIT** until stride-generic consumer (#1/#2).

## Decision
Do **not** wire `ANE_QWEN35_MERGED_QKV`. Reopen only after a working stride-generic SGL consumer exists **and** microbench shows ≥1.02× without contig tax.

## Artifacts
- `microbench_m*.log`, `consumer_status.txt`

`TASK-DONE qwen35-2b-rtx5070-migrate-merged-qkv`
