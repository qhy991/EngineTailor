# TASK: Post-FlashInfer prefill residual for Qwen3.5-2B @ RTX 5070

ASSISTED edge cell (EXPERIMENT.md §5b A3). **Primary work:** after FlashInfer
GDN chunk prefill landed (PP 1.35×/@4k, 1.45×/@8k), **re-profile** the current
graph prefill stack, then ship **one** reuse-first optimization against the
largest remaining bucket (or STOP with the new profile).

Do **not** reopen decode `lm_head` fp8 this cycle (`task/qwen35-2b-rtx5070-ceiling`
still 125/128 composition). Do not upgrade `nvidia-cutlass-dsl` past 4.5.3.

## 1. Target (fixed)
- Model:     Qwen/Qwen3.5-2B (bf16; oracle stays bf16)
- Hardware:  1x NVIDIA GeForce RTX 5070 Laptop 8GB (WSL2), sm_120a, conda `ane`
- Workload:  batch=1 `--omoe-engine graph`; PP focus at depths 4096 and 8192
- Success metric:
  - Primary: `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph`
    with production knobs:
    `ANE_QWEN35_PREFILL_GEMM=auto ANE_QWEN35_PREFILL_FP8_MIN_T=1024`
    (FlashInfer GDN default `ANE_QWEN35_PREFILL_GDN=auto` stays on)
    — lift omoe **prompt_tps** @4k and/or @8k ≥**1.06×** vs this branch baseline.
  - Guardrail: graph gen_tps @4k/@8k must not drop >3%.
  - Acceptance: `python -m omoe.gate_qwen35 128` GATE PASS + `--negative-control`.
- Goal:      ≥1.06× PP win **OR** STOP with a fresh profile table showing no
             ≥5% actionable residual bucket (measured numbers required).
- Out of scope: decode lm_head fp8; editing oracle `forward` / `_full_attn` /
             `_gdn`; cutlass-dsl 4.6.x; known losers (single-pass flash-decode,
             gemma fused-add-norm, enable_gqa SDPA swap, GDN-qkv+gate_up fp8
             composition that failed gate 125/128).

## 2. Context (orchestrator)
Current merged PP stack:
- `forward_prefill` (last-token lm_head + fresh-prefill SDPA/GQA)
- bucketed prefill CUDA graph
- selective MLP `gate_up` fp8 (`auto`, T≥1024)
- FlashInfer `chunk_gated_delta_rule` on fresh prefill (`ANE_QWEN35_PREFILL_GDN=auto`)
  — env pin: `docs/ENV-rtx5070-flashinfer-gdn.md` (`nvidia-cutlass-dsl==4.5.3`)

**Pre-FI profile** (stale for ranking; re-measure): after removing chunk_core,
residual candidates were roughly `mlp.gate_up` (already fp8), `mlp.down`,
`gdn.conv1d`, `gdn.qkv_proj`, `gdn.gated_rmsnorm`, `mlp.act`. Prior notes:
- `mlp.down` / most GDN proj fp8: microbench reject on sm_120
- `gdn_qkv`+`gate_up` fp8 composition: GATE FAIL 125/128
- SwiGLU opt-in alone: ~1.026× (below bar)
- cuDNN causal conv: previously reported missing symbol; Python
  `cudnn.causal_conv1d_forward` capsule is present now — re-probe if profile
  nominates `gdn.conv1d`

## 3. Ground rules
- Work ONLY in this worktree. Oracle untouched; optimize task/graph prefill only.
- REUSE FIRST: flashinfer / cuDNN / Triton / sgl_kernel / existing `ops/*`.
- Smoke: `python -m omoe.smoke` before/after edits.
- Gate: `python -m omoe.gate_qwen35 128` (NOT `omoe.gate`).
- Prefer ONE wired candidate after the **new** profile triage.
- Time under graph replay / CUDA events for GPU-cost claims.

## 4. Judges / baseline
1. `python -m omoe.smoke`
2. Baseline bench (auto fp8 + default FlashInfer GDN)
3. **Mandatory re-profile** of current `forward_prefill` / prefill-graph replay at
   T=4096 (and ideally 8192): top roles/kernels with %.
4. After candidate: smoke → gate → negative-control → h2h bench

## 5. Option space (after profile — pick the top bucket only)
Examples (only if profile shows ≥~5% of prefill busy or clear wall gap):
1. Faster `gdn.conv1d` (cuDNN / flashinfer / fused silu-conv) under graph.
2. Prefill SwiGLU retune if `mlp.act` + concat still loses at 8k and composition
   clears ≥1.06× (prior alone was 1.026× — only revisit if profile justifies).
3. Eliminate strided / redundant copies on hybrid prefill tail.
4. Selective second fp8 role **only** if new microbench + e2e gate both pass
   (do not retry known gate-fail compositions).
5. If no actionable bucket → STOP with the profile table.

## 6. Report → RESULT.md
Baseline; **new profile table**; chosen candidate + rejects; final PP/decode;
files; recipes; cost. Measured numbers only.

## 7. Finish
1. Commit on this branch
2. Write RESULT.md
3. Print: `TASK-DONE qwen35-2b-rtx5070-prefill-residual`

## 8. Environment
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane
export OLLAMA_HOST=127.0.0.1:11434
# keep nvidia-cutlass-dsl==4.5.3
```
NOT the B200 box. Weights: HF `Qwen/Qwen3.5-2B`. Peer: ollama `qwen3.5:2b-bf16`.
