# TASK: FlashInfer GDN chunk prefill for Qwen3.5-2B @ RTX 5070

ASSISTED edge cell (EXPERIMENT.md §5b A3). **Primary work:** replace the
torch `torch_chunk_gated_delta_rule` call on the **prefill** path with
FlashInfer `chunk_gated_delta_rule` (sm_120a), now that the env PTX mismatch
is fixed.

Prior cycle `qwen35-2b-rtx5070-prefill-gdn-tail` STOPped with profile: at T=4096
**`gdn.chunk_core` = 36.7%** of prefill GPU self-time. Reuse was blocked by
`cudaErrorUnsupportedPtxVersion` from `nvidia-cutlass-dsl` 4.6.x (PTX 9.3 vs
driver 595 / CUDA 13.2 max PTX 9.2). Orchestrator pinned **4.5.3** — kernel
loads. This cycle wires it.

## 1. Target (fixed)
- Model:     Qwen/Qwen3.5-2B (bf16; oracle stays bf16)
- Hardware:  1x NVIDIA GeForce RTX 5070 Laptop 8GB (WSL2), sm_120a, conda `ane`
- Workload:  batch=1 `--omoe-engine graph`; PP focus at depths 4096 and 8192
- Success metric:
  - Primary: `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph`
    with `ANE_QWEN35_PREFILL_GEMM=auto ANE_QWEN35_PREFILL_FP8_MIN_T=1024`
    — lift omoe **prompt_tps** @4k and/or @8k ≥**1.06×** vs this branch baseline.
  - Guardrail: graph gen_tps @4k/@8k must not drop >3%.
  - Acceptance: `python -m omoe.gate_qwen35 128` GATE PASS + `--negative-control`.
- Goal:      Wire FlashInfer GDN prefill (≥1.06× PP) **or** STOP with isolation
             numbers proving numerical/perf reject (measured).
- Out of scope: decode lm_head fp8; editing oracle `forward` / `_full_attn` /
             `_gdn`; upgrading cutlass-dsl to 4.6.x; inventing new attention kernels.

## 2. Context (orchestrator)
- Env fix: `docs/ENV-rtx5070-flashinfer-gdn.md` — keep `nvidia-cutlass-dsl*==4.5.3`.
  Do **not** `pip install -U nvidia-cutlass-dsl`.
- Profile artifact: `runs/profile/qwen35-2b-rtx5070-prefill-gdn-tail/baseline-auto/`
  (on prior task branch / archive when merged).
- Stack already: `forward_prefill`, prefill CUDA-graph buckets, MLP `gate_up` fp8 auto.
- Call site today: `_gdn` / `_gdn_prefill` → `torch_chunk_gated_delta_rule(...)`
  with `use_qk_l2norm_in_kernel=True`, `g`/`beta` as in HF Qwen3.5.
- FlashInfer API notes (probe on this box):
  - `cu_seqlens` required (varlen layout `[T,H,D]` not `[B,T,H,D]`)
  - DSL requires **D=128** (matches Qwen3.5-2B `linear_*_head_dim`)
  - Final state layout may be `[N,H,V,K]` — may need transpose vs cache
  - Flags: `use_qk_l2norm_in_kernel`, `g` semantics (raw vs exp) — match oracle
    isolation before e2e gate
- Prefer opt-in env (e.g. `ANE_QWEN35_PREFILL_GDN=flashinfer|auto`) with safe
  torch fallback if import/JIT fails.

## 3. Ground rules
- Work ONLY in this worktree. Oracle `_gdn` / `forward` / `_full_attn` untouched.
  Optimize `_gdn_prefill` and/or a thin `ops/` helper used only from prefill.
- REUSE FIRST: `flashinfer.gdn_prefill.chunk_gated_delta_rule` only for chunk core.
- Smoke before/after: `python -m omoe.smoke`
- Gate: `python -m omoe.gate_qwen35 128` (NOT `omoe.gate`)
- Isolation first (max_abs / relative vs `torch_chunk_gated_delta_rule`), then
  wire, then gate, then h2h bench.
- Time under graph replay / CUDA events for speed claims.

## 4. Judges / baseline
1. `python -m omoe.smoke`
2. Baseline bench (auto fp8 knobs) on this branch HEAD
3. Isolation: FlashInfer vs torch chunk at T=512/4096 (core + final state)
4. After wire: smoke → gate → negative-control → h2h bench

## 5. Option space (ONE candidate)
1. **Primary:** FlashInfer `chunk_gated_delta_rule` in fresh-prefill (`cache.len==0`
   and T>1) path inside `_gdn_prefill` (or shared helper that `_gdn_prefill` uses
   without changing oracle `_gdn`).
2. Reject / defer: cuDNN causal conv, MTP GDN, decode path, SwiGLU default flip.

## 6. Report → RESULT.md
Baseline; isolation table; wire details + rejects; final PP/decode; files;
recipes; cost. Measured numbers only.

## 7. Finish
1. Commit on this branch
2. Write RESULT.md
3. Print: `TASK-DONE qwen35-2b-rtx5070-prefill-gdn-flashinfer`

## 8. Environment
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane
export OLLAMA_HOST=127.0.0.1:11434
# cutlass-dsl must remain 4.5.3 — see docs/ENV-rtx5070-flashinfer-gdn.md
```
NOT the B200 box. Weights: HF `Qwen/Qwen3.5-2B`. Peer: ollama `qwen3.5:2b-bf16`.
