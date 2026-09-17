# TASK: Pin merged-QKV GEMM to 2×2 cluster (cuBLAS/CUTLASS) — Qwen3-4B / B200

> BACKLOG **B13**. After `bf16-gemm-tail`, merged QKV (N=6144) drops cuBLAS from
> `nvjet 2×2` → `2×1`, eating most of the merge win. Recover cluster shape
> without reopening DeepGEMM body STOP.

## 1. Target
- Model: Qwen3-4B tip `main` (`51db0ea`+).
- Hardware: 1× B200 + `flock /tmp/ane-b200-gpu-$N.lock`; verify idle GPU.
- Env: `conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.
- Primary: bf16 batched prefill **B16×512** median wall (interleaved A/B).
- Secondary: B16×128 ≤ +3% vs tip.

### WIN
1. Same-session B16×512 **≤ 49.0 ms** OR ≥ **1.0 ms** faster than tip baseline
   (record both). Expected headroom ~1–2 ms from 2×2 restore.
2. Profile shows merged QKV on **2×2** (or equivalent CUTLASS tile), not 2×1.
3. smoke + `gate 128` PASS on new default; fp8 gate PASS unchanged.
4. Kill switch restores tip behavior.

- Headroom: EXPERIENCE 2026-07-20 bf16-gemm-tail cluster note; BACKLOG B13.
- Budget: ≤4h, ≤4 candidates. Miss → STOP with reopen (explicit API needed).
- Out of scope: DeepGEMM body re-tune; qknorm/rope fusion (other tasks); fp8 QKV merge.

## 2. Levers (ordered)
1. `cublasLt` preference / algo / cluster override if exposed on sm_100.
2. CUTLASS / SGL `cutedsl_bf16_gemm` / FlashInfer dense with **explicit** 2×2
   cluster for (M=8192,K=2560,N=6144) — microbench ≥ tip merged before wire.
3. Split-back only the narrow dims if 2×2 cannot be pinned (document STOP).

## 3. Rules
- No oracle edits. Env-gate `ANE_BP_QKV_CLUSTER=…`. Smoke→gate→wall.
- Finish: RESULT.md + commit + `TASK-DONE qwen3-4b-b200-merged-qkv-cluster-pin`.
