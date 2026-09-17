# TASK: Close bf16 batched-prefill GEMM tail vs SGLang — Qwen3-4B / B200

> Post-merge tip (2026-07-20): DeepGEMM SwiGLU epilogue **default-on**, SGL prelude
> **bf16 full**, fp8 **`rope_store`**. Fresh profile (`scratch/profile_batched_prefill.py`
> B16×512) shows **silu_and_mul gone**, GPU self-time **~51 ms**, **GEMM ~93%**
> (DeepGEMM gate_up ~19 ms + nvjet ~23 ms). Wall **~52 ms** vs SGLang bf16 **~49 ms**
> ⇒ **~3 ms** remains, almost all in **GEMM tiling / split qkv**.

## 1. Target (fixed)

- Model: Qwen3-4B tip `main` (post `deepgemm-body-default-on` merge).
- Hardware: 1× B200, `flock /tmp/ane-b200-gpu-$N.lock`.
- Env: `conda activate sglang`,
  `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.
- **Primary board: bf16 only** — do **not** change fp8 default paths or re-enable
  fp8+SGL qk-norm (`docs/fp8-sgl-flashinfer-numerics.md`).
- Primary metric: **batched prefill B16×512** median-of-5 wall ms.
- Secondary: B16×128 must not regress >3% vs same-session bf16 baseline.

### Acceptance (WIN)

All required:

1. Same-session **bf16 B16×512 ≤ 49.5 ms** (stretch ≤ 49.0), vs tip baseline
   measured in the same session (record both).
2. `python -m omoe.smoke` PASS; `python -m omoe.gate 128` PASS on the **new
   default** (no extra env beyond what you merge).
3. RESULT includes a **post-change profile** top-kernel table (reuse
   `scratch/profile_batched_prefill.py`) naming which GEMM/kernel moved.
4. If the win is bf16-only, gate under `ANE_PREFILL_GEMM=fp8` must still PASS
   (unchanged fp8 path).

STOP/PARTIAL valid with clear numbers; do not claim WIN without the wall bar.

## 2. Evidence (why this task)

Post-merge profile (B16×512, bf16 default):

| bucket | ms | note |
|--------|-----|------|
| GEMM | **47.6** | 93% — dominant |
| deep_gemm gate_up SwiGLU | 19.0 | fused; silu gone |
| nvjet 2×2 | 18.6 | qkv/o/down class |
| nvjet 2×1 | 4.3 | |
| norm (SGL qknorm) | 2.1 | already ported |
| rope+store (SGL) | 1.4 | already ported |
| sdpa | 3.1 | ~flat vs SGL |

SGLang kernel diff (2026-07-19) attributed **−2.4 ms** to **merged qkv GEMM
tiling** vs omoe **split q/k/v** three GEMMs. Prior `sglang-qkv-retile` STOPPED
(packed layout / fp8 regression / isolated gain too small) — **different lever**:
try **single fused `qkv_w` GEMM + cheap contiguous()** or **bf16-only** path
without changing fp8.

DeepGEMM body parity vs cuBLAS is **STOP** (cluster 2×1 vs nvjet 2×2); do not
spend the task re-tuning `compiled_dims` unless you find new evidence.

## 3. Hypothesis queue (try in order; stop when bar met)

1. **Merged QKV GEMM (bf16 batched only)**  
   One `linear(x, qkv_w[i])` → split row slices → `.contiguous().view(N, heads, D)`
   for SGL qknorm. Measure: extra copy ms vs saved nvjet ms. Env-gated
   `ANE_BP_MERGED_QKV=1`; fp8 path unchanged (still split).

2. **DeepGEMM dense on another hot GEMM (bf16)**  
   e.g. `o_proj` or `down_proj` at M=8192 — only if microbench body ≥ 0.98× cuBLAS
   *and* e2e wins. Reuse `omoe/backends/dg_swiglu.py` vendor pattern; new epilogue
   only if identity store. **Expect STOP** if cluster limit repeats.

3. **Attention backend re-score (low priority)**  
   FlashInfer / trtllm fmha if importable; cudnn sdpa is ~3 ms — small ceiling.

Do **not** retry: fp8+SGL qknorm, packed-qkv retile as merged default, fp8 GEMM
backend swap (all STOP in EXPERIENCE).

## 4. Ground rules

- Never edit oracle `forward` / `_attn` / `_cos_sin` / `linear` / gate judges.
- bf16 wins may be default-on; fp8-sensitive changes stay opt-in or bf16-only branch.
- Smoke after every edit; gate is acceptance authority.
- Source edits (DeepGEMM) follow tracked patch under `omoe/kernels/deepgemm_swiglu/`.

## 5. Loop

1. MEMORY: EXPERIENCE `split-QKV`, `sglang-qkv-retile` STOP, `deepgemm-body` STOP,
   `fp8-sgl-flashinfer-numerics.md`.
2. EVIDENCE: same-session wall baseline + profile top-20.
3. HYPOTHESIS: pick one lever from §3 with falsifiable ms claim.
4. TRY: microbench → opt-in wire → smoke → gate → wall.
5. JUDGE: WIN / PARTIAL / STOP + reopen.

## 6. Report

- `RESULT.md` + commit. Print `TASK-DONE qwen3-4b-b200-bf16-gemm-tail`.
