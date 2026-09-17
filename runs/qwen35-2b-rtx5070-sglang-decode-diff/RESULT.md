# RESULT — qwen35-2b-rtx5070-sglang-decode-diff

**Date:** 2026-07-22  
**Tip:** `7685385`  
**Verdict:** MEASUREMENT — Board B **re-anchored**; residual gap is **~1% @4k today** (was ~4–6% on 2026-07-17 fair-decode). Attribution: **weight GEMM/HBM (~89% GPU-busy)**; GDN/attn are ≤2% each. SGLang’s named GDN path is **`TritonGDNKernel`** (not a mystery megakernel).

## Board B @4096 (same calendar day, unload between)

| stack | gen_tps | ms/tok | notes |
|---|---:|---:|---|
| **omoe** graph tip (fp8 lm_head+top4+dot) | **82.1** | 12.18 | `bench_ollama_std` median-of-3 tries |
| **SGLang** 0.5.15 `--quantization fp8` | **83.11** | 12.00 | process median-of-3: 83.71 / 83.11 / 82.87; `mem-fraction-static=0.5` |
| SGLang (bad run, mem=0.85) | 79.7 | 12.55 | **discard** — oversubscribed (0.42 GB free post-capture) |

**Δ:** omoe ≈ **1.2% behind** SGLang today (83.11/82.1).  
**Historical** (`runs/qwen35-2b-rtx5070-fp8-fair-decode/`): SGL **89.36** vs omoe **85.4** (~4.4%). Absolute SGL dropped ~7% on this box session; treat **same-session Δ** as authority, cite history as prior SLA.

@8k: not re-run this session (8GB thrash risk); historical Board B ~5.9% behind still stands until re-measured.

## Kernel attribution

### omoe (Kineto, eager `forward_static` body @4k, 20 steps)

| bucket | ms/step | share |
|---|---:|---:|
| **gemm/fp8** | 13.108 | **88.9%** |
| elementwise | 0.865 | 5.9% |
| attn (flash-decode) | 0.281 | 1.9% |
| **gdn** | 0.248 | **1.7%** |
| repair/tail | 0.142 | 1.0% |
| norm | 0.095 | 0.6% |

Top leaf: bf16 `gemvx` **10.9 ms/step**; Cutlass lm_head fp8 ~2.0; `_gdn_recurrent_step_kernel` 0.25; flash-decode 0.27.

### SGLang (startup log)

- `Linear attention kernel backend: decode=triton, prefill=triton`
- `GDN kernel dispatcher: decode=TritonGDNKernel` (packed_decode=True)
- Hybrid GDN model path — **kernel choice is named**, matches B200 opt-survey lesson

### Precision mismatch (important)

SGLang `--quantization fp8` quantizes **the whole stack**. omoe tip is **mixed**: bf16 body GEMMs + selective fp8 `lm_head`. Historical 4–6% and today’s ~1% both sit on top of that apples-to-oranges bitwidth story; closing further likely needs **body bytes** (already STOP this tip) or accepting mixed vs full-fp8.

## Transfer / DISPATCH table

| lever | applicable? | ceiling / note |
|---|---|---|
| Port SGL **TritonGDN** / **CuteDSL GDN** | **GO** | GDN bucket only **~1.7%**; still the only named SGL↔omoe GDN delta. Task: `migrate-cutedsl-gdn` |
| SGL rope_store / qk-fuse on full-attn | WAIT / HIGH RISK | 6/24 layers; partial RoPE+mrope (inventory) |
| Body W8/fp8 widen | **STOP** | `decode-body-bytes` closed (no ≥1.03×) |
| bf16 GEMV remaps | **STOP** | ANTI recipe |
| Blind megakernel | **STOP** | explore-8 / survey |

## Ranked next

1. **`migrate-cutedsl-gdn`** — microbench CuteDSL vs FlashInfer `_gdn_recurrent_step`; e2e only if ≥1.03× local and gate green (expect small e2e).
2. Optional: Board B @8k re-anchor when GPU cool/idle.
3. Prefill migrate arms remain independent of this decode gap.

## Artifacts

- `omoe_graph_4k.log`, `sglang_fp8_4k*.log`, `sglang_fp8_4k_x3.log`, `omoe_profile_4k.txt`
- `smoke_sglang_bf16.txt` (prior)

## Cost

~15–20 min GPU (omoe bench + SGL×4 + profile).

`TASK-DONE qwen35-2b-rtx5070-sglang-decode-diff`
