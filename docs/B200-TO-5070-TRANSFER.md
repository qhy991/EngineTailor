# B200 → RTX 5070 / Qwen3.5-2B transfer matrix

**As of 2026-07-22** · after merge of `origin/main` (B28 DeepGEMM FP8 PP + explore-8)
into the local RTX 5070 tip.

Live B200 board: [`TIP-SCOREBOARD-qwen3-4b-b200.md`](TIP-SCOREBOARD-qwen3-4b-b200.md)  
Merge ladder: [`OPTIMIZATION-LEDGER-qwen3-4b-b200.md`](OPTIMIZATION-LEDGER-qwen3-4b-b200.md)  
Method: [`library-source-fusion.md`](library-source-fusion.md)

## Env reality on this box (`conda ane`, sm_120)

| dependency | status | implication |
|---|---|---|
| FlashInfer | OK | keep using FI norms / silu_and_mul / GDN paths |
| `deep_gemm` | **missing** | DeepGEMM SwiGLU epilogue + block-scaled fp8 **do not run** until installed *and* proven on sm_120 |
| `sglang` / `jit_kernel` | **missing** in `ane` | vendored `.cuh` ports (`qknorm_rope_store`, `fused_add_rmsnorm_quant`) need a SGLang-capable env (`ane-anchors` / install) before JIT |

Code for B200 WINs lives primarily in `omoe/model.py` (Qwen3-4B). Qwen3.5 hybrid is `omoe/model_qwen35.py` + `graph_decode_qwen35.py` — **almost none of the 07-20…07-22 B200 defaults are wired there yet.**

## Transfer table (ranked)

| # | B200 win / mechanism | B200 gain (cite) | 5070 / Qwen3.5 applicability | Task slug | Priority |
|---|---|---|---|---|---|
| 0 | **Inventory + compile probe** | — | Must measure before coding | `b200-migrate-inventory` | **P0** |
| 1 | SGL prelude `rope_store` (+ optional qknorm) | fp8 B16×512 ~−4%; bf16 prelude default-on | Full-attn layers only (not GDN); needs SGL JIT | `migrate-sgl-prelude` | **P1** |
| 2 | `FusedQKNormRopeStore` (bf16 default-on) | B16×512 ~−3.2%; B=1 port still open on B200 | Same; best PP lever if JIT works on sm_120 | `migrate-qk-fuse` | **P1** |
| 3 | Merged-QKV + SGL add_norm (`bf16-gemm-tail`) | B16×512 ~−1.4% | Only if consumer is stride-generic (SGL prelude) | `migrate-merged-qkv` | P2 |
| 4 | Selective body / B=1 role bitwidth (B28 *idea*) | PP fp8 −2.5/−5.1 ms via DeepGEMM `down` | **Policy SHIPPED** for prefill masks + reconfirm `auto` gate_up **1.136×** PP@4k; DeepGEMM still N/A; decode-body-bytes STOP | `migrate-fp8-role-select` ✅ + `decode-body-bytes` STOP | **DONE (PP policy)** |
| 5 | B27 norm→group-quant fold | batched fp8 −0.68 ms | Needs JIT + blockscale contract; low until DeepGEMM/fp8 stack exists | `migrate-norm-quant-fuse` | P3 / WAIT |
| 6 | DeepGEMM SwiGLU epilogue / B=1 PP port | bf16 PP@8k ~−4%; batched −7% | **STOP-likely** without `deep_gemm` + sm_100a headers | `migrate-swiglu-epilogue` | P3 probe → STOP |
| 7 | DeepGEMM block-scaled fp8 batched | B16×512 −13.5% | Same as #6 | fold into inventory + #4 | WAIT |
| 8 | FA4/Cute SDPA default | ~0 / −0.33 ms; source-visible | Full-attn prefill only; measure GPU-time under graph | `migrate-fa4-attn` | P2 |
| 9 | Board-B kernel diff vs SGLang fp8 | attribution | Needs SGLang runnable for Qwen3.5-2B on 8GB | existing `sglang-decode-diff` | P1 when env ready |
| — | PDL / multistream / graph-topo / megakernel | explore-8 PARK | Do **not** reopen on 5070 | — | STOP |
| — | bf16 M=1 GEMV remaps | ANTI recipe | Do **not** reopen | — | STOP |

## How to use

1. Spawn **P0 inventory** first (or run it yourself) → fills “compiles on sm_120?” column with evidence.
2. Parallelize independent **P1** arms only after inventory marks them GO (or GO-with-env).
3. Cite this doc + B200 EXPERIENCE lines in every RESULT.md; mark N/A with numbers, not vibes.
4. Dual scoreboard: Board B = SGLang fp8 when available; never claim vs Ollama F16 as absolute fp8 parity.

## Out of scope for this wave

- Editing oracle `forward` / `_full_attn` / `_gdn`
- Reopening B200 CLOSED-PARITY cells (owner-only)
- Blind megakernel / bf16 GEMV backend thrash

## Inventory update (2026-07-22)

See `runs/qwen35-2b-rtx5070-b200-migrate-inventory/RESULT.md`.

- **DeepGEMM runtime:** STOP on sm_120 (`Unsupported architecture`).
- **SGL JIT fuse:** compiles in `ane-anchors` but Qwen3.5 **partial_rotary=0.25 + mrope** is HIGH RISK vs B200 NeoX.
- **NEW DISPATCH:** `migrate-cutedsl-gdn` (`sglang.jit_kernel.cutedsl_gdn` in anchors; 18/24 layers).
- **Immediate:** `decode-body-bytes`, `migrate-fp8-role-select`, `sglang-decode-diff`.
### Wave closeout (2026-07-23)

Pulled origin/main (B32s/Llama/serve/paper). Local migrate arms: fp8-role-select SHIP (opt-in); fa4/qk/sgl/swiglu/merged/norm-quant/default-on **STOP**. Tip default stays bf16. Smoke soft-skips `serve_openai` without uvicorn.
