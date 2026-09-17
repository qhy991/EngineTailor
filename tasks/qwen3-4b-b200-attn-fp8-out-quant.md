# TASK: Attention output → fp8 quant epilogue (backend explore) — Qwen3-4B / B200

> BACKLOG **B14**. fp8 PP@8k still ~6% behind SGLang fp8 (56.9 vs 53.7).
> cuDNN SDPA has **no** programmable epilogue — first find a competitive
> attention backend that can emit fp8(+scale) into O-proj, or STOP with numbers.

## 1. Target
- Model: Qwen3-4B tip `main`.
- Hardware: 1× idle B200 + flock.
- Boards: (A) B=1 `ANE_PREFILL_GEMM=fp8` PP@8192; (B) optional B16×512 fp8.
- Env: sglang + `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.

### WIN (need ≥1)
1. **PP@8192 fp8 ≤ 54.5 ms** same-session vs tip fp8 baseline, OR
2. Microbench: candidate attn+quant+O-proj chain ≥ **1.08×** tip cudnn→quant→fp8
   O-proj at T=8192, **and** e2e PP@8k improves ≥2% with gate PASS.

Must: smoke; `ANE_PREFILL_GEMM=fp8 gate 128` PASS; bf16 gate not regressed.

- Headroom: ~0.5–1.2 ms partial of ~3 ms fp8 PP@8k gap; docs/library-source-fusion.md.
- Budget: ≤5h, ≤5 backends. Known loser: FlashInfer ragged ~6× slower than cudnn
  on prior shapes — re-score only if version/shape evidence flipped.
- Out of scope: inventing full FA-4 from scratch; decode path; bf16 megakernel.

## 2. Levers
1. Inventory installable SM100 attn with output quant / epilogue (FI TRTLLM,
   FlashAttention, CUTLASS FMHA, SGL jit flash_attention_v4, …).
2. Microbench vs cudnn SDPA @ T=4096/8192 (bf16 out + separate quant as baseline).
3. Wire best candidate behind `ANE_BP_ATTN_FP8_OUT=1` into `forward_prefill`
   and/or batched; measure PP.

## 3. Rules
- No oracle edits. STOP is a valid success if every backend loses microbench.
- RESULT.md + commit + `TASK-DONE qwen3-4b-b200-attn-fp8-out-quant`.
