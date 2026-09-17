# TASK: FlashAttention-4 (Cute) vs cuDNN SDPA bakeoff — Qwen3-4B / B200

> Remaining B3 non-GEMM after qknorm-fuse WIN: **sdpa ~3.06 ms** at B16×512.
> Prior STOPs were **fp8-out epilogue** (B14) and **attn→o_proj producer fuse**
> (B18) — they did NOT prove FA4/Cute is slower than cuDNN on this shape.
> This box can `from flash_attn.cute import flash_attn_varlen_func`. SGLang
> registers `fa4` for Blackwell. Goal: find any installable attn backend that
> beats cuDNN enough to reopen fusion / replace the black-box wall.

## 1. Target
- Model: Qwen3-4B tip `origin/main`.
- Hardware: idle B200 + flock; verify idle via `query-compute-apps`.
- Primary board: bf16 batched prefill **B16×512** (also report B16×128, B=1 PP@8k).

### WIN (any one)
1. Drop-in FA4/Cute (or SGL `fa4` path) **default-on or opt-in** that improves
   B16×512 wall by ≥ **0.8 ms** same-session vs tip cuDNN path + `gate 128` PASS, OR
2. Isolated attn microbench ≥ **1.10×** cuDNN at the exact Qwen3-4B prefill
   layout (B=16, T=512, H=32, H_kv=8, D=128, causal GQA) **and** e2e ≥0.5 ms
   with gate PASS.

### STOP (valid success)
- Every candidate loses microbench or fails gate — deliver survey table:
  backend × shape × ms × maxabs-vs-cudnn × install notes.
- Do **not** retry FlashInfer ragged (known ~2–6× slower) except as a one-line
  confirmation if needed for the table.
- Do **not** re-open B14 fp8-out unless a backend both beats cuDNN **and**
  exposes fp8/quant epilogue.

- Headroom: up to ~3 ms (full sdpa). Realistic first-cut 0.5–1.5 ms.
- Budget: ≤5h, ≤4 backends.
- Out of scope: writing a new FA from scratch; decode-only; changing GEMM libs.

## 2. Levers (ordered)
1. `flash_attn.cute.flash_attn_varlen_func` via SGL `jit_kernel.flash_attention_v4`
   on packed varlen (cu_seqlens) matching BatchedGraphDecoder layout.
2. Torch SDPA backends already in use (cudnn) as baseline; note which
   `SDPBackend` fires.
3. Any CUTLASS / ThunderKittens / FI SM100 prefill that installs cleanly and
   is **not** the prior ragged loser.
4. Only if (1) wins microbench: wire opt-in `ANE_BP_ATTN=fa4|cudnn` in
   `forward_prefill_batched` (oracle `_attn` untouched).

## 3. Rules
- No oracle edits. Env-gate new path; default-ON only after gate + wall.
- RESULT.md must include backend survey even on STOP.
- Commit + `TASK-DONE qwen3-4b-b200-fa4-sdpa-bakeoff`.
