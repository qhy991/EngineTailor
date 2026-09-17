# TASK: bf16 non-GEMM megakernel-lite — fair-board B16×512 close — Qwen3-4B / B200

> Fair board (bf16 vs bf16): tip B16×512 ~**55.7 vs SGLang 49.0** (~1.14×).
> GEMMs already ~99% bf16 MFU — **zero bitwidth headroom**. Tip kernel profile
> (B16×512): non-GEMM tail ~**16.5 ms** = silu `act_and_mul` ~4.6 + rope ~2.8 +
> rmsnorm ~2.1 (+ sdpa/add_rmsnorm already near-optimal). Prior
> `fair-bf16-prefill` STOP: library substitutions exhausted; need **cross-op
> fusion / fewer launches** without fp8.

## 1. Target (fixed)
- Model: Qwen3-4B, **origin/main**.
- Hardware: 1× B200 exclusive + `flock /tmp/ane-b200-gpu-$N.lock`
- Env: `conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Precision: **`ANE_PREFILL_GEMM=bf16` only** — fp8 is out of scope for this task.
- Primary WIN (any one + gate):
  1. Default bf16 B16×512 prefill ≤ **51.0 ms**, OR
  2. ≥ **4%** vs same-day omoe bf16 baseline with gate PASS → merge default-on.
  Plus: `python -m omoe.gate 128` PASS; B16×128 / B=1@{64,128,256} no regress >3%;
  decode ms/tok no regress >2%.
- Stretch: ≤ SGLang bf16 same-day; B64×128 improves.
- Out of scope: fp8; GEMM backend swaps; multi-GPU; decode-only campaigns.

## 2. Ground rules
- Work only in this worktree. Never edit oracle `forward` / `_attn`.
- Evidence: `runs/profile/qwen3-4b-b200/tip-20260718/BOTTLENECK-REPORT.md` and
  `runs/qwen3-4b-b200-fair-bf16-prefill/RESULT.md`.
- REUSE FIRST: FlashInfer / sgl_kernel fused ops; only write Triton/CUDA if a
  measured gap remains after reuse probes.
- Known LOSERS (do not re-try blindly): flashinfer ragged prefill attn vs cudnn
  SDPA; sgl `fused_qk_norm_rope` on prefill k (precision-dead); KV side-stream
  overlap; fp8-as-fair-board cheat.
- Do **not** touch near-optimal pieces unless A/B shows win: cudnn SDPA,
  `fused_add_rmsnorm`. Target: silu / rope / standalone rmsnorm / launch tail.
- Env-gate new fusion; default ON only after gate + numbers.

## 3. Loop
1. Same-day omoe bf16 baseline B16/{128,512}, B64/128 (+ optional SGLang bf16).
2. Profile B16×512 → name top non-GEMM kernels → pick **1–2** fusion levers.
3. smoke → gate → bench. Second lever only if first is partial.
4. STOP with updated roofline if reuse+light custom cannot clear the bar.

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen3-4b-b200-bf16-nongemm-megakernel`.
