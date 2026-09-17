# TASK: fp8 tip scoreboard + residual profile — Qwen3-4B / B200

> Tip ≥ `acb5922` (FA4 default + qknorm-fuse + DeepGEMM SwiGLU). Post-WIN
> scoreboard measured omoe fp8 B16×512 **39.320 ms** but used a **stale**
> historical SGLang fp8 anchor (~39.5) and a **stale** fp8 kernel profile
> (`tip-20260718`, still shows separate silu / FI rope). Re-anchor the fp8
> board same-day and name the remaining kernels so DeepGEMM-fp8 / quant
> levers get honest WIN bars.

## 1. Target
- Model: Qwen3-4B tip `origin/main` (≥ `acb5922`).
- Hardware: idle B200 + `flock /tmp/ane-b200-gpu-$N.lock`;
  `nvidia-smi --query-compute-apps` before every wall A/B.
- Env: `conda activate sglang`,
  `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`,
  `TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp`.

### Deliverables (SCOREBOARD — not a code WIN)
1. Same-session medians (≥5, prefer 9):
   - omoe `ANE_PREFILL_GEMM=fp8` B16×512 / B16×128 / B64×128
   - omoe bf16 B16×512 (guardrail drift check vs ~49.9)
   - B=1 PP@4k/8k fp8 + TG@4k/8k (TG is guardrail; expect still ahead)
2. **Same-day** SGLang `--quantization fp8` on the same batched + PP shapes
   (do not reuse July-17 fairness numbers).
3. Profile B16×512 **fp8** graph-replay: ranked kernel table (ms + %).
   Must explicitly name:
   - `_scaled_mm` / cutlass fp8 GEMMs
   - `per_token_quant_fp8` / Triton `swiglu_quant`
   - FA4 or cuDNN attn
   - `rope_store` / add_rmsnorm
   - anything else ≥0.5 ms
4. RESULT + EXPERIENCE one-liner with **NEXT:** ranked levers and ceiling ms.
   Explicitly mark which scoreboard-NEXT items (SDPA / add→down / qknorm→QKV)
   are already STOP'd and must not be re-dispatched without a precondition flip.

### Success
- Complete boards + same-day SGL + fp8 profile + NEXT list.
- Smoke PASS; recommended `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` PASS.
- Budget ≤2.5h.

## 2. Rules
- No oracle / model semantics edits. Harness-only fixes OK.
- Dual-scoreboard hygiene: never claim “beats SGLang” from omoe-fp8 vs SGL-bf16.
- Do not retry STOP'd levers: fp8 SGL `MODE=full` qknorm, attn-fp8-out,
  down-epilogue-RMS, FA4 latency WIN bars at T=512, decode `ANE_DECODE_GEMM=fp8`.

## 3. Done
`runs/qwen3-4b-b200-fp8-tip-scoreboard/RESULT.md`, commit,
print `TASK-DONE qwen3-4b-b200-fp8-tip-scoreboard`.
