# TASK: Post-WIN scoreboard + non-GEMM reprofile — Qwen3-4B / B200

> After merging `bf16-qknorm-rope-store-fuse` + `b1-pp-deepgemm-swiglu-port`
> (main tip ≥ `eb9f518`), absolute boards drifted. Re-measure tip vs SGLang and
> name the remaining non-GEMM kernels so B3 follow-ons have honest WIN bars.

## 1. Target
- Model: Qwen3-4B tip `origin/main` (must include both WINs).
- Hardware: idle B200 + `flock /tmp/ane-b200-gpu-$N.lock`;
  `nvidia-smi --query-compute-apps` before every wall A/B.
- Env: `conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.

### Deliverables (all required — this is a SCOREBOARD task, not a code WIN)
1. Same-session medians (≥5):
   - bf16 B16×512 / B16×128 batched prefill (omoe default)
   - fp8 B16×512 (`ANE_PREFILL_GEMM=fp8`)
   - B=1 PP@4k/8k bf16 + fp8 (`python -m omoe.bench_pp_tg` or equivalent)
   - TG@4k/8k (guardrail only)
2. Same-day SGLang anchors (bf16 + `--quantization fp8`) on the same shapes.
3. Profile B16×512 bf16: ranked kernel table with ms — must call out
   `fused_qknorm_rope_store` / `fused_add_rmsnorm` / `cudnn sdpa` / GEMMs.
4. Update `runs/qwen3-4b-pp-tg-4k8k/RESULT.md` (or new
   `runs/qwen3-4b-b200-post-win-scoreboard/RESULT.md`) + EXPERIENCE one-liner
   with **NEXT:** ranked levers (ceiling ms each).

### WIN bar
- Not a latency WIN. Success = complete scoreboard + profile + NEXT list.
- Smoke PASS; optional gate 128 PASS (recommended).

## 2. Rules
- No model/oracle edits unless a measurement harness bug blocks numbers.
- Do not invent fusion candidates here — only measure and rank.
- Budget ≤2h.

## 3. Done
`RESULT.md`, commit, print `TASK-DONE qwen3-4b-b200-post-win-scoreboard`.
