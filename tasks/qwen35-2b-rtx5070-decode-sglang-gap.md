# TASK: Fair fp8 Board-B close vs SGLang — Qwen3.5-2B / RTX 5070

> Dual scoreboard: absolute decode peer is **SGLang 0.5.15 `--quantization fp8`**,
> not Ollama F16. Last Board B: omoe ~85.4/83.9 vs SGLang ~89.36/89.20 gen_tps
> @4k/8k (~4–6% behind). This arm owns **fair re-board + one non-overlapping
> candidate** that is neither “repair-fuse” nor “body-fp8 role widen”.

## 1. Target (fixed)
- Model: Qwen/Qwen3.5-2B on **origin/main** (`bc4c105` or newer).
- Hardware: 1× RTX 5070 Laptop 8GB (WSL2). **Exclusive GPU via**
  `flock /tmp/ane-rtx5070-gpu.lock -c '…'` for every GPU command.
- Env omoe: `conda activate ane`, `OLLAMA_HOST=127.0.0.1:11434`, `CUDA_HOME=/usr/local/cuda`.
- Env SGLang peer: `conda activate ane-anchors`, SGLang 0.5.15, conservative
  `--mem-fraction-static` (~0.5). Keep `nvidia-cutlass-dsl==4.5.3` on omoe side.
- Primary WIN (any):
  1. Same-day Board B: omoe gen within **3%** of SGLang fp8 at both 4k and 8k, OR
  2. Ship one candidate ≥ **1.03×** gen vs same-session omoe tip at the lagging
     depth with `gate_qwen35 128` PASS + `--negative-control`.
  Measurement-only STOP is OK if profile shows no ≥5% actionable bucket **outside**
  repair-tail and body-GEMM (those belong to the other two arms) — still deliver
  the refreshed Board B table.
- Out of scope: implementing repair fusion or body-role fp8 (other arms); oracle
  edits; claiming Ollama F16 absolute wins; prefill-only work.

## 2. Ground rules
- Work only in this worktree. Never edit oracle `forward` / `_full_attn` / `_gdn`.
- Candidate menu if Board B still ≥5% behind: decode epilogue/launch slim
  (elementwise residual), graph/capture hygiene, fp8 lm_head backend swap
  (`_scaled_mm` alt) **without** changing top-k policy, or sync/host leftover —
  pick ONE after profile.
- REUSE: `measure_sglang.py`, archive `runs/qwen35-2b-rtx5070-fp8-fair-decode/`,
  `docs/BASELINE-qwen35-2b-rtx5070.md` dual-scoreboard.
- Unload Ollama before omoe; unload omoe before SGLang; never co-resident.

## 3. Loop
1. flock → smoke → omoe tip @4k/8k → SGLang fp8 @4k + ≥3× @8k median.
2. Profile omoe default path; attribute residual vs SGLang.
3. ONE candidate or STOP with Board B + profile.

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen35-2b-rtx5070-decode-sglang-gap`.
