# TASK: Close B=1/B=16 decode gap vs vLLM — Qwen3-4B / B200

> Paper P0 anchors (2026-07-16): omoe **loses to vLLM** on low/mid-batch decode
> while winning B=64 and beating SGLang on those cells. Prior saturation ruled
> these "specialist losses"; user now re-opens optimize on this gap.

## 1. Target (fixed)
- Model: Qwen/Qwen3-4B bf16, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Hardware: 1× NVIDIA B200, exclusive + `flock /tmp/ane-b200-gpu-$N.lock`
- Peer: **vLLM 0.25.0** (conda `ane-vllm`) same-day same-GPU; also track SGLang
- Primary (must beat or match within 1% of vLLM ms/step, median-of-5):
  - `B=16, in=64, out=256` — P0: omoe 3.153 vs vLLM **2.591** (~+22%)
  - `B=16, in=2048, out=64` — P0: omoe 3.802 vs vLLM **3.108** (~+22%)
- Secondary (no-regress / close if cheap):
  - `B=1, in=64, out=256` — omoe 2.680 vs vLLM 2.556 (~+5%)
  - `B=1, in=2048, out=64` — omoe 2.794 vs vLLM 2.752 (~+1.5%)
- Must **not** regress B=64 distinct decode below fair-v2 accepted band
  (short ≤3.20, long ≤5.90 under the winning opt-in config if present), nor
  `gate 128` decode floor by >3%.
- Gate: `python -m omoe.gate 128` → GATE PASS; negative-control convicts.
- Prefer **distinct** prompts for B≥16 comparisons (fair vs server engines).

## 2. Ground rules
- Work only in this worktree. Never edit the reference oracle.
- REUSE FIRST (FlashInfer / sgl-kernel / cudnn / existing graph decode).
- Cherry-pick or rebase onto the integrated perf stack if available
  (`integrate/qwen3-4b-b200-perf` or commits `01e4828`, `853f8be`, `eaef8dd`)
  so you do not redo fair-v2 / pp-tg / batched-prefill wins.
- Exclusive GPU; environment manifest in RESULT.md.

## 3. Loop
1. Baseline omoe vs vLLM (and SGLang) on primary shapes → RESULT.md table.
2. Profile B=16 short wall (attn / GEMM / launch / host sync).
3. One candidate → smoke → gate → scoreboard → keep/discard.
4. WIN = both primary cells ≤ vLLM (+1% tol) + secondary no-regress + gate.
   Else STOP with closed roofline / written limit.

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen3-4b-b200-vllm-decode-gap`.
