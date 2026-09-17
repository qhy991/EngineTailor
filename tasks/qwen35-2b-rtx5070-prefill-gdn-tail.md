# TASK: Profile-driven GDN/hybrid prefill residual for Qwen3.5-2B @ RTX 5070

ASSISTED edge cell (EXPERIMENT.md §5b A3). **Primary work:** after B200
transplant + prefill bucket graph + selective MLP gate_up fp8, measure what still
dominates **prefill** GPU-busy / wall, then ship **one** reuse-first optimization
against the largest remaining bucket (likely GDN prefill path or hybrid tail).

Do **not** reopen decode `lm_head` fp8 composition this cycle (separate branch
`task/qwen35-2b-rtx5070-ceiling` — 125/128 after rebase). Do not invent new
attention decode kernels.

## 1. Target (fixed)
- Model:     Qwen/Qwen3.5-2B (bf16; oracle stays bf16)
- Hardware:  1x NVIDIA GeForce RTX 5070 Laptop 8GB (WSL2), sm_120, conda `ane`
- Workload:  batch=1 `--omoe-engine graph`; PP focus at depths 4096 and 8192
- Success metric:
  - Primary: `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph`
    with production-like prefill knobs if helpful for the win path, e.g.
    `ANE_QWEN35_PREFILL_GEMM=auto ANE_QWEN35_PREFILL_FP8_MIN_T=1024`
    — lift omoe **prompt_tps** @4k and/or @8k ≥**1.06×** vs this branch baseline.
  - Guardrail: graph gen_tps @4k/@8k must not drop >3%.
  - Acceptance: `python -m omoe.gate_qwen35 128` GATE PASS + `--negative-control`.
- Goal:      Either the ≥1.06× PP win above, **OR** a written STOP with a Kineto /
             CUDA-event profile showing remaining prefill time is already at a
             named roofline (no ≥5% actionable bucket) — measured numbers required.
- Out of scope: decode lm_head fp8; full-model decode quant; B>1; editing oracle
             `forward` / `_full_attn` / `_gdn`; known losers (single-pass flash-decode,
             gemma fused-add-norm, enable_gqa SDPA swap).

## 2. Context (orchestrator)
Main PP stack already includes:
- `forward_prefill` (last-token lm_head + fresh-prefill SDPA/GQA)
- bucketed prefill CUDA graph (`GraphDecoderQwen35._prefill_graph`)
- selective fp8 on MLP `gate_up` via `ANE_QWEN35_PREFILL_GEMM=auto` (T≥1024)

Prior RESULT notes residual PP may still sit in **GDN prefill + unfused hybrid
tail**. Recipe-backed high-priority PP levers (bucket, fp8) are consumed — this
cycle is **measure → one candidate**.

## 3. Ground rules
- Work ONLY in this worktree. Oracle untouched; optimize task/graph prefill only.
- REUSE FIRST: flashinfer / Triton / sgl_kernel / existing `ops/gdn*` before custom.
- Smoke: `python -m omoe.smoke` before/after edits.
- Gate: `python -m omoe.gate_qwen35 128` (NOT `omoe.gate`).
- Keep VERDICT notes. Prefer ONE wired candidate after the profile triage.
- Time ops under graph replay / CUDA events when claiming GPU cost (no eager
  per-op wall for KV-length-sensitive claims).

## 4. Judges / baseline
1. `python -m omoe.smoke`
2. Baseline bench (+ optional auto fp8 env matching how you will claim the win)
3. **Mandatory profile** of current `forward_prefill` (eager and/or inside prefill
   graph replay) at T=4096 (and ideally 8192): top kernels / roles with %.
4. After candidate: smoke → gate → bench h2h; ollama `placement=gpu`

## 5. Option space (after profile — pick the top bucket only)
Examples (only if profile justifies ≥~5% of prefill busy or clear wall gap):
1. Fuse GDN prefill prep (norms / projections / conv / gated RMS) with existing
   Triton/flashinfer patterns from decode `ops/gdn_decode.py` — **prefill** twin.
2. Prefill SwiGLU path: improve `ANE_QWEN35_PREFILL_SWIGLU` so 8k does not lose
   to concat (prior MIXED opt-in).
3. Eliminate remaining strided / redundant copies on hybrid prefill (projection-
   weight-fusion lesson).
4. If profile shows **no** actionable bucket → STOP with the profile table; do not
   force a cosmetic fusion.

## 6. Report → RESULT.md
Baseline; **profile table**; chosen candidate + rejects; final PP/decode; files;
recipes consulted; cost. Measured numbers only.

## 7. Finish
1. Commit on this branch  
2. Write RESULT.md  
3. Print: `TASK-DONE qwen35-2b-rtx5070-prefill-gdn-tail`

## 8. Environment
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane
export OLLAMA_HOST=127.0.0.1:11434
```
NOT the B200 box. Weights: HF `Qwen/Qwen3.5-2B`. Peer: ollama `qwen3.5:2b-bf16`.
