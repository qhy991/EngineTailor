# TASK: Fair fp8 decode board + residual close — Qwen3.5-2B @ RTX 5070

ASSISTED edge cell (EXPERIMENT.md §5b A3). **Primary work:** after selective
`lm_head` fp8+top4, (1) measure the **precision-matched absolute** decode board
required by `docs/BASELINE-qwen35-2b-rtx5070.md` dual-scoreboard hygiene, then
(2) if there is a real absolute or HBM-floor gap with an actionable bucket, ship
**one** reuse-first decode optimization (or STOP with the fair numbers + profile).

Do **not** claim wins vs ollama F16 as absolute. Keep `nvidia-cutlass-dsl==4.5.3`.

## 1. Target (fixed)
- Model:     Qwen/Qwen3.5-2B
- Hardware:  1x RTX 5070 Laptop 8GB (WSL2), sm_120a
- Workload:  batch=1 decode; depths **4096 and 8192**, `n_gen=128`
- Boards:
  - **A (already known):** omoe bf16 vs omoe `fp8+top4` — re-measure only if needed
    as control; do not treat as the absolute claim.
  - **B (required):** omoe graph **fp8+top4** (default) vs **SGLang fp8**
    (`--quantization fp8` or equivalent in `ane-anchors` / SGLang 0.5.15).
    Optional third column: ollama `qwen3.5:2b` (**Q8_0**) labeled as Q8 peer, not fp8.
- Success metric:
  - Deliver Board B table with measured `gen_tps` (and prompt_tps) at 4k/8k.
  - **If** omoe gen_tps is ≥5% behind SGLang fp8 at 4k or 8k, **OR** profile shows
    a ≥5% GPU-busy residual bucket under current fp8+top4 path: ship one candidate
    that recovers ≥**1.03×** gen at the lagging depth(s) without dropping gate.
  - Else: **STOP** with Board B + decode profile (methodology deliverable).
  - Acceptance always: `python -m omoe.gate_qwen35 128` GATE PASS + `--negative-control`
    if any engine change; measurement-only STOP still runs smoke + gate once on tip.
- Out of scope: editing oracle; prefill custom kernels; cutlass 4.6; full-model
  decode quant; mixing ollama F16 into absolute claims.

## 2. Context (orchestrator)
- Current omoe graph fp8+top4 (Board A): ~84.2 / 81.3 gen_tps @4k/8k; pure fp8
  was faster at gate (~87.6 t/s) but FAIL 125/128; top4 repair is load-bearing.
- HBM bf16 floor cited ~86.5 t/s — remaining internal gap ~3–6%.
- SGLang available: conda `ane-anchors`, sglang 0.5.15. Prefer adapting
  `scripts/bench_fp8_fairness.sh` / `measure_sglang.py` for **Qwen3.5-2B decode**
  cells (4k/8k gen), not only B200 prefill matrix.
- 8 GiB VRAM: keep mem-fraction conservative; if SGLang OOM, document and fall
  back to shorter fair cells + STOP (still report what ran).

## 3. Ground rules
- Work ONLY in this worktree. Oracle untouched.
- REUSE FIRST: existing measure scripts, fp8_gemm, recipes
  `selective-lm-head-fp8-decode`, dual-scoreboard BASELINE text.
- Smoke before/after code edits. Gate after any engine change.
- Prefer ONE candidate after Board B + profile triage, e.g.:
  - cheaper top-k repair (K=1/2) if gate still ≥98% and gen rises;
  - fuse/eliminate residual decode tail only if profile nominates ≥5%;
  - do not widen MLP fp8 (prior M=1 rejects).

## 4. Judges / baseline
1. `python -m omoe.smoke`
2. Board B: omoe fp8+top4 vs SGLang fp8 @4k/8k (same-session or back-to-back)
3. Decode profile (CUDA events / Kineto) of current graph step @4k
4. Optional candidate → smoke → gate → control → re-bench Board A depths

## 5. Report → RESULT.md
Board A (cite/reconfirm); **Board B table**; profile; candidate or STOP; files;
recipes; cost. Explicitly label precision of every peer.

## 6. Finish
1. Commit on this branch
2. Write RESULT.md
3. Print: `TASK-DONE qwen35-2b-rtx5070-fp8-fair-decode`

## 7. Environment
```bash
# omoe
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane
export OLLAMA_HOST=127.0.0.1:11434
# SGLang peer (separate env)
conda activate ane-anchors
# ninja on PATH if flashinfer JIT needs it
```
Weights: HF `Qwen/Qwen3.5-2B`. NOT the B200 box.
