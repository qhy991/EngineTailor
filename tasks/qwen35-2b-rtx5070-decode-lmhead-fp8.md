# TASK: Selective decode lm_head fp8 on current main — Qwen3.5-2B @ RTX 5070

ASSISTED edge cell (EXPERIMENT.md §5b A3). **Primary work:** port / recompose
**graph-only selective fp8 `lm_head`** onto **today's main** (FlashInfer GDN
prefill + bucket graph + gate_up fp8 already merged). Prior ceiling branch
(`task/qwen35-2b-rtx5070-ceiling` @ `89b2711`) measured **1.13×/1.09× gen** vs
bf16 graph and GATE PASS 126/128 on an older tip; after rebase onto the B200
transplant stack it fell to **125/128** — do **not** merge that stale tip.
Re-implement cleanly on current main and clear the gate.

Prefill recipe levers are exhausted on this box (see
`runs/qwen35-2b-rtx5070-prefill-residual/`). This cycle is **decode**.

## 1. Target (fixed)
- Model:     Qwen/Qwen3.5-2B (bf16; oracle stays bf16)
- Hardware:  1x NVIDIA GeForce RTX 5070 Laptop 8GB (WSL2), sm_120a, conda `ane`
- Workload:  batch=1 `--omoe-engine graph`; **decode gen_tps** @ depths 4096, 8192
- Success metric:
  - Primary: `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph`
    — lift omoe **gen_tps** @4k **and** @8k ≥**1.05×** vs this branch bf16-graph
    baseline (same knobs; use `ANE_QWEN35_DECODE_LM_HEAD=bf16` for A/B if wired).
  - Guardrail: prompt_tps must not drop >5% at 4k/8k.
  - Acceptance: `python -m omoe.gate_qwen35 128` GATE PASS + `--negative-control`.
    For lossy fp8 also run a second greedy probe (CALIBRATION). Prefer gate@256
    if the graph-length path works; if bf16 also fails@256, document as infra debt
    (prior RESULT already saw this) — do **not** treat bf16@256 FAIL as fp8-only.
- Goal:      ≥1.05× gen at both depths with GATE PASS, **OR** STOP with measured
             evidence that lm_head fp8 cannot clear 98% on current main.
- Out of scope: full-model decode quant; editing oracle `forward` / `_full_attn` /
             `_gdn`; upgrading cutlass-dsl; reopening prefill residual custom
             kernels; EXPERIENCE losers (single-pass flash-decode, gemma
             fused-add-norm, enable_gqa SDPA swap).

## 2. Context (orchestrator)
- Prior WIN (stale tip): selective `lm_head` fp8 via `omoe/backends/fp8_gemm.py`
  in graph `forward_static` only; MLP M=1 fp8 rejected (0.52–0.60×); lm_head
  microbench ~1.75×; recipe draft
  `recipes/selective-lm-head-fp8-decode.md` may exist on the ceiling branch —
  re-check / rewrite against current main.
- Env: keep `nvidia-cutlass-dsl==4.5.3` (`docs/ENV-rtx5070-flashinfer-gdn.md`).
- Current main decode baseline (post-FI residual ledger): ~76–77 gen_tps @4k
  graph; confirm with a fresh baseline on this branch before claiming speedup.
- Prefer opt-in / named fallback: `ANE_QWEN35_DECODE_LM_HEAD=fp8|bf16` (default
  `fp8` only if gate passes; otherwise default bf16 and document).

## 3. Ground rules
- Work ONLY in this worktree. Oracle untouched; graph decode path only.
- REUSE FIRST: `fp8_gemm` backend + ceiling branch diff as reference (do not
  merge that branch; cherry-pick ideas).
- Smoke before/after: `python -m omoe.smoke`
- Gate: `python -m omoe.gate_qwen35 128` (NOT `omoe.gate`)
- Isolation / microbench M=1 before wire; keep VERDICT notes.

## 4. Judges / baseline
1. `python -m omoe.smoke`
2. Baseline graph bench (bf16 lm_head)
3. Wire candidate → smoke → gate128 → negative-control → second probe → h2h bench
4. Optional gate256 only as diagnostic (see above)

## 5. Option space (ONE candidate)
1. **Primary:** selective fp8 `lm_head` on `forward_static` / graph path.
2. If gate fails on composition with current prefill stack: diagnose (numerics vs
   capture), try minimal fix (scale, dtype, capture warmup) — one repair cycle.
3. Do not widen to MLP decode fp8 (already rejected at M=1).

## 6. Report → RESULT.md
Baseline gen; microbench; gate table; final gen vs ollama; files; recipes; cost.

## 7. Finish
1. Commit on this branch
2. Write RESULT.md
3. Print: `TASK-DONE qwen35-2b-rtx5070-decode-lmhead-fp8`

## 8. Environment
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane
export OLLAMA_HOST=127.0.0.1:11434
```
NOT the B200 box. Weights: HF `Qwen/Qwen3.5-2B`. Peer: ollama `qwen3.5:2b-bf16`.
