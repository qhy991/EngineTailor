# TASK: Prefill fp8 GEMMs for Qwen3.5-2B @ RTX 5070 (auto threshold)

ASSISTED edge cell (EXPERIMENT.md §5b A3). **Primary work:** transplant B200
`pp-absolute-fp8` / `omoe/backends/fp8_gemm.py` onto the hybrid Qwen3.5
**prefill** path only. Decode stays bf16. Do **not** reopen decode `lm_head` fp8
(composition FAIL 125/128 after b200-transplant).

## 1. Target (fixed)
- Model:     Qwen/Qwen3.5-2B (bf16 weights on disk; oracle stays bf16)
- Hardware:  1x NVIDIA GeForce RTX 5070 Laptop 8GB (WSL2), sm_120, conda `ane`
- Workload:  batch=1 graph engine; PP at ollama-std depths 4096 and 8192
             (also A/B short T≈64 to confirm short-prompt policy)
- Success metric:
  - Primary: `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph`
    — lift omoe **prompt_tps** @4096 and/or @8192 vs this branch baseline
    (same-session ollama `qwen3.5:2b-bf16`, GPU placement).
  - Guardrail: graph **gen_tps** @4k/@8k must not drop >3% vs baseline.
  - Acceptance: `python -m omoe.gate_qwen35 128` GATE PASS + `--negative-control`.
    For lossy fp8: also attempt `gate_qwen35 256`; if bf16 also fails @256,
    record harness debt and do not block a win that passes @128 with Paris + control.
- Goal:      Ship ≥1.08× prompt_tps @4k **or** @8k with opt-in / auto fp8 prefill
             GEMMs, **OR** a written STOP with numbers (e.g. sm_120 `_scaled_mm`
             regresses vs bf16 at long T). Prefer **auto**: fp8 when T≥threshold
             (B200 default idea ~1024), bf16 below — bf16 remains correctness default
             reference for A/B.
- Out of scope: decode weight quant / lm_head fp8; B>1; editing oracle
             `forward` / `_full_attn` / `_gdn`; re-trying known losers.

## 2. Context (orchestrator)
Main already has:
- B200 prefill transplants (`forward_prefill`, last-token lm_head, SDPA/GQA)
- Prefill bucket CUDA-graph (`GraphDecoderQwen35._prefill_graph`) — PP ~6612/@4k
Next deferred lever from EXPERIENCE / prior RESULT: **fp8 prefill GEMMs**.
Reuse `omoe/backends/fp8_gemm.py` and EXPERIENCE `qwen3-4b/b200/pp-absolute-fp8`.
Adapt to hybrid layers (full-attn projections + MLP; decide GDN projections
with measurement — do not blindly fp8 everything).

## 3. Ground rules
- Work ONLY in this worktree. Oracle untouched; quantize **graph/task prefill
  path only** (`forward_prefill` and helpers it calls).
- REUSE FIRST: `fp8_gemm.py`, B200 `ANE_PREFILL_GEMM=bf16|fp8|auto` pattern in
  `omoe/model.py` / EXPERIENCE. Cite held / did not hold on sm_120 hybrid.
- Smoke before/after: `python -m omoe.smoke`
- Gate: `python -m omoe.gate_qwen35 128` (NOT `omoe.gate`)
- Keep VERDICT notes; never delete candidates.
- Prefill graph capture must remain valid: all quant ops device-side / capturable
  (B200 lesson). If capture breaks, fix or STOP with numbers.

## 4. Judges / baseline
1. `python -m omoe.smoke`
2. Baseline (bf16 default): `gate_qwen35 128` +
   `bench_ollama_std ... --omoe-engine graph --note prefill-fp8-baseline`
3. Microbench / role A/B on 5070 at M=T for key GEMMs before wiring all roles
4. After candidate: smoke → gate → bench h2h; confirm ollama `placement=gpu`
5. Short-T check @64 (or similar): auto must not regress badly vs bf16

## 5. Option space (mandatory order)
1. **Inventory + microbench** which prefill GEMMs win with fp8 W8A16 / `_scaled_mm`
   on sm_120 at T=64 and T=4096 (full-attn q/o/gate_up/down; GDN roles separate).
2. **Wire reuse** `fp8_gemm` into `forward_prefill` behind
   `ANE_QWEN35_PREFILL_GEMM=bf16|fp8|auto` (or shared `ANE_PREFILL_GEMM` if clean).
   auto = fp8 iff T≥`ANE_PREFILL_FP8_MIN_T` (tune; start from 1024).
3. **Default stays bf16** for correctness reference; document best-choice.
4. Do **not** start decode quant or new attention kernels this cycle.

## 6. Report → RESULT.md
Baseline; microbench table; each candidate; final PP+decode; files; recipe/EXPERIENCE
citations; manifest; cost. Measured numbers only.

## 7. Finish
1. Commit on this branch  
2. Write RESULT.md  
3. Print: `TASK-DONE qwen35-2b-rtx5070-prefill-fp8`

## 8. Environment
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane
export OLLAMA_HOST=127.0.0.1:11434
```
NOT the B200 box. Weights: HF `Qwen/Qwen3.5-2B`. Peer: ollama `qwen3.5:2b-bf16`.
