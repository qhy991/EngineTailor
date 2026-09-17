# TASK: Transplant B200 prefill/engine wins onto Qwen3.5-2B @ RTX 5070

ASSISTED edge cell (EXPERIMENT.md §5b A3). **This cycle's PRIMARY work is
transplanting verified B200 mechanisms**, not inventing new kernels and not
re-running the selective `lm_head` fp8 decode candidate (that lives on
`task/qwen35-2b-rtx5070-ceiling` / RESULT there — out of scope here unless you
rebase onto it after PP wins).

## 1. Target (fixed)
- Model:     Qwen/Qwen3.5-2B (bf16, HF cache)
- Hardware:  1x NVIDIA GeForce RTX 5070 Laptop 8GB (WSL2), sm_120, conda `ane`
- Workload:  batch=1; **prefer prefill / PP@4k+8k** (ollama-std `prompt_tps`),
             while **not regressing** graph decode gen_tps @4k/8k
- Success metric:
  - Primary: `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph`
    — lift omoe **prompt_tps** @4096 and @8192 vs this branch's measured baseline
    (same-session ollama peer `qwen3.5:2b-bf16`, GPU placement).
  - Guardrail: graph **gen_tps** @4k and @8k must not drop >3% vs baseline.
  - Acceptance: `python -m omoe.gate_qwen35 128` GATE PASS + `--negative-control` convicts.
- Goal:      Ship ≥1.15× prompt_tps @4k **or** @8k from transplanting B200 PP
             mechanisms (see §5), **OR** a written argument (with numbers) that
             each listed transplant does not apply / regresses on this hybrid
             GDN model. Prefer **reuse of B200 code patterns** in
             `omoe/model.py` / EXPERIENCE over greenfield.
- Out of scope: full-model decode weight quant; re-trying EXPERIENCE losers on
             this target (single-pass flash-decode; gemma fused-add-norm;
             enable_gqa SDPA swap); B>1 batched serving; other models; editing
             oracle `forward` / `_full_attn` / `_gdn`.

## 2. Why this task exists (orchestrator note — read this)
The previous ceiling cycle stopped after a decode `lm_head` fp8 win and never
reached the B200 transplant menu. **You must start with §5 transplants.**
Do not open with another decode-quant candidate.

## 3. Ground rules
- Work ONLY in this worktree. Oracle paths untouched.
- REUSE FIRST: read EXPERIENCE lines
  `qwen3-4b/b200/prefill-PP@4k8k`, `pp-absolute-fp8`, `batched-prefill-residual`,
  and recipes `projection-weight-fusion`, `prefill-bucket-graph-capture`.
  Cite each in RESULT.md (held / did not hold / not applicable + why).
- Smoke: `python -m omoe.smoke` before/after edits.
- Gate: `python -m omoe.gate_qwen35 128` (NOT `omoe.gate`). Lossy fp8 prefill
  also needs gate@256 **if that command is healthy on this box**; if gate@256
  fails on bf16 too, record it and do not block a PP-only win that passes @128.
- Keep VERDICT notes; never delete candidates.

## 4. Judges / baseline
1. `python -m omoe.smoke`
2. Record baseline: `gate_qwen35 128` + `bench_ollama_std ... --omoe-engine graph --note b200-transplant-baseline`
3. After each candidate: smoke → gate_qwen35 128 → bench_ollama_std graph head-to-head
4. Confirm ollama `placement=gpu`

## 5. Option space — B200 transplant menu (mandatory order)

Port mechanisms from `omoe/model.py` `forward_prefill` / related EXPERIENCE.
Adapt to the **hybrid** Qwen3.5 graph/eager prefill path in `model_qwen35.py` /
`graph_decode_qwen35.py` (GDN layers + 6 full-attn). Skip items that cannot map;
write why.

1. **Last-token lm_head slice for prefill** (EXPERIENCE prefill-PP@4k8k #1) —
   prefill only needs logits[-1]; avoid full-T × vocab GEMM.
2. **Fused SwiGLU** `flashinfer.activation.silu_and_mul` (or sgl equivalent) on
   prefill MLP path — contiguous fused gate_up; keep decode path unless A/B
   shows win.
3. **Split-QKV / contiguous norms for prefill** (`projection-weight-fusion`
   lesson: split when norms need contiguous inputs) on full-attn layers.
4. **Prefill CUDA-graph / bucket capture** (`prefill-bucket-graph-capture`) if
   wall≫GPU-busy remains after 1–3.
5. **Opt-in fp8 prefill GEMMs** (`ANE_PREFILL_GEMM` / `omoe/backends/fp8_gemm.py`)
   only after bf16 transplants land or are rejected — A/B on sm_120; short-T may
   regress (B200 lesson: threshold ~1024).

One candidate at a time. Measure. Gate. Log rejects.

## 6. Report → RESULT.md
Baseline numbers; each transplant (held/fail/N/A); final PP + decode vs ollama;
files; roofline note; manifest; cost; recipes cited.

## 7. Finish
1. Commit on this branch  
2. Write RESULT.md  
3. Print: `TASK-DONE qwen35-2b-rtx5070-b200-transplant`

## 8. Environment
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane
export OLLAMA_HOST=127.0.0.1:11434
```
NOT the B200 box — ignore B200 `ANE_MODEL_DIR` / `sglang` env hints.
Weights: HF `Qwen/Qwen3.5-2B`. Peer: ollama `qwen3.5:2b-bf16`.
