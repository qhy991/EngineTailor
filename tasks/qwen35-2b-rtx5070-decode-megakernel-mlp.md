# TASK: MLP-block decode megakernel — Qwen3.5-2B / RTX 5070

> **SUPERSEDED / NO-GO (2026-07-19).**  
> Survey `runs/qwen35-2b-rtx5070-decode-megakernel-survey/` found activation /
> epilogue MLP fusion cannot move the ~84% GEMV residency bucket under CUDA
> Graph. Do **not** spawn this card.
>
> Follow-on: `tasks/qwen35-2b-rtx5070-decode-persistent-gemv.md` (M=1 body GEMV
> backend / persistence / selective bitwidth).

---

## Original intent (archived — do not execute)

Probe fused SwiGLU / MLP-block residency on `_mlp_static`. Kept only as history;
see survey Go/No-Go § `decode-megakernel-mlp`.
