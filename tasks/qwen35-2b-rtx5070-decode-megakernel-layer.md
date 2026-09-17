# TASK: Single hybrid-layer decode megakernel probe — Qwen3.5-2B / RTX 5070

> **SUPERSEDED / NO-GO (2026-07-19).**  
> Survey `runs/qwen35-2b-rtx5070-decode-megakernel-survey/` NO-GO'd layer
> megakernels: hybrid GDN+full needs two shapes; remaining clusters are sub-3%
> while GEMV/fp8 stays ~84%. Do **not** spawn this card.
>
> Follow-on: `tasks/qwen35-2b-rtx5070-decode-persistent-gemv.md`.

---

## Original intent (archived — do not execute)

Probe one layer-kind fuse (full or GDN) under the existing CUDA Graph. See
survey Go/No-Go § `decode-megakernel-layer` and recipe
`qk-norm-rope-fusion-under-graph` (held on this target).
