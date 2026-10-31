---
id: d3-fp16-projection-copy-lifetime
op: gemm.projection
technique: weight-fusion
bottleneck: memory-capacity
hardware: Apple M2, MLX BF16
regime: both, dtype-and-residency trade
verdict: CONDITIONAL
effect: Materialize one F16 copy per Model instance shared across every arm selecting gemm_dtype=f16; keep a conversion census (tensor count, non-finite tensors, changed tensors/values) and reject non-finite conversion before timing; on d3-lite the metric rides a promoted bundle that also changes kernels and compilation, so no isolated F16 gain is established
evidence: enginetailor/models/d3lite/README.md, EXPERIENCE.md, orchestrate/gate_registry.py, enginetailor/models/d3lite/gate_final.py
source: metal-library catalog migration + d3-fp16-projection-copy-lifetime
date: 2026-10-31
preconditions: One evaluated F16 weight-copy portfolio shared by all arms of a Model instance, reject nonfinite conversion before measurement; activations convert to F16 for matmul and results round to BF16
code: enginetailor/models/d3lite/engine.py:Model.f16_weights,Arm._linear,load
---

F16 projection weight copies are a dtype-and-residency trade, not a quantization result. Materialize one F16 copy per Model instance and share it across every arm that selects `gemm_dtype=f16`; keep a conversion census (tensor count, non-finite tensors, changed tensors/values) and reject a non-finite conversion before any timing. Activations still convert to F16 for the matmul and results round back to BF16, so the change moves arithmetic as well as residency and needs conversion counts, memory accounting, its own model-quality gate and a production-boundary measurement. On d3-lite the metric rides a promoted bundle that also changes kernels and compilation, so no isolated F16 gain is established.

Changes arithmetic and residency. Do not copy without conversion counts, memory accounting, own-model quality and production-boundary measurement.
