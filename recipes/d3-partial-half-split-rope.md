---
id: d3-partial-half-split-rope
op: rope
technique: kernel-substitution
bottleneck: numerics-acceptance
hardware: Apple M2, MLX BF16
regime: prefill, partial rotary_dim <= D
verdict: CONDITIONAL
effect: Partial rotary is not the full-dimension kernel with a mask; flatten the grid over half_dim + (D - rotary_dim) slots per (b,h,t): first half_dim slots rotate half-split pairs, remaining slots copy the unrotated tail unchanged; no measured effect recorded in catalog
evidence: enginetailor/models/d3lite/README.md, EXPERIENCE.md, orchestrate/gate_registry.py, enginetailor/models/d3lite/gate_final.py
source: metal-library catalog migration + d3-partial-half-split-rope
date: 2026-10-31
preconditions: Float[B,H,T,D], int32 positions[B,T], FP32 inverse frequencies; positive even rotary_dim<=D; rotates half-split pairs and copies unrotated tail; no multimodal multi-axis position support
code: enginetailor/models/d3lite/kernels.py:half_split_rope; enginetailor/models/d3lite/native/rope_half_split.metal
---

Partial rotary is not the full-dimension kernel with a mask. For positive, even rotary_dim <= D (64 of 256 on d3-lite, base 1e7), flatten the grid over `half_dim + (D - rotary_dim)` slots per (b,h,t): the first half_dim slots rotate half-split pairs (element d with d+half_dim, same angle from the int32 position and FP32 inverse frequency); the remaining slots copy the unrotated tail unchanged. Keep positions as an int32 [B,T] array and inverse frequencies FP32, and preserve the original cast/order contract around the rotation. This primitive has no multimodal multi-axis position support, so a new target must supply its position producer explicitly.

Does not implement multimodal multi-axis positions. New target must preserve position producer and original cast/order contract.
