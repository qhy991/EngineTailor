---
id: d3-gdn-fused-operand-preparation
op: gdn.recurrent
technique: op-fusion
bottleneck: numerics-acceptance
hardware: Apple M2, MLX BF16
regime: prefill, GDN operand chain
verdict: CONDITIONAL
effect: Run the whole GDN operand chain as one kernel over BF16 contiguous q/k/v projection order with weight layout [C,4,1] and C=2*Hk*Dk+Hv*Dv; fusion removes intermediate BF16 roundings that separate graph nodes introduce; source-reported promoted bundle does not establish bit-exactness or a separate gain for this primitive
evidence: enginetailor/models/d3lite/README.md, EXPERIENCE.md, orchestrate/gate_registry.py, enginetailor/models/d3lite/gate_final.py
source: metal-library catalog migration + d3-gdn-fused-operand-preparation
date: 2026-10-31
preconditions: BF16 contiguous q/k/v projection order, weight[C,4,1], C=2HkDk+HvDv, Dk/Dv multiple32; conv, SiLU, split and l2norm in FP32; q carries extra Dk^-0.5 scaling
code: enginetailor/models/d3lite/kernels.py:fused_prep; enginetailor/models/d3lite/native/gdn_fused_prep.metal
---

Run the whole GDN operand chain as one kernel over a BF16 contiguous q/k/v projection order with weight layout [C,4,1] and C=2*Hk*Dk+Hv*Dv. Keep causal conv accumulation, SiLU, q/gate split and q/k l2norm in FP32, put the extra Dk^-0.5 scale on q, and write one BF16 result. The fusion removes the intermediate BF16 roundings that the separate graph nodes introduce, which is a numerics argument; the source-reported promoted bundle does not establish bit-exactness or a separate gain for this primitive.

Removes intermediate BF16 roundings relative to separate nodes. Source-reported bundle result does not establish bit-exactness or a separate gain for this fused primitive.
