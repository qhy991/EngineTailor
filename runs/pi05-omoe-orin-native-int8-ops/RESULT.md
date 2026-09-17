---
verdict: STOP
gate: n/a
summary: "SUPERSEDED by owner mid-flight. Colleague confirms bf16 alone can reach ~200+ ms; abort INT8 quant route. Next: bf16 custom ops under Manager."
---

# RESULT — pi05-omoe-orin-native-int8-ops (SUPERSEDED)

Owner abort 2026-07-24: partner reports **bf16** cold path can reach **~200+ ms**.
Do **not** pursue INT8/W8 quant. Resume bf16 tip (~383.9 ms) and dig headroom via
**omoe-owned bf16 operators** (Triton/CUTLASS fused GEMM/epilogue/attn), Manager-owned
task drafting + dispatch.

No tip code landed from this worker. Probe only: naive `_int_mm` loses to bf16 on sm_87.
