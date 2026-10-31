---
id: d3-zero-history-causal-convolution
op: gdn.recurrent
technique: kernel-substitution
bottleneck: numerics-acceptance
hardware: Apple M2, MLX BF16
regime: prefill, zero-history causal depthwise convolution
verdict: CONDITIONAL
effect: Causal depthwise convolution over BF16 x[1,L,C] with weight[C,S,1] accumulates taps in FP32 in fixed ApxInf tap order and writes BF16; assumes zero history so one launch covers a fresh prefill sequence; cached decode needs a separate state protocol
evidence: enginetailor/models/d3lite/README.md, EXPERIENCE.md, orchestrate/gate_registry.py, enginetailor/models/d3lite/gate_final.py
source: metal-library catalog migration + d3-zero-history-causal-convolution
date: 2026-10-31
preconditions: BF16 x[1,L,C], weight[C,S,1], FP32 tap-order accumulation and BF16 output; zero history only; cached decode convolution requires another state protocol
code: enginetailor/models/d3lite/kernels.py:causal_conv; enginetailor/models/d3lite/native/causal_depthwise_conv.metal
---

A causal depthwise convolution over BF16 x[1,L,C] with weight[C,S,1] accumulates taps in FP32 in the fixed ApxInf tap order and writes BF16. It assumes zero history: rows before 0 contribute zero, so one launch covers a fresh prefill sequence. It is a candidate primitive, not a streaming convolution: cached decode needs a separate state protocol carrying the last S-1 rows, and changing the tap order breaks the BF16 parity the oracle expects.

Preserve ApxInf tap order. It is a candidate primitive, not an implementation of arbitrary streaming convolution.
