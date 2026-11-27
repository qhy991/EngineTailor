---
id: minicpm-official-dspark-draft-network
op: e2e.pipeline
technique: speculative-offload
bottleneck: acceptance-rate
hardware: Apple M4, MLX BF16
regime: decode, speculative drafting with DSpark
verdict: CONDITIONAL
effect: Five Qwen3 GQA layers over 10240-wide target-hidden input, seven proposal slots per call, shared target embedding/head; block attention deliberately has no causal mask because every proposal slot conditions on the same consumed prefix, while target verification block is causal; default OFF, no confidence parking or quantized replacement
evidence: runs/minicpm-dspark-native-bringup/RESULT.md, runs/minicpm-dspark-block-parity/RESULT.md
source: metal-library catalog migration + minicpm-official-dspark-draft-network
date: 2026-10-31
preconditions: Five Qwen3 GQA layers, BF16 official 62 tensors, 7 proposal slots, shared target embedding/head, hidden-tap input width 10240; block attention deliberately has no causal mask, unlike target verification
code: enginetailor/models/minicpm/dspark.py:_network,Drafter,Drafter.forward_block,Drafter.propose
transfer: applegpu_g17d/Inkling-2-Mini DSpark (3 layers, 4 taps, RNN Markov head) 2026-11-24 HELD (non-causal draft block vs causal verify; draft bit-equal to oMLX 0.8.2)
---

A hidden-tap speculative draft block is not a small causal decoder. The MiniCPM DSpark drafter is five Qwen3 GQA layers over a 10240-wide target-hidden input, emits seven proposal slots per call, and shares the target's embedding and head. Its block attention deliberately has no causal mask, because every proposal slot conditions on the same consumed prefix, while the target verification block over those slots is causal; do not copy one mask into the other. The network is model-specific official BF16 support (62 tensors, MIT attribution), default OFF, with no confidence parking or quantized replacement.

Model-specific original DSpark support with source MIT attribution, not a drop-in arbitrary draft. Current docstrings say support trial/default OFF; no confidence parking or quantized replacement.
