<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->

# Speculative verification and drafting

[Library index](../README.md)

| Implementation | Model | Backend | Reuse |
|---|---|---|---|
| [minicpm-official-dspark-accept-verify-schedule](#minicpm-official-dspark-accept-verify-schedule) | minicpm | mlx | adapt |
| [minicpm-official-dspark-draft-network](#minicpm-official-dspark-draft-network) | minicpm | mlx | adapt |
| [minicpm-tapped-causal-block-and-prefix-rollback](#minicpm-tapped-causal-block-and-prefix-rollback) | minicpm | mlx | adapt |

## minicpm-official-dspark-accept-verify-schedule

minicpm official dspark accept verify schedule

Family: `minicpm`. Backend: mlx. Reuse: `adapt`.

Contract: Serial B1 context<=4096/output<=256; genuine seven-slot proposal -> causal target block -> contiguous acceptance -> replacement/bonus -> bounded emission and exact consumed-prefix rollback; separate five draft caches and target pending taps.

- `enginetailor/models/minicpm/dspark.py`: `DSparkEngine`, `DSparkEngine.generate`, `DSparkEngine.close`

Context and evidence: Keep OFF/ON selection manual and source-bound. New workloads need acceptance/cycle counts, output lengths and complete latency guards; algorithm presence alone is not a performance result.

Inspect metadata with `python -m orchestrate.metal_library show minicpm-official-dspark-accept-verify-schedule`.

Evidence owners: `runs/minicpm-dspark-final-qualification/RESULT.md`, `enginetailor/models/minicpm/dspark.py`.

## minicpm-official-dspark-draft-network

minicpm official dspark draft network

Family: `minicpm`. Backend: mlx. Reuse: `adapt`.

Contract: Five Qwen3 GQA layers, BF16 official62 tensors,7 proposal slots, shared target embedding/head, hidden-tap input width10240; block attention deliberately has no causal mask, unlike target verification.

- `enginetailor/models/minicpm/dspark.py`: `_network`, `Drafter`, `Drafter.forward_block`, `Drafter.propose`

Context and evidence: Model-specific original DSpark support with source MIT attribution, not a drop-in arbitrary draft. Current docstrings say support trial/default OFF; no confidence parking or quantized replacement.

Inspect metadata with `python -m orchestrate.metal_library show minicpm-official-dspark-draft-network`.

Evidence owners: `runs/minicpm-dspark-native-bringup/RESULT.md`, `runs/minicpm-dspark-block-parity/RESULT.md`.

## minicpm-tapped-causal-block-and-prefix-rollback

minicpm tapped causal block and prefix rollback

Family: `minicpm`. Backend: mlx. Reuse: `adapt`.

Contract: Tapped target rows1..8, shared offset, native capacity<=4096; return true logits and hidden taps at layers1/10/20/30/39; publish and trim every KV layer to the actually consumed contiguous prefix.

- `enginetailor/models/minicpm/candidate.py`: `LocalSeams.verify`, `LocalSeams.step_call`

- `enginetailor/models/minicpm/engine.py`: `Session.verify_top1`, `Session.trim_to`

Context and evidence: State correctness and target/draft pending context are part of the reusable mechanism; no keyword-only or isolated-array check replaces complete speculative acceptance.

Inspect metadata with `python -m orchestrate.metal_library show minicpm-tapped-causal-block-and-prefix-rollback`.

Evidence owners: `runs/minicpm-dspark-block-parity/RESULT.md`.

## Related mechanisms with another primary function

- [minicpm-padded-batched-m1-projections](../operators/projection.md#minicpm-padded-batched-m1-projections)
