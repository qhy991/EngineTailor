<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->

# Prefill, frame and heterogeneous scheduling

[Library index](../README.md)

| Implementation | Model | Backend | Reuse |
|---|---|---|---|
| [clef-prefill-specialization-with-stock-fallback](#clef-prefill-specialization-with-stock-fallback) | clef_flash | ane, mlx, msl | adapt |
| [minicpm-prefill-final-row-head](#minicpm-prefill-final-row-head) | minicpm | mlx | adapt |
| [qwen3-m4-lazy-prefix-prefill](#qwen3-m4-lazy-prefix-prefill) | qwen3 | mlx | adapt |
| [qwen3-token-lookahead-kv-presizing](#qwen3-token-lookahead-kv-presizing) | qwen3 | mlx | adapt |
| [tts-nonstreaming-prefix-and-frame-schedule](#tts-nonstreaming-prefix-and-frame-schedule) | qwen3_tts | mlx | adapt |
| [image-fc25-source-bound-construction](#image-fc25-source-bound-construction) | qwen_image21 | mlx | reference |

## clef-prefill-specialization-with-stock-fallback

clef prefill specialization with stock fallback

Family: `clef_flash`. Backend: ane, mlx, msl. Reuse: `adapt`.

Contract: Fast GDN only for no mask/no cache, eval, B1 BF16,2<=L<=4096,default GPU. Other calls use stock mixer. Install frontier chosen by chip; weights/parameter-array identity checked.

- `enginetailor/models/clef_flash/engine.py`: `prefill_or_stock_gdn_type`, `load`

Context and evidence: These fallback predicates define support. They are reusable dispatch discipline, not permission to make a new model use the Clef kernel by matching only its final tensor shape.

Inspect metadata with `python -m orchestrate.metal_library show clef-prefill-specialization-with-stock-fallback`.

Evidence owners: `enginetailor/models/clef_flash/README.md`, `enginetailor/models/clef_flash/a04.py`, `enginetailor/models/clef_flash/m4a012.py`, `enginetailor/models/clef_flash/protocol_contract.py`, `enginetailor/models/clef_flash/qualify.py`.

## minicpm-prefill-final-row-head

minicpm prefill final row head

Family: `minicpm`. Backend: mlx. Reuse: `adapt`.

Contract: Fresh B1 prefill retains complete decoder, final norm and all native KV, then projects only the last row consumed by session; untied full-vocabulary head and unchanged dtype.

- `enginetailor/models/minicpm/candidate.py`: `LocalSeams.step_call`

- `enginetailor/models/minicpm/engine.py`: `Session.verify_top1`

Context and evidence: The saved work depends on real consumer liveness. Other backends may already prune prefix logits, and head GEMM row geometry can alter reductions.

Inspect metadata with `python -m orchestrate.metal_library show minicpm-prefill-final-row-head`.

Evidence owners: `recipes/minicpm-prefill-last-position-head.md`, `runs/minicpm-prefill-last-position-head/RESULT.md`.

## qwen3-m4-lazy-prefix-prefill

qwen3 m4 lazy prefix prefill

Family: `qwen3`. Backend: mlx. Reuse: `adapt`.

Contract: Only fresh native single-chunk B1 prefix with1<len<=513 andchunk512; retain prefix KV roots until final token completion or exception/early-close drain.

- `enginetailor/models/mlx/m4/prefill_schedule.py`: `LazyPrefillSession`, `LazyPrefillSession.prefill_logits`, `LazyPrefillSession.top1`, `LazyPrefillSession.materialize_logits`, `LazyPrefillSession.close`

Context and evidence: Source records a narrow native filter and requires full HTTP/quality source confirmation; do not equate kernel-time overlap with complete-answer gain.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-m4-lazy-prefix-prefill`.

Evidence owners: `recipes/mlx-padded-batch-retains-m1-projection-reduction.md`, `enginetailor/models/mlx/m4/prefill_schedule.py`.

## qwen3-token-lookahead-kv-presizing

qwen3 token lookahead kv presizing

Family: `qwen3`. Backend: mlx. Reuse: `adapt`.

Contract: Fresh request-owned native KV, rounded capacity,4096-token prefix chunks, one token lookahead, token-only async_eval; allocation remains within TTFT and written-prefix visibility is preserved.

- `enginetailor/models/mlx/candidate_fusion.py`: `generate_tokens`, `_prefill_logits`

Context and evidence: Module header still marks composed context task pending. Recorded per-case screens do not qualify whole declared range; do not evaluate extra cache views if that prevents donation.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-token-lookahead-kv-presizing`.

Evidence owners: `enginetailor/models/mlx/candidate_fusion.py`, `runs/m4ctx-pipelined-generate/RESULT.md`.

## tts-nonstreaming-prefix-and-frame-schedule

tts nonstreaming prefix and frame schedule

Family: `qwen3_tts`. Backend: mlx. Reuse: `adapt`.

Contract: Pinned B1 CustomVoice model/speaker/language/instruct, original non-streaming layout, fresh Talker and predictor caches and request RNG; source generation policy is fixed by contract.

- `enginetailor/models/qwen3_tts/mlx/generate.py`: `prepare`, `generate`

- `enginetailor/models/qwen3_tts/mlx/runtime.py`: `run`

Context and evidence: Runtime schedule and adaptation reference. It is not itself an isolated measured speedup; full utterance EOS/audio semantics are part of reuse.

Inspect metadata with `python -m orchestrate.metal_library show tts-nonstreaming-prefix-and-frame-schedule`.

Evidence owners: `enginetailor/models/qwen3_tts/mlx/README.md`, `enginetailor/models/qwen3_tts/README.md`, `tasks/qwen3-tts.md`.

## image-fc25-source-bound-construction

image fc25 source bound construction

Family: `qwen_image21`. Backend: mlx. Reuse: `reference`.

Contract: Model constructor changes the upstream transformer class only for the archived snapshot. Select streaming image-forward only for1024or2304image tokens and preserve superclass behavior otherwise. Requires pinned mflux APIs, checkpoint and external reproduction context.

- `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/candidate/engine.py`: `StreamingOutputTransformer.__call__`, `create_model`

Context and evidence: fc25 is an archived experimental snapshot distinct from current C011. The two-resolution exact-RGB exploratory measurements belong to the complete snapshot; stable gain and full qualification remain unverified, and no per-mechanism attribution is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-fc25-source-bound-construction`.

Evidence owners: `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/README.md`.

## Related mechanisms with another primary function

- [clef-steel-projection-split-and-width-two-mapping](../operators/projection.md#clef-steel-projection-split-and-width-two-mapping)

- [qwen3-m-scoped-w8-projections](../operators/projection.md#qwen3-m-scoped-w8-projections)

- [image-fc25-modulation-before-broadcast](../operators/normalization.md#image-fc25-modulation-before-broadcast)

- [minicpm-local-compile-and-position-tables](../operators/normalization.md#minicpm-local-compile-and-position-tables)

- [qwen3-norm-weight-cast-memoization](../operators/normalization.md#qwen3-norm-weight-cast-memoization)

- [qwen3-rope-table-memoization](../operators/rope.md#qwen3-rope-table-memoization)

- [clef-packed-lookahead-eight-lane-gdn](../operators/gdn.md#clef-packed-lookahead-eight-lane-gdn)

- [clef-prefill-gdn-conv-and-gated-norm](../operators/gdn.md#clef-prefill-gdn-conv-and-gated-norm)

- [d3-zero-history-causal-convolution](../operators/convolution.md#d3-zero-history-causal-convolution)

- [clef-a04-gpu-ane-int8-column-split](../operators/mlp.md#clef-a04-gpu-ane-int8-column-split)

- [clef-m4-fused-gpu-ane-handoff-and-merge](../operators/mlp.md#clef-m4-fused-gpu-ane-handoff-and-merge)

- [clef-ane-load-time-program-cache-and-sealing](../execution/graphs.md#clef-ane-load-time-program-cache-and-sealing)

- [tts-predictor-fifteen-step-compile](../execution/graphs.md#tts-predictor-fifteen-step-compile)

- [tts-whole-codec-frame-compile](../execution/graphs.md#tts-whole-codec-frame-compile)

- [image-fc25-block-scope-weight-lifetime](../execution/state.md#image-fc25-block-scope-weight-lifetime)

- [mlx-session-lazy-graph-state-ownership](../execution/state.md#mlx-session-lazy-graph-state-ownership)

- [minicpm-official-dspark-accept-verify-schedule](../execution/speculation.md#minicpm-official-dspark-accept-verify-schedule)
