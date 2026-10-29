<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->

# Metal optimization library

Browse by function. Model, backend and reuse readiness are filters, not competing directory trees.

Source references do not import or select a model. Catalogue-declared corpus definitions are omitted from text views; all remaining source bytes are unchanged. Recorded results remain scoped to their original source and workload.

An entry is an implementation or context record, not an independently qualified win. MLX is the host/runtime layer; MSL is shader code. One implementation can use both.

| Function | Entries |
|---|---|
| [Projection and quantization](operators/projection.md) | 47 |
| [Normalization and numeric boundaries](operators/normalization.md) | 16 |
| [RoPE and positional transforms](operators/rope.md) | 5 |
| [Attention and Q/K/V consumers](operators/attention.md) | 3 |
| [Gated recurrence and GDN preparation](operators/gdn.md) | 6 |
| [Convolution](operators/convolution.md) | 9 |
| [MLP and activation](operators/mlp.md) | 9 |
| [Graph compilation and capture](execution/graphs.md) | 13 |
| [KV, state and memory ownership](execution/state.md) | 4 |
| [Speculative verification and drafting](execution/speculation.md) | 3 |
| [Prefill, frame and heterogeneous scheduling](execution/scheduling.md) | 6 |
| [Original models and external backends](reference/baseline.md) | 3 |
| [Reports and source gaps](reference/history.md) | 14 |


## Find and inspect an implementation

```bash
python -m orchestrate.metal_library list --group projection
python -m orchestrate.metal_library list --family minicpm
python -m orchestrate.metal_library list --backend msl
python -m orchestrate.metal_library show qwen3-qkv-projection-fusion
```

Use `source ID --path PATH --symbol SYMBOL` to read a function without importing it. On main it reads the maintained source; in base-metal it reads the frozen source projection.

`direct` describes the callable subset. `adapt` retains model-bound implementations and their callers. `reference` preserves historical code or external-backend context. `evidence_only` records a mechanism whose exact code is missing. None grants a new-target correctness or speed verdict.

The canonical authoring owner is `catalog.json`. Navigation pages and the source shelf are projections. Do not edit projected source copies. Real suites, answers, weights and generated measurements are excluded.
