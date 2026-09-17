# TASK: B200→5070 migrate wave (parent dispatch)

> Orchestrator card. Children are independently spawnable after **P0 inventory**.
> Transfer matrix: [`docs/B200-TO-5070-TRANSFER.md`](../docs/B200-TO-5070-TRANSFER.md).

## Spawn order (suggested)

| order | slug | focus |
|---|---|---|
| P0 | `qwen35-2b-rtx5070-b200-migrate-inventory` | compile/import + GO table |
| P1a | `qwen35-2b-rtx5070-migrate-sgl-prelude` | SGL rope_store/qknorm on full-attn |
| P1b | `qwen35-2b-rtx5070-migrate-qk-fuse` | fused qknorm+rope+KV store |
| P1c | `qwen35-2b-rtx5070-decode-body-bytes` | decode bytes/token (local, not DeepGEMM) |
| P1d | `qwen35-2b-rtx5070-sglang-decode-diff` | Board B attribution (needs SGLang) |
| P2 | `qwen35-2b-rtx5070-migrate-merged-qkv` | after prelude consumer |
| P2 | `qwen35-2b-rtx5070-migrate-fp8-role-select` | B28 *policy* on sm_120 backends |
| P2 | `qwen35-2b-rtx5070-migrate-fa4-attn` | FA4 bakeoff discipline |
| P3 | `qwen35-2b-rtx5070-migrate-swiglu-epilogue` | expect STOP without deep_gemm |
| P3 | `qwen35-2b-rtx5070-migrate-norm-quant-fuse` | WAIT for fp8+JIT stack |

## Non-goals
- Reopen explore-8 PARK levers (PDL/multistream/graph-topo)
- Reopen bf16 M=1 GEMV / megakernel (ANTI)
- Push to origin unless owner asks

## Finish
When inventory RESULT lands, mark children DISPATCHED/DEFERRED in that RESULT
and archive this parent with a pointer — or leave open as the wave index.
