# RESULT - qwen35-2b-rtx5070-prefill-residual

## Summary

STOP with fresh post-FlashInfer profile. The current graph prefill stack is already
at the accepted FlashInfer GDN + auto fp8 `mlp_gate_up` state. The largest measured
bucket is `mlp.gate_up`, but the only obvious remaining reuse lever there
(`sgl-kernel` fused fp8 activation quant) is not usable in this CUDA 13 env. The
next reuse lever, cuDNN causal conv for `gdn.conv1d`, exposes a Python wrapper but
fails at runtime with a missing C symbol. I did not touch decode `lm_head` fp8 or
the oracle.

## Baseline / Final Metric

Command:

```bash
ANE_QWEN35_PREFILL_GEMM=auto ANE_QWEN35_PREFILL_FP8_MIN_T=1024 \
python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 \
  --engine both --omoe-engine graph --note qwen35-prefill-residual-baseline
```

| stack | depth | prompt_tps | gen_tps | ms/tok |
|---|---:|---:|---:|---:|
| ollama | 4096 | 4154.1 | 70.6 | 14.16 |
| omoe-graph | 4096 | 9727.7 | 76.8 | 13.02 |
| ollama | 8192 | 4371.8 | 68.8 | 14.53 |
| omoe-graph | 8192 | 9626.8 | 75.5 | 13.24 |

No source candidate was accepted, so this baseline is also the final metric.

## New Profile

Role attribution profiles `forward_prefill` with the required production knobs.
Graph replay was separately timed under CUDA events/profiler.

### T=4096

`forward_prefill` total GPU-busy: 410.653 ms, attribution coverage 92.9%.
Graph replay event median: 406.930 ms; profiler kernel sum: 397.737 ms.

| role | ms | share |
|---|---:|---:|
| mlp.gate_up | 73.991 | 18.0% |
| mlp.down | 61.362 | 14.9% |
| gdn.conv1d | 50.070 | 12.2% |
| gdn.chunk_core | 48.678 | 11.9% |
| gdn.qkv_proj | 45.370 | 11.0% |
| gdn.gated_rmsnorm | 33.149 | 8.1% |
| other | 29.316 | 7.1% |
| full.attn_core | 10.501 | 2.6% |

### T=8192

`forward_prefill` total GPU-busy: 846.214 ms, attribution coverage 93.2%.
Graph replay event median: 882.989 ms; profiler kernel sum: 853.389 ms.

| role | ms | share |
|---|---:|---:|
| mlp.gate_up | 168.207 | 19.9% |
| mlp.down | 122.267 | 14.4% |
| gdn.qkv_proj | 92.107 | 10.9% |
| gdn.conv1d | 91.702 | 10.8% |
| gdn.chunk_core | 84.330 | 10.0% |
| gdn.gated_rmsnorm | 59.990 | 7.1% |
| other | 57.701 | 6.8% |
| full.attn_core | 47.716 | 5.6% |

The top graph replay kernels are consistent with the role table: large GEMMs,
`_scaled_mm`/CUTLASS fp8 GEMM, depthwise conv, FlashInfer GDN chunk core, SDPA,
and pointwise/copy kernels.

## Candidate / Rejects

| candidate | result |
|---|---|
| `sgl-kernel==0.3.21` fused fp8 activation quant for `mlp.gate_up` | REJECTED: wheel installed, but `import sgl_kernel` failed with `libnvrtc.so.12: cannot open shared object file`; package uninstalled again. Cutlass DSL stayed 4.5.3. |
| `mlp.down` fp8 | NOT RERUN: prior Qwen3.5 RTX 5070 microbench rejected it at M=4096 (`2.5038 ms` bf16 vs `3.7070 ms` fp8, 0.675x). |
| cuDNN `cudnn.ops.causal_conv1d` for `gdn.conv1d` | REJECTED: wrapper/capsule exists, but real calls at T=4096/8192 fail with `RuntimeError: Unable to find symbol cudnnCausalConv1dForward`. |
| GDN qkv fp8 | NOT RERUN: prior composition with accepted `mlp_gate_up` fp8 failed `gate_qwen35 128` at 125/128 = 97.7%, below the 98% bar. |

Conclusion: there are still >5% buckets, but no available reuse-first candidate
clears import/runtime/prior correctness evidence on this target. Moving any of
these buckets now would require a custom kernel, which is not justified by the
task after the reuse probes above.

## Correctness / Environment

| check | result |
|---|---|
| pre-work `python -m omoe.smoke` | PASS |
| post-env-probe `python -m omoe.smoke` | PASS |
| final `python -m omoe.gate_qwen35 128` | GATE PASS, top-1 127/128 = 99.2%, Paris PASS, graph decode 12.49 ms/tok |
| final `python -m omoe.gate_qwen35 128 --negative-control` | CONTROL PASS, broken path rejected at 111/128 = 86.7% |
| `nvidia-cutlass-dsl*` | 4.5.3 retained |

## Files

- `RESULT.md`
- `docs/progress.jsonl` benchmark ledger row from the required metric run.

## Recipes Consulted

- `gdn-prefill-flashinfer-conventions`: held; FlashInfer GDN remains the accepted chunk core.
- `projection-weight-fusion`: held; large prefill-M projection changes are regime-dependent and prior fp8/GDN projection evidence was not overturned.
- `sdpa-layout-dispatch`: held; attention is not the largest residual bucket after FlashInfer GDN.
- `prefill-bucket-graph-capture`: held; graph replay is the measured path.
- `residual-add-norm-fusion`: held; under graph replay, launch-only fusion is sublinear and not the top residual.

No new recipe drafted: this run produced target-specific rejects, not a new
transferable mechanism.
