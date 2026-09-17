# RESULT - qwen35-2b-rtx5070-decode-megakernel-survey

## Summary

STOP for layer/epilogue megakernels. The default graph decode path is still
GEMV/fp8 dominated:

- @4k corrected GPU-busy: `gemm/fp8` 9.857 ms/step = 84.4%; all non-GEMM
  buckets combined = 15.6%.
- @8k corrected GPU-busy: `gemm/fp8` 9.880 ms/step = 83.5%; all non-GEMM
  buckets combined = 16.5%.
- Current wall bench: 12.04 ms/tok @4k and 12.45 ms/tok @8k.
- Launch count is still high at about 1175 device kernels/token, but the large
  launch buckets are tiny elementwise kernels under an existing CUDA graph.

Ranked next-arm recommendation:

1. `persistent-gemv` / bitwidth work: GO. This is the only arm aimed at the
   80%+ residency bucket.
2. `mlp`: NO-GO as an activation/epilogue megakernel. Reframe only as an M=1
   MLP GEMV backend/bitwidth experiment.
3. `layer`: NO-GO. Hybrid GDN/full layers require two shapes and would mostly
   collapse launches in sub-3% clusters while leaving GEMV resident.
4. `STOP-all` for pure epilogue/launch-fusion fantasies under the graph.

No engine path changed and no oracle path changed.

## Environment

- Hardware: NVIDIA GeForce RTX 5070 Laptop GPU, 8 GiB, WSL2, `sm_120`
- Env used for measurements: `/home/anonymous/miniconda3/envs/ane/bin/python`
  with `PYTHONPATH=$PWD`, `CUDA_HOME=/usr/local/cuda`,
  `OLLAMA_HOST=127.0.0.1:11434`
- Verified packages: `torch==2.13.0+cu130`,
  `flashinfer-python==0.6.14`, `nvidia-cutlass-dsl==4.5.3`,
  `nvidia-cutlass-dsl-libs-base==4.5.3`,
  `nvidia-cutlass-dsl-libs-cu13==4.5.3`
- Ollama unload check: `ollama ps` could not connect, so no Ollama model was
  resident.
- Every GPU command ran under `flock /tmp/ane-rtx5070-gpu.lock`.

## Recipes Consulted

| recipe | held on this target? |
|---|---|
| `qk-norm-rope-fusion-under-graph` | Held. Under B=1 CUDA graph, launch collapse is not enough; this worktree also lacks `sgl_kernel`. |
| `residual-add-norm-fusion` | Held. Residual/norm work is below the decision threshold and launch cuts are sub-linear under graph replay. |
| `attention-decode-kernel-swap` | Held. Attention rises to 3.7% GPU-busy @8k but is already a split-K flash-decode path; no dynamic library swap fits the static graph. |
| `projection-weight-fusion` | Held as decode-M context. Weight/GEMV structure matters; activation-only MLP fusion does not move the residency bucket enough. |
| `selective-lm-head-fp8-decode` | Held. The default `lm_head` is already fp8 with top-k bf16 dot repair; remaining repair/tail is only 1.3%. |
| `decode-body-fp8-layer-mask` | Held. Lossy body fp8 remains opt-in and non-monotonic; do not widen it as part of a megakernel arm. |
| `decode-gemm-flashinfer-tail` | Held. FlashInfer role maps remain default-off; the optional combined profile did not change the survey recommendation. |
| `rmsnorm-fused-kernel-substitution` | Held. `gemma_rmsnorm_fast` is already the default graph norm path. |

No new recipe was drafted; this run revalidates existing graph-fusion boundary
recipes rather than teaching a new mechanism.

## Required Checks

| command | result |
|---|---|
| `python -m omoe.smoke` before profiler edits | SMOKE PASS |
| `python -m omoe.smoke` after profiler/counter edits | SMOKE PASS |
| final `python -m omoe.gate_qwen35 128` | GATE PASS, top-1 127/128 = 99.2%, Paris PASS, graph decode 12.37 ms/tok median of 5 |

Negative control and gate256 were not run because there were no engine changes
and no lossy candidate was accepted in this task.

## Wall Bench

Command:

```bash
python -m omoe.bench_ollama_std --engine omoe --omoe-engine graph \
  --depths 4096,8192 --n-gen 128 --repeats 3 --warmup 1 --no-record
```

| depth | prompt_t/s | gen_t/s | ms/tok |
|---:|---:|---:|---:|
| 4096 | 9455.9 | 83.0 | 12.04 |
| 8192 | 8941.3 | 80.3 | 12.45 |

## Corrected Bucket Profile

Default graph path: `ANE_QWEN35_DECODE_LM_HEAD=fp8`,
`ANE_QWEN35_DECODE_LM_HEAD_TOPK_BF16=4`,
`ANE_QWEN35_DECODE_LM_HEAD_REPAIR=dot`, no body fp8 roles, torch decode GEMMs.

| bucket | @4k ms/step | @4k busy share | @8k ms/step | @8k busy share |
|---|---:|---:|---:|---:|
| `gemm/fp8` | 9.857 | 84.4% | 9.880 | 83.5% |
| `repair/tail` | 0.155 | 1.3% | 0.157 | 1.3% |
| `elementwise` | 0.975 | 8.3% | 0.949 | 8.0% |
| `gdn` | 0.318 | 2.7% | 0.296 | 2.5% |
| `attn` | 0.260 | 2.2% | 0.440 | 3.7% |
| `norm` | 0.104 | 0.9% | 0.101 | 0.9% |
| `other` | 0.008 | 0.1% | 0.008 | 0.1% |
| total leaf GPU-busy | 11.675 | 100.0% | 11.830 | 100.0% |

The profiler helper was corrected in this task so `enable_3x_kernel` Cutlass
fp8 GEMM is counted in `gemm/fp8`, not `repair/tail`.

Optional default-off profile, @4k:

```bash
ANE_QWEN35_DECODE_FP8_ROLES=mlp_gate_up
ANE_QWEN35_DECODE_FP8_MLP_GATE_UP_LAYERS=even
ANE_QWEN35_DECODE_GEMM_BACKEND=flashinfer-cudnn-tail
```

Leaf GPU-busy was 12.577 ms/step, with `gemm/fp8` 10.314 ms (82.0%),
`elementwise` 1.241 ms (9.9%), `gdn` 0.424 ms (3.4%), `attn` 0.295 ms (2.3%),
`repair/tail` 0.168 ms (1.3%), and `norm` 0.114 ms (0.9%). This optional
profile does not justify a megakernel arm.

## Launch Count

`omoe.count_launches` is Qwen3-4B-specific, so this task used
`scratch/count_qwen35_launches.py`, the same Kineto leaf-kernel method applied
to Qwen3.5 `forward_static`.

| depth | device kernels/token | GEMM/fp8 | elementwise | repair/tail | norm | GDN | attn |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | ~1175 | 187 | 782 | 92 | 79 | 18 | 12 |
| 8192 | ~1175 | 187 | 782 | 92 | 79 | 18 | 12 |

The 187 GEMM/fp8 launches are exactly the structural problem: 186 body GEMVs
per token plus one fp8 `lm_head` GEMM.

Top 20 @4k leaf kernels by CUDA self-time:

| launches/tok | ms/tok | bucket | leaf |
|---:|---:|---|---|
| 138 | 10.444 | `gemm/fp8` | body `gemvx` bf16 GEMV kernels |
| 1 | 1.834 | `gemm/fp8` | Cutlass `enable_3x` fp8 `lm_head` GEMM |
| 18 | 0.446 | `gdn` | `_gdn_recurrent_step_kernel` |
| 172 | 0.309 | `elementwise` | unrolled direct-copy elementwise |
| 6 | 0.292 | `attn` | `_flash_decode_splitk_kernel` |
| 48 | 0.199 | `gemm/fp8` | small body `gemvx` bf16 GEMV kernels |
| 60 | 0.103 | `elementwise` | binary elementwise |
| 49 | 0.080 | `norm` | FlashInfer Gemma RMSNorm kernel |
| 66 | 0.071 | `elementwise` | vectorized binary elementwise |
| 60 | 0.067 | `elementwise` | vectorized add |
| 55 | 0.059 | `elementwise` | bf16 copy |
| 36 | 0.058 | `elementwise` | reduce kernel |
| 30 | 0.055 | `elementwise` | direct-copy elementwise |
| 36 | 0.045 | `elementwise` | exp kernel |
| 36 | 0.045 | `elementwise` | rsqrt kernel |
| 18 | 0.044 | `repair/tail` | causal depthwise conv update |
| 36 | 0.041 | `elementwise` | in-place add |
| 24 | 0.037 | `repair/tail` | cat-array copy |
| 18 | 0.036 | `elementwise` | misc elementwise |
| 24 | 0.034 | `elementwise` | sigmoid kernel |

## Layer-Kind Sketch

Model: 24 layers = 18 `linear_attention` GDN layers and 6 `full_attention`
layers. Pattern is three GDN layers followed by one full-attention layer:
`0-2 GDN, 3 full, 4-6 GDN, 7 full, ... 23 full`.

Common graph layer wrapper:

1. `gemma_rmsnorm_fast` input norm: FlashInfer fused Gemma RMSNorm.
2. GDN or full-attention block.
3. Residual add: separate torch elementwise.
4. `gemma_rmsnorm_fast` post-attention norm: FlashInfer fused Gemma RMSNorm.
5. MLP block.
6. Residual add: separate torch elementwise.

GDN `_gdn_static`:

1. `gdn.qkv`, `gdn.z`, `gdn.b`, `gdn.a` M=1 GEMVs.
2. `causal_conv1d_update`.
3. split/reshape, `sigmoid(beta)`, `softplus/exp(g)`.
4. `fused_gdn_recurrent_step`: already fused Triton recurrent state update.
5. `fused_rmsnorm_gated`: already fused gated RMSNorm.
6. `gdn.out` M=1 GEMV.

Full attention `_full_attn_static`:

1. `attn.q`, `attn.k`, `attn.v` M=1 GEMVs.
2. Q/K FlashInfer Gemma RMSNorm.
3. partial RoPE with torch elementwise helpers; no SGL fused qk-norm-rope is
   available in this env.
4. K/V `index_copy_` writes.
5. `flash_decode`: already split-K flash decode, two kernels per full layer.
6. gate sigmoid/mul.
7. `attn.o` M=1 GEMV.

MLP `_mlp_static` default:

1. `gate_proj` M=1 GEMV.
2. `up_proj` M=1 GEMV.
3. `silu(gate) * up` elementwise.
4. `down_proj` M=1 GEMV.

Final head:

1. final FlashInfer Gemma RMSNorm.
2. fp8 activation quantization fallback, because `sgl_kernel` is not installed.
3. Cutlass-backed `torch._scaled_mm` fp8 `lm_head`.
4. top-k select, bf16 dot repair, scatter.

## Reuse Inventory

| primitive | available? | shape / semantics match? | graph-capturable? | survey verdict |
|---|---|---|---|---|
| FlashInfer `gemma_rmsnorm` | yes | yes | yes | Already used by `gemma_rmsnorm_fast`. |
| FlashInfer `fused_add_rmsnorm` / `gemma_fused_add_rmsnorm` | yes | likely matchable for residual+norm with in-place care | yes | Epilogue-only and below threshold; existing recipe predicts sub-linear graph payoff. |
| FlashInfer `silu_and_mul` | yes | only if gate/up are concatenated; default decode has two separate bf16 GEMVs | yes | Useful only as part of a GEMV/weight-layout arm, not as a standalone megakernel. |
| FlashInfer `mm_bf16` / `tinygemm_bf16` | yes | role-specific only | yes | Already kept as default-off role maps; not a block primitive. |
| FlashInfer `fused_qk_rmsnorm_rope` | yes | does not directly match the Qwen3.5 partial NeoX decode layout used here | likely | Skip for this arm. |
| `sgl_kernel.fused_qk_norm_rope` | no | would be the closer Qwen-style qk-norm-rope primitive | unknown here | Not installed. |
| Cutlass DSL 4.5.3 | yes | no ready Python fused MLP/layer primitive found | would require custom work | Keep pin; custom kernel out of this survey scope. |
| sm_120 persistent GEMV primitive | no ready wrapper found | body GEMV shapes match the need, but not an exposed library op | unknown | This is the only justified custom/reuse search arm. |

## Fuse-Cluster Ranking

3% wall is about 0.36 ms @4k and 0.37 ms @8k.

| class | measured share | can actually remove wall? | recommendation |
|---|---:|---|---|
| body + `lm_head` GEMV/fp8 | 9.857 ms @4k, 9.880 ms @8k | Yes, but only via GEMV backend, persistence, or bitwidth. | GO persistent-GEMV/bitwidth. |
| elementwise aggregate | 0.975 ms @4k, 0.949 ms @8k | Not as one reusable cluster; largest leaves are sub-3% and graph hides launch gaps. | STOP epilogue-only custom work. |
| attention core | 0.260 ms @4k, 0.440 ms @8k | Already split-K flash decode; @8k crosses 3% but no better static graph primitive found. | No attention megakernel arm. |
| GDN recurrent core | 0.318 ms @4k, 0.296 ms @8k | Already fused Triton; below 3% wall. | No new GDN megakernel arm. |
| residual + norm | norm 0.104 ms @4k plus tiny adds | FlashInfer primitive exists but estimated payoff is below threshold under graph. | No-go. |
| MLP activation residency | visible leaves are well below 3%; weight GEMVs dominate MLP | Activation fusion alone saves vector traffic, not the weight stream. | No-go unless reframed as MLP GEMV persistence/bitwidth. |
| repair/tail | 0.155 ms @4k, 0.157 ms @8k | Already reduced by dot repair; below threshold. | STOP. |

## Go / No-Go

### `decode-megakernel-mlp`

NO-GO for a greenfield MLP activation/block megakernel. A pure MLP block fuse
would mostly remove SiLU/mul/copy launches and small activation traffic; the
profile shows the meaningful MLP cost is the M=1 GEMV weight stream. If this
task is kept, rewrite it as "persistent/quantized MLP GEMV" and require a
library-first M=1 scoreboard before any custom kernel.

### `decode-megakernel-layer`

NO-GO. The model has two layer bodies (18 GDN, 6 full attention), the large
GDN and attention cores are already fused, and a layer megakernel would mostly
chase residual/norm/rope/activation kernels below the wall threshold while
leaving 83-84% GEMV/fp8 residency.

### Persistent GEMV

GO. The structural count is 186 body GEMVs/token plus one fp8 `lm_head` GEMM.
The top leaves are body `gemvx` (8-10 ms/tok in profiler runs) and the fp8
`lm_head` Cutlass GEMM (1.5-1.8 ms/tok). A persistent M=1 GEMV or narrower
bitwidth path is the only next arm with a plausible ceiling above measurement
noise.

## Notes

`scratch/roofline_decode.py` was attempted but rejected as stale for current
Qwen3.5 graph semantics. It replays `dec.graph` hundreds of times; the current
graph increments `idx` in-graph, so the helper drove `index_copy_` out of bounds
and segfaulted. I did not use that helper's timing.

## Files

- `scratch/profile_qwen35_decode_lmhead.py`: fixed Qwen3.5 loader import and
  corrected `enable_3x_kernel` bucket classification to `gemm/fp8`.
- `scratch/count_qwen35_launches.py`: task-local Qwen3.5 graph-body launch
  counter.
- `RESULT.md`: this survey ledger.

No judge/oracle files were edited.
