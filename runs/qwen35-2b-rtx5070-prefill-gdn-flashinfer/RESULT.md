# RESULT: qwen35-2b-rtx5070-prefill-gdn-flashinfer

WIN. Fresh-prefill Qwen3.5 GDN now routes the chunk core through
`flashinfer.gdn_prefill.chunk_gated_delta_rule` on RTX 5070 sm_120a. The oracle
`_gdn`, `forward`, and `_full_attn` were not edited.

## Environment

- conda env: `ane`
- GPU: NVIDIA GeForce RTX 5070 Laptop GPU, sm_120
- `flashinfer-python`: 0.6.14
- `nvidia-cutlass-dsl`: 4.5.3
- `nvidia-cutlass-dsl-libs-base`: 4.5.3
- `nvidia-cutlass-dsl-libs-cu13`: 4.5.3
- `OLLAMA_HOST=127.0.0.1:11434`

## Recipes Consulted

- `prefill-bucket-graph-capture`: held as path context. The existing prefill
  graph warmup/capture shape was preserved; FlashInfer JIT and `cu_seqlens`
  allocation happen before capture replay.
- No prior GDN chunk-core recipe existed. Drafted
  `gdn-prefill-flashinfer-conventions` for the convention-sensitive win.

## Isolation: FlashInfer vs Torch Chunk

Layer-0 real Qwen3.5 tensors, B=1, H=16, D=128, bf16 Q/K/V. The accepted wrapper
pre-normalizes Q/K locally, passes `alpha=exp(g)`, disables FlashInfer in-kernel
QK norm, and transposes final state back to `[B,H,K,V]`.

| T | core max abs | core mean abs | core rel | state max abs | state rel | torch ms | flashinfer ms | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.00390625 | 7.19e-7 | 0.00549 | 0.01912 | 0.00254 | 9.3993 | 0.3465 | 27.13x |
| 4096 | 0.00390625 | 7.82e-7 | 0.00498 | 0.06587 | 0.00750 | 21.9678 | 1.9619 | 11.20x |

Rejected convention probes:

- Raw torch `g` into FlashInfer: NaNs, because SM120 logs alpha internally.
- FlashInfer `use_qk_l2norm_in_kernel=True`: finite but wrong on layer-0 T=512
  (`core_rel` about 2.98).
- Untransposed final state: wrong cache layout; FlashInfer returns `[N,H,V,K]`.

## Wire Details

- Added `flashinfer_chunk_gated_delta_rule` to `omoe/ops/gdn.py` and kept it as
  a named `gdn.variants["flashinfer_chunk"]` candidate with a VERDICT docstring.
- `_gdn_prefill()` uses FlashInfer only for fresh prefill (`cache.len == 0`,
  `T > 1`) when `ANE_QWEN35_PREFILL_GDN=auto|flashinfer`.
- Prefix/chunked prefill with prior state, decode, and oracle `_gdn` stay on the
  existing torch/Triton paths.
- Safe fallback: import/JIT/runtime failure disables the FlashInfer prefill GDN
  path and falls back to `torch_chunk_gated_delta_rule`.

## Acceptance

- `python -m omoe.smoke`: PASS before edits
- `python -m omoe.smoke`: PASS after edits
- `python -m omoe.gate_qwen35 128`: PASS, top-1 127/128 = 99.2%, Paris PASS,
  graph decode 12.53 ms/tok median
- `python -m omoe.gate_qwen35 128 --negative-control`: CONTROL PASS, broken path
  rejected at 111/128 = 86.7%

## Ollama-Standard Metric

Command:

```bash
ANE_QWEN35_PREFILL_GEMM=auto ANE_QWEN35_PREFILL_FP8_MIN_T=1024 \
python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 \
  --engine both --omoe-engine graph
```

| depth | metric | baseline | final | change |
|---:|---|---:|---:|---:|
| 4096 | omoe prompt_tps | 7116.6 | 9618.9 | 1.35x |
| 4096 | omoe gen_tps | 77.4 | 76.5 | -1.2% |
| 8192 | omoe prompt_tps | 6573.3 | 9551.5 | 1.45x |
| 8192 | omoe gen_tps | 76.0 | 75.3 | -0.9% |

Guardrail held: graph gen_tps did not drop more than 3% at 4k or 8k.

Final head-to-head rows:

| stack | depth | prompt_tps | gen_tps | ms/tok |
|---|---:|---:|---:|---:|
| ollama F16 | 4096 | 4307.5 | 69.6 | 14.37 |
| omoe-graph bf16 | 4096 | 9618.9 | 76.5 | 13.06 |
| ollama F16 | 8192 | 4310.2 | 68.2 | 14.66 |
| omoe-graph bf16 | 8192 | 9551.5 | 75.3 | 13.27 |

## Files

- `omoe/ops/gdn.py`
- `omoe/model_qwen35.py`
- `recipes/gdn-prefill-flashinfer-conventions.md`
- `recipes/INDEX.md`
- `docs/progress.jsonl`
- `docs/PROGRESS.md`

Cost: one baseline matrix, isolation sweeps at T=512/4096, smoke before/after,
gate, negative control, final matrix. The generic `bench_progress.sh` ladder was
not run because its non-matrix omoe path invokes the Qwen3-4B gate; the
task-specific `bench_ollama_std` rows were appended to `docs/progress.jsonl` and
`docs/PROGRESS.md` was regenerated from that ledger.
