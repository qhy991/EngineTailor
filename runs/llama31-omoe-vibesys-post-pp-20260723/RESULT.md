# omoe OpenAI surface — VibeSys protocol (Llama-3.1-8B, post PP CLOSED-PARITY)

Date: 2026-07-23  
Server: `python -m omoe.serve_openai --arch llama --port 18133 --capacity 1`  
GPU1 · tip = GraphDecoder B=1 (HTTP concurrency OK, GPU serialized; llama has no continuous-batch path yet)

## Accuracy (exact VibeSys checker)

| Gate | Score | Min | Result |
|------|-------|-----|--------|
| Sentinel-echo | 6/6 (100%) | 90% | PASS |
| Known-answer | 7/8 (88%) | 75% | PASS |
| Determinism | 4/4 (100%) | 90% | PASS |

**ACCURACY CHECK PASSED** (0 transport errors)

Known-answer miss: sequence `2,4,6,8,…` (model explained pattern instead of answering `10`).

## Benchmark (`--concurrency 16 --duration 20 --max-tokens 128 --temperature 0`)

| Metric | omoe tip (this) | omoe prior (pre PP fusions) | SGLang (prior VibeSys) |
|--------|-----------------|-----------------------------|------------------------|
| Output throughput | **191.5 tok/s** | 197.8 tok/s | ~4001.6 tok/s |
| TPOT median | **4.4 ms** | 4.6 ms | (batched serving) |
| TTFT median | 9760.9 ms | 9551.8 ms | (queued behind lock) |
| Completed | 45/45 (0 errors) | 47/47 | — |

## Honest read

- Accuracy gates match prior tip run (same 7/8 known-answer).
- Decode TPOT ~4.4 ms median is consistent with campaign CLOSED-PARITY (~4.5–4.7 ms/tok microbench).
- Aggregate tok/s stays ~20× behind SGLang because this surface is **B=1 CUDA-graph + asyncio GPU lock**, not continuous batching (`use_cbatch` is qwen3-only today).
