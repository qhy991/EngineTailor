# omoe OpenAI surface — VibeSys protocol (Llama-3.1-8B)

Server: `python -m omoe.serve_openai --arch llama --port 18132`  
GPU1 · tip path = GraphDecoder B=1 (HTTP concurrency OK, GPU serialized)

## Accuracy (exact VibeSys checker)

| Gate | Score | Min | Result |
|------|-------|-----|--------|
| Sentinel-echo | 6/6 (100%) | 90% | PASS |
| Known-answer | 7/8 (88%) | 75% | PASS |
| Determinism | 4/4 (100%) | 90% | PASS |

**ACCURACY CHECK PASSED** (0 transport errors)

## Benchmark (`--concurrency 16 --duration 20 --max-tokens 128 --temperature 0`)

| Metric | omoe tip (this) | SGLang (prior run) |
|--------|-----------------|--------------------|
| Output throughput | **197.8 tok/s** | ~4001.6 tok/s |
| TPOT median | **4.6 ms** | (batched serving) |
| TTFT median | 9551.8 ms | (queued behind lock) |
| Completed | 47/47 (0 errors) | — |

Honest read: tip decode TPOT matches campaign CLOSED-PARITY (~4.5–4.7 ms/tok). Aggregate tok/s is ~20× behind SGLang because this surface is **B=1 CUDA-graph + asyncio GPU lock**, not continuous batching.
