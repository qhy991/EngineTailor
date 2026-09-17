# RESULT — Llama-3.1-8B under VibeSys serving protocol (2026-07-23)

## What was tested

VibeSys `examples/model-serving/qwen3-4b-fp8-b200` **exact** protocol against an
OpenAI-compatible server. Engine under test: **SGLang 0.5.15** serving
`Llama-3.1-8B-Instruct` on 1×B200 (GPU1), bf16.

**Not tested here:** omoe tip graph decode — omoe has no OpenAI HTTP surface;
ANE campaign measured B=1 TG wall vs SGLang microbench, a different contract.

## Accuracy (VibeSys defaults)

| gate | rate | min | result |
|---|---:|---:|---|
| sentinel-echo | 100% (6/6) | 90% | PASS |
| known-answer | 100% (8/8) | 75% | PASS |
| determinism | 100% (4/4) | 90% | PASS |

`ACCURACY CHECK PASSED` — artifacts: `accuracy.json`.

## Benchmark (exact command shape)

```
benchmark.py --url <SERVER> --concurrency 16 --duration 20 --max-tokens 128 --temperature 0
```

| metric | value |
|---|---:|
| **aggregate_throughput** (headline) | **4001.6 tok/s** |
| p99_latency_ms | 833.8 |
| request throughput | 31.26 req/s |
| completed / failed | 640 / 0 |
| TTFT p50 / p99 | 36.5 / 353.9 ms |
| TPOT p50 / p99 | 3.5 / 4.4 ms |

Artifact: `benchmark.json`. Server log: `sglang_server.log`.

## Threshold note vs ANE

VibeSys serving gates (90/75/90) are **weaker** than ANE `omoe.gate_llama`
teacher-forced ≥98%. Passing VibeSys does not replace ANE gate for tip merges.
