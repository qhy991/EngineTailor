# omoe OpenAI — VibeSys protocol after Llama Continuous-Batch ENABLE

Date: 2026-07-23  
Server: `python -m omoe.serve_openai --arch llama --port 18133 --capacity 16 --max-len 2048`  
GPU1 · tip path = **ContinuousBatchEngine** over `BatchedGraphDecoder` (Llama
`forward_static_batched` + `forward_prefill_batched`)

## What landed

- `Llama.forward_static_batched` — B-dim decode, no q/k norm, SDPA + length mask
- `Llama.forward_prefill_batched` — true batched prefill (+ pad-to-bucket `lengths`)
- `serve_openai`: `use_cbatch` for `arch in ("qwen3", "llama")` when `capacity > 1`

## Correctness

| Check | Result |
|-------|--------|
| `scratch/check_llama_cbatch.py` (eager B=4 vs B=1 first+next) | PASS 4/4 + 4/4 |
| `python -m omoe.gate_llama 128` | **GATE PASS** 127/128, B=4 64/64 |

## Accuracy (exact VibeSys checker)

| Gate | Score | Min | Result |
|------|-------|-----|--------|
| Sentinel-echo | 6/6 (100%) | 90% | PASS |
| Known-answer | 7/8 (88%) | 75% | PASS |
| Determinism | 4/4 (100%) | 90% | PASS |

**ACCURACY CHECK PASSED** (0 transport errors)

## Benchmark (`--concurrency 16 --duration 20 --max-tokens 128 --temperature 0`)

| Metric | omoe cbatch (this) | omoe B=1 (prior) | SGLang (prior VibeSys) |
|--------|--------------------|------------------|------------------------|
| Output throughput | **882.3 tok/s** | 191.5 tok/s | ~4001.6 tok/s |
| TTFT median | **683.5 ms** | 9760.9 ms | — |
| TPOT median | 9.4 ms | 4.4 ms | (batched serving) |
| Completed | 144/144 (0 err) | 45/45 | — |

`/health` after load: `admit_groups_batched=39/101` (38.6%), `admit_rows_batched=104/166`.

## Verdict

**ENABLE success.** Aggregate tok/s **~4.6×** over B=1 serialize (191 → 882);
TTFT median drops ~14×. Still ~4.5× behind SGLang c16 — next lever is a Manager
campaign on Llama decode occupancy / TTFT (not another B=1 PP/TG pass).
