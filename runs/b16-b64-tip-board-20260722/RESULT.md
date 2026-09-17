# RESULT — B16/B64 tip board (2026-07-22)

- Tip: `git` main @ live tip; model Qwen3-4B; 1×B200 each run
- Omoe: `scratch/bench_batched_prefill.py` / `bench_distinct_decode.py`
- SGLang 0.5.15: `measure_sglang.py` one_batch; prefill median-of-3 launches
- Omoe prefill: repeats=5 warmup=2; decode: repeats=5 warmup=2
- Distinct prompts (not identical-row fastpath)

## Batched prefill (wall ms)

| cell | Omoe bf16 | SGLang bf16 | Δ | Omoe fp8 | SGLang fp8 | Δ |
|---|---:|---:|---:|---:|---:|---:|
| B16×128 | **11.29** | 15.27 | -26.1% | **9.50** | 13.14 | -27.7% |
| B16×512 | **48.04** | 49.97 | -3.9% | **33.60** | 39.95 | -15.9% |
| B64×128 | **46.58** | 51.41 | -9.4% | **34.11** | 41.61 | -18.0% |
| B64×512 | **188.71** | 199.82 | -5.6% | **133.28** | 161.45 | -17.4% |

Negative Δ% = Omoe faster. FP8 Omoe uses tip `ANE_PREFILL_GEMM=fp8` (DeepGEMM default-on for batched).

## Distinct-prompt batched decode (Omoe only this session)

| cell | ms/step | agg tok/s |
|---|---:|---:|
| B16 in=128 out=128 | **2.596** | 6163 |
| B16 in=512 out=64 | **2.786** | 5743 |
| B64 in=128 out=128 | **3.028** | 21133 |
| B64 in=512 out=64 | **3.722** | 17196 |

Decode path is bf16 graph regardless of prefill GEMM. SGLang decode not re-anchored this session (prefill was the B16/B64 primary ask); historical fair-distinct cell remains CLOSED-PARITY.

## Takeaway

- **FP8 batched prefill:** Omoe ahead on all four cells (B16×512 ≈ **33.6 vs 39.9 ms**, ~−16%).
- **BF16 batched prefill:** Omoe ahead on B16×128 / B64×128; B16×512 ~**48.0 vs 50.0** (−4%); B64×512 ~**188.7 vs 199.8** (−5.6%).
- Tip board claim (~33.7 vs ~39.5 @B16×512 fp8) **reconfirmed**.
