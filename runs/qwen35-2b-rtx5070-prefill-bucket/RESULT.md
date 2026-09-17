# RESULT - qwen35-2b-rtx5070-prefill-bucket

## Summary
- Accepted change: transplanted fixed-length prefill CUDA-graph bucket replay onto `GraphDecoderQwen35`.
- Mechanism: capture `reset() + model.forward_prefill(static_ids, self.cache)` once per prompt length, replay with static IDs, and write full-attn KV plus GDN conv/recurrent state directly into the decoder's `HybridCache`.
- A/B toggle: `ANE_QWEN35_PREFILL_EAGER=1` or `ANE_PREFILL_EAGER=1` restores the previous optimized-eager prefill path.
- Out of scope respected: no decode `lm_head` fp8, no oracle `forward` / `_full_attn` / `_gdn` edits.
- Acceptance: `python -m omoe.gate_qwen35 128` GATE PASS; `--negative-control` convicts.

## Environment
- Date: 2026-07-17
- Host target: NVIDIA GeForce RTX 5070 Laptop GPU, 8 GiB, sm_120
- Python/Torch: Python 3.12.13, torch 2.13.0+cu130, CUDA 13.0
- Env: `conda activate ane`, `OLLAMA_HOST=127.0.0.1:11434`
- Model: `Qwen/Qwen3.5-2B` bf16 HF weights
- Ollama peer: `qwen3.5:2b-bf16`, placement confirmed `gpu`

## Baseline
Commands:
```bash
python -m omoe.smoke
python -m omoe.gate_qwen35 128
python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph --note prefill-bucket-baseline
```

Gate baseline:
- PASS top-1 agreement `126/128 = 98.4%`
- Paris probe PASS
- Graph decode `13.12 ms/tok` median of 5 (`76.2 tok/s`)

Ollama-standard baseline:

| stack | depth | prompt_tps | gen_tps | ms/tok |
|---|---:|---:|---:|---:|
| ollama | 4096 | 4490.6 | 69.5 | 14.39 |
| omoe-graph | 4096 | 5085.4 | 75.2 | 13.29 |
| ollama | 8192 | 4310.3 | 66.9 | 14.94 |
| omoe-graph | 8192 | 4774.9 | 74.0 | 13.51 |

## Wall-vs-Busy Measurement

Current optimized-eager `GraphDecoderQwen35.prefill()` before graph capture:

| T | wall median ms | GPU-busy ms | launches | wall/busy | idle ms |
|---:|---:|---:|---:|---:|---:|
| 64 | 97.771 | 24.324 | 9323 | 4.02 | 73.447 |
| 256 | 132.118 | 41.108 | 10072 | 3.21 | 91.010 |
| 4096 | 818.967 | 616.107 | 28955 | 1.33 | 202.860 |

Conclusion: wall was not approximately GPU-busy. The recipe precondition held,
including a long-prefill 4k gap of about 203 ms outside summed kernel time.

## Candidate

Implemented in `omoe/graph_decode_qwen35.py`:
- Added per-length `_prefill_graphs`.
- Added `_prefill_graph()` and `_capture_prefill_graph(T)`.
- Captured reset plus `forward_prefill` against the existing `HybridCache`; no KV/GDN mirror copy path added.
- Kept the optimized-eager path as `_prefill_eager()` behind env toggles.

Standalone replay-only prefill medians after warm capture:

| T | graph replay ms | tok/s | eager/baseline comparator | speedup |
|---:|---:|---:|---:|---:|
| 64 | 26.431 | 2421.4 | 97.771 ms eager | 3.70x |
| 256 | 48.159 | 5315.7 | 132.118 ms eager | 2.74x |
| 4096 | 638.846 | 6411.6 | 818.967 ms eager | 1.28x |
| 8192 | 1391.953 | 5885.3 | 1715.621 ms bench baseline | 1.23x |

## Accepted After Numbers

Commands:
```bash
python -m omoe.smoke
python -m omoe.gate_qwen35 128
python -m omoe.gate_qwen35 128 --negative-control
python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph --note prefill-bucket-after
```

Gate after:
- PASS top-1 agreement `126/128 = 98.4%`
- Paris probe PASS
- Graph decode `12.76 ms/tok` median of 5 (`78.3 tok/s`)

Negative control:
- CONTROL PASS: broken kernel rejected at top-1 `108/128 = 84.4%`

Ollama-standard after:

| stack | depth | prompt_tps | gen_tps | ms/tok |
|---|---:|---:|---:|---:|
| ollama | 4096 | 4302.6 | 68.9 | 14.52 |
| omoe-graph | 4096 | 6611.6 | 75.8 | 13.20 |
| ollama | 8192 | 4504.1 | 68.1 | 14.67 |
| omoe-graph | 8192 | 5951.6 | 74.4 | 13.44 |

Vs branch baseline (`omoe-graph`):

| depth | baseline prompt_tps | after prompt_tps | PP speedup | baseline gen_tps | after gen_tps | decode delta |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 5085.4 | 6611.6 | 1.30x | 75.2 | 75.8 | +0.7% |
| 8192 | 4774.9 | 5951.6 | 1.25x | 74.0 | 74.4 | +0.5% |

Guardrail: graph decode did not drop >3%; it improved slightly at both depths.

## Recipes Consulted
- `recipes/prefill-bucket-graph-capture.md`: HELD. The current Qwen3.5 prefill path had a measured wall-vs-GPU-busy gap, prompt lengths are fixed buckets, and `HybridCache` buffers are reusable. Warm capture was excluded from timed replay medians.
- B200 `GraphDecoder` prefill-graph pattern in `omoe/graph_decode.py`: HELD with adaptation. Qwen3.5 needed graph-captured reset of GDN conv/recurrent state, but otherwise maps to the same static IDs plus fixed cache-buffer replay pattern.
- `runs/qwen35-2b-rtx5070-b200-transplant/RESULT.md`: HELD as the baseline path. This task builds on its `forward_prefill()` transplant and leaves its fp8/decode-deferred scope untouched.

## Smoke / Validation
- Initial `python -m omoe.smoke`: PASS
- Post-edit `python -m omoe.smoke`: PASS
- Final `python -m omoe.smoke`: PASS
- Required acceptance `python -m omoe.gate_qwen35 128`: PASS
- Required negative control: PASS / convicts

## Files Changed
- `omoe/graph_decode_qwen35.py`: bucketed prefill graph capture/replay for Qwen3.5 with eager A/B toggles.
- `docs/progress.jsonl`: appended required baseline and after `bench_ollama_std` records.
- `RESULT.md`: this report.

## Manifest / Artifacts
- Bench snapshots:
  - `scratch/bench_results/ollama_std_20260717T035522Z.json`
  - `scratch/bench_results/ollama_std_20260717T040209Z.json`
- `scripts/bench_progress.sh --omoe-only` was not run because this script path is wired to the Qwen3-4B gate/matrix harness; the Qwen3.5 task authority was the required `bench_ollama_std --omoe-engine graph` plus `gate_qwen35`.

## Cost
- Smoke: 3 runs
- Gate: baseline, after, negative control
- Bench: baseline h2h, after h2h
- Profiling: one wall-vs-busy pass at T=64/256/4096 and one replay-only pass at T=64/256/4096/8192
