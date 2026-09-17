# RESULT — Qwen3-4B / B200 camera-ready same-session board

- Date: 2026-07-26
- Tip: `e829bc8d1f5c9af7032a726afff3b2ae3816c380`
- GPU: NVIDIA B200 (physical GPU 2, `flock /tmp/ane-b200-gpu-2.lock`)
- Cell ID: `paper:qwen3-4b-b200:camera-ready-20260726`
- Manifest: `evidence/environment.json`
  (`sha256:c51211c42d7677f8e2f6c1f84d97dba7b3cc3d0021ff541dfe3806843f1d5523`, **frozen**)

This is a **measurement/provenance task, not a latency WIN**. It closes the
Qwen3-4B/B200 reproducibility gap recorded in `paper/ENVIRONMENT-INDEX.md`:
the reported TG and FP8-prefill numbers previously resolved to superseded
archives without a complete raw sample set, and the retained SGLang BF16 anchor
(29.3 / 64.2 ms) came from a different session than the Omoe row it was
compared against.

## 1. Board — same session, same tip, same GPU

Medians over five samples per cell; every sample is retained in
`evidence/raw-runs.json`.

| cell | Omoe | SGLang 0.5.15 | Δ vs SGLang | prior paper value | drift |
|---|---:|---:|---:|---:|---:|
| TG BF16 4k (ms/tok) | **2.669** | 3.533 | **−24.4%** | 2.671 | −0.1% |
| TG BF16 8k (ms/tok) | **2.804** | 3.645 | **−23.1%** | 2.805 | −0.0% |
| PP BF16 4k (ms) | **27.89** | 29.73 | **−6.2%** | 27.5 | +1.4% |
| PP BF16 8k (ms) | **61.41** | 64.68 | **−5.1%** | 62.1 | −1.1% |
| PP FP8 4k (ms) | **23.02** | 24.66 | **−6.6%** | 23.67 | −2.7% |
| PP FP8 8k (ms) | **52.33** | 54.55 | **−4.1%** | 52.95 | −1.2% |

Every published cell reproduces within 2.7% and keeps its reported direction,
so the paper's claims survive remeasurement rather than needing reconciliation
against the superseded archives.

## 2. Protocol

- Omoe: one resident model per precision arm, warmup 2, five timed samples per
  depth. `ANE_PREFILL_GEMM=fp8` selects the FP8-prefill arm; decode stays BF16
  by construction, so TG is measured only on the BF16 arm.
- SGLang: `sglang.benchmark.one_batch` through `measure_sglang.py`, **five fresh
  processes** per precision/mode/depth. Process start, weight load, and CUDA
  graph capture are therefore inside the sample population rather than
  amortized by in-process replay.
- Aggregation: median with IQR and full range; no outlier removal.
- Run order: smoke, gate, Omoe BF16, Omoe FP8, SGLang BF16 r0–r4, SGLang FP8
  r0–r4. `nvidia-smi` process and clock/thermal snapshots bracket every arm
  (`evidence/hardware.txt`).

## 3. Guardrails (same session)

- `python -m omoe.smoke` → **SMOKE PASS**
- `python -m omoe.gate 128` → **GATE PASS**, graph decode 2.69 ms/tok
  (median of 5)

## 4. Harness change

`omoe/bench_pp_tg.py` now returns and records every timed sample as
`samples_ms` alongside the existing median/min/max. Freezing a manifest
requires the raw sample set, and the harness previously discarded it.

## 5. Layout

```
raw/        board logs, exact commands, live package list, GPU snapshots
derived/    aggregated benchmark.json / raw-runs.json / hardware-source.txt
evidence/   frozen canonical bundle (environment.json + hashed artifacts)
```

Reproduce with `bash run_board.sh` then `python aggregate.py`; verify the
frozen bundle with:

```bash
python scripts/capture_experiment_env.py \
  --run-dir runs/qwen3-4b-b200-camera-ready-20260726 --verify
```

## 6. Scope

Covers only the B=1 PP/TG board. The VibeSys HTTP serving rows are a different
workload and still need their own cell.
