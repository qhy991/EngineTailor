# RESULT — Llama-3.1-8B / B200 camera-ready exact VibeSys c16 three-way board

- Date: 2026-07-26
- Tip (omoe): `e829bc8d1f5c9af7032a726afff3b2ae3816c380`
  (`feat(serve): async-native SSE token delivery`)
- VibeSys tip: workspace HEAD `92453581fdc66a3c8f9b47b1032979c049429118`
  (from-scratch R10 FP8 fused-quant default)
- GPU: NVIDIA B200 — VibeSys resident on physical GPU 0; omoe/SGLang sequential
  under `flock /tmp/ane-b200-gpu-3.lock`
- Cell ID: `paper:llama31-8b-b200:camera-ready-c16-20260726`
- Source session: `runs/llama31-b200-threeway-c16-20260726T023648Z/`
- Manifest: `evidence/environment.json`
  (`sha256:0d36ab85fbb7840802be5326cad5e6167caabd6235911e1e66a6a0877d576819`, **frozen**)

This is a **measurement/provenance task, not a latency WIN**. It freezes the
same-workload HTTP c16 comparison for the paper: omoe tip vs SGLang 0.5.15 vs
the finished VibeSys from-scratch tip, with dual-board precision footnotes.

## 1. Board — exact VibeSys c16

Client (byte-identical for every arm):

```text
benchmark.py --concurrency 16 --duration 20 --max-tokens 128 --temperature 0
```

Protocol: accuracy PASS → **1 discarded warmup** → **5 retained runs** → median.
Every retained sample is in `evidence/raw-runs.json`.

| arm | precision | median output tok/s | tries (r0–r4) | failed | accuracy |
|---|---|---:|---|---:|---|
| **SGLang 0.5.15** | bf16 | **4215.34** | 4215.3, 4226.6, 4215.6, 4204.8, 4203.7 | 0 | PASS |
| **VibeSys tip** | FP8 (mlp/attn/lmhead, fused_quant) | **3029.68** | 2979.7, 3048.4, 3030.5, 3029.7, 2942.0 | 0 | PASS |
| **omoe tip** | bf16 + SSE async default-ON | **2750.77** | 2565.0, 2742.6, 2818.7, 2750.8, 2821.6 | 0 | PASS |

### Ratios

| board | definition | ratio |
|---|---|---:|
| **Board A (fair)** | omoe bf16 / SGLang bf16 | **0.6526** |
| **Board B (footnote)** | VibeSys FP8 / SGLang bf16 | **0.7187** |
| cross-check | omoe bf16 / VibeSys FP8 | **0.9079** |

Board A is the headline same-precision serving comparison. Board B must not be
read as absolute fairness: VibeSys ships default FP8 while SGLang here is the
LS9-equivalent bf16 launch.

## 2. Protocol notes

- **omoe**: `python -m omoe.serve_openai --arch llama --host 127.0.0.1 --port 18135
  --capacity 16 --max-len 2048`. `/health` confirmed
  `sse_async_delivery=true`, `retire_overlap=true`, `batch_rope_fused=true`,
  `attn_scale=true` with buckets `[256,512,1024,2048]`.
- **SGLang**: `python -m sglang.launch_server --model-path $ANE_MODEL_DIR
  --host 127.0.0.1 --port 18134 --dtype bfloat16 --mem-fraction-static 0.8
  --trust-remote-code --disable-radix-cache` (LS9-equivalent).
- **VibeSys**: persistent from-scratch tip on `:8000` (`mlp/attn/lmhead=fp8`,
  `fused_quant=true`, CUDA-graph decode).
- Aggregation: median with IQR and full range; **no outlier removal**.
- First omoe attempt on `:18133` was mid-board contended (connection storms) and
  is quarantined under `raw/omoe_bad_contended/` — **excluded** from medians.
  The clean remeasure on `:18135` is authoritative.

## 3. Guardrails (same session)

| arm | accuracy_checker |
|---|---|
| VibeSys | **PASS** (sentinel 6/6, known 8/8, determinism 4/4, 0 transport errors) |
| SGLang | **PASS** |
| omoe (clean) | **PASS** (sentinel 6/6, known 7/8=88% ≥75%, determinism 4/4) |

## 4. Layout

```
raw/        retained c16 JSONs, accuracy logs, health, commands, packages,
            quarantined contended omoe attempt
derived/    aggregated benchmark.json / raw-runs.json
evidence/   frozen canonical bundle (environment.json + hashed artifacts)
```

Reproduce aggregation with:

```bash
python runs/llama31-8b-b200-camera-ready-c16-20260726/aggregate.py
python scripts/capture_experiment_env.py \
  --run-dir runs/llama31-8b-b200-camera-ready-c16-20260726 \
  --cell-id paper:llama31-8b-b200:camera-ready-c16-20260726 \
  --commands-file runs/llama31-8b-b200-camera-ready-c16-20260726/evidence/commands.txt \
  --overrides runs/llama31-8b-b200-camera-ready-c16-20260726/overrides.json \
  --freeze
```

## 5. Scope

Covers only the **HTTP VibeSys c16 aggregate-output-tok/s** serving cell.
B=1 PP/TG parity vs SGLang remains a separate board (see tip scoreboard /
postattn LS9 B=1 evidence). Absolute VibeSys-vs-SGLang claims require a matched
precision arm before treating Board B as fair.
