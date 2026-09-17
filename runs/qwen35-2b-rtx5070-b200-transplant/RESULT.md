# RESULT — qwen35-2b-rtx5070-b200-transplant

## Summary
- Task: transplant B200 prefill wins to Qwen/Qwen3.5-2B on RTX 5070 Laptop, graph engine.
- Accepted change: route `GraphDecoderQwen35.prefill()` through a task-side `Qwen35.forward_prefill()` while leaving oracle `forward` / `_full_attn` / `_gdn` untouched.
- Mechanisms shipped: last-token `lm_head` slice for prefill, fresh-prefill full-attn causal SDPA with in-kernel GQA, flashinfer Gemma RMSNorm on graph prefill norms.
- Opt-in kept: `ANE_QWEN35_PREFILL_SWIGLU=1` FlashInfer `silu_and_mul` candidate; correct but mixed on PP, default off.
- Acceptance: `python -m omoe.gate_qwen35 128` GATE PASS; `--negative-control` convicts.

## Environment
- Date: 2026-07-17
- Host target: NVIDIA GeForce RTX 5070 Laptop GPU, 8 GiB, sm_120
- Python/Torch: Python 3.12.13, torch 2.13.0+cu130, CUDA 13.0
- Env: `conda activate ane`, `OLLAMA_HOST=127.0.0.1:11434`
- Model: `Qwen/Qwen3.5-2B` bf16 HF weights
- Ollama peer: `qwen3.5:2b-bf16`, placement confirmed `gpu`

## Required Baseline
Command:
```bash
python -m omoe.gate_qwen35 128
python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph --note b200-transplant-baseline
```

Gate baseline:
- PASS top-1 agreement `126/128 = 98.4%`
- Paris probe PASS
- Graph decode `13.57 ms/tok` median of 5 (`73.7 tok/s`)

Ollama-standard baseline, median rows:

| stack | depth | prompt_tps | gen_tps | ms/tok |
|---|---:|---:|---:|---:|
| ollama | 4096 | 4384.2 | 67.2 | 14.88 |
| omoe-graph | 4096 | 4087.1 | 73.8 | 13.55 |
| ollama | 8192 | 4478.4 | 64.7 | 15.45 |
| omoe-graph | 8192 | 3346.0 | 69.6 | 14.37 |

## Candidate Results

### 1. Last-token lm_head slice — HELD / MERGED
- Ported as `forward_prefill()` returning `linear(h[-1:], lm_head)` instead of full `T x vocab` logits.
- This maps directly: graph prefill only consumes `logits[-1].argmax()` for the first generated token.
- Oracle `forward()` still returns full logits and is untouched.

### 2. Fresh-prefill causal SDPA/GQA — HELD / MERGED
- B200 long-prefill lesson also applies to Qwen3.5 full-attn layers.
- For `cache.len == 0`, `_full_attn_prefill()` avoids the explicit additive causal mask and Python-side `repeat_interleave`; it uses `F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True)`.
- Prefix/chunked prefill falls back to oracle `_full_attn()` to preserve semantics outside the fresh-prefill benchmark.

### 3. Fused SwiGLU — KEPT OPT-IN / MIXED
- Implemented `ANE_QWEN35_PREFILL_SWIGLU=1` using FlashInfer `silu_and_mul` over a concatenated `[gate, up]` tensor.
- Gate with opt-in: PASS top-1 `128/128 = 100.0%`, Paris PASS, graph decode `13.24 ms/tok`.
- Opt-in A/B bench (`--engine omoe --omoe-engine graph`): 4k `5204.5 prompt_tps` vs default-after `4976.4` (win), 8k `4929.7` vs default-after `4968.7` (slight regression).
- Default stays off because Qwen3.5 has separate gate/up weights; materializing the concat can erase the activation-kernel saving at 8k.

### 4. Split-QKV / contiguous norms — NOT APPLICABLE
- Qwen3.5 full-attn prefill already uses separate `q_proj`, `k_proj`, and `v_proj` weights; there is no fused QKV output feeding q/k norms on this path.
- The B200 projection-weight-fusion transfer lesson therefore maps as "do not fuse here" rather than a code change.

### 5. Prefill bucket graph capture — DEFERRED
- After candidates 1-3, the required PP target is already met: 4k `1.22x`, 8k `1.49x` prompt_tps vs branch baseline.
- Decode guardrail improved rather than regressed, so a path-level bucket capture was not needed for acceptance on this cycle.
- It remains a likely next lever if wall-vs-GPU-busy is measured after this task.

### 6. Opt-in fp8 prefill GEMMs — DEFERRED
- Not attempted after the bf16 transplant cleared the SLA and gate; implementing safe fp8 for this hybrid model would require a separate candidate covering full-attn projections, MLP projections, and GDN projection choices.
- `gate@256` was not required because no lossy fp8 path was accepted.

## Accepted After Numbers
Command:
```bash
python -m omoe.gate_qwen35 128
python -m omoe.gate_qwen35 128 --negative-control
python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph --note b200-transplant-after
```

Gate after:
- PASS top-1 agreement `126/128 = 98.4%`
- Paris probe PASS
- Graph decode `13.23 ms/tok` median of 5 (`75.6 tok/s`)

Negative control:
- CONTROL PASS: broken kernel rejected at top-1 `108/128 = 84.4%`

Ollama-standard after, median rows:

| stack | depth | prompt_tps | gen_tps | ms/tok |
|---|---:|---:|---:|---:|
| ollama | 4096 | 4267.5 | 67.9 | 14.72 |
| omoe-graph | 4096 | 4976.4 | 74.9 | 13.35 |
| ollama | 8192 | 4358.0 | 65.5 | 15.26 |
| omoe-graph | 8192 | 4968.7 | 73.7 | 13.57 |

Vs branch baseline (`omoe-graph`):

| depth | baseline prompt_tps | after prompt_tps | PP speedup | baseline gen_tps | after gen_tps | decode delta |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 4087.1 | 4976.4 | 1.22x | 73.8 | 74.9 | +1.5% |
| 8192 | 3346.0 | 4968.7 | 1.49x | 69.6 | 73.7 | +5.9% |

Guardrail: graph decode gen_tps did not drop >3%; it improved at both depths.

## Smoke / Validation
- Initial `python -m omoe.smoke`: PASS
- Post-edit `python -m omoe.smoke`: PASS
- Final `python -m omoe.smoke`: PASS
- Required acceptance `python -m omoe.gate_qwen35 128`: PASS
- Required negative control: PASS / convicts

## Recipes Consulted
- `EXPERIENCE.md` `qwen3-4b/b200/prefill-PP@4k8k`: HELD for last-token logits and full-attn long-prefill SDPA/GQA; Qwen3.5 hybrid GDN layers did not block the full-attn prefill transplant.
- `EXPERIENCE.md` `qwen3-4b/b200/pp-absolute-fp8`: DEFERRED; bf16 transplant already exceeded SLA, and fp8 for Qwen3.5 hybrid projection mix should be its own gated candidate.
- `EXPERIENCE.md` `qwen3-4b/b200/batched-prefill-residual`: HELD as a mapping rule, but NOT APPLICABLE as code because Qwen3.5 full-attn prefill already keeps q/k/v separate.
- `recipes/projection-weight-fusion.md`: HELD conditionally; sign flips with downstream norm consumer. For this Qwen3.5 prefill path, separate q/k/v is already the right side of the rule.
- `recipes/prefill-bucket-graph-capture.md`: DEFERRED; useful after GPU-busy work is closed if wall gap remains, but not required after this PP win.

## Files Changed
- `omoe/model_qwen35.py`: added task-side optimized `forward_prefill()`, fresh-prefill `_full_attn_prefill()`, and opt-in FlashInfer SwiGLU candidate with VERDICT.
- `omoe/graph_decode_qwen35.py`: graph prefill now calls `model.forward_prefill()` instead of oracle `forward()`.
- `docs/progress.jsonl`: appended required benchmark records.
- `RESULT.md`: this report.

## Roofline Note
Bench progress estimates for accepted after rows report RTX 5070 measured profile metadata and PP achieved compute around `18 TFLOP/s` estimated on Qwen3.5-2B bf16. The accepted win is not a new GEMM roofline move; it removes wasted full-sequence lm_head work and full-attn dispatch/layout overhead. Residual PP is likely still dominated by GDN prefill and unfused hybrid-model tail work; bucket capture or fp8 should be separate next candidates.

## Cost / Manifest
- Smoke: 3 runs
- Gate: baseline, after, negative control, opt-in SwiGLU gate
- Bench: baseline h2h, accepted after h2h, opt-in SwiGLU omoe-only A/B
- Scratch snapshots: `scratch/bench_results/ollama_std_20260717T030847Z.json`, `scratch/bench_results/ollama_std_20260717T031144Z.json`, `scratch/bench_results/ollama_std_20260717T031259Z.json`
