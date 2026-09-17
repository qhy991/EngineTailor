# RESULT — PP / TG@4k/8k scoreboard + post-merge optimization snapshot

> **SUPERSEDED for current tip claims.** Live board:
> [`docs/TIP-SCOREBOARD-qwen3-4b-b200.md`](../../docs/TIP-SCOREBOARD-qwen3-4b-b200.md)
> (2026-07-22, tip ≥ `d3f80af`). FP8 PP below is **pre-B28 rowwise**; after
> default-on `down` DeepGEMM, omoe FP8 PP is **23.67 / 52.95** vs SGL
> **24.71 / 54.92** (ahead). Keep this file as the 2026-07-20 historical snapshot.


- Date: 2026-07-20T08:34:00Z
- GPU: NVIDIA B200 (CUDA_VISIBLE_DEVICES=3)
- Model: Qwen3-4B (`/mnt/OS-oKqEXySb/models/Qwen3-4B`)
- git: `aa6f153` (main tip after deepgemm-body-default-on merge)
- torch: 2.11.0+cu130 · sglang: 0.5.15
- Harness: `python -m omoe.bench_pp_tg --arch qwen3 --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 2`
- Artifacts:
  - `scratch/bench_results/pp_tg_20260720T082027Z.json` (omoe bf16)
  - `scratch/bench_results/pp_tg_20260720T082352Z.json` (sglang bf16)
  - `scratch/bench_results/pp_tg_20260720T082433Z.json` (omoe fp8, `ANE_PREFILL_GEMM=fp8`)
  - SGLang fp8: `measure_sglang.py --quantization fp8` (same session, manual)

Definitions:
- **PP** = B=1 prefill wall at depth (ms, median of 5)
- **TG@depth** = prefill depth (unscored) + decode 128 tokens; report ms/step

---

## 1. B=1 scoreboard @4096 / @8192 (2026-07-20)

### Prefill (PP)

| stack | config | PP@4096 | PP@8192 | vs SGL (same precision) |
|---|---|---:|---:|---|
| omoe | bf16 default | **31.13 ms** | 69.25 ms | 4k −2.5% · 8k +3.1% |
| SGLang | bf16 | 31.92 ms | **67.14 ms** | — |
| omoe | fp8 (`ANE_PREFILL_GEMM=fp8`) | 25.77 ms | 56.92 ms | 4k +2.5% · 8k +6.0% |
| SGLang | fp8 (`--quantization fp8`) | **25.15 ms** | **53.71 ms** | — |

### Decode (TG, n_gen=128)

| stack | config | TG@4096 | TG@8192 | vs SGL (same precision) |
|---|---|---:|---:|---|
| omoe | bf16 / fp8 decode | **2.67 ms/step** | **2.90 ms/step** | bf16 −20% / −17% |
| omoe | fp8 prefill only | 2.69 ms/step | 2.82 ms/step | fp8 −18% / −19% |
| SGLang | bf16 | 3.35 ms/step | 3.48 ms/step | — |
| SGLang | fp8 | 3.26 ms/step | 3.46 ms/step | — |

**Verdict (B=1 PP/TG cell):**
- **TG**: omoe leads SGLang **17–20%** at both depths (bf16 and fp8 decode paths).
- **PP bf16**: 4k tied (~±2%); 8k omoe **~3% behind** SGLang bf16.
- **PP fp8**: 4k tied (~±2%); 8k omoe **~6% behind** SGLang fp8 (apples-to-apples).
- Prior Jul-17 claim “omoe fp8 beats SGLang @4k/8k” compared against **SGLang bf16** (29.2/65.3 ms); vs **SGLang fp8** the 8k gap remains (~3 ms).

---

## 2. Batched prefill B≥16 (primary optimization target, 2026-07-19/20)

These merges do **not** move B=1 graph prefill @4k/8k (different code path).

| config | B16×512 wall | B16×128 | notes |
|---|---:|---:|---|
| bf16 baseline (pre-SwiGLU) | ~55 ms | ~13.7 ms | SGL qknorm+RoPE prelude merged |
| bf16 + SGL prelude default | **~52.9 ms** | ~13.4 ms | `sglang-qk-rope-store-port` |
| bf16 + DeepGEMM SwiGLU epilogue (opt-in) | **~48.2 ms** | neutral | source patch, 100% bit-identical |
| bf16 + SwiGLU default-on + tanh.approx | **~50.8 ms** | **~13.7 ms** | tip before gemm-tail (clean GPU) |
| bf16 + SGL add_norm + merged QKV | **50.12 ms** | **13.25 ms** | `bf16-gemm-tail` MERGED-PARTIAL (≤49.5 missed) |
| fp8 batched prefill | **~39.5 ms** | ~10.3 ms | parity with SGLang fp8 batched |

Post-SwiGLU profile overstated GEMM (~93% bucket artifact); real GEMM ~83% at peak (1495–1660 TF/s). Remaining vs SGLang ~49 ms is **non-GEMM tail** (~8.4 ms) → BACKLOG B3.

---

## 3. Optimization ledger (what landed on main @ aa6f153)

| date | branch / task | mechanism | primary win surface | PP@4k/8k impact |
|---|---|---|---|---|
| 2026-07-17 | prefill-PP@4k8k | lm_head last-token + causal SDPA/GQA + split-QKV contiguous GEMMs | B=1 graph prefill | PP 37.9→30.4 / 83→68 ms (−19%/−18%) |
| 2026-07-17 | pp-absolute-fp8 | rowwise-dynamic fp8 prefill GEMMs (`ANE_PREFILL_GEMM=fp8`) | B=1 prefill T≥1024 | PP 30.4→25.8 / 68→56.9 ms |
| 2026-07-19 | sglang-qk-rope-store-port | SGL fused qknorm+RoPE+KV (bf16 full; fp8 rope_store) | batched prefill | B=1 PP unchanged |
| 2026-07-20 | deepgemm-fi-swiglu-epilogue | DeepGEMM SM100 bf16 gate_up→SwiGLU epilogue (source patch) | batched prefill bf16 | B=1 PP unchanged |
| 2026-07-20 | deepgemm-body-default-on | SwiGLU fusion default-on; tanh.approx silu in epilogue | batched prefill bf16 | B=1 PP unchanged; body-vs-cuBLAS STOP (cluster 2×1 cap) |
| 2026-07-20 | bf16-gemm-tail | SGL `fused_add_rmsnorm` + merged-QKV strided (no copy) | batched prefill bf16 | B16×512 50.83→50.12; GEMM tiling premise STOP |

Docs: `docs/fp8-sgl-flashinfer-numerics.md`; archive `runs/qwen3-4b-b200-bf16-gemm-tail/RESULT.md`.

---

## 4. Historical ladder (same cell, selected anchors)

| git / date | omoe PP@4k | omoe PP@8k | SGL PP@4k | SGL PP@8k | omoe TG@8k | SGL TG@8k |
|---|---:|---:|---:|---:|---:|---:|
| 50d64b1 (2026-07-16, depths 3k/5k/8k) | ~27.4 @3k | ~82.3 @8k | ~22.6 @3k | ~63.5 @8k | 2.96 | 3.79 |
| post prefill-PP@4k8k merge (2026-07-17) | 30.43 | 68.12 | 29.49 | 63.85 | 2.97 | 3.24 |
| **aa6f153 (2026-07-20, depths 4096/8192)** | **31.13** | **69.25** | **31.92** | **67.14** | **2.90** | **3.48** |

bf16 PP@8k gap vs SGLang narrowed **6.7% → 3.1%** since Jul-17 merge; absolute ms drift ±1 ms within session variance.

---

## 5. Open levers (not yet closed)

1. **B=1 PP fp8@8k vs SGLang fp8** (~6%, ~3 ms) — BACKLOG B2 / fp8 parity.
2. **B=1 PP bf16@8k** (~3%) — tail kernel / tiling (roofline-closed for pure bf16 GEMM).
3. **Batched bf16 residual** — GEMM tiling closed/falsified; next is BACKLOG B3 (custom non-GEMM fusion) or pin merged QKV to cuBLAS 2×2 cluster (~1–2 ms reopen).
4. **STOP / do not retry**: DeepGEMM body vs cuBLAS (cluster 2×1); GEMM-tiling-as-primary-gap; fp8 SGL full qknorm; packed-QKV retile (pre-SGL-prelude).

---

## 6. Reproduce

```bash
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
export CUDA_VISIBLE_DEVICES=<idle B200>
source ~/miniconda3/etc/profile.d/conda.sh && conda activate sglang

# bf16 both engines
python -m omoe.bench_pp_tg --arch qwen3 \
  --model /mnt/OS-oKqEXySb/models/Qwen3-4B \
  --engine both --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 2 --json

# omoe fp8
ANE_PREFILL_GEMM=fp8 python -m omoe.bench_pp_tg --arch qwen3 \
  --model /mnt/OS-oKqEXySb/models/Qwen3-4B \
  --engine omoe --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 2 --json

# SGLang fp8 (manual)
python measure_sglang.py --model /mnt/OS-oKqEXySb/models/Qwen3-4B \
  --batch 1 --input-len 4096 --output-len 1 --quantization fp8
python measure_sglang.py --model /mnt/OS-oKqEXySb/models/Qwen3-4B \
  --batch 1 --input-len 8192 --output-len 128 --quantization fp8
```
