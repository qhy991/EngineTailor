# RESULT — Post-WIN scoreboard + non-GEMM reprofile (Qwen3-4B / B200)

> **SUPERSEDED for current tip claims.** Live board:
> [`docs/TIP-SCOREBOARD-qwen3-4b-b200.md`](../../docs/TIP-SCOREBOARD-qwen3-4b-b200.md)
> (2026-07-22). This file's FP8 PP rows (25.4/55.8 behind SGL) are **pre-B28**.


- Date: 2026-07-20
- GPU: NVIDIA B200 (`CUDA_VISIBLE_DEVICES=2`, idle — 0 MiB / 0% util before every A/B,
  sole tenant under `flock /tmp/ane-b200-gpu-2.lock`)
- Model: Qwen3-4B (`/mnt/OS-oKqEXySb/models/Qwen3-4B`)
- git: `1564db4` = `origin/main` tip; **both post-WIN merges are ancestors**
  (`e4b30de` bf16 fused qknorm+rope+KV-store ✓, `da906e2` B=1 DeepGEMM SwiGLU ✓)
- torch 2.11.0+cu130 · sglang 0.5.15 · python 3.12 · cuda 13.0 · sm_100
- Guardrails: `python -m omoe.smoke` **PASS**; `python -m omoe.gate 128` **GATE PASS**
  (all 8 stages; [1] 127/128=99.2%, [4] batched-prefill 507/512=99.0%, [6] "Paris" ✓,
  decode 2.70 ms/tok)

**This is a SCOREBOARD task, not a latency WIN.** Success = complete boards + profile
+ ranked NEXT list. All met.

Definitions: **PP** = B=1 graph prefill wall at depth (ms). **TG@depth** = prefill
depth (unscored) + decode 128 tokens, report ms/step over decode only. **B16×T** =
batched prefill wall of 16 distinct rows × T tokens (omoe's primary optimization cell).

---

## 1. Batched prefill B16 (omoe primary target) — median of 9

Harness: `scratch/bench_batched_prefill.py --batch 16 --prefill-len 128,512 --repeats 9`

| config | B16×512 wall | B16×128 wall | B16×512 tok/s |
|---|---:|---:|---:|
| omoe **bf16** (default) | **49.855 ms** | **12.798 ms** | 164,317 |
| omoe **fp8** (`ANE_PREFILL_GEMM=fp8`) | **39.320 ms** | **11.147 ms** | 208,341 |

fp8 batched prefill is **−21.1%** vs bf16 at B16×512 (−10.5 ms), **−12.9%** at B16×128.
Both boards match the prior campaign (bf16 ~49–51 ms, fp8 ~39.5 ms) — no drift from the
two merges on this cell (they were the *source* of the bf16 board; confirmed stable).

---

## 2. B=1 PP / TG@4k/8k — omoe vs SGLang, same session, same shapes

Harness: `python -m omoe.bench_pp_tg --arch qwen3 --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 2`.
SGLang fp8 via `--sglang-extra "--quantization fp8"`. All four runs back-to-back on the
idle GPU 2 (same session, same clocks).

### Prefill (PP), ms

| stack | precision | PP@4096 | PP@8192 | vs SGLang (same precision) |
|---|---|---:|---:|---|
| omoe | bf16 | 29.7 | 65.1 | 4k **+1.4%** · 8k **+1.4%** (behind) |
| SGLang | bf16 | **29.3** | **64.2** | — |
| omoe | fp8 | 25.4 | 55.8 | 4k **+4.1%** · 8k **+1.3%** (behind) |
| SGLang | fp8 | **24.4** | **55.1** | — |

### Decode (TG, n_gen=128), ms/step

| stack | precision | TG@4096 | TG@8192 | vs SGLang (same precision) |
|---|---|---:|---:|---|
| omoe | bf16 | **2.671** | **2.805** | 4k **−20.6%** · 8k **−26.2%** (ahead) |
| omoe | fp8-prefill | **2.674** | **2.809** | (decode path is bf16 regardless of `ANE_PREFILL_GEMM`) |
| SGLang | bf16 | 3.364 | 3.800 | — |
| SGLang | fp8 | 3.321 | 3.399 | — |

**Verdict (B=1 cell):**
- **TG**: omoe leads SGLang **17–26%** at both depths, both precisions. This is the
  durable win — CUDA-graph decode (2.70 ms/tok gate median).
- **PP bf16**: essentially tied, omoe ~1.4% behind at both depths.
- **PP fp8**: 4k omoe ~4% behind, 8k ~1% behind. Apples-to-apples (both `--quantization fp8`).
- The 8k PP gap the prior scoreboard flagged (~3 ms) has **narrowed to ~0.7 ms fp8 /
  ~0.9 ms bf16** — the two merges did not touch B=1 graph prefill but the board is now
  within noise of SGLang.

---

## 3. Profile — B16×512 bf16 ranked kernel table

Harness: `scratch/profile_batched_prefill.py --batch 16 --input-len 512 --iters 10`
(CUDA-graph replay under torch.profiler, GPU self-time). **Total 48.156 ms/prefill**
(8192 tokens). Profiler bucket ⟶ *real* class in the last column.

| rank | kernel | ms | % of total | class |
|---:|---|---:|---:|---|
| 1 | `deep_gemm::sm100_bf16_gemm_impl` (gate_up + **SwiGLU epilogue**, the merged WIN) | 18.982 | 39.4% | GEMM |
| 2 | `nvjet_sm100_tst_128x256_64x6_2x2_2cta` (cuBLAS) | 15.632 | 32.5% | GEMM |
| 3 | `nvjet_sm100_tst_128x256_64x6_2x1_2cta` (cuBLAS) | 6.403 | 13.3% | GEMM |
| 4 | `cudnn_..._sdpa_sm100_flash_fprop_f16` | **3.057** | 6.3% | **attention** |
| 5 | `fused_qknorm_rope_store_kernel` (the merged WIN) | **1.903** | 4.0% | norm/rope/store |
| 6 | `fused_add_rmsnorm_reg_kernel` | **1.818** | 3.8% | norm |
| 7 | `nvjet_sm100_tst_384x16` (lm_head last-token) | 0.150 | 0.3% | GEMM |
| — | copy / gather / reduce / misc | ~0.21 | 0.4% | elementwise |

**Bucket-artifact correction** (as prior RESULT warned): the profiler's coarse "gemm"
bucket reads **91.9%** but it *folds cudnn SDPA (3.057 ms) into GEMM*. Real classes:

| class | ms | % | headroom note |
|---|---:|---:|---|
| **GEMM** (linear + MLP, 4 kernels) | **41.17** | 85.5% | near roofline — prior EXPERIENCE 1487–1677 TF/s (83–85%); fp8 already harvests ~10.5 ms of this |
| **Attention** (cudnn SDPA) | **3.06** | 6.3% | library flash; FA4/fp8-attn bakeoff open |
| **Norm+RoPE+store** (2 fused kernels) | **3.72** | 7.7% | both already fused WINs; only epilogue-into-GEMM left |
| copy/elementwise/other | 0.19 | 0.4% | negligible |

**Non-GEMM tail = 6.97 ms (14.5%)** of the 48.16 ms bf16 prefill. That is the honest
ceiling for all non-GEMM fusion work on this cell.

---

## 4. NEXT — ranked levers with ceiling ms (honest WIN bars)

Ceiling = the kernel's *entire* self-time; a lever cannot beat this. Ranked by ceiling.
GEMM is 85.5% of the wall but is measured near-roofline (low headroom); the addressable
work is the **6.97 ms non-GEMM tail** plus the bf16→fp8 GEMM swap (already a lever).

1. **cudnn SDPA → faster/fp8 attention — ceiling 3.06 ms (6.3%).**
   Largest single non-GEMM kernel. Branches already open: `fa4-sdpa-bakeoff`,
   `attn-fp8-out-quant`. Realistic capture ≈ 1–1.5 ms (library flash is already good);
   a full 3 ms only if attention is folded away entirely. **Highest-ceiling lever.**

2. **`fused_add_rmsnorm` → GEMM down-proj epilogue — ceiling 1.82 ms (3.8%).**
   The residual-add + RMSNorm before each block is a standalone kernel; folding it into
   the down-proj (or next QKV) GEMM epilogue removes a full HBM round-trip. Branch open:
   `down-epilogue-add-norm`. Ceiling 1.82 ms; realistic ≈ 1–1.5 ms.

3. **`fused_qknorm_rope_store` → QKV GEMM epilogue — ceiling 1.90 ms (4.0%).**
   Already a fused WIN as a standalone kernel; the remaining lever is folding it into the
   merged-QKV GEMM epilogue (one fewer launch + HBM pass). Ceiling 1.90 ms; realistic
   ≈ 1 ms. Related open branches: `sglang-qk-rope-store-port`, `merged-qkv-cluster-pin`.

4. **bf16 → fp8 GEMM (already a lever, keep as default-candidate) — captures ~10.5 ms.**
   Not new fusion, but the single biggest absolute mover on this cell: fp8 batched
   prefill is 39.3 vs 49.9 ms (§1). GEMM itself (41 ms bf16) is near-roofline, so further
   GEMM tiling is **STOP** (falsified in `bf16-gemm-tail`); the only GEMM headroom is
   bitwidth, already realized in the fp8 path.

**Combined non-GEMM ceiling if all three fusion levers landed fully: ~6.8 ms → best case
~41.4 ms bf16 B16×512 (−17%).** Realistic (partial capture) ≈ 3–4 ms → ~45–47 ms. The
GEMM floor (41 ms) is the hard wall in bf16; fp8 is the only way under it.

---

## 5. Files / reproduce

```
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
source $HOME/miniconda3/etc/profile.d/conda.sh && conda activate sglang
export CUDA_VISIBLE_DEVICES=2   # idle GPU under flock /tmp/ane-b200-gpu-2.lock

# §1 batched prefill
python scratch/bench_batched_prefill.py --batch 16 --prefill-len 128,512 --repeats 9 --prefill-gemm bf16
python scratch/bench_batched_prefill.py --batch 16 --prefill-len 128,512 --repeats 9 --prefill-gemm fp8
# §2 B=1 PP/TG + SGLang anchors
python -m omoe.bench_pp_tg --arch qwen3 --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 2 --engine omoe --no-record
ANE_PREFILL_GEMM=fp8 python -m omoe.bench_pp_tg --arch qwen3 --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 2 --engine omoe --no-record
python -m omoe.bench_pp_tg --arch qwen3 --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 2 --engine sglang --no-record
python -m omoe.bench_pp_tg --arch qwen3 --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 2 --engine sglang --sglang-extra "--quantization fp8" --no-record
# §3 profile
python scratch/profile_batched_prefill.py --batch 16 --input-len 512 --iters 10
# guardrails
python -m omoe.smoke && python -m omoe.gate 128
```

**VERDICT: SCOREBOARD COMPLETE.** Boards + profile + ranked NEXT delivered. No code
changed; smoke + gate 128 PASS on tip `1564db4`.
