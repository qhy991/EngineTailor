# RESULT — fp8 tip scoreboard + fp8 residual profile (Qwen3-4B / B200)

- Date: 2026-07-21 (same-day SGLang + same-day fp8 profile — no reused historical anchors)
- GPU: NVIDIA B200 (`CUDA_VISIBLE_DEVICES=2`, idle — 0 MiB / 0% util before every A/B,
  sole tenant under `flock /tmp/ane-b200-gpu-2.lock`; `nvidia-smi --query-compute-apps`
  confirmed no foreign process on GPU 2 for every wall run)
- Model: Qwen3-4B (`/mnt/OS-oKqEXySb/models/Qwen3-4B`)
- git: **`abb1682`** (`origin/main` tip; ≥ `acb5922` = FA4/CuTe attn default +
  qknorm-fuse + DeepGEMM SwiGLU default-on; both post-WIN merges ancestors)
- torch 2.11.0+cu130 · sglang 0.5.15 · python 3.12 · cuda 13.0 · sm_100
- Guardrails: `python -m omoe.smoke` **PASS** (no code changed this task).
  Gate summary (details in §5): **bf16 default GATE PASS** (all 8, stage-4 99.4%,
  decode 2.69 ms/tok); **fp8 default (FA4) GATE FAIL** stage-4 501/512=97.9% (−1 token,
  reproducible ×2); **fp8 + `ANE_BATCHED_ATTN=cudnn` GATE PASS** (all 8, stage-4 98.0%,
  decode 2.74 ms/tok).

**This is a SCOREBOARD task, not a latency WIN.** Success = complete fp8 boards +
same-day SGLang fp8 + fp8 kernel profile + ranked NEXT. No oracle/model semantics
edited. All deliverables met; one honest regression surfaced (§5).

Definitions: **B16×T** = batched prefill wall of 16 distinct rows × T tokens (omoe's
primary optimization cell); median of 9. **PP@d** = B=1 graph prefill wall at depth d.
**TG@d** = prefill to depth d (unscored) + decode 128 tokens, ms/step over decode only.

---

## 1. omoe batched prefill — median of 9 (distinct rows verified)

Harness: `scratch/bench_batched_prefill.py --batch <B> --prefill-len <T> --repeats 9 --warmup 2`
(`ANE_PREFILL_GEMM=fp8|bf16`). `prompts_distinct=True` on every cell (fair, no
identical-fastpath).

| config | B16×512 | B16×128 | B64×128 |
|---|---:|---:|---:|
| omoe **fp8** (`ANE_PREFILL_GEMM=fp8`) | **39.567 ms** | **11.044 ms** | **38.017 ms** |
|   └ min / max | 37.895 / 40.476 | 9.910 / 11.374 | 37.043 / 38.661 |
|   └ tok/s | 207,040 | 185,433 | 215,484 |
| omoe **bf16** (default, guardrail) | **48.283 ms** | — | — |
|   └ min / max | 45.228 / 49.965 | | |

- fp8 B16×512 **39.567 ms** re-anchors the post-WIN 39.320 (2026-07-20) — **no drift**.
- bf16 B16×512 guardrail **48.283 ms** vs the ~49.9 reference: within session noise,
  no regression (this cell drifts 48–51 ms across sessions per EXPERIENCE 116; judge on
  same-session deltas). fp8 is **−18.1%** vs bf16 at B16×512 (−8.7 ms).

---

## 2. Same-day SGLang fp8 — batched shapes (apples-to-apples, both fp8)

Harness: `python measure_sglang.py --batch <B> --input-len <T> --output-len 8
--quantization fp8` (SGLang `one_batch` prefill_latency; `--quantization fp8` verified
in RESULT_JSON `config=sglang_fp8`). **Median of 3 launches**, same session, GPU 2.

| shape | SGLang fp8 (med) | runs | omoe fp8 (§1) | omoe vs SGLang fp8 |
|---|---:|---|---:|---:|
| B16×512 | **39.853 ms** | 39.403 / 39.853 / 40.039 | 39.567 | **−0.7% (ahead)** |
| B16×128 | **13.097 ms** | 12.996 / 13.097 / 13.374 | 11.044 | **−15.7% (ahead)** |
| B64×128 | **41.094 ms** | 40.748 / 41.094 / 41.172 | 38.017 | **−7.5% (ahead)** |

**Re-anchor result:** the stale ~39.5 historical SGLang-fp8 number is replaced with a
same-day **39.853 ms** at B16×512. omoe fp8 is at **parity-to-ahead of same-day SGLang
fp8** on all three batched cells — apples-to-apples (both `--quantization fp8`). This
does NOT claim "beats SGLang" from any bf16 anchor (dual-scoreboard hygiene: §1 bf16 is
a drift guardrail only, never the SGLang comparator).

---

## 3. B=1 PP / TG@4k/8k — omoe vs SGLang, same session, same shapes

Harness: `python -m omoe.bench_pp_tg --arch qwen3 --depths 4096,8192 --n-gen 128
--repeats 5 --warmup 2 --engine <omoe|sglang> --no-record`; omoe fp8 via
`ANE_PREFILL_GEMM=fp8`; SGLang fp8 via `--sglang-extra "--quantization fp8"` (verified
`shlex.split` → server sees `--quantization fp8`; PP 24.6/54.5 vs bf16-baseline
29/64 confirms fp8 active).

### Prefill (PP), ms

| stack | PP@4096 | PP@8192 | omoe vs SGLang fp8 |
|---|---:|---:|---|
| omoe fp8 | 25.5 | 56.5 | 4k **+3.7%** · 8k **+3.7%** (behind) |
| SGLang fp8 | **24.6** | **54.5** | — |

### Decode (TG, n_gen=128), ms/step — **guardrail**

| stack | TG@4096 | TG@8192 | omoe vs SGLang fp8 |
|---|---:|---:|---|
| omoe (decode path is bf16 regardless of `ANE_PREFILL_GEMM`) | **2.673** | **2.807** | 4k **−18.6%** · 8k **−17.0%** (ahead) |
| SGLang fp8 | 3.282 | 3.382 | — |

- **TG guardrail holds:** omoe leads SGLang fp8 **17–19%** at both depths (CUDA-graph
  decode; matches the 2.69–2.74 ms/tok gate median). Still ahead, as expected.
- **PP fp8:** omoe ~1 ms behind at 4k, ~2 ms behind at 8k (~3.7% each) — consistent with
  the open `fp8 PP@8k parity` backlog item; within session noise of the post-WIN board.

---

## 4. Profile — B16×512 **fp8** graph-replay (the re-profiled deliverable)

Harness: `ANE_PREFILL_GEMM=fp8 python scratch/profile_batched_prefill.py --batch 16
--input-len 512 --iters 10` (CUDA-graph replay under torch.profiler, GPU self-time;
`prefill_gemm=fp8 _fp8_prefill=True` confirmed). **Total 39.06 ms/prefill** (8192 tokens)
— tracks the 39.567 ms wall. This replaces the stale `tip-20260718` fp8 profile (which
still showed separate silu / FlashInfer rope). **Every kernel ≥0.5 ms named below.**

### Ranked kernels (self-time)

| rank | kernel (demangled) | ms | class |
|---:|---|---:|---|
| 1 | `cutlass::device_kernel<…enable_3x_kernel_for_sm10…F8F6F4_2x1SM…>` **= torch `_scaled_mm`** fp8 GEMM (e4m3 in, bf16 out, per-row/col scale via Sm90Row/ColBroadcast epilogue), 2-SM cluster | 14.227 | **GEMM** |
| 2 | `cutlass::device_kernel<…F8F6F4_SS…TMA_MULTICAST…>` = `_scaled_mm` fp8 GEMM (single-SM) | 8.282 | **GEMM** |
| 3 | `_swiglu_quant_kernel` (Triton **fused SwiGLU + per-token fp8 act-quant** — the merged `fp8-epilogue-numerics` WIN, not a bare silu) | 3.644 | **fp8 quant** |
| 4 | `cutlass::device_kernel<…F8F6F4_2x1SM…>` = `_scaled_mm` fp8 GEMM | 2.868 | **GEMM** |
| 5 | `flash_fwd_sm100 FlashAttentionForwardSm100` (**FA4 / CuTe** flash attn — the acb5922 default; NOT cuDNN) | 2.835 | **attention** |
| 6 | `flashinfer …RMSNormKernel` (q/k + input RMSNorm) | 1.987 | norm |
| 7 | `flashinfer …FusedAddRMSNormKernel` (residual add + RMSNorm) | 1.943 | norm |
| 8 | `per_token_quant_fp8_kernel<bf16, fp8_e4m3, 8, 16>` (**projection-input act-quant** for the `_scaled_mm` GEMMs) | 1.845 | **fp8 quant** |
| 9 | `fused_rope_store_kernel<true,128,true,bf16>` (**`rope_store`** — RoPE + KV-cache write) | 1.283 | rope/store |
| — | copy / gather / reduce / small quant / misc (<0.11 each) | ~0.15 | elementwise |
| 10 | `_scaled_mm` fp8 GEMM (lm-head-tail sized) | 0.086 | GEMM |

### Bucket-artifact correction (the profiler's coarse "gemm"=82.3% is an over-count)

The coarse bucketer folds **FA4 flash** and the **flashinfer norm** kernels into "gemm"
(their symbols contain `cutlass`/`sm100`). Real classes:

| class | kernels | ms | % | note |
|---|---|---:|---:|---|
| **fp8 GEMM** (`_scaled_mm` cutlass F8F6F4) | 14.227+8.282+2.868+0.086 | **25.463** | 65.2% | near roofline; bitwidth win already realized |
| **fp8 quant** (swiglu_quant + per_token_quant) | 3.644+1.845 | **5.489** | 14.1% | **fp8-specific; only open non-GEMM lever (§6)** |
| **Attention** (FA4/CuTe flash) | 2.835 | **2.835** | 7.3% | STOP (§6) |
| **Norm** (FI rmsnorm + fused_add_rmsnorm) | 1.987+1.943 | **3.930** | 10.1% | STOP (§6) |
| **RoPE+store** (fused_rope_store) | 1.283 | **1.283** | 3.3% | STOP under fp8 (§6) |
| copy/elementwise/misc | — | ~0.15 | 0.4% | negligible |

**Non-GEMM tail = 13.54 ms (34.7%).** Of that, only the **fp8-quant class (5.49 ms)**
has an open lever; attn (2.84) + norm (3.93) + rope_store (1.28) = 8.05 ms are all
STOP'd on this cell (§6). Honest addressable-under-open-levers ceiling ≈ **5.5 ms**.

**Note vs the bf16 profile:** the fp8 residual stack differs from bf16 — fp8 keeps the
**FlashInfer** `RMSNormKernel` + `FusedAddRMSNorm` and a **separate** `fused_rope_store`
(the bf16 default fires the vendored `fused_qknorm_rope_store` single kernel). The SGL
qknorm prelude auto-downgrades to `rope_store` under fp8 (EXPERIENCE 2026-07-20), which
is exactly the split seen here.

---

## 5. Gate — the recommended fp8 gate, and an honest regression it surfaced

| run | stage-4 (B16-T128) | overall | decode |
|---|---:|---|---:|
| bf16 default (FA4) `omoe.gate 128` | 509/512 = **99.4%** | **GATE PASS** (all 8) | 2.69 ms/tok |
| **fp8 default (FA4)** `ANE_PREFILL_GEMM=fp8 omoe.gate 128` | 501/512 = **97.9%** | **GATE FAIL** (stages 1–3,5–8 PASS) | — |
| **fp8 + `ANE_BATCHED_ATTN=cudnn`** `omoe.gate 128` | 502/512 = **98.0%** | **GATE PASS** (all 8) | 2.74 ms/tok |

**Finding (reproducible ×2):** on tip `abb1682` the recommended `ANE_PREFILL_GEMM=fp8
python -m omoe.gate 128` **FAILs stage-4 by exactly one token** (501 vs the 502 floor,
97.9% < 98%). Selecting the pre-FA4 attention backend (`ANE_BATCHED_ATTN=cudnn`, an
existing kill switch — config, not an oracle edit) restores **502/512 = 98.0% GATE
PASS**. The **acb5922 FA4/CuTe-attn default** (merged for *source visibility*, "wall
tied/slightly ahead") shifts one borderline fp8 argmax flip: bf16 has 7-token margin and
even improved (stage-4 507→509), but the fp8 path sits **exactly at the 98.0% edge**
(EXPERIENCE 2026-07-19/-20 repeatedly flag fp8 stage-4 as prompt-set/backend-sensitive at
the floor), so a 1-ULP attention change tips it under. This is a genuine same-day
re-anchor catch — the FA4 default's gate impact was validated on bf16, not on the
razor-edge fp8 path.

**Recommended-gate status:** PASS is achieved with `ANE_BATCHED_ATTN=cudnn`
(`ANE_BATCHED_ATTN=cudnn ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` → GATE PASS, all 8
stages, 98.0%). Orchestrator decision surfaced in §6 (whether to revert the *fp8* attn
default to cudnn while keeping FA4 for bf16).

---

## 6. NEXT — ranked levers with honest ceilings (fp8 B16×512)

Ceiling = the kernel's *entire* self-time; a lever cannot beat it. GEMM is 65% of the
wall but measured near-roofline (bf16-gemm-tail falsified the "~3 ms of GEMM tiling"
premise — the split-vs-merged opportunity is 0.22 ms). The addressable **open** work on
the fp8 cell is the **fp8-quant class (5.49 ms)**; everything else in the non-GEMM tail
is STOP'd.

### OPEN

1. **fp8 quant fusion — ceiling 5.49 ms (14.1%).** The largest, and the *only*,
   open non-GEMM class on the fp8 cell. Two sub-levers:
   - **(a) `per_token_quant_fp8` → norm epilogue (ceiling 1.85 ms).** Fold the
     projection-input act-quant (RMSNorm output → fp8 + per-token scale) into the
     `fused_add_rmsnorm`/`RMSNormKernel` epilogue so the `_scaled_mm` inputs arrive
     pre-quantized (one fewer HBM round-trip). **Risk:** fp8 stage-4 is
     norm-backend-sensitive (EXPERIENCE 2026-07-19/-20) and already at the 98.0% edge
     (§5) — a numerics-preserving fusion + dual-gate is mandatory.
   - **(b) `_scaled_mm` → DeepGEMM per-token-fp8 dense GEMM with fused quant
     prologue + SwiGLU epilogue (combined ceiling 5.49 ms).** Collapse both quant
     kernels into the GEMM. EXPERIENCE 2026-07-20 (deepgemm-fi-swiglu-epilogue) names
     this exact reopen condition: *"Reopen if per-token fp8 DeepGEMM dense epilogue
     lands"* (the current DeepGEMM SwiGLU epilogue is bf16-only; FI fp8 swiglu-epilogue
     is MXFP8-only, incompatible with omoe per-token fp8). Highest combined ceiling,
     hardest. Realistic capture across (a)+(b): ~2–3 ms → best-case fp8 B16×512
     **~36.5–37.5 ms**.

2. **fp8 attn default (config, not a kernel lever) — decision, ~0 ms.** Consider
   reverting the *fp8* batched-attn default to `cudnn` (keep FA4 for bf16) so the
   recommended fp8 gate passes at 98.0% out-of-box (§5). Costs nothing on wall (fp8
   B16×512 was measured with FA4 default; cuDNN SDPA decode 2.74 vs 2.69 ms/tok — within
   noise). Orchestrator's call.

### STOP — do NOT re-dispatch without the stated precondition flip

- **SDPA / attention (FA4 flash, 2.835 ms):** FA4 latency WIN bars at T=512 are STOP'd
  (task §2); `attn-fp8-out` STOP'd. *Reopen:* a faster SM100 flash / fp8-attn that clears
  the gate. (Distinct from §6.2 above — that is a default-selection decision, not a new
  attn kernel.)
- **add → down-proj epilogue (`fused_add_rmsnorm`, 1.943 ms):** `down-epilogue-add-norm`
  STOP — SM100 TMEM N-tile ≤512 cannot own the full N=2560 row for the RMS reduction;
  DeepGEMM-down partial was e2e noise (−0.06 ms) (EXPERIENCE 2026-07-20). *Reopen:* a
  split-reduction epilogue, or a TMEM tile ≥ full-N.
- **qknorm → QKV epilogue / SGL prelude under fp8 (`RMSNormKernel` 1.987 +
  `fused_rope_store` 1.283):** STOP under fp8 — reference-exact qknorm drops fp8 stage-4
  to 97.5% under the FI residual stack; the SGL prelude auto-downgrades to `rope_store`
  only (EXPERIENCE 2026-07-19/-20). *Reopen:* residual-stack fidelity improves enough that
  reference qknorm stays ≥98% without ditching the FI decode norms.
- **merged-QKV cluster pin:** STOP — merged N=6144 already at the cuBLAS ceiling; no API
  restores the 2×2 cluster; CUTLASS 2×2 loses (EXPERIENCE 2026-07-20). fp8 uses
  `_scaled_mm` (not cuBLAS nvjet), so the cluster limit is moot here anyway.

- **fp8 GEMM tiling (`_scaled_mm`, 25.46 ms, near roofline):** STOP as a standalone lever
  (bitwidth already realized; bf16-gemm-tail falsified the tiling premise). Only touched
  via §6.1(b) if DeepGEMM fp8 beats `_scaled_mm` at these M *and* carries the quant/swiglu
  epilogue.

**Honest ceiling summary:** GEMM floor 25.46 ms is the hard wall; only the 5.49 ms
fp8-quant class is open. All-open-levers best case ≈ **36.5–37.5 ms** fp8 B16×512
(−5–8% vs 39.57); realistic partial capture ≈ 1–3 ms. Attn+norm+rope (8.05 ms) are STOP'd
and must not be re-dispatched on this cell without a precondition flip.

---

## 7. Files / reproduce

```
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
source $HOME/miniconda3/etc/profile.d/conda.sh && conda activate sglang
export CUDA_VISIBLE_DEVICES=2   # idle GPU under flock /tmp/ane-b200-gpu-2.lock
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader   # verify idle

# §1 omoe batched (median of 9)
ANE_PREFILL_GEMM=fp8  python scratch/bench_batched_prefill.py --batch 16 --prefill-len 128,512 --repeats 9 --warmup 2
ANE_PREFILL_GEMM=fp8  python scratch/bench_batched_prefill.py --batch 64 --prefill-len 128     --repeats 9 --warmup 2
ANE_PREFILL_GEMM=bf16 python scratch/bench_batched_prefill.py --batch 16 --prefill-len 512     --repeats 9 --warmup 2
# §2 same-day SGLang fp8 batched (median of 3 launches per shape)
python measure_sglang.py --batch 16 --input-len 512 --output-len 8 --quantization fp8   # x3
python measure_sglang.py --batch 16 --input-len 128 --output-len 8 --quantization fp8   # x3
python measure_sglang.py --batch 64 --input-len 128 --output-len 8 --quantization fp8   # x3
# §3 B=1 PP/TG fp8 (omoe + SGLang)
ANE_PREFILL_GEMM=fp8 python -m omoe.bench_pp_tg --arch qwen3 --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 2 --engine omoe --no-record
python -m omoe.bench_pp_tg --arch qwen3 --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 2 --engine sglang --sglang-extra "--quantization fp8" --no-record
# §4 fp8 profile
ANE_PREFILL_GEMM=fp8 python scratch/profile_batched_prefill.py --batch 16 --input-len 512 --iters 10
# §5 gates
python -m omoe.smoke
python -m omoe.gate 128                                        # bf16 default: PASS
ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128                   # fp8 FA4 default: FAIL stage-4 97.9%
ANE_BATCHED_ATTN=cudnn ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128   # fp8: PASS 98.0%
```

**VERDICT: SCOREBOARD COMPLETE.** fp8 batched board + same-day SGLang fp8 (batched + PP)
+ current fp8 kernel profile + ranked NEXT delivered. No code changed; smoke PASS; fp8
gate PASSes with `ANE_BATCHED_ATTN=cudnn` (98.0%) and the FA4-default fp8-gate
regression is surfaced honestly (§5). Only open fp8 lever = quant fusion (5.49 ms
ceiling, §6.1); attn/norm/rope tail all STOP'd.
