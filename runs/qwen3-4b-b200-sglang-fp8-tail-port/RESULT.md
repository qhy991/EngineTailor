# RESULT — fp8 non-GEMM / quant tail close (Qwen3-4B / B200)

- Task slug: `qwen3-4b-b200-sglang-fp8-tail-port`
- Date: 2026-07-21
- GPU: NVIDIA B200. Board + profile taken on **GPU 2** (idle, 0 MiB, sole tenant
  under `flock /tmp/ane-b200-gpu-2.lock`, `nvidia-smi --query-compute-apps`
  verified clean before each A/B). Candidate-#1 microbench on **GPU 0** while it
  was idle (later claimed by the sibling `deepgemm-fp8-prefill` worker — not
  overlapped). This box is **shared**: another worker held the GPU-2 lock mid-run
  (correctly serialized by `flock`); all recorded numbers are single-tenant.
- Model: Qwen3-4B (`/mnt/OS-oKqEXySb/models/Qwen3-4B`)
- git tip: `abb1682` = `origin/main` (≥ `acb5922`). torch 2.11.0+cu130 · sglang
  0.5.15 · cuda 13.0 · sm_100.
- Guardrails: `python -m omoe.smoke` **PASS**; `ANE_PREFILL_GEMM=fp8
  python -m omoe.gate 128` **GATE PASS** (see §5). **No omoe/ source changed** —
  only `scratch/bench_per_token_quant.py` added; the gate is therefore
  tip-identical, run as a floor check.

## VERDICT: STOP / SCOREBOARD-CLOSE

omoe fp8 B16×512 = **39.345 ms** is already **~2.0% ahead** of same-day SGLang
fp8 (40.15 ms). The WIN bar (fp8 B16×512 ≤ 38.0 ms, i.e. −1.35 ms, **or** −1.2 ms
vs tip **and** ≥2% ahead of SGL) requires a real ~1.2–1.35 ms cut from the
non-GEMM tail. Every candidate the tip fp8 profile names is either **falsified**
(candidate #1: the source-visible act-quant twin is *slower* than the `_C`
kernel already in use), **incompatible** (FlashInfer's fused norm+quant is
per-tensor *static* scale, not omoe's per-token *dynamic* fp8), or a **hard STOP
without a precondition flip** (attention at T=512; SGL qk-norm / rope_store
deepen on the fp8-sensitive residual/norm stack). This is exactly the TASK STOP
clause: *"the only remaining kernels are STOP'd fusions without a precondition
flip."* omoe already leads SGL fp8 → SCOREBOARD-CLOSE.

---

## 1. Board — batched prefill (omoe primary cell), median of 9

Harness: `scratch/bench_batched_prefill.py --batch {16,64} --prefill-len ... --repeats 9`.
GPU 2 idle, `flock`.

| config | B16×512 | B16×128 | B64×128 |
|---|---:|---:|---:|
| omoe **fp8** (`ANE_PREFILL_GEMM=fp8`) | **39.345 ms** | 10.760 ms | 38.474 ms |
| omoe **bf16** (default, guardrail) | 48.946 ms | — | — |

bf16 B16×512 = 48.9 ms matches the 07-20 board (~49.9, within run-to-run) — **no
drift** from the tip merges. fp8 is −19.6% vs bf16 at B16×512.

## 2. Same-day SGLang fp8 anchor (dual-scoreboard hygiene)

Harness: `measure_sglang.py --batch 16 --input-len 512 --quantization fp8`
(`sglang.benchmark.one_batch`, `prefill_latency`). Same GPU/session/day.

| stack | B16×512 prefill | note |
|---|---:|---|
| omoe fp8 | **39.345 ms** | §1 |
| SGLang fp8 (v0.5.15, same day) | **40.150 ms** | 204,030 tok/s prefill |

**omoe is 2.0% ahead of same-day SGLang fp8.** (This supersedes the 07-17 anchor
of 49.28 ms — SGLang's `one_batch` prefill is markedly faster now; reusing the
stale number would have overstated the lead as ~12%. Same-day re-anchoring was
the point of this measurement.) The gap is **>1%** so this is a genuine lead, not
`PARITY`; but the "≥2% ahead of SGL" sub-clause of acceptance-option-B is **met** —
what is *not* achievable is the paired "≥1.2 ms faster than tip" without a STOP'd
lever.

## 3. Profile — B16×512 **fp8** ranked kernel table (tip-fresh)

Harness: `ANE_PREFILL_GEMM=fp8 scratch/profile_batched_prefill.py --batch 16
--input-len 512 --iters 10` (CUDA-graph replay, torch.profiler GPU self-time).
**Total self-time 38.766 ms** (8192 tokens). The coarse "gemm" bucket (82.2%)
folds cudnn/cute attn + the flashinfer *cutlass*-named norms into GEMM by
substring; corrected real classes below.

| rank | kernel | ms | % | real class |
|---:|---|---:|---:|---|
| 1 | cutlass sm100 fp8 GEMM (`_scaled_mm`, big) | 14.063 | 36.3% | GEMM |
| 2 | cutlass sm100 fp8 GEMM | 8.197 | 21.1% | GEMM |
| 3 | `_swiglu_quant_kernel` (Triton, **merged fused WIN**) | 3.604 | 9.3% | swiglu+quant |
| 4 | cutlass sm100 fp8 GEMM | 2.823 | 7.3% | GEMM |
| 5 | `kernel_..._flash_fwd_sm100` (cute FA) | 2.804 | 7.2% | **attention** |
| 6 | `flashinfer...RMSNormKernel` (FI qk-norm) | 1.966 | 5.1% | norm |
| 7 | `flashinfer...FusedAddRMSNorm` | 1.921 | 5.0% | norm |
| 8 | `per_token_quant_fp8_kernel<bf16,e4m3,8,16>` | **1.831** | 4.7% | **act-quant** |
| 9 | `fused_rope_store_kernel` | 1.272 | 3.3% | rope/store |
| — | cutlass fp8 lm_head + copy/gather/reduce | ~0.29 | 0.7% | misc |

Corrected classes:

| class | ms | % | note |
|---|---:|---:|---|
| **GEMM** (fp8 `_scaled_mm`, 4 kernels) | **25.17** | 64.9% | near-roofline; bitwidth already fp8 (the big lever, done) |
| swiglu+quant (fused) | 3.60 | 9.3% | already a merged fusion WIN |
| attention (cute FA) | 2.80 | 7.2% | STOP at T=512 (FA4 long-T only) |
| norm (qk-norm + add-rmsnorm) | 3.89 | 10.0% | FI; fp8 stack keeps FI (numerics) |
| **act-quant** (`per_token_quant_fp8`, 3/layer) | **1.83** | 4.7% | candidate #1 target |
| rope/store | 1.27 | 3.3% | already fused (SGL) |

The `per_token_quant_fp8` = 1.831 ms is **3 calls/layer × 36**: qkv-input,
o_proj-input, gate_up-input (the down-input quant is fused into
`_swiglu_quant_kernel`). Only the qkv- and gate_up-input quants sit behind a norm
(foldable in principle); the o_proj-input quant reads the attention output (no
norm to fold into). Foldable ceiling ≈ 2/3 × 1.83 ≈ **1.2 ms** — right at the WIN
bar, but see §4.

## 4. Levers evaluated (all named by the tip fp8 profile — none invented)

**Candidate #1 — source-visible act quant (`per_token_quant_fp8`, 1.83 ms).**
FALSIFIED as a latency lever. `scratch/bench_per_token_quant.py` (M=8192, per-row
amax/448, event-timed) compares the `_C` `sgl_kernel.sgl_per_token_quant_fp8`
(in use) against a source-visible Triton twin at the 3 real shapes:

| role | `_C` (sgl) | Triton (source-visible) | ratio |
|---|---:|---:|---:|
| qkv-in (K=2560) | 11.67 µs | 17.60 µs | **1.51× slower** |
| o_proj-in (K=4096) | 17.17 µs | 17.89 µs | **1.04× slower** |
| gate_up-in (K=2560) | 11.44 µs | 17.13 µs | **1.50× slower** |

(scales bit-match to 3.7e-9 → identical scheme, the `_C` kernel is simply
faster.) The sanctioned "JIT twin faster-or-equal" precondition **fails** — the
twin is slower, so a swap would *cost* latency for source visibility. STOP.

**FlashInfer fused norm+quant — incompatible.** `flashinfer.rmsnorm_quant` /
`fused_add_rmsnorm_quant` exist and would fold quant into the norm, but their
`scale` is a single **per-tensor static** factor (`shape (1,)`), not omoe's
**per-token dynamic** rowwise scale. Per-tensor static fp8 on Qwen3's
outlier-heavy activations is a materially worse quantization → gate risk, and it
does not match the `_scaled_mm` per-row `scale_a` the fp8 GEMMs consume. Not a
drop-in. A per-token-dynamic norm→fp8 fold would need a **custom kernel** that
computes FI's rmsnorm math + per-row amax + fp8 cast in one pass — i.e. work on
the **fp8-sensitive residual/norm stack** that has repeatedly failed stage-4
(97.5% with SGL qk-norm; `docs/fp8-sgl-flashinfer-numerics.md`). No precondition
flip → out of scope / STOP.

**Candidate #2 — fp8 rope_store deepen (1.27 ms).** Already the fp8 default.
Deepening = folding qk-norm into it (the bf16 `fused_qknorm_rope_store` WIN uses
SGL/reference qk-norm math), which under the FI residual + fp8 stack drops
stage-4 to 97.5% — the documented HARD STOP. TASK §2.2 allows deepening "without
touching MODE=full qknorm"; there is no fp8-safe qknorm to fuse. STOP.

**Candidate #3 — FA4 attention (2.80 ms).** T=512 is an explicit STOP (FA4 long-T
only, T≥2048). Not re-opened.

**Candidate #4 — DeepGEMM fp8 compose.** Owned by the sibling
`deepgemm-fp8-prefill` (running concurrently on GPU 0); TASK says do not
duplicate. GEMM is 64.9% of the wall but measured near-roofline — bitwidth (fp8)
is already harvested; further GEMM work belongs to that task.

## 5. Guardrails

- `python -m omoe.smoke` → **SMOKE PASS**.
- `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` → **GATE PASS** (tip-identical;
  no omoe/ change). See `runs/qwen3-4b-b200-sglang-fp8-tail-port/fp8_gate128.log`.
- `runs/qwen3-4b-b200-sglang-fp8-tail-port/sgl_fp8_b16x512.log` — SGL anchor raw.

## 6. Reproduce

```bash
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
source $HOME/miniconda3/etc/profile.d/conda.sh && conda activate sglang
export CUDA_VISIBLE_DEVICES=2   # idle GPU under flock /tmp/ane-b200-gpu-2.lock

# §1 board
python scratch/bench_batched_prefill.py --batch 16 --prefill-len 128,512 --repeats 9 --prefill-gemm fp8
python scratch/bench_batched_prefill.py --batch 64 --prefill-len 128 --repeats 9 --prefill-gemm fp8
python scratch/bench_batched_prefill.py --batch 16 --prefill-len 512 --repeats 9 --prefill-gemm bf16
# §2 same-day SGL anchor
python measure_sglang.py --batch 16 --input-len 512 --output-len 8 --quantization fp8 --mem-fraction-static 0.6
# §3 fp8 profile
ANE_PREFILL_GEMM=fp8 python scratch/profile_batched_prefill.py --batch 16 --input-len 512 --iters 10
# §4 candidate-#1 microbench
python scratch/bench_per_token_quant.py
# §5 guardrails
python -m omoe.smoke && ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128
```

## 7. Reopen conditions

- A per-token-**dynamic** fused norm→fp8 kernel (FI rmsnorm math + row-amax + fp8
  in one pass) that holds stage-4 ≥98% — i.e. a residual-stack fidelity flip per
  `docs/fp8-sgl-flashinfer-numerics.md` §7. Ceiling ~1.2 ms (qkv+gate_up inputs).
- FA4/fp8 attention landing a T=512 win in the `fa4-sdpa-bakeoff` line (currently
  STOP at short T). Ceiling ~2.8 ms.
- SGLang shipping a *faster* fp8 batched prefill that erases omoe's 2% lead
  (re-anchor triggers a real gap to close).
