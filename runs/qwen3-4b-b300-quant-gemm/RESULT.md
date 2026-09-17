# RESULT — Qwen3-4B on 1× B300, decode: weight quantization of the GEMMs

**Outcome: metric NOT hit → REJECT on speed, ship the roofline argument (a valid
§6 completion). The int8 W8A16 path is verified-CORRECT (top-1 99.2% @128, 98.0%
@256, all probes PASS) and halves the GEMM weight bytes exactly 2.00×, but it is
SLOWER than the bf16 baseline at batch=1 decode (best 3.16 ms/tok vs 2.61, 0.82×).
Default stays bf16; int8 is KEPT-ON-BRANCH behind `ANE_GEMM_BACKEND=int8` for
re-scoring when a mature batch-1 W8A16/W4A16 GEMV becomes importable on this box.**

The bar was ≥1.2× vs `main` (2.61 ms/tok). No quant configuration — custom or
reused — reached it. The physical lever (fewer weight bytes) is real and verified;
the blocker is that at M=1 cuBLAS's bf16 GEMV already runs near the HBM roofline
(~6.4 TB/s of a ~7.2 TB/s ceiling), and no importable 8-/4-bit weight kernel — nor
a hand-rolled Triton one — sustains enough bandwidth at M=1 to convert the byte
savings into time. This is measured, not asserted (see §Roofline).

---

## Environment manifest (from the gate)

```
python 3.12.13  torch 2.13.0+cu130  cuda 13.0
gpu NVIDIA B300 SXM6 AC  268 GiB  sm_103
```

---

## 1. Baseline (`main`, bf16 default) — measured

| metric | value |
|---|---|
| graph decode ms/tok @128 | **2.61** (median of 5, min 2.61 / max 2.61) — 383.4 tok/s |
| gate top-1 @128 | **127/128 = 99.2%** (bar 98%) — GATE PASS |
| probe / batched / prefix | PASS / PASS / PASS |
| model weight footprint | **8.823 GB** bf16 (5 GEMM roles = 8.045 GB) |
| decode GPU-busy (profile_ops) | 2.946 ms, coverage 90% |

**Baseline GEMM roofline (profile_ops decode, HBM peak 6000 GB/s nominal):**

| role | share | achieved | roofline (ms) | %peak | headroom | bound |
|---|--:|--:|--:|--:|--:|:--|
| mlp.gate_up | 22% | 6 TF/s | 0.598 | **93%** | 1.1× | memory |
| mlp.down | 17% | 4 TF/s | 0.299 | 61% | 1.6× | memory |
| attn.o_proj | 12% | 2 TF/s | 0.126 | **36%** | 2.8× | memory (latency-bound) |
| attn.qkv_proj | 10% | 4 TF/s | 0.189 | 65% | 1.5× | memory |
| lm_head | 4% | 6 TF/s | 0.130 | **102%** | 1.0× | memory |

GEMMs = ~65% of decode. **Only gate_up (93%) and lm_head (102%) are truly at the
bandwidth roofline;** o_proj (36%) is latency/occupancy-bound and qkv/down are
partial — the crux of the negative result (§Roofline).
Artifacts: `runs/profile/qwen3-4b-b300/baseline-main/`.

---

## 2. Reuse-first survey (TASK option-space #1–4) — all REJECTED

Checked importability + M=1 decode-GEMV speed on real Qwen3-4B GEMM shapes BEFORE
building anything. Every reuse kernel that exists here loses at batch=1:

| candidate | status | M=1 speed vs bf16 | verdict |
|---|---|---|---|
| **torchao** `float8/int8/int4_weight_only` | not importable | — | REJECT (absent) |
| **flashinfer `mm_bf16_fp4`** (W4A16 nvfp4, cute-dsl) | works | **0.19–0.80×** | REJECT — tiled/persistent GEMM, starves at M=1 |
| flashinfer fp4 `cudnn` backend | unavailable | — | needs cuDNN ≥9.23.1, box has 9.20 |
| **flashinfer `mm_fp8`/`bmm_fp8`**, `torch._scaled_mm` | works | (fp8) | out of scope — require fp8 **activations** (W8A8) |
| **`torch.ops.aten._weight_int8pack_mm`** (gpt-fast W8A16) | works | **0.03–0.08×** | REJECT — legacy GEMM, catastrophic at M=1 on sm_103 |
| flashinfer `tgv_gemm_sm100` (bf16 low-latency GEMV) | crashes | — | "no kernel image" — not compiled for sm_103 |

The mature batch-1 weight-only kernels that DO win elsewhere (Marlin, exllama,
cuDNN≥9.23 fp4) are not importable on this exact box. The measured reuse gap is
what earns a custom kernel (TASK option-space #5).

---

## 3. Custom int8 W8A16 (the earned kernel) — CORRECT, but slower

`omoe/backends/gemm.py`: symmetric per-output-channel int8 weights
(scales from the bf16 weights at load, no calibration), bf16 activations, dequant
fused into a Triton `tl.dot` GEMV epilogue (+ a 2-pass split-K variant for
small-N roles). Wired into `forward_static` / `forward_static_batched` via a
`_gemm(x, w_bf16, q)` dispatch; the oracle `forward` and `linear` are untouched.

**Weight footprint after (5 GEMM roles): 8.045 GB → 4.025 GB = exactly 2.00×**
(int8 + bf16 per-row scales). The bytes-per-token lever fires; the kernel can't
cash it in.

**Quant correctness protocol (§2 of TASK) — ALL GATE PASS:**

| check | int8 result | baseline |
|---|---|---|
| gate 128 top-1 | **127/128 = 99.2%** | 127/128 = 99.2% (identical) |
| gate 256 top-1 | **251/256 = 98.0%** (5 flips — at the bar; quant's accuracy limit) | — |
| Paris probe (2nd prompt) | PASS | PASS |
| batched / prefix regression | PASS / PASS | PASS / PASS |
| negative control (int8 path) | **convicts at 14.1%** — gate still valid | — |
| per-role rel_err (M=1) | ~0.9% every role | — |

**Metric (graph decode ms/tok @128, median of 5) — REGRESSION:**

| config | ms/tok | vs 2.61 baseline |
|---|--:|--:|
| int8, all 5 roles | 3.16 | **0.82×** |
| hybrid: gate_up+down+lm_head int8 (qkv,o bf16) | 2.93 | 0.88× |
| hybrid: **gate_up+lm_head int8 only** | 2.51 | **1.03×** (best; < 1.2× bar) |
| hybrid: lm_head int8 only | 2.53 | 1.02× |

Op-level per role (M=1, `gemm_selftest`): qkv 0.69×, o_proj 0.47×, gate_up 1.00×,
down 0.42×, **lm_head 1.69×**. Only the single largest role wins; the four
per-layer GEMMs (small N, 36× each) regress.

---

## 4. Roofline argument — why quant can't move this metric at batch=1

Measured on this B300 (CUDA-event timing, M=1):

- **Raw HBM read ceiling: ~7.2 TB/s** (identical for int8 and bf16 streaming).
- **cuBLAS bf16 GEMV already runs at ~6.4 TB/s** — it is *already* ~89% of the
  HBM ceiling on the big roles. Decode's bf16 GEMMs are not leaving bandwidth on
  the table for quant to reclaim; they are near the wall.
- **For int8 to be faster, its kernel must sustain > 3.2 TB/s** (half of 6.4, since
  it reads half the bytes). My kernel hits this only on the two largest roles:
  gate_up **3.4 TB/s** (1.00–1.08×), lm_head **5.2 TB/s** (1.69×). On the small-N
  per-layer roles it collapses to **1.2–2.4 TB/s** — at M=1 they launch too few
  output-column blocks to fill ~148 SMs, so they're occupancy/latency-bound, and
  int8 there is strictly *worse* than cuBLAS bf16. Net across 36 layers: regression.
- **Even a perfect (cuBLAS-efficiency) int8 kernel has a small ceiling here.** The
  profile shows only gate_up (93% peak) and lm_head (102%) are bandwidth-bound;
  o_proj is at **36%** of its roofline (latency-bound — halving *bytes* of a
  latency-bound op saves ≈0), qkv/down are partial. Summing the byte-savings only
  where a role is actually bandwidth-bound gives an ideal ≈**1.99 ms/tok (~1.3×)**
  with a *flawless* kernel — **not** the TASK's cited 1.6–2.0 ms/tok, which
  assumed all 8.045 GB is bandwidth-bound at M=1. profile_ops shows it is not.

**New weight-bytes floor vs achieved:** int8 drops the per-token GEMM read to
4.025 GB, but the achieved decode time went *up* (3.16 ms) because the kernel
reads those 4.025 GB at ~1.2–3.4 TB/s instead of cuBLAS's 6.4 TB/s. We are at the
**kernel-maturity** limit, not the bandwidth floor: the lever exists, the tool to
pull it (a batch-1-optimal W8A16 GEMV, e.g. Marlin) is not importable on this box.

**Batching would flip this** (out of scope: batch=1 is the workload). At larger M
the GEMMs become compute/bandwidth-bound and the int8 byte savings convert — but
this task is single-sequence decode.

---

## 5. Winner / what shipped

**Nothing on the metric.** Default remains bf16 = **2.61 ms/tok, top-1 99.2%,
GATE PASS** — re-confirmed unchanged after all edits (int8 is opt-in;
`ANE_GEMM_BACKEND` defaults to `bf16`). Files touched (guard PASS — oracle/judges
untouched):

- `omoe/backends/gemm.py` (new) — int8 W8A16 quantizer + Triton GEMV
  (`tl.dot` 1-pass + split-K 2-pass), `_CFG_BY_NK` tuned table, module VERDICT,
  `gemm_selftest()` (runnable portfolio proof).
- `omoe/backends/__init__.py` — `ANE_GEMM_BACKEND` env registry.
- `omoe/model.py` — `__init__` int8 weight prep (opt-in), `_gemm` dispatch
  helper, `forward_static`/`forward_static_batched` route their 5 GEMMs through it.
  Frozen oracle (`linear`, `_cos_sin`, `_attn`, `forward`) AST-identical to main.

int8 is **KEPT-ON-BRANCH** with a full VERDICT docstring in `gemm.py`: the gate
moved once before (bit-exact → top-1) and re-qualified rmsnorm; a future mature
batch-1 W8A16/W4A16 GEMV drops into this exact wiring and re-scores against the
proven 2.00× byte lever.

---

## 6. Cost

- **Wall-clock:** `.task-started` 2026-07-12T12:50:07Z → 2026-07-12T15:53:40Z ≈ **183 min**.
- **Candidates tried:** 4 reuse paths (flashinfer nvfp4 W4A16, `_weight_int8pack_mm`,
  fp8 `mm_fp8`/`_scaled_mm` survey, `tgv_gemm_sm100`) + a custom int8 W8A16 across
  ~7 kernel designs (naive scalar, split-K atomic, split-K 2-pass scalar, `tl.dot`
  1-pass, `tl.dot` split-K, warp-per-row vectorized) + 4 hybrid role-subsets.
- **Gate runs:** 6 — baseline 128 (×2, one under contention), int8 128, int8 256,
  int8 negative-control, default-bf16 128 regression. All the timings above are
  measured (median-of-5 gate or CUDA-event op-level); no estimates.

---

## 7. For EXPERIENCE.md (one line)

`2026-07-12 | qwen3-4b/b300/decode-latency | weight-only GEMM quant (int8 W8A16
custom Triton + reuse survey: torchao absent, flashinfer nvfp4 0.2-0.8x, fp4
cudnn needs 9.23, _weight_int8pack_mm 0.03x, tgv_gemm no sm_103 image) | REJECTED
(metric) / KEPT-ON-BRANCH (correct) | 2.61 -> 3.16 ms/tok (0.82x); best hybrid
2.51 (1.03x) | top-1 99.2%@128, 98.0%@256, weight bytes 8.045->4.025 GB (2.00x) |
ROOFLINE: cuBLAS bf16 GEMV already ~6.4/7.2 TB/s at M=1; per-layer GEMMs are
latency/occupancy-bound (o_proj 36% peak), so halving bytes doesn't halve time —
custom int8 tops 3.4 TB/s (only lm_head wins 1.69x). Ideal-kernel ceiling ~1.3x,
not the 1.6-2.0 estimated. Batch=1 is the wall; quant needs a Marlin-class M=1
kernel (unimportable here) or batching (out of scope). Default stays bf16.`
