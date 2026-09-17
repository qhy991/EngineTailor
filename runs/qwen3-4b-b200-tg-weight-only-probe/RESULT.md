# RESULT — Qwen3-4B / B200 · TG weight-only W8/W4/NVFP4 probe (B30)

**Slug:** `qwen3-4b-b200-tg-weight-only-probe`
**Date:** 2026-07-23 · **Box:** NVIDIA B200 (sm_100) · **Env:** conda `sglang`
**Base:** `cc9ff8f` · **Model:** `/mnt/OS-oKqEXySb/models/Qwen3-4B` · TP=1 · B=1
**Type:** PROBE-first (IMPLEMENT only if projected ≥0.15 ms/step **and** a real
kernel path is gate-green; else STOP with ceiling).

## VERDICT: **STOP** — no weight-only path is simultaneously fast-enough AND gate-green.

- The only kernel fast enough at M=1 (**W4A16**, ¼ bytes → +0.41 ms/step projected)
  **fails the teacher-forced top-1 gate: 121/128 = 94.5%** (bar 98%).
- The only numerically-viable weight-only kernel (**W8A16**, 126/128 = 98.4% PASS)
  is **too slow** at M=1: its gptq dequant-GEMV runs 2.2–3.6 TB/s vs cuBLAS bf16
  5–6 TB/s, so it **regresses** on the 36× per-layer roles; only lm_head wins →
  **+0.016 ms/step, below the 0.15 ms trigger.**
- **NVFP4 / fp8** low-latency paths are **not weight-only** (need act-quant) and
  are out of scope / worse precision — see inventory.

Nothing shipped. Default path byte-identical and unregressed
(**gate 127/128 = 99.2%, 2.72 ms/tok, GATE PASS**; negative control CONVICTS).
Kill-switch `ANE_TG_WEIGHT_ONLY={w4,w8}` kept default-OFF as a re-runnable probe
instrument with a VERDICT docstring.

---

## 1. Decision protocol trail

**(1) MEMORY.** Consulted `recipes/INDEX.md` + EXPERIENCE for decode weight-only:
- `2026-07-12 b300 weight-only` **REJECTED**: cuBLAS bf16 GEMV already ~6.4–7.2
  TB/s @M=1; custom int8 tops 3.4 TB/s (only lm_head 1.69×); ideal ceiling ~1.3×.
- `2026-07-14 b200 gemm-headroom` **STOP**: TinyGEMM/FP8/int8 no accept; *int8
  unsupported on sm_100*; decode stays 2.79 ms/tok.
Both are **default-skip STOPs**. The precondition that could flip them:
`sgl_kernel.gptq_gemm` (Marlin/GPTQ-class W4/W8A16) was *unimportable on sm_103*
but imports on this sm_100 box, and flashinfer is now **0.6.12**. So the probe
re-measured with the current packages rather than trusting the stale STOP.

**(2) EVIDENCE.** Per `skills/omoe-profiling`: decode is BW-bound, so the honest
altitude is per-GEMV **GPU-time under graph replay** (not launch-inflated
isolated wall — the exact trap in the frontier `tg_weight_only_probe.json`
"optimistic role save"). Baseline named below.

**(3) HYPOTHESIS.** *"A graph-capturable SM100 weight-only GEMV (act bf16) exists
that is faster than cuBLAS bf16 at M=1 for gate_up/down/lm_head by ≥0.15 ms/step
model-level AND holds ≥98% teacher-forced top-1."* Falsifiable on both axes.

**(4) TRY.** Microbench (speed) + fake-quant kill-switch through `omoe.gate`
(numerics). Smoke PASS before/after every edit.

**(5) JUDGE.** Hypothesis **falsified on both axes simultaneously** (W4 fast/red,
W8 green/slow) → **STOP**. Reopen conditions below.

---

## 2. Vendor inventory — SM100 weight-only / small-M GEMV paths (act preserved)

`scripts/probe_vendor_env.py` → `runs/.../vendor-env.md`. Env: torch 2.11.0+cu130,
**flashinfer 0.6.12**, deep_gemm 0.1.4, sgl_kernel 0.4.4, triton 3.6.0, sglang 0.5.15.

| candidate | weight | act | graph-capturable | disposition |
|---|---|---|---|---|
| `sgl_kernel.gptq_gemm` (bit=4) | int4 g128 | **bf16** | ✅ | **W4A16 — tested (speed+numerics)** |
| `sgl_kernel.gptq_gemm` (bit=8) | int8 g128 | **bf16** | ✅ | **W8A16 — tested (speed+numerics)** |
| `flashinfer.gemm.tgv_gemm_sm100` | bf16 | bf16 | ✅ | bf16-only → **no byte save** (= rejected TinyGEMM class) |
| `flashinfer.gemm.tinygemm_bf16` | bf16 | bf16 | (prior) | already REJECTED (gemm-headroom), no bitwidth save |
| `flashinfer.mm_fp4` / `grouped_mm_fp4` | fp4 | **fp4** | — | **W4A4, not weight-only** (needs act-quant); nvfp4 W4A16 @M=1 was 0.2–0.8× (b300); precision < failing W4A16 |
| `flashinfer.trtllm_low_latency_gemm` | fp8 e4m3 | **fp8** | — | **W8A8, not weight-only** (needs act-quant; decode act-quant STOP'd) |
| `sgl_kernel.qserve_w4a8_*` / `int8_scaled_mm` | int4/int8 | **int8** | — | W4A8/W8A8, not weight-only (int8 act-quant) |
| `sgl_kernel.awq_dequantize` | — | — | — | dequant only (no fused GEMV) |

Only `gptq_gemm` is a **graph-capturable, act-bf16, byte-reducing** GEMV → the
two tested candidates. All other "weight-only-looking" surfaces are either
bf16 (no save) or require activation quantization (out of the task's scope and
already STOP'd for decode).

---

## 3. Microbench — M=1 GEMV, CUDA-graph capture+replay, median of 30 (ITERS=64)

`scratch/tg_weight_only_microbench.py` → `runs/.../microbench_gemv.json`.
Achieved TB/s = weight bytes / GPU-time. **All candidates graph-capturable (✅).**
HBM peak (triad) = 7036.9 GB/s.

| role (N×K) | bf16 cuBLAS | bf16 tgv | gptq **W8** | gptq **W4** |
|---|---|---|---|---|
| gate_up 19456×2560 | 0.01614 ms · 6.17 TB/s (88%) | 0.01694 · 5.88 | 0.01880 · 2.65 (**+regress**) | 0.00916 · 2.72 |
| down 2560×9728 | 0.00964 ms · 5.16 TB/s (73%) | 0.01315 · 3.79 | 0.01123 · 2.22 (**+regress**) | 0.00712 · 1.75 |
| lm_head 151936×2560 | 0.12283 ms · 6.33 TB/s (90%) | 0.11912 · 6.53 | 0.10668 · 3.65 | 0.05496 · 3.54 |

**Honest per-step model projection** vs bf16 cuBLAS, counting only faster roles
(gate_up/down ×36 + lm_head ×1):

| candidate | gate_up | down | lm_head | **Σ save/step** | clears 0.15? |
|---|---|---|---|---|---|
| bf16 tgv | regress | regress | +0.0037 | **0.0037 ms** | ❌ |
| **W8A16** | regress | regress | +0.0162 | **0.0162 ms** | ❌ |
| **W4A16** | +0.2512 | +0.0910 | +0.0679 | **0.4101 ms** | ✅ |

Key reading: **cuBLAS bf16 M=1 GEMV is already at 73–90% of HBM peak** — the
b300 finding HOLDS on B200. The frontier probe's optimistic W8 "≈1.0 ms discounted
save" was an artifact of comparing *ideal W8 bytes / peak* against a
*launch-inflated* bf16 GEMV; measured honestly under graph replay, W8 saves only
0.016 ms/step. The dequant-GEMV kernels top out at 2.2–3.6 TB/s (dequant/
occupancy-bound, **not** BW-bound), so byte savings only convert to time for W4.

---

## 4. Numerics gate — the acceptance authority (`omoe.gate 128`)

Fake-quant proxy (`_fake_quant_group`, RTN group-128 asymmetric dequant→bf16 —
reproduces gptq_gemm's `scale*(q−zero)` math, packing-risk-free) wired into
**only** the B=1 graph decode path `forward_static` (gate_up/down/lm_head) behind
`ANE_TG_WEIGHT_ONLY`. Oracle `forward` untouched → stage-1 measures the true
top-1 impact. Logs in `runs/.../gate_{w4,w8,default,negctl}.*`.

| config | stage-1 top-1 (bar 98%) | all 8 stages | decode ms/tok | verdict |
|---|---|---|---|---|
| **default** (no env) | **127/128 = 99.2%** | PASS | 2.72 | GATE PASS (unregressed) |
| `ANE_TG_WEIGHT_ONLY=w8` | **126/128 = 98.4%** | PASS | 2.70 | GATE PASS — but too slow (§3) |
| `ANE_TG_WEIGHT_ONLY=w4` | **121/128 = 94.5%** | stage-1 FAIL | 2.71 | **GATE FAIL — numerics ceiling** |
| negative control | — | CONTROL PASS (convicts) | — | gate integrity intact |

The **W8 PASS validates the instrument** (a global harness bug would fail W8
too) and confirms W8A16 is numerically viable (matches b300 98–99%). Stages 2–4
of the W4 run PASS at ~99% because they exercise the *unwired*
`forward_static_batched` — a clean control that the failure is isolated to the
W4-wired B=1 path.

---

## 5. Baseline (tip, this box)

`python -m omoe.bench_pp_tg --arch qwen3 --depths 64,4096,8192 --n-gen 128
--repeats 5 --warmup 2 --engine omoe --no-record` → `runs/.../tip_tg_baseline.log`

| depth | TG ms/step | tok/s | whole-step EffBW |
|---|---|---|---|
| 64 | 2.622 | 381.4 | 3372 GB/s (47.9% HBM) |
| 4096 | 2.673 | 374.2 | 3531 GB/s (50.2%) |
| 8192 | 2.811 | 355.7 | 3572 GB/s (50.8%) |

The ~50% whole-step EffBW is **not** reclaimable GEMV headroom: it includes
attention KV reads, norms, rope, sampling and per-kernel gaps. The GEMV portion
itself is already at 73–90% HBM (§3).

---

## 6. Why STOP is correct (mechanism) + reopen conditions

**Mechanism (generalizable, recipe
`weight-only-gemv-m1-speed-numerics-split`):** at M=1 the bf16 baseline is
already near the roofline, so weight-only quant can only win by reading *fewer
bytes*. But the SM100 dequant-GEMV kernels are dequant/occupancy-bound
(2–3.6 TB/s), giving a **speed↔numerics split**: the bitwidth fast enough to beat
cuBLAS on bytes (W4) is numerically dead (94.5%), and the numerically-safe
bitwidth (W8) doesn't read few enough bytes to overcome its low bandwidth on the
per-layer roles. No path satisfies both gates.

**Reopen if:**
1. A **BW-bound Marlin-class M=1 W4/W8A16 GEMV** lands (reaches ~HBM peak at
   ¼–½ bytes) — then W8 would clear the trigger at 98.4% top-1, and W4 might too.
2. A **GPTQ/AWQ-calibrated W4** (not RTN) that holds ≥98% teacher-forced top-1 —
   would need calibration machinery + a real int4 checkpoint (none in-tree; RTN
   W4 already fails, so calibration must recover ~4pp).
3. A **batched decode regime** where the projection GEMM is the wall (M≫1) — then
   W4/W8 tensor-core paths change the story (out of this B=1 task's scope).

---

## 7. Artifacts / provenance

- `runs/qwen3-4b-b200-tg-weight-only-probe/`: `vendor-env.md`,
  `microbench_gemv.json`, `tip_tg_baseline.log`, `gate_w4.summary.txt`,
  `gate_w8.log`, `gate_default.log`, `gate_negctl.log`.
- `scratch/tg_weight_only_microbench.py` — M=1 GEMV graph-replay microbench.
- `omoe/model.py` — `_fake_quant_group` + `ANE_TG_WEIGHT_ONLY` kill-switch on
  `forward_static` (default-OFF, VERDICT docstring, oracle untouched).
- `recipes/weight-only-gemv-m1-speed-numerics-split.md` (+ INDEX).

**Recipes consulted:** `attention-decode-kernel-swap` (ANTI, capture-incompat) —
N/A (GEMV, all candidates capturable ✅); prior EXPERIENCE STOPs (b300 weight-only,
b200 gemm-headroom) — **HELD** on this box, extended with the W4/W8 numerics split.

`TASK-DONE qwen3-4b-b200-tg-weight-only-probe`
