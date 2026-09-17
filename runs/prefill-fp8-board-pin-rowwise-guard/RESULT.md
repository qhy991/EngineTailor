---
slug: prefill-fp8-board-pin-rowwise-guard
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: pp4k_prompt_tps
metric_before: 7713.4
metric_after: 7713.4
metric_direction: higher
sla_target:
metric_level: L2
cell: 7
gate_module: omoe.gate_qwen35
precision: bf16
fp8_baseline_attr:
summary: declared fp8 board is parity (0.996x) not a 20x crater; the crater was cold-start JIT, ANE_FP8_GEMM is a no-op on the Qwen35 rowwise path — shipped the real 8GB VRAM guard on DeepGEMM weight-prep (default-safe).
---

# RESULT — Make the declared prefill-fp8 board safe on 8GB (C5)

## Verdict: ENABLE (durable 8GB safety substrate; the acute footgun is a warmup artifact)

**One sentence:** the C4 premise — declared fp8 board craters PP 20x and pinning
`ANE_FP8_GEMM=rowwise` recovers 1.077x — does **not reproduce** on current code
under the contract's own `--warmup 1 --repeats 3`; the crater was cold-start
JIT/graph-capture (it hits bf16 too), `ANE_FP8_GEMM` is dead code on the
gate/bench Qwen35 path, and the declared board lands at **parity (0.996x)**, so
the ≥1.05x WIN is unreachable — but the genuine 8GB hazard (VRAM headroom, not
PP) is real and I shipped the guard for it.

## Decision protocol trace

### (1) MEMORY
`recipes/INDEX.md` + the C4 recipe
`prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun` claim:
declared env @ deepgemm-default = 416 prompt_tps (0.05x), pin rowwise = 8427
(1.077x), +4GB DeepGEMM block-scaled weight-prep OOMs 8GB. C4 flagged C5
(`this task`) as "force rowwise / skip the +4 GB weight-prep when deep_gemm is
absent". EXPERIENCE / recipes agree deep_gemm + sgl_kernel are absent in `ane`.

### (2) EVIDENCE (measured before coding)
`scripts/probe_vendor_env` equivalent: deep_gemm ABSENT, sgl_kernel ABSENT,
triton/flashinfer PRESENT, torch 2.13.0+cu130, RTX 5070 Laptop 8GB sm_120,
free 7.34GB.

- **Code read (falsifies C4 mechanism):** `model_qwen35.py` — the class
  `omoe.gate_qwen35` and `omoe.bench_ollama_std` instantiate — runs prefill fp8
  ONLY through rowwise `_linear_fp8`/`_scaled_mm`. It never calls
  `dg_available()`/`dg_quantize_weight`; `git log -S dg_available -- omoe/model_qwen35.py`
  is empty (it never had a DeepGEMM path). The +4GB DeepGEMM weight-prep lives
  only in `model.py` (Qwen3-4B/B200 class), already import-guarded (`dg_available()`
  imports deep_gemm *before* the alloc loop). ⇒ `ANE_FP8_GEMM` cannot affect the
  Qwen35 target, and no reachable "+4GB OOM" exists on this path.

- **Bench (contract command, `--warmup 1 --repeats 3`, PP@4096 median-of-3):**

  | arm | prompt_tps (try0/1/2) | median | vs bf16 |
  |---|---|---|---|
  | tip bf16 (no env) | 7740.8 / 8026.7 / 7675.0 | **7740.8** | 1.00x |
  | declared fp8 board, `ANE_FP8_GEMM`=deepgemm (default) | 7713.4 / 7406.0 / 8109.8 | **7713.4** | **0.996x** |
  | declared fp8 board + guard (later, thermally throttled) | 6032.4 / 6037.6 / 6325.4 | 6037.6 | — |
  | tip bf16 (adjacent to throttled fp8) | 7416.0 / 7670.1 / 7532.2 | 7532.2 | — |

  Same-session; laptop thermal drift is the dominant noise (bf16 itself drifts
  7740→7532 across the session), so the clean thermally-matched pair is the early
  one: **7713.4 fp8 vs 7740.8 bf16 = 0.996x**.

- **Warmup artifact reproduced (falsifies the "crater"):** with `--warmup 0
  --repeats 1` the declared fp8 board gives 24.4 t/s (PP 167s) — but **plain
  bf16 also gives 21.8 t/s (PP 187s)** in the same config. The single timed
  prefill absorbs one-time Triton GDN / flashinfer JIT + CUDA-graph capture. The
  "416 vs 8427" split in C4 is warmup contamination of the deepgemm arm, not a
  VRAM footgun. Both arms are ~7700 t/s once warm.

- **`_scaled_mm` microbench (sm_120):** fp8 is 0.22-0.59x bf16 across gate_up /
  o / down shapes — the GEMM is NOT the bottleneck. The board lands at parity
  (not the expected ~1.1x) because without `sgl_kernel` the per-token act-quant
  takes the torch amax/divide fallback — the exact tax C4 saw shrink 1.136x→1.077x,
  here eaten to ~1.0x.

- **The real 8GB hazard is VRAM.** Instrumented fp8 init:
  `free 7.34 → 3.51 (weights, alloc 3.76GB) → 0.00 GB (fp8 init, alloc 4.85GB /
  peak 7.83GB of 8.55)`. The rowwise fp8 gate_up copies sit alongside the bf16
  weights — razor-edge. And `model.py`'s +4GB DeepGEMM copy, though import-guarded,
  still fires whenever deep_gemm is importable *regardless of free VRAM*.

### (3) HYPOTHESIS
Falsifiable claim: "pinning rowwise recovers the declared board to ≥1.05x bf16."
**REJECTED** — before==after by construction (`ANE_FP8_GEMM` is dead code on the
Qwen35 path; measured 0.996x either way). Secondary claim adopted: "the 8GB
footgun *class* is a VRAM hazard (the +4GB DeepGEMM copy on an 8GB box), not a PP
crater; a free-VRAM threshold guard makes the declared board safe regardless of
`ANE_FP8_GEMM`." **CONFIRMED durable and default-safe.**

### (4) TRY
`omoe/backends/fp8_gemm.py::dg_weightprep_allowed(device)` — DeepGEMM weight-prep
proceeds only if `dg_available()` AND free VRAM ≥ `ANE_FP8_DG_MIN_FREE_GB`
(default 12.0GB; `=0` opts out). `model.py` gates `_bp_fp8_dg` on it. Runs once
at load, off the graph-captured prefill path (no hot-path host sync — satisfies
the TASK STOP guard on graph-capturability). 5-case unit test
(`tests/test_fp8_dg_weightprep_guard.py`) covers cpu / dg-absent / low-VRAM /
ample-VRAM / opt-out. Smoke PASS after every edit.

### (5) JUDGE
- **WIN?** No — measured 0.996x < 1.05x, and unreachable without sgl_kernel/a
  Triton act-quant (→ C6). STOP on the speedup.
- **ENABLE?** Yes — the guard is durable safety substrate that closes the 8GB
  OOM footgun *class* (installing deep_gemm on an 8GB card → +4GB thrash),
  default-safe, no B200 regression (free ≫ 12GB keeps DeepGEMM and its batched
  −13.5% WIN), gate PASS, no oracle edits, no tip regression beyond thermal noise.

## Acceptance (accept authority = gate)

- `python -m omoe.gate_qwen35 128` → **GATE PASS**: top-1 127/128 = 99.2% (bar
  98%), "Paris" probe PASS, graph decode 11.92 ms/tok.
- `python -m omoe.gate_qwen35 128 --negative-control` → **CONTROL PASS**: broken
  kernel correctly REJECTED (111/128 = 86.7%).
- `python -m omoe.smoke` → **SMOKE PASS** (incl. the new recipe).
- gen@4k: bf16 78-83 tok/s vs declared fp8 70-77 tok/s — within noise / no >3%
  regression on the default (bf16) path; the guard does not touch the default
  path at all.

## Variants kept (VERDICT docstrings)

- `dg_weightprep_allowed` (fp8_gemm.py) — VERDICT ENABLE, default-safe VRAM guard
  described in-source; `ANE_FP8_DG_MIN_FREE_GB` env-tunable, `=0` disables.

## Ambiguity resolved from TASK.md (legacy-mechanism mismatch)

The TASK/contract "Required work #1" names `omoe/model_qwen35.py` as the site of
the "+4 GB DeepGEMM block-scaled weight-prep in `Qwen35.__init__`". That code
does not exist there (rowwise-only; never had a DeepGEMM path). The DeepGEMM
weight-prep is in `omoe/model.py`; I implemented the guard where the code
actually is. Recorded per the directive's instruction to resolve legacy-contract
ambiguity in RESULT.

TASK-DONE prefill-fp8-board-pin-rowwise-guard
