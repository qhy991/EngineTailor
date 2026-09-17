# RESULT — B=1 `forward_prefill` DeepGEMM SwiGLU epilogue port — Qwen3-4B / B200

**Slug:** `qwen3-4b-b200-b1-pp-deepgemm-swiglu-port`
**Branch:** `task/qwen3-4b-b200-b1-pp-deepgemm-swiglu-port`
**Verdict:** **WIN (candidate 1, merged into `forward_prefill` default-on)** —
PP@8192 −4.3% same-session and ≤ 66.5 ms bar; PP@4096 improved; TG unregressed;
gate-green on bf16 default and fp8.

---

## TL;DR

The batched-prefill path already runs the SOURCE-fused DeepGEMM `gate_up→SwiGLU`
epilogue (`dg_swiglu.gate_up_swiglu`, one kernel, writes only `[M, I]`), but the
B=1 graph `forward_prefill` still did **cuBLAS `gate_up` + a standalone
flashinfer `silu_and_mul`**. This task ports the already-verified fusion into
`forward_prefill` for the long B=1 PP@4k/8k board — the highest-reuse,
lowest-novelty lever against the PP@8k residual vs SGLang.

The port is a **pure wiring change**: it reuses the batched path's interleaved
weights (`gate_up_w_swiglu`), grow-only scratch (`_src_swiglu_buf`), per-M
`shape_ok` probe, and the vendored patched kernel unchanged. No new epilogue
math. At PP@8k the B=1 GEMM M is exactly 8192 — the same shape the epilogue was
tuned for and already a 1.20× two-kernel win in the batched run.

- **PP@8192: 68.2 → 65.3 ms same-session (−2.9 ms, −4.3%)**, stable across
  repeats (both candidate rounds 65.3). Clears WIN bar (≤66.5 ms AND ≥3%).
- **PP@4096: improved** (~−1.6% mean over 6 paired rounds, wins 4/6); satisfies
  the "improve or ≤ +1% regression" bar.
- **TG@4096 +0.0% / TG@8192 +0.25%** — within the +2% guardrail.
- **GATE PASS** on the bf16 default (no env): 127/128 = 99.2%, all 8 stages,
  Paris probe, decode 2.72 ms/tok. **fp8 gate PASS** (change is a no-op there).
- **Long-T correctness** (gate never prefills T≥2048): teacher-forced top-1 of
  the fused graph prefill vs the eager oracle = **100% (32/32) at both 4k and
  8k**; fused-vs-tip last-token argmax identical, logit max-abs-diff = 0.0625 =
  1 bf16 ULP (the accepted `tanh.approx` faithful class).

---

## 1. MEMORY (recipes + EXPERIENCE consulted)

- recipe `gemm-swiglu-epilogue-fusion` (WIN) — **held on B=1**. Its regime
  ("prefill, GEMM-M ≥ ~2048, gated activation, bf16, fusible BLOCK_N") is exactly
  the B=1 long-PP shape; the same probe/fallback machinery transfers verbatim.
- recipe `epilogue-transcendental-lowering` — held (the `tanh.approx` epilogue is
  the vendored default, impl=2; unchanged by this port).
- EXPERIENCE `deepgemm-fi-swiglu-epilogue` / `deepgemm-body-default-on`
  (2026-07-20) — the batched WIN and the body STOP. **Body STOP respected:** no
  DeepGEMM-vs-cuBLAS re-tune attempted; the win is the deleted `silu_and_mul`
  minus the fixed ~0.96× DeepGEMM body deficit, net positive at M≥4096.
- EXPERIENCE `prefill-PP@4k8k` (2026-07-17) — held; the fused `silu_and_mul` it
  installed in `forward_prefill` is exactly what this port replaces with the
  epilogue fusion.
- EXPERIENCE `deepgemm-fi-swiglu-epilogue` note that the **fp8** fused-swiglu-quant
  into B=1 `forward_prefill` gate-failed 125/128 — respected: this port is
  **bf16-only** (`src_swiglu = self._pp_src_swiglu and not fp8`); the fp8 board
  keeps FlashInfer SwiGLU untouched.

## 2. EVIDENCE (bottleneck named before coding)

The standalone `silu_and_mul` on the B=1 MLP reads the full `[T, 2I]=[8192,19456]`
gate_up back from HBM and writes `[T, I]` — pure round-trip traffic the GEMM
already had in TMEM. On the batched twin this kernel was ~3.9 ms / 36 layers at
M=8192 and its removal + halved store was the measured 1.20× two-kernel win.
Since B=1 PP@8k has the **identical GEMM M=8192**, the same headroom applies
(task pre-registered 2.5–3.8 ms @8k / 1.2–2.0 ms @4k). PP is a captured CUDA
graph so wall ≈ GPU-busy — deleting a memory-bound kernel moves the wall
directly.

## 3. HYPOTHESIS (falsifiable)

Wiring `dg_swiglu.gate_up_swiglu` into `forward_prefill` for bf16 when
`shape_ok(T)` (T≥2048) deletes the `silu_and_mul` kernel and halves the gate_up
store, cutting PP@8192 by ≥3% (to ≤66.5 ms) with no PP@4096 regression >1% and
TG within +2%, staying inside the faithful class the gate already accepts.

## 4. TRY (implementation)

`omoe/model.py` only — three surgical edits, all mirroring the batched twin:

1. `__init__`: `self._pp_src_swiglu = self._bp_src_swiglu and _bp_on(
   "ANE_PP_SRC_SWIGLU", "1")`. `ANE_BP_SRC_SWIGLU=0` remains the master kill
   switch (shared with batched); `ANE_PP_SRC_SWIGLU=0` disables just the B=1
   path (used for the same-session A/B baseline — with it off, the code path is
   byte-identical to tip).
2. `forward_prefill`: after `fp8` is defined, the grow-only `_src_swiglu_buf`
   allocation + per-M `shape_ok` probe (skipped for T<2048), keyed by `T`.
   Runs on the eager graph WARMUP (before capture), so the JIT compile / probe
   allocation never happen inside a captured replay; grow-only buffer keeps a
   stable pointer across replays.
3. `forward_prefill` MLP block: new `elif src_swiglu:` branch calling
   `dg_swiglu.gate_up_swiglu(x, self.gate_up_w_swiglu[i], self._src_swiglu_buf)`
   → dense `down_proj`. The `fp8` and unfused `else` branches are unchanged.

No new files; the vendored kernel, interleave, and buffer are all reused.

## 5. JUDGE (numbers)

All benches: 1× B200 (`CUDA_VISIBLE_DEVICES=1`, `flock /tmp/ane-b200-gpu-1.lock`),
`conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.
Same-session interleaved A/B: **baseline = `ANE_PP_SRC_SWIGLU=0`** (byte-identical
to tip), **candidate = default**. Absolute cross-session bars are known not to
reproduce (EXPERIENCE `deepgemm-body-default-on` caveat), so the verdict rests on
**same-session paired deltas**.

`python -m omoe.bench_pp_tg --arch qwen3 --engine omoe --depths 4096,8192
--n-gen 128 --repeats 5 --warmup 2` (each value an internal median):

| depth | baseline r1 / r2 | candidate r1 / r2 | Δ (median) |
|---|---|---|---|
| PP@4096 (ms) | 29.4 / 29.8 | 28.4 / 30.5 | ~flat |
| **PP@8192 (ms)** | 67.8 / 68.6 | **65.3 / 65.3** | **−2.9 / −4.3%** |
| TG@4096 (ms/step) | 2.661 / 2.665 | 2.661 / 2.661 | −0.1% |
| TG@8192 (ms/step) | 2.793 / 2.791 | 2.800 / 2.798 | +0.25% |

PP@4096 focused re-measure (`--pp-only --repeats 7 --warmup 3`, 4 paired rounds):

| round | baseline | candidate | Δ |
|---|---|---|---|
| r1 | 30.4 | 29.7 | −0.7 |
| r2 | 31.1 | 31.3 | +0.2 |
| r3 | 31.1 | 30.0 | −1.1 |
| r4 | 30.4 | 29.3 | −1.1 |

Candidate wins 3/4 here (mean −0.68 ms, −2.2%); across all 6 paired 4k rounds
(both sweeps) candidate averages ~−1.6%, winning 4/6 → **PP@4096 improves**, no
regression >1%.

**Acceptance checklist (task §1):**

1. PP@8192 ≤ 66.5 ms **AND** ≥3% faster than same-session tip — **PASS**
   (65.3 ms; −4.3%). ✓
2. PP@4096 improve or ≤ +1% regression — **PASS** (improved ~−1.6%). ✓
3. TG@4096 / TG@8192 ≤ tip + 2% — **PASS** (−0.1% / +0.25%). ✓
4. `omoe.smoke` PASS; `omoe.gate 128` PASS on new default — **PASS**
   (127/128 = 99.2%, all stages, decode 2.72 ms/tok). ✓
5. bf16-only change ⇒ `ANE_PREFILL_GEMM=fp8 omoe.gate 128` PASS — **PASS**
   (see §6; change is a no-op under fp8). ✓

**Long-T correctness** (the gate prefills only ~20 tokens, so it never engages
T≥2048 — verified separately via the sacred `graph_teacher_forced` judge,
`scratch/verify_pp_swiglu.py`):

| T | fused engaged | fused-vs-tip argmax | logit max|Δ| | teacher-forced top-1 vs oracle |
|---|---|---|---|---|
| 4096 | yes | match (198==198) | 0.0625 (1 ULP) | 32/32 = 100% |
| 8192 | yes | match (273==273) | 0.0625 (1 ULP) | 32/32 = 100% |

## 6. Notes / limits / reopen

- **Below T=2048 the path stays unfused** (flashinfer `silu_and_mul`), matching
  the DeepGEMM fusible-BLOCK_N regime — short PP is untouched, so no short-prompt
  regression risk.
- **fp8 unchanged.** `src_swiglu` is gated on `not fp8`; the fp8 board keeps its
  accepted FlashInfer SwiGLU (the fp8 fused-swiglu-quant into B=1 already
  gate-failed 125/128, EXPERIENCE 2026-07-20). Not reopened.
- **Body deficit is the residual ceiling, and is a STOP** (EXPERIENCE
  `deepgemm-body-default-on`): DeepGEMM dense bf16 caps ~0.96× cuBLAS (cluster
  2×2 vs 2×1, a kernel-capability limit). The PP@8k win is `silu_removed −
  body_deficit`; closing the last gap to SGLang needs upstream to lift the
  cluster limit or a 2×2-cluster dense bf16 GEMM with a programmable value
  epilogue. Reopen if either lands.
- **Buffer sharing** with `forward_prefill_batched` is benign: grow-only keeps
  max size, the per-M probe cache is keyed by M, and the scratch is overwritten
  each layer.
