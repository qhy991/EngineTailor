# RESULT — Rescore upstream SGL JIT `fused_qknorm_rope` (drop-in) — Qwen3-4B / B200

**Slug:** `qwen3-4b-b200-sgl-fused-qknorm-rope-rescore`
**Verdict:** **STOP / REJECTED (correct-but-slower).** GATE PASS confirms the
stock single-kernel JIT drop-in is in the faithful-fusion class, but it is
**+2.8 ms** slower at B16×512 — it misses the WIN bar. Kept opt-in behind
`ANE_BP_SGL_FUSED_QKNORM_ROPE=1` (default-off) with a VERDICT docstring.

## 1. Target & bars
- Model Qwen3-4B tip `main`; hardware B200 (measured on idle GPU 1 — GPU 0/3 had
  foreign processes; `nvidia-smi --query-compute-apps` before every A/B).
- Metric: bf16 batched-prefill wall, primary **B16×512**, secondary **B16×128**
  (`scratch/bench_batched_prefill.py`, median-of-9, warmup 4, distinct prompts).
- **WIN #1** bar: B16×512 ≤ tip − 0.5 ms (same session) AND `gate 128` PASS
  (stage-4 ≥98%).

## 2. Decision protocol

### (1) MEMORY
- `recipes/qk-norm-rope-fusion-under-graph` (CONDITIONAL): fused qk-norm+RoPE pays
  in proportion to the fused kernels' GPU-busy share; under a captured graph a
  launch-collapse can even *raise* wall time if the replacement kernel isn't
  cheaper. **Held here** — the replacement arrangement was more expensive.
- `recipes/header-jit-source-fusion` (WIN, method) + `docs/library-source-fusion.md §3`:
  explicitly flagged that the JIT `fused_qknorm_rope` is **not auto-green** — it
  "still needs gate + KV-store + stride-generic + shared cos/sin; old
  `sgl_kernel.fused_qk_norm_rope` prefill STOP applies until re-proven."
- EXPERIENCE `2026-07-20 sglang-qk-rope-store-port` / `bf16-gemm-tail`: the tip
  batched-prefill prelude is already `fused_inplace_qknorm` (norm) +
  `apply_rope_inplace_with_kvcache` (**RoPE+KV-store fused**) on merged-QKV
  strided views. That is the A/B baseline this task rescored against.

### (2) EVIDENCE — the two arrangements are 2 kernels each, different boundary
- **Tip:** `[norm]` + `[RoPE ⊕ KV-store]` — the store scatters rotated K directly
  into cache (`sgl_out_loc`), **no contiguous copy**.
- **Candidate (stock JIT):** `[norm ⊕ RoPE]` + `[KV-store]` — the stock kernel
  does only norm+rope, so the store is a **separate** `store_cache` that must
  first materialize two `.contiguous()` copies of the *strided* k/v views of the
  packed (N, q+2kv) buffer.

Prelude microbench at N=8192 (`scratch/prelude_ab.py`):

| prelude | ms/layer | ×36 layers |
|---|---|---|
| tip (norm \| rope+store) | 0.1137 | — |
| candidate (norm+rope \| store) | 0.1881 | **+2.44 ms/prefill** |

The +2.44 ms microbench delta predicts the +2.8 ms e2e regression. The store,
not norm+rope, is the whole cost — and TASK §1 scopes KV-store *out* of the
fusion ("keeps KV-store as today"; "Out of scope: fusing KV-store").

### (3) HYPOTHESIS (falsifiable)
"Wiring the stock single-kernel JIT `fused_qk_norm_rope` on the packed
merged-QKV buffer, KV-store separate, lands B16×512 ≤ tip − 0.5 ms and gate 128
PASS." → **FALSIFIED on latency** (gate passed).

### (4) TRY — 1 wiring variant (`model.py`)
- Import `sglang.jit_kernel.fused_qknorm_rope`; flag `_bp_sgl_fused_qknorm_rope`
  (bf16 + merged-QKV + `can_use_fused_qk_norm_rope`, default-off).
- In `forward_prefill_batched`, `cand_fused` branch: one
  `fused_qk_norm_rope(qkv, …)` in place on the packed buffer, then the existing
  `store_cache`. Default path byte-unchanged (opt-in).
- Precision probe (`scratch/qknorm_rope_jit_probe.py`, `_jit_vs_tip.py`): JIT and
  the old compiled kernel **agree** (k_err 0.03); vs the tip gate path the max K
  diff is a single bf16 ULP (tip 148.0 vs jit 149.0, **1 of 8.4 M** elements
  >0.5). The old "prefill STOP (max_err 0.125)" was an **op-level max_err filter**
  rejection, not a gate failure — precision is *not* the blocker.

### (5) JUDGE — STOP
- **A/B wall (same session, idle GPU 1, median-of-9):**

  | shape | tip (off) | candidate (on) | Δ |
  |---|---|---|---|
  | **B16×512** | **50.32 ms** | **53.17 ms** | **+2.84 (FAIL, bar ≤49.82)** |
  | B16×128 | 13.34 ms | 14.06 ms | +0.73 (FAIL) |

- **Gate (candidate on, `ANE_BP_SGL_FUSED_QKNORM_ROPE=1 gate 128`): GATE PASS**,
  all 8 stages. Stage-4 batched-prefill-B16-T128 **507/512 = 99.0%** (bar 98%),
  stage-1 127/128 = 99.2%, "Paris" probe OK, decode 2.97 ms/tok. → Confirms the
  candidate is in the accepted faithful-fusion class: **correct, just slower.**

## 3. WIN-criteria checklist
1. B16×512 ≤ tip − 0.5 ms **AND** gate PASS → **NO** (+2.84 ms; gate PASS only).
2. Shared float32 cos/sin (no ULP split) → **N/A**: the stock kernel computes
   RoPE internally with fast-math `__sincosf` (no shared cache). Documented
   equivalent; gate PASS validates the ULP class. Not a blocker.
3. Works with merged-QKV strided views → **YES**, no `.contiguous()` on the QKV
   GEMM output (packed contiguous buffer is exactly the kernel's required layout);
   the copies are on the *store* side, which the tip fuses away.
4. fp8 path untouched / gate PASS → **YES** — candidate is bf16 + merged-QKV only
   (fp8 keeps split-QKV, `cand_fused=False`); decode/Paris gate stages PASS.

## 4. What would reopen this
A stock JIT entry that **fuses the KV-store into `fused_qk_norm_rope`** (the tip's
`apply_rope_inplace_with_kvcache` equivalent as one kernel). Absent that, the
stock single-kernel drop-in is structurally +2.4 ms because it cannot fuse the
store the tip already fuses — a 3-way custom fuse (sister task
`bf16-qknorm-rope-store-fuse`) is the only path, and is out of this task's scope.

## 5. Files
- `omoe/model.py` — import + `_bp_sgl_fused_qknorm_rope` flag (VERDICT docstring)
  + `cand_fused` branch in `forward_prefill_batched`. Default-off, oracle & fp8
  untouched.
- `scratch/qknorm_rope_jit_probe.py`, `scratch/qknorm_rope_jit_vs_tip.py`,
  `scratch/prelude_ab.py` — precision + prelude-cost evidence.
- `recipes/header-jit-source-fusion.md` — fixed pre-existing invalid verdict enum
  (`WIN (method)` → `WIN`) so smoke's recipe-schema check passes.
