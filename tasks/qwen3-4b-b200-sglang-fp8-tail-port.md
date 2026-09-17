# TASK: fp8 non-GEMM / quant tail close — Qwen3-4B / B200

> Refresh of the old `sglang-fp8-tail-port` idea for tip ≥ `acb5922`.
> Premise flip vs 2026-07-17: omoe fp8 is already ~39.3 ms (was 44.6). The
> remaining gap vs same-day SGLang fp8 (if any) is **not** “port the bf16
> qknorm full fuse” — that stays STOP under FI residual + fp8 numerics
> (`docs/fp8-sgl-flashinfer-numerics.md`). Attack only residual kernels the
> **fp8 tip scoreboard** names (≥0.5 ms each).

## 1. Target
- Tip `origin/main` ≥ `acb5922`. Idle B200 + flock; conda `sglang`;
  `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.
- Primary: fp8 B16×512. Secondary: B16×128, B64×128 no >3% regress.
- Prefer landing **after or alongside** `fp8-tip-scoreboard` so ceilings are
  tip-fresh. If that RESULT is missing, run a minimal fp8 B16×512 profile
  yourself before coding.

### Acceptance (WIN) — all required
1. Same-session median **fp8 B16×512 ≤ 38.0 ms** **or** ≥1.2 ms faster than
   tip fp8 **and** ≥2% ahead of same-day SGLang fp8.
2. Change is source-visible where possible (SGL JIT headers / DeepGEMM /
   vendored `.cuh`), env-gated, kill-switchable.
3. `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` PASS; bf16 default PASS.
4. RESULT maps each edited kernel to profile ms before/after.

STOP if gap to SGL is already ≤1% (declare PARITY / SCOREBOARD-CLOSE) or if
the only remaining kernels are STOP'd fusions without a precondition flip.

## 2. Allowed candidates (pick from tip profile — do not invent)
Likely leftovers (confirm on tip):
1. **Source-visible act quant** — vendor/wrap SGL JIT
   `per_token_group_quant_*` / `sgl_per_token_quant_fp8` headers if the black-box
   `_C` path still shows ≥1 ms and a JIT twin is faster or equally fast +
   inspectable (library-source-fusion policy).
2. **fp8 rope_store deepen** — already default under fp8; only deepen if
   microbench shows headroom vs stock JIT without touching `MODE=full` qknorm.
3. **FA4 long-T only** — T≥2048 where attn share grows; **not** a re-open of
   the T=512 latency WIN bars (already STOP / MERGED-DEFAULT for visibility).
4. **Compose with DeepGEMM fp8** if the sibling `deepgemm-fp8-prefill` lands a
   green backend — do not duplicate that GEMM work here.

## 3. Hard STOP (do not retry)
- `ANE_BP_SGL_MODE=full` / SGL qknorm under fp8 without residual-stack flip.
- attn→fp8-out, attn→oproj, down-proj→RMS TMEM fold, merged-QKV cluster pin,
  CuteDSL TGV bf16, decode `ANE_DECODE_GEMM=fp8`.

## 4. Rules / budget
- Dual-scoreboard hygiene. No oracle edits.
- Budget ≤4h. If scoreboard shows parity, write RESULT with PARITY verdict
  and stop — that is success for this task class.

## 5. Done
`runs/qwen3-4b-b200-sglang-fp8-tail-port/RESULT.md`, EXPERIENCE,
`TASK-DONE qwen3-4b-b200-sglang-fp8-tail-port`.
