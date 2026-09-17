# TASK: fp8 act-quant fusion into norm / GEMM epilogue — Qwen3-4B / B200

> The fp8 B16×512 cell's ONLY open non-GEMM class is **fp8 quant** (scoreboard
> `runs/qwen3-4b-b200-fp8-tip-scoreboard/RESULT.md` §6: quant class ~5.49 ms of
> 39.06; per_token_quant ~1.85 + swiglu_quant ~3.64). Everything else
> (attn/norm/rope) is STOP'd. Goal: remove standalone act-quant launches by
> fusing quant into the producer (norm) or consumer (GEMM prologue/epilogue).
>
> ⚠️ PREMISE REFRESH REQUIRED: that profile predates the DeepGEMM default-on
> merge (`28616bb`). On current tip the batched fp8 act quant is
> `sglang_per_token_group_quant_fp8` (group-128, UE8M0, TMA-aligned — see
> `omoe/backends/fp8_gemm.py` `_dg_quantize_act`), NOT `sgl_per_token_quant_fp8`.
> Step 1 is a fresh fp8 B16×512 kernel profile on tip; fuse only kernels the
> fresh profile names at ≥0.5 ms.

## 1. Target (fixed)
- Base: `origin/main` ≥ `a27513d`. One exclusive B200 under
  `flock /tmp/ane-b200-gpu-$N.lock`; verify idle via
  `nvidia-smi --query-compute-apps` before every wall A/B.
- Env: `conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`,
  `TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp`.
- Primary wall: **fp8 B16×512** (`ANE_PREFILL_GEMM=fp8`, DeepGEMM default-on;
  tip reference ~33.7 ms). Secondary: fp8 B16×128 / B64×128 no >3% regress;
  bf16 default untouched.

### Acceptance (WIN) — all required
1. Same-session median (≥5×, interleaved A/B, idle GPU):
   **fp8 B16×512 improves ≥0.8 ms** vs tip default (stretch: ≤32.5 ms absolute).
2. `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` **PASS** (standard ≥98%;
   report stage-1 + stage-4; run twice if stage-4 lands exactly at 98.0%).
3. bf16 default gate PASS; negative control convicts.
4. Candidate env-gated with kill switch; default-on only with numbers + gate.
5. RESULT maps each fused kernel to fresh-profile ms before/after, and names
   the source files edited (SGL JIT `.cuh` / vendored DeepGEMM / Triton).

STOP is valid with a closed ledger if: fresh profile shows the quant class has
already shrunk below ~1.5 ms under DeepGEMM group-quant, or every fusion seam
loses to the `_C` kernels (like the STOP'd standalone Triton twin — see §3).

## 2. Candidate ladder (fuse, don't swap)
Fresh profile decides; expected seams, cheapest first:

1. **norm → quant fold (ceiling ~1.2 ms on the old profile).** The qkv-input
   and gate_up-input act quants read the output of FI `fused_add_rmsnorm`.
   Fuse into ONE kernel that writes BOTH the bf16 normed tensor (needed by
   residual/attn path) AND the fp8+scale pair. Two source surfaces:
   - vendor the SGL JIT norm header (proven `qknorm_rope_store` pattern:
     `omoe/kernels/qknorm_rope_store/`, `load_jit` over absolute-path `.cuh`)
     and add a group-128 UE8M0 quant epilogue emitting DeepGEMM's scale layout
     (mirror `sglang_per_token_group_quant_fp8`'s `column_major/tma_aligned/
     ue8m0` contract exactly);
   - or extend the FI norm via a Triton twin ONLY if microbench proves the
     fused twin ≥ the two-kernel `_C` chain (the standalone Triton quant twin
     was 1.5× SLOWER — fusion must recover that).
   ⚠️ numerics: qk-norm under fp8 is edge-fragile (98% floor). The fused kernel
   must be bit-consistent with the current FI norm output (dual-check maxabs
   AND gate) — do not swap norm semantics while fusing (that path is STOP'd,
   `docs/fp8-sgl-flashinfer-numerics.md`).
2. **o_proj-input quant** has NO norm producer (reads attn output). Only fold
   if a cheap consumer seam exists (e.g. DeepGEMM prologue); otherwise skip.
3. **quant → DeepGEMM prologue (harder).** Fold group-128 quant into the
   DeepGEMM mainloop's A-load path. Prior evidence: the launcher lives in
   compiled `_C.so` (B26 blocker) — only attempt via the vendored-header JIT
   surface if a hook exists WITHOUT a host rebuild; otherwise document and skip.
4. **swiglu_quant deepening**: already one fused kernel
   (`fuse_silu_and_mul=True` group quant). Only touch if the fresh profile
   shows it ≥2 ms AND a gate_up-GEMM-epilogue seam exists (DeepGEMM SwiGLU
   epilogue exists for bf16 — `omoe/backends/dg_swiglu.py`; an fp8 twin that
   emits fp8+scale directly from the epilogue is the stretch candidate).

## 3. Hard STOP list (do not retry)
- Standalone source-visible quant twin as a *swap* (measured 1.5× slower —
  `runs/qwen3-4b-b200-sglang-fp8-tail-port/RESULT.md` candidate #1).
- SGL qknorm `MODE=full` under fp8; attn fp8-out; down→RMS TMEM fold;
  FA4 latency bars @T512; decode fp8.
- DeepGEMM `_C.so` host rebuild (out of budget — B26 evidence).

## 4. Ground rules
- Never edit oracle `forward` / `_attn` / `_cos_sin` / `linear` semantics or
  gate judges. Keep every variant with VERDICT. Smoke after every edit.
- Dual scoreboard in RESULT: microbench (kernel-level, CUDA events) + e2e wall.
- The 98% gate is the sole correctness authority; maxabs is only a filter.
- Budget ≤6h wall.

## 5. Done
`runs/qwen3-4b-b200-fp8-quant-fuse/RESULT.md` + EXPERIENCE line, commit,
print `TASK-DONE qwen3-4b-b200-fp8-quant-fuse`.
