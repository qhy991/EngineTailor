# TASK: Source-level dense gate_up SwiGLU epilogue (DeepGEMM / FlashInfer) — Qwen3-4B / B200

> **Authorized: edit DeepGEMM and/or FlashInfer source.** This reopens
> `runs/qwen3-4b-b200-gemm-epilogue-probe/RESULT.md` (**PROBE-STOP**: no *installed*
> dense API). Prior omoe wins were kernel *composition*; this campaign must change
> library CUDA/JIT/CuTeDSL (or a local fork wired into omoe) so gate_up no longer
> materializes `[gate|up]` then launches a separate `silu_and_mul`.

## 1. Target (fixed)

- Model: Qwen3-4B tip `main`. Hardware: 1× B200 +
  `flock /tmp/ane-b200-gpu-$N.lock` (prefer idle GPU).
- Env: `conda activate sglang`,
  `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`,
  `TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp`.
- Primary wall: **bf16** batched prefill **B16×512** (current tip ~53–54 ms vs
  SGLang ~49 ms). Secondary: **fp8** B16×512 (tip ~39.6 ≈ SGLang — only claim a
  win if clearly ahead **and** gate-green).
- Shape of the hot op: gate_up `M=8192`, `K=2560`, `N_out=9728` after SwiGLU
  (`intermediate=9728`, pre-act `N=19456`).

### Acceptance (WIN)

Claim WIN only if **all** hold:

1. Same-session median wall **bf16 B16×512 ≤ 50.0 ms** (stretch ≤49.0), **or**
   fp8 B16×512 ≤ 38.0 ms with a documented ≥1.5 ms drop vs tip default fp8.
2. Candidate is behind an env flag (e.g. `ANE_BP_SRC_SWIGLU=1` /
   `ANE_BP_DG_SWIGLU=1`); default path unchanged until you prove gate-green and
   then may default-on only with numbers.
3. `python -m omoe.smoke` PASS after every edit.
4. `python -m omoe.gate 128` PASS on bf16 default; if candidate touches fp8,
   `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` PASS (standard ≥98%).
5. RESULT names the **source files edited** (DeepGEMM `.cuh` / FlashInfer
   CuTeDSL / FI `activation.cuh` / JIT) and shows microbench:
   fused gate_up→h vs `torch/cublas gate_up + flashinfer silu_and_mul`.

STOP is valid if no source path clears the wall bar; document what blocked
(layout, JIT, MFU regression, numerics).

## 2. Why source (not composition)

- Tip profile (`runs/profile/qwen3-4b-b200/tip-20260718/BOTTLENECK-REPORT.md`):
  bf16 GEMM already ~peak; residual includes **silu ~4.6 ms**. Fusing SwiGLU into
  the GEMM epilogue (write only `intermediate`) is the beyond-parity lever.
- Probe inventory: DeepGEMM dense has only `EpilogueIdentity` /
  `EpilogueHeadSplits`; SwiGLU lives in **mega_moe**. FlashInfer has standalone
  `silu_and_mul` + MoE CuTeDSL
  `blockscaled_*_gemm_swiglu_fusion` (NVFP4, interleaved N, gran=64), not a
  dense Qwen3 bf16/fp8 API.
- KernelWiki: `kernel-gated-dual-gemm` (TMEM dual accumulators / interleaved
  epilogue). Technique reference — not a drop-in.

## 3. Allowed edit surfaces (pick ≥1)

Worktrees may patch:

| Surface | Path hints | Intent |
|---|---|---|
| **DeepGEMM fork** | `<home>` overlays / `deep_gemm/include/deep_gemm/{epilogue,impls}` | Dense `*_gemm_*_swiglu` (interleaved or dual-accum); reuse mega_moe SwiGLU math |
| **Installed DeepGEMM** | `site-packages/deep_gemm/...` via GLM52 overlay | Same; keep reversible (provenance.json / overlay hash) |
| **FlashInfer CuTeDSL** | `flashinfer/fused_moe/cute_dsl/blackwell/blockscaled_*_swiglu_fusion.py` | Strip gather / NVFP4-only; dense bf16 or fp8 contiguous 1-expert path for Qwen3 shapes |
| **FlashInfer activation** | `flashinfer/data/include/flashinfer/activation.cuh` + `jit/activation.py` | Only if GEMM epilogue slips: fuse `silu_and_mul`+rowwise fp8 quant in C++ (fp8 board); for bf16, prefer faster act kernel only with measured e2e win |

Do **not** call a Triton-only helper in `omoe/backends/` a source WIN unless it is a
thin wrapper around the patched library kernel.

## 4. Ground rules

- Work only in this worktree. Never edit oracle `forward` / `_attn` /
  `_cos_sin` / `linear` semantics or gate judges.
- REUSE FIRST inside the libraries: mega_moe SwiGLU, FI CuTeDSL swiglu fusion,
  CUTLASS EFC activation example under FI's cutlass tree — then **extend source**.
- Interleaved weight layout is expected (FI gran=64 / DeepGEMM mega gran-8).
  Offline permute `gate_up_w` once in `__init__` behind the env flag.
- Keep variants with VERDICT. Smoke after every edit.
- Dual scoreboard in RESULT: microbench + e2e wall; bf16 and fp8 if both tried.

## 5. Loop

1. MEMORY: EXPERIENCE lines for `gemm-epilogue-probe`, `fp8-epilogue-numerics`,
   `fused-gated-mlp`; recipes `projection-weight-fusion`.
2. EVIDENCE: same-session tip wall B16×512 bf16 (+ fp8); microbench baseline
   A=`gate_up`, B=`gate_up+silu`.
3. HYPOTHESIS: name which source surface and layout (interleave vs dual GEMM).
4. TRY: implement → microbench → opt-in wire in `forward_prefill_batched` →
   smoke → gate → wall.
5. JUDGE: WIN / PARTIAL (opt-in only) / STOP + reopen condition.

## 6. Report

- `RESULT.md` + commit on `task/<slug>`.
- Print `TASK-DONE qwen3-4b-b200-deepgemm-fi-swiglu-epilogue`.
