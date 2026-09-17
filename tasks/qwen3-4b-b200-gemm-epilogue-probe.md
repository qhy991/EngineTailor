# TASK: GEMM+SwiGLU epilogue feasibility probe (bf16 + fp8) — Qwen3-4B / B200

> **Probe only — not a merge campaign.** Goal: decide whether a
> beyond-SGLang **GEMM epilogue megakernel** is viable on this box.
> SGLang has no megakernel; this track is for **beating** the fair/best-of
> anchors after (or beside) the parity shopping list — not for closing the
> 6.8 ms kernel-choice gap (that is `bf16-nongemm-megakernel`).

## 1. Target (fixed)
- Model: Qwen3-4B, origin/main tip. Hardware: 1× B200 +
  `flock /tmp/ane-b200-gpu-$N.lock` (prefer GPU 2 or 3).
- Env: `conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.
- Shape under test (primary): **batched prefill gate_up** at
  `M=B*T=8192` (B16×512), `K=hidden`, `N=2*intermediate` — the hot SwiGLU
  producer. Secondary: same shape at B16×128 (`M=2048`) for scaling check.
- **Feasibility PASS** (any one board is enough to recommend a follow-up
  implementation task):
  1. **bf16**: a reused or lightly adapted sm100 GEMM that can attach a
     SwiGLU (silu*up) epilogue, with GEMM body ≥ **0.95×** the wall of the
     current default gate_up path (nvjet / torch mm — measure same-session),
     OR full fused gate_up→h end-to-end ≥ **1.05×** vs
     `gate_up GEMM + flashinfer/sgl silu_and_mul` two-kernel baseline; OR
  2. **fp8**: same for the fp8 gate_up + (optional) act-quant epilogue vs
     current `ANE_PREFILL_GEMM=fp8` two/three-kernel path, same bars.
- **Feasibility FAIL / STOP**: no installed stack reaches 0.95× GEMM body, or
  epilogue fusion regresses end-to-end, or gate-class numerics look hopeless
  (document why). Still write RESULT with numbers.
- Out of scope: wiring into `forward_prefill_batched` as default; full-model
  gate acceptance as a WIN claim; rewriting attention; multi-GPU; chasing
  SGLang parity via elementwise swaps (owned by the other worker).

## 2. Ground rules
- Work only in this worktree. Never edit oracle `forward` / `_attn` / judges.
- REUSE FIRST: CUTLASS / DeepGEMM / torch `_scaled_mm` epilogue hooks /
  sgl-kernel / FlashInfer — **inventory what is importable**, then microbench.
  Custom Triton/CUDA only if reuse cannot express SwiGLU epilogue and you need
  a **minimal** probe kernel (keep <200 LOC, env-gated).
- Do **not** change default engine paths. Any helper stays behind
  `ANE_PROBE_GEMM_EPILOGUE=1` or a scratch script.
- Smoke after any `omoe/` touch. Full `omoe.gate` is **optional** for this
  probe; if you touch model.py, run gate before claiming numerics OK.
- Dual scoreboard: report bf16 and fp8 probes separately.

## 3. Loop
1. Inventory: which libraries on this box can do sm100 bf16/fp8 GEMM with
   custom epilogue (SwiGLU or bias+activation)? Cite import paths / errors.
2. Microbench same-session:
   - baseline A: current gate_up matmul only
   - baseline B: gate_up + silu_and_mul (and fp8 quant if on fp8 board)
   - candidate C: fused or epilogue-capable path
3. Record ms, approx TFLOP/s or % of measured peak if easy, maxabs vs baseline
   activations on a fixed random input.
4. Verdict: **PROBE-GO** (draft a follow-up implementation TASK.md) or
   **PROBE-STOP** (what would reopen: e.g. newer DeepGEMM, different epilogue
   API, M-tile change).

## 4. Report (`RESULT.md`)
- Inventory table (library | importable | epilogue support | notes).
- Same-session numbers for A/B/C on bf16 and fp8 at M=8192 (and M=2048).
- PROBE-GO or PROBE-STOP + recommended next slug (or none).
- Cost: wall time, GPU id, candidates.
- Commit scratch/helpers + RESULT; print
  `TASK-DONE qwen3-4b-b200-gemm-epilogue-probe`.

## 5. Environment
- Prefer exclusive GPU via flock. Tip profile context:
  `runs/profile/qwen3-4b-b200/tip-20260718/BOTTLENECK-REPORT.md`.
- Prior related STOP: `runs/qwen3-4b-b200-fp8-gemm-backend/RESULT.md` (backend
  swap without epilogue — different question).
