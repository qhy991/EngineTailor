# TASK: Optimize Qwen/Qwen3.5-2B on 1x RTX 5070 Laptop for decode ceiling (transplant-first)

ASSISTED edge cell under EXPERIMENT.md §5b A3 — human-agent teaming on
`(Qwen3.5-2B, RTX 5070)`. No H1 autonomy claim. Keep the method open; pin the
target hard. **Reuse recipes + EXPERIENCE before inventing.**

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3.5-2B (bf16, HF cache on this laptop)
- Hardware:  1x NVIDIA GeForce RTX 5070 Laptop GPU 8GB (WSL2), sm_120, CUDA via
             conda env `ane`
- Workload:  batch=1 chat; **decode gen_tps @ depth 4096 and 8192** dominates
             (ollama-std timers, n_gen=128). Prefill is secondary unless a
             decode candidate exhausts.
- Success metric:  graph-path `gen_tps` median via
             `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both`
             (same-session head-to-head vs `qwen3.5:2b-bf16`). Also record
             `python -m omoe.gate_qwen35 128` graph decode ms/tok (median of 5).
- Goal:      Move decode toward / past the measured bf16 weight-bandwidth ceiling
             (~86.5 t/s @ 325.6 GB/s HBM, 3.76 GB weights/token — see
             EXPERIENCE in-graph-argmax line), **OR** ship a clear ≥1.05× on
             gen@4k **and** gen@8k vs the current main baseline
             (**71.6 / 68.6 t/s**), **OR** a written roofline/accuracy argument
             that the remaining gap is closed or not worth another cycle.
             Prefer transplant of proven mechanisms over greenfield kernels.
- Out of scope: other models; training; changing oracle `forward` / `_full_attn`
             / `_gdn` semantics; re-trying EXPERIENCE losers on this target
             (single-pass flash-decode; `gemma_fused_add_rmsnorm`; enable_gqa
             SDPA swap; full-buffer flash without split-K). Do **not** reopen
             host-sync (in-graph argmax already merged).

## 2. Ground rules (non-negotiable)
- Work ONLY in this worktree. Never change the reference oracle
  (`Qwen35.forward`, `_full_attn`, `_gdn`, eager path) or the judges
  (`gate_qwen35`, `bench_ollama_std` timing semantics). Optimize the **graph**
  path only (`forward_static` / `_full_attn_static` / `_gdn_static` /
  `GraphDecoderQwen35`).
- REUSE BEFORE YOU BUILD. Consult `recipes/INDEX.md` and `EXPERIENCE.md`
  (qwen3.5-2b/rtx5070 + qwen3-4b quant/prefill lines). Cite recipe ids in
  RESULT.md and say whether each held on this hybrid GDN target.
- Acceptance: `python -m omoe.gate_qwen35 128` → **GATE PASS** (top-1 ≥98%,
  Paris probe). Also run `python -m omoe.gate_qwen35 128 --negative-control`
  (must convict). For any **lossy** change (quant), ALSO gate@256 + a second
  probe prompt (CALIBRATION suspicious-win rule). Never use `--strict` for
  quant. Faster-but-wrong = FAILED task.
- Smoke: `python -m omoe.smoke` before/after every edit — must PASS.
- Keep every candidate as a named variant / VERDICT note; never delete losers.

## 3. Infrastructure you must use (the judges)
- Structural floor:     `python -m omoe.smoke`
- ACCEPTANCE GATE:      `python -m omoe.gate_qwen35 128` (+ negative-control)
- Head-to-head metric:  `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --note <slug>`
                        (confirm ollama `placement=gpu`; peer is `qwen3.5:2b-bf16`)
- Roofline / profile:   reuse `scratch/roofline_decode.py` patterns or Kineto on
                        `forward_static`; time ops under mini CUDA-graph replay
                        (do NOT trust eager per-op wall for KV-length costs —
                        EXPERIENCE lesson).
- FIRST record main baseline: gate_qwen35 + bench_ollama_std numbers above
  before any change.

## 4. The loop (repeat per candidate)
1. Reuse: wire ONE transplanted or library-backed candidate.
2. Measure: gate timing + ollama-std gen@4k/8k vs baseline.
3. Verify: GATE PASS (+ quant protocol if lossy).
4. Keep or discard — log numbers either way.
5. Stop when goal hit OR written ceiling/accuracy stop.

## 5. Option space (reuse-first menu — cheapest → hardest)

**Read these EXPERIENCE anti-patterns first (do not re-learn the hard way):**
- B300 `qwen3-4b-b300-quant-gemm`: full-model int8 W8A16 at decode M=1 was
  **slower** (2.61→3.16) — cuBLAS bf16 GEMV already near HBM; only large roles
  (e.g. lm_head) sometimes won in isolation. Expect the same trap on 5070.
- This target: single-pass flash-decode REJECTED; fused gemma add+norm GATE FAIL.

Try in order; skip if import/hardware missing (note and move on):

1. **Selective weight-only quant on the truly BW-bound roles** (transplant of
   the B300 *lesson*, not the failed full-model scheme): int8 or fp8 W8A16 on
   **MLP gate_up/down + lm_head only** (EXPERIENCE: ~75% of bytes/token), keep
   attention/GDN projections bf16. Prefer torchao / FlashInfer / cuBLASLt /
   existing `omoe/backends/fp8_gemm.py` patterns adapted to **decode GEMV** —
   measure; if e2e regresses like B300, REJECT with numbers and stop that line.
2. **Tiny-kernel tail collapse (graph path only)** — only if a fresh profile
   shows a named bucket ≥~5% of GPU-busy: rope/gating/reshape/split/cat on
   GDN or attn static path. Reuse flashinfer / Triton / sgl_kernel; no megakernel
   moonshots. Diminishing returns expected — one clean candidate max unless a
   clear win.
3. **Prefill transplant (secondary)** — if decode candidates are exhausted or
   rejected: port B200 PP mechanisms that are model-agnostic enough for the
   hybrid stack — last-token lm_head slice, `flashinfer.activation.silu_and_mul`
   (or equivalent) for SwiGLU, contiguous split-QKV where norms need contiguous
   inputs, optionally `prefill-bucket-graph-capture`. Metric for this branch:
   ollama-std **prompt_tps** @4k/8k; decode must not regress. Recipes:
   `projection-weight-fusion`, `prefill-bucket-graph-capture`, EXPERIENCE
   `prefill-PP@4k8k` / `pp-absolute-fp8` (fp8 prefill only if `_scaled_mm` works
   on this sm_120 box — A/B; short-T may regress).

Do **not** start with a greenfield full-engine rewrite.

## 6. Report (write to RESULT.md)
- Target metric + measured `main` baseline (gate + ollama-std 4k/8k).
- Recipes consulted: id → held / did not hold on this hybrid target.
- Each candidate: implementation, gate top-1 (+@256 if quant), before→after
  gen_tps / ms/tok — INCLUDE rejects (especially if they reconfirm B300).
- Winner or STOP: files touched, final numbers, speedup vs baseline and vs ollama.
- Roofline note: weight-bytes floor vs achieved; more headroom or stop?
- Gate environment manifest pasted.
- Cost: wall-clock (`.task-started` → now, UTC), candidates, gate runs.
- Measured numbers only. No estimates.

## 7. Finish (completion protocol — the orchestrator polls for this)
When done (metric hit or stop written):
1. Commit your changes on this branch.
2. Write the full report from section 6 to `RESULT.md` in this directory.
3. Print, on its own line:  `TASK-DONE qwen35-2b-rtx5070-ceiling`

## 8. Environment
- RTX 5070 Laptop 8GB, WSL2, CUDA on.
- `source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane`
- Weights: HF hub `Qwen/Qwen3.5-2B` (already cached). Ollama peer:
  `qwen3.5:2b-bf16` on `OLLAMA_HOST=127.0.0.1:11434` (GPU install).
- Package is `omoe`. Run from this worktree root. Model load ~1–3 min — FOREGROUND.
- This is NOT the B200 box — ignore any B200 `ANE_MODEL_DIR` hints in spawn
  templates; use the local `ane` env and HF cache above.
