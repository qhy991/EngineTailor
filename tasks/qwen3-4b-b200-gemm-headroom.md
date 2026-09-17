# TASK: Qwen3-4B / B200 decode — close GEMM GPU-busy headroom

## 1. Target (fixed; do not change)
- Model:     Qwen/Qwen3-4B (bf16)
             `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Hardware:  1x NVIDIA B200
- Env:       conda `sglang` (torch 2.11.0+cu130) — do NOT install vLLM; do NOT
             require a separate `ane` env for this task
- Workload:  single-stream chat, batch=1; DECODE LATENCY dominates
- Success metric: graph-path decode ms/token (gate median of 5 @128)
- Baseline (MEASURED 2026-07-14, this box): **2.79 ms/tok**, top-1 128/128=100%
  (see `runs/profile/qwen3-4b-b200/baseline-cu130/SUMMARY.md`)
- Goal:      ship **≥1.15×** vs 2.79 ms/tok (≤2.43 ms/tok), OR a written
             roofline argument each large GEMM role is within ~1.2× of its
             memory roof on this box (stop with evidence)
- Out of scope: vLLM; attention-kernel swaps (already REJECTED on B200);
             host-sync / in-graph argmax (MEASURED: only 0.068 ms/tok = 2.5%)

## 2. Why this target (from profiling — do not re-argue)

- Bare `graph.replay()` = 2.659 ms/tok; full `step()` = 2.727 → remaining gap is
  **on-device**, not host.
- `profile_ops` decode GPU-busy: **mlp.gate_up 25% + mlp.down 16% + o_proj 10% +
  qkv_proj 9% ≈ 60%**. lm_head already ~at roof. attn.core's "91× headroom" is
  the ideal KV-byte floor at short context — e2e attention swaps previously
  moved the metric by ~0% (EXPERIENCE 2026-07-12).
- Roofline floor still ~1.1–1.6 ms/tok; this cycle attacks the GEMM slice only.

## 3. Ground rules
- Work ONLY in the task worktree. Oracle `Qwen3.forward` / judges are sacred.
- REUSE FIRST: sgl-kernel / FlashInfer GEMM / torchao / CuTe / existing
  `omoe/backends/gemm.py` before writing a kernel. Custom code needs a
  measured gap.
- Acceptance: `ANE_MODEL_DIR=... python -m omoe.gate 128` → **GATE PASS**
  (top-1 ≥98%). Op-level `report()` is a filter only.
- Keep variants with VERDICT docstrings; never delete rejects.

## 4. Judges
```bash
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
conda activate sglang
cd <worktree>
python -m omoe.smoke
python -m omoe.gate 128              # re-record baseline first
python -m omoe.gate --negative-control
# after a change:
python -m omoe.gate 128             # must GATE PASS + cite ms/tok
```

## 5. Option space (cheapest → hardest)
1. Survey importable GEMM paths already in this env (`sgl_kernel`, flashinfer
   GEMM/nvfp4, `torch._int_mm` / scaled MM, any CuTe-DSL already installed).
2. Microbench M=1 decode GEMV on real Qwen3-4B shapes (gate_up, down, qkv, o_proj,
   lm_head) BEFORE wiring — reject anything slower than cuBLAS bf16 on M=1.
3. Wire ONE winning backend behind `ANE_GEMM_BACKEND=...` on the **graph path
   only**; leave oracle `forward` untouched.
4. If no importable kernel beats cuBLAS at M=1: write the roofline stop argument
   (B300 quant cycle already found this once — re-verify on **this** sm_100 box;
   do not copy the reject without measuring).

## 6. Report → RESULT.md
- Baseline 2.79 + post numbers; each candidate with gate top-1 % / PASS-FAIL
- Winner or stop-with-roofline; files touched
- Paste gate environment manifest
- Cost: wall, candidates, gate runs
- Recipes consulted / drafted

## 7. Finish
Commit on the branch; write RESULT.md; print:
`TASK-DONE qwen3-4b-b200-gemm-headroom`

## 8. Environment notes
- Weights: `/mnt/OS-oKqEXySb/models/Qwen3-4B` via `ANE_MODEL_DIR`
- TMPDIR tip: `/mnt/OS-oKqEXySb<repo>/tmp`
- Profiling snapshot: `runs/profile/qwen3-4b-b200/baseline-cu130/`
