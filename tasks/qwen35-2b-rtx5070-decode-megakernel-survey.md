# TASK: Decode megakernel survey + go/no-go — Qwen3.5-2B / RTX 5070

> After GEMM opt-ins (compose / FlashInfer, default-off), Board B is still ~4–6%
> behind SGLang fp8 and corrected profile shows **bf16 body GEMV ≈85%** of
> GPU-busy. This arm does **not** ship a megakernel. It produces the ledger that
> decides whether MLP-block / single-layer / persistent-GEMV arms are worth
> writing — and kills "fuse more launches under CUDA Graph" fantasies early.

## 1. Target (fixed)
- Model: Qwen/Qwen3.5-2B on **current `main`** (tip ≥ `705b2d9` GEMM opt-ins).
- Hardware: 1× RTX 5070 Laptop 8GB WSL2. **Exclusive GPU:**
  `flock /tmp/ane-rtx5070-gpu.lock -c '…'` for every GPU command.
- Env: `conda activate ane`, `CUDA_HOME=/usr/local/cuda`,
  `OLLAMA_HOST=127.0.0.1:11434`. Keep `nvidia-cutlass-dsl==4.5.3`.
  Acceptance: `python -m omoe.gate_qwen35` (not `omoe.gate`).
- Primary WIN (measurement WIN — either is success):
  1. A written **go/no-go ledger** with numbers: per-bucket GPU-busy @4k (and
     @8k if VRAM allows), kernels/token, fuseable clusters ≥~3% wall, reusable
     library primitives that match hybrid GDN+full layers, and a ranked next-arm
     recommendation (`mlp` / `layer` / `persistent-gemv` / STOP-all).
  2. Or STOP with proof that remaining non-GEMM under graph is &lt;3% and no
     library primitive can touch GEMV residency — then recommend persistent
     GEMV or bitwidth only.
- Out of scope: shipping engine changes beyond temporary profile hooks; editing
  oracle `forward` / `_full_attn` / `_gdn`; whole-model cooperative MegaQwen
  grid; claiming vs Ollama F16 as absolute (Board B = SGLang fp8).

## 2. Why this exists (read before coding)
- Profile: `runs/profile/qwen35-2b-rtx5070-postdot-main/REPORT.md` —
  gemm/fp8 **84.7%**, elementwise 7.9%, gdn 3.1%, attn 2.1%, repair 1.2%.
- B200 lesson (MUST hold as prior): `recipes/qk-norm-rope-fusion-under-graph`
  + `runs/qwen3-4b-b200-layer-megakernel/` — **−368 launches/token → ~1.01×**
  under CUDA Graph when GEMM dominates. Do not rediscover that.
- `recipes/residual-add-norm-fusion`: launch cuts are SUB-LINEAR under graph.
- Hybrid stack: `layer_types` mixes `linear_attention` (GDN) and
  `full_attention` — a single "transformer block" megakernel is two shapes.
- Theoretical ceiling if non-GEMM→0: ~1/(1−0.15)≈**1.18×**; under graph expect
  far less unless the fuse **removes HBM traffic that GEMV currently pays**.

## 3. Ground rules
- Work only in this worktree.
- REUSE: `scratch/profile_qwen35_decode_lmhead.py` (fixed buckets:
  `enable_3x` → `gemm/fp8`), `python -m omoe.count_launches` if it runs on
  Qwen35 (else mini-graph Kineto), `scratch/roofline_decode.py` patterns.
- Unload Ollama before GPU work. If @8k thrash (`make_resident -12`), prefer
  @4k + note.
- Defaults stay off for compose/FlashInfer unless measuring that exact config;
  record env in every log.

## 4. Loop (do in order)
1. flock → `python -m omoe.smoke` → `gate_qwen35 128` tip control (record ms/tok).
2. Corrected bucket profile @4k on **default** graph path; optional second
   profile with compose-even + cudnn-tail **only** if cheap — note which config.
3. `count_launches` (or equivalent) kernels/token; list top 20 leaf kernels.
4. Per layer-kind sketch (GDN vs full): ordered op list in
   `_gdn_static` / `_full_attn_static` / `_mlp_static` / residual+norm — mark
   which are already fused (flash-decode, fused GDN recurrent, gemma_rmsnorm_fast).
5. **Reuse inventory** (import-or-skip, no greenfield): FlashInfer
   `silu_and_mul` / `fused_add_rmsnorm` (gemma?), SGL fused qk-norm-rope,
   Cutlass/Torch epilogue fusion, any sm_120 persistent GEMV. Table:
   available? shape match? graph-capturable?
6. Rank fuse clusters by **estimated wall share they can actually remove**
   (not launch count). Explicitly separate:
   - (A) epilogue-only under graph
   - (B) multi-GEMM activation residency (MLP block)
   - (C) custom/persistent M=1 GEMV
7. Write go/no-go for sibling tasks:
   - `decode-megakernel-mlp`
   - `decode-megakernel-layer`
   - (optional later) persistent-GEMV

## 5. Done
`RESULT.md` with tables + recommendation, commit, print
`TASK-DONE qwen35-2b-rtx5070-decode-megakernel-survey`.
Draft recipe only if a transferable mechanism appears (e.g. "under graph,
epilogue fuse ≤X% on hybrid decode").
