# TASK: B200→5070 migrate wave — inventory (P0)

> **CLOSED (2026-07-22).** Archive `runs/qwen35-2b-rtx5070-b200-migrate-inventory/`. See RESULT DISPATCH.
>

> Parent: [`docs/B200-TO-5070-TRANSFER.md`](../docs/B200-TO-5070-TRANSFER.md).
> After pull of B200 DeepGEMM/SGL/explore-8 wins, **do not** blindly port
> SM100 DeepGEMM paths. This arm is **measurement + compile probe only** —
> produces a GO / GO-with-env / STOP table that gates the sibling migrate tasks.

## 1. Target (fixed)
- Model: Qwen/Qwen3.5-2B · HW: RTX 5070 Laptop 8GB WSL2 · `conda ane` ·
  `flock /tmp/ane-rtx5070-gpu.lock` · gate: `python -m omoe.gate_qwen35`
- Primary WIN (survey):
  1. Tip smoke + `gate_qwen35 128` on merged main.
  2. Import/compile matrix for: `deep_gemm`, `sglang.jit_kernel`, vendored
     `omoe/backends/sgl_fused_qknorm_rope_store.py`,
     `omoe/backends/fused_add_rmsnorm_quant.py`, `omoe/backends/dg_swiglu.py`,
     existing `ANE_QWEN35_PREFILL_*` / decode fp8 env paths.
  3. For each row in the transfer doc §table: **GO / GO-with-env / N/A-STOP**
     with one evidence sentence (import error, arch assert, or microbench).
  4. Ranked DISPATCH order for sibling tasks (may demote DeepGEMM arms).
- Out of scope: engine performance WINs; wiring ports into `model_qwen35.py`.

## 2. Ground rules
- Prefer read-only probes + tiny microbenches; no default-on flips.
- If SGLang missing in `ane`, document unblock path (`scripts/use_anchors.sh`
  or a second conda env) — do not fake GO.
- Cite B200 ledger + explore-8 SYNTHESIS for “why this matter on B200”.

## 3. Loop
1. Baseline gate + note tip gen/PP if cheap.
2. Fill transfer matrix evidence column → RESULT.md.
3. Commit, `TASK-DONE qwen35-2b-rtx5070-b200-migrate-inventory`.

## 4. Done
Orchestrator spawns only GO / GO-with-env P1 arms next.
