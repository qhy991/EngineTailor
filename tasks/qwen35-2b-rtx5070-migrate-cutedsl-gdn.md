# TASK: Probe SGLang CuteDSL GDN vs FlashInfer GDN — Qwen3.5-2B / RTX 5070

> **CLOSED-STOP-PARTIAL (2026-07-22).** Runs on sm_120; e2e ceiling <1.03× (GDN ~1.7%). Archive `runs/qwen35-2b-rtx5070-migrate-cutedsl-gdn/`.
>

> **Discovered in** `b200-migrate-inventory`: `ane-anchors` ships
> `sglang.jit_kernel.cutedsl_gdn`. Qwen3.5-2B is **18/24 linear_attention (GDN)**
> layers — larger surface than the 6 full-attn SGL-prelude ports. This arm is a
> **probe**: can CuteDSL GDN replace or accelerate the current FlashInfer GDN
> path under `gate_qwen35`, without touching oracle `_gdn`.

## 1. Target
- Env: prefer `ane-anchors` python for import; wire into omoe tip carefully
  (or document install into `ane`).
- WIN: opt-in backend with gate PASS + PP or decode ≥1.03× same-session — **OR**
  STOP with microbench + e2e flat/regress / numeric FAIL ledger.
- Out of scope: rewriting GDN math; DeepGEMM; full-attn-only work.

## 2. Ground rules
- Compare against tip FlashInfer GDN (EXPERIENCE gdn-prefill-flashinfer).
- Graph-capturable if used on decode path.
- flock GPU; dual board if claiming absolute.

## 3. Done
`TASK-DONE qwen35-2b-rtx5070-migrate-cutedsl-gdn`
