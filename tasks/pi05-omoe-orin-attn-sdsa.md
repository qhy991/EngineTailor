---
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: P1-ATTN
backlog_status: ELIGIBLE
win_bar: ">=5% e2e or >=20 ms absolute vs omoe Phase-0 tip 866.2 ms (gate median); stretch toward mizar eager 810.2 ms"
headroom_citation: "RESULT pi05-omoe-orin-bringup: oracle uses eager HF attn; first reuse lever is sdpa/flash (mizar anchor flash→sdpa). Tip 866–877 ms vs mizar 810 ms (~7–8% gap)."
budget_limit: "one worker, <=6h wall, <=4 candidates; miss bar → STOP, no self-extend into compile"
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Pi05 omoe Orin — attention path bring-up (eager → SDPA)

**Slug:** `pi05-omoe-orin-attn-sdpa`
**Role:** first optimize cell on the **omoe** Pi05 tip (consumer of Phase-0 ENABLE)
**Hardware:** 1× Jetson Orin (sm_87)
**Weights:** `/home/wwxq/Projects/models/pi05_libero_base`
**Prior tip:** Phase-0 eager oracle **866.2 ms** (gate) / **877.2 ms** (bench)
**External anchor:** mizar eager **810.2 ms** (comparison only — do not edit mizar)

---

## 1. Target

- Keep `Pi0Network.forward` **oracle** frozen (guard-protected).
- Land an attention backend candidate (prefer **SDPA**; flash only if importable — it is not today) on the **candidate** path / env flag, measurable end-to-end.
- Success: `python -m omoe.gate_pi05` PASS + median e2e clears WIN bar vs 866.2 ms.
- Out of scope: `torch.compile`/CUDA-graph (next task), INT8, tip kernels (flashinfer missing), editing mizar.

## 1b. Metric block

```yaml
cell: 10
primary_metric: e2e_infer_ms
l1_command: |
  python -m omoe.bench_pi05
  # and/or gate's timed block — record which
l2_guardrails: |
  python -m omoe.gate_pi05
  python -m omoe.gate_pi05 --negative-control
repeats: 5
noise_budget: 2% or 5 ms
```

## 2. Non-negotiables

- Do **not** change oracle `forward` semantics.
- Do **not** import/edit mizar-robo at runtime.
- Env:
  ```bash
  export ANE_MODEL_DIR=/home/wwxq/Projects/models/pi05_libero_base
  export TMPDIR=/home/wwxq/anonymous/ane-data/tmp
  source /home/wwxq/Projects/users/caozhisen/mizar-robo/.venv-gr00t/bin/activate
  ```
- Accept authority: `omoe.gate_pi05` (not `omoe.gate`).
- Note sm_87 torch warning — document; do not “fix” by switching to unsupported kernels.

## 3. Option space

1. Wire `_attn_implementation='sdpa'` (or equivalent) on candidate / config flag; A/B vs eager tip.
2. If SDPA fails/regresses on Orin: document STOP with numbers; do not pivot to compile in this slug.
3. Keep variants with VERDICT.

## 4. Finish

RESULT.md + commit + `TASK-DONE pi05-omoe-orin-attn-sdpa`
