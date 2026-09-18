---
campaign_phase: b1-tg-probe
campaign_cell_status: OPEN
backlog_id: B30
backlog_status: ELIGIBLE
win_bar: "PROBE task: produce gate-honest SM100 W8/W4/NVFP4 M=1 GEMV evidence under graph; IMPLEMENT only if projected ≥0.15 ms/step AND a real kernel path is gate-green. Otherwise STOP with ceiling."
headroom_citation: "Frontier tg_weight_only_probe.json: discounted 0.5× model save W8/W4/NVFP4 ≈1.02–1.13 ms/step vs tip TG~2.67 ms (optimistic role linear−HBM). Cell 1 was CLOSED-PARITY; owner frontier plan reopens as PROBE. Trigger satisfied: microbench projection ≥0.15 ms. No verified in-tree SM100 small-M weight-only GEMV yet — do not invent a default-ON without reuse proof."
budget_limit: "1 worker session, <=6h wall; probe-first; ≤2 implementation candidates only if reuse path exists"
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Qwen3-4B / B200 — TG weight-only W8/W4/NVFP4 probe (B30)

## 0. Why

Decode is BW-bound. Explore-8 + frontier probe say weight-only quant on
`gate_up` / `down` / `lm_head` is the only remaining **>5% TG** speculative
lever. This task is **probe-first**: find or import a **graph-capturable**
SM100 weight-only GEMV; only then attempt a model wiring candidate.

Read:
- `$HOME/Agents-Native-Engine/runs/explore-8/sm100-gemm-frontier/REPORT.md` §3.2 / §5
- `$HOME/Agents-Native-Engine/runs/qwen3-4b-b200-frontier-20260723/tg_weight_only_probe.json`
- `$HOME/Agents-Native-Engine/runs/qwen3-4b-b200-frontier-20260723/FRONTIER.md`
- recipes / EXPERIENCE for decode fp8 / TinyGEMM ANTIs (act-quant launch tax)

## 1. Target

- B=1 TG@64/4096/8192 on tip graph path
- Out of scope: full decode act FP8; ordinary DeepGEMM small-M; lowering gate;
  HTTP serve; inventing a non-graph-capturable kernel as default-ON

## 1b. Metric block

```yaml
cell: 1
primary_metric: b1_tg_ms_step
l1_command: |
  python -m omoe.bench_pp_tg --arch qwen3 --depths 64,4096,8192 --n-gen 128 \
    --repeats 5 --warmup 2 --engine omoe --no-record
l2_guardrails: |
  python -m omoe.smoke
  python -m omoe.gate 128
  python -m omoe.gate --negative-control
repeats: 5
noise_budget: "IMPLEMENT WIN only if ≥0.15 ms/step same-session vs tip AND GATE PASS; else PROBE-STOP"
```

## 2. Required loop

1. Inventory available SM100 weight-only / NVFP4 GEMV paths in tip packages
   (`scripts/probe_vendor_env.py`, FlashInfer, CUTLASS, Marlin-class, etc.).
2. Microbench M=1 for `gate_up`, `down`, `lm_head` **inside or mimicking graph
   replay** (capture+replay if claiming graph).
3. If no capturable path clears ≥0.15 ms model projection after packing tax:
   **STOP** with ceiling table — do not ship stubs.
4. If a path clears: one surgical candidate behind kill-switch; full gate.

## 3. Done

`RESULT.md` must include vendor inventory + microbench table + explicit
IMPLEMENT vs STOP. Print `TASK-DONE <slug>`.
