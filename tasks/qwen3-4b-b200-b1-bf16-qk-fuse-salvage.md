---
campaign_phase: b1-pp-absolute
campaign_cell_status: OPEN
backlog_id: B32s
backlog_status: ELIGIBLE
win_bar: ">=1.0 ms PP@4k OR @8k vs same-session tip with ANE_B1_QK_FUSE=0; bf16 gate PASS; default-ON only for bf16 path"
headroom_citation: "B32 RESULT: ANE_B1_QK_FUSE=1 delivers −1.2 ms @4k / −2.6 ms @8k; bf16 gate PASS stage-1 126/128; fp8 stage-1 124/128 STOP. Frontier plan: salvage bf16 only — do NOT lower fp8 gate; do NOT re-litigate B34 FlashInfer-bitexact this session."
budget_limit: "1 worker session, <=4h wall, <=3 candidates; miss → STOP (keep env-gated OFF)"
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Qwen3-4B / B200 — bf16 B=1 QK-norm+RoPE+KV-store fuse salvage

## 0. Why

B32 proved the fuse is real and **bf16-faithful**, but left `ANE_B1_QK_FUSE`
default **OFF** because **fp8** stage-1 fails the razor. Frontier residual:
make the fuse **default-ON when prefill GEMM is bf16**, keep OFF under
`ANE_PREFILL_GEMM=fp8` (or equivalent hard guard). Fresh A/B required — do not
cite B32 numbers as this session’s WIN without remeasure.

Read:
- `$HOME/Agents-Native-Engine/runs/qwen3-4b-b200-b1-qknorm-rope-kvstore-fuse/RESULT.md`
- `$HOME/Agents-Native-Engine/runs/qwen3-4b-b200-frontier-20260723/FRONTIER.md`
- `omoe/model.py` (`_b1_qk_fuse` / `ANE_B1_QK_FUSE`)

## 1. Target

- Model/HW/env: Qwen3-4B / B200 / conda `sglang` /
  `ANE_MODEL_DIR=$DATA/models/Qwen3-4B`
- Primary board: **bf16 B=1 PP@4096 and @8192** (`bench_pp_tg --pp-only`)
- Out of scope: lowering fp8 stage-1 bar; B34 bitexact kernel rewrite unless
  a ≤1-candidate side probe stays inside budget **and** does not block bf16
  salvage; decode-only work; batched prefill

## 1b. Metric block

```yaml
cell: 2
primary_metric: b1_pp_ms_bf16
l1_command: |
  ANE_PREFILL_GEMM=bf16 ANE_B1_QK_FUSE=0 python -m omoe.bench_pp_tg \
    --arch qwen3 --depths 4096,8192 --pp-only --repeats 5 --warmup 2 --engine omoe --no-record
  ANE_PREFILL_GEMM=bf16 ANE_B1_QK_FUSE=1 python -m omoe.bench_pp_tg \
    --arch qwen3 --depths 4096,8192 --pp-only --repeats 5 --warmup 2 --engine omoe --no-record
l2_guardrails: |
  python -m omoe.smoke
  ANE_PREFILL_GEMM=bf16 ANE_B1_QK_FUSE=1 python -m omoe.gate 128
  # fp8 must remain tip-equivalent with fuse OFF (default under fp8):
  ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128
  ANE_PREFILL_GEMM=fp8 python -m omoe.gate --negative-control
repeats: 5
noise_budget: "interleaved same-session A/B; WIN if median delta ≥1.0 ms at 4k or 8k"
```

## 2. Success criteria

1. Same-session bf16 PP improvement ≥**1.0 ms** at 4k **or** 8k.
2. `ANE_PREFILL_GEMM=bf16` + fuse default-ON (or auto-on when bf16) → **GATE PASS**.
3. Under `ANE_PREFILL_GEMM=fp8`, fuse stays **OFF** and fp8 gate matches tip class
   (do not ship a path that silently enables fuse on fp8).
4. Kill-switch retained (`ANE_B1_QK_FUSE=0` forces off).

Miss → STOP; leave default OFF.

## 3. Done

`RESULT.md` + commit + `TASK-DONE <slug>`.
