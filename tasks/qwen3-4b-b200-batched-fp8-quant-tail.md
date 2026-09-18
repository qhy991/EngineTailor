---
campaign_phase: batched-fp8-residual
campaign_cell_status: OPEN
backlog_id: B35
backlog_status: ELIGIBLE
win_bar: ">=5% wall on fp8 B16×512 OR B64×128 vs same-session tip (ANE_PREFILL_GEMM=fp8); stretch = eliminate standalone pack/quant producers feeding DeepGEMM"
headroom_citation: "B27 MERGED-PARTIAL left packed-UE8M0 / direct DeepGEMM scale output as reopen (~pack ceiling cited). Frontier fp8_quant_tail_summary.json still shows large quant-class / non-GEMM presence at B16×512 / B64×128. Prior STOP: FA4, cuDNN SDPA replace, down-add-norm, attn→O, ordinary TGV — do not re-dispatch."
budget_limit: "1 worker session, <=6h wall, <=4 candidates; miss → STOP"
gate_module: omoe.gate
precision: fp8
fp8_baseline_attr: "_bp_fused_norm_quant"
---

# TASK: Qwen3-4B / B200 — batched fp8 quant-tail / packed-UE8M0 fusion (B35)

## 0. Why

Cell 3 remains OPEN for absolute fp8 batched prefill ceiling. GEMM body and
many fusions are STOP’d. Remaining attack: **producer→consumer direct packed
UE8M0 scale** (or equivalent) to remove independent pack/quant; secondary
SwiGLU→down / norm→QKV epilogue only if profile still shows ≥5%.

Read:
- `$HOME/Agents-Native-Engine/runs/qwen3-4b-b200-fp8-quant-fuse/RESULT.md` (B27)
- `$HOME/Agents-Native-Engine/runs/qwen3-4b-b200-frontier-20260723/fp8_quant_tail_summary.json`
- `$HOME/Agents-Native-Engine/runs/qwen3-4b-b200-frontier-20260723/FRONTIER.md`
- `docs/library-source-fusion.md` + DeepGEMM scale contract notes

## 1. Target

- Primary: fp8 `forward_prefill_batched` B16×512 and B64×128 wall ms
- `ANE_MODEL_DIR=$DATA/models/Qwen3-4B`, B200 exclusive
- Out of scope: FA4/cuDNN swap; B=1 TG; HTTP serve; lowering gate bar;
  generic GEMM tile/2-SM/PDL re-tunes already STOP’d

## 1b. Metric block

```yaml
cell: 3
primary_metric: batched_fp8_prefill_ms
l1_command: |
  ANE_PREFILL_GEMM=fp8 python scratch/bench_batched_prefill.py \
    --batch 16,64 --prefill-len 128,512 --repeats 9 --warmup 2 --json
l2_guardrails: |
  python -m omoe.smoke
  ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128
  ANE_PREFILL_GEMM=fp8 python -m omoe.tip_agree --vs-tip --unset ANE_PREFILL_GEMM
  ANE_PREFILL_GEMM=fp8 python -m omoe.gate --negative-control
repeats: 9
noise_budget: "same-session interleaved A/B; WIN if ≥5% on B16×512 or B64×128 median"
```

## 2. Required first measurements

Re-profile tip fp8 B16×512 / B64×128; name quant/pack vs GEMM vs other shares.
Only implement if recoverable class ≥5% of wall.

Preferred hypotheses:
1. Producer emits DeepGEMM-ready packed UE8M0 scales (kill standalone pack).
2. SwiGLU→down or norm→QKV end-to-end fuse **only** if still ≥5% after (1).

## 3. Success criteria

1. ≥5% wall vs same-session tip on at least one of B16×512 / B64×128.
2. fp8 gate PASS + tip_agree diagnostic policy in TASK header.
3. Kill-switch for any new default path.
4. Do not regress bf16 batched board >3%.

Miss → STOP with updated ceiling (do not re-open FA4/SDPA/TGV).

## 4. Done

`RESULT.md` + commit + `TASK-DONE <slug>`.
