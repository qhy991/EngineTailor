---
slug: m1pro-kv-fp8-or-int8-r2
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "registered TTFT 1.35x/2.03x/1.91x at 1K/4K/16K (18.14 -> 34.63 s at 16K); the reported TPOT point estimate sits on 2/14 valid blocks at p=0.25"
metric_name: suite_tpot_ms
metric_before: 45.594
metric_after: 41.985
metric_direction: lower
metric_level: L2
cell: qwen3-m1pro-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
direction_id: m1pro-kv-fp8-or-int8
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "8-bit KV cuts the KV payload 44 % but MLX 0.31.2 quantized attention is a dequantize decomposition, not a fused kernel: registered TTFT is 1.35x/2.03x/1.91x at 1K/4K/16K and the TPOT estimate is not stable (p=0.25, 2/14 valid blocks), so the byte saving is not reachable on this stack."
reconstructed: true
primary_evidence: unavailable (M1 Pro host-local receipts were never copied into this repository)
summary: Reconstructed archive of the substantive 2026-10-27 KV-quantization draw — 8-bit KV cuts the payload 44 % but registered TTFT is 1.35x/2.03x/1.91x (18.14 -> 34.63 s at 16K) and TPOT is not stable, so STOP; no primary receipts in this repository.
---

# RESULT — m1pro-kv-fp8-or-int8-r2 (reconstructed archive, no new measurement)

- kind: **record repair / archive_only** (`device_runs_this_record: 0`)
- Repairs `runs/round106c-m1pro-stop-audit-20261117` §5.1 (the substantive
  2026-10-27T18:01:24Z draw was never archived; only the earlier inconclusive
  retry was).
- **Not primary evidence.** The original draw ran on the M1 Pro host; its bench
  log, gate output and A/A receipt stayed there.

## 0. The draw (recorded outcome)

The candidate was an 8-bit KV cache (`QuantizedKVCache(bits=8)`) on Qwen3-0.6B /
M1 Pro, BF16 weights with the merged int8-g64 MLP lane. It was priced against
the unchanged registered protocol, and the recorded outcome is a STOP:

| Item | Recorded value | In-repo source |
|---|---|---|
| KV payload | **−44 %** | `EXPERIENCE.md` 2026-10-27T18:01:24Z row; recipe |
| TTFT 1K / 4K / 16K | **1.35x / 2.03x / 1.91x** | `recipes/mlx-quantized-kv-cache-is-dequant-bound.md` |
| TTFT 16K absolute | 18.14 s → **34.63 s** | same |
| `suite_tpot_ms` | 45.594 → 41.985 ms (HL point estimate) | `EXPERIENCE.md` row |
| TPOT stability | `tpot_gain 0.0803`, **p=0.25**, **2/14 valid blocks** | recipe |
| Numerical gate | PASS at KV group 32 (191/193); group 64 failed (187/193, below the 97 % bar) | recipe |
| Registered bench | **BENCH REJECT** on TTFT; no source admitted | recipe; audit §4.2 |

The mechanism is not a tuning failure: MLX 0.31.2 dispatches
`scaled_dot_product_attention` to a Python-level quantized branch that
dequantizes K and V before ordinary attention. Every prefill chunk pays the
dequantize, so halving the payload doubles prefill at 4K/16K. Decode only wins
at 16K, and only in visits where the BF16 arm fell into its bandwidth-starved
mode — which is why a same-process screen can show a "win" the registered bench
does not reproduce.

## 1. Why the direction is PARKED, not abandoned

Reopen trigger (carried from the recipe and the existing archive):

> a fused quantized attention in `mx.fast`, or a candidate-owned Metal kernel
> that dequantizes K/V in registers inside the softmax loop.

Until one of those exists, the byte saving is unreachable; re-running the same
stack would reproduce the prefill cost. The earlier inconclusive retry remains
archived at `runs/m1pro-kv-fp8-or-int8/` and now points here.

## 2. Reproduction and provenance

```
grep -n '18:01:24Z' EXPERIENCE.md
sed -n '1,40p' recipes/mlx-quantized-kv-cache-is-dequant-bound.md
sed -n '50,62p' runs/m1pro-int8-attention-projections/RESULT.md
sed -n '105,120p;170,180p' runs/round106c-m1pro-stop-audit-20261117/RESULT.md
```

No measurement, no Metal lock, no model load in this record.
