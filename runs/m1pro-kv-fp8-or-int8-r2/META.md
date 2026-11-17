---
slug: m1pro-kv-fp8-or-int8-r2
campaign: qwen3-m1pro-decode-bw-20261027-glmh
kind: reconstructed-archive
reconstructed: true
reconstructed_at: 2026-11-17
reconstructed_by: Open-Cake
primary_evidence: unavailable (M1 Pro host-local receipts were never copied into this repository)
device_runs_this_record: 0
verdict: STOP
gate: PASS
metric_name: suite_tpot_ms
metric_before: 45.594
metric_after: 41.985
metric_direction: lower
cell: qwen3-m1pro-ctx
direction_id: m1pro-kv-fp8-or-int8
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reopen_trigger: a fused quantized SDPA in mx.fast, or a candidate-owned Metal kernel that dequantizes K/V in registers inside the softmax loop
---

# META — m1pro-kv-fp8-or-int8-r2 (reconstructed record of the substantive draw)

`m1pro-kv-fp8-or-int8` has three ledger rows:

| Ledger timestamp | Draw | Archive |
|---|---|---|
| 2026-10-27T16:22:25Z | `Humanize execution inconclusive` | `runs/m1pro-kv-fp8-or-int8/` (this is the retry record) |
| 2026-10-27T16:26:52Z | same retry, still inconclusive | same |
| 2026-10-27T18:01:24Z | **the substantive registered draw** (`gate=PASS suite_tpot_ms 45.594->41.985`) | **never archived** |

The audit `runs/round106c-m1pro-stop-audit-20261117` (§5.1) flagged the third row:
the archived `runs/m1pro-kv-fp8-or-int8/RESULT.md` is the earlier inconclusive
retry, so the row's metric and the archive's metric cannot be reconciled. This
record repairs that with the substantive draw's *recorded* outcome.

**No primary receipts exist in this repository.** Every number below is copied
from a tracked durable source; nothing was re-measured. This file must not be
cited as primary admission evidence.

## Provenance (all in-repo)

| Fact | Source |
|---|---|
| `suite_tpot_ms` 45.594 → 41.985 ms, `gate=PASS`, STOP | `EXPERIENCE.md` 2026-10-27T18:01:24Z row (truncated at write time; completed 2026-11-17) |
| TTFT 1.35x / 2.03x / 1.91x at 1K/4K/16K (18.14 → 34.63 s at 16K); `tpot_gain 0.0803` at `p=0.25` with 2/14 valid blocks; gate 191/193 at group 32, 187/193 at group 64 | `recipes/mlx-quantized-kv-cache-is-dequant-bound.md` |
| "KV8: decode −11 %, prefill 2×" | `runs/m1pro-int8-attention-projections/RESULT.md:55-60` |
| Direction classification (real 16K prefill cost, not a decode failure) | `runs/round106c-m1pro-stop-audit-20261117/RESULT.md:113,176-177` |
| Source branch commits `b330ec86`, `4104f211`; campaign `qwen3-m1pro-decode-bw-20261027-glmh` | `recipes/mlx-quantized-kv-cache-is-dequant-bound.md` (both commits are absent from this clone) |

## What this record does not establish

- It is not an admission and not a source change: the draw was a STOP.
- The absolute per-tier table is not in this repository; the ratios above are the
  recipe's recorded values.
- The TPOT pair 45.594 → 41.985 is a Hodges-Lehmann point estimate on 2/14 valid
  blocks (`p=0.25`); it is not a stable gain and must not be quoted as one.
