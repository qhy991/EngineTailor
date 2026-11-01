---
slug: jev-ane-wavefront
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: suite_ms
metric_before: 20267.8
metric_after: 18072.1
metric_direction: lower
metric_level: L2
cell: minicpm-ocr-jev-m1pro
gate_module: enginetailor.models.jev.gate_final
precision: bf16
direction_id: jev-ane-wavefront
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: On rows with 1600 < T <= 2816 the fused text MLP of K=2 chunks (PAD=1408) runs on the ANE while the GPU runs the next unit's mixer, already submitted with mx.async_eval, so the layer dependency chain no longer serializes the GPU behind a host-blocking Core ML predict. Registered twin bench under the owner-applied swap tolerance (#136), 13/16 valid blocks, suite +12.43 %, p 1.2e-4, twin usable, no cell regression; gate_final PASS and CONTROL PASS.
direction_evidence: runs/jev-ane-wavefront/RESULT.md
summary: Owner merge. GPU/ANE diagonal wavefront admitted at +12.43 % suite (20267.8 -> 18072.1 ms, long rows +10.0-19.4 %, short rows within ±1.2 %) with gate_final PASS at 0.42x stock worst error; default on under minicpm-ocr-env-coreml, rollback JEV_ANE_WAVEFRONT=0.
---

# RESULT — jev-ane-wavefront: GPU/ANE diagonal wavefront for long rows (owner merge)

Campaign `jev-m1pro-20261101f`, Apple M1 Pro 16 GB (haiyan-mac). Worker branch
`task/jev-ane-wavefront`: `3b46632` (implementation, tests, README) and `9f8b7e0` (adds
`WAVEFRONT_T_MAX = 2 * PAD`, so rows with T > 2816 take the stock path). Integrated into the
campaign clone main as `7065f24`. The worker timed out before its handoff, so the owner wrote this
conclusion. The worker's draft RESULT is kept with the evidence (`agent-result-draft.md`).

## What changed

`enginetailor/models/jev/ane.py` builds the fused per-layer text MLP as a Core ML program (conv
layout `[1, 2048, 1, T]`, tanh-form SiLU, iOS18, CPU_AND_NE) at the chunk shape PAD=1408. For a row
with 1600 < T <= 2816, the text stack runs in two chunks with real per-layer `ArraysCache` and
`KVCache`, sliced 3D `position_ids` and a full-T concatenated output. In diagonal order, the ANE runs
MLP(L, k) while the GPU runs the mixer of the next unit. The path needs coremltools
(`minicpm-ocr-env-coreml`). Without it, the import guard keeps the stock path bit-exactly. Rollback:
`JEV_ANE_WAVEFRONT=0`.

## Admission

Registered twin bench (`enginetailor.models.jev.bench`, `--blocks 12 --max-blocks 16`), baseline
`f87fc87`, candidate `3b46632`. 9f8b7e0 changes only rows with T > 2816, and no timing row reaches
that length (max 2786). All 16 blocks are output-stable.

The campaign judge predates #136 and voids a block on any swap-out or any swap growth. Under that
rule it voided 16/16 blocks and reported BENCH REJECT with no verdict. Owner sampling at 2 s
intervals put the swap-outs inside the candidate visits, while the candidate's 24 resident Core ML
programs load, and not in baseline or twin visits. The paging can only slow the candidate arm, so
the gain below is conservative. The owner applied #136 to the campaign
(`campaigns/jev-m1pro-20261101f/RESULT.md`, amendment OWNER-SWAP-TOLERANCE-20261102). The recorded
blocks were rescored with main's `rank_stats.py` unchanged. Three blocks stay void. Block 1 had
345 MB of swap growth, and blocks 9 and 12 had 1099 and 1059 MB of swap-out traffic.

| | value |
|---|---|
| valid blocks | 13 of 16 (12 required) |
| candidate workload gain | +12.43 %, exact one-sided Wilcoxon p = 1.2e-4, no cell regression, admitted |
| A/A twin | -0.05 %, p = 0.79, usable |

| row | baseline ms | candidate ms | median gain |
|---|---:|---:|---:|
| 673 | 464.7 | 461.0 | +0.9 % |
| 1567 | 472.8 | 477.8 | -1.2 % |
| 357 | 927.3 | 931.1 | -0.4 % |
| 323 | 482.3 | 485.2 | -0.4 % |
| 1177 | 3986.0 | 3557.4 | +12.5 % |
| 1481 | 5826.4 | 5291.5 | +10.0 % |
| 655 | 3980.8 | 3336.1 | +19.4 % |
| 1196 | 4127.5 | 3532.0 | +17.0 % |
| suite | 20267.8 | 18072.1 | -10.83 % of wall |

No short row is significantly slower (smallest p_slower 0.073 against the per-cell bound 0.05/8).
Against BF16 stock (24372.5 ms) the suite is -25.85 %.

## Correctness

`gate_final` on `9f8b7e0` under the coreml interpreter: GATE PASS, 72 cases, worst error 0.01035
against 0.0249 for stock, mean KL 1.37e-5 against 1.61e-4 for stock, two byte-identical runs,
oracle and stock anchors at `872f6315`. CONTROL PASS. Under the stock interpreter (no coremltools)
rows 673 and 655 match the stock path with max |dp| = 0.0, and the registered Jev smoke passes under
both interpreters.

## Evidence (host-only, `runs/jev-ane-wavefront/owner-rescore/` in the laptop campaign clone)

| file | SHA-256 |
|---|---|
| `blocks.jsonl` (16 raw blocks) | `0a9da0dc245c3336ecb0e003674ad17c4ea7d7dbadda37843728bba08fea44d2` |
| `bench.json` (strict-rule receipt) | `466f9cb7b37d3a85f8eefacf32eef62fdfc2344ab34c845e803e799e752777eb` |
| `rescore.json` | `ea46d0f15b518b9a518a5c3a1cf879a34270cc5958ed7ed7041990cf3fc17755` |
| `rescore.py` | `c83acb8e1468bc0160dab8e9b5144e4b6e650e316b610c8c0ce6ec6d799939b0` |
| `rs_amended.py` (main `rank_stats.py`, byte-identical) | `f355f307ede4602ebfd8e25343ac0833e19775eea8e149d7314feae974006257` |
| `gate.json` | `ffeccdbbdcd6743dd36ad0f02c187c36bd6b4622a547e6c39a4d5ead1334feec` |
| `fallback-smoke.json` | `64cbc3261b75d556e3a1042bf9082e7c3fbb3cbf10ca93f6b2984d51d3d2813c` |
| `finalization.json` | `2c3af89158fcf1b0ffa3c452eb96bd26930100a2beed4a18c97cddc6dae024dd` |
| `smoke/minicpm-ocr-env.log`, `smoke/minicpm-ocr-env-coreml.log` | `1e3cf7e9cb1a802a315f1b017a383e4c455d8e7fb8c425d0f76cd842c1e7d966` |
| `agent-result-draft.md` | `b1ea3b807d32397ca1ee068c5e8a85ffbff68a17b50ee2ed504cd60c91e2ab9d` |

## Why an owner merge

The worker reached every measurement but ended without a source-bound RESULT before its deadline.
Its handoff also refused `tests/test_jev.py`, which the task's `source_change_paths` omitted. The
test covers the new module and changes no semantics. The gate, the FP32 oracle, the stock anchors,
the per-row guard and the twin requirement are unchanged.

## Next

K=4 chunks, the ANE wake penalty after idle gaps, persistent feed buffers, and a smaller resident
program set (the 24 programs are what page on this 16 GB host).
