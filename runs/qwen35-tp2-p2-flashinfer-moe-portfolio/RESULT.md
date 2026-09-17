---
slug: qwen35-tp2-p2-flashinfer-moe-portfolio
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: real_weight_fused_moe_call_us
metric_before: 542.1760082244873
metric_after: 537.7280116081238
metric_direction: lower
metric_level: L1
cell: qwen35-122b-sglang-tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
direction_id: qwen35-tp2-p2-flashinfer-moe-portfolio
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: B1, B32, and B108 real-route screens enumerated all 48 supported tactics, and a source-level B200 SM-budget screen tested 96/112/128/140/148 SM; all outputs were exact and no candidate reached the 3 percent prescreen bar.
direction_evidence: RESULT.md,runs/qwen35-tp2-p2-flashinfer-moe-portfolio/evidence/tactic-sweep-summary.json,runs/qwen35-tp2-p2-flashinfer-moe-portfolio/evidence/extended-owner-prescreen-summary.json,runs/qwen35-tp2-p2-flashinfer-moe-portfolio/evidence/source-sm-budget-summary.json,runs/qwen35-tp2-p2-flashinfer-moe-portfolio/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen only for a new FlashInfer DSO or a different source-level scheduler/resource mechanism; the current 48 tactics and B200 SM budgets 96/112/128/140/148 are closed.
summary: All 48 valid tactics and five source-level SM-budget variants were bitwise correct across the tested real-route screens; none produced a repeatable 3 percent result against production.
---

# Qwen3.5 TP2 P2 FlashInfer MoE tactic portfolio — STOP

## Decision

The supported tactic portfolio is closed for the currently loaded FlashInfer
DSO. The isolated screen used real layer-0 checkpoint weights, the frozen P0
B1 eight-expert route, and the production `[16,10]` tactic as the same-process
control. It did not edit FlashInfer, SGLang, the model, the gate, or any
installed package.

All 48 tactics reported valid by the loaded DSO produced finite output, the
exact frozen route, and BF16 output bitwise identical to production in all
three runs: 144/144 checks passed.

## Measurements

| Run | Order | Production warm/cold (us) | `[8,14]` warm/cold (us) | `[8,14]` speedup warm/cold |
|---|---|---:|---:|---:|
| v1 | sorted | 582.720 / 542.176 | 574.496 / 537.728 | 1.0143x / 1.0083x |
| v2 | seed 20260810 | 601.696 / 561.408 | 603.584 / 565.248 | 0.9969x / 0.9932x |
| v3 | seed 20260811 | 576.928 / 545.760 | 589.568 / 553.248 | 0.9786x / 0.9865x |

The attractive first-run result did not survive randomized ordering. Across
the full portfolio, no tactic was faster than production in both warm and
cold-L2 regimes in every run. The production tactic is therefore the only
robust choice under this screen. A full TP2 service A/B was not admitted
because the bounded candidate prescreen failed.

## Larger routed-MoE buckets

An independent owner harness repeated the complete 48-tactic enumeration at
the P1-sealed B32 real-route projection, then reran the six boundary candidates
for seven randomized rounds (700 warm and 350 forced-cold samples per arm).
The census's apparent `[8,4]` cold lead of +8.94% reversed to warm -1.052% and
cold -1.307%. The best long-run B32 arm, `[32,1]`, was only warm +0.155% and
cold +0.466% against production `[8,5]`.

The same procedure at B108/128-bucket found no census candidate above +1.11%.
The seven-round shortlist retained production `[16,5]`; every alternative was
cold slower by 0.421% to 1.273%.

All larger-bucket outputs were finite and bitwise identical to production.
These results close the P2 B1/B32/B108 portfolio without spending a two-GPU
service gate. The compact hashes and branch commits are recorded in
`evidence/extended-owner-prescreen-summary.json`.

## Source-level SM-budget follow-up

The source-level reopen trigger was exercised with an isolated FlashInfer
branch that allows the TRT-LLM BMM runner to see a bounded virtual B200 SM
count. The experiment compared unset production behavior with 96, 112, 128,
140, and 148 SM using the exact P1 B1 route and real layer-0 checkpoint
weights. Five randomized rounds retained 155 warm and 65 forced-cold samples
per arm. Every arm was finite and bitwise identical to the control.

The best apparent cold arm was 96 SM: 635.008 us versus the unset control's
642.656 us (+1.204%). Its warm median regressed from 679.552 to 689.504 us
(-1.443%). The explicit 148-SM identity arm exposed session/order drift at
687.296 us warm and 639.584 us cold; relative to that identity, 96 SM was only
+0.721% cold and -0.320% warm. No candidate qualified for a long rerun or TP2
service gate.

The experiment used a separately linked DSO
`64bba52bf2e59c7d8d4b6d5f460c709151b556be49af8c9204bda1be23bf5f28`.
The shared production DSO remained at its pre-run 14:17 UTC timestamp and hash
`7a1d062c90a9857e5734330bd83bcb2bd1b7efc501da4f9802b73a03aa9ef3e9`.
The reproducible source change is preserved only on the isolated FlashInfer
branch at commit `21ee385df7adeca3cab8186ee0c7e9ef50c03a7d`.

## Provenance and storage

The loaded DSO SHA-256 was
`7a1d062c90a9857e5734330bd83bcb2bd1b7efc501da4f9802b73a03aa9ef3e9`
for every run. This differs from the P1 current-DSO hash `d3e55595...`, so the
P2 timings are not combined with the older NCU counters. Each run remains a
same-DSO paired comparison.

Raw JSON samples and console logs remain outside Git at
`/mnt/OS-oKqEXySb<repo>/experiments/qwen35-tp2-p2-flashinfer-moe-portfolio/`.
The repository keeps only this conclusion, a compact summary, and hashes.
No raw tracing report is committed.

TASK-DONE qwen35-tp2-p2-flashinfer-moe-portfolio
