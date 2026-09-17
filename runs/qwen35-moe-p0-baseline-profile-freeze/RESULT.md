---
slug: qwen35-moe-p0-baseline-profile-freeze
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: not measured; invalid GPU dispatch prevented admission
metric_name: aggregate_decode_tokens_per_s
metric_direction: higher
metric_level: L2
cell: qwen35-moe-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: attention-decode-kernel-swap=NOT_APPLICABLE;attn-backend-gputime-under-graph=NOT_APPLICABLE;ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE
direction_id: qwen35-moe-p0-baseline-profile-freeze
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Dispatch admission is invalid because the worker lease is physical GPU0 while the task and acceptance judge require physical GPU2; no CUDA measurement can legally start.
direction_evidence: RESULT.md
direction_reopen_trigger: Re-dispatch the unchanged task with .gpu-lease and CUDA_VISIBLE_DEVICES both bound to the task-required physical GPU2.
summary: Failed closed before CUDA because the dispatch lease does not match the task's pinned physical GPU.
---

# Result

## Outcome

The task was stopped before CUDA admission. The dispatch sidecar records
`.gpu-lease=0` and the worker environment records `CUDA_VISIBLE_DEVICES=0`,
while `TASK.md` pins physical GPU2 and `omoe.gate_qwen35_moe` enforces that
same physical-GPU identity. The owner confirmed this is a scheduling and
control-plane mismatch and ordered a no-CUDA fail-closed handoff.

No vendor probe, CUDA smoke, gate, benchmark, profiler, device query, CUDA
allocation, package mutation, or source edit was performed. Consequently there
is no valid gate result, B16/B32 capacity result, benchmark sample, profile
ledger, or throughput metric to report.

## Decision protocol

1. **Memory:** `recipes/INDEX.md`, `EXPERIENCE.md`, and all three declared
   recipes were consulted. Their performance claims are not applicable because
   admission failed before the target could be measured.
2. **Evidence:** the authoritative local control-plane evidence is
   `.gpu-lease=0`, `CUDA_VISIBLE_DEVICES=0`, the physical-GPU2 task contract,
   and the judge's physical-GPU2 admission requirement.
3. **Hypothesis:** a fresh native B16/B32 profile could rank attention, MoE,
   and quant/copy exposure only after a correctly matched physical-GPU2
   dispatch. This was intentionally not tested on GPU0.
4. **Try:** none; the task forbids allocating or querying CUDA under this
   mismatched dispatch.
5. **Judge:** `FAIL/BLOCKED`. Re-dispatch on the exact task-required physical
   GPU2; do not interpret the prior Stage-1 numbers as a fresh Phase-0 result.

## Provenance and source boundary

- `.task-base`: `3873379647f01a680ca3d0503ee4f8b79ac4344e`
- `HEAD`: `3873379647f01a680ca3d0503ee4f8b79ac4344e`
- `TASK.md` SHA-256: `dd3557d6b93f6e9ea3e2de19998ac59632283be1cd0bd3d6e9478ff5e7fdfd15`
- `.task-contract.json` SHA-256: `81f25454ac7132fab0afa3d3aa0f6241245c5dbdb62b11526bd2b50e52f6ddc0`
- Model revision: `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9`
- Source diff: none
- Worker-owned commit: none required for this measurement-only task

TASK-DONE qwen35-moe-p0-baseline-profile-freeze
