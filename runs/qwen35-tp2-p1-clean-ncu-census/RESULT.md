---
slug: qwen35-tp2-p1-clean-ncu-census
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: decode_bucket_geomean_tokens_per_second
metric_before: 1033.0833197910401
metric_after: 1028.1312134177335
metric_direction: higher
metric_level: L2
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
recipe_outcomes: decode-retirement-overlap-device-feedback=HELD;sse-delivery-async-native-gil-decontention=NOT_APPLICABLE;native-elementwise-256bit-vectorization=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD
direction_id: qwen35-tp2-p1-clean-ncu-census
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Source-neutral TP2 qualification passed correctness and reproduced the frozen matrix within noise, while exact NCU census identified low-residency long-scoreboard exposure in FlashInfer MoE-B M16 and barrier/cluster synchronization in DeepGEMM M16; no optimization candidate or default change was tested.
direction_evidence: RESULT.md,runs/qwen35-tp2-p1-clean-ncu-census/frozen-matrix-v3.json,runs/qwen35-tp2-p1-clean-ncu-census/ncu-analysis/moe-b-m16-diagnosis.md,runs/qwen35-tp2-p1-clean-ncu-census/ncu-analysis/deepgemm-down-m16-diagnosis.md,runs/qwen35-tp2-p1-clean-ncu-census/ncu-analysis/b108-nccl-sync-diagnosis.md,runs/qwen35-tp2-p1-clean-ncu-census/SHA256SUMS
direction_reopen_trigger: Use these measured limiters only to dispatch isolated P2/P3 candidates; require unchanged gate and at least 3 percent same-session end-to-end recovery.
summary: Read-only P1 qualification is green: gate 254/256, negative control convicted, B108 capacity passed, decode geomean 1028.131 versus 1033.083 baseline (-0.48 percent), and current-DSO NCU confirms bounded kernel-local limiters without claiming a product win.
---

# Qwen3.5-122B TP2 P1 clean NCU census — STOP / PASS

## Decision

This is the required source-neutral measurement outcome: **STOP with gate PASS**.
No source, default, test, harness, recipe, dependency, or optimization candidate
changed. The frozen provider remains the authority; this task only freezes
reproducible performance and profiling evidence for later isolated work.

## Correctness and frozen matrix

- Exact SGLang source: `2a51dee179cb3ebde8cf54185017eba65217203a`.
- Physical lease: GPU0/GPU1; GPU3 was not selected or used.
- Faithful FP8 gate: **PASS**, teacher-forced agreement `254/256 =
  0.9921875`, Paris true, parity agreement `0.9921875`, sequential agreement
  `1.0`, reset/reuse branch agreement `1.0`, and B108 capacity PASS.
- Mechanically corrupted teacher negative control: **CONTROL PASS**, agreement
  `0.0`, convicted.
- Frozen matrix v3: **PASS**, SHA-256
  `a98813a7edc01fc54d6456c8d2fdb4a6fdcb71fe7f60a7aa43ac12813d0d8239`.

| Metric | P0 frozen v2 | P1 frozen v3 | Relative |
|---|---:|---:|---:|
| Decode bucket geomean, tok/s | 1033.083320 | 1028.131213 | -0.4793% |
| Prefill bucket geomean, input tok/s | 30436.172985 | 29648.085199 | -2.5893% |

All seven retained buckets contain three samples, no outlier was removed, and
B108 capacity passed. These small movements do not represent a candidate
regression because no candidate or default changed.

## Exact NCU evidence and primary limiters

The retained diagnoses are clean, source-neutral, exact-process results from
the same pinned SGLang commit. The raw reports are deliberately kept outside
Git, with SHA-256 and byte size recorded in
`evidence/EXTERNAL-PROFILER-ARTIFACTS.json`, so no profiler payload is added to
the repository.

### FlashInfer MoE-B M16 — current loaded DSO

- Full+PM report SHA-256: `3129d557eedf6a9ed9c60fee15dd7b88e4b763ae6a787d006fede302eeb0420f`.
- SourceCounters/SASS report SHA-256:
  `0ecf1be30c8c37fb4a5f83c26628034a245a2029374b2189a34eed83455f13f0`.
- Exact current DSO SHA-256:
  `d3e555953a5f7fa14eb9fb6080df5d8dd6223a9aff3d2e352f05d043907ff982`.
- The replay reproduces output SHA-256 `de161117...`, the frozen eight-expert
  route, and production autotune-cache SHA-256 `e6e659fb...`. NCU reaches the
  exact production `schedS` kernel in 47 full/PM passes and five source passes.
- The 11.296 us launch has grid 192 (1.30 waves), 168 registers/thread, and
  122,160 bytes shared memory/block, limiting residency to one block/SM.
  Theoretical/achieved occupancy is 18.75%/16.42%; no eligible warp exists for
  85.58% of active cycles. Long scoreboard is 9.86 of 19.70 cycles between
  issued instructions (50.05%). Compute throughput is 6.26% and DRAM
  throughput 14.65%, so the primary limiter remains exposed latency with
  insufficient residency rather than bulk bandwidth.
- The earlier DSO `77a5c5ba...` produced the same kernel geometry and diagnosis
  at 11.680 us. It remains historical evidence only; the current-DSO reports
  above close the binary-drift gap.

### DeepGEMM M16

- Full/PM report SHA-256: `e63d7897981b0bfd88dcb5ec74207a257c05d088874c3e04d99189bcc0c37558`.
- SourceCounters report SHA-256: `8c5fdefd4e31795eb052958c092b815abe5ae34e40ac4bfe3d8d4d5e377f020d`.
- DeepGEMM `_C.so` SHA-256: `cd8beab174071777c972c5948af7706ae2cfb5d2adcdbb7e6fbea253ce3a81bf`.
- JIT cubin SHA-256: `0f6a4b3c82316809168a5e63ac8d161789c07635971cc4fbf801739ff5d49e92`.
- The 7.872 us one-wave, two-CTA-cluster kernel used 230.19 KiB dynamic
  shared memory and one block/SM. No eligible warp existed for 93.20% of
  active cycles; barrier was the largest issue-latency stall at 32.07%, with
  sampled `UCGABAR_WAIT` sites. The primary limiter is cluster/barrier
  synchronization exposed by shared-memory-limited residency.

## Process provenance, wall time, and fallback audit

The current gate, matrix, replay, and supplemental NCU reports all bind
FlashInfer DSO SHA-256 `d3e555953a5f7fa14eb9fb6080df5d8dd6223a9aff3d2e352f05d043907ff982`.
The provider receipts also bind `flashinfer_trtllm` MoE, `deep_gemm` FP8 GEMM,
SGLang `2a51dee...`, NCCL 2.28.9, torch 2.11.0, Triton 3.6.0, and the exact
checkpoint manifest. No silent eager, SDPA-math, wrong-layout, or alternative
GEMM fallback was observed.

The synchronized B108 nsys replacement capture reproduced all six frozen
outputs. Its no-profiler controls were 2.5409--2.5450 s; profiled wall time was
2.6184 s (2.91% overhead). Paired NCCL critical span was 182.143 ms, 6.956% of
profiled E2E, with median/p95 arrival skew 38.68/120.25 us. The earlier 812 ms
first-collective artifact is rejected.

## Profiler storage boundary

The new current-DSO `.ncu-rep` files and replay sidecars are stored only at
`/mnt/OS-oKqEXySb<repo>/profile-artifacts/qwen35-tp2-p1-clean-ncu-census-current-dso-20260810/`.
The compact external-artifact manifest records every filename, size, and
SHA-256. This run archive contains no raw NCU report or profiler console log.

## Audit notes and final validation

Two preliminary gate invocations failed before an admitted run: one rejected
the dirty default SGLang checkout and one rejected a pre-existing process
before launch. A benchmark invocation missing `ANE_PREFILL_GEMM=fp8` likewise
failed before provider launch. They are retained in the console log and carry
no performance conclusion. The subsequent clean-source gate and exact matrix
commands are the authoritative results above.

Final `python -m omoe.smoke` passed. `HEAD == .task-base`, `git diff --check`
passed, and the only worktree additions are dispatch metadata plus ignored run
evidence and this report. No package was installed, upgraded, or removed.

TASK-DONE qwen35-tp2-p1-clean-ncu-census
