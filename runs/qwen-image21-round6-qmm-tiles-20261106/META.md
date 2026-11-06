---
slug: qwen-image21-round6-qmm-tiles-20261106
round: 6
issue: https://github.com/qhy991/EngineTailor/issues/188
pr: https://github.com/qhy991/EngineTailor/pull/189
branch: agent/qmm-tile-tuning-35cc5c000dd1
base_commit: 3adc720
candidate_commit: 0071f6ecc3a334cadd89916e63393d33feeaf1b2
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 512x512 + 1024x576, 40 steps, guidance 1, linear, low_ram, seed 42, composition-en
lever: qmm tile micro-tune (BM 32->64, BK=BN=32)
verdict: KEEP (ENABLE + major-WIN)
effect: 512x512 trace-OFF paired AB/BA generate geomean -5.9868%, process geomean -5.9334% (both pairs positive: -5.1219%/-6.7380%); 1024x576 process -4.6185% and generate -4.7102% with RGB bit-exact (eeefde9f...a8b79); op-level probe time-weighted -5.646%/-5.446% bit-exact 12/12 tiles x 6 shapes; per-process Metal JIT 6.3 ms
archive_only: true
started_utc: 2026-11-05T22:37:00Z
finished_utc: 2026-11-06T01:00:00Z
skills:
  - enginetailor-measurement-design
  - enginetailor-profiling
  - enginetailor-engine-design
  - enginetailor-acceptance
  - enginetailor-hillclimb
  - metal-profile-report
recipes:
  - written: qmm-bm64-doubles-weight-tile-reuse
  - consulted:
      - moe-masked-grouped-gemm-block-m-by-expected-m (held: BM64 weight reuse)
      - vendor-gemm-reshape-problem-not-substitute-kernel (held: bytes/launch)
      - geglu-frontend-fusion-sm87-compute-floor (held: price the ceiling first)
      - single-launch-bytes-set-the-bandwidth-roofline (scope: large launches)
      - small-m-cta-downshape-can-remove-latency-hiding (scope: small M)
      - mlx-row-pruning-shape-fidelity (held: keep output shape)
      - mma-fragment-writeback-mapping-is-a-port-contract (inherited via qmm_t_impl)
      - mlx-foreign-provider-ordering-and-array-lifetime (held: lazy graph)
raw_evidence: local (experiments/qwen-image21-qmm-tiles-20261106/runs/, gitignored)
project_checkpoint: unavailable (read:project scope missing)
smoke: FAIL (pre-existing mlx_lm missing; unrelated)
---

# META — #188 Round 6（qmm tile / group micro-tune）

见同目录 `RESULT.md`。本 PR 只归档结论、recipe 与装置改动；
trace / receipts / PNG / `.trace` bundle 留在本地 run archive。
