---
slug: qwen-image21-round7-qmm-runtime-20261106
round: 7
issue: https://github.com/qhy991/EngineTailor/issues/190
pr: https://github.com/qhy991/EngineTailor/pull/191
branch: agent/qmm-runtime-integration-1ce413463614
base_commit: 09eaaec6ad04a23f328e0ca59a8a5b32611ac54f
candidate_commit: d14ee943f482c0e97b81fb0979086d5b6ec55ba8
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 512x512 + 1024x576, 40 steps, guidance 1, linear, low_ram, seed 42, composition-en; coverage cell poster-zh seed 43
lever: promote #189 affine-q4 qmm BM64 retile to runtime backend (BM 32->64, BK=BN=32), default-on with QWENIMG_QMM_BM64=0 rollback
verdict: KEEP (ENABLE)
effect: 512x512 trace-OFF paired AB/BA generate geomean -5.4272%, process geomean -5.3704% (both pairs positive: -4.0142%/-6.7074%); 1024x576 process geomean -4.9743% and generate -4.9976% (pairs -4.2057%/-5.7367%) with RGB bit-exact (eeefde9f...a8b79); poster-zh seed-43 coverage pair process -7.2812%; op-level probe time-weighted -6.013% bit-exact 12/12 tiles x 6 shapes + batched; per-process Metal JIT 6.6/7.3 ms
archive_only: false
started_utc: 2026-11-06T02:11:00Z
finished_utc: 2026-11-06T03:35:00Z
skills:
  - dsh-superagent-github
  - enginetailor-measurement-design
  - enginetailor-engine-design
  - enginetailor-acceptance
  - enginetailor-profiling
  - metal-profile-report
recipes:
  - consulted:
      - qmm-bm64-doubles-weight-tile-reuse (reused; transfer line appended)
      - moe-masked-grouped-gemm-block-m-by-expected-m (held)
      - vendor-gemm-reshape-problem-not-substitute-kernel (held)
      - geglu-frontend-fusion-sm87-compute-floor (held)
  - written: none (no new mechanism; transfer appended to existing recipe)
raw_evidence: local (experiments/qwen-image21-qmm-tiles-20261106/runs/, gitignored)
project_checkpoint: unavailable (read:project scope missing — gh token has gist, read:org, repo only)
smoke: FAIL (pre-existing mlx_lm missing; unrelated — reproduced identically on clean base 09eaaec)
---

# META — #190 Round 7（qmm BM64 runtime integration）

见同目录 `RESULT.md`。本 PR 为**非 archive_only 运行时源码变更**
（`archive_only: false`），提交运行时 backend、recorder 集成、测试、
结论与 recipe transfer；trace / receipts / PNG / `.trace` bundle 留在本地
run archive（`docs/ARCHIVE.md`）。
