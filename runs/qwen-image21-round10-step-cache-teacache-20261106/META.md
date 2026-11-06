---
slug: qwen-image21-round10-step-cache-teacache-20261106
round: 10
issue: https://github.com/qhy991/EngineTailor/issues/195
pr: https://github.com/qhy991/EngineTailor/pull/197
branch: agent/step-cache-teacache-20b3a71e1ad2
base_commit: 09eaaec
candidate_commit: 624476e11774b19d53d3e8f43605227b1a3a7e50
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 512x512 + 1024x576, 40 steps, guidance 1, linear, low_ram, seeds 42/43 (composition-en/poster-zh); 10-step structure pair
lever: mflux --step-cache-ratio (TeaCache-style step reuse), ratio ladder 0.25 / 0.5 + 0.01 control; runtime default --step-cache-ratio 0.25 with QWENIMG_STEP_CACHE_RATIO=0 rollback to stock (owner override)
verdict: KEEP
effect: KEEP (owner override, default r=0.25): paired AB/BA process -24.39% geomean @512x512 / -24.36% @1024x576; four-case five-dim review 3/4 with documented known limitation (poster-zh-1024x576 localized artifacts hottest 12.74>8, top1% diff-energy 0.856, baseline-validated); r=0.5 upper-bound only -47.11% / -48.28% but 0/4, never the default; r=0.01 zero-skip control +0.03%
archive_only: false
started_utc: 2026-11-06T05:50:54Z
finished_utc: 2026-11-06T10:03:57Z
skills:
  - enginetailor-measurement-design
  - enginetailor-profiling
  - enginetailor-engine-design
  - enginetailor-acceptance
  - metal-profile-report
recipes:
  - written: step-reuse-skips-transformer-forwards-with-near-linear-latency-gain (WIN); step-reuse-ratio-needs-per-tier-semantic-review (CONDITIONAL)
  - consulted:
      - semantic-review-catches-what-numeric-gate-passes (held: full-output semantic review + off-switch control)
      - chunked-prefill-bf16-tiling-breaks-bit-exactness (held: pre-register tolerance protocol)
      - mlx-lazy-node-construction-is-not-submission (held: mx.eval boundary)
      - mlx-first-eval-window-rusage-before-compile (held: first-eval page faults)
      - qmm-bm64-doubles-weight-tile-reuse (scope: same target, separate branch, not in baseline)
raw_evidence: local (experiments/qwen-image21-step-cache-20261106/runs/ and evidence/, gitignored)
project_checkpoint: unavailable (read:project scope missing)
smoke: FAIL (pre-existing, unchanged by this work): exactly one dead import — enginetailor.models.qwen35_dlite.engine: ModuleNotFoundError: No module named 'mlx_lm'; no interpreter on this host has mlx_lm (round 6 recorded the same). All recipe schema + INDEX checks passed, including both new step-reuse recipes; no new failures from this change. tests/test_step_cache_runtime.py 13/13 PASS; tests/test_experiment_records_untracked fails on 10 pre-existing tracked-but-ignored minicpm5 records (none from this work)
---

# META — #195 Round 10（step-cache / TeaCache ratio scan）

见同目录 `RESULT.md`。判定 = **`KEEP`（owner override，默认 `r=0.25`）**：
两分辨率配对收益稳定（−24.39% / −24.36%），四例五维 3/4 PASS，owner 以
comment 6681781739 接受 0.25 档并默认启用，覆盖本轮 STOP 判定；PR 非
`archive_only`。**已知限制**：poster-zh-1024x576 局域化伪影（hottest 12.74>8、
top1% 能量 0.856，基线已验证），处置 = 质量投诉时先用
`QWENIMG_STEP_CACHE_RATIO=0` 回滚。0.5 从不作默认（0/4）。运行时入口在
`experiments/qwen-image21-step-cache-20261106/`（`generate.py` /
`run_image.sh`，默认 0.25，env/CLI 覆盖，`0`/`off`/`none` = stock，均经
运行时实证 RGB）；trusted exact-only collector/gate 未改动。trace /
receipts / PNG / `.trace` bundle 留在本地 run archive。重开 = 新预注册
<0.25 档位的完整四例 + AB/BA + 新档位时间线（见 RESULT §10）。
