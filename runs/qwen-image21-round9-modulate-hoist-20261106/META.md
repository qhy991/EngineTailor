---
slug: qwen-image21-round9-modulate-hoist-20261106
round: 9
issue: https://github.com/qhy991/EngineTailor/issues/194
pr: https://github.com/qhy991/EngineTailor/pull/196
branch: agent/elementwise-fusion-cef461deb204
base_commit: 09eaaec
candidate_commit: 6bf7a7cd0ea49e0ce30bae0f6125612804406c1d
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 512x512 (perf ABBA) + 1024x576 (unmeasured), 40 steps, guidance 1, linear, low_ram, seed 42, composition-en; structure pair 12 steps; pilot handover step-cache 512x512 ratio 0.25
lever: elementwise fusion — hoist the 4 block-shared modulation elementwise terms ((1+scale1/2), tanh(gate1/2)) out of the 32-block loop (128 same-input term evaluations/step -> 4)
verdict: STOP
effect: 512x512 paired AB/BA process +0.755%/+0.003% (geomean +0.378%, candidate slower), generate geomean +0.366%; failed the pre-registered all-positive >=1% admission; RGB bit-exact on all arms (dc5154...), device peak 5.81 GB flat, structure-pair GPU busy -0.14% over 12 steps (graph unchanged: whole-step mx.compile already dedups the repeated terms)
archive_only: true
started_utc: 2026-11-06T04:55:00Z
finished_utc: 2026-11-06T07:30:00Z
skills:
  - enginetailor-engine-design
  - enginetailor-profiling
  - metal-profile-report
  - enginetailor-acceptance
  - dsh-superagent-github
recipes:
  - appended-transfer: residual-add-norm-fusion
  - consulted:
      - residual-add-norm-fusion (held: launch-cut is sub-linear under a graph)
      - qk-norm-rope-fusion-under-graph (held: all-positive >=1% admission)
      - adarms-modulation-table-precompute (scope: GEMM weight traffic, not elementwise)
      - geglu-frontend-fusion-sm87-compute-floor (held: price the ceiling first)
      - semantic-review-catches-what-numeric-gate-passes (applied to pilot handover)
      - mlx-first-eval-window-rusage-before-compile (not applicable)
raw_evidence: local (experiments/qwen-image21-modulate-hoist-20261106/runs/, gitignored; step-cache pilot in experiments/qwen-image21-step-cache-20261106/runs/)
project_checkpoint: unavailable (read:project scope missing)
smoke: FAIL (pre-existing mlx_lm missing in qwen35_dlite.engine; unrelated)
---

# META — #194 Round 9（elementwise fusion / 共享 modulation 元素级复用）

见同目录 `RESULT.md`。本 PR 只归档结论、recipe transfer 与装置改动；
trace / receipts / PNG / `.trace` bundle 留在本地 run archive。

**方向修正**：本票原选 step-cache（05:18Z 评论），测量期间发现 #195 已是
step-cache/TeaCache 专轮且对方 worker 正在出数 → 本票停止 step-cache 后续测量，
把已得 512 试点（process geomean −23.09%，reviewed-tolerance-v1 数值四门过，
Vision 语义代理 pass，方法学局限已披露）作为独立早期交叉验证移交 #195；
重选候选池 #1 elementwise fusion 并在**任何 elementwise 测量之前**于 #194 预登记
（评论 `6678595557`）。

**装置修复随 PR**：`crosscheck.py --expected-rgb`（修复 `analyze_all.sh` 的
EXPECTED_RGB 管道）+ foreign-row 审计补齐（#189 parse_signposts 跳过修复的另一半；
系统 signpost 审计计数不再当 integrity failure，own 行仍强制）。
