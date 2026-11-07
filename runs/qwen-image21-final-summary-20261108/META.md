---
slug: qwen-image21-final-summary-20261108
round: 20
issue: https://github.com/qhy991/EngineTailor/issues/225
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 汇总轮（无新测量）；口径与 baseline_pin 沿用 round-18（composition-en / seed 42 / 40 步 / guidance 1 / linear / low_ram；generate 进程内秒数）
lever: 无（收尾总结）：最终相对 L1 数字表 + 上游/我们归因 + STOP 清单 + 剩余空间判断 + 复现入口 + CAMPAIGNS/BACKLOG 状态提议
verdict: 见 RESULT.md（KEEP，archive_only）
archive_only: true
started_utc: 2026-11-07T23:25:00Z
finished_utc: 2026-11-08T00:00:00Z
skills:
  - enginetailor-hillclimb
  - enginetailor-measurement-design
recipes:
  - consulted:
      - attention-effective-tflops-prices-the-kernel-route（round-8 ANTI，剩余空间判断沿用）
      - vae-tile-removal-saves-little-at-image-scale-while-tripling-peak（round-11 ANTI，同上）
      - qmm-bm64-doubles-weight-tile-reuse（round-6 WIN，归因沿用）
      - step-reuse-ratio-needs-per-tier-semantic-review（round-10 CONDITIONAL，r>0.25 关闭判断沿用）
raw_evidence: 无新增（仅引用 runs/qwen-image21-round6..19 各已合并 RESULT/锚表与其本地 gitignored receipts）
notes: 数字可追溯性规则——凡引用 round-14（0b4fd318）/round-17（abb623c4）的数字只作该杠杆自身配对 δ，不与 baseline_pin 上的 round-18 数字相加（round-18 §4 作废声明）。1328² 各档口径在 SUMMARY §1/§7 单独标注。
---

# META — #225 Round 20（优化线收尾总结）

见同目录 `RESULT.md` 与 `SUMMARY.md`。
