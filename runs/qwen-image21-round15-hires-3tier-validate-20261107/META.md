---
slug: qwen-image21-round15-hires-3tier-validate-20261107
round: 15
issue: https://github.com/qhy991/EngineTailor/issues/210
branch: agent/qwen-image-highres-resume-247c9ad1e967
base_commit: 0d18928
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 512x512 / 1024x1024 / 1328x1328, 40 steps, guidance 1, linear, low_ram, seed 42, prompt composition-en; fresh-process before/after per tier
lever: 高分辨率 + 长 prompt 方向收敛判定（before = QWENIMG_QMM_BM64=0 + step-cache 关；after = tip BM64 默认开 + step-cache r=0.25）；1328² 首次测量
verdict: KEEP（三档验证数据，archive_only）+ 方向收敛 NOT-WORTH
effect: process −26.2%/−26.3%/−24.6%、generate −26.4%/−26.4%/−24.6%（512²/1024²/1328²）；1328² 首测 before 1610.17 s → after 1214.46 s，peak 5.58 GB、Swapouts +0、VAE 占比 1.3%；1328² BM64 tiled 0/461 全回退 → 增益纯 step-cache；RGB 与 round-6 stock / round-11 组合基线冻结值逐字节一致（512²/1024²）
archive_only: true
started_utc: 2026-11-07T02:03:01Z
finished_utc: 2026-11-07T05:43:44Z
skills:
  - enginetailor-measurement-design
  - enginetailor-profiling
recipes:
  - consulted:
      - attention-effective-tflops-prices-the-kernel-route
      - vae-tile-removal-saves-little-at-image-scale-while-tripling-peak
raw_evidence: local (experiments/qwen-image21-timeline-m4-20261105/runs/r15-combined-3tier/, gitignored)
---

# META — #210 Round 15（三档分辨率 fresh-process before/after + 收敛判定）

见同目录 `RESULT.md`。判定 = 三档验证数据 **KEEP（归档）** + 「高分辨率
1024²/1328² 路径 + 长 prompt encoder + 组合」方向 **NOT-WORTH（收敛）**：
组合栈（BM64 + step-cache 0.25）三档 generate −24.6% ~ −26.4%，1328² 首测
无新触发条件（VAE 1.3% < 5%，peak 5.58 GB 持平 1024²，Swapouts +0）。

关键边界：BM64 在 1328² 因 tile 合法性全回退（tiled 0/461），该档增益纯
step-cache；per-step 缩放 ×1.85（1328²/1024²）略超线性但与 attention 占比
一致。下一候选：text-encoder 磁盘 I/O prefetch 重叠（round-14 标价 ~5.8 s，
位级安全类）；新 backlog 条目：BM64 padded-M 扩展到 1328²（~−1.9% 类比，
与 text_cache Q4→MPP 并案）。
