---
slug: qwen-image21-round31-demo-path-20261110
title: 第 31 轮 text-K/V 缓存零配置 demo 路径（suite 跑完，结论从缺）
verdict: DROPPED
summary: 23 个 receipt 全部 ALLDONE；恢复分析显示 warm 会话 512 −7.50% / 1024 −1.48%、parity 与 peak PASS；首轮被兄弟线锁竞争污染，RESULT 从未填写，KEEP 由长驻形态线交付。
date: 2026-11-17
issue: 463
originating_issue: 261
round: 31
base: 3e5bf676
archive_only: true
source_worktree: /Users/haiyan-mini/src/EngineTailor/keep-continuation-d1863d2d688d
---

# RESULT — round-31 零配置 demo 路径（归档时补分析）

## 这次实验是什么

#261 第 31 轮：在**零配置** `apxinf generate-image` 完整命令路径上，验证
round-30 跨请求 DiT text-K/V 磁盘缓存（默认开）的端到端收益。会话 =
seed42 首绘（miss+store）→ seed43/44 重掷（hit），512² 主档 + 1024×576 副档；
CACHE / ROLLBACK(KV=0) / ANCHOR 三臂，ABBA：cache1 → rollback1 → anchor →
rollback2 → cache2。兄弟线同时测长驻形态（`qwen_image_loop`）。

## 实际结果

suite 跑完并打印 `ALLDONE`（23 个 receipt，最后一次 06:13）。原 `analyze_round31.py`
在 pairing 行有一个格式化 bug（`f(wa-wb,1):+`），当年没写出 `analysis.txt`；本轮
归档时用 2 行等价修复重跑，得到 `evidence/analysis-recovered.txt`（原脚本未被修改，
补丁见 `evidence/analysis-recovery.patch`）：

- **F1 parity PASS**：512² 三种子各 5 臂 PPM md5 逐字节一致；1024×576 两种子各
  4 臂一致。跨轮锚 512/s44 `e3dd4e2b…` ≡ round-30 锚，PASS。
- **F2 peak PASS**：KV 命中请求 5.70 GiB，plain 请求 6.24 GiB（−0.54 GiB）。
- **warm 会话（cache2 vs rollback2）**：512² 3 种子 −8.1/−9.1/−9.1 s，会话
  **−26.4 s（−7.50%）**；1024×576 −7.5/−1.6 s，会话 **−9.1 s（−1.48%）**。
- **首绘会话（cache1 vs rollback1）**：512² **+20.0 s（+4.79%）**，
  1024×576 −12.7 s（−2.09%）。首轮受兄弟线 Metal 锁排队污染（cache1 的
  `lock_wait_s` 为 564–591 s，anchor/rollback1 为 0），load 段被抬高；
  control（rollback1 vs rollback2）+39.8/+21.8/+3.8 s，F5 cluster spread 16.0%
  远高于 round-30 的 1.7% 控制带，说明首轮不可作为干净配对。
- 因此：warm returning-user 形态的收益方向与量级都复现了 round-30 KEEP，
  但首绘/store 成本与污染使完整 ABBA 判决无法从这套数据给出。

## 为什么没合、为什么删

- 本线 RESULT 的判定节从未填写；任务在 suite 结束后结束，没有 archive PR。
- 同一轮的 **KEEP 结论由长驻形态线交付并已合入**：`EXPERIENCE.md` 第 31 轮行 +
  `runs/qwen-image21-round31-demo-loop-20261110/` +
  `experiments/qwen-image21-round31-demo-loop-20261110/`。本零配置线的独有结论
  只是“warm 会话同样复现”，不改变已合入行为。
- 引擎零改动（HEAD `4a1cdda6` 是 `origin/main` 祖先），删除不丢代码。

## 归档与删除

`evidence/`（79 文件，25 MiB）：`experiment/` 原始 suite（PLAN、RESUME、两个
脚本、23 个 receipt、image.ppm、suite.log、run.log）、`original-runs-META.md`、
恢复分析 `analysis-recovered.txt` 与补丁；`SHA256SUMS`。
