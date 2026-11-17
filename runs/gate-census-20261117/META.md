---
run: gate-census-20261117
issue: 471
round: 99
kind: read-only census (no test/source changes, device_runs: 0)
base: 8b809f7c
date: 2026-11-17
---

# #471 第 99 轮：仓内「门」的普查

本轮只回答一个问题：**仓里的守卫测试（门）有哪些在 `main` 上其实是红的，或者根本跑不起来？**

- 不改 `tests/`、`enginetailor/`、`orchestrate/`、`scripts/` 的任何字节；
- 不修红门，只分类（真缺陷 / 门过时 / 无法运行）；
- 零设备：不加载模型、不取 Metal/CUDA 锁、不跑 gate/bench；
- 唯一产物是 `RESULT.md` 里的三张清单与证据；原始逐文件结果保存在本目录
  `evidence/`（gitignored，仅本地留存）。

基线：`8b809f7c`（`origin/main`，2026-11-17）。工作树 `git status` 全程干净。
