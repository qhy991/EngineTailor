---
slug: round142-ane-share-default-20261120
title: 第 142 轮：68.5% 保持 opt-in——默认化被 gate 基础设施缺失阻塞
kind: decision / paper（无设备测量、无运行时默认改动）
device_runs: 0
gate: NOT_RUN（m4 `DATA_ROOT` 缺失、deadline 已过；本轮不主张 gate 验收）
issue: '#601'
pr: '#602'
related: '#599（判定性 A/B）、#594/#596（short5 测不出）、#343 §6.1/#348（J1–J7）、#306（68.5% 方向）、#309（length × domain 网格）、#300/#301（`CLEF_ANE_INT8` opt-in 开关）、#601（owner 决策）'
---

# 第 142 轮：68.5% 保持 opt-in

- 起点 = `9ea8e564`（`main`），本轮最终 head 见 PR #602。
- 本轮只做**代码/纸面**：零设备测量、零阈值改动、**默认值不动**。
- 一句话：owner 在 #601 决定不把 `7168` 做成默认；它保持 opt-in，默认仍是
  `5632/1248`。默认化被三条 gate 缺口阻塞；`DATA_ROOT` 经核查不可重建，
  因此按 #601 的选项 4 永久停在这里：方向已验证（opt-in 可开），默认不动。

## 0. 结论表

| 项 | 结果 |
|---|---|
| 默认 `_ANE_INT8` | **仍是 5632**（`5632 + 1248 = 6880 / 12288 = 55.99%`） |
| 68.5% | **opt-in**：`CLEF_ANE_INT8=7168`（`7168 + 1248 = 8416 / 12288 = 68.49%`） |
| 78.125% | **opt-in**：`CLEF_ANE_INT8=8352` |
| GPU-only 回滚 | `CLEF_ANE=off` |
| #599 证据 | `inventory-064-zh`（T=1873，1024–2047 段）中位 **+9.72%**，5/5 block 正，A/A 地板 3.61%，符号 p=0.031 |
| 默认化阻塞 ① | 注册 gate `qualify` / `gate.faithful` / `controls` / `bench.paired` = **NOT_RUN**（`DATA_ROOT(m4)` 缺失 + deadline 已过） |
| 默认化阻塞 ② | 幅度下界只到地板：最小 block **+3.54%** vs 地板 **3.61%**；均值 t95 下界 +3.48% |
| 默认化阻塞 ③ | 542 请求 / 2386 问注册语义复核 **未跑** |
| `DATA_ROOT` 重建 | **不可**：campaign 目录与四个 pinned bootstrap 脚本在 repo、git 历史、本机 checkouts、Spotlight、T7 备份/归档里均无副本；且 hash-pinned `BINDINGS` 与硬编码 deadline 仍会拒绝 |
| 处置 | **选项 4**：方向已验证（opt-in），默认不动，永久停在这里；重开需 owner 批准新 protocol/campaign |
| 本轮代码 | **默认零行为变化**；只改注释、测试断言、README/ledger 文档 |

## 1. owner 决策（#601 comment 7034342676）

> **决策：先不把这个做成默认。保持 7168 为 opt-in。**
>
> 不是因为方向不对——恰恰相反：5/5 块正、中位 +9.72%、符号检验 p=0.031，
> 这是今天这条 lane 最好的一次测量。问题在于「变成默认」这个动作的门槛和
> 「证明方向有效」的门槛不一样。
>
> ① 注册 gate 没跑——仓库的第一条法是它才是验收权威。
> ② 幅度下界只刚好碰到地板——最弱的一块在 A/A 地板之下；一个 opt-in 开关在
> 证据下界贴地时可以接受，一个默认值不行。
> ③ 注册语义评审没跑——默认值变化会改每一个请求的输出。
>
> 我要你做的：保持 `CLEF_ANE_INT8=7168` 为 opt-in，不改默认；把这三条缺口
> 写进 #601 的结论，明说「默认化被 gate 基础设施缺失阻塞」，而不是「默认化了」；
> 如果 `DATA_ROOT` 可以重建，那重建它、跑 gate、再回来；如果不可以重建，那这条
> 永久停在这里：方向已验证（opt-in 可开），默认不动。

本轮按这个决定执行。

## 2. 改了什么（以及没改什么）

**没改**：`_ANE_INT8` 的默认仍是 `5632`；运行时行为与 `main` 相同。没有新的
设备 A/B、没有 gate 运行、没有阈值/判据改动。

**改了**（文档/测试/记录）：

- `enginetailor/models/clef_flash/m4a012.py`：默认保持 5632；注释记录
  `7168` 是 #599 的 opt-in、以及为什么它没有被默认化（三条缺口）。
- `enginetailor/models/clef_flash/README.md`：默认 56.0%；68.5% / 78.125% 均
  opt-in；默认化阻塞条件。
- `enginetailor/models/clef_flash/engine.py`：注释把「默认切换」改为
  「#599 的 opt-in 7168 测量」。
- `tests/test_clef_flash.py`：默认断言回到 `(5632, 1248)`；保留
  `CLEF_ANE_INT8=7168` 与 `=5632` 的 opt-in 断言。
- `docs/PROGRESS.md`、`CAMPAIGNS.md`、`BACKLOG.md`、`EXPERIENCE.md`：
  当前状态改为「默认 5632，7168 opt-in」，并记录默认化被阻塞。
- 本文件。

PR #602 因此从「默认切换」改为「决策/证据记录」；它的运行时 diff 为零。

## 3. 证据（仍是 #599，本轮没有新测量）

#599 的 A/B：A 臂 `03f17029` 默认 5632/1248；B 臂 `a43eaa4d` +
`CLEF_ANE_INT8=7168`；4 条 A/A + 5 个 `AB BA AB BA AB` block，每臂 fresh
process，单 case `inventory-064-zh`（T=1873，`inventory/1024-2047`）。

| 项 | 值 |
|---|---|
| A/A 臂 | 5109.0 / 4924.4 / 5037.3 / 4938.6 ms；地板 **3.61%** |
| 5 block gain（1 − B/A） | **+17.32 / +3.54 / +10.50 / +7.56 / +9.72 %** |
| 中位 / 均值 | **+9.72%** / +9.73%（SD 5.03），**5/5 为正**，符号检验 **p=0.03125** |
| J3 逐 case 回退 | **−8.44%**（B 更快） |
| J4 parity `max|Δp|` | **0.000192**（门 0.035） |
| J5 timed-window swapout | 14 条保留臂 **全 0**；2 条 VOID 已按协议重跑 |
| J6 内存 | MLX 峰值 A/B **6.944 / 6.052 GiB**；进程 RSS **4.242 / 4.010 GiB** |
| J7 ANE cache | **64 → 64**，0 新增 |

**为什么这不足以默认化**：符号是决定性的，但量级下界只到地板附近（最小
block +3.54% ≈ 地板 3.61%；均值 t95 下界 +3.48%）；注册 gate 与 542 问语义
复核一次都没有跑。默认值影响每一个用户，不能建立在跑不了的 gate 上。

## 4. `DATA_ROOT` 重建核查（#601 要求 3）

m4 的 pinned 路径是
`/Users/haiyan-mini/Agent4Kernel/clef-m4-phase0-20261017/data`
（`protocol_contract.PROTOCOLS["m4"]["DATA_ROOT"]`）。逐项核查：

| 检查 | 结果 |
|---|---|
| 精确路径 | **不存在**（`ls` 报 No such file or directory）；`/Users/haiyan-mini` 下 6 层内无同名目录 |
| repo 工作树 | `campaigns/clef-flash9b-m4-ane-20261018/` **不存在**；`campaigns/` 只有 m1pro 与 m4-**transfer** 等目录 |
| git 历史 | `git log --all -- 'campaigns/clef-flash9b-m4-ane-20261018/**'` 为空；`git rev-list --all --objects` 里没有该 campaign 或四个脚本；`git log --all -- '*freeze-stock.py' ...` 为空。四个脚本从未进过本仓 |
| 本机其它 checkout | `/Users/haiyan-mini/Agent4Kernel/EngineTailor` 只有 **M1 Pro** 的 `freeze-stock.py` / `pin-environment.py`；`EngineTailor-research-archive` 无 m4-ane |
| Spotlight | `mdfind -name 'clef-flash9b-m4-ane-20261018'` 为空；`mdfind -name 'freeze-stock.py'` 只命中 M1 副本 |
| T7 备份 | `/Volumes/T7/Agent4Kernel-backup-20261105/{A-evidence,B-code}` 的 campaigns 只有 M1 Pro 与 m4-transfer；无 m4-ane |
| T7 归档 tarball | `Agent4Kernel-archive-20261020/laptop/*.tar` 中只有 `graft-p1p2-20261018/mini/clef-m4-phase0-20261017/evidence/*`（计时证据），没有 `data/`、没有 `original/outputs.jsonl`、没有四个脚本；对全部 6 个 tarball 的 `tar -tf` grep 均无 `campaigns/clef-flash9b-m4` / `outputs.jsonl` / 脚本名 |

即使“重新生成”一个数据根，也不是注册 gate：

- `BINDINGS` 对 `campaigns/clef-flash9b-m4-ane-20261018/bootstrap/` 下的
  `freeze-stock.py`、`pin-environment.py`、`pin-snapshot-inventory.py`、
  `lock-requirements.py`、`environment.json`、`snapshot-inventory.json`、
  `original/{identity,manifest,outputs}.jsonl` 等逐项钉了 sha256；
  `validate_bindings()` 会逐项比对。没有原脚本内容就无法重现这些 hash。
- 硬编码 `DEADLINE = 2026-10-11T09:24:14+00:00` 已过；`gate.py` /
  `bench.py` / `reassess_gate.py` 都会调用 `remaining_seconds()`，它直接
  `raise ValueError("campaign deadline has passed")`。这是独立于数据根的第二个
  硬阻断。

结论：**不能重建、不能按注册 gate 跑**。要让 +9.72% 变成默认，正确路径是
owner 批准 **新的 protocol/campaign**（新的 deadline、新的绑定与数据根），在
32 GiB 级主机上重新冻结 stock 并完成 542 请求语义复核；那不是“恢复旧 gate”，
也不在本轮授权内。

## 5. 边界（不要外推）

- **0–511（short5）**：效应 +0.18% < A/A 地板 3.02%，是 **「测不出」**
  （#594/#596），不是「没有收益」；不要用 short5 作判定路径。
- **1024–2047**：只有 `inventory-064-zh` 一个 case 的 case-level 读数。
- **2048–4096**：本机 16 GiB 上两次三连 VOID 后 `RuntimeError`；是 host
  limit，不是测量结论。
- **注册 8 例 KEEP/STOP**：未交付；`inventory-128-en`（T=3514）需要 32 GiB。

## 6. 还缺的 gate 项（一条都没有被本轮关闭）

1. 注册 gate `qualify` / `gate.faithful` / `controls` / `bench.paired`：
   **NOT_RUN**（`DATA_ROOT(m4)` 缺失 + deadline 已过）。
2. 542 请求 / 2386 问注册语义复核：**未跑**（配对冻结 stock 基线只在缺失的
   `DATA_ROOT` 里）。
3. 注册 8 例 timing/质量矩阵：未跑（`inventory-128-en` 需 32 GiB）。
4. 2048–4096 段：host limit。
5. GitHub Actions 的 `smoke` / `issue-contract` job 未启动：check-run
   annotation 为 **账号计费/额度** 问题（"recent account payments have failed
   or your spending limit needs to be increased"），不是代码失败；PR #600 与
   `main` 上同样。CI 不能替代上述证据。
6. 本轮没有新的设备默认 A/B；也没有把 #599 的单 case 读数变成方向 KEEP。

## 7. 验证（本轮实际跑的）

- `python -m unittest tests.test_clef_flash`：**85 tests OK**，包括默认
  `(5632, 1248)`、`CLEF_ANE_INT8=7168` opt-in、`=5632` 默认和
  `_down_chunks(5632)=2×2816`。运行环境是 Clef 的 MLX/coremltools 运行时
  （该环境无 pytest；仓库 pytest venv 缺 `mlx_vlm`/`PIL`/`coremltools`，因此
  用本地 pytest import shim 收集 `unittest`；测试本身没有 pytest fixture）。
- `TORCH_COMPILE_DISABLE=1 python -m enginetailor.smoke`：**SMOKE PASS**。
- `python scripts/check_ledger_archive.py`：263 campaign rows / 154 metric rows，
  **0 violations**；`tests.test_ledger_archive` 9 tests OK。
- `git diff --check`：干净。
- GitHub PR checks：见 §6 第 5 条（账号计费，zero-step）；本地检查全过。
- **没有**跑设备 A/B、gate、qualify 或语义复核。

## 8. 处置与重开条件

- **处置**：默认保持 `5632/1248`；`7168` 保持 `CLEF_ANE_INT8=7168` 的 opt-in；
  `8352` 保持 opt-in；`CLEF_ANE=off` 是 GPU-only 回滚。默认化**永久停在这里**
  （#601 选项 4），不是“待办”。
- **重开条件**（任一）：
  1. owner 批准新的 protocol/campaign（新 deadline、新数据根与绑定），在
     32 GiB 级主机上重跑注册 gate + 542 请求语义复核；或
  2. 找到与 pinned `BINDINGS` 逐位吻合的旧 `DATA_ROOT` 备份（四个脚本 + 冻结
     stock 输出 + 环境清单），并同时由 owner 处理已过期的 deadline。
- 在上述任一发生之前，不得把 68.5% 写成默认、方向 KEEP 或全段收益。

## 9. 文件

- `enginetailor/models/clef_flash/m4a012.py` — 默认仍 5632；注释记录 opt-in
  与三条缺口。
- `enginetailor/models/clef_flash/README.md` — 默认/opt-in/回滚与边界。
- `enginetailor/models/clef_flash/engine.py` — 注释只说明 split 可变。
- `tests/test_clef_flash.py` — 默认 5632 + 7168/5632 opt-in 断言。
- `docs/PROGRESS.md`、`CAMPAIGNS.md`、`BACKLOG.md`、`EXPERIENCE.md` —
  决策与当前状态。
- `runs/round142-ane-share-default-20261120/RESULT.md` — 本文件。
