---
run: round110b-minicpm-calibration-recheck-20261117
issue: 510
round: 110b
kind: A/A 校准源码级复核 + 10 块 usable/power 复算（零设备；只读本机找回的收据 + CPU 统计；无模型加载、无锁、无判据/源改动）
device_runs: 0
device_time: 0 s（本轮没有任何设备命令）
lock_held: 未取（零设备）
base: 5f2e06ab
verdict: AUDIT —— 找回的 `bench_longctx.py` 证实注册族是 6-cell/14 检验；10 块 M4 收据的 twin 两个 metric 都 usable，首次给出 6-cell power（TTFT 80% 约 0.265%，TPOT 约 0.410%）；M1 Pro 仍缺 raw blocks 与 host_check；撤回第 110 轮“归档 p_faster 互换”的误判
date: 2026-11-17
---

# META — 第 110 轮补遗：MiniCPM5 校准的源码级复核与 10 块 power

## Scope

issue #510 要求：磁盘 11 GiB 低于测量门槛，本轮做纸面/代码类，接着第 109 轮结论
做未完成项，不启动大内存测量。第 109 轮与第 110 轮留下的可做项里，唯一不依赖
M1 Pro/M2 主机的是：

1. 第 110 轮 §5.2 第 1 条：MiniCPM5 的注册 `usable` 族只能“推断”，因为
   `enginetailor/models/minicpm/bench_longctx.py` 不在 main；
2. 第 110 轮 §4.2 第 3 项：跑 `admission_power.py`——两个 lane 都没有完整收据；
3. 第 110 轮 §5.2 第 2 条：归档的 `p_faster` / `p_slower` 是否真的反了。

本轮把这三项都做了：从本机退役 checkout 找回模块与一份 10 块收据，纯 CPU
复核，并把第 110 轮那条 p 值误判撤回。**没有**碰 M1 Pro 的 raw blocks（不存在）、
没有 host_check（需要 M1 Pro 本机）、没有重跑任何候选。

## 判据（机械、可复核）

1. **族**：模块源码必须同时出现 `weights = {cell: 1 for cell in cells}`、
   `calibration=True` 与 `result["ttft_twin"]["usable"] and
   result["tpot_twin"]["usable"]`；缺一条脚本就拒绝运行，而不是继续算。
2. **usable**：用未改的 `skills/.../rank_stats.py` 对收据的 twin 对重算；结果必须
   与收据 `verdict.<metric>_twin.usable` 一致，并报告最小方向性 p 与最坏 cell。
3. **power**：用未改的 `skills/.../admission_power.py`，4000 draws、seed 0；
   报告假准入（gain=0）、各真增益的单次/两次确认准入、`calibration_usable_rate`，
   以及 80 % 交点的线性插值。
4. **方向**：`p_faster` 是“B 更快”的 p 值；用合成块（B=2A 与 B=A/2）先验证
   方向，再读归档，避免把“p 小 = 有方向”读反。
5. **零设备**：不 import MLX、不加载模型、不取锁、不改任何判据 / bench / gate /
   oracle / 生产源码；只写本实验目录与本 run 目录。

## 输入（本机记录；路径 + SHA-256）

| 用途 | 路径 | sha256 |
|---|---|---|
| 退役 MiniCPM5 bench 模块 | `~/Agent4Kernel/et-transfer-minicpm-verify-20261101/enginetailor/models/minicpm/bench_longctx.py` | `89161cf3…83f0cf` |
| 10 块六 cell M4 收据 | `~/Agent4Kernel/et-transfer-minicpm-verify-20261101/runs/minicpm-reverify-0323-primary-fixed-20261101b/evidence/aa/bench-longctx.json` | `7c63d292…6c8ac9e` |

两份输入都复制到 `experiments/round110b-minicpm-calibration-recheck-20261117/receipts/`
（gitignored）。模块的来历是本地 commit `92094db5`（2026-10-27 20:26 +0800），
四个 checkout 逐字节相同；**不是** M1 Pro run 的 `05e2b690` 的字节证明（该
commit 不可达，见 RESULT §1.3）。

## 复现

```bash
python3 experiments/round110b-minicpm-calibration-recheck-20261117/recheck.py
python3 -m unittest tests.test_experiment_records_untracked tests.test_release_is_scrubbed tests.test_ledger_archive
python3 scripts/check_ledger_archive.py
python3 scripts/build_run_index.py --check
```

脚本默认读 `receipts/` 下的副本，输出 `receipts/recheck.json`；可用
`--receipt` / `--module` 指回原始主机路径。固定 seed 0，重复运行逐字节一致。

## 边界

- 10 块数据是 **M4 mini 上的 MiniCPM5**，不是 M1 Pro；power 不能跨主机搬运。
- M1 Pro 的 raw blocks、Qwen3 M1 Pro 的 power、M1 Pro 的 `host_check` 仍然缺；
  21 条 STOP 的分类与 5 条 A/A 相关的重估范围不变。
- 本轮没有新的 timing 数；所有数字来自本机收据、`rank_stats` /
  `admission_power` 的重算，或归档 r2 的 10 块聚合。
- 第 110 轮 RESULT 不改；只在它的 META 加一条撤回 addendum。
- GitHub Project #1 的 tracking 更新需要 `read:project` scope；本 worker token
  只有 `repo/read:org/gist`，无法读写 Project。这一权限缺口不影响本报告判定。
