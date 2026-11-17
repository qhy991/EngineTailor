# ASR/M2 40-quartet A/A — 定稿预登记与执行模板（本轮不测量）

状态：**预登记已定稿；`device_runs: 0`；本轮不测量。**
owner 2026-11-17 决定：**暂缓 40-quartet A/A**，不把 `haiyan-air` 当测量机（常驻工作机、
在用电池、不能保证接电+空闲 2 h）。本目录只把预登记与 collector 模板整理成可评审状态；
未来若确有 M2 测量需求，按 `PLAN.md` §8 的「可中断小批次」方案 + 资源门槛，等有接电
窗口并获单独授权后再跑。

`PLAN.md` 是判据先于数据的预登记；`collect_n40.py` 是可直接部署到 M2 测量机的
collector 模板。没有 RESULT、没有任何设备数字。

## 文件

| 文件 | 用途 |
|---|---|
| `PLAN.md` | 第 107 轮 #500 的预登记：40-quartet 采样方案、统计量、`usable` 计算、主机前提、PASS/FAIL/BROKEN 规则、红线；§8 条件性可中断小批次方案 |
| `collect_n40.py` | 由 `24h-shared-view-aa` 的 collector 改 n=40；含 `usable` 计算；已做零设备合成数据测试 |

## collector 来源与改动

原始 collector：`runs/asr-m2-24h-shared-view-aa/evidence/evidence/collect.py`
（SHA256 `343b9aa50d9a0ce7a3ef2236e9c14af022f71a922c738cf0b922f48d57f7598e`，
n=10 的 shared-view stock/stock A/A，已完整运行并 FAIL）。

`collect_n40.py` 的改动（无 runtime/oracle/gate/bench/suite 改动）：

- `plan`/`analyze`：quartet 10 → 40；arms 40 → 160；rows 240 → 960；df 9 → 39；
  critical t 1.8331129 → **1.684875**；per-case n 20 → 80；estimator 文本。
- 时间预算：deadline 95 → 165 min；准备后最少剩余 75 → 140 min。
- 证据增强：每个 arm 记录 `host_start`/`host_end`（loadavg、vm_stat、swap），
  用于把逐 arm 延迟与主机负载关联；不改变测量路径。
- **`usable` 计算（定稿新增）**：内嵌逐字复制 pinned `rank_stats.py`
  （SHA256 `f355f307ede4602ebfd8e25343ac0833e19775eea8e149d7314feae974006257`）
  的 `wilcoxon_greater`/`_null_counts`；对 40 个 quartet 的聚合 + 6 个 per-case
  配对 log 比做 14 个 exact one-sided Wilcoxon tests，`directional_neutral =
  min(p) > 0.05/14`；再加 90% 聚合半宽 `H_ratio <= 2%` 的 `resolution_ok`；
  `usable = directional_neutral AND resolution_ok`，只在 160 arms 完整时计算。
  详见 `PLAN.md` §1.3。
- 其余（shared-view source namespace、707-parameter observer、precheck、gate/score、
  raw 写入、singleton lock 外置）保持不变。

> 新 set 是**新预登记**，不是旧失败 set 的重画；旧 40 arms 不 pool/append/重采样。

## 零设备验证（本 commit 内可核）

- `python3 -m py_compile collect_n40.py` PASS。
- 合成数据（不加载模型、`device_runs: 0`）跑 `analyze()`：
  - 中性 A/A（40 quartets，±2% 样本噪声）→ `usable=True`，`p_min=0.031 > 0.05/14`，
    `H_ratio=0.0021`；
  - 聚合 +15% 方向信号 → `usable=False`（`p_B_slower=9.09e-13`）；
  - 单 case +12% 方向信号 → `usable=False`（该 case `p_B_slower=9.09e-13`）；
  - `wilcoxon_greater([1,2,3])=0.125`、`wilcoxon_greater([0,0])=1.0`（已知值）；
  - 结果：`TEST_OK`。
- `.github/scripts/issue_handoff.py` 本地解析：`owning_issue=500`，
  `Blocks='None.'`、`Blocked by='None.'`，references 为空 → issue contract PASS。
- PR 的线上 `issue-contract`/`smoke` 两个 check 在 2–3 s 内失败且 job log 404
  （job 未启动），与 #502 记录的 GitHub Actions 计费失败一致；不是本 PR 的代码失败。

## 未来窗口的运行前置（完整清单见 PLAN §2；本轮不跑）

1. 专用/可保证 AC + 空闲的 M2 测量机（`applegpu_g14g`）；**`haiyan-air` 已排除**。
2. 注册环境：Python 3.12.14 + `environment.lock`（MLX 0.31.2 等）——已在 Air 上重建，
   但本轮不作为测量依据。
3. 磁盘 ≥ 8 GiB；全局 Metal lock 空闲。
4. 目标 source worktree 在 `b63d5d6f`，`campaigns/qwen3-asr-m2-12h-20261007/reference/`
   与 frozen originals 可用。

## 若只有短/不确定的接电窗口：PLAN §8

5 个 batch × 8 quartets（32 arms），单 batch ≤30 min；batch 是单位，中途中断 → void，
不 resume；默认无替换 batch；只有完整 5 batches 才进入 n=40 分析。资源门槛：
AC + battery ≥30% 缓冲、全局 lock + 无其它 Metal 工作、swapouts ≤1024 MB / swap 增长
≤256 MB、无 thermal warning、磁盘 ≥8 GiB。跨 session 合并需要另一个估计量 + owner
批准，不在本预登记内。
