---
run: round92-c3-ledger-20261116
issue: 447
round: 92
kind: paper-code / archive_only
device_runs: 0
lock_held: none
base: d4d1a284
date: 2026-11-16
---

# #447 第 92 轮：C3 余量账本核对 + SDPA 几何探针预登记（零设备）

> 本轮按 issue 原文只做**纸面/代码类**工作：不加载模型、不取 Metal 锁、不建 ANE 包、
> 不跑 gate/bench、不改 `enginetailor/` 任何源码、不写 KEEP/STOP 或验收声明。
> 文件只新增本目录的 `META.md` 与 `RESULT.md`。

## 0. 本轮要回答什么

第 91 轮（#445）把 C3 的**投影 GEMM 路线**关闭，并把下一步写成：

> “剩下 25.2% + 11.7% 两个组还没定价，C3 整体未证明。下一轮若继续 C3，
> 应只对这两个组做同形状/同状态定价，不要再猜投影。”

第 92 轮的原文给了三个可选动作：**接着做完未完成项 / 整理合并清单 / 写探针设计**。
本轮把第 1、3 件合成一件：先核对第 91 轮引用的那份余量账本（它决定了“还剩多少要定价”），
再把核对后的对象写成一份**预登记探针设计**（设备运行留到有窗口的轮次）。

## 1. 证据来源（全部可追溯，零设备）

| 证据 | 位置 | 本轮怎么用 |
|---|---|---|
| 第 89 轮串行 inventory receipt | `/tmp/r229/out-1/report.json`（第 89 轮设备产物，host 侧） | 逐 unit 求和/中位；`inventory` 的 `g`、`mixer_rest` |
| 第 89 轮插桩源码 | `/tmp/r229/probe.py`（`make_inventory`） | 确认各字段的测量边界 |
| 第 89 轮 REPORT | `runs/jev-sublayer-overlap-20261116/RESULT.md` §7 | 被引用的 25.2%/11.7% 表 |
| #229 逐子层归因（A2） | PR #230（**closed**, archive_only）commit `88785f0f` 的 `runs/jev-m4-pipeline-scan/RESULT.md` 与 `probe/part_a2_attribution.py` | 每 unit 的 mixer 逐算子中位（conv/norm/recurrence/SDPA/o_proj） |
| 第 91 轮投影 GEMM 价 | `runs/round91-clean-window-20261116/RESULT.md` §2.2 | 同形状纯 fp16 GEMM 的已测中位 |
| op-atlas SDPA/norm/rope/conv 价 | `experiments/op-atlas-20261107/cells/`（tracked on main） | 同主机、同算子族的独立价格锚 |
| MLX 运行时产物 | `jev-m4-env` 的 `mlx.metallib` / `sdpa_blocked.h` / `sdpa_vector.h` | 判断 bd256 是否有融合内核（不是靠猜） |

## 2. 本轮判定规则（写在结果之前，避免事后解释）

1. **账本核对**：一个行项只有在能从某一份已测 receipt 用**单一、写明的口径**复现时才算数；
   复现不出来就写“不可复现”，并给出能复现的候选口径及差值。不把差额说成新测量。
2. **余量预算**：只用已测中位/求和做算术；**两种口径分别报**（A2 中位×unit 数、inventory 求和），
   不混用。跨 run 的 lane 缩放因子 `k = 1147.3 / 1645.3 = 0.6973` 必须显式写出。
3. **C3 判定**：C3 的门槛仍是第 90 轮的 **114.7 ms = 10% × GPU lane 1147.3 ms**。
   一项“可回收”必须有**同形状/同状态的实测地板**；没有地板的项只列未知，不算进合计。
4. **探针设计**：判据、arm、边界先落盘；设备运行前不改。本轮不运行。

## 3. 本轮明确不做

- 不重跑第 89 轮的四个 arm，不重测 A2，不重建 #230 的探针；
- 不打开/关闭 cell，不声称任何 C3 候选成立；
- 不处理 #170（它缺的是 owner 的合并动作，不是 worker 可自决的实现）；
- 不建 ANE 包、不加载模型、不取锁。
