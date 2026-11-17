---
run: round105c-decode-traffic-20261117
issue: 493
round: 105-C
kind: 纸面搬运账 + 候选定价（零设备；无新测量、无模型加载、无锁、无生产代码改动）
device_runs: 0
device_time: 0 s（本轮没有任何设备命令）
lock_held: 未取（零设备）
base: fb110059
verdict: CLOSE —— 一步 KV 115 MB（不是 14.4 MB），占一步 1.53% 字节 / 2.9–3.9% 时间；最好的可授权候选折算上界 ≤1.83%
date: 2026-11-17
---

# META — 第 105-C 轮：`sdpa.decode.d256` 的搬运削减

## Scope

issue #493 要求：先算账（Part A）、再给候选上界（Part B）、最后预登记判据并明确做/不做
（Part C）。纪律：**不许「提速 decode SDPA 内核」**（#488 已证它不是内核问题）、不改
oracle/gate、零设备优先、上设备 ≤20 分钟。

本轮**零设备**：没有模型加载、没有 gate、没有取锁、没有新增测量。产物是
`experiments/round105c-decode-traffic-20261117/traffic_account.py`（纯 stdlib 算术）+
`runs/round105c-decode-traffic-20261117/{RESULT.md,META.md}`。

## 输入（全部是仓内已合并证据，没有一件是本轮测的）

| 用途 | 路径 |
|---|---|
| 单元定义、几何、理想流量口径 | `experiments/mlx-op-utilization-20261117/probe_ops.py:686-688`、`PLAN.md:171` |
| `sdpa.decode.d256` 实测锚（Tkv3514：14.4 MB / 38.0 GB/s / 39.2% / 同尺寸基 118.1%）、带宽平台 96.7 GB/s、同尺寸基口径 | `runs/mlx-op-utilization-20261117/RESULT.md:84,88,233,280-294` |
| m4a012 的一步驻留量（GPU MLP 份额 3.23 GB、ANE 3.2 GB）与「gate 每次现解码」 | `enginetailor/models/clef_flash/README.md:70`、`m4a012.py:2148-2151,2161` |
| Clef 注册负载**无 decode**、单次前向 ≤4096 | `EXPERIENCE.md:3`、`enginetailor/models/clef_flash/contract.py:13` |
| Clef 单次前向的 SDPA/attention 占比（prefill） | `runs/clef-attention-direction-20261112/RESULT.md:22,99-102`、`runs/clef-short-context-breakdown-20261112/RESULT.md:168-172,215-225` |
| 两条既有 KV 压缩账（效率 29% / 100%） | `EXPERIENCE.md:718`（m1pro-kv-fp8-or-int8）、`:794`（minicpm-decode-longoffset-int8-scoped） |
| clef lane 自己的 A/A 地板（0.77/0.37/0.48%）与 1.25% domain floor | `docs/PROGRESS.md:201-203,210` |
| 唯一一条 decode 步分解（0.6B/M4，host 65.69%） | issue #476（第 101 轮） |

issue 点名的「#229/#443/#101 的账本」逐条核过：**#229/#443 是 Jev prefill 的
GPU+ANE lane 分解**（方法可借，形态不是 decode），**#101 在仓里是 Humanize worker
的 issue，不对应 lane 账**；按轮次对应的 decode 步账是 **#476（第 101 轮）**，它是
0.6B 模型的 host/提交层分解，不含 KV 占比。**没有 Clef 的 decode 步账可引**，原因见
RESULT §2.1；因此分母用 frontier 文档化的驻留量做纸面下界，并在 RESULT 里标明
「是下界、不是测量」。

## Method

- 纯算术：`KV = 2·HK·Tkv·D·2 B = 4096·Tkv`；`Q = out = H·D·2 B`；一层一次调用的
  理想流量与 #488 同口径（复算 3514 档 = 14.4097 MB，对上 14.4 MB）。
- 一步 = 8 个 full-attention 层（32 层 = 8 full + 24 GDN），即 8 次同形状调用。
- 分母 = 一步必须读的权重：GPU MLP 份额 3.23 GB + GDN/attention 投影 1.095 GB（q4 g64）
  + ANE 3.2 GB = **7.525 GB**；B=1、无跨 token 复用。按 96.7 GB/s 得 77.8 ms 下界。
- 两个占比口径都报：**字节基**（1.53%）与**时间基**（3.90% 含提交 / 2.86% 扣提交地板），
  因为小尺寸 op 的速率（38.0 GB/s）只有平台（96.7 GB/s）的 39%，时间占比自然大于字节占比。
- 候选上界 = 占比 × 削减比例（8-bit KV 16→8.5 bit = 46.9%；4-bit g64 16→4.5 bit =
  71.9%；改 KV heads = 50%），再乘两条既有账本的「实际/理想」效率（29–100%）得到实际带。
- 预登记判据：decode TPOT ≥3% + 注册 gate 通过 + 8 个 Tkv 档逐档无回归。

## Counts

| 项 | 值 |
|---|---|
| 设备运行 | 0 |
| 取锁 | 0 |
| 模型加载 / gate | 0 / 0 |
| 生产代码 / oracle / gate 改动 | 0 |
| 新增文件 | 3（1 脚本 + RESULT + META） |
| 覆盖的 Tkv 档 | 4（512/1024/2048/3514）+ 硬上限 4096 的交叉点 |
| 候选 | 5（C1–C5） |

## 判定

**CLOSE**（三条独立理由，任一成立即够）：

1. 该 target 的注册负载**没有 decode**（单次前向，≤4096 token，无 KV cache）——没有
   可测的 before，也没有解码质量门。
2. 最好的可授权候选（C1，8-bit KV）e2e 折算上界 **1.83%**（时间基）/ **0.72%**（字节基），
   低于预登记的 3% 门；字节基触发 issue 的「<1% → CLOSE」。
3. 按两条既有 KV 账的效率（29–100%）折算，实际带 0.53–1.83%，与 clef lane 自己的 A/A
   地板 0.37–0.77% 同量级，不值得为此花 5 块 ABBA。

**重新打开的条件**：出现注册的 decode 度量与解码质量门，且 KV 占比 ≥6%（Tkv ≥ 约
15K，超出当前 4096 上限），或换到 KV 占比本来就大的形态。

## 未做 / 未测（明确登记）

- 没有实现 C1/C2 的 KV 量化，**精度完全未测**；MLX 0.32.3 有 `QuantizedKVCache` 与
  `quantized_scaled_dot_product_attention`（两次 `mx.quantized_matmul`，无 fused
  原语）只是「可做」，不是「可接受」。
- 没有测任何 Clef decode 步；7.525 GB / 77.8 ms 是纸面下界。
- 没有改 oracle / gate / 生产代码；没有取 Metal 锁（零设备）。
- `python -m enginetailor.smoke` 在本机 3.9.6 下本来就红（110 个 import 失败，108 缺 torch /
  1 缺 tomllib / 1 处 `itertools.pairwise`）；加文件前后 `FAIL` 行逐行 `diff` 为空。
