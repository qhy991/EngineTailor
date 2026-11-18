---
slug: dlite-prefill-m512-20261118
title: 第 125 轮：prefill 的真实 M 与 M 开关的关闭（#554）
verdict: PREFILL-CLOSE（c4 在 timing 加权的 prefill M 上慢 5.44%；M=8 可切换；M 开关方向关闭）
device_runs: 1
gate: NOT_RUN（无候选；本轮只测算子级，e2e 不做）
cell: qwen35-dlite-m4
issue: '#554'
summary: 用 #551 的真实 prefill 形状（M=1/77/511/512）与完整 timing 加权的 M 分布，在单层算子上测 a/c4/ms：timing 加权下 85.92% 的 prefill forward 在 M≥16，其中 M=512 占 71.83%。c4 的 selected 加权 1074.01 vs a 1018.56 ms（**慢 5.44%**，fwd −7.76% / rev −3.23%，两个方向都更慢）；M=511/512 分别慢 6.22%/5.69%。c4 只在 M=77/84/88/132 快 9–10%，但即使只在有利的 77–132 使用 c4，selected 也只省 **0.147%**，远低于 3% 线。M=8：c4 1.244×（离开 gemv_wide），ms 1.004×（保持 a）——开关边界对 decode 安全，但对 prefill 是负收益。判定 PREFILL-CLOSE：M 开关不再扩展，写进 EXPERIENCE/BACKLOG，无 e2e。
---

# RESULT：prefill 的真实 M 与 c4/a 的算子对比

预注册：`runs/dlite-prefill-m512-20261118/PLAN.md`（在设备运行之前 commit + push `cd90df28`；
`device_runs: 0` 落盘）。本轮只测算子级、**不加载模型权重**；不改 `enginetailor/`、oracle、gate、
workload、判据，不产生候选，不跑 e2e。

## 0. 结论（Part C 第二支：CLOSE）

**在 prefill 的真实 M 上，c4 比生产的 `a` 慢，且慢得足够大：M 开关方向关闭。**

- timing 加权的 selected 集（M≥16）：`a = 1018.56 ms`，`c4 = 1074.01 ms`，
  **c4 慢 5.44%**；fwd 单方向 −7.76%、rev 单方向 −3.23%，**两个方向都是负的**。
- 真正会部署的复合 `ms`（M≤15 走 a、M≥16 走 c4）：all-prefill 加权 `932.60 ms` vs
  `a = 885.62 ms`，**慢 5.30%**。这不是“测不出”，而是“部署后更慢”。
- M=512（占 prefill timing forward 的 71.83%）c4/a = **1.0569**；M=511 是 **1.0622**。
- M=8：c4/a = **1.244**（c4 离开 gemv_wide，符合 #542 的 +23.1%），但 `ms` 在 M=8 仍走 a，
  `ms/a = 1.0038`（噪声内）。**开关的边界本身对 decode 是安全的**；问题是 prefill 侧没有收益。
- c4 在 M=77/84/88/132 确实快 9–10%，但每个 M 的 timing 权重只有 1.2–1.6%；
  **即使只在 77–132 用 c4、其它 M 用 a，selected 也只省 0.147%**，远低于 3% 的胜线。
- 因此：**M 开关不扩展到 prefill，也不做 e2e**；M=16/32 的 −20.5% 不能外推到 M=512
  （不同 kernel 路径、不同瓶颈）。写进 `EXPERIENCE.md` 与 `BACKLOG.md`。

## 1. Part A：prefill 的真实 M（复用 #551 设备测量）

### 1.1 数据来源

- `source/shape6-process.json`，sha256
  `2f618d8c2a4e75d2ae00698f1d587d1cb6e5ba0d0d2808311408e652c5abf3a7`；
  `source/shape6-summary.json`，sha256 `a2b4b53c84fbfdb3dd87279d2124011beabf7781eac3bce7b221d9c3e91cf6f9`。
  从 #551 的 `runs/dlite-m-switch-e2e-20261118/shape6/` 原样复制；同一计数器
  `probe/dlite_decode_m.py`、同一注册用例（`code-zh-fix` / `qwen35_4b-documents-2048`）、
  同一 `Engine.generate(..., 32, EOS)`、同一 model/workload 绑定。
- 本轮**没有重新加载模型**：M 是前向行数，由 `PREFILL_STEP=512` 与 prompt 长度唯一决定；
  重新跑同一用例只会得到同一组 M，却要占掉本单 ≤20 min 的算子预算。per-shape 展开依据
  `Target.prefill` / `qwen3_5.DecoderLayer` / `Qwen3NextAttention` / `MLP` 的固定调用顺序，
  并与每个 forward 的 248 次 `nn.Linear` 调用逐项对上。

### 1.2 实测 prefill 分布

两例共 7 个 prefill forward，每个 forward 248 次 target `nn.Linear` 调用：

| forward | 用例 | M | 调用 |
|---|---|---:|---:|
| 1 | code-zh-fix | 77 | 248 |
| 2 | code-zh-fix | 1 | 248 |
| 3–5 | documents-2048 | 512 ×3 | 744 |
| 6 | documents-2048 | 511 | 248 |
| 7 | documents-2048 | 1 | 248 |

每-shape 调用数（实测两例）：

| M | forward 数 | H | F | Q | O | Z | KV | AB | 合计 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 128 | 64 | 64 | 64 | 48 | 32 | 96 | 496 |
| 77 | 1 | 64 | 32 | 32 | 32 | 24 | 16 | 48 | 248 |
| 511 | 1 | 64 | 32 | 32 | 32 | 24 | 16 | 48 | 248 |
| 512 | 3 | 192 | 96 | 96 | 96 | 72 | 48 | 144 | 744 |
| **合计** | **7** | 448 | 224 | 224 | 224 | 168 | 112 | 336 | **1736** |

shape 次数/forward：H 64、F 32、Q 32、O 32、Z 24、KV 16、AB 48（共 248）。

### 1.3 完整注册 workload 的 timing 加权（确定性）

10 个 timing case 的 prompt 长度冻结；按 timing weight 加权后的 prefill forward 分布：

| M | 加权 forward | 占 prefill forward | M≥16 |
|---:|---:|---:|---|
| 1 | 1.0000 | 14.0845% | 否 |
| 77 | 0.0750 | 1.0563% | 是 |
| 84 | 0.0750 | 1.0563% | 是 |
| 88 | 0.0750 | 1.0563% | 是 |
| 132 | 0.1000 | 1.4085% | 是 |
| 171 | 0.1000 | 1.4085% | 是 |
| 406 | 0.0750 | 1.0563% | 是 |
| 511 | 0.5000 | 7.0423% | 是 |
| 512 | 5.1000 | 71.8310% | 是 |
| **M≥16** | **6.1000** | **85.9155%** | |

M=8 在 prefill 中一次都不出现（只属于 decode verify）；本轮仍测它作为污染守卫。

### 1.4 源码：M≥16 时 a 和 c4 各走哪个 kernel

源码：MLX 0.32.3 的 `mlx/backend/metal/matmul.cpp`（本机取回的同 tag 文件 sha256
`21e0172e3b5af6d9d07d7b36d543fefcc5ba3edce2aa67a84be432fe8221e27a`，与 #533 核对过的
v0.32.3 逐字节相同）。

- `check_transpose`（`:27-43`）把 `x @ w.T` 与 `(w @ x.T).T` 都归一成
  `a_transposed=false, b_transposed=true`；**差别是 GEMM 的 M/N 角色对调**：
  `a` 的 M=token 行，N=投影输出宽；`c4` 的 M=投影输出宽，N=token 行，输出再
  `mx.contiguous` 转回 `(token, out)`。
- `gemv_wide`（`:1345-1387`，入口 `:1566`）只在输出行数 M 为 2..15 时启用：
  prefill 的 M=512 对 a 是 512、对 c4 是 9216/…，**两臂都进不了 gemv_wide**；M=1 时两臂都走
  `gemv`（`:1591`）。
- M≥16 的 steel GEMM 分流（`:959-1059`）：split-K 条件
  `batch_size_out==1 && _tm*_tn ≤ 1024 && _tk ≥ 8 && K ≥ max(M,N)`；M4 的 gen16 使
  `use_nax=false`，所以只有 `steel_gemm_splitk_axpby`（`:973`）或
  `steel_matmul_regular_axpby`（`:1059`）。

逐 shape/M：

| M | a 的 kernel | c4 的 kernel |
|---:|---|---|
| 1 | gemv（全部） | gemv（全部） |
| 8 | gemv_wide（全部） | H/Q/Z regular；F/O/KV/AB split-K |
| 77 | H/Q/Z regular；F/O/KV/AB split-K | 同左（M/N 对调后仍同组） |
| 511/512 | H/Q/Z/F/O/KV regular；AB split-K | 同左 |

**M=512 还是另一个瓶颈。** 按 #488 的 96.7 GB/s、3.6266 TFLOP/s：

| M | 内存下限 | 算力下限 | 本窗口 a 实测 | 说明 |
|---:|---:|---:|---:|---|
| 8 | 73.82 ms | 15.7 ms | 75.25 ms | 内存绑定 |
| 32 | 73.82 ms | 63.0 ms | —（未测） | 仍内存绑定 |
| 77 | 73.82 ms | 151.6 ms | 255.75 ms | 算力绑定 |
| 512 | 73.82 ms | **1007.8 ms** | **1072.30 ms** | 算力绑定；a = 1.064× 下限（94.0% 峰） |

所以 #542 的 M=16/32 数（内存绑定 + gemv_wide/慢 GEMM 跳变）**不能外推**到 prefill；
prefill 是“GEMM 算力效率”的问题。

## 2. Part B：算子测量

- 窗口：`runs/dlite-prefill-m512-20261118/prefill/`，commit `cd90df28`，branch
  `agent/prefill-m512-da7caa050db8`，`outcome: OK`，总 **539.0 s**（fwd 267.7 s / rev 271.2 s）。
- 入口：`python3 orchestrate/lock_run.py ... -- probe/dlite_proj_gemm_jump.py --window --execute
  --arm prefill`；两把 Metal 锁独占；窗口内无其它测量。
- 210 点/进程：3 个 impl（a/c4/ms）× 7 shape × 10 个真实 M；每点 3 warm + 15 timed rep，
  取中位数；点值 = fwd/rev 两个方向中位数的均值。随机 bf16 权重；不加载模型。
- 锚点（H, M=8, a）：fwd before 31.209 / after 30.308（漂移 **2.889%**）；rev before 30.377 /
  after 31.182（漂移 **2.653%**），均 < 3%。
- 守卫：returncode 0 / 逃生字段为空；max sample RSS 58.6 MB / 58.6 MB；swap growth 0；
  thermal max 0；MLX peak 1809.6 MB（fwd）；磁盘 16.16 GiB；preflight load1 2.32、swap 609.69 MB。
- 数值：全部 210 点 × 10 M 的 fp32 oracle 守卫通过（`numeric_valid` 全 True，max_rel ≈ 0.33%，
  等于 a 自身；c4/ms 没有引入额外舍入）。

## 3. 结果

### 3.1 加权投影总时间（ms / prefill forward，fwd/rev 均值）

| M | 权重 | a | c4 | ms | c4/a | 备注 |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 1.000 | 74.71 | 75.58 | 75.80 | 1.012 | ms 走 a |
| 8 | 0（守卫） | 75.25 | **93.62** | **75.54** | **1.244** | c4 离开 gemv_wide；ms 仍走 a |
| 77 | 0.075 | 255.75 | 229.76 | 228.98 | **0.898** | c4 快 10.2% |
| 84 | 0.075 | 257.98 | 234.05 | 234.17 | **0.907** | c4 快 9.3% |
| 88 | 0.075 | 259.43 | 235.44 | 233.29 | **0.908** | c4 快 9.2% |
| 132 | 0.100 | 398.41 | 362.33 | 360.01 | **0.909** | c4 快 9.1% |
| 171 | 0.100 | 405.67 | 436.58 | 433.03 | 1.076 | c4 慢 7.6% |
| 406 | 0.075 | 931.49 | 927.34 | 926.32 | 0.996 | 平 |
| 511 | 0.500 | 1072.36 | 1139.11 | 1136.98 | **1.062** | c4 慢 6.2% |
| 512 | 5.100 | 1072.30 | 1133.34 | 1132.58 | **1.057** | c4 慢 5.7% |

- **selected（M≥16，权重和 6.1）**：a 1018.56 ms，c4 1074.01 ms，**−5.44%**。
- **ms 全部 prefill（含 M=1）**：a 885.62 ms，ms 932.60 ms，**−5.30%**。
- 单方向：fwd selected −7.76%，rev selected −3.23%；**两个方向都是 c4 更慢**。
- 守卫：M=8 `ms/a = 1.0038`（≤1.05，通过）；M=511 `c4/a = 1.0622`、M=512 `c4/a = 1.0569`
  （均 >1.03，失败——它们本身就是“c4 更慢”的证据）。
- 稳定性：210 点中 70 点 fwd/rev 差 >5%（集中在 KV/AB 等小 shape 和 rev 的 a 相）；判定由
  H/F/Q/O 等大 shape 主导，且两个方向的 selected gain 都 < −3%，结论不受这组噪声影响。
  完整的 fwd/rev 两个值在 `summary.json` 的 `points[].values` 里。

### 3.2 M=512 逐 shape（fwd/rev 均值，ms）

| shape | a | c4 | c4/a | 解读 |
|---|---:|---:|---:|---|
| H | 441.62 | 477.33 | 1.081 | c4 输，H 占投影字节约 42% |
| F | 227.40 | 235.92 | 1.038 | c4 输 |
| Q | 203.27 | 212.35 | 1.045 | c4 输 |
| O | 101.88 | 105.00 | 1.031 | c4 输 |
| Z | 77.39 | 80.70 | 1.043 | c4 输 |
| KV | 13.83 | 15.40 | 1.113 | c4 输 |
| AB | 6.92 | 6.65 | 0.960 | c4 赢，但只占 0.11% 字节 |
| **合计** | **1072.30** | **1133.34** | **1.057** | |

**c4 在所有大 shape 上都输**；AB/KV 的小赢不足以改变合计。M=511/77/171 的逐 shape 表
同样在 `summary.json`。

### 3.3 局部有利值不足以救回方向

c4 在 M=77/84/88/132 的 selected 子集上是真赢（9–10%），但 timing 权重各只有 0.075–0.1：
- 反事实（只在 77–132 用 c4，其余 M 用 a）：selected **+0.147%**；
- 只在 77 用 c4：**+0.031%**；
- 全部 M 用 c4：**−5.44%**。

即使允许一个“按 M 且按 shape 的 oracle 开关”只挑有利点，也远低于 3%。因此不是
“再找一条活路”的问题，而是**prefill 的 M 分布里 c4 有利的份额太小、且主块 512 明确更慢**。

### 3.4 与 #540 的对账（装置有效）

| 量 | 本窗口均值 | #540（同一主机/环境） | 偏差 |
|---|---:|---:|---:|
| a(H, M=8) | 75.25 ms | 75.48 ms | −0.30% |
| c4(H, M=8) | 93.62 ms | 92.95 ms | +0.72% |
| c4/a at M=8 | 1.244 | 1.231 | +1.1% |

M=8 的 +24.4% 与 #542 的 +23.1% 同量级；a 的 M=8 锚点复现到 0.3% 内。装置没有漂移。

## 4. 机制

- M≥77 时 a 与 c4 都在 steel GEMM 家族（H/Q/Z regular，F/O/KV/AB split-K），
  **两者都不是 gemv 问题**；c4 只是把 GEMM 的输出行/列对调。M=512 的 a 形状
  （512 行 × 9216 列）比 c4 的（9216 行 × 512 列）更贴 regular kernel 的 tiling：
  c4 在 H 上慢 8.1%、KV 慢 11.3%，合计慢 5.7%。
- M=512 已经算力绑定：a = 1.064× 的 1007.8 ms 下限（94.0% 峰），c4 = 1.125×（88.9% 峰）。
  在 a 已经接近 roofline 的位置，转置方向没有可回收的余量；这与 M=16（内存绑定、
  gemv_wide 刚失效）是完全不同的问题。
- M=77–132 的 c4 赢来自小 token 行数下转置 GEMM 的 tiling 更合适；到 M=171 又翻负
  （c4 慢 7.6%），M=406 打平，M=511/512 再慢 5.7–6.2%。**非单调**，所以既不能从
  M=16/32 外推“c4 快”，也不能从 M=512 外推“c4 在所有 prefill M 都慢”。
- M=8 的 c4 +24.4% 是因为它离开 gemv_wide 落到 regular/split-K；`ms` 让 M≤15 保持 a，
  所以 decode 的边界是对的。但 prefill 主块在 M≥16 的 c4 一侧，开关一旦扩到 prefill
  就会把 71.8% 的 forward 换成更慢的实现。

## 5. 边界与不做的事

- 本轮是**算子级**：随机 bf16 权重、单层 7 个 shape 的链；不含 target 的 RMSNorm/SDPA/GDN，
  不含 e2e，不含 gate。不产生候选，不主张任何默认切换。
- 只有 M4；不外推到 M1 Pro/M2，也不外推到 batching/concurrency。
- Part A 的 10 个 timing M 是**确定性**地从冻结 prompt 长度加 `PREFILL_STEP=512` 算出的；
  设备上实测的是 #551 的两例（M=1/77/511/512）。零权重 guard case 的 M=61/66/102/157/173/400
  不在本轮测量网格里。
- fwd/rev 有方向性漂移（a 在 rev 相整体慢 ~7%，70/210 点 >5%）；判定用两方向均值，
  并同时报两个方向的 selected gain。两个方向都显示 c4 更慢（−7.76% / −3.23%），
  且 M=511/512 的 c4/a 在两个方向都 >1.03，所以噪声不改变 CLOSE。
- 没有跑 e2e/gate：没有候选，也没有任何正收益需要 e2e 去“救”。

## 6. 复现与 receipt

```bash
python3 -m unittest tests.test_dlite_proj_gemm_jump              # 64 CPU tests
python3 probe/dlite_proj_gemm_jump.py --plan                      # 冻结 plan
python3 orchestrate/lock_run.py \
  --lock ~/.cache/enginetailor/metal-measure.lock \
  --lock /tmp/enginetailor-metal.lock \
  --acquire-order argument --acquire-timeout 600 -- \
  ~/Agent4Kernel/clef-m4-env/bin/python probe/dlite_proj_gemm_jump.py \
  --window --execute --arm prefill --python ~/Agent4Kernel/clef-m4-env/bin/python \
  --archive runs/dlite-prefill-m512-20261118/prefill
python3 probe/dlite_proj_gemm_jump.py --summarize \
  --archive runs/dlite-prefill-m512-20261118/prefill
```

| 文件 | sha256 | 内容 |
|---|---|---|
| `prefill/prefill-fwd.json` | `110eeaf6…` | fwd 210 点 + 数值守卫 + 锚点 |
| `prefill/prefill-rev.json` | `ee6f20ca…` | rev 210 点（全序反转） |
| `prefill/window-prefill.json` | `06ec6095…` | commit、preflight、guard、两进程 |
| `prefill/summary.json` | `3bf819dd…` | `--summarize` 重算；含 `prefill.verdict` |
| `source/shape6-process.json` | `2f618d8c…` | #551 的 prefill 形状 receipt（Part A） |
| `source/shape6-summary.json` | `a2b4b53c…` | #551 的 summary（Part A） |

原始 JSON 在 `runs/dlite-prefill-m512-20261118/prefill/`（本盘，不入库）；RESULT 里的每个
判定数字都可从 `summary.json` 的 `prefill.verdict` / `points` 复算。
</content>
