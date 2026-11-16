---
run: round91-clean-window-20261116
issue: 445
round: 91
device_runs: 1  # Part B 预登记时为 0；设备运行后更新，判据不改
lock_held: dual（Part B 由 orchestrate.lock_run 取 /tmp/enginetailor-metal.lock 与 ~/.cache/enginetailor/metal-measure.lock）
verdict: 见 RESULT.md
date: 2026-11-16
---

# #445 第 91 轮：欠下的 A/B 复核（零设备）+ Jev GPU 投影成本探针（预登记）

> 本文件在**任何设备运行之前**落盘。Part B 的判据一经落盘不改。
> 本轮不写 KEEP/STOP，不声称任何验收，不改 oracle / gate / 任何已有 run 的证据。

## 0. 本轮要回答什么

第 91 轮的原文有两个动作：

1. **有干净窗口就补测欠下的 A/B**：68.5% 8 例 / W1 端到端 / 7168 档；仍 VOID 就记录原因跳过；
2. 看第 89/90 轮结论，**接着做完未完成项或挑下一条最有价值的**。

Part A 回答第 1 件（复核当前主机是否具备可测条件；不做设备测量）。
Part B 回答第 2 件：第 90 轮把调度层关到只剩 8.7 ms，并点名 **C3「压 GPU lane」**
（−10% → +114.7 ms）是唯一过线的方向，但**它没有落到具体杠杆**。本轮先给 C3
一个可证伪的入口：**GPU lane 的投影 GEMM 是否已经跑在本机纯 GEMM 速率上**。

## 1. Part A —— 欠下的 A/B 复核（零设备，判据是客观门槛不是结论）

复核对象与判据来自 #348 / #387 / #388 / #389 与第 86 轮 #440 的原文：

| 项 | 判据（原文） | 本轮要现场核对的量 |
|---|---|---|
| 68.5% A/B 8 例 | 磁盘 ≥12 GiB（运行中 <8 停）、swap used <3 GiB、双锁空闲、fresh process/臂、反序复跑、swapout ≤1024 页/臂 | 磁盘、swap、锁持有者、物理内存与 wired、`inventory-128-en` 的历史失败形态是否改变 |
| W1 端到端 | 8352 组 32/32 包；5632 基线组；注册 gate 的受信数据与 deadline | 两组包数、`DATA_ROOT`、deadline、8352 组缺失时的磁盘增量 |
| 7168 档 | 7168 组 32/32 包；作为 68.5% A/B 的 B 臂 | 7168 组包数；若与 8 例同批，仍受同一内存墙约束 |

**Part A 的判定规则**（写在这里，避免事后解释）：

- 三项中任一项的全部客观门槛都满足 → 标记 `RUNNABLE`，本轮或下一窗口可开测；
- 任一项被**物理内存**（不是磁盘/swap/锁）挡住，或注册 gate 的受信数据/期限缺失 →
  标记 **VOID**，并写清**具体是哪一条**、以及**换法子为什么救不了**（只写已知证据，
  不做新推断）；
- 锁被别的 lane 持有 → 不终止、不抢占，记录 PID/开始时间，设备部分顺延；
- Part A **不加载模型、不取锁、不建 ANE 包**。

## 2. Part B —— Jev GPU 投影成本探针（设备，预登记）

### 2.1 背景与已测事实（不重测）

第 89 轮（PR #441 / `runs/jev-sublayer-overlap-20261116/RESULT.md`）在 row 655（T=2786）
的 `inventory` 臂里逐子层计时，48 units（24 层 × 2 chunk），其中 GDN 36 units、FA 12 units。
GPU lane 总量锚在 `gpu_only` 实测 **1147.3 ms**。

第 90 轮（PR #443）的线性模型：`wall = W_g + W_a + HOST − 0.310·T`，`W_g` 是绑定项，
**每省 1 ms W_g 就省 1 ms 墙**；C3 = 把 `W_g` 做便宜 10% → 114.7 ms。

`inventory` 的逐 unit 值（`/tmp/r229/out-1/report.json`，本轮只读复用，不重跑）：

| 子层 | 形状（每 unit） | 原始逐 unit 中位 | 原始合计 | 第 89 轮表里的缩放估计 |
|---|---|---|---:|---:|
| `proj_qkv` | 1393×2048×6144 | 13.27 ms | 493.5 ms / 36 units | **344.1 ms**（30.0%） |
| `proj_z` | 1393×2048×2048 | 4.73 ms | 175.3 ms / 36 units | **122.2 ms**（10.7%） |
| `proj_q` | 1393×2048×4096 | 9.12 ms | 141.6 ms / 12 units | **98.8 ms**（8.6%） |
| `proj_ba` | 1393×2048×16 | 0.69 ms | 26.4 ms / 36 units | **18.4 ms**（1.6%） |

**关键缺口**：这些是**在真实 forward 里**、串行化后的单算子时间，但没人测过
**同形状的纯 fp16 GEMM 在这台 M4 上是多少**。如果纯 GEMM 和它们一样快，C3 的
kernel 杠杆就是零；如果纯 GEMM 明显更快，差额就是可回收的调度/融合/精度空间。

**两个口径必须先分开**（否则会把缩放前后的数当同一个）：

- `lane_raw`：inventory 的原始逐 unit 中位 —— qkv **13.27 ms**、z **4.73 ms**、q **9.12 ms**。
  它是**串行化上界**，含每算子 `mx.eval` 边界与被消掉的重叠，不能直接当 lane 成本。
- `lane_est`：第 89/90 轮表里用的估计 —— inventory 的**占比**乘 GPU lane 实测 1147.3 ms。
  qkv 30.0% → 344.1 ms / 36 units = **9.56 ms/unit**；z 10.7% → **3.39 ms/unit**；
  q 8.6% → **8.23 ms/unit**。这是第 90 轮 C3 算 114.7 ms 时用的口径。

本轮的 Q1 **以 `lane_est` 为判据**（因为 C3 的 114.7 ms 就是按它算的），`lane_raw` 只作
一致性旁证：纯 GEMM 若比 `lane_raw` 还慢，只说明紧循环的 clock/上下文不同，不构成“有余量”。

### 2.2 三个问题与判据（落盘后不改）

**Q1 —— C3 的 kernel 余量存在吗？**

- 量：同进程、同输入、同 dtype，`x @ W.T` 的纯 fp16 GEMM 中位，对比 `lane_est` 的
  同形状单算子估计（qkv 9.56、z 3.39、q 8.23 ms/unit；来自第 89 轮的占比 × 1147.3 ms）。
  `lane_raw`（13.27 / 4.73 / 9.12）同时报，作为“串行上界”的旁证。
- 判据：
  - **纯 GEMM ≥ 0.90 × `lane_est`** → **C3-kernel 关闭**（lane 已在该形状的纯 GEMM 速率上，
    没有 ≥10% 的 kernel 余量；剩余只能来自精度或算法，不属于 C3）；
  - **纯 GEMM ≤ 0.80 × `lane_est`** → **C3-kernel 成立**，按
    `(1 − pure / lane_est) × lane 合计` 报可回收 ms；
  - 0.80–0.90 → 边际，只报数，不判成立/关闭。

**Q2 —— 量化投影值不值得进下一轮实现？**（筛选，不是验收）

- 量：同一权重/输入，`mx.quantize` + `mx.quantized_matmul`，affine group_size=64，
  bits=8 与 bits=4；报中位 ms、相对 fp16 的加速、`rel-RMSE` 与 `max|Δ|`。
- 判据：**加速 ≥1.30× 且 rel-RMSE ≤2.0e-2** → 记为下一轮候选；
  否则记为 **不候选**。2.0e-2 只借用第 89 轮 int8 ANE MLP 的 weight-rounding 量级
  （`runs/jev-int8-ane-probe`，gate 已过），**不是**对 qkv 的验收；
  qkv 的验收只能在真实 gate 上做。

**Q3 —— 四个投影合成一个 GEMM 值不值得？**（可 bit-exact 的那一类）

- 量：`W_cat = concat(qkv, z, b, a)`（同输入、同 dtype），一次 `x @ W_cat.T`
  对比四次独立 GEMM 的**时间之和**；逐列对拍输出。
- 判据：**输出逐位相同**且 **≥5% 更快** → 记为下一轮候选；
  输出不同则先记为“非 bit-exact”，不因快而候选（AGENTS.md 允许的是
  代数恒等的合并，不是改了舍入的合并）。

### 2.3 方法（避免把测量误差读成结论）

- 模型：`MiniCPM-OCR-Jev-56960237`，row 655（T=2786）；**stock 文本路径**
  （`JEV_ANE_WAVEFRONT=0`、`JEV_FP16_COMPUTE=1`），不付 ~45 s 的 ANE 程序加载，
  也不引入 ANE 侧内存压力；qkv/z/q 的每 unit 形状仍是 1393×2048。
- 输入：从真实 forward 捕获 layer 0 `in_proj_qkv` 的输入（前 1393 行，即 chunk 0），
  不拿随机张量定价；权重用模型自己的 fp16 权重。
- 计时：`mx.eval` + `mx.synchronize` 包住每次调用，5 次 warm + 21 次计时取中位；
  每个形状在 **forward 前、后各测一次**，取**较慢**的一次（保守，抵御 clock 漂移）。
- 账本：每个窗口前后记 swapouts / swap used / thermal / load；**任一 swapout 增长或
  thermal >0 → 该窗口 VOID**；所有窗口 VOID 则本轮只报 VOID，不报数。
- 锁：整个设备段在一个 `orchestrate.lock_run` 内，双锁；不终止任何别的 lane。
- 不改源码、不写缓存、不建 ANE 包、不改 gate/oracle。

### 2.4 已知混淆与边界（先写，免得事后找补）

1. **clock 漂移**：第 90 轮记录过跨 session 13% 的绝对值漂移。纯 GEMM 是紧循环，
   可能比 lane 内更接近 boost clock；因此用前后两次的较慢值，并把 0.90/0.80 判据
   写死。若结果落在 0.80–0.90 的边际带，**不判成立**。
2. **inventory 是串行上界**：它的单算子时间含 eval 边界开销，所以纯 GEMM 若更快，
   差额里有边界开销，不全是 kernel 余量；RESULT 会把这条写进解释，不把差额全算成可回收。
3. **只测 row 655 / chunk 0 / 一层权重**：其他 T、其他层未测，不能外推。
4. **Q2 的误差不是 gate 结果**：qkv 量化会影响 attention/GDN 动力学，
   必须真实 `gate_final` 才能验收；本轮只筛“值不值得实现”。
5. **Q3 的 bit-exact 只对同输入、同 dtype、同实现成立**；换 kernel/布局不保证。

## 3. 不在本轮范围

- 不实现 C3，不改 `enginetailor/models/jev/` 任何源码；
- 不跑 `gate_final`、不跑注册 bench、不声称速度验收；
- 不重建 Clef 的 ANE 包缓存，不跑 8 例 A/B（Part A 若判 VOID 就只记录）；
- 不处理 #170（它缺的是 owner 对两条路的裁定，不是 worker 可自决的实现）。
