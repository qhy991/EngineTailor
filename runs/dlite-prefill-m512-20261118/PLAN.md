---
slug: dlite-prefill-m512-20261118
title: 第 125 轮：prefill 的真实 M 分布，以及 c4 在 GEMM 路径上对 a 的算子测量（#554）
kind: 预注册 + 只读形状分析 + 单层算子测量；不加载模型权重，不改 `enginetailor/`、oracle、gate、workload、判据，不产生候选
device_runs: 0
gate: NOT_RUN（无候选；本轮只回答算子级问题，e2e 留给下一轮且只在 Part C 第一支时预注册）
cell: qwen35-dlite-m4
issue: '#554'
related: '#551 / PR #553（真实 decode M=8；prefill 到达 511/512 但未测 c4）；#540 / PR #542（M=16 的 ms 开关 −20.5%）；#533（M=15→16 的 `gemv_wide` 跳变与 steel GEMM）；#508/#510（本度量链的分辨极限 0.265–0.41%）'
---

# PLAN：prefill 的真实 M 与 c4/a 的算子对比（预注册）

**本文件在任何设备运行之前 commit；测量之后一字不改。**
本轮只测算子级、**不加载模型权重**（Part A 复用 #551 已交付的设备 receipt；Part B 用随机 bf16
权重与已冻结的 7 个投影 shape）。`device_runs: 0` 在本文件写好时仍成立；设备测量完成后由
`RESULT.md` 单独记录，不回填本文件。

## 0. 缺口与已付费事实

- #551 / PR #553 在真实权重与两例注册 workload 上逐 `nn.Linear` 读了形状：verify 的 2728 次调用
  全是 M=8；prefill 有 1736 次调用，M ∈ {1, 77, 511, 512}。
- 因此 M 开关（M≤15 走生产 `a`，M≥16 走转置方向 `c4`）在 decode 里是 no-op；它唯一可能真有用
  的位置是 **prefill 的 M≥77**。但 #542 只在 M≤32 测过 c4，**M=77/511/512 从未测过**。
- 本轮回答：**在 prefill 的真实 M 上，c4（以及把它包成 M 开关的 `ms`）比生产 `a` 快还是慢？**
  本轮不回答 e2e，也不改任何生产源。

## 1. Part A：prefill 的真实 M 分布（设备测量，复用 #551）

### 1.1 数据来源与绑定

- receipt：`source/shape6-process.json`，sha256
  `2f618d8c2a4e75d2ae00698f1d587d1cb6e5ba0d0d2808311408e652c5abf3a7`
  （从 #551 的 `runs/dlite-m-switch-e2e-20261118/shape6/process.json` 原样复制；对应 summary
  sha256 `a2b4b53c84fbfdb3dd87279d2124011beabf7781eac3bce7b221d9c3e91cf6f9`）。
- 同一计数器 `probe/dlite_decode_m.py`，同一注册用例 `code-zh-fix`（78 prompt tokens）与
  `qwen35_4b-documents-2048`（2048 prompt tokens），同一 `Engine.generate(..., 32, EOS)`，
  `contract.model_identity(..., full=True)` 与 workload sha256
  `3f44660ad926b4a834bcd94dba3903e45c0380dee75171b7d5efd66a69bd0331` 已由 #551 绑定。
- **本轮不重新加载模型**：M 是前向张量的行数，由 `PREFILL_STEP=512` 和 prompt 长度唯一决定；
  重新跑同一用例只会得到同一组 M，却要占掉本单 ≤20 min 的设备预算。Part A 的分布是
  **实测 M**（#551）加**源码固定的投影调用顺序**，不是猜测；每个 forward 的 248 次调用与 §1.3
  的 shape 数量表逐项对上（248 = 7.138 GB / 32 层投影）。

### 1.2 实测 prefill forwards

两例共 7 个 prefill forward，每个 forward 恰好 248 次 target `nn.Linear` 调用：

| forward | 用例 | M | 调用数 |
|---|---|---:|---:|
| 1 | code-zh-fix | 77 | 248 |
| 2 | code-zh-fix | 1 | 248 |
| 3 | documents-2048 | 512 | 248 |
| 4 | documents-2048 | 512 | 248 |
| 5 | documents-2048 | 512 | 248 |
| 6 | documents-2048 | 511 | 248 |
| 7 | documents-2048 | 1 | 248 |

M=77 是 78-token prompt 的 `range(0, 77, 512)` 块；M=511 是 2048-token prompt 的
`range(0, 2047, 512)` 最后一块；M=512 是三个整块；M=1 是 `prefill` 末尾的 `toks[-1:]` 单行
forward。与 `Target.prefill` 的源码完全一致。

### 1.3 每个投影 shape 的 M 分布（实测两例）

shape 由 pinned `text_config` 唯一确定；每个 forward 每个 shape 的调用次数固定：

| shape | K→N | 次数/forward | 来源 |
|---|---|---:|---|
| H | 2560→9216 | 64 | 32 层 MLP 的 gate_proj + up_proj |
| F | 9216→2560 | 32 | 32 层 MLP 的 down_proj |
| Q | 2560→8192 | 32 | 24 层 GDN `in_proj_qkv` + 8 层 full-attn `q_proj`（output gate） |
| O | 4096→2560 | 32 | 24 层 GDN `out_proj` + 8 层 full-attn `o_proj` |
| Z | 2560→4096 | 24 | 24 层 GDN `in_proj_z` |
| KV | 2560→1024 | 16 | 8 层 full-attn `k_proj` + `v_proj` |
| AB | 2560→32 | 48 | 24 层 GDN `in_proj_b` + `in_proj_a` |
| **合计** | | **248** | |

把 §1.2 的 forward 数乘进上表，得到**实测**两例的每-shape 调用数：

| M | forward 数 | H | F | Q | O | Z | KV | AB | 合计 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 128 | 64 | 64 | 64 | 48 | 32 | 96 | 496 |
| 77 | 1 | 64 | 32 | 32 | 32 | 24 | 16 | 48 | 248 |
| 511 | 1 | 64 | 32 | 32 | 32 | 24 | 16 | 48 | 248 |
| 512 | 3 | 192 | 96 | 96 | 96 | 72 | 48 | 144 | 744 |
| **合计** | **7** | 448 | 224 | 224 | 224 | 168 | 112 | 336 | **1736** |

### 1.4 扩展到完整注册 workload（确定性，不是新设备测量）

`workload.json` 的 10 个 timing case 的 prompt 长度是冻结的；`PREFILL_STEP=512` 下，每个 case 的
chunk M 是 `min(512, n-1-s)`，最后一次单行 forward 固定为 M=1。按 timing weight 加权：

| M | 加权 forward 数 | 占 prefill forward | ≥16? | 每-shape 加权调用数 = 次数/forward × 左列 |
|---:|---:|---:|---|---|
| 1 | 1.0000 | 14.0845% | 否 | H 64.0 / F 32.0 / Q 32.0 / O 32.0 / Z 24.0 / KV 16.0 / AB 48.0 |
| 77 | 0.0750 | 1.0563% | 是 | 各 shape × 0.075 |
| 84 | 0.0750 | 1.0563% | 是 | 各 shape × 0.075 |
| 88 | 0.0750 | 1.0563% | 是 | 各 shape × 0.075 |
| 132 | 0.1000 | 1.4085% | 是 | 各 shape × 0.100 |
| 171 | 0.1000 | 1.4085% | 是 | 各 shape × 0.100 |
| 406 | 0.0750 | 1.0563% | 是 | 各 shape × 0.075 |
| 511 | 0.5000 | 7.0423% | 是 | 各 shape × 0.500 |
| 512 | 5.1000 | 71.8310% | 是 | 各 shape × 5.100 |
| **合计** | **7.1000** | **100%** | | |
| **M≥16** | **6.1000** | **85.9155%** | | |

- **M=8 在 prefill 中一次都不出现**（它只属于 decode verify）；本轮仍测 M=8，作为 M 开关的
  污染守卫。
- 零权重 guard case 还会出现 M = 61/66/102/157/173/400 等边界；它们不进入 timing 加权，也不在
  本轮的判定里；Part A 的完整结论是“**timing 权重下 85.92% 的 prefill forward 在 M≥16**，
  最大份额是 M=512（71.83%）”。
- 短 case 的 77/84/88/132/171/406 是各自 prompt 的 chunk 边界；511 是 2048/4096/8192 这类
  `n-1 ≡ 511 (mod 512)` 的尾块。

### 1.5 Part A 的源码答案：M≥16 时 `a` 与 `c4` 各走哪个 kernel

源码：安装版 MLX **0.32.3** 的 `mlx/backend/metal/matmul.cpp`
（本机取回的同 tag 文件 sha256 `21e0172e3b5af6d9d07d7b36d543fefcc5ba3edce2aa67a84be432fe8221e27a`，
与 #533 下载并核对的 v0.32.3 逐字节相同；#533 的 `gemv_wide` 结论可原样引用）。

- `check_transpose`（`:27-43`）把两个调用都归一到 **`a_transposed=false, b_transposed=true`**：
  - 生产 `a` = `x @ w.T`：`M` = token 行数（prefill 77/511/512），`N` = 投影输出宽（9216/…）。
  - `c4` = `(w @ x.T).T`：`M` = 投影输出宽，`N` = token 行数；输出再 `mx.contiguous` 转回
    `(token, out)`。**两者都不是 gemv_wide 的问题；c4 只是把 GEMM 的 M/N 角色对调。**
- `gemv_wide`（`:1345-1387`，入口 `:1566`）只在 `M`（此时是输出行数）为 2..15 且
  `passes=(M+4)/5≤3` 时启用。prefill 的 M=512 对 `a` 是 512（passes=103），对 `c4` 是
  9216/2560/…（passes 更大），**两臂都进不了 gemv_wide**。M=1 时两臂都走 `gemv`（`:1591`）。
- M≥16 的 steel GEMM 分流（`:959-1059`）：
  `_tm=ceil(M/16)`、`_tn=ceil(N/16)`、`_tk=K/16`；
  `split-K` 条件 `batch_size_out==1 && _tm*_tn ≤ 1024 && _tk ≥ 8 && K ≥ max(M,N)`。
  M4 的 arch gen 16，`use_nax=false`，所以只有 `steel_gemm_splitk_axpby`（`:973`）或
  `steel_matmul_regular_axpby`（`:1059`）。
- 逐 shape/M 代入（a = 以 token 行为 M，c4 = 以投影输出宽为 M）：

| M | `a` 的 kernel | `c4` 的 kernel |
|---:|---|---|
| 1 | gemv（全部 shape） | gemv（全部 shape） |
| 8 | gemv_wide（全部 shape） | H/Q/Z regular；F/O/KV/AB split-K |
| 77 | H/Q/Z regular；F/O/KV/AB split-K | 同左（M/N 对调后仍同组） |
| 511 | H/Q/Z/F/O/KV regular；AB split-K | 同左 |
| 512 | 同 511 | 同左 |

- **M=512 不只是“另一条 kernel 路径”，还是另一个瓶颈。** 按 #488 的可用带宽/算力常数
  （96.7 GB/s、3.6266 TFLOP/s）：
  - M=8：内存下限 73.82 ms，算力下限 15.7 ms → **内存绑定**；
  - M=32：63.0 ms vs 73.82 ms → 仍内存绑定；
  - M=77：151.6 ms vs 73.82 ms → **算力绑定**；
  - M=512：**1008 ms** vs 73.82 ms → **算力绑定**。
  所以 #542 的 M=16/32 数（95–125 ms、94 GB/s 量级）**不能外推到 prefill**：那组数是
  “内存绑定 + gemv_wide/慢 GEMM 跳变”的问题，prefill 是“GEMM 算力效率”的问题。这正是本单
  必须单测的理由。

## 2. Part B：算子级测量（预登记）

### 2.1 测什么、不测什么

- **只测**单层 7 个投影 shape 的算子链；权重是随机 bf16，形状与 `text_config` 一致；**不加载
  模型、不读 T7、不碰 target/engine/oracle/gate/workload**。
- 三个实现（与 #540 的 `--arm knobs` 同一套定义）：
  - `a`：生产 `nn.Linear` 的 `x @ w.T`；
  - `c4`：`mx.contiguous((w @ x.T).T)`，即转置方向；
  - `ms`：M≤15 调 `a`、M≥16 调 `c4` 的调用方开关（本轮要部署的就是它）。
- **不测** `f`/`gx` 自定义 kernel、`s15` 拆分、`b`/`c1`/`c2`/`c3`/`d*`；它们与本问题无关，
  也不在本轮预算内。
- 计时单位：每个点是一条“该 shape 一次前向的全部 C 次调用”的链（C = 该 shape 的
  count），每个 rep 一次 `mx.eval`；与 #533/#540 完全一致。

### 2.2 M 网格（从 Part A 的 timing 加权分布取，不猜）

| M | 1 | 8 | 77 | 84 | 88 | 132 | 171 | 406 | 511 | 512 |
|---|---|---|---|---|---|---|---|---|---|---|
| 角色 | prefill 单行 | decode 守卫（非 prefill） | `code-zh-fix` 边界 | 短 case | 短 case | 短 case | 短 case | 短 case | 512 尾块 | 主块 |
| timing 权重 | 1.0 | 0（仅守卫） | 0.075 | 0.075 | 0.075 | 0.1 | 0.1 | 0.075 | 0.5 | 5.1 |

覆盖 10 个 timing case 的全部正权重 M，以及 decode 的 M=8；不把 M=16/32 的数字外推进来。

### 2.3 计时协议（写死）

- 3 + 15 个 rep（`PREFILL_WARM=3`、`PREFILL_TIMED=15`；prefill 行是算力绑定的，M=512 的
  一个 impl 在 7 个 shape 上合计约 1 s/rep，30 rep 会吃掉预算）。点值 = 15 个 timed rep 的中位数。
- 每个 (impl, shape, M) 一个点；同一个进程内按固定顺序测；`fwd` 与 `rev` 两个进程（rev 为全序
  反转），点值 = 两个方向中位数的均值；|fwd−rev| > 5% 标 `unstable`，两个值都报。
- 数值守卫：**每个 impl × shape × M（全部 10 个 M）** 与同输入/同权重的 fp32 oracle 比较
  `max|y−y32|/max|y32|`，并按 #533 的 10× base 规则判定；c4/ms 的 `max_rel` 不得超过 a 的
  `10×`；任一失败即 PARTIAL。
- 锚点：每个进程前后各测一次 `(H, M=8, a)`；漂移 > 3% 该进程 void。
- 资源：prefill 臂的 512 行输入约 1 GB distinct-row activations，RSS cap 4096 MB；swap growth
  cap 512 MB；进程 timeout 1200 s；磁盘 ≥ 8 GB；心跳 30 s。窗口前后记录 host facts。

### 2.4 判定（冻结，测量后不改）

令 `W(impl,M)` 为该 M 下 7 个 shape 的加权投影总时间（一次 prefill forward 的全部投影）。

- **selected 集**：`S = {77,84,88,132,171,406,511,512}`（M≥16，权重和 6.1）。
- **主判据**：
  `selected_gain = 1 − (Σ_{M∈S} w_M·W(c4,M)) / (Σ_{M∈S} w_M·W(a,M))`。
- **整体效应（仅报告，用于下一轮 e2e 预期）**：
  `ms_gain = 1 − (Σ_{M∈{1}∪S} w_M·W(ms,M)) / (Σ w_M·W(a,M))`。
- **守卫**：
  1. `M=8`：`W(ms,8) ≤ 1.05 × W(a,8)`（M=8 应走 `a`；#542 已证 c4 在 M=8 是 +23.1%）；
  2. `M=511/512`：`W(c4,M) ≤ 1.03 × W(a,M)`（tail 与主块都不能被开关拖慢）；
  3. 全部 10 个 M 的数值守卫通过；
  4. `fwd` 与 `rev` 两个方向的 `selected_gain` 都 > 0（单方向噪声不能赢）。
- **标签**：
  - **PREFILL-WIN**：`selected_gain ≥ 3.0%` 且守卫 1–4 全过 → 下一轮做 e2e
    （prefill 的 M 开关）。
  - **PREFILL-PARTIAL**：`selected_gain ≥ 3.0%` 但某个守卫/数值/方向失败 → 不进入 e2e，
    报告具体失败项；这**不是**关闭，也不是赢。
  - **PREFILL-CLOSE**：`selected_gain < 3.0%`（含 c4 更慢）→ **M 开关方向彻底关闭**，
    写进 `EXPERIENCE.md` 与 `BACKLOG.md`，不留尾巴。
  - **INCOMPLETE**：缺测量点/窗口无效；只报 bound，不主张任何收益，也不关闭方向。
- `≥3%` 是本单预注册的胜线（#508/#510 的 0.265–0.41% 是这条度量链在 30-rep 下的分辨极限；
  本单 15-rep + 双向 + 7 shape 聚合的分辨率仍远低于 3%）。**不因结果接近 3% 而改线。**

### 2.5 设备预算与卫生

- 设备窗口 **≤ 20 min**（`ARM_BUDGET_S["prefill"]=1200`）；fwd/rev 两个进程；若一个方向失败，
  driver 只重试一次；预算耗尽则 INCOMPLETE。
- 两把 Metal 锁由外层 `orchestrate/lock_run.py` 一次持有
  （`~/.cache/enginetailor/metal-measure.lock`、`/tmp/enginetailor-metal.lock`），
  `--acquire-order argument --acquire-timeout 600`；窗口内部不再加锁。锁被其它 lane 占用时
  **等待或放弃，不绕过、不抢锁、不 `CUDA_VISIBLE_DEVICES` 之类的手工改设备**。
- 预检：swap used < 3000 MB、磁盘 ≥ 8 GB、thermal 0、1-min load < 4；失败则本窗口不测。
- 不加载模型权重；不跑 gate（无候选）；不跑 e2e。

## 3. Part C：三选一结论（本单只写结论，不预支 e2e）

- **PREFILL-WIN** → 下一轮为一个独立的 e2e 任务预注册：caller-side 只在 prefill 的 M≥16
  用 c4，decode/prefill 的 M≤15 保持 a；门是 `bench.py` 的 `timing_verdict.admitted` +
  `gate_final` PASS。
- **PREFILL-CLOSE** → `EXPERIENCE.md` 记一条“prefill 的 M 开关在真实 M 上无 ≥3% 收益”；
  `BACKLOG.md` 把 M 开关方向标为关闭/不再重开，除非出现新的 M 分布或 kernel 版本。
- **PREFILL-PARTIAL / INCOMPLETE** → 不关闭、不进入 e2e；写清楚缺的那个守卫/窗口，留给下一
  次有窗口的轮次。

## 4. 复现（测量前写好，测量后只填 RESULT）

```bash
python3 -m unittest tests.test_dlite_proj_gemm_jump           # CPU，64 tests
python3 probe/dlite_proj_gemm_jump.py --plan                 # 冻结的 plan，无 MLX
python3 orchestrate/lock_run.py \
  --lock ~/.cache/enginetailor/metal-measure.lock \
  --lock /tmp/enginetailor-metal.lock \
  --acquire-order argument --acquire-timeout 600 -- \
  ~/Agent4Kernel/clef-m4-env/bin/python probe/dlite_proj_gemm_jump.py \
  --window --execute --arm prefill --python ~/Agent4Kernel/clef-m4-env/bin/python \
  --archive runs/dlite-prefill-m512-20261118/prefill
python3 probe/dlite_proj_gemm_jump.py --summarize --archive runs/dlite-prefill-m512-20261118/prefill
```

原始 receipt 留在 `runs/dlite-prefill-m512-20261118/prefill/`（本盘，不入库）；`RESULT.md`
写全判定所需的数字与 sha256。

## 5. 本轮不改的东西

- 不改 `enginetailor/`、`Target`/`Draft`/`Engine`、oracle、gate、workload、`targets/`、判据。
- 不产生候选、不主张默认切换、不跑 e2e、不跑 gate。
- 不在 M=16/32 的数上外推；不把 M4 的结论外推到 M1 Pro/M2。
</content>
