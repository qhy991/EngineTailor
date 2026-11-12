# run: dlite-prefill-p0-20261112

- branch:      task/dlite-prefill-p0-20261112
- base:        d12c6d96 (origin/main, 含已合并的 #301)
- worktree:    /Users/haiyan-mini/src/EngineTailor/dlite-prefill-p0-20261112
- host:        Apple M4 (10 cores), 16 GiB unified memory
- target:      qwen35-4b-dlite-m4-bf16-v1 (Qwen3.5-4B + DLite)
- issue:       #324/#325 判 dlite GO 后的第一步 (P0 只读 prefill 分解)
- device_runs: **0 at the time of this commit.** 本文件在任何设备运行之前落盘并提交；
               阈值此后不改。测量结果写入同目录 RESULT.md，不回头改本文件。

本文件是**预注册**：判据先于测量。这是 #322 的方法 —— #322 在 Clef 上把「≥10% 墙钟」
写死在测量之前，实测 ≤1.9%（差 5.3×）直接 NO-BUILD，没有事后调门槛的余地。

- slug: `dlite-prefill-p0-20261112`
- branch: `task/dlite-prefill-p0-20261112`
- base: `d12c6d96`（origin/main，含已合并的 #301）
- target: `qwen35-4b-dlite-m4-bf16-v1`（Qwen3.5-4B + DLite，M4 / 16 GiB）
- 本轮性质：**只读剖面，不改源码，不改 suite / 判据 / oracle，不声称任何验收**
- 来源计划：`runs/next-model-prework-20261112/RESULT.md` §3.8（#324/#325 判 GO）

---

## 0. 前置事实（本轮核验，非引用）

| 核验项 | 结果 |
|---|---|
| 模型权重 `~/Agent4Kernel/models/Qwen3.5-4B-851bf6e` | **6/6 文件哈希逐位吻合** pinned revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| draft `~/Agent4Kernel/models/Qwen3.5-4B-DLite-bf98d74` | **2/2 吻合** `bf98d74ae84ac9cd74219a73b4a603f16ff42332` |
| oracle `targets/qwen35-4b-dlite-m4-bf16-v1/reference/oracle.json` | **在仓内** |
| 外部数据根依赖 | **无**。只有 `ENGINETAILOR_MODEL_DIR` / `ENGINETAILOR_DSPARK_DRAFT_DIR` 两个环境变量，均指向存在的目录 |

**→ dlite 没有 Clef 的 `DATA_ROOT` 级障碍：注册 gate 在这台机器上是能跑的。**
这是选它而不是继续磨 Clef 的结构性理由之一，记录在案以便日后复核。

## 0.1 负载素材来源（real-question 协议）

`targets/qwen35-4b-dlite-m4-bf16-v1/workload.json`，26 例冻结用例：

- 16 例 short（78–2115 token，权重合计 0.5）+ 10 例 long（1024–32768 token，权重合计 0.5）
- 每例带真实 `messages`（zh/en 的 tool use / coding / retrieval / conversation / documents）、
  `rubric`、以及 **`prompt_token_ids` + `prompt_ids_sha256`**（token 序列被钉死）
- timing 只取 4 例：`agent-4096` 0.15、`agent-8192` 0.15、`documents-2048` 0.10、`documents-8192` 0.10

**不使用随机 token、不使用重复文本做长度探针。** 本轮只跑其中 2 例（见 §3）。

## 0.2 两个未闭的前置（本轮不绕，只记录）

1. `targets/qwen35-4b-dlite-m4-bf16-v1/README.md:63-64` 写着
   `Out of scope: … and the ANE.` → 任何 ANE 份额的**源码**工作（P2）需要 owner 一次
   scope amendment。**P0 只读剖面测的是现有 GPU 路径，不受此限。**
2. `CAMPAIGNS.md` 的 cell 表里**没有 dlite 的行**（只有
   `campaigns/qwen35-dlite-m4-20261030/OBJECTIVE.md`）。按 EXPERIMENT §5c A4，
   没有 OPEN cell 不得 dispatch source 任务。**P0 是 archive-only 探针，可以做；
   P2 之前需要 owner 补 cell 行或 `campaign init`。**

---

## 1. 判据 A：沿用 #325 §3.8 的 P0 三条，一字不改、不放宽

| # | 判据 | 阈值 | 不满足时 |
|---|---|---|---|
| ① | prefill 占加权 suite | **≥ 25%** | **STOP**，写收据 |
| ② | 8K 非 MLP GPU 窗口 | **≥ 1.0 s**（藏住 25% 份额的 0.76 s）；**≥ 2.0 s** 则 50% 档也有机会 | **STOP**，写收据 |
| ③ | 口径自洽：`agent-8192` 的 prefill 反推 vs GPU-only 模型 18.83 s | 差 **≤ 15%** | 先解释口径再定，**不得直接判 GO** |

① 或 ② 不满足 → 本轮直接 STOP，不进 P1，不建任何 ANE 程序。

## 2. 判据 B：本轮新增一条机制判据（只加不减）

| # | 判据 | 阈值 | 不满足时 |
|---|---|---|---|
| ④ | 非 MLP 的 GPU 工作是**一个连续的可隐藏窗口**，还是被 `mx.eval` / 同步点切碎？ | **最大单个连续可隐藏窗口 ≥ 0.76 s**（25% 份额的 ANE 腿长） | 即使 ② 过也判 **STOP**，写机制收据 |

**为什么加这条。** ② 用 FLOP 反推会轻松通过：8K 的非 MLP prefill = 67.27 − 37.06 =
**30.21 TFLOP ÷ 3.573 TFLOP/s = 8.46 s**，比 0.76 s 宽 11 倍。但那是算术不是测量。
Clef 的教训正是：「ANE 腿有多长」从不是决定性的，决定性的是 `mx.async_eval` 放在哪、
哪一段 GPU 工作真的在 ANE 的等待窗口里跑
（`runs/clef-decompose-20261112/RESULT.md` §10.1 的自我更正：把
`mlp.total − ane_predict` 当成「GPU 腿」是错的）。**④ 才是 P0 真正值钱的信息。**

## 3. 范围：便宜版两点探针

| 项 | 本轮 |
|---|---|
| 跑哪些例 | **只跑 `agent-4096` 和 `agent-8192`**（timing 权重合计 0.30） |
| 不跑 | 16K / 32K（内存墙，且 #325 已判需 32 GB 主机做干净 A/B）；documents 两例留给补满五点的那一轮 |
| 产出 | TTFT、prefill 墙、GEMM 达成率、**非 MLP GPU 窗口及其连续性（④）**、peak / swapout 账本 |
| 不产出 | 任何 A/B、任何收益数字、任何 gate 结论 |

## 4. 纪律

- 不改源码、不改 suite、不改判据、不改 oracle；
- 双 Metal 锁；每个 run 用**新的 `--out`** 目录；
- swapout 账本：计时窗口内 swapout 增长 ≠ 0 → 该窗口 **VOID**，不进表；
- 峰值 guard **12 GB**（P0 档）；swap > 8 GB 或磁盘 < 8 GiB **立即停**（起始 17 GiB）；
- 激活后 free；
- **判据不放宽。** 测不了就写「本机测不了」，不写「测了不好」。

---

## 5. ANEWeave 四条判据在 dlite 上的纸面预判（测之前写死）

曲线来源：`runs/ane-weave-next-target-plan-20261110/RESULT.md` §0（一手归档）。
dlite 每层 MLP gate/up/down = 3 × 2560 × 9216 = **70.8M 参数 = FP16 141.6 MB**。

| 判据 | 纸面预判 | 算术 |
|---|---|---|
| **R1 速率** `r(V) ≈ 6.13 − 1.56·ln(V/35MB)` TMAC/s | 25% 档 **PASS**、50% 档 **PASS**、100% 档 **FAIL** | 35.4 MB → **6.11**；70.8 MB → **5.03**；141.6 MB → **3.95**（对 P1 的 ≥4.5 门） |
| **R2 边际交易 / 腿平衡** | 每个可行档的 ANE 腿都被 GPU 腿远远盖住 → **ΔP ≈ ΔS** | 25%：ANE 0.76 s（含 +10–20% 争用税 → 0.84–0.91 s）vs GPU 16.23 s；50%：1.73 vs 13.64 s。**与 Clef 短段相反**——Clef 是候选把 ANE 推过 GPU 才出现 exposed tail，这里推不过去。约束落在**驻留**与 **host 串行门**，不在腿平衡 |
| **R3 重叠前提** | **prefill PASS，decode FAIL** | prefill 有对等并行伙伴（非 MLP 占 8K prefill FLOP 的 **44.9%**）；decode 侧 ANE 流式 41–60 GB/s 对 GPU 94.2 GB/s 无带宽红利 |
| **质量门** | **可执行**（dlite 相对 Clef 的优势） | oracle 在仓内 + 模型哈希已核验；顺序仍是 isfinite → corr ≥ 0.99 → `gate_final` → 26 例语义；先 FP16，本轮不碰 int8 |

**host 串行门的量**：Clef 实测 ANE 每调用固定开销 **2.70 ms**（五点拟合 R² 0.9996）。
dlite 32 层 = **86.4 ms**，对 16.23 s 的 prefill 墙是 **0.53%**，可忽略。
*caveat*：dlite 的分块口径未知，6.11 TMAC/s 来自 Clef / qwen-image 的 Core ML conv 程序，
**dlite 的 gate/up/down 程序形状不同，P1 必须重测，不得照抄。**

## 6. 事前预测（#322 的做法：先写，后对）

1. **①②③ 全过**，P0 返回 GO。
2. 真正的闸门会移到 **P1 的 R1 实测速率**（程序形状不同）与**驻留**，
   以及 §0.2 的两个 owner 前置。
3. **如果 ④ 发现 GPU 窗口被同步点切碎，那才是 P0 的真结论**，
   届时 dlite 的 ANE 份额方向当场收档，与 ①②③ 是否通过无关。

预测写在此处，**测完逐条对账，对错都记**。

## 7. 本轮不主张的

- 不主张 dlite 会拿到任何收益；§5 全是纸面上界。
- 不主张 cell 状态变化；dlite 在 `CAMPAIGNS.md` 里还没有行。
- 不主张 ANE 进入本 target 的 scope；那要 owner 的 amendment。
