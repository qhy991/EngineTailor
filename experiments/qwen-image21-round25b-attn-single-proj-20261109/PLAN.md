# Round 25b — 单一 attention 投影上 ANE：切分方案（owner 2026-11-09T09:00Z 批准继续的第一子项）

Issue: https://github.com/qhy991/EngineTailor/issues/242#issuecomment-6736135117
Owner 要求：① 先给切分方案并确认 ANE 侧权重/形状可编译；② 一次一个东西，先做**单一 projection** 的 A/B（fresh process、同窗口、反序复跑），过 parity（42/42、max|Δp| ≤ 0.035）且 swap 干净才算 KEEP；③ before/after 双轴 timeline（GPU busy/ANE busy/重叠/bubble）+ PNG；④ 红线：swap 已用 >8 GB 不开新测量；16 GB 机器测量串行；首个子项证伪即记录机制并停止该方向。

## 1. 选择：to_v 全输出上 ANE（首个子项）

候选空间（round 25 已证伪的不再重复）：A=to_out 头组份额（+8.6%，已测）、C=整头（+11.1%，已测）、token 切（+4.0%，已测）、B=q/k/v 收缩轴切分（round 25 跳过，未测）。**未测且机制上不同的一类：把一个投影的完整输出搬上 ANE**（整个 GEMM  offload，不是份额切分）。选 **to_v** 作代表：

| 候选 | ANE 程序 | feed 时点 | GPU 在 ANE 预测期间的并发工作 | 边界清洁度 |
|---|---|---|---|---|
| **to_v（选定）** | 1×1 conv，W_v [4096,4096] FP16（33.5 MB/块），输出 v [DIM,TILE] | attn_input（modulated norm 输出，attention 工作之前） | q、k 两个投影 + RMSNorm/RoPE（≈2×19.3 G MAC ≈ 20 ms） | V 无 norm/rope 尾；文本 V concat 留在 GPU；softmax 全在 GPU |
| to_q / to_k | 同上 | 同 | 另两个投影（同窗口） | 返回后 GPU 要做 RMSNorm+RoPE（多一个消费者） |
| to_out 全列 | 1×1 conv，W_out | **sdpa 输出之后** | **无**（Phase A 已测的结构） | 最差重叠 |

to_q/to_k/to_v 三者重叠窗口相同（另两个投影的 GPU 时间），to_v 的依赖链最短（返回值直接 head-reshape + 文本 V concat + sdpa），所以选 to_v 作为单投影类的最小风险代表。若 to_v 证伪，同类（q/k）不另跑（owner：不要连续试错）。

**与 softmax/KV 的边界**：ANE↔GPU 边界 = 原始 v 投影输出（per-block tile）。softmax（SDPA）与文本前缀 K/V 全部留在 GPU：文本 V 为缓存数组，ANE 的图像 v 返回后在 GPU 上按头 concat（与今日 `MppGemmHeadsWithPrefix` 的文本拼接同语义）。RoPE/RMSNorm 只作用 q/k，不跨边界。同步点仅一个：SDPA 等 ANE 的 v tile。

**数值口径**：ANE 侧 FP16 conv（复刻 GPU 的 BF16 gemm 算术，不经过 r/s 缩放对——同 Phase A 程序的理由：权重与输入均为 FP16，避免缩放往返引入额外舍入）。每块每步一次第二 predict。

## 2. 可编译性确认（无 Metal 锁，主机编译）

程序形状与 Phase A 程序同类（Phase A 的 `attn_program` 在 round 25 已编译并运行过：FP16 1×1 conv、无缩放）。本方案唯一的形状差异：输出通道 4096（Phase A 是 head_cols ≤ 3072）、权重 33.5 MB/块（Phase A 8 头 = 8.4 MB）。用 apxinf-coreml 的编译路径做 compile-only 验证（`program.rs` builder + `compile()`），不需要模型权重（随机权重即可——编译只关心形状/类型），不需要 GPU/ANE 运行、不持锁。验证项：编译成功、placement 在 ANE（compute plan）、权重字节预期。

## 3. parity 口径（对 owner「42/42、max|Δp| ≤ 0.035」的操作化，如与 owner 本意不符请指正）

- 固定套件 = collector 全档（composition-en / poster-zh × 512² / 1024×576，seed 42/43，40 步，step-cache off？——**取 step-cache = 0.25 与 shipped 一致**，因为对照是 shipped ANE build；每步都计算的 parity 用 ratio=0 跑专属臂）。
- 「42」= 每 case 的 parity 检查点数：40 个 denoise step 的 velocity 张量 + 最终 latent + RGB = 42；「42/42」= 全部检查点过阈。
- 「max|Δp|」= 候选臂 vs 对照臂在同一检查点上的逐元素绝对差的最大值（张量与 RGB 均归一到 [0,1]；RGB 为 PPM 解码后像素/255）。
- 阈 0.035 用于每检查点。FP16 单投影的预期：单步 velocity 的 max|Δ| ~1e-3 量级，40 步传播后 RGB max|Δ| 历史上在 0.1 量级（round 25 Phase C：mean 0.0009、max 0.114/像素）——**0.035 的 max 阈预计会 FAIL**，即本方案大概率 parity 支就不过；若如此按 owner 规则记录机制并 STOP。
- A/B 协议：同一二进制（候选 = `APXINF_QWEN_IMAGE_ANE_V=1`，对照 = 0，其余全同），fresh process、同窗口、反序复跑（AB/BA），trace-OFF，每臂报 peak RSS 与 swap 增量。

## 4. 时间表

1. compile-only 验证（本文件 §2，无锁）→ 本回合交付。
2. 实现：`APXINF_QWEN_IMAGE_ANE_V`（默认 0）+ 每块一个 v 程序 + 第二 predict + manifest 键含开关（沿用 round 25 全套门控/回滚纪律）。
3. 引擎 build（release/features mlx；主机工作）。
4. parity A/B + 时间测量（**等双 Metal 锁空闲**，逐次检查 swap < 8 GB）。
5. timeline：os_signpost 打点（request/step/attn 段 + ANE predict 段）+ xctrace Metal System Trace 硬件轴 + 10 ms 桶 both/gpu-only/engine-only/none + PNG。
6. 判定与归档：KEEP（不可能先验排除，但机制先验不利）或 STOP（记录机制：预期落在 6e 第二程序争用 / 6f host 关键路径 / 传输占比 2.05 GMAC/MB）。

## 5. 与 round 25 已合并结论的关系（诚实声明）

round 25 的机制表（#243 / apxinf-metal#65）预测本方向 KEEP 概率低：块内第二程序争用（头程序 ×0.55、MLP 程序 +11.3%）与阻塞式 host predict 关键路径在整头方案里已实测为负；单投影的争用可能更小（19.3 G 单 conv vs 57 算子头程序），这正是本次要量的东西——**单程序探针看不到组合性质，集成 A/B 才看得到**。若实测为负，机制按 6e/6f 归类，方向关闭。
