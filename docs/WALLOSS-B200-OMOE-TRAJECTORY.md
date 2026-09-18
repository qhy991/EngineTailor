# Wall-OSS-0.5 / B200 OMoE 优化轨迹与收益拆解

更新时间：2026-07-28  
固定目标：Wall-OSS-0.5，1× NVIDIA B200，B=1，双 448×448 camera，
H=32，D=26，10 次 Euler updates，checkpoint-native BF16

## 结论

Wall-OSS 的实验结论已经足以形成一条清晰的模型优化轨迹，但在本次整理前，
它们没有全部按 OMoE 的三层记忆结构进入主分支：

1. `EXPERIENCE.md` 只完整记录到 RMSNorm，并且 R2/R3 的两条自动记录把
   local WIN 写成了最终 WIN，没有反映随后独立验证的 rel-L2 失败。
2. 主分支 runnable portfolio 只有 `official_eager`、`fused_rmsnorm` 和一个
   早期不可运行的 `cuda_graph_replay` reject；R6--R12 的实现仍在各自
   worktree。
3. 通用 graph recipes 已存在，但没有一条 recipe 表达 Wall-OSS 实际发现的
   graph-boundary ladder 和 “2 graphs 比 1 个 19,839-node graph 更快” 这一
   负结论。
4. 主分支 `runs/` 只归档到 R2/R3；R6--R12 的任务结果和原始证据仍在
   `$HOME/ane-walloss05-b200-*` worktree。

本次整理已经补齐时间线审计、transferable recipe、机器可读数据和论文风格
图，但没有擅自把 branch-local runtime 合入主分支。因此现在是：

> chronology 和 generalized lesson 已 canonicalized；runnable variants 与
> raw-run archive 仍是部分完成。

![Wall-OSS B200 optimization trajectory](../paper/dai2026/fig_walloss_optimization_trajectory.svg)

图中 accepted ladder 使用各阶段有代表性的 verified median，只用于展示状态
演进；这些值来自不同实验 epoch，不能当成同一次逐步消融。下方 paired
breakdown 才是每一阶段可以正式归因的性能收益。

## OMoE 保存状态审计

OMoE 的知识面由 `EXPERIENCE.md`、runnable variants、`recipes/` 和
`runs/` 共同组成。当前状态如下：

| 资产 | 本次整理前 | 本次整理后 | 尚存缺口 |
|---|---|---|---|
| chronology | RMSNorm 有；R2/R3 最终状态错误；R6--R12 缺失 | 已追加 R3 correction 与 R6--R12 WIN/STOP 条目 | 无需重写旧记录；新 correction 是审计真值 |
| runnable variants | 主分支只有 eager、RMSNorm 和早期 reject | 未改变 | R6/R7/R9/R11 的可运行实现仍在 worktree；R8/R10/R12 rejects 也未进入主分支 portfolio |
| transferable recipes | 有通用 denoise graph replay | 新增 `fixed-contract-vla-megagraph-ladder` | 后续可把 recipe 迁移到其他 VLA/固定 shape workload 复验 |
| raw run archive | 主分支到 R2/R3 | 新增 manifest 和稳定 evidence locator | R6--R12 的小型 decisive evidence 尚未迁入主分支 `runs/` |
| campaign state | 早期 R2/R3 campaign，3 次 STOP | 未改变 | R6--R12 没有并入同一 canonical campaign event stream |
| paper artifact | 无 Wall-OSS 专用图 | SVG、PNG/PDF preview、TikZ source、JSON manifest | 尚未插入论文 `main.tex`，避免未经选择改变正文 |

因此，“实验有没有保存”与“是否完全符合 OMoE memory contract”需要分开回答：
实验结果没有丢失；但直到 runnable portfolio 和 canonical `runs/` 完成迁移前，
仍不能说三条记忆腿全部闭环。

## Accepted optimization ladder

```text
official/profile anchor
  684.920 ms
      |
      v
fused RMSNorm
  543.195 ms
      |
      v
R6 fixed-index suffix graph
  189.405 ms
      |
      v
R7 one flat action mega-graph
  121.243 ms
      |
      v
R9 vision graph + action graph
   84.565 ms
      |
      v
R11 certified prepared boundary
   80.212 ms
```

从 `684.920 ms` 的初始 profile anchor 到 R11 的 `80.212 ms`，代表性状态
变化为 `8.539×`，延迟下降 `88.289%`。这是跨实验 epoch 的 trajectory
summary，不是一个严格配对的总加速数字；论文中应使用 “representative
verified states” 描述，而不能把它写成单次 causal ablation。

## 可归因的 paired performance breakdown

| 阶段 | 机制 | 同阶段 baseline | candidate | Δ latency | 相对变化 | 结论 |
|---|---|---:|---:|---:|---:|---|
| RMSNorm | 73 个 action RMSNorm 使用 reviewed fused helper | 595.250 ms | 543.195 ms | -52.055 ms | -8.75% | WIN |
| R6 | 修复 `rot_pos` race，固定索引 suffix graph replay | 669.384 ms | 189.405 ms | -479.979 ms | -71.705% | WIN |
| R7 | 9 个 suffix replay 折叠为 1 个 flat action graph | 176.533395 ms | 121.242602 ms | -55.290793 ms | -31.3203% | WIN |
| R9 | 固定 vision tower 捕获；vision/action 两个 sibling graphs | 125.134568 ms | 84.565176 ms | -40.569392 ms | -32.420611% | WIN |
| R11 | certified prepared input，删除 graph 间 host sync | 85.220581 ms | 80.212460 ms | -5.008121 ms | -5.876657% | WIN / landing GO |
| R12 | vision + action 组合为一个 whole-call graph | 80.050808 ms | 81.864988 ms | +1.814180 ms | +2.266286% | STOP |

这些阶段内 delta 不能相加，因为每一行使用自己的同进程、同环境 paired
baseline。它们可以回答“这一轮改变带来多少”，但不能替代统一环境下从 eager
到 R11 的最终 full ablation。

## 收益来自哪里

Wall-OSS 的主线不是减少模型 FLOPs，而是逐层删除 host/framework/launch
overhead：

| 阶段 | 结构证据 | GPU busy 变化 | 解释 |
|---|---|---:|---|
| RMSNorm | total launches `25,886 -> 22,236` | 未作为主归因 | 删除 3,650 个细粒度 RMSNorm launches |
| R6 | host launches `20,417 -> 3,726`；wall gap `570.261 -> 112.193 ms` | `86.397 -> 74.302 ms`，-14.00% | 最大收益来自固定地址 replay 和 Python/ATen launch 消除 |
| R7 | graph launches `9 -> 1`；tracked host launches `4,213 -> 1,189` | `74.449 -> 72.695 ms`，-2.36% | 55.3 ms wall 收益中只有 1.75 ms 来自 GPU busy |
| R9 | host launches `1,189 -> 80`；CPU self `52.842 -> 11.277 ms` | `72.298 -> 71.743 ms`，-0.77% | vision capture 几乎纯粹删除 host orchestration |
| R11 | pre-action scalar/D2H/stream sync 归零 | `72.111 -> 72.090 ms`，-0.03% | 5.0 ms 收益来自 certified boundary，而非 device math |
| R12 | hot request `2 -> 1` graph launches | child span 仅约 -0.176 ms | 19,839-node 大图的 host/driver cost 抵消了边界收益 |

R11 的约 `80.2 ms` 中，GPU busy 已约 `72.09 ms`。这意味着 launch
orchestration 主线基本到达饱和区，下一阶段若继续追求至少 5% 的收益，必须
从约 72 ms 的 device arithmetic 中证明至少约 4 ms 的可回收上限，而不是继续
只数 graph launches。

## 被拒绝的分支也是轨迹的一部分

| 分支 | 表面结果 | 拒绝原因 | 保留的知识 |
|---|---|---|---|
| R2/R3 | local `591.290 -> 166.830 ms` | 独立验证 rel-L2 `4.105613e-2 > 8e-3` | graph 方向有高 headroom，但依赖 kernel race repair；旧 WIN ledger 不能作为最终真值 |
| R8 | prototype 32/32 layer exact | 正式 real layer0 Q/K 非 bitwise | micro-oracle 和相似 PTX/SASS 不能替代真实层 differential |
| R10 | 可绕过 image-count sync 的表面设计 | `dof_mask.all()` / normalizer 把同步迁移到后面 | prepared API 必须证明删掉同步，而不是移动同步 |
| R12 | one graph、one launch、0 outside-device events | `80.051 -> 81.865 ms`，回退 2.27% | graph 数量不是目标函数；two-graph R11 是当前更优 boundary |

这四条负结果对论文很重要：它们把轨迹从“工程日志”提升为可证伪的优化过程，
展示了 oracle、独立验证、source audit 和 performance gate 如何改变搜索方向。

## 当前 megakernel 定位

R7 是一个 action execution mega-graph；R9/R11 是一个双 execution-megakernel
pipeline：

```text
one vision cudaGraphLaunch
  -> certified prepared boundary
  -> one action cudaGraphLaunch
```

R12 证明 single whole-call mega-graph 在 topology 和 Phase-A 精度上可行，
但性能不成立。因此当前可接受的最优点是 R11：

- 属于 graph-level megakernel / dual mega-graph；
- 不是单一 arithmetic CUDA kernel；
- 不应因为 “one launch” 更像 megakernel 而选择更慢的 R12。

下一条合理路线是对 R11 的约 72 ms GPU busy 做 arithmetic breakdown：
vision/action 的 top kernels、GEMM M/N/K、tile-to-SM 比、HBM intermediate、
register/shared-memory 和 representative NCU roofline。只有其中存在至少 5%
e2e ceiling，才值得进入 layer-local fusion、dual-GEMM epilogue、grouped GEMM
或 persistent scheduling。

## 证据与可复现资产

- 机器可读轨迹：
  `paper/manifests/walloss05-b200-optimization-trajectory-20260728.json`
- 论文风格可视化：
  `paper/dai2026/fig_walloss_optimization_trajectory.svg`
- 论文可直接引用的渲染版本：
  `paper/dai2026/figures/fig_walloss_optimization_trajectory.pdf` 和
  `paper/dai2026/figures/fig_walloss_optimization_trajectory.png`
- 可插入论文的 TikZ source：
  `paper/dai2026/fig_walloss_optimization_trajectory_body.tex`
- transferable recipe：
  `recipes/fixed-contract-vla-megagraph-ladder.md`
- 完整中文实验总结：
  `$HOME/megakernel-analysis/WALLOSS05_B200_MEGAKERNEL_OPTIMIZATION_SUMMARY.md`
- R6：
  `$HOME/ane-walloss05-b200-rotpos-graph-r6/RESULT.md`
- R7：
  `$HOME/ane-walloss05-b200-flat-outer-graph-r7/RESULT.md`
- R8：
  `$HOME/ane-walloss05-b200-vision-qk-rope-r8/RESULT.md`
- R9：
  `$HOME/ane-walloss05-b200-vision-graph-r9/runs/walloss05-b200-vision-graph-r9/RESULT.md`
- R10：
  `$HOME/ane-walloss05-b200-static-image-count-r10/RESULT.md`
- R11：
  `$HOME/ane-walloss05-b200-prepared-padding-r11/RESULT.md`
- R12：
  `$HOME/ane-walloss05-b200-whole-call-graph-r12/runs/walloss05-b200-whole-call-graph-r12/RESULT.md`
