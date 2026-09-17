---
slug: glm52-b300-local-retrospective-20260809
title: GLM-5.2 / B300 本地实验与 Codex trace 复盘
verdict: AUDIT / NO ACCEPTED OMOE WIN
summary: 旧 SGLang 实验保留 +5.66% winners 与若干算子机制，但 OMOE campaign 在 258 个 rollout、47 个 GLM refs commit 和约 2.84 万行 Phase-0/custody 实现后仍为 0 worker、0 baseline、0 accepted win。
date: 2026-08-09
---

# GLM-5.2 / B300 本地实验与 Codex trace 复盘

## 结论

截至 2026-08-09，本地工作形成了两批性质不同的资产：

1. `B300-OPT-GLM52` 是一轮以 SGLang-DGMK 为实现主体的算子与 serving
   实验。它留下了可复用候选、明确反例和 B300 原始证据，但没有完成
   OMOE 的 teacher-forced 端到端验收。
2. `glm52-b300-bs128-32k` 是把这些资产纳入 OMOE 管理的后续 campaign。
   它完成了目标冻结、recipe 分类和大量远程 gate/custody 基础设施，
   但还没有创建 reference fixture、正式 baseline 或派发任何优化 worker。

因此，当前不能声称“OMOE 已构建并验证了一个超过 SGLang 的 GLM-5.2
引擎”。准确说法是：**已有一个旧 SGLang 全路径候选在历史板上比 stock
快 5.66%，另有一个 SwiGLU 候选快 7.66% 但质量回退；两者都尚未成为
OMOE accepted win。** OMOE 在这轮工作中是 manager、verifier、evidence
ledger 与 target overlay，不是一个已完成的原生 744B serving runtime。

## 固定目标与证据口径

| 字段 | 固定值 |
|---|---|
| 模型 | `GLM-5.2-FP8` |
| 硬件 | B300-M2，8× NVIDIA B300 SXM6 AC |
| 拓扑 | TP8 / DP8 / EP8，DP attention |
| workload | input 32768，prefix 32704，64 个 uncached prompt tokens，output 48，global BS=128 |
| primary metric | median ITL/TPOT，越低越好 |
| 对照 | 同机、同代码板、fresh-server A/B/A 的 SGLang `opt0` |
| OMOE acceptance | teacher-forced top-1 ≥98% + Paris + batched/prefix + negative control + exact A/B/A |

本文把证据分成四级，避免把快的局部数字写成整机胜利：

- `ACCEPTED`：OMOE gate 与完整目标 workload 均通过；
- `SERVING-CANDIDATE`：checkpoint-backed serving 有数据，但 OMOE gate 未通过或未运行；
- `REGION/LEAF`：production ABI、CUDA Graph containing region 或单算子数据；
- `UNMEASURED`：只有实现、静态验证或 profile 假设。

本次复盘没有发现任何 `ACCEPTED` GLM-5.2 结果。

## 已有性能结果

### 旧 serving 候选

| 候选 | 关键结果 | 证据级别 | 结论 |
|---|---|---|---|
| imported winners：FlashMLA P1+c2、graph-only fixed-N/K `o_proj`/`index_q_upproj`、MoE align | N=100 median ITL `33.116 -> 31.243 ms`，节省 `1.873 ms / 5.66%` | SERVING-CANDIDATE | 首个应原样 requalify 的候选；旧板使用 random-id prompt，且无 OMOE gate，不能记为 accepted win |
| route-complete MoE SwiGLU+quant | ShareGPT N=30 A/B/A midpoint `33.296291 -> 30.747176 ms`，`+7.655852%` | SERVING-CANDIDATE | 性能成立，但 GSM8K-50 从 `49/50 -> 48/50 -> 49/50`，默认 OFF，等待 teacher-forced gate |

### 旧 leaf / region campaign

| 方向 | 最强或决定性证据 | 最终 marker / 判断 |
|---|---|---|
| MoE W13，BM128→BM32 | same-fork 三进程聚合 W13 p50 `+8.2501%`；containing region eager `+4.0418%`、graph `+5.8934%`；NCU `102.848 -> 88.528 us` (`+13.9235%`) | `LOCAL_READY WIN`，但没有 8-GPU gate |
| W13 在真实 DP8 serving 的可达性 | 实际 local token bucket 是 M1/M2，注册表只接 M16/M32；日志为 `no_spec`，候选 hit=0。诊断吞吐 `517.9349` vs baseline `518.5175 tok/s` (`-0.1124%`) 不能作为候选性能结论 | 机制性 STOP：leaf WIN 未到达真实 metric path |
| fused QKV M=1024 fixed-N/K | correctness PASS；`quantize_gemm` p50 `104.952 -> 118.464 us` (`-11.406%`)，containing region `162.616 -> 176.904 us` (`-8.077%`) | `LOCAL_READY REGRESS` |
| FlashMLA PTX/tiling variants | 有 B16 graph-only 约 6% 和 B32 combine 约 4.5–5.7% 的局部收益，但 metadata+main+combine containing region 接近 1.00；另一 compaction 方向额外增加约 27–29 us | `LOCAL_READY REGRESS` / `FLAT`，无 8-GPU 价值证明 |
| MoE W2 | correctness 通过；保留的 raw micro timing 看似约 10–14% 更快，但 JIT/cache tree 未冻结，不能归因 | `LOCAL_READY FLAT`，明确禁止性能 claim |
| DeepEP SBO | 旧 profile 中 dispatch 72.3%、combine 5.7%，dispatch mean `867.5 us` 而 median `31.552 us`，显示严重 rank/rendezvous tail；SBO 候选没有 B300 measurement | `LOCAL_READY FLAT`，UNMEASURED |
| NCCL scheduler sync | active-window AllGather 约占 summed active GPU kernel time `1.495%`；latest-rank 后增量尾部 mean `14.34 us` | `LOCAL_READY FLAT`，未运行正式 8-rank A/B |
| benchmark/control plane | schema、artifact、lock、marker 和 comparator 大量加固 | `LOCAL_READY FLAT`，只是基础设施，不是模型性能结果 |

旧 campaign 的八个非 lead leaf 最终是：一个单卡 `WIN`、两个 `REGRESS`、
五个 `FLAT`。没有 `DONE`，没有已接受的八卡 gate；lead 也没有集成候选。

## 算子层面的可迁移结论

### 1. 稳定收益主要来自结构与 shape specialization，不是“手改 PTX”

历史算子归因的五项节省约 `2.57 ms/forward`：MoE tile/tail 约
`1.37 ms`，FlashMLA P1+c2 约 `0.54 ms`，三个 fixed-N/K GEMM 合计约
`0.66 ms`。约 74% 来自 tile、流水和依赖重排，约 26% 来自编译期
shape specialization。没有一项稳定收益能够单独归因给纯 PTX 修改。

### 2. fixed-N/K 是窄而有效的 dispatch specialization

`compiled_dims="nk"` 把固定 N/K 烘焙进 DeepGEMM JIT 模板，M 保持运行时
动态。它在 `o_proj` 和部分 `index_q_upproj` 上有效，但 `q_b` 基本为零，
M=1024 QKV 的 dedicated candidate 反而显著回退。这个技术必须按角色、M
bucket 和 graph/eager 路径逐项晋级，不能当成通用开关。

### 3. FlashMLA 的有效机制是 critical-path 重排

P1 的核心价值是依赖 relocation，c2 是 bucket-aware combine 软件流水；
静态 SASS 更短并不足以证明 graph critical path 更短。新 PTX leaf 中多次
出现“主 kernel 快、完整 region 平”，说明验收边界至少要覆盖
metadata+main+combine。

### 4. 路径命中比 leaf speedup 更早

W13 是最清楚的反例：M16/M32 leaf/region 都能赢，但真实 DP8 serving
产生 M1/M2，候选完全不命中。任何新候选在编译、NCU 或长 A/B 之前，
必须先用实际 server trace 证明 `shape × dispatch × graph capture` 可达。

### 5. bucket 必须独立晋级

B16、B32、M1/M2 的结论不能互相外推。FlashMLA 和 MoE 都出现一个 bucket
快、另一个 bucket 平或根本不命中的情况。global BS=128 并不自动等于每个
rank、每个 op 看到 M16；scheduler 与 EP routing 决定真实 local bucket。

## OMOE campaign 时间线

| 时间 | 发生的事 | 可验证状态 |
|---|---|---|
| 2026-08-03 | 创建 cell 16 与 campaign；导入旧 +5.66% / +7.66% 证据，冻结 ShareGPT workload | 旧数据只作 seed |
| 2026-08-03 至 08-04 | 实现 `gate_glm52`、fixture、bench、remote protocol、SGLang runtime 与 remote verifier | Phase-0 substrate commit `81fd2e24` 增加 20702 行 |
| 2026-08-04 | 依次遇到 empty-blob 校验、jump route timeout、session-loss 误诊、dirty canonical source、cleanup 等待无关 port、缺失 runtime | 均在 fixture 前或 fixture 未完成时 fail-closed |
| 2026-08-04 | source quarantine 229 roots、runtime rematerialization 通过；随后两个并发 local controller 上传不同 bundle | 两个 token 被分配，但无 finalized bundle/request/fixture/verdict；one-shot authority 消耗 |
| 2026-08-04 至 08-05 | 新增 single-controller custody 协议；Stage1 `059049f0` 增加 7710 行，修订 `51cddfeb` 为 8063 行 patch | 仍未进入 baseline；修订分支未进 `main` |
| 2026-08-05 | 发现 all8 probe 用 `O_RDONLY + LOCK_EX` 导致 `EBADF`、59 个 legacy bundle 为 0644、5 个空 namespace root 缺失；durable loop 又被 tmux-resurrect 空壳与本机 Python 假设影响 | manager 恢复后仍无 fixture/baseline/worker |

tracked `campaign_state.json` 仍是 `running`，四个方向全部 blocked，计数为
`dispatched=0, wins=0, enables=0, stops=0`。`main` 停在 `0aa507a7`；最新
preflight 修订在 `task/glm52-b300-phase0-custody-review-r1` 的 `51cddfeb`。

## Codex trace 审计

### 语料与统计

本次只读扫描 2026-07-29 至 2026-08-05 的本地 Codex rollout。筛选条件是
trace 含 `glm52`、`glm-5.2` 或 `glm5.2`；不包含本次 2026-08-09 整理会话。

| 指标 | 数值 |
|---|---:|
| rollout 文件 | 258 |
| 主会话 / 子代理会话 | 35 / 223 |
| `B300-OPT-GLM52` / `omoe` / 其他 cwd | 190 / 60 / 8 |
| 原始 JSONL 总量 | 739170223 bytes（704.93 MiB） |
| 按 `call_id` 去重的工具调用 | 20271 |
| `exec_command` / `spawn_agent` / `send_message` | 10712 / 258 / 2459 |
| `wait` / `wait_agent` / `interrupt_agent` | 3510 / 1462 / 24 |
| 2026-08-03 起 GLM refs 可达的独立 commit | 47 |
| OMOE optimization worker | 0 |

完整机器可读统计在 `TRACE-SUMMARY.json`。原始 trace 含完整上下文、命令和
本机路径，且约 705 MiB，不复制进 Git。外部语料清单摘要是按排序后的
`session_id<TAB>size<TAB>sha256` 行再取 SHA-256：
`0b03b6c3e68737383aaf3162836b21c08af115e1510e2f15e6ab4b7e8eaed83b`。

### trace 暴露的过程问题

1. **baseline 与 acceptance gate 耦合过紧。** SGLang stock 本来可以先按
   冻结 workload 启动并测出一个 `UNQUALIFIED_BASELINE`，但流程要求先完成
   fixture/gate/custody，导致 baseline 也被挡在 Phase 0 后面。
2. **一次性授权放大了普通 preflight 缺陷。** route、权限、旧 bundle、
   缺目录和 lock open mode 都是可重复、无 GPU 副作用的前置错误，却反复
   消耗 review/nonce/branch topology 周期。
3. **审查没有稳定的最小退出条件。** 主会话多次明确要求“停止扩张协议”，
   随后又继续加入 signal handoff、PGID drain、namespace delta、conda-meta、
   inode/lock identity 等机制。结果是约 2.07 万行 substrate 再叠加约
   0.77 万行 custody，而性能循环尚未开始。
4. **并发代理多，线性化 owner 不唯一。** 223 个子代理 rollout、258 次
   spawn 与两个 fixture controller 的实际冲突相互印证。review 可以并行，
   production transaction 必须只有一个可证实 owner。
5. **liveness 以 tmux 名称而非有效进程/Goal heartbeat 判定。** resurrected
   空 zsh 被误认成 healthy manager；默认 conda/bare-python 假设又让
   supervisor 立即退出。用户连续询问进度后才发现 manager 已消失。
6. **技术方向发现晚于治理投入。** 真正决定 W13 的 M1/M2 零命中是一个
   廉价 reachability probe，本应早于 NCU、长测试和新 gate 基建。

这些统计用于说明流程形态，不把工具调用数当作工作质量指标；子代理并行和
独立审查本身不是错误，问题是它们没有把系统更快带到第一个可测 baseline。

## 建议的最短恢复路径

1. 保留当前 campaign 和失败证据，但冻结 custody 功能扩张；只接受已有
   preflight bug 的最小修复。
2. 把“能部署 stock SGLang 并获得 raw baseline”与“候选可被 OMOE 接受”
   分成两个状态。前者可以标记为 `UNQUALIFIED_BASELINE`，不得合并候选，
   但不应等待完整 teacher-forced fixture。
3. 所有可重复、无远端副作用的 preflight 必须在分配 nonce/one-shot
   authority 前通过；只有 request 已发布或 remote transaction 已开始才
   消耗一次性授权。
4. production controller 固定为一个 OS-lock owner；独立 reviewer 最多
   一轮、只检查冻结 snapshot。tmux/loop 健康检查必须验证 Codex 进程、
   Goal 状态和新鲜 heartbeat。
5. 第一个性能任务只做 imported winners 原样 requalification。启动后先
   读取实际 `local_m`、candidate hit/miss 和 graph bucket；若仍是 M1/M2
   或 hit=0，立即 STOP，不运行 NCU。
6. 只有路径可达后才运行相同 prompt、fresh-server A/B/A 和 teacher-forced
   gate。SwiGLU 必须重新通过完整质量板，不能用单题 rerun 抹掉 48/50。
7. 第一块有效 baseline/fixture 一旦产生，立即把本 run 的状态更新为新的
   run；不要回写本复盘来改变历史结论。

## 证据位置

- OMOE 固定目标与 seed：
  `campaigns/glm52-b300-bs128-32k/{OBJECTIVE.md,SEED-EVIDENCE.md,PLAN.md}`；
- OMOE 机器状态：
  `campaigns/glm52-b300-bs128-32k/{campaign_state.json,direction_manifest.json}`；
- Phase-0 失败链：
  `campaigns/glm52-b300-bs128-32k/manager-evidence/`；
- 旧 task verdict：本机外部证据
  `B300-OPT-GLM52/results/glm-*/{STATUS.md,LOCAL_READY}`；
- 旧算子综合报告：本机外部证据
  `glm52_e2e_operator_optimization_methods_report_zh.md`；
- Codex trace 统计、主会话索引与提取约束：本 run 的
  `TRACE-SUMMARY.json` 和 `META.md`。
