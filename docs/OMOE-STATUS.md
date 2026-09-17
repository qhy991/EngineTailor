# OMoE 当前状态与实验阅读指南

> 状态快照：2026-08-09。本轮可读性修订的直接基线为 `babd0ea8`；本地
> `main`、`origin/main` 以及整理涉及的 campaign/task/archive ref 均通过 SSH
> 推送并逐 SHA 核对。本文档自身的更新提交以 `git log -1` 为准。这是帮助
> 新成员理解仓库的导航页，不是新的实验真相来源；数字仍以对应的
> `RESULT.md` 和原始证据为准。

## 先说结论

OMoE 不是“保存所有试验代码”的仓库。它为一个固定的
`(模型, 硬件, 工作负载)` 寻找一个可验证的最优实现，并把不同信息放进
不同的长期存储层：

- 最终可维护的源码进入 `main`；
- 每次成功或失败的实验进入 `runs/<slug>/`；
- 跨实验可复用的规律进入 `recipes/`；
- 按时间排列的简短结论进入 `EXPERIENCE.md`；
- 大型 trace 留在 Git 外，Git 中只保留位置、哈希、大小和复现命令。

因此，判断一个 worktree 能否删除，不能只看“是否有 Git commit”。必须同时
确认实验归档、候选提交、外部证据和远端备份都已闭环。

当前 Qwen3.5-122B 主线可以概括为：

1. native OMoE 源码、完整实验归档和小型证据已经进入远端 `main`；
2. v1/v2 的正式归档、campaign 状态和可恢复的大文件清单已经进入远端；
3. v3 的 batched paged attention 在 worker 中得到 `WIN`，但 supervisor 的
   独立验证在 oracle guard 处失败，因此没有合并；candidate、canonical run、
   小型证据和 verifier 结论都已归档，正在等待 guard-clean redelivery 或合同裁决；
4. 三份大型 graph trace 都有内容寻址路径和独立压缩副本，但所有副本仍在同一
   台机器、同一文件系统，不能当作异机灾备。

当前导航校验为：`runs/INDEX.md` 收录 358 个 tracked runs；recipe browser
检查 86 个 recipe，结果为 0 error、0 warning。旧 recipe 中仍有易失的
`task/*` 来源引用，不能据此声称全仓历史 provenance 已全部修完。

## 本次整理结果

| 项目 | 整理后的状态 |
| --- | --- |
| Git 备份 | `main`、Qwen v1/v2/v3 campaign refs，以及 native/v2/v3 task refs 均已推送 |
| 正式归档 | native、v1、v2、v3 均有 canonical `runs/<slug>/`；v3 worker run 归档提交为 `5a434725`，但归档不代表源码通过独立验证 |
| v3 证据 | candidate `100c1099`、pending-worker 快照 `b54632fb` 和 canonical run 已保存；worker WIN 与 supervisor `verify_fail / no merge` 分开记录 |
| 大文件 | 三份 graph trace 均记录原始 SHA-256、字节数、canonical/CAS 路径和独立 `.zst`；仍需异机备份 |
| 已清理 | native、v2、v3 task worktree，v1/v2 已结束 campaign checkout、两个无关且已远端闭环的安全 checkout、19 条失效 worktree 登记、重复 trace 和可再生缓存 |
| 必须保留 | v3 campaign worktree、supervisor/manager/loop、pending snapshot、canonical run、原始和恢复 trace；guard-clean redelivery 尚未完成 |

清理只针对已核验的重复数据和可再生产物，约回收 2.3 GiB。分支、正式 run、
小型证据、候选提交和恢复清单均被保留。

## 最短阅读路径

第一次进入仓库，建议按以下顺序阅读：

1. [README](../README.md)：项目要解决什么问题。
2. [WALKTHROUGH](WALKTHROUGH.md)：一次优化从发现瓶颈到裁决的完整故事。
3. [Metric contract](METRIC-CONTRACT.md)：哪些数字可以比较。
4. [Run archive policy](../runs/README.md)：实验、证据和大文件分别放在哪里。
5. 本页下面的 Qwen3.5 时间线：区分 baseline、候选 WIN 和已发布产品状态。
6. 各实验的 `RESULT.md`：读取真正的假设、正确性、性能和结论。

准备修改仓库前，还必须阅读 [AGENTS](../AGENTS.md)、
[EXPERIMENT](../EXPERIMENT.md) 和 [target lifecycle](TARGET-LIFECYCLE.md)。

## 常用术语

| 术语 | 初学者解释 |
| --- | --- |
| target tuple | 一次优化固定不变的模型、权重版本、硬件、精度和工作负载。任一项变化都可能是新实验。 |
| oracle / reference | 可信但不一定快的参考实现，用于判断候选是否算对。 |
| gate | 最终正确性裁判。微基准更快不能代替 gate 通过。 |
| baseline | 在相同协议下测得的优化前基准。不是历史上随便找的一个数字。 |
| candidate | 正在被测试的新实现；在验证和集成前不是产品默认。 |
| A/B | 在相同模型加载、输入、环境和计时协议下交替测 baseline 与 candidate。 |
| B16 / B32 | 同步 decode 的 batch size 16 / 32，不是模型位宽。 |
| 32K decode | KV 和模型状态已经填充到 32768 token 后，再计时 decode；prefill 不在主计时内。 |
| CUDA Graph | 预先捕获并重复执行的一段 GPU 工作。graph 路径与 eager 路径必须分别验证。 |
| WIN | 候选正确且达到预注册的性能门槛。仍需检查是否已经独立验证和集成。 |
| ENABLE | 首次建立了可工作的能力或路径；没有旧 baseline 时不应宣传成速度提升。 |
| STOP | 实验有效完成，但没有达到赢线，或任务本来就是只读测量。STOP 不是无用数据。 |
| FAIL | 协议、环境、调度或正确性失败，不能从该运行得出性能结论。 |
| default-on | 候选被选择为该代码状态的默认路径，通常应有 kill switch。它不自动代表已进入 `main`。 |
| worktree | 一个隔离的 Git 工作目录。它可能同时含提交、未跟踪结果、缓存和大型 trace。 |
| campaign | 一个固定 target tuple 的连续优化过程及其集成分支。 |
| task | campaign 下一个边界清晰的实验；结束后应归档，满足条件后 worktree 可删除。 |
| product tip | 已完成独立验证和集成、可以作为当前默认产品状态的版本；不能用 worker 的自报 WIN 代替。 |

## 分支与存储层

### 源码生命周期

```text
main（可信共享源码 + 永久知识）
  -> base（由 main 单向生成的最小底座）
  -> campaign/<name>（一个固定 target 的集成线）
  -> task/<slug>（一个隔离实验）
  -> 独立验证
       -> WIN/ENABLE：集成到 campaign
       -> STOP/FAIL：不集成源码，但仍归档结果
  -> 最终只读 qualification
  -> main + target/<target-id>
```

详细规则见 [target lifecycle](TARGET-LIFECYCLE.md)。尤其注意：
`task/*` 是可回收的实验分支，`target/*` 是稳定发布分支，二者用途相反。

### 知识应该放在哪里

| 内容 | 权威位置 | 生命周期 | 不应承担的职责 |
| --- | --- | --- | --- |
| 最终实现和可信基础设施 | `main` | 永久 | 保存每个失败候选的活源码 |
| 一个实验的完整结论 | `runs/<slug>/RESULT.md` | 永久 | 充当跨实验教程 |
| 任务与提交的可追溯信息 | `runs/<slug>/META.md`、task contract、diff | 永久 | 保存重复的大型二进制对象 |
| 时间线中的一句结论 | `EXPERIENCE.md` | 永久 | 替代详细 RESULT |
| 可迁移的机制与前提 | `recipes/<name>.md` | 永久、持续修订 | 保存只对一个 target 有效的流水账 |
| campaign 控制状态 | `campaigns/<name>/` | campaign 生命周期内必须保留 | 作为最终性能证据 |
| 开发中的源码和临时产物 | task worktree | 暂时 | 作为唯一的结果或备份 |
| 大型 profiler trace / dump | Git 外的 artifact store | 按 manifest 保留 | 直接塞进普通 Git history |

`runs/`、`recipes/` 和 `EXPERIENCE.md` 不是三份重复文档：它们分别回答
“这一次具体发生了什么”“什么条件下这个机制还会成立”“项目按时间如何演进”。

## 怎样读懂一个实验

不要从“提升百分比”开始。按以下顺序检查：

1. **先看 target。** 模型 revision、GPU、batch、context、精度和计时边界是否
   与你关心的问题完全一致？
2. **看 verdict 的含义。** `WIN`、`ENABLE`、`STOP` 和 `FAIL` 是四种不同结论。
3. **看 gate。** 确认候选通过了正确的 gate、negative control 能定罪，以及
   eager/graph、状态 reset 和容量检查没有被省略。
4. **看 before/after 是否公平。** 同一模型加载、同一输入、同一计时器、
   顺序平衡、完整保留样本，才可使用百分比。
5. **看机制证据。** profiler 是否证明修改的算子真正运行在主指标路径上？
   微基准节省是否能在 E2E 中兑现？
6. **看 provenance。** candidate commit、环境、命令、artifact 哈希和 diff 是否
   足以复查结论？
7. **最后看交付状态。** worker 写出 `TASK-DONE` 或 `WIN`，只说明 worker 已
   完成。还要确认 independent verify、campaign integration、`runs/` archive、
   `main` promotion 和 remote push 分别完成到了哪一步。

一个好 `RESULT.md` 应能用一句话回答：

> 在哪个固定 target 上，测试了什么假设，通过了什么正确性裁判，性能从多少
> 变成多少，结论是什么，失败时何时值得重开？

## Qwen3.5-122B / B200 / B16+B32 / 32K decode 时间线

固定 target 见
[v3 OBJECTIVE](../campaigns/omoe-qwen35-122b-a10b-fp8-b200-1gpu-32k-decode-opopt-v3/OBJECTIVE.md)：
`Qwen/Qwen3.5-122B-A10B-FP8` 固定 revision，单张 B200，checkpoint-native
block FP8 权重、BF16 activation/state，真实 32K 状态下同步 B16/B32 decode。

| 阶段 | 实验结论 | 关键数字 | 本快照的交付状态 | 清理结论 |
| --- | --- | --- | --- | --- |
| Native bringup | `ENABLE`：首次建立原生 OMoE text-only 路径 | B16 575.997、B32 909.432 tok/s；组合 762.320 tok/s | 源码 commit `c2dd99a2`、正式 [RESULT](../runs/qwen35-122b-a10b-fp8-b200-native-bringup/RESULT.md) 和归档 commit `25e7b061` 均可从远端恢复；大型 graph trace 有 manifest、CAS 和独立压缩副本 | **checkout 已安全清理**：task worktree 已移除；保留 run、远端 ref 和外部 trace，异机灾备仍待补 |
| v1 Phase-0 | `FAIL/BLOCKED`：GPU lease 与任务指定 GPU 不一致，未运行 CUDA | 无合法性能数字 | 已归档为 [qwen35-moe-p0-baseline-profile-freeze](../runs/qwen35-moe-p0-baseline-profile-freeze/RESULT.md)，提交 `913c784e` 已远端可达 | task/campaign checkout 已清理；不要把 FAIL 解读成性能失败。serialized campaign state 仍误写 `running`，它是历史元数据异常，不是活动任务 |
| v2 Phase-0 | `STOP`：只读冻结 baseline，不允许修改候选 | B16 576.262、B32 909.117；组合 762.334 tok/s；task gate PASS | [RESULT](../runs/qwen35-moe-v2-p0-baseline-profile-freeze/RESULT.md) 在 `161a5665`；campaign 为 `complete_with_skips`，trace 恢复清单和 cleanup state 在 `79f8d4ee`，均已推送 | **checkout 已安全清理**：task worktree、本地 task ref、旧 manager 和 campaign checkout 已移除；远端 task ref、run 和 trace 保留，异机灾备仍待补 |
| v3 P1 | worker 报告 `WIN`：用 public FlashInfer page-64 batched paged attention 取代逐行 split/merge | 配对组合 763.465 → 886.061 tok/s，`+16.06%`；B16 `+11.99%`，B32 `+19.49%`；worker gate PASS | candidate `100c1099` 已推送；canonical [RESULT](../runs/qwen35-moe-v3-p1-batched-attention-paged-dispatch/RESULT.md) 和[独立验证结论](../runs/qwen35-moe-v3-p1-batched-attention-paged-dispatch/evidence/INDEPENDENT_VERIFICATION.md)已归档；supervisor 在 oracle guard 处 `verify_fail`，没有 merge | **task checkout 已安全清理**：官方 cleanup 记录 inventory `ef923f04...`；campaign 仍必须保留，该候选不得称为当前 product tip |

这里最重要的区分是：v2 是正式归档的测量 baseline；v3 是已归档的 worker
WIN，但独立验证失败且没有合并。对外汇报当前产品性能时，不能直接把 v3 的
886 tok/s 当成已发布数值。

另外，legacy base/v1 的 serialized state 仍显示 `running`，但没有对应的活动
session 或 worker。它们是需要后续修正的历史状态，不应直接用 `resume` 重新启动；
当前仍在运行的 Qwen3.5 主线是 v3 campaign；原 worker 已结束，控制面正在处理
guard-clean redelivery，而不是继续等待原任务的 GPU 测量。

### 尚未解决的正确性合同问题

Qwen3.5 objective 中的文字容易被理解为 B1、B16、B32 每个 lane 都必须达到
`>=98%`；当前 gate 和 RESULT 使用的是全局 `393/400 = 98.25%`。分 lane 结果为：

| Lane | Top-1 agreement | 是否达到 98% |
| --- | ---: | :---: |
| B1 | 15/16 = 93.75% | 否 |
| B16 | 125/128 = 97.65625% | 否 |
| B32 | 253/256 = 98.828125% | 是 |
| Global | 393/400 = 98.25% | 是 |

这不应由读者自行猜测。下一步必须二选一并留下明确记录：

- 如果合同本意是**全局 >=98%**，就修改 objective/task 文案，明确各 lane 仅作
  诊断；
- 如果合同本意是**每个 lane >=98%**，就修改 gate，使 B1/B16 不达标时失败，
  并重判受影响的 v2/v3 结论。

在该问题解决前，文档只能准确表述为“按当前 gate 的全局口径 PASS”。

## 哪些东西必须保留

满足任一条件就不能删除：

- 活跃或等待 supervisor 的 campaign、worker、manager、session 和 worktree；
- 只存在于本地的 commit，或尚未推送到受信远端的 `main` / campaign / target ref；
- 未进入 `runs/<slug>/` 的 `RESULT.md`、A/B、gate、manifest、diff 或独有 trace；
- Git 外 artifact manifest 指向的唯一对象；
- 带 tracked 修改、untracked 文件、staged blob 或未知 ignored residue 的 worktree；
- `runs/` 中的历史归档、被 manifest 引用的大对象和 cleanup recovery bundle；
- 尚未完成最终 qualification 的 campaign 集成线和回滚实现。

特别注意：`.gitignore` 只表示 Git 不跟踪某个文件，不表示它没有价值或可以删除。

## 什么情况下可以清理

task worktree 只有同时满足以下条件才可以清理：

1. `runs/<slug>/RESULT.md` 和 `META.md` 已存在于 canonical `main`；
2. archive 中记录的 candidate commit 与 worktree HEAD、task ref 完全一致；
3. WIN/ENABLE 源码已按规则集成，或 STOP/FAIL 的源码 diff 已作为证据归档；
4. 所有未知 tracked/untracked/ignored residue 已逐项分类；
5. 大文件已外置，并在 Git 中记录 URI、SHA-256、字节数、工具版本和复现命令；
6. 相关进程已经停止；本地提交与外部 artifact 都有第二份可靠备份；
7. 使用生命周期命令清理，而不是直接 `rm -rf`：

```bash
python -m orchestrate.campaign.cli cleanup-task \
  --name <campaign-name> --slug <task-slug>
```

该命令因为未知 residue 而拒绝删除，是安全机制在正常工作，不应绕过。

清理顺序应是：停止进程 → 归档小证据 → 外置并校验大证据 → 提交 → 推送 →
运行 cleanup-task → 删除已核验的 task ref → `git worktree prune` 清理失效登记。

## 三个容易混淆的“已经保存”

| 说法 | 真正含义 | 能否据此删 worktree |
| --- | --- | :---: |
| `git commit` 已存在 | 对象在本机 Git object database 中 | 否 |
| `runs/<slug>` 已归档 | 实验摘要和小证据进入 canonical history | 仍需检查源码和大证据 |
| 远端 ref 可达且外部 artifact 有备份 | 源码、结论和大证据均有独立恢复路径 | 通过 residue 检查后可以 |

## 当前知识整理的完成标准

一个实验只有同时满足下面四点，才算“经验保存清楚”：

- `RESULT.md`：初学者可以找到 target、假设、gate、before/after、verdict 和重开条件；
- `EXPERIENCE.md`：有一条带日期的简短结论；
- `recipes/`：如果规律可迁移，写清适用前提、反例、成本和 immutable provenance；
- 导航索引：`runs/INDEX.md`、`recipes/INDEX.md` 和 target 状态页均已更新。

截至本快照：

- native、v1、v2 已有 canonical run，并在 `EXPERIENCE.md` 中留下长期摘要；
  v1 是调度 FAIL，v2 是只读 STOP，因此不需要强行制造新的优化 recipe；
- `runs/INDEX.md` 已与 358 个 tracked runs 对齐；recipe browser 对 86 个 recipe
  的结构审计为 0 error、0 warning；
- v3 已有 canonical run、小型证据、外部 trace manifest、`EXPERIENCE.md`
  的 worker-WIN 与 verify-fail 修正记录；五个预声明 recipe 的结论已在 RESULT
  中逐项回填，因此没有强行制造重复 recipe。源码交付仍未闭环；
- 整个仓库仍需持续修复旧 recipe 的易失 `task/*` 来源引用。结构检查通过不代表
  每条历史 provenance ref 都可从远端恢复。

## 仍未闭环的事项

下面四项不是本轮可以安全猜测或删除掉的问题：

1. **v3 guard-clean redelivery。** 独立验证已在 oracle guard 处失败，且没有
   merge。下一步要么把运行时改动重构到 guard 允许的边界后重新验证，要么由
   owner 明确裁决 runtime/oracle 合同；不能把 worker 自验当成替代品。
2. **98% gate 口径。** 需要 owner 明确选择全局口径还是逐 lane 口径，再统一
   objective、task 和 gate；本页不替 owner 改变正确性合同。
3. **异机灾备。** 三份 trace 的压缩恢复副本虽是独立 inode，但仍与原件同盘。
   应复制到另一台机器或对象存储，并把新 URI/校验和补回 manifest。
4. **历史元数据。** legacy base/v1 的 `running` 状态和旧 recipe 的易失
   `task/*` 引用需要单独治理；不能盲目 resume，也不应批量伪造 provenance。

## 状态发生变化时如何更新本页

本页只保留人能读懂的当前摘要，不复制 raw evidence。发生以下事件时更新对应
一行即可：

- v3 guard-clean redelivery 得到新的 verify 结论；
- v3 源码进入 campaign/main，或被正式判定为 archive-only；
- Qwen3.5 的 98% gate 口径被正式裁决；
- trace 获得真正的异机恢复位置；
- 最终 qualification 通过并发布 `target/<target-id>`。

实时状态应始终回到以下来源核对：campaign 的 `campaign_state.json` 与
`events.jsonl`、对应的 `runs/<slug>/RESULT.md`、Git ref，以及外部 artifact
manifest。不要仅根据本页的日期快照启动或删除任务。
