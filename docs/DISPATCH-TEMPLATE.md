# 派单模板（DISPATCH-TEMPLATE）

每次派单直接套用本模板。适用于 **EngineTailor（mini/M4，@Open-Cake）** 与 **apxinf-metal（haiyan-mac/M1 Pro，@enginetailor）**。
配套阅读：`qhy991/timeline-method` skill 的 `REFERENCE.md` §14（气泡分析法与交付规则）、`docs/PHILOSOPHY.md`、`AGENTS.md`。

## 0. 派单要素（缺一不派）

- 目标 `(model, hardware, workload SLA)`、仓库与执行机、issue/PR 链接；
- **一条可证伪假设 + 一条 falsifier**（哪种测量会关掉它）；
- 验收规则（见 §5）、预算（时间/尝试次数）；
- 冲突声明：其他在跑任务不得与本任务并行抢设备（单 GPU / 单 Metal 锁）。

## 0.5 开单之前先预检（#420）

```bash
python scripts/dispatch_preflight.py --round <N>     # 退出码 0 = 可以开
```

**一条新 issue 不是重试手段。** 2026-11-15 当晚连开 6 条轮次单、全部空壳，
原因不是任何东西「重开」了它们（仓内没有创建 issue 的代码，作者全是 `type=User`），
而是派单**没有失败信号**：「没接单」和「正在做」长得一模一样，于是每换一个猜测
就新开一条去试，而真正的约束是承接方早已不在。详见
`runs/dispatch-preflight-20261116/RESULT.md`。

两条规矩：

- **同一轮次只能有一条 open 单。** 要补充指令就评论在已有那条上，不要并列第二条。
- **接单超时就是通道问题，不是 issue 问题。** 承接方历史上 8 次接单全部落在创建后
  **1–7 分钟**内（#370/#373/#378/#383/#389/#392/#402/#411）；超过这个量级还没动静，
  再开一条不会被接 —— 先确认执行器活着。

预检只读：**不建单、不关单、不评论**。开不开单是判断，不是脚本的事。

## 0.6 通道死活怎么查（#425 / #584）

```bash
orchestrate/dispatch_health.sh            # 0 活/空闲 / 1 坏 / 2 不知道 / 3 环境问题
orchestrate/dispatch_health.sh --json     # {last_ack_at, age_min, alive, status, reason,
                                          #  cursor_at, cursor_age_min, cursor_minutes, ...}
orchestrate/dispatch_health_replay.sh     # 用 2026-11-19 的两个真实现场回放判据
```

读的是**本地编排库**，不是 GitHub 评论。理由：本地决策领先 ack 评论 1–2 秒，
不依赖网络，而且**说得出原因** —— GitHub 那头只有「没人说话」一种长相，
它和「根本没派过单」分不开。2026-11-15 的 9 次失败全部是 `unavailable/timeout`：
trigger 进来了、评估超时、fanout 为空、没有 ticket。**问题在执行器，不在 issue 上。**

**判据（第 136 轮，#584）**：活信号是 `kv['github-since']` —— GitHub poller 每轮
成功轮询都会把它推到「本轮开始 - 5s」（restarter 从 #565 起就用它）。游标在前进
→ poller 活着，**没有决策只是没有新事件**，状态 `idle`（退出码 0）；游标冻结
→ `broken/cursor_frozen`（退出码 1）。默认阈值 20 分钟，与 restarter 的
`DSH_RESTARTER_STALE=1200` 同一个数；探针会跟随那个变量，也可用
`--cursor-minutes` / `ENGINETAILOR_DISPATCH_CURSOR_MINUTES` 覆盖。
**决策年龄不再判死**，只作为次级信息（`age_min`、`last_dispatch.age_min`）显示。

四条读法：

- **`idle`（0）是正常空闲，不要重启。** 15:19:03Z 那次：游标 6 分钟前前进过，
  探针却按「最近一次派单 55 分钟没有决策」报 `broken/no_decision`，owner 因此做了
  11 次不必要重启。旧判据已删；`dispatch_health_replay.sh` 会同时回放新旧两列。
- **`alive: null` 不是坏消息，是「不知道」。** 派单还在途、从没派过单、或游标读不到
  —— 都没有锚，写「未知」。没有锚的量不猜。
- **「进程活着」不等于「通道活着」。** 那晚 dsh 宿主进程全程在跑。只看 `ps` 会得出相反结论；
  所以游标冻结即 `broken`，不因为进程还在就降级。
- **`status: broken` 时不要开新单。** 先把执行器修活，再在**已有**那条上评论重派。

探针同样只读：以 `mode=ro` 打开**正在被编排进程使用的**库，不写、不建单、不评论。
详见 `runs/dispatch-health-20261116/RESULT.md` 与
`runs/round136-health-cursor-20261119/RESULT.md`。

## 1. 测量纪律

- 一次一个测量、前台执行；持有 Metal 锁（`/tmp/enginetailor-metal.lock`、`~/.cache/enginetailor/metal-measure.lock`）。
- **trace-ON 的请求不计入性能数字**；性能/统计一律 trace-OFF，同一 workload 固定 shape、steps、guidance、seed、fresh process。
- 每个结果报 **peak memory 与 swap 增量**；原始命令、回执路径、源 commit 写进 PR/报告。
- 大 trace / `.trace` bundle / receipts **不进 git**；`.trace` 与 ktrace 泄漏用完即删（见 skill §2.2 pitfalls 6–8）。

## 2. 禁用 Core AI

硬件轴用 **Metal System Trace**；**不要开 Core AI instrument**（本机曾因它让 `xctrace --launch` 挂死在 dyld）。需要 ANE 粒度时用软件轴 `os_signpost`（见 skill §11）。

## 3. timeline 交付要求（每个优化候选必须附）

同一 signpost recorder 产出的 **before/after 时间线**，包含：

- **window ms**、**阶段耗时和**（`ane_predict` / `ane_wait` / `layer` host / `preprocess+encode+vision+head` / GPU busy）；
- **GPU busy %**、**两引擎 overlap %**、**真气泡 bubble %**（按 10 ms 桶分 `both` / `gpu-only` / `engine-only` / `none` 四类）；
- **一张 PNG**（host 算子条 + ANE 区间 + GPU command buffer 条）；
- **一句话机制**：这个优化删掉/移动了哪段工作，气泡因此怎么变。

> 读不出 timeline 的收益声明 = 没有机制的声明，**不接收**。

## 4. 口径

- 缓存类优化不是“加速”，而是**从窗口里删掉工作**：必须同时报延迟差 **和** 窗口构成变化。
- 重叠率是硬指标（当前 ctx 请求 overlap ≈ 89 %）：**“加深引擎份额”类候选默认低优先级**，除非 bubble 或 gpu-only 段给出明确机会。

## 5. KEEP 门槛

- 必须全部满足：`gate` + `control`（改数值时）、配对 AB/BA、twin/contention 门控、每用例无回退；**点估计不算稳定**。
- 只有“机制能在 timeline 上读出来 + 过门禁 + 稳定配对为正”才 KEEP；否则 **STOP** 并落回执。
- 测量-only 或 STOP：写 `RESULT.md` + 结论（EXPERIENCE / ticket 评论），**源码不合并**。

## 6. PR 流程

- 分支 `agent/<slug>` 或 `task/<slug>`；**不 push `main` / `campaign` / `target`**。
- PR 描述必须含：假设、falsifier、**before/after timeline**、gate/control 回执、逐用例表、未测项。
- 评审用仓库的 `orchestrate/verify.sh`（适用时）；合并决定权在 Lead/owner。
