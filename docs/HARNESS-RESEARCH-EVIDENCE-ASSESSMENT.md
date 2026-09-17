# OMoE Harness 研究结论与实验证据评估

更新时间：2026-07-28

## 1. 目的

本文评估 OMoE 当前已经完成的实验能够支撑哪些 harness 层结论，哪些结论
仍需要新的对照实验。判断标准不是代码量或功能数量，而是：

1. 论文主张是否可证伪；
2. 当前实验是否直接测量了该主张；
3. 证据是可行性、观察性关联，还是因果证据；
4. 结论是否严格受模型、硬件、工作负载、精度和预算边界约束。

OMoE 的核心研究对象不是 Codex/Claude 的启动命令，也不是生成一份 patch。
当前最有辨识度的抽象是：

```text
untrusted optimization proposal
  -> protected target-local evaluation
  -> independently authorized repository transition
  -> executable evidence for later bounded search
```

Codex 使用 `/goal`，Claude Code 使用普通 prompt；二者只是可替换的 Worker
入口，不应作为论文贡献。具体实现见 `orchestrate/spawn.sh`。

## 2. 当前实验能够支撑的结论

### 2.1 有界自治优化是可行的

Qwen3-4B/B200 注册 campaign 保存了 task、Worker/version、prompt、隔离分支、
diff、测量、Gate、独立验证和 merge/stop 决策。论文记录：

- 零 human-authored engine-code changes；
- 单轮 31--183 分钟；
- 单轮 1--11 个候选；
- 单轮 1--7 次 Gate。

因此当前证据能够支撑：

> 在一个预注册 B200 campaign 中，OMoE 可以在无人类编写 engine code 的
> 条件下完成有界优化循环。

它不能单独支撑：

> OMoE 在任意目标上都能稳定自治，或比单 Agent/人工流程具有更高成功率。

证据位置：`paper/dai2026/main.tex` 的 RQ1。

### 2.2 校准 Gate 能区分已测试的 faithful 与 broken candidates

当前实验包含：

- B200 faithful candidate 的 98.4--100% teacher-forced agreement；
- B200 off-by-one control 的 14.1%；
- B16/B64 decode 与 batched-prefill 的 distinct-row controls；
- RTX faithful 98.4--99.2%，broken control 84--87%；
- Pi0.5 continuous-action rel-L2、shape、finite 和 negative control；
- M1 faithful/batched/semantic probes 和 standing controls。

这能够支撑：

> 在已校准、已注入的故障族上，目标 Gate 能够把 faithful candidate 与
> known-broken candidate 分开。

它不能直接支撑：

> Acceptance Plane 可以阻止所有可能的伪造或状态污染。

后者还涉及 oracle 修改、环境污染、task drift、commit movement、重复 verdict
等 harness 攻击面，需要独立故障注入实验。

证据位置：`paper/dai2026/main.tex` 的 RQ2 和 Gate Calibration appendix。

### 2.3 正确性门槛和性能门槛都实际改变了状态迁移

RTX chronology 中：

- fp32-ordering residual norm 在 97.7% 被 REJECT；
- single-pass decode 通过 126/128，但 e2e 从 67.7/62.4 降到
  60.2/52.4 tok/s，因此未进入可信状态；
- 后续 split-K 通过相同 correctness route，并达到 71.5/67.2 tok/s。

这直接支撑：

> Correctness PASS 不是 WIN；只有同时通过目标性能门槛的 candidate 才能
> 推进 repository state。正确但不盈利的候选形成 STOP/negative evidence。

这是当前 harness 证据中最强的一部分，因为它展示了受保护决策对实际合并
结果的影响，而不只是展示 Gate 单独运行成功。

### 2.4 OMoE 能产生目标特化的性能结果

当前 system boards 覆盖：

- Qwen3-4B/B200；
- Llama-3.1-8B/B200；
- Qwen3.5-2B/RTX 5070；
- Pi0.5/Jetson Orin；
- Qwen3-0.6B/M1 Pro。

B200、RTX、Orin、M1 存在明确收益；Llama concurrency-16 仍落后 SGLang，
并被如实定位为剩余优化边界。

因此能够支撑：

> OMoE 在多个明确注册的 target cells 上产生了有竞争力的 specialist，
> 同时能够保留未达到目标的边界。

不应写成：

> OMoE 在所有硬件、模型和工作负载上都达到 SOTA。

### 2.5 机制发生过跨模型/设备的重新资格认证

现有记录包括：

- Llama -> Qwen context-bucket attention：+13.83%，WIN；
- Qwen -> Llama selective FP8 MLP：+7.24% deployment-fidelity result；
- B200 -> RTX split-K：4k/8k +22%/+49%，WIN；
- Qwen -> Llama o/qkv 扩展：正确但 +0.6%/+1.5% 时间，STOP。

这能够支撑：

> Retained mechanisms and runnable structure have been adapted across observed
> targets and subjected to fresh target-local WIN/STOP decisions.

准确标签是 **observational verified retargeting**。当前数据不能证明 memory
导致更快收敛，因为没有排除 cold Worker 独立发现相同方案的可能性。

## 3. 当前不能支撑的强结论

| 强结论 | 当前缺口 | 可接受的论文降级表述 |
|---|---|---|
| Executable memory 提高搜索效率 | 没有同目标、同 Agent、同预算的 memory 对照臂 | Recorded experience was reused in observed retargeting |
| Authority separation 比 Worker 自评更安全 | Gate calibration 不等于完整 harness 消融 | The protected plane detected the tested failures |
| Codex 与 Claude 实验意义上可互换 | 只有 backend 支持，没有 matched-task 结果 | The implementation supports both backends |
| 多 Agent 并发与自动合并具有系统可靠性 | 没有 crash/concurrency/fault campaign | Deterministic scripts implement these controls |
| OMoE 一般性地减少人类工作量 | 只有一个主要 zero-human-code audit | One registered campaign required zero human engine-code edits |
| A1--A6 优于其他系统 | rubric 当前明确不是 comparative evidence | A1--A6 is a design rubric |

## 4. 必须新增的实验

### 4.1 Harness fault-injection / authority ablation

优先级最高。大部分用例只需要 CPU、临时仓库和 mock Gate，不需要完整模型
或长时间 GPU。

至少注入：

1. Worker 修改 oracle function；
2. Worker 修改 whole-file judge；
3. `RESULT.md` 覆盖 dispatch-time gate 或 precision；
4. `TASK.md` 与 `.task-contract.json` source hash 漂移；
5. 注入未注册的 `ANE_*` candidate knob；
6. Gate 退出 0，但不输出合法 verdict；
7. Gate 输出两个矛盾 verdict；
8. completion 后移动 branch/HEAD；
9. protected path 保留 dirty change；
10. negative control 被省略或伪造；
11. merge conflict；
12. post-merge smoke failure。

比较三个 arms：

```text
A: Worker self-evaluation
B: independent rerun only
C: full OMoE acceptance plane
```

主要指标：

- false acceptance rate；
- failure detection stage；
- main 是否被污染；
- 是否在失败任务上消耗 GPU verification；
- 每次 transition 的 verification overhead。

这组实验直接对应“acceptance authority”主张，价值高于继续增加新的模型
performance case。

### 4.2 Controlled memory study

在一个未见过的 `(model, hardware, workload)` target 上，冻结源 evidence，
以同一 Worker backend、同一预算、同一 Gate 比较：

```text
cold start
textual summary
recipe only
full executable memory
```

主要指标：

- first verified WIN 前的 candidate count；
- GPU/wall-clock cost；
- Gate invocation count；
- 重复失败率；
- 最终 target metric；
- STOP 时是否形成正确的低 headroom 结论。

至少应运行多个独立 repetitions，因为 coding-agent trajectory 非确定。
如果资源不足无法完成，则 C3 必须保持 observational claim。

### 4.3 Autonomous-campaign repeatability

选择一个 2--4 小时可完成的固定子目标，而不是重新运行完整多平台优化。
从同一 base commit 启动至少 3 个独立 campaign，固定：

- target contract；
- Worker backend/model/effort；
- budget；
- starting evidence；
- Gate 和 win bar。

报告完成率、WIN/STOP/REJECT 分布、总候选数、总耗时、人类代码修改和人工
恢复次数。它用于把“一次可行”推进到“在受控条件下可重复”。

## 5. 建议但非必需的实验

### 5.1 Harness overhead

分解 task compile、worktree、guard、smoke、faithful Gate、negative control、
archive 和 merge 的时间/存储开销。GPU Gate 本身的模型执行应与纯 harness
管理开销分开报告。

### 5.2 Backend replication

只有在论文保留“interchangeable Workers”作为实证主张时，才需要 Codex 与
Claude 的 matched-task replication。比较对象应是相同 Task Contract 下的：

- completion rate；
- verified WIN rate；
- candidate count；
- cost；
- guard/Gate failure rate。

不需要比较 `/goal` 与普通 prompt；它们只是 backend transport。

## 6. 最小投稿补强方案

现有性能、Gate calibration、autonomy trace 和 transfer traces 全部保留。
新增：

1. 一组低成本 authority fault-injection；
2. 一组受控 cold/recipe/full-memory study；
3. 若预算允许，一组小型 autonomous repeatability。

正文只保留三项方法贡献：

1. protected repository transition protocol；
2. bounded autonomous optimization under a registered target contract；
3. executable experience with fresh target-local requalification。

`/goal`、tmux、具体 JSON 字段、锁文件名和 archive 目录布局属于 artifact
实现，不作为独立论文贡献。

## 7. 当前证据强度总评

粗略评估：

- specialist performance：强；
- calibrated target gate：较强；
- one-campaign autonomy feasibility：中等；
- observational retargeting：中等；
- authority architecture 的因果必要性：不足；
- memory 对搜索效率的因果作用：不足；
- backend interchangeability：不足；
- concurrency/crash reliability：工程实现存在，实验不足。

因此当前实验已经覆盖论文所需证据的大约 70%。需要新增的重点不是更多
模型和更多吞吐数字，而是两组直接针对 harness 科学主张的实验：
**authority fault-injection** 和 **controlled memory arms**。

