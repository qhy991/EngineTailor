---
campaign: qwen3-asr-m2-astra-msl-3h-20261008
campaign_state: stopped_incomplete
terminal_event: 131
terminal_utc: 2026-10-08T00:21:18Z
terminal_reason: max_tasks=6 dispatched and none running
tasks_archived: 6
source_trials: 5
control_tasks: 1
calibration_status: FAIL
performance_gain_admitted: false
source_promotions: 0
accepted_integration: ddc2f47903777c0898971b9ce48b2e0bce3855f1
latest_verified_prototype: 19b7f552c76ea465ba1e08e8a251bbaa76cb487c
---

# Qwen3-ASR / Apple M2：三小时 MSL campaign 结果

**管理目标已执行至合法终态。实际 MSL、局部子图、decoder block 和完整 decode step 的正确性能力均已建立；没有获准的端到端加速或源码集成。**

Campaign 在 **2026-10-08 00:21:18 UTC（北京时间 08:21:18）** 进入 `stopped_incomplete`。终止事件131记录的原因是六项任务预算用完、没有运行中任务。创建时间为前一天21:47:07 UTC，至终态共2小时34分11秒，未延长三小时上限。后续读取时出现的“max_wall_hours exceeded”是当前时间的派生提示，不改变事件131的实际终止原因。

全部六项任务通过 supervisor 的独立验证并归档到本地 `main`，六个 task worktree 和任务 ref 均按精确候选/归档检查清理。最后一项在00:14:23 UTC交付，00:15:16 UTC归档，早于00:17:07 UTC源码工作截止。随后仅进行管理收尾，没有新设备实验。

本报告只覆盖这条三小时 campaign。之后的其他 campaign 不属于本报告的实验、预算或结论。

## 固定目标和依据

- Qwen/Qwen3-ASR-1.7B，revision `d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`，原始 BF16。
- Apple M2 `applegpu_g14g`，17179869184字节统一内存，macOS15.7.3，MLX0.31.2。
- 六条真实语音，中文三条、英文三条，batch1，原语言提示和空上下文，greedy max256，EOS151643/151645，逐请求新 KV。
- 原始官方 teacher trajectory、suite、权重与初始 MLX 完整转录保持冻结。
- Manager 与六个 worker 使用 Codex/gpt-6-astra/xhigh；派发时逐次确认 fast=0、Goal verified。
- 设备作业使用约定 Metal 锁。没有新增包安装、量化、音频或输出长度变更，没有修改 oracle/gate/benchmark。

最终[整体审计](TERMINAL-AUDIT.json)核对合同与TASK哈希、精确源码补丁、归档提交、全部质量日志、冻结原文、历史控制、预算与清理收据。六个运行归档共1654个文件已存在于本地main历史。各轮管理侧审计保留在[manager-evidence](manager-evidence/)。

## 六项任务

| 任务 | 精确候选 | 已证明的结果 | 处置 |
|---|---|---|---|
| [TG256 residual + RMSNorm](../../runs/asr-m2-astra-msl-residual-rms/RESULT.md) | `ceffcb74` | Authored MSL 在真实 ASR prefill/decode 中求值。23组原语检查最大0 BF16 ULP。每次完整遍历3780次双输出调用。 | STOP，仅归档、默认关闭 |
| [TG32 single-SIMD](../../runs/asr-m2-astra-msl-single-simd/RESULT.md) | `995216b` | 正确性通过；固定局部诊断12/12个decode捕获中位耗时高于TG256，约高24%–45%。没有证明具体硬件原因。 | STOP，未沿用该几何 |
| [完整 post-attention 消费者编译](../../runs/asr-m2-astra-msl-consumer-compile/RESULT.md) | `c279dac` | MSL→MLP→residual纯子图可复用。28个callable、196次tracing、3584次复用/遍历。隐藏输出一致。 | STOP，完成时间存在反向样本，无性能准入 |
| [显式状态 decoder block](../../runs/asr-m2-astra-msl-block-compile/RESULT.md) | `fa1b6cca` | 252个真实状态检查包含全部28层的256→512增长。完整hidden/KV、offset、mask和未写槽位行为一致。每个block只trace两种容量。 | STOP，仅归档、默认关闭 |
| [完整 decode step](../../runs/asr-m2-astra-msl-full-step/RESULT.md) | `19b7f552` | 一个图覆盖embedding、28个block、norm/tied head/argmax及全部56个KV输出。129次decode，2次tracing、127次复用，87个token值、117个位置。 | STOP，能力正确，无获准加速 |
| [完整图同源码 A/A](../../runs/asr-m2-astra-full-step-aa/RESULT.md) | 同一 `19b7f552` | 完整40臂、240 warmup行、240测量行、80次评分。只恢复既有源码，未引入新机制。 | STOP，校准FAIL |

完整step的两种容量运行图各有28个CustomKernel、85个RMSNorm、197个Matmul、56个DynamicSliceUpdate、56个RoPE、28个SDPA和argmax。管理侧重新检查双MSL输出到实际返回结果的依赖路径，以及随后实际求值的结果。额外lifted-output诊断显式求值7560个MSL结果数组，核对3612个动态mask；普通输出与lifted输出的全部返回组一致。

这些记录证明编译范围与执行能力，不证明一个图等于一个GPU kernel，也不证明物理dispatch数量、寄存器、spill、流量或GPU-busy占比。

## 模型正确性

六项任务的独立数值检查均为 **134/135 = 99.2593%**，中文 **27/27**、英文 **107/108**。同一个初始qwen-en prefill步差异保持不变。各轮负控均正确拒绝 **0/135** 的损坏预测。

六条自由生成的完整原始/候选转录、token和EOS均一致，具有具名语义审查与 `SEMANTIC REVIEW ACCEPTED`。这是对固定目标的回归检查，不是新建的广泛ASR准确率或事实金标准。

本轮所有原语、状态、图和模型证据都绑定到相应精确候选。二进制张量保留在Git外，归档包含URI、大小、SHA256、生产者与恢复说明。

## 最终校准为何失败

最后一项复用既有shared-Engine程序，仅改变BASE源码身份与结尾解释文字。`plan/analyze/host/memory`及采集循环保持原样。A、B两个标签执行同一个完整图、同一个Engine，绝不是两个源码版本的前后性能比较。

采集在派发后125.527秒开始，耗时1027.131676秒，完整交付固定集，没有删样本、归一化、重抽样或可选停止。

- 同源码标签总体几何均值比：**B/A = 1.0002948461523993**。
- 固定90% log区间：**[-0.044225791602743154, 0.04481539699037251]**，包含0。
- 总体绝对偏差条件通过，但每例区间 **[1/1.03, 1.03]** 未全部通过。

| 越界样例 | B/A | 原定区间 | 结果 |
|---|---:|---:|---|
| FunASR中文 | 0.9611298669603899 | [0.9708737864, 1.03] | FAIL |
| AISHELL中文 | 1.2383982202179171 | [0.9708737864, 1.03] | FAIL |

[管理侧复算](manager-evidence/full-step-aa-audit.json)核对了每个臂、全部480行、80次数值评分、精确顺序、所有主指标和置信区间。总体均值接近1不能替代每例检查。八组历史/当前控制均保留为原结果，没有将失败重标为通过，也没有认定漂移原因。

各轮普通请求计时是不同运行上下文，不构成配对源码比较。本轮没有完成可准入的稳定正增益及独立确认。因此 **0 WIN、0 ENABLE、0 source promotion**。

## 保留的源码与未解决工作

最新经正确性验证的实验源码为 `19b7f552c76ea465ba1e08e8a251bbaa76cb487c`，精确补丁在[完整step归档](../../runs/asr-m2-astra-msl-full-step/diff.patch)。accepted integration仍为 `ddc2f47903777c0898971b9ce48b2e0bce3855f1`。`Engine`默认public，实验路径需要显式candidate选择。

101条recipe均完成适用性评估，但仍有9条相关recipe关联到五个未解决方向：attention backend、constant preparation、host scheduling、projection fusion和完整prefill编译。这些方向保持blocked，并未被测量噪声或预算证明为无效。[当前覆盖表](OPTIMIZATION-COVERAGE.md)区分能力、局部诊断和性能采用。

后续性能准入仍需新的、有依据且前瞻注册的测量安排，以及配对源码比较和独立确认。不能重抽这组固定数据来取得有利标签。

本campaign没有完成公开ASR入口交付或hardware-qualified receipt，也没有执行远程发布。科学搜索与性能覆盖明确未完成。

## 收尾状态

- Canonical状态：`stopped_incomplete`，事件131。
- 六项任务独立验证、main归档及task清理：全部完成。
- 完整性审计：[TERMINAL-AUDIT.json](TERMINAL-AUDIT.json)，PASS。
- 先前原始数据和冻结原文：保持不变。
- 本报告和最终终态审计已保存到工作区。当前权限将`.git`设为只读，因此新收尾文件未提交；六个实验归档及各轮审计已有本地提交。
