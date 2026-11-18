---
slug: dlite-target-w8-screen-20261118
title: dlite target w8 筛查（预注册）
kind: 只读设备探针，不改 `enginetailor/` 与任何受保护文件，不产生候选，不准入
device_runs: 0
gate: NOT_RUN（筛查复用注册 gate 的数值函数，但不是 `gate_final` 的注册运行，不能准入）
cell: qwen35-dlite-m4
issue: '#525'
related: '#523（拆解），#524（计时方法与投影分段的实测值）'
---

# META：dlite target w8 筛查

**本文件在任何设备运行之前提交并推送，`device_runs: 0`。测后一字不改。** 测量写进同目录 `RESULT.md`。

## 0. 问题

target 的权重精度占每轮字节的 86.3%，此前被写成 out of scope（`runs/dlite-decode-p0-20261113` §5.2），从来没有测过。
本轮筛查：把 target 32 层内的线性投影量化成 int8，数值是否还过注册门槛？verify 是否按字节账变快？
结果只决定要不要派 w8 候选任务（#523 的 T3）。

精度变更按 owner 2026-10-27 的规则允许，前提是声明并经注册 gate 与语义评审判定（target README）。
本轮是候选之前的筛查，不替代那两项。

## 1. 两臂（写死）

- **bf16**：生产路径，不做任何改动。
- **w8**：同一个进程里先按生产方式构造 `Engine`，再对 `engine.model` 中路径以 `language_model.model.layers.` 开头的每个 `nn.Linear` 调用 `mlx.nn.quantize`，`bits=8`、`group_size=64`。
  embedding、tied lm_head、draft 全部不动。逐层量化，每层之后 `mx.eval` 加 `mx.clear_cache()`，峰值 RSS 不超过 12 GB，超过即停。
  RESULT 列出被量化的模块数和量化后的权重字节数。

## 2. 筛查项（阈值与注册 gate 相同，不放宽）

**S1 数值。** 调用 `enginetailor.models.qwen35_dlite.gate.teacher_forced(engine, workload_cases, oracle_cases)` 和 `gate.score`，输入是注册的 `workload.json` 与 `reference/oracle.json`。
总体、zh、en 的 teacher-forced top-1 一致率都 ≥ 0.98 才算过。
RESULT 与 bf16 基线 0.99128 / 0.98889 / 0.99171 对照，并列出 mismatch 个数。zh 的 450 个位置里最多允许 9 个。

**S1 控制。** 在 CPU 上把 w8 的每个预测 token 换成 `(t + 1) % VOCAB`，与 `gate_final --negative-control` 的变换相同，再喂给 `gate.score`，必须判 FAIL。这一条确认筛查用的打分路径能拒绝错误输入。不占设备。

**S2 投机自洽。** 调用 `gate_final.speculative_consistency(engine, workload_cases)`，与 `gate_final.main` 传入的 case 集相同。自洽率 ≥ 0.98，EOS 与 256 token 预算行为正确。
同时取它每例返回的 `mean_accept`，按计时权重加权，与 bf16 的 3.4638 对照。接受数的变化是速度账的一部分。

**S3 字节账。** 用 #524 的 verify 计时方法测 v(1, 8)，ctx ∈ {512, 4096}。每臂一个新进程，顺序 bf16、w8、w8、bf16，共 4 个进程。
w8 ÷ bf16 ≤ 0.80 在两个 ctx 上都成立才算过。

预测的省时：投影字节从 7.14 GB 降到 7.14 × 0.5 × 1.0625 = 3.79 GB（每 64 个权重另有 fp16 的 scale 与 bias）。
投影分段的时间按 0.53 倍缩短，所以省时 ≈ 0.47 × P，P 是 #524 实测的 (1,8) 投影分段毫秒数。
P 取字节下界 73.2 ms 时，v(1, 8) 预测从 101.8 ms 降到约 67 ms，比值约 0.66。
实测省时不到预测的一半，就先查清楚反量化路径为什么没跑到流式带宽，再谈候选。

## 3. 判定

- **DISPATCH**：S1、S1 控制、S2、S3 全过。派 w8 候选任务：引擎开关、`gate_final` 加负控制、bench ABBA、完整答案语义评审。
- **STOP**：任意一项不过。RESULT 写明是哪一项、差多少。不调阈值，不重跑碰运气。

筛查不准入，不改默认，不主张 e2e 收益。

## 4. 卫生与预算

- 卫生规则与 #524 META §3 相同：一层 `lock_run` 持两把锁、预检、锚点漂移 ≤ 3%、swapout 增量为 0、峰值 RSS ≤ 12 GB。
- S1 与 S2 约 25 min（注册 faithful gate 约 24 min），S3 约 15 min。设备总墙钟 ≤ 60 min。
- 探针 `probe/dlite_target_w8_screen.py`，CPU 单元测试 `tests/test_dlite_target_w8_screen.py`。测试覆盖量化谓词选中的模块集合，以及 S1 控制的移位打分。
- 原始 receipt 写到 mini 的 `~/Agent4Kernel/EngineTailor-research-archive/dlite-target-w8-screen-20261118/`，RESULT 引用 sha256。

## 5. 预测（写在测量之前）

| # | 预测 | 把握 |
|---|---|---|
| 1 | S1 总体与 en 过线，zh 贴线，在 0.978–0.988 之间 | 低 |
| 2 | S2 自洽率 ≥ 0.99，接受数变化在 ±3% 以内 | 中 |
| 3 | S3 比值 0.64–0.72 | 中 |
