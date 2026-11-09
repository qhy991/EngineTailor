---
slug: qwen-image21-round25-ane-attn-20261109
round: 25
issue: https://github.com/qhy991/EngineTailor/issues/242
pr_apxinf: https://github.com/qhy991/apxinf-metal/pull/65
branch_apxinf: agent/ane-attention-split（实现线；实现 + 五臂 receipt/log + 机制说明 + recipe `ane-offload-marginal-trade-and-engine-contention`，随 #65 合入）
tip_apxinf: a6f2312b（round-23 合并 #56 + 默认开翻转 #57 + 两条 H2 实验提交之上）；round 实现合入 apxinf-metal#65
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB（测量由实现线在独占 Metal 锁内完成；本归档线未做任何测量、未持锁）
workload: 512² composition-en seed 42，shipped INT8 MLP split（6656 行）；Phase A 臂 + `to_out` 8/32 头，Phase C 臂 h ∈ {4, 8, 16}，token 切 A/B 探针，sdpa/整头/真实形状/GPU 角色探针
lever: attention 上 ANE 的三个方向（A=to_out 头组列切、C=整头含 softmax·AV、token 切 MLP）+ 调度方向（megakernel、task scheduling）全部实测收档；机制 = ANE 速率随程序权重体积下降且不随 token 摊薄
verdict: STOP（三路全负：A +8.6%、token 切 +4.0%、C 最好 +11.1%；megakernel ≤1.76% 与 4 图交叠 0% 不实现；ane-install 按进程摊销 −14.7% 保留为工作流级收益；shipped INT8 6656 列切已是最优点）
effect: no engine change（三路实现均在开关后默认 0，回滚 byte-identical；shipped 路径未动）；工作流收益 = 一进程连续多 prompt（−14.7% wall，非引擎）
archive_only: true
started_utc: 2026-11-08T23:08:45Z
finished_utc: 2026-11-09T06:53:48Z
skills:
  - apple-ane（ANE offload 背景；L13 收益吸收、L26/L31 CPU 回落鉴别在本轮复现/验证）
recipes:
  written: []
  consulted: [ane-offload-marginal-trade-and-engine-contention（apxinf-metal#65 新增；核心：单程序空载探针看不到块内第二程序争用 ×0.55 与阻塞式 host predict 关键路径易主）]
wiki:
  consulted: []
raw_evidence: issue #242 十三条 owner 评论（设计更正 → Phase A → sdpa 探针 → pivot → token 切 STOP → RESULT v1 → tokens 探针 → RESULT v2 草稿 → megakernel → Phase C 强制探针 → Phase C STOP → RESULT v2 定稿；全文链接见 RESULT.md §14）+ apxinf-metal#65（实现/receipts/log/recipe）+ Phase A 判定时刻未提交 diff（experiments/qwen-image21-round25-ane-attn-20261109/attn_phase_a.diff）
notes: 本轮双线分工 = owner 指定：实现线唯一 = 本地 Claude 会话（tmux ane-opus），按 Phase A（to_out 头组切分）→ Phase C（整头含 softmax·AV）推进、跳过 B；Open-Cake（本线）只做归档/文档，不测量、不碰 Metal 锁。Phase C 质量四例未跑（判据合取，速度支已判死，owner 定稿记录）。预存问题：encode_cache LRU 测试干净 HEAD 8/8 挂，与本轮无关，owner 另开 issue。
---

# META — #242 Round 25（attention → ANE：Phase A / Phase C / token 切分三路全 STOP，机制查明，shipped 6656 已最优）

见同目录 `RESULT.md`。
