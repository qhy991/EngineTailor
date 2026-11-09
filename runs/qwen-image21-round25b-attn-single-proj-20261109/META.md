---
slug: qwen-image21-round25b-attn-single-proj-20261109
round: 25b
issue: https://github.com/qhy991/EngineTailor/issues/245
lineage: issue #242 round 25（三路全 STOP，机制表）→ #242 09:00Z owner 批准单投影 A/B → 旧 ticket 卡死 → #245 重起
pr_apxinf: https://github.com/qhy991/apxinf-metal/pull/70
branch_apxinf: agent/attn-v-split-open-cake（判定二进制 = 83fe82e1 build；base 二进制 = base-r25 未修改引擎）
tip_apxinf: 8c9c3724（apxinf-metal#65 合入后）+ 候选提交
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB（双 Metal 锁串行；逐臂 swap used < 8 GB 红线门）
workload: 512² composition-en seed 42、40 步、step-cache 0.25、shipped INT8 MLP split（6656 行）；ABBA 六臂（a/b/base ×2），fresh process、同窗口（18:14–18:34 +0800）、反序复跑
lever: 单一 attention 投影 to_v 的收缩轴 2048/4096 列上 ANE（FP16 1×1 conv、无缩放、每块第二程序、feed 先于 GPU q/k 提交）
verdict: STOP（首个子项证伪：parity 支 PSNR 36.76 dB < 40 dB；速度支 denoise −0.3% / e2e +1.2%，均低于 ≥2% KEEP 阈；回滚 byte-identical；方向关闭，q/k 同类不跑）
effect: no engine change（开关默认 0 = 回滚，off 臂与 base 二进制 byte-identical 已证；shipped 路径未动）
archive_only: true
started_utc: 2026-11-09T10:00:22Z
finished_utc: 2026-11-09T10:50:00Z
skills:
  - apple-ane（offload 工作流与纪律；L49/L50 重叠测量口径）
recipes:
  written: []
  consulted: [ane-offload-marginal-trade-and-engine-contention（边际交易式逐项应验：速度 wash 落在预测 −1..+1% 区间；本轮向其 transfer/通过表追加实测，并新增 parity 位置敏感性教训）]
wiki:
  consulted: []
raw_evidence: experiments/qwen-image21-round25b-attn-single-proj-20261109/（PLAN.md + arms 六臂 receipt/driver/swap/parity 台账 + trace.json ×2 + timeline-gantt-ab.png + 三件工具）；首试作废 artifacts 在 apxinf-metal commit 83fe82e1
notes: 双线交接——方案/实现/首试来自旧 ticket（#242 线，17:58 机器 thrash 卡死），#245 本线盘点复用；旧会话 18:12 复活并在双锁下重跑判定六臂，本线为遵守「测量串行」未并行测量，负责核验、双轴 timeline 修正与归档。parity 口径映射（owner 的 42/42、max|Δp|≤0.035 为 Clef 文本线门，本目标无此 harness → 映射 reviewed-tolerance 协议）已在 RESULT §6 显式提请 owner 指正；STOP 对该映射稳健。预存问题（与本轮无关）：encode_cache LRU 测试干净 HEAD 8/8 挂，owner 另开 issue。
---

# META — #245 Round 25b（单一 attention 投影 to_v 收缩轴上 ANE：parity FAIL + 速度 wash → STOP，方向关闭）

见同目录 `RESULT.md`。
