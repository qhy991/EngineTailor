---
slug: qwen-image21-round14-apxinf-longprompt-attn-20261107
round: 14
issue: https://github.com/qhy991/EngineTailor/issues/205
branch_apxinf: agent/apxinf-attn-quantify-7a36f87bb17d (qhy991/apxinf-metal, base 0b4fd318 = post PR #32)
base_commit_apxinf: 0b4fd318
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 512x512 auto+sc0.25 40 步；short/medium/long（composition-en / long-zh[:1200] / long-zh 全文 4,278 字，与第 12 轮同冻结素材）
lever: 文本编码器 causal SDPA 快路径（fp32 显式 -inf mask → causal flag，同数学）+ text_cache 调用计数器 + env-gated 分段计时装置
verdict: KEEP（量化+复用核查，测量）+ ENABLE（杠杆：三例 A/A bit-exact）
effect: text_len 55/917/2034 → per-step 4.330/4.765/4.972 s（long−short +0.642 s/step，+14.8%；边际 0.505→0.185 ms/token，非严格线性）；总增量 +38.8 s = per-step +18.6 s（48%）+ 一次性 +20.2 s（52%：encode +9.33 / text_cache +9.58 / prepare +1.34）。text_cache calls=1 三臂确认每请求一次。杠杆：text_encode 15.16→14.23 s（−0.93 s，微基准口径 −0.71 s，T=2048）；PPM SHA-256 三例 bit-exact；Generated 181.28→180.90 s。DiT joint SDPA 边际 ~3.1 TFLOPS = 全引擎 ~3.5 TFLOPS，无低效可挖。
archive_only: true
started_utc: 2026-11-07T00:30:00Z
finished_utc: 2026-11-07T01:15:00Z
skills:
  - enginetailor-measurement-design
  - enginetailor-profiling
recipes:
  - consulted:
      - mlx-lazy-node-construction-is-not-submission (HELD: 复用第 12 轮结论；ApxInf 侧 compiled step 同样 lazy)
raw_evidence: local (/tmp/r14/, task1_summary.json / lever_ab.json / *.log 摘要已入档 scripts/)
---

# META — #205 Round 14（ApxInf 长 prompt attention 最小三件事）

见同目录 `RESULT.md`。判定 = 量化 **KEEP**（机制：per-step 增量为真实 SDPA 计算，
非严格线性，与 mflux 同量级；一次性成本占 52%）+ K/V 复用核查 **KEEP**（`text_cache`
每请求一次，运行时计数三臂 calls=1，无免费收益）+ 杠杆 **ENABLE**（文本编码器
causal SDPA 快路径，FP32 不变、三例 A/A bit-exact、text_encode −0.9 s @2k tokens）。

关键边界：joint attention 已在硬件吞吐（边际 ~3.1 vs 全引擎 ~3.5 TFLOPS）——
**per-step 侧无位级安全杠杆**；剩余可挖项为一次性段（I/O 串行 ~5.8 s、
text_cache Q4→MPP ~0.8 s、语义杠杆 token 合并需 reviewed-tolerance + Vision 能力）。
ApxInf 侧代码 PR 在 qhy991/apxinf-metal；本仓仅归档测量与结论。
