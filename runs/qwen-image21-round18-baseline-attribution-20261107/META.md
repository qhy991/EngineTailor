---
slug: qwen-image21-round18-baseline-attribution-20261107
round: 18
issue: https://github.com/qhy991/EngineTailor/issues/220
branch: agent/rebaseline-attribution-61d7a76f6ee5
baseline_pin:
  mflux: 0.22.0 (reference revision f0bf9cf0506a2ae15115af1c72e3dc0093e41597)
  mlx: 0.32.3
  apxinf_metal: 6c6407ed99b8fee227a6f0901ffe56da1d60fef4 (qhy991/apxinf-metal origin/main)
  snapshot: c78c0880dfa969d42a406e6abfadc2375bfa118d
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: L0（上游可选特性全关）/L1（上游默认全开=公平基线）× 512²/1024×576/1024² × mflux+ApxInf 双线；composition-en seed 42、40 步、low_ram、fresh process、双锁、trace OFF；1328² 按 issue 跳过
lever: 无新优化（re-baseline + attribution round）
verdict: archive_only（基线冻结 + 归因重述；跨轮对照作废，后续 δ 以 L1 为准）
effect: mflux 线 L0→L1 generate：512² 201.26→147.07（−36.8% 相对 L1）、1024×576 476.52→343.02（−38.9%）、1024² 870.64→638.56（−36.3%）；分解（相对 L1）：上游 step-cache −31.7%/−32.2%/−32.6%，我们 BM64 −7.0%/−6.3%/−2.6%。ApxInf 线：512² 208.10→142.20（−46.3%）、1024×576 478.46→329.99（−45.0%）、1024² 894.32→623.24（−43.5%）；上游 step-cache −31.0%/−31.5%/−31.6%、上游 MPP+fused −14.5%/−11.2%/−10.6%、我们 prefetch −0.3%/−0.1%/−0.0%（1024² 门控关）。位级锚 7/7 命中历史冻结参照（L0≡stock：mflux-512² dc515400=round-6 冻结）；owner Δ>5000 污染判据：apxinf-L0-1024×576 初测（+16,836，DLite 窗口）作废，干净设备重测 478.46 s 且三臂 PPM 与原值逐字节一致。双派发事件：同 scope 两 ticket，owner 裁定保留本线、另线臂作废。DLite 两次干扰均按门控处置。
archive_only: true
started_utc: 2026-11-07T15:55:34Z
finished_utc: 2026-11-07T18:23:00Z
skills:
  - enginetailor-measurement-design
recipes:
  consulted:
    - attention-effective-tflops-prices-the-kernel-route（背景，不新验）
    - qmm-bm64-doubles-weight-tile-reuse（BM64 归因复核）
  drafted: []
raw_evidence: local (/tmp/r18/，每臂 receipt.json + run.log + image；runner.log /tmp/r18-runner.log；分析 analysis_round18.json)
notes: owner 门控判据（16:53Z 修正）：swap used≤3.0 GB 且 60 s 不增长，或 free+inactive≥8 GB 且 used 不增长；臂窗口 Pageouts Δ>500k 置旁重测。apxinf L0 须显式 --step-cache-ratio 0（家族默认 0.25）。ApxInf causal SDPA（#36）无 env 开关、两臂内均开，不入 L0→L1 分解（round-14 配对值单独入账）。
---

# META — #220 Round 18（重新基线 + 归因）

见同目录 `RESULT.md`。
