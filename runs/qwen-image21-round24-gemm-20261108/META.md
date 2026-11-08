---
slug: qwen-image21-round24-gemm-20261108
round: 24
issue: https://github.com/qhy991/EngineTailor/issues/237
branch_apxinf: agent/qmm-roofline-round24 @ 854c9fcc（本地分支，base ccaf1a23；example qmm_roofline_audit，未推送——无代码收益，按 issue 指示不开 PR）
tip_apxinf: ccaf1a23（round-22 合并 #49，树等价 b7ed2fab）
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB（双 Metal 锁 sorted 阻塞；全部 168 臂 swapouts_delta=0）
workload: 微基准（无 e2e 臂）：5 档 × 3 族 × ≤9 臂 + block-step 装配 + 峰值参照 ×4；shape 覆盖 issue 任务 1（512²/1024×576/1328²/文本前缀 55/2034）
lever: none（达成率审计；判定 STOP，不写自定义 kernel）
verdict: STOP——生产两档融合路径 95–103% of 实测可达 BF16 峰（matmul-4096 基 3.362 TFLOP/s）；dequant 占 two-kernel 臂 2.3–7.8%；无生产 shape <80%；完美内核上界 0.35% e2e @512²（≤0 @1024×576）/ 名义 ≤2.4%（激进基，被全部实测融合实现否定）；块级 all-qmm4 比生产装配慢 9%
effect: no code change（audit only）
archive_only: true
started_utc: 2026-11-08T03:12:00Z
finished_utc: 2026-11-08T03:40:00Z
skills:
  - enginetailor-measurement-design（达成率口径、配对/漂移控制）
  - enginetailor-profiling（峰值参照选型：实测可达峰 vs 规格峰）
recipes:
  written: []
  consulted:
    - qmm-bm64-doubles-weight-tile-reuse（前提不成立：生产图像档不走 qmm kernel）
    - mlx-quantized-kv-cache-is-dequant-bound（相反场景：本目标 dequant 仅 2-5%）
    - attention-tile-quantization-not-bandwidth（复验：自定义 kernel 前提不成立）
wiki:
  consulted:
    - mlx-qmm-path-comparison（packed/per-call/resident 三路；排序随轮次翻转的告诫相容）
    - quantized-matmul-validation（分离量化与 kernel 误差方法论）
    - metal-tensors（matmul2d 路径核查）
    - msl-quantized-gemv（4-bit 解包/affine 舍入口径）
raw_evidence: local（/tmp/r24/，gitignored；本目录 JSON v1/v2 + bench.log + swap_*.txt 为全部原始数据）
notes: 双派发——并行 ticket qmm-audit-90d0d148469d 的 MLX 探针中段终止后复制本线两轮 JSON 退场（MD5 一致），本线为唯一真源。mario promo-demo lane 11:19-11:24 持双锁，v1 排队致 1328² 热携载（v1 qmm4 78.0% vs v2 91.6%），正文用空闲机 v2。工具链：CLT 27.0 SDK tbd 与 ld 不兼容，构建需 SDKROOT=MacOSX26.sdk。BLOCK-STEP 装配 FLOPs 公式已在分析脚本修正（example 内打印值多乘 2，不影响任何测量）。
---

# META — #237 Round 24（qmm 达成率审计 → STOP）

见同目录 `RESULT.md`。
