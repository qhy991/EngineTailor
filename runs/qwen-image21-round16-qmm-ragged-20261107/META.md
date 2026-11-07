---
slug: qwen-image21-round16-qmm-ragged-20261107
round: 16
issue: https://github.com/qhy991/EngineTailor/issues/214
branch: agent/ragged-m-bm64-ff9e5e4a1678
base_commit: 0d18928
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 512x512 / 1024x576 / 1328x1328，40 步、guidance 1、linear、seed 42、prompt composition-en、
  snapshot c78c0880、fresh process、双 Metal 锁（与第 15 轮同纪律）
lever: BM64 ragged-M —— M % 64 != 0 的投影 GEMM 不再回退 stock（第 15 轮暴露：
  1328² M=27,556、M%64=36、tiled 0/461，该档 −24.58% 全部来自 step-cache）
verdict: 见 RESULT.md（本档为 #214 双派发协调后的处置记录；同轮另线
  agent/ragged-m-bm64-4a038dca525d 采用 kernel 原生尾掩码单次 launch 方案）
archive_only: true
started_utc: 2026-11-07T05:55:00Z
finished_utc: 2026-11-07T06:35:00Z
skills:
  - enginetailor-measurement-design
  - enginetailor-engine-design
recipes:
  - consulted:
      - qmm-bm64-doubles-weight-tile-reuse（第 6/7 轮 KEEP，本轮沿用的 baseline 机制）
raw_evidence: local (experiments/qwen-image21-qmm-ragged-20261107/ 下 probe_ragged.json /
  probe_ragged.log / runs/，gitignored；op 级 receipt 数值已摘入 RESULT.md)
---

# META — #214 Round 16（qmm BM64 ragged-M）

见同目录 `RESULT.md`。本档记录第 16 轮「BM64 ragged-M」的处置：

- 本线实现：dispatch 级 split+concat（BM 对齐 head 零拷贝 + 零 pad 64 行 tail
  走同一编译 kernel + concat），op 级六形状逐字节一致；
- 同轮另线（ticket 4a038dca525d）：利用 MLX `qmm_t_impl` 原生 M 尾掩码
  （`num_els = min(BM, M − y_row)`、`load_safe` / `store_result_safe`，
  quantized.h:1245–1313）直接放宽 eligibility、单次 launch —— 机制上等价
  且严格更优（无 concat 拷贝、无额外 launch、无 pad buffer）；
- 双派发协调与最终 e2e 归属见 RESULT.md §1。
