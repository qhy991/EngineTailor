---
slug: qwen-image21-round11-highres-path-baseline-20261106
round: 11
issue: https://github.com/qhy991/EngineTailor/issues/198
branch: agent/highres-path-baseline-970aae57553e
base_commit: 4aadb6c
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 1024x1024 (primary), 1024x576, 512x512, 40 steps, BM64 + step-cache 0.25; long-zh 4278-char prompt; 10-step structure pair
lever: 高分辨率路径组合基线测量（无新候选）+ VAE decode tiling lever（vae-untiled）
verdict: KEEP (baseline) + STOP (vae-untiled)
effect: 组合基线 512²/1024×576/1024² process 149.98/346.00/645.80 s（BM64 tiled 224, step-cache skip 10, swap 平）；1024² transformer 内 attention 32.9% / MLP 65.0%，VAE decode 1.77% generate；vae-untiled VAE 单段 −43.7% 但 e2e −0.98%、peak 5.99→16.44 GB、swap +227 MB、RGB 非 bit-exact → STOP；long-zh text encoder +14.28 s（generate +9.1%）
archive_only: true
started_utc: 2026-11-06T11:24:51Z
finished_utc: 2026-11-06T13:30:00Z
skills:
  - enginetailor-measurement-design
  - enginetailor-profiling
  - enginetailor-engine-design
  - metal-profile-report
recipes:
  - written: vae-tile-removal-saves-little-at-image-scale-while-tripling-peak (ANTI)
  - consulted:
      - ane-resident-mlp-gain-needs-unified-memory-headroom (held)
      - mlx-lazy-node-construction-is-not-submission (held)
      - semantic-review-catches-what-numeric-gate-passes (held)
raw_evidence: local (experiments/qwen-image21-timeline-m4-20261105/runs/, gitignored)
---

# META — #198 Round 11（高分辨率组合基线 + VAE decode tiling lever）

见同目录 `RESULT.md`。判定 = **组合基线 `KEEP`（测量）+ vae-untiled `STOP`**。
组合基线（BM64 retile + step-cache r=0.25，latest main 4aadb6c）三分辨率
process 149.98 / 346.00 / 645.80 s，swap 全平，512²/1024×576 RGB 逐字节
匹配冻结参照。vae-untiled 候选 VAE decode 单段 −43.7% 但 e2e 仅 −0.98%
（VAE 占 generate 1.77%），且命中预注册 memory（peak 16.44 GB > 16 GB、
swap +227 MB）与 bit-exact（PSNR 53.81 dB）双 falsifier → STOP。长 prompt
（4278 字中文）text encoder +14.28 s（generate +9.1%）。1328² 按 Lead
budget 调整跳过。**交付限制**：1024² GPU-busy% 与 shader 级阶段交叉校验
未完成（240 s 全窗 capture 的 xctrace save SIGKILL）；阶段占比为 host span
外推。装置修复：measure.py 补 BM64 install（origin/main 缺失）、新增
STEP_CACHE_RATIO 透传、candidate receipt callable 过滤。PR `archive_only`
（仅 RESULT/META 进 runs/，生产代码无语义变更）。
