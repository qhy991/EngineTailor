---
slug: minicpm5-mlxlm-comparison-20261110
issue: https://github.com/qhy991/EngineTailor/issues/267
target: minicpm5-2b-m4-bf16-agent-v1
hardware: Mac mini M4 16 GB（双 Metal 锁整窗口独占；两臂开测前 swap 0 MB）
snapshot: openbmb/MiniCPM5-2B f97400052a43d642bbc6e9975e2397e3ae6a6b52（BF16）
environment: clef-m4-ane-env — Python 3.12.10, mlx 0.32.3, mlx-lm 0.32.0, transformers 5.19.0, macOS 27.0.1
arm_a: enginetailor.models.minicpm.Engine variant=candidate（shipped 默认：pipeline on / DSpark off），repo 25bdeb9 未修改
arm_b: mlx_lm.generate.generate_step + make_prompt_cache（标准 KV cache，无 pipeline_decode/DSpark），独立脚本
workload: 16 例 real-question 套件（agent-suite.json sha256 9d7c0174…），greedy/ctx4096/o256/EOS，B1 单请求；warmup 1 趟 + measured 5 趟，fresh session per request
verdict: A 端到端几何均值快 9.5%（B/A 1.0951：1432.36 vs 1568.56 ms）；TTFT B/A 1.3823；TPOT B/A 1.0139；峰值内存 A 高 0.62 GiB；token 一致 12/16，A/B 各对冻结原始答案 14/16（不同子集，near-tie argmax 翻转机制）
effect: no code change（measurement only）
archive_only: true
started_utc: 2026-11-10T00:05:17Z
finished_utc: 2026-11-10T00:13:00Z
skills:
  - enginetailor-measurement-design（同条件双臂、配对/纪律口径）
recipes:
  written: []
---
