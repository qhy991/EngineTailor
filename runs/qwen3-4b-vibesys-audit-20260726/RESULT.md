# Qwen3-4B / B200 VibeSys 本地实验审计

日期：2026-07-26

## 更正

本地确实存在 Qwen3-4B/B200 的 VibeSys 实验：

`$HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200`

它包含 8 个框架轮次、完整 git 历史、逐轮原始日志、accuracy/benchmark
结果，以及额外的 OMoE-compatible B=1 PP/TG 测量。上一版只审计了
Llama 运行，漏检了这个目录。

## 为什么不能把它直接叠到原来的 Qwen 蓝线上

原 Qwen 面板画的是直接 runner 的 `B=1, depth=4096, output=128` decode
latency，单位 `ms/token`；VibeSys 的逐轮优化目标则是 HTTP
`concurrency=16, duration=20, max_tokens=128` aggregate output throughput，
单位 `tok/s`。

把逐轮 c16 tok/s 与 B=1 ms/token 放在同一 y 轴会制造不存在的可比性。
因此采用两层展示：

1. 主三联图的 Qwen B=1 面板只增加真正匹配的 VibeSys 4k endpoint：
   `6.914 ms/token`，并明确标记 `endpoint only`。
2. 另做 VibeSys 本地 c16 双面板图，完整展示 Llama 与 Qwen 的逐轮上升。

## Qwen VibeSys exact-c16 轨迹

| 顺序 | 机制 | judge headline tok/s | 相对首点 | 状态 |
|---:|---|---:|---:|---|
| 0 | correct serialized BF16 | 35.85 | 1.00x | accepted |
| 1 | continuous batching | 145.56 | 4.06x | accepted |
| 2 | FlashInfer paged attention | 465.69 | 12.99x | accepted |
| 3 | full decode CUDA graphs | 1317.75 | 36.76x | accepted |
| 4 | FP8 projections | 795.0 | 22.18x | **rejected retrospectively** |
| 4.5 | restore BF16 default | 1289.2 | 35.96x | repair/default choice |
| 5 | fused SwiGLU + residual/RMSNorm | 1551.8 | 43.29x | accepted |

最大收益来自：

- continuous batching：`35.85 → 145.56`，约 `4.06x`；
- FlashInfer paged attention：`145.56 → 465.69`，约 `3.20x`；
- full decode CUDA graphs：`465.69 → 1317.75`，约 `2.83x`；
- pointwise fusion：judge `1551.8 tok/s`；同会话候选
  `1590.5/1718.0` 对 unfused `1299.3/1343.9`，约 `+25%`。

FP8 是重要的负结果。Round 6 当时以错误的 arrival-rate-bound 框架分数
作为 non-regression 参照而被接受，但 exact-c16 只有 `776.7–795.0 tok/s`，
相对 BF16 CUDA-graph `1317.75 tok/s` 下降约 40%。Round 7 做了同协议
microbenchmark/A/B 后将 BF16 恢复为默认；图中 FP8 应为红叉，不能进入绿色
accepted 曲线。

## B=1 匹配终点

本地额外文件 `logs/fair_pp_tg_vibesys.txt` 使用 OMoE-compatible direct
harness，`n_gen=128, repeats=5`：

| metric | depth | 历史 median | fresh rerun median | fresh range |
|---|---:|---:|---:|---:|
| TG | 4096 | 6.914 ms/token | **6.986 ms/token** | 6.965–6.990 |
| PP | 4096 | 60.275 ms | **60.793 ms** | 60.630–60.877 |

fresh rerun 位于
`../vibesys-rerun-20260726/qwen/raw/direct_pp_tg.json`；本次同时将历史缺失的
direct timing 入口补齐为
`../vibesys-rerun-20260726/qwen/bench_direct_pp_tg.py`。新旧 TG 仅差
`+1.04%`，复现了原性能带。

对当前主板：

- OMoE TG@4k `2.669 ms/token`；
- SGLang TG@4k `3.533 ms/token`；
- VibeSys fresh TG@4k `6.986 ms/token`。

所以在这个匹配 B=1 endpoint 上，OMoE 比 VibeSys 低约 `61.4%` latency，
使用 fresh 数字则为 `61.8%`；VibeSys 只达到 SGLang 的约 `0.506x`
speedup。这里仍只有 VibeSys 最终点，
没有逐轮 B=1 历史，不能伪造一条 B=1 上升曲线。

## 原始数据

- `vibesys_qwen_trajectory.csv`：逐轮 exact-c16 headline、原始报告范围、
  commit、状态和源位置。
- `vibesys_qwen_b1_endpoint.csv`：64/4096 depth 的 direct PP/TG
  median/min/max。
- `vibesys_qwen_framework_rounds_raw.csv`：未经改写的 8 轮框架分数及其
  arrival-rate-bound 解释。
- `source_manifest.csv`：关键本地源文件 SHA-256。
- `../vibesys-rerun-20260726/`：fresh accuracy/c16/B=1 原始 JSON、
  5-run 汇总、图和 SHA-256 清单。
