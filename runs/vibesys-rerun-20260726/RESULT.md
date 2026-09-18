# VibeSys 本地结果保存审计与 fresh rerun

日期：2026-07-26  
硬件：单卡 NVIDIA B200，GPU 3
(`sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`)  
隔离：整个服务/直接 runner 生命周期均持有
`/tmp/ane-b200-gpu-3.lock`；GPU 0/1 已被其他实验加锁，未抢占。

## 结论

历史 VibeSys 结果主体都在：

- Llama-3.1-8B 实验目录：
  `$HOME/vibesys/exp_env/20260725-011836-626166-7682a5ba-llama31-8b-b200-from-scratch`
  （10 轮、完整 Git 历史、逐轮日志、框架结果）。
- Qwen3-4B 实验目录：
  `$HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200`
  （8 轮、完整 Git 历史、逐轮日志、框架结果）。

但“所有数值都曾保存为独立 JSON”并不成立：部分早期 exact-c16 judge
测量只逐字保存在 `workspace/progress.md` 和轮次日志中。此前已抽取到审计
CSV；本次 fresh rerun 则把每个 warmup、每个正式重复和 accuracy 明细都
保存为独立 JSON，并生成 SHA-256 清单。

## exact-c16 fresh rerun

统一协议：

```text
--concurrency 16 --duration 20 --max-tokens 128 --temperature 0 --seed 42
1 warmup + 5 retained runs
```

| 模型 | VibeSys tip | 5 次正式 tok/s | 中位数 | 历史 fresh/独立中位数 | 差异 | accuracy |
|---|---|---|---:|---:|---:|---|
| Llama-3.1-8B | `92453581`，FP8 MLP/attention/lm-head | 3106.98, 3026.27, 2747.81, 2945.49, 2981.48 | **2981.48** | 3029.68 | −1.59% | PASS：6/6、8/8、4/4，0 transport error |
| Qwen3-4B | `ff2ec743`，BF16 projections + fusion | 1569.77, 1615.01, 1662.52, 1566.89, 1669.49 | **1615.01** | 1571.22 | +2.79% | PASS：6/6、7/8、4/4，0 transport error |

两条复测都复现了历史性能带，所有正式请求均 `num_failed=0`。Llama
第三次出现机器抖动，因此采用预先约定的 5-run median，不删除该样本。

### Llama 是否超过 VibeSys / SGLang

以当前 OMoE 图中的同协议 c16 数字 `3103.12 tok/s` 比较：

- 对本次 VibeSys local-checker tip median `2981.48`：OMoE **高 4.08%**；
- 对通过 OMoE common gate 的 VibeSys forced-BF16 median `2394.53`：
  OMoE **高 29.59%**；
- 对 fresh SGLang BF16 `4156.70`：OMoE **仍低 25.35%**。

所以“Llama 没有超过 VibeSys 和 SGLang”需要拆开说：**已经略超
VibeSys，但还没有超过 SGLang**。另外，VibeSys 最终 FP8 tip 虽通过其本地
checker，本轮没有重跑 teacher-forced common gate；此前该 tip 在 OMoE
common gate 为 124/128、123/128，未达到 98%。

## Qwen B=1 / 4k 匹配 endpoint

历史 direct 结果文本仍在，但当时未跟踪的 timing 脚本后来被清理，这是本次
发现的唯一关键复现缺口。本次已用
`qwen/bench_direct_pp_tg.py` 固化等价 contract 并保存完整逐样本 JSON：

| metric | 历史 median | fresh median | fresh range | 差异 |
|---|---:|---:|---:|---:|
| PP@4096 | 60.275 ms | **60.793 ms** | 60.630–60.877 | +0.86% |
| TG@4096 | 6.914 ms/token | **6.986 ms/token** | 6.965–6.990 | +1.04% |

该 endpoint 使用真实 VibeSys FlashInfer paged-KV、融合 BF16 projections
和 B=1 CUDA Graph；TG 在 untimed 4k prefill 后计时 127 个 decode steps。

同时还保存了一套 HTTP B=1/4k 结果，5 次 TPOT median 的总体中位数为
`7.426 ms/token`。它包含 HTTP/SSE/scheduler 开销，只用于服务口径核对，
不能替换 direct TG，也没有与它混画。

在 direct TG@4k 同口径下：

- OMoE `2.669 ms/token` 比 fresh VibeSys `6.986` 低 **61.80%**
  （2.62x latency speedup）；
- OMoE 比 SGLang `3.533` 低 **24.46%**；
- fresh VibeSys 比 SGLang 慢约 **97.74%**。

## 完整优化曲线

- Llama VibeSys accepted history：
  `476.4 → 668.0 → 1371.7 → 1560.3 → 2038.7 → 2408.8 →
  2523.8 → 2879.8 → 3043.2 tok/s`，6.39x。
- Qwen VibeSys accepted history：
  `35.85 → 145.56 → 465.69 → 1317.75 → 1289.2 →
  1551.8 tok/s`，43.29x。
- Qwen FP8 projection 分支 `795.0 tok/s` 是相对 BF16 CUDA-graph
  `1317.75` 的约 40% 回退，已用红叉表示；最终默认恢复 BF16。

`fig_vibesys_c16_trajectory.{png,pdf}` 展示两条完整 exact-c16 曲线和本次
fresh 5-run median/range。主 OMoE 三联图的 Qwen 面板只加入同口径 direct
endpoint；没有把 c16 tok/s 错叠到 B=1 ms/token 轴上。

## 原始文件与复现

- `summary.json`：机器可读的硬件、软件、workload、全部汇总和历史对照。
- `retained_runs.csv`：每个正式重复的 throughput、TTFT、TPOT、P99 和源
  JSON。
- `qwen_trajectory.csv`：从已保存的 VibeSys progress 审计中提取的 Qwen
  headline checkpoint；没有逐样本区间的历史点不虚构误差条。
- `llama/raw/`、`qwen/raw/`：accuracy、warmup、5 个正式 c16 JSON；
  Qwen 还包含 6 个 HTTP B=1/4k JSON 和 direct PP/TG JSON。
- `qwen/bench_direct_pp_tg.py`：本次补齐并实际执行的 direct harness。
- `SHA256SUMS`：原始数据、脚本和报告的 SHA-256 清单。

本次实际服务启动形式（端口只用于隔离本轮复测）：

```bash
# Llama
flock -n /tmp/ane-b200-gpu-3.lock \
  env CUDA_VISIBLE_DEVICES=3 HOST=127.0.0.1 PORT=8100 \
  uv run python serve_daemon.py

# Qwen
flock -n /tmp/ane-b200-gpu-3.lock \
  env CUDA_VISIBLE_DEVICES=3 \
  uv run python main.py --host 127.0.0.1 --port 8110
```

每个 c16 原始 JSON 都由下面的命令模板独立写出：

```bash
uv run python benchmark/benchmark.py \
  --url http://127.0.0.1:<port> \
  --concurrency 16 --duration 20 --max-tokens 128 \
  --temperature 0 --seed 42 --output-json <path>
```

重新生成汇总和图：

```bash
python runs/vibesys-rerun-20260726/summarize_rerun.py
conda run -n sglang python \
  runs/vibesys-rerun-20260726/plot_vibesys_c16.py
conda run -n sglang python \
  runs/omoe-optimization-trajectory-20260726/plot_trajectory.py
```
