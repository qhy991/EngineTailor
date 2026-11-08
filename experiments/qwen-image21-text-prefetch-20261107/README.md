# Round 17 — text-encoder 权重磁盘 I/O 预取重叠（bit-exact 类）

Issue: https://github.com/qhy991/EngineTailor/issues/217
ApxInf 侧分支：`agent/text-encoder-io-overlap-f6373d2c7c92`（qhy991/apxinf-metal，base origin/main = abb623c4，PR #36 合并后）
冻结素材：prompts 与第 12/14 轮同一 `experiments/qwen-image21-timeline-m4-20261105/prompts/long-zh-infographic.txt`；composition-en 同第 15 轮；checkpoint 快照 `c78c0880…`（JoyFusionAI/Qwen-Image-2.1-MLX-4bit）。

## 机制（杠杆）

`metal_qwen_image::text::encode` 逐层 `TextEncoderFiles::layer()` 读盘（MLX mmap 惰性数组，`eval` 边界同步 page-in），与前一层的 GPU compute 串行。本轮在 `encode()` 内起一个后台 worker（`weights::TextPrefetch`）：入口先提交 layer 0/1，之后每次 load(i) 完成、compute(i) 开始前提交 layer i+2 的分片字节段（headers 阶段记录的绝对 payload 偏移，按文件合并相邻段），worker 用 8 MiB 顺序 `read()` 预热 OS page cache。主线程随后 mmap+eval 命中缓存。**只动调度，不动字节/内核/求值顺序** → bit-exact；`APXINF_QWEN_IMAGE_TEXT_PREFETCH=0`（或 false/off/no）完全回到按需读盘。

记录器（同一 `APXINF_QWEN_IMAGE_TIMING=1` 开关，第 14 轮装置扩展）：
`qimage-timing: text_layer i load=..s compute=..s` ×36 + `qimage-timing: text_layers embed=..s load=..s compute=..s` 汇总。

## 手臂设计（fresh process × 双 Metal 锁 × 同 recorder × vm_stat 前后）

| 阶段 | 臂 | 目的 |
| --- | --- | --- |
| canary | comp @512² B→A | runner 冒烟 + 首次 A/B 位级证据 |
| quantify | short/medium/long @512², prefetch=0 | 任务 1：串行段拆解（load_sum vs compute_sum，理想重叠上界 Σmin(load_{i+1}, compute_i)） |
| aa | 同上再来一遍 prefetch=0 | A/A 位级：同二进制 PPM 互等（注：main 在第 14 轮后并入 upstream PR #152 fused DiT blocks——M4 默认开、与 mflux/旧路径不逐位一致——第 14 轮冻结哈希不再作为相等目标，仅信息性对照） |
| abba | long @512² A B B A（A=prefetch on） | 机制门：text_encode 配对增益 + Generated |
| tiers | comp 512²/1024×576/1328² 各 A/B | 三档整体收益 + peak/swap 护栏 |

预注册 falsifier（第 15 轮口径）：encode 窗口不缩、或 peak/RSS 通胀、或出现 swap → STOP。

## 运行

```bash
python3 experiments/qwen-image21-text-prefetch-20261107/run_round17.py          # 全阶段，断点续跑
python3 experiments/qwen-image21-text-prefetch-20261107/run_round17.py quantify # 单阶段
python3 experiments/qwen-image21-text-prefetch-20261107/analyze_round17.py      # 汇总 /tmp/r17 → round17_summary.json
```

二进制：apxinf-metal 分支构建 `target/release/apxinf`（`DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer MLX_ROOT=/tmp/qwenane313/lib/python3.13/site-packages/mlx cargo build --release --features mlx --bin apxinf`）；`DYLD_LIBRARY_PATH=$MLX_ROOT/lib`。
