---
slug: qwen-image21-round19-prefetch-small-window-20261108
round: 19
issue: https://github.com/qhy991/EngineTailor/issues/222
branch_apxinf: agent/prefetch-small-window-a2eda78e07f3 (qhy991/apxinf-metal, base origin/main = a206ed56；已验证 round-18 pin 6c6407ed 的全部图像路径 crate 在其后零漂移)
base_commit_apxinf: a206ed56
head_commit_apxinf: 7567185f
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB（设备独占，双 Metal 锁空闲起跑）
workload: 512x512/1024x576/1328x1328 auto+sc0.25 40 步 composition-en（第 15 轮冻结）；long-zh 全文 @512²（第 12/14 轮冻结，ABBA 主收益臂）；seed 42/44
lever: text-encoder prefetch 小窗口化 + 内存门：预取窗口收窄到当前层+下一层（APXINF_QWEN_IMAGE_PREFETCH_WINDOW，默认 1，~0.8 GB）；每层消费完由 prefetch worker 异步 purge（Msg::Purge；mmap MAP_SHARED + msync MS_INVALIDATE，本机实测 2 ms/386 MB 真回收；madvise 系在本机对文件页无效）——含一次性 embed 表；encode 起点内存门（vm.swapusage used ≤ APXINF_QWEN_IMAGE_PREFETCH_MAX_SWAP_MB=3072 且 free+inactive+purgeable+speculative ≥ APXINF_QWEN_IMAGE_PREFETCH_MIN_AVAIL_MB=4096）不满足降级为 purge-only 按需读盘并打日志；档级门控 2304→6889 放开 1328²；APXINF_QWEN_IMAGE_PREFETCH_PURGE 可单独关回收
notes_dispatch: 双派发（a2eda78e 与 784f919f2af8 同 scope）。按 owner 判据留 a2eda78e 线为唯一真源；784f919f 的回收机制（msync MS_INVALIDATE + 异步 purge，commit cd5ddb2a）经本机微基准独立验证后被采纳进本线（首版内联 madvise 实测回收无效且关键路径 +3.06 s，作废），其门控/档位差异保留本线语义；784f919f 作 fallback 记录不跑 e2e。决定已写 issue #222（comment 6712707936）。
verdict: 见 RESULT.md 判定节
effect: 见 RESULT.md（canary：load_sum 4.474→0.745 s @512² comp，PPM 全等 dbede24ae85bb66f 命中 round-17/18 冻结锚）
archive_only: false
started_utc: 2026-11-07T19:47:00Z
finished_utc: 2026-11-07T22:12:00Z（16/16 验收臂；探针 22:20Z 完成）
skills:
  - enginetailor-measurement-design
  - enginetailor-profiling
recipes:
  - consulted:
      - text-encoder-layer-prefetch-overlap（第 17 轮产出；本轮正是其 NEXT 重验证条件：窗口收窄 + madvise 回收 + 内存余量门控）
  - updated:
      - text-encoder-layer-prefetch-overlap（本轮重验证后更新 verdict/effect/implementation）
raw_evidence: local (/tmp/r19/，每臂 receipt.json + run.log + image.ppm；受染臂隔离 *-tainted*/；机制探针 /tmp/r19/probe/ vm_stat 4 Hz 采样 CSV；脚本 experiments/qwen-image21-prefetch-small-window-20261108/)
notes: A/A 位级锚跨轮有效——base a206ed56 与 round-18 pin 6c6407ed 之间 crates/apxinf-{model,mlx,core,loader,tokenizer} 与 src/ 零提交（git log 验证），round-17/18 冻结 PPM 哈希继续作相等目标。runner 污染判据沿用 owner 17:53Z 终裁：swapouts Δ>5000 或 pageouts Δ>500,000 → 隔离重测一次；A 臂日志 prefetch 状态与期望不符同样重测一次。/usr/bin/time -l 不可用于包装（SIP 剥离 DYLD_LIBRARY_PATH → libmlx 加载失败），peak RSS 改 1 Hz ps 轮询 apxinf 进程。
---

# META — #222 Round 19（prefetch 小窗口 + 内存门）

见同目录 `RESULT.md`。
