---
slug: qwen-image21-round22-text-encode-cache-20261108
round: 22
issue: https://github.com/qhy991/EngineTailor/issues/231
branch_apxinf: agent/text-encode-cache-67df2928c357 @ b7ed2fab（测量用构建 ef7039b6 = 同代码，仅禁用路径日志字符串差异；b7ed2fab 为最终提交）
tip_apxinf: e8be1a78（round-19 prefetch 小窗口+内存门 = origin/main）
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB（双 Metal 锁；全程 prefetch 门 admit：avail 6251 MiB / swap 2833 MiB）
workload: long-zh 全文 @512²（seed 44，T_raw=2048 截断/text_len=2034）cold/warm 各 2 臂；composition-en @1024×576（seed 42，T=69/text_len=55）cold/warm 各 1 臂；回滚臂 long@512²（APXINF_QWEN_IMAGE_TEXT_CACHE=0）；40 步、sc0.25、--model-variant auto、APXINF_QWEN_IMAGE_TIMING=1
lever: 实装 B——文本编码输出盘缓存（键=截断 ids SHA-256+编码器 pin；值=[1,T,4096] BF16 单张量 SafeTensors；原子写+LRU 2 GiB；APXINF_QWEN_IMAGE_TEXT_CACHE=0 回滚）
verdict: ENABLE——位级 7/7 臂命中冻结锚（cold==warm 含跨进程）；encode −99.9%（10.945→0.012 s）；long e2e −5.13%/−6.36%（均值 −5.75%）；comp e2e −1.42%；回滚臂精确旧路径
archive_only: true
started_utc: 2026-11-08T01:55:10Z
finished_utc: 2026-11-08T02:47:39Z
skills:
  - enginetailor-profiling（分段口径沿用 round-17/19/21 画像协议）
recipes:
  consulted:
    - text-encoder-layer-prefetch-overlap（encode 段 embed/load/compute 分解口径；本轮门 admit 态）
raw_evidence: local（/tmp/r22/{cache-long-cold-a,cache-long-warm-a,cache-long-cold-b,cache-long-warm-b,cache-comp-cold,cache-comp-warm,rollback-long-512x512}/{run.log,receipt.json,image.ppm} + cache-long-cold-a-tainted/ 污染臂备查；runner experiments/qwen-image21-text-encode-cache-20261108/run_round22.py + analyze_round22.py）
notes: 首跑 cold-a swapouts +7728（系统 swap 残留 3459 MB）→ 按 round-18 owner 规则隔离重跑（重跑 +0/+256）。warm 读盘 0.008–0.002 s（页缓存热）。e2e 均值 −5.75% 略低于 round-21 预估 6.3%：cold 臂本身偏快（门 admit）+ warm 臂 denoise +1~2 s 运行间方差；encode 绝对值 −10.93 s 与预估 −10.7~−10.9 s 吻合。单测 7/7（cargo test -p apxinf-model --features mlx encode_cache；Mach 上需 DYLD_LIBRARY_PATH 直跑测试二进制）。
---

# META — #231 Round 22（实装 B：文本编码输出缓存）

见同目录 `RESULT.md`。
