---
slug: qwen-image21-round17-text-prefetch-20261107
round: 17
issue: https://github.com/qhy991/EngineTailor/issues/217
branch_apxinf: agent/text-encoder-io-overlap-f6373d2c7c92 (qhy991/apxinf-metal, base origin/main = abb623c4)
base_commit_apxinf: abb623c4
head_commit_apxinf: 97df7405
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 512x512/1024x576/1328x1328 auto+sc0.25 40 步；composition-en（第 15 轮冻结）+ short/medium/long（第 12/14 轮冻结 long-zh 系列）
lever: text-encoder 逐层权重 I/O 的后台预取重叠（page-cache warming，调度-only，bit-exact；image_tokens≤2304 门控默认开、1328² 关，APXINF_QWEN_IMAGE_TEXT_PREFETCH=1|0 双向强制）+ 逐层 load/compute 记录器（同 APXINF_QWEN_IMAGE_TIMING=1 开关）
verdict: KEEP（conditional ENABLE：512²/1024×576 开；1328² 关——owner 现场 falsifier：swapouts +12.26M 页、swap used 4.4 GB/5 GB）
effect: 量化：load_sum 4.45/4.51/4.52 s（short/medium/long，36×~125 ms 与 prompt 无关），compute 0.88/4.19/9.19 s，理想重叠上界 0.86/4.06/4.40 s。ABBA long@512²：text_encode 14.171→11.074 s（−3.10 s，−21.9%），Generated 175.97→172.53 s（−3.44 s，−2.0%），四臂 PPM 全等 e157be6032a63cbf；tier 512² encode −0.31 s、1024×576 −0.50 s，配对 PPM 全等、peak 字节级全等；A/A 三例全等；prefetch=1 各臂 swapouts Δ=0。1328²：PPM 相等、B 干净（+1,480），A 窗口换页 +12.26M → 档级 STOP/关。
archive_only: false
started_utc: 2026-11-07T09:47:00Z
finished_utc: 2026-11-07T14:10:00Z
skills:
  - enginetailor-measurement-design
  - enginetailor-profiling
recipes:
  - consulted:
      - eor query "weight disk I/O prefetch overlap page cache layer load serial"（无直接先例）
      - eor query "prefetch mmap page fault model load time overlap compute"（无直接先例）
  - drafted:
      - text-encoder-layer-prefetch-overlap（本轮产出，conditional）
raw_evidence: local (/tmp/r17/，每臂 receipt.json + run.log + image.ppm；受染臂隔离 *-tainted/；分析脚本 experiments/qwen-image21-text-prefetch-20261107/)
notes: 第 14 轮冻结 PPM 哈希不作本轮相等目标（round-14 后 main 并入 upstream PR #152 fused DiT blocks，M4 默认开、不逐位一致；已验证 6c0a1dab 为 516915fb 祖先）；本轮位级证据 = 同二进制 A/B 互等 + 同臂复跑互等。锁协议教训：lock_run 阻塞（sorted）模式与合租线一致；ordered LOCK_NB 轮询会被内核 FIFO 阻塞等待者饿死（本轮实测 7 连抢）。19:38–20:54 合租 qwen35_dlite.bench 造成全局换页背景；受染臂已隔离并在 RESULT §4 完整记账。
---

# META — #217 Round 17（text-encoder 权重磁盘 I/O 预取重叠）

见同目录 `RESULT.md`。
