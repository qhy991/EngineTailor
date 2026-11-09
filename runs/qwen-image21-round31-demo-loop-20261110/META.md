slug: qwen-image21-round31-demo-loop-20261110
round: 31
issue: https://github.com/qhy991/EngineTailor/issues/261
branch_apxinf: agent/qwen-image-demo-loop-2b0d281d180d @ 0609c644（= round-30 候选 eef5e4ad + qwen_image_loop example 驱动；引擎语义零改动；叠于未合的 apxinf-metal#75 之上）
base_apxinf: 93dfa232（origin/main；本轮引擎二进制语义 ≡ eef5e4ad）
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB（macOS 27.0.1；双 Metal 锁 sorted 阻塞；兄弟线锁排队 0.4–133 s 入账（在 generate 窗外）；swap used 臂前 1136–2113 MB，8 GB 红线全程未触）
workload: 长驻 demo 会话序列（单进程一次 load + 5 请求：long-zh @512² seed 44 首绘 miss+store → seed 45/46 重掷 hit → comp-en @512² seed 42 首绘 miss+store → seed 43 重掷 hit）；ABBA 四臂（A1/B1/B2/A2，KV on/off/off/on，各 fresh 进程独立缓存目录）；40 步、step-cache 0.25、ANE 开（四臂 admitted）。
lever: round-30 KEEP 的跨请求 DiT text-K/V 磁盘缓存（apxinf-metal#75，未合）——本轮不改杠杆，在端到端 demo（长驻）路径上量化其收益
verdict: KEEP（长驻形态复现 round-30 收益）：long 每命中 −6.03 s（−5.24%）/ −8.64 s（−7.57%）（逐对 −4.85%/−5.65%/−7.41%/−7.72%）；5 请求 3 命中会话序列 −12.60 s（−2.28%）；parity 20/20 跨臂逐字节 + 2/2 跨形态锚（r1≡round-30 long 锚 e3dd4e2b…、r4≡comp 锚 a57d67bf…），max|Δp|=0 ≤0.035（42/42 等价）；peak 6.24≡6.24 GiB（+0.00）；KV 读盘 0.36–0.44 s（fresh 形态 0.58–0.63 s，页缓存同进程余热 −35%）；步墙漂移 0.987–1.057 平坦。F4：r4 +1.65% 贴噪声带内沿，相位归因无缓存机制（store 0.05 s）判窗口噪声。
effect: 命中场景沿用 round-22/30（重掷/复跑/截断尾编辑）；首绘付 store（long 0.86–1.46 s、comp 0.05 s）；长驻形态序列峰值由首绘决定（per-request 命中 peak 收益需「会话首请求即命中」形态才能显现，未测）。comp 档命中收益随编译热度口径变（本暖窗重算价 ~0.35 s → +0.87% 噪声内；round-30 冷窗 2.70 s → −2.67 s）。
archive_only: true
started_utc: 2026-11-09T20:00:19Z
finished_utc: 2026-11-09T21:05:00Z
skills:
  - enginetailor-measurement-design（ABBA 配对/噪声带/窗口热度口径沿用）
  - apple-ane（ANE  admitted 台账沿用）
recipes:
  written: []
  consulted:
    - disk-cache-derived-read-only-tensors（round-30 WIN，本轮回读核对：长驻形态复证成立；transfer 行追加待 #260 合入后补，避免两 PR 互撞）
    - ane-offload-marginal-trade-and-engine-contention（争用税背景）
wiki:
  consulted: []
raw_evidence: experiments/qwen-image21-round31-demo-loop-20261110/（PLAN.md、RESULT.md、run_round31.py、analyze_round31.py、analysis.txt、r31_common.py、timeline_round31.py、timeline_round31.png、arms/{A1,B1,B2,A2}/receipt.json、ppm_md5.txt）
notes: 过程事件如实入账：①臂墙钟含 0.4–133 s Metal 锁排队（兄弟线 clef-m4-ane-env 同型，round-30 META 已记；在 load/sequence/generate 窗外）；②T=55 comp text_cache 跨进程热度效应（当日首跑 3.20 s、暖窗 0.33–0.43 s；round-30 的 2.70 s 为冷窗读数）——跨轮引用 comp 数字须带热度口径；③A2 load 66.4 s（其余 24–27 s）：长驻形态 load 每进程一次摊到会话，CLI 形态每请求付一次；④驱动二进制 = eef5e4ad 引擎 + example，round-30 全部 KEEP 证据所在引擎语义未动。
---

# META — #261 Round 31（round-30 缓存收益 × 端到端 demo 长驻形态 → KEEP）

见同目录 `RESULT.md`。
