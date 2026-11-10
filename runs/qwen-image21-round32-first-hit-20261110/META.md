slug: qwen-image21-round32-first-hit-20261110
round: 32
issue: https://github.com/qhy991/EngineTailor/issues/265
branch_apxinf: agent/qwen-image-loop-driver-4a2af87e1d8f @ 027665dc（= 干净 origin/main 27335c4c + qwen_image_loop example 驱动 cherry-pick；引擎语义零改动；#76 合错 base 致驱动不在 main，本轮重建并随收档补落）
base_apxinf: 27335c4c（origin/main，已含 round-30 KEEP 的 #75 合入）
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB（macOS 27.0.1；双 Metal 锁 sorted 阻塞；本窗无兄弟线大额排队；swap used 臂前 767–1462 MB，8 GB 红线全程未触）
workload: returning-user 会话（缓存目录跨进程持久、会话首请求即命中）：单进程一次 load + 4 请求全命中（long-zh @512² seed 44/45、comp-en @512² seed 42/43）；预热 W（KV on，[long44, comp42] miss+store，PPM 对 round-30 锚开跑前强验）+ APFS clone 分发各臂目录；ABBA 四臂（A1/B1/B2/A2，KV on/off/off/on，各 fresh 进程）；B 臂持预热 encode 目录 = rollback 世界老用户对称形态；40 步、step-cache 0.25、ANE 开（四臂 admitted）。
lever: round-30/31 KEEP 的跨请求 DiT text-K/V 磁盘缓存（apxinf-metal#75，已合 main）——本轮不改杠杆，在其唯一未测的会话形态上定价
verdict: KEEP（returning-user 形态复现收益 + peak 收益首次会话级显现）：会话峰值 6.24→5.70 GiB（−0.54 GiB，四臂逐请求峰值各自全等，A 臂 running max 由首请求命中钉在 5.70 ≡ round-30 per-request 锚）；long 命中 −7.31 s（−6.52%）/ −8.34 s（−7.21%）（逐对 −7.25/−7.36、−7.83/−8.85 s）；4 请求全命中序列 −16.05 s（−3.87%）；parity 16/16 跨臂逐字节 + 4/4 锚（2 个 round-30 fresh 锚 + 2 个 round-31 长驻台账），max|Δp|=0 ≤0.035（42/42 等价）；KV 读盘 0.36–0.66 s；步墙漂移 0.992–1.043 平坦。
effect: 命中场景沿用 round-22/30/31（重掷/复跑/截断尾编辑）；returning user 的 store 在上一会话付过（W：long 1.222 s、comp 0.056 s），本会话零 store；comp 命中收益随编译热度口径变（本暖窗重算价 0.41–0.47 s → r3 +0.06%/r4 −0.48% 噪声内）。KV 读盘三形态族：fresh 0.58–0.63 s（round-30）、同进程余热 0.36–0.44 s（round-31）、跨进程邻臂搅动后 0.36–0.66 s（本轮）。
archive_only: true
started_utc: 2026-11-09T23:00:15Z
finished_utc: 2026-11-09T23:47:30Z
skills:
  - enginetailor-measurement-design（ABBA 配对/噪声带/窗口热度口径沿用）
  - apple-ane（ANE admitted 台账沿用）
recipes:
  written: []
  consulted:
    - disk-cache-derived-read-only-tensors（round-30 WIN，本轮回读核对：returning-user 形态复证成立，transfer 行已含 round-31 复证；本轮读数族并入 BACKLOG 登记，recipe 不再追加——同层同机制的第三形态证据，边际信息在「页缓存跨邻臂搅动存活」一条，已记入 RESULT §3）
    - ane-offload-marginal-trade-and-engine-contention（争用税背景）
wiki:
  consulted: []
raw_evidence: experiments/qwen-image21-round32-first-hit-20261110/（PLAN.md、RESULT.md、run_round32.py、analyze_round32.py、analysis.txt、r32_common.py、timeline_round32.py、timeline_round32.png、arms/{W,A1,B1,B2,A2}/receipt.json、ppm_md5.txt）
notes: 过程事件如实入账：①A2 r1 KV 读盘 0.567 s——间隔两臂 B（各搬 ~6 GiB 页）后 1.07 GB 条目页缓存仍存活，真·冷读形态本机未复现（未覆盖，需更大压力或重启后形态）；②四臂 churn 全 flagged（环境性搬页，round-30 修订口径保留臂 + 步墙漂移判窗，漂移 0.992–1.043 平坦）；③#76 合错 base（merge 6763851a 落在 round-30 分支），驱动不在 main——本轮二进制 = main + cherry-pick 027665dc 重建，驱动落 main 的 test-only PR 随收档开出；④长驻形态 memory peak 为进程级 running max，A 臂逐请求读数全等 5.70 是首请求命中钉住的结果（机制本身，非解析截断）。
---

# META — #265 Round 32（returning-user 形态：KEEP 的会话级 peak 收益 → KEEP）

见同目录 `RESULT.md`。
