slug: qwen-image21-round35-kv-1024-20261110
round: 35
issue: https://github.com/qhy991/EngineTailor/issues/282
branch_apxinf: agent/qwen-image-loop-driver-4a2af87e1d8f @ 027665dc（= 干净 origin/main 27335c4c + qwen_image_loop 驱动 cherry-pick；与 round-32 同一构建，引擎语义零改动、跨轮可比）
base_apxinf: 27335c4c（origin/main，已含 round-30 KEEP #75）
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB（macOS 27.0.1；双 Metal 锁 sorted 阻塞；同日多线共用锁：1328² 兄弟线、m4_format_sweep 线（单次持锁 36 min）；swap 臂前 797–1756 MB 预检全过，首窗 B2/A2 臂内环境越 8 GB 判污染作废）
workload: returning-user 会话（缓存目录跨进程持久、会话首请求即命中）@1024×1024：单进程一次 load + 2 请求全命中（long-zh seed 44 + comp-en seed 42）；预热 W（KV on，miss+store，未测量）+ APFS clone 分发；ABBA 四臂 A1/B1/B2/A2 各 fresh 进程；B 臂 = 精确 legacy 路径（KV=0 + 预热 encode 目录）；40 步、step-cache 0.25、ANE 开（四干净臂 admitted；首窗 A2 被内存门翻转 disabled 作废）。两窗结构：首窗（13:17–16:53，B2/A2 污染作废）+ round-2 平静窗复跑 reversed 对（16:54–17:32）。
lever: round-30 KEEP 的跨请求 DiT text-K/V 磁盘缓存（apxinf-metal#75，已合 main）——本轮不改杠杆，在其未测的 1024² 档做覆盖 + 峰值/价值复证
verdict: 值门未达（STOP for the value claim at 1024²）+ parity/peak 双成立：ANE-admitted 五进程（W/A1/A2r2/B1/B2）2 请求逐字节一致 max|Δp|=0；peak A 5.70/B 6.24 GiB 两窗逐请求全等（−0.54 ≡ round-30 锚）；long 命中配对 e2e −3.89 s（−0.68% < 1% 门，跨窗变号 +19.46/−16.93 s，噪声带 ±20 s > 绝对节省 ~10 s）；KV 读盘 0.65–0.81 s ≤1.5。引擎零改动、默认不变、512² KEEP 原样。
effect: 1024² 档「正确但不省时（可证分辨意义上）」：text 侧绝对节省真实（text_cache 9.3–10.0 s→0，相位归因）但 < 本档配对噪声；comp 档纯噪声。跨时代实测：GPU 数值线 ≡ round-18 L1 1024² 锚（sha256 前缀 5b86812c46ab，零漂移 + loop driver ≡ CLI @1024²）；ANE-admitted ≠ GPU 线首个 1024² e2e 证据（d86a79a3 让步的成像级验证）。
archive_only: true
started_utc: 2026-11-10T05:00:29Z
finished_utc: 2026-11-10T09:40:00Z
skills:
  - enginetailor-measurement-design（ABBA/噪声带/作废-复跑口径沿用 round-30）
  - apple-ane（ANE 内存门翻转=配对对称性破坏的识别；ANE 线 vs GPU 线数值分裂）
recipes:
  written: []
  consulted:
    - disk-cache-derived-read-only-tensors（round-30 WIN，本轮回读核对：1024² 档 parity 成立、值收益摊薄至噪声内、peak 收益复证）
    - ane-offload-marginal-trade-and-engine-contention（环境争用税背景；本轮实测其极端形态 = 12.4M swapouts 污染事件）
wiki:
  consulted: []
raw_evidence: experiments/qwen-image21-round35-kv-1024-20261110/（PLAN.md、RESULT.md、run_round35.py、analyze_round35.py、analysis.txt、r35_common.py、timeline_round35.py、timeline_round35.png、ppm_md5.txt、arms/{W,A1,B1,B2,A2}/（receipt.json、run.log.txt、spec.json；B2/A2 另有 receipt.voided.json、run.log.voided.txt））
notes: 过程事件六条全入账（双派发+rm 撞车、锚登记规格错误→实测闭环、ANE=0 探针 dyld 夭折（round-25b 同款坑）、16:02 污染事件（swap>8GB、步墙递增、作废+平静窗复跑）、A2 ANE 门翻转、多线锁队列）。作废 A2 的 GPU-only 渲染（*.voided.ppm，存 /tmp/r35-1024）逐字节命中 round-18 锚——GPU 线零漂移 + 前端等价的跨时代证据。给 owner 的口径提醒：ANE 内存门压力下翻转会同时破坏配对 parity 与数值线，A 臂测量应顺带校验 ane_gate 日志；「swap 干净」裁定仍悬置，本轮 8 GB 红线无臂前违规（臂内环境越线按作废处理）。
---

# META — #282 Round 35（1024² 档覆盖：parity/peak 成立、值门未达）

见同目录 `RESULT.md`。
