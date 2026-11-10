# Round 35 — text-K/V 缓存 KEEP 的 1024² 档覆盖（round-32 未覆盖清单第 1 条）

Issue: https://github.com/qhy991/EngineTailor/issues/282
方向登记: #282 comment（2026-11-10，本文件同内容）

## 1. 状态确认（登记时）

- 第 34 轮（#275）：MEASURED STOP 收档，归档 PR #279 已合入。
- 第 33 轮（#274）：8-bit markov_w2 提名（measurement-only），PR #278 已合入。
- mlx-lm 横评（#267）：PR #271 已合入，docs/PROGRESS.md 已更新。
- qwen-image 线：第 32 轮（#265）KEEP 收档，归档 PR #266 已合入；驱动
  落 main PR apxinf-metal#77 已开出。本轮二进制 = round-32 同一构建
  （apxinf-metal `027665dc` = main `27335c4c` + 驱动，引擎零改动）。
- 口径申报（「swap 干净」字面不可达 → 保留臂 + 步墙漂移判窗 + churn
  台账）：owner 尚未裁定；本轮沿用同一修订口径，8 GB 红线不变。

## 2. 选择理由

第 33/34 轮（MiniCPM DSpark 量化提名 / ANE drafter 实测 STOP）与
mlx-lm 横评（优势全在 prefill）的共同启示：剩余价值在已 KEEP 特性的
覆盖与形态。qwen-image backlog 其余项全部 TESTED_STOP / PARKED
（owner 点单）/ BLOCKED。round-32 收档未覆盖清单：
「1328²/1024²、LRU 多条目 e2e、真·冷读」。取第一名中的标准高档
**1024×1024**（round-11 主档、round-18 L1 锚所在档）；1328² 单请求
~21 min 且 round-11 注「非实际需求，可选」，本轮不测，与 LRU e2e、
真·冷读一起留在清单。

## 3. 机制

round-30 KEEP 的跨请求 DiT text-K/V 缓存（默认开）在 1024² 档从未
实测。缓存 K/V 字节只随 prompt（与分辨率无关），命中 ≡ 重算位级由
构造保证（去噪只读；text 路径恒 plain qmm，round-30 tip 核对）；
1024² 档 DiT 跑 4096 image tokens（4×512²），交叉注意以 4× query
消费同一 K/V 字节——位级 parity 在该档是新证据（高档执行路径此前
未与缓存层配对验证过）。每命中绝对节省与分辨率无关（text_cache
重算 ~9.6 s vs KV 读盘 ~0.5 s），相对收益随档摊薄；peak 收益（命中
请求不实例化 prompt states，512² 实测 −0.54 GiB）在 returning-user
形态会话级显现——1024² 档去噪段更大，会话峰值是否仍由 encode 段
决定是本轮要读的新数。

形态沿用 round-32 returning-user 全命中会话，@1024²：

| 请求 | 内容 | A 臂（KV on，预热 KV 目录） | B 臂（KV off，预热 encode 目录） |
|---|---|---|---|
| r1 | long-zh seed 44 @1024² | KV HIT（跳 encode+text_cache） | encode HIT + text_cache 重算 |
| r2 | comp-en seed 42 @1024² | KV HIT | 同左 |

预热 W（KV on，fresh dirs，miss+store，未测量）。**锚口径修正
（2026-11-10，W 已跑、首版检查触发后裁定）**：round-18 L1 1024² 锚
（sha256 前缀 `5b86812c46ab…`）是 **pre-#57 GPU-only 数值线**——自
d86a79a3 起 shipped 默认 = ANE MLP split admitted，对 GPU **非位级**
（dense text 质量让步，owner override 发货），post-#57 渲染对
round-18 锚**预期不符**，只作跨时代证据不作门。硬门 = 8/8 跨臂逐字节
+ 臂 ≡ W（命中 ≡ 重算）。W 保留（其渲染 = 当前默认数值线，二进制与
round-32 同一构建）。

## 4. Falsifier

- F1（parity）：8/8 跨臂 PPM 逐字节一致 + 臂 ≡ W（命中 ≡ 重算）；
  （42/42、max|Δp|≤0.035 的 round-25b 映射；位级类预期 Δ=0），
  任一不符 → FAIL；
- F2（peak）：A 会话峰值 > B + 0.15 GiB → FAIL；B−A < 0.15 GiB →
  该档会话峰值由去噪段决定、peak 收益不显现 → 如实入账（peak 是
  round-32 的附加定价，不判机制失效）；
- F3（价值门）：KV 读盘 >1.5 s → STOP；long 命中配对 e2e ≥1% →
  价值在该档复证；若 <1% 但相位归因（text_cache 9.x→0.0、
  kv_hit=true）证明同量级绝对节省仍在 → 记「绝对节省维持、相对随档
  摊薄至 <1%」，不判机制失效（1% 门是 512² 口径校准，预注册此解释
  规则）；
- F4（红线/判窗）：臂前 swap used >8192 MB → 不开；步墙漂移递增趋势
  （round-25b 作废判据）→ 作废窗口；churn 按 round-30 修订口径如实
  入账。

## 5. 口径

复用 round-30/31/32 修订口径：ABBA 反序（A1,B1,B2,A2；各臂 = fresh
进程跑同一 2 请求会话）、双 Metal 锁（orchestrate.lock_run）、同窗口、
测量串行、臂间 45 s 排空、逐臂 swapouts/pageouts/peak 台账。parity =
逐请求 PPM 逐字节（md5；comp 另记 sha256 对 round-18 前缀）。驱动 =
`qwen_image_loop`（引擎语义零改动，仅换 JSON spec，驱动代码本轮不改）。
交付：before/after 双轴 timeline PNG（GPU busy / ANE busy / 重叠 /
bubble，round-30/31/32 图例语义）。

## 6. 预期收益

long 命中 ~−9 s（≈ −1.4% e2e @ ~640 s，绝对值与 512² 同量级）；
comp 命中 ~暖窗噪声内（重算价 ~0.35 s）；会话峰值 −0.5 GiB 量级
（若该档会话峰值仍由 encode 段决定）；parity Δ=0。交付 = KEEP 的
首个 1024² 档实测（声明工作负载区间覆盖）+ before/after 双轴
timeline。
