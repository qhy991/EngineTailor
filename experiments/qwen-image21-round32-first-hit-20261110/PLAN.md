# Round 32 — 会话首请求即命中（returning-user）形态：round-30/31 KEEP 的会话级 peak 收益定价

Issue: https://github.com/qhy991/EngineTailor/issues/265
方向登记: #265 comment（2026-11-10，本文件同内容）

## 1. 状态确认（登记时）

- 第 31 轮（#261）：KEEP 收档，owner 已确认；归档 PR #263 已合入。
- 第 30 轮 KEEP 代码 PR apxinf-metal#75（`eef5e4ad`）：已合入 main
  （merge `27335c4c`）；归档 PR #260 已合入。
- 第 31 轮驱动 PR apxinf-metal#76（`0609c644`）：MERGED 但 base 是
  round-30 分支，**驱动不在 main**。本轮二进制 = 干净 `origin/main`
  （27335c4c）+ 驱动 cherry-pick（`027665dc`）重出构建
  （SDKROOT=MacOSX26.5.sdk）；收档时把驱动以新 PR 补落 main。
- 口径申报（「swap 干净」字面不可达 → 保留臂 + 步墙漂移判窗 + churn
  台账）：owner 尚未裁定；本轮沿用同一修订口径，8 GB 红线不变。

## 2. 选择理由

backlog 其余项全部 TESTED_STOP / PARKED（owner 点单）/ BLOCKED。
round-31 RESULT 未覆盖清单第 1 条：「会话首请求即命中的形态
（per-request peak 收益需该形态才能显现）」。round-30 实测命中请求
per-request peak 6.24→5.70 GiB（−0.54 GiB），但两种已测形态里会话
峰值都由首绘 miss 决定（6.24 GiB）。缓存目录跨进程持久，真实 demo
老用户的会话首请求可以是 HIT——这是唯一让会话级 peak 收益显现的
形态；且 KV 读盘在此形态下是跨进程读（round-31 同进程余热
0.36–0.44 s vs round-30 fresh 0.58–0.63 s 之外的第三读数）。

## 3. 机制

returning-user 会话 4 请求全命中 @512²：

| 请求 | 内容 | A 臂（KV on，预热 KV 目录） | B 臂（KV off，预热 encode 目录） |
|---|---|---|---|
| r1 | long-zh seed 44 | KV HIT（跳 encode+text_cache） | encode HIT + text_cache 重算 |
| r2 | long-zh seed 45 | KV HIT | 同左 |
| r3 | comp-en seed 42 | KV HIT | 同左 |
| r4 | comp-en seed 43 | KV HIT | 同左 |

B 臂 = 精确 legacy 路径（`APXINF_QWEN_IMAGE_TEXT_KV_CACHE=0`）；预热
encode 目录 = 老用户在 rollback 世界的对称形态（round-22 encode 缓存
两世界都有）。配对变量只有 KV 缓存一层。预热 = 一次未测量生成跑
[long44, comp42]（KV on，miss+store），产物目录 APFS clone 分发给
各臂（内容寻址 + checkpoint pin，副本可命中；A 臂的 encode 目录同样
预热但命中路径不 consult）。

新经济学（本轮要定价的）：
1. 会话峰值 = 命中请求峰值（round-30 per-request 实测 5.70 GiB）
   首次在会话级显现；
2. r1 起每请求跳过 encode+text_cache+text-encoder 逐层读；
3. KV 读盘跨进程：A1 紧接预热（页缓存偏暖），A2 间隔两臂 B（各搬
   ~6 GiB 页）后为近真实老用户冷读。

## 4. Falsifier

- F1（parity）：16/16 跨臂 PPM 逐字节一致 + r1/r3 对 round-30 锚
  （`e3dd4e2b…`/`a57d67bf…`）+ r2/r4 对 round-31 台账 md5，任一不符
  → FAIL；
- F2（peak 双门）：A 会话峰值 > B + 0.15 GiB → FAIL；B−A < 0.30 GiB
  → 本形态 peak 收益不显现 → STOP（预期 −0.54 GiB）；
- F3（价值门）：long 命中配对 e2e <1% 或 KV 读盘 >1.5 s → STOP；
- F4（红线/判窗）：臂前 swap used >8192 MB → 不开；步墙漂移递增趋势
  （round-25b 作废判据）→ 作废窗口；churn 按 round-30 修订口径如实
  入账。

## 5. 口径

复用 round-30/31 修订口径：ABBA 反序（A1,B1,B2,A2；各臂 = fresh 进程
跑同一全命中会话）、双 Metal 锁（orchestrate.lock_run）、同窗口、
测量串行、臂间 45 s 排空、逐臂 swapouts/pageouts/peak 台账。parity =
逐请求 PPM 逐字节（42/42、max|Δp|≤0.035 的 round-25b 映射；位级类
预期 Δ=0）。驱动 = `qwen_image_loop`（引擎语义零改动，仅换 JSON
spec，驱动代码本轮不改）。交付：before/after 双轴 timeline PNG
（GPU busy / ANE busy / 重叠 / bubble，round-30/31 图例语义）。

## 6. 预期收益

会话峰值 6.24→~5.70 GiB（KEEP 的 peak 收益首次会话级读数）；long
命中每请求 −5~−9% e2e（round-30/31 同机制锚）；comp 命中 ~噪声内
（编译热度口径：暖窗重算价 ~0.35 s）；序列 −3~−5%；KV 读盘
0.4–0.7 s。
