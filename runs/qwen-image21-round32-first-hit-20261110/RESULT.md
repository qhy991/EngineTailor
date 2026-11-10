# Round 32 RESULT — 会话首请求即命中（returning-user）形态：KEEP 的会话级 peak 收益定价

Issue: #265（第 32 轮自选 bounded 方向）。方向登记：#265 comment（2026-11-10）。
计划与 falsifier：`PLAN.md`。套件：`run_round32.py`；分析：`analysis.txt`
（`analyze_round32.py` 输出）；双轴 timeline：`timeline_round32.png`
（`timeline_round32.py` + `r32_common.py`）。

## 0. 结论

**KEEP：round-30/31 的跨请求 DiT text-K/V 缓存收益在 returning-user 形态
（缓存目录跨进程持久、会话首请求即命中）复现，且 KEEP 的 peak 收益首次
在会话级显现——会话峰值 6.24→5.70 GiB（−0.54 GiB，四臂逐请求峰值读数
各自全等）；long 命中每请求 −6.52%/−7.21% e2e（ABBA 逐对
−6.48%/−6.55%/−6.79%/−7.64%）；4 请求全命中会话序列 −16.05 s（−3.87%）；
parity 16/16 跨臂逐字节 + 4/4 锚（2 个 round-30 fresh 锚 + 2 个 round-31
长驻台账），max|Δp|=0；KV 读盘 0.36–0.66 s（F3 门 ≤1.5 远过）。**

唯一口径偏离沿用 round-30 申报（「swap 干净」字面不可达，保留臂 + 步墙
漂移判窗 + churn 台账，owner 裁定仍悬置）。

## 1. 状态确认（本轮开头核验）

- 第 31 轮（#261）：KEEP 收档，owner 已确认；归档 PR #263 **已合入**。
- 第 30 轮 KEEP 代码 PR apxinf-metal#75（`eef5e4ad`）：**已合入 main**
  （merge `27335c4c`，2026-11-09 22:32Z）；归档 PR #260 **已合入**。
- 第 31 轮驱动 PR apxinf-metal#76（`0609c644`）：MERGED 但 base 是
  round-30 分支——merge commit `6763851a` 落在
  `agent/text-kv-cache-902acd870cf5`，**驱动不在 main**。本轮测量二进制
  = 干净 `origin/main`（27335c4c）+ 驱动 cherry-pick（`027665dc`，无冲
  突）重出构建（钉 SDKROOT=MacOSX26.5.sdk、MLX_ROOT=$HOME/mlx-sdk）；
  驱动落 main 的 test-only PR 随本轮收档开出。
- 口径申报（round-30 §6）：owner **尚未裁定**；本轮沿用同一修订口径，
  8 GB 红线全程未触（臂前 767–1462 MB）。
- round-31 §7 遗留（recipe `disk-cache-derived-read-only-tensors`
  transfer 行）已随归档完成，无需补办。

## 2. 方向与机制

round-31 RESULT 未覆盖清单第 1 条：「会话首请求即命中的形态
（per-request peak 收益需该形态才能显现）」。缓存目录跨进程持久
（默认 `~/.cache/apxinf/text-kv`），真实 demo 老用户的会话首请求可以
是 HIT。会话（4 请求全命中 @512²）：

| 请求 | 内容 | A 臂（KV on） | B 臂（KV off = 精确 legacy 路径） |
|---|---|---|---|
| r1 | long-zh seed 44 | KV HIT（跳 encode+text_cache） | encode HIT + text_cache 重算 |
| r2 | long-zh seed 45 | KV HIT | 同左 |
| r3 | comp-en seed 42 | KV HIT | 同左 |
| r4 | comp-en seed 43 | KV HIT | 同左 |

预热 = 一次未测量生成跑 W（KV on，spec [long44, comp42]，miss+store，
231.5 s，PPM 对 round-30 锚逐字节验证），产物目录 APFS clone 分发给
各臂（内容寻址 + checkpoint pin，副本命中）；B 臂只取 encode 目录
（rollback 世界老用户的对称形态，round-22 encode 缓存两世界都有）。
配对变量只有 KV 缓存一层。驱动 = `qwen_image_loop`（引擎语义零改动，
仅换 JSON spec）。

## 3. 测量（fresh process × 双 Metal 锁 × 同窗口 × ABBA × 串行）

各臂 = 一个 fresh 进程跑同一全命中会话；40 步、step-cache 0.25、ANE 开
（四臂均 admitted）。窗口 07:10–07:47（W 07:10:28，A1 07:15:34，
B1 07:23:24，B2 07:31:30，A2 07:39:36）。

| 请求 | A1(on) | B1(off) | B2(off) | A2(on) |
|---|---:|---:|---:|---:|
| r1 long HIT | **104.52** | 111.77 | 112.53 | **105.17** |
| r2 long HIT | **107.52** | 115.35 | 115.90 | **107.05** |
| r3 comp HIT | 93.59 | 94.19 | 93.12 | 93.83 |
| r4 comp HIT | 93.03 | 94.17 | 93.23 | 93.47 |
| 序列 | **398.67** | 415.49 | 414.78 | **399.51** |

**配对（A 均 vs B 均）**：r1 **−7.31 s（−6.52%）**、r2 **−8.34 s
（−7.21%）**（逐对 −7.25/−7.36、−7.83/−8.85 s）；r3 +0.06%、r4 −0.48%
（噪声内，编译热度口径：本暖窗 comp 重算价 0.41–0.47 s）；**序列
−16.05 s（−3.87%）**（4 请求全命中的 returning-user 会话）。

**会话峰值（本轮 headline）**：A1/A2 会话峰值 = **5.70 GiB**、B1/B2 =
**6.24 GiB**——B−A = **0.54 GiB**。长驻形态的 memory peak 行为进程级
running max：B 臂首请求 encode 即把 running max 顶到 6.24；A 臂首请求
即命中，running max 停在命中请求峰值 5.70，与 round-30 fresh 形态
per-request 实测 5.70 逐位相符——round-30 量到的 per-request peak 收益
在本形态下首次成为会话级读数。

**KV 读盘（returning-user 跨进程形态）**：A1 r1 0.659 s（紧接预热，偏
暖）、A2 r1 0.567 s（间隔两臂 B 各搬 ~6 GiB 页之后——本机 1.07 GB 条目
页缓存未被逐出，老用户冷读的更冷形态本机未复现，如实入账）、r2
0.359–0.402 s（同进程余热，与 round-31 的 0.36–0.44 s 一致）、comp
0.011–0.014 s。三种已测形态的 KV 读盘族：fresh（round-30）
0.58–0.63 s、同进程余热（round-31）0.36–0.44 s、跨进程邻臂搅动后
（本轮）0.36–0.66 s。

**资源**：四臂 churn 全部 flagged（环境性搬页，round-30 修订口径）：
swapouts Δ 37k–135k 页/臂、swapins Δ 41k–120k、pageouts Δ 348–1134；
**步墙漂移 0.992–1.043 全臂平坦**（round-25b 作废判据 = 递增趋势，
未现）。臂前 swap used 767–1462 MB（8 GB 红线远未触）。臂墙钟含
0–26 s 段差（本窗无兄弟线大额排队：A1 wall 425 = load 25.7 + seq
398.7 + 少量）。W 首绘付 store：long 1.222 s、comp 0.056 s（returning
user 的上一会话付过，如实入账）。

## 4. Parity（owner「42/42、max|Δp| ≤ 0.035」的 round-25b 映射）

位级类候选（引擎零改动，唯一变量 = K/V 字节来源）：

- **16/16 跨臂逐字节一致**（4 请求 × 4 臂，`ppm_md5.txt`）；
- **4/4 锚复验**：r1 = `e3dd4e2b…` ≡ round-30 fresh 形态 long seed-44
  锚；r3 = `a57d67bf…` ≡ round-30 comp seed-42 锚；r2 = `4defcdb9…` ≡
  round-31 长驻台账 long seed-45；r4 = `2a523cce…` ≡ round-31 comp
  seed-43；W 首绘 2/2 亦 ≡ round-30 锚（开跑前强制校验）；
- 42/42 全过，**max|Δp| = 0 ≤ 0.035**。

## 5. 双轴 timeline

`timeline_round32.png`（B1 before / A1 after，逐请求四行）：r1/r2 的
encode 缓存读 + text_cache GPU 段（~9.3–10.2 s 蓝）在 after 缩成
0.36–0.66 s KV 读盘气泡（黄）；denoise 段两臂同构（GPU-blocking
~71 s 蓝 / ANE busy ~26–28 s 红 / 重叠上界 ~0 灰），步墙条带一致。
ane_block 为进程级累计计数，已按请求差分（r32_common.py）。

## 6. 判定（falsifier 台账）

- **F1 parity**：16/16 + 4/4 锚，max|Δp|=0 → **PASS**；
- **F2a peak 回归门**：A 5.70 ≤ B 6.24（+0.15 门）→ **PASS**；
- **F2b peak 显现门**：B−A = 0.54 GiB ≥ 0.30 → **PASS**（与 round-30
  per-request 锚 5.70 逐位相符）；
- **F3 价值门**：long 命中 −6.52%/−7.21% ≥ 1%；KV 读盘 ≤0.66 s ≤ 1.5 →
  **PASS**；
- **F4 红线/判窗**：臂前 swap 767–1462 MB < 8192；步墙漂移
  0.992–1.043 平坦无递增 → **PASS**（churn 按修订口径保留臂入账）。

**KEEP 成立**：returning-user 形态下，round-30/31 KEEP 的收益从首请求
起逐请求复现（long −6.5%/−7.2%，同机制同量级），且 peak 收益首次会话
级显现（−0.54 GiB，逐位复现 round-30 per-request 锚）。适用场景同
round-22/30/31：重掷/复跑/截断尾编辑；新读数：上一会话付过 store 的
老用户本会话零 store。未覆盖：1328²/1024²、LRU 多条目 e2e、页缓存
被完全逐出后的真·冷读（本机邻臂搅动不足以逐出 1.07 GB 条目）。

## 7. 后续（不阻塞本轮收档）

- backlog 登记 + EXPERIENCE 一行随归档 PR 入库。
- 驱动落 main 的 test-only PR（apxinf-metal）随本轮开出，消除 #76
  合错 base 的遗留。
