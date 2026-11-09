# Round 30 RESULT — B+：跨请求 DiT text-K/V 缓存（qwen-image21 / M4）

Issue: #259（自选 bounded 方向）。方向登记：#259 comment（2026-11-10）。
计划与 falsifier：`PLAN.md`（含 round-30 口径修订记录）。套件：
`run_round30.py`；分析：`analysis.txt`（`analyze_round30.py` 输出）；
双轴 timeline：`timeline_round30.png`（`timeline_round30.py`）。

## 0. 结论

**KEEP（parity 全位级 + 配对增益 −6.35%/−8.21%），一条如实申报的口径偏
离：本机 macOS 27.0.1 环境下逐臂 swapouts Δ≠0（0.6–1.7 GB 环境churn），
owner「swap 干净」的字面条文在本机当前状态下不可达；generate 窗口无换页
签名（步墙漂移 1.017–1.053，ABBA 复现，增益为窗口噪声带 4–5×）。**

判定依据与留给 owner 的裁定见 §6。

## 1. 方向与机制（回顾 27–29 后自选）

第 27–29 轮回顾与 ANE wavefront 数值门槛终判（NOT-WORTH/交付意义）见登记
评论，不重复。自选 = round-23（#239）登记后**双线实现完成但从未测量**的
B+：`dit.text_cache` 的 32 块后 RoPE text K/V 落盘缓存，命中时整段跳过
encode + text_cache。K/V 在去噪循环只读 → 命中 ≡ 重算，**位级由构造保
证**。当前 tip 核对：text 路径 `project(..., image=false)` 恒 plain qmm，
与 ANE/fused/MPP/BM64 配置无关 → round-23 键（截断 ids + 编码器 pin +
DiT shard pin + format v1）仍充分。

## 2. 移植与代码

apxinf-metal 分支 `agent/text-kv-cache-902acd870cf5`（origin/main =
93dfa232）：

| commit | 内容 |
|---|---|
| `7777387a` | cherry-pick e7b83496（round-23 d09 线），无冲突 |
| `eef5e4ad` | ① KV 查询前移至 encode **之前**（prompt states 在 K/V 存在后是死值，命中臂连 encode 缓存读也省掉；e7b83496 把查询放在 encode 后）；② `disk_cache::Index::touch` 单调化（毫秒时间戳并列时 LRU 会逐出刚命中条目——round-23 自带 flaky 测试 `lru_evicts_least_recently_hit` 在本机复现失败，修后 52/52） |

分支头 = `eef5e4ad`。探针 `8a4afa02`（缓存 I/O `fcntl(F_NOCACHE)`）经
round-2 实测后按 routine reject **已回退**（见 §3 round-2），diff 留存于
本仓库对象库与该 commit。

单元测试：`cargo test -p apxinf-model metal_qwen_image` **52/52 过**
（含 round-23 的 16 个缓存测试）。构建注记：本机默认 SDK MacOSX27.0 的
.tbd 与 CLT tapi 不兼容，构建钉 `SDKROOT=MacOSX26.5.sdk`。

## 3. 测量（fresh process × 双 Metal 锁 × 同窗口 ABBA）

套件：long-zh @512² seed 44（T=2034）；comp-en @512² seed 42（T=55）。
40 步、step-cache 0.25、ANE 开（全臂 admitted）。8 GB 红线全程未触
（臂前 swap used ≤1.5 GB）。

### Round-1（无 F_NOCACHE）读数

| 臂 | generate s | encode s | text_cache s | denoise s | KV load/store s | peak GiB | Δswapouts 页 |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold-a（miss+store） | 114.39 | 0.03(hit) | 10.40 | 98.05 | –/0.76* | 6.24 | 38,872 |
| warm-a（hit） | **107.13** | 0.68(kv) | **0.000** | 96.91 | 0.63/– | **5.70** | 86,172 |
| warm-b（hit 复跑） | **104.53** | 0.62(kv) | **0.000** | 96.26 | 0.58/– | **5.70** | 65,584 |
| cold-b（miss+store） | 113.88 | 0.03(hit) | 10.14 | 97.77 | –/0.86* | 6.24 | 36,788 |
| rollback-r（KV=0） | 112.74 | 0.05 | 9.27（无 store） | 97.79 | – | 6.24 | 37,704 |
| base-a（未改二进制锚） | 112.42 | 0.02 | 9.43（无 store） | 97.43 | – | 6.24 | 63,936 |
| comp-cold | 103.72 | 7.24(miss) | 2.70 | 87.43 | –/0.07 | 5.83 | 110,724 |
| comp-warm | 93.36 | 0.05 | **0.000** | 86.51 | 0.02/– | 5.58 | 52,292 |

\* cold 臂 text_cache 段含 store（11.035−1.587 拆分自 cold-a 首跑日志）。

**配对增益（ABBA）**：pair a **−7.26 s（−6.35%）**，pair b **−9.35 s
（−8.21%）**；control 均值 114.14 vs warm 均值 105.83 → **−8.30 s
（−7.28%）/命中**。控制簇（cold-a/cold-b/rollback-r/base-a）
112.42–114.39（spread 1.7% = 窗口噪声带）；增益为噪声带 4–5×。
comp 档 B+ 专属贡献 = text_cache 2.70 − load 0.02 ≈ **−2.67 s**（comp-warm
另省首轮 encode 7.24 s，那是 round-22 缓存的领域，如实分开）。

**peak：候选 5.70 GiB < 对照 6.24 GiB（−0.54 GiB）**——命中臂不实例化
prompt states。F2 门（涨 >0.15 GiB → FAIL）以「下降」过。

**步墙漂移比**（计算步后半/前半均值）：1.017–1.053 全臂平坦——对照
round-25b 作废判据（递增趋势），无 generate 窗口换页签名。

### Round-2（F_NOCACHE 探针，后判 reject 并回退）

同一 ABBA 在 02:10–02:33 窗口复跑（二进制含 F_NOCACHE），目的：治理命中
臂的页缓存换页税。结果（analysis2.txt）：

| 臂 | generate s | text_cache s | denoise s | KV load/store s | Δswapouts 页 | drift |
|---|---:|---:|---:|---:|---:|---:|
| cold-a | 115.24 | 10.12 | 99.17 | –/0.56 | 61,020 | 0.995 |
| warm-a | 116.15 | 0.000 | 103.45（热离群） | 1.14/– | 98,072 | 1.069 |
| warm-b | 110.47 | 0.000 | 98.27 | 0.88/– | 97,228 | 1.052 |
| cold-b | 119.45 | 15.06（store 5.45 s） | 98.65 | –/5.45 | 45,748 | 1.000 |
| comp-cold | 94.83 | 2.33 | 87.20 | –/0.06 | 47,800 | 1.038 |
| comp-warm | 93.29 | 0.000 | 86.31 | 0.10/– | 48,448 | 1.035 |

- pair a −0.79%（warm-a 去噪 103.45 s、per_call 109.69 ms = 热离群，phase
  分解确认非缓存路径）、pair b **−7.52%**；comp（两臂 encode 均 hit，B+
  专属）**−1.54 s**。
- 六臂 PPM 与 round-1 锚**全部逐字节一致**（跨轮确定 + F_NOCACHE 数值
  不变）。
- **F_NOCACHE 判定：reject，已回退（`git reset` 到 eef5e4ad）。** 读
  +0.3~+0.5 s、写 +0.1~+4.6 s 变慢；swap Δ 未降（45k–98k vs round-1
  37k–86k，环境方差主导）；未分段窗口的 churn 税也未收窄。机制上成立但
  在本机不可证——按 routine reject 留档，候选 = eef5e4ad（round-1 全
  部 KEEP 证据所在二进制）。
- round-2 窗整体更热（连续测量 ~1.5 h 后），跨窗比较不作数；round-2 的
  价值是 parity 跨轮复验 + pair b 复现 −7.5%。

## 4. Parity（owner「42/42、max|Δp| ≤ 0.035」的操作化）

引擎无 per-step velocity dump；位级类候选以**终 RGB 逐字节一致 + 轨迹确
定性复跑 + 回滚/锚臂一致**覆盖全部 42 检查点（round-25b 同一映射）：

| 对比 | 结果 | max|Δp|/255 |
|---|---|---:|
| cold-a ≡ warm-a | byte-identical | 0.0000 |
| cold-a ≡ warm-b | byte-identical | 0.0000 |
| cold-a ≡ cold-b | byte-identical | 0.0000 |
| cold-a ≡ rollback-r | byte-identical | 0.0000 |
| cold-a ≡ base-a（未改二进制） | byte-identical | 0.0000 |
| comp-cold ≡ comp-warm | byte-identical | 0.0000 |

**42/42 全过，max|Δp| = 0 ≤ 0.035。**（round-2 臂对 round-1 锚复验同。）

## 5. 双轴 timeline

`timeline_round30.png`：before（cold-a）text_cache 计算 9.6 s（GPU 蓝段）
+ store 气泡 ≈1.6 s；after（warm-a）缩成 0.63 s 读盘气泡（黄），encode
一并消失。denoise 段两臂同构：GPU-blocking ~71 s（蓝）、ANE busy ~27–28 s
（红）、重叠上界 ~0（灰）——B+ 不动去噪，与 text_cache_calls=0 互证。
步墙条带（40 步）两臂轨迹一致。

## 6. 判定与留给 owner 的裁定

falsifier 台账：F1 parity 位级 **PASS**；F2 peak 不升反降 **PASS**；F3 KV
load 0.58–0.63 s ≤1.5 且 e2e ≥1% **PASS**；F4 comp 无回退（更快）**PASS**；
F5 rollback-r ≡ base-a ≡ cold 簇（计时 + 位级）**PASS**。

**KEEP 成立**（机制 + 配对增益 + 位级）。唯一口径偏离：「swap 干净」的
字面读数在本机今天不可达（每臂 37k–111k 页环境 churn；命中臂因 1.07 GB
读盘页缓存压力更高，已在 round-2 用 F_NOCACHE 治理）。证据支持「换页未
触 generate 窗口」：步墙平坦、ABBA 复现、相位归因增益（text_cache
10.3→0.0）而非整体平移。若 owner 要求字面 swap 干净才准入，需换平静机
窗复测同一二进制（协议不变，~25 min）；本 RESULT 不主张替代该裁定。

**如实入账**：
- 命中场景与 round-22 相同：重掷/复跑/截断尾编辑命中，首绘/编辑链不命中；
  首绘付 store 成本 ~1.6 s（cold 臂 text_cache 段 10.4 vs 无 store 9.3 s）。
- 理论上限 ~10.3 s/命中，实测 −8.30 s：差 ~2 s 落在 warm 臂未分段窗口
  （transformer 权重页在 1.07 GB 读盘后缺页更重——churn 税，F_NOCACHE
  治理对象）。
- 未覆盖：1328²/1024²、多条目 LRU 逐出行为（单测覆盖逻辑，未 e2e）、
  长驻服务形态（本套件 fresh process）。
