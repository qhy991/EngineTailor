---
title: Qwen-Image 2.1 M4 512×512 双轴 timeline 精细分析与优化点清单
verdict: ANALYSIS — baseline dual-axis measured with integrity PASS; ranked optimization candidates delivered, no engine source change
summary: 一次代表性 512×512/40 步请求的 os_signpost 软件轴 + xctrace Metal System Trace 硬件轴精细分析：generate 202,621 ms、GPU busy 96.82%、true bubble 3.18%；transformer 占 95.4%（每步 4,834 ms；attention 32.9%、MLP 65.0%、其他 2.1%，qmm 约为 BF16 GEMM 天花板的 92.9%）；40 步高度均匀（steps 1–39 cv 3.1%）但首尾稳定漂移 +7.4%（约 8.9 s/图）；text-cache 有约 5.1 s GPU 空泡。排序清单首位为上游 step-cache（默认 off），其次 #164 的 GPU+ANE MLP 分列（须先补 overlap 证据）与 step 漂移排查。
---

# Qwen-Image 2.1 M4 512×512 精细 timeline 分析与优化点清单

**Verdict:** ANALYSIS（基线双轴测量 integrity PASS；交付排序优化清单与可复现测量装置，本 PR 不改引擎源码）

- Ticket: `timeline-profile-analysis-9d80632e5b42`（DSH）/ Issue [#172](https://github.com/qhy991/EngineTailor/issues/172)
- 分析对象：`qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`，**512×512**、40 步、guidance 1、linear、low-ram、fresh process、seed 42、prompt `composition-en`
- 模型快照：`c78c0880dfa969d42a406e6abfadc2375bfa118d`（20/20 文件校验）
- 主机：Mac mini **M4**、16 GB 统一内存、macOS、MLX 0.32.3 / mflux 0.22.0

## 1. 运行清单与角色

| Run | 目录（实验内） | trace | signpost | 角色 | generate | process |
| --- | --- | --- | --- | --- | --- | --- |
| Run 1 | `runs/latency-512-1/` | **OFF** | ON | **性能基线**（按约束：trace-ON 不计性能） | **200.719 s** | 204.263 s |
| Run 2 | `runs/structure-512-trace/` | ON | ON | **双轴精细分析主样本**（软件+硬件+PNG） | 202.622 s | 205.117 s |
| Run 3 | `runs/shader-512/` | ON | ON | **Shader Timeline + 每进程 rusage**（kernel 级归因与漂移复核） | 202.233 s | 205.320 s |
| Lead（只读） | `experiments/qwen-image21-ane-gpu-20261105/runs/stock-512-trace/` | ON | — | 交叉参照（同机同配置 shader/gpu 导出） | — | — |

- Run 1 ↔ Run 2 的每步 drain 均值差 **0.56%**（4,812.25 ms vs 4,839.38 ms，steps 1–39），两次 run 的 drift 完全一致（+7.44% / +7.41%）→ 分析结论可复现。
- Run 1 与 Run 2 的 RGB 均为 `dc5154007255f58eb7670fb7ec42068c5c2dcfbe10f61e3d3cdccd23c3d28487`（与冻结参考逐像素一致）。
- trace-ON 相对 trace-OFF 的整图差为 +1.90 s（+0.95%），与 Lead 两次 trace-OFF 的 1.24% run-to-run 极差同量级 → **trace 开销不单独归因，性能数字一律取 trace-OFF（Run 1）**。

## 2. 方法（两轴 + 时钟联结 + integrity gate）

1. **软件轴**：`os_signpost`（`com.enginetailor.qwen-image21.timeline` / `PointsOfInterest`）标出 request、imports、model_load、prompt encoder、text-cache 构建、每个 denoise step、step 内 transformer block / attention / MLP / final norm / proj head、`mx.eval` drain、VAE decode、to-image、host 图构建；同一进程内 Chrome Trace Event（`perf_counter` 时钟）作 lane 归类。
2. **硬件轴**：`xctrace record --template "Metal System Trace" --instrument "Points of Interest"`（见 `timeline-method` §2.2 note 9 的 `DEVELOPER_DIR` 覆盖），导出 **`metal-gpu-intervals`**，按 **depth-0 合并包络**（§2.2）计算 GPU busy，**不把 depth-1 子区间相加**。
3. **时钟联结**：shim 在 perf_counter 与 trace 两个时钟上各打一对 `anchor`（20 ms），得到 offset；再以 request signpost ↔ Chrome `request` 事件定 origin。anchor 漂移复核 **−0.813 ms / 205 s**。
4. **Kernel 级**：Run 3 用 task-local bound template 打开 `shaderprofiler`（见 `metal-profile-report` skill 的 `bind_shader_timeline_template.py`，只改副本），导出 `metal-shader-profiler-intervals`。
5. **Integrity gate**（Run 2，`crosscheck.json.integrity`）：**PASS**，`xctrace exit=0`、`target exit=0`、receipt `complete`、RGB 匹配冻结参考、request 窗口 ≥95% generate、566 条 signpost 全部配对、**目标 pid 81383 在 signpost 表中**、GPU process ref 仅 8/122,797 行未解析（sentinel 行）。

> **仪器边界**：不使用 Core AI 仪器（被禁）；ANE 粒度只来自软件 signpost。Run 2 的 ANE signpost 区间 = **0**，含义是"本目标走纯 GPU mflux 路径、ANE 未被选中"，**不是"ANE 空闲"**（PNG 中显式标注）。

## 3. 窗口语义（解读本报告的关键）

同一进程里有三个不同的"整图窗口"，必须分开引用：

| 窗口 | 起止 | 时长 | 用途 |
| --- | --- | --- | --- |
| signpost `request` | `sp.begin("request")`（imports 之前）→ `sp.end("request")`（generate 之后） | **205,001.952 ms** | 双轴共同包络（PNG 横轴） |
| Chrome `generate_image` | generate_image 入口 → 出口 | **202,621.098 ms** | **优化工作负载**（= receipt `generate_seconds`） |
| Chrome `request_*` | 同 signpost request + `save` + RGB（finally 中结束） | 205,109.940 ms | 进程级端到端 |

- request 包络 − generate = **+2,380.854 ms** = imports 823.507 + model_load 1,553.699（**纯 CPU**，会稀释 GPU busy%）。
- 因此 GPU 占用率**以 generate 窗口为主口径**，request 包络为副口径，两处都给。
- 跨软件/硬件的窗口一致性：generate 窗口 202,621.098 ms == receipt 202.6217 s ✓；request 205,001.952 ≈ imports+load+generate = 204,999.2 ms ✓；硬件 VAE 包络终点 208,046.304 ms == generate 窗口终点 208,046.474 ms ✓。

## 4. 软件轴结果（Run 2，trace-ON）

| 阶段 | 次数 | 总时长 | 备注 |
| --- | ---: | ---: | --- |
| imports | 1 | 823.507 ms | Run 1 冷缓存为 1,624.8 ms |
| model_load | 1 | 1,553.699 ms | |
| projection_pack | 2 | 6.894 ms | q4 上 `_pack_linears` 结构性不激活（见 §11 备注） |
| prompt_encode | 1 | 8.907 ms | CLIP/text encoder 本体 |
| latent_create | 1 | 0.019 ms | |
| **text_cache** | 1 | **6,713.910 ms** | 32 个 text block 的 host 构建 + 其 `mx.eval` |
| denoise step enqueue（host） | 40 | 6,809.472 ms | 中位数 1.613 ms；step 0 = 6,722.162 ms（含 text_cache） |
| layer lane（block/attn/mlp host span） | 192 | 5.600 ms | 图构建/trace 时间，**不是 GPU 时间** |
| **mx.eval / eval lane** | 41 | **200,076.457 ms** | 40 个 step drain + 1 个 text-cache eval |
| vae_decode（host stage） | 1 | 0.707 ms | 惰性：真实 GPU 工作在 to_image 内 |
| to_image | 1 | 2,027.482 ms | VAE decode + 转 PNG 的 host 包装 |
| save | 1 | 62.947 ms | |
| **generate_image** | 1 | **202,621.098 ms** | |
| process（Chrome request） | 1 | 205,116.8 ms | |

- signpost 事件 566（283 对 begin/end），unmatched `{ends:0, begins:0, repeated:0, name_mismatch:0}`；subprocess 实例 1；Chrome 事件 287、dropped 0。
- 交接材料写的"prompt encoder 12.4 s"与本测不一致：**prompt_encode 8.907 + text_cache 6,713.910 = 6.723 s（3.3% of generate）**；Lead 自己的 SUMMARY 里 prompt-encode 为 7.5 ms。差异来自口径（是否含 text-cache 构建），本报告以实测为准并在 §11 中单列 text-cache 杠杆。

## 5. 硬件轴结果（Run 2，`metal-gpu-intervals`，depth-0 合并）

### 5.1 GPU busy（两个窗口口径）

| 窗口 | 窗口时长 | GPU busy | busy% | idle | ≥1 ms 间隙 | 间隙合计 | 最大间隙 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **generate（主口径）** | 202,621.098 ms | **196,179.988 ms** | **96.821%** | 6,441.110 ms | 675 | 5,973.189 ms | 16.980 ms |
| request 包络（副口径） | 205,001.952 ms | 196,314.657 ms | 95.762% | 8,687.295 ms | 826 | 8,153.498 ms | 16.980 ms |
| Lead 同机 all-rows 口径 | — | 198,522.533 ms | — | — | — | — | 对照用，不作主张 |

- **主口径 = depth-0 并集**（`timeline-method` §2.2）；all-rows 仅作与 Lead 导出口径的对照（差 2,207.9 ms / +1.1%，为 depth-1 子区间被重复计入）。
- 全程 trace 240,620.904 ms（目标 210 s 后仍有 WindowServer 的 30 s 尾巴），故全程 busy fraction 82.46% 不用于主张。

### 5.2 目标进程 vs 其他进程（generate 窗口）

| | 时长 | 占窗口 |
| --- | ---: | ---: |
| 目标进程（pid 81383）busy | 194,147.191 ms | **95.818%** |
| 其他进程 busy（含 WindowServer） | 81,415.616 ms | 40.18%（多与目标重叠） |
| 两者同时 busy | 79,382.818 ms | 39.18% |
| **仅其他进程** | **2,032.797 ms** | **1.003%** |
| 完全空闲（无任何 GPU） | 6,441.110 ms | 3.179% |

- **system busy 96.821% 中，目标进程贡献 95.818%**；WindowServer 等"其他"独占仅 1.0%，**不是**我们的瓶颈（不要在它上面做提交优化）。

### 5.3 10 ms 桶统计（交付规则要求的 both / gpu-only / engine-only / none）

桶数 **20,263**（generate 窗口 / 10 ms）；ANE 区间 = 0 → 不存在 `both` 与 `engine-only`：

| 分类 | 桶数 | 占比 | 精确时长 |
| --- | ---: | ---: | ---: |
| `gpu-only`（GPU 占比 ≥50%） | 19,613 | 96.797% | — |
| `gpu-only-partial`（0<GPU<50%） | 525 | 2.591% | — |
| `none`（无引擎） | 125 | 0.617% | — |
| `both` / `engine-only` | 0 | 0% | 0.000 ms |
| **精确口径** | — | — | gpu-only **196,179.988 ms**；none **6,441.110 ms** |

- **true bubble %（无任何引擎）= 3.179%**（6,441.110 / 202,621.098）。
- **two-engine overlap % = 不适用**：本基线无 ANE span（纯 GPU 路径），不是"0% overlap 的双引擎"；任何声称双引擎收益的候选**必须**在同一 recorder 上给出非零 `ane_predict`/`ane_wait` 与 overlap%，否则按交付规则不接收。

### 5.4 GPU idle 的去向（6,441.110 ms 全分解）

| 来源 | idle | 占 idle | 占 generate |
| --- | ---: | ---: | ---: |
| **text-cache host-bound 气泡**（窗口 6,713.909，busy 1,639.572） | **5,074.337 ms** | 78.8% | **2.504%** |
| steps 1–39 微间隙（39 × 窗口 − busy） | 728.13 ms | 11.3% | 0.359% |
| VAE/to-image host 余量（2,027.515 − 1,777.840） | 249.675 ms | 3.9% | 0.123% |
| generate 起始 host 装配（prompt+latent+pack+ GPU 未起） | ≈190.6 ms | 3.0% | 0.094% |
| step 0 text-cache 之外 + 阶段间转换 | ≈198.4 ms | 3.1% | 0.098% |

→ **约 79% 的 GPU 空闲集中在 text-cache 的 host 构建段**，其余分散在微间隙与 VAE 主机余量。

## 6. 逐阶段 GPU 占用（Run 2，depth-0 并集裁剪到 signpost 窗口）

| 阶段（signpost 分组） | 区间数 | 窗口合计 | GPU busy | busy% | 解读 |
| --- | ---: | ---: | ---: | ---: | --- |
| prompt_encode | 1 | 8.907 ms | 0.987 ms | 11.08% | CLIP 调用几乎无 GPU |
| projection_pack | 2 | 7.009 ms | 0.000 ms | 0% | q4 上未激活 |
| **text_cache** | 1 | **6,713.909 ms** | **1,639.572 ms** | **24.42%** | **host-bound（见 §5.4）** |
| **eval（mx_eval ×41）** | 41 | **200,077.295 ms** | **194,381.268 ms** | **97.15%** | 设备几乎满载 |
| step（denoise_step enqueue ×40） | 40 | 6,809.160 ms | 1,641.292 ms | 24.10% | 提交/图构建，GPU 只零星忙 |
| block / attention / mlp（host span） | 64 / 64 / 64 | 3.465 / 1.504 / 0.495 ms | 0 | 0% | 亚毫秒 host span，不是 GPU 时间 |
| vae_decode（惰性 stage） | 1 | 0.701 ms | 0 | 0% | 真实工作在 to_image |
| **to_image（VAE GPU 窗口）** | 1 | **2,027.515 ms** | **1,777.840 ms** | **87.686%** | 近 GPU-bound，主机余量约 250 ms |
| final_norm / proj_head | 1 / 1 | 0.015 / 0.007 ms | 0 | 0% | 头部可忽略 |

## 7. 逐 step 分解

### 7.1 40 步是否均匀？——均匀，但有系统性首尾漂移

窗口定义（本报告统一采用）：**step t 入队开始 → step t+1 入队开始**（入队 + 设备 drain）；最后一步止于自身 drain 结束，**不含**其后的 VAE/to-image 尾巴。

| 指标（steps 1–39，n=39） | min | median | mean | max | pstdev | cv |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 窗口时长 | 4,589.134 | 4,929.658 | **4,842.643** | 4,998.812 | 149.353 | **3.08%** |
| 设备 drain（mx.eval） | 4,586.431 | 4,926.932 | **4,839.382** | 4,983.625 | 150.302 | **3.11%** |
| GPU busy | 4,578.171 | 4,913.708 | 4,823.973 | 4,974.724 | 150.327 | 3.12% |
| **GPU busy%** | **99.150** | **99.618** | **99.614** | 99.892 | 0.178 | **0.18%** |
| host enqueue | 0.565 | 1.613 | 1.751 | 7.064(p95) | — | — |

- **步间非常均匀**（窗口 cv 3.1%，GPU busy% cv 0.18%），但存在**单调上升漂移**：
  - first5（steps 1–5）drain 均值 **4,601.983 ms** → last5（steps 35–39）**4,942.786 ms** = **+7.41%**；**三次独立 run 全部复现**：Run 1 **+7.44%**、Run 2 **+7.41%**、Run 3 **+7.24%**（shader 录制下亦然）。
  - 漂移全部落在 **GPU busy 时间**上（busy% 恒定 ≈99.6%）→ 不是提交/调度问题，而是**同一份工作在 GPU 上越跑越慢**（首要假设：GPU 时钟/热，其次：随步数增长的池/布局开销，MLX peak 由 4,666,697,070 → 4,675,250,158 B，+0.18%）。
  - 漂移成本：若 39 步维持 first5 速率，合计 179,283 ms；实测 188,214 ms → **约 +8.9 s/图（4.4% of generate）**。
- step 0：窗口 **11,352.968 ms**（入队 6,722.129 含 text_cache，其内 mx.eval 6,711.466；drain 4,629.919），GPU busy 55.047%。
- 40 步窗口合计 **200,216.065 ms = 98.813% of generate**；其余约 2,405 ms 为起始 host 装配、VAE 尾与转换。

> **易错点（本案例重申 `timeline-method` 解释规则）**：入队 span（中位 1.613 ms，step 0 为 6,722 ms）是**提交**不是步时长；软件轴的 step/layer host span（亚毫秒）若在硬件上是 device-busy，那是**设备进度等待**，不能在它上面做调度优化。

### 7.2 每步 attention vs MLP vs 其他

Python 的 block/attn/mlp span 只有 5.6 ms（图构建），**不能**用来做占比。占比来自"隔离同步分阶段诊断 + 实测 drain 缩放"，两路相互印证：

- 隔离分阶段（同机 reference `breakdown.json`，eager `image_forward`，1024 tokens / 55 text / step 13）：
  - `sum_of_stages` = **158.113544 ms/block**；eager = 151.177084 ms/block；compiled = 154.584875 ms/block。
  - 本 run 实测每 block = 193,365.829 ms ÷ (40×32) = **151.067 ms/block**，与 eager 差 **0.07%**，与 projected 193,507 ms 差 **0.07%**（`projected_vs_transformer_drain_fraction = 1.0007`）→ **诊断与端到端闭合到 0.1% 以内**。
- 按阶段族缩放到实测 transformer drain（193,365.829 ms）：

| 族 | ms/block | share of stages | **ms/step（32 blocks）** | **整图** | share |
| --- | ---: | ---: | ---: | ---: | ---: |
| attention（qkv + qk_norm/rope + concat kv + sdpa + out qmm 等） | 52.0256 | 32.904% | **1,590.624** | **63.625 s** | 32.90% |
| **MLP（gate/proj/out qmm + swiglu）** | **102.8409** | **65.042%** | **3,144.247** | **125.770 s** | **65.04%** |
| other（norm+modulate、residual） | 3.2470 | 2.054% | 99.275 | 3.971 s | 2.05% |
| **合计** | 158.1135 | 100% | **4,834.146** | **193.366 s** | 100% |

- 算子族（阶段口径）：**qmm = 146.007626 ms/block = 92.34% of stages**（→ 4,464 ms/step、178.6 s/图）；sdpa = 6.107083 ms/block = 3.86%（187 ms/step、7.50 s/图）；其余 elementwise/norm/rope/swiglu ≈3.8%。
- **算力天花板**：qmm 实测 **≈3.06 TFLOP/s**，为同机 BF16 4096³ 参考天花板 3.2949664 TFLOP/s 的 **92.85%** → **矩阵乘本身只剩约 7% 理论空间**，tile/group 微调的实际收益预期应按 1–3% 估，不要按天花板估。

### 7.3 每步 attention/MLP/其他 —— 交叉口径提醒

- Run 3 的 Shader Timeline（§10）给出 GPU **kernel 时间**份额：Compute-only 下 **qmm ≈90.9%、attention ≈5.1%、elementwise/norm/rope/copy 合计 ≈4%**，与上表阶段同步口径（qmm 92.3% + sdpa 3.9% + other 3.8%）**分母不同、合计一致**（qmm+attention ≈96%）。Lead 的 1.829 s 短窗（qmm 85.7% / attention 10.0%）为相位差异，方向一致。
- MLP 在阶段口径里是 65%（其中大部分是 gate/proj/out 的 qmm）；kernel 口径不区分"哪个 block 的 MLP"，只按算子名归族——**两口径只能在 qmm+attention 这类族级合计上互证，不能拿 kernel 份额去替代 §7.2 的 attention/MLP 分解**。
- 任何候选的 before/after 必须**在同一 recorder、同一口径**下比较（交付规则）。

## 8. 内存压力（16 GB 统一内存）

| 指标 | Run 1（trace-OFF） | Run 2（trace-ON） | Run 3（shader 录制） |
| --- | ---: | ---: | ---: |
| MLX pool peak（`mx.get_peak_memory`） | 5,809,546,698 B = 5.8095 GB | 5,809,544,906 B = 5.8095 GB | 5,809,546,698 B = 5.8095 GB |
| max RSS（采样） | 4,680,253,440 B = 4.680 GB | 3,912,597,504 B = 3.913 GB | 4,085,907,456 B = 4.086 GB |
| RSS 末值 | 0（采样器末值异常） | 1,250,721,792 B | 1,224,687,616 B |
| swap 前→后 | 738.62 → 738.62 MB（0） | 738.62 → 768.25 MB（**+29.63 MB**） | 974.56 → 1054.00 MB（**+79.44 MB**） |
| RSS 采样数 | 1,870 | 1,921 | 1,922 |
| **per-process `rusage`** | 无 | 无 | **有**：`ru_minflt 534,889`、`ru_majflt 3,607`、`ru_nswap 0`、`utime 4.10 s`、`stime 19.40 s`、`nvcsw 9,266`、`nivcsw 108,689` |

- **MLX pool peak 随步数几乎不变**（steps 1–39：min 4,666,697,070、median 4,675,250,158、max 4,675,250,158 B、**cv 0.088%**；peak vs t Pearson **+0.85** 但绝对增量仅 8.6 MB）→ **去噪阶段没有随步数增长的显存压力**。
- **RSS 随步数下降**（vs t Pearson **−0.70**；step 0 3.62 GB → step 39 0.23 GB）：file-backed/mmap 页可被逐出，**RSS 下降 ≠ 压力减轻的反证**，两者必须同时报。
- 系统级 `vm_stat` 差（Run 2，**全系统口径，非本进程**）：Translation faults 3,735,905、Pageins 1,346,164（≈5.5 GB）、Decompressions 2,636,097、Compressions 2,860,367、Swapouts 2,408。结合 swap 增量（Run 2 **+29.63 MB**、Run 3 **+79.44 MB**）与 Run 3 进程口径 `ru_minflt=534,889`、`ru_majflt=3,607`（确实发生过磁盘后备换入，但量级小）→ **本进程在 16 GB 上有可计量但轻度的换页/压缩活动，未到阻塞量级**；同机 Lead 质量轮 swap +931 MB（A007）说明**任何加 resident 内存的候选（尤其 ANE 常驻）都要先做 headroom 检查**（见 `ane-resident-mlp-gain-needs-unified-memory-headroom` recipe）。
- Peak memory 必须**按 case 报**，不能只当停止阈值（AGENTS.md 引擎设计原则）。

## 9. 软件轴看不到的硬件行为

| 现象 | 实测 | 结论 |
| --- | --- | --- |
| **command buffer 数量与节奏** | generate/request 窗口内 **28,980** 个 CB；相邻 CB 起始间隔 median **6.976 ms**、mean 7.074、max 31.123、p95 14.674；10 ms 桶内最多 **55** 个 CB 起始 | 提交节奏稳定；28,980 CB / 202.6 s ≈ 143 CB/s，GPU 仍 96.8% busy → **提交未成为瓶颈** |
| **CB 尾延迟（depth-0 − depth-1）** | n=136，median **1.256 ms**、mean 7.978、p95 17.329、**max 547.803 ms**、cv 592% | 绝大多数 CB 无显著尾；**个别 CB 有亚秒级尾延迟**（可能是资源等待/串行化点），是软件轴完全看不到的候选嫌疑点，需在候选 timeline 里盯 `tail` 分布 |
| **CPU→GPU 提交时延（`start_latency`）** | n=74,694，median **7.696 ms**、mean 216.278、p95 559.992、max 719.021 | 命令在队列中平均排队 ~0.22 s、p95 ~0.56 s。**在 GPU 96.8% busy 下这是流水线深度而非气泡**（`timeline-method` 规则 2：wait 若 device-busy 就是设备进度等待） |
| **VAE 的 GPU 占用** | to_image 窗口 2,027.515 ms，GPU busy 1,777.840 = **87.686%** | VAE 近 GPU-bound，主机侧只有 ~250 ms 可收；软件轴只看到 host 0.707 ms stage + 2.03 s to_image |
| **kernel 间空隙** | generate 窗口 675 个 ≥1 ms 空隙、合计 5,973 ms；其中约 5,074 ms 属 text-cache host 段、~191 ms 属起始 host 段；**去噪段（steps 1–39）微间隙合计约 728 ms** | 去噪段几乎没有可关的空隙；**别把 text-cache/WindowServer 的空隙算到去噪提交上** |
| **WindowServer 串扰** | 其他进程独占 GPU 2,032.797 ms = 1.003%；起始段 15 ms 级规律空隙为 60 Hz 合成节奏 | 属桌面环境噪声，**不可由本目标代码消除**；twin/contention 门控要记录它 |

## 10. Kernel 级归因（Shader Timeline，Run 3）

Run 3 用 task-local shader-enabled template（`shaderprofiler=true`）录制 240 s，Points of Interest 同时在场；TOC 中 `gpu-counter-info` 显示 **`shader-profiler=1`**；`xctrace exit=0`、`target exit=0`；RGB 与冻结参考一致。

**导出规模**：`metal-shader-profiler-intervals` = **117,207 行**（malformed 0；对照 Run 2 同表为空表 → 开关确已生效，满足 `metal-profiler-enablement-needs-recorded-device-evidence` 的"具名 kernel 行"要求）。Shader Timeline 采样窗 = **149,047.432 ms**（覆盖 bound 录制窗，**不是**整个 40 步请求）。

### 10.1 采样窗内的 kernel 份额

| family | 采样时间 | 份额（全样本） | 份额（仅 Compute，剔除 WindowServer 的 Vertex/Fragment） |
| --- | ---: | ---: | ---: |
| **affine_qmm（量化矩阵乘）** | **126,671.867 ms** | **84.99%** | **≈90.9%** |
| steel_attention（flash attention） | 7,132.441 ms | 4.79% | ≈5.1% |
| elementwise / activation | 2,380.199 ms | 1.60% | ≈1.7% |
| layer_norm / rms_norm | 426.235 ms | 0.29% | ≈0.3% |
| fused qk-norm + rope | 404.754 ms | 0.27% | ≈0.3% |
| copy / transpose | 329.606 ms | 0.22% | ≈0.2% |
| other（含 WindowServer 的 Vertex/Fragment） | 11,702.331 ms | 7.85% | ≈1.4%（其中 Compute 部分） |
| **合计** | **149,047.432 ms** | 100% | — |

- 按 shader 类型：Compute **139,293.348 ms（93.46%）**、Vertex 6,789.320 ms（4.56%）、Fragment 2,964.764 ms（1.99%）→ Vertex/Fragment 均来自 WindowServer 等其他进程。
- 主算子实例：`affine_qmm_t_bfloat16_t_gs_64_b_4_alN_true_batch_0` **124,739.025 ms（83.69%）**，另一 qmm 变体 `(71)` 1,768.321 ms（1.19%）；`steel_attention_bfloat16_bq32_bk16_bd128_bv128_wm4_wn1_mask…` 7,035.585 ms（4.72%）。
- **交叉校验**：kernel 口径（Compute-only：qmm ≈90.9% + attention ≈5.1% + 其余 ≈4%）与 §7.2 阶段同步口径（qmm 92.3% + sdpa 3.9% + other 3.8%）**在 qmm+attention 合计 ≈96% 上一致** ✓。Lead 的 1.829 s 短窗给出 qmm 85.7% / attention 10.0%——短窗相位差异，方向一致。
- **解读边界**：份额 = **GPU-active 时间内的分布**，不能直接换算整图绝对 ms；整图绝对时间以 §7.2 的 stage × 实测 drain 缩放为准（projected/measured = 1.0007）。
- **对清单的影响**：kernel 级证据把 attention 占比从 Lead 短窗的 10% 下修到全窗 **~5%**，故 #6 的现实收益预期**维持 0.75–1.5 s、不扩大**；qmm ≈91% of Compute 进一步坐实 #5 "近天花板、只做 tile 微调"的定位。

## 11. 排序优化点清单（核心交付，供 #164 选实现）

**排序口径**：按"**现实预期整图收益**"降序（不是按上界）；每条给出上界、依据、falsifier、门禁风险，以及交付规则要求的 **before/after timeline 证据规格**。本 PR **未实现**任何候选。

| # | 优化点 | 机制（一句话） | 实测占比 / 绝对时间 | 预期收益（整图）与依据 | falsifier | 门禁风险 | #164 关系 |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| **1** | **step-cache / TeaCache**（`--step-cache-ratio`，上游默认 **off**） | 缓存残差跳过中间 denoise step 的 transformer（首末 10% 必跑），**移除工作** | transformer = 193,366 ms = **95.4% of generate**；40 × 4,834 ms/step | **~46–58 s（23–29%）**；依据：mflux help 亲测口径"0.25 约 1.4×"；按 0.25×38×4,834 ms = 45.9 s 保守折算 | 实际跳过率×步时不成立（图强制 eval）；或收益 < 预测 | **高**：改数值/像素 → 必须过 #167/#169 质量协议 + 配对 AB/BA + 每 case 不回退 | **与 #164 部分重叠/取向不同**（删 GPU 工作 vs 拆双引擎）；合并前须由 owner 裁定质量面不冲突 |
| **2** | **GPU+ANE MLP 分列**（#164 方向；Lead A007） | MLP gate/proj/out 列放 ANE Core ML，与 GPU attention/qmm **重叠执行** | MLP = **3,144 ms/step** = **125,770 ms/图**（65.0%） | 上界参考 Lead A007：generate 202.80 → 140.53 s（**−62.3 s，−30.7%，1.44×**） | **overlap% ≈ 0**（Lead 实测 host 可见 overlap 0.0 s）；ANE MLP wall ≥ GPU MLP 串行和；swap/page fault 吃掉收益 | **高**：质量口径以 #167/#169 最新协议为准——exact-drift 历史 fail，而 [#170](https://github.com/qhy991/EngineTailor/pull/170) 的 `reviewed-tolerance-v1` 下 A007 四例已 **PASS（research admission，非 gate PASS）**；仍须过 gate + 每 case 不回退 + overlap% 实测，16 GB headroom 另查 | **就是 #164 本身**（其 PR [#165](https://github.com/qhy991/EngineTailor/pull/165) 已在跑该方向）——本 ticket 不重复实现，只交付基线 timeline 与"先证 overlap"的硬门槛 |
| **3** | **step 漂移排查与消除** | 同一份 kernel 工作随步数变慢 7.4%（首要假设 GPU 时钟/热，其次池/布局），需先定机制再治 | steps 1–39 首 5 → 末 5 drain **4,602 → 4,943 ms（+7.41%）**；**三次 run 复现** +7.44%/+7.41%/+7.24% | **~8.9 s（4.4%）** 若漂移归零；依据：first5 速率外推 vs 实测差 | 冷却/限频实验后漂移仍在 → 非热；shader 早/晚样本 kernel 时间不变 → 在别处 | 低（先诊断）；若改调度/布局则中 | 无直接关系；**先做无代码诊断**（powermetrics GPU 频率 vs step index） |
| **4** | **text-cache host 批处理/编译** | 32 个 text block 在 Python 逐个构建，GPU 仅 24.4% busy → **~5.07 s 真气泡**；用 `mx.compile` 或批量调用把提交压掉 | text_cache 窗口 6,713.909，busy **1,639.572**，idle **5,074.337 ms** = **2.504% of generate** | **~5.1 s（2.5%）** 上界；实测前提是 host-bound（GPU idle 已量化） | 批处理后 wall 仍 ≈6.7 s → 瓶颈其实是设备工作或 CPU 反量化，非提交 | **低–中**：仅重排同算子 → 数值不变（需 A/A 复核）；改归约顺序则按容差 | 无；且**只影响单请求**，多请求热 cache 会消失 |
| **5** | **qmm tile / group 微调** | affine int4 GEMM 逼近 BF16 参考天花板，只做 tile/分组不改数学 | qmm = 178,560 ms/图（92.3% of stages）；**≈3.06 TFLOP/s = 92.85% ceiling** | 上界 7.1%×178.6 s ≈ **12.7 s**；**现实按 1–3% → 1.8–5.4 s** | counter 实测已达/超参考天花板；tile 搜索增益 <1% | 低（同权重同数学）；累加顺序变则按容差 | #164 GPU 侧可能同做 → 先看其 backlog 避免撞车 |
| **6** | **attention / SDPA kernel** | sdpa 6.107 ms/block（3.86%），带宽/延迟受限而非算力受限 | 187 ms/step、**7,498 ms/图** | 现实 **0.75–1.5 s**（10–20%）；上界 3.75 s（50%） | shader 计数器显示已到带宽 roofline；换 kernel 后 e2e 无变化 | 低（MLX sdpa 同数学）；自写 kernel 中 | 可能与 #164 GPU kernel 工作重叠 |
| **7** | **融合剩余 elementwise/norm** | norm+modulate、residual、swiglu、rope 等非 qmm 部分 | other 族 99 ms/step = **3,971 ms/图（2.1%）**；非 qmm 合计 ≈3.8% | 现实 **~2.0–4.0 s**（MLX 已融合一部分，剩余空间有限） | shader 显示这些已合进邻接 kernel；实测 < 估计 | 中：融合改变运算顺序 → 需 #169 容差 | 可能与 #164 的 kernel 面冲突 |
| **8** | **CB / kernel 间隙收口** | 收紧去噪段提交衔接，缩短 depth-0 包络内的微间隙 | steps 1–39 微间隙合计 **~728 ms**；10 ms 桶 none 仅 0.62% | **~0.7–0.9 s（0.4%）** 上界 | 空隙主要属其他进程（WindowServer 1.0%）→ 我方代码无可收 | 低 | 无 |
| **9** | **VAE/to-image 主机尾** | VAE 近 GPU-bound（87.7%），只收主机侧 ~250 ms 余量 | to_image 2,027.515，busy 1,777.840，idle 249.675 | **≤0.25 s（0.12%）**；更大空间需换 VAE 调度/分辨率策略（另议） | 收主机尾后窗口不变（GPU-bound） | 低（仅提交）；动 VAE 数值则中 | 无 |
| **—** | **减少步数 / 换 scheduler（蒸馏等）** | 线性省步 | 每步 4,834 ms | 线性：每减 1 步 ≈ −4.8 s | — | 高（质量） | **超出本 40 步 harness 契约，需 owner 决策后另立任务；不作为本清单可执行项** |

### 11.1 备注：证据已否掉/不成立的"优化点"

- **`projection_pack`（packed projections）**：mflux `_pack_linears` 对 `QuantizedLinear` 直接返回 `None` → 在 q4 上**结构性不激活**，实测 6.894 ms（Run 1 为 0.5 ms）。除非做 q4-aware packer（那是 #5/#8 的变体），否则**无收益**，不要单列实现。
- **host 图构建 / step 调度优化**：step host enqueue 中位仅 **1.613 ms**，GPU busy% 恒定 99.6% → **已无 host 侧可省**；软件轴的"wait"在硬件上是 device-busy，按解释规则**禁止**在其上做调度优化。
- **CB 数量削减本身**：28,980 CB 在 96.8% busy 下已被流水线掩盖；只有当它伴随**可观测的 kernel 间隙或 CB 尾延迟下降**才算收益（交付规则："读不出 timeline 的收益声明不接收"）。

### 11.2 每个候选必须交付的 before/after 证据（交付规则，写给实现者）

对上表**任何**进入实现的候选，须用**同一个 signpost recorder** 产出 before/after 两条时间线，并在 PR 中给出：

1. `window ms`（generate 窗口与 request 包络两个口径）；
2. 阶段耗时和：`ane_predict`、`ane_wait`、`layer` host、`preprocess+encode`、`vision+head`、GPU busy；
3. **GPU busy %**（depth-0 并集，generate 为主口径）；
4. **two-engine overlap %**（`both` 时间 / window；基线为 N/A，候选必须给实测）；
5. **true bubble %** 与 10 ms 桶 `both/gpu-only/engine-only/none` 计数；
6. **同一 recorder 产出的 PNG**（host 算子条 + ANE 区间 + GPU command buffer/占用条）；
7. **一句话机制**（说明收益从哪段窗口里省出来）。

- cache 类（#1、#4）= **移除工作**：除上述外，还要给出被移除的 phase 时长差与 latency delta。
- #2 这类"加深引擎份额"：按规则 **default 低优先级**，除非 timeline 显示 bubble/gpu-only 有机会；本基线 bubble 仅 3.18% 且 79% 在 text-cache → **ANE 必须是"分担既有工作并重叠"，不是"额外加深"**，且 overlap% 必须非零。

## 12. 基线 timeline（本 PR 的"Before"证据）

- PNG：实验内 `runs/structure-512-trace/timeline.png`（1800×834；host 算子 sub-lane、40 步、layer、eval drain；ANE lane 显式标注"无 ANE span（纯 GPU 路径），非 ANE 空闲"；GPU lane = CB 起始/10 ms 直方图 + system/target/other 三条 depth-0 占用条）。
- 生成命令见 §14；SHA-256 见 §16。
- 本 PR 无"After"：未实现候选。**后续每个候选 PR 必须把本 PNG 作为 before、同 recorder 的候选 PNG 作为 after 贴在 PR 正文**（同场景/视口/主题/状态）。

## 13. 局限与风险

1. **单请求样本**（+ 一次 trace-OFF 复核、一次 shader 复核）：结论是"机制 + 量级"，不是统计分布；漂移与每步时长已跨**三次 run** 复现（drain 均值 4,812 / 4,839 / 4,816 ms）。
2. **Shader 采样口径 ≠ 阶段同步口径**：kernel 份额只在 GPU-active 时间内归一；两口径只在合计上可比。
3. **`device_ceiling` 为参考机同机 BF16 4096³**，与 affine-int4 / M=1024 的实际 shape 不完全同构 → 天花板份额是**方向性上界**，候选必须以 counter 实测复核。
4. **内存压力部分指标为系统级**（`vm_stat` 全系统差）；Run 3 的 per-process `rusage`（`ru_minflt/ru_majflt`）用于补进程口径，仍不等于设备内存压力。
5. **桌面共存噪声**（WindowServer 1.0% GPU 独占、twin/其他进程）：twin/contention 门控必须在候选测量中记录。
6. **质量门禁优先**（#169 > 性能结论）：任何改数值的候选在 gate 通过前**不得**宣称收益。对 #2：[#170](https://github.com/qhy991/EngineTailor/pull/170) 的 `reviewed-tolerance-v1` 已让 A007 四例在 M4 上 PASS（research admission，#165 正文），但 PR 未合入、gate 未出 → **#167/#169 的最终口径与 gate 仍是 #2 的前置**；exact-drift 历史 fail 不应再被引用为当前结论。
7. **本分析不使用 Core AI 仪器**（禁令）；ANE 结论限于"未被选中"，不做 ANE 微架构推断。
8. PR 图片限制：实验 `runs/` 按约定 gitignore（只留本地原始数据），PNG 与 JSON 摘要为本地证据，结论数字已内联于本 RESULT，证据以本地路径 + SHA-256 引用（`docs/ARCHIVE.md` 口径，链接在归档主机/快照包上解析，不在 GitHub 上）。

## 14. 复现

```bash
W=/path/to/timeline-profile-analysis-9d80632e5b42
D=$W/experiments/qwen-image21-timeline-m4-20261105
PY=/tmp/qwenane313/bin/python      # 含 PIL；与 Lead 同环境
SNAP=$HOME/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d

# 双轴（Run 2 形态）：锁 + measure + xctrace(Metal System Trace + Points of Interest)
(cd $W && $PY -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  bash $D/run_hardware.sh $PY $D $SNAP $D/runs/structure-512-trace)

# 分析链（7 步）：validate → analyze_sw → parse_signposts → export_gpu → [shader] → crosscheck → render
PYTHON=$PY bash $D/scripts/analyze_all.sh $D/runs/structure-512-trace \
  /path/to/qwen-image21-q4-ane-m4-flame-20261017/reference/breakdown.json

# Shader 版（Run 3 形态）
(cd $W && $PY -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  bash $D/run_shader.sh $PY $D $SNAP $D/runs/shader-512)

# 会话纪律
rm -f $(getconf DARWIN_USER_TEMP_DIR)/instruments*.ktrace   # 录制结束后（保存完成再删）
# 用完删 hw.trace/.trace；导出 XML/JSON 摘要保留
```

## 15. 使用的 skills / recipes / 知识库

- **skills**：`timeline-method`（`~/.claude/skills/timeline-method`，c3ef4e4，§2.2/§3/§8/§11/§14/§15）、`metal-profile-report`（含 `bind_shader_timeline_template.py`）、`.claude/skills/apple-ane`（L4/L5/L49/L50：`mx.async_eval` 后再阻塞 predict、逐层同步代价、`all_on_neural_engine` placement 检查）、`enginetailor-profiling`、`enginetailor-engine-design`、`enginetailor-measurement-design`、`enginetailor-acceptance`。
- **recipes（本目标已核对）**：
  - `m4-blocking-ane-predict-yields-no-gpu-concurrency`（ANTI）：M4/MLX 0.32.3 上阻塞 `CompiledMLModel.predict` 时 GPU mixer **不退休**，逐单元 ~1.9× 的 ANE MLP 速度在无并发时 = 串行和 → **直接约束 #2：必须先证 overlap，不能拿逐层表外推**。
  - `ane-resident-mlp-gain-needs-unified-memory-headroom`（CONDITIONAL）：ANE 常驻程序 0.91–2.94 GB，在 16 GiB 上会 swap → 约束 #2/#5 的 headroom 检查。
  - `metal-profiler-enablement-needs-recorded-device-evidence`（CONDITIONAL）：Enabled 但 0 timed 行 ≠ 零成本 → 本报告 shader 空表已按此修正（§10）。
  - `mlx-lazy-node-construction-is-not-submission`、`mlx-explicit-state-compile-boundaries`（CONDITIONAL）：区分建图/提交/求值，支撑 §7.1 与 #4。
  - `macos-compressor-first-touch-voids-cross-process-ttft`（CONDITIONAL）：跨进程 compressor 首触代价 → twin/contention 门控与 §8 口径。
  - `mlx-row-pruning-shape-fidelity`（CONDITIONAL）：代数未用行裁剪改 shape、整图 exact RGB 失败 → q4 packer/行裁剪类改动必须走容差协议。
  - `causal-axis-context-kv-cache-denoise`（WIN，B200/Oasis，**异机异 workload**）：denoise 循环的冗余重算可被缓存移除，作为 #1 的**机制类比**引用，**不作收益外推**。
- **知识库查询（本机安装的 retrieval 库）**：`engine-optimization-recipes` / metal-kernelwiki 按需检索；命中结论均在本目标重新验证后才引用。

## 16. 证据索引（本地路径 + SHA-256）

> 按 `docs/ARCHIVE.md`：结论引用证据的本地路径与 SHA-256；原始 trace/导出**不进 git**，在归档主机或快照包上解析。

| 证据 | 本地路径（相对实验目录） | SHA-256 | 字节 |
| --- | --- | --- | ---: |
| Chrome trace（Run 2） | `runs/structure-512-trace/trace.json` | `ed6992b0b55b13528bcc2a0ef06efde6b53d5277b0b68700faa3c467c0ca7e45` | 34,531 |
| receipt（Run 2） | `runs/structure-512-trace/receipt.json` | `e1657345b0fff517a7071c09226aec758512fe8f3e70cd39c57ba517b0f15448` | 119,551 |
| 软件分析 | `runs/structure-512-trace/sw.json` | `66385aeca396511248f7a12fb03203db17cdb01858775c84e577b25d2fe0ae3b` | 14,041 |
| signpost 解析 | `runs/structure-512-trace/signposts.json` | `c17b63c61305e02a2d6f139f27a07bb4d8427d8699ad7725f5310ec947c9a136` | 80,455 |
| GPU 解析 | `runs/structure-512-trace/gpu.json` | `0fc08134026b5fbb32efc6ea5763ecc34cd532bbb02bb3fe775405908c542a67` | 50,216,888 |
| 双轴交叉校验 | `runs/structure-512-trace/crosscheck.json` | `681cbedbb4f5d01d2b7cb9dd8bc418a18e5cd58ce52cc103c0609f68ee6d738f` | 134,455 |
| timeline PNG | `runs/structure-512-trace/timeline.png` | `d20d1e44773fffae37a634780dbb7b267643c2fd7aa2b381a589065d4a9cdd32` | 56,830 |
| GPU 导出 XML | `runs/structure-512-trace/gpu.xml` | `dfbfa6803e8c3e0c550e48cc897e0a2bfe5a9e284a28f700d9ce7130a65dddef` | 114,056,392 |
| signpost 导出 XML | `runs/structure-512-trace/signposts.xml` | `c708bda5805c9fb319439d2b02033b8c82b4552f2336eeb7420f4e04c946af6` | 207,879 |
| 录制外层日志（exit 码/锁） | `runs/structure-512-trace.outer.log` | `d3adb28e379593117a51c2d7df00d3819197228d515f0872fc43331608193d33` | 656 |
| xctrace record 日志 | `runs/structure-512-trace/xctrace.log` | `9f4a68ec4334d194e9d459535727e503d8f7b5ca984b2e644b0d0868751cba0c` | 294 |
| trace-OFF 基线 receipt | `runs/latency-512-1/receipt.json` | `30f431a2ace3546a86dc56c2abf49fe51431a1432af2878a724324cb6fbfbc43` | 99,903 |
| Run 3 receipt（rusage/shader） | `runs/shader-512/receipt.json` | `23583104db5f962066d4385ab790eeca1efb8994ca86f7bcd04c718d0587db85` | 120,224 |
| Run 3 shader 导出（117,207 行） | `runs/shader-512/shader-intervals.xml` | `9e69911706340c7e723464c44325fa4ece96911e0e6912e3c4918d573557e119` | 58,753,047 |
| Run 3 signpost 导出（566 行，clean） | `runs/shader-512/signposts.xml` | `855e671c9bb3ba1f9bce5d8fb79d0e6309238e431236cd14e639e92780e22ede` | 207,879 |
| Run 3 shader 分析 | `runs/shader-512/shaders.json` | `9a892a16cc2258337fce4a97f8722eca23b4116e1879d799cb5624d1fdb38111` | 54,999 |
| Run 3 GPU 导出 | `runs/shader-512/gpu.xml` | `d3dce89bb0946472937629cb008af50db841169bc927f1ceb8ec201eb627dc8b` | 111,076,222 |
| Run 3 录制外层日志 | `runs/shader-512.outer.log` | `1ff220bcecc1be371ccc71f57a902070fa922e2473dbdd96b51cb719253b9657` | 223 |

- RGB 冻结参考（跨 Run 1/2 一致）：`dc5154007255f58eb7670fb7ec42068c5c2dcfbe10f61e3d3cdccd23c3d28487`；Run 1 `image_sha256`（PNG 文件）`1c0b16a956608deefdfb3fd31c07be46147d237750f1525f7299212dce1b4600`（与 Lead PNG 字节不同、RGB 相同——PNG 编码元数据差异）。
- 测量装置（随本 PR 提交、可复现）：`experiments/qwen-image21-timeline-m4-20261105/`（`measure.py`、`signpost_shim.c`、`timeline_signpost.py`、`validate_trace.py`、`analyze_sw.py`、`parse_signposts.py`、`export_gpu.py`、`analyze_shader.py`、`crosscheck.py`、`render_timeline.py`、`run_hardware.sh`、`run_shader.sh`、`scripts/analyze_all.sh`、`.gitignore`）。
