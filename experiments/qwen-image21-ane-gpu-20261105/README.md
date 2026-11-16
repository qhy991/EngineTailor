# Qwen-Image-2.1 / M4: ANE+GPU 异构协同与 timeline 逐算子分析

状态：**研究证据，不是 gate 资格，也不是可合并的默认 engine**。本目录只新增一个独立诊断
harness、一个已存在的 ANE block frontier（A007），以及测量/剖面结果；没有修改
`enginetailor/models/qwen_image21/engine.py` 的默认路径。目标 `gate.py` 尚未资格化
C011，也没有资格化本候选。

执行环境：DSH worker 跑在 MacBook Air M2（`Mac14,2`, 16 GB）；所有模型测量在 ticket
指定的 M4 主机上通过 SSH 执行：Mac mini M4（`Mac16,10`, 16 GB, macOS 27.0.1,
Xcode 27.0）。两次 stock 运行都复现了冻结参考图，说明测量主机、权重和 harness 一致。

## 1. 结论（先看这里）

| 项 | stock | ANE+GPU A007 | 变化 |
|---|---:|---:|---:|
| 完整 fresh-process（imports→save） | 205.58 s | **183.89 s** | **-10.55% (1.118x)** |
| `generate_image`（含 encode/40 步/VAE） | 202.80 s | **140.53 s** | **-30.71% (1.443x)** |
| ANE 安装/加载（32 个程序） | 0 | 40.68 s（热 package 缓存） | 冷编译 92.12 s |
| MLX peak | 5.810 GB | 6.046 GB | +4.06% |
| 进程 max RSS | 4.290 GB | 2.334 GB | -45.6% |
| swap（本次运行前后） | 376.56→376.56 MB | 1077.31→2008.81 MB | **+931.5 MB** |
| 质量 | 冻结参考逐像素一致 | PSNR **49.5955 dB**，43.3% 像素变化 | **exact 策略不接受** |

- **timeline 先做完了，瓶颈明确**：512×512 一次请求的 202.8 s 生成里，40 个
  `mx.eval` drain 占 199.29 s（97.6%），host enqueue 只占 6.31 s（3.1%）；GPU 没有
  可用的空闲窗口（10.78 s 硬件窗口 busy 10.72 s，idle 0.066 s）。所以收益不能来自
  “填 GPU idle”，只能来自把部分计算搬到 ANE 并与 GPU 计算重叠。
- **逐算子**：GPU shader 采样里 `affine_qmm` 占 85.7%，`steel_attention` 占 10.0%，
  其余 elementwise/norm/copy 约 4%。MLP 的 3 个 qmm 占全部 qmm 的约 69%（引用同一
  target 之前的同步 stage breakdown）。ANE 方案只切 MLP 列和 value heads，attention
  留在 GPU。
- **方案有效但受限**：用已编译的 ANE 程序缓存时，整图 fresh-process 从 205.58 s 降到
  183.89 s（-10.55%）；生成段从 202.80 s 降到 140.53 s（-30.71%）。但首次冷编译
  92.12 s，首次完整进程估算约 235 s，反而更慢；当前 ANE 实现没有达到 gate 要求的
  数值策略（PSNR 49.6 dB，像素已变），swap 也涨了 931 MB。**不能宣称已优化交付。**
- 下一步最小实验（按优先级）：(1) 用 `.mlmodelc` 预编译缓存替掉 `.mlpackage`
  40.68 s 的重复编译/加载；(2) 把 block L 的 ANE predict 与 block L+1 的 GPU
  attention 流水化，当前软件 timeline 看不到 host 可见重叠（每 block 约 39 ms ANE
  + 58 ms GPU）；(3) 空机 AB/BA + swap guard + 单独评审的图像 tolerance 协议。

## 2. 协议与可复现性

固定 workload：`composition-en-512x512`，seed 42，40 linear steps，guidance 1.0，
`low_ram=True`，一张图一个全新进程；完整进程 wall 包含 imports、权重访问、prompt
encode、编译、40 步 denoise、VAE、保存和退出。模型
`JoyFusionAI/Qwen-Image-2.1-MLX-4bit` revision
`c78c0880dfa969d42a406e6abfadc2375bfa118d`；runtime mflux
`f0bf9cf0506a2ae15115af1c72e3dc0093e41597`（0.22.0），MLX 0.32.3。

权重快照：HF cache 的 `snapshots/<rev>/` 符号链接缺失（component 目录为空）。本实验
没有改 cache，而是从 `trees/<rev>.json` + `blobs/` 在 `/tmp/qwenimg-snapshot/` 重建了
20 个文件的符号链接快照（总 20,479,441,512 B，逐文件大小核对通过）。stock 输出与
`targets/.../fc25/reference/512x512.png` **逐像素一致**（`equal: true`），因此该快照
和 harness 是可信的。cache 本身仍待 Lead 修复。

所有模型/GPU 命令都经过 `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`
（以及 `/tmp/enginetailor-metal.lock`）。测量期间主机不是严格空机：Lead 的 T7 备份
rsync、qwen3 lane 和 monitor 进程都在跑；stock 运行仍复现了冻结图和 5.809 GB 的
历史峰值，但 ANE 运行的 swap 增长必须视为受此影响。

## 3. Timeline：先把 200 s 花在哪里说清楚

### 3.1 软件轴（一次 stock 请求，`evidence/stock-trace.json`）

41 个 `mx.eval` span：合计 **199.29 s**，中位 4.807 s，最大 6.185 s（第 0 步，懒加载
权重）。40 个 transformer step 的 host span：合计 **6.31 s**，中位 0.88 ms。阶段 host
span：`model-load` 1.690 s、`latent-create` 0.014 s、`prompt-encode` 0.0075 s、
`vae-decode` 0.0044 s、`to-image` 1.846 s、`save` 0.060 s。`generate_image` 总
201.79 s。

结论：host enqueue 只占 3.1%，GPU drain 占 97.6%；**launch/host 不是瓶颈**，GPU 计算
是临界路径。`mx.eval` span 是 host 等待，不是 kernel 执行时间；真正的逐算子归因见 3.3。

### 3.2 硬件轴（xctrace Metal System Trace，10 s attach 窗口）

`runs/stock-512-trace/hw.trace`（另一份 `hw-shader.trace` 是带 Shader Timeline 的
绑定模板）。`metal-gpu-intervals` 解析（`gpu.xml`）：22,049 个 active row、2,556 个
合并区间；观测窗 10.783 s，busy **10.717 s**，idle **0.066 s（0.6%）**；>1 ms 的
gap 7 个，总计 37.2 ms，最大 10.6 ms。目标进程的 compute row 标签包含
`(python (10867))`；Vertex/Fragment 大量 row 来自系统/桌面进程。

结论：GPU 在窗口内基本满负荷，**没有可观的 idle 可以“捡”**。ANE 方案必须是计算拆分/
重叠，而不是填洞。

### 3.3 逐算子（Shader Timeline，`runs/stock-512-trace/shader-profiled.xml`）

用 `bind_shader_timeline_template.py` 写了一个 task-local 模板（`shaderprofiler=true`，
当前 `AGXAccelerator` registry id），对同一个 trace run attach 10 s。目标 pid 10867
有 657 行 named shader，sample duration 合计 1.829 s：

| shader | 采样时间 | share | samples |
|---|---:|---:|---:|
| `affine_qmm_t_bfloat16_t_gs_64_b_4_alN_true` | 1.568 s | **85.7%** | 317 |
| `steel_attention_bfloat16_...bq32_bk16_bd128...` | 0.182 s | 10.0% | 37 |
| SiLU/gate elementwise（`CV2ISigmoid...`） | 0.019 s | 1.1% | 33 |
| `vvn_Multiply` | 0.015 s | 0.8% | 63 |
| weak residual/multiply | 0.014 s | 0.8% | 56 |
| `layer_norm` | 0.011 s | 0.6% | 68 |
| fused Q/K norm+RoPE | 0.009 s | 0.5% | 34 |
| copies / tanh / qmv / 其他 | <0.01 s | <1% | — |

采样时长是 Shader Timeline 的 sample duration，不能直接当 wall 或“可回收时间”；这里
只用它排序。`affine_qmm` 名字把 7 个量化投影混在一起；同一 target 之前的同步 stage
breakdown（T=1024，单 block，native eager）给出 qkv 33.42 ms、out 11.21 ms、gate 33.86
ms、proj 33.44 ms、mlp.out 34.09 ms，MLP 三段合计约 101.4/146.0 ms = **69.4%** 的
qmm，attention 投影约 30.6%。这解释了为什么 ANE 只切 MLP 列和 value heads。

### 3.4 ANE 侧 timeline（`evidence/ane-warm-trace.json`）

40 step 合计 136.56 s，中位 3.091 s；1,280 个 ANE predict span 合计 **52.79 s**，中位
39.02 ms；1,321 个 host `mx.eval` span 合计 79.01 s，中位 53.88 ms。ANE predict 与
host 可见 GPU eval 的区间交集为 **0.0 s**；每 block 约 96.6 ms ≈ 39 ms + 58 ms。
第 0 步 15.77 s（编译/首次 trace），第 1、39 步 3.06/3.12 s。

边界说明：`mx.async_eval` 提交的 GPU MLP 没有一个单独的 host `mx.eval` span，它的
执行被折进 block 末尾的 drain；因此“0.0 s 重叠”只说明 **host 可见的等待是串行的**，
不能单独证明 GPU MLP 没有在 ANE predict 期间执行。可以确认的是：当前实现的
per-block wall 基本等于 ANE + GPU host 等待之和，没有看到明显的 host 侧重叠；要判定
GPU 真实 idle/overlap 需要 ANE arm 的 hardware trace（下一步）。

## 4. ANE+GPU 方案与实现

采用 **A007**（此前 Qwen-Image ANE campaign 的 frontier，SHA
`f9042313095c82eb84059857a1944bee7e61eebe61792a1fb92d096d0dfe0300`）：

- 每 block 把 MLP 的 `_ANE_COLS=6656 / 12288`（54.2%）列搬到 ANE，一个 fused program
  做 gate/proj/swish/out（out 的 K 用 2560 int8 + 4096 FP16 两段），其余 5632 列留在
  GPU；16/32 个 value heads 也放 ANE（2 FP16 + 14 LUT8），GPU 跑 attention 和其余
  value heads。attention 本身留在 GPU。
- 输入用 GPU transpose 到 ANE conv 布局 `[1,C,1,T]`；每个 block 一个 program，`_TILE=1152`，
  512×512 的 T=1024 与 1024×576 的 T=2304 都 pad 到这个 tile（所以只需一套程序）。
- ANE predict 走 worker thread（`ane.Async`）；GPU MLP 用 `mx.async_eval` 提交；block
  末尾的 compiled `finish` 汇合两路输出。
- 上游 `Qwen21Transformer.__call__` 默认把整个 `_image_forward` 包在 `mx.compile` 里。
  A007 的 `run` 内含 `mx.async_eval`/Core ML 调用，无法被外层 trace。本 harness 在
  `create()` 之后把 `mx.compile` 临时替换为 identity，关闭**外层整步编译**，保留
  frontier 自己的 `@mx.compile` 段（A007 的 `COMPILE=False` 约定）。冷跑第一次失败
  就是这条：`ValueError: [async_eval] Not allowed inside a graph transformation.`

`measure.py` 是独立的 fresh-process 诊断 harness（不是 collector/gate）。`--arm stock`
走 upstream；`--arm ane` 在 32 个 block 上安装 frontier。`ane.py` 的
`ANE_SHARED_CACHE=<dir>` 打开“预编译程序缓存”实验；默认仍是 per-process 冷路径。

## 5. 测量结果

### 5.1 stock（两次，`evidence/stock-512-receipt.json`、`stock-512-trace-receipt.json`）

| run | process | generate | MLX peak | max RSS | swap | 图像 |
|---|---:|---:|---:|---:|---:|---|
| stock-1（trace off） | 205.5768 s | 202.7990 s | 5.8095 GB | 4.2905 GB | 376.56→376.56 MB | RGB `dc5154...` |
| stock-2（trace on） | 204.5183 s | 201.7894 s | 5.8095 GB | 4.4543 GB | 376.56→1189.31 MB | RGB `dc5154...` |

stock-1 与 `fc25/reference/512x512.png` 解码 RGB **逐像素一致**。stock-2 的 swap 增长来自
两次 xctrace capture（capture finalization 会推高 swap），不是 baseline 行为。

### 5.2 ANE（冷/热程序缓存）

| run | install | generate | process | MLX peak | max RSS | swap | 结果 |
|---|---:|---:|---:|---:|---:|---:|---|
| ane cold | **92.1207 s**（32 compiles） | 未跑 | 104.28 s | — | — | — | 第 0 步 `async_eval` 失败（已修复） |
| ane warm | **40.6795 s**（32 cache hits） | 140.5272 s | **183.8942 s** | 6.0456 GB | 2.3339 GB | 1077.31→2008.81 MB | 图像 RGB `146f331d...` |

- 质量：相对 stock，PSNR **49.59551137722588 dB**，`equal=false`，`changed_fraction=0.43284`，
  `max_abs=35`，`mean_abs=0.3006`。该 RGB 与之前 A007 transfer 的
  `image_sha256=146f331d...` 完全一致，等于复现了 A007（此前相对 native 49.5955 dB）。
- 热缓存下安装仍需 40.68 s：`ane.py` 缓存的是 `.mlpackage`，`MLModel(package)` 会重新
  编译。这正是下一步 `.mlmodelc` 实验的对象；**不要**把 40.68 s 当作“预编译后仍要付”
  的结论。
- 冷首次完整进程 = 92.12（install）+ 140.53（generate）+ ~2.45（import+load）≈ **235 s**，
  比 stock 205.58 s 慢约 14%；这是估算，不是一次成功的 measured process（冷跑在
  generation 前失败）。
- 资源：MLX peak +4.06%；swap +931.5 MB（host 当时有其他 lane/备份，且 stock trace
  已把 swap 推到 1.19 GB；此前 A007 在空机 transfer 上 swap 1066→1001 MB）。16 GB
  上这是实质风险，必须空机复测。

## 6. 质量与 admission 判定

target 的初始策略是 `exact-no-drift-v1`：只接受 unchanged tensors/pixels。ANE 的 FP16
算术改变了像素（PSNR 49.6 dB），**按现行策略不合格**。这不是“没测质量”，而是测到了
变化并明确拒绝。要接受它，需要单独评审的图像 tolerance/语义协议（且仍要过 task-quality
defects 的独立记录），不能由 worker 自定阈值。A001（此前同 target 的 0.328 MLP 列
FP16 方案）生成段 153.3 s、PSNR 52.78 dB、无 swap 增长，是更保守的第二方案；本报告
没有重新实现/复测 A001。

## 7. 阻塞点与下一轮最小实验

1. **冷安装/编译**：32 个程序冷编译 92.1 s，`.mlpackage` 热加载仍 40.7 s。最小实验：
   用 `MLModel.get_compiled_model_path()` 保存 `.mlmodelc`，下一次 fresh process 直接
   `MLModel(.mlmodelc)`，测 install 和完整 process；若 load <5 s，整图可到 ~145 s。
2. **重叠**：当前 per-block wall ≈ ANE 39 ms + GPU 58 ms；软件 timeline 看不到 host 侧
   重叠。最小实验：把 block L 的 ANE predict 与 block L+1 的 GPU attention/prefix 做
   双缓冲流水（先 `mx.async_eval` 下一 block 的 GPU 段，再 `job.result()` 当前 ANE），
   并给 ANE arm 做一次 hardware trace 量化 GPU idle。
3. **资源/稳定性**：空机 + swap guard 的 AB/BA 配对；当前只有 2 个 stock 样本和 1 个
   ANE 热样本，不能给出稳定 gain 或 p 值。
4. **质量协议**：exact 策略拒绝；需要 owner 评审的 image tolerance/语义 gate。没有
   这一步，速度数字不能进入交付。

## 8. 原始证据路径（M4 mini）

主机：`haiyan-mac-mini`（Mac16,10, M4, 16 GB）。目录：
`/Users/haiyan-mini/Agent4Kernel/EngineTailor/experiments/qwen-image21-ane-gpu-20261105/`

- `runs/stock-512-1/{receipt.json,rgb.npy,image.png}`
- `runs/stock-512-trace/{trace.json,receipt.json,hw.trace,hw-shader.trace,gpu.xml,shader-profiled.xml,toc.xml,toc-shader.xml}`
- `runs/ane-512-1/receipt.json`（冷跑失败记录）
- `runs/ane-512-warm/{receipt.json,trace.json,rgb.npy,image.png}`
- `ane-cache-shared/`（32 个 `.mlpackage`，2.9 GB；不入 Git）
- `/tmp/qwenimg-snapshot/c78c...`（重建的权重符号链接快照；不入 Git）
- `/tmp/bound.tracetemplate`（task-local Shader Timeline 模板）

本目录 `evidence/` 复制了小体积证据：4 个 receipt、2 个软件 trace JSON、2 张 PNG。
180 MB 级 `.trace` bundle 留在 M4 主机上。

## 9. 使用过的 skill / 参考

- `.claude/skills/apple-ane`（L16–L19：Qwen-Image ANE GEMM/MLP split、GPU transpose、
  scale；L17 M4 ANE 约 2x GPU；L18 输入尺度；L22 4 GB 程序驻留）。
- `.agents/skills/metal-profile-report`（Metal System Trace、Shader Timeline 绑定模板、
  xctrace export/XML ref 解析、GPU union/gap 口径）。
- `.agents/skills/enginetailor-profiling`、`enginetailor-engine-design`、
  `docs/PHILOSOPHY.md`、target README 与 `fc25` 协议。
- 之前 Qwen-Image ANE campaign：`qwen-image21-q4-ane-m4-flame-20261017` 的 A007
  source、TRANSFER-004 和 `reference/breakdown.json`。

本报告区分 measured（有 receipt）、inferred（例如冷首次 ~235 s 的估算；GPU MLP 是否
真的与 ANE 重叠）和 unknown（空机稳定性、`.mlmodelc` load、正式 tolerance）。
