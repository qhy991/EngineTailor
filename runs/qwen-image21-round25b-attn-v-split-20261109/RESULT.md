# Round 25b — attention → ANE（owner 批准继续）：`to_v` 收缩轴切分 A/B → NOT-WORTH（e2e +1.1% 同噪声内变慢；parity 36.76 dB FAIL）；机制 = 重叠达成但 host 串行 Engine 时间吃掉 GPU 回收

Issue: https://github.com/qhy991/EngineTailor/issues/242（owner 2026-11-09T09:00Z 批准继续，协议 = 先方案、单一 projection A/B、parity 门、swap 红线、双轴 timeline）
Target：`qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`（Qwen-Image 2.1 / MLX affine q4 / Mac mini M4 16 GB）
Engine：apxinf-metal `8c9c3724`（base）+ `agent/attn-v-split-open-cake` @ `83fe82e1`（candidate；diff 见 `experiments/qwen-image21-round25b-attn-v-split-20261109/attn_v_split.diff`）
快照：`c78c0880dfa969d42a406e6abfadc2375bfa118d`（JoyFusionAI/Qwen-Image-2.1-MLX-4bit）

**判定：NOT-WORTH（首子项证伪 → 按 owner 规则记录机制并停止该方向，不再连续试错）。** 速度与质量双门都不过：e2e 同一二进制 ABBA 均值 candidate 94.24 s vs control 93.14 s（**+1.2% 变慢**，KEEP 门要求 median ≥2% 改善）；parity 对 control **PSNR 36.76 dB、mean|Δ| 1.57/255、max 154、0.35% 像素 Δ≥32**（本目标严格门 PSNR ≥40 / mean ≤0.5 / Δ≥32 全零 → FAIL）。回滚验证通过：share-off 两臂与未改基线二进制 **byte-identical**（a1≡base1、a2≡base2、base1≡base2）。

## 1. 方案（owner 协议第 1 步，全文在 apxinf-metal PR #70）

四个投影里唯一**可相加**（两份额求和，与 shipped MLP 切分同形）且**未测**的切分 = q/k/v 的**收缩轴**切分（owner 设计评论的 option B，实现线当时跳过未测）。`to_out` 收缩切已测（Phase A +8.6% STOP）；q/k 的收缩切同步点在 norm/RoPE 之前且分解成本高；**选 `to_v` 为首项**：v 无 norm/RoPE，分解最简，且 feed 可排在 GPU 的 q/k 之后——这是与 Phase A「没东西可藏」的结构差异。softmax/KV 边界：ANE 程序止于 `to_v` 的部分积，softmax·AV 与后续全部留 GPU。ANE 侧形状 = 每块一个 FP16 1×1 conv（输入 `x fp16[1,2048,1,1152]` → 输出 `[1,4096,1,1152]`），独立 manifest（A47：键含 v_cols），50% 份额驻留 +0.54 GB（设计预估，实测安装 6.6 s 冷 / 1.9 s 热）。**编译可行性实测**：`v_programs=32 source=compile`。

parity 门映射（owner 的 42/42、max|Δp| ≤ 0.035 是 Clef 文本线口径，本图像目标无该套件）：本目标的等价门 = share-off byte-identical + share-on PSNR ≥40 dB / mean|Δ| ≤0.5/255 / Δ≥32 全零（round-25 建立）。此映射已在 PR #70 标注待 owner 确认。

## 2. 测量（owner 协议第 2/4 步）

同一二进制、fresh process、双 Metal 锁单窗、ABBA 反序、swap 门（8 GB 红线全程远低于；每臂 vm_stat swapouts 入账）。512² composition-en seed 42、40 步、step-cache 0.25。首个窗口（17:44）被并发 MiniCPM-244 线污染（swap 5.5 GB、步耗时翻倍）已作废；本文全部为 18:20–18:34 干净窗（锁内、swap ~1 GB）。

| arm | 二进制 | V_COLS | generate | per_call | 步中位 | swapouts Δ |
|---|---|---:|---:|---:|---:|---:|
| a1 | cand | 0 | 93.78 | 91.00 | 3027.8 | 65180 |
| b1 | cand | 2048 | 95.00 | 70.87* | 2978.3 | 92612 |
| base1 | base | — | 92.66 | 89.88 | 3020.7 | 33788 |
| b2 | cand | 2048 | 93.48 | 69.26* | 2990.9 | 70728 |
| a2 | cand | 0 | 92.49 | 90.57 | 3020.3 | 27164 |
| base2 | base | — | 91.89 | 90.05 | 3021.5 | 24036 |

（* `per_call` 打印值不含 attn_wait/attn_predict，见 §3 的完整腿。）

- **e2e（generate）**：同一二进制 ABBA 均值 candidate (95.00+93.48)/2 = **94.24** vs control (93.78+92.49)/2 = **93.14** → **+1.1 s（+1.2%，变慢）**；最干净的暖缓存配对 b2 vs a2 = +0.99 s（+1.1%）。对照 base 二进制（92.66/91.89）同类结论。
- **步中位（denoise）**：candidate 2978–2991 vs control 3020–3028 → **−1.1% ~ −1.4%（candidate 更快，但 <2% 门）**。
- **e2e 与步中位相反**：candidate 在步外多付 ~1.9 s（第二程序的 install/载入：b2 install 1.943 s 64 hits vs a2 1.415 s 32 hits，b1 冷编译 6.6 s）+ 每块第二 predict 的 host 串行成本。
- a1 的 install 20.29 s 是冷窗首次读盘的页入（a2 同缓存只 1.4 s），b1 的 95.00 含编译 CPU 搅动——两臂同向 ±1 s 内，结论不变。
- swapouts：candidate 比 control 多 ~2-6 万页/臂（92712 vs 65180 等），量级与本机基线搅动同类（round-25 Phase C 对照臂 50740），无换页级失真；resident 程序 2.94→3.47 GB。

## 3. 机制（完整腿，960 calls）

| 腿 | a1（关） | b1（开） | b2（开） |
|---|---:|---:|---:|
| `wait`（GPU MLP 份额+feed 前的阻塞） | 61.199 | 39.689 | 39.303 |
| `attn_wait`（v feed 的阻塞） | 0 | 11.055 | 12.308 |
| `predict`（MLP 程序） | 25.586 | 27.679 | 26.547 |
| `attn_predict`（v 程序） | 0 | 5.370 | 4.982 |
| `convert` | 0.573 | 0.664 | 0.640 |
| **块记账合计** | **87.36** | **84.46** | **83.78** |

- **GPU 阻塞腿（wait+attn_wait）61.2 → 50.7/51.6 s（−9.5~−10.5 s）**：`to_v` 的 feed 排在 GPU 的 q/k 之后提交，ANE predict 藏进 GPU 并发工作里——Phase A 缺的重叠**这次成立**。
- **Engine 腿（predict+attn_predict）25.6 → 33.0/31.5 s（+5.9~+7.5 s）**；`attn_wait` 的 11–12 s 大头是 9.4 MB/次的回传下载（与份额无关，Phase A 同款传输受限）。
- **块记账 −2.9~−3.6 s（−3.3~−4.1%），但墙钟没跟**：步中位只 −1.1%，e2e 反而 +1.1%。原因 = recipe 的 host 串行门：第二程序的 `attn_wait+attn_predict`（每块 ~17 ms）挤进 host 串行链，把 GPU 让出的时间在关键路径上吃掉（双轴 timeline：蓝腿缩 ~10 ms、红腿同量增厚、黑线持平——`experiments/.../timeline_vsplit.png`）。
- 与 Phase A 的对照：Phase A 的 ANE 时间没东西可藏（+8.6%）；本切分有东西可藏（−1.1% 步中位），但隐藏只能做到「不亏」，做不到「赚」——Engine 速率×争用（~1.0 TMAC/s）×回传固定的账，在 50% 份额上仍然打不平。

## 4. 质量（parity，owner 协议第 2 步的门）

- candidate 两臂互等、b1≡b2 逐字节（candidate 自身确定）；a1≡a2；**share-off ≡ 未改二进制 byte-identical**（回滚精确）。
- **candidate vs control：PSNR 36.76 dB、mean|Δ| 1.5678/255、max 154、Δ≥32 像素 922/262144（0.35%）**——热点集中在轮廓边缘（`parity_delta.png`：投手/碗沿/桔子边），是数值分叉经 30 步轨迹放大的形态，不是结构性损坏（两图均为正常构图）。
- **切分数学离线验证**：快照块 0 `to_v` 直接解包，float32 下「leading+trailing 部分积相加」与全量 GEMM 一致到 3.5e-05（列划分正确）；FP16 conv 混入带来 v 上 ~1.5e-3 相对误差（rel_mean 1.52e-3、rel_p99 1.1e-2）。
- 解读：与 round-23 INT8 MLP 切分同族（FP16 conv 轨迹分叉），但**比 Phase A 的同形状切分明显差**（51.09 dB → 36.76 dB）——`to_v` 的部分积在 norm/RoPE **之前**直接进入 softmax·AV，其误差没有 `to_out` 部分积后面的归一化/残差缓冲。按本目标严格门 FAIL；按 round-23 owner override 的容忍类（34–38 dB 档）属同族边界——但速度门已过不了，质量门只作入账，不再请求质量侧让步。

## 5. 判定与处置

按 owner 判据（KEEP 需 median ≥2% 改善 + parity + swap 干净）与停止规则（首子项证伪 → 记录机制并停止）：**NOT-WORTH，停止 `to_v` 收缩轴切分方向**。
- 不做份额扫（0.41 GMAC/MB 的传输比与 host 串行成本不随份额翻转方向；50% 已是账上最优区）。
- 代码留在 `APXINF_QWEN_IMAGE_ANE_V_COLS` 开关后默认 0（回滚已证 byte-identical）；按仓库策展规则（routine reject 不入运行时），实现 diff 存本归档，apxinf-metal PR #70 收敛为设计文档 + 测量工具。
- attention 投影的最后一个未测可相加切分至此实测关闭：round 25 的「ANE 卸载只剩 MLP 列切一条有效路径」在补上 option B 的实测点后**完整成立**。

## 6. 证据与复现

- receipts：`experiments/qwen-image21-round25b-attn-v-split-20261109/arms/{a1,b1,base1,b2,a2,base2}/{run.log,swap.txt,trace.json}` + `driver.log`（含 parity/rollback 输出）。
- 图：`timeline_vsplit.png`（双轴 timeline）、`parity_{control,candidate,delta}.png`。
- 实现 diff：`experiments/qwen-image21-round25b-attn-v-split-20261109/attn_v_split.diff`（apxinf-metal `agent/attn-v-split-open-cake` @ `83fe82e1`，base `8c9c3724`；3 源文件 + 设计文档，+473/−21）。
- 复现：`exp/run_ab.sh`（ABBA 六臂、双锁、swap 门）、`exp/compare_ppm.py`、`exp/timeline.py`（在 apxinf worktree `exp/`；run_ab 注意：本机 `/usr/bin/env` 会剥 DYLD_*，臂变量必须 shell 内联前缀）。
- 构建：`DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer SDKROOT=...MacOSX26.5.sdk MLX_ROOT=$HOME/mlx-sdk cargo build --release --features coreml --bin apxinf`（**注意 brief 的 `--features mlx` 不含 ANE；coreml 特征才带**）。
- 离线数学验证：快照 `transformer/0.safetensors` 的 `transformer_blocks.0.attn.to_v.*`（U32 [4096,512] + BF16 [4096,64]×2）直接解包脚本（过程见本 RESULT §4）。
