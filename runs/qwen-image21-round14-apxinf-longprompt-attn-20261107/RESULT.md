# Round 14 — ApxInf 长 prompt attention 最小三件事：量化 / K-V 复用核查 / 一个杠杆

Issue: https://github.com/qhy991/EngineTailor/issues/205 （接替卡住的 #204）
ApxInf 侧 PR：qhy991/apxinf-metal（分支 `agent/apxinf-attn-quantify-7a36f87bb17d`，base `origin/main` = PR #32 合并后 0b4fd318）
快照：`c78c0880dfa969d42a406e6abfadc2375bfa118d`；硬件：Mac mini M4 16 GB；MLX 0.32.3；Metal 双锁、单进程单臂、同 recorder before/after（env-gated `APXINF_QWEN_IMAGE_TIMING=1`，本轮新增）。

## 1. 量化（任务 1：512×512，auto + sc0.25，40 步，seed 42/44/44，各一次）

| 臂 | prompt 字符 | raw tokens | text_len | text_encode | text_cache | step_prepare | denoise loop | per-step（29 计算步均值） | vae | Generated | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|
| short（composition-en） | 210 | 69 | 55 | 5.83 s | 0.44 s | 8.62 s | 125.59 s | **4.330 s** | 1.90 s | **142.5 s** | 6.26 GB |
| medium（long-zh[:1200]） | 1,200 | 931 | 917 | 9.40 s | 4.60 s | 9.10 s | 138.18 s | **4.765 s** | 1.92 s | **163.3 s** | 6.34 GB |
| long（long-zh 全文） | 4,278 | 2,048（截断） | 2,034 | 15.16 s | 10.02 s | 9.95 s | 144.19 s | **4.972 s** | 1.84 s | **181.3 s** | 6.95 GB |

三臂 skip 集合相同（步 8,9,15–18,20–22,27；step 0 在 prepare 内完成），per-step 为步 1–39 计算步均值（n=29）。

- **per-step 单调上升、非严格线性**：55→917 边际 0.505 ms/token，917→2034 边际 0.185 ms/token（全程平均 0.324 ms/token）。与 mflux 侧（第 12 轮 1024²：0.83→1.75 ms/token）方向一致。
- **量级 vs mflux**：long−short **+0.642 s/step（+14.8%）** @512²（N=1024 image tokens）；mflux @1024²（N=4096）+1.57 s/step。按 image-token 数 ×4 朴素归一期望 ~+0.39 s/step，实测 1.6×——同一量级、落点一致。
- **总增量 +38.8 s 构成**：per-step +18.6 s（48%）+ 一次性 +20.2 s（52%：text_encode +9.33 / text_cache +9.58 / step_prepare +1.34 / vae −0.07）。peak 6.26→6.95 GB（+0.69 GB，无 swap）。
- **微基准（同机 MLX 0.32.3）**：DiT per-step SDPA kv=1079→3058 为 0.189→0.515 s/step（×32 block），边际 ~3.1 TFLOPS = 全引擎 ~3.5 TFLOPS → joint attention 已在硬件吞吐，**无低效可挖**；kv-concat 拷贝 ~6 GB/step ≈ 40 ms/step（小项）。text-encoder SDPA T=2048：fp32+显式 mask 35.5 ms/layer vs fp32+causal 15.7 ms/layer vs bf16+causal 11.2 ms/layer。

## 2. K/V 复用核查（任务 2）

代码路径：`metal_qwen_image/mod.rs::generate` 在 denoise 循环**外**调用一次 `dit.text_cache()`（32 个 block 的 post-RoPE 文本 K/V 作为编译步常量输入）；循环内每步仅 `concat(text_kv, image_kv)` + 非因果 SDPA，不重算。运行时计数器（`dit::text_cache_call_count()`）三臂均 **calls=1**。

**结论：每请求一次，无每步重算，无免费收益。** 长 prompt 的 per-step 成本 = 对 T+N keys 的真实 SDPA 计算 + 小项 concat 拷贝。

## 3. 杠杆（任务 3，自选 = 菜单 b 的位级安全子集）

**文本编码器 causal SDPA 快路径**（`crates/apxinf-model/src/metal_qwen_image/text.rs`）：FP32 显式 `[L,L]` 加性 `-inf` mask 的 SDPA（MLX 通用 masked 路径）→ `causal=true`（masked-tile skipping 快路径）。FP32 输入与累加不变；masked 位贡献在两种实现中均为精确 0（A/A 验证）。

- 微基准：35.5→15.7 ms/layer（T=2048），36 层合计 **−0.71 s/请求**；T=931 约 −0.15 s。
- **A/A 位级复核**（PPM SHA-256，before=main vs after=本分支）：short `706d9dd7cbbf1ee7` ✅ / medium `3afb6a6359d34354` ✅ / long `cd72671651a09de3` ✅ —— 三例全 bit-exact。
- **配对 AB/BA（long 臂，同 recorder）**：text_encode before 15.16/14.92 s（均值 15.04）vs after 14.23/14.17 s（均值 14.20）→ **−0.84 s（−5.6% of encode）**；Generated before 181.28/181.05 s vs after 180.90/180.06 s → **−0.69 s（−0.38% e2e）**。峰值不变（6.95 GB）。完整记录见 `lever_ab.json`。
- 单元测试：`cargo test --release --features mlx -p apxinf-model --lib metal_qwen_image` 19 passed / 4 ignored；顺带修复 main 上 `--features mlx` 测试编译缺 `step_cache_ratio` 的两个字面量（预存 breakage，CI 默认 feature 组合未编译到）。

## 判定

量化 KEEP（机制结论：per-step 增量为真实 SDPA 计算、非严格线性、与 mflux 同量级；一次性成本占 52%）+ 杠杆 ENABLE（位级安全、收益 ~0.7–0.9 s/请求，仅文本编码器一次性段）。**下一步候选**（本轮未做）：text_encode 的 5.8 s 磁盘 I/O 与 GPU 计算串行（可 prefetch 重叠）；text_cache 的 Q4 GEMM 换 MPP（微基准口径 ~1.09×，bit-exact 需按 padded M 复核）；文本 token 合并/降采样（语义杠杆，需 reviewed-tolerance + long-zh Vision 复核能力）。
