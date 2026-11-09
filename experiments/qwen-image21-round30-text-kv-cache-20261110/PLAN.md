# Round 30 — B+：跨请求 DiT text-K/V 缓存（#259，自选 bounded 方向）

Issue: https://github.com/qhy991/EngineTailor/issues/259
方向登记: #259 comment（2026-11-10，本文件同内容）

## 1. 选择理由

- 第 27–29 轮（MiniCPM 线）回顾见登记评论；ANE wavefront 数值门槛终判 =
  **NOT-WORTH（交付意义）**：fp16 语义修复成功但 42 程序在 16 GiB M4 上无法
  干净计时，K=20/25 混合预算 −11.2%~−18.5% prefill 未跑注册 gate、未准入、
  默认未变。本轮不重做。
- qwen-image backlog 全部 TESTED_STOP / PARKED（owner 点单）/ BLOCKED；
  唯一已标价、位级类、从未进入测量的杠杆 = round-23（#239）登记的 B+。
  当时双线实现完成但双派发协调未获裁定，两线均未测量。

## 2. 机制

`dit.text_cache` 的 32 块后 RoPE text K/V（[1,32,T,128] BF16，long T=2034
≈1.07 GB/条）按截断 ids + 文本编码器 pin + DiT shard pin 落盘（原子写 +
LRU 4 GiB + 回滚 `APXINF_QWEN_IMAGE_TEXT_KV_CACHE=0`）。K/V 在去噪循环只读
→ 命中 ≡ 重算，位级由构造保证。已核对当前 tip：text 路径
`project(..., image=false)` 恒走 plain qmm，不受 ANE/fused/MPP/BM64 配置
影响，round-23 键构成仍充分。

移植基线：apxinf-metal `agent/text-kv-cache-902acd870cf5` = origin/main
（93dfa232）+ cherry-pick e7b83496（无冲突）+ 两处 round-30 修订：
1. **KV 查询前移**：e7b83496 把 KV 查询放在 encode 之后（命中仍付 encode
   或 encode 缓存读）。prompt states 在 K/V 存在后是死值（去噪只读 K/V），
   故 KV 命中可整段跳过 encode——同一构造位级等价。命中臂省的不止
   text_cache 9.8 s，还有 encode 缓存读 ~0.4 s。
2. **`disk_cache::Index::touch` 单调化**：毫秒级时间戳在快速连续命中时
   并列，evict 回退插入序会把刚命中的条目逐出（round-23 自带的 flaky 测
   试 `lru_evicts_least_recently_hit` 在本机复现失败）。touch 改为不早于
   现有最大标记 +1，保持命中序。两处均为缓存机制内部，不改生成语义。

## 3. Falsifier（沿用 #239 预注册，适配 tip）

1. 任一 warm 臂 PPM ≠ 同二进制对照（tip 自身；round-22 冻结锚在 ANE 默认
   开之前，已失效）→ FAIL；
2. peak 涨 >0.15 GiB 或窗内 swapouts Δ>0（隔离重测后仍 >0）→ FAIL；
3. 512² long 命中臂 KV 读盘 >1.5 s 或 e2e 提升 <1% → STOP；
4. comp 档出现超配对噪声的回退 → FAIL；
5. 回滚臂（KV=0）必须位级复现对照；port 自身锚：候选二进制 KV=0 ≡
   base-r25 未修改二进制（8c9c3724，与 origin/main 运行时等价）。

## 4. 口径

- fresh process、双 Metal 锁（orchestrate.lock_run）、同窗口、ABBA
  反序（cold-a, warm-a, warm-b, cold-b）、swap used >8192 MB 不开臂
  （逐臂检查）、臂间 45 s 排空、逐臂 swapouts/pageouts/peak 记录；
  swapouts Δ>5000 或 pageouts Δ>500000 → 隔离重跑一次（round-18 规则）。
  **round-30 修订（测量中发现，如实记录）**：本机（macOS 27.0.1）每臂在
  load+generate 期间环境性搬出 0.6–1.5 GB 空闲页，round-18 的自动重跑
  规则对**每一臂**触发且重跑读数不变（cold-a：45,816 → 重跑 38,872
  页），第二次移动会毁掉数据。改为：保留臂、台账标记 churn、用
  generate 窗口自身证据判污染——步墙漂移比（round-25b 作废判据是递
  增趋势）+ ABBA 复现性。8 GB 红线不动。
- 套件：long-zh @512² seed 44（价位所在，text_cache 9.8 s）；comp-en
  @512² seed 42（短 prompt 无回归对照，text_cache 0.44 s）。40 步、
  step-cache 0.25、shipped 默认（ANE 开）。
- parity 操作化（沿用 round-25b 对 owner「42/42、max|Δp|≤0.035」的映
  射）：本引擎无 per-step velocity dump；位级类候选以**终 RGB 逐字节一
  致 + 引擎确定性复跑（cold-a ≡ cold-b）+ 回滚/锚臂逐字节一致**覆盖全部
  42 检查点（轨迹确定、唯一改动是字节来源，端点位级 ⇒ 全链位级）；
  max|Δp| 报告 RGB/255 逐元素最大绝对差，阈 0.035。预期 Δ=0。
- 判定：KEEP = parity 全过 + swap 干净 + F3/F4 过；否则按机制记录 STOP/
  NOT-WORTH。

## 5. 预期收益

512² long 每命中：text_cache ~9.8 s + encode 读 ~0.4 s → KV 读盘 ~1 s，
约 **−10 s/张（~−10% e2e，以 tip 实测为准）**；comp 只验证无回退。命中场
景与 round-22 B 相同（重掷/复跑/截断尾编辑命中，首绘/编辑链不命中）。
