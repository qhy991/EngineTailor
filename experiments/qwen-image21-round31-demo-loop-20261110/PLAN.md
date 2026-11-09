# Round 31 — round-30 缓存收益在端到端 demo 路径（长驻多请求形态）上量化

Issue: https://github.com/qhy991/EngineTailor/issues/261
方向登记: #261 comment（2026-11-10，本文件同内容）

## 1. 第 30 轮 KEEP 状态确认（登记时）

- 代码 PR apxinf-metal#75（`eef5e4ad`）：OPEN，未合入，无 review；
- 归档 PR EngineTailor#260：OPEN，未合入，无 review；
- 口径申报（「swap 干净」字面不可达 → 保留臂 + 步墙漂移判窗）：owner 未裁定；
  本轮沿用 round-30 修订口径并继续如实申报。

## 2. 选择理由

- backlog 全部 TESTED_STOP / PARKED（owner 点单）/ BLOCKED → 取 owner 指定
  优先项：把 round-30 KEEP 的缓存收益在端到端 demo 路径上量化。
- round-30 套件 = fresh process/请求 基准形态；其 RESULT 明确「未覆盖：长驻
  服务形态」。引擎生命周期本就按长驻设计（DiT 随模型加载、VAE decode 前释
  放、下一请求重读；VAE 常驻），但收益在该形态下从未定价。

## 3. 机制

长驻进程一次 load，顺序服务脚本化 5 请求 demo 序列：

| 请求 | 内容 | A 臂（KV on） | B 臂（KV off） |
|---|---|---|---|
| r1 | long-zh @512² seed 44 | encode MISS + KV miss+store（首绘） | 同左（无 store） |
| r2 | 同 prompt seed 45（重掷） | KV HIT（跳 encode+text_cache） | encode hit + text_cache 重算 |
| r3 | 同 prompt seed 46（重掷） | KV HIT | 同上 |
| r4 | comp-en @512² seed 42（新短 prompt） | encode MISS + KV miss+store | 同左（无 store） |
| r5 | 同 comp prompt seed 43 | KV HIT | encode hit + text_cache 重算 |

长驻形态新经济学（本轮要量化的）：
1. KV 读盘（long 1.07 GB）落在同进程刚写过的页缓存上，可能显著快于
   round-30 fresh 形态的 0.58–0.63 s；
2. 进程常驻持有 VAE/tokenizer，每请求仍重读 DiT——页缓存税形态与
   fresh 不同；
3. 命中臂在长驻下还省 text-encoder 逐层读。

驱动 = apxinf-metal 新 example `qwen_image_loop`（测量驱动，公开
AutoModel/ImageRequest 路径 + 与 CLI 相同的 1 GB MLX cache limit；
**引擎语义零改动**），分支 `agent/qwen-image-demo-loop-2b0d281d180d`
= round-30 候选 `eef5e4ad` + 驱动 commit。

## 4. Falsifier

- F1 parity：任一长驻臂 PPM ≠ 对臂（同请求跨臂），或 r1/r4 ≠ round-30
  fresh 形态锚（seed 44 = e3dd4e2b…、seed 42 = a57d67bf…，开跑前已验证
  锚文件在位且 md5 相符；smoke 已复验 comp 锚）→ FAIL；
- F2 peak：A 臂 max peak 较 B 臂涨 >0.15 GiB，或任一臂开跑前
  swap used >8 GB → 不开/判 FAIL；
- F3 价值门：长驻形态每命中 e2e 提升 <1% 或 KV 读盘 >1.5 s → STOP；
- F4 miss 回退：r1/r4（首绘）A 臂相对 B 臂回退超配对噪声（round-30 噪声
  带 1.7%）→ FAIL。

## 5. 口径

复用 round-30 修订口径：ABBA 反序（A1, B1, B2, A2；各臂 = fresh 进程跑
同一长驻序列；各臂独立 KV/encode 目录）、双 Metal 锁
（orchestrate.lock_run）、同窗口、测量串行、臂间 45 s 排空、逐臂
swapouts/pageouts/peak 台账、8 GB 红线。churn 修订沿用 round-30：本机
每臂环境性搬页，>5000-swapout 自动重跑规则废止，改保留臂 + 台账标记 +
步墙漂移（round-25b 作废判据 = 递增趋势）判窗。
parity = 逐请求 PPM 逐字节一致（owner「42/42、max|Δp|≤0.035」的
round-25b 映射：位级类候选以终 RGB 逐字节一致 + 轨迹确定性 + 跨形态锚
复验覆盖全部 42 检查点；预期 Δ=0）。

## 6. 预期收益

512² long 每命中 ~−8 s（round-30 fresh 形态实测 −8.30 s 为锚）；序列级
（2×long hit + 1×comp hit）总时长预期 −17~−19 s；首绘付 ~1.6 s store
（如实入账）。新增可观测：长驻形态 KV 读盘是否页缓存命中（fresh 形态
0.58–0.63 s）。
