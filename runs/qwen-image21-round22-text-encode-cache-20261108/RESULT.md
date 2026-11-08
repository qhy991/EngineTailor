# Round 22 — 实装 B：文本编码输出缓存（截断 ids 哈希命中，位级可证）

Issue: https://github.com/qhy991/EngineTailor/issues/231
上游代码: apxinf-metal `agent/text-encode-cache-67df2928c357` @ `ef7039b6`（base = round-21 tip `e8be1a78` = origin/main）
硬件：Mac mini M4 16 GB；双 Metal 锁、fresh process、`APXINF_QWEN_IMAGE_TIMING=1`、默认 prefetch 环境（门自决）；快照 `c78c0880`；seed long=44 / comp=42；40 步、sc0.25、`--model-variant auto`
原始证据：`/tmp/r22/{cache-long-cold-a,cache-long-warm-a,cache-long-cold-b,cache-long-warm-b,cache-comp-cold,cache-comp-warm,rollback-long-512x512}/{run.log,receipt.json,image.ppm}`（本地 gitignored）；runner `experiments/qwen-image21-text-encode-cache-20261108/run_round22.py`

## 0. 实现

- **键**：SHA-256（编码器 pin[32B] ‖ format_version ‖ ids_len ‖ drop ‖ 截断后 token_ids 逐 u32 LE）；**不是原始字符串**——截断后不同 prompt 可同 ids，同 ids 即同编码。
- **pin**：`TextEncoderFiles::open` 时对所有 text_encoder 分片（路径、字节大小、mtime、SafeTensors header 原始字节）做 SHA-256（header 共几 KB，不读 15.1 GB payload；权重替换/重导出必变 size+mtime）。
- **值**：`text::encode` 求值后的 `[1, T, 4096]` BF16 原始字节（`to_bytes`），写单张量 SafeTensors（8B header 长度 + JSON header + payload），T=text_len（long=2034 → 16,662,528 B ≈ 16.8 MB）。
- **原子写 + LRU**：tmp 文件 + fsync + rename；`index.json`（tmp+rename）记 {key, file, bytes, created, last_hit}，超容量（默认 2048 MiB）按 last_hit 逐出并删文件。
- **命中路径**：读文件 → 校验 dtype=BF16、shape=[1,text_len,4096]、byte extent、metadata 的 key/pin/tokens_len 全等 → `Array::from_bytes` 直接进 `text_cache` 阶段；任何不符→删文件+删索引→miss。缓存任何 I/O/校验问题都只打一行日志、绝不使请求失败。
- **日志**：每请求一行 `qimage-timing: text_encode_cache hit=1|0 key=<hex16> [bytes=.. load=..s]`；miss 后 encode 完一行 `store key=.. bytes=..`。
- **回滚**：`APXINF_QWEN_IMAGE_TEXT_CACHE=0` → 精确旧路径（代码级短路，测试覆盖）。`APXINF_QWEN_IMAGE_TEXT_CACHE_DIR` / `_MAX_MB` 可覆盖目录与容量。
- 单测 7/7（`cargo test -p apxinf-model --features mlx encode_cache`）：键稳定性/敏感性、store→load 位级往返、LRU 逐出、篡改 shape→prune、异 pin/异 prompt→miss、=0 短路。（Mach 上 `cargo test` 需 `DYLD_LIBRARY_PATH=$MLX_ROOT/lib` 直跑测试二进制。）

## 1. 测量（口径 = 进程内 Generated 秒；配对 cold(miss)→warm(hit) 共享同一 cache dir，warm 为跨进程命中）

| 臂 | hit | cache B | load s | text_encode s | Generated s | wall s | peak GiB | RSS GiB | swapouts | pageouts | PPM 锚 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| cache-long-cold-a | 0 | 16,662,528 | — | 10.875 | 170.46 | 172.8 | 6.60 | 3.11 | +0 | +256 | e157be60 ✅ |
| cache-long-warm-a | 1 | 16,662,528 | 0.008 | **0.011** | **161.71** | 164.4 | 6.62 | 3.78 | +0 | +168 | e157be60 ✅ |
| cache-long-cold-b | 0 | 16,662,528 | — | 11.015 | 172.20 | 174.4 | 6.60 | 3.12 | +0 | +323 | e157be60 ✅ |
| cache-long-warm-b | 1 | 16,662,528 | 0.009 | **0.013** | **161.24** | 163.2 | 6.60 | 3.86 | +0 | +326 | e157be60 ✅ |
| cache-comp-cold | 0 | 450,560 | — | 5.522 | 334.51 | 336.8 | 5.83 | 3.79 | +0 | +3 | fb7234ff ✅ |
| cache-comp-warm | 1 | 450,560 | 0.002 | **0.003** | **329.75** | 331.9 | 5.80 | 3.46 | +0 | +179 | fb7234ff ✅ |
| rollback-long-512² | off | — | — | 11.167 | 173.05 | 175.4 | 6.62 | 3.83 | +0 | +221 | e157be60 ✅ |

**long-zh@512² 配对**（prefetch 门两臂均 admit：avail 6251 MiB / swap 2833 MiB）：
- encode：cold 均值 10.945 s → warm 均值 0.012 s（**−10.93 s，−99.9%**）；warm 读盘 0.008–0.009 s（16.8 MB 页缓存热）。
- e2e：pair A 170.46→161.71（**−8.75 s，−5.13%**）；pair B 172.20→161.24（**−10.96 s，−6.36%**）；均值 171.33→161.48（**−9.85 s，−5.75%**）。
- 分段核对：warm 与 cold 的 text_cache（9.84 vs 9.95 s）、step_prepare（9.63 vs 9.57 s）、VAE（1.82 vs 1.80 s）、peak（6.60–6.62 GiB）全部一致；差异只在 text_encode —— warm 臂 denoise 段 +1~2 s 为正常运行间方差（round-19 同代码 ABBA 亦 ±2 s）。e2e 降幅略低于 round-21 预估的 6.3% 原因：本机当前门 admit、cold 臂本身偏快（171.3 s vs round-21 的 174.2 s），且 warm 臂 denoise 方差偏向 +；按 encode 绝对值 −10.93 s 与 round-21 admit 态预估 −10.7~−10.9 s 吻合。
- 冷臂缓存写开销：store 行紧跟 encode 之后，arm 间 Generated 无可辨写开销（16.8 MB 写 <0.1 s）。

**comp-en@1024×576 配对**（门 admit）：encode 5.522→0.003 s（−99.9%）；e2e 334.51→329.75（**−4.76 s，−1.42%**，round-21 预估 1.65%，读回仅 440 KB 页缓存热）。

**回滚臂**：`APXINF_QWEN_IMAGE_TEXT_CACHE=0` → 日志一行 `text_encode_cache disabled (APXINF_QWEN_IMAGE_TEXT_CACHE=0)`，无 hit/store 行，encode 11.167 s、PPM 锚命中——精确旧路径。

**污染处置**：cache-long-cold-a 首跑 swapouts +7728（起跑时系统 swap 3459 MB 的残留压力，arm 本身 PPM 命中锚）→ 按 round-18 owner 规则隔离（`-tainted`）重跑，重跑臂 swapouts +0 / pageouts +256，数据取自重跑臂。

## 2. 位级锚校验

| 臂 | PPM SHA-256（前 16 hex） | 锚 |
|---|---|---|
| long cold-a / warm-a / cold-b / warm-b / rollback | `e157be6032a63cbf` | = round-17/18/19/21 冻结 ✅ ×5 |
| comp cold / warm | `fb7234ffd4615eb7` | = round-17/18/19/21 冻结 ✅ ×2 |

→ **同 ids 的 cold vs warm（fresh process 命中）PPM 逐字节相同，且等于历史冻结参照**：缓存字节即同权重前次求值结果，下游图不变，位级一致由构造保证并经 7/7 臂实证（含跨进程命中与禁用路径）。 warm 与 cold 的 text_cache 分段耗时一致（9.84 vs 9.95 s）进一步旁证 prompt states 字节相同。

## 3. 命中率口径

构造 suite：每条 long 会话 2 miss + 2 warm hit（命中率 50% on constructed；warm 臂本身是跨进程命中实证，cache 日志行 hit/miss 各一）。会话级期望沿用 round-21 suite（`/tmp/r21/hit_rate.json`）：7 请求会话 4 命中（2 截断外编辑 no-op + 2 re-roll），真实编辑链 0 完整命中；盈亏平衡命中率 ≈11%（prefetch 降级态）/ ≈16%（admit 态）——re-roll 与截断外编辑场景下达标，纯截断内编辑链不命中（该场景归候选 A，前缀 KV）。

## 4. 预注册判据结论

| 判据 | 结果 | 判定 |
|---|---|---|
| 位级一致（同 ids → 同 PPM，含 fresh process） | 7/7 臂 = 冻结锚；cold==warm | **通过** |
| encode 收益（命中省满 encode） | −99.9%（10.945→0.012 s；5.522→0.003 s）；命中读 0.008–0.002 s ≪ 0.1–0.3 s 目标 | **通过** |
| per-hit e2e ≥1% | long −5.13%/−6.36%（均值 −5.75%）；comp −1.42% | **通过**（round-21 判据 encode 100%≥10% 且 e2e≥1% 双达标） |
| warm 臂无明显下降则 STOP | warm 显著下降，加载/校验开销未吃掉收益 | 不适用 |

**结论：ENABLE。** 实现 B 落地：盘持久化文本编码输出缓存（键=截断模板化 ids 哈希+编码器 pin；值=encode 输出；原子写+LRU；`APXINF_QWEN_IMAGE_TEXT_CACHE=0` 回滚），命中即省满 encode 且位级可证。会话级收益取决于重复率（round-21 suite：7 请求中 4 请求命中）；单条缓存 16.8 MB（long）/0.44 MB（comp），默认上限 2 GiB ≈ 120 条 long。

## 5. 验证清单

- [x] long-zh@512² cold/warm 各 2 臂（prefetch 门 admit 记录：`enabled=1 window=1 purge=1 avail=6251MiB swap_used=2833MiB`）
- [x] comp-en@1024×576 cold/warm 各 1 臂
- [x] 位级：全部 7 臂 PPM SHA-256 = 冻结锚（long e157be60…、comp fb7234ff…），cold==warm（含跨进程 hit）与禁用路径
- [x] warm 臂 encode 0.011–0.013 s（≪0.1–0.3 s 目标）；e2e long −5.1~−6.4%（均值 −5.75%，略低于 6–9% 预估，原因见 §1）
- [x] 回滚臂 `APXINF_QWEN_IMAGE_TEXT_CACHE=0` PPM = 冻结锚
- [x] 每臂 swapouts/pageouts Δ 记录（6/7 臂全 +0；1 臂首跑污染隔离重跑后 +0）
- [x] peak/RSS 记录：warm vs cold peak 差 ≤0.04 GiB（缓存 16.8 MB 可忽略，如预估）
- [x] 单测 7/7（键稳定/敏感、位级往返、LRU、篡改 prune、异 pin miss、=0 短路）

## 6. 产物

- 代码 PR：apxinf-metal `agent/text-encode-cache-67df2928c357` @ `b7ed2fab`（测量用构建 `ef7039b6` = 同代码，仅禁用路径日志字符串差异，`b7ed2fab` 为最终提交）
- runner：`experiments/qwen-image21-text-encode-cache-20261108/run_round22.py`；汇总：`analyze_round22.py`
- 原始证据：`/tmp/r22/*/{run.log,receipt.json,image.ppm}`（本地 gitignored）；污染臂 `cache-long-cold-a-tainted/` 保留备查

