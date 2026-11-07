# Round 17 — text-encoder 权重磁盘 I/O 预取重叠：量化 + 设计（prefetch 会话）

会话分工（owner 指示，2026-11-07）：本会话（`text-encoder-prefetch-a8d0dfbcbf59`）
只产出**量化 + 设计 + op 级证据**；e2e 实现与三档 AB/BA 由
`text-encoder-io-overlap-f6373d2c7c92` 会话执行。本文档是交给 e2e 会话的实施底稿。

- 代码：`/Users/haiyan-mini/src/apxinf-metal`（main @ f8268c4c，round-14 已并 6c0a1dab）
- Checkpoint：JoyFusionAI/Qwen-Image-2.1-MLX-4bit @ c78c0880，实测目录
  `/tmp/qwenimg-c78-verify/text_encoder`
- 探针：`probe/round17_disk_probe.py`（纯磁盘级：无 GPU、无 MLX、不占 Metal 锁）

## 1. 串行段结构（代码事实）

`text::encode`（crates/apxinf-model/src/metal_qwen_image/text.rs:106）的请求内执行序列：

1. `files.tensor("embed_tokens.weight")` — 读 1244.7 MB（BF16 151936×4096），gather 计算可忽略；
2. `rotary_emb.inv_freq` — 256 B，忽略；
3. 循环 36 层：`files.layer(i)`（读 11 个张量，**385.9 MB/层**）→ `layer()` 计算（GEMM + SDPA + RMSNorm，串行）→ `h.eval()`；每层读完后权重即释放（mflux --low-ram 生命周期）；
4. `norm.weight` 读 8 KB + 收尾。

MLX eval 是同步语义（提交后等待完成），所以「读层 i → 算层 i → 读层 i+1」严格串行，
**读与算零重叠**（代码层确认，与 round-14 定价一致）。

分片布局（header 实测）：8 个 shard（0-7.safetensors），每层张量与同层邻居同 shard、
层号连续递增 → 逐层预取 = 顺序区间读，天然适合预取。

## 2. 磁盘测量（本机 M4，同 checkpoint 目录）

| 测量 | 结果 |
|---|---|
| 冷读总量（F_NOCACHE 绕过 page cache） | **15.137 GB in 7.10 s（2.13 GB/s）** |
| root embed（1.245 GB） | 0.464 s（2.68 GB/s） |
| 单层（385.9 MB） | 0.14–0.17 s（2.2–2.8 GB/s） |
| 热读（page cache 命中，32 MB pread） | 3.61 s（4.2 GB/s）——含 syscall 拷贝开销；真实引擎走 mmap fault，热路径更低 |

round-14 定价的 "~5.8 s 串行段"与本测量一致（5.83 s = short 臂 encode 实测 ≈ 纯读段；
本探针的 F_NOCACHE 7.10 s 是原始 syscall 口径，真实引擎的 mmap fault 路径带内核
readahead，暴露段约 5.3–5.8 s——以 e2e 会话 timing 探针为准）。

## 3. 预取重叠模拟（op 级，纯磁盘）

模型：主线程「读层 i（普通 fd，可命中 cache）+ sleep(compute)」×37 段；后台线程在主
读层 i 完成后预读层 i+1（普通 fd，暖 page cache）。每臂先 MADV_DONTNEED 清页缓存
（自证有效：清后单层 0.122 s ≈ 冷读速率）。

| prompt 档（compute/层） | baseline（串行） | **线程预取** | madvise WILLNEED |
|---|---|---|---|
| short T=55（20 ms） | 7.353 s | **6.005 s（−1.35 s）** | 6.778 s（−0.58 s） |
| medium T=917（120 ms） | 10.544 s | **7.742 s（−2.80 s）** | 10.183 s（−0.36 s） |
| long T=2034（250 ms） | 15.780 s | **11.134 s（−4.65 s）** | 11.642 s（−4.14 s） |

结论：
1. **显式读线程**稳定赢（读 160 ms < long 计算 250 ms，可完全藏入；medium 读 160 > 计算
   120 ms，部分藏入）；
2. madvise/WILLNEED 内核异步预读不可靠（medium 几乎无效，疑似异步 readahead 批量上限），
   不选为主方案；
3. short 档也有 ~1.3 s（双流并发提高磁盘队列利用率 + 尾效应），但占比小；
4. embed 的 0.46 s 冷读在 encode 起点、无任何可重叠计算，是保留串行段（模型 load 阶段
   盘已忙于 DiT/VAE 读，同盘零和，不值得提前）。

## 4. 预期收益（e2e 待证）

| 臂 | 现在 text_encode | 预取后预期 | Δencode | Δe2e |
|---|---|---|---|---|
| short（composition-en，三档协议） | 5.83 s | ~4.5–5.3 s | −0.5–1.3 s | 512² −0.2–0.9%；1024² −0.1%；1328² −0.07% |
| medium（T=917） | 9.40 s | ~6.3–6.8 s | −2.6–3.1 s | — |
| long（T=2034，512² generate 181 s） | 14.2–15.0 s | ~9.8–11.0 s | **−4.0–5.2 s** | **−2.2–2.9%** |

注意：标准三档协议（composition-en，T=55）上收益 <1%，本杠杆的主要价值在
**长 prompt 工作负载**；e2e 会话建议三档协议外补 long-zh 臂验证主收益。

## 5. 选定设计：page-cache 预热线程（bit-exact）

**否决的备选**（记录在案）：
- 后台线程直接调 `TextEncoderFiles::layer()` 做全量 MLX load+upload 双缓冲：
  `crates/apxinf-mlx` 的 `Array/Stream/Compiled` **故意不实现 Send/Sync**
  （README 明示 thread-local 所有权语义）；跨线程调 MLX 违反绑定假设，否。
- 常驻全部文本权重（~15 GB）：16 GB 机不可行，且违背 --low-ram 生命周期契约，否。
- madvise(WILLNEED)/posix_fadvise 主线程提示：模拟显示 medium 档不可靠（§3），否。

**实现方案**（apxinf-metal，预计 <120 行）：

1. `weights.rs::TextEncoderFiles::open` 已有全量 header 解析（`headers()`）；
   扩展保留每张量的 `data_offsets` → `ranges: Vec<Vec<(PathBuf, u64, u64)>>`（按层），
   以及 root（embed）段。只增内存 ~36×11×24 B，零行为变化。
2. 新增 `Prefetcher`：`std::thread::spawn` + `mpsc::channel<usize>`。收到层号 i
   后按 ranges 顺序 `File::open` + 32 MB 循环 `read`（复用一个 32 MB 缓冲，读到的字节
   只喂给一个异或 sink 防优化掉）。**不调用任何 MLX API**——只暖 VM page cache。
3. `text::encode`：开始前 `prefetch.warm(0)`；每次 `files.layer(i)` **读完后**
   `prefetch.warm(i + 1)`；`encode` 返回前 drop sender、join 线程（层 35 后无活）。
4. 回滚：env `APXINF_QWEN_IMAGE_PREFETCH=0` 关闭（同 timing 探针的 env-gate 风格）；
   默认开。
5. 节拍细节：warm(i+1) 在主线程「层 i 权重已到手、eval 前」发出 → 预热与层 i 的
   GPU eval 重叠；embed 读期间 warm(0) 已并发（同盘共享带宽，无负效应）。

**正确性论证**：
- 数值零变化：同样的字节经同一条 MLX 路径上传；预热线程只读文件进 page cache，
  不改任何数组内容/顺序 → A/A PPM SHA-256 应逐字节一致（e2e 会话验证三例）。
- peak：设备侧不变（权重仍逐层释放）；RSS +32 MB 缓冲；page cache 为 clean
  file-backed、内核可回收 → 无 swap 风险（round-15 三档 swapouts +0 有 5.5 GB 余量）。
- 失败安全：预热线程 panic/读错只损失性能（主线程照样冷读），结果不变；
  channel 断开即退出，线程生命周期 ⊆ encode 调用。

**falsifier（预注册，供 e2e 会话判定 STOP）**：
- long 臂 text_encode 不缩（< −2 s）或 Generated 不变差 → 机制未生效；
- 任何一档 A/A PPM SHA-256 不一致 → 立即 STOP（机制假设被推翻）；
- peak/RSS 上涨 >200 MB 或臂内 swapouts >0 → STOP。

## 6. 测量记录口径建议（e2e 会话）

- 三档协议（composition-en）AB/BA 照旧；**另加 long-zh 512² 臂**验证主收益（−4~5 s）。
- 同 recorder before/after；`APXINF_QWEN_IMAGE_TIMING=1` 报 text_encode/text_cache。
- 每臂 vm_stat 前后（swapouts +0 要求）+ mlx peak + max RSS。
- A/A：short/medium/long 三例 PPM SHA-256（同 round-14 方法）。
