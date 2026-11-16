# RESULT — #114 Qwen3.8-27B BF16 on M4 / 16 GiB：**不可行**

- round: 93 / issue #449（判定对象 #114）
- base: `06846ba0`，预登记 commit `5ef323f4`（在唯一那次测量之前推送）
- **device_runs: 0** —— 无 GPU、无 Metal lock、无模型加载
- 唯一实测：internal SSD 顺序读带宽，只读已有文件，零写入

---

## 0. 结论（先给判决）

**不可行。不是「慢」，是差一个数量级以上。**

| 判据 | 数 |
|---|---|
| 权重常驻需要 | **51.75 GiB** |
| 本机 GPU 实际可用上限 | **11.84 GiB** |
| **缺口（仅权重，零上下文）** | **39.91 GiB** |
| 缺口（#114 的 256K 终点，含 16 GiB KV） | **55.91 GiB** |
| 落盘流式后每 token（4k 档，最宽容） | **21.6 s** |
| 落盘流式后每 token（256K 终点） | **36.4 s** |
| 距 1 tok/s | **慢 21.6× ～ 36.4×** |
| 距 10 tok/s（交互下界） | **慢 216× ～ 364×** |

**预登记判据（`5ef323f4`，测之前写死）**：`B >= 43.12 GB/s` → 写「可行」；
否则写「不可行」。**实测 `B = 2.00 GB/s`，差 21.6 倍 → FAIL。**

这台机器**没有任何配置、任何量化之外的办法**能让它可行。
需要换机器：**96 GB 统一内存起步**，而 Mac mini 产品线最高 64 GB
—— 即**没有任何 Mac mini 能跑 #114 的 256K BF16 终点**。

---

## 1. 内存账（精确，不是估）

### 1.1 输入（全部是已钉住的事实，不是本轮假设）

模型侧来自 `targets/qwen38-27b-m4-16gb-t7-bf16-256k/PREPARATION.md`，
对应官方 `config.json` 的 pinned revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`：

| 量 | 值 |
|---|---|
| 18 个 safetensors 分片声明总字节 | `55563006776` = **51.75 GiB** = 55.56 GB |
| 层数 / full-attention 层数 | 64 / **16** |
| KV heads / head_dim | 4 / 256 |
| 原生窗口 | 262144 |

本机侧（只读 `sysctl` 与 Metal 属性查询，无 kernel dispatch）：

| 量 | 值 |
|---|---|
| `hw.model` | `Mac16,10`（M4 Mac mini），macOS 27.0.1 |
| `hw.memsize` | `17179869184` = **16.00 GiB** |
| Metal `max_recommended_working_set_size` | `12713115648` = **11.84 GiB** |
| Metal `max_buffer_length` | `9534832640` = 8.88 GiB |
| `vm_stat` wired down（当下） | 2.15 GiB |
| `vm.swapusage` total | 6.00 GiB |

**第一个要纠正的前提：可用的不是 16 GiB，是 11.84 GiB。**
`#449` 的题面按 16 GiB 算缺口，实际缺口比那更大 4.16 GiB。

### 1.2 派生量（只做除法）

target 自己记了「256K 全注意力 BF16 KV = 17179869184 B = 16 GiB」，
「一层 KV = 1 GiB」，「hidden slab = 2.5 GiB」，「一个 MLP intermediate = 8.5 GiB」。
反解这四个数：

```
每 token KV = 2(K,V) × 16(full-attn 层) × 4(KV head) × 256(head_dim) × 2(bf16)
            = 65536 B = 64 KiB/token          （× 262144 = 16 GiB ✓ 与 target 一致）
hidden_size       = 2.5 GiB / (262144 × 2) = 5120
intermediate_size = 8.5 GiB / (262144 × 2) = 17408
```

### 1.3 decode 账本（batch 1，GiB）

| 上下文 | 权重 | KV | 激活 | **合计** | vs 16.00 物理 | **vs 11.84 可用** |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 51.75 | 0.25 | 0.00004 | **52.00** | +36.00 | **+40.16** |
| 8,192 | 51.75 | 0.50 | 0.00004 | **52.25** | +36.25 | **+40.41** |
| 32,768 | 51.75 | 2.00 | 0.00004 | **53.75** | +37.75 | **+41.91** |
| **262,144**（#114 的终点） | 51.75 | **16.00** | 0.00004 | **67.75** | +51.75 | **+55.91** |

- decode 激活（b=1）= `(5120 + 17408) × 2 B` = 44 KiB，**可忽略**，不是瓶颈。
- 48 个非 full-attention 层的**循环状态**大小：**未知**
  （objective 只写了「FP32 recurrent state」，维度未记录）。它与上下文无关，
  **只会让缺口更大，不会更小** —— 判决不依赖这个未知量。
- prefill 的 8.5 GiB MLP intermediate 是**可分块的设计选择**，不是地板；
  见 §2.3。地板是权重那 51.75 GiB。

**每一档都放不下。差距不是百分之几，是 3.4～4.7 倍。**

---

## 2. 落盘流式：每 token 的时间下界

### 2.1 实测 SSD 顺序读带宽

方法：对已存在的两个 safetensors 分片（合计 `9078616080` B = 8.45 GiB）
用 macOS `F_NOCACHE`（`fcntl` 48）顺序读，绕过 page cache；**不写任何文件**
（本机 `/System/Volumes/Data` 只剩 15 GiB，写测试文件会越过本仓
「磁盘 < 12 GiB 不落盘」红线）。

| pass | 模式 | 字节 | 秒 | **GB/s** |
|---|---|---:|---:|---:|
| 1 | `F_NOCACHE` | 9078616080 | 4.541 | **1.999** |
| 2 | `F_NOCACHE` | 9078616080 | 4.515 | **2.011** |
| 3 | `F_NOCACHE` | 9078616080 | 4.539 | **2.000** |
| `dd bs=1m` 交叉验证（允许缓存） | — | 4105283936 | 1.493 | 2.749 |

**缓存对照**（证明上面三趟真的打到盘，不是在读缓存）：
同一文件的 400 MB 前缀、允许 page cache、连读四趟 →
`2.753 / 17.216 / 14.813 / 11.546` GB/s。
**真正命中缓存是 11–17 GB/s，而 `F_NOCACHE` 稳定在 2.0 GB/s —— 那是盘的数。**

取 **`B = 2.00 GB/s`**（三趟极差 0.6%）。

### 2.2 每 token 必须跨盘的字节

dense 模型 decode 时**每个权重都参与每个 token**。
常驻预算 `R = 11.84 GiB − KV − 激活`，其余每 token 过一次盘：

| 上下文 | KV | R(最大) | **流式/token** | **s/token** | tok/s | 距 1 tok/s | 距 10 tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 0.25 G | 11.59 G | 43.12 GB | **21.6** | 0.046 | **21.6×** | 216× |
| 8,192 | 0.50 G | 11.34 G | 43.39 GB | **21.7** | 0.046 | 21.7× | 217× |
| 32,768 | 2.00 G | 9.84 G | 45.00 GB | **22.5** | 0.044 | 22.5× | 225× |
| **262,144** | 16.00 G | **0** | **72.74 GB** | **36.4** | 0.027 | **36.4×** | 364× |

256K 那一行 KV 自己（16 GiB）就超过 11.84 GiB 可用量，**KV 也得过盘**，
所以每 token 读 55.56 GB 权重 + 17.18 GB KV。

**这是下界，不是估计。** 它只假设「数据必须从它所在的地方到达计算单元」，
不假设任何实现低效。完美流水线、完美预取、零计算时间 —— 也超不过这个数。

### 2.3 把宽容度推到荒谬也救不回来

- **假装 16 GiB 全给权重**（无 OS、无框架、无 KV）：仍需 38.38 GB/token
  → 19.2 s/token → **0.052 tok/s**。
- **假装 SSD 和它替代的那块内存一样快**（M4 统一内存带宽 120 GB/s）：
  **3.13 tok/s**。实测 SSD 比那块内存**慢 60 倍**。
  一个「和 RAM 一样快的 SSD」在物理上不存在，而即便存在也只有 3 tok/s。
- **swap 不是另一条路**：macOS swap 落在同一块 SSD 上，而且是 16 KiB 随机页，
  比 2.0 GB/s 顺序读**更慢**。走 swap 要 36+ GiB 交换量，
  同时越过本仓「swap > 8 GB 停」红线 4.5 倍。
  **swap 路线 = 流式路线 + 更差的常数。**

### 2.4 #114 的 256K 终点拆开看（一个反直觉的发现）

**prefill 不是瓶颈，generation 才是。** prefill 可以分块摊销权重读：

| prefill 分块 | 权重 pass 数 | 总读取 | 时间 | 分块激活 |
|---:|---:|---:|---:|---:|
| 2,048 | 128 | 5,485 GB | 45.7 min | 0.09 GiB |
| 8,192 | 32 | 1,371 GB | 11.4 min | 0.34 GiB |
| 32,768 | 8 | 343 GB | **2.9 min** | 1.38 GiB |

262,144 token 的 prefill **几分钟就能过**（纯流式下界）。
但 generation **无法摊销** —— 每产出一个 token 都要重读全部权重**和** 16 GiB KV：

```
36.4 s/token  →   128 token = 1.3 小时
              →  1024 token = 10.3 小时
```

**所以「能不能装进去」的答案不是「慢一点」，而是：
它连一句话都要一个多小时。**

---

## 3. 敏感性：如果它其实是 MoE？

仓库记下的 config 只有「64 层 / 16 full-attn / 4 KV heads / head_dim 256」
和「一个完整 MLP intermediate 是 8.5 GiB」（读起来像 dense MLP）。
**是否有 expert router，仓库没有记录 → 未知。** §2 按 dense 算。

如果它是 MoE，每 token 只激活一部分权重。按最有利于 MoE 的读法算
（常驻 11.84/51.75 = 22.9% 的权重，按比例命中激活集）：

| 激活比例 | 激活字节 | 流式/token | s/token | tok/s |
|---:|---:|---:|---:|---:|
| 50% | 27.78 GB | 21.42 GB | 10.71 | 0.093 |
| 25% | 13.89 GB | 10.71 GB | 5.36 | 0.187 |
| 10% | 5.56 GB | 4.28 GB | 2.14 | 0.467 |
| 5% | 2.78 GB | 2.14 GB | 1.07 | 0.933 |

**1 tok/s 的盈亏平衡点是激活比例 ≤ 4.67%（约 1.30 B 激活参数）。**
也就是说：**即使它是 1/20 稀疏的 MoE，也只是刚够到 1 token/s**，
而且前提是路由从不打乱那 22.9% 的常驻份额 —— 路由是逐 token 的，这个前提站不住。

**判决对这个未知量稳健：dense 不可行，任何现实的 MoE 稀疏度也不可行。**

---

## 4. 量化能不能救：**这是换了一道题**

**`#114` 的 scope 写死了：「BF16 checkpoint weights are mandatory; quantization is excluded.」**
下面这张表回答 `#449` 的第 3 问，但它**不是对 #114 的回答** ——
量化后的模型是**另一个模型**，不是「同一个模型跑得慢一点」。

权重参数量 = `55563006776 / 2` = **27.78 B**。bpw 含各方案自带的 scale/zero-point：

| 方案 | bpw | 权重 | +KV@4k | +KV@32k | +KV@256k | 装进 11.84 GiB？ |
|---|---:|---:|---:|---:|---:|---|
| Q8_0 | 8.5 | 27.49 G | 27.74 G | 29.49 G | 43.49 G | **否** |
| Q6_K | 6.6 | 21.35 G | 21.60 G | 23.35 G | 37.35 G | **否** |
| Q5_K_M | 5.7 | 18.43 G | 18.68 G | 20.43 G | 34.43 G | **否** |
| Q4_K_M | 4.9 | 15.85 G | 16.10 G | 17.85 G | 31.85 G | **否** |
| MLX affine q4 g64 | 4.5 | 14.55 G | 14.80 G | 16.55 G | 30.55 G | **否** |
| Q3_K_M | 3.9 | 12.61 G | 12.86 G | 14.61 G | 28.61 G | **否** |
| **Q2_K** | 3.0 | 9.70 G | **9.95 G** | **11.70 G** | 25.70 G | **仅 4k/32k** |

**Q4 装不下。** 这是 `#449` 第 3 问里最容易想错的一格：
27.78 B 参数在 4.5 bpw 下是 14.55 GiB，**超过 11.84 GiB 可用量**，
也超过 16 GiB 物理内存一旦算上 OS 的 2.15 GiB wired。

**只有 Q2_K（3.0 bpw）能在短上下文下装进去**，代价是：

1. **精度**：27B 在 Q2_K 下的质量损失远大于 Q4，通常掉到比一个未量化的
   小模型还差。这是「换成另一个问题」最实在的地方。
2. **256K 终点仍然做不到**：KV 16 GiB 一项就超过 11.84 GiB，与权重比特数无关。
   **量化压缩不了 KV。** 要动 256K 必须同时量化 KV，那又是第三道题。
3. **这份量化权重不存在**：仓库记录的全部产物是 18 个 BF16 分片，
   revision `1d4bf0f2...` 没有任何已转换版本。
4. **而且在这台机器上做不出来**：量化要先读 51.75 GiB 源权重 + 写约 10 GiB 输出
   = 约 62 GiB 磁盘，**本机当前只剩 15 GiB**（见 §6）。

---

## 5. 什么条件下会变成可行

| 条件 | 够不够 |
|---|---|
| 本机 16 GB，任何软件手段 | **永远不够**，缺 39.91 GiB |
| 32 GB（M4 mini 顶配） | 可用约 23.7 GiB < 51.75 → **不够** |
| 48 GB | 可用约 35.5 GiB → **不够** |
| **64 GB（M4 Pro mini 顶配）** | 可用约 **47.4 GiB** < 51.75 → **连权重都装不下** |
| 64 GB + 提高 `iogpu.wired_limit_mb` 到约 56 GiB | 4k/32k BF16 **可以**；256K（需 67.75 GiB）**不行** |
| **96 GB** | 可用约 71.0 GiB ≥ 67.75 → **256K BF16 可行** |
| 128 GB | 宽裕 |

**关键一句：M4 代 Mac mini 最高 64 GB（M4 Pro），而 64 GB 默认配置连 51.75 GiB
权重都装不下。所以「换一台 Mac mini」解决不了 #114 ——
需要换产品线（96 GB 以上的 Mac Studio / MacBook Pro）。**

其它使之可行的路（都在改题）：
- 换更小的模型（约 ≤ 5 B BF16，或 ≤ 20 B 的 Q4）
- 放弃 BF16（见 §4，Q2_K 且仅短上下文）
- 放弃 256K 终点（但短上下文 BF16 在本机**同样不可行**，缺 40.16 GiB）

---

## 6. 顺带报两个已经变化的前提（owner 需要知道）

1. **磁盘已经放不下这个 checkpoint 了。**
   `targets/.../PREPARATION.md` 记录 2026-10-26 内部卷可用 **94.93 GiB**；
   **今天实测 `/System/Volumes/Data` 只剩 15 GiB**（460 GiB 中已用 415 GiB，97%）。
   51.75 GiB 的下载**现在无法落地**，而 START.md 里的
   「51.75 GiB checkpoint + 16 GiB KV + 6 GiB workspace + 20 GiB 底线」预算
   （合计约 94 GiB）**已经不成立**。
   这与可行性判决独立 —— 即使磁盘够，§2 的结论不变。
2. **Metal 单 buffer 上限 8.88 GiB。**
   256K 的 16 GiB KV **不能是单个 buffer**，必须切分。
   这不改变判决（切分是可做的），但 START.md 的账本里没有这一条。

---

## 7. 本轮没做的事 / 标「未知」的量

- 未下载权重、未加载模型、未取 Metal lock、未改任何源码、未建 campaign、
  未改动 `qwen38-*` 两个 target 的任何文件。
- **未知（且不影响判决）**：48 个非 full-attention 层的循环状态大小（只会让缺口更大）；
  该模型是否为 MoE（§3 已做敏感性，两种读法都不可行）；
  MLX / llama.cpp 是否支持 Qwen3.8 架构（物理上装不下，支持与否不改变判决）。
- **没有「需要进一步研究」。** 这一条判死了。

## 8. 复现

```bash
# 内存账（纯算术，无 I/O）
python -I ledger.py

# SSD 顺序读带宽：只读已有文件，F_NOCACHE 绕过 page cache，零写入
python -I ssdread.py <两个已存在的大文件>

# 缓存对照：同一文件的 400 MB 前缀，允许 page cache，连读四趟
python -I cachectl.py <同一个文件> 419430400

# 实测带宽代入账本
python -I verdict.py
```

三个脚本全文见下（本仓 `.gitignore` 只放行 `runs/*/RESULT.md` 与 `META.md`，
故内联，不另置文件）。

<details>
<summary><code>ledger.py</code> —— 内存账</summary>

```python
GiB = 1024 ** 3
GB = 10 ** 9

# 本机实测
HW_MEMSIZE = 17179869184              # sysctl hw.memsize
GPU_WORKING_SET = 12713115648         # Metal max_recommended_working_set_size
GPU_MAX_BUFFER = 9534832640           # Metal max_buffer_length
WIRED_NOW = 140700 * 16384            # vm_stat pages wired down × page size
RAM_BW = 120 * GB                     # M4 公布的统一内存带宽

# 官方 config（pinned revision），仓库已记录
WEIGHT_BYTES = 55563006776
LAYERS, FULL_ATTN_LAYERS = 64, 16
KV_HEADS, HEAD_DIM, BF16 = 4, 256, 2
NATIVE_WINDOW = 262144

HIDDEN = int(2.5 * GiB / (NATIVE_WINDOW * BF16))        # -> 5120
INTERMEDIATE = int(8.5 * GiB / (NATIVE_WINDOW * BF16))  # -> 17408
KV_PER_TOKEN = 2 * FULL_ATTN_LAYERS * KV_HEADS * HEAD_DIM * BF16   # 65536
DECODE_ACT = (HIDDEN + INTERMEDIATE) * BF16

for n in (4096, 8192, 32768, NATIVE_WINDOW):
    kv = n * KV_PER_TOKEN
    total = WEIGHT_BYTES + kv + DECODE_ACT
    print(n, total / GiB, (total - HW_MEMSIZE) / GiB,
          (total - GPU_WORKING_SET) / GiB)

# 流式下界：常驻 R = 可用 − KV − 激活，其余每 token 过盘
for n in (4096, 8192, 32768, NATIVE_WINDOW):
    kv = n * KV_PER_TOKEN
    resident = min(max(0, GPU_WORKING_SET - kv - DECODE_ACT), WEIGHT_BYTES)
    stream = WEIGHT_BYTES - resident + (kv if kv > GPU_WORKING_SET else 0)
    print(n, stream / GB)
```
</details>

<details>
<summary><code>ssdread.py</code> —— SSD 顺序读，<code>F_NOCACHE</code>，零写入</summary>

```python
import fcntl, os, sys, time

F_NOCACHE = 48        # macOS fcntl：不要保留这些页
CHUNK = 1 << 20

def read_once(path, nocache=True):
    fd = os.open(path, os.O_RDONLY)
    try:
        if nocache:
            fcntl.fcntl(fd, F_NOCACHE, 1)
        total, start = 0, time.perf_counter()
        while True:
            block = os.read(fd, CHUNK)
            if not block:
                break
            total += len(block)
        return total, time.perf_counter() - start
    finally:
        os.close(fd)

paths = sys.argv[1:]
for attempt in (1, 2, 3):
    gb, gt = 0, 0.0
    for path in paths:
        total, elapsed = read_once(path, nocache=True)
        gb += total
        gt += elapsed
    print(attempt, gb, gt, gb / 1e9 / gt)
```
</details>

<details>
<summary><code>cachectl.py</code> —— page cache 对照（证明上面读的是盘）</summary>

```python
import os, sys, time

CHUNK = 1 << 20

def read_once(path, limit):
    fd = os.open(path, os.O_RDONLY)
    try:
        total, start = 0, time.perf_counter()
        while total < limit:
            block = os.read(fd, min(CHUNK, limit - total))
            if not block:
                break
            total += len(block)
        return total, time.perf_counter() - start
    finally:
        os.close(fd)

path, limit = sys.argv[1], int(sys.argv[2])
for attempt in (1, 2, 3, 4):
    size, elapsed = read_once(path, limit)
    print(attempt, elapsed, size / 1e9 / elapsed)
```
</details>

<details>
<summary><code>verdict.py</code> —— 实测带宽代入账本 + MoE 敏感性</summary>

```python
GiB, GB = 1024 ** 3, 10 ** 9
B_SSD = 2.00 * GB                  # 实测：1.999 / 2.011 / 2.000
WEIGHT_BYTES = 55563006776
HW_MEMSIZE, GPU_WORKING_SET = 17179869184, 12713115648
KV_PER_TOKEN = 65536
HIDDEN, INTERMEDIATE, BF16 = 5120, 17408, 2
DECODE_ACT = (HIDDEN + INTERMEDIATE) * BF16

for n in (4096, 8192, 32768, 262144):
    kv = n * KV_PER_TOKEN
    resident = min(max(0, GPU_WORKING_SET - kv - DECODE_ACT), WEIGHT_BYTES)
    stream = WEIGHT_BYTES - resident + (kv if kv > GPU_WORKING_SET else 0)
    seconds = stream / B_SSD
    print(n, stream / GB, seconds, 1 / seconds)

# MoE 敏感性：常驻份额按比例命中激活集（对 MoE 最有利的读法）
resident_frac = GPU_WORKING_SET / WEIGHT_BYTES          # 22.9%
for frac in (0.50, 0.25, 0.10, 0.05):
    stream = WEIGHT_BYTES * frac * (1 - resident_frac)
    print(frac, stream / GB, stream / B_SSD)
print("break-even for 1 tok/s:",
      B_SSD / (1 - resident_frac) / WEIGHT_BYTES)       # 4.67%
```
</details>
