# META — qwen38-27b-16gb-paper-verdict-20261116（第 93 轮 / #449，判 #114 的生死）

- round: 93
- issue: #449（判定对象 #114）
- kind: **paper-feasibility / archive_only**
- **device_runs: 0** —— 本文件在任何测量之前推送
- base: `06846ba0`
- target: `qwen38-27b-m4-16gb-local-bf16-256k`（不改该 target 任何文件）
- 预算：零 GPU、零 Metal lock、零模型加载；**只有一次只读 SSD 顺序读测量**

## 这一轮判什么

`#114` 问 Qwen3.8-27B **BF16** 能否在 M4 Mac mini / **16 GiB** 上推理，
并且 #114 自己写死的终点是 **262144 token 上下文**。

权重 51.75 GiB 对物理内存 16 GiB —— 这不是调优问题，是**物理可行性**问题。
先在纸面判，判死就不上机。

## 已固定的输入（不是这一轮算出来的，是仓库里已钉住的）

来自 `targets/qwen38-27b-m4-16gb-t7-bf16-256k/PREPARATION.md`，
对应官方 `config.json` 的 pinned revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`：

| 量 | 值 | 来源 |
|---|---|---|
| 18 个 safetensors 分片声明总字节 | `55563006776` = 51.75 GiB | HF API，已记录 |
| 层数 / full-attention 层数 | 64 / 16 | 官方 config |
| KV heads / head_dim | 4 / 256 | 官方 config |
| 原生窗口 | 262144 | 官方 config |
| 256K 全注意力 BF16 KV | `17179869184` = 16 GiB | 同上，已在 target 里算过 |

本轮在此之上只做**除法**（推出 `hidden=5120`、`intermediate=17408`、
每 token KV = 64 KiB），不引入任何新的模型假设。

## 本机读数（只读 sysctl / Metal 属性查询，无 kernel dispatch、无锁）

| 量 | 值 |
|---|---|
| `hw.memsize` | 17179869184 = 16.00 GiB |
| Metal `max_recommended_working_set_size` | 12713115648 = **11.84 GiB** |
| Metal `max_buffer_length` | 9534832640 = 8.88 GiB |
| `vm_stat` wired down（当下） | 2.15 GiB |
| `vm.swapusage` total | 6.00 GiB |

**11.84 GiB 才是实际可用的上限，不是 16 GiB。**

## 唯一要实测的量

internal SSD 的**顺序读带宽** `B`。

- 方法：对**已存在**的两个 safetensors 分片（合计 8.45 GiB）做 `F_NOCACHE`
  顺序读，绕过 page cache；**不写任何文件**。
- 为什么不写测试文件：本机 `/System/Volumes/Data` 当前**只剩 15 GiB**
  （10 月记录是 94.93 GiB）。写 4 GiB 测试文件会压到 11 GiB，
  越过本仓「磁盘 < 12 GiB 不落盘」的红线。改成只读既合规又更贴题
  —— 要测的本来就是「从内部 SSD 读模型分片」。
- 交叉验证：同一组文件再用 `dd bs=1m` 跑一次。

## 预登记的判据（测之前写死，事后不改）

纸面已算出：decode 每 token 必须跨 SSD 的权重字节数（取**最宽容**的一档，
4k 上下文、把 11.84 GiB 全给权重）= **43.12 GB/token**。

所以：

```
B >= 43.12 GB/s   →  4k 档能到 >= 1 tok/s  →  结论必须写「可行（极慢）」，给配置与时间
B <  43.12 GB/s   →  结论写「不可行」，并给出 1 tok/s 还差多少倍
```

另外两个参照点一并写死，防止事后挑一个好看的：

- 「可接受」的交互下界取 **10 tok/s** → 需要 `B >= 431.2 GB/s`
- 本机统一内存带宽 120 GB/s（Apple 公布值）是一个物理天花板参照：
  SSD 不可能快过它替代的那块内存。

**无论 `B` 测出多少，上面的除法照做，不换分母。**

## 不做的事

- 不下载 51.75 GiB 权重（当前磁盘也放不下：剩 15 GiB）
- 不改任何源码、不建 campaign、不碰 `qwen38-*` 两个 target 的文件
- 不碰 GPU、不取任何 Metal lock
- 若结论是不可行，**不写「需要进一步研究」**，直接给硬数
