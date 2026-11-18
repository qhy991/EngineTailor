---
run: chunk-step-ulp-20261119
issue: 557
round: 126
kind: 诊断（只测不改：逐 op 归因 + 可修性 + 替代验证规则）
device_runs: 6
device_time: CPU 3 次（每次 ~10–15 s，其中引擎加载 9.8 s）；GPU 3 次（每次 ~4 s，锁内）；总 < 1 min
lock_held: /tmp/enginetailor-metal.lock + ~/.cache/enginetailor/metal-measure.lock（仅 GPU 的 3 次）
base: cc75f1e4
verdict: 首个分歧 = 第 0 层 conv 的 in_proj matmul；相同输入下 conv/SDPA/norm 逐位相同。2 ulp 是 bf16 matmul 的 M=1 GEMV vs M>1 GEMM 内核分裂的级联，不是批量归约定律。现成 MLX 内核下严格投机不可做；唯一可修路径是共享的按行同序多行内核（内核工程）。
date: 2026-11-19
---

# META — 第 126 轮：chunk≠step 的 2 BF16 ulp 归因

## Scope

- 目标：LFM3-1.7B lane（MLX 0.31.2，bf16），branch `origin/agent/lfm3-prompt-lookup`
  （tip `b5185ee3`）；该 lane 的源码不在 `main`。
- 只做诊断：不改 `enginetailor/`、oracle、gate、workload、默认开关；无候选、无 e2e、无 gate 重跑。
- CPU 与 GPU 都测，因为 #548 的 4.38e-1 / 7.03e-3 是在 **MLX CPU device** 上取的
  （`runs/lfm3-prompt-lookup/RESULT.md` §2），生产引擎默认走 GPU。两者结论相同（首因是
  matmul），但 CPU 的 M>1 内核还额外损失精度（§2.2）。

## Source / artifact binding

| artifact | sha256 |
|---|---|
| `enginetailor/models/lfm3/runtime.py` (branch) | `727d06414ae596f6115f7b4f7a50d1ddb9415a7e6ab68c6e53ed0c303a64aaea` |
| `enginetailor/models/lfm3/lookup.py` (branch) | `f8fa4c55beef6a6bdea6564ecd8f80728b1aca63ce9f3150b2e00b8379aa85ae` |
| `enginetailor/models/lfm3/bench_lookup.py` | `31661eee3b263f335d5236e17046cb549542a4aa2300b23efa4c16964d171b2a` |
| `enginetailor/models/lfm3/contract.py` | `11c5a840d31933c1533b732d2a3e1700e3364263086b91b26e387de362e26ea3` |

- MLX `0.31.2`（lane venv `~/lfm3-lane/.venvs/lfm3`），权重
  `weights-local/LFM3-1.7B/model.safetensors`（3,457,635,448 B，286 tensors）。
- 源码引用：MLX v0.31.2 `mlx/backend/metal/matmul.cpp`（`min(M,N)==1 → gemv`，L1282–1283；
  split-K 条件 L923–925）；`mlx/backend/cpu/matmul.cpp` + `gemms/bnns.cpp` +
  `MLX_BUILD_ACCELERATE`（CMake L76）。

## Probes and receipts

| probe | purpose |
|---|---|
| `probe_ops.py` | 10 条投影 + tied lm_head + norm + SDPA + conv，相同输入下 chunk 形 vs step 形 |
| `probe_layers.py` | 逐层 `(x_in, normed, op)`，找首个分歧层/行 |
| `probe_accuracy_sdpa.py` | 对 fp64 正确值的偏差；SDPA 的 KV 长度扫描 40→512 |

| receipt（本地 archive，不提交） | sha256 |
|---|---|
| `runs/chunk-step-ulp-20261119/receipts/attrib_cpu.json` | `7a7ba1596b9ee16b8155ab7ab223123df1a293aa5f09adc9321e54e400b0b3dd` |
| `runs/chunk-step-ulp-20261119/receipts/attrib_gpu.json` | `6c3574b69613f3f84c099d9100c01315c8bc45052075b86777d40231b804b804` |
| `runs/chunk-step-ulp-20261119/receipts/extra_cpu.json` | `4125342571d834e3830517b7021e9488c4d985f9c1124823dd3ee80f0439521a` |
| `runs/chunk-step-ulp-20261119/receipts/extra_gpu.json` | `94cec4f789b666e4d8eb16056565b9f89f93553619c936a45400bee93162e251` |
| `runs/chunk-step-ulp-20261119/receipts/layers_cpu.json` | `c68a1017511447c5d8a2ea93507b6d46aee96e55c4951e79235f9e8bb73c49cb` |
| `runs/chunk-step-ulp-20261119/receipts/layers_gpu.json` | `fcb907125df5b7b3867f859fbeabc8d3bb36abb93d657ae2bbc049abb5728e52` |

Receipt 是可再生成的测量输出，按 `docs/ARCHIVE.md` 不提交 Git；上表是本地
`runs/chunk-step-ulp-20261119/receipts/` 的副本。运行命令与设备选择见
[`experiments/chunk-step-ulp-20261119/README.md`](../../experiments/chunk-step-ulp-20261119/README.md)。

## Host state

- Apple M4 / 16 GiB / macOS 27.0.1；测量时 load 2.56、swap used 601.69 MB / 2048 MB；
  无 `ef3_round` / MLX 进程；两把 Metal 锁空闲。
- GPU 三次都通过 `orchestrate/lock_run.py --acquire-order argument --acquire-timeout 120`
  取得两把锁；`probe_ops.py --device gpu` 的锁内墙钟 4 s（17:03:19→17:03:23 UTC）。

## 限制

见 RESULT §7：单 prompt/单 draw、T=8、只测 bf16、SDPA 只到 KV=512、无性能窗口、
CPU 的精度结论依赖安装的 BNNS 版本。没有生产代码改动。
