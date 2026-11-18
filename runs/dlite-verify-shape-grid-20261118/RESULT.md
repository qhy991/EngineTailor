---
slug: dlite-verify-shape-grid-20261118
title: dlite verify 前向形状网格（#524）
verdict: INCOMPLETE（ctx 4096 只有 1 个有效进程，D1–D4 按预注册规则 NOT_JUDGED；ctx 512 完整）
device_runs: 3 次启动，11 个模型进程（有效 3 个）
gate: NOT_RUN（无候选，不声称任何验收）
cell: qwen35-dlite-m4
issue: '#524'
summary: ctx 4096 的两个进程方向各用掉一次重跑仍只剩 1 个有效进程，G2 又在 (4,8) 作废批量点，D1–D4 按 META 不判。ctx 512 完整且分段对账在 1.1% 内：verify 成本是 M=B·R 的阶跃函数，M≤8 约 90–96 ms，M≥16 约 150–165 ms，阶跃全部落在投影 GEMM（76→132 ms，94→54 GB/s）；GDN 与 SDPA 不承担逐行成本；投影绝对值 76.1 ms 支持 dlite-batch-verify。
---

# RESULT：dlite verify 前向形状网格

预注册：`runs/dlite-verify-shape-grid-20261118/META.md`（`4a0d454`，`device_runs: 0`，先于设备推送）。
探针：`probe/dlite_verify_shape_grid.py`，测试：`tests/test_dlite_verify_shape_grid.py`。
探针源码在任何设备运行之前推送（`43add1b0`）。设备上实际运行的是 `6d08adca`，
它只把模型加载换到 CPU stream（理由见第 4 节），没有改阈值、网格或规则。
不改 `enginetailor/`，不加载 Core ML，不产生候选，不主张任何 e2e 收益。

## 0. 结论

1. **判定：D1–D4 全部 NOT_JUDGED。** META §1 要求每个点取两个进程中位数的均值，判定只用 ctx 4096。
   ctx 4096 的正序进程和逆序进程各作废一次、各重跑一次，最后只剩正序重跑一个有效进程（第 3 节）。
   另外 G2 在 ctx 4096 的 (4,8) 点上一致率 30/32 = 0.9375 < 0.99，两个进程结果相同，
   所以即使有第二个进程，ctx 4096 的批量点也按 G2 作废，D2 在 4096 上不可判。
2. **ctx 512 完整，数字本身很清楚**（META 要求同样报告，但不参与判定）：
   verify 成本是总行数 M = B·R 的阶跃函数，与 M 在 B 和 R 之间怎么分无关。
   M ≤ 8 时 89–96 ms，M = 12 时 105 ms，M ≥ 16 时 151–164 ms。(1,16)、(2,8)、(4,4) 分别是 151.6、152.5、154.7 ms。
3. **阶跃全部在投影 GEMM 里。** 投影分段在 (1,1) 与 (1,8) 都是 76.1 ms（7.14 GB 上 94 GB/s），
   在 (1,32) 和 (4,8)（都是 M = 32）是 132.2 与 130.5 ms（54 GB/s）。
   (1,8)→(1,32) 整前向涨 67.8 ms，其中投影 56.1、lm_head 6.6、GDN 2.7、SDPA 0.7。
   四段之和与整前向在四个形状上相差 −0.6% 到 +1.1%。
4. 把单进程数据当描述看（不判），ctx 4096 与 512 指向同一方向：m_hi ≈ 3.1 ms/行，T(2) ≈ 1.18，
   投影分段承担 68% 的逐行斜率，(1,8) 投影 76.0 ms。

## 1. 运行与环境

| 项 | 值 |
|---|---|
| 主机 | `haiyan-mac-mini`（Apple M4，16 GB），uptime 9:32，load1 3.33，swap used 397 MB，thermal 0，磁盘 15.4 GiB（预检通过） |
| 环境 | `/Users/haiyan-mini/Agent4Kernel/clef-m4-env`（MLX 0.32.3，mlx-lm 0.32.0，与 CALIBRATION 相同；未安装、未修改任何东西） |
| target | `/Users/haiyan-mini/Agent4Kernel/models/Qwen3.5-4B-851bf6e`（软链到 T7 外置盘 exFAT），`contract.model_identity(full=True)` 全部权重哈希通过 |
| draft | `/Users/haiyan-mini/Agent4Kernel/models/Qwen3.5-4B-DLite-bf98d74`，只读 `config.json` 取 12 个 tap 层号，不加载 draft 权重 |
| 锁 | 一条外层 `orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock --lock /tmp/enginetailor-metal.lock --acquire-order argument --acquire-timeout 600` |
| 守卫 | 每个进程一个 `window.run_guarded`：心跳 30 s，硬超时 1200 s，RSS 上限 12 GB，其余为 `window.py` 默认（swap 增长 512 MB 即停） |
| 设备墙钟 | 启动 1：00:44:02–约 00:44:30Z；启动 2：00:44:37–00:51:10Z；启动 3：00:53:23–01:40:28Z。合计约 54 min ≤ 75 min |

输入：按 META，prompt ≥ ctx + 32 的 case 按 id 字母序取前 B 个。
ctx 512 取到 `agent-16384/32768/4096/8192`，ctx 4096 取到 `agent-16384/32768/8192`、`documents-16384`。
**这些 agent case 的前缀相同。** ctx 512 时 4 条序列的前 544 个 token 完全一样，ctx 4096 时 4 条里有 2 条一样。
计时不受影响（META 的前提就是 token 内容不影响计时），但 G2 在 512 上实际只比了一条序列。规则照写执行，没有换 case。

## 2. Receipt

全部在 mini 的 `~/Agent4Kernel/EngineTailor-research-archive/dlite-verify-shape-grid-20261118/`。

| 文件 | sha256 | 内容 |
|---|---|---|
| `window.json` | `08507e0214a88a026eb8d7d476cdc52859fe00b4c3f7b9d973e14792cf4842eb` | 启动 3 驱动：commit、全量哈希、预检、每个进程的守卫 receipt 与作废原因 |
| `window.log` | `b4c24a20a8d1f754337a0c4d7bb4b38d3bd223489c0b4b4846de68054edce2c4` | 启动 3 驱动输出 |
| `summary.json` | `e5f7ddc7b310515681c07d9e26e08116b2a833a8aac221216e5f28eb0d80c38d` | 点表与判定（`--summarize` 从 receipt 重算，本地复算逐字节相同） |
| `ctx512-fwd-rerun.json` | `888a88462ad5ee2b3524aa39f4169bb79b45d38b972a81a356a4b55c6a69e898` | 有效 |
| `ctx512-rev-rerun.json` | `bde27ee43c1b2ebe798f5503221d5d8108c5cae5c7feed92bbe0bd157c0f61e3` | 有效 |
| `ctx4096-fwd-rerun.json` | `3af74500e083f19ab6c3b1e8fae2319e582d79d6eca746f51f935f05fe05b112` | 有效（ctx 4096 唯一） |
| `ctx512-rev.json` | `2ed224961dbb109812199eae9dbd863ff3d0ea929232eaf50ca15d7760e4688d` | VOID（锚点漂移） |
| `ctx4096-rev.json` | `8625826264d67ce7c4a93e61699a854875b53654f38ce6e091c95a9cac354218` | VOID（锚点漂移） |
| `launch.txt` | `888b27acd14f42228c4cbaceeaf7e2aa97e2024645ae5a7d2803d8a255883f1c` | 启动 3 时间 |
| `launch1-aborted.txt` | `b7cabc7e2394a422ac9f4de4c75c9a5967975c8e3cb34ae790da6d8a498c6355` | 启动 1 说明 |
| `launch1-aborted.log` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 空 |
| `launch2-void/window.json` | `bedd6324cd412774425be37ac71e51f83cb0d655bff2fdbfc263d2248d1b2264` | 启动 2 驱动 |
| `launch2-void/window.log` | `c33085b8de9467fa265d330c95deda1c28b753bbb8654bc679920ab44de3e4b2` | 启动 2 驱动输出 |
| `launch2-void/NOTE.txt` | `38d16da72e7448ff7e040aae91402016a1ce72916bdccd0d47fc2bcba96e1157` | 启动 2 说明 |
| `launch2-void/launch.txt` | `3032cebb09594da871823c4896305fcc612dc45d3eb81c1e86c7585d6a59dcf4` | 启动 2 时间 |
| `launch2-void/guard/ctx512-fwd{,-rerun}.stderr.log` | `f466ddc9f70f0535bbacc0ff146d87ba2c87e796a4607fdcabb11d9d2b27abfa`（两份相同） | Metal GPU timeout 回溯 |
| `launch2-void/guard/ctx512-fwd.heartbeat.jsonl` | `060f2bfc5bcc5d6aaf9c5f64bd45909cd88df7fff8717847a3f23b6fc74c9500` | |
| `launch2-void/guard/ctx512-fwd-rerun.heartbeat.jsonl` | `c12550731b2b62b1165d404259fd0fff7af40bacd2748526c1f7f892da1de70a` | |
| `guard/ctx512-fwd.heartbeat.jsonl` | `f9238030708ef33ac991a3f37f1139f38bae68b803629537117d03000369bb40` | |
| `guard/ctx512-fwd.stdout.log` | `4e5107eeff864c6058176825d93084fcf003aa571d09e31fa8295a5340a9664a` | |
| `guard/ctx512-fwd.stack.txt` | `416bde132509802475f8f8fe7e8ea15db0b54a5433c33bf424336a680f1fb67e` | 守卫停进程前的栈采样 |
| `guard/ctx512-fwd-rerun.heartbeat.jsonl` | `30fa600d2e0bd5509d3f986125773935875a8a7f4db3b025cb89ab479c2a9834` | |
| `guard/ctx512-fwd-rerun.stdout.log` | `ff5fb144f63b38a5f40cc09920889c90a5a30704d80dec2f95d205379583ef90` | |
| `guard/ctx4096-fwd.heartbeat.jsonl` | `3120b2d0c8e5b41adf4386c9f16158a984063d706c245d18e2ad42b4b16c5003` | |
| `guard/ctx4096-fwd.stack.txt` | `f44d815cd55ad75670f68b3a779c4fafef8c3aff95a824f7f35138c977a5ac1f` | |
| `guard/ctx4096-fwd-rerun.heartbeat.jsonl` | `2a1e21e0d81440b9870d7c7f5c14a469e1ab4940ee144e4792d873dada4b6b39` | |
| `guard/ctx4096-fwd-rerun.stdout.log` | `5985dd62e38f131c47a56c56da6242a228f191ea09c120d8a096d7f8099e822d` | |
| `guard/ctx512-rev.heartbeat.jsonl` | `02dfd0a2c82d6eade26ba03622a3c3fc24bb82dae5d26ec2e9e3bcc4be0dfa02` | |
| `guard/ctx512-rev.stdout.log` | `c65404ed05a135c355e82492751f6ef5b520e027abbaf4249c828f91bde09ba4` | |
| `guard/ctx512-rev-rerun.heartbeat.jsonl` | `b0967e60a257d4223592dad6103cb6ae060518eb688ce8f907be05ac02b4b6db` | |
| `guard/ctx512-rev-rerun.stdout.log` | `2a05b6702fba64f705c3a9175c97971cd49b76f2125de4f254df64d3bb7e38a9` | |
| `guard/ctx4096-rev.heartbeat.jsonl` | `88ad8a3a15aa1488fb05f3b64bab8793a266806d5b4a189873c06ae63fad0153` | |
| `guard/ctx4096-rev.stdout.log` | `cd1df2c4adceb0205e98b797b9154a03ba260b71ff20f93ca5195e810e990414` | |
| `guard/ctx4096-rev-rerun.heartbeat.jsonl` | `45d78109a36de589dd023cd005aee2af6c6a7863f0d1f14f8b39e47640b0eb4b` | |
| `guard/ctx4096-rev-rerun.stack.txt` | `8e12dc049ba764d15fbef69a48e2d4f8548b55b1b265909d815f674ba0b02cf5` | |

其余文件（各进程的空 stderr、被停进程的空 stdout）的 sha256 都是空文件的 `e3b0c442…b855`。

复算：

```bash
python3 probe/dlite_verify_shape_grid.py --summarize --archive <archive>   # 重写 summary.json
python3 -m unittest tests.test_dlite_verify_shape_grid                      # 17 个 CPU 测试
```

## 3. 作废的进程

每个作废进程按 META §3 重跑一次（驱动自动执行），重跑之后不再重跑。

| 启动 | 进程 | 结果 | 原因 |
|---|---|---|---|
| 1 | — | 停止，无模型进程 | worker 发现 zsh 的 BG_NICE 让驱动以 nice 5 启动，在权重哈希阶段停掉，改用 bash 以 nice 0 重启。未到预检，未加载模型 |
| 2 | ctx512-fwd | VOID | `mlx_lm.load` 的 `mx.eval` 报 `kIOGPUCommandBufferCallbackErrorTimeout`，未进入测量 |
| 2 | ctx512-fwd-rerun | VOID | 同上 |
| 2 | ctx4096-fwd | worker 停止 | 加载阶段停掉，改代码后重启整个窗口 |
| 3 | ctx512-fwd | VOID | 守卫：swap 增长 1046 MB > 512 MB（第 5 项测完时） |
| 3 | ctx512-fwd-rerun | **有效** | 锚点 96.49 → 99.34 ms，漂移 2.96% |
| 3 | ctx4096-fwd | VOID | 守卫：swap 增长 795 MB > 512 MB（setup 阶段，未出数据） |
| 3 | ctx4096-fwd-rerun | **有效** | 锚点 100.37 → 101.53 ms，漂移 1.16% |
| 3 | ctx512-rev | VOID | 锚点 100.64 → 96.67 ms，漂移 3.94% > 3% |
| 3 | ctx512-rev-rerun | **有效** | 锚点 97.50 → 96.37 ms，漂移 1.16% |
| 3 | ctx4096-rev | VOID | 锚点 100.87 → 104.94 ms，漂移 4.04% > 3% |
| 3 | ctx4096-rev-rerun | VOID | 守卫：swap 增长 524 MB > 512 MB（setup 阶段，未出数据），重跑额度已用完 |

三个有效进程里，G1 都逐位相等（logits 与 tap，max|Δ| = 0），G3 在每个整前向点上都逐位相等，
每个点的 swapout 增量都是 0，MLX 峰值 10.9 GB（512）与 11.9 GB（4096），采样 RSS 最高 4.8 GB。

**两类作废怎么解释。**

- swap 增长：三次都发生在加载结束、setup 开始之后（心跳显示 swap 在这一段从约 1.4 GB 跳到 2.3 GB），
  也就是本进程把占用推到 11–12 GB 的时候。16 GB 主机上还有别的 lane 常驻，被换出去的是别人的页。
  第一个进程把别人的页换出去之后，紧接着的重跑往往就过线以下。这是本探针自己的工作集，不是外部压力。
- 锚点漂移：每个点 30 次重复的 IQR 是 1.3–3 ms（约 2–3%），锚点阈值 3% 与单点噪声同一量级。
  两个逆序首跑超线的方向相反（512 结尾更快，4096 结尾更慢），不是单调的热或缓存效应。

## 4. 启动 2 的修改：CPU stream 加载

target 快照在 T7 外置盘（exFAT，FSKit）上。启动 2 的两个 ctx512-fwd 进程都在 `mlx_lm.load` 的
`mx.eval(model.parameters())` 里报 Metal command buffer timeout，那时还没有任何测量。
`6d08adca` 把 `load` 包进 `mx.stream(mx.cpu)`：读文件与 sanitize 的少量算子（conv1d 换轴、norm 权重 +1）在 CPU 上做，
加载后的数组在统一内存里，前向照常跑在 GPU 默认 stream。启动 3 的加载每次 216–217 s，没有再超时。

这与生产 `Engine` 的加载路径不同。差别只在 sanitize 那几个逐元素算子由 CPU 还是 GPU 计算，
两边是否逐位相同**没有验证**。G1 和 G2 都在同一进程内比较，不受这个差别影响；计时也不受影响，因为前向读的是同样形状和 dtype 的权重。

## 5. 数据

### 5.1 ctx 512（两个有效进程，点值 = 两进程中位数的均值）

| B | R | M | v (ms) | 正序 / 逆序中位 | 差 | IQR |
|---|---|---:|---:|---|---:|---|
| 1 | 1 | 1 | 90.81 | 90.49 / 91.13 | −0.64 | 2.77 / 2.38 |
| 1 | 2 | 2 | 88.88 | 88.81 / 88.95 | −0.14 | 2.66 / 2.43 |
| 1 | 4 | 4 | 89.82 | 89.77 / 89.87 | −0.10 | 2.14 / 2.94 |
| 1 | 8 | 8 | 95.78 | 95.12 / 96.44 | −1.31 | 1.32 / 2.54 |
| 1 | 12 | 12 | 104.60 | 104.51 / 104.69 | −0.17 | 2.70 / 1.65 |
| 1 | 16 | 16 | 151.56 | 148.08 / 155.04 | −6.96 | 0.65 / 0.51 |
| 1 | 24 | 24 | 161.04 | 159.91 / 162.16 | −2.25 | 2.00 / 0.89 |
| 1 | 32 | 32 | 163.53 | 163.34 / 163.73 | −0.38 | 0.72 / 2.80 |
| 2 | 1 | 2 | 90.56 | 90.46 / 90.67 | −0.21 | 2.85 / 2.60 |
| 2 | 4 | 8 | 96.44 | 96.27 / 96.61 | −0.34 | 2.69 / 1.79 |
| 2 | 8 | 16 | 152.45 | 156.47 / 148.44 | 8.04 | 0.58 / 0.86 |
| 4 | 1 | 4 | 93.79 | 93.32 / 94.26 | −0.94 | 2.58 / 4.60 |
| 4 | 4 | 16 | 154.71 | 159.50 / 149.92 | 9.58 | 0.77 / 0.72 |
| 4 | 8 | 32 | 164.42 | 169.76 / 159.08 | 10.67 | 0.61 / 0.58 |

分段（ms，两进程均值；`glue_*` 是串联用的零值依赖本身的成本，分段值含它，未扣除）：

| 形状 | 投影 | GDN | SDPA | lm_head | 四段和 | 整前向 | 差 | glue 投影/GDN/SDPA |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| (1,1) | 76.07 | 1.67 | 0.59 | 13.49 | 91.83 | 90.81 | +1.1% | 1.62 / 0.39 / 0.27 |
| (1,8) | 76.10 | 2.05 | 1.51 | 16.81 | 96.46 | 95.78 | +0.7% | 1.63 / 0.41 / 0.28 |
| (1,32) | 132.17 | 4.73 | 2.24 | 23.42 | 162.56 | 163.53 | −0.6% | 2.17 / 0.42 / 0.27 |
| (4,8) | 130.51 | 5.58 | 4.94 | 23.40 | 164.43 | 164.42 | 0.0% | 2.24 / 0.45 / 0.30 |

G2（512）：每个批量点 B·R 个位置全部一致，max|Δlogit| 0.156–0.438。

### 5.2 ctx 4096（只有正序重跑一个有效进程；全部点 VOID，下表只作描述）

| B | R | 有效进程中位 | 作废的逆序首跑中位（锚点漂移 4.04%） |
|---|---|---:|---:|
| 1 | 1 | 93.86 | 98.41 |
| 1 | 2 | 91.71 | 96.72 |
| 1 | 4 | 92.62 | 97.93 |
| 1 | 8 | 100.41 | 105.83 |
| 1 | 12 | 116.72 | 122.07 |
| 1 | 16 | 166.58 | 170.56 |
| 1 | 24 | 172.92 | 177.88 |
| 1 | 32 | 174.72 | 180.07 |
| 2 | 1 | 100.88 | 99.76 |
| 2 | 4 | 107.73 | 108.78 |
| 2 | 8 | 170.00 | 170.38 |
| 4 | 1 | 105.76 | 99.09 |
| 4 | 4 | 168.28 | 168.16 |
| 4 | 8 | 190.18 | 184.46 |

分段（有效进程）：投影 81.49 / 76.02 / 133.68 / 133.67，GDN 2.30 / 2.09 / 4.04 / 5.63，
SDPA 2.27 / 5.49 / 13.38 / 21.55，lm_head 13.21 / 16.87 / 24.23 / 24.36（依次为 (1,1)、(1,8)、(1,32)、(4,8)）。
四段和对整前向 +5.8%、+0.1%、+0.3%、−2.6%。

G2（4096）：(4,8) 点上 `agent-16384` 与 `agent-32768`（同一序列）各有 1 个位置 top-1 与单独前向不同，30/32 = 0.9375，
max|Δlogit| 0.375；作废的逆序进程给出完全相同的结果。其余批量点全部一致。按 G2，ctx 4096 的批量点全部作废。

## 6. 判定（D1–D4）

| 判定 | 预注册结果 | 不判时的描述值（不是判定） |
|---|---|---|
| D1 树形重开 | **NOT_JUDGED**（ctx 4096 每个点只有 1 个有效进程） | 512：m_hi = 2.954 ms/行，rep bootstrap 95% CI [2.937, 2.979]；4096 单进程：3.107 [3.075, 3.133]。两者都远在 1.3869 之上 |
| D2 并发空间 | **NOT_JUDGED**（同上；且 G2 作废 4096 批量点） | 512：T(2) = 1.257，T(4) = 2.330；4096 单进程：1.181 / 2.112。按阈值都落在 CLOSED 一侧 |
| D3 逐行成本来源 | **NOT_JUDGED** | 512：整前向斜率 2.469 ms/行；投影 1.945（79%），lm_head 0.309（13%），GDN 0.102（4%），SDPA 0.047（2%）。批量逐行等价边际 (v(2,8) − v(1,8)) ÷ 8 = 7.08 ms，不小于 0.5 × m_hi |
| D4 对账 | **NOT_JUDGED** | 512：四个形状对账 −0.6% 到 +1.1%；(1,8) 投影 76.10 ms = 1.039 × 73.2 ms 字节下界，未触发计时缺陷条款；与 `dlite-batch-verify`（74–78 ms）一致，与 `dlite-verify-split` 的 57–60 ms 不一致 |

关于 D1 的 CI：META 规定按重复重采样，这只反映每个进程内 30 次重复的抖动，不含进程间差异。
512 的 (1,16) 两进程中位相差 7 ms，比 CI 宽得多。所以 CI 很窄不等于 m_hi 的不确定性很小。
不过 m_hi 与 1.3869 的距离（约 1.6 ms/行）远大于任何一种读法的不确定性。

## 7. 这些数字测到了什么

**限制它的是什么。** 投影在 M ≤ 8 时读 7.14 GB 用 76 ms，94 GB/s，贴着 97.5 GB/s 的 DRAM 读上限，这一段是带宽受限。
M = 32 时同样的字节用 132 ms，54 GB/s。这时的算量是 2 × 32 × 3.57 G 参数 ≈ 228 GFLOP，
按 3.1 TFLOPS 峰值约 74 ms，所以 132 ms 既不是带宽受限也不是算力受限，是 kernel 效率问题（1.73 TFLOPS，峰值的 56%）。
`runs/dlite-batch-verify` 在 M = 64 测到 48–55 GB/s，与这里一致。
整前向的阶跃落在 M = 12 与 M = 16 之间，且只依赖 M：(1,16)、(2,8)、(4,4) 三个点相差不到 3%。
据此推断 MLX 0.32.3 的 bf16 matmul 在这两个 M 之间换了 kernel 路径。这是推断，没有观测 dispatch。

**是不是测到了想测的东西。** 三条证据说明是：

1. 分段之和与整前向在 512 的四个形状上相差不到 1.1%，分段没有漏掉或多算工作；
2. 投影在 (1,1) 与 (1,8) 几乎相同（76.07 与 76.10 ms），与 `dlite-batch-verify` 的 M=8/M=1 = 1.020 一致；
3. lm_head 在 (1,1) 13.5 ms，1.27 GB 上约 94 GB/s，与投影的带宽一致。

因此 #523 第 4 节的「BF16 免费行到 R* ≈ 32」在这个栈上不成立：免费行只到 M ≈ 12，
之后不是算力墙，而是一个 kernel 台阶。它同时卡住了树形（R > 12）和批量（B·R > 12）两条路。

## 8. 预测对账（META §5）

| # | 预测 | 结果 | 对错 |
|---|---|---|---|
| 1 | v(1,1) ≈ 90 ms，高于 86 ms 字节下界 | 512：90.81 ms；4096 单进程 93.86 ms（VOID） | 对（512 实测；4096 只作描述） |
| 2 | 投影从 R=1 到 R=16 涨幅 ≤ 10%，到 R=32 才上升 | 投影 R=1→8 涨 0.04%，R=32 涨 74%；R=16 没有分段计时，但整前向在 R=12→16 跳了 47 ms，而非投影分段在 R=32 合计只有 30 ms | 错。上升从 M=16 开始，不是 32（R=16 的归属是推断） |
| 3 | D1：m_hi 1.4–2.0，PARK 确认 | NOT_JUDGED；描述值 2.95–3.11 | 未判。方向对（远在线上），数值错（超出 1.4–2.0） |
| 4 | D2：T(2) ≈ 1.8，T(4) ≈ 3.0，OPEN | NOT_JUDGED；描述值 T(2) 1.18–1.26，T(4) 2.11–2.33 | 错（描述值落在 CLOSED 一侧） |
| 5 | D3：GDN 承担逐行成本；批量比加行便宜 | NOT_JUDGED；描述值 GDN 只占 2–4%，投影占 68–79%；批量逐行边际 7.1 ms > 0.5 × m_hi | 错，两半都错 |
| 6 | D4：投影贴近 73 ms，`dlite-batch-verify` 对 | NOT_JUDGED（4096）；512 上 76.1 ms = 1.039 × 下界，对账 1.1% 内 | 对（512 实测；判定 ctx 无效） |

#523 的第 4 节推理（逐行成本在 GDN 递推、批量在 GDN 里并行所以更便宜）在这组数据上不成立。
逐行成本在投影 GEMM 的 kernel 台阶上，批量与加行撞的是同一个台阶。

## 9. 没有完成的

- ctx 4096 缺第二个有效进程，D1–D4 没有预注册判定。补齐需要一个新的预注册（META 写死了一次重跑），
  并先解决 setup 阶段 11–12 GB 峰值在共享 16 GB 主机上触发 swap 增长的问题，比如把 G2 参照与批量 cache 分到不同进程。
- G2 在 ctx 4096 (4,8) 失败，说明 M = 32 的批量路径与单序列路径在低 margin 位置上 top-1 会不同。本轮没有查 margin。
- kernel 台阶的 dispatch 原因没有观测，第 7 节是推断。
- 每个 ctx 的 B 条序列因为 agent case 共享前缀而有重复（第 1 节），G2 在 512 上实际只覆盖一条序列。
