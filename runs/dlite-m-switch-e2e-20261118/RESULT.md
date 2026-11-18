---
slug: dlite-m-switch-e2e-20261118
title: 第 124 轮：真实解码 M=8——M 开关的 −20.5% 到不了 e2e（#551）
verdict: TRIGGER-FREE（verify 投影全 M=8，2728 次调用中 0 次 ≥16；#542 是算子级真优化、生产不适用，e2e 收益 0）
device_runs: 1
gate: NOT_RUN（无候选；同一 `engine.py` sha256 `7874b298…` 的既有 GATE PASS 0.99128 / 自洽 2917/2917 可直接引用）
cell: qwen35-dlite-m4
issue: '#551'
summary: 在真实权重与注册 workload 上逐 `nn.Linear` 读形状：生产 decode 的 verify 前向固定 8 行（11 个 verify forward、2728 次 target 投影调用，全部 M=8；每 forward 248 次），draft 走原始 matmul（非 `nn.Linear`，不计入；代码 M=12/8/1），0% 的 verify 投影达到 M≥16。M 开关的 c4 分支在注册 workload 里永不选中，e2e 收益恒为 0；#542 的 −20.5% 只相对于生产不发起的 M=16 慢路径。prefill 的 M=511/512 不在该开关的测量范围，B≥2 verify 又超出 target 的 serial-B1 范围。无候选、无 gate 重跑。
---

# RESULT：真实解码 M 与 M 开关的 e2e 对应

预注册：`runs/dlite-m-switch-e2e-20261118/PLAN.md`（`device_runs: 0`，`dbb81fda` 先于任何设备运行
commit + push；附记 A `bc8fe09e`、B `6dcda261`、C `eff93421`、D `535f441c`、E/F `dd1b861f`）。
探针 `probe/dlite_decode_m.py`，CPU 测试 `tests/test_dlite_decode_m.py`。不改 `enginetailor/`、
oracle、gate、workload、判据；不产生候选，不主张任何默认切换。

## 0. 结论（Part C 第三支）

**真实解码路径里 verify 投影的 M 恒为 8，M 开关的 c4 分支从不被选中；#542 的 −20.5% 是
"算子级的真优化、生产不适用"，e2e 对应收益是 0 ms / 0%，不是"测不出"。**

- 注册 workload 是 serial B1（`targets/qwen35-4b-dlite-m4-bf16-v1/README.md:1`、`:70` 明确把
  batching/concurrency 列为 out of scope），`contract.BLOCK = 8`（anchor + 7 proposals）。
- 设备上读到：verify 前向固定 11 个、每个 248 次 target `nn.Linear` 调用，
  **M 全部 = 8**；2728 次 verify 投影调用中 **0 次 ≥16**
  （占比 0.0%），max M = 8。
- draft 不走 `nn.Linear`（`Draft.lin` 直接 `x @ w.T`），不在本计数内；按代码其 context 投影 M=12、token 投影 M=8/1，仍 <16。
- prefill 确有 M=511/512，但 #542 只测过 M≤32 的 verify 投影；把 M 开关全局套到 prefill 是另一条
  未测量的杠杆，不在本单范围，也没有做。

## 1. Part A：真实 M 分布（设备测量）

窗口：`runs/dlite-m-switch-e2e-20261118/shape6/`，`device_runs: 1`。commit
`dd1b861f`，模型/草稿 `contract.model_identity(..., full=True)` 绑定，
workload sha256 `3f44660ad926b4a834bcd94dba3903e45c0380dee75171b7d5efd66a69bd0331`。两例注册 timing case 各
`Engine.generate(prompt_ids, 32, EOS)`；M 由结构决定，与生成长度无关。

| 相位 | Linear 调用 | M 直方图 | max M | M≥16 |
|---|---|---:|---|---:|---:|
| prefill | 1736 | M=1×496、M=511×248、M=512×744、M=77×248 | 512 | 1240 |
| verify | 2728 | M=8×2728 | 8 | 0 |

- verify：11 个 forward，token 行数 8×11，
  Linear 调用数 248×11（期望 248 = 32 层 × 7 种投影），
  `all_verify_forwards_expected = True`。
- 也就是说：**每一个 decode 步、每一层的 verify 投影都是 M=8**，触发比例 = 0/步、0/层。

| case | prompt tokens | rounds | 生成 tokens | 墙钟 s |
|---|---:|---:|---:|---:|
| code-zh-fix | 78 | 5 | 18 | 6.7 |
| qwen35_4b-documents-2048 | 2048 | 6 | 32 | 5.2 |

## 2. 为什么 −20.5% 到不了 e2e：算子级与 e2e 的对应账

#542 的数（`runs/dlite-proj-gemm-knobs-20261118/RESULT.md` §3，同一主机/环境）：

| M | a（生产 `nn.Linear`） | c4（转置方向） | ms（M 开关） | 开关是否选 c4 |
|---:|---:|---:|---:|---|
| 8 | 75.48 | 92.95 | 74.34 | 否（M≤15 走 a） |
| 16 | 119.39 | 95.12 | **94.88** | 是（本行才是 −20.5% 的来源） |
| 32 | 125.55 | 102.45 | 103.26 | 是 |

对应关系：

- 生产 decode 的 M=8 已经走 `a` 的快路径（~75 ms，94–95 GB/s，接近 73.82 ms 的带宽下限）。
  M 开关在 M=8 两臂是**同一实现**，e2e 收益恒为 **0 ms / 0%**；这不是噪声盖过，而是两臂相同。
- 20.5% 是相对 **M=16 的慢路径**（a 119.39 ms）而言；生产从不发 M=16。若 c4 被误用到 M=8，
  它反而是 92.95 对 75.48（**+23.1%**），所以开关的边界本身是对的，只是生产触发不到。
- decode 轮的构成（`runs/dlite-verify-split`）：8 行 verify ≈ 84.2/86.7% 的轮时间，投影 ≈ 47–50%
  的轮时间；M=8 的投影已经在带宽下限附近，剩余空间不在这个开关上。
- prefill 的 511/512 行是唯一会出现 M≥16 的生产位置，但 #542 没测过那里；按 §1 的边界，本轮
  **不**把开关扩到 prefill。要那样做，需要一个新的预注册算子测量（c4 at M=511/512）与独立的 e2e。

## 3. e2e / gate 状态（诚实边界）

- **没有 e2e before/after，因为不存在两臂区别。** 按 PLAN §2，TRIGGER-FREE 时开关在注册 workload
  里是 no-op；跑一个 no-op A/B 只能测到本链路 ~2.4–4%（加权）/ 6.3–8.7%（per-cell）的 A/A 噪声
  （`runs/dlite-decode-p0-20261113` §1.2），不能把噪声当"无收益"，也不该花窗口去证明两个相同实现相同。
  真正的结论来自 Part A：**未被选中**。
- **gate 未重跑，无候选。** 当前 `enginetailor/models/qwen35_dlite/engine.py` 的 sha256 是
  `7874b298e3d6df269022a7631da558e30b78f7ea47d15fcf5d826aa0eeba7e74`，与 `runs/dlite-compose`
  在 `1ae648b8` gate 过的文件逐字节相同；那次 **GATE PASS**（teacher-forced 2957/2983 = 0.99128，
  zh 0.98889 / en 0.99171；自洽 2917/2917 = 1.0；CONTROL PASS）覆盖同一 engine 字节。
  本轮没有改 engine，重跑 23 min 的 gate 不会增加信息。
- 若将来 Part A 出现 M≥16，PLAN §3 已预注册：caller-side、仅 decode verify、bench ABBA/BAAB
  `timing_verdict.admitted` + `gate_final` PASS；本轮不预支该结论。

## 4. 窗口、环境与限制

- 窗口 `shape6` 是 owner 2026-11-18 15:00 授权的**唯一一次放宽窗口**（附记 F）：`swap_growth_cap`
  2048 MB、`swap_used_cap` 6144 MB、进程 1800 s、window 2700 s、heartbeat 30 s。开跑前复核
  （15:05:14Z）：前一个 `lfm3-tiera3` 窗口已释放两把 Metal 锁，无 MLX/bench/probe 进程，
  swap used 578.38 MB < 2 GB，disk 18.7 GiB，thermal 0；窗口内无其它测量。
- 预检（`shape6`）：load1 2.54、swap used 578 MB、
  disk 18.74 GiB、thermal 0；窗口后 load1 2.69、
  swap 794 MB、min disk 18.65 GiB。guard：returncode
  0、elapsed 516.1 s、max RSS 2493.9 MB、
  swap growth 598.1 MB、thermal max 0、
  group gone True。MLX peak 10033 MB。
- **加载调度限制（附记 B–D）**：模型权重从 2026-11-16/17 起经符号链接放在 `/Volumes/T7`
  （实测 ~30–60 MB/s）。mlx-lm 默认 `lazy=False` 的一次性 8.4 GB `mx.eval` 在等磁盘页时撞
  Metal GPU watchdog（窗口 1、2 各复现一次）；审计因此用 `lazy=True` + 预读 tied embedding
  的字节 span + 逐张量 `mx.eval`，再跑**一字未改**的生产 `Engine.generate`。受审对象仍是生产
  Engine 与注册权重，只有"权重何时驻留"不同；`M` 是前向张量形状，与加载调度无关。
  receipt 的 `load.mode = lazy+per-leaf`、`leaves = 466`、
  `materialize_s = 197.3`。`--eager-load` 保留生产加载，供权重在
  本地快盘的机器复跑。
- 窗口 1–5 均无 `process.json`/无形状测量（GPU watchdog ×2、`._*` 伴生文件 ×1、bf16 numpy ×1、
  swap growth 1101 MB > 512 ×1），只保留为附记证据；不计入 `device_runs`。`shape6` 是唯一有效窗口。

## 5. 边界与重开条件

- 本结论只覆盖 `qwen35-dlite-m4` 的 serial B1 注册 workload；不外推到 M1 Pro / M2，也不外推到
  batching/concurrency 的新 target。
- 若 owner 开通 B≥2 的 verify（新 target/新 README 范围），verify 的 M 会变成 16/24/32，
  M 开关的 c4 分支才可能被选中；那需要新的预注册 e2e，不是本轮结论的延伸。
- 若 owner 要测 prefill 的 M=511/512，同样需要独立的算子预注册（c4 在该 M 的效率未测）与 e2e。

## 6. 复现

```
python3 -m unittest tests.test_dlite_decode_m              # 11 CPU tests
python3 probe/dlite_decode_m.py --plan                     # frozen plan, no device
python3 orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock \
  --lock /tmp/enginetailor-metal.lock --acquire-order argument --acquire-timeout 600 -- \
  ~/Agent4Kernel/clef-m4-env/bin/python probe/dlite_decode_m.py --window \
  --model ~/Agent4Kernel/models/Qwen3.5-4B-851bf6e \
  --draft ~/Agent4Kernel/models/Qwen3.5-4B-DLite-bf98d74 \
  --archive runs/dlite-m-switch-e2e-20261118/shape6
```

