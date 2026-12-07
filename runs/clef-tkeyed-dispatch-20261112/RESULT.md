---
slug: clef-tkeyed-dispatch-20261112
verdict: dispatch 前提被 #309 网格推翻（无理由，PR #308 已关）；68.5% 注册 8 例 A/B 因 16 GiB 主机内存压力三连 VOID，未测、不写 KEEP/STOP；T=1873 before/after timeline 已交：natural −8.4%、GPU share −21.8%、ANE 仍完全重叠
gate: NOT_RUN (protocol_contract.DATA_ROOT for chip m4 absent on this host; same blocker as #300/#301/#305)
device_runs: 68.5% share ABBA attempted (first A/A arm VOIDed 3x; no ABBA receipt) + two timeline probe arms (5632 vs 7168 at T=1873, both rc=0) + render rerun outside the lock; the dispatch probe was started and aborted once the #309 refutation arrived, and produced no receipt
metric_name: request geomean ms (engine-native, registered 8-case timing suite)
metric_direction: lower is better
metric_level: L1 (measured this host, swapout-guarded timed windows)
cell: clef-flash9b-4bit-m4-text-b1-4k
related: issues #307/#310 (round 43), #306 (68.5% direction), #309 (grid suite, dispatch premise refuted), PR #308 (dispatch, closed), PR #301 (78.125%, draft/opt-in)
---

# 第 43 轮 — 12 GiB 受限窗口：dispatch 前提被 #309 推翻，窗口改测 68.5% A/B

设备 Apple M4 / 16 GiB（`clef-m4-ane-env`: MLX 0.32.3, coremltools 9.0），
snapshot `clef-flash-4bit-b5adbe2`。基线 `03f17029`；候选 `8de432df`（tkeyed 分支）。

**本轮结论（先写要点，数字见 §3–§6）：T-keyed dispatch 的前提已被 owner 的 #309 网格 ABBA 推翻，
本轮不为它花测量窗口，PR #308 已按 owner 建议关闭；窗口改测仍开放的 68.5% 固定份额，
但 8 例注册 A/B 被 16 GiB 主机内存压力挡住（三连 VOID，按 F3 停），**未测、不写 KEEP/STOP**；
T=1873 的 before/after 双轴 timeline 已交（natural −8.4%，GPU share −21.8%）。下一步需要
owner 选：干净窗口重跑 8 例 / 授权 5 短例补充 / 接受空白。**

## 0. 事前登记与红线

测量前在 issue #310 登记了两版口径：第一版按 ticket 的 dispatch-first 顺序；读到 owner 在
PR #308 上的评论（2026-11-12T01:30Z）后改为只测 68.5%（见 §2）。两版都保持同一红线：
不新增 ANE 编译产物、不 terminate 别人的进程、swap used >8 GiB 或磁盘 <8 GiB 停；
fresh process/臂、ABBA×5、8 例注册 timing suite（sha256 `16c571a1…`）、每请求
`validate_probabilities`、swapout 守卫。

共享 ANE cache 在本轮开始前已有 **96 个 mlpackage = 5632/7168/8352 各 32 层**
（7168 组 118.8 MB/包、8352 组 133.4 MB/包、5632 组 99.9 MB/包），所以三套 share 都是
cache hit；每阶段前后比对 cache 目录，未出现新包。

## 1. 窗口与执行

- 09:15:34 一个外部 qwen r45 lane 持锁；本轮的外层 `lock_run` 从 09:24 起排队。
- 09:32:20 本轮拿到锁并开始 dispatch probe；09:33 读到 owner 的 PR #308 评论后中止
  dispatch 方向（probe 只写了 cache-limit 头，无回执，见 §2），09:33:20 释放锁。
- 09:33:20–09:36:04 E1-m4 的 `clef-aa2` 块持锁（其 `clef-e14c` 块因脚本自身
  `rel: parameter not set` 在 60 s 内失败，与本轮无关）。
- **09:36:04** 本轮 v2 在同一 `lock_run` 内开始 68.5% A/B；之后 timeline 同窗口完成，
  全程未与任何 lane 并发。

## 2. Dispatch：前提已推翻，不再花测量窗口

owner 在 PR #308 贴出的 #309 网格 ABBA（64 个 authored case，4 domain × 4 band，
nested ladder 让格内只有 T 变；候选 `871ca39d` 与 #305 的 `b229209d` 引擎/语料逐字节相同）：

| band | T range | eligibility | incidents | inventory | routing | ALL | A/A |
|---|---|---:|---:|---:|---:|---:|---:|
| 0-511 | 462-504 | +3.33% | +2.63% | +6.14% | +0.62% | **+3.31%** | 0.77% |
| 512-1023 | 810-854 | +3.43% | +3.12% | +3.54% | +2.93% | **+3.17%** | 0.37% |
| 1024-2047 | 1832-1878 | +11.45% | +10.91% | +13.88% | +13.10% | **+13.06%** | 0.48% |

三段 5/5 block 正、四 domain 同向、无 case 过 3% per-case 门；#305 的 `0-511` −1.31% /
worst +6.47% 是 **n=1/stratum** 且 >511 的 4 例全在 inventory 的混杂读数，对应的
incidents/routing 网格最差只有 +0.48% / +1.28%，落在 #305 自己读出的 7.74% / 6.46%
domain 地板内。**5632 的短段回退不存在，`_DISPATCH_STRATA` 失去前提；保留它反而在
短段付出约 3.2%。** 另：`2048-4096` 格在本机两次三连 VOID（host limit，不是结论），
但它不改变短段结论。

处置：**PR #308 已关闭**（owner 建议；`CLEF_ANE_INT8` 切换与 `PERSISTENT_SLACK` 已在 PR #301）。
本轮的 dispatch probe / 混合 ABBA **未产出回执**，不写成测量结论。

## 3. 68.5% 固定份额 A/B（8 例注册 suite）— 本窗口未测（host limit）

- 09:36:04 开始；候选 `8de432df` + `CLEF_ANE_INT8=7168`，基线 `03f17029`，
  4 个 A/A 臂 + 5 个 `AB BA AB BA AB` 块，`--lock-held`（外层单锁窗口）。
- **首个 A/A 基线臂（5632）三次尝试全部 VOID**：timed-window swapout 增长
  **+16,736 / +41,092 / +40,596 pages**（接受阈值 1,024）。第三次逐例：
  `inventory-064` (1873) **+10,236**、`inventory-128` (3514) **+30,360**，
  其余 6 例（367–853）全部 **+0**。
- 失败机制是主机内存压力，不是磁盘或锁：`vm_stat` compressor 212,760 pages（2.8 GiB）、
  wired 445,958 pages，swap used 2.7–3.6 GiB；磁盘在同窗口从 11 升到 19 GiB。
  `inventory-128` 的 3514-token 形状正是 #309 在 `2048-4096` 段两次三连 VOID 的同一形状。
- 按 #306 F3「3 次仍脏即停」停止。**8 例 68.5% A/B 未测，不写 KEEP/STOP。**
- 旁证（**不作为结论**）：#306 登记的逐层探针给请求级 −12.7%；本 lane 在
  2026-11-11 19:44–20:24 有一次未完成的 4-block run（`block-4-B` 缺失、无 `report.json`），
  其 4 个 block 给出 median +4.4%、长例 −12.7%、短例 worst +1.34%。它能说明方向值得
  在干净窗口复测，但不能替代注册 8 例的完整 ABBA。

## 4. 68.5% A/B 的 parity 与 swap

A/B 未产出，**parity 不适用**（没有候选臂的概率回执）。timeline 的 6 个 pass
（T=1873）在 §5 逐 pass 报 swapout；N1 首试 +2024 后重试 +0，S1/S2 +0，
N3 在重试后仍 +6896（`pass_clean=False`，natural，不进入逐层切面）。

## 5. before/after 双轴 timeline（T=1873）

![timeline-7168](../../experiments/clef-tkeyed-dispatch-20261112/timeline-7168.png)

`timeline_probe.py --phase forward --t 1873`，两臂 fresh process、同一外层锁；
逐层段取 clean sync passes 的中位。before = shipped `03f17029`（5632+1248，ANE 6880 /
GPU 5408）；after = `8de432df` + `CLEF_ANE_INT8=7168`（8416 / GPU 3872）。

| arm | ANE | GPU share | ANE predict | merge | overlap | bubble | reconstructed | natural |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before | 6880/12288 | 2466 ms | 1400 ms | 147 ms | 1400 ms | 0 ms | 6678 ms | 5269 ms |
| after | 8416/12288 | 1928 ms | 1579 ms | 162 ms | 1577 ms | 2 ms | 6421 ms | 4826 ms |
| Δ | +1536 | **−538 (−21.8%)** | +179 (+12.8%) | +15 (+10.1%) | +177 (+12.6%) | +2 ms | −257 (−3.9%) | **−443 (−8.4%)** |

**机制**：68.5% 把 1536 个神经元从 GPU 的 4-bit MLP 移到 ANE int8。GPU share 从 2466 降到
1928 ms，ANE predict 从 1400 升到 1579 ms，但 ANE 仍**完全被 GPU 覆盖**（exposed bubble
仅 2 ms，before 为 0）；所以长 case 的收益来自 GPU 长边的缩短，不是把 GPU 空等换成
ANE 空等。请求级 natural 在 T=1873 为 −8.4%，方向与 #306 探针的 −12.7% 一致但更小
（timeline 的 T 固定 1873，与注册 case 的分布不同，不能直接当 A/B）。

**pass 账**：before N1/N2/S1/S2/S3 的 timed swapout 全 0，N3（natural）+6896
（`pass_clean=False`，不进入逐层切面，只影响 natural 中位）；after 6 个 pass 全 0。
load 阶段两臂分别 +10,780 / +15,490 pages，按既有限制只记录、不中止。
两臂 `ANE programs 32 compiled 0 cached 32`，无新编译产物。

## 6. 判定与下一步

- **dispatch：没有理由了。** #309 的 4-domain × 4-band 网格（owner 实测，三段 5/5 block）
  证明 8352 在短段也更快，`_DISPATCH_STRATA` 保护的短段回退不存在；保留它反而在
  0-511 损失约 3.2%。PR #308 已关闭；`CLEF_ANE_INT8` 与 `PERSISTENT_SLACK` 保留在 PR #301。
  本轮没有为 dispatch 产出任何新测量，也不把 probe 的残缺日志写成结论。
- **68.5%：本窗口未测（host limit），不写 KEEP/STOP。** 首个 A/A 基线臂三连 VOID
  （+16,736 / +41,092 / +40,596 pages），按 #306 F3 停止。`inventory-128` (3514) 与
  #309 的 `2048-4096` host limit 同形；短例（367–448）三次都 +0。
- **timeline：已交**（§5）。T=1873 的机制证据支持 68.5% 的方向（GPU 长边 −21.8%、
  natural −8.4%、bubble 仍 ~0），但它不是注册 8 例的 A/B。
- **下一步（需要 owner 定）**：
  (a) 等干净窗口重跑注册 8 例（首选；判据/协议不变）；
  (b) 授权用 5 个短例（367–448，三次计时窗口全 0 swapout）做补充 A/B，长例方向
      已有 §5 的 T=1873 机制证据；
  (c) 接受本轮为 host-limit 空白，W1 线保持未决。
- 注册 gate 仍 **NOT_RUN**（`protocol_contract.DATA_ROOT`(m4) 缺失）；542 请求语义复核
  仍未跑。速度证据不是验收。

## 7. 证据

- 本报告：`runs/clef-tkeyed-dispatch-20261112/RESULT.md`
- timeline PNG：`experiments/clef-tkeyed-dispatch-20261112/timeline-7168.png`；
  receipts `devlocal/tkeyed-share-dispatch/results/timeline-7168-{before,after}.json`、
  `timeline-summary-timeline-7168-after.json`
- A/B 失败回执：`devlocal/tkeyed-share-dispatch/results/abba7168/logs/aa-0.log`（3 次 VOID）
- 窗口日志：`devlocal/tkeyed-share-dispatch/logs/window43v2-*`（outer / abba7168 /
  timeline-before / timeline-after / timeline-render）
- dispatch 依据：#309 归档 `runs/clef-length-domain-abba-20261112/RESULT.md`、
  PR #308 的 owner 评论；PR #308 已关闭
- 环境：Apple M4 / 16 GiB，`clef-m4-ane-env`（MLX 0.32.3，coremltools 9.0），
  snapshot `clef-flash-4bit-b5adbe2`，注册 suite sha `16c571a1…`
- 渲染注记：wrapper 内 `PYTHONNOUSERSITE=1` 使系统 matplotlib 不可见，PNG 在测量结束后
  用 `env -u PYTHONNOUSERSITE /usr/bin/python3 timeline_render.py` 重跑生成；只读 JSON，
  不改测量。
