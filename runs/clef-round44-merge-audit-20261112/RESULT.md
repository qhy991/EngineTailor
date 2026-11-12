---
slug: clef-round44-merge-audit-20261112
verdict: MERGE-AUDIT（纯纸面）：W1 78.125% 与 T=1873/68.5% 均未合入、未默认；text-K/V 已合入并默认开
gate: NOT_RUN (paper only; no measurement, no Metal lock)
paper_only: true
device_runs: none
metric_name: none
metric_direction: none
metric_level: L0
cell: clef-flash9b-4bit-m4-text-b1-4k
related: issue #311 (round 44); issues #300/#305/#309/#310; PRs #301/#308; PR #286; apxinf PR #75
---

# 第 44 轮 — 已 KEEP 方向的合并审计（选项 2，纯纸面）

**零设备**：没有启动任何测量，没有触碰 Metal 锁，没有修改运行时代码。
审计只读 GitHub 与仓库；行号以本次读取为准（`main` = `03f17029`，PR #301 head = `79dd89de`）。
本机仍有其它 lane 的测量可能持锁，本文件不引用任何本轮新测的数字。

## 0. 一句话结论

- **W1 78.125%（8352 int8 + 1248 FP16）**：代码只在**草稿 PR #301**，默认仍是
  `5632/1248`（6880/12288 = 56.0%）；只有 `CLEF_ANE_INT8=8352` 手动开。注册 gate 不可运行、
  542×4 语义复核未跑、`2048-4096` 段未测、CI 未执行 —— **未合入、未默认**。
- **T=1873 / 68.5%（7168 int8 + 1248 FP16）**：连收据也**不在 main**，只在无 PR 分支
  `agent/window-probes-66cb955a4e30`。该收据自己写「8 例 A/B 未测，**不写 KEEP/STOP**」，
  T=1873 只是单例机制证据。代码路径同样在 #301（`CLEF_ANE_INT8=7168`）。
- **Qwen-Image text-K/V 缓存**：apxinf main 已合入（round 23 `7777387a`，round 30
  `eef5e4ad` 前移查询点），**默认开启**，`APXINF_QWEN_IMAGE_TEXT_KV_CACHE=0` 回滚；
  EngineTailor 侧 #286 归档已合并。**没有未合入/未默认开启的部分**，无需合并动作。

一句话：**两个 Clef KEEP 方向（78.1% 与 68.5%）的结论、代码和证据都停在 #301 或
无 PR 分支上，线上默认行为一点没变；text-K/V 没有缺口。**

## 1. 审计表

| 方向 | KEEP 出处 | main 上有什么 | 默认状态 | 还缺什么 | 合并动作 |
|---|---|---|---|---|---|
| W1 78.125% | #299 探针 KEEP（GO）；#305 在 owner 的 median+parity+swap 门槛上 KEEP，但明确「不是 clean landing」 | 无该 share；`m4a012.py:2529-2530` 硬编码 5632/1248 | **未开启**；`CLEF_ANE_INT8=8352` 仅存在于未合入分支 | ① 注册 gate ② 542 语义 ③ 2048-4096 段 ④ CI ⑤ review | 保持 draft，先做 opt-in merge 或等 gate 全绿 |
| T=1873 / 68.5% | 只有单例 timeline 收据（natural −8.4%），其 front matter 明确不写 KEEP/STOP | 无代码、无收据 | **未开启**；`CLEF_ANE_INT8=7168` 也只在 #301 | 8 例注册 A/B（16 GiB host limit，未测）；收据本身未入库 | 开 archive-only PR 保存收据；**不要**切默认 |
| text-K/V 缓存 | round 30 KEEP（512²）| apxinf `metal_qwen_image/mod.rs:489-496`、`text_kv_cache.rs:59-60`；EngineTailor 只有归档 | **已开启**，`=0` 回滚 | 无（1024² 值门未达已记录，不改代码） | 无 |

## 2. W1 78.125% —— 代码在草稿 PR #301，默认未变

### 2.1 main 的现状

- `enginetailor/models/clef_flash/m4a012.py:2529-2530`：
  `_ANE_INT8 = 5632`、`_ANE_FP16 = 1248`，硬编码。
- 同文件 `:2615`：`parts = -(-n // 4096)`。没有拒绝 4096 宽度分块的逻辑；任何让等宽分块
  落到 4096 的 share（例如 8192）都会静默踩 #299 测到的 2.1–2.4× 慢形状。
- `enginetailor/models/clef_flash/engine.py:17-20`：`PERSISTENT_SLACK` 是字面量，
  key 绑定 5408 GPU 神经元；改 share 后这个上界不再随 split 变化。
- main 上没有 `CLEF_ANE_INT8` / `CLEF_ANE_FP16` / `CLEF_ANE` 任何开关，也没有
  `_down_chunks`。grep 只在 `EXPERIENCE.md` / `BACKLOG.md` 里出现这些名字。

### 2.2 PR #301 的改动（head `79dd89de`，base `03f17029`，18 文件 +2245/−18）

- `m4a012.py:2532-2571`：`CLEF_ANE_INT8` / `CLEF_ANE_FP16` 解析与校验，默认仍 5632/1248；
  `CLEF_ANE=off` 是 GPU-only 回滚（不建 ANE 程序）。
- `m4a012.py:2648-2674`：`_down_chunks`，4096 宽分块直接 `raise`；8352 → 3×2784，
  7168 → 2×3584，5632 → 2×2816。
- `m4a012.py:2786+`：GPU-only 分支。
- `engine.py:20-27,73`：`PERSISTENT_SLACK` 改为按 frontier 自己的 split 推导。
- `tests/test_clef_flash.py:367-456`：分块、环境变量、回滚、slack 测试。
  PR 声称 `clef-m4-ane-env` 下 81 个测试通过；**本次未复跑**。
- 18 个文件里绝大部分是 `runs/`/`experiments/` 收据；代码 diff 只涉及上述 4 个文件。

### 2.3 不能合入/不能默认的六个缺口

1. **注册 gate / qualify / controls 不可运行**。`enginetailor/models/clef_flash/protocol_contract.py:31`
   的 m4 `DATA_ROOT` 指向 `/Users/haiyan-mini/Agent4Kernel/clef-m4-phase0-20261017/data`，
   本机不存在；`:45` 的 `DEADLINE = 2026-10-11T09:24:14+00:00` 已过。
   `validate_bindings()` 逐文件哈希，且 `original/identity.json` / `manifest.json` 内嵌冻结时
   wall-clock，无法逐字节重建。→ **需要 owner 决定：恢复数据根，或改判据/重新冻结。**
2. **542×4 语义复核未跑**。PR 自己写 "the 542×4 semantic review is still not run"。
   `experiments/clef-w1-e2e-20261111/semantic_verdict.py` 只是判定脚本，采集没有发生。
3. **`2048-4096` 段未测**。两次 A/A 臂三连 VOID（+174,156 / +4,468 pages），判为
   16 GiB host limit；已测网格只覆盖到 `1024-2047`。
4. **速度证据有两套口径，不能互相替代**。注册 8 例（#305）是 median +3.87% 但
   `stable_gain_passed=false`（incidents +6.5%、routing +5.0% 过 3% per-case 门）；
   #309 的 64 例网格（3 段）把这两例读成 n=1 噪声，三段都过 3% 门，但**不是注册
   8 例的重跑**。合并时必须在 PR 里同时写清两者。
5. **CI 没有执行**。PR #301 的 `smoke` 与 `issue-contract` 都是 2 秒失败、无 step、
   无 runner；同仓近期 PR run 同型。这不是代码红，是 Actions 没跑起来，需仓库侧恢复。
6. **无 review/approval，且仍是 draft**。

### 2.4 合并清单（按顺序）

- [ ] **owner 定 gate 路线**（恢复 m4 data root / 改判据 / 重新冻结）——默认切 8352 的前置；
      这是 #300 至今唯一的硬阻塞，不是本轮能解决的。
- [ ] 跑 542×4 语义复核并附 receipts；确认 `max|dp| ≤ 0.035`、候选不劣于 shipped。
- [ ] `2048-4096` 段：更大内存机器补测，或按 workload coverage 明确排除并记录。
- [ ] 恢复 Actions，让 `smoke` / `issue-contract` 真正执行；至少本 PR 的 81 个测试与
      smoke 绿。
- [ ] 决定合并形态：
      - **opt-in merge（建议先做）**：默认保持 5632/1248，合入开关 + `_down_chunks` +
        slack 推导 + 测试。行为不变，KEEP 可复现；仍需 owner 同意，因为 PR 自己把
        gate 未跑写成「不 ready」。
      - **default flip 到 8352**：必须等 gate + 语义 + `2048-4096` 都绿，且满足 #300
        「全绿才落成默认 / 不放宽判据」。
- [ ] 若 opt-in merge：PR 描述与 `EXPERIENCE.md` 要写清「默认仍是 5632/1248，
      78.125% 未验收」。

## 3. T=1873 / 68.5% —— 收据在无 PR 分支，且它不是注册 KEEP

- 收据：`runs/clef-tkeyed-dispatch-20261112/RESULT.md`，在分支
  `agent/window-probes-66cb955a4e30`（head `6fe2273a`），**没有 PR**，main 上没有这个目录。
- front matter（第 3 行）自己写：`68.5% 注册 8 例 A/B ... 未测、不写 KEEP/STOP；
  T=1873 before/after timeline 已交：natural −8.4%、GPU share −21.8%`。
- 8 例固定份额 A/B 的首个 A/A 基线臂三次 VOID：timed-window swapout
  **+16,736 / +41,092 / +40,596 pages**（阈值 1,024）；第三次逐例
  `inventory-064` (1873) +10,236、`inventory-128` (3514) +30,360，其余 6 个短例全 0。
- T=1873 的机制证据（§5）：GPU share 2466 → 1928 ms（−21.8%），ANE predict
  1400 → 1579 ms（仍被 GPU 完全覆盖，bubble 2 ms），natural 5269 → 4826 ms（−8.4%）。
  这是一个 case 的 timeline，**不是注册 8 例的 A/B**。
- 代码路径：`CLEF_ANE_INT8=7168` 也在 #301，不在 main。
- 合并动作：把 `runs/clef-tkeyed-dispatch-20261112/` 与
  `experiments/clef-tkeyed-dispatch-20261112/timeline-7168.png` 开一个 archive-only PR
  （或并入 #301）；**不要**把默认切到 7168/8352。
- 下一台机器：注册 8 例 A/B + `2048-4096` 段 + 542 语义，是 owner 选项 3 的内容；
  本轮不展开，也不把它写成本轮的测量结论。

## 4. Qwen-Image text-K/V 缓存 —— 已默认开，无缺口

- apxinf main `crates/apxinf-model/src/metal_qwen_image/mod.rs:489-496`：
  `text_kv_cache::load` 在 text encode **之前**执行；`:551` 再次说明命中即跳过 encode。
- `crates/apxinf-model/src/metal_qwen_image/text_kv_cache.rs:23-24,59-60`：
  `APXINF_QWEN_IMAGE_TEXT_KV_CACHE=0` 关闭，默认 `enabled = true`。
- 历史：round 23 `7777387a` 引入缓存；round 30 `eef5e4ad` 前移查询点并修 LRU touch。
  apxinf PR #75 是 **closed**，但改动已经在 main 的 `eef5e4ad` 上，不是「未合入」。
- EngineTailor 侧：PR #286 已于 2026-11-10 合并，只有
  `runs/qwen-image21-round35-kv-1024-20261110/` 与 `experiments/...` 归档，没有本仓引擎代码。
- `1024²` 覆盖：parity/peak PASS、值门未达（长例 −3.89 s / −0.68% < 1% 门，跨窗噪声带
  ±20 s），结论 B+；这是**已记录的边界**，不需要代码变更，也没有未默认开启的开关。
- **结论：这项没有合并动作。**

## 5. 未做 / 不宣称

- 未启动任何测量、未碰 Metal 锁；所有速度/内存数字引自 PR #301 与已归档收据。
- 未复跑 #301 的 81 个测试，未复跑 gate；测试通过与否以 PR 声明为准。
- CI 状态是观测，不是诊断；Actions 为何不分配 runner 需要仓库侧查。
- 本次审计没有改变任何默认、没有修改目标/判据/oracle，也没有修改 #301。
