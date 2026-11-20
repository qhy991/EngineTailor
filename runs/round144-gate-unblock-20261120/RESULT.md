---
slug: round144-gate-unblock-20261120
title: 第 144 轮：注册 gate 的 DATA_ROOT / deadline 解除清单（谁补什么、怎么验收）
kind: paper-only / zero-device（不恢复数据根、不改判据、不跑 gate、不测量）
device_runs: 0
gate: NOT_RUN（本轮不主张任何验收）
issue: '#604'
related: '#300/#301（DATA_ROOT 记录）、#389（普查）、#601/#602（默认化决定与不可重建结论）、#343/#348（8 例 / 32 GiB）、#596（解除条件）'
---

# 第 144 轮：注册 gate 的阻塞解除清单

## 0. 一句话结论

- **旧 gate 的逐字节恢复现在不可执行**：27 份 `BINDINGS` 里 17 份能凑齐（16 份仓内 +
  1 份旧 checkout），**10 份必须重造**；deadline 已过 **40.2 天**；另有契约、`.task-base`、
  verifier 权威、542/2386 语义复核等与数据根无关的输入。
- **可执行的是 owner 批准的「新 M4 protocol / campaign」**：新 deadline、新数据根、
  新 `BINDINGS`、新冻结 stock 语料、新 A/A 标定，仍用同一套 542 例 / 2386 问与同一组阈值。
  这不是降低判据，是把旧 gate 的冻结输入重新定义一次，必须 owner 背书。
- **两个验收要分开**：① gate 能跑且全绿；② 7168 默认化。①需要这套基础设施；
  ②还多一条「幅度下界 > A/A 地板」（当前 3.48% vs 3.61%，见 #601/#602）和 32 GiB 主机。
- **本机磁盘不是瓶颈**：冻结语料约 4 MB、评测 suite 2 MB、snapshot 5.8 GiB 已在盘上；
  真正的约束是 **设备时间 + 32 GiB 主机 + 独立 reviewer + owner 授权**。
- 本轮零设备：只跑只读普查（`gate_blockers`）、文件哈希与旧 checkout 清点。

## 1. 现场（2026-11-20T15:15:01Z，HEAD `7ac165a5`）

```bash
/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python \
    -m enginetailor.tools.gate_blockers --json /tmp/gate-blockers-144-venv.json
```

| 子 gate | 入口 | 现场（lane venv） | 被拦项 |
|---|---|---:|---|
| `qualify` | `qualify.py:218` | **9/14** | 数据根、bindings、stock 语料、suite、环境清单、snapshot 清单、pinned 解释器、包哈希、硬件 |
| `gate.faithful` | `gate.py:163` | **16/21** | 上述 9 + deadline、契约、`.task-base`、final authority、timing、A/A、语义复核 |
| `controls` | `gate.py:105` | **7/8** | 上述数据根 4 + 契约、authority、前序 faithful 回执 |
| `explore_gate` | `explore_gate.py:250` | **17/22** | 上述 9 + deadline、契约、`.task-base`、timing、A/A、performance amendment、请求协议、请求账本 |
| `bench.paired` | `bench.py:124` | **13/18** | 上述 9 + deadline、`.task-base`、timing、A/A |
| `qualify.images` | `qualify.py:218` + `vision_corpus.py` | **10/15** | 上述 9 + vision 语料根（仅 `--images`） |

合计 **72/98 行被拦、21 个去重项、5/5 命名子 gate 被拦**。21 项是：
`aa_calibration, bindings, contract, data_root, deadline, environment_manifest,
evaluation_suite, faithful_receipt, final_authority, hardware_identity,
original_corpus, package_payloads, performance_amendment, pinned_interpreter,
request_ledger, request_protocol, semantic_review, snapshot_inventory,
task_base, timing_suite, vision_corpus`。

现场事实：

- 主机 **Apple M4 / 16 GiB / 10 cores**；`df` 可用 **12 GiB**（轮次说 13 GiB）。
- lane venv `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env`：Python 3.12.10、
  **mlx 0.32.3 / mlx-lm 0.32.0 / mlx-vlm 0.7.4**（与 `loader.VERSIONS` 完全一致）。
  另有一个版本完全相同的 `clef-m4-env`；到底该 pin 哪个，只有丢失的
  `environment.json` 知道。
- snapshot `/Users/haiyan-mini/Agent4Kernel/models/clef-flash-4bit-b5adbe2`
  是到 `~/models/...` 的符号链接，**5.8 GiB 在盘上**。
- 系统 `python3`（3.14，无 MLX）会多报一条 `runtime_versions`；用 lane venv 即消失，
  所以本文以 **21 项**为准，不把「系统解释器没装 MLX」算成 gate 缺口。
- `qualify` **不读 deadline**；`controls` 是 `gate.faithful` 的下游，不是独立输入。
- **两条路径要分开**：直接 `python -m ...gate` 需要编译契约、`.task-base`、verifier 角色，
  并且被硬编码 deadline 挡住；HMZ 执行器（`orchestrate/hmz_clef_judge.py`）会在
  受信 config 里覆盖 deadline、写契约/`.task-base`、启动 reviewer。

## 2. 已经有什么（本轮逐个核对，不是记忆）

| 资产 | 现场 | 对 gate 的用处 |
|---|---|---|
| 16 份 `targets/clef-flash9b-4bit-m1pro-text-b1-4k/**` | **在仓内，16/16 与 m4 `BINDINGS` 逐字节吻合** | 可直接复制进新数据根 |
| `campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/tokenization.json` | 在旧 checkout `~/Agent4Kernel/EngineTailor/`，哈希 **`576faa38…` 与 m4 BINDINGS 相同** | **可原样恢复 1/11** |
| `bootstrap/timing-suite.json` | 同上旧 checkout，哈希 **`16c571a1…` = `explore_gate.TIMING_SHA256`** | 可直接复制；8 例 `CASE_IDS` 由 `request_budget` 固定 |
| `amendments/PERFORMANCE-SHARE-v3.md` | 同上旧 checkout，哈希 **`57c80535…` = `explore_gate.PERFORMANCE_AMENDMENT_SHA256`** | 可复制；新 campaign 仍需 owner 重新背书 |
| `freeze-stock.py` | 旧 checkout 有 m1pro 模板（`03b0bf32…`，不是 m4 字节） | **可改**成 m4 版 |
| `pin-environment.py` | 旧 checkout 有 m1pro 模板 | **可改**成 m4 版（换 venv 路径） |
| snapshot 5.8 GiB、lane venv 两个 | 在盘上 | 环境与权重不是硬缺口 |
| m1pro 冻结语料 | 旧 checkout，`outputs.jsonl` 3.6 MB / `identity.json` 79 KB / `manifest.json` 1.1 KB | **不能当 m4 用**；只提供时间/磁盘/格式的锚（74 分钟、542 请求、0 error） |

## 3. 缺什么、谁补、怎么验收

`BINDINGS` 27 份的精确拆分（本轮脚本逐项哈希）：

| 组 | 数量 | 现场 | 谁能补 | 验收 |
|---|---:|---|---|---|
| 仓内 target 文件 | 16 | 哈希吻合 | **agent**：复制进新根 | 16/16 sha256 = 旧 `BINDINGS` |
| m1pro `tokenization.json` | 1 | 旧 checkout 哈希吻合 | **agent**：复制 | 1/1 sha256 = `576faa38…` |
| m4 `bootstrap/*` | 7 | 缺失：`environment.json`、`freeze-stock.py`、`lock-requirements.py`、`pin-environment.py`、`pin-snapshot-inventory.py`、`requirements.lock.txt`、`snapshot-inventory.json` | **agent 写/改 + owner 审**：2 个有 m1pro 模板，2 个要新写，3 个是生成物 | 脚本可重复运行；输出经 owner 审；新哈希进新 `BINDINGS` |
| m4 `original/*` | 3 | 缺失：`identity.json`、`manifest.json`、`outputs.jsonl` | **agent 在 M4 上跑 stock**；owner 背书 | **542 请求 / 0 error**，`source_commit=fe66a747…`，新哈希绑定 |
| 非绑定但仍要造 | 3 | `timing-suite.json`（可恢复）、`PERFORMANCE-SHARE-v3.md`（可恢复）、`aa-calibration.json`（**必须 M4 重测**，旧 m1pro 的 `48f614ef…` 是错误主机） | **agent/owner**：2 份复制 + 1 份重测 | timing sha = 硬编码常量；amendment sha = 硬编码常量；A/A `noise_floor` 为新实测 |

`BINDINGS` 之外、但 gate 真正读的输入：

| 缺口 | 谁补 | 最小动作 | 验收 |
|---|---|---|---|
| **owner 授权**（新 protocol / campaign、新 deadline、新数据根、32 GiB 主机、reviewer 预算） | **owner qhy991** | 一条明确决定；建议新 campaign id / protocol revision | 决定写进 issue 或 decision record；没有它后面都不开工 |
| **deadline** | owner 定；agent 落地 | HMZ 路径用受信 config 的 `deadline_utc` 覆盖；直接路径要改成 per-protocol deadline（现在 `DEADLINE` 是**全局常量**，直接改会同时改 m1pro 的语义） | `remaining_seconds(1)` 不抛；`--now` 下 census 不再报 deadline |
| **编译 final-best 契约 / `.task-base` / verifier 权威** | owner / 受信控制器（或 campaign dispatch） | `TASK.md` + `.task-contract.json` + `.task-base`；`ENGINETAILOR_REQUEST_ROLE=verifier`；`best_candidate_commit == HEAD` | `require_final_authority()` 通过 |
| **HMZ config（可选但推荐）** | owner / 受信控制器 | `data_root`、`deadline_utc`、`review_command`、`seed_commit`、`mutable_paths`（只能 `engine.py`）、`config-sha256`；M4 的 `prepare_final_contract` 硬编码 `Apple M1 Pro`、m1pro `REQUEST-CAP-v2`、611 限额，**要审/改** | `load_config` preflight + `submission_preflight` 通过 |
| **542/2386 语义复核** | **独立 reviewer**（owner 指派） | 采集 pairing，逐例 verdict；覆盖 542 例 | `runs/clef-gate/reviews/<commit>/…` 覆盖 542/2386，全部 `equivalent`，哈希绑定 |
| **32 GiB 主机** | owner 提供/授权 | 现状 16 GiB；`inventory-128-en`（T=3514）pre-pass 9.17–10.24 GiB + 峰值 7.02 GiB 越过 16 GiB | 注册 8 例的 `bench.paired` 5 块 ABBA 全跑完 |
| **vision 语料（可选）** | owner/agent | 只有 `qualify --images` 需要 | `qualify.images` 通过；默认 text 不读 |

## 4. 可执行顺序（每一步都带验收）

> 前提：**第 0 步 owner 已批准**。以下都是「批准后」的动作；本轮没有做任何一步。

**Step 0 — owner 决定（唯一阻塞项）**
- 选 N（新 protocol/campaign）还是维持 opt-in。
- 若 N：给出新 campaign id / protocol revision、新数据根路径、deadline、目标主机
  （16 GiB 只能跑部分；完整注册 gate 要 32 GiB）、独立 reviewer、设备时间预算。
- 验收：决定可引用（issue 评论或 owner decision record）。

**Step 1 — 搭新数据根（agent，零设备）**
- 建 `<new-root>`；复制 16 份 target + `tokenization.json` + `timing-suite.json` +
  `PERFORMANCE-SHARE-v3.md`；按旧路径放好。
- 验收：17/27 `BINDINGS` 逐字节吻合；2 份非绑定文件的 sha 等于代码常量。

**Step 2 — 重生成环境/清单（agent，零设备）**
- 改 `pin-environment.py` 的 venv 路径（`clef-m4-env` 或 `clef-m4-ane-env`，二选一）；
  新写 `lock-requirements.py`、`pin-snapshot-inventory.py`；生成
  `environment.json`、`requirements.lock.txt`、`snapshot-inventory.json`。
- 验收：`validate_environment()` 通过（解释器、包 payload、hardware identity 全钉死）；
  snapshot 14 个 asset 与清单一致。

**Step 3 — 重冻 m4 stock 语料（agent，设备）**
- 在 `STOCK_COMMIT fe66a747…` 的干净 worktree 上，用 lane venv 跑适配后的
  `freeze-stock.py`；先 source 冻结，后任何候选改动。
- 验收：**542 请求 / 0 error**；`manifest.json` 的 `source_commit` 正确；
  `identity.json` 记录 collector/suite/tokenization/env 哈希；新哈希交 owner 绑定。
- 时间锚：m1pro 同量 74 分钟；m4 未测，按小时级估。

**Step 4 — A/A 标定与 timing 选择（agent，设备；owner 审）**
- `timing-suite.json` 已可复制（8 例）；`aa-calibration.json` **必须在 M4 上重测**，
  不能拿 m1pro 的旧标定，也不能拿 #599 的 3.61% 或别的窗口充数。
- 验收：8 个 `CASE_IDS` 齐全；`noise_floor` 是新实测；若底噪大于待测效应，
  按 #574 先加 block 或换 case，不先定通过线。

**Step 5 — 写新协议常量（agent 提案；owner 批准）**
- 新 `PROTOCOLS["m4"]`：`DATA_ROOT`、27 份 `BINDINGS`；deadline 走 per-protocol
  或 HMZ 覆盖；`load_experiment()` 的 542/2386 断言不变。
- 验收：`validate_bindings()` 27/27；`validate_environment()` 通过；
  `remaining_seconds(1)` 不抛；`gate_blockers` 的 **`five_named_blocked: []`**。
  （工具把 `qualify.images` 单列且没有跳过开关；若 campaign 不主张 image，
  五条命名 gate 清空即可，`qualify.images` 明确不在本轮范围，不能把它的缺席
  算成默认 gate 失败。）

**Step 6 — 跑 gate（agent，设备；按依赖序）**
```bash
python -m enginetailor.models.clef_flash.qualify            # QUALIFY PASS
python -m enginetailor.models.clef_flash.gate               # GATE PASS
python -m enginetailor.models.clef_flash.gate --negative-control   # CONTROL PASS
# bench.paired 由 gate 调用；单独跑需要 --baseline-commit
```
- `bench.paired` 的通过条件（`bench.py:179`）：
  `all(g > 0)` 且 `median(gains) > noise_floor` 且 `max(case_regressions) <= 0.03`。
- 验收：`qualify` / `gate` / `gate --negative-control` 分别打印
  `QUALIFY PASS` / `GATE PASS` / `CONTROL PASS`；`bench.paired` 的回执满足上面的
  通过条件；回执哈希绑定；`controls` 有前序 faithful 回执。

**Step 7 — 542/2386 语义复核（独立 reviewer）**
- 覆盖 542 例 / 2386 问；逐例 `equivalent`；变化例给 excerpt。
- 验收：review.json 哈希绑定到 HEAD/original manifest；`gate.faithful()` 不再等超时。

**Step 8 — 7168 默认化（owner）**
- 在**新语料**上重做 68.5% vs 5632/1248 的 A/B；旧 #599 的 +9.72% 是旧语料，
  不能直接当新 gate 证据。
- 验收：注册 8 例 KEEP/STOP 交付；幅度下界 > A/A 地板；owner 决定是否切默认。

## 5. 两条验收线（别混）

| 线 | 判据 | 谁签 |
|---|---|---|
| **A. gate 可跑且全绿** | `gate_blockers` 的 5 条命名 gate 清空；`qualify` / `gate.faithful` / `controls` / `bench.paired` 全 PASS；542/2386 复核完成；8 例 timing 在 32 GiB 主机上跑完 | 受信控制器 + 独立 reviewer |
| **B. 7168 默认化** | A 全绿 **且** 注册 8 例 KEEP/STOP **且** 幅度下界 > A/A 地板（当前 3.48% vs 3.61%）**且** owner 决定切默认 | owner |

**A 绿不等于 B 成立。** #601/#602 已经因为「下界只到地板」而把默认保持在
5632/1248；新 gate 不会自动改变这一点。

## 6. 代价、风险、本轮不做的部分

**代价（量级估计，本轮未测）**
- 磁盘：语料 ~4 MB、suite 2 MB、回执/日志 <100 MB；**12–13 GiB 够**，磁盘不是约束。
- 设备：stock 冻结 ~1–1.5 h；A/A + 8 例 ABBA + 542 请求 gate 另计；语义复核是人的小时级。
- 人员：owner 决定 + 绑定审核；独立 reviewer 覆盖 542/2386。

**风险**
1. **新语料 = 新基线**：旧 #599 的 +9.72% 不能平移；必须在新 stock 语料上重测。
2. **16 GiB 内存墙**：注册 8 例含 `inventory-128-en`（T=3514），完整 gate 需 32 GiB。
3. **deadline 是全局常量**：直接改会同时改 m1pro 语义；要么 HMZ 覆盖，要么改成 per-protocol。
4. **HMZ 不是免费旁路**：`prepare_final_contract` 里有 M1 Pro 硬编码（hardware、
   m1pro `REQUEST-CAP-v2`、611 限额）；M4 用之前要审/改，不能假设 config 一给就能跑。
5. **复核不能自审**：542/2386 必须独立 reviewer；agent 自评不算。
6. **不可恢复的 10 份**：没有找到逐字节副本；新造后必须重绑 `BINDINGS`，这是
   owner 决定，不是「恢复」。

**本轮不做**
- 不建数据根、不改 `DEADLINE`/`BINDINGS`/oracle/判据、不跑 gate、不加载模型、
  不取 Metal 锁、不测任何设备；不预登记 backlog 方向（当前可测方向上没有同时满足
  「效应 > 底噪」与「16 GiB 可测」的交集，见 #596/#601；有限轮次优先给唯一能解锁
  默认化的 gate）。

## 7. 复现与检查

```bash
# 只读普查（lane venv；推荐）
/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python \
    -m enginetailor.tools.gate_blockers --json /tmp/gate-blockers-144-venv.json

# 27 份 BINDINGS 的逐字节可用性（仓内 + 旧 checkout）
/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python - <<'PY'
import sys, hashlib
from pathlib import Path
sys.path.insert(0, '.')
from enginetailor.models.clef_flash import protocol_contract as pc
OLD = Path('/Users/haiyan-mini/Agent4Kernel/EngineTailor')
def h(p):
    try: return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except FileNotFoundError: return None
for rel, expected in sorted(pc.BINDINGS.items()):
    got = h(Path('.') / rel) or h(OLD / rel)
    print('OK' if got == expected else 'MISSING', rel)
PY

# 守卫测试（本轮实跑：6 OK）
/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python -m unittest tests.test_gate_blockers
```

本轮实跑：上述普查（exit 1，72/98）、27 份绑定清点（16 仓内 / 1 旧 checkout / 10 缺失）、
`tests.test_gate_blockers` **6 tests OK**。没有设备运行，没有改任何判据或运行时源码。
