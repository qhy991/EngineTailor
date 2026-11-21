---
slug: round146-gate-operator-parts-20261121
title: 第 146 轮：gate 输入的 operator 部分——per-protocol deadline 与 DATA_ROOT 可恢复字节
kind: operator-infrastructure / zero-device（不改判据、不跑 gate、不测量、不加载模型）
device_runs: 0
gate: NOT_RUN（本轮不主张任何验收）
issue: '#608'
related: '#604/#606（第 144 轮解除清单）、#601/#602（默认化决定）、#596（解除条件）、#300/#301（DATA_ROOT 记录）、#389（普查）'
---

# 第 146 轮：gate 输入的 operator 部分

## 0. 一句话结论

第 144 轮清单里**不依赖设备**的两项已经落地，owner 也在本轮给出了 M4 deadline：

1. **deadline 从全局常量改成 per-protocol**：m1pro 保留历史值 `2026-10-11T09:24:14+00:00`，
   m4 采用 owner 在 #608 定下的 `2026-12-21T00:00:00+00:00`（30 天）。未配置的分支仍保留
   （`None` → 明确报「no owner-approved campaign deadline」），但 m4 现在不再是空值。
   HMZ 路径继续从受信 config 覆盖，语义未变。
2. **DATA_ROOT 新增零设备 staging 工具**，只复制 SHA-256 与 `BINDINGS` 完全一致的字节；
   已在当前 m4 默认根上落盘 **19/29** 份计划文件（**17/27 份 BINDINGS** + timing/amendment
   2 份非绑定输入）。

`gate_blockers` 现场从 **72/98 被拦、21 个去重项**降到 **53/98、16 项**；
`data_root`、`evaluation_suite` 与 `deadline` 已转绿，五条命名子 gate **仍然全部被拦**。
剩下 10 份 m4 BINDINGS 需要 M4 设备冻结或 owner 重新绑定。
**本轮没有跑 gate、没有测量、没有改默认。**

## 1. 本轮做了什么

### 1.1 per-protocol deadline

`enginetailor/models/clef_flash/protocol_contract.py`：

- `PROTOCOLS["m1pro"]["DEADLINE"] = "2026-10-11T09:24:14+00:00"`（历史语义不变）。
- `PROTOCOLS["m4"]["DEADLINE"] = "2026-12-21T00:00:00+00:00"`（owner 2026-11-21 在 #608
  定下的 30 天值）；注释写明续期必须由 owner 再签一次、写成新的 owner-reviewed 值。
- 模块级 `DEADLINE` 由所选 protocol 派生；`remaining_seconds()` 在 `None` 时抛
  `ValueError("no owner-approved campaign deadline is configured for the selected protocol")`。
- `gate_blockers.load_protocol()` 从 `profile["DEADLINE"]` 取值，不再读全局；
  census 的 `deadline` 行、`executor.direct_path_deadline` 和顶层 `deadline` 都能表示
  「未配置」（JSON `null`）。
- `experiments/clef-gate-census-20261115/gate_census.py` 对 `None` 返回
  `(False, "unconfigured", ...)`，不再对 `None` 做算术。

**为什么之前留 `None`**：第 144 轮 §3 把「新 deadline」列为 **owner 决定**（Step 0），
agent 只落地机制；自选日期会让直接路径在未获授权时重新开跑。owner 已在本轮给出
`2026-12-21T00:00:00+00:00`，所以本轮把它填进 m4，并保留 `None` 分支给未来未定值的 protocol。

**到期语义（owner 约束）**：deadline 到期时若 gate 还没绿，正确结果是
`blocked_overdue` + 逐项列出仍缺什么，**不是把 deadline 顺延**。本仓库没有自动续期；
续期要 owner 再签一次，并在 census 里留下前后两个日期。本轮的 census 在到期前会显示
`deadline` present + 剩余天数；到期后显示 passed，门仍然按项列出缺口。

**HMZ 路径不变**：`orchestrate/hmz_clef_judge.py:110` 仍在导入后
`protocol.DEADLINE = datetime.fromisoformat(config["deadline_utc"])`；受信 config 的
deadline 覆盖不经过 `PROTOCOLS`，所以 `remaining_seconds` 照常工作。

### 1.2 DATA_ROOT staging

新增 `scripts/stage_clef_data_root.py`（198 行，零设备）：

- 从所选 protocol 的 27 份 `BINDINGS` 构造目标集合，再加 gate 会读的 2 份非绑定输入
  （`bootstrap/timing-suite.json`、`amendments/PERFORMANCE-SHARE-v3.md`）；
- 候选来源只包括本 checkout 和可选的 `--archive` 老 checkout；**只有 SHA-256 等于
  钉死值时才复制**；
- 目标已存在且哈希相同 → `present`；哈希不同 → `conflict`，**绝不覆盖**；
- 默认 dry-run，`--apply` 才写；不导入 MLX、不加载模型、不取锁。

实际执行（默认 m4 根，`--archive ~/Agent4Kernel/EngineTailor`）：

```bash
/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python \
  scripts/stage_clef_data_root.py --archive /Users/haiyan-mini/Agent4Kernel/EngineTailor --apply
```

结果：`29 planned files: missing 10, staged 19`，exit 1（根仍不完整）。第二次运行
`present 19, missing 10`，幂等。落盘内容：

| 组 | 数量 | 验证 |
|---|---:|---|
| `targets/clef-flash9b-4bit-m1pro-text-b1-4k/**` | 16 | 16/16 SHA-256 = `BINDINGS` |
| m1pro `bootstrap/tokenization.json` | 1 | SHA-256 = `576faa38…` |
| m4 `bootstrap/timing-suite.json`（非绑定） | 1 | SHA-256 = `16c571a1…` = `TIMING_SHA256` |
| m4 `amendments/PERFORMANCE-SHARE-v3.md`（非绑定） | 1 | SHA-256 = `57c80535…` = `PERFORMANCE_AMENDMENT_SHA256` |

## 2. 现场前后对比（`gate_blockers`，零设备）

| 量 | 第 144 轮（HEAD `7ac165a5`） | 本轮（staged root + owner deadline） |
|---|---:|---:|
| 被拦检查行 | 72 / 98 | **53 / 98** |
| 去重被拦项 | 21 | **16** |
| `five_named_blocked` | 5/5 | **5/5** |
| `data_root` | 缺 | **present** |
| `evaluation_suite` | 缺 | **present** |
| `deadline` | 已过 40.2 天 | **present，`2026-12-21T00:00:00+00:00`（30 天）** |

当前 5 条命名子 gate 仍被拦，16 个去重项：

`aa_calibration, bindings, contract, environment_manifest, faithful_receipt,
final_authority, hardware_identity, original_corpus, package_payloads, pinned_interpreter,
request_ledger, request_protocol, semantic_review, snapshot_inventory, task_base,
vision_corpus`。

其中 `bindings` 的现场是 **17/27 解析成功、0 哈希不符**；缺的 10 份见 §3。

## 3. 还缺什么（本轮不碰）

| 缺口 | 数量/内容 | 谁补 | 验收 |
|---|---|---|---|
| m4 bootstrap | `environment.json`、`freeze-stock.py`、`lock-requirements.py`、`pin-environment.py`、`pin-snapshot-inventory.py`、`requirements.lock.txt`、`snapshot-inventory.json` | agent 写/改 + **owner 审**；其中 environment/lock/inventory 可由 M4 venv/snapshot 重新生成，但**新哈希必须进新 BINDINGS** | 脚本可重复运行；owner 批准新哈希 |
| m4 original | `identity.json`、`manifest.json`、`outputs.jsonl` | **M4 设备**：在 `STOCK_COMMIT fe66a747…` 的干净 worktree 重跑冻结 | 542 请求 / 0 error；新哈希绑定 |
| A/A | `aa-calibration.json` | **M4 设备** | 新实测 `noise_floor` |
| deadline | **已定** `2026-12-21T00:00:00+00:00`（30 天） | owner 已签；到期未绿按 `blocked_overdue` 逐项报，不自动续期 | `remaining_seconds(1)` 不抛；census 的 `deadline` 转绿 |
| 契约/`.task-base`/verifier 权威 | 直接路径 | 受信控制器或 campaign dispatch | `require_final_authority()` 通过 |
| 542/2386 语义复核 | 542 例 | **独立 reviewer** | 全覆盖 `equivalent`，哈希绑定 |
| 32 GiB 主机 | 注册 8 例完整 ABBA | owner 提供/授权 | `bench.paired` 五块跑完 |

**为什么 10 份不能在本轮零设备补齐**：

- `identity.json` 含 `started_utc`、`load_seconds`，`outputs.jsonl` 含逐请求
  `collection_ms`，二者不可由代码确定性重建；
- `outputs.jsonl` 是 542 条完整输出，本机唯一可用的 m4 证据
  （`worktree-kept-data/.../clef-flash9b-m4-qualify/.../outputs.jsonl`，2026-10-18）
  只有 at-risk 164 条，且 `source_commit=798e0376…`，不是 `fe66a747…` 的 542 条冻结语料；
- 对 `requirements.lock.txt`，用两个现存 m4 venv 执行 `uv pip freeze` 得到的 SHA-256
  分别为 `97ce3fff…` 与 `dbdc00e9…`，都不等于钉死的 `8ed042ac…`；`environment.json`
  还含 macOS build，snapshot inventory 含 `checked_utc`。这些字节已随 10 月环境漂移，
  **不是「copies exist but were missed」**，不能伪装成原字节恢复。

## 4. 验证（CPU-only，实际跑过）

```bash
# 变更文件的测试（pytest venv）
/Users/haiyan-mini/Agent4Kernel/.venv/bin/python -m pytest -q \
  tests/test_clef_data_root_staging.py tests/test_clef_execution_binding.py \
  tests/test_gate_blockers.py tests/test_clef_gate_census.py
# 43 passed

# 同一组用 unittest，加 release/layout/registration/target 门
/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python -m unittest -q \
  tests.test_gate_blockers tests.test_clef_gate_census tests.test_clef_data_root_staging \
  tests.test_release_is_scrubbed tests.test_clef_registration tests.test_target_clef
# Ran 65 tests, OK

# 相邻 clef 测试
/Users/haiyan-mini/Agent4Kernel/.venv/bin/python -m pytest -q \
  tests/test_clef_request_boundaries.py tests/test_clef_ab_preflight.py \
  tests/test_clef_reassessment_runtime.py tests/test_target_clef_cli.py tests/test_hmz_clef_judge.py
# 37 passed, 3 skipped

# clef_flash 的非 MLX 子集
/Users/haiyan-mini/Agent4Kernel/.venv/bin/python -m pytest -q tests/test_clef_flash.py \
  -k "not DownChunk and not AneShare"
# 74 passed, 3 skipped

# 现场普查
/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python \
  -m enginetailor.tools.gate_blockers --json /tmp/gate-blockers-146-clean.json
# exit 1（五条命名 gate 仍被拦）；56/98 blocked，17 unique
```

**环境限制（与本次改动无关）**：`Agent4Kernel/.venv` 没有 `mlx_vlm`，所以
`test_clef_flash.py` 的 8 个 ANE 测试在该 venv 中失败；`clef-m4-ane-env` 有
`mlx_vlm` 但没有 pytest。`enginetailor.smoke` 在 lane venv 中因缺 `torch`
无法导入 `runtime/sequence/serve_openai/substrate` 等模块。这些都是既存环境缺口，
本轮没有安装或修改任何依赖。

## 5. 本轮不做

- 不跑 `qualify` / `gate.faithful` / `controls` / `bench.paired`，不打印任何 PASS；
- 不加载模型、不取 Metal 锁、不做测量；
- 不改 `BINDINGS`、不改 oracle/判据、不改 68.5% 默认；
- m4 deadline 由 owner 定（本轮已落地）；不替 owner 定新数据根 / 32 GiB 主机 / reviewer；
- 不把 staging 出来的部分根当成「可跑」：`validate_bindings()` 仍会因 10 份缺失失败。

## 6. 复现

```bash
# 1) 零设备 staging（默认根）
/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python \
  scripts/stage_clef_data_root.py --archive /Users/haiyan-mini/Agent4Kernel/EngineTailor

# 2) 只读普查
/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python \
  -m enginetailor.tools.gate_blockers --json /tmp/gate-blockers-146.json

# 3) per-protocol deadline 的选择现场
/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python - <<'PY'
from enginetailor.models.clef_flash import protocol_contract as pc
print(pc.CHIP, pc.DEADLINE)
print({k: v["DEADLINE"] for k, v in pc.PROTOCOLS.items()})
PY
```

## 7. Owner 决定（2026-11-21，#608）

owner 把 M4 deadline 定为 **`2026-12-21T00:00:00+00:00`（30 天）**，并列出窗口内要完成的
四件事：

1. `stage_clef_data_root.py` 的实际 staging（本轮 19/29；剩余要人补）；
2. M4 frozen stock corpus 重冻（`STOCK_COMMIT fe66a747…`，设备活）；
3. M4 `aa-calibration.json` 重测（旧 m1pro 是错宿主）；
4. 542-request / 2386-question 语义评审（最大的一块）。

**可行性判断**：四件在 30 天内都**不是技术上不可能**。第 4 件是唯一 agent 不能独立完成的：
必须由 owner 指定的**独立 reviewer** 完成，agent 不能自评；如果 30 天内无法安排 reviewer，
需要顺延的是这一件。第 2/3 件需要 M4 设备时间；第 1 件在 2/3 产出并获 owner 重新绑定后
是分钟级复制。另有一条不在四件之内的前置：完整注册 8 例 `bench.paired` 仍需要 **32 GiB
主机**（当前 16 GiB），否则四件做完也到不了全绿。本轮不请求顺延 deadline。

owner 同时明确：**到期不是失败**；到期未绿的正确结果是 `blocked_overdue` + 逐项说明，
续期必须由 owner 再签一次并在 census 里留下前后两个日期。本轮已把该规则写进 §1.1 与
`docs/gates-host-checks.md`，census 在到期前/后分别显示剩余天数与 `passed`。
