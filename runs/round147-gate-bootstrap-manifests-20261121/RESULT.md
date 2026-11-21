---
slug: round147-gate-bootstrap-manifests-20261121
title: 第 147 轮：模型恢复确认 + 注册 gate 的「环境/清单」重造器与候选产物
kind: paper-only / zero-device（不跑 gate、不测量、不改判据、不改默认）
device_runs: 0
gate: NOT_RUN（本轮不主张任何验收）
issue: '#609'
related: '#604/#606（第 144 轮解除清单）、#608/#610（per-protocol deadline 与 DATA_ROOT 暂存）、#389（普查）、#300/#301、#601/#602'
---

# 第 147 轮：模型恢复确认 + 环境/清单重造（解除清单 Step 2）

## 0. 一句话结论

- **模型调用正常**：本轮全程零超时，thread 里已回「能跑」（`#609` 评论）。
- 第 144 轮清单的 **Step 2（重生成环境/清单）已落地**：新增零设备重造器
  `scripts/clef_bootstrap_manifests.py`（含 14 条 CPU 测试），并在 M4 数据根重造了
  `environment.json`、`requirements.lock.txt`、`snapshot-inventory.json` 三份 bootstrap 文件，
  自校验通过。
- **内容是真的能用**：把三个候选哈希临时代入内存后，gate 自己的
  `validate_environment()` **PASS**（12964 个包 payload、0 变化；解释器、硬件、snapshot 文件全部吻合）。
- **但真实 census 不变（56/98、17 项）**：`BINDINGS` 仍钉着丢失的旧哈希，所以环境相关的 5 个
  blocker 仍显示 blocked。把三份候选哈希代入后 census 降到 **31/98、12 项**——
  这正是 owner 重绑后能拿到的结果。剩下的 7 份绑定（4 个 bootstrap 脚本 + 3 份冻结 stock 语料）
  仍要设备/重写，不在本轮范围。

## 1. 现场与探测（2026-11-21T01:4xZ，HEAD `0e1d2c71`）

- 模型探测：本轮所有调用正常，无 LlmError；按指示在 `#609` 回「能跑」后继续清单。
- 主机：Apple M4 / 16 GiB / 10 cores，macOS 27.0.1（26A434）；磁盘可用 ~15 GiB。
- lane venv：`/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env`（Python 3.12.10，
  mlx 0.32.3 / mlx-lm 0.32.0 / mlx-vlm 0.7.4）。
- snapshot：`/Users/haiyan-mini/Agent4Kernel/models/clef-flash-4bit-b5adbe2` → 实际
  `/Users/haiyan-mini/models/clef-flash-4bit-b5adbe2`（5.8 GiB）。
- 真实 census（生成前 = 生成后，`gate_blockers --json`）：
  **98 行 56 被拦、17 个去重项、5/5 命名子 gate 被拦**、deadline 已过 40.7 天。
- 生成前 bindings：**17/27 resolve、0 hash mismatch**（10 份缺）。

## 2. 做了什么

### 2.1 新增零设备重造器 `scripts/clef_bootstrap_manifests.py`

`build` 在**运行中的 lane venv** 下生成三份文件，`verify` 只读复检：

| 文件 | 内容 | 与 `validate_environment` 的关系 |
|---|---|---|
| `environment.json` | `root`、解释器 path/resolved/version/sha256、`platform`/`hardware`/`macos`、64 个 distribution 的 12964 个文件 size+sha256 | 逐字段复刻其检查；包/载荷按名字排序，字节可复现 |
| `requirements.lock.txt` | 64 个 distribution 的 `name==version`，按规范名排序 | 与 `uv pip freeze` 排序后逐行相同 |
| `snapshot-inventory.json` | snapshot 下全部 runtime 文件（与 `validate_environment` 完全相同的 `.cache`/`__pycache__` 过滤）、exceptions、assets manifest 哈希、`checked_utc` | `files` 与 gate 的 `actual` 比较口径一致 |

安全性质：

- `build` 拒绝钉系统解释器（`sys.prefix == sys.base_prefix` 直接退出 2）。
- 已存在不同字节时拒绝覆盖，除非 `--replace`；同字节重跑幂等。
- 不导入 MLX、不加载模型、不取锁、不测量；不修改 `BINDINGS`、判据或默认。
- 额外报告：14 个 `snapshot_contract.ASSETS` 是否齐全、size 是否变、snapshot 是否有多余文件。

测试：`tests/test_clef_bootstrap_manifests.py`（14 条，纯 CPU/合成树），覆盖 PEP 503 规范化、
lock 排序、manifest 结构/确定性、prefix 逃逸拒绝、snapshot 过滤、assets 报告、
拒覆盖/幂等、verify 对 payload 变化 / snapshot 漂移 / 硬件不同 / 缺文件的分辨。

### 2.2 在 M4 数据根生成候选产物（仓外，未改代码常量）

命令（lane venv）：

```bash
python scripts/clef_bootstrap_manifests.py build --protocol m4 \
  --assets ~/Agent4Kernel/EngineTailor/campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/assets.json
python scripts/clef_bootstrap_manifests.py verify --protocol m4
```

按仓库 AGENTS 的追踪要求，给 `#609` 补了 `## Blocks` / `## Blocked by`（均为 `None.`），
并在 PR 正文里加了唯一一行 `Issue: #609`。生成到
`DATA_ROOT=/Users/haiyan-mini/Agent4Kernel/clef-m4-phase0-20261017/data`：

| 文件 | 新 sha256 | 旧 `BINDINGS` |
|---|---|---|
| `bootstrap/environment.json` | `89c24342f30eaf00e6bd0dd6a017d79bc7d77e159a48e3c3de1699e77b44e68e` | `9262208f…` |
| `bootstrap/requirements.lock.txt` | `97ce3ffff6eb11058bb205f697507e5b0a4a275eeb56e4da00f30533e532bf2e` | `8ed042ac…` |
| `bootstrap/snapshot-inventory.json` | `5ce91e68058bb3fb3d664d4c567e98adbaeae7e7f80792dcb84ed65403cd4fae` | `d72971d0…` |

`snapshot-inventory.json` 的 `assets_manifest_sha256` 记为
`0e181600…`，来源是老 m1pro bootstrap 的 `assets.json`（同一 snapshot revision `b5adbe2`；
m4 自己的 assets manifest 不在盘上）。该字段 gate 不读，只作溯源；14 个运行时资产的
完整性由 `snapshot_contract.ASSETS` 的 size 检查负责。

可复现性：另在 `/tmp` 独立根重跑一次，`environment.json` 与 `requirements.lock.txt`
哈希完全相同；`snapshot-inventory.json` 仅 `checked_utc` 不同（`2026-11-21T01:51:36Z`），
其余字段逐字节相同。

## 3. 证据

### 3.1 内容自校验（不依赖旧哈希）

```text
BOOTSTRAP MANIFESTS VERIFIED (contents match this interpreter and snapshot; the pinned BINDINGS
hashes still differ until an owner re-binds them)
```

- `environment.json`：root = `clef-m4-ane-env`；解释器 sha256 = `62d77ce5…`；
  hardware = `Apple M4 / 17179869184 / 10`；64 包 / 12964 文件。
- `requirements.lock.txt`：64 行，与 `uv pip freeze --python …/clef-m4-ane-env/bin/python` 排序后 **零差异**。
- `snapshot-inventory.json`：16 个 runtime 文件；14 个 `ASSETS` 全部在位且 size 精确吻合；
  多出的 2 个见 §4。

### 3.2 census：真实 vs「候选重绑」反事实

在**单进程内**把三份候选哈希代入 `PROTOCOLS["m4"]["BINDINGS"]`（不写仓库、不改判据），
调用 gate 自己的 `validate_environment()` 与 `gate_blockers.Census`：

```text
validate_environment: PASS
checks_blocked: 56 -> 31
unique_blocked: 17 -> 12
environment_manifest / snapshot_inventory / pinned_interpreter / package_payloads /
hardware_identity: 5 个 gate 下全部 OK（package payloads: 12964 files, 0 changed）
```

仍被拦的 12 项：`aa_calibration, bindings, contract, deadline, faithful_receipt,
final_authority, original_corpus, request_ledger, request_protocol, semantic_review,
task_base, vision_corpus`。

其中真实 `bindings` 从 17/27 resolve 变成 **20/27 resolve、3 hash mismatch**（三份候选字节与旧钉值不同），
7 份仍缺：
`freeze-stock.py`、`lock-requirements.py`、`pin-environment.py`、`pin-snapshot-inventory.py`、
`original/{identity.json,manifest.json,outputs.jsonl}`。

### 3.3 跑过的检查

| 检查 | 结果 |
|---|---|
| `python -m unittest tests.test_clef_bootstrap_manifests`（lane venv，CI 同款调用） | 14 passed |
| `pytest tests/test_clef_bootstrap_manifests.py tests/test_gate_blockers.py` | 20 passed |
| `pytest tests/test_clef_flash.py` | 73 passed / 9 failed / 3 skipped；9 条失败均为**既有环境缺口**（该 venv 缺 `mlx_vlm`，在 `m4a012.py:34` 抛 `ModuleNotFoundError`），与本轮新增文件无关 |
| `python -m enginetailor.smoke` | 不可用：该 lane venv 无 `torch`（既有环境缺口，本轮未引入） |
| GitHub Actions `smoke` / `issue-contract` | **未启动**：check-run annotation 明确为「account payments have failed or your spending limit needs to be increased」；`main` 与 #610 的近 20 次运行同样失败，非本轮引入 |

## 4. snapshot 的一个发现（不阻塞，但要 owner 知道）

`validate_environment()` 的 `actual` 过滤只排除 `.cache` / `__pycache__`，所以清单必须列出
snapshot 下全部 runtime 文件。当前 snapshot 有 **16** 个：

- 14 个是 `snapshot_contract.ASSETS` 的模型资产，全部在位、size 精确吻合；
- 多出的两个是 **上游 snapshot 自带元数据**：`.gitattributes` 和
  `.eval_results/typed-decisions.yaml`（均与 snapshot 同批，2026-10-13），不是本仓 gate 的产物，
  也不会被 gate 重写。

所以「14 个 asset 与清单一致」与「inventory 16 个 runtime 文件」并不矛盾：前者是资产表，
后者是 gate 的文件过滤口径。重造器把这两个多余文件作为 note 打出来，不静默吞掉。

## 5. 两个 lane venv 仍是 owner 选择

`clef-m4-ane-env` 与 `clef-m4-env` 的版本核心相同，但前者多 6 个包
（`attrs, cattrs, coremltools, mpmath, pyaml, sympy`），两者的 `uv pip freeze` 与钉死的
`8ed042ac…` 都不等。本轮用 **`clef-m4-ane-env`**（#144 普查用的 lane venv、campaign 名也是 ane）
生成候选；若 owner 认定原环境是 `clef-m4-env`，用同一工具在该 venv 重跑即可，不需要改代码。
重造器接受「运行中的解释器」，把这个选择留给 owner，而不是写死。

## 6. 仍缺什么、谁补（更新版）

| 项 | 谁 | 最小动作 | 验收 |
|---|---|---|---|
| 三份 bootstrap 文件重绑 | **owner qhy991** | 审 §2.2 的字节，把 3 个新 sha256 写进 `PROTOCOLS["m4"]["BINDINGS"]` | `validate_environment()` 用真实 `BINDINGS` PASS；census 的 5 个环境 blocker 转绿 |
| 4 个 bootstrap 脚本的 in-root 副本 | agent（owner 批准后） | `freeze-stock.py` 仍需按 m1pro 模板改写（设备脚本）；另外 3 个已由本 PR 的仓内工具替代，但旧路径的钉死哈希不可能再匹配 | 脚本可重复运行；新哈希进新 `BINDINGS` |
| 3 份冻结 stock 语料 | agent（设备） | M4 上跑 stock 冻结，542 请求 / 0 error | `original/manifest.json` 的 `source_commit=fe66a747…` |
| A/A 标定 | agent（设备） | M4 重测 `aa-calibration.json` | 新 `noise_floor` 实测 |
| m4 deadline 值 / 新数据根 / 32 GiB 主机 / 独立 reviewer | **owner qhy991** | 一条明确决定；deadline 落地已由 `#610` 提案 | 决定可引用 |
| 编译契约 / `.task-base` / verifier 权威 / request ledger | owner / 受信控制器 | campaign dispatch 生成 | `final_authority` 通过 |
| 542/2386 语义复核 | 独立 reviewer | 逐例 verdict | review 覆盖 542/2386 |

## 7. 风险与边界

1. **候选哈希不是旧哈希**：本轮的 3 份文件是「可复现的重造」，不是「逐字节恢复」；
   在 owner 重绑前，gate 仍会报 `hash changed`。本轮没有、也不应该改 `BINDINGS`。
2. **`checked_utc` 使 inventory 天然不可字节复现**：m1pro 的旧文件同样带时间戳；
   其余字段已逐字节对齐。
3. **`snapshot-inventory.json` 不含大权重哈希**：与旧 schema 一致，只列文件；
   `snapshot_weights` 由 `ASSETS` 的 size 检查负责（本轮 14/14 精确）。
4. **环境 manifest 绑定当前 venv 的 12964 个文件**：任何包升级都会使其失效；
   这是 `validate_environment` 的既有语义，不是本轮新增的脆弱性。
5. **本轮未跑 gate、未测量、未改默认**：所有数字都是零设备的文件/普查证据。
6. **仓库级 CI 不可用**：GitHub Actions 因账号计费/spending limit 无法启动（近 20 次
   `main` 运行同样失败）。本轮以本地检查为准；这不影响代码审查，但在计费恢复前不会有绿色 CI。

## 8. 本轮不做

- 不写 `BINDINGS`、不改 deadline、不改判据、不改默认（7168 仍 opt-in）。
- 不跑 `qualify` / `gate` / `bench.paired`，不加载模型、不取 Metal 锁、不测量。
- 不重建 stock 语料、不重测 A/A、不写 `freeze-stock.py`（Step 3，设备）。
- 不删除/移动 snapshot 里的上游元数据。
