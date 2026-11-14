---
run: clef-gate-blockers-20261114
issue: 389
round: 67
device_runs: 0
lock_held: none
verdict: 普查完成 —— 5/5 子 gate 被拦；DATA_ROOT 是共同项，不是唯一项；#300 记录无误但不完整
date: 2026-11-14
---

# #389 第 67 轮：注册 gate 的多重阻拦普查

> **给 owner 做「78.125% 能否从 opt-in 转正式验收」决定的输入，不代替决定。**
> 本文件不写 KEEP/STOP，不对 78.125% 本身表态。

## 0. 一句话结论

**五个注册子 gate 全部被拦（5/5）。** `DATA_ROOT`(m4) 缺失是真的，但它只解释
其中一类；守卫在 lane venv 下现场报出 **21 条去重后的阻拦项，其中 9 条 #300
没记过**；用本机系统 `python3` 跑则是 22 条 / 10 条，多出的一条是当前解释器
没有 pinned MLX —— 这也是一条真实的阻拦。

**能立刻改变结论的三条（都与 DATA_ROOT 无关）：**

1. `protocol_contract.DEADLINE = 2026-10-11T09:24:14+00:00`，在普查时**已过 34.3 天**；
   `gate.faithful` / `explore_gate` / `bench.paired` 一进采集就抛
   `campaign deadline has passed`。`qualify` 不读 deadline，因此它不受这一条影响。
2. **没有编译 final-best 契约 / `.task-base` / verifier 权威**：直接跑
   `python -m enginetailor.models.clef_flash.gate` 会在 `require_final_authority()`
   与 `verify_compiled_contract()` 处停住；`controls` 同样要过 `require_final_authority()`。
3. **没有前序 `runs/clef-gate/latest-faithful.json`**：`controls` 的输入是
   faithful 的回执，不是数据根。faithful 没跑成，controls 就永远没有输入。

**一条重要的路径区分**：仓内的可信 HMZ 执行器
（`orchestrate/hmz_clef_judge.py`）会**自己写编译契约与 `.task-base`、设 verifier
角色、用配置里的 `deadline_utc` 覆盖 `protocol_contract.DEADLINE`、并启动独立
reviewer**。所以上面第 1/2 条是**直接命令路径**的阻拦；在 HMZ 路径上它们是执行器
输入，不是硬编码的失败。HMZ 路径仍需要 `DATA_ROOT` 与一份外部可信 config
（`data_root` / `deadline_utc` / `review_command` / `seed_commit` 等）；仓内没有
这份 m4 config。**结论不是「gate 永远跑不了」，而是「直接路径现在跑不了；
HMZ 路径只差数据根 + 外部 config/reviewer」。**

## 1. 复现

```
python -m enginetailor.tools.gate_blockers \
    --now 2026-11-14T17:30:00+00:00
```

- 输出 JSON（schema `enginetailor.gate_blockers.v1`），每项
  `{gate, requires, present, blocked, detail, phase, new_since_300}`；
- 退出码：0 = 所有子 gate 均未被拦；1 = 至少一个被拦（本次为 1）；2 = 用法错误；
- 零设备：守卫不加载模型、不导入 MLX、不取 Metal 锁、不跑 gate；只读仓库、
  数据根、git 状态、当前解释器的包元数据。

本次的完整 JSON 不进仓（可由上面命令重新生成）；本文件引用的是
`--now 2026-11-14T17:30:00+00:00` 的现场结果。lane venv
`/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python` 的结果为 21 条 / 9 条新；
系统 `python3`（3.14，无 MLX）为 22 条 / 10 条新。差异只有 `runtime_versions`。

## 2. 五个子 gate 的现场总表

lane venv 运行；括号内为 `blocked/checks`。

| 子 gate | 入口 | 现场 | 主要被拦项 |
|---|---|---:|---|
| `qualify` | `qualify.py:218` | **9/14 被拦** | 数据根/27 份 bindings、stock 语料、评测 suite、环境清单、snapshot 清单、pinned 解释器、包哈希、硬件 |
| `gate.faithful` | `gate.py:163` | **16/21 被拦** | 上述 + deadline + 编译契约 + `.task-base` + final authority + timing/AA + 语义复核 |
| `controls` | `gate.py:105` | **7/8 被拦** | 数据根/bindings、编译契约、final authority、**前序 faithful 回执** |
| `explore_gate` | `explore_gate.py:250` | **17/22 被拦** | 上述 + deadline + `.task-base` + 性能 amendment + 请求协议 + 请求账本 |
| `bench.paired` | `bench.py:124` | **13/18 被拦** | 数据根/bindings、stock 语料、评测 suite、环境、deadline、`.task-base`、timing/AA |
| `qualify.images` | `qualify.py:218` + `vision_corpus.py` | **10/15 被拦** | 上述环境项 + **vision 语料根**（仅 `--images` 需要，默认 text 路径不读） |

**在盘上的少数几条**（lane venv）：模型 snapshot（14/14 pinned asset 尺寸吻合，
5.79 GiB）、`reference.py` 与 snapshot 的 `clef_mlx.py`（都等于
`REFERENCE_SHA256`）、源码干净（提交守卫后）、磁盘 ≥4 GiB、
以及 lane venv 里的 MLX 版本。

## 3. 27 份 BINDINGS 的现场状态（这是 DATA_ROOT 那一类）

m4 `BINDINGS` 共 27 项，`data_path()` 把**每一项**都解析到 `DATA_ROOT` 下：

| 位置 | 数量 | 现场 |
|---|---:|---|
| `targets/clef-flash9b-4bit-m1pro-text-b1-4k/**` | 16 | **在仓内，16/16 字节哈希逐位吻合**；但 `data_path()` 不会去仓内取，所以对 gate 仍是不可达 |
| `campaigns/clef-flash9b-m4-ane-20261018/**` | 10 | **缺失**：7 份 `bootstrap/{environment.json, freeze-stock.py, lock-requirements.py, pin-environment.py, pin-snapshot-inventory.py, requirements.lock.txt, snapshot-inventory.json}` + 3 份 `original/{identity.json, manifest.json, outputs.jsonl}` |
| `campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/tokenization.json` | 1 | **缺失**；但本机 m1pro 12h 旧副本的字节哈希 `576faa38…` **正好等于** m4 BINDINGS 里的值 |

准确拆分是 **11 份 `campaigns/` = 8 bootstrap（m4-ane 7 + m1pro-12h 1）+ 3 original**。

**11 份在本地旧副本里的可恢复性**（逐个 `find` + `sha256`，不是推断）：

| 文件 | 本机旧副本 | 结论 |
|---|---|---|
| `tokenization.json` | m1pro 12h `bootstrap/` | **字节完全一致，可原样恢复**（1/11） |
| `freeze-stock.py` | m1pro 12h `bootstrap/` | 有模板，字节不同；需按 m4 重跑/重签 |
| `pin-environment.py` | m1pro 12h `bootstrap/` | 有模板，字节不同；可用 m4 lane venv 重生成 |
| `requirements.lock.txt` | m1pro 12h `bootstrap/` | 字节不同；需按 m4 venv 重锁 |
| `snapshot-inventory.json` | m1pro 12h `bootstrap/` | 字节不同；需按 m4 snapshot 重生成 |
| `lock-requirements.py` | 未找到 | 需重写 |
| `pin-snapshot-inventory.py` | 未找到 | 需重写 |
| `original/{identity,manifest,outputs}.json*` | m1pro 的不同 | 只能在 m4 上重跑 stock 后重新冻结 |

**没有找到 `clef-flash9b-m4-ane-20261018` 的完整副本**，搜索范围：本仓 git 历史
（campaign 路径在 `.gitignore` 里，历史里没有）、`worktree-kept-data`、
`~/Agent4Kernel`、`~/Documents/Infinity/Agent4Kernel`、T7 的
`Agent4Kernel-backup-20261105` 与 `Archives/mini-20261020`（含
`clef-m4-preparation` 归档）、以及 Spotlight `mdfind`。这是有界搜索，不是全盘
逐字节取证；但足以说明“本地没有一眼可用的副本”。

**权重不是阻拦项**：m4 snapshot `/Users/haiyan-mini/Agent4Kernel/models/clef-flash-4bit-b5adbe2`
的 14 个 pinned asset 全部在，尺寸 14/14 吻合（5.79 GiB）；`reference.py` 与
snapshot 的 `clef_mlx.py` 都等于 `REFERENCE_SHA256`。`--hash-snapshot` 可进一步
逐字节验证。

## 4. 每个子 gate 的输入与缺失

### `qualify`（`qualify.py:218`）

**读什么**：`validate_environment()`（environment.json、snapshot-inventory.json、
pinned interpreter、包 payload 哈希、硬件身份）、`load_experiment()`（27 份 bindings、
`original/{manifest,outputs}.json*`、`targets/.../evaluation` 的 542 例 / 2386 问）、
snapshot、`loader.VERSIONS`、`reference.py`、clean source、≥4 GiB 磁盘；
`--images` 另读 vision root。

**本机缺失**：DATA_ROOT（连带 27 份 bindings、environment/snapshot 清单、stock
语料、评测 suite、pinned 解释器/包/硬件）。**本机在**：snapshot、reference、
磁盘、lane venv 的 MLX 版本。

**关键**：`qualify` **不调用 `remaining_seconds()`**，所以过期的 `DEADLINE`
**不挡它**。挡住它的是数据根/环境/权重这组。`--images` 额外缺
`DATA_ROOT/targets/clef-flash9b-4bit-m4-vision-b1-4k`（`vision_manifest.json`
已钉 m4 stock outputs 哈希 `1101f6a5…`，但 requests/images/outputs 文件不在盘上）。

### `gate.faithful`（`gate.py:163`）

**读什么**：`qualify` 的全部环境/语料前置，加上：

- `gate.main()` 先调 `require_final_authority()`（`gate.py:268`）：
  `validation_scope == final_best`、protocol v2、`ENGINETAILOR_REQUEST_ROLE=verifier`、
  无 `ENGINETAILOR_REQUEST_BUDGET`、`best_candidate_commit == HEAD`、engine 源不是
  被禁止的 stock 构建；
- `faithful()` 再 `verify_compiled_contract(TASK.md, .task-contract.json)`；
- `remaining_seconds(4800)`（`gate.py:182`）→ **过期 deadline 直接抛**；
- `bootstrap/timing-suite.json`、`bootstrap/aa-calibration.json`（`bench.paired`）；
- 采集后的 `runs/clef-gate/reviews/<commit>/<hash>/review.json`（542 例逐例 verdict，
  `gate.py:245` 等 600 s）。

**本机缺失**：数据根/环境/语料、deadline、编译契约、`.task-base`、
final authority、timing/AA、语义复核。**注意**：`TASK.md` / `.task-contract.json`
是编译任务 worker 的产物，任何普通 checkout 都没有；列出来是为了清单完整，
对正常 dispatch 的 task worker 它们本来就该在。`TASK.md` 的缺失不是 gate 的
缺陷，是“从这个 worktree 直接跑不了”。

### `controls`（`gate.py:105`）

**读什么**：`gate.main()` 的 `require_final_authority()`、`load_experiment()`（27 份
bindings + 542 例 + stock 语料）、`source_commit`、以及
`runs/clef-gate/latest-faithful.json`（同 source + 同 original manifest 的回执），
回执里的 run 文件和 outputs 必须哈希吻合，且未修改的 faithful 观察必须过
`compare()`。然后才做 swap/nan/missing_id 三个负控制。

**本机缺失**：数据根/bindings、编译契约/authority、**前序 faithful 回执**。
`controls` 是 faithful 的下游；faithful 跑不成，它没有输入。`controls` 不读
deadline，也不重新 `validate_environment()`。

### `explore_gate`（`explore_gate.py:250`）

**读什么**：编译契约里的 v2 exploration 协议（20/16/4）、protocol amendment 文件
及其哈希、`PERFORMANCE-SHARE-v3.md` 的 owner 批准哈希、`ENGINETAILOR_REQUEST_ROLE`
（worker/verifier）、`ENGINETAILOR_REQUEST_BUDGET` 给出的 **canonical round ledger**
（在 `EXECUTION_CAMPAIGN_PATH / request-budgets`，即
`campaigns/clef-flash9b-m1pro-mlx-10h-20261010/request-budgets`，**第三个 campaign 目录**）、
`ENGINETAILOR_REQUEST_ROUND`、`validate_environment()`、`load_experiment()`、
`bootstrap/timing-suite.json`（`TIMING_SHA256` + 八例 `CASE_IDS`）、
`bootstrap/aa-calibration.json`、`.task-base`、`remaining_seconds()`。

**本机缺失**：数据根/环境/语料、deadline、编译契约、`.task-base`、timing/AA、
performance amendment、request protocol、request ledger。

### `bench.paired`（`bench.py:124`）

**读什么**：`.task-base` 的完整 baseline commit、`validate_environment()`、
`load_experiment()`（stock 语料 + suite）、`bootstrap/timing-suite.json`、
`bootstrap/aa-calibration.json`、snapshot、`remaining_seconds(600)`、5 块
ABBA（`baseline_tree` 需要该 commit 在 git 对象里）。`bench.py:197` 的
`--measure` 也走同一组环境/语料/`remaining_seconds`。

**本机缺失**：数据根/环境/语料、deadline、`.task-base`、timing/AA。
`bench.paired` 不读编译契约；它通常由 `gate.faithful` 调用，单独跑
`python -m ...bench` 时需要显式 `--baseline-commit`。

## 5. #300 没记的阻拦项（新项）

按 lane venv 的 9 条 + 系统解释器的 1 条 + HMZ 路径的 1 条分开列。
`source_clean` 在提交本守卫后已为 true，单独说明、不计入下表。

| # | 阻拦项 | 挡谁 | 现场证据 | 与 DATA_ROOT 的关系 |
|---:|---|---|---|---|
| 1 | **过期 `DEADLINE`** | `gate.faithful`、`explore_gate`、`bench.paired` | `2026-10-11T09:24:14+00:00`，普查时已过 **34.3 天**；`remaining_seconds()` 抛 | **无关**；恢复数据也不会消失 |
| 2 | **无编译 final-best 契约** | `gate.faithful`、`controls`、`explore_gate` | 本 checkout 无 `TASK.md` / `.task-contract.json`；`require_final_authority()` 要求 `final_best`/v2/verifier | 无关（生命周期产物；HMZ 会生成） |
| 3 | **无 `.task-base`** | `gate.faithful`、`explore_gate`、`bench.paired` | 本 checkout 无 `.task-base` | 无关（生命周期产物；HMZ 会写） |
| 4 | **无 verifier 权威** | `gate.faithful`、`controls` | `ENGINETAILOR_REQUEST_ROLE` 未设/不是 `verifier`；`best_candidate_commit != HEAD` | 无关（HMZ 设角色并准备契约） |
| 5 | **无前序 faithful 回执** | `controls` | `runs/clef-gate/latest-faithful.json` 不存在 | 无关；是 faithful 的下游依赖 |
| 6 | **542 例 / 2386 问语义复核未做** | `gate.faithful` | `runs/clef-gate/reviews/<HEAD>/` 为空；review 必须覆盖 542 例且逐例 `equivalent` | **不是数据根文件**；采集后必须另做 |
| 7 | **explore 请求协议缺** | `explore_gate` | 无 v2 20/16/4 编译契约、无 protocol amendment 绑定 | 无关（受信控制器输入） |
| 8 | **explore 请求账本缺** | `explore_gate` | `ENGINETAILOR_REQUEST_BUDGET`/`ROUND` 未设；ledger 目录在 m1pro-10h campaign 下 | 无关（受信控制器输入） |
| 9 | **vision 语料根缺** | `qualify --images` | `DATA_ROOT/targets/clef-flash9b-4bit-m4-vision-b1-4k` 不存在；manifest 已钉 m4 stock outputs | 是另一个数据根；默认 text 不受影响 |
| 10 | **当前解释器缺 MLX** | `qualify`/`faithful`/`explore`/`bench` | 系统 `/opt/homebrew/...3.14`：mlx/mlx-lm/mlx-vlm 全 MISSING；lane venv 3.12.10 为 0.32.3/0.32.0/0.7.4 | **无关**；用 lane venv 即解除 |
| 11 | **HMZ config 缺** | HMZ executor 路径 | 仓内无 m4 的 `data_root`/`deadline_utc`/`review_command` config；`--hmz-config` 未提供时守卫报 absent | 是外部输入；不是 gate 代码缺陷 |

`source_clean` 在守卫提交前会被 `git ls-files --others` 报出来，提交本分支后为 true；
它是 worktree 状态，不是这台 mini 的 host 缺陷，故不列入上表。

**不是独立阻拦、而是 DATA_ROOT 下游的项**：`environment_manifest`、
`snapshot_inventory`、`pinned_interpreter`、`package_payloads`、
`hardware_identity`、`timing_suite`、`aa_calibration`、`performance_amendment`。
其中 `timing-suite.json` / `aa-calibration.json` **不在 BINDINGS 里**（没有哈希可对），
即使 27 份受信证据全恢复，它们仍要单独造并重新背书；这是比“恢复 DATA_ROOT”
多出来的一层。

## 6. 路径一：重建

目标不是“有数据就行”，是让 `validate_bindings()` + `validate_environment()` +
`load_experiment()` + `remaining_seconds()` 全部通过。

| 要造什么 | 量 | 谁能造 / 现状 |
|---|---|---|
| 11 份缺失的 `campaigns/` 文件 | 1 份 tokenization、7 份 bootstrap、3 份 original | tokenization **可从本机 m1pro 12h 旧副本原样恢复**（哈希一致）；m1pro 的 `freeze-stock.py` / `pin-environment.py` 可作模板但字节不同；`lock-requirements.py` / `pin-snapshot-inventory.py` 本机无副本，需重写 |
| 冻结 stock 语料 `original/outputs.jsonl` + `manifest.json` + `identity.json` | **542 请求 / 2386 问**，`errors=0` | 在 m4 上按 `STOCK_COMMIT fe66a747` 跑 stock；commit 在本仓、snapshot 在盘上，**可做**，但是**设备活**。m1pro 的 542 请求冻结在 `manifest.json` 里从 `03:24:47` 到 `04:38:44`（约 74 分钟）；m4 未测，但量级是小时级。`freeze-stock.py` 的 m1pro 模板需适配 m4 |
| 评测 suite `targets/.../evaluation` | 542 例的 requests + labels + `MANIFEST.json` | 16 份文件**已在本仓**且哈希吻合；只需在 DATA_ROOT 下提供同一份（或修改 `data_path()` 的解析规则，见路径二） |
| `bootstrap/timing-suite.json` | 8 例计时子集 + stratum | **不在 BINDINGS**；需 owner 定义/确认，旧哈希 `TIMING_SHA256` 只能校验，不能凭空重建 |
| `bootstrap/aa-calibration.json` | A/A `noise_floor` | **不在 BINDINGS**；需要干净 A/A 标定。第 66 轮实测本机干净六例 3.11%、short5 3.98%，而 owner 4×4 网格同 band 地板是 0.37–0.77%（`runs/clef-ab68-prep-20261114/RESULT.md` §4）；新标定不能拿旧数字充数 |
| `request-budgets/` | 每轮 20 请求（16 worker + 4 verifier） | 受信控制器；目录在 `campaigns/clef-flash9b-m1pro-mlx-10h-20261010`，不是 m4 campaign |
| environment / snapshot inventory / requirements lock | 1 份 environment、1 份 inventory、1 份 lock | lane venv（Python 3.12.10 + mlx 0.32.3/0.32.0/0.7.4）在盘上，可按它重生成；但 m4 的 `pin-*` 脚本无本地副本 |

**重建路径最硬的一点**：四个 bootstrap 脚本（`freeze-stock.py`、`pin-environment.py`、
`pin-snapshot-inventory.py`、`lock-requirements.py`）**本身就在缺失的 DATA_ROOT 下**；
本机只有 m1pro 的两个模板（且字节不同），另外两个没有。**重建工具在要重建的东西里面。**

**重新冻结的后果**：`original/{identity,manifest,outputs}` 的字节、`environment.json`、
`snapshot-inventory.json` 都会变；`BINDINGS` 的 27 个哈希要重新绑定（owner 审核），
`load_experiment()` 的 542/2386 断言仍要满足。这不是“恢复”，是**重新定义受信语料**，
属于 owner 决定。

## 7. 路径二：修订验收（仓内冻结 suite + probability drift）

**先说清楚它能做什么、不能做什么。** 仓内 suite 本身是完整的：16/16 文件哈希吻合，
`targets/.../evaluation` 解出 542 例 / 2386 问（`fact_evaluation_suite` 现场验证）。
但 **probability drift 需要 stock 概率基线**，而基线就是缺失的
`original/outputs.jsonl`。所以“用仓内 suite + probability drift 替代”至少要同时做两件事：

1. 让 `load_experiment()` 接受**仓内** suite（或把 16 份 targets 文件放进 DATA_ROOT）；
2. 提供一份**本地重跑的 stock 概率基线**（不能是 m1pro 的基线，m4 stock 不同），
   并把它绑定为新的 drift 参考。

**要改的文件**（本轮只指出，没有改）：

- `enginetailor/models/clef_flash/protocol_contract.py` —— `PROTOCOLS[m4]` 的
  `DATA_ROOT`/`BINDINGS`、`load_experiment()` 的语料来源与 542/2386 断言、
  `DEADLINE`；这是整个受信协议的核心，whole-file protected；
- `enginetailor/models/clef_flash/gate.py` —— `faithful()` 的
  `verify_compiled_contract()`、`remaining_seconds()`、review 等待；
- `enginetailor/models/clef_flash/bench.py` —— `paired()`/`measure_current()` 对
  `timing-suite.json` / `aa-calibration.json` 的读取。

**改完能跑哪几个 gate？** 只改语料绑定，**五个 gate 一个也跑不起来**：

| 子 gate | 换语料后 | 仍缺 |
|---|---|---|
| `qualify` | 仍不能跑 | environment.json、snapshot-inventory.json、pinned 解释器/包/硬件（都在缺失的 DATA_ROOT 下） |
| `gate.faithful` | 仍不能跑 | 上述 + deadline + 编译契约 + `.task-base` + final authority + timing/AA + 语义复核 |
| `controls` | 仍不能跑 | 前序 faithful 回执（faithful 本身被上面挡住） |
| `explore_gate` | 仍不能跑 | 上述 + v2 契约、performance amendment、请求账本、两个 env |
| `bench.paired` | 仍不能跑 | environment/inventory + timing/AA + deadline + `.task-base` |

**代价**：如果为了绕开数据根而放弃 `validate_environment()` 和
`aa-calibration.json`，就同时放弃了“解释器/依赖字节级钉死”和“noise_floor 有锚”。
第 66 轮刚测到本机 A/A 底噪 3.11–3.98%，大于待验收的 3.17–3.31% 效应
（`runs/clef-ab68-prep-20261114/RESULT.md` §4）；**没有新标定就没有判据**。
要不要付这个代价，是 owner 的决定，本文件不替你定。

## 8. HMZ 可信执行器路径（为什么 deadline/契约不是“永远”的阻拦）

`orchestrate/hmz_clef_judge.py` 是仓库里的可信 native-task 适配器，和直接
`python -m ...gate` 不是同一条路径：

- `prepare_final_contract()`（`:157`）写 `TASK.md` / `.task-contract.json` /
  `.task-base`，设 `validation_scope=final_best`、`verifier_request_limit=611`；
- final 分支（`:197` 起）设 `ENGINETAILOR_REQUEST_ROLE=verifier`、清掉
  `ENGINETAILOR_REQUEST_BUDGET`、把 `protocol.DEADLINE` 覆盖成
  `config["deadline_utc"]`、把 `ENGINETAILOR_CLEF_DATA_ROOT` 设成
  `config["data_root"]`，然后跑 `g.require_final_authority(); g.faithful(); g.controls()`；
- 它还会启动 `config["review_command"]` 指定的独立 reviewer，处理 542 例语义复核。

**所以：**

- **直接路径**的 deadline/契约/`.task-base`/authority/语义复核，在 HMZ 路径上由
  执行器提供或覆盖；
- **DATA_ROOT 仍是 HMZ 路径的硬阻拦**：它从 config 取 `data_root`，不会凭空造出
  11 份 campaign 文件；
- **HMZ 自身的额外前置**：一份外部可信 config（`data_root`、`deadline_utc`、
  `review_command`、`seed_commit`、`mutable_paths`、evidence root）与可执行的
  reviewer。仓内**没有**这份 m4 config；守卫 `--hmz-config` 未提供时在
  `executor.hmz_config` 里报 absent。
- 这不是“绕过判据”：HMZ 仍然是 `gate.faithful()` + `controls()` + 独立 review，
  只是把 deadline/契约/角色/reviewer 变成受信执行器的输入。

**给 owner 的读法**：如果打算走 HMZ 路径，真正要解决的是
**数据根（11 份 campaign 文件 + 环境/inventory）+ 一份可信 config + reviewer**；
如果打算直接跑模块命令，还要额外处理 deadline、编译契约、`.task-base` 与
verifier 权威。两条路的共同硬项都是数据根。

## 9. 判据对照

| 判据 | 结果 |
|---|---|
| C1 现场检测，不是硬编码清单 | **通过**。守卫从 `protocol_contract` 的真实常量取 DATA_ROOT/BINDINGS/CAMPAIGN_PATH/EXECUTION_CAMPAIGN_PATH/DEADLINE；源码不含 `/Users/...`、`clef-m4-phase0`、`import mlx`（测试 `test_census_contains_no_baked_machine_path_or_model_import` 强制） |
| C2 五个子 gate 分开列 | **通过**。`qualify` / `gate.faithful` / `controls` / `explore_gate` / `bench.paired` 各自有 `requires/present/blocked` 行；`qualify.images` 单列 |
| C3 输出 `{gate, requires, present, blocked}` | **通过**。另有 `detail/phase/new_since_300`；`blocked == not present` |
| C4 可重复 | **通过**。`report()` 可重复调用；同一 `--now` 下 6 个单测稳定 |
| C5 ≥5 个被拦子项 | **通过，5/5**。`#300` 的五项都在；**#300 不是错，是不完整** |
| C6 两条路径 | **通过**。§6 重建、§7 修订验收、§8 HMZ；均只陈述不替 owner 选 |
| C7 零设备、不改判据 | **通过**。`device_runs: 0`；无模型/MLX/锁；只新增守卫、测试与 META/RESULT |

## 10. 本轮没做什么

- 不恢复 `DATA_ROOT`、不重建任何受信证据、不改 `DEADLINE`/BINDINGS/
  oracle/判据、不改任何既有 run 的证据；
- 不跑 gate、不加载模型、不取 Metal 锁、不新建 ANE 包；
- 不判断 78.125%（`CLEF_ANE_INT8=8352`）是否应转正式验收；
- 不把“HMZ 路径可行”当成“gate 已验收”；本文件没有验收结论。

## 11. 复现与检查

```
# 本机系统解释器（会多报 runtime_versions 一条：无 MLX）
python -m enginetailor.tools.gate_blockers --now 2026-11-14T17:30:00+00:00

# 目标 lane venv（推荐；mlx 版本吻合）
/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python \
    -m enginetailor.tools.gate_blockers --now 2026-11-14T17:30:00+00:00

# 测试
python -m unittest tests.test_gate_blockers          # 6 OK
python -m unittest tests.test_clef_flash             # 81 OK（lane venv）
```

守卫源码：`enginetailor/tools/gate_blockers.py`；测试：`tests/test_gate_blockers.py`。
