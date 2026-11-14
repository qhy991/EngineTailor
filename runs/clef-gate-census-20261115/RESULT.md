---
run: clef-gate-census-20261115
issue: 389
round: 67
device_runs: 0
lock_held: none
verdict: 普查完成 —— 5/5 子 gate 被拦；#300 记录无误但不完整（漏记 11 条）
date: 2026-11-15
---

# #389 第 67 轮：注册 gate 的多重阻拦普查

> **这份普查是给 owner 做「78.125% 能否从 opt-in 转正式验收」决定的输入，不代替决定。**
> 本文件不对 78.125% 本身表态，不写 KEEP/STOP。

## 0. 一句话结论

**五个子 gate 全部被拦（5/5）**，被拦条目合计 **46** 次、去重后 **17 条**不同的阻拦项。
`#300` 记的 `DATA_ROOT` **没错，但不完整**：它只覆盖 17 条里的 6 条，
**另有 11 条是它没记过的**，其中 **7 条与 `DATA_ROOT` 无关 —— 把数据全恢复也不会消失**。

## 1. 验收条件对照（META §2）

| 判据 | 结果 |
|---|---|
| C1 不是硬编码清单 | **通过**。`grep -c "clef-m4-phase0\|Agent4Kernel\|clef-flash9b-m4-ane\|DATA_ROOT 缺失"` = **0** |
| C2 现场检测 | **通过**。每条都带实际证据（路径 / 存在与否 / 哈希比对 / 剩余天数） |
| C3 `present ∪ blocked == requires` | **通过**，五个子 gate 全部满足且 `present ∩ blocked = ∅` |
| C4 可重复 | **通过**。连跑两次 `cmp` 逐字节相同 |
| C5 被拦子项 ≥ 5 | **通过，5/5** —— 与 #300 §5 的五项一致 |
| C6 两条路径 | 见 §5、§6 |
| C7 零设备不改判据 | **通过**。无模型、无锁、无新 ANE 包；只新增 `experiments/` 只读脚本与本 run 的 META/RESULT |

**C5 判定：#300 的记录不是「有误」，是「不完整」。** 它记的那条是真的，
子 gate 数量也对得上，所以不触发「少于 5 → 报我」那一支。

## 2. 怎么做到「不是会过期的清单」

这是第 56–65 轮反复踩的坑，所以前置**不是我列的，是从源码读出来的**：

1. **哪些前置** —— `ast` 解析五个入口函数，沿包内调用**递归跟进**（深度上限 6，带环检测），
   收集 `data_path(...)` / `os.environ[...]` / `ROOT / "..."` / `remaining_seconds(...)` / `validate_bindings()` 这些**取资源的动作**；
2. **前置指向哪 ——** 把 AST 表达式**对着真实导入的模块常量求值**
   （`pc.DATA_ROOT` / `CAMPAIGN_PATH` / `TARGET_PATH` / `EXECUTION_CAMPAIGN_PATH` / `BINDINGS` / `DEADLINE`），
   并静态求值每个模块的顶层赋值（拿到 `ROOT`、`EVIDENCE` 这类模块常量，**不 import，不触发副作用**）；
3. **在不在** —— 现场 `Path.exists()` / `sha256` 比对 / 读 `os.environ` / 求 deadline。

所以换芯片、换 campaign、改 `ENGINETAILOR_CLEF_DATA_ROOT`、往 `gate.py` 里加一条新前置，
这份普查都会自己跟着变，不需要有人记得来改清单。

> **本轮我自己踩了两次，都修了，记在这里：**
> - 把 `ENGINETAILOR_REQUEST_ROLE`（默认值 `"worker"`，一个**角色名**）当成了路径前置，
>   报了一条假阻拦。改法不是加例外，是**只认被 `Path(...)` 包着的** `os.environ.get`——
>   这个判断同样来自源码，不是猜默认值长得像不像路径。
> - 漏了 `controls` / `gate.faithful` 要的 `runs/clef-gate/latest-faithful.json`，
>   因为 `gate.py` 的模块常量 `EVIDENCE` 不在求值作用域里。加了顶层赋值求值后补上。
>   **这条恰好是 #300 没记过的、而且与 `DATA_ROOT` 无关的一条。**

## 3. 五个子 gate 逐个列

| 子 gate | 入口 | 前置 | 在 | **被拦** |
|---|---|---:|---:|---:|
| `qualify` | `qualify.py:218` | 8 | 2 | **6** |
| `gate.faithful` | `gate.py:163` | 15 | 2 | **13** |
| `controls` | `gate.py:105` | 5 | 1 | **4** |
| `explore_gate` | `explore_gate.py:250` | 18 | 3 | **15** |
| `bench.paired` | `bench.py:124` | 10 | 2 | **8** |

**在盘上的（少数几条）**：模型 snapshot（`ENGINETAILOR_MODEL_DIR` →
`/Users/haiyan-mini/Agent4Kernel/models/clef-flash-4bit-b5adbe2`，34 个文件 5.79 GiB）、
源码干净已提交（`git-clean`）。

## 4. 17 条阻拦项分三类（这才是做决定要分开看的）

### A 类 —— 恢复 `DATA_ROOT` + 27 份受信证据就自动解除（5 条）

`bindings`(27 份)、`bootstrap/environment.json`、`bootstrap/snapshot-inventory.json`、
`original/identity.json`、`targets/…/score.py`。

### B 类 —— 在 `DATA_ROOT` 下，但**不在 BINDINGS 里**（5 条）

**就算把 27 份受信证据全恢复，这 5 条仍然缺，而且没有哈希可以对，要 owner 重新背书：**

| 缺什么 | 挡住 |
|---|---|
| `campaigns/…m4-ane-20261018/bootstrap/timing-suite.json` | `bench.paired` `gate.faithful` `explore_gate` |
| `campaigns/…m4-ane-20261018/bootstrap/aa-calibration.json` | `bench.paired` `gate.faithful` `explore_gate` |
| `targets/…/evaluation`（整个评测 suite 目录） | **全部五个** |
| `campaigns/…m4-ane-20261018`（冻结 stock 语料根） | **全部五个** |
| `campaigns/clef-flash9b-m1pro-mlx-10h-20261010/request-budgets` | `explore_gate` |

> 最后一条值得单说：`explore_gate` 的请求账本不在本 campaign 下，而在
> **`EXECUTION_CAMPAIGN_PATH` = m1pro 的 10h campaign**。
> 连上 m4 的 BINDINGS 里引用的 m1pro **12h** campaign 的 `tokenization.json`，
> 这条线一共牵涉**三个 campaign 目录**，不是一个。

### C 类 —— 与 `DATA_ROOT` 无关，恢复数据也不会消失（7 条）

| 阻拦 | 挡住 | 现场证据 |
|---|---|---|
| `deadline` | `gate.faithful` `explore_gate` `bench.paired` | `DEADLINE=2026-10-11T09:24:14+00:00`，**已过 34.3 天**；`remaining_seconds()` 直接抛 |
| `repo:TASK.md` | `gate.faithful` `explore_gate` | 不在 |
| `repo:.task-contract.json` | `gate.faithful` `explore_gate` | 不在 |
| `repo:runs/clef-gate/latest-faithful.json` | `controls` `gate.faithful` | 不在 —— `controls` 要**前序 gate 的回执**才能跑 |
| `env:ENGINETAILOR_REQUEST_BUDGET` | `explore_gate` | 未设 |
| `env:ENGINETAILOR_REQUEST_ROUND` | `explore_gate` | 未设 |
| `data:<运行期才定的路径>` | `explore_gate` | `protocol["protocol_amendment_path"]`（`explore_gate.py:43`），**要先有编译契约才解析得出**，静态解不出，如实标注 |

**`TASK.md` / `.task-contract.json` 的性质要说清**：它们是**编译任务 worker 的产物**，
git 历史里有、任何 checkout 里都没有。所以对一个正常的任务 worker，这两条本来就过。
**它们是「从我这个 worktree 跑不了 gate」，不是 gate 的缺陷** —— 列出来是为了清单完整，
不要当成 bug。

> 我第一版曾把「BINDINGS 27/27 文件不在」算成一条独立阻拦，**撤掉了**：
> 27 条路径全部解析在 `DATA_ROOT` 下，它是 A 类的下游结果，不是另一条。

## 5. 路径一：重建

| 要造什么 | 量 | 谁能造 |
|---|---|---|
| 冻结 stock 语料（`original/outputs.jsonl` + `manifest.json` + `identity.json`） | **542 请求 / 2386 问题**，`errors` 必须为 0 | 在本机按 `STOCK_COMMIT fe66a747` 跑一遍 stock —— **该 commit 在本仓，模型权重也在盘上**，所以这步**可做**，但是**设备活**，按 §3 的 8 例耗时外推是小时级 |
| 评测 suite（`targets/…/evaluation`，7 组 requests+labels + `MANIFEST.json`） | 542 例的请求与标签 | **源头是 m1pro 的 target**，不是 m4 产物；本机无副本 |
| `timing-suite.json` | 计时子集选例 + stratum | 需 owner 定义（它不在 BINDINGS，没有历史哈希可对） |
| `aa-calibration.json` | A/A `noise_floor` | **本机做不干净** —— 第 66 轮实测六例干净子集底噪 3.11%、short5 3.98%，而 owner 4×4 网格同 band 地板是 0.37–0.77%（`runs/clef-ab68-prep-20261114/RESULT.md` §4） |
| `request-budgets/`（10h campaign 下） | 每轮 20 请求（16 worker + 4 verifier） | 受信控制器 |

**重建路径上最硬的一点**：BINDINGS 里的四个 bootstrap 脚本
（`freeze-stock.py`、`pin-environment.py`、`pin-snapshot-inventory.py`、`lock-requirements.py`）
**本身就在缺失的 `DATA_ROOT` 下，仓内无副本**（已逐个 `find` 核验）。
**重建工具自己也在要重建的那堆东西里面。**

好消息只有两条：**模型 snapshot 在**（5.79 GiB，34 文件）、**`STOCK_COMMIT` 在本仓**。

## 6. 路径二：修订验收

把「修订」限定成一件事：**替换受信语料** —— 用仓内冻结 suite +
probability drift 替代冻结 stock 输出、评测 suite 及其哈希绑定。
它**不碰**环境/解释器钉死、snapshot 清单、计时 suite、A/A 标定、请求账本、
编译契约、deadline、前序 gate 回执。

**结论：这条路单独走，五个 gate 一个也跑不起来。**

| 子 gate | 换了语料之后 | 残留阻拦 |
|---|---|---|
| `qualify` | **仍跑不起来** | `bootstrap/environment.json`、`bootstrap/snapshot-inventory.json` |
| `gate.faithful` | **仍跑不起来** | 上两条 + `timing-suite` + `aa-calibration` + `deadline` + `TASK.md` + `.task-contract.json` + `latest-faithful.json` |
| `controls` | **仍跑不起来** | `latest-faithful.json`（要前序 faithful 回执） |
| `explore_gate` | **仍跑不起来** | 上述 + 两个 env + `request-budgets` + 运行期 amendment 路径 |
| `bench.paired` | **仍跑不起来** | `environment.json`、`snapshot-inventory.json`、`timing-suite`、`aa-calibration`、`deadline` |

要改的文件（**本轮没有改，只是指出**）：

- `enginetailor/models/clef_flash/protocol_contract.py` —— `DEADLINE`（C 类里挡住 3 个 gate 的那条）、
  `load_experiment()` 的语料来源与 542/2386 断言、`validate_bindings()`；
- `enginetailor/models/clef_flash/gate.py` —— `faithful()` 的 `verify_compiled_contract` 与 `remaining_seconds`；
- `enginetailor/models/clef_flash/bench.py` —— `paired()` 的 `timing-suite.json` / `aa-calibration.json` 读取。

**代价**：`validate_environment` 与 `aa-calibration` 一旦绕过，就同时放弃了
「解释器/依赖字节级钉死」和「`noise_floor` 有锚」。
第 66 轮刚测到本机 A/A 底噪 3.11–3.98%、大于待测效应 —— **没有标定就没有判据，
这不是省一步，是把判据拆了**。要不要付这个代价是 owner 的决定，本文件不替你定。

## 7. 本轮没做什么

不恢复 `DATA_ROOT`、不重建任何受信证据、不改 `DEADLINE`、不改任何判据或 oracle、
不改任何已有 run 的证据、不对 78.125% 是否转正式验收表态。

## 8. 可重跑

```
python experiments/clef-gate-census-20261115/gate_census.py          # 人读
python experiments/clef-gate-census-20261115/gate_census.py --json   # {gate,requires,present,blocked}
python experiments/clef-gate-census-20261115/blocker_classes.py      # A/B/C 三类 + 两条路径
```
