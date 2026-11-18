---
slug: round119-observation-cleanup-20261118
title: 第 119 轮：修掉上一轮点名的三处地板缺口（观测收据 / mlx guard / Pillow）
verdict: FIXED
device_runs: 0
gate: NOT_RUN（无候选、无设备；本轮不声称任何性能或验收结果）
issue: '#529（触发；来源 #528，交接自 #526 / PR #530 §6.4 的「119 轮（不依赖 runner）」）'
summary: 修好 _observe_command 在 cleanup 失败时丢 returncode、换掉真实错误并留下孤儿进程的间歇缺陷（3 条 unittest 收集的回归测试，对修前代码 2 红 1 绿）；11 个 mlx-only 测试从「失败」变「带原因 skip」；2 个 Pillow collection error 的依赖补进 `requirements.txt`（runner 那一行因 token 无 `workflow` scope 留给第 120 轮）。零设备、零 runner、不改 oracle/gate/判据。
---

# RESULT — 第 119 轮：把上一轮台账里点名的三处缺地板修掉（#529）

- kind: **repair**（`device_runs: 0`；不取 Metal 锁、不加载模型、不跑 gate/bench）
- 起点 `9faf2f1d`（= `origin/main`）
- 范围先由上一轮固定：PR #530 / #526 §6.4 把「119 轮（不依赖 runner）」写成三件事 ——
  加 mlx 平台 guard、修/登记 `_observe_command` 竞态、处理 2 个 Pillow collection error。
  本轮照单执行；`runs/test-inventory-20261118/` 是那份交接，本文件只记结果。

## 0. 结论先行

| # | 缺口（上一轮记录的） | 修前实测 | 本轮结果 |
|---|---|---|---|
| 1 | `_observe_command` 在 `_stop_group` 失败时丢 `returncode` | 强制 `ps` 失败：`raised: BlockingIOError`、收据 `returncode` **缺失**、被测子进程**留成孤儿**（`ps` 仍见 PPID 1） | 原始 `TimeoutExpired` 保留、`returncode: -15` 写入、子进程已回收；cleanup 失败记 `cleanup_error_type` |
| 2 | 11 个 mlx-only 测试在无 mlx 主机上失败 | `11 failed, 92 passed, 45 skipped` | `0 failed, 92 passed, 56 skipped`（11 条带原因 skip） |
| 3 | 2 个 Pillow collection error | 上一轮 pytest 基线：`collection:missing-dependency:PIL` ×2 | 依赖补进 `requirements.txt`；本机两文件 `36 passed`；runner 的 pip 行待第 120 轮（token 无 `workflow` scope，见 §4） |

**三条都不是「调宽判据」**：没有 skip 任何断言失败，没有改 oracle/gate/阈值，
没有改 runner 的 job 形状，也没有改任何 workflow 文件（原因见 §4）。

## 1. 为什么选这三项（以及本轮不碰设备 lane）

`#529` 要求「看最近几轮结论，挑下一条最有价值的 bounded 方向」。最近一轮（#526 / PR #530）
的 §6.4 已经把下一轮写成一份**不依赖 runner** 的清单，并且第 4 项明确写着
「修 §4.3 的 `_observe_command` 竞态，或由 owner 决定 baseline 它」。

设备方向（`#524` dlite verify 形状网格）**当时正由另一条 lane 在跑**：预注册 META 已推送
（`task/dlite-verify-shape-grid-20261118`，`6d08adca`），08:53 起 `--window` 进程持有两把
Metal 锁（`~/.cache/enginetailor/metal-measure.lock`、`/tmp/enginetailor-metal.lock`），
本机 `swapouts` 已因 swap 增长作废过 `ctx512-fwd`、`ctx4096-fwd` 两次。本轮**没有**去抢
设备、也没有重跑那份探针 —— 因此选的是不占设备、不需要 runner 的那份交接。
`#525` 仍被 `#524` 阻塞，不在本轮范围。

## 2. `_observe_command`：cleanup 失败会伪装成「观测字段缺失」

### 2.1 修前复现（不是读代码推断，是跑出来的）

用上一轮记录的故障形状（批量跑时 `ps` 快照自身在 fork/exec 处拿到 EAGAIN，
即 `BlockingIOError`），对一个 60 s 的子进程设 0.7 s 超时：

```
raised: BlockingIOError [Errno 35] Resource temporarily unavailable
row: {"error_type": "TimeoutExpired", "returncode": "<MISSING>", "status": "failed", "timed_out": true}
returncode present: False
$ ps -p 7697 -o pid,ppid,command
  PID  PPID  COMMAND
 7697     1  .../Python /tmp/r119repro/work/child.py      ← 子进程仍在、PPID 1
```

三处伤害同时发生：

1. **收据不再自描述** —— `returncode` 键整个消失，消费者（`promotion.py:172`、
   `target_qualify.py:505`/`598`）把「缺字段」当失败处理，但**读的人看不出是超时还是主机遇阻**；
   上一轮 pytest 侧就是 `KeyError: 'returncode'`（批量跑 3 次里 2 过 1 败）。
2. **原始错误被换掉** —— 调用者拿到 `BlockingIOError`，不是命令自己的 `TimeoutExpired`；
   失败归因因此指向错误的对象。
3. **被测子进程没人收** —— `ps` 一失败，`_stop_group` 在发任何信号之前就抛了，子进程被留下。
   在 target qualification 里这就是一个**没人观测、可能还持锁**的残留进程 ——
   与第 112–115 轮「返回零条的检查与静默失效的检查长得一模一样」同源，只是这次的
   「零」落在收据字段和进程表上。

### 2.2 修法（两处，都是局部）

- `_process_rows()` 单独成一个函数；`_owned_groups()` **只把 `ps` 快照当 best-effort**：
  扫描失败（`OSError` / `SubprocessError` / `ValueError`）就返回空集，`_stop_group`
  仍用已知的 `process.pid` 组发 SIGTERM/SIGKILL 并 `wait()`。**扫描失败不再等于清理失败。**
- `_observe_command` 的异常路径：`_stop_group` 抛错时记 `cleanup_error_type`，
  再做一次 `process.kill()` + `process.wait()` 兜底，并在 `finally` 里**无条件**写
  `observation["returncode"] = process.returncode`（拿不到就写 `None`，不写「成功」），
  然后 `raise` **原始异常**。

不变量变化：清理失败从「看不见」变成「收据里有一行 `cleanup_error_type`，且 `returncode`
一定存在」。`None` 仍然让所有既有消费者判失败，所以没有任何准入路径被放宽。

### 2.3 修后同一复现

```
raised: TimeoutExpired
row: {"cleanup_error_type": "<MISSING>", "error_type": "TimeoutExpired", "returncode": -15, "status": "failed", "timed_out": true}
child state: ""
```

另把原有那条进程组回收测试的逻辑（timeout / SIGTERM / SIGINT / SIGHUP × 带 `start_new_session`
的孙进程）抽成 pytest-free 脚本复跑：**4/4 PASS**，两次 `ps` 都是 `''`（不是 Z），
说明 `_owned_groups` 的拆分没有削弱「先杀 detached adapter 再杀组长」的顺序。

### 2.4 回归测试（本轮新增）

`tests/test_observed_command_cleanup.py`，**只用标准库 + unittest**：

- 强制 `_process_rows` 抛 `BlockingIOError`：原始 `TimeoutExpired` 保留、`returncode` 非空、
  子进程不存活；
- 强制 `_stop_group` 抛 `BlockingIOError`：`error_type` 仍是 `TimeoutExpired`、
  `cleanup_error_type` 被记录、`returncode` 非空、兜底确实回收；
- 正常完成的命令：`returncode: 0`、没有 `timed_out`/`cleanup_error_type`（防过度修正）。

**为什么用 unittest 写**：上一轮 §4.3 的教训是「一扇门在 pytest 下会红、在 CI 的
`unittest discover` 下根本不跑」。这条回归如果写成 pytest 风格，今天仍然不会在 CI 里执行。
它对修前代码 **1 failure + 1 error**（第 3 条本来就该绿），修后 3/3 通过。

## 3. mlx-only 测试：依赖不可安装时，skip 是诚实；断言失败不是

11 个失败（`collection` 级的没有，都是测试体内 import mlx）分布在两处：

- `tests/test_clef_flash.py`：`ClefVisionTowerTests::test_vis009_*`（1）、
  `ClefDownChunkWidthTests`（7，`chunks()` 走 `m4a012` 的模块级 mlx 导入）、
  `ClefAneShareEnvTests::test_share_env_vars_parse_and_validate`（1）；
- `tests/test_mlx_candidate_fusion.py`：`test_install_patches_*` 与
  `test_cleanup_drops_only_the_memo_caches`（`fusion.install()` 触发
  `candidate_fusion.py:107` 的 `import mlx.core`）。

修法与文件里已有的三处 Metal 测试一致（`@unittest.skipUnless(importlib.util.find_spec("mlx"), …)`），
理由写进 skip 消息：**MLX 装不上 ubuntu runner，这不是断言失败**。`ClefDownChunkWidthTests`
的 guard 放在类上（helper 在模块导入期就要 mlx，放方法上挡不住 collection）。
fusion 侧沿用该文件自己的 `pytest.importorskip("mlx.core")` 惯例。

实测（本机无 3.9 的 mlx）：修前 `11 failed, 92 passed, 45 skipped`，
修后 `0 failed, 92 passed, 56 skipped`。两侧的 guard 判定也直接核了，不靠推理：

```
mlx present: True   → DownChunk skipped: False, vis009 skipped: False, share_env skipped: False   (M4 的 3.12 + mlx)
mlx present: False  → DownChunk skipped: True,  vis009 skipped: True,  share_env skipped: True    (3.9)
```

**带 mlx 的实际运行没有复跑** —— 两把 Metal 锁正被 `#524` 的探针持有，
本轮的纪律是不抢设备。这是本轮明写的未验证项，不是默认成立。

## 4. Pillow：补进真依赖清单；runner 那一行留给第 120 轮

`tests/test_qwen_image21_gate.py` 与 `tests/test_qwen_image21_tolerance.py` 在模块顶层
`from PIL import Image`；上一轮把两条记为 `collection:missing-dependency:PIL`。

先确认它不是一个「测试自己造出来的依赖」：Pillow 是**图像 target 的 gate 依赖** ——
`enginetailor/models/qwen_image21/gate.py:507`、`collector.py:113`、
`clef_flash/reference.py:631`、`prediction.py:12`、`vision_corpus.py:148`、`jev/contract.py:60`
都在函数里 `from PIL import Image` 读写 PNG。但 `requirements.txt` 从来没声明过它。
所以本轮做的是**补声明**，不是加 skip（Pillow 在 ubuntu 上装得上，skip 会变成永久静默；
mlx 相反，装不上才 skip）。

- `requirements.txt` 增加 `Pillow>=10.0.0`（附一行说明哪些 gate 需要它）。
- **runner 侧还差一行**：`.github/workflows/smoke.yml:24` 的 pip 列表要加 `Pillow`。
  本轮**没有**把它放进 PR：Open-Cake 的 token 只有 `gist, read:org, repo`，
  GitHub 服务端拒绝推送 `.github/workflows/*`
  （`refusing to allow an OAuth App to create or update workflow … without workflow scope`）。
  这不是本地能绕过的权限，也没有第二个凭据可用。按上一轮的分工，runner 侧改动本来
  就排在 120 轮（与 pytest 切换同一次 workflow 编辑），所以这行跟着那份改动走。
- 在那一行落地之前，Pillow-less 的 runner 上这 2 个模块仍是 collection error ——
  **这是诚实的红，不是本轮该用 skip 抹掉的东西**。

本机（PIL 11.0.0）两文件 `36 passed`；CI 侧无法当场验证（runner 因账户原因起不来）。

## 5. 未做 / 限制（写清楚，不埋在正文里）

- **CI 不切 pytest、也不改 workflow**：按上一轮 §6.3/§6.4，切换要在 runner 上用
  `scripts/run-tests.sh --write-baseline` 生成 baseline 再改 workflow；本轮只做仓库侧声明
  （`requirements.txt`），runner 的 pip 行跟随 120 轮的 workflow 编辑。
- **smoke 本机跑不满**：本机 python3.9 与 3.12 都没有 `torch`（CI 才装），
  `python -m enginetailor.smoke` 的 import 阶段照旧因 `No module named 'torch'` /
  `tomllib` 红；被本轮改动的模块本身 `import` 正常，相关测试全绿。这是环境缺口，不是本轮引入。
- **`tests/test_campaign_target_delivery.py` 全文件**：`118 passed, 1 failed`，
  唯一失败是 `test_qualification_absolute_deadline_*` 里
  `datetime.fromisoformat('…Z')` 的 **Python 3.9 artifact**（上一轮 §4.4 已分类）；
  修前 stash 同一测试同样失败，与本轮无关。CI 是 3.11。
- **mlx-present 的那一侧运行未复跑**（见 §3 末）。
- 本轮 `device_runs: 0`，没有任何性能/验收主张。

## 6. 改动清单

| 文件 | 改动 |
|---|---|
| `orchestrate/campaign/target_qualify.py` | 拆出 `_process_rows` / `_owned_groups`；`_stop_group` 对扫描失败容错；`_observe_command` 记录 `cleanup_error_type`、兜底 kill/wait、`finally` 必写 `returncode`、保留原始异常 |
| `tests/test_observed_command_cleanup.py` | 新增 3 条 unittest 回归（CI 的 `unittest discover` 能收集） |
| `tests/test_clef_flash.py` | 9 个 mlx-only 测试加 `skipUnless(find_spec("mlx"))`（`ClefDownChunkWidthTests` 类级 7 条 + 另两条方法级） |
| `tests/test_mlx_candidate_fusion.py` | 2 个测试加 `pytest.importorskip("mlx.core")` |
| `requirements.txt` | 声明 `Pillow>=10.0.0`（runner 的 pip 行见 §4，留给第 120 轮的 workflow 编辑） |
| `EXPERIENCE.md` | 本轮一行结论 |
| `runs/round119-observation-cleanup-20261118/` | 本文件 |

不动：oracle、gate、bench、suite、判据、`enginetailor/`、任何既有 run 的证据。

## 7. 复现命令

```bash
# 观测收据的回归（不需要 pytest）
python3 -m unittest tests.test_observed_command_cleanup -v

# mlx guard 的两侧（无 mlx 时全部 skip，不 fail）
python3 -m pytest -q tests/test_clef_flash.py tests/test_mlx_candidate_fusion.py

# Pillow 依赖下两个 image21 文件
python3 -m pytest -q tests/test_qwen_image21_gate.py tests/test_qwen_image21_tolerance.py

# CI 今天真正收集到的、与本改动相关的那部分
python3 -m unittest tests.test_campaign_target_delivery -v   # 需要 pytest 已安装（CI 有）
```
