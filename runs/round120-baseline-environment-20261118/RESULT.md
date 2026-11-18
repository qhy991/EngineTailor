---
slug: round120-baseline-environment-20261118
title: 第 120 轮：CI baseline 的环境绑定（记录环境，却从不比较 → 跨环境拒绝）
verdict: FIXED
device_runs: 0
gate: NOT_RUN（无候选、无设备；本轮不声称任何性能或验收结果）
issue: '#534（接 #526 / PR #530 §5.2、§6.1(3)、§6.4 的 120 轮条目；#529 / PR #531）'
summary: 'baseline 记录 python/platform/pytest 却只比较 failures：把 platform 改掉后仍报 new: 0、exit 0。schema 2 记录 platform_key 与 pytest 插件集，比较失败集之前先比环境，任一不同 exit 2（平台只比 system/machine、Python 只比 major.minor）；13 条 stdlib unittest 回归对修前代码 9 红 4 绿，脚本级端到端同环境 exit 0 / 跨环境 exit 2。workflow 未改：token 无 workflow scope、runner 仍 0 steps；一 hunk 写进 docs/CI.md。零设备。'
---

# RESULT — 第 120 轮：CI baseline 的环境绑定（记录环境，却从不比较 → 跨环境拒绝）

- Issue: #534（接 #526 / PR #530 §5.2、§6.1(3)、§6.4 的 120 轮条目；#529 / PR #531）
- 日期: 2026-11-18
- `device_runs: 0`；零设备、零 Metal 锁、零模型/权重加载、零性能测量。

## 0. 结论

**PR #530 的 `--baseline` 自称「环境相关」，但它只在 JSON 里记录环境、比较时从不读它。**
把一份 baseline 的 `platform` 改成一个不存在的系统，修前的 `--check` 仍然输出
`new: 0`、exit 0 —— 同一份「CI-only 失败」既可能被报成新增（假红），也可能被
已记录的集合掩盖（假绿）。本轮把环境变成判据：**Python 次版本、平台身份
（`system/machine`）、pytest 版本、pytest 插件集任一不同 → exit 2，拒绝比较**，
并在比较失败/新增比较之前就拒绝。附 13 条只用标准库、`unittest` 能收集的回归
（对修前代码 **9 红 4 绿**，4 绿是「同环境行为不变」的阳性对照）。

**没做的那一半（外部阻塞，如实登记）**：CI 不切 pytest、workflow 一行未改。
`Open-Cake` token 只有 `gist/read:org/repo`，GitHub 服务端拒绝 `.github/workflows/*`
（`without workflow scope`）；runner 仍 100/100 未启动（job `steps: []`，
账户付款/额度注解）。切换所需的 baseline 必须由 runner 生成，本轮不伪造它。

## 1. 为什么是这条（而不是再等 runner）

#530 §6.4 把 120 轮定为「生成 `ci-cpu` baseline；改 workflow；验证 PR」，但三项
今天都不可执行：

1. **workflow 推不上去**：`gh auth status` → scopes `gist, read:org, repo`；
   GitHub 对 `.github/workflows/*` 要求 `workflow` scope，服务端直接拒绝。
   （第 119 轮已撞过同一堵墙，Pillow 的 pip 行因此留在 120 轮。）
2. **runner 没恢复**：`gh run view 44230521412` 的 job 仍是 `steps: []`；
   没有 step 就没有可比对的 runner 环境。
3. **baseline 不能在本机代签**：#530 §6.1(3) 自己写明，Mac 上生成的失败集搬到
   Ubuntu 只有「假红」或「掩盖」两种结局，所以不能提交一份本机 baseline 充数。

于是本轮做**唯一还留在仓库内、且切换真正依赖**的那件事：让 baseline 比较器
不会在错的环境里回答。它不是绕开阻塞，而是把阻塞解除后最容易被忽略的安全阀
先装好 —— 如果这条不做，workflow 一改、runner 一恢复，第一份 Mac 生成的
baseline 就会悄悄把 CI 变成假绿/假红。

## 2. 缺陷取证（修前实跑，不是读代码推断）

用修前 `scripts/test_inventory.py`（`git show HEAD:...`）生成一份 baseline，
只把 JSON 里的 `environment.platform` 改成另一台机器，再 `--check`：

```text
$ python original.py baseline --junit junit.xml --check base.json
baseline: 1 known failures from base.json
current:  1 failures
new:      0
fixed:    0
rc=0                      ← 环境已经不同，仍然给出「没有新增失败」的结论
```

同一份输入下，修后：

```text
$ python scripts/test_inventory.py baseline --junit junit.xml --check base.json
baseline: recorded on a different environment; refusing to compare:
  platform key: recorded Linux/x86_64; current Darwin/arm64
Regenerate the baseline where the tests run, then check again:
  scripts/run-tests.sh --write-baseline base.json
rc=2
```

这正是本仓反复记录的 F6 形状：**一个回答「有没有新增失败」的检查，在错的环境里
也照样回答，而且答错**。它比「不检查」更糟，因为读者会把 `new: 0` 当成可比结论。

## 3. 修法

### 3.1 记录（schema 2）

`baseline --write` 的 `environment` 现在包含：

| 字段 | 用途 |
|---|---|
| `python` | 完整版本；比较只取 major.minor |
| `platform` | `platform.platform()` 完整串，**只给人类看** |
| `platform_key` | `platform.system()/platform.machine()`，比较用 |
| `pytest` | pytest 版本 |
| `pytest_plugins` | `importlib.metadata` 的 `pytest11` 入口点，排序后的 `name=version` |

schema 从 1 升到 2；旧 baseline 会被明确拒绝（`unsupported baseline schema`），
不会把「没记录环境」当成「环境相同」。

### 3.2 比较（在 new/fixed 之前）

`baseline --check` 先比环境，任一字段不同即 exit 2，逐项打印
`recorded …; current …`，并给出在本机重新生成的命令；**不进入失败集合比较**，
因此不会输出一个可被误读的 `new: 0`。`run-tests.sh` 原样传递该退出码（2 =
baseline 在当前环境不可用）。

### 3.3 两个刻意的宽松/严格选择

- **平台身份只到 `system/machine`**，不对 `platform.platform()` 全串做判据：
  `ubuntu-latest` 的镜像/内核补丁会周期性刷新，若全串比较，每个无关 PR 都会
  因「环境不同」变红，最后一定有人去放宽判据 —— 那正是本轮要避免的。
  Mac vs Ubuntu、arm64 vs x86_64 仍然拒绝。
- **Python 只比 major.minor**：补丁号升级不使 baseline 失效；次版本、OS/架构、
  pytest 版本或插件集变化都拒绝。

### 3.4 文档

`scripts/test_inventory.py` 模块 docstring、`scripts/run-tests.sh` 头部帮助、
`docs/CI.md` 新增「The complete-suite baseline is environment-bound」一节：
说明记录哪些字段、为何拒绝、以及**待人工应用的 workflow 一 hunk 与前置条件**
（Pillow 进 pip 行、timeout 30 分钟、runner 上 `--write-baseline` 后逐条审阅）。

## 4. 回归测试

新增 `tests/test_test_inventory_baseline.py`（13 条，`unittest.TestCase`，纯标准库）。
用 TestCase 而不是裸 `def test_`，因为 **CI 今天用的收集器就是
`python -m unittest discover`**；写成 pytest 风格会重演 #520/#526 的静默。

| 覆盖 | 用例 |
|---|---|
| 记录 | schema 2、python/platform/platform_key/pytest/plugins 字段 |
| 同环境不变（阳性对照） | 同环境 `new: 0`；真新失败 exit 1；Python 补丁号变化不拒绝；OS 补丁串变化不拒绝 |
| 跨环境拒绝 | Python 次版本 / platform_key / pytest 版本 / 插件集，各自 exit 2 且**不打印 new** |
| 缺字段/旧格式 | 缺 environment、缺 platform_key、缺 plugins、schema 1 → exit 2 |
| 真实缺口 | 缺 `environment` 时旧代码会直接 KeyError 或静默比较；现在明确拒绝 |

红前绿后（阳性对照已做）：

```text
# 恢复修前 scripts/test_inventory.py 后
9 failed, 4 passed        ← 4 条绿的是「同环境行为不变」对照，本来就该绿
# 修后
13 passed                 ← pytest 9.2.0 / Python 3.12
Ran 13 tests ... OK       ← Python 3.9 unittest
```

`python -m unittest discover -s tests -p 'test_test_inventory_baseline.py'`
在 3.9 与 3.12 下都能收集并全绿（13/13），说明今天的 CI 收集器能看到它们。

## 5. 有界端到端（CI-like 3.12 + torch，脚本级）

环境：`/tmp/et-ci-venv`（Python 3.12.10、torch 2.15.0、pytest 9.2.0、
anyio 4.16.0、subtests 0.15.0；**无 mlx**，与 ubuntu runner 同类；无 Pillow，
与今天的 workflow pip 行一致）。

用 `scripts/run-tests.sh --write-baseline` 选 32 个测试（`-k
"test_test_inventory_baseline or test_hash_literals"`，覆盖新回归与 #520 的第一例）：

```text
15 passed, 15 skipped, 3782 deselected, 2 errors in 7.85s
recorded 2 known failures in /tmp/r120-subset-baseline.json (this is a record, not a pass)
```

- 2 个 error 正是 `test_qwen_image21_gate` / `test_qwen_image21_tolerance` 缺 Pillow
  （`collection:missing-dependency:PIL`），与 #530 §4.2、#531 §4 的清单一致。
- **同环境** `--check`：`new: 0`，exit 0；再经 `run-tests.sh --baseline` 跑一次
  仍是 `no new failures`，exit 0（脚本传播正确）。
- **把 `platform_key` 改成 `Linux/x86_64`** 后：`--check` exit 2，并打印
  `platform key: recorded Linux/x86_64; current Darwin/arm64`；
  `run-tests.sh --baseline` 同样 exit 2（不是 exit 0/1，不会被误读成「测试失败」）。
- baseline JSON 实际内容（节选）：

```json
"environment": {
  "platform": "macOS-27.0.1-arm64-arm-64bit",
  "platform_key": "Darwin/arm64",
  "pytest": "9.2.0",
  "pytest_plugins": ["anyio=4.16.0", "subtests=0.15.0"],
  "python": "3.12.10"
},
"counts": {"errors": 2, "failures": 0, "skipped": 15, "tests": 32}
```

## 6. 未做 / 限制（不埋在正文里）

- **没有跑完完整 CI-like 套件**：实测 3 分 37 秒完成约 233/3760（**≈1.07 test/s，
  整轮≈60 分钟**），超出「磁盘 12 GiB、轻量」这一轮的资源定位，已停止长跑，
  未产生完整 JUnit。因此本轮**不对完整套件的失败集作任何主张**；那项仍应由
  runner 在切换时生成。
- **workflow 未改**：无 `workflow` scope，GitHub 服务端拒绝；只把一 hunk 与
  前置条件写进 `docs/CI.md`，由有权限的人应用。Pillow 仍未进 CI 的 pip 行。
- **runner baseline 未生成**：runner job 仍 `steps: []`（账户付款/额度），
  本机 macOS 环境不能代替 ubuntu runner。
- **`tests/baselines/ci-cpu.json` 没有提交**：它必须由 runner 生成并经人审阅；
  提交一份本机生成的文件正是 #530 §6.1(3) 禁止的行为。
- 未改 oracle/gate/判据/`enginetailor/` 运行时；未改任何既有测试断言。
- 本机 3.9 缺 torch，`enginetailor.smoke` 的 import 阶段照旧因环境红；
  与本轮改动无关，已在 #531 §5 登记。

## 7. 改动清单

| 文件 | 改动 |
|---|---|
| `scripts/test_inventory.py` | schema 2；记录 `platform_key` 与 pytest 插件集；`--check` 先比环境、不同即 exit 2；docstring |
| `tests/test_test_inventory_baseline.py` | **新增** 13 条 stdlib/`unittest` 回归（同环境对照 + 四类跨环境拒绝 + 缺字段/旧格式） |
| `scripts/run-tests.sh` | 头部帮助：exit 2 包含「baseline 环境不符」；环境绑定的说明 |
| `docs/CI.md` | 新增环境绑定一节 + 待应用的 workflow 一 hunk 与前置条件 |
| `runs/round120-baseline-environment-20261118/` | META（含两次修订）+ 本文件 |

不动：`.github/workflows/*`（无权限）、pytest 收集口径、既有测试断言、
`enginetailor/`、任何既有 run 证据。

## 8. 复核命令

```bash
# 13 条回归（两个解释器）
python3 -m unittest tests.test_test_inventory_baseline -v
/tmp/et-ci-venv/bin/python -m pytest -q tests/test_test_inventory_baseline.py

# 今天的 CI 收集器也能看到它们
python3 -m unittest discover -s tests -p 'test_test_inventory_baseline.py'

# 有界端到端：写 baseline → 同环境通过 → 改环境被拒
PATH=/opt/homebrew/bin:$PATH bash scripts/run-tests.sh \
  --python /tmp/et-ci-venv/bin/python --junit /tmp/r120.xml \
  --write-baseline /tmp/r120-base.json -- \
  -k "test_test_inventory_baseline or test_hash_literals"
/tmp/et-ci-venv/bin/python scripts/test_inventory.py baseline \
  --junit /tmp/r120.xml --check /tmp/r120-base.json          # exit 0
# 把 /tmp/r120-base.json 的 environment.platform_key 改为 Linux/x86_64 后
/tmp/et-ci-venv/bin/python scripts/test_inventory.py baseline \
  --junit /tmp/r120.xml --check /tmp/r120-base.json          # exit 2
```

## 9. 下一轮（有 runner 后）

1. runner 恢复后，在 runner 上用 `scripts/run-tests.sh --write-baseline
   tests/baselines/ci-cpu.json` 生成 baseline，逐条审阅（缺依赖的补依赖，
   mlx-only 已带原因 skip，不应出现在集合里）。
2. 应用 `docs/CI.md` 的 workflow 一 hunk（Pillow + timeout 30 分钟 + pytest 步骤）。
3. 用一个故意失败的 PR 验证门会红；用已知环境失败验证不会因同环境而红。
4. 只有到那时才能说「CI 真的跑全了 1,565+ 个测试」；本轮只保证其 baseline
   比较器不会在错的环境里发言。
