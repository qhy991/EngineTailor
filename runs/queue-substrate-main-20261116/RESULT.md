# RESULT — queue-substrate-main-20261116（PR-B）

round 84 · #105 · `task/round84-queue-substrate` · base `e3478178` · device_runs: 0

本条是 owner 2026-11-16 裁定的执行：**条目 1 批准（`base-manifest.paths` +5 行，
`base-manifest.exclude` 两处放行），条目 2 不进 `AGENTS.md`，规则内容留在 docs。**
PR-A（#432，`lock_run.py` 锁语义）已先行合入，本条依赖它。

---

## 1. 清单闸：PR-B 没有给它增加一条红

这是本轮唯一必须亲自取证的那道闸（`scripts/make_base.sh:155` 的
`diff -u EXPECTED ACTUAL`，是**精确库存锁**，不是白名单）。

两次 `make_base.sh --check --source-ref`，同一台机器、同一环境：

```
origin/main (e3478178)  make_base real exit code: 1   INVENTORY GATE: FAIL
HEAD       (2f3330ae)  make_base real exit code: 1   INVENTORY GATE: FAIL
```

把两份输出里的清单差异行逐行对比：

```
diff <(grep '^[+-][^+-]' base-main.log) <(grep '^[+-][^+-]' base-head.log)
>>> 无差异
```

**逐字节相同。** 也就是说：那 26 条红全部是 `main` 上既有的，PR-B 一条没加、一条没减。

这同时反证了 +5 行是对的：
- 若 5 个新文件没进 `paths`，它们会以 `+` 出现在 HEAD 的差异里 —— 没有；
- 若进了 `paths` 却不在投影里，会以 `-` 出现 —— 也没有。

独立复核（临时 `GIT_INDEX_FILE`，`git read-tree <ref>` 后用 `git ls-files --cached`
解析 exclude 的 `:(exclude)` 魔法路径）：

```
origin/main: unexpected=26 missing=0
HEAD:        unexpected=26 missing=0
两个集合 diff：IDENTICAL
```

> 方法上的一个坑，记下来：第一次我用 `git ls-files --with-tree=<ref>`，它会把**当前
> index** 并进结果，于是 `origin/main` 被算成 29 条 —— 多出来的正是我这条分支新增的
> 三个 `measurement_*.py`。`git ls-tree -r origin/main -- orchestrate/` 直接证伪了
> 它（main 上没有这三个文件）。换成隔离的临时 index 才得到 26。

### 清单闸的三道静态检查

```
SORTED: ok        (LC_ALL=C sort -c)
DEDUP:  ok        (LC_ALL=C uniq -d 为空)
条目数: 431
相对 main：+5 行，-0 行
```

+5 行就是 owner 批准的那 5 条，无一多余：

```
docs/MEASUREMENT-QUEUE.md
orchestrate/measurement_job.py
orchestrate/measurement_plan.py
orchestrate/measurement_queue.py
tests/test_measurement_queue.py
```

`base-manifest.exclude` 只动了 2 行，各 +1 个 token
（`:(exclude)docs/MEASUREMENT-QUEUE.md`、`:(exclude)tests/test_measurement_queue.py`），
`main` 自己后来加的 exclude 条目全部保留。

> 语义提醒（评审时最容易读反）：`base-manifest.exclude` 里的 `:(exclude)X` 意思是
> **X 活下来进 base**。因为 `make_base.sh:94` 是 `git rm -rqf --ignore-unmatch -- $pat`，
> 行首的正向 pathspec 划定范围，`:(exclude)` 在范围内挖掉、于是不被 `git rm`。

---

## 2. `AGENTS.md` 未被触碰；规则落在 docs

```
git diff --quiet origin/main -- AGENTS.md   → 退出 0（逐字节相同）
grep -c "Queue-mediated device access" AGENTS.md → 0
```

#105 原来要进 `AGENTS.md` 的 6 行，内容搬进了 `docs/MEASUREMENT-QUEUE.md`。
搬的时候只补了那份文档里**原本缺的两条规范语句**，其余是原文已有的：

- `docs/MEASUREMENT-QUEUE.md:13` —— 「Workers must not load a model or run a device
  command outside that queue.」
- `docs/MEASUREMENT-QUEUE.md:19-22` —— 排队与清理吃掉原任务 deadline；队列持有真实
  加速器锁直到作业及其子进程停止，所以 worker 不能靠提前退出缩短自己的等待。

并且写清了出处和退出条件（`docs/MEASUREMENT-QUEUE.md:24-28`）：

> These rules live here rather than in `AGENTS.md` by owner decision (2026-11-16,
> #105 review) … Promote this section into `AGENTS.md` once the queue has run and
> its evidence is recorded.

这条退出条件不是客套话：`AGENTS.md` 在 `base-manifest.paths:30`，**它随 base 下发给
所有下游**。队列在 `main` 上还一次真实测量都没跑过，所以现在没有资格以「操作者行为
约束」的形式进 base。

---

## 3. 修了 #105 的一个潜伏缺陷（不是绕开它）

把 #105 的 substrate 摘到 `main` 之后，`tests/test_measurement_queue.py` 有 4 条红。

**先做控制组，再归因。** 在 #105 自己的 head（`da17104b`）上跑同一批测试：**同样 4 条红**。
所以不是我 cherry-pick 摘坏的，是 #105 自带的。

根因：被测命令以冻结 checkout 作为 cwd 运行，CPython 会把 `__pycache__/*.pyc` 写在它
import 的源码旁边。那些字节码落进源码目录，而作业自己的事后检查
（`orchestrate/campaign/handoff.py:228-256` 的 `worktree_inputs_clean`）会拒绝任何未跟踪
的源码输入 —— **作业因为自己刚写下的字节码而没通过自己的洁净检查。**

两条路：放宽检查去容忍脏东西，或者从源头让 checkout 不脏。选后者，因为**那道检查正是
「被测的字节 == 被派发的字节」的唯一证明**，放宽它等于把这个 PR 的立论基础拆了。

`orchestrate/measurement_job.py:240-248`：

```python
# A measured command runs with the frozen checkout as its cwd, so
# CPython would drop __pycache__/*.pyc beside the sources it imports.
# ... Keep the checkout clean at the source instead of teaching the
# check to tolerate dirt: this check is what proves the measured bytes
# are the dispatched bytes.
env['PYTHONDONTWRITEBYTECODE'] = '1'
```

钉住它的测试（`tests/test_measurement_queue.py`，新增）：

```python
def test_a_measured_command_leaves_no_bytecode_in_the_frozen_checkout(bound_repository):
    ...
    assert not list(checkout.rglob('__pycache__')), 'bytecode left in the frozen checkout'
```

### 红证

红证跑在仓库内，且还原目标是**已提交**状态（PR-A 那轮我在未提交时跑红证，
`git checkout --` 把实现擦回了 main 版本；这次先提交再跑）。

```
=== 基线 ===            23 passed
=== D1 退回：删掉 env['PYTHONDONTWRITEBYTECODE'] = '1' ===
                        5 failed
  RED: test_a_measured_command_leaves_no_bytecode_in_the_frozen_checkout
  RED: (原有 4 条)
=== 还原后 ===          23 passed
```

正好是原来的 4 条 + 新钉的那条。没有「只有新测试变红」（那只能证明标记没了），也没有
「一条都没红」（那说明性质没被钉住）。

> 红证脚本自己踩过一次坑：一开始我把子进程环境清成
> `env={'PATH': '/usr/bin:...'}`，基线就有 1 条红 —— 基线不绿的红证毫无意义。改成继承
> 真实环境，并加一条 `assert 'PYTHONDONTWRITEBYTECODE' not in os.environ`，确保缺陷需要
> 的那个前提确实成立。

---

## 4. 两处过期 fixture（不是改判据，是 fixture 跟丢了产品默认值）

#105 在陈旧 base 上搁了一段时间，期间 `main` 动了两个默认值，它的 fixture 还钉着旧的。
两处都是**去读当下产品源码里的真值**改过来的，不是把断言放松：

| 文件 | 原断言 | 现断言 | 真值出处 |
|---|---|---|---|
| `tests/test_hmz_dispatch.py:195` | `claude-opus-4-8` | `claude-opus-5-5` | `orchestrate/spawn.sh`、`orchestrate/campaign/dispatch.py` |
| `tests/test_hmz_dispatch.py:148`（假 tmux pane） | `gpt-5.6-sol ultra` | `gpt-6.1-sol xhigh` | `orchestrate/spawn.sh:91-92`；就绪判定在 `:496-536` |

第二处是「假绿」的反面：`spawn.sh` 只有在 pane 里看到「`<model> <effort>`」才认为 Codex
TUI 就绪，fixture 的 pane 必须跟着 `spawn.sh` 的默认值走，否则就绪判定永远不成立。

---

## 5. 扣下了 #105 的一条清单测试（附完整补丁）

#105 在 `tests/test_minimal_substrate.py` 里新增了
`test_exclusions_match_the_explicit_projection_inventory_without_changing_refs`，
断言 exclude/paths 与实际投影库存完全一致。

**它在 `main` 上是红的，而且是为那 26 条未分类路径而红 —— 26 个原因全部在本轮批准范围
之外。** 带着它合进去，等于把一条必然红的测试塞进 `main`。

所以本轮把这个文件还原成与 `origin/main` 逐字节相同
（`git diff --quiet origin/main -- tests/test_minimal_substrate.py` 退出 0），
测试本身不丢，完整留在这里，owner 把那 26 条分类完之后可以直接 `git apply`：

```diff
diff --git a/tests/test_minimal_substrate.py b/tests/test_minimal_substrate.py
index 717278e3..4e4fc664 100644
--- a/tests/test_minimal_substrate.py
+++ b/tests/test_minimal_substrate.py
@@ -5,6 +5,7 @@ import hashlib
 import json
 import os
 from pathlib import Path
+import shlex
 import subprocess
 import sys
 
@@ -105,3 +106,21 @@ def test_projected_inventory_has_one_model_and_no_platform_or_native_assets():
                                  "enginetailor/control_plane/", "runs/", "vendor/")) for p in paths)
     assert {"enginetailor/substrate.py", "orchestrate/campaign/loop_start.sh",
             "orchestrate/verify.sh", "orchestrate/guard.py", "recipes/INDEX.md"} <= paths
+
+
+def test_exclusions_match_the_explicit_projection_inventory_without_changing_refs():
+    root = Path(__file__).resolve().parents[1]
+    def files(*pathspecs):
+        return set(subprocess.check_output(
+            ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '--', *pathspecs],
+            cwd=root, text=True, stderr=subprocess.DEVNULL).splitlines())
+    removed = set()
+    for line in (root / 'base-manifest.exclude').read_text().splitlines():
+        if line.strip() and not line.lstrip().startswith('#'):
+            removed.update(files(*shlex.split(line)))
+    expected = {line.strip() for line in (root / 'base-manifest.paths').read_text().splitlines()
+                if line.strip() and not line.lstrip().startswith('#')}
+    actual = (files() - removed) | {'.base-source.json'}
+    if actual != expected:
+        raise AssertionError('base pathspec/inventory mismatch: '
+                             f'{len(actual - expected)} unexpected, {len(expected - actual)} missing paths')
```

### 那 26 条本身（等 owner 分类，本轮不动）

```
STATUS.md
orchestrate/dispatch_health.sh      ← 这一条是我自己的遗漏，见下
probe/round17-design-quantification.md
probe/round17_disk_probe.py
recipes/*.md                        （22 条）
```

**`orchestrate/dispatch_health.sh` 是我自己在已合的 #426 里留下的缺口。** 它被跟踪、
但既不在 `base-manifest.paths` 也不在 `base-manifest.exclude`，所以从 #426 合入那天起
就一直在给 `main` 的清单闸贡献一条红。本轮按约束不改它，但必须报出来，和另外 25 条
一起等 owner 分类。

（另：执行脚本时还看到一个本地未跟踪标记 `.ACTIVE-DO-NOT-PRUNE`，是会话标记，不入库，
不计入上面 26 条。）

---

## 6. 测试

环境：`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`（3.14.3, pytest 9.0.2）。

| 范围 | 结果 |
|---|---|
| `tests/test_measurement_queue.py` | 23 passed |
| `tests/test_hmz_dispatch.py` | 18 passed（`main` 只有 12；#105 增加了 `spawn` 与 `queued` 两组参数） |
| PR-B 触及、且本机可收集的 6 个测试文件 | 126 passed, 1 skipped, 25 subtests passed |
| PR-A 的 `tests/test_campaign_lock_run.py`（本条依赖它） | 23 passed |
| 全量可收集扫描（本分支） | **42 failed, 3324 passed, 166 skipped, 21 errors**, 683 subtests |
| 全量可收集扫描（控制组 `origin/main`，独立 worktree，同参数） | **44 failed, 3289 passed, 166 skipped, 21 errors**, 683 subtests |

### 两边红的清单逐条对比

只看「本分支比 `main` 多了哪些红」。把两边的 `FAILED`/`ERROR` 行剥掉前缀和尾注、
排序去重后 `comm` 对比（main 65 条、本分支 63 条）：

```
本分支比 main 多出来的红：  （空）
main 有而本分支没有的红：
  - tests/test_campaign_target_delivery.py::...cancellation[True-SIGHUP]
  - tests/test_campaign_target_delivery.py::...cancellation[True-SIGINT]
```

**新增红 0 条。** passed 多出 35 条，正是本 PR 带进来的新测试。

少掉的那 2 条**不是本 PR 修好的，是抖动**，得说清楚：

- 本分支没有改过 `tests/test_campaign_target_delivery.py`，也没有改过它调用的
  `orchestrate/campaign/target_qualify.py::_observe_command`
  （`git diff --name-only origin/main HEAD` 里两者都不在）；
- 失败点是 `tests/test_campaign_target_delivery.py:289` 的 `KeyError: 'returncode'`
  —— 测试朝驱动进程发信号，然后读 receipt 里的 `returncode`，是个时序竞争；
- 单独复跑验证抖动：`origin/main` 的独立 worktree 跑 8 条 → 1 failed（`SIGINT` 红、
  `SIGHUP` 绿）；本分支同一命令 → 同样 1 failed，同一条。
  全量扫描里 main 两条都红、本分支两条都绿，只是掷骰子掷出了不同的面。

所以结论按「一样多或少就是干净」来读：**干净，且没有顺手声称修好了并没修的东西。**

> 两次扫描的墙钟差很大（本分支 58 分 vs main 12 分），因为两次是在同一台机器上
> 并行跑的，彼此抢 CPU。这不影响红的清单对比，但也说明上面那条竞争测试为什么更容易
> 在负载高的那一侧翻面。本轮不拿这两次的耗时作任何性能结论。

### 本机天花板：19 个模块在这台机器上根本收集不了

```
ModuleNotFoundError: No module named 'cryptography'   （18 个模块）
ModuleNotFoundError: No module named 'PIL'            （1 个：tests/test_qwen_image21_gate.py:16）
```

这是**本机测不了**，不是**测了不好**，两者不能混为一谈。本轮没有因为跑不了就放宽任何
判据，也没有伪造它们的结论。

其中 `tests/test_qwen_image21_gate.py` 与本 PR 相关：#105 往里面加了
`test_existing_image_gate_adopts_queue_descriptor_without_gate_changes`，钉的是既有图像
gate 的 `metal_lease()` 会**领养**继承来的队列描述符、而不是在自己的 `open()` 上自锁。
`from PIL import Image` 在该文件第 16 行、是 `main` 上就有的，所以这个模块在本机从来没
被收集过 —— **这条断言本轮未经验证**，需要在有 PIL 的机器上补跑。

它所依赖的领养语义本身，已由 PR-A 在能跑的
`tests/test_campaign_lock_run.py::an_adopted_descriptor_satisfies_all_or_release_acquisition`
里钉住并跑绿；但那条不覆盖 `gate.metal_lease()` 这段具体路径。

---

## 7. 本轮没做、也不该在本轮做的

- 没有碰 `#105` / `#106` 的分支（只读它们）；
- 没有改任何 oracle / 判据 / 注册 suite；
- 没有改任何 driver；
- 没有设备运行，没有任何性能数字；
- 26 条未分类清单条目：等 owner 分类；
- `tests/test_minimal_substrate.py` 的那条清单测试：补丁在 §5，等上面那条分类完再上。
