# 第 73 轮：#153 —— same-slug redispatch 复用偏离 base 的 worktree

**结论：KEEP，零设备、零锁。** `spawn.sh` 复用已有 worktree 时不比较 HEAD 与 dispatch base，
同 slug 重派会在上一轮失败 worker 留下的提交上开跑。修法取 **A（拒绝）**。

## 1. 先纠正 ticket 的一处描述

#406 写的是「**静默**跑在错的基线上」，#153 原文写的是 worker 会
`raise ValueError` 并写 inconclusive stub。**两种说法各对一半，取决于走哪条执行路径**，
而这个区别正是选 A 不选 B 的理由，所以必须先说清。

| 路径 | 条件 | 现状 |
|---|---|---|
| **spawn（默认）** | `policy.worker_executor` 缺省即 `spawn`（`spawn.sh:172`） | **完全静默** —— 全链路没有任何 HEAD/base 比较，worker 直接在偏离的 HEAD 上开跑 |
| **Humanize** | `worker_executor != spawn` | `hmz_worker.py:122` 抛 `ValueError('Humanize worker must start at its dispatch base')` —— **响亮，但在 worker 里**，slot 已经被占掉 |

`spawn.sh` 里 `rev-parse` 只出现三次（`:142`/`:147` 解析 base，`:209` 取分支名），
**没有一次把复用 worktree 的 HEAD 和 `TASK_BASE_COMMIT` 比较过**。

所以 #406 对默认路径是对的，#153 对 Humanize 路径是对的。

## 2. 取证：在真机复现（零设备）

脚本把 `spawn.sh` 的 reuse 分支**从原文截出来执行**，不是手抄的等价物
（`awk '/^NEW_WORKTREE=0$/,/^fi$/'`），所以复现的是会发货的字节。

```
=== 第一次 dispatch（新建 worktree）
HEAD      = e964e81f8feaf66a23a4b4b8afd562777e572a77
.task-base= e964e81f8feaf66a23a4b4b8afd562777e572a77

=== worker 失败前提交了东西（HEAD 推前）
HEAD      = 3761a90032a946bcf501300c3e05fd7aacd9c8b9
.task-base= e964e81f8feaf66a23a4b4b8afd562777e572a77
ahead by    1 commit

=== 第二次 dispatch（同 slug、同 base）
片段退出码 = 0
>>> 缺陷复现：spawn.sh 接受了这个 worktree。
>>> worker 会在 3761a900 上开跑，而 base 是 e964e81f。
```

与 #153 记录的现场同构：`jev-m1pro-20261102g` 在 2026-11-02 04:52Z 复用了位于
`6b33127` 的 worktree，而 base 是 `9f5fa7b`。

## 3. 根因：旧检查只拦「换了 base」，不拦「base 没变但 HEAD 动了」

`spawn.sh:214`（修复前）：

```bash
if [ -s "$WT/.task-base" ] && [ "$(head -n 1 "$WT/.task-base")" != "$TASK_BASE_COMMIT" ]; then
  echo "existing $WT was dispatched from a different immutable base" >&2
  exit 1
fi
```

两个洞：

1. **比的是 `.task-base` 文件内容，不是 HEAD。** 同 slug 同 base 重派时该文件内容不变，
   HEAD 却可能已经被上一轮 worker 推前 —— 直接走过去。
2. **`[ -s ... ]` 让检查变成有条件的。** `.task-base` 不存在就完全跳过。
   `ablate.sh:36` 自己建 worktree（`git worktree add "$WT" -b "task/$SLUG"`，**不带 commit-ish**）
   且不写 `.task-base`，正好落在这个跳过分支里。

## 4. 修法：A（拒绝），不是 B（自动归档）

owner 倾向 A，我同意，但**最强的理由不是偏好，是 B 会把一个已经响亮的失败改回静默**：

- Humanize 路径今天是**响亮失败**。B 一旦自动归档旧 worktree 重建，
  `hmz_worker.py:122` 那个 `ValueError` **永远不会再触发** —— 等于把现有的一道检查拆掉。
- **A 不是新判据，是把已有判据前移。** `hmz_worker.py:122` 要求 `HEAD == .task-base`；
  本次在 dispatch 处检查**同一个比较**，只是挪到 slot 还没被占、分支还完整的时刻，
  并且顺带覆盖了永远到不了 `hmz_worker` 的 spawn 默认路径。
- 失败 worker 的提交是**取证材料**。A 原地不动，B 要搬走。

新增（`spawn.sh`，复用分支内，+21 行）：

```bash
REUSED_HEAD="$(git -C "$WT" rev-parse HEAD)"
if [ "$REUSED_HEAD" != "$TASK_BASE_COMMIT" ] && [ "${ENGINETAILOR_SPAWN_REUSE_MOVED_HEAD:-0}" != 1 ]; then
  ... exit 1
fi
```

**无条件**（不依赖 `.task-base` 存在），所以第 3 节两个洞一起堵。
opt-out 用 `ENGINETAILOR_SPAWN_REUSE_MOVED_HEAD=1`，沿用本文件既有的
`ENGINETAILOR_REQUIRE_VENDOR_CLOSURE=0` 豁免写法。

实测拒绝输出：

```
existing worktree /tmp/r73/scratch2/enginetailor-jev-vision-preblock-enable is not at its dispatch base
  HEAD   b06bfe64be29fd23c3bf18f579373f5e19c94ae8
  base   9823d10eda079c5a34daa08b51bdda91ffde82dc (main)
  ahead  1 commit(s) / behind 0
branch task/jev-vision-preblock-enable and its commits are left untouched for forensics.
Dispatch under a new slug, or reuse this HEAD deliberately with
ENGINETAILOR_SPAWN_REUSE_MOVED_HEAD=1 (the run is then NOT on its dispatch base).
```

两个 SHA 都在报错里 —— 不用重开 worktree 就能判断发生了什么。

## 5. 回归测试

`tests/test_spawn_launch_regressions.py::WorktreeReuseGuardTests`，5 条，
落点与 #150 同一文件，沿用该文件既有做法：**把 reuse 分支从 `spawn.sh` 原文截出来跑**，
而不是在测试里复述一遍逻辑。改写 spawn.sh 时删掉守卫 → 测试红，不是静默通过。

| 测试 | 钉住的性质 |
|---|---|
| `test_reuse_at_the_dispatch_base_is_still_allowed` | 正常重派（没提交过）**仍然可用** |
| `test_moved_head_is_refused_and_names_both_commits` | 拒绝；报错含两个 SHA 与 ahead 数；**分支与提交不被动** |
| `test_moved_head_is_refused_even_without_a_task_base_file` | 第 3 节洞 2（ablate.sh 那条路） |
| `test_explicit_opt_out_reuses_the_moved_head` | opt-out 真的能 opt out |
| `test_guard_enforces_the_same_invariant_as_the_worker_host` | spawn.sh 的比较与 `hmz_worker.py:122` **不漂移** |

```
Ran 9 tests in 0.672s    OK          # 含该文件原有 4 条
```

**红证**（在仓库内原地退回修复前，不是在 /tmp —— 否则 `ROOT` 解析到别处，
红的原因就不是「缺这个修复」）：

```
=== 守卫已移除，确认: 0
Ran 5 tests    FAILED (failures=3)
=== 恢复
REUSED_HEAD 出现次数: 4      orchestrate/spawn.sh | 21 +++++++++++++++++++++
```

3 条转红。另 2 条（「仍然允许」与 opt-out）在无守卫时本来就该通过，不计入红证。

## 6. 影响面：这会不会卡住现有流程

| 调用方 | 影响 |
|---|---|
| 正常首次 dispatch | 无。新建 worktree 由 `worktree add ... "$TASK_BASE_COMMIT"` 构造，HEAD 恒等于 base |
| 正常重派（worker 没提交） | 无。测试 1 钉住 |
| 重派（worker 提交过） | **现在拒绝** —— 这就是修复目标 |
| `ablate.sh` | **可能开始在 dispatch 处失败**，见下 |

**`ablate.sh` 要单独说。** 它在 `:36` 自己建 worktree 且**不带 commit-ish**，
于是分支从编排仓当前 HEAD 拉出；随后 `spawn.sh` 把 base 解析成 `main`（默认）。
两者不等时，本守卫会拒绝。

**这不是回归，是守卫在干活** —— 那种情况下消融臂本来就跑在非 dispatch base 上，
正是 #153 同一类缺陷换个入口。本轮**没有改 `ablate.sh`**（ticket 限定不扩范围）：
真正的修法是让它把 base 传下去，属单独改动。本机当前两者相等
（编排仓在 `main`，`TASK_BASE_REF` 默认也是 `main`），所以不会立即挡住任何人。

## 7. 没做的事（#153 的另一半，仍然开着）

#153 的第二个症状是「**worker slot 空等数小时**」，它提的第二条修法是
「supervisor 一看到 `worker-host.json` 报 failed 且 session 没了就把任务判失败」。
**本轮没做这个。**

`supervisor.py:672` 起：任务只在**超时**或 **RESULT.md 出现后 collect 判定**时才转 failed。
Humanize 路径写的是 inconclusive stub，`task_done is not True`，于是等到
`worker_timeout_h` 才失败 —— slot 照样空等。

**为什么不做**：改「何时宣告任务失败」动的是 campaign 状态机与预算语义，
属 owner 判断，不是基础设施 bug 修复。**而且本轮的守卫让这个场景在重派这条路上不再发生**
（dispatch 当场就被拒，slot 根本不会被占），#153 记录的那次事故正是重派。
剩下的敞口是「worker 因别的原因失败」，那是另一条缺陷。

## 8. 纪律

- **零设备**：全程 git/shell/unittest；未加载模型、未取 Metal 锁。
  （本轮期间设备被 mlx context sweep 占着，本改动不需要也没有碰它。）
- 未改 `task/<slug>` 既有语义：分支名、创建方式、`.task-base` 写入全部原样。
- 未改 gate / oracle / 判据 —— 第 4 节说明本守卫是把 `hmz_worker.py:122`
  **已有**的比较前移，不是新判据。
- 未动任何已有 run 的证据。
- 改动两个文件：`orchestrate/spawn.sh` +21、`tests/test_spawn_launch_regressions.py` +113。

## 9. 复现

```bash
bash /tmp/r73/repro.sh /tmp/r73/scratch orchestrate/spawn.sh   # 取证（对修复后应报拒绝）
python -m unittest tests.test_spawn_launch_regressions -v
```

本机 python：`/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`（无 pytest，用 unittest）。
`tests/test_module_layout_is_consistent` 另有 2 条 torch 导入错误，**本机无 torch，与本改动无关**
（#283 的提交信息已记录同样两条）。
