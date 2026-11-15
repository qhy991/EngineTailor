# RESULT — #408 的对称另一半：复用 worktree 的干净树守卫

## 1. 缺陷

`hmz_worker.py` 在 preparation 处声明**两条**不变量：

| | 不变量 | #408 搬到 dispatch 了吗 |
|---|---|---|
| `:122` | `HEAD == .task-base` | ✅ |
| `:124` | `status --porcelain --untracked-files=no` 为空 | ❌ **没有** |

#408 的注释里亲手写下了为什么这重要 —— *"the spawn executor (which never reaches
hmz_worker) is still covered"* —— 但只对 HEAD 那一半成立。
默认 executor 就是 `spawn`（`spawn.sh:172`），它永远到不了 `hmz_worker`。
修复前全仓 `git grep porcelain -- orchestrate/` 里**没有任何 dispatch 侧代码**检查复用的 worktree 是否干净。

探针（临时仓，零设备）：

```
HEAD == base ? YES
tracked 脏 ?  M enginetailor/engine.py
守卫退出码: 0
>>> 放行。这次 run 会测一棵 VERSION=999 的树，而 .task-base 说它测的是 fe2606f0...
```

**#153 那次（`jev-m1pro`）恰好是「留下提交」。但「留下未提交的改动」才是更常见的残骸** ——
一个超时死掉的 worker 很少走到提交那一步。上一轮顺着 #153 的形状修，没回头看另一半。

## 2. 为什么这不是加一条 clean 检查就完

`EXPERIENCE.md` 是 **tracked 的**，而 **`spawn.sh:284` 自己重写它**（arm-A ledger wipe）。
所以一个 arm-A 消融臂被重派时树是脏的，**而脏是 dispatch 自己造成的**。

两条路：

- **(a)** 把 `EXPERIENCE.md` 从守卫里豁免 —— 但 **arm A 的全部意义就是拿掉 experience ledger**，
  它是**被测量的输入本身**。豁免它＝在**消融正在测量的那个维度上**把守卫挖空。
- **(b)** 消融臂一律不许同 slug 重派。

**owner 裁定 (b)。** 判据问题由 owner 决定，不由我决定。

(b) 之所以成立：消融臂是 `archive + harvest, never merge` 的测量运行，
**根本不存在「继续跑」这回事** —— 第二趟在 harvest 里和第一趟分辨不出来。
代价只落在一个本来就不该发生的操作上，而守卫一处都不用挖空。

## 3. 两处改动

**`spawn.sh` 复用路径**（HEAD 守卫之后）：`status --porcelain --untracked-files=no` 非空即拒，
逐行列出文件，opt-out 为 `ENGINETAILOR_SPAWN_REUSE_DIRTY_TREE=1`（与 #408 的
`ENGINETAILOR_SPAWN_REUSE_MOVED_HEAD` 对称）。
**untracked 刻意不算** —— 复用的 worktree 合法地带着在制证据（`RESULT.md` 等都是 untracked），
而紧随其后的注释承诺不动它们。

**`ablate.sh`**：worktree 已存在即拒，**在改动任何东西之前**（早于 TMPTASK 与 `ABLATION.md` 的写入），
已有臂原样留着，提示换新 slug。无 opt-out —— owner 的裁定是「不许」，且换 slug 这条正路始终可走。

**一个会踩的坑**：`ablate.sh` 先建 worktree 再交给 `spawn.sh`，所以
**`spawn.sh` 对消融臂永远走复用分支**。把「见到 `ABLATION.md` 就拒」放进 `spawn.sh`
会拒掉**每一次**消融派发。拒绝必须放在 `ablate.sh` —— 只有那里知道「worktree 在我跑之前就存在」。

## 4. 测试 7 条 / 红证 5 条

全文件 **29 条 OK**（原 22 + 新 7）。红证在仓库内原地退回**两条守卫**后执行：

```
Ran 17 tests in 1.757s
FAILED (failures=5)
```

退回时**保留 HEAD 守卫**（`grep -c REUSED_HEAD` = 4），所以
`test_dirty_tracked_tree_at_the_right_head_is_refused` 转红**证明的正是「HEAD 守卫看不见它」**
—— 探针的形式化版本。

**7 条里 2 条不计入红证**，修复前也是绿的，因为它们钉的是「别矫枉过正」那一侧
（`…untracked_evidence_does_not_block_a_reuse`、`…explicit_opt_out_reuses_the_dirty_tree`）：
修复前没有守卫，自然没有误拒、也没有可 opt-out 的东西。**如实记，不充数。**

## 5. 发现但**没有**修的（留给你裁定）

**arm-A 消融 × hmz executor 存在既存冲突，与本轮无关，修复前就在。**

`spawn.sh:284` 擦掉 `EXPERIENCE.md`，`spawn.sh:386` 才启动 `hmz_worker.py`，
而 `hmz_worker.py:124` 会因为**dispatch 自己造成的脏**拒绝这个 worker。
executor 由 TASK front matter 选、与 arm 无关（`dispatch.py:459`），所以这个组合可达。

**(b) 管不到它** —— 它发生在**首次**派发，不是重派。
而且它问的仍然是第 2 节那个判据问题，只是落在 worker 侧。**你的裁定，我不替你选。**

## 6. 纪律

- **零设备**：全程 git / shell / unittest，未加载模型、未取 Metal 锁；`device_runs: 0`；
- 未改 gate / oracle / 判据；未动任何已有 run 的证据；未改 `task/<slug>` 既有语义；
- 新守卫**不引入新判据** —— 搬的是 `hmz_worker.py:124` 已经声明的那条；
- `ablate.sh` 无自动调用方（`docs/EXPERIMENT.md:91`，手工调用），**本改动不打断任何自动化**。
