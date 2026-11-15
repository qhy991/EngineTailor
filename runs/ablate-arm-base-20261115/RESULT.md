# 第 74 轮：ablate.sh 的消融臂从 dispatch base 创建（#153 的另一个入口）

**结论：KEEP，零设备、零锁。** `ablate.sh:36` 建 worktree 时不带 commit-ish，
消融臂从**编排仓当前 HEAD** 拉分支，而 `spawn.sh` 随后把 base 解析成 `main`（默认）。
两者不等时，该臂测量的是一棵从来不是它 dispatch base 的树。

## 1. 先说清这是谁的缺陷

这是 **#153 同一类缺陷的第二个入口**，不是新发现：第 73 轮（PR #408）§6 里
预测过「`ablate.sh` 可能开始在 dispatch 处失败，这不是回归，是守卫在干活」。
本轮把预测坐实并修掉。

**坐实的方式是红证里那条端到端测试**：退回修复前的 `ablate.sh` 后，
它准备出的臂被第 73 轮的守卫**当场拒绝**：

```
existing worktree …/enginetailor-ablation-base-fixture is not at its dispatch base
  HEAD   e4390810066fe2860d86c0d272c3508336a4310d
  base   072c66cdfb46ac05823b88035ca6e9518970edc2 (main)
  ahead  1 commit(s) / behind 0
```

所以 §6 那句话现在有了证据：**不是"可能"，是必然，只要编排仓不在 main 上。**

## 2. 为什么这比 spawn.sh 那半更坏

`spawn.sh` 那半毁的是**一次运行**。这半毁的是**一次对照**。

消融的全部意义是「同一个 base，拿掉一个 substrate 属性，比 cost/win-rate」
（`docs/EXPERIMENT.md` §5）。臂与全量臂的 base 不同时，**两臂差的不只是被拿掉的那个属性**，
还差了编排仓 HEAD 与 main 之间的全部提交。

**这种情况下 A/B 的差值不能归因**，而消融臂的产物（`EXPERIMENT.md` 的 cost/win-rate 曲线）
是用来支撑 H1/H2 论断的。错的基线进了曲线，没有任何信号会报警 —— 又是 F6：
**答错比不答更糟。**

## 3. 修法

```bash
TASK_BASE_REF="${ENGINETAILOR_TASK_BASE_REF:-${ENGINETAILOR_TASK_BASE:-main}}"
if [ -z "${ENGINETAILOR_TASK_BASE_COMMIT:-}" ]; then
  ENGINETAILOR_TASK_BASE_COMMIT="$(git -C "$REPO" rev-parse --verify "${TASK_BASE_REF}^{commit}" 2>/dev/null)" || {
    echo "task base ref does not resolve to a commit: $TASK_BASE_REF" >&2
    exit 1
  }
fi
export ENGINETAILOR_TASK_BASE_COMMIT
if [ ! -d "$WT" ]; then
  git -C "$REPO" worktree add "$WT" -b "task/$SLUG" "$ENGINETAILOR_TASK_BASE_COMMIT"
  echo "arm base: $TASK_BASE_REF @ ${ENGINETAILOR_TASK_BASE_COMMIT:0:12}"
fi
```

三件事，**第三件才是关键**：

1. **按 `spawn.sh` 的同一套规则解析 base**（`ENGINETAILOR_TASK_BASE_REF` →
   `ENGINETAILOR_TASK_BASE` → `main`），不自创第二套；
2. **用解析出的 commit 建 worktree**，不再从当前 HEAD 拉；
3. **`export` 钉死解析结果。** 只做 1+2 仍然不够 —— `ablate.sh` 解析一次、
   `spawn.sh` 再解析一次，**两次之间 main 可以移动**（这台机器上并发会话一直在合 PR），
   于是同样的裂口会从另一个时序钻回来。钉死后 `spawn.sh` 走
   `ENGINETAILOR_TASK_BASE_COMMIT` 分支，并自己校验它是规范全长 commit id
   （`spawn.sh:147-155`）。

**没有自创新语义**：`ENGINETAILOR_TASK_BASE_COMMIT` 是 `spawn.sh` 本来就支持的
pinned 输入（注释写明「Campaigns pass both the human-readable lane and the exact
immutable commit」），本轮只是让 `ablate.sh` 也用它。

解析失败时在**动 worktree 之前**退出，错误信息与 `spawn.sh` 逐字一致。

## 4. 回归测试（5 条）

落点 `tests/test_spawn_launch_regressions.py::AblationArmBaseTests`，与第 73 轮同一文件。
**这次跑的是真实脚本端到端**（`--prep-only`，不起 worker、不占设备），
不是截片段 —— fixture 造一个「编排仓停在偏离 main 的分支上」的真实局面。

| 测试 | 钉住的性质 |
|---|---|
| `test_arm_branches_from_main_not_the_orchestrator_head` | 臂从 main 开，**drift 提交不在臂的树里** |
| `test_arm_honours_an_explicit_base_ref` | 显式 `ENGINETAILOR_TASK_BASE_REF` 仍然说了算 |
| `test_unresolvable_base_fails_before_touching_the_worktree` | 坏 ref 在建 worktree **之前**失败 |
| `test_resolved_base_is_pinned_for_the_handoff` | **解析结果被 export**（第 3 节第 3 点，防时序裂口） |
| `test_spawn_would_accept_the_worktree_this_builds` | **端到端**：ablate 造的臂能过 spawn 的守卫 —— 把 #153 两半钉在一起 |

最后一条是本轮最有价值的测试：**任何一半改了 base 推导方式，臂就不再可派发，这条当场红。**

```
Ran 14 tests in 1.160s   OK      # 含该文件原有 9 条
```

**红证**（仓库内原地退回修复前执行；第 67 轮在 `/tmp` 做过一次，红的原因不是
「缺这个修复」而是路径解析到别处，白费一轮）：

```
=== 已退回修复前: git worktree add "$WT" -b "task/$SLUG"   pin 出现次数: 0
Ran 5 tests     FAILED (failures=4)
=== 恢复        pin 出现次数: 1     orchestrate/ablate.sh | 19 +++++++++++++++++--
```

4 条转红。第 5 条（显式 base ref）在修复前恰好也能过 —— 因为 fixture 里
`elsewhere` 正好等于编排仓 HEAD，**不计入红证**。

## 5. 影响面

| 调用方 | 影响 |
|---|---|
| 编排仓停在 `main` 上跑消融 | **无变化**（解析结果就等于当前 HEAD） |
| 编排仓停在别处跑消融 | **臂的 base 从此正确** —— 这是修复目标 |
| 显式传 `ENGINETAILOR_TASK_BASE_REF` / `_COMMIT` | 原样尊重，不覆盖 |
| `spawn.sh` | **未改一行**（本轮 diff 为 0），#408 的守卫原封不动 |
| 已存在的 worktree | 仍然跳过创建，交给 `spawn.sh` 的守卫判 —— 行为不变 |

消融臂是 measurement run（`archive + harvest, never merge`），本修复不改这条纪律。

## 6. 纪律

- **零设备**：全程 git/shell/unittest；未加载模型、未取 Metal 锁。
  本轮期间设备空闲（lock=0、磁盘 17 GiB），**本改动不需要也没有碰它**。
- 未改 `task/<slug>` 既有语义；未改 gate / oracle / 判据；未动任何已有 run 的证据。
- 未自创 base 语义 —— 复用 `spawn.sh` 已有的 pinned-commit 输入。
- 改动两个文件：`orchestrate/ablate.sh` +17/−2、`tests/test_spawn_launch_regressions.py` +111。

## 7. 复现

```bash
python -m unittest tests.test_spawn_launch_regressions -v
bash /tmp/r74/redproof.sh      # 红证（会临时改写仓库内 ablate.sh 再恢复）
```

本机 python：`/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`（无 pytest，用 unittest）。
