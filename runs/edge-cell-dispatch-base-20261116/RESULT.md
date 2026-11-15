# RESULT — #153 第三个入口：RTX 5070 边缘 cell

## 1. 还有没有第三个入口

**有，一个，已修完。** `orchestrate/spawn_rtx5070_codex.sh`。

派发入口的定义是「建 task worktree 并把 worker 放进去」。全仓只有三处：

| 脚本 | 状态 |
|---|---|
| `orchestrate/spawn.sh` | 第 73 轮 PR #408 修 |
| `orchestrate/ablate.sh` | 第 74 轮 PR #412 修 |
| **`orchestrate/spawn_rtx5070_codex.sh`** | **本轮** |

`scripts/make_base.sh` 也建 worktree，但它是 base 投影工具（`mktemp -d` 的临时树、
`trap EXIT` 删掉），三处创建**本来就带显式 commit-ish**，`:196` 是 `cat <<EOF` 里的提示文本。
**不是派发入口。** 清点完毕，没有第四个。

## 2. 为什么它逃过了前两轮

它**不调用 `spawn.sh`**（`git grep -c 'spawn\.sh'` → 0），也**没有自己的 base 逻辑**
（`git grep -c 'rev-parse\|task-base'` → 0）。#408 的守卫一行也到不了这里。

四个缺陷：

- **D1** `worktree add` 不带 commit-ish → 臂从编排仓当前 HEAD 拉分支；
- **D2** 复用已存在 worktree 时不查 HEAD，且永远走不到 #408 的守卫；
- **D3** `rsync -a --delete` 把编排仓**活体工作树**盖在 worktree 上 —— `spawn.sh:242`
  自初始提交 `c98893c1` 起就逐字禁止这件事（"Never rsync the orchestrator's live
  (possibly dirty) working tree over it."）；
- **D4** 不写 `.task-base` → 下游没有任何办法说出这次测的是什么。

## 3. 只钉 HEAD 是假修

D1+D2 修完仍然不够：**#408 的守卫比的是 HEAD，不是内容。** 一个脚本可以把 HEAD 钉在
base 上、同时把一棵脏树 rsync 进去，**守卫全绿，测的还是别的东西**。
所以 D3 必须一起修，否则这轮等于给错误加了一层通过认证。

## 4. 删掉 rsync 安全吗 —— 可核对的证据

rsync 覆盖十条路径。逐条数 `git ls-files`：

```
enginetailor 422   docs 98   recipes 172   orchestrate 128   scripts 42
environments 10    tasks 12  AGENTS.md 1   README.md 1       EXPERIENCE.md 1
scratch: 工作区里根本不存在
```

**887 个文件全部 tracked。** 所以 `worktree add` 在 base commit 上已经把它们全部交付了，
rsync 历史上**只可能多带编排仓的未提交状态**。删掉它，worker 一个文件都不少。

## 5. 一个我自己的修复里的洞（已补）

第一版 `DIRTY` 用的是 `--untracked-files=no`，只拦未提交的**改动**。
但 `rsync` 连 **untracked 文件**一起拷 —— 当场就有一个真的：主 checkout 里
`scripts/prune-merged-worktrees.sh` 此刻未被跟踪，旧行为会把它送进 worker，
我的第一版会**静默丢掉它**。

**这和我正在修的缺陷是同一类，只是换了一只手。** 改成 `--untracked-files=all`。
被 `.gitignore` 的文件（`__pycache__`、`*.pyc` —— 恰好就是旧 rsync 自己 exclude 的两类）
根本不进 `--porcelain`，所以这条列出的正好是「既不在 base 里、也没被刻意忽略」的文件。
新增 `test_ignored_files_do_not_block_a_clean_dispatch` 钉住「别矫枉过正」这一侧。

## 6. 行为变化：脏编排仓从「静默夹带」变成「响亮拒绝」

| 场景 | 旧 | 新 |
|---|---|---|
| 编排仓干净 | 跑 | **跑**（唯一区别：worktree 从 base 开、写 `.task-base`） |
| 编排仓有未提交改动 | 静默拷进 worker | **拒绝**，逐行列出文件 |
| 编排仓有 untracked 文件 | 静默拷进 worker | **拒绝**，逐行列出文件 |
| 被 gitignore 的文件 | rsync 自己 exclude | 不影响，照常派发 |
| 同 slug 重派、HEAD 领先 | 静默复用 | **拒绝**（与 #408 同一套话术与 opt-out） |

未提交的工作进入一次 run 的方式是**被提交**。这是收紧，不是放宽判据。

## 7. 为什么这条值得修

`docs/EXPERIMENT.md:187`：RTX 5070 ASSISTED cell 是**论文头条的经济性结果**。
它不贡献 H1 点数，但它是对外报的那个数。**一个测在没人能说出名字的树上的头条数字，
比没有这个数字更糟** —— 又是 F6。

## 8. 测试与红证

`tests/test_spawn_launch_regressions.py`（与 73/74 同一文件）新增 8 条，全文件 **22 条 OK**。

红证在**仓库内原地**退回修复前执行（不在 `/tmp` —— 第 67 轮在 `/tmp` 做过一次，
红的原因不是「缺这个修复」而是路径解析到别处，白费一轮）：**8 条全红，且全部是
断言失败（`failures=8, errors=0`）。**

这一点是本轮中途返工来的：第一版 `base_block()` 用修复才引入的注释当锚点，退回后
8 条里 4 条红在 `StopIteration` 上 —— **那只证明注释没了，不证明行为错了**。
改成用修复前后都存在的锚点（`[ -f "$REPO/$TASKFILE" ]` → `.task-started`），
修复前的代码块**能真跑**，红在行为上。

恢复后 `git diff --stat` 为 `+56/−7`，与退回前一致。

## 9. 纪律

- **零设备**：全程 git / shell / unittest，未加载模型、未取 Metal 锁。
  本轮设备空闲（lock=0、17 GiB），**本改动不需要也没碰它**；`device_runs: 0`。
- 未改 gate / oracle / 判据；未动任何已有 run 的证据；未改 `task/<slug>` 既有语义。
- 未自创 base 语义 —— 三个入口用**逐字相同**的解析式，由
  `test_all_three_entrances_resolve_the_base_identically` 钉住：
  **任何一个入口单方面改写 base 推导，这条当场红。**
