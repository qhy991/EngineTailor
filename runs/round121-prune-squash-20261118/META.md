# META — 第 121 轮：prune-merged-worktrees 的内容级合并判据与「陈旧副本」闸

- Issue: #537（接 #459 / PR #460 的合并判据；#338/#339 的清理脚本；#367 的 `?d` 与透明度）
- 日期: 2026-11-18
- `device_runs: 0`，不占 Metal 锁，不做性能测量，不加载模型/权重。

## 为什么是这条

#537 的实测输出（`SKIP … (branch not merged and not older than ?d)`，`candidates=5 skipped=28`）
是 **round-58 版脚本**的形状，不是 `origin/main` 的形状。复核发现两件事叠加：

1. 主 checkout `~/src/EngineTailor` 停在 `fix/probe-exclude-whole-dir`（6fc18eaa），比
   `origin/main`（6f1b4243）落后 160 个提交；该提交里**没有**这个脚本。
2. 于是 `scripts/prune-merged-worktrees.sh` 在主 checkout 里是一份**未被 Git 跟踪的旧副本**
   （`git ls-files` 报 unknown path，`git status` 报 `??`；HEAD 里也不存在）。
   它仍然用 `git merge-base --is-ancestor HEAD BASE` 判合并，并把
   `${OLDER_THAN:-?}` 打进理由串——正是 #460/#368 之前的行为。

所以「squash 盲区」在 `origin/main` 上已经被 #460 修过；用户看到的是**旧文件在跑**。
本轮因此不再重复改同一个判据，而是：

1. 让陈旧副本**自己拒绝作答**（运行中的脚本与 `$BASE` 上的同名文件不同 → exit 2）；
2. 把判据从「提交消息」升级为**内容级**（分支改动路径的 blob 必须在 `$BASE` 分叉后
   某个提交上逐字相同），消息只用于解释拒绝；这同时堵住一个反方向的假阳性：
   `leftover-fix-2eb877ed2996` 的 squash 消息含其全部 subject，但 `docs/CI.md`
   有一 hunk 未落 —— 消息判据会把它当成已合并而删除；
3. 修两处放大误判的脏/透明度问题：`experiments/**/__pycache__/` 不再算未提交证据
   （它单独卡住 6 个已完成 worktree）；未知参数（如 `--older-than-days 0`）显式 exit 2，
   每个 SKIP 列出全部 veto，`git fetch` 有上限（GitHub 不可达时不再无限等待）。

## 判据（在最终台账与报告写作之前固定）

| # | 预测/规则 | 通过条件 |
|---|---|---|
| R1 | 3 个样本的内容真的在 main 上 | silu-fusion / tts-admission-gap / pro-stop-audit 各自找到 squash 提交；分支改动路径在它的树里逐字相同（生成文件 `runs/INDEX.md` 除外）|
| R2 | 旧副本能复现 #537 的形状 | 主 checkout 里那份未跟踪旧脚本：`?d` 行数 = 28；3 个样本全部 `SKIP … branch not merged and not older than ?d`；修后脚本：3 个样本已合并（content/patch）|
| R3 | 内容判据能拒绝消息级假阳性 | `leftover-fix-2eb877ed2996`（squash 消息含其 subject，但 `docs/CI.md` 一 hunk 未落）→ SKIP，理由含 "squash message matches but the branch content is not on origin/main" |
| R4 | 已合并后被 main 继续修改的不误杀 | 构造：squash 后 main 再改同一文件 → 仍 WOULD REMOVE（content at squash commit）；修正前会因 subject/aggregate 漂移而误判 |
| R5 | 参数与格式化 | `--older-than-days 0` exit 2 且点名 unknown argument；`--dry-run` exit 0；输出无 `?d`；`candidates+skipped+stale+failed = registrations` |
| R6 | 透明度 | 每个非结构性 SKIP 至少一条具体原因；dirty 指出首个路径（tracked 与 ignored evidence 分开）；无法解析 HEAD 时也打印 SKIP 行而不是静默改计数 |
| R7 | 新测试对旧脚本是红的 | 用 `PRUNE_SCRIPT=<round-120 版>` 跑本轮回归，至少 4 条红；对修后脚本全绿（系统 python + venv pytest 各一遍）|
| R8 | 安全闸不放松 | dirty（含 ignored 证据；bytecode 除外）、`.ACTIVE-DO-NOT-PRUNE`、locked、detached HEAD、另一 ref 指向 HEAD、未落盘内容 —— 全部 veto；脚本从不删 ref |
| R9 | 磁盘账 | 报告候选数与 `du` 实测 GB；把 free/cache 分开记，不声称 11 GiB 由 worktree 单独造成 |

## 范围

改：`scripts/prune-merged-worktrees.sh`、`tests/test_prune_merged_worktrees.py`、
`tests/test_prune_worktrees.py`、`EXPERIENCE.md`、`runs/round121-prune-squash-20261118/`、
`runs/INDEX.md`（生成）。

不改：`enginetailor/` 运行时、oracle/gate/判据、既有 run 证据、`.github/workflows/*`、
主 checkout 的未跟踪旧副本（留给 owner 更新；报告给出确切命令）。

## 验证计划

1. 3 样本手工复核：`git cherry`、squash 提交定位、分支 aggregate patch-id、逐路径 blob 比较。
2. 同一主机上旧副本（6fc18eaa 工作区版本）与新脚本的 dry-run 对照；逐条与独立审计
   （cherry / blob / subject 三路）核对。
3. 两个测试文件：系统 python（unittest）+ `~/Agent4Kernel/enginetailor-mac-venv`（pytest）
   各跑一遍；用 `PRUNE_SCRIPT` 对 round-120 版脚本做阳性对照。
4. 只读 `measure_guard preflight` 记录 free/cache/worktree；不做设备测量。

## 修订（落盘时点）

本文件落盘于修后脚本的**第一次**真机 dry-run 之后、最终台账与报告之前。实现的顺序是
「先读 #537 与旧副本 → 3 样本手工复核 → 写脚本与回归测试 → 真机 dry-run」，R1–R9 是在
看到完整 28 条逐条核对表之前固定的；首轮 dry-run 已知 `candidates=15`，这一项**不是**
本轮结论，只是被核对对象。旧副本的根因（未跟踪文件）是在读脚本、比对提交时才确认的。
