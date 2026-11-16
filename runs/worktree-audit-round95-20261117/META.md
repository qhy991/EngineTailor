---
run: worktree-audit-round95-20261117
issue: 457
round: 95
kind: read-only audit (no device, no source change, no worktree removal)
device_runs: 0
base: 81243480
date: 2026-11-17
---

# META — 第 95 轮 worktree 只读审计

## Scope

29 个非空 worktree（不含主 checkout；不含本审计自己新建的
`worktree-audit-ab0ec11cc92a`）。逐个回答：属于哪条 lane、分支是否合并、dirty 是什么、
是否已有 `runs/<task-slug>/` 归档，并给出三选一判决。

本轮只读：没有 `git worktree remove`、没有改分支、没有 rebase、没有删除文件。
报告本身是本轮唯一新增文件。

## Method

- 工作树清单：`git worktree list --porcelain`（审计时 31 条 = 主 checkout + 29 + 本审计）。
- 合并：`git merge-base --is-ancestor HEAD origin/main` + `git cherry origin/main HEAD`
  + `gh pr list --state all --json headRefName,state,mergedAt`（squash merge 只能靠 PR 状态）。
- 归档：在 `origin/main` 的 tree 里查 `runs/<slug>/{RESULT.md,META.md}`；
  `git cat-file -e` 逐文件确认；旧式 `experiments/<slug>/RESULT.md` 也算归档。
- dirty：`git status --porcelain`；被忽略的 `devlocal/` 另用
  `git status --ignored=matching` 与 `find` 补查（`.gitignore:101`）。
- 活跃：`ps -axo pid,etime,command` + `lsof -a -d cwd`；无 worker 进程。
- 大小：`du -sk` 逐个求和。

## Counts

| 判定 | 数量 | 占用 |
|---|---:|---:|
| ARCHIVED-OK（可删） | 17 | 865 MiB |
| NEEDS-ARCHIVE（先归档） | 11 | 479 MiB |
| HOLD（保留，bounded-direction-35） | 1 | 44 MiB |
| 合计 | 29 | 1388 MiB（1.36 GiB） |

未归档数据合计约 26 MB（其中 `keep-continuation` 的 `suite.log` 占 25 MB）。

## Caveats

- 主 checkout 在 `docs/old-repo-name-must-stay-empty-2`，比 `origin/main` 落后 121 个提交；
  “已归档”一律按 `origin/main` 检查，不按本地 `ls runs/`。
- 没有对每个 dirty 文件读全文；tracked 修改看 diff，未跟踪目录看清单/大小/main presence。
- 4 个未完成实验（keep round31、post-w1、prefetch、bounded-direction-pick）的最终处置
  （归档还是显式 DROPPED）留给 owner，本轮不猜。
- `bounded-direction-35` 判 HOLD：任务 #282 仍 OPEN，runner 自 2026-11-10 后无进程；
  在 owner 关闭/恢复前不归档删除。
- `r61-worktree-warn` 的 `.ACTIVE-DO-NOT-PRUNE` 已过期（#376 于 11-14 CLOSED；目录已被
  第 84 轮 #434 复用），按独立复核改判 OK；仍建议 owner 确认后删。
- 独立复核（PR #458 comment 6928744337）促使三处改判：op-atlas OK→NEEDS、
  bounded-direction-35 NEEDS→HOLD、r61 HOLD→OK；见 RESULT §7。
