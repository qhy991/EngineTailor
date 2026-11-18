---
title: 第 121 轮：prune 判据是内容，不是提交消息
verdict: FIXED
summary: 主 checkout 里未被 Git 跟踪的 round-58 旧副本复现了 28 条 `?d` SKIP，而 origin/main 的 #460 判据已能识别 squash。判据升级为内容级（分支改动路径在 BASE 分叉后某提交上 blob 逐字相同，消息只解释拒绝），并用 leftover-fix 证明消息判据会误删未合并内容；32 注册 → 15 可删（du 0.825 GiB）/17 保留，bytecode 不再算证据、陈旧副本拒绝作答、fetch 有上限。零设备。
---

# RESULT — 第 121 轮：prune 的判据是内容，不是提交消息

- Issue: #537
- 日期: 2026-11-18
- `device_runs: 0`：未占 Metal 锁、未加载模型/权重、未做性能测量。

## 0. 先回答 #537 的四条判据

1. **3 个样本都已合并**（silu-fusion / tts-admission-gap / pro-stop-audit）。证据是内容：
   每个分支的改动路径在一个 squash 提交的树里逐字相同；aggregate patch-id 与 squash
   patch-id 在 silu 上相同，在另两个上只差**生成的 `runs/INDEX.md`**（见 §1.1）。
2. **`?d` 与「28 个全 SKIP」不是 `origin/main` 的现状**。主 checkout 里那份
   `scripts/prune-merged-worktrees.sh` 是一份**未被 Git 跟踪的旧副本**：`git ls-files`
   报 unknown path、`git status` 报 `??`、`HEAD`（6fc18eaa）里根本没有这个文件；
   它仍用 `merge-base --is-ancestor`（第 40 行）和 `${OLDER_THAN:-?}d`（第 57 行）。
   `origin/main` 的 `merge_state()`（#460）已经能识别 squash。
3. **修好后**：32 个注册 → **15 个可删、17 个保留、0 stale、0 failed**；可删部分
   `du` 实测 **0.825 GiB**。保留项每条都有具体原因（见 §3）。
4. **11 GiB 主要不是 worktree**：本机实测 free 12.18 GiB、已知缓存 4.52 GiB、
   32 个 worktree 中 15 个可删合计 0.83 GiB。worktree 清理能回收的是 GB 级里的小头；
   磁盘反复降低要先看缓存（`docs/MEASUREMENT-FRICTION.md` §9.4 已记录同一结论）。

## 1. Part A — 证伪/证实

### 1.1 三个样本的手工验证（先不看脚本结论）

| 样本 | tip | ahead | `git cherry` | 内容证据 | 判定 |
|---|---|---|---|---|---|
| `silu-fusion-a6d0ba4a97a9` | `2d9f83ab` | 5 | 5 个 `+` | squash `fb110059`（#494）；aggregate patch-id `c6e3a7eb` == squash patch-id `c6e3a7eb`；4/4 新增文件在 squash 树里逐字相同 | **已合并** |
| `tts-admission-gap-2a299b18a2ba` | `3262a605` | 1 | 1 个 `+` | squash `9b7b6478`（#505）；aggregate `b028a072` vs squash `9636c213` 不同，**唯一差异路径是生成的 `runs/INDEX.md`**（分支把它 403→404 并加行；squash 只加行，因为 main 已被别的 PR 改成 404）；新增的 `RESULT.md`/`META.md` 2/2 逐字相同 | **已合并** |
| `pro-stop-audit-a9729731bd17` | `989ba302` | 1 | 1 个 `+` | squash `23fdf44f`（#503）；唯一差异同样是 `runs/INDEX.md`；新增的 `stop_census.py`/`RESULT.md`/`META.md` 3/3 在 squash 树里逐字相同 | **已合并** |

复核命令（每条都跑过）：

```bash
git cherry origin/main <branch>                          # 3 个样本都不是空：per-commit patch-id 看不见 squash
git log --cherry-pick --right-only --oneline origin/main...<branch>
git log origin/main --format='%H %s' --grep='<subject>'  # 定位 squash 提交（fb110059 / 9b7b6478 / 23fdf44f）
git diff <merge-base> <branch> | git patch-id --stable   # aggregate patch-id
git show --format= <squash> | git patch-id --stable       # squash 提交的 patch-id
# 逐路径：git rev-parse <branch>:<path>  vs  git rev-parse <squash>:<path>
```

**必须同时报告的反例**：`leftover-fix-2eb877ed2996` 的 squash 提交 `99dfcc8c`（#473）
**列出它的 subject**（`1/1` 命中），但 `docs/CI.md` 在 squash 时被改写成了另一版
（分支的 `PY=` 版本没有落进 main）；逐路径 blob 比对在**非生成文件**上不一致。
所以它**不是完全合并**，本轮新判据保留它（§2.1、§3）。这正说明「subject 命中」只能
当解释、不能当删除授权。

### 1.2 现有判据用什么；为什么 ancestry 对 squash 失效

- **`origin/main`（6f1b4243，round 120）**：`merge_state()`（脚本第 84–118 行）
  先要求分支有自己提交（`BASE..HEAD` 非空），再用 `git cherry`（第 95 行）比
  per-commit patch-id，最后用 squash 提交消息里的 subject（第 99–115 行）。
  `?d` 已在 round 58 条件化，当前脚本没有这条路径。
- **主 checkout 里那份未跟踪旧副本**：第 40 行
  `git merge-base --is-ancestor "$head" "$BASE"`。squash 会在 main 上创建一个**新提交**，
  分支自己的提交永远不会成为 main 的祖先，所以该判据对 squash 恒为假。
  第 57 行的 `${OLDER_THAN:-?}d` 是 round 58 之前的格式串。
- **根因是文件来源，不是判据本身**：
  `~/src/EngineTailor` 停在 `fix/probe-exclude-whole-dir`（6fc18eaa），比 `origin/main`
  落后 **160 个提交**；该分支里没有这个脚本，磁盘上那份于是成了「未跟踪的旧文件」，
  一直罩着仓库里已修好的版本。**更新 checkout 时它会挡住 `git checkout main`**
  （untracked working tree file would be overwritten），必须先移走——见 §5。

用同一份旧副本（去掉 fetch）在本机复现：

```text
$ BASE=origin/main bash /tmp/prune-stale.sh --dry-run
...
candidates=1 skipped=30
$ grep -c '?d' /tmp/prune-stale.out
28
```

`?d` 行数与 #537 报告的 `skipped=28` 一致；三个样本全部是
`SKIP … (branch not merged and not older than ?d)`。候选数 1 而不是当时的 5，是因为
12:25 之后另外几个 worktree 已变脏/有提交（这台机器的状态在两次测量之间变了）；
**`?d` 的 28 条与样本判定是可复现的，候选总数不是**。

**旧副本的危险不只是漏删**：本次复现里它把 `gate-collection-census-9cbbf9b7e604`
（在 BASE 上新建、干净、还没有任何提交）报成 `WOULD REMOVE`——这正是 #460 修掉的
「新 worktree 假阳性」。当时若加 `--apply`，删的是正在用的目录。

### 1.3 `?d` 从哪来

旧副本第 57 行：

```bash
[ "$merged" = 0 ] && [ "$old" = 0 ] && reason="branch not merged and not older than ${OLDER_THAN:-?}d"
```

用户传的是 `--older-than-days 0`；旧解析器的 `case` 只认 `--apply` 和
`--older-than=*`，**没有 default 分支**，于是参数被静默忽略 → `OLDER_THAN` 为空 →
`${OLDER_THAN:-?}` 打出 `?`。`origin/main` 已把理由条件化（round 58）；本轮再加两道：
未知参数 exit 2，`--older-than` 的值必须是整数。

## 2. Part B — 修改

### 2.1 判据改为内容级（消息不再授权删除）

新 `merge_state()`：

1. 分支**必须有自己提交**（`BASE..HEAD` 非空）。这一条保留 #460 的正面结论：
   「没有 unique commit」不能把「新建的、还没落笔的 worktree」当成已合并——
   那正是 #460 修的假阳性，也是本轮旧副本复现出来的形状。
2. `git cherry` 全空 → `patch`（每个提交的 patch-id 都在 BASE 上）。
3. 否则做**内容比对**：取分支相对 merge-base 改动的每条路径（生成文件
   `runs/INDEX.md` 除外），在 `BASE` 分叉后的每个候选提交上逐字比较 blob；
   存在一个提交使**所有**改动路径都相同 → `content:<commit>`。
   这个提交就是 squash/merge 落点；BASE 之后继续改同一个文件不影响结论，
   因为比较发生在落点提交，而不是 BASE tip。删除授权只来自 `patch` / `content`。
4. 提交消息（每个 subject 出现在一个碰过这些路径的 BASE 提交里）只用来**解释**
   一次拒绝：`squash message matches but the branch content is not on $BASE`。
   理由：`leftover-fix` 证明消息可以为真而内容没落（§1.1）。

生成文件 `runs/INDEX.md` 从内容比对里排除：`scripts/build_run_index.py` 每次运行都会
重写它，任何分支都不可能在 BASE 前进后仍拥有它的字节。**只有**这类改动的分支
拿不到内容证据 → 保留（失败方向是「少删」，不是「多删」）。

### 2.2 参数与 `?d`

- `--dry-run` 显式接受；未知参数（含 `--older-than-days`）→ `unknown argument: …` + usage + exit 2。
- `--older-than=N` 校验非负整数；`--older-than N`（分开写）仍按原样拒绝。
- 只有 `OLDER_THAN` 非空时才打印 `touched within Nd`；测试断言输出里没有 `?d`。

### 2.3 dry-run 透明度

每个 SKIP 现在是**全部 veto 的清单**，而不是一个互斥理由：合并证据、`detached HEAD`、
`branch has no commits of its own`、`branch work not found on <BASE> (N commits ahead)`、
`squash message matches but …`、`dirty (changed …)` / `dirty (evidence …)`、
`another ref points at this commit (…)`、`.ACTIVE-DO-NOT-PRUNE`、`locked worktree`、
`touched within Nd`、`no remote copy of N of its commit(s)`。
无法解析 worktree 的 top level 或 HEAD 时打印 SKIP 行并计数，不再静默改计数；
`--apply` 删除失败打印 `FAILED` 并计入 `failed=`。头部增加 `script=<path>`，
让「哪份副本在跑」可见。

### 2.4 安全闸（没有为腾磁盘放宽）

移除仍需同时满足：不是主 checkout / 不是当前 worktree；在分支上（**detached HEAD
一律保留**，没有 ref 会保住它的提交）；`git status` 无改动；`runs/ experiments/ devlocal/`
下没有未归档的 ignored 证据；没有 `.ACTIVE-DO-NOT-PRUNE`；不是 locked；
**没有另一个本地 ref 指向 HEAD**（archive/candidate 副本）；分支内容已落 BASE；
`--older-than` 满足。

两处必须说清楚的边界：
- 脚本**从不删除任何 branch 或 ref**。所以「另一 ref 指向 HEAD」被当作保护证据保留；
  `red-gates-fix-79943ae4f715` 就因为 `refs/heads/fix/r100-a-real-defects` 仍指向它而被保留。
- 「未推送到远端」这条：内容已落 BASE 的分支，其本地 ref 在删除 worktree 后仍然存在，
  唯一的风险是 working tree 里的 ignored 证据，而它由 dirty/evidence 闸拦着。
  脚本对**未落盘**的分支本来就一律保留，并把 `no remote copy of N of its commit(s)`
  写进理由。

### 2.5 另外两个发现

- **bytecode 造成的假 dirty**：`experiments/**/__pycache__/` 被 `EVIDENCE_PATHS` 扫到，
  单独卡住了 6 个已完成 worktree（pro-stop / after-prepare / leftover-fix /
  light-continue / mlx-gap-census / paper-mainline）。`.pyc` 是生成物、不是证据，
  现在在 evidence 扫描里跳过；真实证据（`runs/**.jsonl`、`experiments/**/*.json`、
  `devlocal/**`）照旧 veto，测试两侧都钉住了。修后 5 个因此可删（leftover-fix 仍被
  内容判据正确保留）。
- **fetch 无上限**：本机复现时 GitHub 不可达，`git fetch origin main` 无限挂起，
  一个本地清理工具看起来像死了。现在 fetch 有 15s 上限（`PRUNE_FETCH_TIMEOUT`），
  超时告警并使用现有 BASE；`--no-fetch` 可完全离线。
- **陈旧副本闸**：运行中的脚本与 `$BASE:scripts/prune-merged-worktrees.sh` 不同 → exit 2，
  除非 `--allow-stale`（只给开发用）。一个用旧判据给出的「可删」答案比没有答案更糟（F6）。

## 3. Part C — 真机 dry-run 与逐条核对

环境：`~/src/EngineTailor`（repo），`origin/main` = 6f1b4243；本机 free 12.18 GiB。
命令（离线复现；PR 合入后不需要 `--allow-stale`）：

```text
$ bash scripts/prune-merged-worktrees.sh --dry-run --no-fetch --allow-stale
repo=…/prune-squash-fix-120a1188a26a base=origin/main apply=0
primary=…/src/EngineTailor self=…/prune-squash-fix-120a1188a26a
script=…/scripts/prune-merged-worktrees.sh
…
candidates=15 skipped=17 stale=0 failed=0 registrations=32
```

全部 32 行（`内容落点` = 独立审计脚本给出的 blob 落点；**不是**脚本自己的输出）：

| worktree | branch | ahead | cherry 非上游 | 内容落点 | 新脚本 | 旧副本 |
|---|---|---|---|---|---|---|
| `EngineTailor` | `fix/probe-exclude-whole-dir` | 2 | 0 | None | SKIP — main checkout | SKIP — branch not merged and not o… |
| `rb532` | `rb532` | 3 | 3 | 181cc8b7a | WOULD REMOVE — merged: content at 181cc8b7aea5 | SKIP — branch not merged and not o… |
| `dlite-verify-shape-grid-20261118` | `task/dlite-verify-shape-grid-20261118` | 3 | 2 | 181cc8b7a | SKIP — another ref points at this commit (refs/worker/dlite-verify-shape… | SKIP — branch not merged and not o… |
| `r100c-dsh` | `agent/red-gates-fix-79943ae4f715-c` | 0 | 0 | None | SKIP — branch has no commits of its own (fresh or never committed), so n… | SKIP — dirty |
| `r97a` | `task/round97-archive-a` | 0 | 0 | None | SKIP — branch has no commits of its own (fresh or never committed), so n… | SKIP — dirty |
| `ab-short-subset-3b51e0c84993` | `agent/ab-short-subset-3b51e0c84993` | 1 | 0 | 64092d2fb | SKIP — dirty (evidence runs/ab-short-subset-20261117/receipts/dryrun-202… | SKIP — branch not merged and not o… |
| `after-prepare-fix-f7e219b7692d` | `agent/after-prepare-fix-f7e219b7692d` | 3 | 3 | c8260a33e | WOULD REMOVE — merged: content at c8260a33e941 | SKIP — branch not merged and not o… |
| `asr-noise-audit-6dd3f8bf322d` | `agent/asr-noise-audit-6dd3f8bf322d` | 1 | 0 | 2871bc6b6 | WOULD REMOVE — merged: patch-id | SKIP — branch not merged and not o… |
| `ci-collection-fix-353be736e904` | `agent/ci-collection-fix-353be736e904` | 6 | 6 | 1b88006ae | SKIP — dirty (evidence runs/test-inventory-20261118/census.json | SKIP — branch not merged and not o… |
| `continue-after-107-097681d3cc71` | `agent/continue-after-107-097681d3cc71` | 1 | 0 | 0a88fa629 | WOULD REMOVE — merged: patch-id | SKIP — branch not merged and not o… |
| `decode-traffic-b77270d21dcb` | `agent/decode-traffic-b77270d21dcb` | 1 | 0 | 10f4bd015 | WOULD REMOVE — merged: patch-id | SKIP — branch not merged and not o… |
| `fusion-sequence-scan-93dc79b11b00` | `agent/fusion-sequence-scan-93dc79b11b00` | 6 | 6 | aa243065e | WOULD REMOVE — merged: content at aa243065e844 | SKIP — branch not merged and not o… |
| `gate-census-6914a28e4481` | `agent/gate-census-6914a28e4481` | 1 | 0 | c67b751ea | SKIP — dirty (evidence runs/gate-census-20261117/evidence/gates-results.… | SKIP — branch not merged and not o… |
| `gate-collection-census-9cbbf9b7e604` | `agent/gate-collection-census-9cbbf9b7e604` | 0 | 0 | None | SKIP — branch has no commits of its own (fresh or never committed), so n… | WOULD REMOVE |
| `host-dispatch-split-c1fa3e8369a9` | `agent/host-dispatch-split-c1fa3e8369a9` | 1 | 0 | 6432f311c | WOULD REMOVE — merged: patch-id | SKIP — branch not merged and not o… |
| `leftover-fix-2eb877ed2996` | `agent/leftover-fix-2eb877ed2996` | 1 | 1 | None | SKIP — squash message matches but the branch content is not on origin/ma… | SKIP — branch not merged and not o… |
| `light-continue-42780d4e573b` | `agent/light-continue-42780d4e573b` | 1 | 0 | 53b6d3fb5 | SKIP — dirty (evidence experiments/round110b-minicpm-calibration-recheck… | SKIP — branch not merged and not o… |
| `m-jump-probe-69853dab89f0` | `agent/m-jump-probe-69853dab89f0` | 7 | 7 | 21b676dc8 | WOULD REMOVE — merged: content at 21b676dc8ff8 | SKIP — branch not merged and not o… |
| `mainline-resume-931b710e62bb` | `agent/mainline-resume-931b710e62bb` | 3 | 3 | d9336a5c1 | WOULD REMOVE — merged: content at d9336a5c1115 | SKIP — branch not merged and not o… |
| `mlx-gap-census-74865716a1cb` | `task/mlx-op-utilization` | 8 | 8 | 29ec6d660 | WOULD REMOVE — merged: content at 29ec6d6607f7 | SKIP — branch not merged and not o… |
| `mlx-utilization-dc10636d138e` | `agent/mlx-utilization-dc10636d138e` | 1 | 1 | None | SKIP — branch work not found on origin/main (1 commit(s) ahead); dirty (… | SKIP — branch not merged and not o… |
| `next-light-step-61ea00cfef6a` | `agent/next-light-step-61ea00cfef6a` | 5 | 5 | 3e5bf6766 | SKIP — dirty (evidence runs/round95-gated-delta-price-20261117/receipt.j… | SKIP — branch not merged and not o… |
| `paper-mainline-55448ed5e0e9` | `agent/paper-mainline-55448ed5e0e9` | 4 | 4 | 6f1b42435 | WOULD REMOVE — merged: content at 6f1b42435cd6 | SKIP — branch not merged and not o… |
| `post-cleanup-4a4d5d7084ab` | `agent/post-cleanup-4a4d5d7084ab` | 2 | 2 | 8b809f7c4 | SKIP — dirty (evidence runs/minicpm5-wf-fp16-cachefit/READING-RULES.md | SKIP — branch not merged and not o… |
| `pro-stop-audit-a9729731bd17` | `agent/pro-stop-audit-a9729731bd17` | 1 | 1 | 23fdf44f0 | WOULD REMOVE — merged: content at 23fdf44f0f1e | SKIP — branch not merged and not o… |
| `pro-usable-audit-f08e404907ae` | `agent/pro-usable-audit-f08e404907ae` | 1 | 0 | 5f2e06abf | SKIP — dirty (evidence experiments/round110-m1pro-usable-audit-20261117/… | SKIP — branch not merged and not o… |
| `red-gates-fix-79943ae4f715` | `agent/red-gates-fix-79943ae4f715` | 2 | 2 | fc7581e67 | SKIP — another ref points at this commit (refs/heads/fix/r100-a-real-def… | SKIP — branch not merged and not o… |
| `selfheal-safely-f5491598e6dd` | `agent/selfheal-safely-f5491598e6dd` | 4 | 4 | 15e53ee07 | SKIP — dirty (evidence runs/dispatch-watchdog-20261118/probes-7d.jsonl | SKIP — branch not merged and not o… |
| `silu-fusion-a6d0ba4a97a9` | `agent/silu-fusion-a6d0ba4a97a9` | 5 | 5 | fb1100599 | WOULD REMOVE — merged: content at fb1100599dd7 | SKIP — branch not merged and not o… |
| `tts-admission-gap-2a299b18a2ba` | `agent/tts-admission-gap-2a299b18a2ba` | 1 | 1 | 9b7b64780 | WOULD REMOVE — merged: content at 9b7b647803cf | SKIP — branch not merged and not o… |
| `watchdog-lesson-6de739af041b` | `agent/watchdog-lesson-6de739af041b` | 1 | 0 | 1caa46808 | WOULD REMOVE — merged: patch-id | SKIP — branch not merged and not o… |

（表中省略当前 worktree `prune-squash-fix-120a1188a26a`：它由结构性闸跳过；32 = 15 + 17 的分母仍包含它。旧副本列是同一主机上那份未跟踪 round-58 脚本的输出。）

逐条核对结论：
- **15/15 个 WOULD REMOVE 都有独立的内容证据**：`git cherry` 全空，或改动路径在某个
  BASE 提交上 blob 逐字相同。没有一条只靠提交消息。
- **17/17 个 SKIP 都被独立状态支持**：8 个 merged-but-dirty（未归档 evidence）、
  2 个有另一 ref（`dlite-verify-shape-grid` 的 `refs/worker/…`、`red-gates-fix` 的
  `fix/r100-a-real-defects`）、3 个没有 own commits（`r100c-dsh`/`r97a`/`gate-collection`）、
  2 个未合并（`leftover-fix` 内容不一致、`mlx-utilization-dc10636d138e` 根本没落）、
  2 个结构性（主 checkout、当前 worktree）。
- **「必须有一个不该删的被正确 skip」**：`leftover-fix-2eb877ed2996` 是最强的一条——
  旧的消息判据会 `WOULD REMOVE`，新判据因 `docs/CI.md` 内容不一致而 SKIP；
  `mlx-utilization-dc10636d138e`（有独立 VERIFICATION.md，未落 main）也被正确保留；
  另外 `dlite-verify-shape-grid`、`red-gates-fix` 因 candidate/archive ref 保留。
- **用户点名的 6 个**：silu-fusion、tts-admission-gap、pro-stop-audit 可删；
  pro-usable-audit 与 selfheal-safely 因**未归档 evidence** 保留；
  red-gates-fix 因**另一 ref 指向 HEAD** 保留。六个都已确认合并，但其中三个按
  用户自己的安全闸不能删——这不是误判，是规则在起作用。

### 磁盘账（R9）

`du -sk` 对 15 个候选求和 **864,956 KiB = 0.825 GiB**（每个约 52–67 MiB；
实际可用空间可能因文件系统延迟回收略低）。对照：

```text
$ python3 -m enginetailor.tools.measure_guard preflight --repo . --disk-path . --no-process-scan
disk_free_gib 12.18
named_total_gib 4.52 (known cache roots, 1220 files)
worktrees.count 32
swap_used_mib 723
```

所以「磁盘反复降到 11 GiB」不能靠 prune worktree 解决：全部 32 个 worktree 加起来的
可删部分不到 1 GiB，已知缓存 4.52 GiB 才是同一量级里更大的头。**建议顺序：先按
§9.4 看缓存（`--cache-sweep` 是可选的慢扫描），再清 worktree。** 本轮没有移动任何缓存。

## 4. 测试

- 系统 python：`python3 -m unittest tests.test_prune_worktrees` → **21 tests OK**。
- venv pytest：`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python -m pytest -q
  tests/test_prune_merged_worktrees.py tests/test_prune_worktrees.py` → **39 passed**。
- **阳性对照（对 round-120 脚本）**：`PRUNE_SCRIPT=/tmp/prune-r120.sh` 跑同一组测试。
  新增的行为/契约测试对旧脚本是红的，说明它们钉的是本轮改动而不是空转：

```text
$ PRUNE_SCRIPT=/tmp/prune-r120.sh python -m pytest -q tests/test_prune_merged_worktrees.py tests/test_prune_worktrees.py
FAILED tests/test_prune_merged_worktrees.py::test_message_match_is_refuted_when_a_hunk_did_not_land
FAILED tests/test_prune_merged_worktrees.py::test_squash_verdict_names_its_evidence
FAILED tests/test_prune_merged_worktrees.py::test_modified_only_branch_survives_later_drift
FAILED tests/test_prune_worktrees.py::PruneWorktreeTests::test_a_message_match_is_refused_when_the_content_did_not_land
FAILED tests/test_prune_worktrees.py::PruneWorktreeTests::test_content_evidence_survives_main_moving_on_after_the_squash
FAILED tests/test_prune_worktrees.py::PruneWorktreeTests::test_unknown_option_is_rejected_instead_of_silently_ignored
FAILED tests/test_prune_worktrees.py::PruneWorktreeTests::test_a_stale_copy_refuses_to_answer_and_allow_stale_overrides
FAILED tests/test_prune_worktrees.py::PruneWorktreeTests::test_bytecode_under_an_evidence_root_does_not_block
FAILED tests/test_prune_worktrees.py::PruneWorktreeTests::test_real_evidence_under_an_evidence_root_still_blocks
FAILED tests/test_prune_worktrees.py::PruneWorktreeTests::test_another_ref_holding_head_blocks_removal
FAILED tests/test_prune_worktrees.py::PruneWorktreeTests::test_a_detached_worktree_with_commits_is_refused
FAILED tests/test_prune_worktrees.py::PruneWorktreeTests::test_a_dirty_worktree_without_commits_of_its_own_is_refused
FAILED tests/test_prune_worktrees.py::PruneWorktreeTests::test_a_hanging_fetch_is_bounded_and_verdicts_still_print
FAILED tests/test_prune_worktrees.py::PruneWorktreeTests::test_a_clean_merged_worktree_is_still_removed
14 failed, 25 passed in 29.65s

$ PRUNE_SCRIPT=/tmp/prune-r120.sh python3 -m unittest tests.test_prune_worktrees
Ran 21 tests ... FAILED (failures=11)
```

  其中 `test_a_clean_merged_worktree_is_still_removed` / `test_squash_verdict_names_its_evidence`
  输的是**证据标签**（旧的 `squash` vs 新的 `merged: content at`）；其余 12 条是行为/契约：
  消息假阳性会删未合并内容、bytecode 假 dirty、陈旧副本不拒绝、未知参数被吞、
  另一 ref 不保护、detached 被提议删除、fetch 无上限、evidence 的理由不点名。
- 新增测试覆盖：内容判据在 BASE 继续漂移后仍成立；消息命中但内容未落 → SKIP
  （pytest 与 unittest 各一条）；`experiments/**/__pycache__` 不阻断而真实 evidence 阻断；
  未知参数 exit 2；`--dry-run`/`--no-fetch` 接受；陈旧副本 exit 2 且 `--allow-stale` 可覆盖；
  另一 ref 指向 HEAD → SKIP；detached HEAD 有提交 → SKIP；fetch 挂起有上限并继续出结论。

## 5. 未完成 / 限制（如实写）

- **没有运行 `--apply`**：#537 要求的是「会删几个、释放多少 GB」的 dry-run 报告；
  且 8 个已合并 worktree 里有未归档证据，按规则必须保留。删除由 owner 执行。
- **主 checkout 的未跟踪旧副本没有动**。PR 合入后要让它生效，先移走旧文件
  （否则 `git checkout main` 会被它挡住），再取回 main 上的版本；这不切换当前分支：

  ```bash
  cd ~/src/EngineTailor
  git fetch origin
  mv scripts/prune-merged-worktrees.sh /tmp/prune-round58-untracked.sh
  git show origin/main:scripts/prune-merged-worktrees.sh > scripts/prune-merged-worktrees.sh
  bash scripts/prune-merged-worktrees.sh --dry-run    # 核对 15 个候选后再 --apply
  ```

- 主 checkout 本身停在 `fix/probe-exclude-whole-dir`（比 origin/main 落后 160 个提交）；
  这是它为什么一直在跑旧文件的原因，但不属于本轮脚本改动，未处理。
- 未测试的路径：worktree 目录存在但 `git rev-parse --show-toplevel` 失败
  （代码会打印 SKIP，没有构造对应 fixture）；`--allow-stale` 在新于 BASE 的本地副本上的
  行为（同样拒绝，设计如此）。
- `python -m enginetailor.smoke`（venv）在本机停在 `rmsnorm/compiled`：Inductor 的
  C++ 链接失败（`MacOSX27.0.sdk` 的 `.tbd` 报 `unknown architecture` /
  `tapi error: malformed file`）。用 `origin/main` 的独立 worktree、同一 venv 跑同一命令，
  **同样失败在同一 stage**，所以这是主机 toolchain 的既有问题，不是本改动
  （本改动只触及 bash 与测试）。`python3 -m unittest tests.test_measure_guard`
  100 tests OK。
- 设备：0；Metal 锁：未占用；模型/权重：未加载。

## 6. 改动文件

- `scripts/prune-merged-worktrees.sh`：内容级判据、消息降级为解释、陈旧副本闸、
  逐条 SKIP 理由、bytecode 排除、detached/locked/另一 ref 闸、参数校验、有界 fetch、
  `FAILED` 记账、`script=` 头。
- `tests/test_prune_merged_worktrees.py`、`tests/test_prune_worktrees.py`：更新旧断言、
  新增上述回归；`PRUNE_SCRIPT` 支持阳性对照。
- `runs/round121-prune-squash-20261118/`：本 META/RESULT；`runs/INDEX.md`（重新生成）。
- `EXPERIENCE.md`：一行结论。
- `runs/INDEX.md`：由 `scripts/build_run_index.py` 重新生成。注意 HEAD 上的表头原本就与
  行数差 1（418 vs 419 行），重生成后是 420（本轮 +1、旧账 +1）；行集合只新增本条。
