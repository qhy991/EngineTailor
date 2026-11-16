---
slug: worktree-audit-round95-20261117
title: 第 95 轮 worktree 只读审计 — 29 个判决
verdict: AUDIT
summary: 29 个非空 worktree：17 个可删、11 个先归档、1 个保留；可删除部分约 0.84 GiB，未归档数据约 26 MB。
date: 2026-11-17
issue: 457
base: 81243480
---

# RESULT — 第 95 轮 worktree 只读审计（#457）

审计时刻：2026-11-17 04:30 CST。本轮**没有删除任何 worktree、没有改任何分支、没有 rebase**；
只读命令与 `du`/`ps`，唯一写入是本报告。

## 0. 结论先行

本轮审计 29 个非空、非主 checkout 的 worktree（不含本审计自己新建的
`worktree-audit-ab0ec11cc92a`），总占用 **1.36 GiB**。

| 判定 | 数量 | 含义 |
|---|---:|---|
| **ARCHIVED-OK** | **17** | 分支已合并/内容已归档，可删；其中 4 个需 `--force`（3 个 dirty 已确认被 main 取代，1 个是过期保留标记） |
| **NEEDS-ARCHIVE** | **11** | 有未归档的 run/实验数据或未提交改动，先归档（合计约 26 MB）再删 |
| **HOLD（保留）** | **1** | `bounded-direction-35-…`：任务 #282 仍 OPEN，round35 交接 note；runner 已死、无进程 |

按本清单删完 17 个可释放约 **0.84 GiB**；11 个归档后全部删除，再释放约 **0.47 GiB**（合计约 1.31 GiB）。

> 2026-11-17 04:50 更新：纳入 PR #458 的独立复核（同一批 29 个，25/29 行一致）后改判三行：
> `op-atlas-slice` OK→NEEDS、`bounded-direction-35` NEEDS→HOLD、`r61-worktree-warn` HOLD→OK。
> 总数仍为 17/11/1，但组成不同；复核的逐条证据见 §7。

## 1. 29 行判决表

`合并` 一列：`PR #N` 表示该分支的 PR 已 MERGED（squash 合并，分支本身通常不是
`origin/main` 的祖先）；`祖先` 表示 HEAD 已是 `origin/main` 祖先；`未合并` 表示没有已合并 PR。
`归档` 一列按用户要求看**任务 slug 的 `runs/<slug>/`**（在 `origin/main` 上），不是分支名。

| # | worktree | lane / 任务 | 合并 | dirty（`git status`） | 归档（origin/main） | 判定 |
|---:|---|---|---|---|---|---|
| 1 | `/tmp/r442/wt` | Jev M4 第 90 轮 656 ms 分解（#442） | PR #443 | — | `runs/jev-overlap-floor-20261116` | OK |
| 2 | `/tmp/r88/ctl` | qwen-image21 tolerance 控制臂（#170 同分支） | #170 分支祖先 | — | #170 的 `experiments/qwen-image21-tolerance-20261105` | OK |
| 3 | `/tmp/r88/wt` | qwen-image21 tolerance quality（#170） | PR #170 | — | 同上（#170 已入 main） | OK |
| 4 | `/tmp/r91/wt` | Jev M4 第 91 轮 ANE solo（#442） | PR #444 | — | `runs/jev-ane-solo-internal-20261116` | OK |
| 5 | `/tmp/r93/wt` | 第 93 轮 #114 27B 判决 | PR #452 | — | 无 run（只改 `BACKLOG.md`） | OK |
| 6 | `~/r61-worktree-warn` | 第 84 轮 queue substrate（#105 PR-B） | PR #434 | `.ACTIVE-DO-NOT-PRUNE`（#376 已 CLOSED；目录已被 #434 复用，标记过期） | `runs/queue-substrate-main-20261116` | OK |
| 7 | `ane-layer-mlp-scoring-f5d9cd06095b` | ANE MLP scoring（STOP，ticket `f5d9cd06…`） | 祖先 | `runs/ane-layer-mlp-scoring/`（156 K，未跟踪） | — | **NEEDS** |
| 8 | `ane-opus-5-5` | #236/#240 ANE MLP 列切分 | PR #240 | 1 个 54 K 编译产物 `semantic_probe` | #240 的 `experiments/qwen-image21-ane-mlp-split-20261108` | OK |
| 9 | `bigmodel-feasibility-de4562f97c4c` | 第 93 轮 27B BF16 纸面判死（#449） | PR #450 CLOSED（重复） | — | #451 的 `runs/qwen38-27b-16gb-paper-verdict-20261116`（更完整） | OK |
| 10 | `bounded-direction-35-646d69990b74` | qwen-image21 round35 1328² text-KV（#282） | 祖先 | `ROUND35-IN-PROGRESS.md` + `experiments/` 5 文件 38 K + `runs/` 草案 8 K；**#282 OPEN** | — | **HOLD** |
| 11 | `bounded-direction-pick-0bbcf6da60e4` | round35 1328² 兄弟线 | 祖先 | 同 #10（逐字节相同）的 `experiments/` + `runs/META.md`；#10 保留，数据仍在 | — | **NEEDS** |
| 12 | `clean-window-1d576dce708f` | 第 91 轮 clean window / Jev C3（#445） | PR #446 | — | `runs/round91-clean-window-20261116` | OK |
| 13 | `keep-continuation-d1863d2d688d` | qwen-image21 round31 demo path（未完成） | 祖先 | 76 文件 / 25 MB（含 `suite.log`；RESULT 各节“待填”）+ `runs/META.md` | — | **NEEDS** |
| 14 | `light-measure-297f80712336` | 第 94 轮 forced-fused SDPA（#455） | PR #456 | — | `runs/round94-sdpa-fused-20261117` | OK |
| 15 | `light-paper-task-a8eeb56f2133` | 第 93 轮 SDPA 派发 + 探针（#453） | PR #454 | — | `runs/round93-sdpa-dispatch-20261117` | OK |
| 16 | `manifest-gap-8a789a2f9c97` | #435 base 清单归位 | PR #437 | — | 无 run（清单修复） | OK |
| 17 | `measure-friction-43db746b4ef4` | #357 measurement guard | PR #359 | staged 旧版 `measure_guard.py`（403 行；main 已是更新版） | #359 已入 main | OK |
| 18 | `next-bounded-direction-607cd33bae3b` | round23 text-KV B+（#239） | 祖先（#235） | `runs/` round23 RESULT 8 K + `experiments/` 6 文件 33 K | —（main 只有 round22） | **NEEDS** |
| 19 | `next-bounded-direction-d09fd07a41b2` | round23 B+ 另一 variant | 祖先（#235） | `experiments/` 4 文件 32 K（与 #18 互补，不是副本） | — | **NEEDS** |
| 20 | `op-atlas-slice-4fa8447ce20e` | #211/#205 operator atlas | 祖先（#206） | 2 个脚本 878 行；与 main 的 904 行 `atlas_probe.py` 仅 34 行共享、598 行独有，关系判不出 | `experiments/op-atlas-20261107`（#206） | **NEEDS** |
| 21 | `paper-round-34ca06145b45` | 第 92 轮 C3 账本（#447） | PR #448 | — | `runs/round92-c3-ledger-20261116` | OK |
| 22 | `pick-next-lever-c409823307af` | Clef W1 extend 7168（#297/#299） | 祖先（#299） | `runs/clef-w1-extend-7168/` 4 K + `devlocal/` 16 文件 164 K（被忽略） | —（main 是 8352 组） | **NEEDS** |
| 23 | `post-w1-direction-15763b1a2275` | Clef W1 e2e parity probe | 祖先（#299） | `experiments/clef-w1-e2e-20261111/` 4 文件 10 K（中途放弃） | — | **NEEDS** |
| 24 | `prefetch-small-window-784f919f2af8` | round19 prefetch 小窗口（#222） | 未合并（无 PR） | `run_round19.py` 1 行 `ppm.unlink` 修复（main 没有） | `runs/qwen-image21-round19-prefetch-small-window-20261108` | **NEEDS** |
| 25 | `profile-encode-reuse-35b9ecf2fc62` | round21 headroom（#228） | 祖先（#224） | `hit_rate.json` + `hitrate_analysis.py`（11 K，main 没有） | `runs/qwen-image21-round21-headroom-20261108` | **NEEDS** |
| 26 | `qwen-dlite-baseline-c7bd1c5fd2cf` | Multi-SA leg1 baseline（#209） | 未合并（2 commits，无 PR） | `runs/multi-sa-leg1-baseline/` 420 K 未跟踪 | — | **NEEDS** |
| 27 | `rebaseline-attribution-f2619d312d6b` | round18 baseline 归因（#220） | 祖先（#219） | `protocol.json` 旧草案 + 未跟踪 run 草案（main 已是最终版） | `runs/qwen-image21-round18-baseline-attribution-20261107` | OK |
| 28 | `resume-round-1c3acd8359a3` | #431 recipe gate vis009 | PR #433 | — | `runs/recipe-gate-vis009-20261116` | OK |
| 29 | `schedule-gap-8724523517bf` | #442 round90 audit fix | 未合并（分支） | — | `runs/jev-overlap-floor-20261116`（RESULT 与 main 同哈希） | OK |

## 2. 可立即删（17）

干净、可直接 `git worktree remove`：

```bash
cd ~/src/EngineTailor
git worktree remove /private/tmp/r442/wt
git worktree remove /private/tmp/r88/ctl
git worktree remove /private/tmp/r88/wt
git worktree remove /private/tmp/r91/wt
git worktree remove /private/tmp/r93/wt
git worktree remove ~/src/EngineTailor/bigmodel-feasibility-de4562f97c4c
git worktree remove ~/src/EngineTailor/clean-window-1d576dce708f
git worktree remove ~/src/EngineTailor/light-measure-297f80712336
git worktree remove ~/src/EngineTailor/light-paper-task-a8eeb56f2133
git worktree remove ~/src/EngineTailor/manifest-gap-8a789a2f9c97
git worktree remove ~/src/EngineTailor/paper-round-34ca06145b45
git worktree remove ~/src/EngineTailor/resume-round-1c3acd8359a3
git worktree remove ~/src/EngineTailor/schedule-gap-8724523517bf
```

dirty 内容已逐个确认被 main 取代，可 `--force`：

```bash
git worktree remove --force ~/src/EngineTailor/ane-opus-5-5
git worktree remove --force ~/src/EngineTailor/measure-friction-43db746b4ef4
git worktree remove --force ~/src/EngineTailor/rebaseline-attribution-f2619d312d6b
git worktree remove --force ~/r61-worktree-warn
```

说明：

- `ane-opus-5-5` 的 dirty 是一个 54 K 的 Mach-O 编译产物（`semantic_probe`）；其源码
  `semantic_probe.m` 和 `build_semantic_probe.sh` 都在 main 上，可重建。
- `measure-friction` 的 staged 403 行是 #359 合并前的旧版；main 的 `measure_guard.py`
  已包含后续 #360/第 61 轮修订。独立复核确认：本地是 `cache_total_gib`（4 处），main
  已改名为 `named_total_gib`（6 处）并区分 named/swept，按名字 grep 会假阴性。
- `rebaseline` 的 `protocol.json` 旧草案已被 #219 的版本取代；独立复核确认 main 的
  `baseline_pin` 是同一个 pin（同日期/#220/apxinf `6c6407ed`/mlx 0.32.3/L0-L1），本地
  只多 `inventory_check` 与 `enginetailor` 子块两条注记；其 `experiments/` 两个文件
  在 main 上都有。
- `r61-worktree-warn` 的 `.ACTIVE-DO-NOT-PRUNE` 写于 11-14，但 #376 已在 11-14
  CLOSED，且目录现在装的是第 84 轮（`task/round84-queue-substrate`，PR #434 已合）——
  标记文字与目录内容已对不上，属于过期 fixture。仍建议 owner 扫一眼再删。
- `bigmodel` 的 PR #450 被 owner 以“与 #451 重复”关闭；#451 已合并且记录更完整。
- `schedule-gap` 的额外 commit 内容已包含在 main 的 `jev-overlap-floor` RESULT（同 blob 哈希）；
  分支 `open-cake/round90-audit` 会保留。
- 全部删除命令都不删分支；上述分支仍在本地（/tmp 两个除外也无所谓）。

## 3. 先归档再删（11）

只列**未在 main 上**、删了就没了的东西；`runs/<slug>/` 已存在不等于这些数据已归档。

| worktree | 要归档的内容 | 大小 |
|---|---|---:|
| `ane-layer-mlp-scoring-f5d9cd06095b` | `runs/ane-layer-mlp-scoring/`（RESULT + 8 个 evidence + 2 个 scripts + PLAN） | 156 K |
| `bounded-direction-pick-0bbcf6da60e4` | 与 #10（现 HOLD）同一批 round35 数据（`diff -rq` 为空）；#10 保留时数据仍在，但若最终删 #10 需先归档这一份 | 38 K |
| `keep-continuation-d1863d2d688d` | `experiments/qwen-image21-round31-demo-path-20261110/`（76 文件，含 25 MB `suite.log`；RESULT 各节“待填”）；`runs/.../META.md` | 25 MB |
| `next-bounded-direction-607cd33bae3b` | `runs/qwen-image21-round23-text-kv-cache-20261108/`（RESULT）；`experiments/qwen-image21-text-kv-cache-20261108/`（6 文件） | 8 K + 33 K |
| `next-bounded-direction-d09fd07a41b2` | `experiments/qwen-image21-text-kv-cache-20261108/`（4 文件；与上一行不是副本：`run_round23.py`、分析/渲染脚本不同） | 32 K |
| `pick-next-lever-c409823307af` | `runs/clef-w1-extend-7168-20261111/META.md`；`devlocal/clef-w1-extend-7168-20261111/`（16 文件，**被 `.gitignore` 忽略**，清理脚本看不见） | 4 K + 164 K |
| `post-w1-direction-15763b1a2275` | `experiments/clef-w1-e2e-20261111/`（4 文件；`run_probe.log` 只有 35 B，属于中途放弃的 parity 探针） | 10 K |
| `prefetch-small-window-784f919f2af8` | `experiments/qwen-image21-prefetch-small-window-20261108/run_round19.py` 的 1 行 diff（`ppm.unlink`） | 1 行 |
| `profile-encode-reuse-35b9ecf2fc62` | `experiments/qwen-image21-round21-headroom-20261108/{hit_rate.json,hitrate_analysis.py}`（main 只有 runner，没有这两份） | 11 K |
| `qwen-dlite-baseline-c7bd1c5fd2cf` | `runs/multi-sa-leg1-baseline/`（420 K）；源码 diff（55 行变更）已在未合并分支 `agent/qwen-dlite-baseline-c7bd1c5fd2cf` 上，删 worktree 不会丢 | 420 K |
| `op-atlas-slice-4fa8447ce20e` | `experiments/op-atlas-20261107/scripts/{measure_atlas.py,finalize_atlas.py}`（747+131 行；与 main 的 904 行 `atlas_probe.py` 仅 34 行共享，598 行独有；是否被取代判不出） | ~30 K |

其中 4 个是**未完成/中途放弃**的实验（`keep-continuation`、`post-w1`、`prefetch`、
`bounded-direction-pick`），归档时更合理的处置可能是把对应 `RESULT`/`RESUME` 记为
DROPPED 并只留摘要；但“丢掉”应由 owner 明确决定，本轮不猜。`op-atlas` 的 2 个脚本
与 main 的关系判不出，故按“先归档、再决定”处理。

## 4. 保留（1）

`bounded-direction-35-646d69990b74` 是唯一判 HOLD 的。理由不是“有进程”，而是
**任务还挂着**：issue **#282 仍 OPEN**（“第 35 轮：自选下一个 bounded 方向”，最后更新
2026-11-10），worktree 里的 `ROUND35-IN-PROGRESS.md` 是一份交接 note，runner 自
2026-11-10 后已无进程（`ps` 无 `round35`）。它未归档的内容（`experiments/` 5 文件
38 K + `runs/` 草案）正是 #282 的中间证据；在 owner 关闭 #282 或明确恢复/放弃之前，
不应归档后删除，否则会丢掉一个仍开放任务的现场。

`bounded-direction-pick` 有逐字节相同的 round35 数据；只要 #10 保留，pick 的删除
不会丢这份数据（它仍按 NEEDS 列在 §3，因为如果最终要删 #10，需先从任一副本归档）。

## 5. 位置问题：23 个 worktree 在主 checkout 内部

29 个中 **23 个**在 `~/src/EngineTailor/` 下（本审计自己也在内，所以现在主 checkout 的
`git status` 有 25 条未跟踪：23 个旧 worktree + 本审计 + `scripts/prune-merged-worktrees.sh`）。
独立复核补了四条 dry-run 实测（我在 04:45 复跑，数字随本审计 worktree 增加 1）：

| 命令（主 checkout 内，全部 dry-run） | 结果 |
|---|---|
| `git clean -nd` | 只有 `Would remove scripts/prune-merged-worktrees.sh`；**不带 `-ff` 时 Git 跳过嵌套仓库**，日常 clean 安全 |
| `git clean -nffd` | **25 项**（23 个旧 worktree + 本审计 + 该脚本）全部 `Would remove` |
| `git add --dry-run -A` | **24 次** `warning: adding embedded git repository`（23 个旧 worktree + 本审计），会暂存 gitlink |
| `git ls-tree -r origin/main \| grep -c 160000` | **0**——这个风险**从未触发过**，是隐患不是事故 |

另外，`scripts/prune-merged-worktrees.sh` 在 `origin/main` 上是**已跟踪**的；
主 checkout 里显示为未跟踪，只是因为该 checkout 落后 121 个提交、停在 docs 分支。
需要修的是 checkout 的陈旧，不是“工具不在版本控制”。

这是个机制问题，但**不是** `git worktree add` 卡死的直接原因（那是总数阈值）：

- 它污染主 checkout 的 `git status`：23 个目录把真正未跟踪的文件淹掉；
- `git add .` 会把它们当 submodule/gitlink 暂存（有 24 条告警），有误提交风险，
  但 `origin/main` 目前没有 gitlink（0 条），尚未发生；
- AGENTS.md 没有写“worktree 不许建在主 checkout 内”这条规则；这是操作层危害，
  不是违规，也不是数据完整性问题；
- `scripts/build_run_index.py` 用 `git ls-files`，所以这些目录**不会**污染 archive
  索引；`make_base.sh` 走 Git tree，也不会收进去。

建议今后新 worktree 建在主 checkout 外，但**别用 `/tmp`**：复核观测到审计期间
`/private/tmp` 下有 worktree 被系统清理（临时目录不保证存活）。用
`~/EngineTailor-wt/<slug>` 这类同级目录更稳；现有 23 个按本清单删除后问题自然消失，
不需要搬迁。

## 6. 预检缺口（为什么脚本 candidates=0）

`scripts/prune-merged-worktrees.sh` 的判定是 `HEAD` 是否为 `origin/main` 祖先 +
`git status --porcelain` 是否为空。本机这 29 个里能看见三个缺口：

1. **squash 合并（假阴性，偏保守）**：18 个“分支未合并”里，**13 个其实是已合并 PR**
   （#443/#444/#446/#456/#454/#448/#452/#434/#437/#359/#433/#170/#240）。squash
   合并后分支 HEAD 永远不是 `origin/main` 祖先；需要 `gh pr list --head <branch>
   --state merged` 或 patch-equivalence，而不是只看 `merge-base`。
2. **被忽略的 devlocal（假阴性，偏保守）**：`git status --porcelain` 看不见
   `.gitignore:101` 的 `/devlocal/`。`pick-next-lever-…` 有 164 K、16 个文件在
   `devlocal/`；如果某个 worktree 只有 devlocal（没有 `runs/` 未跟踪项），脚本会把它
   当 clean，配合 `--older-than` 就会删掉未归档证据。
3. **刚创建的 worktree（假阳性，会误杀）**：`git worktree add -b <new> origin/main`
   建出的 worktree，HEAD **就是** `origin/main`，于是 `merge-base --is-ancestor`
   为真、工作树干净，脚本直接报 `WOULD REMOVE`——而且这一条**不依赖 `--older-than`**：
   `if { merged || old; } && clean` 里 merged 单独就够。worker 刚开工、还没第一次
   commit 的那一刻，正是它最容易被判“可删”的时刻。这是第 58 轮“clean + merged 和
   done 不可区分”的镜像：**clean + at-base 和 done 也不可区分**。2026-11-14 的
   `EXPERIENCE.md:950` 记录的正是这个形状——一个 worktree 在“分支刚建、零提交、干净”
   时被删掉，`git worktree list` 从 30 掉到 26；这正是本轮 `.ACTIVE-DO-NOT-PRUNE`
   标记诞生的原因，也说明该标记对第 61 轮是有效的、只是现在已经过期。

另外两处实现细节，也让 `--older-than` 这个逃生口在这批数据上等于不存在：

- 旗标只认等号式 `case "$arg" in --older-than=*)`；空格式 `--older-than 1` 会被
  静默忽略（不报错、不生效）。
- `old` 用的是 **worktree 目录自身的 mtime**（`stat -f %m "$path"`），一次 checkout
  就刷新；我实测 `bash scripts/prune-merged-worktrees.sh --older-than=1`，31 条注册
  **全部** `SKIP ... touched within 1d`（`candidates=0 skipped=31`），所以对这批
  worktree 它一个都判不了。

主 checkout 当前在 `docs/old-repo-name-must-stay-empty-2`，比 `origin/main`
**落后 121 个提交**；直接 `ls runs/` 看不到 #443 之后的归档（本轮归档判定全部按
`origin/main` 做的），`scripts/prune-merged-worktrees.sh` 也因此显示为未跟踪（它在
`origin/main` 上其实是跟踪的）。清理前建议先 `git fetch origin` 并让主 checkout 回到
最新 `main`，否则会误以为新归档不存在、工具不在版本控制。

## 7. 独立复核与处置

PR #458 上另有一份独立只读复核（comment `6928744337`，同样 29 个，25/29 行一致，
未开竞争 PR）。我逐条复核后接受三处改判：

| worktree | 原判 | 改判 | 复核证据 |
|---|---|---|---|
| `op-atlas-slice-4fa8447ce20e` | OK | **NEEDS** | 本地 `measure_atlas.py` 747 行 + `finalize_atlas.py` 131 行，与 main 的 904 行 `atlas_probe.py` 只共 34 个非空行、598 行独有；是否被取代判不出，先归档 ~30 K。 |
| `bounded-direction-35-646d69990b74` | NEEDS | **HOLD** | #282 仍 OPEN（2026-11-10 最后更新）；runner 自 11-10 后无进程；`ROUND35-IN-PROGRESS.md` 是交接 note。任务未关，不应归档后删。 |
| `~/r61-worktree-warn` | HOLD | **OK** | #376 已于 2026-11-14 CLOSED；目录现在装的是第 84 轮 `task/round84-queue-substrate`（PR #434 已合），标记文字与目录内容对不上，是过期 fixture。仍建议 owner 扫一眼再删。 |

复核还独立验证了本报告两条 `--force` 建议：`measure-friction` 的 main 版是改名后的
`named_total_gib`（6 处）而非本地 `cache_total_gib`（4 处），`rebaseline` 的 main
`baseline_pin` 是同一个 pin、本地只多两条注记——两处 OK 成立。复核列出的三条改动
重算后总数仍是 17/11/1；其汇总写 16/12/1，说明还有一处未列出的差异，我在 PR 回复里
请其指出，未在无证据时改表。

## 8. 方法与限制

- 逐个执行：`git worktree list --porcelain`、`git rev-parse HEAD`、
  `git merge-base --is-ancestor HEAD origin/main`、`git cherry origin/main HEAD`、
  `git status --porcelain`、`git ls-tree origin/main runs/`、`git cat-file -e`、
  `diff -rq`、`du -sh`、`ps`/`lsof`。
- “已归档”按 `origin/main` 上的 `runs/<task-slug>/{RESULT.md,META.md}` 判断；旧式
  `experiments/<slug>/RESULT.md` 也算（#170、#240、#206）。
- 没有对每个 dirty 文件逐个阅读全文；对 tracked 修改看了 `git diff`，对未跟踪目录看了
  文件列表、大小和是否在 main 上。判“未知”的地方已在表里用 HOLD/NEEDS 标出。
- 审计与复核期间没有活跃 worker 进程；`light-measure` 的最后提交 03:13、PR 03:23
  合并，`bounded-direction-35` 的 runner 自 11-10 后无进程。
- 独立复核（PR #458 comment `6928744337`）只读、未开竞争 PR；其结论已按 §7 处置。
- 没有为了“凑成一致”改表：复核汇总的 16/12/1 与本文 17/11/1 仍差一处未列出的行，
  已请其指出；现有三处改判各有独立证据。
- 本报告不删除、不移动、不改写任何 worktree/branch；删除动作留给 owner。

## 9. 复现命令

```bash
cd ~/src/EngineTailor
git worktree list --porcelain
git fetch origin main
for p in $(git worktree list --porcelain | sed -n 's/^worktree //p'); do
  [ "$p" = "$PWD" ] && continue
  echo "== $p"
  git -C "$p" log -1 --format='%h %cs %s'
  git -C "$p" status --porcelain | head -20
  git -C "$p" status --porcelain --ignored=matching | grep -E '^!! (devlocal|runs|experiments)/' || true
done
# 脚本自身的判据（dry-run；注意 --older-than=1 在本机 31 条注册上全部 SKIP）
bash scripts/prune-merged-worktrees.sh --older-than=1
# 主 checkout 的嵌套 worktree 风险面（dry-run）
git clean -nd
git clean -nffd | wc -l
git add --dry-run -A 2>&1 | grep -c 'embedded git repository'
git ls-tree -r origin/main | grep -c '^160000'
```
