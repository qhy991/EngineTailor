---
slug: round133-disk-audit-20261119
issue: 576
round: 133
kind: 磁盘占用盘点（本 lane 的 runs/ 本地副本与可回收占用；零设备）
device_runs: 0
base: 6e5cc67a
branch: agent/disk-audit-31bee4745965
verdict: DONE（安全回收 1.45 GiB；余下 1.4 GiB 不可达 git 对象 / 2.4 GiB worktree 需 owner 决定）
summary: 本 lane 的 runs/ raw 只有 28 MiB（12 个已归档 run 的 evidence 残留，RESULT+META 都在 origin/main），真正占盘的是 .git 3.0G：删掉一次 fsck 的派生副本 .git/lost-found（1.4G，182 个 blob 的对象全在）与 22.4M garbage 后 .git 1.5G，free disk 34→35 GiB（本次回收 ≈1.45 GiB）；余下 1.45 GiB loose objects（687 个不可达 blob=1.60 GiB 内容、174 个不可达 commit、521 tree）与 45 个 linked worktree（2.4G）不删——前者 git gc 会一并丢不可达 commit，后者含本工单目录且脚本把在跑 lane 报成 clean+merged；别人的 ef3/lfm3bench/beat-mlx/.codex 一律未动。已记：下一轮起设备测量前 df -h ~，<15 GiB 先清本 lane（measure_guard 的 DEFAULT_MIN_DISK_GIB=15.0 已是同一道门）。
date: 2026-11-19
---

# RESULT — 第 133 轮：磁盘占用盘点（本 lane 的 `runs/` 本地副本）

- Issue: [#576](https://github.com/qhy991/EngineTailor-internal/issues/576)
- 日期: 2026-11-19
- `device_runs: 0`：未取 Metal/CUDA 锁、未加载模型、未改 oracle 或任何判据。
- 分支: `agent/disk-audit-31bee4745965`（base `6e5cc67a` = origin/main）。

## 0. 结论

1. **本 lane 的 `runs/<slug>/` raw 不是磁盘大头**：主 checkout 的 `runs/` 从 **35 MiB → 7.0 MiB**。
   删的是 12 个已归档 run 的 `evidence/` 残留（470 个文件、≈28 MiB），
   每个目录的 `RESULT.md` + `META.md` 都已确认在 `origin/main` 上。
2. **大头是 `.git`（3.0 GiB）**，其中 **1.4 GiB 是一次 `git fsck --lost-found` 的派生副本**
   （`.git/lost-found`，182 个文件），以及 22.4 MiB 的 9 天前 garbage 临时对象。
   删这两项后 `.git` **3.0 → 1.5 GiB**，free disk **34 → 35 GiB**（本次回收 **≈1.45 GiB**）。
   `lost-found` 删前逐文件验证：182/182 的 blob 仍以对象形式存在（`git cat-file -e` 0 missing），
   副本可随时用 `git fsck --lost-found` 重新生成，**零信息损失**。
3. **还剩两块没删，需 owner 一句话决定**（不是本单能自行授权的删除）：
   - **1.45 GiB loose objects**：687 个不可达 blob（内容共 1.60 GiB，含 2×349 MB 的
     `L00.npy…` tar 与约 15×33 MB 的 npy 数组）、174 个不可达 commit（2026-10-17..11-19 的
     amend/index churn）、521 个 tree。`git gc --prune=now` 能再回收 ≈1.4 GiB，但会**一并删掉
     这些 commit**；它们不是"可再生"，所以本轮不跑。
   - **45 个 linked worktree，共 2.4 GiB**：都是 ticket 目录。`prune-merged-worktrees.sh --dry-run`
     报 `candidates=3 / skipped=45`，且 3 个候选里**有一个是本工单自己的目录**
     （刚建、clean、HEAD=base）——正是第 58/61 轮记录的"clean+merged ≠ 做完了"。不自动 apply。
4. **别人的目录一律未动**：`ef3-clean-dfca5fbd` 19G（ane-weave 在跑）、`lfm3bench` 15G、
   `beat-mlx`、`~/.codex`。owner 已删的 `~/.cache/apxinf/ane` 14G 不在本 lane。
5. **下一轮起的规则已落盘**（见 §4）：设备测量前 `df -h ~`，**<15 GiB 先清本 lane**；
   工具侧 `measure_guard preflight` 的 `DEFAULT_MIN_DISK_GIB = 15.0` 已经是同一道门。

## 1. 盘点（处理前后）

| 组件 | 处理前 | 处理后 | 说明 |
|---|---:|---:|---|
| 主 checkout `runs/` | 35 MiB | **7.0 MiB** | 12 个已归档 run 的 evidence 残留（470 files，≈28 MiB） |
| `.git` | 3.0 GiB | **1.5 GiB** | `lost-found` 1.4G + garbage 22.4M |
| `.git/objects`（loose） | 1.45 GiB | 1.45 GiB | **未动**：不可达对象，见 §3.1 |
| `.git/objects/pack` | 76.9 MiB | 76.9 MiB | 8 个 pack，未动 |
| linked worktrees（45 个） | 2.4 GiB | 2.4 GiB | **未动**：ticket 目录，见 §3.2 |
| 主 checkout tracked tree | ≈60 MiB | ≈60 MiB | source 本身 |
| **本 lane 总计** | **5.4 GiB** | **4.0 GiB** | |
| 主机 free disk | 34 GiB / 93% | 35 GiB / 92% | 本次回收 ≈1.45 GiB |

> 口径：`du -sk .git` = 1,625,112 KiB；`git count-objects -vH` loose `1.45 GiB` + pack `76.86 MiB`；
> `runs` = 7,212 KiB。worktree 数取自 `git worktree list`（45 个 linked + 主 checkout）。

## 2. 删了什么（逐项依据）

### 2.1 `runs/<slug>/` 的 gitignored evidence（12 个目录 / 470 files / ≈28 MiB）

全部是 #463 归档 worktree 时留下的 `evidence/` 副本；每个目录本地**只有** `evidence/`
（没有未提交的 `RESULT.md`/`META.md`），且 `RESULT.md` + `META.md` 都在 `origin/main`：

| run | files | size | `RESULT.md`+`META.md` on origin/main |
|---|---:|---:|---|
| `qwen-image21-round31-demo-path-20261110` | 80 | 25 M | ✅ |
| `multi-sa-leg1-baseline` | 308 | 2.2 M | ✅ |
| `clef-w1-extend-7168-20261111` | 18 | 172 K | ✅ |
| `ane-layer-mlp-scoring` | 10 | 148 K | ✅ |
| `qwen-image21-round19-prefetch-small-window-20261108-alt-harness` | 9 | 72 K | ✅ |
| `qwen-image21-round35-1328-20261110` | 9 | 68 K | ✅ |
| `bounded-direction-pick-0bbcf6da60e4` | 8 | 64 K | ✅ |
| `qwen-image21-round23-text-kv-cache-20261108` | 8 | 56 K | ✅ |
| `qwen-image21-round21-headroom-20261108-leftovers` | 5 | 44 K | ✅ |
| `qwen-image21-round23-text-kv-cache-20261108-d09fd07a41b2` | 5 | 44 K | ✅ |
| `op-atlas-20261107-scripts` | 5 | 60 K | ✅ |
| `clef-w1-e2e-20261111-parity-probe` | 5 | 24 K | ✅ |

删除前核实：`git ls-tree -r origin/main -- <dir>` 对 12/12 都列出 `RESULT.md` + `META.md`；
`lsof +D runs` 无打开文件。**范围只限主 checkout**；45 个 ticket worktree 里的 `runs/`
是 tracked 副本（各 8–10 MiB），删它们等于动 ticket 目录，本轮不做。

### 2.2 `.git/lost-found` = 1.4 GiB

`git fsck --lost-found` 于 2026-11-18 01:04 生成的派生副本（182 个 dangling blob 的**解压内容**）。
删前验证：`find .git/lost-found/other -type f` 的 182 个 basename 逐个 `git cat-file -e`，
**182/182 仍在对象库中**（0 missing）→ 删副本不丢内容，需要时重跑 `git fsck --lost-found` 即可再生。

### 2.3 `.git/objects/eb/tmp_obj_WejxXo` = 22.4 MiB

2026-11-10 的临时对象文件；`git count-objects -vH` 把它报为 `garbage: 22.40 MiB`。
删除后 `garbage: 0 bytes`。

## 3. 没删什么（需 owner 决定 / 别人的目录）

### 3.1 1.45 GiB loose objects（不可达）

`git fsck --unreachable --no-reflogs`：**687 blob（内容 1.60 GiB）/ 174 commit / 521 tree**。
其中最大的是两个 349 MB 的 `L00.npy…` tar（`<u2`，shape 2032×2048）与约 15 个 33 MB 的
npy 数组（`<f8`/`<u2`，2029×2048）——**没有任何 ref 或 tree 引用它们**（`rev-list --all --objects`
零命中；对应 174 个不可达 commit 的树里也没有 `.npy`），但也没有记录说明它们是什么，
所以不满足 owner 的"可再生"标准。

- 可选回收：`git gc --prune=now`（预计 ≈1.4 GiB），代价是**同时删除 174 个不可达 commit**
  （最早的到 2026-10-17），其中可能有未合并的 agent 半成品。**需要 owner 明确点头才跑。**
- 本轮**没有**跑 `git gc` / `git prune`，也没有动任何 ref。

### 3.2 45 个 linked worktree = 2.4 GiB

`bash scripts/prune-merged-worktrees.sh --dry-run --no-fetch`（在主 checkout 跑）：
`candidates=3 skipped=45`。3 个候选：

1. `/private/tmp/maincheck`（76 MiB，detached HEAD `c634fef4`）；
2. **`/Users/haiyan-mini/src/EngineTailor/disk-audit-31bee4745965` —— 本工单自己的目录**
   （刚建、clean、HEAD=base，于是被判定 "clean+merged"）；
3. `gate-collection-census-9cbbf9b7e604`（54 MiB）。

第 2 条正是第 58/61 轮写下的"`--apply` 永远不该自动化"的形状；而且这次 dry-run 用的是
主 checkout 旧分支上的脚本副本（主 checkout HEAD `6fc18eaa`，不是 `origin/main`），
答案不能当删除授权。**不 apply，也不删任何 ticket 目录。**

### 3.3 别人的 / 别的 lane

`ef3-clean-dfca5fbd` 19G、`lfm3bench` 15G、`beat-mlx`（未推送分支）、`~/.codex`（会话历史）
一律未动；`~/.cache/apxinf` 当前只有 17M（owner 删掉的 14G 不在本 lane）。

## 4. 下一轮起的规则（owner #576 第 2 条）

- **跑设备测量前先 `df -h ~`；低于 15 GiB 先清本 lane**（`runs/` raw → archived evidence →
  可再生的 `.git` 派生副本），再决定是否起跑。
- 工具侧已有同一道门：`python3 -m enginetailor.tools.measure_guard preflight ...` 的
  `DEFAULT_MIN_DISK_GIB = 15.0`，低于它直接 failure；本轮**不改阈值、不改代码**。
- 本条已写进 `EXPERIENCE.md` 的本轮条目，下一轮的 agent/orchestrator 会读到。

## 5. 验证与复现

```text
# 删前：12 个 runs/ 目录的结论都在 main
$ git ls-tree -r --name-only origin/main -- runs/<dir>     # 12/12 有 RESULT.md + META.md

# 删前：lost-found 的 182 个 blob 都还在对象库
$ for n in $(basename .git/lost-found/other/*); do git cat-file -e "$n" || echo MISSING; done
$ # → 0 MISSING

# 删后
$ git count-objects -vH        # garbage: 0, loose 1.45 GiB, pack 76.86 MiB
$ git status --short           # clean
$ du -sk .git runs             # 1,625,112 / 7,212 KiB

# 本轮未跑（需 owner 决定）
$ # git gc --prune=now        # 会再回收 ≈1.4 GiB，同时删除 174 个不可达 commit
```

`runs/INDEX.md` 由 `scripts/build_run_index.py` 重新生成；`python3 scripts/build_run_index.py --check`
与 `python3 -m unittest tests.test_experiment_records_untracked` 在本提交上通过。
