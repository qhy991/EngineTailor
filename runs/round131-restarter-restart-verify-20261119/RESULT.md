---
slug: round131-restarter-restart-verify-20261119
issue: 568
round: 131
kind: 派单通道自愈验证（#567 后的真实重启；零设备）
device_runs: 0
base: 9715878f
branch: agent/restarter-verify-bbb0deff1654
verdict: DONE（两次真实重启后通道都恢复；#567 的游标验证 restart-ok；修复 TMUX 变量名冲突 e97413c2）
summary: #567 的游标判据在真实重启上成立——第一次（部署副本）因脚本的 TMUX 变量覆盖 tmux socket 而 restart-failed（pkill 仍杀 dsh，5 分钟 guard 在 +192s 拉起新 dsh、游标前进、工单恢复），失败被正确记录并重新武装而不是无声成功；修复（TMUX → TMUX_BIN，回归测试旧 FAIL/新 PASS）后第二次在同样最坏环境下 restart-ok（新 pid 48032，游标 +1s，120s 窗口内），工单恢复为 assignment 3。零设备（12GiB < 20GiB）。
date: 2026-11-19
---

# RESULT — 第 131 轮：restarter 修复后的重启通路验证（两次真实重启）

- Issue: [#568](https://github.com/qhy991/EngineTailor-internal/issues/568)
- 日期: 2026-11-19
- `device_runs: 0`：磁盘 16→12GiB（issue 要求 ≥20GiB 才测量）；未取 Metal/CUDA 锁、未加载模型、未改 oracle。
- 分支: `agent/restarter-verify-bbb0deff1654`（含修复提交 `e97413c2`）。

## 0. 结论

1. **#567 的游标判据在真实重启上成立**：失败时记 `restart-failed` 并重新武装（不是无声成功）；
   修好后 `restart-ok`，120s 窗口内游标前进（实测 **+1s**）。
2. **重启后通道两次都恢复**：attempt 1 由宿主 guard 在 **+192s** 恢复；attempt 2 由 restarter
   自己在 **+1s** 恢复。两次都：新 dsh pid、新 tmux session、`dispatch_health.sh = alive`、
   工单恢复（assignment 2 / 3）。
3. **发现并修复一个真缺陷**：脚本把调用 tmux 的变量也叫 `TMUX`，从带 `TMUX` 环境变量的
   tmux 会话启动 restarter 时会覆盖客户端的 socket → `kill-session`/`new-session` 全失败。
   改名 `TMUX_BIN` + 回归测试（旧脚本 FAIL / 新脚本 PASS，restarter suite 14 tests OK）。
4. **失败路径验证了 #567 的 Part C**：`restart-failed` 会重新武装、下个 tick 还能再试，
   没有把「进程还活着/起来了」当成成功。
5. 零设备；生产 `restarter` 循环在两次重启期间正常 skip（`poll_age` 1–6 分钟），没有误杀。

## 1. 重启前的通道状态（23:00–23:15Z）

| 证据 | 值 | 读法 |
|---|---|---|
| #567 merge | `9715878f`，2026-11-18T21:23:29Z | 修复已落地 |
| 部署副本 sha256 | `597a4efc…` = 仓库 `orchestrate/dispatch_restarter.sh` | 部署一致 |
| 生产 restarter 最近 tick | `23:04:28Z rowid=547 poll_age=3m skip`、`23:09:28Z poll_age=1m skip`、`23:14:29Z poll_age=6m skip` | 游标在前进，健康 |
| #568 trigger | 23:00:23Z 产生，游标 23:01:01Z，23:01:30Z routed | 通道本来通 |
| 21:24:25Z 的真实重启（旧副本） | `action=restart`；新 session 日志 `multi-sa-20261119-052425.log`；游标 ≈21:25:06Z（21:28:06Z tick `poll_age=3m` 反推）；21:28:06Z `rowid=546` | 同一组重启命令在生产 restarter 会话里能成功 |
| 磁盘 | 16GiB → 12GiB | <20GiB，本轮不测量 |

## 2. 方法：只注入 stall 门

两次都用 `.restart-verify/` 里的运行器跑**部署副本/仓库脚本**，只把 stall 门注入：

- `HOME=.restart-verify/home`：空 worker 会话沙箱 + 独立 `state`/`actions.log`，
  `projects` 符号链接到真库（只读打开）；
- `DSH_RESTARTER_STALE=0`：让健康通道也能进 `restart` 分支；
- **重启命令（`pkill -INT` / `tmux kill` + `new`）与重启后 120s 的游标验证是脚本原样代码**；
- 运行器在 tmux session 里跑（`TMUX` 被导出），是这次暴露缺陷的关键环境。

dsh 被重启后运行器继续跑（独立 tmux session），写 `VERDICT.txt`/`EVIDENCE.md`，并检测工单是否
恢复；10 分钟没恢复就把结论直接写回 issue。

## 3. Attempt 1（23:15:01Z，部署副本）：`restart-failed`

| 量 | 值 |
|---|---|
| T0 / 重启前游标 | 2026-11-18T23:15:01Z / `"2026-11-18T23:08:12.930Z"` |
| `max(rowid)` / dsh pid | 547 / 97786 |
| restarter 判据行 | `23:15:02Z rowid=547 age=21m poll_age=6m armed=1 action=restart-failed` |
| `restart.err` | `error connecting to /opt/homebrew/bin/tmux (Socket operation on non-socket)` |
| 恢复方式 | 宿主 guard：`2026-11-19 07:18:04 service down; starting`（`/tmp/multi-sa-guard.log`） |
| 新 dsh | pid 44524，tmux `dsh-multi-sa` created 23:18:04Z |
| 游标 | **23:18:13.769Z（T0+192s）** |
| 工单 | assignment 2 created 23:18:18.766Z / started 23:18:19.101Z |
| `dispatch_health.sh` | alive |

**根因**：运行器所在的 tmux pane 导出了 `TMUX=/private/tmp/tmux-501/default,1417,30`；
脚本第 9 行的 `TMUX=${DSH_RESTARTER_TMUX:-/opt/homebrew/bin/tmux}` 是**重新赋值一个已导出的
环境变量**，于是 tmux 客户端把二进制路径当 socket，`kill-session`/`new-session` 失败。`pkill`
仍然杀掉 dsh，所以通道真的断了；脚本因此记 `restart-failed` 并重新武装（正确），恢复靠宿主 guard。

**为什么生产 21:24:25Z 那次能成功**：生产 `restarter` 会话（02:09:18 起）没有导出 `TMUX`，
赋值只是普通 shell 变量，客户端走默认 socket。这个缺陷是**重新安装陷阱**：按文档的
`tmux new-session -d -s restarter '...'` 从 tmux 会话里重建 restarter，就会踩到。

**判据解读**：这次失败正好证明 #567 的 Part C 有效——restarter 没有把「进程起来了」当成功；
如果缺陷不修，`restart-failed` 会 10 分钟后重试，每次杀 dsh 再等 guard，形成通道抖动。

## 4. 修复（提交 `e97413c2`）

- `orchestrate/dispatch_restarter.sh`：调用 tmux 的变量 `TMUX` → `TMUX_BIN`（不覆盖 ambient
  `TMUX`；没有时走默认 socket）。+2 行注释，43 行。
- `docs/DISPATCH-RESTARTER.md` §3：记录安装陷阱与修法。
- `tests/test_dispatch_restarter.py`：新增
  `test_exported_tmux_socket_is_not_overwritten_by_the_script`（sentinel `TMUX` 传给 stub，
  断言它没有被改写）。**对旧脚本 FAIL、新脚本 PASS**；restarter suite **14 tests OK**；
  `bash -n`/`sh -n` 通过。
- **未部署**：`~/.local/bin/dispatch_restarter.sh` 仍是 `597a4efc…` 的旧副本。merge 后需要
  `install -m 0755 orchestrate/dispatch_restarter.sh ~/.local/bin/dispatch_restarter.sh`。

## 5. Attempt 2（23:24:41Z，修复后的仓库脚本，同样 `TMUX` 导出）：`restart-ok`

| 量 | 值 |
|---|---|
| T0 / 重启前游标 | 2026-11-18T23:24:41Z / `"2026-11-18T23:18:13.769Z"` |
| `max(rowid)` / dsh pid / assignments | 547 / 44524 / 2 |
| 被测脚本 sha256 | `cd6c2eaa…`（`e97413c2`） |
| restarter 判据行 | `23:26:41Z rowid=547 age=21m poll_age=6m armed=0 action=restart-ok` |
| 游标 | **23:24:42.084Z（T0+1s）** |
| 新 dsh | pid 48032，tmux `dsh-multi-sa` created 23:24:41Z |
| 工单 | assignment 3 created 23:24:47.079Z / started 23:24:47.683Z |
| `dispatch_health.sh` | alive（最后接单 23:01:30Z；本轮没有新 GitHub 事件） |
| 新 trigger 行 | 无（安静期，不影响游标判据） |

`armed=0`：一次重启后解除武装，直到新 trigger 才重新 arm（#567 的语义）。

## 6. 对照 issue 的要求

| 要求 | 结果 |
|---|---|
| restarter 修复已落地 | ✅ `9715878f`（#567）已合并、部署副本与之一致 |
| 验证重启后通道仍通 | ✅ 两次真实重启：attempt 1 由 guard 恢复（+192s）；attempt 2 由 restarter 自己恢复（+1s）；两次游标都前进、工单都恢复、health=alive |
| 结论写回 issue | 见 orchestrator 的 ready 交付；本文件是 run 记录 |
| 磁盘 ≥20 才测量 | 12GiB < 20GiB：零设备，未做任何测量 |

## 7. 限制与后续

1. **stall 门是注入的**：`DSH_RESTARTER_STALE=0` + 空 worker 会话沙箱；判据本身（#567 的
   20 分钟 + 游标门）由既有回归测试与生产 tick 覆盖，不由本轮的真实重启覆盖。
2. **attempt 1 的恢复来自宿主 guard**（`launchd com.haiyan-mini.multi-sa-guard`，`StartInterval
   300`，`~/.local/bin/multi-sa-guard.sh` 在 `curl 127.0.0.1:3084` 失败时执行
   `scripts/dsh-superagent start`）。它是 operator 侧脚本，不在本仓库。
3. **部署副本仍旧**：修复在分支上，merge 后要 `install` 一次；否则未来从 tmux 会话里重建
   restarter 会再踩 `TMUX` 覆盖。
4. 一轮轮询 5m22s–7m27s 的派单延迟仍来自 dsh-superagent 对 220 个 subscribed thread 的串行读取，
   不在本脚本内（#567 已记录）。
5. 证据（未入库，按归档规则留在本机）：`.restart-verify/logs/`（attempt 1：`pre.txt`、
   `VERDICT.txt`、`EVIDENCE.md`、`runner.log`、沙箱 `actions.log`/`restart.err`）、
   `.restart-verify/logs2/`（attempt 2）、`/tmp/multi-sa-guard.log:584`、
   `~/.dsh/state/multi-sa/dispatch-restarter/actions.log`。

## 8. 复现（摘要）

```sh
# attempt 2 的关键：在 tmux 里跑修复后的脚本，注入 stall 门
HOME=$PWD/.restart-verify/home2 DSH_RESTARTER_STALE=0 sh orchestrate/dispatch_restarter.sh
# 脚本会 pkill -INT + tmux kill/new，等 120s，比较 kv['github-since']，写 restart-ok/ineffective
```

```sh
python3 -m unittest tests.test_dispatch_restarter tests.test_ledger_archive   # 23 tests OK（restarter 14 + ledger 9）
python3 scripts/build_run_index.py --check
```
