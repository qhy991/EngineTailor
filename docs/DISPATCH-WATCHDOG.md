# 派单通道看门狗（dispatch watchdog）

`orchestrate/dispatch_health.sh` 只回答“通道现在怎么样”；本页的工具回答另一个问题：
**这个观测能不能安全地转成一个重启动作？** 取证与回放数字在
`runs/dispatch-watchdog-20261118/RESULT.md`。

> **现状（2026-11-19）：仍未安装。** 第 127 轮（#559）改用
> [`orchestrate/dispatch_restarter.sh`](../orchestrate/dispatch_restarter.sh)（49 行 shell，tmux `restarter`，
> 判据是 poller 游标 20 分钟不前进 + 20 分钟无 worker 写入 + 10 分钟退避，第 135 轮起）；
> 本页的 Python 看门狗继续留在
> `main` 但不装 launchd。
>
> **历史（2026-11-18）：未安装。** launchd job 已 `bootout`（plist 移到 `/tmp/`，可恢复），
> 通道回退为手动自查 `orchestrate/dispatch_health.sh`（≤30 分钟一次）。装后暴露两处缺陷：
> `live_worker_session` 只看锁不看进展（#515），以及 tick 复用已关闭的 sqlite connection
> （`sqlite3.ProgrammingError`，launchctl 退出码 1，#516）；叠加“已 fanout 即 handled”这条
> 先于所有存活检查的捷径，88 分钟停摆里没有一个 tick 会重启。代码、测试与回放器仍在 `main`
> 上，**只是不装 launchd**；重开条件见 #515 的关闭评论，时间线见 `EXPERIENCE.md`（2026-11-18）。

## 1. 一句话判据

**只有 `broken/cursor_frozen` 自动重启（#584 起；此前是 `broken/no_decision`）；且必须同时证明没有在跑的 worker / 在途评估 /
待投递输入。** 其它状态只报警或不动作。默认绝不在 `unknown/stale_success` 上重启。

| 探针状态 | 动作 | 说明 |
|---|---|---|
| `alive`（0） | 不动作 | — |
| `idle`（0，第 136 轮） | 不动作 | 游标在前进、只是没有新决策 —— 健康空闲，不得重启 |
| `unknown/in_flight`（2） | 不动作 | 评估还在途 |
| `unknown/never_dispatched`（2） | 不动作 | 没有锚 |
| `unknown/cursor_unavailable`（2，第 136 轮） | 不动作 | 读不到 poller 游标，没有活信号 |
| `unknown/stale_success`（2） | 默认不动作；opt-in 一次性重启 | #584 之前由决策年龄产生；新探针不再输出它，这条路径只留给老日志/回放 |
| `broken/cursor_frozen`（1，第 136 轮） | 满足判据则重启 | 游标冻结是唯一“故障确定 + 重启可能修好”的信号 |
| `broken/timeout` 等（1） | 只报警 | 重启不修代理/模型配置（2026-11-15 6 小时事故） |
| 退出码 3 | 只报警 | “读不到”不是“通道死” |

**重启不是“每 5 分钟一次”。** 触发条件：派单年龄 ≥ `--stall-minutes`（默认 20）、
连续 `--confirmations`（默认 2）次观测、无 busy 证据；之后走 15→30→60→120→240→360
分钟退避，启动后 10 分钟 warmup。

## 2. 什么算“有活”（任何一条成立就不重启）

| 证据 | 读法 | 为什么 |
|---|---|---|
| worker 会话锁 | `lsof -p <dsh-pid>` 出现 `msa-worker-*/session.lock` | 每个 ticket 一个持久 worker 会话；**但锁由 dsh 主进程持有**（#515 实测：worker 会话 58 分钟无写入，锁仍在），它只证明文件被打开过，**必须再叠进展判据**（本装置未修） |
| 派单已 fanout | `disposition.fanout` 非空且 `at <= now` | 已有 ticket 的跟进评论不是卡住的评估器（探针盲区） |
| 在途评估 / 同 thread 其它 trigger | `thread.active`、`evaluating.triggerIds` / `pending` | 评估还在跑；重启会打断/重排 |
| 别的 thread 有活动 | `thread.active` 的 key ≠ 派单 thread | 其它活 |
| outbox / effect / undelivered | `status=pending`、`effect` 非空、`ticket.undelivered` 非空 | 有东西要投递/启动 |
| ticket 在跑 | `report.state=progress`；或 `deliveredAt >= report.at`；或启动 < 30 分钟 | 新输入/首轮还没结束 |
| 服务操作锁 | `control/profiles/<profile>/operation.lock` | start/restart 正在执行 |
| warmup | 进程 uptime < 10 分钟 | 刚重启，先等 |
| 人工 stop | `control/profiles/<profile>/manually-stopped` | 尊重人工决定 |

`assignment.state == "running"` 本身**不算**活：旧库里有 2026-11-10/11 的 zombie
assignment 一直 running，但 report 是 `waiting`、会话不存在。看门狗把这类标成
`settled_*`，不阻塞。

## 3. 状态到动作的完整表

```text
kill switch / 人工 stop / inside_target(execute)        -> stop
process absent / multiple / DB unreadable / exit 3      -> alert
alive / idle                                            -> reset counters   # idle = 游标在前进、无新决策（#584）
unknown (in_flight / never_dispatched)                  -> stop
unknown/stale_success                                   -> stop (默认); opt-in 见 §5
broken/cursor_frozen:            # #584 起；poller 游标冻结才是死通道
    (历史) broken/no_decision:
    fanout to ticket                                    -> handled
    any live worker / eval / queue / busy ticket        -> suppressed
    dispatch age < --stall-minutes                      -> watch
    confirmations < 2                                   -> watch
    now < next_restart_after                            -> backoff
    otherwise                                           -> restart
broken/timeout (and other unavailable)                  -> alert
```

## 4. 轮询形态与安装

用 **launchd**，不是 tmux 里的循环，也不是 `orchestrate/campaign/loop.sh`：

- 看门狗要重启的就是 dsh；住在 `dsh-multi-sa` tmux 会话里的循环会被一起杀掉；
- `campaign/loop.sh` 管 campaign 生命周期（manager/supervisor），不是 multi-sa 服务守护；
- launchd `StartInterval=300` 在 dsh 之外，重启 dsh 不影响它；每次 tick 是短进程。

```sh
# 安装（默认 --execute，idle stale 关闭）
orchestrate/install_dispatch_watchdog.sh --repo /Users/haiyan-mini/src/EngineTailor
# 只记录、不重启
orchestrate/install_dispatch_watchdog.sh --dry-run
# 卸载（保留状态/日志）
orchestrate/install_dispatch_watchdog.sh --uninstall
```

安装器把 `dispatch_watchdog.py` 和**未改动的** `dispatch_health.sh` 复制到
`~/.local/bin/`，plist 指向稳定副本，并 `launchctl bootstrap`；因此不依赖会被清掉的
worktree。修改 `dispatch_watchdog.py` 后要重跑安装器。

状态/日志：

```
~/.dsh/state/multi-sa/dispatch-watchdog/watchdog.jsonl   # 每 tick 一行 JSON
~/.dsh/state/multi-sa/dispatch-watchdog/launchd.{out,err}
~/.dsh/state/multi-sa/dispatch-watchdog/state.json       # 计数/退避
```

**Kill switch**：

```sh
touch ~/.dsh/state/multi-sa/STOP-DISPATCH-WATCHDOG   # 下一 tick 只记 disabled，不重启
rm    ~/.dsh/state/multi-sa/STOP-DISPATCH-WATCHDOG
# 或一次性：DSH_DISPATCH_WATCHDOG=off <script>
```

## 5. 可选：主动刷新 idle stale

默认 `--idle-restart-minutes 0`（关闭）。如果愿意用进程重启换“空闲时也保持新鲜”：

```sh
orchestrate/install_dispatch_watchdog.sh --idle-restart-minutes 45
```

它仍然是**一次性**的（同一个 `last_ack_at` 只重启一次），并且要求没有任何 busy 证据。
实测 24h 会重启 11 次；两次真实停摆（52/58 分钟）在停摆期间仍未触发，因为下一次派单
在第二次确认前到达、状态转成 `in_flight`。因此默认关闭，不建议把它当主要自愈手段。

## 6. 重启动作（可复现）

看门狗调用维护脚本，而不是 `pkill -9`：

```sh
/Users/haiyan-mini/src/multi-superagent/scripts/dsh-superagent restart \
  --profile multi-sa --url http://127.0.0.1:3084 --respect-stop --stop-timeout 120
```

它等价于 owner 手做的三步（优雅 SIGINT → 等进程退出 → tmux 重建）：

```sh
kill -INT "$(cat ~/src/multi-superagent/.artifacts/control/profiles/multi-sa/service.pid)"
tmux kill-session -t =dsh-multi-sa 2>/dev/null || true
tmux new-session -d -s dsh-multi-sa -c /Users/haiyan-mini/src/multi-superagent \
  'umask 077; exec /Users/haiyan-mini/.local/bin/dsh --profile multi-sa --no-open \
   >> /Users/haiyan-mini/src/multi-superagent/.artifacts/multi-sa-$(date +%Y%m%d-%H%M%S).log 2>&1'
```

维护脚本的 `--respect-stop` 尊重人工 stop 标记；看门狗在调用前已经检查过没有 worker/
评估在跑。不要改 dsh 的模型配置来“修”通道。

## 7. 回放（安全闸）

```sh
python3 orchestrate/dispatch_watchdog_replay.py --days 7 --tick-minutes 5 \
  --out runs/dispatch-watchdog-20261118/replay-7d.json \
  --markdown runs/dispatch-watchdog-20261118/replay-7d.md
```

它从 live `orchestrator.sqlite`（只读）重建每个 5 分钟时刻的 `dispatch_health.sh --json`
输出，再喂给看门狗的 `plan()`。7 天结果：2017 tick，66 个 timeout tick 只报警，
32 个跟进评论 handled，**0 次重启、0 次 worker 误杀**。

## 8. 已知盲区与限制

- `dispatch_health.sh` 在 #584 之前会把已有 ticket 的跟进评论报成 `broken/no_decision`；
  看门狗用 `disposition.fanout` 降级为 `handled`。第 136 轮起探针按游标给 `idle`，
  这条盲区随探针消失；`disposition.fanout → handled` 的捷径本身仍然存在（见下一条）。
- 本页的 7 天回放（`dispatch_watchdog_replay.py`）重建的是 #584 之前的**决策年龄**判据：
  历史 `kv['github-since']` 没有逐时刻留存，无法重放游标。它保留为当时的安全闸证据，
  不代表新判据。
- **“已 fanout 即 handled”这条捷径排在所有存活检查之前**，所以“ticket 已收到输入、但它的
  worker 已经停了”同样记成健康。2026-11-18 凌晨 88 分钟停摆里 16 个 tick 走的正是这条
  （`~/.dsh/state/multi-sa/dispatch-watchdog/watchdog.jsonl` 每行 `reason=delivered_to_ticket`，
  同一个 trigger），**因此只补 §2 的进展判据仍不够**。
- **`live_worker_session` 只看锁不看进展**（#515）：`worker_session_locks` 本身就是拿
  `lsof -p <dsh-pid>` 找会话锁，而锁由主进程持有；worker 会话 58 分钟无写入时锁仍在。
  本装置未修此判据。
- **看门狗自身的生命周期没有覆盖**（#516）：tick 复用已关闭的 sqlite connection 会抛
  `sqlite3.ProgrammingError: Cannot operate on a closed database`，launchctl 退出码 1、24
  分钟无成功 tick。30 条测试只测 `plan()`；真实 launchd 路径（connection 生命周期、退出码、
  连续失败后是否还被调度）一条没有，也没有“看门狗活着吗”的自检命令。
- 只看 `projects/<project>` 的 DB；worker/锁检查是进程级（会覆盖同进程的其它项目）。
- 历史回放没有逐时刻的 outbox/effect/undelivered 快照；实际运行直接读 live 库。
- 报警默认写日志；`--notify` 才发 macOS 桌面通知。本项目未接 IM。
- 未自动重启 `stale_success` 是结论，不是遗漏。见 §1、§5。
