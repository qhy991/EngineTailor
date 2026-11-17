# 派单通道看门狗（dispatch watchdog）

`orchestrate/dispatch_health.sh` 只回答“通道现在怎么样”；本页的工具回答另一个问题：
**这个观测能不能安全地转成一个重启动作？** 取证与回放数字在
`runs/dispatch-watchdog-20261118/RESULT.md`。

## 1. 一句话判据

**只有 `broken/no_decision` 自动重启；且必须同时证明没有在跑的 worker / 在途评估 /
待投递输入。** 其它状态只报警或不动作。默认绝不在 `unknown/stale_success` 上重启。

| 探针状态 | 动作 | 说明 |
|---|---|---|
| `alive`（0） | 不动作 | — |
| `unknown/in_flight`（2） | 不动作 | 评估还在途；过宽限后转 broken |
| `unknown/never_dispatched`（2） | 不动作 | 没有锚 |
| `unknown/stale_success`（2） | 默认不动作；opt-in 一次性重启 | 无法区分“正常空闲”与“评估器卡住”；45 分钟阈值在 24h 回放里触发 11 次，且抓不到两次真实停摆 |
| `broken/no_decision`（1） | 满足判据则重启 | 唯一“故障确定 + 重启可能修好”的组合 |
| `broken/timeout` 等（1） | 只报警 | 重启不修代理/模型配置（2026-11-15 6 小时事故） |
| 退出码 3 | 只报警 | “读不到”不是“通道死” |

**重启不是“每 5 分钟一次”。** 触发条件：派单年龄 ≥ `--stall-minutes`（默认 20）、
连续 `--confirmations`（默认 2）次观测、无 busy 证据；之后走 15→30→60→120→240→360
分钟退避，启动后 10 分钟 warmup。

## 2. 什么算“有活”（任何一条成立就不重启）

| 证据 | 读法 | 为什么 |
|---|---|---|
| worker 会话锁 | `lsof -p <dsh-pid>` 出现 `msa-worker-*/session.lock` | 每个 ticket 一个持久 worker 会话；锁是活着的硬证据 |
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
alive                                                   -> reset counters
unknown (in_flight / never_dispatched)                  -> stop
unknown/stale_success                                   -> stop (默认); opt-in 见 §5
broken/no_decision:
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

- `dispatch_health.sh` 会把已有 ticket 的跟进评论报成 `broken/no_decision`；看门狗用
  `disposition.fanout` 降级为 `handled`，但探针输出本身没改（按纪律）。
- 只看 `projects/<project>` 的 DB；worker/锁检查是进程级（会覆盖同进程的其它项目）。
- 历史回放没有逐时刻的 outbox/effect/undelivered 快照；实际运行直接读 live 库。
- 报警默认写日志；`--notify` 才发 macOS 桌面通知。本项目未接 IM。
- 未自动重启 `stale_success` 是结论，不是遗漏。见 §1、§5。
