# RESULT — #513 第 112 轮：派单通道自愈（dispatch_health 接进轮询）

- Issue: #513
- PR: #514 https://github.com/qhy991/EngineTailor-internal/pull/514
- 日期: 2026-11-18
- `device_runs: 0`（只读 DB / 进程 / 单元测试；未加载模型、未取 Metal 锁）

## 0. 结论先行

**自动重启只对一种状态开放：`broken/no_decision`（派单已进来、超过 20 分钟没有决策），
并且同时证明没有 worker 会话、没有在途评估、没有待投递输入、没有 busy ticket。**

其余全部只报警或不动作：

| 探针状态 | 处置 | 理由 |
|---|---|---|
| `alive` | 不动作 | 通道刚被测活 |
| `unknown/in_flight` | 不动作 | 评估还在途中，等待；到宽限后会转 broken |
| `unknown/never_dispatched` | 不动作 | 没有锚，不能判死 |
| `unknown/stale_success` | **默认不动作**；可选 `--idle-restart-minutes N` 一次性重启 | 它既可能是正常空闲，也可能是评估器卡住；没有可区分两者的信号。24h 回放里按 45 分钟会触发 11 次，且两次真实停摆（52/58 分钟）仍然因为下一次派单在确认前到达而抓不到。见 §3 |
| `broken/no_decision` | 满足判据则自动重启；否则抑制/报警 | 唯一的“确定性故障 + 重启可能修好”组合 |
| `broken/timeout`（及其它 unavailable） | 只报警 | 2026-11-15 的 6 小时事故证明重启不修代理/模型配置；7 天回放 66 个 tick 全是 alert，0 次重启 |
| 退出码 3（缺 sqlite3/库） | 只报警 | 「读不到」不是「通道死」 |

7 天 / 2017 个 5 分钟观测的回放结果：**66 个 timeout tick 只报警；32 个 broken/no_decision
tick 全是已有 ticket 的跟进评论（handled）；0 次重启；0 次 worker 误杀。**
今天 19:09 起的 `#513` 跟进评论也属于这一类：探针显示 `broken/no_decision`，看门狗读
disposition 看到它已 fanout 到本 ticket 并持有 worker 会话，记录 `handled`，没有重启。

## 1. Part A — “不该重启”的情形（先证安全边界）

### 1.1 正在跑的 worker：会话锁是硬证据

每个 worker 是 dsh 进程里的持久会话 `msa-worker-<ticketId>`，活着的会话持有
`~/.dsh/sessions/.../msa-worker-<ticketId>/session.lock`。看门狗用
`lsof -p <dsh-pid> -Fn` 枚举目标进程持有的 `msa-worker-*/session.lock`：

- 本 ticket 实测：
  `.../msa-worker-f5491598e6ddd0dbf551adb34b51c739/session.lock` 由 dsh pid 80737 持有；
- 2026-11-17T19:13:05Z launchd 第一次跑，`live_sessions=1`、`busy_ticket=1`，
  动作 `handled`，**没有重启**（见 §3.3 的日志）；
- 若 `lsof` 不可用，脚本 `lsof_ok=false`，按失败关闭（不重启）。

**DB 的 `assignment.state == "running"` 不是活证据**：本库里有两条 2026-11-10/11 的
旧 ticket（`0bbcf6...` 第 37 轮、`eab052...` 第 40 轮），assignment 至今 `running`，
但 report 是 `waiting`、会话早就不存在。看门狗把它们标成 `settled_waiting`，
不算 busy；否则“任何 running 就不重启”会永远锁死。

### 1.2 `stale_success` 但其实正常：长 worker / 空闲 / 刚结束

`stale_success` 的定义只是“最近一次 accept 已超过 30 分钟，且此后没有派过单”。
这不是故障。回放里 2017 个 tick 有 1204 个是 `unknown/stale_success`（系统大部分时间是空闲的）。
按 `--idle-restart-minutes 45` 跑 24 小时：

- 11 次重启，全部无 worker 区间、无会话写入、无后续决策被中断（0 误杀）；
- 但它是 **11 次/天** 的进程重启，而且两次真实停摆（17:03–17:55Z，52 分钟；
  17:55–18:54Z，58 分钟）都没有在停摆期间触发：下一次派单在第二次确认前到达，
  状态转成 `in_flight`，看门狗正确地不动作。

结论：`stale_success` **没有可写的“安全且有效”判定式**。默认关闭；要主动刷新，
显式打开 `--idle-restart-minutes`，并接受上述重启频率。

### 1.3 探针的盲区：已有 ticket 下的跟进评论

`dispatch_health.sh` 把“最近一条 `addressed=mention` 且 human 的 trigger”当作派单，
即使它已经 fanout 到某个 ticket（本 ticket 的 7e67 评论就是）。这类评论不会产生新
decision，过 15 分钟后探针会报 `broken/no_decision`——**探针的结论没错，但动作会错**。

看门狗不修改探针，而是额外读 `disposition`：

- `fanout` 非空且 `at <= now` → 消息已交给 ticket，记录 `handled`；
- `decisionId` 已写但 decision 行尚未可读 → 先按 handled（防 race）；
- 只有 `fanout` 为空、decision 也为空，才是“评估器手里的派单”。

7 天回放中 32 个 `broken/no_decision` tick 全部是这一类；没有它们，看门狗会误重启
正在处理跟进消息的 ticket。

### 1.4 其它必须让路的活

| 情形 | 看门狗看到什么 | 动作 |
|---|---|---|
| 在途评估 / 同 thread 还有别的 trigger | `thread.active=1`、`evaluating.triggerIds` / `pending` 不只有这条派单 | 抑制 |
| 别的 thread 有活动 | `thread.active` 的 key ≠ 本条派单 thread | 抑制 |
| outbox 未发 | `outbox.value.status == "pending"` | 抑制 |
| effect 队列未清 | `effect` 非空 | 抑制 |
| ticket 有未投递输入 | `ticket.undelivered` 非空 | 抑制 |
| ticket 正在跑 | `report.state == progress`；或 `deliveredAt >= report.at`；或刚启动 30 分钟内 | 抑制 |
| 服务维护操作 | `control/profiles/multi-sa/operation.lock` 被占用 | 抑制 |
| 刚重启 / warmup | 进程 uptime < 10 分钟 | 抑制/观察 |
| 人工 stop | `control/profiles/multi-sa/manually-stopped` | 不动作 |
| 多个 dsh 进程 | `ps` 匹配到 >1 个 `bin.js --profile multi-sa` | 只报警，不选 |
| 看门狗自己在 dsh 进程树里 | `ps` 祖先链含目标 pid | `--execute` 拒绝；dry-run 只报告 |
| kill switch | 文件 `~/.dsh/state/multi-sa/STOP-DISPATCH-WATCHDOG` 或 env `DSH_DISPATCH_WATCHDOG=off` | 一键停 |

### 1.5 判定式（伪代码）

```text
if kill_switch or manually_stopped or inside_target(execute):      stop
if process_count == 0:               alert(process_absent)         # 交给已有 multi-sa-guard
if process_count > 1:                alert(process_multiple)
if health == exit 3 / environment:   alert(environment)
if health == alive:                  reset counters; stop
if health == unknown/stale_success:
    if idle_restart_minutes == 0:    stop                            # 默认
    if any live worker / eval / outbox / effect / undelivered /
       busy ticket / operation lock / lsof unavailable:  suppress
    if last_ack unchanged since last idle restart:            stop
    if age >= idle_restart_minutes and 2 confirmations:      restart
if health == unknown/*:              stop
if health == broken and reason != no_decision:  alert             # timeout 等
if health == broken/no_decision:
    if dispatch already fanout to ticket:                 handled
    if any live worker / eval / outbox / effect / undelivered /
       busy ticket / operation lock / lsof unavailable:  suppress
    if dispatch_age < 20:                                 watch
    if 2 confirmations and now >= next_restart_after:     restart
    else:                                                 watch/backoff
```

`--confirmations 2` + 5 分钟 tick = 第一次满足阈值后 5 分钟才重启；总延迟约 25 分钟
（20 分钟证据 + 5 分钟确认），低于 52 分钟，但不抢在 8–18 分钟的正常 timeout 之前。

## 2. Part B — 实现

### 2.1 轮询形态：launchd，不是 tmux 循环，也不是 campaign/loop.sh

- 看门狗要重启的正是 dsh 进程；住在 `dsh-multi-sa` tmux 会话里的循环会被一起杀掉。
- `orchestrate/campaign/loop.sh` 是 campaign 的生命周期（manager/supervisor），
  不是 multi-sa 服务的守护；把 dispatch 健康塞进去会把两种职责混在一起。
- launchd `StartInterval=300` + `RunAtLoad` 在 dsh 之外运行，重启 dsh 不影响它；
  每次 tick 是一个短进程，状态在文件里，不需要长期驻留。

### 2.2 重启动作可复现（不是 `pkill -9`）

owner 今天手做的三步等价于：

```sh
# 1) 优雅停（不是 pkill -9：给 worker 一步的时间）
kill -INT "$(cat ~/src/multi-superagent/.artifacts/control/profiles/multi-sa/service.pid)"
# 2) tmux 会话（服务脚本在进程退出后复用/重建 dsh-multi-sa）
tmux kill-session -t =dsh-multi-sa 2>/dev/null || true
# 3) 用固定命令重建
tmux new-session -d -s dsh-multi-sa -c /Users/haiyan-mini/src/multi-superagent \
  'umask 077; exec /Users/haiyan-mini/.local/bin/dsh --profile multi-sa --no-open \
   >> /Users/haiyan-mini/src/multi-superagent/.artifacts/multi-sa-$(date +%Y%m%d-%H%M%S).log 2>&1'
```

看门狗实际调用维护脚本，把这三步固定成一条命令：

```sh
/Users/haiyan-mini/src/multi-superagent/scripts/dsh-superagent restart \
  --profile multi-sa --url http://127.0.0.1:3084 --respect-stop --stop-timeout 120
```

它做 graceful SIGINT → 等进程退出 → `tmux new-session` / `new-window` 重建，并且
`--respect-stop` 尊重人工 stop 标记。每次重启把实际 command、exit code、stdout/stderr
尾部写进日志；不直接使用 `pkill`，也不改模型配置。

### 2.3 退避、日志、kill switch

- 退避：15 → 30 → 60 → 120 → 240 → 360 分钟（上限 6h）；启动后 10 分钟 warmup；
  连续重启失败也按同一退避，不会每 5 分钟杀一次。
- 日志：`~/.dsh/state/multi-sa/dispatch-watchdog/watchdog.jsonl`（每 tick 一行 JSON：
  时间、探针 raw、动作/原因、busy 证据、state、restart 结果），5 MB 轮转；
  launchd stdout/stderr 同目录。
- kill switch：`touch ~/.dsh/state/multi-sa/STOP-DISPATCH-WATCHDOG`（或
  `DSH_DISPATCH_WATCHDOG=off`）后下一 tick 只记 `disabled/kill_switch`，不重启、不报警。
  实测见 §3.3。

### 2.4 安装/卸载

```sh
orchestrate/install_dispatch_watchdog.sh --repo <含 orchestrate/dispatch_health.sh 的 checkout>
orchestrate/install_dispatch_watchdog.sh --dry-run     # 只记录，不执行重启
orchestrate/install_dispatch_watchdog.sh --uninstall
```

安装器把 `dispatch_watchdog.py` 和**未改动的** `dispatch_health.sh` 复制到
`~/.local/bin/`，plist 指向稳定副本（不依赖会被清掉的 worktree），生成
`~/Library/LaunchAgents/com.haiyan-mini.dispatch-watchdog.plist`，`launchctl bootstrap`。
本机已按默认 `--execute --idle-restart-minutes 0` 安装；见 §3.3。

## 3. Part C — 回放与验证

### 3.1 一周重建探针（不是新判据）

`orchestrate/dispatch_watchdog_replay.py` 从 `orchestrator.sqlite` 的 trigger/decision/
disposition/ticket 重建每个 5 分钟时刻的 `dispatch_health.sh --json` 输出（分支逐条对齐：
`alive` / `broken` / `unknown` / stale/grace），再喂给看门狗的同一个 `plan()`。

本轮 owner 的终端输出没有落盘；回放用的是探针读取的同一个库，因此是同一信号源的重建。
在 fixture 上已把重建结果与真实 `dispatch_health.sh` 的输出对照（测试
`test_reconstructed_probe_matches_the_shell_probe`）。

7 天窗口 `2026-11-10T19:13Z → 2026-11-17T19:13Z`（2017 tick）：

| 探针状态 | tick |
|---|---:|
| `alive/*` | 373 |
| `unknown/stale_success` | 1204 |
| `unknown/in_flight` | 70 |
| `unknown/last_dispatch_ignore_*` | 272 |
| `broken/timeout` | 66 |
| `broken/no_decision` | 32 |

| 动作 | tick |
|---|---:|
| `alert`（全是 timeout） | 66 |
| `handled`（跟进评论已交 ticket） | 32 |
| `none` | 1919 |
| `restart` | **0** |
| worker 区间误杀 | **0** |
| 会中断后续 decision 的重启 | **0** |

13 次 `unavailable/timeout` 落在 2026-11-15T17:08–22:41Z；看门狗全部只报警。
两次今天的停摆：

| 停摆 | 长度 | 默认（idle=0） | idle=45 回放 |
|---|---:|---|---|
| 2026-11-17T17:03:01–17:55:44 | 52 min | 不重启；下一次派单 17:53，若卡住则 18:18 左右进入重启判定 | 17:50 只到第一次确认，17:53 新派单抢先转 `in_flight`，仍未重启 |
| 2026-11-17T17:55:48–18:54:38 | 58 min | 同上 | 18:43 第一次确认，18:53 新派单抢先 |

这两行是“stale_success 不能自愈”的直接证据：在没有新派单时，它和正常空闲无法区分；
有了新派单，`broken/no_decision` 才是可行动的信号。

### 3.2 合成的真停摆（证明会动作）

`test_a_real_stall_restarts_once_without_live_work`：accept 后 25 分钟无决策、无 worker、
无 ticket；tick 到 20 分钟第一次确认、25 分钟第二次确认 → **恰好 1 次 restart**，
`false_positive=false`。另一条 `test_a_busy_worker_prevents_the_same_stall_restart`：
同样的停摆但有 `progress` worker → **0 次 restart**。

### 3.3 本机 live 第一次运行 / kill switch

安装/重装后 launchd 已多次运行（`last exit code = 0`；重装会重置 runs 计数），日志：

```
2026-11-17T19:13:05Z handled delivered_to_ticket workers=1 blocking=live_worker_session,busy_ticket
2026-11-17T19:13:16Z disabled kill_switch       workers=1 blocking=live_worker_session,busy_ticket
2026-11-17T19:13:36Z handled delivered_to_ticket workers=1 blocking=live_worker_session,busy_ticket
```

第一行正是 §1.3 的现场：#513 的跟进评论让探针报 `broken/no_decision`，看门狗看到
fanout 到 ticket、worker 会话锁和 busy ticket，没有重启。第二行是手动 `touch` kill
switch 后的下一 tick；删除后第三行恢复 handled。kill switch 实测有效。

### 3.4 测试

`tests/test_dispatch_watchdog.py`：**30 passed**（unittest）。

覆盖：默认不重启 stale；opt-in 一次性；timeout 只报警；live worker / busy ticket /
outbox / 其它 thread / kill switch / manual stop / warmup / process absent/multiple /
inside target 全部抑制；`no_decision` 两次确认才重启；退避；跟进评论 handled；
ticket 活跃区间（progress、report 后新输入、zombie settled）；fixture 重建与 shell
探针对照；合成停摆重启；installer plist 与卸载。

命令：

```sh
python3 -m unittest tests.test_dispatch_watchdog -v
# Ran 30 tests ... OK
python3 orchestrate/dispatch_watchdog_replay.py --days 7 --tick-minutes 5 \
  --out runs/dispatch-watchdog-20261118/replay-7d.json \
  --markdown runs/dispatch-watchdog-20261118/replay-7d.md
```

## 4. 改动文件

- `orchestrate/dispatch_watchdog.py` — 轮询/判定/重启/退避/日志/kill switch
- `orchestrate/dispatch_watchdog_replay.py` — 一周重建探针与动作回放
- `orchestrate/install_dispatch_watchdog.sh` — launchd 安装/卸载（复制未改动的探针）
- `tests/test_dispatch_watchdog.py` — 30 条回归
- `docs/DISPATCH-WATCHDOG.md` — 判定式、状态映射、运维、证据
- `base-manifest.paths` — 新跟踪文件分类
- `runs/dispatch-watchdog-20261118/RESULT.md`、`META.md`

**未改** `orchestrate/dispatch_health.sh`（sha256 在 META）、未改 dsh/模型配置、
未改 gate/oracle。

## 5. 限制与未覆盖

1. **探针盲区仍在**：`dispatch_health.sh` 会把已有 ticket 的跟进评论报成
   `broken/no_decision`。看门狗能用 disposition 把它降级为 `handled`，但探针本身的
   输出没有变（按纪律不改它）。如果 owner 直接读探针，仍会看到这个“坏”状态。
2. **只覆盖 engine-tailor 项目的健康**：看门狗是进程级（重启会影响同进程的 ane-weave），
   worker/锁检查覆盖所有项目，但探针只读 `projects/engine-tailor`。另一个项目要看，
   需另配 `--db`，且要避免两个看门狗同时重启同一进程（未做）。
3. **idle stale 默认不自愈**：这是结论，不是遗漏。见 §1.2。
4. **回放的历史活证据**：worker 区间由 ticket 的 assignment/report/deliveredAt 重建；
   历史 outbox/effect/undelivered 的瞬时状态没有逐时刻快照，回放里不完整。实际运行时
   这些都直接读 live 库。
5. **报警**：默认写 JSONL + launchd stdout；安装时加 `--notify` 会发 macOS 桌面通知
   （同一 key 1 小时去重）。本项目未启用 IM，未向 GitHub/飞书发任何消息。
6. **安装路径**：launchd 已安装并指向 `~/.local/bin` 的稳定副本；若之后修改
   `dispatch_watchdog.py`，需重跑安装器刷新副本。

## 6. 纪律

- 零设备：`device_runs: 0`；只读 sqlite（`mode=ro`）、`ps`、`lsof`、临时 fixture；
- 未修改 `dispatch_health.sh`、模型配置、gate/oracle；
- 重启只在满足判据后由维护脚本执行；本轮实际重启 **0 次**；
- 证据/回放文件在 `runs/dispatch-watchdog-20261118/`（7d probes 是可重建的本地数据，
  按 `.gitignore` 不入库；RESULT/META 入库）。
