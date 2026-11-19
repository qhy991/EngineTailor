# 派单通道重启器（dispatch restarter）

第 127 轮（#559）建立，第 128 轮（#561）修两个真缺陷：dry-run 不再写 state；skip 判据只认
worker 会话，不再被 `msa-orchestrator` 项目会话压住。第 130 轮（#565）把「通道是否真的停了」
和「重启是否真的有效」落到 poller 自己的游标 `kv['github-since']` 上——它每次成功轮询都会前进，
`max(rowid)` 只在 GitHub 有新事件时才变。第 134 轮（#579）删掉 `armed`：判据只剩 poller 游标
20 分钟不前进 + 10 分钟退避 + kill switch，`armed`、rowid 静止和 worker 会话写入都不再是重启门槛。
`orchestrate/dispatch_health.sh` 回答“通道现在怎么样”；本工具回答**“现在该不该把那三行重启命令
跑一遍”**，以及**“跑完到底活了没有”**。没有 Python，没有 SQLite 状态机。

**现状（2026-11-19 02:09 +08 安装；第 128 轮 03:08 +08 换成修复副本；第 134 轮 21:20 +08 安装当前副本）：已安装。** tmux session `restarter`，每 5 分钟 tick；
稳定副本 `~/.local/bin/dispatch_restarter.sh`；状态/日志在
`~/.dsh/state/multi-sa/dispatch-restarter/`；kill switch 是
`~/.dsh/state/multi-sa/STOP-DISPATCH-RESTARTER`。

## 1. 判据

每个 5 分钟 tick 只读两次查询：

1. `select max(rowid) from trigger_thread`：只用于日志里的 `age`（距上次新 trigger 的分钟数）。
2. `select ... from kv where key='github-since'`：poller 每次成功轮询都会把它推到“这一轮开始时间 - 5s”。

**同时满足**才重启（第 134 轮，`#579`）：

- `now - github-since >= 1200`（poller 自己 20 分钟没有前进）。游标读不到时不重启——没有证据证明停摆；
- `now - restarted >= 600`（重启后 10 分钟退避）；
- kill switch 不存在。

没有 `armed`，也没有“rowid 20 分钟不动”和“20 分钟内无 worker 会话写入”两个附加门：

- `poll_age` 本身已经是「poller 停了」的可靠信号：poller 活着时游标每 1–5 分钟前进一次（安静时也前进），
  它停了，`poll_age` 单调增长，不管有没有新 trigger。
- 旧 `armed` 只在 `max(rowid)` 变化时重新武装。安静通道上重启一次后 `armed=0` 就一直不变，之后的
  停摆再久也不会动作——2026-11-19T12:51:40Z 那次 state 就是 `562 … 0 …`。
- `rowid` 门在游标可读时是多余的，而且一个新 trigger 会把重启再推迟 20 分钟；worker 会话写入也不
  证明 poller 活着：dsh 主进程可以一边服务 worker，一边让 poller 卡住（当天的窗口里 worker 写到
  13:06Z，而游标 12:51:40–12:57:42Z 冻结）。

**重启后验证（第 130 轮）**：

- 启动命令返回后等 120s，再看 `github-since` 是否前进：
  - 前进 → `restart-ok`（通道真的在轮询）；
  - 没前进 → `restart-ineffective`；
  - 启动失败 → `restart-failed`；
  - 游标读不到 → `restart-unverified`。
- 每次尝试都写 `restarted=now`。如果故障不是重启能修的，下一个满足 600s 退避的 tick 会再试一次——
  每 5 分钟一个 tick，所以最多每 10 分钟一次，不会每 5 分钟杀一次。

kill switch 存在 → 只记 `disabled`，什么都不做。

每个 tick 一行日志：UTC 时间、当时 `max(rowid)`、距上次变化的分钟数、poller 游标的分钟数、`action`
（不再输出 `armed`）。

state 是 `rowid changed restarted` 三个字段；读到第 134 轮之前的
`rowid changed armed restarted` 时，把第 4 个字段当 `restarted`、忽略第 3 个 `armed`，并从下一个
tick 起改写 3 字段。

实现是 `orchestrate/dispatch_restarter.sh`，**42 行**（`wc -l`；第 134 轮净减 1 行）。

### 为什么第 130 轮加 poller 游标

只认 `max(rowid)` 会把「GitHub 没有新事件」当成「poller 停了」。2026-11-18T19:54:22Z 那次重启就是
误报：上一次 trigger 是 19:24:00Z，20:23:26Z 才有 #564；这 29 分钟里 GitHub 本来就没有事件，
而 poller 一直在轮询（DB 里 `github-since` 一路推进到 20:22:48.752Z）。第 130 轮的对照实验把
“重启后没有 trigger”归因到 wrapper 的 proxy env，但 proxy 与 poller 无关：`gh api` 在
`HTTPS_PROXY + NO_PROXY`、只有 `HTTPS_PROXY`、完全无 proxy 三种环境里都 200（1.0–1.2s）；而且
同一 wrapper 启动的进程还在 19:54:50Z / 20:13:21Z 收下了 ane-weave 的 GitHub trigger。

真正的延迟来自**一轮轮询的时长**：engine-tailor 有 220 个 14 天内的 subscribed thread，
`pollRound` 每轮都要串行读一遍，实测 `github-since` 的相邻值相隔 **5m22s–7m27s**
（20:27:16 → 20:34:13 → 20:39:34 → 20:47:02Z；live watcher 又测到 20:54:19Z）。
`pollNotifications` 是每轮的第一步，所以新 trigger 要等**下一轮开始**才会被看到：#564 在
20:23:26Z 到达时上一轮已开始（20:22:53Z），下一轮要到 20:28:5xZ，而 owner 在 20:26:54Z
就杀了进程。手工重启看起来“立刻恢复”，只是因为它马上开了新的一轮。

### 为什么第 134 轮删掉 worker 会话门（第 128 轮的取证）

第 128 轮加过一道门：`find ~/.dsh/sessions -name '*.zstd' -mmin -20` 命中 worker 会话就不重启，
目的是不杀正在写 session 的 worker；当时还修了「项目状态会话 `msa-orchestrator-*` 由 dsh 主进程
写入，通道停摆时也算活跃」的误判（18:44:20Z/18:49:20Z 两个 tick 被 18:31:07Z 的
`agent/inbox/spliced` 压住）。

第 134 轮删掉它，因为 worker 在写并不证明 poller 活着：2026-11-19T12:51:40Z 的窗口里
`direction-closeout` worker 一直写到 13:06:30Z，而 poller 游标 12:51:40–12:57:42Z 没有前进。
保留这道门就会让 owner 的投诉原样复现：通道死了，restarter 因为别的工单在写而继续 `skip`。
代价是重启会中断同进程的 worker；正在跑长任务、不希望被打断就先 `touch` kill switch。

## 2. 重启动作（owner 的三行）

```sh
pkill -INT -f 'lib/bin.js --profile multi-sa'
/opt/homebrew/bin/tmux kill-session -t =dsh-multi-sa 2>/dev/null || true
/opt/homebrew/bin/tmux new-session -d -s dsh-multi-sa -c /Users/haiyan-mini/src/multi-superagent \
  'umask 077; exec /Users/haiyan-mini/.local/bin/dsh --profile multi-sa --no-open \
   >> /Users/haiyan-mini/src/multi-superagent/.artifacts/multi-sa-$(date +%Y%m%d-%H%M%S).log 2>&1'
```

`pkill -INT` 是 pkill 的优雅版本（不是 `-9`），给 dsh 一个退出机会；随后 tmux 重建。
没有用维护脚本，也没有改模型配置。

## 3. 部署与运维

```sh
install -m 0755 orchestrate/dispatch_restarter.sh ~/.local/bin/dispatch_restarter.sh
tmux new-session -d -s restarter 'while :; do ~/.local/bin/dispatch_restarter.sh; sleep 300; done'
```

restarter 必须在 `dsh-multi-sa` **之外**的 tmux session：重启 dsh 只杀 dsh 那个 session。
不要放 launchd（#516 的环境差异）。循环跑的是 `~/.local/bin` 的副本，所以改了仓库里的脚本要
重新 `install` 一次才生效。

调参（默认值就是生产值）：`DSH_RESTARTER_STALE`（1200s）、`DSH_RESTARTER_VERIFY_WAIT`（120s）、
`DSH_RESTARTER_TMUX`（测试 stub 用）。`DSH_RESTARTER_NOW` 见 dry-run。

**第 131 轮（#568）的变量名修复**：脚本调用 tmux 的变量从 `TMUX` 改成 `TMUX_BIN`。tmux 自己会给
pane 导出 `TMUX=<socket>`；旧脚本的 `TMUX=` 赋值会把这个导出值覆盖成二进制路径，于是 tmux 客户端
报 `error connecting to /opt/homebrew/bin/tmux (Socket operation on non-socket)`，`kill-session` /
`new-session` 都失败——`pkill` 仍会杀掉 dsh，但新进程起不来，只能等 5 分钟 guard 兜底，且
`restart-failed` 会重新武装、10 分钟后可能再杀一次（第 134 轮起没有 armed，只剩按时间的退避）。当前生产 `restarter` 会话恰好没有导出 `TMUX`
所以没踩到；按上面的安装命令**从 tmux 会话里**重建 restarter 就会踩到。改名后 ambient `TMUX`
不再被覆盖（没有时走默认 socket），两种情况都正常，回归测试见
`tests/test_dispatch_restarter.py::test_exported_tmux_socket_is_not_overwritten_by_the_script`。

```sh
tmux has-session -t restarter && echo alive          # 它自己活着吗
tail -1 ~/.dsh/state/multi-sa/dispatch-restarter/actions.log
cat ~/.dsh/state/multi-sa/dispatch-restarter/state
touch ~/.dsh/state/multi-sa/STOP-DISPATCH-RESTARTER  # 下一 tick 只记 disabled
rm ~/.dsh/state/multi-sa/STOP-DISPATCH-RESTARTER
tmux kill-session -t restarter                       # 完全停
```

**liveness**：`tmux has-session` + 日志最后一行的时间；超过 6 分钟没有新行说明循环卡住/被杀。
这是 #516 的教训：看门狗必须有“它自己活着吗”。

### dry-run 是只读的（第 128 轮修复）

```sh
DSH_RESTARTER_DRY_RUN=1 sh orchestrate/dispatch_restarter.sh
```

只判一次并追加一行 `action=skip|disabled|would-restart` 到 `actions.log`；**不创建、不改写
`state`**。第 127 轮的实现会在 dry-run 里把 `armed` 清 0、`restarted` 设为 now，一次只读观察就
把真实 restarter 解除武装；第 128 轮把 state 写入放在 dry-run 分支之外。第 134 轮删掉 `armed` 后
state 只剩 `rowid changed restarted` 三个字段。

## 4. 回放：11 个历史窗口（旧判据）+ W13（当前判据）

> **第 134 轮注**：下表回放的是第 128/130 轮判据（rowid + worker 会话），**不再是当前行为**。
> 当前判据只看 poller 游标；历史 `kv['github-since']` 没有留存，因此不能断言这些旧窗口在新判据下
> 会重启。当前判据的回放是下面的 W13。

方法：从 live `orchestrator.sqlite` 读 `trigger_thread` 的 `(rowid, at)`；从每个 session
`*.zstd` 的 JSONL `time` 字段恢复真实写入时刻（不是只看现在的 mtime）；按 5 分钟 tick 重放判据。
第 128 轮起只解压 worker 会话（与当时运行时判据同一 pathspec），并对 W12 使用当时真实的 tick 相位
（18:24:20Z 起每 5 分钟）。`orchestrate/dispatch_restarter_replay.sh` 可重跑，两段都 PASS 才退出 0。

```text
| window | stall start | last progress | first restart | latency | restarts | verdict |
|---|---|---|---|---:|---:|---|
| W1 (inferred) | 05:23:31 | 05:27:00 | 05:48:31 | 21 min | 1 | pass |
| W2 (inferred) | 07:23:39 | 07:27:25 | 07:48:39 | 21 min | 1 | pass |
| W3 (inferred) | 09:04:32 | 09:29:43 | 09:54:32 | 24 min | 1 | pass, projected after recovery |
| W4 (inferred) | 10:34:39 | 11:05:10 | 11:29:39 | 24 min | 1 | pass |
| W5 (inferred) | 12:00:52 | 12:54:49 | 13:15:52 | 21 min | 1 | pass |
| W6 (inferred) | 14:58:25 | 15:07:15 | 15:28:25 | 21 min | 1 | pass |
| W7 (inferred) | 16:00:27 | 16:48:16 | 17:10:27 | 22 min | 1 | pass |
| W8 (inferred) | 17:55:28 | 17:55:28 | 18:15:28 | 20 min | 1 | pass |
| W9 (confirmed #9) | 19:37:54 | 19:37:54 | 19:57:54 | 20 min | 1 | pass |
| W10 (confirmed #10) | 21:24:00 | 21:35:11 | 21:59:00 | 23 min | 1 | pass, projected after recovery |
| W11 (confirmed #11) | 23:24:07 | 23:29:44 | 23:54:07 | 24 min | 1 | pass |
| W12 (confirmed #12) | 02:23:05 | 02:23:39 | 02:44:20 | 20 min | 1 | pass |
| SKIP (worker active) | 20:26:52 | 21:01:05 | - | - min | 0 | skip (no restart) |
| IDLE (quiet gap) | 22:00:44 | 22:35:28 | 22:55:44 | 20 min | 1 | pass (one idle restart) |
```

- **W12 是第 128 轮的真实现场**：最后 trigger 18:23:05Z（rowid 538），worker 最后写 18:23:39Z，
  修复后第一个满足条件的 tick 是 18:44:20Z（在 owner 要求的 18:43–18:48 窗口内）；
  旧判据在同一 tick 和 18:49:20Z 都 skip，最早也要 18:54:20Z 才会重启（owner 18:53:39Z 已手动恢复）。
- #9/W12 有 owner 的“第 9/12 次”确认；W10/W11 是 owner 的“第 10/11 次”；
  前 8 个窗口从当天 trigger gap 重建（没有逐条 owner 记录），有准确时间可直接替换。
- 历史窗口的 `last progress` 比第 127 轮更早：项目会话的写入不再算进展，剩下的是 last worker write。
  所有窗口仍是“最后 worker 进展 + 20–25 分钟”且各 1 次重启，`HISTORICAL REPLAY PASS`。
- **跳过样本**：20:26:52–21:01:07 期间 `tests-hang-fix` worker 一直在写（最后 21:01:05），
  旧判据 0 次重启——这是旧 worker 会话门的真实样本（该门已在第 134 轮删除）。
- **IDLE 安静窗口**（worker 最后写 22:35:28，22:55:44 触发）：第 127 轮压住它的是项目会话
  22:40:34 的写入。只要 poller 游标在前进，当前判据也不会重启它。

### W13：2026-11-19T12:51:40Z 游标冻结（当前判据）

```text
| window | freeze | threshold | first restart | latency | restarts | verdict |
|---|---|---:|---|---:|---:|---|
| W13 (current rule) | 12:51:40 | 13:11:40 | 13:13:58 | 22 min | 2 (600s apart) | pass |
```

- 输入是 owner 报的真实序列：游标停在 12:51:40Z，state 是 `562 1795081611 0 1795084914`
  （`armed=0`），rowid 562 不变；tick 相位取 live `actions.log` 的 12:53:58Z + 5 分钟。
- **反事实**：12:57:42Z 的手动重启被移除，游标与 rowid 保持在冻结值。真实冻结只持续 5m54s，
  所以这不是“观测到 20 分钟停摆”，而是把那段冻结延续下去，验证第 134 轮判据的行为。
- 结果：12:53:58Z（`poll_age=2m`）到 13:08:58Z（`poll_age=17m`）都 skip；**13:13:58Z**
  （`poll_age=22m`，20 分钟阈值后的第一个 tick）重启，冻结后 **22m18s**，且没有新 trigger。
  重启后游标仍冻结 → `restart-ineffective`；13:18:58Z 因 600s 退避 skip，13:23:58Z 才再试一次。
- 复跑：`DSH_RESTARTER_SCRIPT=$PWD/orchestrate/dispatch_restarter.sh sh orchestrate/dispatch_restarter_replay.sh`。

## 5. 边界（简单换来的代价）

1. **游标停 ≠ 一定是 poller 卡死**：游标只在 `pollNotifications` 成功后写，所以 GitHub API 连续失败
   （token 掉了、网络断了）也会让游标停住；重启救不了，这时会记 `restart-ineffective` 并每 ~10 分钟
   重试一次，日志里能看出来。游标读不到（DB 不可读 / 缺 key）时不重启：无法证明停摆。
2. **判据不看 worker 会话**：poller 停摆 20 分钟时，即使有 worker 正在写也会重启，从而中断同进程的
   worker（包括 ane-weave）。正在跑长任务、不希望被打断就先 `touch` kill switch。
3. **重启失败按时间重试**：`restart-ineffective` / `restart-failed` 都只写 `restarted=now`，不重新
   武装；故障不是重启能修的时候，它每 ~10 分钟杀一次，介意就 `touch` kill switch。
4. **进程级**：重启 dsh 会同时中断同进程的 ane-weave；判据只读 engine-tailor 的 DB。
5. **主机路径固定**：`/Users/haiyan-mini/...`；换机器要改重启命令。
6. 不解释“为什么 poller 会卡”；本工具只做恢复 + 一次重启后的自证，不诊断。一轮 5–7 分钟的
   poller 延迟（220 个 subscribed thread）是已知来源，修它属于 dsh-superagent 侧，不在本脚本内。

## 6. 回退

```sh
tmux kill-session -t restarter
touch ~/.dsh/state/multi-sa/STOP-DISPATCH-RESTARTER
rm -f ~/.local/bin/dispatch_restarter.sh
```

状态/日志保留；`dispatch_health.sh` 未被修改。
