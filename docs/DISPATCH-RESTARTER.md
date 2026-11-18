# 派单通道重启器（dispatch restarter）

第 127 轮（#559）。`orchestrate/dispatch_health.sh` 回答“通道现在怎么样”；本工具只回答
**“现在该不该把那三行重启命令跑一遍”**。它故意只有一个判据、一条 SQL、一个 tmux 循环：
没有 Python，没有 SQLite 状态机。

**现状（2026-11-19 02:09 +08）：已安装。** tmux session `restarter`，每 5 分钟 tick；
稳定副本 `~/.local/bin/dispatch_restarter.sh`；状态/日志在
`~/.dsh/state/multi-sa/dispatch-restarter/`；kill switch 是
`~/.dsh/state/multi-sa/STOP-DISPATCH-RESTARTER`。

## 1. 判据（只有一个）

每个 5 分钟 tick：

1. 只读地执行一次 `select max(rowid) from trigger_thread`。
2. 与 state 里的 rowid 比较：变了 → `changed=now`、`armed=1`；没变 → 保留。
3. **同时满足**才重启：
   - `armed=1`（这个“没有进展”的 episode 还没有重启过）；
   - `now - changed >= 1200`（20 分钟没有新 trigger）；
   - `find ~/.dsh/sessions -name '*.zstd' -mmin -20 | head -1` 为空（20 分钟内没有会话写入）；
   - `now - restarted >= 600`（重启后 10 分钟退避）。
4. 重启后 `armed=0`，直到 `max(rowid)` 再次变化才重新 arm。这是“不重复触发”的实现：
   一次停摆 / 一次安静期最多一次重启，不会每 30 分钟循环杀。
5. kill switch 存在 → 只记 `disabled`，什么都不做。
6. 每个 tick 一行日志：UTC 时间、当时 `max(rowid)`、距上次变化的分钟数、`armed`、`action`。

实现是 `orchestrate/dispatch_restarter.sh`，**24 行**（`wc -l`）。

### 为什么用会话文件 mtime，而不是 session.lock

#515 已证明锁由 dsh 主进程持有：worker 58 分钟不写一个字节，锁仍在。`find ... -mmin -20`
看的是**文件最后写入时间**，反映真实进展；它仍有自己的盲区（见 §5）。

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
不要放 launchd（#516 的环境差异）。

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

## 4. 今天 11 次停摆的回放

方法：从 live `orchestrator.sqlite` 读 `trigger_thread` 的 `(rowid, at)`；从每个 session
`*.zstd` 的 JSONL `time` 字段恢复真实写入时刻（不是只看现在的 mtime）；按 5 分钟 tick 重放判据。
`orchestrate/dispatch_restarter_replay.sh` 可重跑，`REPLAY PASS` 才退出 0。

```text
| window | stall start | last progress | first restart | latency | restarts | verdict |
|---|---|---|---|---:|---:|---|
| W1 (inferred) | 05:23:31 | 05:27:06 | 05:48:31 | 21 min | 1 | pass |
| W2 (inferred) | 07:23:39 | 07:27:25 | 07:48:39 | 21 min | 1 | pass |
| W3 (inferred) | 09:04:32 | 09:29:56 | 09:54:32 | 24 min | 1 | pass, projected after recovery |
| W4 (inferred) | 10:34:39 | 11:05:10 | 11:29:39 | 24 min | 1 | pass |
| W5 (inferred) | 12:00:52 | 13:05:42 | 13:25:52 | 20 min | 1 | pass, projected after recovery |
| W6 (inferred) | 14:58:25 | 15:26:54 | 15:48:25 | 21 min | 1 | pass |
| W7 (inferred) | 16:00:27 | 16:58:45 | 17:20:27 | 21 min | 1 | pass |
| W8 (inferred) | 17:55:28 | 17:58:37 | 18:20:28 | 21 min | 1 | pass |
| W9 (confirmed #9) | 19:37:54 | 19:37:54 | 19:57:54 | 20 min | 1 | pass |
| W10 (confirmed #10) | 21:24:00 | 21:36:12 | 21:59:00 | 22 min | 1 | pass, projected after recovery |
| W11 (confirmed #11) | 23:24:07 | 23:30:53 | 23:54:07 | 23 min | 1 | pass |
| SKIP (worker active) | 20:26:52 | 21:01:05 | - | - min | 0 | skip (no restart) |
| IDLE (quiet gap) | 22:00:44 | 22:40:34 | - | - min | 0 | skip (no restart) |
```

- #9（19:37→20:26）、#10（21:24→21:55）、#11（23:24→23:55）有 owner 的“第 9/10/11 次”评论确认；
  前 8 个窗口从当天 trigger gap 重建（没有逐条 owner 记录），有准确时间可直接替换。
- 8/11 在 owner 手动重启前就会触发；3/11（W3/W5/W10）在 owner 重启后 1–7 分钟才到 20 分钟阈值
  （owner 在 17–19 分钟就动手了）。所有 11 个的延迟都是“最后进展 + 20–25 分钟”。
- **跳过样本**：20:26:52–21:01:07 期间 `tests-hang-fix` worker 一直在写（最后 21:01:05），
  判据 0 次重启——这是“worker 正在写时不杀”的真实样本。
- 22:00–23:00 的安静窗口有 worker 写到 22:40:34，所以也没有重启；它不是“空闲 20 分钟”的样本。

## 5. 边界（简单换来的代价）

1. **分不清“通道停了”和“没人派单”**：`max(rowid)` 20 分钟不动 + 没人写，就重启。
   一次安静期最多一次（`armed` 只在 rowid 变化后重置），所以不会每 30 分钟循环杀；
   但一次纯空闲仍可能被重启一次。
2. **20 分钟不写 ≠ worker 不在跑**：长工具调用 / 长测试可以 20 分钟不写 session 文件，
   这时会被当成没有活。要跑 >20 分钟的静默命令，先 `touch` kill switch。这是 #515 的同一个盲区，
   只是从“锁”换成了“mtime”。
3. **重启失败不会重试**：如果重启后 poller 仍不工作、又没有新 trigger（`max(rowid)` 不变），
   `armed` 不会重置，脚本不会再杀。需要人看日志/手动处理。这是“一次停摆一次重启”的代价。
4. **进程级**：重启 dsh 会同时中断同进程的 ane-weave；判据只读 engine-tailor 的 DB。
5. **主机路径固定**：`/Users/haiyan-mini/...`；换机器要改重启命令。
6. 不解释“为什么 poller 会卡”；本工具只做恢复，不诊断。

## 6. 回退

```sh
tmux kill-session -t restarter
touch ~/.dsh/state/multi-sa/STOP-DISPATCH-RESTARTER
rm -f ~/.local/bin/dispatch_restarter.sh
```

状态/日志保留；`dispatch_health.sh` 未被修改。
