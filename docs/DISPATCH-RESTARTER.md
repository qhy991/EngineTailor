# 派单通道重启器（dispatch restarter）

第 127 轮（#559）建立，第 128 轮（#561）修两个真缺陷：dry-run 不再写 state；skip 判据只认
worker 会话，不再被 `msa-orchestrator` 项目会话压住。`orchestrate/dispatch_health.sh` 回答
“通道现在怎么样”；本工具只回答**“现在该不该把那三行重启命令跑一遍”**。它故意只有一个判据、
一条 SQL、一个 tmux 循环：没有 Python，没有 SQLite 状态机。

**现状（2026-11-19 02:09 +08 安装；第 128 轮 03:08 +08 换成修复副本）：已安装。** tmux session `restarter`，每 5 分钟 tick；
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
   - `find ~/.dsh/sessions -name '*.zstd' -mmin -20 \( -path '*/msa-worker-*/*' -o -path '*/--Users-*-EngineTailor-*/*' \) | head -1`
     为空（20 分钟内没有 **worker** 会话写入）。`msa-orchestrator-*` 项目状态会话不算，
     它由 dsh 主进程周期性写，通道停摆时也写；
   - `now - restarted >= 600`（重启后 10 分钟退避）。
4. 重启后 `armed=0`，直到 `max(rowid)` 再次变化才重新 arm。这是“不重复触发”的实现：
   一次停摆 / 一次安静期最多一次重启，不会每 30 分钟循环杀。
5. kill switch 存在 → 只记 `disabled`，什么都不做。
6. 每个 tick 一行日志：UTC 时间、当时 `max(rowid)`、距上次变化的分钟数、`armed`、`action`。

实现是 `orchestrate/dispatch_restarter.sh`，**26 行**（`wc -l`，第 128 轮加了 2 行：worker 过滤与 dry-run 判断）。

### 为什么用会话文件 mtime，而不是 session.lock

#515 已证明锁由 dsh 主进程持有：worker 58 分钟不写一个字节，锁仍在。`find ... -mmin -20`
看的是**文件最后写入时间**，反映真实进展；它仍有自己的盲区（见 §5）。

### 哪些会话算“有人在写”（第 128 轮的取证）

`~/.dsh/sessions/` 下有 253 个项目目录，但只有两类路径代表真实 worker：`msa-worker-*`
会话目录，以及 `--Users-*-EngineTailor-*` 工单目录。`--Users-*-.dsh-state-*-projects-*`
下的 `msa-orchestrator-*` 是**项目状态会话**，dsh 主进程即使派单通道卡住也会写它。

2026-11-19 的停摆就是被它压住的：

```text
18:44:20Z tick  find -mmin -20 唯一命中:
  ~/.dsh/sessions/--Users-haiyan-mini-.dsh-state-multi-sa-projects-engine-tailor--/
    msa-orchestrator-0857d8b61444efdbd41567cf7bcc092f/session.v4.jsonl.zstd
  最后 JSONL time = 18:31:07Z（13m13s 前）→ 命中
  同时 shell-channel-heal worker 最后写 18:23:39Z（20m41s 前）→ 不命中
18:49:20Z tick  同一文件 18m13s 前 → 仍命中
18:53:31Z tick  同一文件 22m24s 前 → 不命中 → dry-run 判 would-restart
```

`find -mmin -20` 在 BSD find 上确实把 20m41s 排除、13m 与 18m 收下（本轮实测）。所以旧判据
不是“可能抓到项目会话”，而是**恰恰抓到了它**：两个该重启的 tick 都因一次 18:31:07Z 的
`agent/inbox/spliced`（#560 合并通知）而 skip。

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

### dry-run 是只读的（第 128 轮修复）

```sh
DSH_RESTARTER_DRY_RUN=1 sh orchestrate/dispatch_restarter.sh
```

只判一次并追加一行 `action=skip|disabled|would-restart` 到 `actions.log`；**不创建、不改写
`state`**，也不 arm 新的 episode。第 127 轮的实现会把 `armed` 清 0、`restarted` 设为 now，
一次 dry-run 就把真实 restarter 解除武装；第 128 轮把 state 写入放在 dry-run 分支之外。

## 4. 11 个历史窗口 + 第 128 轮真实停摆的回放

方法：从 live `orchestrator.sqlite` 读 `trigger_thread` 的 `(rowid, at)`；从每个 session
`*.zstd` 的 JSONL `time` 字段恢复真实写入时刻（不是只看现在的 mtime）；按 5 分钟 tick 重放判据。
第 128 轮起只解压 worker 会话（与运行时判据同一 pathspec），并对 W12 使用当时真实的 tick 相位
（18:24:20Z 起每 5 分钟）。`orchestrate/dispatch_restarter_replay.sh` 可重跑，`REPLAY PASS` 才退出 0。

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
  所有窗口仍是“最后 worker 进展 + 20–25 分钟”且各 1 次重启，`REPLAY PASS`。
- **跳过样本**：20:26:52–21:01:07 期间 `tests-hang-fix` worker 一直在写（最后 21:01:05），
  判据 0 次重启——这是“worker 正在写时不杀”的真实样本。
- **IDLE 安静窗口现在会重启一次**（worker 最后写 22:35:28，22:55:44 触发）：第 127 轮压住它的是
  项目会话 22:40:34 的写入，本来就不是 worker 活动。这是 §5.1 已经写明的“纯空闲也可能重启一次”
  的代价；`armed=0` 保证一次安静期只重启一次。

## 5. 边界（简单换来的代价）

1. **分不清“通道停了”和“没人派单”**：`max(rowid)` 20 分钟不动 + 没有 worker 写，就重启。
   一次安静期最多一次（`armed` 只在 rowid 变化后重置），所以不会每 30 分钟循环杀；
   但一次纯空闲仍可能被重启一次（复现表 IDLE 行：22:35:28 后无 worker 写，22:55:44 重启一次）。
   第 128 轮之后项目会话的写入不再把这种空闲误报成“还有活”。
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
