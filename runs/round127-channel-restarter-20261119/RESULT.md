---
slug: round127-channel-restarter-20261119
issue: 559
round: 127
kind: 派单通道自愈（30 行 shell；零设备）
device_runs: 0
base: 04c88adc
branch: agent/shell-channel-heal-9b5faaeba81c
verdict: DONE（24 行 shell + 11 次停摆回放 + worker-active 跳过样本；tmux `restarter` 已装）
summary: 按 owner 的“故意很笨”判据实现 dispatch_restarter.sh——只查 max(rowid) 与 .dsh/sessions/*.zstd 的 mtime，20 分钟无进展且无会话写入才重启；kill switch、10 分钟退避、每次一行日志、一次停摆只重启一次（armed 由 rowid 变化重置）。用今天 11 个停摆窗口 + 1 个 worker-active 跳过样本回放，延迟 20–25 分钟。
date: 2026-11-19
---

# RESULT — #559 第 127 轮：30 行 shell 的通道重启器

> 零设备：只读 `orchestrator.sqlite`、读 session 文件、tmux；未加载模型、未取 Metal/CUDA 锁、
> 未改 `dispatch_health.sh`、未改 dsh/模型配置。

## 0. 结论

1. **判据只有两个量**：`select max(rowid) from trigger_thread` 20 分钟不动，且
   `find ~/.dsh/sessions -name '*.zstd' -mmin -20` 为空 → 重启。没有 Python、没有 SQLite 状态机。
2. **实现 24 行**（`wc -l orchestrate/dispatch_restarter.sh` = 24），kill switch / 10 分钟退避 /
   每次 tick 一行日志齐全。
3. **今天 11 个停摆窗口回放全部 PASS**：每个窗口恰 1 次重启，延迟 = 最后进展 + 20–25 分钟；
   3 个窗口（W3/W5/W10）在 owner 手动重启后 1–7 分钟才到 20 分钟阈值，其余 8 个在
   owner 动手前就触发。
4. **正确跳过样本**：20:26:52–21:01:07 的 gap 里 `tests-hang-fix` worker 写到 21:01:05，
   判据 0 次重启。
5. **已安装**：tmux session `restarter`（5 分钟 tick）+ 稳定副本
   `~/.local/bin/dispatch_restarter.sh`； kill switch 实测 `action=disabled`。

## 1. 实现

`orchestrate/dispatch_restarter.sh`（24 行）：

- 每 tick 一次只读 SQL：`select max(rowid) from trigger_thread`；
- state 文件只有 4 个数：`rowid changed armed restarted`；
- rowid 变了 → `changed=now`、`armed=1`；
- 只有 `armed=1` 且 `now-changed>=1200` 且 `now-restarted>=600` 且 20 分钟内没有
  `.zstd` 写入 → 重启；
- 重启后 `armed=0`，直到 rowid 再次变化才重新 arm（一次停摆一次重启，**不重复触发**）；
- kill switch `~/.dsh/state/multi-sa/STOP-DISPATCH-RESTARTER` 存在 → `action=disabled`；
- 日志 `~/.dsh/state/multi-sa/dispatch-restarter/actions.log` 每行：
  UTC 时间、`rowid=`、`age=<n>m`、`armed=`、`action=skip|disabled|would-restart|restart`。

重启动作就是 owner 的三行（`pkill -INT` 而非 `-9`）：

```sh
pkill -INT -f 'lib/bin.js --profile multi-sa'
/opt/homebrew/bin/tmux kill-session -t =dsh-multi-sa 2>/dev/null || true
/opt/homebrew/bin/tmux new-session -d -s dsh-multi-sa -c /Users/haiyan-mini/src/multi-superagent \
  'umask 077; exec /Users/haiyan-mini/.local/bin/dsh --profile multi-sa --no-open \
   >> /Users/haiyan-mini/src/multi-superagent/.artifacts/multi-sa-$(date +%Y%m%d-%H%M%S).log 2>&1'
```

## 2. 今天 11 次停摆的回放

方法：live DB 的 `(rowid, at)` + 每个 session `*.zstd` 的 JSONL `time` 字段恢复真实写入时刻；
5 分钟 tick 重放。`orchestrate/dispatch_restarter_replay.sh`（88 行，shell+awk，无 Python）
输出如下并 `REPLAY PASS`：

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

- W9/W10/W11 有 owner 评论“第 9/10/11 次”确认（12:26:52Z、13:55:17Z、15:55:14Z）；
  W1–W8 由当天 trigger gap 重建，没有逐条 owner 记录（有准确时间可替换 fixture 重跑）。
- 8/11 在 owner 手动重启前触发；W3/W5/W10 在 owner 重启后 1–7 分钟才到 20 分钟阈值
  （owner 在 17–19 分钟就动手了），延迟仍是最后进展 + 20–25 分钟。
- **跳过样本**：`tests-hang-fix` 的 session 记录一直写到 21:01:05，20:26:52–21:01:07
  的 gap 判据 0 次重启。它不是锁，是文件 mtime。

## 3. Live 安装与验证

```text
$ tmux ls
dsh-multi-sa: 1 windows (created Wed Nov 18 23:54:42 2026)
qwenchainb: 1 windows (created Tue Nov 17 23:37:08 2026)
restarter: 1 windows (created Thu Nov 19 02:09:18 2026)

$ tail -3 ~/.dsh/state/multi-sa/dispatch-restarter/actions.log
2026-11-18T18:09:19Z rowid=537 age=0m armed=1 action=disabled   # kill switch on (install)
2026-11-18T18:09:26Z rowid=537 age=0m armed=1 action=skip       # live dry-run, active worker
2026-11-18T18:09:26Z rowid=537 age=0m armed=1 action=disabled   # kill switch test
2026-11-18T18:14:19Z rowid=537 age=5m armed=1 action=skip       # loop tick, active worker
```

- 安装时先 `touch STOP-DISPATCH-RESTARTER`，首 tick 只记 `disabled`；
- 删除 kill switch 后手工 tick 一次，因本 worker 会话在写 → `skip`；
- 再 touch → `disabled`；删除后 tmux `restarter` 继续每 5 分钟 tick；
- 状态文件 `537 1795025359 1 0`；kill switch 已移除（**已安装、已启用**）。

### 3.1 state 机自测（fake sqlite3/find + `DSH_RESTARTER_NOW`）

用临时 `HOME` + 假 `sqlite3`（echo rowid）+ 假 session mtime 驱动真实脚本，覆盖 live 里等不到的路径：

```text
arm only:                       rowid 0->10, no session      -> skip, armed=1
+20m, no session:               rowid unchanged             -> would-restart, armed=0
+25m (no re-arm):               rowid unchanged             -> skip
rowid 10->11:                   changed=now                 -> armed=1
+20m:                           no session                  -> would-restart
kill switch (armed=1, age=20):                              -> disabled
backoff 5m (armed=1, age=20):                               -> skip
backoff 11m (armed=1, age=20):                              -> would-restart
active session (age=20):                                    -> skip
unreadable DB:                                              -> rowid=? skip (fail closed)
```

`pkill`/`tmux` 在自测里走 `DSH_RESTARTER_DRY_RUN=1`，没有执行；live 只做了 kill switch 与 skip，
上表后 4 行是 fake 环境里对 would-restart 的压制/放行，真正的重启命令没有人为触发
（`device_runs: 0`，实际重启 0 次）。

## 4. 边界

1. 分不清“通道停了”和“没人派单”：`max(rowid)` 20 分钟不动 + 没人写就重启；一次安静期最多一次
   （`armed` 由 rowid 变化重置），不会每 30 分钟循环杀。
2. 20 分钟不写 ≠ worker 不在跑：长工具调用/长测试可能 20 分钟不写 session 文件；要跑
   >20 分钟的静默命令先 `touch` kill switch。这是 #515 的同一个盲区，只是从锁换成 mtime。
3. 重启失败不会重试：如果重启后 poller 仍不工作且没有新 trigger（rowid 不变），`armed` 不会重置；
   需要人看日志/手动处理。
4. 进程级：重启 dsh 会同时中断同进程的 ane-weave；判据只读 engine-tailor DB。
5. 主机路径固定（`/Users/haiyan-mini/...`）；换机器要改重启命令。
6. 不诊断“为什么 poller 会卡”，只做恢复。

## 5. 改动文件

- `orchestrate/dispatch_restarter.sh`（新，24 行）— 判据/重启/退避/日志/kill switch
- `orchestrate/dispatch_restarter_replay.sh`（新，88 行）— 11 次停摆 + skip 样本回放
- `docs/DISPATCH-RESTARTER.md`（新）— 判据、部署、回放、边界、回退
- `docs/DISPATCH-WATCHDOG.md` — 状态行指向新工具（仍不装 launchd）
- `base-manifest.paths` — 两个 orchestrate 新文件分类
- `runs/round127-channel-restarter-20261119/RESULT.md`、`META.md`
- `EXPERIENCE.md` — 本轮一条

**未改** `orchestrate/dispatch_health.sh`（sha256 见 META）、dsh/模型配置、gate/oracle。

## 6. 验证命令

```sh
wc -l orchestrate/dispatch_restarter.sh     # 24
sh -n orchestrate/dispatch_restarter.sh && bash -n orchestrate/dispatch_restarter.sh
sh -n orchestrate/dispatch_restarter_replay.sh
./orchestrate/dispatch_restarter_replay.sh  # REPLAY PASS
tmux has-session -t restarter && tail -1 ~/.dsh/state/multi-sa/dispatch-restarter/actions.log
```

## 6.1 CI

`issue-contract` 与 `smoke` 两个 job 都是 **0 steps / 2–3 s failure**（GitHub Actions runner 未启动，
与本仓 #530/#534 记录的账户/额度问题相同），因此它们没有执行本 PR 的检查；这不是本单的代码失败。
本单的验证是上面的本地命令 + live tick。

## 7. 纪律

- 零设备：`device_runs: 0`；只读 sqlite（`mode=ro`）、只读 session 文件、tmux；
- 未改 `dispatch_health.sh`、未改模型配置、未改 gate/oracle；
- 实际重启 0 次（安装/验证阶段用 kill switch + dry-run）。
