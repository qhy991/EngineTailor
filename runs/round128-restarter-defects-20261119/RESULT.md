---
slug: round128-restarter-defects-20261119
issue: 561
round: 128
kind: 派单通道自愈（shell restarter 两个真缺陷；零设备）
device_runs: 0
base: 90cc286b
branch: agent/restarter-defects-5fb8caf53868
verdict: DONE（dry-run 只读 + worker-only 判据 + 12 窗口回放 + 真 tick；已换 live 副本）
summary: dry-run 不再创建/改写 state（一次 dry-run 解除武装的缺陷）；skip 判据只认 msa-worker-* / --Users-*-EngineTailor-* 会话，18:31:07Z 的项目会话（agent/inbox/spliced，#560 合并通知）不再压住 18:44:20Z 的重启；用真实 tick 相位回放 02:23:05 停摆，18:44:20Z 在 owner 要求的窗口内触发一次重启。26 行 shell，8 条回归测试，REPLAY PASS，live 真 tick 验证 state 语义。
date: 2026-11-19
---

# RESULT — #561 第 128 轮：restarter 的 dry-run 写 state 与 skip 判据误抓项目会话

> 零设备：只读 `orchestrator.sqlite`、读 session 文件、tmux；未加载模型、未取 Metal/CUDA 锁、
> 未改 `dispatch_health.sh`、未改 dsh/模型配置。

## 0. 结论

1. **缺陷 1 修复**：`DSH_RESTARTER_DRY_RUN=1` 现在只追加日志，不创建、不改写 `state`。
   修复前一次 dry-run 会写入 `armed=0`、`restarted=now`，把真实 restarter 解除武装。
   回归测试 3 条（would-restart 不改 state / 新 rowid 不 arm / 缺 state 不创建）。
2. **缺陷 2 是确证缺陷，不是“可能”**：2026-11-19 02:44:20 与 02:49:20（=18:44:20Z/18:49:20Z）
   两个 tick 的 `find -mmin -20` 唯一命中是**项目会话**
   `.../projects/engine-tailor/msa-orchestrator-0857d8b61444efdbd41567cf7bcc092f/session.v4.jsonl.zstd`
   （最后写入 18:31:07Z，13m13s / 18m13s 前）；worker `shell-channel-heal` 最后写 18:23:39Z，
   当时 20m41s，BSD find 不收。判据现在只认 `msa-worker-*` / `--Users-*-EngineTailor-*` 会话。
3. **真实序列回放**：02:23:05 停摆（rowid 538，worker 最后写 02:23:39）→ **02:44:20 触发 1 次重启**
   （owner 要求 02:43–02:48 窗口内）；旧判据同一 tick 与 02:49:20 都 skip，最早 02:54:20 才重启。
   11 个历史窗口 + W12 + SKIP 样本 + IDLE 样本全部 `REPLAY PASS`。
4. **实现 26 行**（第 127 轮 24 行 + 2 行：worker 过滤、dry-run 判断；仍 ≤30 行，无 Python）。
5. **Live**：新脚本已装到 `~/.local/bin/dispatch_restarter.sh`（sha256 与 tracked 一致）；
   live dry-run 前后 state 的 sha256 与 mtime 均不变；真 tick（非 dry-run）在 19:08:32Z 写 state
   `540 1795028661 1 0`、`action=skip age=4m`，dsh/tmux 未重启，state 语义正确。

## 1. 缺陷 2 的现场证据（哪个文件、mtime）

```text
$ find ~/.dsh/sessions -name '*.zstd' -mmin -20      # 旧判据（18:44:20Z tick）
~/.dsh/sessions/--Users-haiyan-mini-.dsh-state-multi-sa-projects-engine-tailor--/
  msa-orchestrator-0857d8b61444efdbd41567cf7bcc092f/session.v4.jsonl.zstd
```

- 该文件 mtime / 最后 JSONL `time` = **2026-11-19 02:31:07 +08（18:31:07Z）**。它不是 worker：
  路径前缀是 `--Users-*-.dsh-state-*-projects-engine-tailor--`，会话名是 `msa-orchestrator-*`。
  记录内容是 `agent/inbox/spliced`，插入 #560 的 `ticket_ended`（#560 于 18:23:34Z 合并）。
- tick 18:44:20Z：距 18:31:07Z = 13m13s < 20m → 命中 → skip。
- tick 18:49:20Z：18m13s < 20m → 仍命中 → skip。
- tick 18:53:31Z：22m24s > 20m → 不命中 → 该 tick 的 dry-run 判 `would-restart`（日志吻合）。
- 同时 online worker `--Users-*-EngineTailor-shell-channel-heal-*` 的 session 最后写
  18:23:39Z：18:44:20Z 时 20m41s，BSD `find -mmin -20` **不匹配**（本轮用临时文件实测：
  20m41s 排除，13m/18m 收下）。所以旧判据不是“可能抓到项目会话”，是**只抓到了它**。
- 18:31:07Z 这次项目会话写入解释了为什么 restarter 在 18:44/18:49 认为“最近 20 分钟有写入”；
  owner 在 18:53 复查时它已超过 20 分钟，所以看到的是 0 个。

## 2. 缺陷 1 的前后对照（同一 fixture，旧脚本 vs 新脚本）

用旧脚本 `git show HEAD:orchestrate/dispatch_restarter.sh`（24 行）与新脚本跑同一个临时
HOME（fake DB + fake sessions），`DSH_RESTARTER_DRY_RUN=1`：

```text
CASE A：没有新鲜会话 → would-restart
  old  state: 538 1795027631 0 1795028891   ← armed 被清 0，restarted=now（解除武装）
  new  state: 538 1795027631 1 0            ← 原样
  old/new action: would-restart

CASE B：项目会话 13m、worker 21m（真实 18:44:20Z 形状）
  old  action: skip                          ← 项目会话命中
  new  action: would-restart                 ← 只认 worker
```

Live 也复核了缺陷 1：live dry-run 前后 `state` sha256 都是
`37fb50fc7ad7fb973f2e68c15c2c1825a893e12fb56708a2e0a270a7f02a792e`，mtime 都是 03:04:21。

## 3. 修复

`orchestrate/dispatch_restarter.sh`（26 行，`wc -l`）：

- state 创建与写入都加 `[ "$dry" = 1 ] ||`：dry-run 不创建、不改写 state，也不 arm episode；
- 活跃 worker 判据改成与运行时同一 pathspec：
  `find ~/.dsh/sessions -type f -name '*.zstd' -mmin -20 \( -path '*/msa-worker-*/*' -o -path '*/--Users-*-EngineTailor-*/*' \)`
  —— `msa-orchestrator-*` 项目会话不再计入；`msa-worker-*` 覆盖所有项目（重启 dsh 同样会中断
  ane-weave worker），`--Users-*-EngineTailor-*` 覆盖工单目录；
- 其余判据、kill switch、10 分钟退避、一次停止一次重启的 `armed` 语义未变。

`orchestrate/dispatch_restarter_replay.sh`：

- 恢复写入时刻时用同一 worker-only pathspec（不再把项目会话的 `time` 当进展）；
- 新增 W12（02:23:05 → 02:53:39 的 today 真实窗口）；
- 新增可选的第 7 列 tick anchor，W12 用真实相位 02:24:20 起每 5 分钟（旧窗口留空，行为不变）。

## 4. 回放（`./orchestrate/dispatch_restarter_replay.sh` → `REPLAY PASS`）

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
| IDLE (quiet gap) | 22:00:44 | 22:35:28 | 22:55:44 | 20 min | 1 | pass |
```

- W12 是 owner 本轮报的现场：last trigger 18:23:05Z，worker 最后写 18:23:39Z；
  修复后 18:44:20Z 触发一次，落在 owner 要求的 18:43–18:48 窗口内。
- 历史窗口的 `last progress` 比第 127 轮更早，因为项目会话写入不再算进展；所有窗口仍是
  “最后 worker 进展 + 20–25 分钟”、各 1 次重启。
- **SKIP 样本**仍是 0 次重启（`tests-hang-fix` worker 写到 21:01:05）。
- **IDLE 安静窗口现在会重启一次**（worker 最后写 22:35:28 → 22:55:44）：第 127 轮压住它的
  22:40:34 写入是项目会话，本来就不是 worker。纯空闲重启一次是 §5.1 的已知代价，`armed=0`
  保证一次安静期只重启一次。

## 5. 测试与检查

- `python3 -m unittest tests.test_dispatch_restarter -v` → **8 tests OK**
  （dry-run 三种不改 state；真实 18:44:20Z 形状从 skip 变 would-restart；新鲜 worker 仍 skip；
  其他项目 worker 仍计数；真 tick 的 arm/backoff state 语义）。
- `git ls-files '*.sh' | xargs bash -n` → 全部通过；`sh -n` 两个 restarter 脚本通过。
- `./orchestrate/dispatch_restarter_replay.sh` → `REPLAY PASS`（12 stalls, 4 owner-confirmed）。
- 本地 `python3` 是 3.9，`tests/test_dispatch_health.py` 在 3.9 上因 `str | None` 报错，
  这是既有环境限制（CI 用 3.11）；本轮新增测试避免 PEP 604，单独运行通过。
- **CI 目前没有 runner**：`smoke` 与 `issue-contract` 的 job 都是 0 steps、`runner_name` 为空、
  2–3 秒失败；同一个仓库的上一轮 PR #560 和 18:23:37Z 的 `main` push 也以同样方式失败，
  所以这是环境问题，不是本 PR 的失败。`issue-contract` 的校验逻辑已在本机对 PR #563 body 与
  issue #561 跑过：`owning_issue=#561 blocks=[] blocked_by=[]`（通过）。动作合并需要人。

## 6. Live 安装与真 tick

```text
installed before: caff1165905f4ef56971349cc68942d50bee57dff215d22736fb2d87544125cd
tracked:          ecf8daf28fd197ba6005fe4a03148de4124d02add1b55f721c41d0a3291c508b
installed after:  ecf8daf28fd197ba6005fe4a03148de4124d02add1b55f721c41d0a3291c508b

live dry-run:  state sha 37fb50... before == after; mtime 03:04:21 不变
real tick:     2026-11-18T19:08:32Z rowid=540 age=4m armed=1 action=skip
               state 540 1795028661 1 0（changed 保留，armed=1，restarted=0）
               state mtime 03:08:32；tmux restarter / dsh-multi-sa 都 alive
```

这是真 tick（非 dry-run）：它确实写了 state（mtime 更新），但因 rowid 未变且本 worker 会话新鲜，
正确 skip；没有重启 dsh。

## 7. 未解决 / 边界

1. `max(rowid)` 20 分钟不动 + 没有 worker 写，仍分不清“通道停了”和“没人派单”；一次纯空闲
   会重启一次（IDLE 回放），`armed=0` 保证不循环杀。这是 #559 选择的简单判据的代价。
2. 20 分钟不写 ≠ worker 不在跑：长工具调用/长测试仍可能被当成没有活；跑长静默命令先
   `touch STOP-DISPATCH-RESTARTER`。本轮未改这条。
3. 重启失败且无新 trigger 时 `armed` 不会重置，脚本不会重试；需要人看日志。
4. 只改了 restarter 的判据与 state 写入；没有改 `dispatch_health.sh`、dsh/模型配置、
   重启三行命令或 tmux 拓扑。
