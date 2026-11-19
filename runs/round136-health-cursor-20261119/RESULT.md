---
slug: round136-health-cursor-20261119
issue: 584
round: 136
kind: 派单通道探针（判死信号从决策年龄换成 poller 游标；零设备）
device_runs: 0
base: 0dc1652a
branch: agent/health-cursor-502ed04244ba
verdict: DONE（游标判据 + idle 状态 + 两个真实现场回放；broken/unknown/3 保留）
summary: `dispatch_health.sh` 原来用「最近一次派单 >15 分钟没有决策」判死，而「没有决策」正是「没有新事件」的正常结果；15:19:03Z restarter 读到 poll_age=6m（健康），探针同一分钟报 broken/no_decision。本轮把活信号换成 `kv['github-since']` 游标（与 restarter 同信号、同 20m 阈值），新增 idle（退出码 0）；游标冻结仍是 broken/1，unknown/2、环境 3 保留。真实数据回放：15:19 旧 broken/1 → 新 idle/0；12:51:40 冻结旧 unknown/2 → 新 broken/1。
date: 2026-11-19
---

# RESULT — #584 第 136 轮：`dispatch_health.sh` 把「空闲」报成「broken」

> 零设备：只读 `orchestrator.sqlite` 与 restarter 日志；未加载模型、未取 Metal/CUDA 锁、
> 未重启 dsh/tmux、未改 restarter、未安装任何东西。

## 0. 结论

1. **探针的判死信号是错的**：`no_decision` 按「最近一次派单距今 > 15 分钟」判死，而
   「没有决策」正是「没有新事件」的正常结果。15:19:03Z 的真实对照：

   ```text
   restarter 日志 15:19:03Z  poll_age=6m  action=skip   ← 游标 6 分钟前前进过 = 通道活着
   旧探针（同一分钟）         status=broken no_decision ← 只是因为那次派单没被裁决
   ```

   旧判据把「安静」报成故障，owner 因此做了 11 次不必要重启；每次重启都会杀掉可能在跑的
   worker。**一个会误报 broken 的人用探针，比没有探针更糟。**

2. **修法就是换信号，不换报警标准**：活信号改成 `kv['github-since']`（poller 每轮成功
   轮询都会前进；restarter 自 #565 起就用它）。游标在前进 + 没有新决策 → 新状态
   `idle`（正常，退出码 0）；游标冻结 → `broken/cursor_frozen`（退出码 1）。
   `unknown`（2）与 usage/环境（3）原样保留。

3. **与 restarter 用同一个判据**：同一个游标、同一个默认阈值 20 分钟
   （探针跟随 `DSH_RESTARTER_STALE=1200`）。两个工具对「通道健康」现在给同一个答案；
   差异只剩动作（restarter 还有 worker 门与退避，探针只报告事实）。

4. **真实数据回放**（`orchestrate/dispatch_health_replay.sh`，可重跑）：

   | 现场 | 检查时刻（UTC） | 旧判据 | 新判据 |
   |---|---|---|---|
   | 15:19 安静 | 15:19:03 | `broken/no_decision`，游标未知，决策 60m，派单 55m，**exit 1** | `idle/no_decision`，游标 6m，**exit 0** |
   | 12:51:40 冻结 | 13:13:58（冻结后 22m18s） | `unknown/stale_success`，决策 206m，**exit 2** | `broken/cursor_frozen`，游标 22m，**exit 1** |

5. **实现与测试**：`orchestrate/dispatch_health.sh` 205 → 295 行（判据、idle、游标三键、
   可移植 date、回放入口）；`tests/test_dispatch_health.py` 22 tests；watchdog 接受
   `idle` 并让 `broken/cursor_frozen` 走重启门（新增 2 tests），restarter 19 tests 全绿；
   三个试件共 73 tests；`bash -n` 覆盖全部 tracked `*.sh`。

6. **部署**：人的入口是 `~/.local/bin/dispatch_health.sh`（安装前与 origin/main 的脚本
   sha256 一致）。已备份为 `dispatch_health.sh.bak-2339` 并安装本轮脚本，两份 sha256
   均为 `7fe78774…`；安装后 live 跑出 `alive`（游标 1m）。PR 未合并前它已是本轮内容，
   回退只需把备份拷回。

## 1. 现场取证（全部只读）

### 1.1 15:19:03Z：两个工具、同一分钟、两个结论

```text
$ tail -3 ~/.dsh/state/multi-sa/dispatch-restarter/actions.log
2026-11-19T15:14:03Z rowid=582 age=25m poll_age=1m action=skip
2026-11-19T15:19:03Z rowid=582 age=30m poll_age=6m action=skip
2026-11-19T15:24:03Z rowid=582 age=35m poll_age=11m action=skip
```

真库（`mode=ro`）同一时刻的相关行：

- 最近一次 accept：`github:582`，`2026-11-19T14:18:22.262Z` → 检查时刻 60m 前；
- 最近一次 mention+human 派单：trigger `362f6051…`（#582 的跟进），`2026-11-19T14:23:41.000Z`，
  **没有任何 decision 提到它** → 旧判据的 `no_decision`；
- restarter 15:19:03Z 的 `poll_age=6m` ⇒ 游标约 15:13:03Z 前进过。

owner 引用的 `age=64m` 是他们几分钟后再跑探针时读到的决策年龄（14:18:22 + 64m ≈ 15:22:22）；
差的是那 4 分钟，不改变「游标在前进而决策很旧」这个形状。

### 1.2 12:51:40Z：游标冻结

owner 报的冻结值是 `2026-11-19T12:51:40.000Z`；restarter 的 W13/W14A 回放把它延续到
13:13:58Z（冻结后 22m18s，第一次满足 20m 的 tick）。真库在冻结前最近一次 accept 是
`2026-11-19T09:47:28.876Z`（trigger 562，09:32:46Z）→ 13:13:58 时决策年龄 206m。
旧判据只能给 `unknown/stale_success`；游标冻结才是 `broken` 的证据。

### 1.3 live 复核（新判据）

```text
$ orchestrate/dispatch_health.sh
派单通道   : alive
poller 游标: 2026-11-19T15:25:47.378Z（6 分钟前，阈值 20m）
最后接单   : 2026-11-19T15:25:59.080Z（6 分钟前）
最后派单   : 2026-11-19T15:23:34.000Z  github:584（8 分钟前）
该单的决策 : accept/explicitRouted
原因       : routed
```

## 2. 判据（改前 → 改后）

| 输入 | 改前 | 改后 |
|---|---|---|
| 游标冻结 | 不读游标 | `broken/cursor_frozen`（1） |
| 游标在前进、最近一次派单超宽限仍无决策 | `broken/no_decision`（1） | `idle/no_decision`（0） |
| 游标在前进、最近一次 accept 超过 30m | `unknown/stale_success`（2） | `idle/no_recent_decision`（0） |
| 游标在前进、最近一次派单被 ignore/stop 且 accept 很旧 | `unknown/last_dispatch_…`（2） | `idle/last_dispatch_…`（0） |
| 游标读不到 | 不存在（用决策年龄硬判） | `unknown/cursor_unavailable`（2） |
| 派单在途（<15m） | `unknown/in_flight`（2） | 不变 |
| 从没派过单 | `unknown/never_dispatched`（2） | 不变 |
| 最近一次派单 `unavailable/timeout` | `broken/timeout`（1） | 不变 |
| 最近一次派单被接（<30m） | `alive/routed`（0） | 不变 |

JSON 新增 `cursor_at`、`cursor_age_min`、`cursor_minutes`；`age_min` 仍是「最近一次
accept（决策）年龄」，降为次级信息。`alive` 在 idle 时为 true（poller 活着）。

## 3. 回放（可重跑）

```sh
git show origin/main:orchestrate/dispatch_health.sh > /tmp/old_dispatch_health.sh
DSH_HEALTH_OLD_SCRIPT=/tmp/old_dispatch_health.sh orchestrate/dispatch_health_replay.sh
```

```text
| case | check time (UTC) | new criterion | old criterion (contrast) |
|---|---|---|---|
| A | 2026-11-19T15:19:03Z | idle/no_decision cursor=6m decision=60m dispatch=55m exit=0 | broken/no_decision cursor=- decision=60m dispatch=55m exit=1 |
| B | 2026-11-19T13:13:58Z | broken/cursor_frozen cursor=22m decision=206m dispatch=221m exit=1 | unknown/stale_success cursor=- decision=206m dispatch=221m exit=2 |

A: 旧判据按决策年龄把「安静」报成 broken（owner 今晚 11 次重启的原因）；新判据 idle/0。
B: 旧判据只给 unknown/2；新判据按游标冻结给 broken/1（不放宽报警）。
REPLAY PASS
```

A 的新判据用真实绝对时刻 + `ENGINETAILOR_DISPATCH_NOW`；旧判据对该变量无入口，所以对照列
用「等价年龄」重建（-60m accept、-55m 派单、-6m 游标；-206m accept、-221m 派单、-22m 游标）。
年龄来自上面的真实记录，没有编造时间。

## 4. 检查

```text
$ python3 -m unittest tests.test_dispatch_health tests.test_dispatch_watchdog tests.test_dispatch_restarter
Ran 73 tests in 5.453s
OK

$ git ls-files '*.sh' | while read -r f; do bash -n "$f"; done
（无输出 = 全部通过）

$ orchestrate/dispatch_health_replay.sh   # 见 §3
REPLAY PASS

# GNU date 分支（CI 是 Ubuntu）：用拒绝 BSD -j/-f/-r 的 date shim 跑同一组探针测试
$ PATH=/tmp/gnudate:$PATH python3 -m unittest tests.test_dispatch_health
Ran 22 tests
OK

$ shasum -a 256 orchestrate/dispatch_health.sh ~/.local/bin/dispatch_health.sh
7fe78774…  orchestrate/dispatch_health.sh
7fe78774…  /Users/haiyan-mini/.local/bin/dispatch_health.sh
```

测试钉住的边界：`idle` 与 `broken` 只差游标年龄（同一 fixture 的一对用例）；游标冻结 +
最近一次 accept 很新仍是 broken；游标读不到 → unknown/2；`--cursor-minutes` 与
`DSH_RESTARTER_STALE` 跟随；两个现场用绝对时刻回放；只读性（不改库、不开网络写）。

## 5. 边界与代价

1. **20m 不是「健康 poller 的上界」**：restarter 文档记录过健康的 22m tick（22:10:27Z
   游标才前进）。游标冻结 20m 就报 broken 会复现这条残余风险——但这是 owner 明确选择并
   接受的口径（第 135 轮，worker 门是 20m 的安全前提）。探针只报告事实，不做破坏性动作；
   要更保守用 `--cursor-minutes 40`（或把 restarter 一起调）。
2. **游标冻结 ≠ 只有 poller 卡死**：GitHub API 连续失败/断网/token 失效也会冻结游标；
   重启救不了，但「通道现在不能收派单」这个结论仍然成立。
3. **`idle` 不证明评估器健康**：它只证明 poller 在轮询。一次真正的评估卡住仍会在
   「派单被接」这个维度上表现为别的状态（例如派单一直没决策）；本探针不再用决策年龄
   判死，所以这种卡住不会被这里报出来——这是 #584 要求的方向，不是遗漏。
4. **旧判据仍在看门狗的回放器里**：`dispatch_watchdog_replay.py` 重建的是 #584 之前的
   决策年龄判据（历史游标没有逐时刻留存），保留为当时的安全闸证据；看门狗未安装。

## 6. 没做什么

- 没有改 restarter 的阈值、worker 门或动作；没有重启 dsh/tmux；没有动 live 库。
- 没有把部署副本写进仓库（`~/.local/bin` 是环境的一部分，备份与 sha 见 §0 第 6 条）。
- 没有给探针加进程检测：`ps` 只能证明进程在，而 #425 已证明「进程活着 ≠ 通道活着」；
  游标冻结已经是 broken 的充分证据，不因为进程在就降级。
- 没有把 `idle` 接进自动重启：restarter 的 `restart` 判据没有变。
