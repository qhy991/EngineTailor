# META

```yaml
run: lockrun-reconcile-20261116
issue: 105
round: 84
date_utc: 2026-11-16
kind: reconcile (two diverged rewrites of one lock file) + regression tests
device_runs: 0
device: none
lock_held: none
base_commit: f6ef18a0
supersedes: "PR #105 的 orchestrate/lock_run.py 那一半"
files_changed:
  - orchestrate/lock_run.py
  - tests/test_campaign_lock_run.py
```

## 为什么没有设备运行

本轮全部测试走 POSIX `flock` 与 `tmp_path` 下的普通文件，不加载模型、不碰 Metal、
不取 ANE 程序。`tests/test_campaign_lock_run.py` 的 docstring 原话就是
"Exercise real portable lock ownership **without launching an agent or GPU**"。

所以 `device_runs: 0`，未持 `/tmp/enginetailor-metal.lock`，不占设备。

## 这是拆分的第一条

owner 2026-11-16 裁定把 #105 拆成两条、有序：

- **PR-A（本轮）**：`orchestrate/lock_run.py` 的锁语义，单独评审；
- **PR-B（下一条）**：队列 substrate（3 个新模块 + 测试）+ `base-manifest.paths` +5
  + `base-manifest.exclude` 两处放行 + `docs/MEASUREMENT-QUEUE.md`。

**B 依赖 A**：`orchestrate/measurement_job.py:193` 在 `execute_job()` 里
`from .lock_run import acquired_locks`，而该符号在合并前的 `main` 上不存在。

## 这不是什么

- **不声称**修好了 `LOCK_NB` 轮询饥饿（EXPERIENCE.md 2026-11-07 实测 7 连抢）——
  那是有界等待的固有代价，本轮只把它写进文档字符串，没有假装解决；
- **不声称**任何性能收益、不声称 GATE PASS；
- 未改 oracle / gate / 判据 / 任何阈值常量；
- 未碰 `base-manifest.*`（那是 PR-B）；
- 未改 #105 / #106 的现有分支，未关闭 #105。
