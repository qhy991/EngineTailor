# META

```yaml
run: edge-cell-dispatch-base-20261116
issue: 153
round: 75
date_utc: 2026-11-16
kind: code-fix
device_runs: 0
lock_held: none
device_state_at_dispatch: idle (lock=0, 17 GiB free)
scripts_changed:
  - orchestrate/spawn_rtx5070_codex.sh
tests_changed:
  - tests/test_spawn_launch_regressions.py
```

## 为什么没有设备运行

这一轮改的是**派发脚本与它的回归测试**，证据全部来自 git / shell / unittest。
`device_runs: 0` 是事实，不是「没来得及跑」：本轮设备自始至终空闲，
本改动不需要也没有取过 Metal 锁、没有加载任何模型。

## 判据

未改 gate / oracle / 任何已有 run 的证据；未改 `task/<slug>` 既有语义；
未自创 base 语义 —— 复用 `spawn.sh` 本来就支持的 pinned-commit 输入。
