# META

```yaml
run: reuse-clean-tree-guard-20261116
issue: 153
round: 76
date_utc: 2026-11-16
kind: code-fix
device_runs: 0
lock_held: none
device_state_at_dispatch: idle
owner_decision: "(b) 消融臂不许同 slug 重派 —— 本轮由 owner 明确选定"
scripts_changed:
  - orchestrate/spawn.sh
  - orchestrate/ablate.sh
docs_changed:
  - docs/EXPERIMENT.md
tests_changed:
  - tests/test_spawn_launch_regressions.py
```

## 为什么没有设备运行

改的是派发守卫与它的回归测试，证据全部来自 git / shell / unittest。
`device_runs: 0` 是事实：本轮未取 Metal 锁、未加载任何模型。

## 判据

未改 gate / oracle / 任何已有 run 的证据；未改 `task/<slug>` 既有语义。
新守卫**不引入新判据** —— 它把 `hmz_worker.py:124` 已经声明的不变量搬到 dispatch。
「消融臂算不算脏输入」这个判据问题**由 owner 裁定为 (b)**，不是我选的。
