---
run: spawn-redispatch-base-guard-20261115
issue: 153
round: 73
device_runs: 0  # 纯 git/shell 层面；无模型加载、无 Metal 锁
lock_held: none
verdict: KEEP —— same-slug redispatch 在 HEAD 偏离 dispatch base 时拒绝并报明两个 SHA
date: 2026-11-15
---
