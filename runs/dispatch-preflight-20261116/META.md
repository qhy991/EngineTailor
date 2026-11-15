# META

```yaml
run: dispatch-preflight-20261116
issue: 420
round: 79
date_utc: 2026-11-16
kind: forensics + guardrail
device_runs: 0
lock_held: none
device_state_at_dispatch: idle
hypothesis_tested: "owner 假设：模型重启导致轮次 issue 被重开"
hypothesis_verdict: REFUTED
files_added:
  - scripts/dispatch_preflight.py
  - tests/test_dispatch_preflight.py
docs_changed:
  - docs/DISPATCH-TEMPLATE.md
```

## 为什么没有设备运行

本轮是板面取证 + 一个只读预检工具。证据全部来自 `gh` 只读查询与 unittest。
`device_runs: 0` 是事实：未取 Metal 锁、未加载任何模型。

## 取证只读

全程只用 `gh issue view` / `gh issue list` / `gh api GET`，
**未建单、未关单、未评论、未改任何 issue 状态**。
那 4 条空壳是 owner 自己关的，本轮一条都没碰。
