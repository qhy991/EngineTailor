# META

```yaml
run: dispatch-health-20261116
issue: 425
round: 81
date_utc: 2026-11-16
kind: forensics + observability probe
device_runs: 0
lock_held: none
device_state_at_dispatch: idle
hypothesis_tested: "owner 给的出口：通道其实还活着、只是消费方换到会话了 → 不需要心跳"
hypothesis_verdict: REFUTED（通道是真死的，心跳需要做）
signal_source_changed: "owner 倾向 GitHub last_ack_at；取证后改用本地编排决策表"
files_added:
  - orchestrate/dispatch_health.sh
  - tests/test_dispatch_health.py
```

## 为什么没有设备运行

本轮是通道取证 + 一个只读探针。证据来自三处交叉核对（issue 评论 / 编排库 / 进程），
全部只读。`device_runs: 0` 是事实：未取 Metal 锁、未加载任何模型。

## 取证只读

- GitHub 侧只用 `gh issue view` / `gh api GET`，**未建单、未关单、未评论**；
  今晚那 3 条空壳（#422/#423/#424）是 owner 自己清的，本轮一条没碰。
- 编排库 `~/.dsh/state/multi-sa/projects/engine-tailor/orchestrator.sqlite`
  以 `file:…?mode=ro` 打开。它**正在被编排进程使用**，只读不是客套。
  `test_the_probe_does_not_modify_the_database` 用 sha256 前后比对钉死这一条。
- 进程侧只用 `ps`，未 kill、未重启任何 dsh 进程。

## 顺带一件事（不是本轮产物）

读 dsh 启动日志时，日志里直接打印了本机 web 控制台的带 token URL
（`http://127.0.0.1:3084/?token=…`）。token 在 `argv` / 日志里是可读的，
和第 72 轮那次 `gho_…` 暴露是同一类问题。本轮未复制、未使用该 token，
也不在任何产物里重复它 —— 提一句给 owner 自行处置。
