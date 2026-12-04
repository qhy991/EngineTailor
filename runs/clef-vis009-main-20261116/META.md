# META

```yaml
run: clef-vis009-main-20261116
issue: 428
round: 84
date_utc: 2026-11-16
kind: port (campaign frontier -> main) + regression tests
device_runs: 1
device: "Apple M4 (this host), Metal"
lock_held: /tmp/enginetailor-metal.lock
lock_tool: orchestrate/lock_run.py
device_state_at_dispatch: idle (lock free, no holders)
disk_free_gib_at_start: 20
swap_used_gb_at_start: 0.71
supersedes: "PR #106 的 vis009 那一半（#106 其余部分已由 #122 落到 main）"
files_added:
  - enginetailor/models/clef_flash/vis009.py
files_changed:
  - enginetailor/models/clef_flash/engine.py
  - tests/test_clef_flash.py
```

## 设备运行说明

本轮**有一次设备运行**，与前几轮不同，所以写清楚：

`tests/test_clef_flash.py::ClefVisionTowerTests` 需要 Metal。本机恰好是
**Apple M4** —— 正是 vis009 被 qualify 的那颗芯片。第 83 轮我在 #106 的评审里
写过「位级一致的证明在无 Metal 机器上会静默跳过，跳过不是证据，必须附一次
Metal 主机上的实跑」。本轮能补上，就补上了，而不是把同一句话再说一遍。

- 运行方式：`orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock -- …`，
  全程持锁，未绕过锁；
- 规模：2 个 block、40 token 的缩比 tower（不是完整 Clef 模型），未加载任何
  checkpoint，未取 ANE 程序；
- 红线：开始时磁盘 20 GiB（> 12 GiB 下限）、swap 0.71 GB（< 8 GB 上限），
  运行期间无增长。

## 这不是 qualification

本轮**不声称**任何 GATE PASS、不声称性能收益、不声称当前 commit 的硬件资格。
位级一致测试证明的是「vis009 的输出与 stock tower 逐位相同」，这是 vis009
那条判据（`vision-set-level-1.25x-v1` 只接受位级一致或严格更准）的**前提**，
不是那条判据本身。owner 的 2026-10-18 M4 证据仍是资格来源，本轮只是把它
搬到 main 并让它可回归。

## 未做

- 未改 oracle / gate / 判据；未改任何阈值常量；
- 未碰 `base-manifest.*`（本轮不涉及 base 投影）；
- 未改 #106 / #105 的现有分支，未关闭 #106。
