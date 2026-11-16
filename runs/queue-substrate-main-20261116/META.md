# META — queue-substrate-main-20261116

- round: 84
- issue: #105
- branch: `task/round84-queue-substrate`
- base: `e3478178`（`main`，PR-A #432 已合）
- device_runs: 0
- host: Apple M4（本机），无设备运行
- python: `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`（3.14.3, pytest 9.0.2）

## 这是什么

PR-B：把 #105 的测量队列 substrate 搬到 `main`，`base-manifest.paths` 按 owner
批准加 5 行，条目 2 的规则内容落在 `docs/MEASUREMENT-QUEUE.md`（不进 `AGENTS.md`）。
PR-A（`lock_run.py` 锁语义）已先行合入，本条依赖它。

## 为什么 device_runs: 0

本轮没有任何设备测量，也不声称任何性能数字。全部证据是：

1. 宿主机上可收集的 pytest 全量扫描；
2. `scripts/make_base.sh --check --source-ref` 的 base 投影核对；
3. 清单等价性脚本（临时 index，`origin/main` vs `HEAD`）。

队列本身还没有在 `main` 上跑出一次真实测量。这正是 owner 裁定条目 2 留在 docs
的理由：**还没有证据的规则不随 base 下发**。队列第一次真实运行之后，才谈得上
把那段规则提升进 `AGENTS.md`。

## 本轮没有做的事

- 没有碰 `#105` / `#106` 的分支；
- 没有碰 `AGENTS.md`（与 `origin/main` 逐字节相同）；
- `base-manifest.paths` 只加那 5 行，0 删除；
- 26 条未分类清单条目不在本轮范围，等 owner 分类（见 RESULT.md §5）。
