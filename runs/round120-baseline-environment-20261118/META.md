# META — 第 120 轮：CI 基线工具的「环境绑定」（预登记）

- Issue: #534（接 #526 / PR #530 §5.2、§6.1(3)、§6.4 的 120 轮条目；#529 / PR #531）
- 日期: 2026-11-18
- `device_runs: 0`，不占 Metal 锁，不做性能测量，不加载模型/权重。

## 为什么是这条

PR #530 的 `--baseline` 是 CI 切 pytest 后唯一允许「已知失败不红」的机制，它把
`python` / `platform` / `pytest` 写进 baseline JSON，并在 `scripts/run-tests.sh`
的头部写明「baseline 是环境相关的，必须用同一解释器与插件集比较」；但
`test_inventory.py baseline --check` **只读 `failures`，从不比较 `environment`**。
后果正是 #530 §6.1 第 3 条点名的两种失败：Mac 上生成的 baseline 搬到 runner 上，
要么把 CI-only 失败报成新增（假红），要么把 CI-only 失败掩盖掉。它属于本仓
反复记录的同一类缺陷：**一个回答「有没有新增失败」的检查，在错的环境里也照样回答**。

本轮不改 workflow（`Open-Cake` token 只有 `gist/read:org/repo`，GitHub 服务端拒绝
`.github/workflows/*`；runner 账户侧 0 steps 仍未恢复，见 #530 §6.1），只把切换
**所依赖的那件工具**做成可信的：拒绝跨环境比较，并补上此前为零的回归测试。

## 预登记判据（测量/验证之前固定）

| # | 预测/规则 | 通过条件 |
|---|---|---|
| R1 | 同环境 `--check` 行为不变 | 写入后立即检查 → exit 0，`new: 0`；真新失败 → exit 1 |
| R2 | 四个环境字段任一不同即拒绝比较 | python 次版本 / platform / pytest 版本 / pytest 插件集 → 各自 exit 2，stderr 点名该字段，且**不输出** new/fixed 的通过结论 |
| R3 | python 补丁号不触发拒绝 | 只改 patch 号（major.minor 不变）→ exit 0（避免 runner 镜像补丁升级造成假红；判据只钉 major.minor） |
| R4 | 旧格式不会被误读 | schema 1 或缺 `environment` → exit 2，明确要求重新生成 |
| R5 | 回归测试走 CI 今天的收集器 | 新测试用 `unittest.TestCase`（不用裸 `def test_`），`python -m unittest` 与 pytest 都能收集 |
| R6 | 测试对修前代码是红的 | 恢复修前 `scripts/test_inventory.py` 后，R2/R3/R4 相关用例至少各红一条，且红因直接点名 |

## 范围

改：`scripts/test_inventory.py`（记录插件集、schema 2、检查环境）、
`tests/test_test_inventory_baseline.py`（新增）、`scripts/run-tests.sh` 的文档行、
`runs/round120-baseline-environment-20261118/`。

不改：`.github/workflows/*`（无 workflow scope）、pytest 收集口径、任何既有测试断言、
`enginetailor/` 运行时、oracle/gate/判据、既有 run 证据。

## 验证计划

1. 新测试对修前文件跑一遍，留红（R6 阳性对照）。
2. 新测试在 3.9（系统）与 3.12（`/tmp/et-ci-venv`，含 torch/pytest）各跑一遍。
3. `scripts/run-tests.sh --python /tmp/et-ci-venv/bin/python --write-baseline /tmp/ci-baseline.json`
   跑完整套件（CI-like，无 mlx、无 Pillow 时如实记录），再用 `--baseline` 自检
   同环境 exit 0；改坏 platform 后 exit 2（端到端 R1/R2）。
4. 记录磁盘/swap 前后值，证明本轮没有大内存测量。

## 修订（2026-11-18T04:52Z，在端到端验证结束之前）

R2 原文写「platform 不同即拒绝」。实现时收窄为 **platform identity = `system/machine`**，
完整的 `platform.platform()` 只作人类可读记录：`ubuntu-latest` 镜像的内核/构建号会随
镜像刷新变化，若把它当判据，每个无关 PR 都会因为「baseline 环境不同」而变红 ——
那会逼人放宽判据，正是本单要避免的。跨 OS/架构（Mac vs Ubuntu、arm64 vs x86_64）
仍然拒绝。新增一条阳性对照：只改 patch 级 Python 或 OS 版本 → exit 0。
这条修订不改 R1/R3–R6，且在最终测试/验证跑之前落盘。

## 修订 2（2026-11-18T04:55Z，验证计划调整）

原计划用 CI-like 3.12 + torch 跑**完整**套件生成 baseline。实测开始 3 分 37 秒完成
约 233/3760 个测试（**约 1.07 test/s，整轮≈60 分钟**），与「轻量轮」的资源定位不符，
故停止该长跑（未产生完整 JUnit），改用**有界脚本级端到端**：`run-tests.sh` + `-k`
选 32 个测试（15 passed / 15 skipped / 2 个已知 Pillow collection error），
覆盖「写 baseline → 同环境 exit 0 → 改 platform_key 后 exit 2」全链路。
完整套件的 CI-like 失败集与 runner baseline 仍留给 runner 恢复后的轮次；
本轮不据此声称完整套件状态。设备全程未占用。
