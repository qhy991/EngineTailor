# dlite-prefill-ane — 第一批 CPU-only 安全壳

本目录是 [#328](https://github.com/qhy991/EngineTailor/issues/328) 的第一批非测量交付：
ABBA/BAAB 基线驱动、`gate_final` 26 例门禁路径、以及第一阶段的回归清单。
**本批没有加载模型、没有跑 gate/bench、没有申请或持有 Metal 锁、没有写大文件。**

> 当前方向状态：P0a/P0b/P1/S0 已按 [#327](https://github.com/qhy991/EngineTailor/pull/327)
> 收档（STOP + PARK）。本目录不重开 ANE 份额方向；它把下一次 owner 批准窗口需要的
> 安全壳先落好，避免再写 ad-hoc 脚本。

## 文件

| 文件 | 作用 |
|---|---|
| `GATE.md` | `gate_final` 26 例的判定、失败分类与回滚口径；45 min 硬帽 |
| `REGRESSION.md` | 第一阶段 KEEP 判据、swap/RSS/磁盘上限、硬/软中止、心跳与 VOID |
| `regression.json` | 上述清单的机器可读版，与 `workload.json` 的 26 例逐一绑定 |
| `run_gate.py` | 在 `lock_run` 里跑 gate + 负控制，写 `gate_receipt.json`；`--dry-run` 只打印 |

基线驱动在 target 包里（ticket 指定的路径）：

```bash
python3 -m enginetailor.models.qwen35_dlite.baseline --plan  --baseline-ref main
python3 -m enginetailor.models.qwen35_dlite.baseline --check --model "$MODEL" --draft "$DRAFT"
python3 -m enginetailor.models.qwen35_dlite.baseline --run   --model "$MODEL" --draft "$DRAFT" \
  --out "runs/<slug>/baseline" --baseline-ref main --cases timing --rounds 5
```

## 驱动口径

- **测量臂只有一个**：`--baseline-ref` 解析出的 detached worktree（安装的回滚路径本身），
  不是当前 checkout。`--arms baseline,twin`（默认）是同一棵树的两臂 A/A 校准；
  `--arms baseline` 只做单臂 anchor。
- 每个 visit 一个**全新进程**；一个 block 访问各臂一次再反向一次（ABBA/BAAB）；
  `--cases timing|all|guards|group:<name>|<id,...>` 选 case，`--rounds` 是**有效 block 数**，
  `--max-rounds` 是总上限。
- 一个 block 在 `rank_stats.contaminated` 下作废（swap/thermal）；同一臂两次 visit 答案
  不一致也作废。收据在 `baseline.json`，逐 block 写在 `blocks.jsonl`。
- `--baseline-ref` 是安装的回滚提交；resolved commit 必须包含该 target，否则 fail closed。
  本地 `main` 陈旧时显式传 commit，receipt 记录 resolved commit。
- **不主张候选加速**：`admission = false`。候选准入仍是 `gate_final`（数值）、
  `bench.py`（配对计时）和完整答案语义评审；A/A 的 `calibration.usable` 只是器材体检。
- `--cases guards` 的权重全为 0，不能做加权 A/A；这种选择用 `--arms baseline` 做单臂
  profiling，或把 timing 例加进来。
- 驱动按 ticket 允许的方式放在 `enginetailor/models/qwen35_dlite/baseline.py`；它通过
  `PYTHONPATH=<arm tree>` 在**被测量的树**里导入 `contract/engine`，所以可以测一个早于
  驱动本身的 baseline commit。

## 安全壳

- `window.py`（同在 target 包里）：预检（swap used <3 GB、磁盘 ≥15 GB、thermal 0、
  1-min load <4）、30 s 心跳、子进程 CPU 增量 stall 检测、每次 visit 硬超时、
  `sample` 抓栈、`TERM`→10 s→`KILL` 进程组、单一子进程的 `ru_maxrss` 记录。
- 不取锁：窗口由最外层一条 `orchestrate/lock_run.py` 持有两把 Metal 锁；不要在
  `lock_run` 里再套 `lock_run`。
- 磁盘红线：本批只写文本；16 GiB 机器、磁盘 <20 GiB 时不产生模型/编译缓存。

## 未来的窗口（不在本批执行）

```bash
# 1) 预检 + plan（CPU-only）
python3 -m enginetailor.models.qwen35_dlite.baseline --check --model "$MODEL" --draft "$DRAFT"
python3 experiments/dlite-prefill-ane-20261113/run_gate.py --dry-run \
  --model "$MODEL" --draft "$DRAFT" --out "runs/<slug>/gate"

# 2) 一个 owner 窗口、一条外层 lock_run
python3 orchestrate/lock_run.py \
  --lock ~/.cache/enginetailor/metal-measure.lock \
  --lock /tmp/enginetailor-metal.lock \
  --acquire-order argument --acquire-timeout 600 -- \
  python3 experiments/dlite-prefill-ane-20261113/run_gate.py --run \
  --model "$MODEL" --draft "$DRAFT" --out "runs/<slug>/gate" --baseline-ref main
```

## 引用

- 阶段表与预算：[#326](https://github.com/qhy991/EngineTailor/issues/326)（第 48 轮规划）
- P0/P1/S0 收档：[#327](https://github.com/qhy991/EngineTailor/pull/327)
- 目标与冻结输入：`targets/qwen35-4b-dlite-m4-bf16-v1/`
- 测量规则：`skills/enginetailor-measurement-design/SKILL.md` 与 `references/metal.md`
