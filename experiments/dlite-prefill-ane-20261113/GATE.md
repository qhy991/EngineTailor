# DLite gate 路径：26 例 `gate_final` 的判定与回滚口径

适用 target：`targets/qwen35-4b-dlite-m4-bf16-v1/`（Qwen3.5-4B + DLite，M4 16 GiB，BF16 B1）。
本文件把**怎么跑、怎么判、失败回滚到哪**写死；它不新增阈值，也不替代受保护的
`gate_final.py` / `gate.py` / `workload.json` / `reference/oracle.json`。

> 当前状态：dlite-prefill-ane 的 P0a/P0b/P1/S0 已按 [#327](https://github.com/qhy991/EngineTailor/pull/327)
> 收档（STOP + PARK）。本路径不重开该方向；它是下一次 owner 批准窗口的执行外壳。

## 1. 命令

注册门禁本身（受保护，不要改）：

```bash
python3 -m enginetailor.models.qwen35_dlite.gate_final --model "$MODEL" --draft "$DRAFT"
python3 -m enginetailor.models.qwen35_dlite.gate_final --model "$MODEL" --draft "$DRAFT" --negative-control
```

窗口里的执行路径（门禁 + 负控制 + 45 min 硬帽 + 心跳 + 收据）：

```bash
# 只打印命令，不加载模型、不碰锁、不建输出目录
python3 experiments/dlite-prefill-ane-20261113/run_gate.py --dry-run \
  --model "$MODEL" --draft "$DRAFT" --out "runs/<slug>/gate"

# 真正运行：必须由最外层 lock_run 持有两把 Metal 锁
python3 orchestrate/lock_run.py \
  --lock ~/.cache/enginetailor/metal-measure.lock \
  --lock /tmp/enginetailor-metal.lock \
  --acquire-order argument --acquire-timeout 600 -- \
  python3 experiments/dlite-prefill-ane-20261113/run_gate.py --run \
  --model "$MODEL" --draft "$DRAFT" --out "runs/<slug>/gate" --baseline-ref main
```

- **只此一层锁**。`run_gate.py` 和 `window.py` 都不取锁；门禁子进程继承外层锁。
  不要在 `lock_run` 里再套 `lock_run`（#244 的 ABBA 死锁：五个进程 0% CPU 约 25 min）。
- `--acquire-timeout 600` 对应「等锁 >10 min 不启动」。超时由 `lock_run.py` 返回 75，
  不产生模型进程。
- `--dry-run` 是唯一不占设备的入口；它只读 git 与 workload/oracle 哈希，不实例化 `Engine`。

## 2. 判定

`run_gate.py` 先跑 faithful gate；只有它看起来 PASS 时才跑 `--negative-control`
（控制本身约 12–15 min）。

| # | 检查 | 通过条件 | 失败分类 |
|---|---|---|---|
| 1 | 进程 | 正常退出（0），stdout 有 `GATE PASS` | 超时/被杀/无输出 → **INCOMPLETE** |
| 2 | 数值 | `numeric.passed = true`：teacher-forced top-1 对 FP32 oracle **总体 ≥98% 且 zh/en 各 ≥98%** | `GATE FAIL` 或字段 false → **FAIL** |
| 3 | 投机一致 | `speculative_consistency.passed = true`：候选 `generate` 的每个 token 与自身验证 argmax 一致 ≥98%，EOS 正确结束，256 token 预算成立 | 字段 false/缺失 → **FAIL** |
| 4 | 负控制 | 退出 0 + `CONTROL PASS` + `negative_control = true` + `numeric.passed = false` | 未拒绝/未运行 → **FAIL / INCOMPLETE** |
| 5 | 源绑定 | `source_commit` == 运行前 `git rev-parse HEAD`，且运行前后不变 | 不一致 → **FAIL** |
| 6 | 冻结输入 | `workload_sha256` 等于当前 `workload.json` 的哈希；`oracle_sha256` 等于 `0322d573…ff8a` | 不一致 → **FAIL** |
| 7 | 资源/心跳 | **gate + control 合计 ≤45 min**（faithful 约 24 min，control 12–15 min；control 用剩余时间）；RSS ≤10 GB；swap used ≤4 GB 且增长 ≤512 MB；磁盘 ≥8 GB；thermal <2；子进程 CPU 增量连续 3 个心跳（90 s）为 0 即中止 | 超帽/中止 → **INCOMPLETE**（VOID，不重跑碰运气） |

判定只有三种：

- **PASS**：1–7 全部满足，`decision = PASS`，`rollback = null`。
- **FAIL**：门禁或控制给出否定结果，或 pin 不一致；`decision = FAIL`，写回滚目标。
- **INCOMPLETE**：超时、被杀、输出不可解析、控制未完成；`decision = INCOMPLETE`，
  同样写回滚目标，保留收据，换窗口再说。

参考量（`reference/CALIBRATION.md`，2026-10-30 冻结）：faithful gate 约 **24 min**，
`mx.get_peak_memory` **12.51 GB**，swap 1.97 GB；2983 个 answer position，
总体 2957/2983 = **0.99128**，zh 445/450 = **0.98889**，en 2512/2533 = **0.99171**；
控制 0/2983。zh 只剩 0.89 pp 余量（450 个位置里允许 9 个 mismatch，实测 5 个），
**不要**为了「过」而调阈值。

## 3. 回滚口径

- 回滚目标 = **安装的回滚路径本身**，不是旧锚：`--baseline-ref`（默认 `main`）在运行前
  resolve 成 commit，写进 `gate_receipt.json.rollback` 与 `plan.json.pins.baseline`。
  resolved commit 必须真的包含 `targets/qwen35-4b-dlite-m4-bf16-v1/`，否则 fail closed；
  本地 `main` 陈旧或与 origin 无关时显式传安装的回滚 commit。
- **FAIL**：该候选不进入任何合并/资格化步骤；把候选回到上述 baseline commit；
  不部分应用、不保留「只过了一半」的 gate 结果、**不在看到数字后改阈值**再跑。
- **INCOMPLETE**：同样不合并；保留 `gate_receipt.json`、stdout/stderr、心跳与栈；
  查明是 harness/资源问题后才在新窗口重跑。真正的数值 FAIL **不**重跑等一次好运。
- **PASS 不等于验收**：门禁只证明数值与投机一致性；完整答案语义评审与
  `bench.py` 的配对计时仍是独立准入条件。其中任何一项失败，同样回滚到 baseline。
- 受保护文件（`contract.py`、`reference.py`、`gate.py`、`gate_final.py`、`bench.py`、
  `smoke.py`、`workload.json`、`reference/**`）不在候选改动范围；`orchestrate/guard.py`
  先于本路径运行。

## 4. 收据

`runs/<slug>/gate/` 至少包含：

| 文件 | 内容 |
|---|---|
| `plan.json` | 两条命令、caps、pins、preflight；在任何模型进程之前写入 |
| `gate_receipt.json` | 判定、reasons、rollback、source commit、final decision |
| `gate.stdout.log` / `gate.stderr.log` | faithful gate 原始输出（含 `MEASUREMENT_JSON`） |
| `control.stdout.log` / `control.stderr.log` | 负控制原始输出 |
| `gate.heartbeat.jsonl` / `control.heartbeat.jsonl` | 30 s 心跳：child pid / CPU 增量 / RSS / swap / disk |
| `*.stack.txt` | 只在超时/中止时由 `sample` 抓取 |

`gate_receipt.json` 的 `decision` 是唯一人工可读结论；`run_gate.py` 退出码
0/1/2 分别对应 PASS/FAIL/INCOMPLETE。

## 5. 不做什么

- 不在本文件里改阈值、case 集或 oracle；
- 不用 4K/8K 子集冒充 26 例注册覆盖；
- 不在 gate PASS 后跳过语义评审或 bench；
- 不在 16 GiB 机器上并行跑第二个测量 lane。
