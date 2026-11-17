---
slug: round110b-minicpm-calibration-recheck-20261117
issue: 510
round: 110b
kind: A/A 校准源码级复核 + 10 块 usable/power 复算（零设备；只读本机找回的收据 + CPU 统计；无模型加载、无 Metal 锁、无判据/源改动）
device_runs: 0
device_time: 0 s（本轮没有任何设备命令）
lock_held: 未取（零设备）
base: 5f2e06ab
verdict: AUDIT —— 找回的 `bench_longctx.py` 证实注册族是 6-cell/14 检验；10 块 M4 收据的 twin 两个 metric 都 usable，首次给出 6-cell power（TTFT 80% 约 0.265%，TPOT 约 0.410%）；M1 Pro 仍缺 raw blocks 与 host_check；并撤回第 110 轮“归档 p_faster 互换”的误判
date: 2026-11-17
summary: 零设备补算：注册 MiniCPM5 校准确为六 cell 等权、每 metric 14 个方向性检验（阈值 0.003571）；M1 Pro 8 块因此恒真。找回的 10 块 M4 收据 10/10 干净，ttft_twin/tpot_twin 均 usable（min p 0.1162/0.1377，最坏 cell 0.294%/0.421%），假准入 4.52%/5.35%，单次 80% 准入约 0.265%/0.410%。第 110 轮关于归档 p 值“互换”的说法被复算推翻：归档是对的。
---

# RESULT — 第 110 轮补遗：MiniCPM5 校准的源码级复核与 10 块 power

**零设备。** 本轮没有加载模型、没有取 Metal 锁、没有跑 gate/bench、没有改
`rank_stats.py` / `admission_power.py` / 任何 bench、gate、oracle 或生产源码。
产物是一个只读复算脚本、两份本机找回的输入（收据与退役模块）、这份报告，以及
`runs/round110-m1pro-usable-audit-20261117/META.md` 里的一条撤回记录。

## 0. 结论先行

1. **第 110 轮的 family 推断被源码坐实。** 本机退役 checkout 里的
   `enginetailor/models/minicpm/bench_longctx.py`（sha256 `89161c…`，commit
   `92094db5`，2026-10-27 20:26 +0800）在 `judge()` 里用
   `weights = {cell: 1 for cell in cells}`，对 `ttft` / `tpot` 各调用一次
   `timing_verdict(..., calibration=True)`，并要求两个 twin 都 usable。六个 cell
   ⇒ **每个 metric 14 个方向性检验，Bonferroni 阈值 `0.05/14 = 0.003571`**。
2. **M1 Pro 的 8 块仍然恒真。** `2^-8 = 0.003906 > 0.003571`：无论 8 块怎么偏，
   `usable` 都只能是 true；缺的第 9/10 块仍是让这个 flag 有信息量的条件。
3. **首个完整的 6-cell、10 块 A/A power（M4，不是 M1 Pro）。** 找回的
   2026-11-01 收据 10/10 块干净，twin-vs-baseline 在 `ttft` 与 `tpot` 上都
   `usable=true`（min p **0.1162 / 0.1377**，最坏 cell 中位漂移 **0.294 / 0.421 %**）。
   未改的 `admission_power.py`（4000 draws，seed 0）给出假准入 **4.52 / 5.35 %**、
   `calibration_usable_rate` **96.55 / 96.7 %**、单次 80 % 准入约
   **0.265 %（TTFT）/ 0.410 %（TPOT）**，两次确认约 0.290 / 0.464 %。
4. **归档的 10 块 r0 聚合复算与它一致。** `runs/minicpm-ctx-calibration-r2` 的
   10 块 twin 聚合（1-cell proxy）`usable=true`（min p 0.2158），80 % 单次约
   **0.279 %**，与 raw 收据的 TTFT 0.265 % 同量级。
5. **撤回第 110 轮的一条误判。** 它说 M1 Pro 归档的 `p_faster` / `p_slower` 与
   `rank_stats` 互换；复算显示**归档是对的**：twin `p_faster=0.7695`、
   `p_slower=0.2734`，candidate `0.6289 / 0.4219`，正是归档的 `0.770 / 0.273`
   与 `0.629 / 0.422`。第 110 轮自己的 `usable_audit.py` 在 `summarise()` 里算出的
   也正是这两个数（写入 `usable-audit.json`），错误在报告文字。已在它的 META 加
   更正；**不需要改任何归档数值**。
6. **仍然没有的**：M1 Pro 的 raw A/A blocks、Qwen3 M1 Pro 的 admission power、
   M1 Pro 的 `host_check`。因此 21 条 STOP 的分类不变，与 A/A 有关的仍是 5 条；
   M4 的 power 不能搬去 M1 Pro。

## 1. 注册族的源码级复核

### 1.1 输入与来历

| 输入 | 路径 | sha256 | 来历 |
|---|---|---|---|
| 退役模块 | `~/Agent4Kernel/et-transfer-minicpm-verify-20261101/enginetailor/models/minicpm/bench_longctx.py` | `89161cf3fc0be60cc771825eb0c9cfd532ab6a243abcaeadbcd2463b2883f0cf` | commit `92094db5`，2026-10-27 20:26 +0800；同一文件在四个本机 checkout（`et-transfer-minicpm-verify-20261101`、`et-omlx-tip-f1d3a1ca`、`enginetailor-minicpm-transfer-0323-bounded`、`enginetailor-minicpm-transfer-legacy-verify`）逐字节相同 |
| 10 块 M4 收据 | `~/Agent4Kernel/et-transfer-minicpm-verify-20261101/runs/minicpm-reverify-0323-primary-fixed-20261101b/evidence/aa/bench-longctx.json` | `7c63d2923c4c28cfb190267ea5a9850433267dd04ed514539ba3d3db56c8ac9e` | schema `enginetailor.minicpm_bench_longctx.v1`；arms `source_commit=705aa2a6`；10 valid blocks、0 contaminated；`tokens_ok=true`、`contended=false`；MLX 0.32.3 / mlx-lm 0.32.0；host epoch `1793541904`（2026-11-01） |

两份输入都按 `docs/ARCHIVE.md` 留在本机：收据与模块副本在
`experiments/round110b-minicpm-calibration-recheck-20261117/receipts/`（gitignored），
路径与 SHA-256 写在上面。

### 1.2 `judge()` 里真正判 `usable` 的五行

`bench_longctx.py:367-395`：

```python
def judge(blocks, cells, *, required_blocks, twin, stats, tokens_ok, primary="ttft"):
    valid = [b for b in blocks if not b["contaminated"]]
    weights = {cell: 1 for cell in cells}   # equal tier weights (owner decision 2026-10-27)
    ...
        for metric in ("ttft", "tpot"):
            result[metric] = stats.timing_verdict([pair(b, "baseline", "candidate", metric) for b in valid],
                                                  weights)
            if twin:
                result[metric + "_twin"] = stats.timing_verdict([pair(b, "baseline", "twin", metric) for b in valid],
                                                                weights, calibration=True)
    ...
        if twin and not (result["ttft_twin"]["usable"] and result["tpot_twin"]["usable"]):
            reasons.append("A/A twin unusable")
```

因此第 110 轮按“六 cell 等权 + 每 cell 两个方向 + workload 两个方向 = 14 检验”
的推断在方向上完全正确。该轮无法复核只是因为模块不在 `main`。

### 1.3 为什么这不是“M1 Pro 那次 run 的字节证明”

M1 Pro 校准的 dispatch base 是 `05e2b6905f3fd911c1b21108bd6615bd2d3d2811`。该
commit 既不在本仓可达历史里，也不在 GitHub API 上（`422 No commit found`），本机
那个 clone 里也没有。所以这里能证明的是：**同一模型线、M1 Pro run 之前约半天
的模块版本**，在四个本地 checkout 中逐字节一致，其 `judge()` 使用 14 检验族。
它不能证明 `05e2b690` 的字节与它相同。这个限制不影响 family 判定——六 cell 与
等权都在两处独立证据里（模块源码 + 归档 RESULT 的“six-cell”“equal weights”
描述）——但读者不应把它当作 `05e2b690` 的源码证明。

### 1.4 由此得到的 family 算术

| 数据集 | 块数 | 检验数 | 阈值 | 最小可达 p | `usable` 会恒真吗 |
|---|---:|---:|---:|---:|---|
| M1 Pro 8 块（archived） | 8 | 14 | 0.003571 | 0.003906 | **是** |
| 10 块（M4 收据 / r2 聚合） | 10 | 14 / 4 | 0.003571 / 0.0125 | 0.000977 | 否 |

## 2. 10 块 M4 收据：`usable` 与 power

### 2.1 复算与记录值一致

`recheck.py` 用未改的 `rank_stats` 重建 twin 对：

| metric | 记录 `usable` | 复算 `usable` | 最小方向性 p | HL（twin−baseline） | 最坏 cell 中位漂移 |
|---|---|---:|---:|---:|---:|
| TTFT | true | **true** | 0.1162 | −0.0813 % | 0.294 % |
| TPOT | true | **true** | 0.1377 | −0.1265 % | 0.421 % |

记录里的 `ttft_twin.usable` / `tpot_twin.usable` 都是 true；复算一致。两个最坏
cell 都远在阈值之下，且符号没有单向偏置。

### 2.2 power（未改的 `admission_power.py`，`--draws 4000`，seed 0）

| 真增益 | TTFT 单次准入 | TTFT 两次确认 | TPOT 单次准入 | TPOT 两次确认 |
|---:|---:|---:|---:|---:|
| 0 %（假准入） | 4.52 % | 0.20 % | 5.35 % | 0.29 % |
| 0.1 % | 25.6 % | 6.55 % | 16.0 % | 2.56 % |
| 0.2 % | 55.2 % | 30.5 % | 39.3 % | 15.4 % |
| 0.3 % | 93.4 % | 87.1 % | 60.8 % | 37.0 % |
| 0.5 % | 100 % | 100 % | 95.8 % | 91.8 % |
| 1.0 % | 100 % | 100 % | 100 % | 100 % |

`calibration_usable_rate` = **0.9655（TTFT）/ 0.967（TPOT）**，接近 skill 的
~0.95 目标。按线性插值，单次 80 % 准入大约在 **0.265 %（TTFT）**、**0.410 %
（TPOT）**；两次确认约 **0.290 / 0.464 %**。

### 2.3 归档 r0 的 10 块聚合（`runs/minicpm-ctx-calibration-r2:88-99`）

用同一规则复算该表（1-cell proxy，4 检验）：

- twin `usable=true`，最小方向性 p **0.2158**；
- `calibration_usable_rate` **0.9805**，假准入 **5.73 %**；
- 单次 80 % 准入约 **0.279 %**，与 raw 收据的 TTFT 0.265 % 同量级。

两套 10 块数据（一套 per-cell 原始收据、一套 main 上可复现的聚合）给出相同的
TTFT 分辨率量级；TPOT 比 TTFT 差约 1.5 倍。

## 3. 这份结果能说明什么、不能说明什么

### 3.1 能说明

- 注册的 6-cell family 确实是 14 检验，不是 aggregate 4 检验；第 110 轮对
  MiniCPM5 8 块“恒真”的判断成立。
- 一台 M4 主机上、10 块、六 cell 的 MiniCPM5 A/A 装置在现行规则下
  `usable=true`，假准入 ~5 %，对 0.3 % 的 TTFT 效应有 ~93 % 的单次 power。
- 归档 r0 的 10 块聚合与 raw 收据在 TTFT 分辨率上互相支持。

### 3.2 不能说明

- **不能说明 M1 Pro 的 power。** 这里是 M4 mini（16 GiB）上的 MiniCPM5，不是
  `m1p-minicpm-calibration` 的 M1 Pro；主机噪声、swap 状态和调度都不同。M1 Pro
  的 raw blocks 仍然不在 main，本机也没有副本。
- **不能说明 Qwen3 M1 Pro 的 power。** 该 lane 只有 verdict 摘要，没有 raw blocks；
  它的 8 检验族、阈值 0.00625、记录 `usable=true` 仍然只能复算、不能重采样。
- **不能说明 21 条 STOP 的置信度已补齐。** 与 A/A 有关的仍是 5 条（3 条已由主机
  伪影 + v2 重测推翻的 1K TTFT guard，2 条 0.1–0.2 % 的 no-gain）；其余 16 条不依赖
  A/A。M4 的 power 不改变这个分类。
- **没有 M1 Pro 的 `host_check.py`。** 本轮的 CPU 主机事实不能代替它。

## 4. 归档更正：第 110 轮 `p_faster` 结论撤回

第 110 轮 RESULT §2.2 的注与 §5.2 第 2 条说 `runs/m1p-minicpm-calibration` §1.2
的 `p_faster` / `p_slower` 与 `rank_stats` “正好互换”。**这是错的。**
`rank_stats.timing_verdict` 的 `p_faster` 是“B 更快”的 p 值：B 更快时它小，B 更慢
时它大。用归档的 8 块重算（aggregate 1-cell，`usable_audit.py` 自己的
`summarise()` 也是这个输出）：

| pair | 重算 `p_faster` | 重算 `p_slower` | 归档 | 一致？ |
|---|---:|---:|---|---|
| twin vs baseline | 0.7695 | 0.2734 | 0.770 / 0.273 | **是** |
| candidate vs baseline | 0.6289 | 0.4219 | 0.629 / 0.422 | **是** |

所以归档表不需要修；要撤回的是第 110 轮的文字。`min p` 与 `usable` 在两种读法下
都不变，因此第 110 轮的判定没有被这条错误改变。更正写在
`runs/round110-m1pro-usable-audit-20261117/META.md` 的 addendum 里，原 RESULT 与
任何归档数字都没有改。

## 5. 复现与验证

```bash
# 1) 只读复算（纯 stdlib；import 未改的 skill 脚本；无 MLX、无锁）
python3 experiments/round110b-minicpm-calibration-recheck-20261117/recheck.py

# 2) 记录/索引/台账门
python3 -m unittest tests.test_experiment_records_untracked tests.test_release_is_scrubbed tests.test_ledger_archive
python3 scripts/check_ledger_archive.py
python3 scripts/build_run_index.py --check
```

实际结果：

- `recheck.py` 连续运行输出逐字节一致（固定 seed 0）；输入 SHA-256 见 §1.1。
- `tests.test_experiment_records_untracked` 3/3、`tests.test_release_is_scrubbed` 3/3、
  `tests.test_ledger_archive` 9/9 通过。
- `scripts/check_ledger_archive.py`：263 行 / 257 slug / 154 条可比数值，0 违规。
- `runs/INDEX.md --check` 通过（本轮新增一条）。
- `python3 -m enginetailor.smoke` 仍因本机解释器缺 `torch` 无法导入（环境限制，
  不是本轮引入；本轮不 import 仓库包）。
- `device_runs: 0`；无模型加载、无 Metal 锁、无 gate/bench、无源改动。

## 6. 限制清单

1. 两份输入是**本机记录**，不在 git；本报告给了路径与 SHA-256，按归档规则它们
   应留在产出主机。
2. 退役模块的 commit `92094db5` 不在 `main`；M1 Pro 的 `05e2b690` 不可达，所以
   §1.3 的“同时代副本”限制必须与 §1.2 的结论一起读。
3. raw 收据的 candidate 是 `705aa2a6`，与 r2 的 `4c01ced`、M1 Pro 的 base 都不同；
   这里用的是它的 **twin A/A 对**（同源），不是 candidate 对。
4. 所有 power 都是重采样估计，4000 draws 的蒙特卡洛标准误约 0.5–0.8 个百分点；
   80 % 交点是线性插值，不是实测点。
5. 没有 M1 Pro 的 raw blocks 与 `host_check`，本轮的结论**不**把 M1 Pro 的
   “无法判定”改成“已判定”。
