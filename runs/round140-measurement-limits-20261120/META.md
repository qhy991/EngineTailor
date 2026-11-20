---
slug: round140-measurement-limits-20261120
title: 第 140 轮：三个方向的「测不出」与解除条件（零设备台账轮）
kind: documentation-only / measurement-limit ledger
device_runs: 0
gate: NOT_RUN（无候选；本轮不加载模型、不取 Metal 锁）
issue: '#596'
related: '#578（w8 2/臂 R95）、#594 / #593（68.5% A/B short5）、#592 / #589（shim 加载）、#595（quiet 门两处修正）、#574（R95 规则）、#343 §6.1、#348'
---

# META：第 140 轮——把「测不出」写进 EXPERIENCE

**本文件在改 EXPERIENCE.md 之前写成。** 本轮零设备：不加载模型、不取 Metal
锁、不跑 timing、不改任何判据或探针代码。唯一交付是台账（EXPERIENCE 三行 +
本目录 RESULT）与对 quiet 门的书面评估。

## 1. 问题与授权

#596（owner）要求：把这台机器上三个方向「判不了」的理由写进 EXPERIENCE，每个
方向给出**结论（PARKED / BLOCKED，不写「无收益」）**、**效应量 vs 噪声的具体
数字**、以及**具体到可执行的重开条件**；同时明确区分「测不出」与「没收益」。
若认为 quiet 门的某条判据不合理，**给出证据和修订方案，不要直接改**；也不许
为了让某条通过而放宽判据。

## 2. 来源与取证规则

允许写入本轮的只有以下两类数字：

1. **已归档**的 run（`runs/clef-*`、`runs/dlite-target-w8-screen-20261118/`、
   `runs/shim-s3-20261120/`、`runs/nocache-staged-20261120/`、
   `runs/round139-ab68-short5-20261120/`、`runs/round133-direction-closeout-20261119/`）；
2. **owner 在 #596 中给出的 2026-11-19/20 实测**，并在正文标明出处；无法在仓内
   找到 receipt 的数字（shim 重跑的 4.756 s / 9127.7 MB）按「owner 报告、
   仓内无 receipt」记录，不冒充归档证据。

不重测、不补造历史数字、不把旧窗口的读数搬成新窗口。冲突之处照实并列
（#592 归档 dry run 的 FAIL 与 #596 报告的 PASS 数字分开写）。

## 3. 交付

- `EXPERIENCE.md`：三个方向各一行（w8 量化速度、68.5% A/B 的 0–511 段、
  quiet 门），另加一行 shim 加载能力（#596 要求「值得单独记」）。
- `RESULT.md`：数字表、来源、quiet 门判据评估与三选一修订方案（不实施）。
- 不改 `probe/`、`enginetailor/`、`targets/`、oracle、gate、阈值；不改已有
  run 证据。

## 4. 不在本轮范围

- 不重跑 short5、不重开 S3、不做设备测量；
- 不改 top-CPU 15% / load1 2.0 / swap 128 MB / 8.0 GiB 任一判据；
- 不把「PARKED / BLOCKED」写成「无收益」；
- 不修 `host_quiet()` 收据里 `thresholds.disk_gb` 仍写常量这一处残留（见
  RESULT §4.3）；本轮只记录，零代码改动。
