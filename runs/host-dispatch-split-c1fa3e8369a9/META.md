---
run: host-dispatch-split-c1fa3e8369a9
issue: 476
round: 101
kind: measurement / paper + archived paired evidence
device_runs: 0
gate: n/a (no candidate, no source change)
base: c67b751e
date: 2026-11-17
---

# #476 第 101 轮：`m4-host-dispatch` 的 65.69% 拆解

本轮只回答一个问题：`runs/mac-qwen3-opt-bootstrap/RESULT.md` 的
12.415396 ms / 65.69% host-control 反事实上界里，有多少是 Metal 提交层
（`mx.compile` / 编译 seam / 整段 step 编译 / 更少、更大的 op / command-buffer
批量提交）能拿回的，多少是必须付的。

- **Part A（零设备）**：从 `profile_decode_top1` 的 t0–t5 重新钉死每个 role
  的物理含义；op 数用已归档的 `mx.export_to_dot` non-view primitive 计数
  （1748 → 1071）；每 op 锚用已归档的 compile-seams 配对差分
  （677 primitives → 0.815 ms E2E = 1.20 µs/primitive）。
- **Part B（预登记）**：`X_min = 1% / lazy_share`；按当前 block-compile tip 的
  6.44% lazy 份额，X = 15.5%；候选必须同时满足 X 与同 session 5 块配对 ≥1%。
- **Part C（设备）**：**不启动**。同机制的 whole-step compile 已有归档配对
  结果（5/5 正、0.913%、gate/control/语义通过；独立 manager 复证 4/5），
  低于 1% 且不稳定，再跑只会重复。`device_runs: 0`。

结论：**CLOSE**。65.69% 已被提交层机制实测拿回 ≈1.26–1.36 ms/token
（≈7.2% of wall、≈10.2–11.0% of the envelope）；当前 tip 剩余 <0.2 ms（<1%）；
其余 ≈11.05–11.15 ms 不是“免费 host 时间”。详见 `RESULT.md`。

本 run 不改 `enginetailor/` 源码、不改 oracle/gate、不改 backlog 状态；
`m4-host-dispatch` 的收口建议只写在 RESULT §5，由 owner/manager 决定。
