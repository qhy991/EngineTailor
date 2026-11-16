---
run: round95-gated-delta-price-20261117
issue: 461
round: 95
kind: measurement / light — R0 diagnostic addendum (no model, no ANE, no gate)
device_runs: 2 (the first receipt below + this addendum's diagnostic run)
base: c763b4f9
date: 2026-11-17
---

# 追加预登记：R0 未过带时的诊断（在原判据之后、第二次设备运行之前）

## 0. 已有一个 receipt，不改判据

第一份 receipt：`runs/round95-gated-delta-price-20261117/receipt.json`
sha256 `b61ef589fa8b9a821222cc73186dc441c34cf65620e3b8de085fb1092d576e8e`
（gitignored；数值已抄进 RESULT）。

它同时给出两件事：

1. **候选（已 vendored 的 chunked 平行路径）明显更慢**：同一交错窗口内
   `kernel = 2.758 ms/unit`，`chunked_C32（最快）= 12.093`、`C16 = 15.020`、
   `C64 = 15.633`、`C128 = 35.822`。**chunked 慢 4.4×（最好情形）**
   → 按预登记 R2 是 **CLOSE**，与 R0 无关：任何时钟/口径修正都改不了 4.4× 的方向。
2. **R0 未过带**：`kernel = 2.758` 落在预登记的 `[3.128, 4.692]`（A2 的 3.91 ±20%）
   之外，所以诊断判据把判决从 `CLOSE` 改写成 `ENV-DRIFT`。这是**预登记规则的正确行为**：
   在绝对值与历史账本对不上时，不拿本轮数去替代 A2。

## 1. 这个 addendum 要回答什么（以及不回答什么）

R0 的 −29% 有三个候选解释，必须分开：

| 解释 | 可观测判别 |
|---|---|
| **H1 口径**：A2 的 `gated_delta` 行计时的是完整 `gated_delta_update`（含 `_compute_g_beta`、cache 包装、Python 层），不是裸 kernel | `production_update / kernel` ≈ 1.2–1.4 |
| **H2 in-lane 条件**：A2 是逐 stage `mx.eval` 的串行归因 pass，GPU 在 stage 之间有长空闲；时钟/功耗状态与紧凑循环不同 | `production_update / kernel` ≈ 1.0，且 3 s burn-in 后 `kernel` 仍在 2.5–3.0 |
| **H3 mask 路径**：A2 的真实路径喂了非 None 的 `ssm_mask`，走 generic masked kernel 而不是 packed kernel | `kernel_masked / kernel` ≈ 1.4 且 `kernel_masked` ≈ 3.9 |

第二份 receipt 只做诊断，**不改第一份的 price 规则**：

- arms 增加 `kernel_masked`（全 true 的 `[T]` bool mask，强制 generic masked kernel）与
  `production_update`（完整 `gated_delta_update(q,k,v,a,b,A_log,dt_bias,state,mask=None,use_kernel=True)`）；
- 计时前加 **3 s 连续 kernel burn-in**（第 94 轮的时钟爬升教训），其余交错/两遍/中位不变；
- 预登记预期：三条比值上表任一命中即可解释 R0；**若三条都不命中，则 R0 只能记为
  “session 级 GPU 时钟/功耗差异，未归因”**，不猜机制；
- **候选判定仍以第一份的 `chunked` vs `kernel` 为准**（本 addendum 不能把一个负结果翻正）；
- 若 `kernel_masked ≈ 3.9` 而 `kernel ≈ 2.7`，只能说明 **A2 的 3.91 不是 packed kernel 的价格**，
  不构成对 wavefront 生产路径的候选（生产 row-655 路径的 `ssm_mask is None`，
  `packed_conditions` 已在第一份 receipt 中全 true）。

## 2. 其它

- 无模型、无 ANE、无 gate；只多两个 ~3 ms 的 arm，设备窗口仍是秒级。
- 预登记时间：第一份 receipt 之后、第二次设备运行之前。
- 不修改 `runs/round95-gated-delta-price-20261117/META.md`（主判据保持原样）。
