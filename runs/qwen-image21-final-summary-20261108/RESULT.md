---
slug: qwen-image21-final-summary-20261108
round: 20
issue: https://github.com/qhy991/EngineTailor/issues/225
title: Qwen-Image 2.1 / M4 优化线收尾总结（相对 L1 最终数字 + 归因 + STOP 清单 + 剩余空间判断）
verdict: KEEP（收尾总结，archive_only；无新测量，全部数字追溯到已合并 RESULT）
summary: Round-20 wrap-up on the frozen round-18 baseline_pin. Final vs-L1 (generate, paired-anchored): mflux −36.8%/−38.9%/−36.3% and ApxInf −46.3%/−45.0%/−43.5% at 512²/1024×576/1024². Attribution relative to L1: upstream step-cache −31.0%~−32.6% (main term, both lines), upstream MPP+fused DiT −10.6%~−14.5% (ApxInf), ours BM64 −2.6%~−7.0% (mflux), prefetch long-prompt encode −22.7%/e2e −1.49% (ABBA), causal SDPA encode −0.84 s (paired, pre-pin base), ragged-M 1328² −3.2% (paired). STOP ledger: text-cache mx.compile, step pacing/DVFS, first-eval pre-touch, SDPA kernel route (87–90% of attainable peak; perfect-kernel bound 0.47%/0.74% < protocol repeatability), elementwise fusion, step-cache r=0.5 quality 0/4, VAE untiled, token-cap semantic 5/5 FAIL, long-prompt attention no-headroom, hires direction NOT-WORTH, 1328² full-window prefetch paging (fixed in round 19), 1328² prefetch e2e thermal artifact unpaired. Remaining space: attention/VAE/prefetch residual not worth it; text-encoder quantization below noise + needs quality gate; text_cache Q4→MPP and 1328² prefetch ABBA optional-low-priority on owner request only. CAMPAIGNS.md/BACKLOG.md closure proposed, not flipped.
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
archive_only: true
started_utc: 2026-11-07T23:25:00Z
finished_utc: 2026-11-08T00:00:00Z
---

# Round 20 — Qwen-Image 2.1 / M4 优化线收尾总结

交付物 = 同目录 **[SUMMARY.md](SUMMARY.md)**（相对 L1 的最终数字表、上游 vs 我们归因、已 STOP 清单、剩余空间判断、复现入口、状态更新提议）。本轮不做新测量；所有数字追溯到已合并的 RESULT/PR（来源逐条标注于 SUMMARY 各表）。

- 基线：round-18 冻结 baseline_pin（mflux 0.22.0 / MLX 0.32.3 / apxinf-metal `6c6407ed` / 快照 `c78c0880`）；L0/L1 臂定义与跨轮对照作废声明见 SUMMARY §0。
- 证据分级：[配对] / [锚定] / [未配对] 三级标签贯穿全文；1328² prefetch e2e 热伪影、ApxInf residual 机制解释等未配对项如实标注。
- 状态更新：CAMPAIGNS.md / BACKLOG.md 只提议、不翻状态（SUMMARY §6）。
