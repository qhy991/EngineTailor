---
slug: qwen-image21-round25b-attn-v-split-20261109
round: 25b
issue: https://github.com/qhy991/EngineTailor/issues/242
branch_apxinf: agent/attn-v-split-open-cake @ 83fe82e1（base 8c9c3724；实现 diff 存 experiments/qwen-image21-round25b-attn-v-split-20261109/attn_v_split.diff）
base_apxinf: 8c9c3724（round-25 收档后 tip；base 二进制同源构建用于回滚锚）
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB（双 Metal 锁 sorted 阻塞单窗；swap 全程 ~1 GB；首个窗口 17:44 被并发 MiniCPM-244 线污染作废，本文为 18:20–18:34 干净窗）
workload: 512² composition-en seed 42、40 步、step-cache 0.25；ABBA 六臂（a1/b1/base1/b2/a2/base2）
lever: attention `to_v` 收缩轴切分到 ANE（APXINF_QWEN_IMAGE_ANE_V_COLS=2048/4096，默认 0=回滚）
verdict: NOT-WORTH——e2e 94.24 vs 93.14（+1.2% 变慢，KEEP 门 ≥2% 改善不过）；步中位 −1.1~−1.4%（<2% 门）；parity PSNR 36.76 dB / mean|Δ| 1.57 / max 154 / 0.35% Δ≥32（严格门 FAIL）；回滚 share-off ≡ 未改二进制 byte-identical。机制：to_v feed 排 GPU q/k 后使 ANE predict 真重叠（GPU 阻塞腿 −10 s），但 host 串行 Engine 时间（+17 ms/块）吃掉回收 → 块墙持平。按 owner 停止规则收档，不做份额扫；attention 全部可相加切分至此实测关闭。
effect: no code change（实现留开关后默认 0；apxinf PR #70 收敛为设计文档+工具）
archive_only: false
started_utc: 2026-11-09T09:00:21Z
finished_utc: 2026-11-09T10:46:00Z
skills:
  - apple-ane（ANE offload；L13 收益吸收、A47 manifest 键）
recipes:
  written: []
  consulted:
    - ane-offload-marginal-trade-and-engine-contention（round 25 判据：GPU 回收 > 搬量/(速率×争用) + host 串行门 + 驻留门——本轮给出该判据在有真重叠情形下的实测点）
wiki:
  consulted: []
raw_evidence: experiments/qwen-image21-round25b-attn-v-split-20261109/（arms 六臂 run.log/swap.txt/trace.json、driver.log、attn_v_split.diff、timeline_vsplit.png、parity 三图）
notes: 过程事件三连并如实入账：①/usr/bin/env 在本 macOS 剥 DYLD_*（臂变量改 shell 内联前缀）；②brief 的 `--features mlx` 不含 ANE，需 `--features coreml`；③v_split_refusal 曾误拒显式 0 的控制臂（已修并留 0=off 分支）。切分数学离线验证（float32 eps）；candidate 自身确定性（b1≡b2 逐字节）。parity 门的 42/42、max|Δp|≤0.035 系 Clef 线口径，本目标等价门已映射并标注待 owner 确认。
---

# META — #242 Round 25b（to_v 收缩轴切分 A/B → NOT-WORTH）

见同目录 `RESULT.md`。
