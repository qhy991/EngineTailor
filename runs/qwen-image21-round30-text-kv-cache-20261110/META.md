slug: qwen-image21-round30-text-kv-cache-20261110
round: 30
issue: https://github.com/qhy991/EngineTailor/issues/259
branch_apxinf: agent/text-kv-cache-902acd870cf5 @ eef5e4ad（= origin/main 93dfa232 + 7777387a(cherry-pick e7b83496) + eef5e4ad(KV 查询前移 + LRU touch 单调化)；port diff 存 experiments/qwen-image21-round30-text-kv-cache-20261110/text_kv_cache_port.diff）
base_apxinf: 93dfa232（origin/main；锚二进制 = base-r25 worktree @ 8c9c3724，经 diff 验证运行时同源）
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB（macOS 27.0.1；双 Metal 锁 sorted 阻塞；兄弟线 clef-m4-ane-env 间歇持锁，排队如实入账；swap used 臂前 ≤1.5 GB，8 GB 红线全程未触）
workload: long-zh @512² seed 44（T=2034）ABBA 四臂 + 回滚臂 + 未改二进制锚臂；comp-en @512² seed 42 两臂。40 步、step-cache 0.25、ANE 默认开。round-2 = F_NOCACHE 探针复跑六臂。
lever: 跨请求 DiT text-K/V 磁盘缓存（round-23 #239 登记、从未测量的 B+ 方向；KV 查询前移至 encode 之前）
verdict: KEEP（机制与配对增益成立；owner「swap 干净」字面条文在本机 churn 下不可达，口径修订与证据如实申报，留 owner 裁定）——parity 6/6 位级一致（max|Δp|=0 ≤0.035，42/42 等价）；ABBA pair a −6.35% / pair b −8.21% e2e 每命中（control 簇 spread 1.7%）；peak 6.24→5.70 GiB；KV load 0.58–0.63 s ≤1.5；回滚臂 ≡ 未改二进制 ≡ cold 簇；comp 无回退；round-2 pair b 复现 −7.52% 且六臂跨轮位级一致。
effect: 候选二进制默认开启（APXINF_QWEN_IMAGE_TEXT_KV_CACHE=0 回滚）；首绘付 ~1.6 s store；命中场景 = 重掷/复跑/截断尾编辑（同 round-22 B）。F_NOCACHE 探针（8a4afa02）reject 回退：读 +0.3–0.5 s、写 +0.1–4.6 s、swap Δ 未降。
archive_only: false
started_utc: 2026-11-09T17:00:15Z
finished_utc: 2026-11-09T18:40:00Z
skills:
  - apple-ane（ANE offload 既定结论沿用；text 路径配置不变性核对）
recipes:
  written:
    - disk-cache-derived-read-only-tensors（WIN：派生只读张量落盘缓存 + 查询点放在输入变死处 + LRU touch 单调化；F_NOCACHE 失败模式入账）
  consulted:
    - text-encoder-layer-prefetch-overlap（round-19 内存门/purge 惯例）
    - ane-offload-marginal-trade-and-engine-contention（ANE 争用税背景）
wiki:
  consulted: []
raw_evidence: experiments/qwen-image21-round30-text-kv-cache-20261110/（PLAN.md、RESULT.md、run_round30.py、analyze_round30.py、analysis.txt、analysis2.txt、timeline_round30.py、timeline_round30.png、suite.log、arms/round{1,2}/ 各臂 receipt.json、ppm_md5.txt、text_kv_cache_port.diff）
notes: 过程事件如实入账：①本机默认 SDK MacOSX27.0 .tbd 与 CLT tapi 不兼容（构建钉 SDKROOT=MacOSX26.5.sdk）；②round-18 的 >5000 swapout 自动重跑规则在本机每臂触发且重跑读数不变（cold-a 45,816→38,872），第二次移动毁数据——改保留臂+步墙漂移判窗（PLAN §4 修订）；③兄弟线两次持锁致臂排队（wall 入账，generate 窗不受影响）；④round-22 的 T=2034 冻结锚在 ANE 默认开后已失效，parity 对照改用同窗口同二进制 + 未改二进制锚。
---

# META — #259 Round 30（B+：跨请求 DiT text-K/V 缓存 → KEEP，口径申报）

见同目录 `RESULT.md`。
