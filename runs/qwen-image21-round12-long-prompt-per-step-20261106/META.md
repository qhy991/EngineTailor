---
slug: qwen-image21-round12-long-prompt-per-step-20261106
round: 12
issue: https://github.com/qhy991/EngineTailor/issues/200
branch: agent/long-prompt-attention-27679be0496f
base_commit: ff70f07
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 1024x1024 (primary); 10-step mechanism + forced-eval locus arms; token-cap lever 10-step paired + A007 four-case 40-step quality (512x512, 1024x576); composition-en / medium-zh / long-zh; BM64, step-cache OFF for mechanism/diag
lever: 机制探针（text_len → per-step → attention/MLP 落点）+ token-cap 文本 token 压缩（LanguageTokenizer.max_length 2048→512）
verdict: STOP (lever L2 quality) + mechanism KEEP (measurement, archive_only)
effect: 机制三点 text_len 55/917/2,034 → mean per-step 20.75/21.45/22.31 s（long−short +1.57 s/step，+7.5%；每 token 边际 0.83→1.75 ms，2.1×，非严格线性），text_cache 6.13→20.68 s（O(L²) 项），generate +31.5 s（+14.0%）；forced-eval 落点 = attention（attn 8.53→9.97 s/step +1.45 s，mlp 恒 12.58 s，attn 占比 40.4%→44.2%，占 per-step 差 92–98%）→ M1/M2 成立，+1.1 s/step 落在 attention 而非 qmm/MLP。token-cap=512：text_len 2,034→498，mean per-step −1.17 s（−5.2%），text_cache −13.29 s（−64%），generate −25.77 s（−10.1%），peak 6.00 GB/swap 平，L1 性能通过；但 long-zh 4,278 字信息图同 seed 10 步 Vision 五维 rubric FAIL 5/5（PSNR 11.685 dB，SSIM 0.71765，OCR 全文/行级均不等）→ falsifier L2 触发 STOP。A007 四例 reviewed-tolerance-v1 **bit-exact PASS**（四例均 <512 tokens，杠杆为 no-op，仅短套件无回归对照）。适用：单次长 prompt 请求；重复同 prompt 的进程内 embedding/text-KV 缓存已使 text_cache 近零，本杠杆无效。
archive_only: true
started_utc: 2026-11-06T14:00:00Z
finished_utc: 2026-11-06T15:20:00Z
skills:
  - enginetailor-measurement-design
  - enginetailor-profiling
  - enginetailor-engine-design
  - metal-profile-report
recipes:
  - written: token-truncation-speeds-attention-but-fails-long-infographic-semantic-review
  - consulted:
      - mlx-lazy-node-construction-is-not-submission (HELD: lazy node ≠ submission; receipt host_ms None under trace-OFF expected)
      - ane-resident-mlp-gain-needs-unified-memory-headroom (HELD: all arms peak ~6 GB, swap flat)
raw_evidence: local (experiments/qwen-image21-timeline-m4-20261105/runs/round12/, gitignored)
---

# META — #200 Round 12（长 prompt 每步开销：机制 + 有界杠杆）

见同目录 `RESULT.md`。判定 = **机制 `KEEP`（测量，archive_only）+ token-cap 杠杆
`STOP`（falsifier L2 语义）**。token 轴三点（trace-OFF、step-cache 关、1024²、
BM64）text_len 55/917/2,034 → mean per-step 20.75/21.45/22.31 s，long−short
**+1.57 s/step**（issue 的 +1.1 s 为跨热态下界）；forced-eval 双臂证明
**+1.45 s/step 在 attention、MLP 恒定**（attn 占比 40.4%→44.2%）。token-cap
2048→512 性能有效（per-step −5.2%、text_cache −64%、generate −10.1%），
A007 四例 bit-exact PASS，但 long-zh 信息图同 seed 语义 **Vision 5/5 维 FAIL**
（PSNR 11.685 dB，OCR 行级不等）→ **L2 STOP**。适用条件：仅单次长 prompt
请求（重复同 prompt 已有进程内缓存）。**交付限制**：diag 臂为 eager 非生产
compiled（绝对 per-step 不代表生产），diag/512² 交叉校验未做，单向配对，
agent 无图能力（long-zh 结论依赖 Vision+OCR 代理，panel 供人工）。PR
`archive_only`（RESULT/META/runs + EXPERIENCE/recipe/INDEX，无生产代码语义变更；
`experiments/` 测量装置新增）。
