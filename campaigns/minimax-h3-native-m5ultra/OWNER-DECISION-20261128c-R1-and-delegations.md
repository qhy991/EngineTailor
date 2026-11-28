# OWNER DECISION 2026-11-28 (third): R1 with K=3; D2/D4/D5/D7 and base-metal delegated to the manager

**Owner (chat, 2026-11-28), verbatim:**

> 【owner 答复，其余照提案执行】D1 = R1，K=3；362 帧锚点按 R1 的定义走（阶段起止各跑一次，计入阶段验收）。D3 = 锚点
> 冻结一个镜头即可，或者每次换不同镜头都行，你定。D6 = 非逐字节一致候选的画面审阅全部交给 agy + Gemini 模型来做。
> D2 / D4 / D5 / D7 由你自己决定并记录理由——注意 owner 已选 oracle-referenced 续跑路线，该路线本身预设「以 oracle
> 为老师的单步评估」可用，所以 D4 不应排除它。base-metal 的 recipe_gate 既有失败也由你决定怎么处置。窗口按你的 D7
> 决定开，开之前把时长 / 任务上限 / GPU 小时数报给 owner 知晓即可。

## Reading

- The D-numbers are **revision 1's** list (git `874db3f4`). Each answer only fits that list:
  - D1 R1 vs R3 and K;
  - D3 which 362 shot;
  - D4 whether M2 is excluded;
  - D6 the visual reviewer.
- This is the owner's latest explicit choice. It **supersedes revision 2's B-1 composition**, where every admission
  ran one 362-frame pair. Revision 2's cost correction still prices the 362 anchor: a run is a model estimate of
  ≈ 76 min (70–82), not yet measured.
- "其余照提案执行" means the remainder follows revision 1. That includes revision 1 step 4: the 362 anchor capture is
  frozen **by the owner** (testdata). The manager prepares the exact package.

## Owner decisions

- **D1 = R1, K = 3.** Admission is:
  - `m4-water-107` × 3 pairs, which carries the gain test;
  - plus the six 22-frame cells × 2 pairs as a no-regression guard;
  - with every run byte-identical, or passing the oracle gate once G is approved.
- **362 anchor.** Run once at stage start and once at stage end, 1 pair each. The end run counts toward stage
  qualification.
- **D6.** Visual review of every non-byte-identical candidate is done by agy with a Gemini model.

## Manager decisions (delegated), with reasons

### D3: one shot, `p4-water-362`, frozen once

The cell is s4-water at 1344×768×362, fl2va, with m4's frozen anchor `anchor-s3-last.png`.

- The anchor's job is a start-vs-end comparison and a check that m4 ranks candidates as production does. Both need
  the **same** shot.
- Compute does not depend on content: the five 362-frame shots have the same N. Rotating shots would add freezes
  (≈ 2.5 GPU h each) and break the start/end comparison without adding timing information.
- m4 is the same shot at 107 frames, so m4 ↔ p362 isolates length.
- No new anchor recipe is needed.

### D2: an A/A-derived floor, measured as an increment over the incumbent

The candidate is measured against the lane tip's own judged position, through the common stock arm.

- Increment: `inc = (1 + c_cand) / (1 + c_incumbent) − 1`, per cell and per pair. Both trials are paired against
  the same pinned stock baseline, so machine drift cancels.
- Incumbent: the latest exact, measured admission row whose `vendor/h3c` tree equals the lane tip's.
  - If there is none, the judge refuses. The single exception is `incumbent_bootstrap_commit`, the stage-2 seed,
    whose incumbent is stock.
  - Every candidate must descend from the lane tip.
- **ADMITTED** requires all of:
  - every run exact;
  - every 22-frame cell's increment ≤ +√2·noise.cell;
  - m4's 3-pair median increment < −noise.m4;
  - **each** of the 3 m4 pair increments < 0.
- **REJECTED**: a guard is broken, or the m4 increment is > +noise.m4.
- **NOT_SIGNIFICANT** otherwise. That is "neutral": the gate passes it only with `--accept-neutral`, which is given
  to ENABLE-type and qualification tasks.
- **noise.m4** = max(1%, 3 × the trial-to-trial spread). This is revision 1 step 3: two admission trials of the
  seed tip. Until those two trials exist, a provisional 1% is used.

Reasons:
1. The old max(3%, 3×A/A) floor was set for 22-frame cells, where fixed-cost jitter dominates. It would have
   rejected the tip itself (−2.92% on m4) and every lever under 3%.
2. Against stock, ADMITTED is meaningless after the tip. Every stage-2 candidate inherits the tip's −2.9%, so a
   candidate slower than the tip would still be admitted. Auto-merge is on and keys off this verdict.
3. The 3-of-3 sign rule is free at K = 3. It is the cheap half of revision 1's 5-pair stability option.
4. The incumbent lookup fails closed and needs no per-merge edit of the owner-protected `judge.json`.

### D4: M2 (oracle-as-teacher single-step) is in

The owner's oracle-referenced route presupposes it.

- M2 and M4 (op-level, real production-N activations) are the sensitive metrics.
- M1 (frame-level, free from the admission frames) is the guard.
- The stock-int8-referenced Layer T stays cancelled.

### D5: oracle = existing BF16 path; FP32 reference only at op level

The oracle uses BF16 weights and activations through the existing `--use-slower-bf16-*` fallbacks, plus the existing
NAX BF16 attention with FP32 accumulation. Attention-kernel candidates also get an FP32 reference at op level (M4).

- The path exists, is reviewed, and can be tested for determinism now.
- It costs about 1.1× stock: ≈ 82 min at 362 frames, against ≈ 4–5 h for an FP32-attention full run.
- It is strictly more precise than every candidate class targeted: int8 attention and int8 GEMM variants.
- **Reopen trigger:** G calibration cannot separate the controls because the oracle's own BF16 attention error is
  comparable to the candidate deltas.

### D7: window, task cap, GPU hours

**Window: 84 h**, starting at stage-2 init.
- 1 worker. Task cap **25** (fresh counters). `max_consecutive_stops` 3.
- Worker defaults follow the directive: claude/infini-ai/deepseek-v4.1-flash/high, fast=0.
- Kernel tasks (int8/flash attention) use `rlar`, actor flash, reviewer opus-high, `hmz_max_cost` 30, as in stage 1.
- Visual review: agy + Gemini.

| phase | GPU h | wall h | content |
|---|---:|---:|---|
| R (ruler) | ≈ 10 | ≈ 13 | two tip admission trials, owner 362 freeze, stage-start 362 pair, m4 kernel census |
| G (oracle gate) | ≈ 12.5 | ≈ 20 | oracle determinism and references (s2/m4/362), 11 controls (M1/M2/M4), Layer-O A/A |
| O (optimize) | ≈ 29 | ≈ 41 | ≈ 9 candidate tasks at ≈ 4.7 h each |
| Q (qualify) | ≈ 4 | ≈ 7 | admission on the exact tip, stage-end 362 pair, Layer O, visual review, promotion |
| reserve | | 3 | at least the 90-minute final reserve |
| **total** | **≈ 55** (50–62) | **84** | ≈ 17–20 tasks used of 25 |

Unit prices:
- admission ≈ 75 min: 22-frame guard 19.7 + m4 3 × 18.2 + overhead;
- m4 screen (the `milestone` tier) ≈ 20 min;
- 362 pair ≈ 2.5 h (model estimate).

Early-close rules:
- G STOP closes the stage after any remaining exact candidates.
- Three consecutive STOPs force a replan or a close.
- If the first 362 baseline run exceeds 90 min, the 362 budget lines are re-priced before the stage-start pair.

### base-metal recipe_gate: fixed and republished

- **Cause.** `orchestrate.recipe_gate` reads `base-manifest.exclude` but skips inverted patterns. So 11 Apple sources
  were unclassified on main itself, not only in base-metal: inkling2 native/vendor and `minimax_h3/vendor/h3c`.
- **Fix.** They are target engines, not reusable implementation, so they are classified explicitly (main
  `d6d4ad80`). The base projection is unchanged.
- **Checks.**
  - The recipe gate passes with 0 unclassified.
  - `tests/test_recipe_gate.py` passes 7/7.
  - `make_base.sh --check --profile metal` passes: SUBSTRATE, METAL LIBRARY, RECIPE GATE, and 22 profile tests.
- **base-metal republished:** `a4aeba49` → `9ccbbc8e` (sync to main@`d6d4ad80`). The ref is local; nothing was
  pushed.

---

## Owner clarification (2026-11-28, later the same day): binding, supersedes D1's anchor clause and the D2 rule above

> 【澄清上一条，请以此为准】owner 的原话是「从真正生产场景，该测试的还是要测试的」——这支持你前面自己提的准入设计（362 帧
> 长片进逐候选），而不是旧 R1 那种「锚点只在阶段起止跑」。上一条我把旧 R1 的定义转给你是我的错；你已经重排过 D 编号，请一律
> 按内容对应、不要按编号对。你现在 OBJECTIVE.md 的验收段把 anchor tier 写成「stage start and stage end only; Never
> admission」，结果是生产形状（362 帧、注意力约占 87%）在逐候选准入里完全没有门槛，只能在阶段末才发现回退。请改成两段式门
> （或等价的方案，你定）：m4-water-107 的 3 对当逐候选初筛，便宜、输家只付约 20 min；通过初筛的候选再付 1 对 p4-water-362
> 作生产形状确认，确认通过才 ADMITTED。这样 362 的门槛开销只落在赢家身上（大约每几个任务一次 2.5 h），而不是每个候选都
> 付，节奏代价可控。其余照你写的执行。D7 你已获 owner 授权自行决定；那次 p362 基线定价运行按你的判断执行，报价出来后把时长 /
> GPU 小时数报给 owner 知晓。

**Reading.**
- Decisions are matched by content, not by D number.
- The anchor clause of D1 ("stage start and end only") is withdrawn. The production shape is now gated per
  candidate.
- D3 (one shot, `p4-water-362`), D4, D5 and D6 stand.

**The two-stage gate, as implemented.** Judge tier `admission`; details in
`infra/20261128-judge-admission-tier.md`.

The trial runs sequentially, in decision order:
1. **Screen**: `m4-water-107` × 3 pairs. A candidate stops at the first m4 pair that is not faster than the
   incumbent (a loser pays ≈ 20 min), and after 3 pairs if the median is not below −noise.m4.
2. **Guard**: the six 22-frame shots × 2 pairs (≈ 20 min). It stops at a cell above +√2·noise.cell, or a suite
   above +noise.cell.
3. **Production confirmation**: `p4-water-362` × 1 pair. Only screen winners reach it.

**ADMITTED** requires all of:
- m4 < −noise.m4, with all 3 pairs faster;
- the guard passes;
- p362 faster than the incumbent **by more than noise.p362**, so production gain is confirmed beyond noise;
- every run byte-identical (from G on: or passing Layer O).

The confirmation bar comes from review round 2, item 3: "< 0" on one pair would be a coin flip for a
shape-specialised change.

**Other verdicts.** p362 slower than the incumbent by more than noise.p362 is **REJECTED** (a production
regression). Anything in between is NOT_SIGNIFICANT.

A re-score of the lane tip itself runs all three stages without stopping. That covers the R-phase A/A and the final
qualification, so the stage-start and stage-end anchors come out of these re-scores.

**D2 amended** (review round 1, findings #1, #2, #5):
- The statistic is the **median of per-pair changes**.
- The incumbent is the **earliest complete exact ADMITTED row** of the lane tip's vendored tree (the merged winner),
  else the earliest complete re-score of the lane tip commit, else stock for that re-score only. No bootstrap pin:
  it is circular, because the seed must contain the gate pinned to the config that would name the seed.
- The 22-frame suite guard (+noise.cell) is part of the rule.
- No optional stopping applies **per engine tree** against the same incumbent, not only per commit.
- Option B's "keep the stage-1 path in gate_judge" is reversed. The judge keeps `full` and re-derives trial 23 (a
  test); the stage-1 gate verification is archived with the promotion.

**p362 pricing run.**
- Executed by the manager under this authorization: one stock-baseline fresh process, the cell defined in memory
  only, testdata untouched.
- The result and the revised D7 are recorded below once the run finishes.

### p362 price (measured) and D7 (final, manager)

**Pricing run** (`evidence/p362-pricing-20261128.md`): stock p4-water-362 takes **4711.6 s = 78.5 min**.
- That is 2.6× the 61 min/pair reference's per-run share (linear in frames) and inside the revision-2 model's
  70–82 min range.
- Denoise is 95.4%, video VAE decode 4.0%. Peak footprint 40.8 GB.

**Prices under the two-stage gate:**

| outcome | GPU min |
|---|---:|
| loser stopped at m4 pair 0 | ≈ 20 |
| stopped at the end of m4 | ≈ 56 |
| stopped at the guard | ≈ 76 |
| complete (p362 pair 156.8 min) | ≈ 233 (3.9 h) |
| expected per candidate (40/30/10/20% mix) | ≈ 79 |

**D7 (manager decision):**
- **Window: 84 h** from stage-2 init.
- **Task cap: 25.** One worker; `max_consecutive_stops` 3.
- **≈ 58 GPU h** estimated:

| phase | GPU h | content |
|---|---:|---|
| R | ≈ 11 | owner p362 freeze 2 × 78.5 min, two complete re-scores (A/A and stage-start anchor) 2 × 3.9 h, m4 census |
| G | ≈ 14 | oracle determinism and references on m4 and p362, 10 m4 + 4 p362 controls, M2/M4, Layer-O A/A (one re-score) |
| O | ≈ 27 | about 10 candidate tasks × (self-tests ≈ 45 min + 2 screens + an expected 79 min admission) |
| Q | ≈ 6 | complete re-score of the final tip (also the stage-end anchor), oracle p362, qualification |

Worker defaults: claude/deepseek-v4.1-flash/high, fast = 0. Visual review by agy + Gemini.
