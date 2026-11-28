# Campaign PLAN — minimax-h3-native-m5ultra-stage2

Objective: `campaigns/minimax-h3-native-m5ultra-stage2/OBJECTIVE.md`
Floor: `docs/OPTIMIZATION-FLOOR-checklist.md`

**Owner authority.** In `campaigns/minimax-h3-native-m5ultra/`:
- `OWNER-DECISION-20261128-ruler-first.md`: ruler, then gate, then optimization.
- `OWNER-DECISION-20261128b-option-B.md`: the cost correction.
- `OWNER-DECISION-20261128c-R1-and-delegations.md`: **binding**. R1 with K = 3, the D2–D7 reasons, and the base-metal
  fix.

**Stage 1:** `campaigns/minimax-h3-native-m5ultra/` (CLOSURE-REPORT, EXPERIENCE, recipes). Read its "Directions" and
"Decisions log" before proposing a lever; do not re-run a stage-1 loser.

## Handoff state (stage-1 manager, 2026-11-28T06:30Z)

- **Campaign.** Initialized 2026-11-28T06:25:42Z; deadline **2026-12-01T18:25:42Z** (84 h). Task cap 25, one
  worker, `min_e2e_gain` 0.03.
- **Seed and lane.** Lane `campaign/minimax-h3-native-m5ultra-stage2` = seed `4cab5503`, an existing-target seed
  from main. Its vendored h3.c is the stage-1 tip `fa12c653`.
- **Main.** `827e1036`, which adds the prepare-step sandbox env and the gate re-pin.
- **Judge config.** `~/.config/enginetailor/minimax-h3-judge/judge.json`, sha256 `38006e7f…`:
  - `lane_branch` = the stage-2 lane;
  - noise = cell 1.5%, suite 3%, **m4 1% and p362 1% (both provisional, until R3)**;
  - `tools` pins ffmpeg/ffprobe 9.1 (real path + sha256).
  - Backups: `judge.json.bak-202611281425/1427-pre-admission`. The stage-1 config is archived in
    `campaigns/minimax-h3-native-m5ultra/infra/judge.json.20261128-stage1-final`.
- **gate_judge.** Main's copy pins `38006e7f`. The **lane's evaluator copies intentionally stay at the seed** (pin
  `5cf3e1c7`): candidates carry the lane copy, which equals the lane, so they pass the judge's evaluator check.
  Workers and the verifier run **the controller's copy on main** (template §4b). Re-pins happen on main only; never
  merge main into the lane.
- **Service.** tmux `owner-minimax-h3-judge-service`, `serve --until 2026-12-01T18:25:42Z`, log
  `~/Research/minimax-h3-judge/service.log`. Restart it with the same command after every re-pin, and only from a
  detached tmux or launchd context.
- **Ledger.** Trials 1–24 are stage 1 (ruler v2). Stage 2 continues at 25.
- **Infra record.** `campaigns/minimax-h3-native-m5ultra/infra/20261128-judge-admission-tier.md` (8 review rounds,
  final APPROVE). Evidence: `evidence/p362-pricing-20261128.md`, `evidence/sandbox-gpu-check-20261128.md`.
- **Owner action pending: the p362 freeze** (`OWNER-FREEZE-p4-water-362.md`). Until the freeze, every
  `admission`/`anchor` trial is refused ("owner freeze pending"); `milestone` (m4) trials work. After the freeze:
  - run `infra/deploy_admission_tier.py --lane … --noise-m4 0.01 --noise-p362 0.01 --write` (the testdata pins
    change);
  - re-pin `gate_judge` on main, commit, and restart the service.

## Budget (D7)

- Window: 84 h. Tasks: 25. One worker. `max_consecutive_stops`: 3.
- About **58 GPU h**.
- Workers: claude / deepseek-v4.1-flash / high, fast = 0. Kernel tasks run `rlar` with actor flash and reviewer
  opus-high, `hmz_max_cost` 30.
- Visual review of every non-exact change: agy + Gemini (D6).

| phase | GPU h |
|---|---:|
| R | ≈ 11 |
| G | ≈ 14 |
| O | ≈ 27 |
| Q | ≈ 6 |

**Unit prices** (measured; `campaigns/minimax-h3-native-m5ultra/evidence/p362-pricing-20261128.md`):

| item | GPU min |
|---|---:|
| p362 stock run | 78.5 |
| p362 pair | 156.8 |
| m4 pair | 18.2 |
| admission stopped at m4 pair 0 | ≈ 20 |
| admission through m4 | ≈ 56 |
| admission through the guard | ≈ 76 |
| complete admission | ≈ 233 |
| milestone screen | ≈ 20 |

## R — ruler (manager; no worker needed except R4)

The admission tier is the two-stage production gate. One trial runs m4 × 3 (screen), then the 22-frame guard × 2,
then p362 × 1 (confirmation), sequentially with early stopping for candidates. A re-score of the lane tip runs
everything. See OBJECTIVE §Acceptance and `infra/20261128-judge-admission-tier.md`.

0. **R0 — p362 pricing run** (done before init by the stage-1 manager). Its result is in
   `campaigns/minimax-h3-native-m5ultra/evidence/p362-pricing-20261128.md`.
1. **R1 — owner freeze of `p4-water-362`** (`OWNER-FREEZE-p4-water-362.md`). Every complete admission trial needs
   it, so **no admission trial can run before it**. The m4 census (R4) and G1 can.
   - After the freeze: re-pin `judge.json` (`infra/deploy_admission_tier.py`, the pins change) and
     `gate_judge.JUDGE_CONFIG_SHA256` on main; run the CPU checks; restart the service.
2. **R2 — seed re-score, which is also the stage-start anchor.**
   `request --id s2-seed-admission-1 --candidate <lane tip> --tier admission --wait --timeout 21600`.
   - Its incumbent is stock. It runs complete.
   - Expected: m4 ≈ −2.9% vs stock, 22-frame cells ≈ −29%, p362 ≈ −0.35%, every run exact. Verdict
     NOT_SIGNIFICANT (a re-score).
3. **R3 — A/A.** The same request as R2 with id `-2`. Its incumbent is R2, so its increments **are** the A/A.
   - Set noise.m4 = max(1%, 3 × |R3 m4 increment|, 1.5 × max |R3 m4 pair increment|).
   - Set noise.p362 = max(1%, 3 × |R3 p362 increment|).
   - Apply both via `infra/deploy_admission_tier.py` (backup first), re-pin `gate_judge`, run the CPU checks,
     restart the service, and record it in the infra file.
   - If noise.m4 > 3% or noise.p362 > 2%, stop and re-plan.
   - Order effect: if m4 pair 1 (BA) differs systematically from pairs 0 and 2 by more than noise.m4 / 3, record it
     and re-plan.
4. **R4 — m4 kernel census** (one diagnostic worker task, modelled on stage-1 `kernel-census-a`). Does attention
   take ≥ 60% of denoise GPU time at N ≈ 34.5k? Also price softmax vs QK vs PV, and the GEMM share.
   - If attention < 50%, re-rank O before G spends its budget.
   - This can run while waiting for R1.

## G — oracle-referenced gate (2–3 tasks, then infra)

- **G1 — oracle determinism and references** (one worker task).
  - Oracle = BF16 weights and activations via `--use-slower-bf16-*`, plus NAX BF16 attention with FP32 accumulation.
  - Show that it is byte-identical across 2 fresh runs on m4.
  - Freeze oracle outputs for s2, m4 and (after R1) p362 into an **evidence** store, not testdata.
  - Measure oracle cost: expected ≈ 1.1× stock.
- **G2 — metric calibration** (one worker task).
  - M2 (oracle-as-teacher single step, allowed by D4) at 4 steps: early, mid, late.
  - M4 (op level at production N, real oracle-trajectory activations; FP32 reference for attention).
  - M1 (frames) as the guard.
  - Excess error = d(candidate, oracle) − d(stock, oracle).
  - Controls:
    - positive: stock, the bf16 fallbacks, an exact re-route, a BF16 flash attention;
    - negative: per-tensor int8 attention, 4/6-bit QK, single-block 1/2/5% perturbations (early/mid/late),
      `--layers 46`.
  - p362 controls start only after R1. Calibrate on m4 first, then confirm on p362.
  - Report the s2 → m4 → p362 N-trend, but never set a threshold on s2.
- **G3 — review and wiring.**
  - Fresh opus review of the calibration report.
  - Layer O enters the judge as an infra change: fresh opus review, re-pin, one A/A.
  - Owner approval was given in advance for the route. **Report the thresholds to the owner** before wiring.
- **STOP rule:** if no metric separates the worst positive from the best negative by ≥ 3× on m4 *and* p362, record
  STOP, run only exact candidates in O, and close early.

## O — optimization (ranked by production share; the m4 composition differs, so check the R4 census)

- **O1 — int8 attention** (QK and/or PV on the 236 TOPS path; per-block scale; smoothing).
  - Bound: about −40% of production time (upper bound).
  - Needs Layer O. Split into a kernel task, then an integration task.
- **O2 — BF16 flash attention (NAX).** About −8 to −12%. Not exact, so it needs Layer O. It is also a G positive
  control.
- **O3 — bundle of small levers:** VAE decode (≈ 4% share), int8 GEMM glue (≈ 9% share), any exact glue fusion.
  Bundle them: alone they cannot clear noise.m4.
- Each candidate task runs `milestone` screens, then one `admission` (screen → guard → p362). Merge only
  ADMITTED.
- After each merge, the next admission's incumbent is the merged candidate's own row: same vendored tree, no
  re-score needed. If a merge changes the tree (a combined merge), the manager re-scores the lane tip first; the
  judge refuses candidates until then.

## Q — qualification

- A complete admission re-score of the exact final tip (`--accept-neutral`). It is also the stage-end anchor.
- Layer O on m4 and p362.
- agy + Gemini visual review of first/middle/last frames per non-exact change.
- Fresh-tip qualification task, then promotion.

## Directions (register with `cli set-direction` before the first dispatch)

`m4-kernel-census`, `oracle-gate-determinism`, `oracle-gate-calibration`, `int8-attention`, `bf16-flash-attention`,
`small-levers-bundle`.

Stage-1 closed directions stay closed unless the census contradicts their evidence. In particular, the fixed-cost
levers are ≈ 0 at production length.

## Decisions log

- 2026-11-28: stage 2 initialized at the D7 budget (84 h / 25 tasks / ≈ 55 GPU h), seeded from main with the
  stage-1 tip.

## Spend

| task | phase | judge trials | GPU min | verdict |
|---|---|---|---:|---|
