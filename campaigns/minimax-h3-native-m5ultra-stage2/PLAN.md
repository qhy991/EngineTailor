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

### G2 design sketch (stage-2 manager, 2026-11-28; refine after G1)

**Why stage 1's Layer T failed, and why excess-vs-oracle should work.** Let e_S = d(stock, oracle) ≈ 0.09, which
is the stock W8A8 error. Then:
- a faithful precision change moves toward the oracle, so its excess is ≤ 0. Examples: the bf16 fallbacks, FP32
  SDPA.
- a faithful re-route adds only rounding-level noise ε ≈ 1e-3, so its excess ≈ ε² / (2·e_S) ≈ 0.
- a systematic harm h adds an excess of ≈ √(e_S² + h²) − e_S. For a 2% single-block gain, h ≈ 0.063 (stage-1
  measurement), so the excess ≈ +0.02.

Caveat: the excess **quadratically suppresses** independent noise. An int8-attention error of ε = 0.03 shows only
≈ +0.005. Report each control's two error components separately:
- d(candidate, stock), the candidate's own perturbation;
- the excess.
Decide the separating statistic on the data, not before it. The opus review checks this choice.

**Cheap controls without new kernels**, as diagnostic patches on top of stage-1 `diag-tf.patch`:
- **Negative.** Fake-quant QDQ of Q and K ahead of the unchanged MPSGraph SDPA: per-tensor int8, 6-bit and 4-bit.
  Plus single-block attention-output gains of 1%, 2% and 5% (early, mid and late blocks), and `--layers 46`.
- **Positive.**
  - stock;
  - each `--use-slower-bf16-*`;
  - `H3_NAX=0` (other GEMM kernels);
  - SDPA in FP32 (`h3_gpu_sdpa_f32` route), which is more precise;
  - `H3_DISABLE_HEAD_MAJOR_SDPA`, a different MPSGraph SDPA layout/route: if non-exact, it is a faithful
    "retile" stand-in for a BF16 flash kernel.
- **Probe, not a control.** Per-block (64/128-token) int8 QDQ of Q/K with K smoothing (subtract the token mean),
  i.e. O1's intended numerics. Its excess predicts whether O1 can pass before any kernel is written.

**Cost cut.** A step-subset teacher-forcing knob runs only k ∈ {0, 6, 13, 19}: load the oracle `in-k`, run one
forward, dump `out-k`. That is 4 forwards instead of 20, so a p362 control costs ≈ 15 min instead of ≈ 78.

**Free-running M1** (frames vs oracle frames) runs only for the controls that sit near the threshold.

**Split.** G2a calibrates on m4 (all controls, M2 + M4 + selected M1). G2b confirms on p362 after the owner freeze:
the oracle p362 reference plus 4 controls. That puts the p362 oracle reference (≈ 85 min) and the controls
(≈ 4 × 15 min) inside the D7 G budget.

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

## Floor mapping (stage-2 manager)

The floor checklist is LLM-shaped. This target maps onto it as follows.
- **Phase 0 (`correctness_baseline`)** holds R and G: ruler, baseline, census and the oracle gate.
  - R4 census → floor item 0.3 (baseline and per-module shares).
  - G tasks → 0.5 (the teacher-forced gate, here oracle-referenced).
  - Phase 0 is recorded complete only after the R3 A/A sets noise and G passes or STOPs.
- **Phase 1 (`path_bringup`)** holds O:
  - attention backend → 1.7/1.8;
  - VAE decode / glue → 1.5.
  - Graph, host-sync and idle are already measured at their floor (stage-1 census: idle 0.001%; see
    `OPTIMIZATION-COVERAGE.md`).
- **Phases 2–4** (TPOT, TTFT, batched prefill) do not apply to a single-shot video DiT. They are skipped with that
  mechanism.
- **Phase 5 (quant)** is subsumed by O1 under Layer O. Phase 6 is Q.

## Decisions log

- 2026-11-28: stage 2 initialized at the D7 budget (84 h / 25 tasks / ≈ 55 GPU h), seeded from main with the
  stage-1 tip.
- 2026-11-28T06:33Z (stage-2 manager, session start):
  - **Directions registered**, with dependency edges:
    - `m4-kernel-census`, `oracle-gate-determinism` (both ready);
    - `oracle-gate-calibration`, which needs determinism;
    - `int8-attention` and `bf16-flash-attention`, which need calibration and the census;
    - `small-levers-bundle`, which needs the census.
  - The stage-1 parked `prepared-weight-memory-type` is not carried. It is a fixed-cost lever worth ≈ 1–3 s per
    process, which is ≪ noise.m4 at production length (p362 fixed cost < 1%).
- **Recipes: all 204 classified** (`evidence/recipe-classification.md`).
  - 34 relevant, linked to stage-2 directions.
  - Stage-1 fixed-cost wins become CEILING_BELOW_BAR at production length.
  - The Layer-E-only CONTRACT_FORBIDDEN reasons were re-assessed for Layer O:
    - the NAX attention / MPP recipes are now relevant;
    - ANE/CPU offload is priced at ≤ 2.8% of p362 before join and contention costs;
    - the schedule knobs stay forbidden.
- **Measured ceilings worth keeping in view** (from stage-1 evidence):
  - at s2, the int8 NAX GEMMs already run at ≈ 221 of 236 TOPS (fc1) and MPSGraph SDPA at ≈ 107 TF/s (≈ 86% of the
    BF16 peak);
  - on this chip, MLX's NAX attention reached ≈ 97 TF/s unmasked (recipe `nax-attention-jit-with-in-kernel-bias`).
  - So kernel-efficiency headroom is small, and the large production lever is **precision**: int8 attention on
    the 236 TOPS path. O2 (BF16 flash) is likely ≤ 10–15% of attention unless the m4 census shows SDPA degrading
    at long N.
- **R4 dispatched first** (`m4-kernel-census-a`, flash, ralph_loop, cap 15, 150 min).
  - It is ≈ 30 GPU-min and can run before the owner freeze.
  - It decides the O ranking (anchors A1–A3) before G spends ≈ 14 GPU h.
  - G1 (`oracle-gate-determinism-a`) is drafted and validated; it dispatches as soon as the slot frees.
- **Owner action still pending: the p362 freeze** (`OWNER-FREEZE-p4-water-362.md`). R2/R3 (two complete admission
  re-scores, ≈ 3.9 h each) and every admission trial wait on it. The GPU queue is serial, so the freeze (≈ 2.6 GPU h)
  runs between worker measurements under the shared lock.

- **2026-11-28T07:19Z: R4 census result (`m4-kernel-census-a`, worker numbers, read-only).**

  Every run was byte-exact, and the measurement closed two ways. Evidence copy:
  `evidence/m4-kernel-census-a/`.
  - Census × 20 steps matches the profile denoise wall to 0.007%.
  - The sweep matches the census SDPA span to 1.94%.

  At m4 (N = 34900) the step is 23.74 s:

  | class | share of step | rate | % of peak |
  |---|---:|---:|---:|
  | MPSGraph SDPA | 72.84% | 100.95 TF/s | 80.8% |
  | int8 NAX GEMM | 26.17% | 216.4 TOPS | 91.7% |
  | glue | 0.98% | — | — |
  | idle | 0.002% | — | — |

  - **SDPA degrades with N:** 103.3 TF/s at N = 4358, 89.5 TF/s (71.6%) at N = 110500.
  - **p362:** N = 111350 from the engine's layout arithmetic. Attention is 90.1% of denoise and 84.3% of the
    process. The fit predicts the measured step to −1.95%.
  - **m4:** attention 61.8% of the process, video VAE decode 10.6%.
  - **A1:** attention ≥ 60%, so int8 attention stays first.

  **O ranking (manager arithmetic).**

  | lever | m4 process | p362 process |
  |---|---:|---:|
  | O1 int8 QK + BF16 PV | ≈ −14% | ≈ −28% |
  | O1 full int8 | ≈ −30% | ≈ −47% |
  | O2 BF16 flash at a constant ~102 TF/s | ≈ 0 | ≈ −11% |
  | O3 glue (closed) | 0.85% share | — |
  | O3 video VAE decode (now the target) | 10.6% share | 4.0% share |

  - O2 helps at m4, the admission screen, only if it beats 101 TF/s at N = 34.9k.
  - The video VAE decode runs **FP32 linear through MPSGraph** (`h3_video_vae.c` `h3_gpu_linear_f32`). A BF16/NAX
    route is a real lever, but it needs Layer O.

  **Census disposition.** Verify red is structural: a read-only task with no judged row. The supervisor archived it;
  it is not counted. Direction `m4-kernel-census` → tested_stop. Review recorded.

  **Worker-host defect.** `/bin/ps` (setuid) cannot be executed inside the worker confinement, so `runner.run_cell`'s
  escape guard fails. Workaround: the census `ps_shim.py` (libproc, read-only, in-process rebind), kept under
  `evidence/m4-kernel-census-a/` and cited in every later task. A proper runner fix is infra; it is not urgent while
  the shim works.
- **2026-11-28T07:25Z: G1 dispatched** (`oracle-gate-determinism-a`). Its task gained the worker-host facts before
  dispatch, so the recorded plan's snapshot is stale; that is advisory.
- **New direction `nax-flash-attention-kernel`**, the G instrument and the O substrate.
  - Why: the OBJECTIVE's G controls include a BF16 flash attention (positive) and per-tensor int8 / 4–6-bit QK
    (negatives). M4 needs an FP32-referenced op harness on real production-N activations. O1 and O2 both need the
    same custom NAX kernel.
  - So one op-level task (`attn-kernel-substrate-a`: rlar, flash + opus-high, cap 30, 420 min) builds:
    - K1, BF16 flash;
    - K2, int8 QK with per-block scales and K smoothing, BF16 PV;
    - K3, K2 with int8 PV;
    - N1, per-tensor int8;
    - N2, 6/4-bit QK;
    - plus the harness.
  - Nothing is admitted from it. Its GPU use is short, so it overlaps the owner freeze and the R2/R3 re-scores.
  - Dependency order: G1 → kernel substrate → G2 → O1/O2/VAE.
  - `small-levers-bundle` is re-scoped to the VAE decode and now also depends on calibration.

- **2026-11-28T08:08Z: G1 result (`oracle-gate-determinism-a`, worker numbers; read-only, so verify red is
  structural).**
  - The oracle flags O remove all int8 GEMM and quantize kernels from the DiT step (0 vs 8 under stock).
  - Two fresh oracle processes are byte-identical in frames, PCM and 80/80 per-step dumps, on s2 and on m4.
  - Cost: 1.26× stock wall at m4 (709 vs 560 s), 1.33× the denoise stage; peak 12.8 GiB.
  - Distance d(stock, oracle) at m4, as velocity rel-L2:
    - video: median 0.080, max 0.134;
    - audio: median 0.295, max 0.513, cosine down to 0.87, so **audio is ≈ 3.5× more sensitive**;
    - the latent drift grows from exactly 0 at k = 0 to 0.11 video / 0.45 audio at k = 19;
    - frame PSNR at m4 has a median of 28.4 dB.
  - Stock runs with the dump instrument reproduce the frozen capture exactly.
  - **Store v1** has been copied to `~/Research/minimax-h3-oracle/v1/`, verified against the manifest (461 files,
    0 mismatches) and made read-only (`evidence/oracle-gate-determinism-a/STORE-MATERIALIZED.md`). The worker
    confinement could not write it there itself.
  - Direction → tested_stop. Review recorded.
- **G1's key caveat changes the G2 design.** The oracle's attention is the *same* MPSGraph BF16 SDPA as stock's.
  So for attention candidates, excess-vs-oracle cannot reward a kernel more precise than MPSGraph; it would even
  penalize one. G2 will therefore use two references:
  - **R_gemm** = the G1 oracle (BF16 GEMMs), for GEMM-side changes such as the VAE route or W8A8 variants.
  - **R_attn** = stock GEMMs + FP32 SDPA (the existing `h3_gpu_sdpa_f32` path; a G2 diag knob routes the DiT call
    there), for attention candidates. It isolates attention precision exactly, because only the attention call
    differs.
  - Excess = d(cand, R) − d(stock, R) under the same teacher-forced inputs, at k ∈ {0, 6, 13, 19}.
  - M4 is the op-level number from the substrate harness: K0's own BF16-vs-FP32 error is the D5 reopen quantity.
  - **Per-modality bars**, video and audio separately. A single bar would be mis-set by ≈ 3.5×.
- **2026-11-28T08:17Z: `attn-kernel-substrate-a` dispatched.** Its inputs were switched to a free-running oracle
  m4 run, cross-checked against the manifest sha256. It also gets the worker-confinement facts. The recorded plan
  predates these edits; that is advisory.

- **2026-11-28T09:53Z: substrate result (`attn-kernel-substrate-a`, worker numbers; read-only, so verify red is
  structural).**

  | kernel | TF/s at N = 34900 | TF/s at N = 111350 | numerics |
  |---|---:|---:|---|
  | MPSGraph incumbent | 103.0 | 89.3 | — |
  | K1, BF16 flash | 30.8 | 29.3 | faithful (op excess over MPSGraph ≈ 0) |
  | K2, int8 QK | 16.4 | — | — |
  | N1 per-tensor int8, N2 6/4-bit | 16–19 | — | — |
  | MLX NAX attention (best known) | 94.1 | 78.7 | — |

  - K1's softmax phase is 56% of its time; the matmuls alone reach 69.5 TF/s. Parallelizing the softmax only
    reaches 37.2 TF/s, because barriers and the threadgroup round trip dominate. The register-resident MLX design
    was not ported.
  - **Manager finding** (`evidence/attn-kernel-substrate-a/MANAGER-LAYOUT-FINDING.md`): the real-point int8 errors
    and A3 are **invalid**. The oracle-run Q/K/V are row-major `[N, 56, 128]`: `h3_gpu.m:3866` takes the
    head-major route only for ≤ 2048 rows. The harness read them as head-major. A3 is unknown, not failed.
  - **Dispositions:**
    - `nax-flash-attention-kernel` → tested_stop (instrument delivered; speed falsified as built).
    - `bf16-flash-attention` → **parked**: no measured design beats MPSGraph. Reopen trigger: a register-resident
      kernel ≥ 105 / ≥ 95 TF/s.
    - `int8-attention` re-priced: int8 QK at MLX-class efficiency ≈ −11% m4 / −13% p362; int8 QK + PV ≈ −28% / −36%.
      Its first task is the register-resident port. Escalate that actor beyond flash: this round did not port the
      asked design.
- **2026-11-28T10:10Z: G2a dispatched** (`oracle-gate-calibration-a`: rlar, flash + opus-high, cap 30, 420 min).
  - Two references:
    - R_gemm, the G1 oracle;
    - R_attn, stock + FP32 SDPA (diag knob).
  - Every control is teacher-forced on the stock m4 trajectory at k ∈ {0, 6, 13, 19}, with a byte-exact zero floor.
  - Per-modality excess.
  - M4 on stock-trajectory dumps, after a byte-exact layout pin.
  - M1 free-running at production length for up to 7 controls; PNGs are saved for D6.
  - Int8 controls use **exact QDQ emulation**: per-tensor scales folded into the SDPA scale; per-block power-of-two
    scales, a conservative proxy.
  - **The n1 question is open.** The OBJECTIVE lists per-tensor int8 attention as negative. If the data shows it is
    downstream-indistinguishable from positives, that is a control-list miscalibration and goes to the owner (skill
    `enginetailor-acceptance` §3: recalibration is an owner action). If it is clearly harmful and q1 (K2 numerics)
    sits close to it, int8 attention is likely inadmissible. G2a reports; it does not reclassify.
  - If G passes on m4, G2b confirms on p362. The p362 oracle reference does not need the owner freeze, because the
    store is not testdata.

- **2026-11-28T10:20Z: owner — the p362 freeze is authorized and queued, not landed.**
  - An owner supervisor (`~/freeze-p362-20261128-181802.log`) waits for `oracle-gate-calibration-a` to finish and
    the Metal lock to go free.
  - It then runs, in one chain: the cases insert, `freeze --add-cells p4-water-362` (with the 90-minute stop rule),
    smoke, and on SMOKE PASS the commit "minimax-h3: freeze p4-water-362 (owner, D3)" on main. A failure reverts
    the cases edit.
  - **Standing constraints until that commit is on main:**
    - no edits to `testdata/h3-cases.json` or `h3-baseline-capture.json`, and no task that would make them;
    - the manager never runs the freeze;
    - admission and anchor tiers are still refused.
  - **Manager rule derived from it:** `freeze.py` takes no Metal lock. So after G2a ends, **no GPU-using dispatch
    until the freeze commit lands**, about 2.6 GPU h plus smoke. Otherwise a worker run would overlap the freeze's
    baseline runs and its 90-minute guard.
  - CPU-only work continues in that gap: the G2a review and the fresh opus review of the calibration report.
  - After the commit: re-pin `judge.json` and `gate_judge` on main, run the CPU checks, restart the service, then
    run R2/R3.

- **2026-11-28T12:50Z: owner — the p362 freeze failed and self-reverted; the GPU-dispatch hold is released.**
  - `freeze --add-cells` aborted in `build.verify` ("vendored sources changed since this build") before any GPU
    run. testdata is clean.
  - Admission and anchor trials stay refused, and the freeze commit's arrival is open-ended.
  - **Manager diagnosis** (`evidence/freeze-abort-diagnosis-20261128.md`): `freeze.py:151` and `runner.run_cell`
    verify the stock build against *main's* vendored tree. Main holds the stage-1 tip since the promotion
    `8a01611f` (digest `b0be1b59`). The pinned stock tree `~/Research/minimax-h3-judge/baseline/9fd52a1e45fd/…`
    still digests to `6fe9b940`.
  - Two fixes, both the owner's call: the pricing run's `arm_vendor_verification` hook, or a reviewed `freeze.py`
    change.
- **G2a status at 12:53Z:** the worker is still running (round 3; box ends ≈ 16:59Z). Its round-2 RESULT covers
  **M2 only**. M4, M1, the layout pin and D5 are pending.
  - **The phase-G decision waits for the final RESULT.** The anchor is "M2, M4 *or* M1".
  - Then a fresh opus review must explicitly answer the owner's question: are the int8/bit-width negatives alone
    (n1/n2/n3, ± n9) a defensible controlled set? If so, is 3× met on them, on which reference and modality, and
    what follows for phase G? If not, why not.

- **2026-11-28T13:30Z: G2a final (`oracle-gate-calibration-a`, worker numbers; read-only, so verify red is
  structural).**
  - Grounded four ways: zero floor, identity perturb, route identity, and a byte-exact layout pin at 9 stock dump
    points (head-major, offset 0).
  - M2 (21 controls) does not separate under the registered set (0.02×–0.99×). With the gain controls removed:
    audio 7.55×, video 2.56×.
  - M4 (op level) is reported at 521×, with K2 counted as "best negative". K2 is the candidate probe in the task;
    the manager flags this for the review.
  - D5 answered: K0's op error of 1.68e-3 is below every int8 delta.
  - M1 was measured only for the gain controls. Their frame and audio effect exceeds the whole int8→BF16 GEMM swap.
  - Not measured: M1 for the attention modes, p6, and the QDQ emulations at op level.
  - Evidence copied to `evidence/oracle-gate-calibration-a/`.
- **The phase-G decision is pending a fresh opus review** (commissioned 13:35Z, CPU only). It gets the owner's
  question verbatim and checks the reference pairings, the n1 class, K2's role at M4 and the worker's threshold
  statements. The early-close rule is applied only after it.

- **2026-11-28T14:00Z: fresh opus review of G2a** (`evidence/oracle-gate-calibration-a/REVIEW-opus-20261128.md`).
  Every number reproduces from the raw JSON; the framing does not hold.
  - **The owner's question, answered.** {n1, n2, n3} is a defensible negative set (monotone in bit-width, same site as
    the candidate). n1's harm is asserted, not measured.
    - On that set, 3× is met on **audio** (R_attn 7.55×, R_gemm 10.19×, max-over-4-steps excess) and **not on
      video** (2.56×, 2.76×).
    - Phase-G consequence: the literal pass condition is met, if the owner withdraws the gain controls. But the
      separating metric puts the candidate proxy q1 on the harmful side on audio (2.39× over the bar).
  - **Pairing defects.** Every "worst positive" is GEMM-side. The registered attention-side positive p6 was never
    measured.
  - **M4.** The worker's 521× counted the *candidate* K2 as "best negative". On registered controls M4 separates by
    ≥ 1069×, but it is precision-class only: any M4 bar rejects K2, and no faster BF16 kernel exists. So M4 has no
    O consumer.
  - The review also corrected the worker text:
    - the M1 direction for n8 was stated backwards;
    - the "0.295" figure is an audio *velocity* median, not a PCM distance;
    - "0.99×" came from the superseded run;
    - "Vmed" is the upper median, not the median;
    - the D6 PNGs and the threshold section are missing.
- **Manager phase-G decision: (iii).** Rule pre-registered and committed (`25500b5c`) before dispatch:
  `evidence/G-DECISION-RULE-20261128.md`.
  - The statistic is the G2a primary: excess vs R_attn, max over 4 steps, per modality.
  - P = the attention-side positives {p6, r0, hm}; N = n1 as registered; K = k2f (the real K2 numerics, FP32 SDPA).
  - **C1:** N ≥ 3P on both modalities. **C2:** K ≤ √(PN) on both.
  - Continue to G2b only if C1, C2 and the owner withdraws the gain controls. Otherwise G STOP, with O1 recorded as
    measured-falsified (C1 without C2) or ungateable (no C1).
  - Manager forecast: G STOP ≈ 60%.
- **14:10Z: `oracle-gate-discriminators-a` dispatched** (rlar, flash + opus-high, cap 30, 300 min, ≈ 1.5 GPU h).
  - Runs p6, r0, hm, k2f, the n1/q1 reproductions and the floor probe.
  - Adds the M4 bridge split by segment.
  - Runs M1 and saves PNGs for n1 and k2f, for D6.
- **Owner question outstanding:** are the single-block gain controls (n4, n5, n7, n8) withdrawn as harm negatives?
  Only the "continue" branch needs the answer.

- **2026-11-28T15:36Z: `oracle-gate-discriminators-a` ended inconclusive.**
  - The host finalized it with no worker RESULT and the tree left patched, after part A (M2) had completed.
  - **Manager verification:** the validity checks pass (zero floor byte-exact; n1, q1 and R_attn reproduce G2a).
    Re-deriving the rule from raw `m2.json` matches the worker's table. The k1 and k2f modes are implemented as
    specified. The compiled K1 is BF16-class at 9 points.
- **Rule applied, as committed in `25500b5c`** (`evidence/G-DECISION-OUTCOME-20261128.md`):

  | modality | N/P | C1 | K vs bar | C2 |
  |---|---:|---|---:|---|
  | video | 3.87 | true | 0.78× | true |
  | audio | 102.8 | true | 2.67× | **false** |

  - **G STOP.** The result does not hinge on p6: an audio "continue" needs P ∈ [0.0093, 0.0446], measured 0.0013,
    and a floor-level positive fails C1.
  - Directions: `oracle-gate-calibration` and `int8-attention` → tested_stop; `bf16-flash-attention` →
    skip_contract_forbidden.
  - Reported but not applied:
    - a ×1.0001 gain probe reaches audio 0.0458 at k = 0, above k2f's 0.0352;
    - a late-step statistic would pass. Choosing it now would be optional stopping; it is an owner recalibration
      with out-of-sample confirmation.
- **Archive repair.** All 5 tasks had failed to archive on size limits (build trees, `.o` files, prepared weights,
  the staged store, dumps).
  - Large objects moved to `~/Research/minimax-h3-external-evidence/<slug>/`, with `EXTERNAL-MANIFEST.json` per task.
  - The discriminator's 31.8 GB of dumps were deleted with a sha256 manifest.
  - `merge` → escalate → `archive-retained`: **all 5 archived evidence-only.**
- **Closure draft:** `CLOSURE-REPORT.md`.
  - **Open owner scope question:** is a post-DiT video VAE decode gate in scope? That route is 10.6% of m4 and 4.0%
    of p362, non-byte-identical, and per-sample frame distance is meaningful there.
  - Otherwise `stop-early` (stopped_incomplete). Every admission still waits on the freeze.

- **2026-11-28T16:40Z: owner scope ruling.** The post-DiT video VAE decode route is in scope.
  - The first step is a read-only **ceiling and attribution** measurement, with no kernel written.
  - Option 3 (holding for an attention recalibration) is ruled out.
  - A negative ceiling closes the campaign as stopped_incomplete.
  - The owner's freeze fix is in hand: run from a worktree at the pinned baseline commit. Its 2.6 GPU h are held
    until this verdict.
- **Owner addendum: add stage 1's `video-vae-decode-a`.** Done, in `CLOSURE-REPORT.md`.
  - That task attacked the build prefix (compile + 9 GiB weights), not the math. Judge host share 1.29 s per cell;
    ceiling 3.2% of the 22-frame suite.
  - Its trigger 2 (host > 2.5 s per 896×512 cell on the judge host) is not met.
- **Manager attribution from data already on disk** (CPU only):
  - Decoder profile lines: m4 wall 58.21 s, GPU wait 53.24 s, host 4.97 s; p362 190.65 / 186.55 / 4.10 s.
  - So at production shapes the decoder is 91–98% GPU wait. The 896×512 prefix/loop split does not transfer.
  - m4 census VAE window: 95.7% MPSGraph (linear + FP32 SDPA), glue 4.3%, idle ≈ 0.
  - Every decoder op is FP32, and the checkpoint is F32.
  - Manager forecast: C_meas(m4) ≈ 4–7%, against the owner's expectation of negative or marginal.
- **Pre-registered rule** `evidence/VAE-CEILING-RULE-20261128.md`, committed `fa57a7ac` before dispatch.
  - Op-probe FP32 vs BF16 MPSGraph at the exact shapes, with a ±10% reconstruction of the m4 GPU wait as validity.
  - **C_meas(m4) < 2% → close; ≥ 2% → owner discussion.**
- **16:58Z: `vae-decode-ceiling-a` dispatched** (ralph_loop, flash, cap 15, 120 min, ≤ 45 GPU-min, no model runs).

- **2026-11-28T23:03Z: `vae-decode-ceiling-a` result** (worker numbers; the manager recomputed every rule quantity
  from the per-op times; archived cleanly at `runs/vae-decode-ceiling-a/`).
  - **Shapes.** Rows = 2805 per pass at both m4 and p362: 15 tiles at 320 px, 6 and 21 chunks. All call counts match
    the profiles.
  - **FP32 MPSGraph is at its own ceiling:** 21.5–28.4 TF/s against a measured FP32 peak of 28.50 TF/s at 8192³.
  - **BF16 at the same shapes:** 1.5–3.9× faster; the BF16 peak is 120.9 TF/s.
  - **V = 1.0725, PASS** (the batched-encoding variant gives 0.988).
  - **C_meas(m4) = 6.608%** (36.29 s), C_peak 7.892%; **C_meas(p362) = 2.696%** (127.0 s), C_peak 3.220%.
  - Host share: 0.90% of m4, 0.09% of p362. Trigger 2 is not fired.
  - BF16 op rel-L2 vs FP32: 0.57% per linear, 0.45% for SDPA. Diagnostic only.
  - **Rule outcome: ≥ 2%, so report to the owner and discuss a gate.** Nothing is dispatched.
  - `small-levers-bundle` → blocked on the owner ruling. Review recorded (supported).
  - The forecast held; the owner's negative prior did not, for the reason pre-stated in the rule.

- **2026-11-29T02:15Z: owner ruling, open the gate route.** Constraints:
  1. The gate's calibration is the go/no-go. The candidate is not dispatched on the assumption that it passes.
  2. The rule is pre-registered and fresh-reviewed, and states that this is the first non-byte-identical change
     class.
  3. One candidate, one admission, no retry.
  4. The freeze comes first; no admission work before it.

  The risk-posture change is recorded in `CLOSURE-REPORT.md`.
- **Owner freeze attempts v1–v3 (10:11–10:12 CST) aborted on the supervisor's own precondition.**
  - The worktree `~/Research/et-freeze-p362-wt` (main `ad2c1489`, with the vendor tree pinned to baseline) already
    holds the `p4-water-362` insert in `h3-cases.json` (`f079ee05`).
  - The check compares that file with the capture's `cases_sha256` (`e080308f`, the pre-insert file).
  - No GPU was spent. Reported to the owner; the worktree is untouched.
- **Gate rule.**
  - r1 drafted, then a fresh opus review: APPROVE WITH CHANGES, 14 edits (`VAE-GATE-RULE-20261129-REVIEW-opus.md`).
  - r2 applies all of them.
  - Manager choices: **C1 = 100× in MSE (20 dB)**, since M4's ≥ 1069× is an amplitude ratio; the production-gain
    floor C_meas(p362) ≥ 1.5 × noise.p362 is adopted; the A1 digests stay frozen (no extra admission-neutral
    trial).
  - A diff-only r2 check is running.
  - Calibration dispatches only after r2 is approved and frozen **and** the freeze commit lands: freeze.py takes no
    Metal lock, and C3 needs the p362 capture.
- **Counter accounting (owner flag), checked.**
  - `stops 1 / consecutive_stops 1` came from `vae-decode-ceiling-a`, the only diagnostic whose normal archive
    succeeded. `merge.py::_count_archived_outcome` bumps a STOP for every archived task whose verdict is not a
    verified WIN/ENABLE, and read-only diagnostics must declare `verdict: STOP`.
  - The five earlier diagnostics failed their normal archive on size limits and were archived evidence-only
    (`archive-retained`, outcome not counted).
  - So the same task class counts or not depending on archive size. That is an accident of the code, not my
    intent.
  - At 3, the campaign goes to `replan_required`, not to a terminal state: dispatch blocks until `resume-replan` with
    evidence, which resets the counter.
  - In the current plan: calibration → 2; the candidate either resets it (WIN/ENABLE) or ends the stage under the
    cap anyway. It cannot halt productive work here.
  - A controller fix (count archive_only measurement tasks as non-outcomes) is infra, the owner's call.

- **2026-11-29T05:46Z: owner freeze commit `e7ba33d0` landed.** Two byte-identical runs, smoke PASS; capture and
  reference store hold p4-water-362 (362 frames).
  - Owner: both C1 = 100× and the p362-noise close stand.
  - The rule is frozen at `e7ba33d0`: sha256 `8467394c…`, identical at `0d561a23`, `e7ba33d0` and the working tree.
    Record: `VAE-GATE-RULE-20261129.FROZEN.md`.
  - The stop-counter accounting is unchanged for this stage, by owner ruling, and recorded in the closure report.
- **Watcher defect (owner flagged), found and fixed.**
  - zsh's builtin `echo` expands the `\n` escapes inside the status JSON's event summaries, so `json.load` failed
    ("Invalid control character") once the first verify event existed.
  - The parse-failure branch then `continue`d past both the freeze-commit check and the timeout, so every watcher
    looped silently. Event notices reached the manager through the supervisor's tmux injections instead.
  - Fix: `printf '%s'`; the commit and timeout checks moved before the status parse; exit after 5 consecutive parse
    failures. Self-tested: the commit trigger fires on `e7ba33d0`, and the status parse works.
- **§5 hook written** (manager; 33 added lines in h3.c at the pinned site, CommonCrypto, no banned constructs).
  - Hook-only tree = the pinned blob: build `bf145f82`, source `7d2cf3cc`.
  - Hook+dump tree (env-gated `H3_DIAG_LATENT_DUMP`, diagnostic only): build `a4a2d502`, source `f7780191`.
  - Both have 0 warnings, under `~/Research/minimax-h3-vae-gate/`.
- **§4 reference runs (manager, running):** hook+dump on m4 and s1–s6, then hook-only on m4 (dump equivalence).
  Each is checked for frames and PCM equal to the capture, one digest line, and dump bytes that hash to the line.
- **Pinned evaluator** `evidence/vae_gate_eval.py` (stdlib, runs on the judge's Python 3.9).
  - Identity on m4: MSE 0 over 107 frames in 7.8 s.
  - Synthetic test: a ±2 offset on one frame gives MSE exactly 4.0 at the right index.
- **`vae-gate-calibration-a`** (part A: m4 + s1–s6) is drafted and validated. It dispatches once the reference runs
  pass.

- **2026-11-29T07:20Z: §4 reference runs all pass.** Eight full runs: hook+dump on m4 and s1–s6, and hook-only on
  m4.
  - Every run: frames and PCM equal the capture, exactly one digest line, and the dump hashes to its line.
  - Hook-only equals hook+dump on m4 in both its line and its frames digest.
  - Pinned in `evidence/vae-gate-reference-digests.json` (`8ce464ba`): hook blob `b68ded38`, evaluator `aa373924`.
  - The latents are read-only.
- **07:25Z: `vae-gate-calibration-a` dispatched** (rlar, flash + opus-high, 360 min). It used 21.9 GPU-min.
- **08:16Z: result. The frozen rule is applied** (`evidence/VAE-GATE-OUTCOME-20261129.md`).
  - **Re-derivation:** the manager re-derived all 44 evaluator outputs (pin checked; each statistic recomputed from
    its per-frame list).
  - **Validity.** V0–V4 true; decode-only is byte-exact on all 7 cells. V5 is false as stated: the k2 linears are
    0.168–0.199% against the band floor of 0.2%. No plumbing re-run can move that, so the void path ends in close.
  - **Conditions.** On m4, P = 0.065025 (floor), N = 0.624 / 0.466 (n1), K = 0.110 / 0.098, B = 0.201 / 0.174.
    - **C1 fails:** 9.60× / 7.17× against 100×. It also fails at 10× and at 9×.
    - C2 and C3 hold on all cells.
  - **Owner constraint 1 applies: the route dies, and the campaign closes.**
  - `small-levers-bundle` → tested_stop; review recorded (falsified).
  - Archive: build products externalized, then archived evidence-only.
- **Close:** `stop-early`, `stopped_incomplete`, evidence `CLOSURE-REPORT.md` (final).

## Frontier synthesis at close

- **Directions:** all tested or evidence-closed (8).
- **Recipes:** 204/204 classified.
- **Tasks:** 7, all archived. No active task.
- **What is left open** (closure report, facts 1–9) are two non-byte-identical levers, each blocked on an
  owner-level harm definition, not on engineering:
  - the VAE BF16 route: 6.61% of m4, 2.70% of p362;
  - int8-QK attention: ≈ 11–13%, and it also needs a register-resident kernel that does not yet exist.
- **Exact (bit-exact) headroom is exhausted** at production length (census).

## Spend

Members: flash = DeepSeek V4.1 Flash. Flows: rl = ralph_loop, rlar = rlar.

| task | phase | members / flow / cap | judge trials | GPU min | verdict |
|---|---|---|---|---:|---|
| m4-kernel-census-a | R4 (0.3) | flash / rl / 15 | none | ≈ 30 (3 m4 runs + sweep) | STOP (diagnostic, archived evidence-only, 43 min wall) |
| oracle-gate-determinism-a | G1 (0.5) | flash / rl / 15 | none | ≈ 50 (4 oracle + 2 stock + 2 census runs) | STOP (diagnostic, supported; 47 min wall) |
| attn-kernel-substrate-a | G-instrument (0.5) | flash + opus-high / rlar / 30 | none | ≈ 40 (1 oracle m4 run + harness) | STOP (speed falsified as built; real-point errors invalid, layout; 103 min wall) |
| oracle-gate-calibration-a | G2a (0.5) | flash + opus-high / rlar / 30 | none | ≈ 150 (21 M2 + 2 M1 + dump + harness) | STOP (inconclusive per fresh review; 211 min wall) |
| oracle-gate-discriminators-a | G2c (0.5) | flash + opus-high / rlar / 30 | none | ≈ 60 (10 M2 + dump + harness) | inconclusive host finalize; rule C1 ∧ ¬C2 → G STOP |
| vae-decode-ceiling-a | VAE ceiling (0.3) | flash / rl / 15 | none | 0.8 (probe only) | STOP (diagnostic; C_meas(m4) 6.61% → owner discussion; 21 min wall) |
| vae-gate-calibration-a | VAE gate calibration (0.5) | flash + opus-high / rlar / 30 | none | 21.9 (decode-only + V5 probe) | STOP (C1 9.60×/7.17× vs 100×; V5 literal fail) → close |
| (manager) §4 reference runs | VAE gate inputs | manager | none | ≈ 24 (8 full runs) | all capture-exact |
