# Campaign PLAN — minimax-h3-native-m5ultra

- Objective: `OBJECTIVE.md`. Owner delegation and model economics: `OWNER-NOTE-20261127-manager-autonomy-economics.md`.
- Pool: `~/.config/enginetailor/agent-pool-minimax-h3.json`. Launch env: `~/.config/enginetailor/minimax-h3-launch.sh`.

_Manager: this file is yours. The owner handoff below gives measured facts, the judge's cost, and a starting
hypothesis list. You are not bound to it: reorder, merge, drop or add directions as the evidence says. You may
also improve the experimental procedure itself, for example a better attribution tool, a cheaper screening
protocol, or Layer T. Keep this file current: directions, decisions, and the spend table._

## Handoff from the owner session (2026-11-27)

**Workload frozen (v2, `testdata/h3-baseline-capture.json`, commit `b2f2e275`).** Every cell and anchor recipe
is byte-identical, frames and PCM, across 2 fresh processes on the pinned baseline build (`8040a0c6`). Freeze
wall times are below. They are unpaired, so they are reference numbers, not judge numbers.

| cell | shape | mode | freeze s (r1, r2) | share of suite |
|---|---|---|---:|---:|
| s1-establish | 896×512×22 | t2v | 42.44, 42.89 | 12.3% |
| s2-conflict | 896×512×22 | fl2va | 52.07, 51.42 | 15.0% |
| s3-intervene | 896×512×22 | fl2va | 51.27, 51.36 | 14.8% |
| s4-water | 1344×768×22 | fl2va | 97.09, 97.60 | 28.1% |
| s5-realize | 896×512×22 | fl2va | 51.32, 51.35 | 14.8% |
| s6-night | 896×512×22 | fl2va | 51.50, 51.53 | 14.9% |
| **suite** | | | **345.9** | |
| m4-water-107 (milestone) | 1344×768×107 | fl2va | 583.42, 567.59 | not in suite |

Peak footprint is 20.6–21.8 GB on the six cells and 26.0 GB on the milestone cell.

**Judge cost (measured shape).** A trial's wall time ≈ 2 × pairs × (sum of its cells) + one `s1-establish` warm-up.
- `fast` (s1 + s3 + s4, 2 pairs): ≈ 13.5 min. Budget 20.
- `full` (6 cells, 2 pairs): ≈ 24 min. Budget 30.
- `milestone` (m4-water-107, 1 pair): ≈ 20 min. Budget 25.
- **A/A `full`, ledger trial 1 (`aa-v2-full-1`, candidate = baseline tree `b2f2e275`)**: every run exact, suite
  344.03 → 343.64 s (−0.11%), per-cell −0.74% (s1) .. +0.13% (s3), wall **1424.7 s (23.7 min)**, peak 20.3 GB, swap +0.14 GB.
  → `noise.suite` = 3% (floor; 3 × 0.11% = 0.34%), `noise.cell` = 1.5% (2 × the worst A/A cell). Fixed-cost and
  s1 effects below ~1% are inside cell noise; claim them only through the suite.

**What is already known about where time goes.** These are measured on the bring-up cells (`runs/minimax-h3-native-engine/RESULT.md`, `campaigns/.../tasks/dit-load-prep-a.md` §3) and not yet re-split on v2:
- **Per-process fixed cost ≈ 18 s.** DiT load is 12.2–14.9 s whatever the shape: `load_core` re-quantizes every block to int8 on the GPU in every process, after mapping 134 GB. The Qwen text encoder takes 4.6–5.1 s and runs strictly before the DiT load. At 22 frames that is **~35–42% of an 896×512 cell and ~19% of s4**.
- **fl2va costs ~9 s more than t2v at the same shape** (s1 42.7 s vs s2/s3/s5/s6 ≈ 51.4 s; the bring-up cells showed the same gap). Five of the six cells pay it, about 45 s of the 346 s suite. Where it goes (first-frame VAE encode, the conditioned load path, the image tower) is **not attributed yet**.
- **Denoise is superlinear in tokens.** s4 (1344×768) is 97 s against 51 s at 896×512 for 2.25× the pixels. In the milestone cell, denoise dominates.
- Video VAE: ~3–5 s per 22-frame cell. Audio VAE: 0.5–1.7 s, of which most is CPU command encoding.
- Already decided: the ANE is not a DiT lever (`OBJECTIVE.md`, `m5-ultra-probe`). Layer N (free-running PSNR) is unusable.

## Starting hypotheses (the owner's ranking; yours to change)

| id | direction | lever | exact by construction? | first evidence needed |
|---|---|---|---|---|
| T0 | attribution of the v2 cells | measurement: per-cell `--profile` split for all six cells, a whole-process Metal System Trace of one fl2va 896×512 cell (GPU idle gaps, host phases), a kernel census of s4 denoise against the MPP peak, the fl2va-vs-t2v delta, and shader/pipeline/MPSGraph compile time | n/a | — |
| T1 | `dit-load-prep-a` (task file ready) | overlap DiT map + int8 quantize with the text encoder; a bit-identical faster quantizer | yes | T0 load split |
| T1b | offline int8 preparation | deterministic pre-quantized weights (owner-admissible); needs a judge `prepare` step, which is an infra change | yes, if bit-equal | T1's quantizer cost |
| T2 | fl2va conditioning | the ~9 s fl2va-only cost, overlapped or removed | yes | T0 fl2va delta |
| T3 | process startup | runtime Metal compile / pipeline creation / MPSGraph build: parallel, lazy, or precompiled (admissible) | yes | T0 startup segment |
| T4 | VAE encoding | audio VAE command-encoding cost; video VAE tile schedule (arithmetic unchanged) | yes | T0 VAE shares |
| T5 | denoise glue | copies, casts, syncs and command-buffer packing around the GEMM/SDPA | yes | T0 denoise census |
| G1 | Layer T | teacher-forced per-step DiT error gate with positive and negative controls; opens non-exact kernels (SDPA, W8A8 FC1/QKV, VAE conv) | infra | after the exact levers are priced |
| Q | final qualification + milestone | archive-only `full` at the tip, then `milestone` | — | before closing |

If the fixed-cost levers T1–T3 all land, the owner expects roughly −15..−30% of the suite. That is a guess from the shares above, not a measurement.

## Judge state

- Config `~/.config/enginetailor/minimax-h3-judge/judge.json`. Evidence root `~/Research/minimax-h3-judge`. Its sha256 is pinned in `gate_judge.JUDGE_CONFIG_SHA256`.
- Service: `orchestrate/minimax_h3_judge.py --config <judge.json> serve --until <window end>`, in tmux `owner-minimax-h3-judge-service`. Workers use `request ... --wait`.

## Manager state (current state and handoff) — updated 2026-11-27T11:45Z

**Window** 2026-11-27T11:20:09Z → 2026-11-28T11:20:09Z (24 h). Budget: 1 worker slot, 30 tasks, auto-merge on,
3 consecutive STOPs → replan. Phase: `path_bringup` (phase 0 recorded complete from
`evidence/phase0-baseline.md`; floor items for Metal tasks use 1.1 host scheduling/sync, 1.5 fusion, 1.7 attention/GEMM
route, 1.8 silent fallbacks).

### Measured facts (v2 A/A trial 1 run records, manager-derived, no GPU spent — `evidence/phase0-baseline.md`)

| stage | suite s | share | note |
|---|---:|---:|---|
| DiT denoise | 159.1 | 46.3% | 16.0 s t2v, 21.1–21.5 s fl2va (896×512), 58.2 s s4; host encode ≤ 0.05 s |
| **DiT load** | **93.8** | **27.3%** | 15.5–15.7 s in every cell; wait 13.7 s; text-independent `load_core` (50 blocks × 3 sync quantize submits) |
| video VAE decoder | 36.1 | 10.5% | 5.15 s (896×512), 10.3 s (1344×768); alloc 9.45 GiB fresh |
| Qwen text encoder | 31.1 | 9.0% | 5.1–5.5 s; ~2–3 s host time outside waits; alloc 47 GiB churn |
| video VAE encoder (fl2va) | 14.5 | 4.2% | 2.5 s / 4.5 s at 1344×768 |
| audio VAE decoder | 2.2 | 0.6% | below the 3% bar on its own |
| vision encoder (fl2va) | 1.4 | 0.4% | |
| unattributed | 5.6 | 1.6% | process start, context creation, MP4 mux |

- fl2va − t2v at 896×512 = 8.6 s, of which **denoise +5.6 s** (conditioned sequence), VAE enc 2.5 s, vision 0.26 s.
- Per-process fixed cost ≈ 21 s/cell: ~41% of an 896×512 fl2va cell, ~49% of s1, ~22% of s4.

### Inferences (to be tested)

- The DiT load wait is the first touch of the mmap'd BF16 transformer weights by the GPU quantizer, plus 150 synchronous
  submits. Being tested by `dit-load-prep-b` step 1.
- The DiT core load can overlap the encoders: 5 s (t2v) to 8 s (fl2va) per cell, ≈ 44 s ≈ 13% of the suite.
- With the overlap in place, the exposed load is 15.6 − (5…8) s. Offline int8 preparation could hide the rest, a
  conditional ≈ +10–14% of the suite. That holds only if the attribution shows the BF16 first touch / quantize dominates.

- **The page cache is only partly warm (11:50Z observation).** Component sizes: `text_encoder` 62 GB, `transformer`
  62 GB, `video_vae` 9.7 GB; the host has 96 GB of RAM.
  - One process reads about 47 GiB of text-encoder weights (alloc column) and maps 61.7 GiB of DiT weights.
  - `vm_stat` during a worker run showed 39 GiB of file-backed pages and 49.6 GiB occupied by the compressor.
  - `time -l` for an s2 baseline run: 4.05 M page faults (= 61.7 GiB / 16 KiB) and **23.6 s sys** vs 1.1 s user over
    51.5 s real.
  - Inference: the DiT load and the text encoder are bound by kernel page handling and SSD reads, not by GPU compute.
  - Consequences:
    - the overlap lever may lose part of its ceiling to IO contention;
    - fewer bytes (offline int8 ≈ half the DiT bytes) or larger sequential reads may matter more.
  - This is an inference for `dit-load-prep-b` step 1 to test, not a measurement.

### Unknowns

- How the 15.6 s splits into mapping, first touch, quantize and sync. `dit-load-prep-b` step 1 measures it.
- The video VAE decoder split between construction (weights, context, allocation) and conv compute.
- The denoise kernel census against the NAX/MPP peak. That needs xctrace: set
  `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` (inkling2 lesson). xctrace may abort inside the hmz seatbelt.

### Integration rule for tasks based on a moved tip (pre-registered here before any such task, 2026-11-27T11:45Z)

The judge always pairs a candidate against the **pinned baseline**, so a later task's own increment must be read
against a reference. Each trial is normalized by its own paired baseline, so drift between windows cancels.

1. **Reference R.** The latest ADMITTED full trial whose `candidate_source_digest` equals the task's base vendor tree.
   If there is none, or if it is more than 12 h old, the task first runs a full trial of its base.
2. **Increment.** `inc = (1 + suite_change_cand) / (1 + suite_change_R) − 1`. It must be ≤ −0.5%. The A/A suite drift is
   0.11%, so 0.5% is about 4.5× it.
3. **Cell guard.** For every cell, `(1 + change_cand) / (1 + change_R) − 1` ≤ +1.5% (= `noise.cell`).
4. **Admission.** The candidate's own full trial must still be ADMITTED (the judge's rule, unchanged).
5. **Labels.** ENABLE = 1–4 hold. WIN = 1–4 hold and `inc` ≤ −5%. Otherwise the task is STOP, whatever the verdict
   against the baseline.

Tasks dispatched on the unmoved base (`507f744e`, tree = baseline) use the judge verdict directly.

### Update 2026-11-27T12:50Z — `dit-load-prep-b` terminal (gate FAIL, retained); the judge defect

- **Outcome.** The worker's verdict is STOP with `gate: FAIL`. The supervisor's independent verification is RED,
  because no full judge row exists. The task is escalated and retained. Its archive failed on evidence size: 818 MB
  against the 128 MiB limit. Counters: 0 STOPs.
- **Cause.** The task did not falsify anything. **Judge ledger trial 2** (`dit-load-prep-b-fast-1`) ended in
  `error` before its first run: `build.verify` compares every build with the *judging checkout's* `vendor/h3c`.
  So the judge could only ever measure a candidate that leaves the engine unchanged. The manager reproduced this
  offline (`infra/test_arm_vendor.py`, check 1).
- **Worker evidence.** The manager re-derived it from the raw `record.json` files. Paired local A B B A of candidate
  `75ca31cf` against the pinned baseline sources:
  - 12/12 runs byte-identical to the frozen capture;
  - s1 −6.39%, s2 −16.61%, s4 −12.86%; three-cell sum −12.46%;
  - peak footprint unchanged.

  This is screening evidence only, not a judge number.
- **Load attribution (worker, diagnostic build).** The DiT load is 15.0 s:

  | part | s | note |
  |---|---:|---|
  | `load_core` | 8.3–9.3 | of which mapping 1.3–1.7 s and int8 quantize submits 6.5–7.9 s |
  | AdaLN schedule precompute | 4.9–5.8 | text-independent; now inside the early core |
  | `refine_text` | 0.7–0.9 | |

  - Lever 2, a CPU prefault through the mapping, is **ANTI**: +22–27 s of serial host time and no drop in the
    quantize wait. It is not implemented.
- **Exposed remainder after the overlap** (inference from the worker's s2 records). The load window of 20.2 s holds
  12.4 s of encoders, so about 7.8 s per fl2va cell stays on the critical path. A t2v cell leaves about 8 s exposed.
  That keeps `dit-int8-offline-prep`, plus caching the AdaLN schedule, priced at about 10–13% of the suite.
- **Host state caveat.** During the worker's runs the encoder stages ran 10–20% slower than in the A/A trial: text
  encoder 7.9 s vs 5.1 s; baseline s2 69.5 s vs 51.6 s. Denoise was unchanged. At 12:30Z the host was idle with
  94% memory free and 71 GiB file-backed. Paired claims are unaffected.
- **Actions.**
  1. Infra commit `dc3eb15a` (judge only, no evaluator file): each arm's build is verified against its own vendored
     tree. Offline check 9/9 PASS. Record: `infra/20261127-judge-arm-vendor.md`. A fresh `opus` review is running.
  2. After approval: merge to main; re-pin `judge.json` (judge-script pin → the file the service runs) and
     `gate_judge.JUDGE_CONFIG_SHA256` (main only); restart the service; A/A `fast` (`aa-arm-vendor-fast-1`,
     candidate `507f744e`).
  3. Then dispatch `dit-load-prep-c`, a confirmation task (ralph_loop, flash, cap 15, 80 min). It fast-forwards to
     `75ca31cf` unchanged and runs one `full` trial. Pre-registered: no `fast` trial; the screening evidence is the
     12-run paired A/B plus the A/A.
  4. `dit-load-prep-b`'s reproducible media (764 MB: frames, MP4, PCM, build trees) moved to
     `~/Research/minimax-h3-external-evidence/dit-load-prep-b/` with `runs/dit-load-prep-b/EXTERNAL-MANIFEST.json`
     (sha256 per file). `archive-retained` runs after `-c` is terminal.
  - Experiment review recorded: `inconclusive` (measurement not reached).

### Update 2026-11-27T12:40Z — judge infra change deployed

- The fresh `opus` review returned APPROVE WITH CHANGES on round 1 and APPROVE on round 2. It is saved in
  `infra/20261127-judge-arm-vendor-REVIEW.md`.
- Commits on main:
  - `dc3eb15a`: each arm is verified against its own vendor tree;
  - `590b25eb`: vendor symlinks refused, compiler-equality check, baseline binary pin, judge and config sha on every row;
  - `a998894a`: round-2 suggestions;
  - `5df3c687`: re-pin.
- Offline test: 15/15.
- `judge.json` now pins 20 control-checkout files (judge script plus every evaluator except `gate_judge.py`). It also
  has `baseline_binary_sha256 = 8040a0c6…`. Config sha `2d690400…`, re-pinned in main's `gate_judge.py` only.
- CPU checks: `gate_judge --commit 507f744e` prints "no admissible judge verdict"; CONTROL PASS; SMOKE PASS.
- Service restarted 12:40Z (pid 31646, same `--until`). A/A fast `aa-arm-vendor-fast-1` (candidate `507f744e`)
  queued at 12:40Z. Its trial number will be the first trial under the new judge.
- **Standing rule:** while main's `gate_judge.py` differs from the lane's, never merge main into
  `campaign/minimax-h3-native-m5ultra` or into the lane, and never dispatch from main.
- **Residual risk for the owner** (reviewer): candidate C code now runs under the judge outside a worker fence. There
  is no `sandbox-exec`, because that would be an evaluator change. Candidate diffs are reviewed before trials.

### Update 2026-11-27T13:05Z

- **Post-infra A/A fast = ledger trial 3**: SCREENED, all exact, suite −0.39%; cells s1 +0.94%, s3 +0.20%,
  s4 −1.28%, all within noise. Trial 3 is the first trial under the arm-vendor judge.
- **`dit-load-prep-c` dispatched at 12:55Z** (confirmation; flash, ralph_loop, cap 15). Its full trial
  `dit-load-prep-c-full-1` on `75ca31cf` has been running since 12:55:20Z. It is the first live trial where the two
  arms have different vendor sources.
- **New direction `dit-adaln-schedule-offline`.** `adaln_proj` is 24.22 of the 61.73 GiB DiT
  (`evidence/dit-weight-census.md`), read in every process only to make tables of ≤ 42 rows × 96768 (≈ 0.4 GB per
  flag combination). The task `dit-adaln-offline-a` is drafted.
- **Infra change 2, the judge `prepare` step.** It is on branch `infra/minimax-h3-judge-prepare` (`4e28bf8f`), not
  yet deployed.
  - A fresh opus review gave APPROVE WITH CHANGES; all 9 required changes are applied (tree guard, model-directory
    guard, verified unsupported path, process-group kill, artifact rules, 40 GiB cap, drift reporting). Round 2 gave
    APPROVE, and its nits are applied.
  - Tests: 26/26 and 15/15.
  - Deployment waits for an empty judge queue after `-c`'s trial. It adds `prepare_max_bytes` and
    `reference_baseline_medians_s`, re-pins, and runs an A/A fast.
- **Order after `-c`:**
  1. If `-c` merges, deploy prepare, run the A/A, then dispatch `dit-adaln-offline-a` (R = `-c`'s full trial). The
     worker codes while the A/A runs.
  2. Then `video-vae-decode-a`.
  3. Then `dit-int8-offline-prep`, re-priced on the new tip.

### Update 2026-11-27T13:35Z — first WIN integrated; the prepare step deployed; `dit-adaln-offline-a` dispatched

- **WIN: `dit-load-prep-c` merged.** Integration tip `1dd32770`.
  - Judge ledger **trial 4**: full, ADMITTED, suite 340.55 → 314.57 s (**−7.63%**), every run exact.
  - Cells: s1 −1.64%, s2 −10.90%, s3 −9.04%, s4 −6.65%, s5 −8.65%, s6 −8.79%.
  - Verification green. Counters: 1 win, 0 STOPs.
  - It was the first live trial with different arm sources, so the judge fix is confirmed.
- **`dit-load-prep-b` archived as evidence only**; its outcome is not counted. Media and build trees are external
  (manifest).
- **Measured order effect** (`evidence/order-effect-trial4.md`):

  | candidate run | suite change | DiT page faults | load window |
  |---|---:|---:|---:|
  | after a candidate run (pair 0) | −4.3% | 3.1–4.05 M | 19–21 s |
  | after a baseline run (pair 1) | −10.9% | 1.2–1.8 M | 16 s |

  - The baseline is insensitive to order.
  - Inference: about 119 GiB read per process exceeds the page cache, so the fixed cost is cache- and SSD-bound.
  - The production steady state (one binary, many videos) is the pair-0 condition.
  - **Every task now reports pair-0 and pair-1.** The final qualification's milestone measures pair-0.
- **Prepare step deployed.**
  - Merge `a94ed131`; re-pin `4470c951` (config `1b87bdc6`, `prepare_max_bytes` 40 GiB,
    `reference_baseline_medians_s` = trial 1).
  - CPU checks: trial 4 re-derives GATE PASS; CONTROL PASS; SMOKE PASS.
  - Service pid 49809. A/A fast `aa-prepare-step-fast-1` (candidate `507f744e`) queued at 13:29Z.
- **`dit-adaln-offline-a` dispatched 13:34Z.** Base `1dd32770`, R = trial 4; rlar, flash + opus-high, cap 30.
  The worker codes while the A/A holds the GPU.
- **Priority shift from the order effect.** Byte reduction comes before compute:
  1. AdaLN offline: −24.2 GiB per process;
  2. int8 offline: 35.9 GiB BF16 → about 18 GiB;
  3. then the video VAE.

### Update 2026-11-27T13:45Z

- **Post-deploy A/A = ledger trial 5**: SCREENED, all exact, suite +0.05%.
  - The prepare step reported `unsupported` (0.65 s), and the tree guard passed on real binaries.
  - **s1 A/A change +1.5015%, marginally above `noise.cell` 1.5%.** s1 across the three A/As: −0.74%, +0.94%, +1.50%.
  - Known risk: a candidate that is neutral on s1 can be REJECTED by s1 noise. The bar is unchanged. No re-runs for a
    better draw; such a REJECTED is reported as such.

### Update 2026-11-27T14:36Z — second WIN integrated (`dit-adaln-offline-a`); `dit-int8-offline-a` dispatched

- **WIN, ledger trial 7** (full, ADMITTED), candidate `9b779bd1`, integrated as `509745d5`.
  - vs the pinned baseline: suite 341.11 → 284.96 s (**−16.46%**); all 26 runs exact.
  - **Increment vs R (trial 4): −9.56%.** Cells: s1 −17.65%, s2 −9.23%, s3 −10.89%, s4 −4.44%, s5 −10.43%,
    s6 −10.12%. This is a WIN under the pre-registered rule.
  - Prepare: 7.13 s, repeat 3.61 s, 1.552 GB, 4 files, deterministic. Fast trial 6 SCREENED −15.70%.
  - Verification green; auto-merged after the manager moved 1.78 GB of evidence outside the repo (manifest).
  - The manager reviewed the prepare path: its inputs are the checkpoint, a fingerprint, steps and the condition
    flags; it reads no cell input.
- **The order effect has nearly gone.**
  - Pair-0 (a candidate run after a candidate run): −15.67%. Pair-1: −17.25%. In trial 4 they were −4.33% and
    −10.93%.
  - Candidate page faults fell from 3.1–4.05 M to 1.6–2.5 M.
  - This confirms the page-cache mechanism: bytes not read count for more than their compute share.
- **Cumulative vs the pinned baseline:** the tip is −16.5% at the judge and −15.7% in the production-like pair-0
  condition.
- **Next: `dit-int8-offline-a`**, dispatched 14:35Z (base `509745d5`, R = trial 7).
  - At the tip, 4–7 s of the background core is still exposed per cell (load window 12.2–15.3 s against encoders of
    5.3–10.8 s). That exposure is the int8 quantization of 35.9 GiB of BF16.
  - Forecast: −5% to −12% increment.
- **Queue after int8:**
  1. `video-vae-decode-a`, re-based on the new tip;
  2. a denoise census (denoise is now about 56% of the tip suite);
  3. `process-startup-compile` and `text-encoder-path`, priced on the new split;
  4. the final qualification, starting no later than 2026-11-28T08:30Z.

### Update 2026-11-27T15:51Z — third WIN integrated (`dit-int8-offline-a`); `int8-residency-prefetch-a` dispatched

- **WIN, ledger trial 9** (full, ADMITTED): candidate `f0f30048`, integrated as `460790e2`.
  - vs the pinned baseline: suite 338.11 → 264.93 s (**−21.64%**), all runs exact.
  - **Increment vs R (trial 7): −6.20%.**
  - Prepare: 24.0 s, 20.83 GB in 54 files, deterministic, peak 2.0–3.5 GB.
  - Every `baseline_vs_reference` value is negative, so there is no cache pressure on the baseline arm.
  - Merged after the manager moved 19.6 GiB of evidence out of the repo (manifest).
- **Tip stage split** (trial 9 candidate medians, suite 264.9 s):

  | stage | s | share |
  |---|---:|---:|
  | denoise | 173.5 | 65.5% |
  | DiT load window (overlapping the encoders) | 49.4 | |
  | video VAE decode | 36.2 | 13.7% |
  | text encoder | 30.7 | 11.6% |
  | VAE encoder | 15.2 | 5.7% |

  - The DiT core is now hidden. In fl2va the load window (8.5 s) equals the encoder chain (8.2 s); in t2v it equals
    the text encoder.
  - **The encoders are now the fixed-cost critical path.**
- **Regression found by the manager in the run records.** Candidate denoise is +2.3–3.3 s per 896×512 cell against
  the same trial's baseline, with 1.27 M major faults (19.4 GiB, exactly the prepared set). The GPU first-touches
  evicted mapped int8 pages in denoise step 1 (`evidence/int8-denoise-first-touch.md`). That is ≈ 13 s ≈ 5% of the
  suite → direction `int8-residency-prefetch`, task dispatched 15:50Z (base `460790e2`, R = trial 9).
- **Cumulative vs the pinned baseline: −21.6%.**
- **Queue:**
  1. `fl2va-encoder-overlap`: VAE/vision encoders concurrent with the text encoder, about 2.6 s per fl2va cell and
     4.6 s on s4, ≈ 5%. Bounded by the DiT core (≤ about 3.5 s, measured in t2v).
  2. `video-vae-decode-a`: decoder construction during denoise.
  3. `text-encoder-path`: now on the critical path.
  4. Denoise census.
  5. Final qualification by 2026-11-28T08:30Z.

### Update 2026-11-27T17:25Z — ENABLE integrated (`int8-residency-prefetch-a`); `fl2va-encoder-overlap-a` dispatched

- **ENABLE: ledger trial 12** (full, ADMITTED), candidate `d6e9692f`, integrated as `8b91ba56`.
  - vs the pinned baseline: suite 257.835 s, **−23.23%**; all runs exact.
  - **Increment vs R (trial 9): −2.02% normalized**, −2.68% on raw suite seconds. Every cell ratio is negative.
  - The result is below the 5% WIN bar and inside the forecast of [2, 5]%.
- **Mechanism confirmed.**
  - Major faults per candidate run fell from 1.27 M to 0.10–0.29 M.
  - Denoise is back within about 1 s of baseline (s2 22.54–22.65 vs 21.53 s).
  - About 1 s per cell of GPU minor-fault first touch remains (≈ 6 s, ≈ 2.3%). A later candidate: a Metal residency
    set.
- **Judge budget.** Two fast trials were used. Trial 10 was a per-page touch walk at 1.66 GB/s: the load window grew to
  13.1 s and the result was slower. The worker switched to 8 MiB `pread` at 13.3 GB/s for trials 11 and 12, inside the
  pre-registered budget.
- **Tip stage split** (trial 12 candidate medians, suite 257.8 s):

  | stage | share |
  |---|---:|
  | denoise | 63.6% |
  | DiT load window (overlaps the encoders) | 20.3% |
  | video VAE decode | 14.0% |
  | text encoder | 12.4% |
  | VAE encoder | 6.4% |

  In fl2va cells the load window equals the serial chain VAE encoder → vision → text.
- **Next: `fl2va-encoder-overlap-a`**, dispatched 17:24Z (base `8b91ba56`, R = trial 12). The VAE condition encode
  moves beside vision → text, since text consumes vision but not the VAE latents. Ceiling about 14 s (about 5.5%);
  forecast 3–6%.
- **Disk.** 351 GiB free. External evidence takes 100 GB, 78 GB of it from the residency task's prepared copies.
  Tasks are now told to keep at most two prepared sets.
- **Window.** 18 h remain. Six of 30 tasks are used: 3 WIN, 1 ENABLE, 0 STOP. The final qualification starts by
  08:30Z.
- **Queue:**
  1. `video-vae-decode-a`, re-based;
  2. `text-encoder-path`;
  3. the denoise census;
  4. the residency set;
  5. `process-startup-compile`.

### Update 2026-11-27T18:42Z — fl2va encoder overlap integrated (ENABLE); `video-vae-decode-a` dispatched

- **ENABLE: judge ledger trial 14**, candidate `05349f46`, integrated as `31091cb9` through the confirmation task
  `fl2va-encoder-overlap-b`.
  - vs the pinned baseline: suite 247.855 s (**−26.36%**), all runs exact.
  - Increment vs R (trial 12): **−4.09%** normalized. fl2va cells −3.6% to −5.5%; t2v s1 +0.12% (noise).
- **Why it needed a recovery task.** `fl2va-encoder-overlap-a`'s worker ran `gate_judge` from its worktree, which
  loads the lane copy with the stale config pin. It wrote `gate: FAIL`, so the merge policy refused it even though
  verification was green.
  - The recovery task `-b` (no GPU, about 3 min) re-derived GATE PASS with the controller copy.
  - The task template now names the controller copy.
  - Re-applying the merge policy to `-a` archived it **and counted a STOP** (counters: 3 WIN, 2 ENABLE, 1 STOP,
    consecutive 1). This is an accounting artifact: the same candidate is integrated. It is recorded here and not
    edited in state.
- **Worker discovery.** About 45% of the overlap ceiling went to setup contention. The Qwen vision setup took 1.0 →
  3.9 s when its `h3_gpu_create` (runtime compile of `h3_shaders.metal`) ran beside the VAE encoder's. This
  strengthens `process-startup-compile`.
- **Tip split** (trial 14 candidates, suite 247.9 s):

  | stage | share |
  |---|---:|
  | denoise | 66.2% |
  | DiT load window | 16.9% |
  | text encoder | 14.7% (now the critical fixed path) |
  | video VAE decode | 14.6% |
  | VAE encoder (in s4 only, visible in profile) | 3.1% |

- **Cumulative: −26.4% vs the pinned baseline.** About 16.6 h of the window remain; 8 tasks are used.
- **Next: `video-vae-decode-a`** (dispatched 18:41Z; base `31091cb9`; R = trial 14). The decoder is built during
  denoise.
- **Queue:**
  1. `process-startup-compile`: one compiled library and pipeline cache shared across the stages' `h3_gpu` contexts;
  2. `text-encoder-path`;
  3. the denoise census;
  4. the final qualification, starting by 08:30Z.

### Update 2026-11-27T19:48Z — `video-vae-decode-a` STOP (measured); `prepared-weight-buffers-a` dispatched

- **STOP, measured mechanism.** The decoder build is fully hidden during denoise. But on the judge host it is only
  1.29 s (s2) and 1.45 s (s4), and building it concurrently slows denoise by +1.9 s and +1.3 s.
  - Fast trials 15 and 16 give fast-suite ratios vs R of −0.07% and +0.28%, so the full trial was not allowed.
  - The forecast of 2–6% missed. The local A/B overstated the host share by about 2.6 s per cell, because three
    prepared sets were resident on the box.
  - Archived as evidence only, so the outcome is not counted again. Counters: 3 WIN, 2 ENABLE, 1 STOP (the fl2va-a
    artifact); consecutive 1.
  - **Accounting note.** The merge policy counted no STOP for this task because verification was red. It is archived
    as evidence only and the direction is closed `tested_stop`.
- **Determinism risk** (`evidence/determinism-risk-concurrent-denoise.md`).
  - Trial 15 had one inexact run, `s4/candidate1`, which differs in all frames and the PCM. It ran with GPU work
    concurrent with denoise.
  - The rule from here on: no GPU work concurrent with denoise. The tip satisfies this by construction.
  - The final qualification re-checks exactness.
- **Next: `prepared-weight-buffers-a`** (dispatched 19:47Z; base `31091cb9`; R = trial 14).
  - Candidate denoise still runs about +1.0 s per 896×512 cell over the baseline, and 0 at s4. That is 4.96 s, or
    2.0% (`evidence/prepared-weight-denoise-excess.md`).
  - The lever copies the prepared int8 bytes into Metal-allocated buffers, the baseline's memory type. Forecast
    −1.0% to −2.5%.
- **Remaining plan, about 15.5 h in the window:**
  1. this task, to about 22:40Z;
  2. text-encoder I/O, about 3 h: on the fl2va critical path, 5.65 s with a 2.7 s GPU wait;
  3. a denoise census for evidence-based closure. My FLOP estimate puts denoise at about 155 TFLOPS, about 2/3 of
     the 236-TOPS int8 NA peak. Exact-only admission rules out retiling, and glue is ≤ 1%;
  4. the final qualification by 08:30Z;
  5. close.
- `layer-t-gate` gets `deferred_out_of_scope` at closure: calibration, review and a consumer task do not fit beside
  the qualification reserve.

### Update 2026-11-27T20:55Z — `prepared-weight-buffers-a` REJECTED by a non-exact s4 run; determinism investigation first

- **Trial 18** (full) on `0577e21c`. The mechanism works: denoise excess gone, cells −1.1% to −3.3% vs R. But one
  `s4-water/candidate1` run was not exact (all frames + PCM), so the trial is REJECTED.
  - This candidate adds no GPU work; it only `pread`s into Metal buffers.
  - The same slot also failed in trial 15, on a different candidate.
  - The archive is evidence-only (not counted). The candidate is kept as the git tag `keep/prepared-weight-buffers-a`.
  - The direction is **parked**, with a reopen trigger: re-judge after the determinism fix.
- **Evidence** (`evidence/s4-nondeterminism-20261127.md`).
  - 2 of 12 s4 candidate runs are non-exact since the fl2va VAE-encode overlap landed (tip `31091cb9`), against 0 of
    16 before. Fisher p ≈ 0.17.
  - The two bad outputs differ from each other. Profiles and diagnostic lines match the exact runs.
  - Leading hypothesis H1: a latent kernel race in the now-concurrent encoder phase, D1-class.
  - **Risk to the final qualification:** P(REJECTED) ≈ 30% at the observed rate.
- **`determinism-s4-a` dispatched at 20:54Z.** Diagnostic, archive-only, flash, ralph_loop, cap 15, 110 min.
  - It uses one instrumented binary with stage hashes (cond rows, vision, text, DiT input, latents, frames) and an
    `H3_DIAG_SERIAL_VAE` knob.
  - It runs ≥ 16 overlap-on and ≥ 12 serialized s4 runs, each after a page-cache eviction that mimics the judge's
    pair-1 state.
  - Its advisory experiment plan was refused (metric mismatch with the compiled TASK) and is not backfilled.
- **Decision tree after the diagnostic:**
  - **H1 confirmed in the encoder phase:**
    - fix task (barrier or serialize the racing stage), targeting byte-exact behaviour with the overlap kept if
      possible;
    - otherwise revert the overlap (−4%), using a full trial to prove the revert is exact;
    - then re-judge `0577e21c`.
  - **H2 (denoise or later):** the race is pre-existing in the lane, an owner-level D1-class issue. Escalate
    with the stage evidence, and qualify the tip as is with the risk stated.
  - **No reproduction:** report an upper bound; run the final qualification on the tip; if it is REJECTED by s4 alone,
    report it plainly.
- **Counters:** 3 WIN, 2 ENABLE, 1 STOP (artifact), consecutive 1. 10 of 30 tasks used. 14.4 h left.

### Update 2026-11-27T21:55Z — determinism diagnostic: no reproduction; `text-encoder-buffers-a` dispatched

- **`determinism-s4-a`: STOP (measured, read-only).** 16/16 overlap-on and 12/12 serialized s4 runs on the tip were
  exact, with identical stage hashes in all 11 stages.
  - Tip evidence: 20/20 s4 runs exact (16 local + 4 judge). If the tip had the 2/12 rate seen in the failing
    candidates, P(0/20) would be 0.026.
  - So the evidence points to **candidate-specific** races: both failing candidates added new concurrent
    memory/GPU activity.
  - Direction `determinism-s4` → tested_stop. The rule is extended: a candidate that adds a concurrent
    allocator/upload/context must show ≥ 8 consecutive exact pair-1-state s4 runs before any judge trial.
  - Side measurement: the overlap is worth 4.4 s on s4 locally.
- `prepared-weight-memory-type` stays **parked**. Its candidate failed exactness, and it is not re-run for a
  favorable draw. Reopen with a variant whose fill completes before the encoders start, or a mechanism explaining the
  race.
- **Denoise roofline** (`evidence/denoise-roofline.md`). Denoise runs at about 86% of the mixed int8/BF16 NA roofline
  (s1 13.67 s floor vs 15.95 s; s2 18.60 vs 21.51). The admissible remainder under Layer E is exact glue fusion only,
  and it is unpriced.
- **Disk:** hardlinking identical evidence files freed 97 GiB. 319 GiB free.
- **Worker discovery (repo-level, outside the campaign).** `python -m enginetailor.smoke` cannot pass:
  `enginetailor/headroom/__main__.py` runs `sys.exit(main())` at module scope during its import walk. The lane smoke
  passes. Reported to the owner, not fixed here.
- **`text-encoder-buffers-a` dispatched 21:54Z** (base `31091cb9`, R = trial 14).
  - The text encoder allocates 47 GiB of fresh Metal buffers per process (vs a 3.9 GiB peak) and sits on the fixed
    critical path.
  - The lever is a persistent slot-buffer ring or zero-copy mapping. The task's attribution also prices
    `process-startup-compile` (per-stage `h3_gpu_create`).
  - Forecast −2% to −5%.
- **Remaining window: 13.4 h.** Final qualification by 08:30Z (full + milestone ≈ 45 min of GPU), then closure.
  Twelve of 30 tasks used.

### Update 2026-11-27T23:06Z — text-encoder buffer reuse integrated (ENABLE); `process-startup-compile-a` dispatched

- **ENABLE: judge ledger trial 20**, candidate `a5a3bf4e`, integrated as `fa12c653`.
  - Suite 242.15 s against the pinned baseline: **−28.14%**. All runs exact.
  - **Increment vs R (trial 14): −2.42%**, with every cell negative (−1.6% to −3.9%).
  - Mechanism: per-slot recycled weight buffers remove 47 GiB of fresh-page first touch per process.
  - The manager reviewed the synchronization: buffers are handed back only after the layer's submit-wait.
  - Rejected: zero-copy mapping of the text weights (> 400 s, fault-granular reads).
  - Counters: 3 WIN, 3 ENABLE, 1 STOP (artifact); consecutive 0.
- **Tip split** (trial 20 candidates, suite 242.2 s):

  | stage | share |
  |---|---:|
  | denoise | 68.2% |
  | video VAE decode | 14.9% |
  | DiT load window | 14.6% |
  | text encoder | 11.9% |

  - Pre-denoise is 5.1–7.6 s per cell, and it is **bounded by the DiT core window** (4.6–6.9 s), not by text
    (3.8–5.2 s).
- **`process-startup-compile-a` dispatched 23:05Z** (base `fa12c653`, R = trial 20).
  - Each `h3_gpu_create` compiles the 4333-line shader source and builds about 80 pipelines. That happens six times
    per fl2va process, three of them concurrently.
  - Lever: a process-wide build-once cache.
  - Its step 1 also attributes the DiT core sub-phases, to price what bounds pre-denoise next.
- **Cumulative vs the pinned baseline: −28.1%.** 14 of 30 tasks used; 12.2 h left.
- **Plan to closure:**
  1. this task, to ≈ 00:15Z;
  2. if time allows, one more priced lever from its attribution, ≤ 2 tasks, to ≈ 04:00Z;
  3. denoise and Layer T closure evidence (no task: `evidence/denoise-roofline.md`);
  4. final qualification (full + milestone) on the exact tip, started by 06:00Z at the latest to leave recovery
     reserve;
  5. recipes, EXPERIENCE and the closure report;
  6. `stop-early` (open: the parked memory-type candidate).

### Update 2026-11-28T00:40Z — last two levers closed with evidence; final qualification dispatched

- **`process-startup-compile-a`: STOP (measured).** The shared library and pipeline cache is byte-exact and gives
  4.9–6.8 s per cell locally, but ≤ 0.2 s in the judge (fast trials 21 and 22).
  - The DiT core's compile was already hidden (join wait 0.000 s).
  - Post-denoise context creation is cheap in the judged protocol.
  - Recipe `local-paired-setup-gains-do-not-transfer-to-judge`.
- **`kernel-census-a`: STOP (read-only).** Per-dispatch GPU timestamps, with no reordering.
  - A denoise step is 73.7% int8 NAX GEMM, 23.7% MPSGraph SDPA, 2.8% glue (already fused) and ≈ 0 idle. The exact
    fusion plus idle ceiling is **0.005% of the suite**.
  - The video VAE decode is 95.8% MPSGraph, with no adjacent glue chains.
  - All runs were exact. The probe effect was −1.1%, i.e. none.
  - `denoise-exact-kernels` → skip_ceiling_below_bar. Reopen with Layer T, or with attention moved out of MPSGraph.
- **`layer-t-gate`** → deferred_out_of_scope. Calibration, review and a consumer do not fit in the remaining
  10.5 h with the qualification reserve. It is the only remaining large lever: non-exact SDPA, W8A8 and VAE kernels.
- **Recipes:** 5 new recipes (commit `c027c2ea`) and 2 transfer lines. `recipe_browser --check` reports 0 errors.
- **`final-qualification-a` dispatched 00:38Z** on the exact tip `fa12c653` (R = trial 20): full + milestone. A retry
  is allowed only on NO_RESULT.
- **Frontier after qualification.** Every direction is closed except `prepared-weight-memory-type` (parked). So the
  closure is `stop-early` (stopped_incomplete), not `close-frontier`.

### Update 2026-11-28T01:35Z — final qualification PASS; Layer T calibration study dispatched

- **`final-qualification-a`** on the exact tip `fa12c653`. Verification green; archived.
  - Judge trial 23 (full): **ADMITTED, −28.66%** (240.00 vs 336.41 s). All runs exact.
  - Milestone, trial 24 (`m4-water-107`): **−2.92%** (538.19 vs 554.35 s). Exact.
  - GATE PASS and CONTROL PASS.
  - `promote-target --dry-run` is refused until the campaign is terminal.
- **The production-length finding.** The gains are fixed per-process costs of about 16 s. At the production shape
  they are about 3%, and on long takes less. The large remaining lever is non-exact denoise and VAE compute.
- **`layer-t-calibration-a` dispatched 01:31Z.** Read-only; rlar, flash + opus-high; cap 20; 160 min.
  - It measures teacher-forced per-step DiT velocity error for positive controls (BF16 fallbacks, alternative
    GEMM/attention routes) against negative controls (dropped layers, core reuse, block perturbation). Decision
    anchor: a separation of ≥ 3×.
  - The qualified tip is unchanged, so no re-qualification is needed.
  - `layer-t-gate` was reopened to eligible for this study only.
- **After the study:**
  1. record the study;
  2. set the `layer-t-gate` disposition (deferred, with the calibration evidence);
  3. finish the closure report;
  4. `stop-early`;
  5. `promote-target --dry-run` (report only).

  This is about 04:30Z, 7 h before the wall.

### Update 2026-11-28T02:30Z — Layer T study: not discriminant; closure

- **`layer-t-calibration-a` STOP (calibration).** Teacher forcing is exact and repeatable. But faithful BF16 or route
  swaps reach 0.08–0.10 per-step velocity rel-L2 against the int8 stock tip, while a 2% single-block perturbation is
  0.06–0.07. The ≥ 3× anchor fails on both cells.
  - `layer-t-gate` → tested_stop. Reopen with an oracle-referenced metric.
- **Owner decisions (chat, 2026-11-28):**
  1. Promotion to main approved.
  2. Delete raw external evidence; keep conclusions, methods, commands, sources, hashes and manifest pointers
     (`evidence/EVIDENCE-INDEX.md`, `evidence/external-manifests/`).
  3. The manager decides the order. Order: `stop-early` → `promote-target --dry-run` → `promote-target` → delete →
     commit the index.
- **Final frontier.** 15 of 16 directions closed; 199 of 199 recipes resolved. One parked: `prepared-weight-memory-type`.
  So the closure is `stop-early` (stopped_incomplete). Closure report: `CLOSURE-REPORT.md`.

## Directions (registered with `cli set-direction`)

| id | status | lever | share / ceiling | depends on |
|---|---|---|---|---|
| `dit-load-weight-prep` | **tested_win** (`-c`, trial 4, −7.63%) | background DiT core load during encoders; batched quantize submits; prefault | 27.3% phase; overlap ≈ 13% | — |
| `dit-int8-offline-prep` | **tested_win** (trial 9, inc −6.20%) | deterministic pre-quantized int8 + judge `prepare` step (infra) | conditional +10–14% | dit-load-weight-prep |
| `video-vae-decode` | **tested_stop** (fast 15/16 inc ≈ 0) |
| `prepared-weight-memory-type` | **parked** (trial 18 REJECTED by s4 flake; mechanism supported) |
| `determinism-s4` | **tested_stop** (no reproduction; tip 20/20 exact) | diagnostic: stage hashes + serial-VAE knob | blocks qualification | — | int8 bytes in Metal-allocated buffers | +4.96 s denoise excess (2.0%) | — | decoder construction during denoise; allocation reuse; same arithmetic | 10.5% phase | — |
| `text-encoder-path` | **tested (ENABLE)** (trial 20, inc −2.42%) | zero-copy text weights, buffer reuse | 9.0% phase, critical only if load < encoders | dit-load-weight-prep |
| `dit-adaln-schedule-offline` | **tested_win** (trial 7, inc −9.56%) | offline AdaLN tables via judge prepare step | ~5 s/cell of core; 24 GiB less IO | dit-load-weight-prep |
| `int8-residency-prefetch` | **tested (ENABLE)** (trial 12, inc −2.02%) | background prefetch of the prepared set | ~13 s (~5%) denoise penalty | — |
| `fl2va-encoder-overlap` | **tested (ENABLE)** (trial 14, inc −4.09%) | VAE/vision encoders concurrent with the text encoder | 4.6% | dit-load-weight-prep |
| `denoise-exact-kernels` | **skip_ceiling_below_bar** (census: exact ceiling 0.005%) | census first, then exact same-order glue cuts | 46.3% phase | — |
| `process-startup-compile` | **tested_stop** (judged ≤ 0.2 s) | one shared Metal context / background compile | ≤ ~1.6% | — |
| `layer-t-gate` | **tested_stop** (calibration: not discriminant vs the int8 stock path) | teacher-forced per-step DiT gate (infra), which would open non-exact kernels | 46.3% phase | — |
| `final-qualification` | **tested_stop** (trial 23 ADMITTED −28.66%; milestone −2.92%) | archive-only full trial at the tip, plus the milestone | — | — |
| `audio-vae-encoding` | skip_ceiling_below_bar | — | 0.6% < 2% (OBJECTIVE falsifier) | — |
| `ane-dit-offload` | skip_contract_forbidden | — | ANE is FP16-only; Layer E | — |
| `w8a8-beyond-fc2` | skip_contract_forbidden | — | Layer N unusable | — |

Recipes: all 199 snapshotted recipes classified (`evidence/recipe-classification.md`, script `evidence/recipe_classify.py`):
33 relevant (linked to directions above), 134 TARGET_MISMATCH (CUDA, LLM token loop, MLX, PyTorch), 19 CONTRACT_FORBIDDEN
(ANE FP16, kernel replacements, schedule knobs), 13 PRECONDITION_FALSE (host-bound graph-replay levers: the denoise is not
host-bound; precomputes already upstream).

## Order and budget

Serial tasks, one GPU. A candidate task runs about 3.5 h including ~40 min of judge time (fast 14 min, full 24 min).

1. `dit-load-prep-b`, dispatched 11:33Z; due by ~15:05Z.
2. Branch on its attribution:
   - BF16 first touch / quantize dominates the exposed remainder → `dit-int8-offline-prep` infra. This is a
     manager-owned, owner-delegated infra commit with a fresh opus review, re-pin and A/A fast. A candidate task follows.
   - Otherwise → `video-vae-decode`.
3. `video-vae-decode`, about 3 h.
4. Denoise census (diagnostic, flash, ralph_loop, ~90 min), then an exact glue task if the census prices ≥ 3%.
5. Reserve: `final-qualification` (full on the tip, then milestone, ~50 min of GPU) starts no later than
   2026-11-28T08:30Z. Closure report and `stop-early` / `close-frontier` follow.

## Decisions log

- 11:26Z: Phase 0 recorded complete from bring-up + freeze + A/A. No separate T0 task: the v2 stage split was already in
  the A/A trial's run records, and the first task attributes the load sub-phases itself.
- 11:33Z: `dit-load-prep-a` superseded by `dit-load-prep-b`. The bytes are identical except that the
  `workload_coverage` JSON's `}}` became `} }`, because the dispatcher's placeholder check refuses `{{`/`}}`. A
  plan record bound to `-a` exists and stays undispatched. The template was fixed the same way.
- Economics: candidate tasks run `rlar` with actor `flash` and reviewer `opus-high`, `hmz_max_cost` 30
  (owner note §3). Escalate a task to `kimi` only after two reviews name the same misunderstanding.
- 2026-11-28 (owner, second decision): option B, a production-shape judge set. Manager composition: admission = p4-water-362 × 1 + m4 × 2 + untimed s1-22 warm; p1-establish-243 only at qualification. Estimated 362-frame run ≈ 76 min (owner reference 61 min/pair is linear, ≈ 2.5× low); admission ≈ 3.2 h. Proposal revision 2 delivered; no budget opened. See `OWNER-DECISION-20261128b-option-B.md`.
- 2026-11-28T06:25Z: **stage 2 opened** as campaign `minimax-h3-native-m5ultra-stage2` (84 h / 25 tasks / ≈58 GPU h; two-stage production gate; OS-sandboxed judge, 8 review rounds, APPROVE). p362 stock = 78.5 min (measured). Stage 1 stays `stopped_incomplete`, promoted. See `OWNER-DECISION-20261128c-R1-and-delegations.md` and the stage-2 PLAN.

## Spend

| task | flow | members | cap | cost | GPU min | outcome |
|---|---|---|---:|---:|---:|---|
| dit-load-prep-c | ralph_loop | flash | 15 | (hmz receipt) | 22.6 (trial 4) | **WIN merged** −7.63% |
| dit-adaln-offline-a | rlar | flash + opus-high | 30 | (hmz receipt) | ~35 (trials 6+7) | **WIN merged** inc −9.56% (−16.46% vs baseline) |
| dit-int8-offline-a | rlar | flash + opus-high | 30 | (hmz receipt) | ~34 (trials 8+9) | **WIN merged** inc −6.20% (−21.64% vs baseline) |
| int8-residency-prefetch-a | rlar | flash + opus-high | 30 | (hmz receipt) | ~47 (trials 10-12) | **ENABLE merged** inc −2.02% (−23.23% vs baseline) |
| fl2va-encoder-overlap-a | rlar | flash + opus-high | 30 | (hmz receipt) | ~36 (trials 13+14) | admitted; archived as gate-FAIL (lane gate copy) → counted STOP |
| fl2va-encoder-overlap-b | ralph_loop | flash | 8 | (hmz receipt) | 0 | **ENABLE merged** (controller gate re-derivation of trial 14) |
| video-vae-decode-a | rlar | flash + opus-high | 30 | (hmz receipt) | ~26 (trials 15+16) | STOP (measured; archived evidence-only) |
| prepared-weight-buffers-a | rlar | flash + opus-high | 30 | (hmz receipt) | ~35 (trials 17+18) | REJECTED (s4 non-exact); archived evidence-only; tag kept |
| determinism-s4-a | ralph_loop | flash | 15 | (hmz receipt) | ~50 (28 local runs) | STOP (no reproduction); archived evidence-only |
| text-encoder-buffers-a | rlar | flash + opus-high | 30 | (hmz receipt) | ~36 (trials 19+20) | **ENABLE merged** inc −2.42% (−28.14% vs baseline) |
| process-startup-compile-a | rlar | flash + opus-high | 30 | (hmz receipt) | ~25 (trials 21+22) | STOP (measured); archived evidence-only |
| kernel-census-a | ralph_loop | flash | 15 | (hmz receipt) | ~10 (4 local runs) | STOP (census); archived evidence-only |
| final-qualification-a | ralph_loop | flash | 12 | (hmz receipt) | 40 (trials 23+24) | **PASS** (archived) |
| layer-t-calibration-a | rlar | flash + opus-high | 20 | (hmz receipt) | ~45 (local) | STOP (calibration fails anchor); archived |
| dit-load-prep-b | rlar | actor flash, reviewer opus-high | 30 | (hmz receipt pending) | ~45 (local A/B 12 runs + diag; judge 0) | STOP/gate FAIL — judge defect; mechanism screened −12.5% (3 cells), retained |
