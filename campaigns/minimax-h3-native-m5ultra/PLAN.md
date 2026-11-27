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

## Directions (registered with `cli set-direction`)

| id | status | lever | share / ceiling | depends on |
|---|---|---|---|---|
| `dit-load-weight-prep` | in_progress (`dit-load-prep-b`) | background DiT core load during encoders; batched quantize submits; prefault | 27.3% phase; overlap ≈ 13% | — |
| `dit-int8-offline-prep` | todo | deterministic pre-quantized int8 + judge `prepare` step (infra) | conditional +10–14% | dit-load-weight-prep |
| `video-vae-decode` | eligible | decoder construction during denoise; allocation reuse; same arithmetic | 10.5% phase | — |
| `text-encoder-path` | todo | zero-copy text weights, buffer reuse | 9.0% phase, critical only if load < encoders | dit-load-weight-prep |
| `fl2va-encoder-overlap` | todo | VAE/vision encoders concurrent with the text encoder | 4.6% | dit-load-weight-prep |
| `denoise-exact-kernels` | todo | census first, then exact same-order glue cuts | 46.3% phase | — |
| `process-startup-compile` | todo | one shared Metal context / background compile | ≤ ~1.6% | — |
| `layer-t-gate` | todo | teacher-forced per-step DiT gate (infra), which would open non-exact kernels | 46.3% phase | — |
| `final-qualification` | todo | archive-only full trial at the tip, plus the milestone | — | — |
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

## Spend

| task | flow | members | cap | cost | GPU min | outcome |
|---|---|---|---:|---:|---:|---|
| dit-load-prep-b | rlar | actor flash, reviewer opus-high | 30 | — | — | running (dispatched 11:33Z) |
