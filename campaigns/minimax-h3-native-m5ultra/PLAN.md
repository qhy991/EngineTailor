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

## Directions

_None registered yet. Register them through `cli set-direction` as you open them._

## Spend

| task | flow | members | cap | cost | GPU min | outcome |
|---|---|---|---:|---:|---:|---|
