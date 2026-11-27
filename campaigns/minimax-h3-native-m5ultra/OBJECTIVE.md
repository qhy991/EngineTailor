# MiniMax-H3 on the Apple M5 Ultra: EngineTailor native engine, operator optimization

**Status: opening 2026-11-27 (owner).** Superseded draft text follows where not updated. This campaign opens only after `tasks/minimax-h3-native-engine.md`
reaches ENABLE. That task builds the in-tree h3.c lane, freezes the baseline capture, registers
`enginetailor.models.minimax_h3.gate` and calibrates the noise. Every `TBD` below is filled from
that task's `RESULT.md`, never estimated.

Modelled on `campaigns/inkling2-native-m5ultra/OBJECTIVE.md`.

## Target

| Field | Value |
|---|---|
| Model | `MiniMaxAI/MiniMax-H3`, variant FL2VA, original BF16 (`~/ApxInf-Model/MiniMax-H3`). Hub revision: TBD (pinned by the bring-up task) |
| Hardware | 1× Apple M5 Ultra (Mac17,15, `applegpu_g17d`), 80 GPU cores, 96 GB unified memory, macOS 27.0, Metal 4 |
| Engine | **EngineTailor's in-tree engine** at `enginetailor/models/minimax_h3/`. It is the vendored `antirez/h3.c` at `8974cc05` (MIT, `vendor/VENDOR.md`), built by `build.py` and driven by `runner.py`. The inference path is C/Objective-C/Metal, with no Python in it |
| Workload | The owner's micro-drama 《第十七层晴光》 episode 2 highlight (2026-11-26), frozen as six 22-frame cells in `testdata/h3-cases.json`: `s1-establish` (t2v 896×512), `s2-conflict`, `s3-intervene`, `s5-realize`, `s6-night` (fl2va 896×512, frozen first-frame anchors), `s4-water` (fl2va 1344×768, the 768p axis). The FL2VA shots chain from the two frozen character references or from the previous shot's last frame. All run 20 steps, seed 42, h3.c exact defaults, one video per fresh process, page cache warm |

## Goal

**Beat unmodified h3.c's end-to-end generation time on this workload through operator, kernel and
runtime work, without changing the output beyond the calibrated bar.**

- **Primary metric:** `suite_generate_s`, the sum over the six shots of the median fresh-process
  wall time.
- **Baseline:** unmodified h3.c `8974cc05` built by the lane.
  - `suite_generate_s` = TBD s, stored once by the bring-up task. It is never re-measured by a
    worker.
- **The schedule knobs are not optimizations here.** `--layers` < 50, `--reuse` > 1,
  `--core-reuse` > 1 and `--token-reduction` trade quality for speed by computing less of the
  model, and upstream already ships them.
  - A candidate that turns one of them on by default is refused.
  - They stay available as the user's own knobs.
- **`--use-int8-row-fc2`** is arithmetic, not schedule, so it may be enabled by default. It is
  admissible only through the gate's Layer N.

## Acceptance (the trusted judge; workers never measure themselves into a result)

Every candidate is a committed change, measured only by `orchestrate/minimax_h3_judge.py`. Workers submit by commit
through its queue (`request --id ... --candidate ... --tier ...`). The judge builds the candidate and the **pinned
baseline build** (the D1 commit) out of tree with the lane's `build.py`, and runs them **paired and interleaved**
(AB, BA, AB) in the same window. Video generation is thermally sensitive here, so a same-window paired comparison
is the claim, not numbers stored days earlier. The ledger records every trial, failures included.

**Tiers** (owner budgets, 2026-11-27; `orchestrate/minimax_h3_judge.py` `TIERS`; trial wall ≈ 2 × pairs ×
suite + one `s1-establish` warm-up):
- `fast` ≤ 20 min: `s1-establish` + `s3-intervene` + `s4-water` (one cell per axis: t2v, fl2va, 1344×768),
  2 pairs each. Screening only, never admission.
- `full` ≤ 30 min: all six shots, 2 pairs (AB/BA) each. Admission.
- `milestone` ≤ 25 min (measured ~575 s a run): `m4-water-107` (s4-water at 1344×768×107, frozen like a cell; denoise dominates),
  1 pair. A production-shape check at campaign milestones. Never admission, never in `suite_generate_s`.
- The script-length long takes (243/362 frames, 36–53 min each) stay unjudged.

**Admissibility (owner 2026-11-27):** anything that passes the judge is a legitimate optimization,
including deterministic offline preparation (pre-quantized weights, precompiled shader libraries, build
recipe changes) under the conditions in `OWNER-NOTE-20261127-manager-autonomy-economics.md` §1. The
"Never edit" list below governs workers; the manager may change judge infrastructure only through §2 of
that note.

**Correctness** (every run, `gate.judge_cell` against the frozen capture; campaign gate module
`enginetailor.models.minimax_h3.gate_judge` re-derives the judge's ADMITTED receipt):
- **E:** frames byte-identical to the frozen capture. Sufficient on its own.
- **N: not available.** The bring-up task calibrated Layer N from positive controls
  (`--ssd-streaming`, `--use-int8-row-fc2`, the `--use-slower-*` fallbacks) and negative controls
  (`--layers 40 --reuse 3 --core-reuse 6`, seed 43, a corrupted weight read) and found it unusable:
  20-step diffusion turns any numerics change into a different valid sample (~25 dB PSNR), so a
  numeric bar cannot separate a good optimization from a bad one. **Only E-exact candidates are
  admissible** (`runs/minimax-h3-native-engine/layer-n/LAYER-N.md`).
- **`--use-int8-row-fc2`** is therefore also unavailable by default: it changes arithmetic and
  cannot clear E.
- **S:** frame count, dimensions, no NaN or constant frames, clean exit.

**`ADMITTED`** requires all of:
- E, or N where N is usable;
- S;
- no cell slower than its paired baseline by more than `noise.cell` (judge config);
- suite gain above `noise.suite` = **max(3%, 3 × A/A suite drift)**, set in the hash-pinned judge config from the
  bring-up A/A twin at the six-shot 22-frame shape.

**WIN** = ADMITTED with a suite gain of at least 5%.

Every trial gets a reviewable artifact: the first/middle/last frame PNGs per cell.

**Evidence kinds stay separate**, as in inkling2:
- (a) attribution and op/stage evidence: kernel GPU time, stage split, per-block timing. This is
  screening and planning evidence only.
- (b) an admitted judge trial. This is the only end-to-end claim.

**Never edit:**
- `gate.py`, `bench.py`, `runner.py`, `profile_parse.py`;
- `testdata/*` (cases, anchors, capture);
- the stored baseline;
- any threshold;
- the build recipe's flags;
- the vendored `tests/`, which stay upstream's.

## Method: attribution first, then operators

**Starting facts** (one cold smoke run, 2026-11-24, lossy preset, *not* the baseline):
- Process 29.0 s:
  - denoise 4.5 s wall / 4.3 s GPU;
  - DiT total 16.8 s, of which about 12 s is first-touch mapping of 61.7 GiB (3.8 M page faults);
  - Qwen text encoder 6.8 s wall / 0.9 s GPU;
  - audio VAE 1.7 s, of which 1.58 s is CPU command encoding;
  - video VAE 3.2 s.
- Peak footprint 18.4 GiB.
- Warm shares are unknown until the bring-up profile exists.

**Already decided or bounded:**
- **GPU + ANE splitting of the DiT**:
  - the DiT GEMMs already run on the GPU Neural Accelerators;
  - the ANE adds about 18 TF per ANE, and only the second process sees the second ANE
    (`~/Research/m5-probe/REPORT.md`);
  - so the ANE's compute-bound share is about 14% (one ANE) to 25% (two), a ceiling of
    1.16–1.33× on denoise before sync costs;
  - DiT FFN matrices are about 154 MB against the ANE's roughly 32 MB per-op cliff;
  - the ANE is fp16-only against a BF16 model.
  - Not a first task. The only ANE direction worth pricing is **video-VAE decode on the ANE,
    pipelined against the next video's denoise**, which matters only for multi-video sessions
    (outside this workload).
- **Precision formats.** Only int8 activations double the Neural Accelerator's rate: 236 TOPS
  against 125 TF for BF16. fp8 and fp4 do not.

**Order for every task:**
1. stage split;
2. dominant kernel;
3. per-op A/B, using h3.c's own `--use-slower-*` switches as the controls;
4. per-block;
5. end-to-end judge trial.

**Workers load and cite:**
- `skills/enginetailor-profiling`;
- `skills/metal-profile-report` and its M5 notes (`references/m5-neural-accelerators.md`);
- `skills/enginetailor-measurement-design`;
- `skills/enginetailor-launch-graph` (host-bound phases);
- `.claude/skills/apple-ane` (only for ANE work);
- the Metal KernelWiki (`$ENGINETAILOR_METAL_KERNELWIKI/mwiki query ...`, citing page ids).

**Candidate directions** are ranked once the bring-up profile exists; see
`OPTIMIZATION-COVERAGE.md`. Each is a hypothesis with a falsifier, not a plan:
1. **Load / first touch** (every cell, fresh process; weighted by the 22-frame shape). Weight mapping and Qwen streaming may
   dominate warm runs too. Lever: prefetch order, mapping granularity, overlap of DiT mapping
   with text encoding. Falsifier: the warm-cache stage split shows load < 10% of the cell.
2. **Denoise compute.** Lever: the kernel that dominates the `.gputrace`, judged against Neural
   Accelerator peak. Falsifier: denoise is already ≥ 80% of the MPP matmul2d BF16 peak on its
   GEMMs.
3. **W8A8 beyond FC2.** Extends upstream's int8-row FC2 to FC1/QKV. Needs Layer N. Falsifier:
   Layer N unusable, or the int8 path fails N on any cell.
4. **Audio VAE host encoding.** 1.58 s of 1.74 s was CPU command encoding. Lever: fewer, larger
   dispatches or encoder reuse. Falsifier: the warm split shows it below 2% of the suite.
5. **Video VAE decode.** Tiling plan and conv kernels, with the 864×480 cell weighted most.

## Boundaries

- **One GPU.**
  - Every model load, bench and profile goes through the judge or holds
    `/tmp/enginetailor-metal.lock`.
  - This campaign never measures while another campaign's judge serves. The inkling2 native
    window closed on `2026-11-24T10:31:29Z`; no other campaign holds the GPU as of 2026-11-26.
- **Memory.**
  - Each engine process may reach at most 84 GB of physical footprint.
  - Swap growth stays within 2 GB per trial.
- **Writes.** Workers write only their worktree and `/tmp`. The judge alone writes its ledger.
- **Vendored C.** It may be edited by candidates, since that is the optimization surface. Every
  edit must be listed in `source_change_paths` as exact files. The build recipe and its flags
  are protected.
- **No package installs.** Do not push remote refs, do not request general sudo, and never print
  credentials.
