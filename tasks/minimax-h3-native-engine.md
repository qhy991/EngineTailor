---
task_contract_version: 2
change_class: protected_infrastructure
integration_policy: owner_review
source_change_paths: "orchestrate/guard.py,orchestrate/gate_registry.py,enginetailor/models/minimax_h3/__init__.py,enginetailor/models/minimax_h3/README.md,enginetailor/models/minimax_h3/contracts.py,enginetailor/models/minimax_h3/build.py,enginetailor/models/minimax_h3/runner.py,enginetailor/models/minimax_h3/profile_parse.py,enginetailor/models/minimax_h3/bench.py,enginetailor/models/minimax_h3/gate.py,enginetailor/models/minimax_h3/smoke.py,enginetailor/models/minimax_h3/vendor/VENDOR.md,enginetailor/models/minimax_h3/vendor/h3c/,enginetailor/models/minimax_h3/testdata/h3-cases.json,enginetailor/models/minimax_h3/testdata/h3-baseline-capture.json,enginetailor/models/minimax_h3/testdata/fl2va-first.png,enginetailor/models/minimax_h3/testdata/fl2va-last.png,NOTICE,tests/test_minimax_h3_native_engine.py"
model: "MiniMaxAI/MiniMax-H3, variant FL2VA only (local snapshot ~/ApxInf-Model/MiniMax-H3, 81 files, 134 GB, every size matched against the Hub tree on 2026-11-24). Hub revision NOT yet pinned: record the sha the snapshot came from before the capture is frozen"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "six frozen cells, batch 1, one video per fresh process, original BF16 checkpoint, h3.c exact defaults (--layers 50 --reuse 1 --core-reuse 1, no int8, no token reduction, no SSD streaming), seed 42, 20 steps: s1-establish (t2v 896x512, 22 frames), s2-conflict, s3-intervene, s5-realize, s6-night (fl2va 896x512, 22 frames, frozen first-frame PNG anchors), s4-water (fl2va 1344x768, 22 frames). Prompts and anchors frozen in testdata/h3-cases.json (schema v2)"
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python -m enginetailor.models.minimax_h3.bench --out runs/minimax-h3-native-engine/bench --arm upstream --repeats 3 --twin"
benchmark_repeats: 3
noise_budget: "not calibrated: this task establishes it. Report the A/A twin (two upstream arms interleaved AB/BA) per cell and for the suite; an unusable twin (suite drift above 2 %) is a STOP. The README of h3.c warns the workload is thermally sensitive: interleave arms and record the order"
metric_level: L2
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-engine"
backlog_status: ELIGIBLE
floor_item: "0.2"
recipe_ids: "none"
# 0, not 1: like the inkling2 lane conversion this runs outside ordinary
# dispatch, so no `cli set-direction` can register a direction_id.
direction_policy_version: 0
win_bar: "ENABLE = all of: (a) the vendored h3.c at upstream commit 8974cc055ea9c02fcd14cc27dfda3e1027c05153 plus the owner-approved deviation D1 (vendor/VENDOR.md) builds from the lane and its frames and decoded PCM are byte-identical (sha256 per frame) to the unmodified upstream binary on all three cells, against a capture frozen before any lane byte lands; (b) `python -m enginetailor.models.minimax_h3.gate` prints GATE PASS on the unmodified engine and CONTROL FAIL on every negative control in section 4; (c) a median-of-3 fresh-process baseline per cell with the A/A twin usable (suite drift <= 2%, else STOP); this frozen baseline is the anchor every later candidate is judged against; (d) a stage profile per cell separating text encoder, DiT load, denoise, audio VAE and video VAE. WIN is not defined: this task creates the baseline and the judge, not a gain"
headroom_citation: "one cold smoke run on 2026-11-24 (unmodified h3.c, 512x512x22, 20 steps, --layers 45 --reuse 2, not the frozen cells): process 29.0 s, of which denoise 4.5 s wall / 4.3 s GPU, DiT total 16.8 s (≈12 s first-touch mapping of 61.7 GiB, 3.8 M page faults), Qwen text encoder 6.8 s wall / 0.9 s GPU, audio VAE 1.7 s (1.58 s CPU encode), video VAE 3.2 s; peak footprint 18.4 GiB. Cold only, single run, lossy preset: a smoke test, not a baseline"
budget_limit: "one owner-reviewed session, <= 8h wall, staged: Stage A (vendor + build + frozen capture + exact equivalence) before Stage B (bench + gate + controls + profile). Bar missed within budget -> record STOP in RESULT.md, do not self-extend"
gate_module: enginetailor.models.minimax_h3.gate
gate_command: "python -m enginetailor.models.minimax_h3.gate"
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Bring antirez/h3.c into EngineTailor as the MiniMax-H3 native lane and freeze it as the baseline

**Slug:** `minimax-h3-native-engine`
**Role:** lane conversion. An external C/Objective-C/Metal engine becomes in-tree execution with its own bench, gate and frozen baseline.
**Supersedes:** `tasks/minimax-h3-m5ultra-scoping.md` (PARKED). Its §1 memory arithmetic is **wrong** for this engine; see §1.
**Pattern copied from:** `tasks/inkling2-native-engine.md` (vendor an external engine, freeze a pre-port capture, prove equivalence) and `campaigns/inkling2-native-m5ultra/` (judge-only acceptance, attribution-first operator work).
**Successor:** `campaigns/minimax-h3-native-m5ultra/OBJECTIVE.md`. It opens only after this task's ENABLE.

## 0. How this task is run (read first)

The ordinary dispatcher refuses this task by construction. Like every family bring-up
(`tasks/TEMPLATE.bringup.md`), its gate cannot be registered before the family exists.
`python -m orchestrate.task_contract` fails with `unregistered acceptance gate
'enginetailor.models.minimax_h3.gate'` (raised at `orchestrate/gate_registry.py:363`), and
`change_class: protected_infrastructure` with `integration_policy: owner_review` keeps it out
of `orchestrate/campaign/dispatch.py` anyway. Run it in a side worktree:

```bash
git -C ~/Research/EngineTailor-internal worktree add \
  ~/Research/enginetailor-minimax-h3-native -b owner/minimax-h3-native-engine main
```

**Do not touch the GPU while the inkling2 native judge serves.** The window runs until
`2026-11-24T10:31:29Z`, `orchestrate/inkling2_judge_service.py ... serve --until`. Every
model run in this task holds `/tmp/enginetailor-metal.lock`:

```bash
python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- <cmd>
```

CPU-only work (vendoring, digests, `NOTICE`, the Python wrappers, test scaffolding) can
proceed at any time.

## 1. What is already measured (2026-11-24, do not re-derive)

**Upstream.** `https://github.com/antirez/h3.c` at `8974cc055ea9c02fcd14cc27dfda3e1027c05153`
(2026-08-11), MIT, Copyright (c) 2026 Salvatore Sanfilippo, plus `THIRD_PARTY_NOTICES.md`
(it vendors pieces from Iris and `linenoise`). A scratch clone lives in
`~/Research/h3c/src`. It is scratch only, not the lane's copy.

**Build.** `make -j12` with Apple clang builds clean, no warnings, in under a minute. It
links Foundation, Metal, MPS, MPSGraph and Accelerate. The project has no other
dependencies, and **there is no Python in the inference path.**

**Runtime facts that bind the lane design:**

- **Shader source is found relative to the cwd.** `h3_shaders.metal` is compiled at run time
  from the current directory (`h3.c:706,1169,1302,...`). Launched from anywhere else, it
  fails in 0.2 s with `cannot compile h3_shaders.metal`.
  - `runner.py` must set `cwd` to the vendored source directory.
  - A candidate's `.metal` edit takes effect without a rebuild, but a `.c`/`.m` edit needs
    one. `build.py` must therefore hash the sources it built from, and the runner must
    refuse a stale binary.
- **`--info` reads only headers:**

  | component | files | tensors | size |
  |---|---:|---:|---:|
  | Qwen3-VL text encoder | 14 | 1058 | 62.13 GiB |
  | FL2VA DiT | 13 | 535 | 61.73 GiB |
  | video VAE | 1 | 560 | 9.70 GiB |
  | audio VAE | 1 | 1087 | 0.56 GiB |
  | Ref2VA | — | — | absent, and not needed |

- **Memory.** The scoping task's claim that "143 GB cannot load in 96 GB" does not hold for
  this engine:
  - On M5, the DiT weights are mapped zero-copy from the safetensors, so they are
    file-backed and reclaimable.
  - The text encoder streams layer by layer, with a prefetch ring of 3.
  - The VAEs run in separate phases.
  - Measured peak footprint: **18.4 GiB**, max RSS 12.2 GiB.
  - Original BF16, no quantization.
- **Defaults are exact.** `H3_PARAMS_DEFAULT` gives `--reuse 1`, `--layers 50` and
  `--core-reuse 1`, with int8, token reduction and SSD streaming off. The "fast" README
  presets (`--layers 45 --reuse 2`, `--use-int8-row-fc2`, `--token-reduction`) are
  **approximations that change the output**. They are not baseline settings.
- **Optional optimizations are opt-out.** Several kernel paths are on by default and each
  has a `--use-slower-*` fallback: BF16 MLP, QKV, attention output, row-major attention
  output, unfused int8 inputs, unfused QKV RoPE, scalar QKV RMS, uncached int8 scales,
  dynamic FC1 K, grouped quantizer.
  - These are the engine's own A/B switches, and the first attribution task should use them.
  - Do not remove them in this task.
- **Device dependence.** `H3_ZERO_COPY_WEIGHTS`, `H3_QWEN_PREFETCH`,
  `H3_QWEN_PREFETCH_DEPTH`, `H3_NAX` and `H3_VAE_TILE_PIXELS` change behaviour by device.
  - The runner must pin the environment: clear all `H3_*` variables, then set only those
    the cell declares.
  - The bench must record the environment it ran with.
- **Every phase prints `Failed to import MPS module`** to stderr, and the run still completes.
  - Record it as a known benign message: the parser must not treat it as a failure.
  - Do not "fix" it in this task.
- **No ffmpeg on this machine.**
  - With `-o ''` and `--frames-dir DIR`, h3 writes PPM frames, and the audio is decoded but
    discarded.
  - Audio correctness therefore needs `ffmpeg`/`ffprobe` (`H3_FFMPEG`/`H3_FFPROBE`). The
    owner must decide on that before Stage A; see §7.
  - Without ffmpeg, the capture covers video frames only, and RESULT.md must say audio is
    unverified.

## 2. Workload (frozen in this task, owner-adjustable before the capture is taken)

| cell | mode | size | frames | steps | anchors | why |
|---|---|---|---:|---:|---|---|
| `s1-establish` | prompt-to-video/audio | 896×512 | 22 | 20 | — | the only text-only shot; the room and the two cups |
| `s2-conflict` | first-frame | 896×512 | 22 | 20 | `anchor-ref-lin.png` | the daughter's confrontation; frozen 林知夏 reference |
| `s3-intervene` | first-frame | 896×512 | 22 | 20 | `anchor-ref-shen.png` | 沈清禾's hand on the notebook; frozen reference |
| `s5-realize` | first-frame | 896×512 | 22 | 20 | `anchor-ref-lin.png` | 林知夏's realization; same reference as `s2` |
| `s4-water` | first-frame | 1344×768 | 22 | 20 | `anchor-s3-last.png` | the dialogue shot; the 768p axis; chained from `s3` |
| `s6-night` | first-frame | 896×512 | 22 | 20 | `anchor-s5-last.png` | dusk into night; chained from `s5` |

The two character references come from 22-frame 1344×768 `t2v` `anchor_recipes` runs of the same
freeze. `anchor-s3-last` and `anchor-s5-last` are the last frames of `s3` and `s5`, so those two
cells must be frozen before `s4` and `s6` can run (the freeze orders itself).

Run settings:
- Seed 42 everywhere, with h3.c exact defaults.
- One video per **fresh process**.
- **Page cache warm.** Before every measured block, run one discarded generation of the
  same cell.
- Cold first-touch is reported once per cell as its own number, never folded into the
  primary metric.

Inputs:
- The prompts are fixed Chinese scene descriptions, stored in `testdata/h3-cases.json`
  (schema `minimax-h3-cases/v2`). The owner wrote them on 2026-11-26: the highlight of
  episode 2 of the micro-drama 《第十七层晴光》, six shots at 22 frames each (§7.5–7.7).
  - `s1-establish` (t2v 896x512), `s2-conflict`, `s3-intervene`, `s5-realize`,
    `s6-night` (fl2va 896x512), `s4-water` (fl2va 1344x768).
  - The FL2VA shots chain: `s2` and `s5` start from a frozen character reference of
    林知夏, `s3` from one of 沈清禾, `s4` from `s3`'s last frame and `s6` from `s5`'s.
    The two references are 22-frame 1344x768 `anchor_recipes` runs, frozen once.
  - The script-length long takes (1344x768, 243 frames for `s1`, 362 for the rest) are
    milestone-only; they never enter `suite_generate_s`.
  - The superseded first draft was a three-cell RSI story; its capture and anchors are
    archived under `testdata/archive/`.

  The prompts ask for "画面中无可读文字", because generated on-screen text would make the
  frames content-noisy. The earlier fox runs under `runs/.../capture/t2v-512` and
  `runs/.../diag/` are determinism diagnostics only, never the capture.
- The character references and the chained last frames are produced once by the freeze
  (`freeze.py`), saved as PNG and content-addressed. They are never regenerated.

**Primary metric `suite_generate_s`:** the sum over the six cells of the median
fresh-process wall time, from process start to the last frame written.

**Secondary metrics, all reported:**
- per-stage wall and GPU time, parsed from `--profile`:
  - Qwen text encoder;
  - DiT total;
  - GPU Euler denoise;
  - audio VAE;
  - video VAE;
- peak footprint (`/usr/bin/time -l` `peak memory footprint`).

Ceiling: **84 GB physical footprint**, as in the inkling2 campaign.

## 3. Stage A: vendor, build, freeze, prove equivalence

1. **Freeze the capture first, before any lane byte lands.**
   - Build the scratch clone at `8974cc05` unmodified, and run each cell under the lock.
   - Write `testdata/h3-baseline-capture.json`. Per cell it records:
     - the exact argv and environment;
     - the binary's sha256;
     - the per-frame sha256;
     - frame count and dimensions;
     - the audio PCM sha256 (if ffmpeg is available);
     - the `--profile` lines.
   - Run each cell **twice** and confirm the two runs are byte-identical. Upstream claims
     determinism ("results were byte-identical in both checks"); measure it, do not assume
     it.
   - **If two unmodified runs differ, STOP.** That is the finding, and exact equivalence
     cannot be the bar.
2. **Vendor into `enginetailor/models/minimax_h3/vendor/h3c/`.**
   - Copy every upstream source byte-identical, including `Makefile`, `LICENSE`,
     `THIRD_PARTY_NOTICES.md` and `tests/`.
   - `vendor/VENDOR.md` lists, for each file, the path, the upstream sha256 and any
     deviation. The target is zero deviations.
   - Add the MIT origin entry to `NOTICE`.
3. **`build.py`.**
   - It runs `make` into a build directory outside the source tree (`runs/.../build/`, or
     `/tmp`), not into `vendor/`, so that a candidate diff never carries `.o` files.
   - It records the source digest the binary came from and the compiler version.
4. **`runner.py`.**
   - It launches the binary with `cwd=vendor/h3c` and the pinned environment.
   - It writes frames to a run directory and parses `--profile` through `profile_parse.py`.
   - It refuses a binary whose recorded source digest does not match the tree.
5. **Equivalence.** Lane binary versus frozen capture on every cell: frames
   byte-identical (and audio, if captured).
   - Compare **against the frozen file**, never two live runs against each other.
   - A mismatch is a STOP. Attribute it to a build flag, the cwd or the environment.
   - Never edit the capture.

## 4. Stage B: gate, controls, bench, profile

**`gate.py`** prints exactly one `^(GATE|CONTROL) (PASS|FAIL)` line
(`orchestrate/acceptance_runner.py:23`). Its checks are layered so that the follow-on
campaign can admit kernels whose arithmetic differs:

- **Layer E (exact).**
  - Per-frame sha256 equal to the capture on every cell.
  - Passing E is sufficient.
- **Layer N (numeric, for changed arithmetic).** Per cell:
  - the minimum and the mean frame PSNR and SSIM against the capture;
  - one "first/middle/last" triple saved as PNG for human inspection.
  - The thresholds are **calibrated here and approved by the owner**, never by a worker.
    Calibrate them from controls with known meaning:
    - **positive, exact:**
      - `--ssd-streaming`, which upstream reports byte-identical;
      - any single `--use-slower-*` flag that turns out byte-identical. Record which.
    - **positive, accepted approximation:**
      - `--use-int8-row-fc2`, which upstream ships as a quality-preserving M5 path;
      - each `--use-slower-*` flag that is not byte-identical.
    - **negative, must FAIL:**
      - `--layers 40 --reuse 3 --core-reuse 6`, which upstream describes as losing fine
        detail and changing framing;
      - seed 43;
      - one corrupted DiT weight read. This is a test-only hook, never shipped on a
        default path.
  - Set the bar strictly between the worst positive and the best negative, and report all
    of them. **If the two overlap, Layer N is not usable.** Record that and fall back to
    E-only. The campaign can then admit only exact candidates.
- **Layer S (sanity).**
  - Frame count and dimensions match.
  - No NaN or constant frames.
  - The process exit code is 0, and no stderr line matches a failure pattern, excluding
    the benign MPS message.

**`bench.py`.**
- Fresh process per repeat, warm page cache, median of 3 per cell.
- Per-repeat samples are retained.
- `--twin` interleaves two upstream arms AB/BA to measure drift.
- Every run takes the GPU lock and records the order and the machine's thermal state if
  available (`pmset -g therm`).

**Profile.** One profiled run per cell:
- the stage split from `--profile`;
- one Metal System Trace or `.gputrace` of the denoise phase of `s1-establish` and of
  `s4-water` (the 896×512 and 1344×768 classes). Use
  `skills/metal-profile-report`. It names the dominant kernels and their GPU share.

This is what the first campaign task is chosen from.

**Registry.** These diffs are additive and small enough for the owner to read:
- `orchestrate/gate_registry.py`: one entry for `enginetailor.models.minimax_h3.gate` with
  `precisions={"bf16"}`;
- `orchestrate/guard.py`: protect `gate.py`, `bench.py`, `runner.py`, `profile_parse.py`,
  `testdata/*` and the build recipe. These become the campaign's **never-edit** set.

## 5. Ground rules

- The capture, the cases, the anchors and the gate thresholds are not editable once frozen.
- Never rewrite or "clean up" the vendored C. Zero deviations is the target. A deviation
  that is unavoidable (for example a cwd fix) is listed in `VENDOR.md`, carries its reason,
  and is proven byte-neutral against the capture.
- `python -m enginetailor.smoke` (CPU, seconds) after every Python edit. `smoke.py` for this
  lane must not load weights or touch Metal.
- No package installs in-session. ffmpeg is an owner decision (§7).
- One model process at a time, under the lock. The footprint stays ≤ 84 GB and swap growth
  stays ≤ 2 GB per run.
- Do not push remote refs, do not request sudo, and never print credentials.

## 6. Report (write to RESULT.md)

- Upstream pin, build recipe, compiler, the vendored-file digest list and its deviations.
- Determinism: twice-unmodified, per cell, identical yes/no.
- Equivalence table: cell → frames compared → exact yes/no, bound to the capture's sha256
  and to one lane commit.
- Gate calibration: every control with its PSNR/SSIM per cell, the chosen bars, and whether
  Layer N is usable.
- Baseline: per cell, median and samples, A/A drift, cold first-touch once, and the stage
  split. `suite_generate_s` with its drift.
- Profile: dominant kernels on `s1-establish` and `s4-water` denoise, with GPU share.
- What opens the campaign: the ranked list of measured shares (load/IO, denoise compute,
  VAE, host-bound audio encode) that `OBJECTIVE.md` turns into tasks.
- Disposition: ported / partially ported / stopped, with the reason. Cost: wall clock, runs.

## 7. Owner decisions (recorded 2026-11-24)

1. **ffmpeg: installed.** Homebrew `ffmpeg 9.1` at `/opt/homebrew/bin/{ffmpeg,ffprobe}`. The
   runner pins `H3_FFMPEG`/`H3_FFPROBE` to those paths and records `ffmpeg -version`. The
   capture and the gate therefore cover audio: decode the MP4's audio stream to raw PCM with a
   pinned ffmpeg command, then hash it. MP4 container bytes are **not** compared, since the
   muxer may stamp metadata. Only frames (via `--frames-dir`) and decoded PCM are.
2. **h3.c is only the baseline.** The owner's instruction, 2026-11-24: after this task, **every
   inference runs through EngineTailor** (`enginetailor.models.minimax_h3`: build, runner,
   bench, gate, judge). The scratch clone (`~/Research/h3c/src`) is used exactly once, to
   produce the frozen capture in §3.1. After that it is never invoked again, by this task or by
   the campaign. Any later "upstream" comparison is the lane's own `upstream` arm: the vendored,
   unmodified sources built by `build.py`.
3. **Hub revision.** Pinned to `1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317` (Hub `lastModified`
   2026-11-20, read through `hf-mirror.com`). The local FL2VA snapshot is verified file by file
   against that revision's tree: LFS sha256 or git blob sha1, all 81 files. The report is at
   `runs/minimax-h3-native-engine/pin/verify-1cc7549f.json`.
4. **Cells.** §2 as written (no objection raised), then superseded by 5–7 below.
5. **Workload is the owner's micro-drama** 《第十七层晴光》 episode 2 highlight (2026-11-26): six
   storyboard shots frozen in `testdata/h3-cases.json` schema `minimax-h3-cases/v2`. The RSI story
   of the first draft retired to `testdata/archive/`. The FL2VA shots are chained: each takes a
   frozen first frame, either a character reference (two short `anchor_recipes` runs) or the
   previous shot's last frame. Script-length long takes are recorded under `milestone_long_takes`
   and are run at campaign milestones only, never per candidate.
6. **Shot length: 22 frames.** The owner asked for fast iteration (2026-11-26), so every judged
   shot is 22 frames (~1 s). `s4-water` keeps 1344x768 to hold the 768p axis; the rest are
   896x512.
7. **Judge budgets** (owner, 2026-11-26): `fast` ≤ 20 min and `full` ≤ 50 min, so a candidate is
   never judged at the script's full length. Both tiers carry `budget_s`; the judge flags
   `over_budget` in the ledger row rather than failing the trial.

## 8. Finish

1. Write the §6 report to `RESULT.md`.
2. Commit on `owner/minimax-h3-native-engine`.
3. Print, on its own line: `TASK-DONE minimax-h3-native-engine`
