# Qwen-Image 2.1 M4 — step-cache / TeaCache (issue #195, round 10)

Apparatus for the round-10 candidate: mflux's `--step-cache-ratio` (TeaCache-style
step reuse).  On the selected fraction of denoise steps the transformer is not
called; the previous step's prediction is reused while the scheduler still takes
its normal step.  This is a **work-removal** cache, so its evidence must show
*both* the latency delta and the shortened timeline windows.

* Target: `qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`
* Workload: 512×512 and 1024×576, 40 steps, guidance 1, linear, low-ram, fresh
  process; seed 42 `composition-en` for performance, seed 43 `poster-zh` for
  quality; ratio ladder {0.25, 0.5} + a ratio=0.01 control
* Snapshot: `c78c0880dfa969d42a406e6abfadc2375bfa118d`
* Host: Mac mini M4 16 GB; MLX 0.32.3 / mflux 0.22.0;
  `PY=/tmp/qwenane313/bin/python`
* Locks: `/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`
* Quality policy: owner-ruled **reviewed-tolerance-v1** (#167/#169/#170);
  bit-exact gate does not apply, but any semantic regression stops the ratio

## Files

| File | Role |
| --- | --- |
| `run_perf.sh` | One trace-OFF perf arm under both locks (contention snapshot + `orchestrate.lock_run` + `measure.py`) |
| `run_pair.sh` | Two fresh-process arms under **one continuous lock session** — the atomic AB/BA unit (between-arms snapshot proves no other measurement ran inside the bracket) |
| `run_campaign.sh` | Resumable sequential driver: skips arms whose receipt is complete, runs every remaining pair/arm in schedule order |
| `run_hardware.sh` | Same-recorder trace-ON structure arm: `lock_measure.py` → `measure.py` → `xctrace --attach` → GPU/signpost table exports |
| `lock_measure.py` | Sorted `fcntl.flock` + `os.execv` so the traced pid holds the locks |
| `contention_snapshot.sh` | Twin/lock/loadavg/memory snapshot taken *between* runs (DISPATCH-TEMPLATE §5) |
| `compare_quality.py` | Pixel metrics (`max\|Δpixel\|`, `relerr`, PSNR, SSIM, changed/large-diff fractions), labelled side-by-side PNG, inspection crops |
| `vision_semantics.swift` + `vision_semantics.py` | Vision-axis semantic evidence (OCR, ImageNet classification, 768-d **feature print** with official `computeDistance`, foreground mask, saliency, aesthetics) and the frozen five-dimension rubric evaluator; the worker model has no image input |
| `analyze_quality.py` | Drives `compare_quality.py` + `vision_semantics.py` for all A007 cells × ratios and writes `evidence/QUALITY_SUMMARY.json` + the per-cell verdict table |
| `generate.py` + `run_image.sh` | **Runtime integration (KEEP, owner override)**: user-facing draw with default ratio 0.25 (`--step-cache-ratio` / `QWENIMG_STEP_CACHE_RATIO` override, `0`/`off`/`none` = stock rollback), run under both locks; both channels verified by RGB |
| `wrap_png_svg.py` | Embeds a PNG base64 inside an SVG so text-only GitHub gists can carry visual evidence (decoded bytes hash-identical to the local record) |
| `evidence/SEMANTIC_CALIBRATION.json` | Rubric thresholds + admission power: 8 perturbation controls, all matching expectation (A/A passes, degraded/negative controls fail) — gitignored, cited by `RESULT.md` |

The candidate itself is a **runtime parameter**, not a patch: `measure.py` gained
`--step-cache-ratio` / `--step-cache-control` and a `StepCache` observer
(`install_step_cache_instrumentation()`), so the baseline arm (`off`) is the
unmodified upstream rollback path and both arms run the identical instrument.

## Mechanism

`StepCache.for_run` scores every step with `transformer.time_text_embed` in one
batched evaluation, then skips `round(ratio × steps)` steps with the smallest
step-to-step signal change, outside a protected first/last 10% window; runs under
`MIN_STEPS = 10` skip nothing.  A skipped step reuses the previous `noise`, the
scheduler still advances, and `mx.eval(latents)` still runs — so what disappears
is the transformer forward (95.4% of `generate` on this baseline) and the
corresponding device drain becomes a short scheduler-only eval.

The observer records the deterministic `skip_steps` set, `reuse_hits`, and the
signal-eval setup cost in every receipt; a real candidate arm refuses to write a
receipt unless `reuse_hits == skip_count ≥ 1`, and the control refuses unless
both are 0.  Skipped steps are surfaced as their own `denoise_step` signpost with
`LAST_STEP` advanced, so `crosscheck.py`'s per-step series keeps all 40 rows and
attributes each scheduler eval to its own step.

## Apparatus notes (round-10 fixes)

* **`crosscheck.py --expected-rgb`**: `analyze_all.sh` already forwards this
  flag, but the parser did not accept it and the integrity gate hard-coded the
  40-step frozen stock hash.  The gate now takes `--expected-rgb` (default = the
  frozen hash, so existing full-length stock behaviour is unchanged) and the
  output records both `rgb_matches_expected` and `rgb_matches_frozen`.  Without
  this, *no* short structure capture can pass the integrity gate.
* **Structure steps = 10, not the 8-step round convention**: `MIN_STEPS = 10`
  means an 8-step capture selects no skips and cannot show the removed work.
  10 steps at 512 fits a 90 s `xctrace` window.  Each structure arm is paired
  with a trace-OFF 10-step arm so the A/A gate tests instrument transparency
  against the arm's own expected RGB (a numerically-changing candidate cannot
  match the frozen 40-step hash by design).
* **No Core AI instrument** (dyld hang on this host); ANE lanes are absent for
  this pure-GPU workload, so two-engine overlap is reported as N/A.

## Semantic review (Vision, frozen rubric)

The worker model (`naive-n0.5-flash`) declares no image input, so the per-case
review uses macOS Vision objective evidence plus pixel-diff structure instead of
direct visual inspection (stated as a limitation in `RESULT.md`):

* `vision_semantics.swift` (Xcode SDK, `-O`) runs OCR (zh+en), ImageNet
  classification, a **768-d feature print** compared with Vision's official
  `computeDistance`, foreground instance mask, attention saliency + salient
  boxes and aesthetics/utility — one isolated request per dimension;
* `vision_semantics.py` compares the two arms and applies
  `evaluate_rubric()` — the **semantic-five-dim-v1** rubric: 文字 / 主体 /
  构图 / 伪影 / 崩坏, with `0`-valued evidence handled explicitly (an identity
  check must not treat distance 0 as "missing");
* `evidence/SEMANTIC_CALIBRATION.json` freezes the thresholds and proves
  admission power on 8 controls against the frozen composition-512 stock: A/A
  and near-invisible perturbations pass; 1-px shift, blur, JPEG-q70,
  downsample-2 and the poster-vs-composition negative control fail.  The
  control that *did not* discriminate (`diff_energy_top1pct_share`) is
  reported descriptively only.

## Runtime integration (KEEP — owner override, default 0.25)

`generate.py` / `run_image.sh` are the round's user-facing runtime entry:
ratio resolution is `--step-cache-ratio` > `$QWENIMG_STEP_CACHE_RATIO` >
default **0.25**; env unset → 0.25, `0` / `off` / `none` → `None` → the
unchanged upstream loop (bit-exact stock rollback).  `run_image.sh` holds both
Metal locks, so a user draw cannot overlap a measurement.

**Disposition: `KEEP` (owner override, issue #195 comment 6681781739).**  The
owner accepted the 0.25 tier and its runtime default, overriding the round's
STOP; both channels were verified end-to-end (default draw RGB ==
measured candidate `33cf2be0…`, env=0 draw RGB == frozen stock `dc515400…`).
**Known limitation (recorded, not hidden):** `poster-zh-1024x576` has a
localized artifact (hottest 12.74 > 8, top1% diff-energy 0.856; text/subject/
composition/collapse pass, SSIM 0.9975 / PSNR 41.94 look fine); roll back with
`QWENIMG_STEP_CACHE_RATIO=0` if 1024 text-dense quality is complained about.
0.5 is never the default (0/4 PASS).  The trusted exact-only collector and
gate under `enginetailor/models/qwen_image21/` are deliberately untouched —
their reference generation must stay bit-exact.

## Reproduction

```bash
W=/Users/haiyan-mini/src/EngineTailor/step-cache-teacache-20b3a71e1ad2
A=$W/experiments/qwen-image21-step-cache-20261106
D=$W/experiments/qwen-image21-timeline-m4-20261105
PY=/tmp/qwenane313/bin/python
SNAP=$HOME/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d

# 0. signpost shim (one-time; gitignored in the timeline dir)
cd $D && DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  xcrun --sdk macosx clang -dynamiclib -O2 -Wno-unknown-attributes \
    -o libqwenimg_signpost.dylib signpost_shim.c

# 1. control (F4): ratio 0.01, empty skip set, identical code path
bash $A/run_perf.sh $PY $D $SNAP $A/runs/perf-control-40-512 control 40

# 2. all remaining trace-OFF arms, sequentially, resumable
#    (512 ratio 0.5 AB/BA; 1024 AB/BA for both ratios; poster quality arms;
#     10-step trace-OFF A/A structure arms).  Re-running skips completed arms.
PY=$PY D=$D SNAP=$SNAP bash $A/run_campaign.sh

# 3. pixel + Vision semantic review for every A007 cell x ratio
$PY $A/analyze_quality.py --runs $A/runs

# 4. runtime integration verification: default tier and both rollback channels
bash $A/run_image.sh $PY $SNAP /tmp/rt-default.png
bash $A/run_image.sh $PY $SNAP /tmp/rt-cli-off.png --step-cache-ratio 0
QWENIMG_STEP_CACHE_RATIO=0 bash $A/run_image.sh $PY $SNAP /tmp/rt-env-off.png
# expect: rt-default RGB == the measured sc025 RGB; both off draws RGB == frozen stock

# 5. structure (F5): trace-ON before/after at 10 steps, self-locking.
#    Disk: each .trace index is large; export XML + analyze + delete one
#    capture before starting the next (free space ~70 GB, two indexes won't fit).
bash $A/run_hardware.sh $PY $D $SNAP $A/runs/struct-off-10-traceon    off  10
BREAK=$HOME/Agent4Kernel/qwen-image21-q4-ane-m4-flame-20261017/reference/breakdown.json
EXPECTED_RGB=$(sed -n 's/.*"rgb_sha256": "\([0-9a-f]*\)".*/\1/p' \
  $A/runs/struct-off-10-traceoff/receipt.json | head -1) \
  PYTHON=$PY bash $D/scripts/analyze_all.sh $A/runs/struct-off-10-traceon $BREAK
rm -rf $A/runs/struct-off-10-traceon/hw.trace
bash $A/run_hardware.sh $PY $D $SNAP $A/runs/struct-sc025-10-traceon  0.25 10
EXPECTED_RGB=$(sed -n 's/.*"rgb_sha256": "\([0-9a-f]*\)".*/\1/p' \
  $A/runs/struct-sc025-10-traceoff/receipt.json | head -1) \
  PYTHON=$PY bash $D/scripts/analyze_all.sh $A/runs/struct-sc025-10-traceon $BREAK
rm -rf $A/runs/struct-sc025-10-traceon/hw.trace
# before/after timeline PNG/SVG
$PY $D/scripts/render_png_pair_svg.py \
  $A/runs/struct-off-10-traceon $A/runs/struct-sc025-10-traceon \
  $A/evidence/struct-10-before-after.svg
```

Raw `hw.trace` bundles and ktraces are deleted after the analysis chain (the
XML exports are what the analysis reads); receipts, comparison JSONs/PNGs and
frozen references stay local under `runs/`, ignored by this experiment's
`.gitignore`.  Only `RESULT.md`, `META.md`, the run index, the recipes and the
authored apparatus are committed, per `docs/ARCHIVE.md`.
