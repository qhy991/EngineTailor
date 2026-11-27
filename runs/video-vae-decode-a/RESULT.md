---
slug: video-vae-decode-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "trial 15: 1 of 7 candidate runs not byte-identical (s4-water candidate1, all 22 frames + decoded PCM differed); trial 16 on the same commit: 7/7 exact. Timing: no regression beyond paired noise; peak footprint +0.3-0.4 GiB per cell (11.00 vs 10.25 GiB at s1)."
metric_name: suite_generate_s
metric_before: 141.82
metric_after: 142.215
metric_direction: lower
sla_target:
metric_level: L2
cell: video-vae-decode
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: vae-tile-removal-saves-little-at-image-scale-while-tripling-peak=HELD;growing-window-ramp-cost-is-first-touch=HELD
direction_id: video-vae-decode
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "The decoder's latent-independent prefix is only 1.29-1.45 s of host work per cell in the judge environment, and building it concurrently with the denoise costs the denoise 0.7-1.8 s, so moving it off the critical path yields an increment of 0.07% to +0.28% (requirement: <= -0.5%) - the mechanism is real but the hideable work is smaller than the interference it creates."
direction_evidence: RESULT.md,runs/video-vae-decode-a/paired-ab.json
direction_reopen_trigger: "A substrate change that removes the concurrency cost (a warm on-disk Metal pipeline cache so the prefix is pure I/O, or moving the build to a second device/queue that does not contend) turns the +1.3-1.8 s denoise penalty into 0 and the ceiling becomes ~3.2% - still below the 5% WIN bar, so reopen only as an ENABLE-grade increment; second trigger: any measured host share of the video VAE decoder stage above 2.5 s per 896x512 cell."
summary: "Splitting the video VAE decoder's build out of the critical path is byte-exact and hides it entirely, but on the judge's host the prefix is only ~1.3 s/cell while the concurrent build costs the denoise as much again, so the suite increment is ~0 and the change is not admissible."
---

# video-vae-decode-a — build the video VAE decoder during denoise

**Verdict: STOP** (`TESTED_STOP` / `MEASURED_STOP`). The mechanism is confirmed
(the prefix builds on a background thread, is fully hidden by the denoise, and
every local run is byte-identical), but the increment over reference R is
**within noise** (0.07% to +0.28% on the fast tier, against a ≤ −0.5%
requirement), one candidate run in judge trial 15 was not byte-identical, and
the achievable ceiling is bounded at ~3.2% of the suite — below the 5% WIN bar.

Exact candidate commit: **`78c045ce26ab0193b17052371b2aac2fe5f90d5a`**
(branch `task/video-vae-decode-a`, base `31091cb98df0bf25910ee0aee7d3104469f8ebf0`).
Source files touched (all inside `source_change_paths`):
`vendor/h3c/h3.c`, `vendor/h3c/h3_video_vae.c`, `vendor/h3c/h3_video_vae.h`
(+353/−66). `runs/**` and this file are untracked, as required.

## 1. Step-1 attribution (≤30 min diagnostic, `h3 diag:` lines)

Instrumented `decode_chunked` with `CLOCK_MONOTONIC` stamps around each prefix
piece, printed only when `H3_VAE_DIAG` is set (the lane's `pinned_env()` clears
every `H3_*`, so a judged run's stderr is byte-for-byte the stock stderr; no new
`h3 profile:` line is emitted and the diag lines avoid every word the runner's
`suspicious_lines()` flags). Diagnostic build `build-diag`, run
`runs/video-vae-decode-a/diag/s2-base` (`s2-conflict`, exact against the frozen
capture):

```
h3: video VAE tiles 4x2 at 288 pixels
h3 diag: vae tiles=0.000 store=0.002 context=2.367 weights=1.007 rope=0.000
         activations=0.000 prefix=3.376 loop=4.379 total=7.756 tiles_total=8 ok=1
h3 profile: video VAE decoder total wall=7.740s encode=0.340s wait=3.854s
            peak=9.454GiB alloc=9.455GiB submissions=8 direct=1752 linear=1160 attention=288
```

- `h3_gpu_create` (library compile + ~60-90 pipeline states + queue) dominates
  the prefix (`context=2.367`), then the 9 GiB resident weight load
  (`weights=1.007`). The tile plan, RoPE tables and activation buffers are free
  (`0.000`, `0.000`, `0.000`), so the optional first-touch idea in TASK §1 has
  nothing to buy and was not implemented.
- 8 tiles (4×2 at 288 pixels) for 896×512; 15 tiles for 1344×768.
- In the candidate the same work took `prefix=1.173 s` and the loop `4.258 s`
  with `wait=26.104 s` — i.e. the prefix finished 26 s before the denoise did,
  fully hidden.
- s4 attribution from the candidate: `pipeline prefix=1.179 wait=62.012
  loop=9.364 tiles_total=15 ok=1`.

### 1b. The same stage, measured by the judge (this is the number that counts)

Ledger trial 14 (`fl2va-encoder-overlap-a-full-1`, R = tip source `ccd8a957`,
candidate runs):

| cell | VAE stage wall | of which GPU wait | host side (= hideable) |
|---|---:|---:|---:|
| `s2-conflict` | 5.151 s | 3.859 s | **1.292 s** |
| `s4-water` | 10.327 s | 8.882 s | **1.445 s** |

The GPU wait in the judge (3.859 s) is **identical** to my local base (3.854 s);
only the host side differs (1.29 s vs 3.89 s). My local base therefore overstated
the hideable work by ~2.6 s per cell. Working ceiling from the judge's own
numbers: `5x1.292 + 1.445 = 7.9 s = 3.2%` of the 247.855 s tip suite — a perfect
implementation could not reach the 5% WIN bar.

## 2. Implementation (the split)

`decode_chunked` is decomposed into three pieces that the serial path still runs
back to back, so the stock order stays the executable fallback:

- `vae_plan_build` — validation-relevant tile plan and derived geometry;
- `vae_chunked_prefix` — weight store, `h3_gpu_create`, `load_resident_weights`,
  `prepare_rope`, `allocate_activations`;
- `vae_chunked_loop` — the chunk/tile loop, unchanged line for line (same
  `extract_latent_tile`/`prepare_input`/`run_resident_tile`/`unpack_frames`/
  `stitch_tiles` calls, same order, same blends).

`h3_video_vae_job_*` (declared in `h3_video_vae.h`, defined in
`h3_video_vae.c`) owns the background prepare:

- `_create` returns **NULL** unless the decode would take the chunked path
  (mirrors `h3_video_vae_decode`'s validation and branch test), so the
  single-canvas path, the `latent_time == 2` diagnostic path and the cached /
  preview resident-decoder path all keep the stock serial code (recipe
  `shape-scoped-fast-path-ships-stock-fallback`);
- `_start` launches the pthread; `h3.c` calls it where the denoise starts
  (`h3.c`, immediately before `h3_dit_denoise_euler_preview`), gated on
  `!preview_decoder && !ctx->cache_enabled`;
- `_finish` joins, runs the unchanged loop over the prepared prefix, and **falls
  back to the stock `h3_video_vae_decode`** (with progress restored) when the
  background build did not complete; it consumes the job;
- `_free` joins and tears down, and is called from `cleanup:` for every path
  that never reaches `_finish` (errors, cancellation, `progress.cancelled`).

The preparer passes `progress = NULL` on purpose: the lane's progress reporter
owns mutable per-process state (`main.c:cli_progress` writes a shared
`cli_state`) and the denoise bridge feeds it from the main thread at the same
time. This changes stderr progress text only; it is not gated by anything (the
gate checks exit code, frame count/dims, `suspicious_stderr`, footprint and the
frame/PCM digests), and the loop that owns the arithmetic still reports exactly
as before.

### Variants and their VERDICT

| variant | VERDICT |
|---|---|
| `build-base` / `build-base2` (pristine `31091cb9`, vendor exported with `git archive`) | baseline arm, serial order |
| `build-diag` (base + `H3_VAE_DIAG` timers) | step-1 attribution only; never submitted |
| `build-cand` (`78c045ce`) | the candidate: prepare/run split, byte-exact locally 8/8, judge trials 15 (1/7 inexact) and 16 (7/7 exact) |

## 3. Paired A/B (local, ABBA, one fresh process per run, all under the shared lock)

`s2-conflict` and `s4-water`, order base → cand → cand → base, every run
byte-identical to `testdata/h3-baseline-capture.json` (22 frames + PCM):

| cell | arm | real_s (both runs) | median | denoise wall | VAE stage wall |
|---|---|---:|---:|---:|---:|
| `s2-conflict` | base | 46.80 / 46.87 | 46.835 | 22.44 / 22.53 | 7.765 / 7.910 |
| `s2-conflict` | cand | 42.67 / 42.09 | 42.38 | 24.47 / 24.31 | 31.75 / 31.64 (overlap window) |
| `s4-water` | base | 87.93 / 88.05 | 87.99 | 58.40 / 58.42 | 13.05 / 12.975 |
| `s4-water` | cand | 84.05 / 82.58 | 83.315 | 60.23 / 59.21 | 72.71 / 71.72 (overlap window) |

Local paired deltas: **s2 −4.46 s (−9.5%)**, **s4 −4.68 s (−5.3%)**; denoise
**+1.9 s** (s2) and **+1.3 s** (s4) — the concurrency penalty is unambiguous
because the base's denoise is stable to 0.09 s across its two runs while the
candidate's is 1.9 s higher. Peak footprint 10.23 → 10.54 GiB (s2) and
10.87 → 11.30 GiB (s4), far below the 84 GB ceiling.

**Determinism control** (`runs/video-vae-decode-a/det/`): 3 base + 3 candidate
`s4-water` runs, alternating — **6/6 byte-identical**. Local candidate runs are
8/8 exact in total.

## 4. Judge evidence (the authority)

Pre-registered use was at most two `fast` trials and one `full`. Neither fast
trial cleared the gate for a `full` request, so **no `full` trial was run**.

### Trial 15 — `video-vae-decode-a-fast-1`, commit `78c045ce`, REJECTED

`all_exact: false` — "a candidate run is not byte-identical to the frozen
capture". `s4-water/candidate1` differed from the frozen capture in **all 22
frames and the decoded PCM** (mean |Δ| = 2.70/255, max 175/255 on frame 5), while
its profile is indistinguishable from the exact sibling run (`video VAE decoder`
submissions=15, direct=3285, wait=8.938 vs 8.944; denoise 58.984 vs 59.049). The
divergence is therefore upstream of the VAE — in the DiT denoise itself — and is
not reproducible locally (6/6 exact in the control, 8/8 exact overall).

| cell | candidate median | paired baseline | change | exact runs |
|---|---:|---:|---:|---:|
| `s1-establish` | 28.955 | 41.285 | −29.87% | 2/2 |
| `s3-intervene` | 35.550 | 49.855 | −28.69% | 2/2 |
| `s4-water` | 77.215 | 94.095 | −17.94% | **1/2** |

`suite_candidate_s` 141.72, `suite_baseline_s` 185.235, `suite_change` −23.49%.

### Trial 16 — `video-vae-decode-a-fast-2`, commit `78c045ce`, SCREENED

`all_exact: true`, 7/7 candidate runs exact. This is my second and last
pre-registered `fast` trial.

| cell | candidate median | paired baseline | change | exact runs |
|---|---:|---:|---:|---:|
| `s1-establish` | 29.415 | 41.560 | −29.22% | 2/2 |
| `s3-intervene` | 35.545 | 49.815 | −28.65% | 2/2 |
| `s4-water` | 77.255 | 94.410 | −18.17% | 2/2 |

`suite_candidate_s` 142.215, `suite_baseline_s` 185.785, `suite_change` −23.45%.

### `inc` against reference R

R is ledger trial 14 (`fl2va-encoder-overlap-a-full-1`, candidate `05349f46`,
tip source `ccd8a957` = my base). R's full-row candidate medians:
s1 28.935, s2 35.515, s3 35.205, s4 77.680, s5 35.315, s6 35.205 → **247.855 s**;
the fast-tier-equivalent set **s1+s3+s4 = 141.82 s**.

The pre-registered rule requires the candidate's fast-suite change to be better
than R's fast-tier-equivalent cells by ≥ 0.5% before `full` may be requested, and
the full-tier `inc = (1+suite_candidate)/(1+suite_R) − 1 ≤ −0.5%` with every
cell's ratio ≤ +1.5%.

| trial | s1 ratio vs R | s3 ratio vs R | s4 ratio vs R | fast-suite ratio vs R |
|---|---:|---:|---:|---:|
| 15 | +0.07% | +0.98% | −0.60% | **−0.07%** |
| 16 | **+1.66%** | +0.97% | −0.55% | **+0.28%** |

- `inc` (fast-tier surrogate, trials 15/16): **−0.07% / +0.28%** — requirement
  ≤ −0.5%, **not met**; trial 16 additionally breaks the per-cell ≤ +1.5% bound
  at s1.
- The fast-tier `suite_change` (−23.49%/−23.45%) is *worse* than R's
  fast-tier-equivalent change (−23.71% in trial 13, s1+s3+s4 of trial 14).
- A full-tier `inc` was not measured (no `full` trial is permitted), and the
  fast-tier surrogate shows the increment is inside paired noise. Forecast from
  the same surrogate on the full suite: ≈ −0.06%, i.e. **NOT SIGNIFICANT**.
- The local paired deltas (−9.5%/−5.3%) are not reachable in the judge
  environment: see §1b.

### Gate

Controller's gate copy (TASK §2b), which is the copy pinned to the live config:

```
GATE FAIL: no admissible judge verdict for 78c045ce…; submit it with
orchestrate/minimax_h3_judge.py request --tier full
```

The in-tree copy `enginetailor/models/minimax_h3/gate_judge.py` cannot serve this
line: its `JUDGE_CONFIG_SHA256` pin is `225505574e93…` while the live
`~/.config/enginetailor/minimax-h3-judge/judge.json` hashes to
`1b87bdc6df05…` (the manager's prepare-step revision), so it refuses with
`judge config … changed`. Reported as a missing capability rather than edited
(protected file).

## 5. Honest verdict, and what would reopen it

**STOP.** The bounded task did not meet its acceptance rule, and the mechanism
is *measured*, not merely inconclusive:

1. The lever is real — the prefix is fully hidden (`wait=26.1 s` at s2,
   `wait=62.0 s` at s4) and every local run is byte-identical, 8/8.
2. But the hideable work is only **1.29 s (s2) / 1.45 s (s4)** in the judge
   environment, an absolute ceiling of 3.2% of the 247.855 s suite.
3. And the concurrency has a price: **+1.9 s (s2) / +1.3 s (s4)** on the
   denoise, measured with two stable baseline runs against two candidate runs.
   Penalty ≥ work hidden ⇒ increment ≈ 0, which is what trials 15/16 show.
4. Independently, one of 7 candidate runs in trial 15 was not byte-identical
   (all frames + PCM), which the win bar forbids outright. It did not reproduce
   (6/6 control, 7/7 in trial 16), so I cannot attribute it with confidence to
   the overlap — but it is an unresolved determinism risk of running a second
   Metal context, and its 9 GiB of buffers, alongside the executing denoise.

Reopen triggers: (a) the denoise concurrency penalty is driven to ~0 (warm
on-disk Metal pipeline cache, so the prefix is pure I/O; or a separate
device/queue that does not contend) — the ceiling then becomes ~3.2%, an
ENABLE-grade increment, never a WIN; (b) a measurement showing the host share of
the video VAE decoder stage above 2.5 s per 896×512 cell on the *judge's* host,
which is the condition under which this split pays; (c) the byte-inexactness is
shown to be pre-existing lane flakiness (an A/A full trial with all runs exact on
the unmodified tip would settle it).

## 6. Discoveries (reported, not started)

1. **Local paired A/B in this lane is not a forecast.** The video VAE decoder's
   host side measured 3.89 s locally and 1.29 s in the judge on the *same*
   source, while the GPU wait agreed to 5 ms. Three prepared sets (57 GiB) and
   three build trees resident on this box is the suspected cause; whatever it is,
   the local-vs-judge gap (~2.6 s/cell) exceeded the effect being measured. This
   is the failure mode that recipe
   `growing-window-ramp-cost-is-first-touch` names for a cold first arm.
2. **The Metal pipeline-state build is a per-process, per-context cost** —
   `h3_gpu_create` compiles `h3_shaders.metal` from source and creates its
   pipeline states inside every context that needs them (`h3_gpu.m`), and the
   video VAE decoder, the video VAE encoder, the audio VAE decoder and the DiT
   each build their own. A process-wide pipeline cache is the obvious lever, but
   it must not change arithmetic, and the measurement below says the whole
   decoder host side is only ~1.3 s, so the ceiling is small.
3. **`h3_dit_free` + the audio VAE decode sit in front of the video VAE decode**
   (`h3.c`): the audio VAE decoder costs 0.33-0.39 s in the judge but 5.06-5.33 s
   in my local base (same source) — another instance of discovery 1, not a lever.
4. The D1-era baseline still allocates 81.7 GiB and 205 submissions for its DiT
   load versus 20.4 GiB / 3 submissions for the tip — the earlier offline-weights
   and residency tasks are carrying essentially all of the suite gain to date
   (trial 14 `suite_change` −26.36%).

## 7. Skills, recipes and wiki pages used

- `skills/enginetailor-profiling/SKILL.md` (wall-vs-GPU-busy first rung; the
  rule "never start with ncu on the full engine")
- `skills/enginetailor-launch-graph/SKILL.md` (§ host work hidden behind
  GPU-busy time; `decode-retirement-overlap-device-feedback` precedent;
  "a launch reduction can add host cost — report both, let e2e decide")
- `skills/metal-profile-report/SKILL.md` (Metal collection/schema; the note that
  encoding cost is not GPU execution time)
- `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md`
  (A/A noise, paired blocks, "warm every timed shape; compilation and pipeline
  creation belong to warm-up")
- `skills/enginetailor-acceptance/SKILL.md` (faithful-vs-semantic; a scheduling
  change should be rel-L2 0)
- Metal KernelWiki (`mwiki query`, repo rev `1909c72`): page ids cited —
  **`fusion`** (submission-layer: reuse pipelines and resources, cut CPU waits;
  "an async return is not faster GPU work"), **`metal-memory-threadgroups`**
  (unified memory still has ordering; rotating resource instances to overlap CPU
  and GPU work, but not for token-dependent decode),
  **`metal-profiling`**. Honest caveat: the wiki has **no** page on
  `newCommandQueue` / `newComputePipelineStateWithFunction` / shader-compile cost
  or building them off-thread; the closest usable support is the two pages above
  and `metal-capabilities` (deployment boundaries) only for the "no direct
  source" statement.
- Task recipes: `vae-tile-removal-saves-little-at-image-scale-while-tripling-peak`
  = **HELD** (its ANTI finding is exactly what happened: a large change in the
  VAE-decode segment diluted to ~0 e2e, and it correctly kept me from touching
  the tile size); `growing-window-ramp-cost-is-first-touch` = **HELD** (its
  named failure mode — attributing a cold-state artifact to the algorithm —
  is what my local −9.5% was).

## 8. Environment notes

- `python -m enginetailor.models.minimax_h3.smoke` → **SMOKE PASS** before and
  after the change (cells, pins, anchors, capture, VENDOR.md table, 1 declared
  deviation, `source_digest=34c7d84c41ef`).
- `python -m enginetailor.smoke` **cannot pass in this frozen environment**:
  ~40 unrelated modules fail with `ModuleNotFoundError: No module named 'torch'`
  (no Python file of mine is involved; the Metal lane imports none of them).
  Reported as an environment gap; the lane smoke, the runner, the gate and the
  judge all work.
- Measurement hygiene: every model run went through `runner.py` under
  `/tmp/enginetailor-metal.lock`; the judge requests were never wrapped in the
  lock; the base arm was built from a pristine `git archive HEAD` export of
  `vendor/h3c` (so `build.verify` could be satisfied for it) and its prepared set
  was an APFS clone (`cp -c`) of the byte-identical artifacts the same
  `--enginetailor-prepare` writes; no `pip`/`make install`/sudo; no oracle, gate,
  judge, testdata or `VENDOR.md` edit.

TASK-DONE video-vae-decode-a
