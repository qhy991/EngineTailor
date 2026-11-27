---
slug: dit-load-prep-b
verdict: STOP
gate: FAIL
default_on: true
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_generate_s
metric_before: 237.99
metric_after: 208.33
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: dit-load-weight-prep
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: >-
  The lever (run the text-independent DiT core on its own thread behind the VAE/vision/text
  encoders) is measured good — byte-identical frames and PCM on every arm, paired medians
  s1-establish -6.4%, s2-conflict -16.6%, s4-water -12.9%, three-cell sum -12.5% — but the
  campaign's registered acceptance path cannot measure it at all: the pinned judge aborts with
  "vendored sources changed since this build; rebuild" because the protected
  enginetailor/models/minimax_h3/build.py verifies every build against the *judging checkout's*
  vendored h3c (digest 6fe9b940...) instead of the build's own recorded vendor_dir. Only a
  candidate that leaves vendor/h3c/** byte-identical can be admitted, so the judge is unusable
  for this direction and for T2-T5.
direction_evidence: runs/dit-load-prep-b/RESULT.md,runs/dit-load-prep-b/ab-s1-establish-cand1/record.json,runs/dit-load-prep-b/ab-s2-conflict-cand1/record.json,runs/dit-load-prep-b/ab-s4-water-cand1/record.json,runs/dit-load-prep-b/diagA-s1-establish/stderr.log,runs/dit-load-prep-b/diagB-s1-establish/stderr.log
direction_reopen_trigger: >-
  A judging checkout whose enginetailor/models/minimax_h3/vendor/h3c equals the candidate's
  source digest, or a pinned build.verify that compares the build against
  record["vendor_dir"] instead of contracts.VENDOR_DIR. Then request
  `orchestrate/minimax_h3_judge.py request --id dit-load-prep-b-full-2 --candidate
  75ca31cf1cebe22df1145996759b87dda98ad5d3 --tier full --wait` unchanged.
summary: >-
  Text-independent DiT core load moved to a background pthread behind the encoders: byte-identical,
  paired -6.4%/-16.6%/-12.9% on s1/s2/s4 (-12.5% over the three cells measured), but the judge
  cannot admit it — build.verify() refuses any candidate that edits vendor/h3c.
---

# dit-load-prep-b — take the text-independent DiT core load off the critical path

**Verdict: STOP (implementation blocked, mechanism measured good).** The change below is
byte-preserving and moves the wall clock where the headroom was cited; the campaign's registered
acceptance authority cannot measure it, for a reason that lives in a protected evaluator, not in
this candidate. Nothing is merged, nothing is claimed as WIN/ENABLE.

- Candidate commit: **`75ca31cf1cebe22df1145996759b87dda98ad5d3`** on `task/dit-load-prep-b`.
- Judge ledger: **trial 2**, round `dit-load-prep-b-fast-1`, tier `fast`, status `error`,
  verdict `NO_RESULT` — `RuntimeError: vendored sources changed since this build; rebuild`.
  No cell was measured, no receipt row exists, and `python -m enginetailor.models.minimax_h3.gate_judge`
  prints `GATE FAIL`.
- Local paired evidence (my own A/B, not the judge): **all 12 runs byte-identical** to
  `testdata/h3-baseline-capture.json`; paired medians `s1-establish` 54.98 → 51.47 s (**−6.4%**),
  `s2-conflict` 69.48 → 57.94 s (**−16.6%**), `s4-water` 113.53 → 98.92 s (**−12.9%**).
  Three-cell sum 237.99 → 208.33 s (**−12.5%**).

## 0. The blocker (read this first)

The judge freezes the candidate commit into a throwaway `git worktree`, builds it from
`checkout/enginetailor/models/minimax_h3/vendor/h3c`, and then runs each cell through
`runner.run_cell()` → `build_mod.verify(record)`. That function is a protected evaluator
(`judge.json:evaluator_paths`) and its second check is:

```python
def verify(record, vendor=contracts.VENDOR_DIR):      # enginetailor/models/minimax_h3/build.py:98
    ...
    if source_digest(vendor) != record["source_digest"]:
        raise RuntimeError("vendored sources changed since this build; rebuild")
```

`contracts.VENDOR_DIR` is resolved from the *judging process's* checkout — here
`/Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/minimax_h3/vendor/h3c`,
digest **`6fe9b940b4bb…`** — while `record["source_digest"]` is the *build's own* vendor
(recorded in `build.json` as `vendor_dir`). A trial can therefore only run when the two are equal,
i.e. when the candidate leaves `vendor/h3c/**` byte-identical.

Reproduced offline, CPU only, from the judging tree:

```
probe build digest : e4d45f85668bb612a93b69ac9193e32ebdfc8dc1333f55dc11604cb57599a70e
judge VENDOR_DIR   : .../EngineTailor-internal/enginetailor/models/minimax_h3/vendor/h3c
VENDOR_DIR digest  : 6fe9b940b4bb6c8d3c6d6408717f58d8a50cc377cce84bb922a23f6270f25987
  verify candidate(cand-src): REFUSED -> vendored sources changed since this build; rebuild
  verify baseline: OK
```

The in-trial receipt agrees (no `runs/` directory was ever created, because `run_cell` verifies
before it makes the output directory), and the failure is on the *candidate-warm* run, which is
the first measurement.

**There is no cwd that works.** Both arms are verified against the same `contracts.VENDOR_DIR`:
- judging tree at the baseline source → the baseline arm passes, the candidate arm is refused
  (what happened);
- judging tree at the candidate source → the candidate arm passes, the **baseline** arm is
  refused.

So this is not "the worker picked the wrong cwd": the pinned judge can only admit candidates that
do not change the vendored engine. That closes measurement for every source direction the campaign
registered (`T1` dit-load-prep, `T2` fl2va conditioning, `T3` process startup, `T4` VAE, `T5`
denoise glue) until it is fixed.

**Minimal fix (manager-owned, in a protected evaluator):** make the check the build's own vendor,
e.g. `verify(record, Path(record["vendor_dir"]))`, or drop the second check and keep
`source_digest(record["cwd"])`. `build.verify`/`runner.run_cell`/`minimax_h3_judge.py` are all
pinned, so the change must land on the lane and be re-pinned; no candidate can do it from inside
its fence. The alternative is to run the trial from a checkout whose vendored `h3c` is already the
candidate's, which also requires the candidate to be integrated first. Trial 1 (`aa-v2-full-1`)
could not reveal this: both of its arms had the same vendor digest.

## 1. Attribution (TASK §2 step 1)

Uncommitted diagnostic build (`runs/dit-load-prep-b/build-diagA`, `build-diagB`; never submitted;
`h3 diag:` lines only, no new `h3 profile:` lines, no flagged words). Instrumentation: timers around
`refine_text`, the AdaLN schedule precompute, the `prepare_*` group, `load_core` split into its
per-block `load_block` mapping and its three int8 `quantize_block_*` submissions, and
`allocate_activations`. `dit->sequence` = 3382 (s1) and 4358 (s2); 50 of 50 blocks active.

**Variant A — timing only** (s1-establish / s2-conflict, seconds):

| sub-phase | s1-establish | s2-conflict |
|---|---:|---:|
| `refine_text` (text-dependent) | 0.890 | 0.692 |
| AdaLN schedule precompute | 5.818 | 4.870 |
| `prepare_rope/maps/projection/token-reduction` | 0.019 | 0.032 |
| `load_core` | 8.303 | 9.291 |
| — of which `load_block` (mmap + `newBufferWithBytesNoCopy`) | 1.743 | 1.336 |
| — of which the three int8 quantize submissions | 6.529 | 7.936 |
| `allocate_activations` | <0.001 | <0.001 |
| **instrumented DiT-load total** | **15.030** | **14.886** |

Findings that changed the plan:

1. `load_core` is **55–62%** of the DiT load — above the 50% falsifier line, but not the whole
   story. The TASK's headroom citation named only `load_core`; the AdaLN schedule precompute is a
   further **4.9–5.8 s** in the same phase and is equally text-independent, so the early core now
   carries it too (worth ≈ 1/3 of the total win).
2. Mapping is not the cost: `load_block` for all 50 blocks is 1.3–1.7 s. The cost is the GPU
   quantizer's first touch of the mapped BF16 pages, which is inside the 6.5–7.9 s quantize wait.

**Variant B — page-touch probe** (the TASK's lever-2 question). One `volatile` read per 16 KiB
page of `qkv`/`out`/`fc1`/`fc2` right after `load_block`, through the *same* mapping, with
`h3_gpu_tensor_touch_pages()` timing separately:

| sub-phase | s1-establish | s2-conflict |
|---|---:|---:|
| `load_block` (map) | 0.794 | 0.997 |
| CPU page touch | **26.795** | **21.938** |
| int8 quantize after touching | 8.660 | 7.017 |
| `load_core` total | 36.271 | 29.973 |
| **DiT-load total** | **42.965** | **36.371** |
| process wall | 88.73 | 94.10 |

Touching the mapped pages on the CPU costs **22–27 s** serially and does **not** take time out of
the quantize wait (6.53 → 8.66 on s1, 7.94 → 7.02 on s2 — no consistent reduction). Process wall
gets 33–39 s *worse*. ⇒ **lever 2 (CPU prefault through the mapping) is a measured ANTI and was not
implemented.** The plausible reason is the one `recipes/text-encoder-layer-prefetch-overlap.md`
records as its failure mode: 61.7 GiB of warmed pages cannot stay resident under the run's own
footprint, so the warmed pages are re-faulted anyway, and the warming itself is serialized host
time that the GPU was not paying. Consistent with that recipe's transfer note, an
`madvise`/`msync` eviction scheme of that shape would have to be re-verified on this host before
it is believed.

**Consequence:** the only lever with a measured payoff is overlap (lever 1), and its ceiling is the
whole text-independent part of the load — measured 14.0–14.9 s of the 15.0 s instrumented window —
not the 8.3 s that `load_core` alone suggested.

## 2. The change (candidate `75ca31cf`)

Splits the DiT load into a text-independent core and a text-dependent finish, keeps the old entry
points as core+finish, and runs the core on a `pthread` started before the video VAE encoder, the
Qwen vision encoder and the Qwen text encoder.

- `h3_dit.h`/`h3_dit.c`: new `h3_dit_core_start()` / `h3_dit_core_finish()` / `h3_dit_core_abandon()`.
  `h3_dit_load_t2va`/`h3_dit_load_conditioned` are now start-then-finish, so every other caller is
  unchanged. The core takes the weights directory, the shader path, the *sigmas*, the int8 option
  flags, and two booleans for the video/audio condition rows; the finish takes text, layout, sigmas
  and the condition rows.
- **Core** (background thread): `calloc`, `configure_active_blocks`, `h3_weight_store_open`,
  `h3_gpu_create`, the int8 flag derivation, the AdaLN schedule precompute (plus
  `configure_gate_ranked_blocks`/`h3_dit_schedule_prune`), `load_core`, and nothing else.
- **Finish** (calling thread, after join): `copy_layout`, `validate_layout`,
  `configure_token_reduction`, the condition-row equality check, `refine_text`, the `prepare_*`
  group, `allocate_activations`, the persistent condition-row write.
- `h3.c`: `h3_dit_prefetch` starts the core on a `pthread` after the condition rows are packed and
  before the VAE-encode loop, and `h3_dit_prefetch_join()` runs before anything touches the DiT.
  `h3_dit_prefetch_abandon()` is the first statement of the `cleanup:` label, so **every** exit path
  — including cancellation during an encoder — joins and frees. A thread that could not build a
  core returns `NULL` and the serial path runs instead, unchanged.

The two layout-derived decisions the core used to read from `dit` are now stated by the caller
instead:

1. **Every block active.** Guarded on `params->dit_layers == 50`, so
   `configure_gate_ranked_blocks()` returns immediately and `block_active[]` is all ones.
2. **The int8 gate (`sequence >= 128`).** The caller builds a *probe* layout with a one-token text
   segment and requires `probe.seq_len >= 128` before starting the thread. The real sequence is
   `probe.seq_len + (text.tokens - 1)`, so this can only under-estimate; if the probe is below 128
   the early core is not used at all. `img_cond_rows`/`audio_cond_rows` change with the text
   segment only in `cursor`, not in count, so the same probe supplies the video/audio condition
   booleans; the serial path passes `condition_video_elements != 0`, which `load_dit`'s existing
   `condition_video_elements == video_condition_rows * VIDEO_PATCH` check already ties to the same
   value.

Other preconditions, per TASK §2: `core_reuse == 1`, no `--token-reduction`, no `--ssd-streaming`,
and no prepared-DiT cache hit (`ctx->cache_enabled && ctx->dit && ctx->dit_key` equal to the
`prepared_key` computed earlier in `h3_generate`). When a conditioning-cache hit skips the
encoders, the thread is never started — there would be nothing to hide behind.

`h3_serving_schedule_build(params->steps, &sigmas)` and `spatial_rope_scale` moved earlier in
`h3_generate` (pure functions of `params`); the DiT stage owns its own `h3_gpu`, so the two
command queues never share a submission, and the int8 weights are a pure function of the mapped
BF16 bytes. `h3 profile:` labels and fields are unchanged and `profile_parse.py` still reads the
run (the `H3 DiT load` wall now spans the overlap window; `real_s` is unchanged in meaning).

**Variant verdicts** (the task has one shipped path, no `Op.variants`):
- `h3_dit_core_start/finish` split — **HELD**: byte-identical and timing-neutral on its own
  (s1 53.43 s, s2 67.94 s, both digests equal to baseline).
- early core on `pthread` — **HELD**: byte-identical everywhere, paired win on all three cells.
- CPU page prefault (lever 2) — **DID NOT HOLD**: 22–27 s serial host cost, no quantize-wait
  reduction, wall worse. Not implemented; kept as the diagnostic-variant evidence in §1.

## 3. Paired A/B (TASK §2 step 3)

Built both arms from source with `build.py` into `runs/dit-load-prep-b/build-cand` (candidate,
digest `e4d45f85…`, binary `63ef1e11…`) and `build-base2` (pinned baseline source, digest
`6fe9b940…`, binary `8040a0c6…`, byte-equal to the judge's own `baseline/build`). Each run went
through `runner.py` (Metal lock, `/usr/bin/time -l`, frame + PCM digests). Arms alternate
A B B A per cell; the two arms' vendor trees were swapped with `rsync` between runs so that
`runner.verify()` was satisfied for the arm being run, exactly as the judge does it with two
checkouts.

Every sample (seconds, `/usr/bin/time real`):

| cell | A cand | B base | B base | A cand | median cand | median base | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| s1-establish | 52.54 | 55.24 | 54.72 | 50.39 | 51.47 | 54.98 | **−6.39%** |
| s2-conflict | 58.59 | 69.58 | 69.38 | 57.29 | 57.94 | 69.48 | **−16.61%** |
| s4-water | 101.46 | 113.21 | 113.84 | 96.39 | 98.92 | 113.53 | **−12.86%** |
| three-cell sum | | | | | 208.33 | 237.99 | **−12.46%** |

Every one of the 12 runs is byte-identical to the frozen capture — identical frames digest and
identical decoded-PCM sha256 within each cell, and equal to the baseline arm's:

| cell | frames digest | PCM sha256 |
|---|---|---|
| s1-establish | `106735d50d80d762…` | `9f6258e013601ab6…` |
| s2-conflict | `4803b96fb45b8098…` | `41b7c198d2b55d56…` |
| s4-water | `d42f6c77d57011c8…` | `5813cd0734549101…` |

Peak footprint per run: 19.22 GiB (s1), 19.48 GiB (s2), 20.38 GiB (s4) — inside the 84 GB ceiling
and within 0.05 GiB of the baseline arm; `suspicious_stderr` is empty on every run.

**Per-stage split** (same pairs, from the run's own `h3 profile:` records): the overlap shows up as
the `H3 DiT load` phase starting before the encoders and finishing after them. On s2-conflict the
candidate's load window is 20.19 s against the baseline's 15.67 s because it now *contains* the
video VAE encoder (5.46 s), the vision encoder (1.13 s) and the text encoder (5.84 s), which the
baseline pays before it; the encoders themselves are not slowed (baseline text encoder 8.24 s on
s1 vs candidate 7.86 s), and the denoise phases match (s2: 21.70 s candidate vs 21.54 s baseline).
Per-cell the wall drops by the smaller of "encoder window" and "core duration"; fl2va cells hide
more because they have three encoder stages in front of the load rather than one.

**Suite estimate (forecast, not a claim).** With the contract's v2 wall-time weights and the
assumption that the three unmeasured fl2va 896×512 cells (s3, s5, s6) behave like their
shape-identical, identically chained twin s2:
`0.1233(−6.4) + 0.1496(−16.6) + 0.1483(−16.6) + 0.2814(−12.9) + 0.1484(−16.6) + 0.1489(−16.6)`
= **−14.3%** of the suite. The two cells that were measured with a different mode or resolution
both sit inside a 6–17% band, so this is an extrapolation the full-tier trial must confirm or kill;
it is not evidence I can offer as an admission.

**Machine state caveat.** This host is currently ~10–20% slower than the v2 freeze on the
encoder/decoder stages (s4-water baseline 113.53 s against the freeze's 97.09/97.60 s; s2 69.48 s
against 52.07/51.42 s), while denoise matches (s2 21.7 s vs 21.54 s). Absolute numbers above are
therefore not comparable to the PLAN's freeze table; every claim here is a *paired* one, and the
judge would have measured the same way.

## 4. Judge ledger

| trial | round | tier | candidate | status | verdict | reason |
|---:|---|---|---|---|---|---|
| 1 | `aa-v2-full-1` | full | `b2f2e275…` | measured | NOT_SIGNIFICANT | suite −0.11% within the 3% bar (A/A calibration, precondition of this task) |
| 2 | `dit-load-prep-b-fast-1` | fast | `75ca31cf…` | **error** | **NO_RESULT** | `RuntimeError: vendored sources changed since this build; rebuild` — no cells, no receipt, see §0 |

Requested exactly as TASK §0 specifies (`…/orchestrate/minimax_h3_judge.py request --id
dit-load-prep-b-fast-1 --candidate 75ca31cf… --tier fast --wait`) against the running service
(pid 4332, `until` 2026-11-28T12:19:52Z). No `full` trial was requested: TASK §0 rule 2 forbids it
unless a `fast` trial came back SCREENED, and this one never produced a measurement. TASK §0's
budget of two `fast` + one `full` is unspent — the remaining allowance is available to the manager
once §0's blocker is fixed.

`python -m enginetailor.models.minimax_h3.gate_judge` → `GATE FAIL: no admissible judge verdict
for 75ca31cf…` (the front-matter `gate: FAIL` is that command's own output, not a correctness
failure: the frames and PCM are byte-identical, and the failure path is a build-provenance check
inside a protected evaluator).

## 5. Skills, recipes and wiki pages used

- `skills/enginetailor-profiling/SKILL.md` — altitude ladder: the wall here is not GPU-busy, it is
  host-serialized device work, so the ladder's first branch (wall ≫ GPU-busy) applies, which is why
  the lever is a schedule change and not a kernel.
- `skills/metal-profile-report/SKILL.md` + the capture/replay boundary rows: a capture cannot price
  an overlap, so the attribution used in-process phase timers and the run's own `h3 profile:`
  records, and the acceptance evidence is the unprofiled full-process benchmark.
- `skills/enginetailor-measurement-design/references/metal.md` — one owner, one Metal lock per model
  load; peak and swap reported per case; "warm every timed shape; compilation and pipeline creation
  belong to warm-up".
- `skills/enginetailor-launch-graph/SKILL.md` — name a mechanism's share of the metric before
  touching a kernel; "a kernel can be irrelevant and capture-hostile at once". Applied in reverse:
  the win came from deleting exposed host time behind a device phase rather than from any kernel.
- `skills/apple-ane/SKILL.md` — not read; no Neural Engine work is in scope for this direction.
- Recipes consulted (`recipes/INDEX.md`, op-class `e2e.pipeline` / `host-sync` / `weight-load-io`):
  - `text-encoder-layer-prefetch-overlap` (WIN, `weight-load-io`): the closest prior art — mmap
    weight loads serializing with compute, fixed by overlapping the load with compute, bit-exact by
    construction. **Held here** on the overlap half and its failure-mode list is what predicted the
    lever-2 ANTI (warmed pages under pressure, eviction primitives that are no-ops on file-backed
    pages).
  - `decode-retirement-overlap-device-feedback` (WIN, `host-sync`) and
    `prestage-across-the-guard-drain` (WIN, `host-sync`): the general form "hide host work behind a
    long device phase". **Held**: the encoders are the long phase, the DiT core is the host-exposed
    work.
  - `iterative-denoise-graph-replay` (WIN, `launch-bound`), `host-constant-hoist-unblocks-denoise-capture`
    (WIN, `host-sync`): not applicable — no graph capture is legal or needed here.
  - No `ANTI` recipe in this op-class had its preconditions flipped by this run.
- Metal KernelWiki (`mwiki query`, page ids): `wiki/metal-profiling.md` (trace the critical path,
  keep a separate end-to-end baseline — the reason §3 reports `real_s` and not a profile),
  `wiki/fusion.md` (submission/command-buffer overhead is not one of the terms that grew here),
  `wiki/metal-memory-threadgroups.md` (ownership and timing of unified-memory buffers; the basis for
  treating the two `h3_gpu` contexts as independent queues),
  `wiki/metal-capabilities.md`, `wiki/quantization.md`, `wiki/llamacpp-deployment.md` (weight
  compression ≠ lower latency; the int8 core is unchanged arithmetic either way).

## 6. Boundaries honoured

Edited only `source_change_paths` minus `runs/dit-load-prep-b/RESULT.md`: `h3.c`, `h3_dit.c`,
`h3_dit.h`. No evaluator, testdata, Makefile, vendor/tests, judge, judge config or reference store
was touched (`git diff --stat` = 3 files, +327/−62). No package was installed; the shared venv is
untouched. No schedule shortcut was enabled. The physical lease
`CUDA_VISIBLE_DEVICES=0` in `.gpu-lease` was never inspected or overridden. The diagnostic builds
(`build-diagA`, `build-diagB`, `build-refactor`) are throwaway and are **not** in the committed
tree — the candidate contains no instrumentation. All of `runs/**` and this file are untracked.

## 7. What would reopen this direction

1. `build.verify()` compares each build against `record["vendor_dir"]` (or the check is dropped),
   the lane is re-pinned, and the judge service is restarted from a tree whose evaluator digest
   matches. Then `request --id dit-load-prep-b-full-2 --candidate 75ca31cf… --tier full --wait`
   is expected to return ADMITTED at ≈ −12 to −14% suite; the pre-registered `fast` budget and the
   `full` allowance are both unspent.
2. Or: the candidate is integrated into a checkout first and the trial executed there, which needs
   the same change of procedure rather than of source.
3. If, once measurable, the suite change lands inside the 3% bar, the mechanism is falsified rather
   than blocked — the falsifier to check first is encoder/core contention on a quieter host, since
   this box is currently slower than the v2 freeze on exactly those stages.

## 8. Discovery for the manager (named, measured, not started)

**The `H3 DiT load` phase is 2/3 GPU core load and 1/3 AdaLN schedule precompute (4.87–5.82 s per
cell, measured in §1), and the schedule half is text-independent too.** This task's early core had
to take it to reach the cited headroom; a *separate* direction worth registering is that the
schedule precompute is re-derived from `sigmas` alone in every process, so it is a candidate for
offline precomputation or a cross-process cache — and, unlike the weight quantization, it is small
enough that a prepared-model cache would not be a memory problem. I did not start it: it needs a
judge `prepare` step (manager infra), which is the same dependency T1b already carries.

**Second discovery:** `recipes/text-encoder-layer-prefetch-overlap`'s eviction-primitive warning
reproduces on M5 Ultra in the opposite direction — CPU-touching the mapped pages is *worse* than
letting the GPU fault them (§1 variant B). Any future prefault/`msync` direction on this target
should be priced against that baseline before it is coded.

TASK-DONE dit-load-prep-b
