---
slug: determinism-s4-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: nonexact_runs_per_arm
metric_before: 0
metric_after: 0
metric_direction: lower
sla_target:
metric_level: L2
cell: s4-water
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: determinism-s4
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: With the fl2va condition-VAE overlap on vs serialized in one instrumented binary at the campaign tip, 16/16 ON and 12/12 SERIAL s4-water runs are byte-exact, every one of the 11 stage hashes matches the single reference set, and no run diverges anywhere, so the overlap alone does not reproduce the rare non-exactness and no differential signal exists; 16 ON runs cannot exclude a 17.1% per-run rate, so this bounds rather than falsifies H1.
direction_evidence: runs/determinism-s4-a/summary.json,runs/determinism-s4-a/analysis.json
direction_reopen_trigger: A non-exact s4-water run that is byte-different again, with >=1 non-exact run in the ON arm at a rate above 17.1% per run, or a reproduction on a candidate that adds host-side concurrency (CPU pread into Metal buffers / a GPU build during denoise) rather than on the bare tip.
summary: No failure reproduced — tip + instrumented stage hashes, 16 overlap-ON and 12 serialized s4-water runs all byte-exact, identical stage hashes, Fisher p = 1.0; the overlap costs 4.4 s of s4-water wall time (4.75%) and is not shown to be the nondeterminism source.
---

# determinism-s4-a — the rare non-exact s4-water runs: where they diverge, and whether the fl2va VAE overlap causes them

**Read-only diagnostic. Nothing committed; the vendored tree is restored to the dispatch base
(31091cb9). No judge trial was requested.**

## 0. Conclusions first

| # | Result |
|---|---|
| 1 | **No failure reproduced.** 28/28 instrumented s4-water runs are byte-exact against `testdata/h3-baseline-capture.json` (all 22 frames + decoded PCM): **ON 16/16**, **SERIAL 12/12**. Two-sided Fisher exact **p = 1.0**. |
| 2 | **No stage diverged anywhere.** All 11 instrumented stage hashes are *identical across all 28 runs of both arms* — no first-diverging stage exists to name, because no run diverged. |
| 3 | **H1 is not supported, and the measurement is inconclusive rather than a falsification.** 16 ON runs bound the per-run non-exactness rate at **≤17.1% (95%, exact)** / ≤18.75% (rule of three). The campaign's observed 2/12 = 16.7% sits *inside* that bound, so this run has no power to separate "the overlap causes it" from "it happens at ~1 in 6 regardless". |
| 4 | The knob is verified live: `overlap=1` in 16/16 ON runs and `overlap=0` in 12/12 serialized runs, from the same binary, same prepared set, same eviction protocol. |
| 5 | **Side measurement:** the overlap is worth **4.4 s** on s4-water (ON median real 88.17 s vs SERIAL 92.57 s = **4.75%**). That is the price of serializing the condition VAE encode if the campaign ever chooses to. |
| 6 | Where to look next: the two campaign failures were both on *candidate* commits (`78c045ce`, `0577e21c`) that add host-side concurrency, not on the tip. The tip, instrumented, is clean at this sample size. |

## 1. What was measured

One instrumented binary, both arms (TASK §1/§2), at dispatch base `31091cb9`:

- **Patch** (never committed, archived as `runs/determinism-s4-a/diag-stage-hashes.patch`, 52 insertions
  to `vendor/h3c/h3.c` only): CommonCrypto `CC_SHA256` over the exact bytes at each staged point, one
  stderr line per stage `h3 diag: hash <stage> <first 16 hex>`; plus the knob `H3_DIAG_SERIAL_VAE=1`,
  which makes the fl2va condition VAE encode run **inline before the vision loop** through the existing
  pre-overlap fallback `h3_condition_encode_main` (`h3.c` line ~1659). Any other value / unset keeps
  the overlap. No arithmetic changed; no new `h3 profile:` line; no banned word printed
  (`suspicious_stderr` is empty in all 28 records).
- Build: `python -m enginetailor.models.minimax_h3.build --out runs/determinism-s4-a/build-diag`
  (clang 21.0.0, 0 warnings; `source_digest` `2a9191177a6b…`).
- **One** prepared set, as the judge creates it: `build-diag/src/h3 --enginetailor-prepare -d
  /Users/infini-studio/ApxInf-Model/MiniMax-H3`, cwd `build-diag/src` (27.0 s; artifacts are
  `h3_prep_*`/`.metallib` in the build tree, exactly what `prepare_candidate` accepts).
- Runs through `runner.run_cell` only (which holds `/tmp/enginetailor-metal.lock` and re-verifies the
  build digest on every run), alternating ON, SERIAL, ON, SERIAL, ON, SERIAL, ON ×4 → **16 ON, 12
  SERIAL**, one fresh process per run.
- Judge pair-1 state reproduced per TASK §2: before **every** run, a sequential read of every
  `*.safetensors` under `FL2VA/transformer` and `FL2VA/text_encoder` (124 GiB) to drop the prepared set —
  median **10.06 s** per run.
- Peak footprint ≤ **10.87 GB** (ceiling 84 GB); every run exit code 0.

## 2. Stage hashes — the reference set (identical in all 28 runs, both arms)

| stage | hash (first 16 hex) | taken after |
|---|---|---|
| `vision0.merged` | `547a5a7a69421457` | vision loop, `vision_outputs[0].merged` |
| `vision0.deepstack0/1/2` | `f3a595e95ea0664b` / `8fe878f49378d24e` / `47d84b66ee4abe04` | vision loop, deepstack rows |
| `text.values` | `772237551bfc3353` | text encode (`tokens × 5120` uint16) |
| `text.tags` | `432b636415a4e981` | text encode (`tokens` uint8) |
| `cond_rows` | `1c0e476f45d1fbf4` | after `h3_condition_encode_join` |
| `dit_in.video` | `5753b33ce500af44` | DiT finish, condition rows |
| `dit_in.audio` | `none` (0 elements; s4-water is image-anchored) | DiT finish |
| `latent_v` / `latent_a` | `1604b5b2a0f7b7c6` / `fef08752a0c1f2a1` | before the audio VAE decode |
| `frames` | `60478ceab76d2a59` | video VAE decode, RGB f32 |

`analysis.json` also records `reference_disagreements_across_exact_runs: {}` — the 28 exact runs agree
on every stage, which is itself the strongest determinism statement this design can make at this n.

## 3. Per-arm exactness

| arm | overlap | exact | non-exact | real median | evict median |
|---|---:|---:|---:|---:|---:|
| ON | 1 (16/16) | 16 | 0 | 88.17 s | 10.05 s |
| SERIAL | 0 (12/12) | 12 | 0 | 92.57 s | 10.10 s |

Two-sided Fisher exact: **p = 1.0**. Per non-exact run, the first diverging stage: **none — no run
was non-exact in either arm.**

Because no failure reproduced, TASK §3's H1/H2 split cannot be decided by this data:
neither "encoder-stage hash differs" (H1) nor "first difference is `dit_in` or later" (H2) was observed.
H1's second clause (serial is clean) is trivially true (12/12) but its first clause has no witness.

**Upper bound (TASK §3).** With 0 failures in 16 ON runs, the 95% one-sided upper bound on the per-run
non-exactness rate is **17.1%** (exact Clopper-Pearson; the 3/n rule gives 18.75%). SERIAL: 0/12 →
≤22.1%. The campaign's 2/12 = 16.7% is inside the ON bound, so **the overlap is neither implicated nor
cleared** at n = 16.

## 4. Hypothesis and verdict

- **Hypothesis (falsifiable, written before the runs):** *If the fl2va condition-VAE overlap is the
  source, a non-exact run will first diverge at an encoder-stage hash (`cond_rows` or earlier) and the
  serialized arm will be clean while the ON arm is not.*
- **Observed:** 0 non-exact runs in both arms; all stage hashes equal. The prediction was not met —
  but the design cannot distinguish "the overlap is innocent" from "the rate is ~1 in 6 and 16 runs
  missed it".
- **VERDICT: STOP (inconclusive measurement, not a falsified mechanism).** The win bar ("serial has 0
  non-exact over ≥12 while overlap has ≥1") is not met because the ON arm produced 0. What would
  reopen it is stated in `direction_reopen_trigger`: a reproduction on a candidate that adds host-side
  concurrency, or an ON-arm rate above 17.1%.

## 5. Where the encoder stage runs (H1 context, for the next attempt)

From `--profile` of run `on-00` (real 88.26 s): H3 DiT 69.43 s (denoise 58.40 s = 66% of the run),
**video VAE encoder 10.23 s wall / 3.63 s root GPU / 504 submissions** (this is the overlapped stage —
952 convs, 1876 direct), Qwen vision encoder 4.08 s, Qwen text encoder 5.78 s, video VAE decoder
12.92 s, audio VAE decoder 5.21 s. On the serialized arm run `serial-01` (92.55 s) the video VAE encoder
is 7.85 s *inline* and the vision encoder drops to 1.09 s, i.e. the ON arm's 10.23 s window is the
encoder (≈7.9 s of work) overlapping ≈9.9 s of vision+text; the DiT *load* absorbs the difference
(10.85 s ON vs 14.94 s SERIAL). The overlapped stage is therefore `h3_video_vae_encode` +
`h3_dit_patchify_video` on its own `h3_gpu` (`h3_condition_encode_main`), writing only
`condition_video_rows` — no shared buffer with the vision/text encoders is visible in that path, which
is consistent with the null result. Skills consulted: `enginetailor-measurement-design` (SKILL.md +
`references/metal.md`), `metal-profile-report`, `enginetailor-profiling`; KernelWiki pages
`wiki/metal-memory-threadgroups` (threadgroup sync / ownership across queues) and `wiki/metal-profiling`
; recipe ids in the contract: none (`recipe_ids: []`).

## 6. Instrumentation check + variants (VERDICT docstrings)

- `H3_DIAG_SERIAL_VAE` knob — `VERDICT: WORKS`. `overlap=1` on 16/16 ON runs, `overlap=0` on 12/12
  SERIAL runs; the serialized arm's `video VAE encoder` wall is inline and *before* the vision loop,
  as `8b91ba56` did.
- Instrumented binary vs the capture — `VERDICT: EXACT`. All 28 runs byte-exact, so the hashing added
  no numerical change (it reads the same bytes the model already produced).
- Overlap ON arm — `VERDICT: STOP` (no failure to analyse; rate bounded ≤17.1%/run).
- Overlap SERIAL arm — `VERDICT: STOP` (12/12 exact; used only as the control).

## 7. Boundaries, fidelity and environment notes

- `git status --porcelain -- enginetailor/` is empty at handoff: the diagnostic patch lives only in
  `runs/determinism-s4-a/diag-stage-hashes.patch` and is reverted in the tree. `vendor/h3c` was restored
  after the last run; nothing under `enginetailor/` is committed or modified.
- The instrumentation prints only `h3 diag: hash …` / `h3 diag: overlap …`; `runner.suspicious_stderr`
  is empty for all 28 runs and no `h3 profile:` line was added.
- TASK §2 says to evict "$ENGINETAILOR_MODEL_DIR/MiniMax-H3/FL2VA/…" while the runner uses
  `contracts.MODEL_DIR` (default `~/ApxInf-Model/MiniMax-H3`); the export given to the worker
  (`ENGINETAILOR_MODEL_DIR=/Users/infini-studio/ApxInf-Model`) is the *parent* of that. I prepared and
  ran against `/Users/infini-studio/ApxInf-Model/MiniMax-H3`, i.e. `contracts.MODEL_DIR`, which is the
  judge's own path — recorded here as the resolved ambiguity.
- **Environment defect, pre-existing, not caused by this change:** `python -m enginetailor.smoke`
  cannot pass in this checkout. Its import walk reaches `enginetailor.headroom.__main__`, which runs
  `sys.exit(main())` at module scope (`enginetailor/headroom/__main__.py`, added in `ffa87f46`), so the
  gate dies with `error: report needs --trace, --xml or --gpu-xml` (exit 2) mid-scan, for any worker,
  patched or not. The lane gate `python -m enginetailor.models.minimax_h3.smoke` **PASSES**
  (`deviations=1`, the vendored D1) and was used as the structural check. Flagged for the manager;
  out of this task's change scope.
- Evidence artifacts: `runs/determinism-s4-a/summary.json` (per-run records),
  `runs/determinism-s4-a/analysis.json` (reference hashes, per-arm counts, Fisher p),
  `runs/determinism-s4-a/drive.py`, `runs/determinism-s4-a/analyze.py`,
  `runs/determinism-s4-a/diag-stage-hashes.patch`, `runs/determinism-s4-a/runs/<arm>-<n>/`
  (frames, `out.mp4`, `record.json`, `stderr.log` with the stage hashes).

TASK-DONE determinism-s4-a
