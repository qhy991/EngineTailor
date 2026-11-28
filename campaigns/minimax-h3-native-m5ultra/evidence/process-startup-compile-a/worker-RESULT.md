---
slug: process-startup-compile-a
verdict: STOP
gate: FAIL
default_on: true
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_generate_s
metric_before: 137.795
metric_after: 137.910
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: metal-shader-registration-history=NOT_APPLICABLE;dispatch-removal-pays-only-on-the-critical-path=HELD
direction_id: process-startup-compile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: A process-wide {library, pipelines} cache removes 5 of the 6 per-context Metal builds (2.4-2.8 s of wall each, attributed per context) and is byte-identical, but it does not move the judged metric - two independent fast trials land within 0.25% of R on every cell (trial 22 s1 +0.24%, s3 +0.16%, s4 -0.01%), so inc is +0.08% and never <= -0.5%.
direction_evidence: RESULT.md,runs/process-startup-compile-a/paired-ab.json,runs/process-startup-compile-a/runs/s2-B-1/record.json,runs/process-startup-compile-a/runs/tip-s1-B/record.json
direction_reopen_trigger: A protocol or target where the per-context pipeline build is on the judged critical path - an attribution pass inside the judged environment showing >= 0.3 s per h3_gpu_create in the judged runs (here the judged stage walls for R and for the cached candidate are identical to within 0.03 s), or a cold Metal pipeline cache in the judged protocol (no prior h3 process has compiled this source), or a shader library materially larger than 4333 lines / materially more than six contexts per process so one build clears the 1.5% cell bar.
summary: Process-wide {library, pipelines} cache is byte-exact and worth 4.9-6.8 s of local paired wall time but <= 0.2 s of judged suite; both fast trials SCREENED, never ADMITTED, so the pre-registered full trial was not requested.
---

# RESULT process-startup-compile-a — process-wide shader library and pipeline cache

- Exact candidate commit (branch tip): **`848e04164d247334f21308e81d3d456ec3c2e216`**
- Candidate build: `source_digest d606443ee65d508474326cb3122310523e923933263e9eda7377d2b3265457fb`,
  `binary_sha256 3f4282401bae4adddfa93dd0975ea0a566dc6fd97745aed582120936b5dab1c8`.
- **Evidence binding.** Judge trial 22 measured the parent commit `633c6234`
  (`source_digest bebc0f5d…`, `binary_sha256 663cb979…`), trial 21 the grandparent `c21e4c51`.
  `h3_gpu.m` — the whole of the change under test — is **byte-identical** between the tip and the
  tree trial 22 measured (`git diff 633c6234 --name-only` lists only `h3.c` and `h3_dit.c`). The tip
  differs from that tree only by deleting 30 lines of `H3_DIAG_CREATE`-gated timers that the judge's
  `pinned_env()` never enables, and the tip's own local runs (§3) confirm the deletion is inert: same
  frames, same PCM, same A/B delta. The two-trial `fast` budget is spent, so no further trial was
  requested; nothing below claims an admitted verdict.
- Reference R = judge ledger trial 20 (`text-encoder-buffers-a-full-1`, candidate `a5a3bf4e`), whose
  vendored tree equals this task's base `fa12c653` (lane smoke on the untouched base prints
  `source_digest=b0be1b59d943…`, the digest trial 20 recorded).
- Verdict: **STOP** — mechanism confirmed and exact; increment falsified on the judged metric.

## 1. Attribution (step 1 — diagnostic build, never submitted)

Instrumentation was compiled into a throwaway tree, commit `c21e4c51`, which **is not** the submitted
commit and was removed again (see §6). It is preserved in the branch history so the numbers below are
reproducible. `h3 diag:` lines (all behind `getenv("H3_DIAG_CREATE")`, so the judged path, which
clears every `H3_*`, never executes them) timed the library build, the 88-pipeline loop and the total
inside `h3_gpu_create`, the DiT-core sub-phases, and the `h3_dit_prefetch_join` wait.

**Per-context `h3_gpu_create`, s2-conflict (fl2va), pre-cache, one representative run (`s2-A-1`):**

| # | caller | enter (s from process start) | library | pipelines | total |
|---|---|---|---:|---:|---:|
| 1 | `h3_vision_encode_bf16` | 0.219 | 0.516 | 2.159 | 2.676 |
| 2 | `h3_video_vae_encode` | 0.218 | 0.516 | 2.159 | 2.676 |
| 3 | `h3_dit_core_start` | 0.218 | 0.516 | 2.159 | 2.676 |
| 4 | `text_encode_bf16_impl` | 4.087 | 0.000 | 0.000 | 0.000 |
| 5 | `h3_audio_vae_decode` | 32.541 | 0.416 | 2.063 | 2.479 |
| 6 | `h3_video_vae_decode` | 37.757 | 0.383 | 2.044 | 2.428 |

Six contexts, three concurrent at `t≈0.22`. Contexts 5 and 6 run **after** denoise and are serial, so
**4.9 s of the cell is one library and one 88-pipeline set being built again after the model is
already finished denoising**. Context 4 is the single reproducible free build (identical `0.000` in
both pre-cache s2 runs); contexts 1–3 and 5–6 always paid 2.4–2.8 s. Stage walls in the judged run
(trial 22, `s1-establish/candidate0`, 25.75 s total): DiT denoise 16.963 s (65.9%), video VAE
decoder 5.096 s (19.8%), DiT load 2.837 s (11.0%), Qwen text encoder 2.447 s (9.5%), audio VAE
decoder 0.335 s (1.3%). They overlap rather than sum — the DiT core runs on its own thread beside
the encoders — and contexts 5 and 6 are the audio/video VAE rows.

**DiT core sub-phases (`s2-A-1`):** `open 0.001, create 2.677, probe 2.679, schedule 2.717,
load 2.939, total 2.939`; `h3_dit_prefetch_join` wait **0.000**. The DiT core's build happens on its
own background thread and the main thread never waits for it, so pre-denoise the build was *already*
overlapped. That is why the pre-denoise half of the task's forecast (−0.3…−1.0 s) did not appear even
locally: the whole measurable lever is the two post-denoise VAE contexts.

## 2. Change

`h3_gpu.m` only: a process-wide `{library, pipelines, tensorOpsEnabled, tensorOpsMode}` record keyed
by `(device.registryID, FNV-1a of the shader source contents, wantsTensorOps)`, built once under a
`pthread_mutex_t`; every later `h3_gpu_create` waits for that build instead of compiling. Compile
options (`MTLMathModeSafe`, `H3_METAL_HAS_TENSOR` on M5), the TensorOps fallback, and the 88-name
pipeline list (verified identical to `HEAD`, same order) are unchanged. A TensorOps fallback is the
plain library, so it is keyed under the plain key too. Queues, command buffers, MPSGraph caches,
tensors and statistics stay per context; `h3_gpu_free` drops only this context's references.
`H3_GPU_NO_SHARED_LIBRARY=1` restores the per-context build (the A side of every pairing, and the
rollback switch).

No new concurrency: the change *removes* concurrent compilation, so the §0 determinism precondition
(8× `s4-water`) was not triggered, and there is no background warm-up thread.

## 3. Local paired A/B (step 3, same binary per pair, through `runner.py`)

All 11 local runs match the frozen capture exactly (every frame sha256 and the decoded PCM sha256);
raw records in `runs/process-startup-compile-a/paired-ab.json`.

| run | build | cell | env | real s | exact |
|---|---|---|---|---:|---|
| s1-A-1 | `a66ecc0c` | s1-establish | `H3_GPU_NO_SHARED_LIBRARY=1` | 38.77 | yes |
| s1-B-1 | `a66ecc0c` | s1-establish | shared | 32.02 | yes |
| s1-def-2 / s1-def-3 | `a66ecc0c` | s1-establish | none | 34.18 / 33.84 | yes |
| s1-unc-2 | `a66ecc0c` | s1-establish | pre-cache, no diag | 38.54 | yes |
| s2-A-1 | `a66ecc0c` | s2-conflict | pre-cache | 45.81 | yes |
| s2-B-1 | `a66ecc0c` | s2-conflict | shared | 40.61 | yes |
| s2-B-2 | `a66ecc0c` | s2-conflict | shared | 40.61 | yes |
| s2-A-2 | `a66ecc0c` | s2-conflict | pre-cache | 45.72 | yes |
| clean-s1-A | `663cb979` | s1-establish | pre-cache | 38.81 | yes |
| clean-s1-B | `663cb979` | s1-establish | shared | 33.88 | yes |
| tip-s1-A | `3f428240` | s1-establish | pre-cache | 38.85 | yes |
| tip-s1-B | `3f428240` | s1-establish | shared | 33.80 | yes |

A B B A on s2: **A 45.81, B 40.61, B 40.61, A 45.72** → −5.20 s and −5.11 s. s1: −6.75 s (−17.4%);
without the diag knob −4.4 s / −4.7 s; on the diagnostic-free build −4.93 s; on the submitted tip
−5.05 s. Removing the two timers changed nothing: the tip's frames digest and PCM sha256 equal the
frozen capture and the `a66ecc0c` build's, on both sides of the pair. Peak footprint
unchanged (10.22 GiB on both sides of every pair).

## 4. Judge trials (step 4)

Two `fast` trials were run; none reached `full`. Per §0 the `full` trial is pre-registered as
conditional on a fast trial whose fast cells are each ≥ 0.5% better than R's same cells — not met by
either — so it was not requested.

### Trial 22 — `process-startup-compile-a-fast-2`, `fast`, candidate `633c6234` (binding) → **SCREENED**

`prepare.status = prepared`, `all_exact = true`, peak 20.26 GB, swap +0.00 GB, wall 736.5 s.
Suite **137.91 s** vs paired baseline 185.35 s = **−25.60%**.

| cell | warm-up | cand pair-0 | base pair-0 | base pair-1 | cand pair-1 | cand median | base median | change | vs R cell | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s1-establish | 27.44 | 25.75 | 40.17 | 42.41 | 29.38 | 27.565 | 41.290 | −33.24% | 27.500 | **+0.236%** |
| s3-intervene | — | 33.51 | 49.63 | 50.38 | 34.70 | 34.105 | 50.005 | −31.80% | 34.050 | **+0.162%** |
| s4-water | — | 75.93 | 93.32 | 94.79 | 76.55 | 76.240 | 94.055 | −18.94% | 76.245 | **−0.007%** |

### Trial 21 — `process-startup-compile-a-fast-1`, `fast`, candidate `c21e4c51` → **SCREENED**

Same measurement on the diagnostic-instrumented tree (functionally identical: the `H3_DIAG_CREATE`
knob is cleared by the judge's pinned environment). `all_exact = true`, `prepare.status = prepared`,
peak 20.26 GB, wall 737.5 s, suite 138.09 s vs 185.23 s = −25.45%.

| cell | warm-up | cand pair-0 | base pair-0 | base pair-1 | cand pair-1 | cand median | base median | change | vs R cell | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s1-establish | 27.57 | 25.63 | 40.02 | 42.27 | 29.36 | 27.495 | 41.145 | −33.18% | 27.500 | −0.018% |
| s3-intervene | — | 33.56 | 49.00 | 51.03 | 35.12 | 34.340 | 50.015 | −31.34% | 34.050 | +0.852% |
| s4-water | — | 76.03 | 93.43 | 94.71 | 76.48 | 76.255 | 94.070 | −18.94% | 76.245 | +0.013% |

R's same cells (trial 19 `text-encoder-buffers-a-fast-1`, tree `a5a3bf4e`, which equals this task's
base): s1 25.62 / 29.38 → 27.50, s3 33.48 / 34.62 → 34.05, s4 75.99 / 76.50 → 76.245.

**Increment over R:** trial 22 fast suite 137.91 vs R 137.795 = **inc = +0.083%**; worst cell
+0.236%. Trial 21: inc = +0.21%, worst cell +0.85%. The rule is `inc ≤ −0.5%`, every cell
ratio ≤ +1.5% (no cell ever broke the cell bar), and the candidate full trial ADMITTED. `inc` is
positive in both trials, so the acceptance rule fails and no `full` trial was spent. Sample-level,
trial 22's candidate runs (25.75 / 29.38) sit between R's (25.62 / 29.38) — the two binaries are
indistinguishable at this tier.

### Why the local 4.9–6.8 s does not reach the judge

Judged stage walls are the same for R and for the cached candidate, same cell
`s1-establish/candidate0`:

| stage | R (trial 19) | candidate (trial 21) | candidate (trial 22) |
|---|---:|---:|---:|
| Qwen text encoder total | 2.204 s | 2.242 s | 2.447 s |
| H3 DiT load | 2.635 s | 2.699 s | 2.837 s |
| H3 DiT denoise | 17.039 s | 16.986 s | 16.963 s |
| audio VAE decoder total | 0.332 s | 0.336 s | 0.335 s |
| video VAE decoder total | 5.097 s | 5.091 s | 5.096 s |

Trial-by-trial these drift by a few hundredths to a few tenths of a second in both directions, so
they are not a signal; what matters is that the video VAE decoder window is ≈5.09 s in all three, so
R's window cannot contain a 2.4 s build while mine contains a cache hit: **in the judged environment
the five extra builds are already off the critical path.** The same binary runs 25.75 s under the
worktree gap is not the diag knob (s1 default with no `H3_*` set at all is 33.84–34.18 s; pre-cache
without diag 38.54 s, so the 4.7–4.9 s paired delta survives on the clean build too), and I could not
determine why the extra builds cost ~1.3–1.4 s each here and ~0.04 s each under the judge. The judge
is the acceptance authority, so this is recorded as an unexplained local-only cost, not a win.

## 5. Gate

`python -m enginetailor.models.minimax_h3.gate_judge` → **GATE FAIL**, for two independent reasons,
the first of which is infrastructure and affects every commit:

1. `ValueError: judge config … changed: sha256 1b87bdc6df05… != pinned 225505574e93…`. The pin
   `JUDGE_CONFIG_SHA256` at `gate_judge.py:34` is stale against the on-disk config (mtime
   2026-11-27 21:28 local, hash `1b87bdc6df05…`, which is what trials 20/21/22 all record). The same
   command on R (`a5a3bf4e`, which *does* hold an ADMITTED full verdict at trial 20) fails
   identically, so this is not a property of this candidate. `gate_judge.py` is an evaluator path and
   the judge config is protected, so neither was edited — escalated here for the manager.
2. Even with a correct pin there is no ADMITTED full-tier verdict for `633c6234`, by design (§4).

`python -m enginetailor.models.minimax_h3.smoke` → `SMOKE PASS … source_digest=d606443ee65d…` on the
submitted tip (and `b0be1b59d943…` on the untouched base); every frozen cell, anchor and pin is
intact. The repo-wide `python -m enginetailor.smoke` exits 2 in this lane's venv on
`ModuleNotFoundError: No module named 'torch'` for ~20 unrelated CUDA backends — pre-existing (the
same on the untouched base and on R), and this lane's judge does not import torch. Reported, not
repaired: the shared venv is immutable inside a worker.

## 6. Compliance note and skills/recipes/wiki

The first commit, `c21e4c51`, carried `h3 diag:` instrumentation, including in `h3_dit.c`, which is
**not** in `source_change_paths`; `worker_handoff` blocked it (`candidate changed paths outside
source_change_paths`). Two further commits removed the instrumentation — note that the first cleanup
attempt silently restored the instrumented file because `git checkout HEAD -- …` resolves against the
then-tip rather than the base; `worker_handoff` caught that too, and the final tip restores
`h3_dit.c` and `h3.c` from the base and keeps no diagnostic code at all. Both diagnostic builds
remain in the branch history, so §1's numbers stay reproducible from it.

- Skills read: `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md`,
  `skills/enginetailor-launch-graph/SKILL.md`, `skills/enginetailor-measurement-design/SKILL.md`.
  The rule that decided this verdict: a paired same-binary delta is a local observation, and only the
  registered judged metric can admit a win.
- Metal KernelWiki: `mwiki query 'newLibraryWithSource compile cost pipeline state cache share across
  queues' --limit 5` returns `mlx-kv-cache`, `mlx-cache-lifecycle`, `mlx-cache-persistence`,
  `mlx-regression-probes`, `mlx-cache-mask-alignment` — all MLX KV-cache persistence, none about
  Metal library/pipeline sharing. **No wiki page covers this symptom**; nothing was cited from it and
  no page contradicts the mechanism.
- `recipes/dispatch-removal-pays-only-on-the-critical-path` → **HELD.** Its rule is precisely what
  happened: a removal pays only by what it adds to the longest dependent chain, a real saving must be
  re-priced in the regime that is judged, and a real but sub-noise saving cannot pass on its own.
  The five removed builds are real and reproducible; on the judged chain they are worth 0.2 s.
- `recipes/metal-shader-registration-history` → **NOT_APPLICABLE.** That recipe is about resolving
  sampled counters to shader names with Metal launch history; this attribution used in-process wall
  timers in the vendored C and no capture was taken, so its mechanism was never exercised. Its
  cautionary half ("improves attribution, does not qualify an engine") did hold.

## 7. Verdict and what would reopen a STOP

**STOP.** The mechanism is confirmed and exact — five of six per-process builds are genuinely
removed, output is byte-identical to the frozen capture on all 11 local runs and all 10 judged runs,
peak memory is unchanged — but the judged metric does not move: inc = +0.08% (trial 22) and +0.21%
(trial 21), positive in both, with no cell ever clearing the −0.5% increment bar. The change must not
be admitted. The diff is preserved on the task branch for archival and is not recommended for merge;
were it merged it would be default-ON with `H3_GPU_NO_SHARED_LIBRARY=1` as its rollback.

Reopening evidence (any one):
1. A per-context `h3_gpu_create` cost ≥ 0.3 s *measured inside the judged protocol* on some cell
   (the judged stage walls here say the extra builds cost ≈0 there, but they cost ≈1.3 s each in this
   worktree, and I did not explain the difference), or the same measurement with a cold Metal
   pipeline cache (no prior h3 process has compiled this source).
2. A target whose shader source is materially larger than these 4333 lines, or a process creating
   materially more than six contexts, so a single build clears the 1.5% cell bar.
3. A judged regime where the app's own critical path is the library build rather than the DiT
   denoise — denoise is 66% of the `s1-establish` wall here.

TASK-DONE process-startup-compile-a
