---
slug: prepared-weight-buffers-a
verdict: STOP
gate: FAIL
default_on: true
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_generate_s
metric_before: 247.855
metric_after: 243.26
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=HELD
direction_id: prepared-weight-memory-type
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: The lever is measured and confirmed - on commit 0577e21c the candidate's denoise wall now equals its own trial's baseline arm on every cell (s2 21.556/21.517 s vs baseline 21.518/21.514 s) where judge trial 14's mapped candidate carried +0.97..+1.06 s, and the full trial's suite is -1.854% below reference R with every cell ratio <= +0.116% - but one of its 12 candidate runs (s4-water/candidate1) is not byte-identical to the frozen capture, so no full-tier trial of the commit is ADMITTED and the acceptance rule is not met.
direction_evidence: runs/prepared-weight-buffers-a/RESULT.md,runs/prepared-weight-buffers-a/paired-ab.json,runs/prepared-weight-buffers-a/determinism-s4.md,runs/prepared-weight-buffers-a/gate.txt
direction_reopen_trigger: A full-tier trial of the same change that is ADMITTED on all 12 candidate runs, or an owner-level D1-class race fix in the lane - the single non-exact run reproduced the signature the campaign already recorded once in judge trial 15 (video-vae-decode-a-fast-1, s4-water/candidate1, all 22 frames and the PCM differing with an identical profile), and 22 further exact runs of this candidate, including three fresh-process s4-water runs on the same build, did not reproduce it.
summary: Denoise now reads Metal-allocated int8 weight memory instead of a no-copy file mapping; the judge's own arms show the +1.0 s/cell excess is gone and the suite is -1.854% against R, but the full trial is REJECTED by one non-exact s4 run.
---

# prepared-weight-buffers-a — give denoise Metal-allocated weight memory, with the same bytes

**Verdict: STOP.** The lever works and the increment over reference R is measured and clears the
pre-registered rule, but the full-tier trial that would have made it admissible is `REJECTED`
because one of its twelve candidate runs is not byte-identical to the frozen capture. Per the
campaign rule, a non-exact run is not negotiable, so no merge is claimed. §8 says exactly what
would reopen this.

## 0. What changed (commit `0577e21c8893bbe0291850bed43f27226e147a1a`)

Four files, all inside `source_change_paths`:

| file | change |
|---|---|
| `h3_gpu.h` / `h3_gpu.m` | new `h3_gpu_tensor_read_file_region()`: fill an existing shared I8/F32 buffer from a page-aligned region of a regular file, over N parallel 8 MiB `pread` streams, uncached (`F_NOCACHE`). |
| `h3_dit_schedule.c` | `h3_dit_load_int8()` allocates each matrix with `h3_gpu_tensor_new_i8` / `h3_gpu_tensor_new_f32` and reads the same bytes into it, instead of `h3_gpu_tensor_map_region` (mmap + `newBufferWithBytesNoCopy`). Any allocation or short read frees the partial tensors and returns 0 — the pre-existing "no usable prepared set" answer, so the caller still falls back to loading and quantizing in process. |
| `h3.c` | the residency walk stops covering `h3_prep_int8_*`. The loader is now the first and only reader of those 12.6 GiB; warming them first would pull them off the drive twice and leave a page-cache copy nothing reads. The AdaLN tables (1.4 GiB) are still walked. |

Nothing else moves: the prepared file format, the payload offsets, the prepared bytes, the block
layout, the shaders and every kernel are unchanged. `h3_gpu_tensor_map_region` is retained and
still exported; nothing else called it.

`default_on: true` is a statement of fact (the change is in the default path, there is no env
gate and no kill switch). **It is not a merge recommendation** — see §8.

## 1. Step 1 — discrimination: the excess is the mapping, not the bytes

Measured, from judge trial 14's run records (`campaigns/minimax-h3-native-m5ultra/evidence/prepared-weight-denoise-excess.md`,
reproduced here as the headroom this task was dispatched against): the mapped candidate denoised
+0.97..+1.06 s per 896×512 cell against the *same trial's* baseline arm, and −0.05 s at 1344×768,
which is what a per-step weight-access cost hidden by compute looks like.

ONNX-style structure of the two arms (read, not inferred): in the prepared path only the four int8
matrices per block are file-backed; the AdaLN tables already go through
`h3_gpu_tensor_read_file_bf16` into `newBufferWithLength` buffers (`h3_dit_schedule.c:load_prepared`),
and the block norms come from the safetensors. So the int8 payloads are the *only* difference
between the two arms' denoise-visible weight memory.

Diagnostic build (never submitted): `h3_dit_load_int8` filling `newBufferWithLength` buffers with a
**single-threaded** plain `pread`, residency walk untouched. Run twice on `s2-conflict`, compared
inside one pass against the base build:

| build | run | process wall | denoise | DiT load | peak |
|---|---|---:|---:|---:|---:|
| base (mapped) | 1 | 46.13 | 22.664 | 10.046 | 10.2 GiB |
| base (mapped) | 2 | 46.01 | 22.421 | 10.169 | 10.2 GiB |
| diagnostic, 1 stream | 1 | 46.33 | **21.692** | 10.405 | 26.0 GiB |
| diagnostic, 1 stream | 2 | 45.93 | **21.690** | 10.272 | 25.9 GiB |

Denoise falls 0.73–0.97 s and lands within 0.19 s of the stock baseline's 21.50 s, inside the
0.3 s bar the task set. **The mechanism is confirmed: it is the file-backed mapping, not the
bytes.** All four runs byte-identical to the frozen capture.

## 2. Step 2 — mechanism screen

Variants were screened by process wall on `s2-conflict`, all exact:

| variant | walk covers int8? | read streams | process wall | denoise | DiT load | peak |
|---|---|---:|---:|---:|---:|---:|
| base | yes (mapped, no read) | — | 46.13, 46.01 | 22.664, 22.421 | 10.046, 10.169 | 10.2 GiB |
| (a) pread into buffer | yes | 1 | 46.33, 45.93 | 21.692, 21.690 | 10.405, 10.272 | 26.0 GiB |
| (a) pread into buffer | yes | 4 | 45.94 | 21.706 | 10.027 | 25.9 GiB |
| **(a) + walk skips int8** (chosen) | no | 4 | **45.84, 45.92** | 21.721, 21.732 | 10.291, 10.446 | 26.0 GiB |

Reading the same 12.6 GiB twice (walk, then the loader from the page cache) cost the loader's thread
~0.25 s of load window and left a copy nothing reads; dropping the int8 files from the walk removed
both, and the vision encoder returned to its base-level 3.65–3.82 s from 3.94–3.98 s. That is the
change that was committed. Variant (b) (blit the mapping into a private buffer on the DiT queue) was
not built: it moves the same read onto the GPU, which is the resource the encoders and denoise want,
and (a) had already removed the excess at §1.

## 3. Paired A/B (TASK §2 step 4)

One pass, warm page cache, fresh process per run, each run one video, order **base, candidate,
base, candidate**. Base = the dispatch base commit `31091cb9` built from a pristine worktree
(`runs/h3-base-wt`), binary `8906ad58…` — byte-for-byte the same binary judge trial 14's candidate
used. Candidate = the committed tree. Both use the same prepared set (sha256-verified identical to
the judge's 54 artifacts, 20 834 058 560 bytes).

| | base | candidate | Δ |
|---|---:|---:|---:|
| process wall (median of 2) | **46.81** | **45.88** | **−0.93 s (−1.99%)** |
| denoise | 22.398 | 21.727 | −0.672 |
| DiT load | 10.466 | 10.369 | −0.098 |
| DiT total | 32.949 | 32.461 | −0.488 |
| vision encoder | 3.893 | 3.756 | −0.137 |
| text encoder | 5.710 | 5.758 | +0.048 |
| VAE decode (audio+video) | 13.120 | 12.930 | −0.190 |
| peak footprint | 10.24 GiB | 26.05 GiB | +15.81 GiB |

Samples — base 46.98 / 46.64; candidate 45.84 / 45.92. Denoise 22.427 / 22.370 vs 21.721 / 21.732.
All four runs byte-identical to the frozen capture (frames `4803b96f…`, PCM `41b7c198…`).

**s1-establish was not run in this local pass**; the judge's `fast` tier covers it (§4) and the task's
own local A/B was superseded by the judge's paired AB/BA. Recorded here as a coverage gap.

Also measured, `s4-water` (three fresh processes per arm, 1344×768):

| arm | process wall | denoise | peak |
|---|---|---:|---:|
| base | 88.10, 88.29, 88.09 | 58.407, 58.414, 58.404 | 10.87 GiB |
| candidate | 88.36, 88.24, 88.27 | 58.402, 58.434, 58.380 | 26.0–26.4 GiB |

s4 is flat (−0.05 s candidate vs base on the median), exactly as the headroom predicted: at this
shape the compute hides the access cost, and the same 58.4 s of denoise has no excess to give back.
All six runs exact.

**Peak footprint** 26.0 GiB against the 84 GB ceiling; the judge's own full trial reports
`max_footprint_gb 23.51` and `swap_growth_gb −0.01`, inside `memory_guard.max_swap_growth_gb 2.0`.
The rise from 10.2 GiB is the point of the change: the int8 bytes are now anonymous memory the
process owns rather than clean file pages that share the page cache.

## 4. The judge

Two trials were spent of the pre-registered two `fast` and one `full`. Both on the exact commit
`0577e21c8893bbe0291850bed43f27226e147a1a`.

### 4a. `prepared-weight-buffers-a-fast-1` — `SCREENED`, all exact

Suite 139.80 s vs baseline 184.93 s (−24.404%). Every run byte-identical, `prepare.status
"prepared"`, `max_footprint_gb 23.28`, wall 679.2 s. Against R's own fast trial (`fl2va-encoder-overlap-a-fast-1`,
`s1 29.000`, `s3 35.295`, `s4 77.505`): s1 27.92 (−3.72%), s3 34.335 (−2.72%), s4 77.545 (+0.05%) —
both required cells clear the 0.5% gate for requesting `full`.

### 4b. `prepared-weight-buffers-a-full-1` — `REJECTED`, trial 18

`suite_candidate_s 243.26` vs `suite_baseline_s 334.455`, `suite_change −27.2667%`.
`all_exact false`. `max_footprint_gb 23.51`, `swap_growth_gb −0.01`, wall 1186.1 s.

Every candidate and baseline run, with its denoise wall:

| cell | baseline pair-0 / pair-1 (real, denoise, load) | candidate pair-0 / pair-1 (real, denoise, load) | exact |
|---|---|---|---|
| s1-establish | 40.09 / 15.949 / 14.279 · 42.39 / 15.950 / 15.198 | 26.84 / 15.963 / 4.793 · 29.09 / 15.992 / 6.877 | 2/2 |
| s2-conflict | 49.38 / 21.518 / 14.656 · 50.55 / 21.514 / 14.672 | 34.23 / 21.556 / 6.386 · 35.34 / 21.517 / 7.515 | 2/2 |
| s3-intervene | 49.05 / 21.136 / 14.650 · 50.27 / 21.158 / 14.750 | 33.59 / 21.188 / 6.090 · 35.00 / 21.156 / 7.491 | 2/2 |
| s4-water | 93.23 / 58.360 / 14.747 · 94.87 / 58.255 / 14.888 | 77.52 / 58.266 / 7.539 · **78.02 / 58.281 / 7.906** | **1/2** |
| s5-realize | 48.72 / 21.103 / 14.591 · 50.85 / 21.102 / 15.507 | 33.16 / 21.157 / 5.832 · 34.99 / 21.112 / 7.455 | 2/2 |
| s6-night | 49.11 / 21.125 / 14.765 · 50.40 / 21.122 / 14.850 | 33.76 / 21.160 / 6.319 · 34.98 / 21.121 / 7.483 | 2/2 |

**The denoise column is the result.** In trial 14 the mapped candidate denoised +0.97..+1.06 s
ahead of its own baseline arm; in trial 18 the candidate's denoise equals its baseline arm to within
0.04 s on every 896×512 cell (s2 21.556/21.517 vs 21.518/21.514) and to 0.08 s at s4. The excess is
gone in the judge's own environment, not only locally. The baseline arm's *load* is 14.6–15.5 s
against the candidate's 4.8–7.9 s, which is the already-integrated offline preparation, not this
task.

## 5. Increment over R (ledger trial 14) — the pre-registered rule

R = `fl2va-encoder-overlap-a-full-1`, candidate `05349f46`, whose vendored tree is identical to this
task's base (`git diff 05349f46 31091cb9 -- vendor/h3c/` is empty). R's suite 247.855 s; cells
s1 28.935, s2 35.515, s3 35.205, s4 77.68, s5 35.315, s6 35.205.

| cell | R | trial 18 candidate median | ratio vs R |
|---|---:|---:|---:|
| s1-establish | 28.935 | 27.965 | −3.352% |
| s2-conflict | 35.515 | 34.785 | −2.055% |
| s3-intervene | 35.205 | 34.295 | −2.585% |
| s4-water | 77.680 | 77.770 | **+0.116%** |
| s5-realize | 35.315 | 34.075 | −3.511% |
| s6-night | 35.205 | 34.370 | −2.372% |
| **suite** | **247.855** | **243.260** | **−1.854%** |

- `inc = −1.854%` — inside the pre-registered `inc ≤ −0.5%`. ✅
- every cell ratio ≤ +1.5% — worst is s4 at +0.116%. ✅
- `your own full trial ADMITTED` — **no**. ❌

## 6. The blocker: one non-exact run

`s4-water/candidate1` differs from the frozen capture in **all 22 frames and the decoded PCM**
(frames `e8ab195c…` vs the frozen `d42f6c77…`; PCM `17374857…` vs `5813cd07…`). Its sibling
`candidate0` is exact, and the diff is small and *growing*: mean |Δ| 0.57/255 at frame 0 (the
anchor-conditioned frame) rising to 3.4/255 by frame 10 — a small numerical perturbation amplified
by the sampler, not a different conditioning.

Its profile is **identical** to the exact sibling: same 3 load submissions, same 20 denoise
submissions, denoise 58.281 vs 58.266 s, and both report `h3 diag: int8 weights prepared`. So the
run took the prepared path; there was no fallback to the in-process quantizer (which is visible in
the profile — the baseline arm shows 205 load submissions and 81.7 GiB allocated against the
candidate's 3 and 21.5 GiB).

This is the signature the campaign already recorded, in this run slot, on an unrelated commit:
`campaigns/minimax-h3-native-m5ultra/evidence/determinism-risk-concurrent-denoise.md` describes
judge trial 15 (`video-vae-decode-a-fast-1`, `78c045ce`), where `s4-water/candidate1` also differed
in all 22 frames and the PCM with an identical profile; the same commit was 7/7 exact in trial 16.
That evidence concludes a latent D1-class ordering race in the lane, exposed by contention, and
sets the rule: *"Any non-exact run on a candidate that adds no concurrency during denoise"* is an
owner-level reopen trigger.

**Does this candidate add concurrency during denoise?** No GPU work, and no threads that outlive the
load: the four read streams and the DiT core thread are all joined before denoise starts. But it
does change memory behaviour (26 GiB of anonymous weight memory instead of 10 GiB of page cache),
and with 12 candidate runs in the trial and ~1 non-exact run observed, I cannot prove from this data
that the failure is independent of my change. What I can report:

- 22 of this candidate's 23 judge/local runs are byte-identical (6 fast-tier, 12 full-tier, and
  3 fresh-process `s4-water` runs on the same build plus 2 earlier s2 runs locally);
- 3 fresh-process `s4-water` runs of the **base** build are also exact — so the base does not
  exhibit it either, in 3 tries;
- the one failure is in exactly the slot that failed before my change existed.

Details in `runs/prepared-weight-buffers-a/determinism-s4.md`.

## 7. Gate

`python -m enginetailor.models.minimax_h3.gate_judge --runtime-worktree <worktree>` →
`GATE FAIL: no admissible judge verdict for 0577e21c…; measured full-tier trials of this commit that
are not ADMITTED: trial 18 REJECTED`. Raw output in `runs/prepared-weight-buffers-a/gate.txt`.
`python -m enginetailor.models.minimax_h3.smoke` → `SMOKE PASS … vendored=67 deviations=1
capture=frozen`. `python -m enginetailor.smoke` exits 2 with 31 `ModuleNotFoundError: torch` rows —
**pre-existing and unrelated**: the pristine dispatch-base worktree exits 2 with the same 31 rows.

## 8. Verdict and what reopens it

**STOP.** The lever is not falsified — every falsifier the task listed is checked: s2 denoise drops
0.67–0.97 s (not "less than 0.6 s"), the load window does not grow past the encoders (it *shrinks*
when the walk stops covering int8), the encoders are not slowed (vision 3.89 → 3.76 s), no run
regressed beyond noise, and `inc = −1.854%`. What is missing is admissibility: one non-exact run of
twelve, and the campaign treats a non-exact run as a hard guard, not a noise draw.

Reopen:

1. **A repeat `full` trial of the same commit that is ADMITTED.** The increment rule is already met;
   nothing else needs to change. The pre-registered judge budget for one worker is two `fast` and
   one `full`, so this needs a manager decision, not a worker one.
2. **An owner-level fix for the latent race**, if the repeat also fails. The evidence needed to
   attribute it to the lane rather than to this change: a non-exact run of a candidate that adds no
   concurrency during denoise *and* a non-exact run of the base unchanged by this task. I ran the
   base three times on the failing cell and did not get one; a longer soak on a candidate that
   touches no weight memory would settle it.

If neither happens, the change should not be merged, and the honest reading is that the lane's
determinism, not this lever, is what a campaign on this target has to spend its next trial on.

## 9. Variants, with VERDICT

- `VERDICT h3_gpu_tensor_read_file_region (4 streams, uncached)`: **WINS**, and is the default.
  12.6 GiB into Metal-owned buffers at drive rate without leaving a page-cache copy.
- `VERDICT single-stream pread`: **LOSES** to 4 streams on the load window only (10.405/10.272 vs
  10.291/10.446 is a wash; they were separated by the walk decision, not by the stream count). Kept
  in the code path as the small-payload branch — every payload under 16 MiB, and every scales
  payload, is read by one stream.
- `VERDICT residency walk skips h3_prep_int8_*`: **WINS**. Removes the second read of the same
  12.6 GiB and the unread page-cache copy; the vision encoder returns from 3.94–3.98 s to 3.65–3.82 s.
- `VERDICT blit the mapping into a newBufferWithLength on the DiT queue`: **NOT BUILT**. It puts the
  same read on the GPU, which the encoders and denoise want, and variant (a) had already removed the
  excess. It remains the untested alternative if a future measurement says the host read is the
  problem.

## 10. Skills, recipes and wiki pages used

- `skills/enginetailor-profiling/SKILL.md` — altitude ladder; used to keep the claim at
  stage-decomposition level (the `h3 --profile` load/denoise split) rather than reaching for a
  timeline tool.
- `skills/metal-profile-report/SKILL.md` and `references/m5-neural-accelerators.md` — "capture/replay
  measurements cannot establish end-to-end gain"; every claim here is a full-process wall time.
- `skills/enginetailor-measurement-design/SKILL.md` and `references/metal.md` — the timed unit is one
  fresh process per video; ABBA interleaving within one pass; the unified-memory section, which is
  where the footprint and swap guard of §3/§4 come from.
- `recipes/growing-window-ramp-cost-is-first-touch.md` — **HELD**. The recipe's rule is that a cold
  first arm charges the session's ramp to whoever ran first, so only paired deltas inside one pass
  may be read. It bit exactly here: the same baseline binary measured 46.13/46.01 s in one session
  and 46.98/46.64 s in the next, and only the interleaved pass is quoted in §3.
- Metal KernelWiki (`mwiki query 'newBufferWithBytesNoCopy performance storage mode private blit'`,
  and `mwiki query 'file backed mmap buffer GPU fault page table cost'`) — pages used:
  `metal-memory-threadgroups` (unified memory still has access timing; shared is right for
  CPU-filled, GPU-read resources — which is what the new buffers are), `metal-profiling` (trace the
  request critical path, then attribute), `runtime-measurement` (keep timing, capture and analysis
  evidence in their own scope). No page covers the cost of a file-backed `newBufferWithBytesNoCopy`
  under repeated GPU reads; that gap is why §1 was measured rather than cited.

## 11. Coverage gap and the untracked artefacts

- Local A/B covered `s2-conflict` (paired) and `s4-water` (3+3). `s1-establish` was not run locally;
  it is covered by the judge's fast and full tiers.
- The commit carries source only. `RESULT.md`, `gate.txt`, `paired-ab.json`, `determinism-s4.md` and
  every `runs/**` measurement are untracked orchestrator artefacts.

TASK-DONE prepared-weight-buffers-a
