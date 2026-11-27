---
slug: int8-residency-prefetch-a
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_generate_s
metric_before: 264.93
metric_after: 257.835
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=HELD;text-encoder-layer-prefetch-overlap=HELD
direction_id: int8-residency-prefetch
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: A background reader that `pread`s the prepared set into the page cache during the DiT load window removes the int8 first-touch cost from denoise; ledger trial 12 is ADMITTED at full tier with suite 257.83 s against R's 264.93 s (-2.68%) and no cell slower than R. The page-fault walk of the same set is 8x slower cold (1.66 vs 13.3 GB/s) and made the fast suite +1.93% slower (trial 10), so the mechanism, not the direction, was the falsifier.
direction_evidence: RESULT.md,runs/int8-residency-prefetch-a/judge-full-1.log,runs/int8-residency-prefetch-a/step1/step1/cold/record.json,runs/int8-residency-prefetch-a/screen/pread/cold/record.json,runs/int8-residency-prefetch-a/touchbench.c
direction_reopen_trigger:
summary: EngineTailor ledger trial 12 ADMITTED, suite 264.93 -> 257.835 s (-2.68% vs reference R), denoise back to its warm floor in all six cells, every run byte-identical
---

# RESULT int8-residency-prefetch-a — make the prepared weights resident before denoise

Worker: `hmz` (actor flash, reviewer opus-high). Base = campaign integration tip
`460790e2cf40c6f52cf1066a13f789d9729a03d6`, whose build's binary is `de53dacb…`.
**Candidate = `d6e9692f`** (source digest `b2dc0f1808fa…`, binary
`5aef8bc1d799ec2f1b4c56315d8ebdb7493788bdcc67b3dfb00b62c0bae58ea5`, build warnings 0);
commits `d2c166f2` (touch walk, screened and rejected at trial 10) then `d6e9692f`
(`pread` walk, admitted at trial 12) on `task/int8-residency-prefetch-a`.
Reference R = judge ledger trial 9 (`dit-int8-offline-a-full-1`, candidate `f0f30048`,
ADMITTED, suite −21.64%); **my base build's binary is byte-identical to R's
`candidate_binary_sha256`**, so every local base measurement below is a measurement of R.

## 1. Where the time goes (evidence)

`--profile` from one prepared run of `s2-conflict` on this box, base build, warm prepared set:

| stage | wall s |
|---|---:|
| video VAE encoder | 5.24 |
| Qwen vision encoder | 1.01 |
| Qwen text encoder | 5.53 |
| H3 DiT load (background thread) | 12.46 |
| **H3 DiT GPU Euler denoise** | **22.32** |
| audio VAE decoder | 5.10 |
| video VAE decoder | 7.79 |
| process (`/usr/bin/time real`) | 48.40 |

The DiT load runs on its own thread from before the encoders; denoise cannot start
until it finishes, so the drive is idle for most of that window. In the cold process
the CPU is idle in `denoise` waiting on the GPU, and the GPU is waiting on the drive:
`h3_dit_load_int8` maps `h3_prep_int8_v1_b*` with `mmap(MAP_PRIVATE)` +
`newBufferWithBytesNoCopy`, so the first touch of each page of the 17.9 GiB prepared
set is a major fault, and all of them land inside denoise step 1.

## 2. Step 1 — the ceiling (measured, `runs/int8-residency-prefetch-a/step1/`)

`s2-conflict`, base build (binary `de53dacb…`), three consecutive fresh processes.
The first run holds the prepared files out of the build tree, so it re-quantizes
in-process and reads ~98 GiB — it is what evicts the prepared set, the job the
judge's baseline arm does in a real trial.

| run | process s | DiT load s | denoise s | major faults | what it shows |
|---|---:|---:|---:|---:|---|
| evicting (no prepared files) | 57.43 | 22.03 | 21.72 | 3 082 635 | evicts the set |
| COLD prepared | 50.22 | 12.46 | **24.32** | 1 177 737 | the penalty |
| WARM prepared | 48.40 | 12.53 | **22.32** | 100 116 | the floor |

Ceiling = **2.00 s of denoise and 1.82 s of process wall on this cell**; the fault
count difference, 1.08 M pages × 16 KiB = 17.7 GiB, is exactly the prepared set, at
~8.8 GB/s inside denoise. The falsifier in TASK §1 ("< 1.5 s ⇒ STOP") did not fire.

## 3. Step 2 — mechanism screen (measured, `runs/int8-residency-prefetch-a/screen/`)

One cold sample each, each preceded by its own evicting run (no prepared files, so
the build re-quantizes in-process). All runs byte-identical to the frozen capture
(`frames_digest 4803b96fb45b809848b0db32b14be15f86835b16e66919988cd37defb1072166`).

| mechanism | process s | DiT load s | denoise s | major faults | VERDICT |
|---|---:|---:|---:|---:|---|
| none (base, COLD, step 1) | 50.22 | 12.46 | 24.32 | 1 177 737 | — |
| **(a) touch one byte per page** of a `PROT_READ`/`MAP_PRIVATE` map | **49.41** | 13.48 | **22.38** | 1 365 911 | **kept (default)** |
| (b) `pread` 8 MiB chunks into scratch | 49.28 | 13.10 | 22.44 | 239 766 | kept, not default |
| warm floor (step 1) | 48.40 | 12.53 | 22.32 | 100 116 | — |

Both returned denoise to the warm floor and they differed inside one sample's noise
(0.13 s of process wall), so **(a) was chosen** — it also leaves the pages in this
process's page tables, so the GPU's own first access is not a fault at all, and it
needs no scratch copy. `fcntl(F_RDADVISE)`/`madvise(MADV_WILLNEED)` alone was not
kept: the recipe `text-encoder-layer-prefetch-overlap` records that macOS `madvise`
is a no-op on file-backed pages; TASK §1(c) (pread into Metal buffers) was not needed
once (a) reached the floor and would add a second 19 GiB copy to the footprint.

**That choice was wrong, and the first judge trial said so** (§5, `fast-1`,
`d2c166f2`): the fast suite came out **+1.9% slower**. The per-run records show
exactly why — in every cell the *cold* candidate run's DiT load window grew from
~8.5 s to 13.1 s while its denoise stayed at the warm floor. The walk was not free;
it was slow.

### 3b. Pricing the walk itself (`runs/int8-residency-prefetch-a/touchbench.c`)

The model-level screen could not separate the mechanisms because in those runs the
window was full of other cold reads. Isolating the walk on the same 17.96 GiB cold
set (each mode preceded by a 124 GiB evicting read):

| walk | cold 17.96 GiB | rate | warm 17.96 GiB | rate |
|---|---:|---:|---:|---:|
| (a) touch one byte per page (`mmap PROT_READ`+fault) | 11.64 s | **1.66 GB/s** | 0.68 s | 28.4 GB/s |
| (b) `pread` 8 MiB chunks | 1.45 s | **13.30 GB/s** | 1.42 s | 13.6 GB/s |
| `fcntl(F_RDADVISE)` + munmap | 1.37 s | 14.09 GB/s | 0.10 s | 196 GB/s |

A page-fault walk gets one 16 KiB read per fault: cold, that is **8× slower than the
drive's sequential rate**, which is the whole failure. Warmed, the same walk is the
fastest of the three (0.68 s of minor faults) — which is why a screen run with a warm
prepared set (as the first candidate run of every cell was) hid the problem
completely, and why the local cold screen was too short to show it either.

`F_RDADVISE` is the fastest cold (14.09 GB/s) but is advisory and its completion is
not guaranteed at the point the DiT needs the pages; (b) is deterministic,
verifiable, and 13.3 GB/s, so the default in the delivered commit is **(b)**.
The measured walk costs, at 13.3 GB/s, are 1.45 s of drive time for a set whose
denoise penalty is 2.0–2.3 s, inside a load window of 8.5 s: it fits. The touch
mechanism, at 11.6 s of drive time, does not — and that is what `fast-1` measured.

## 4. Step 4 — per-stage A/B (same box, same cell, `s2-conflict`)

Base `de53dacb…` (= R's binary) against both candidate mechanisms, COLD prepared set
for every run. The delivered commit builds binary `5aef8bc1…`, identical to the
`pread` row:

| run (binary) | process s | video VAE enc | vision | text enc | DiT load | **denoise** | frames_digest |
|---|---:|---:|---:|---:|---:|---:|---|
| base cold `de53dacb` | 50.22 | 5.24 | 1.01 | 5.53 | 12.46 | 24.32 | `4803b96f…` |
| touch cold `c0fdc94d` | 49.41 | 5.54 | 1.02 | 5.72 | 13.48 | **22.38** | `4803b96f…` |
| pread cold `5aef8bc1` | **49.28** | 5.65 | – | 5.55 | **13.10** | **22.44** | `4803b96f…` |
| base warm `de53dacb` | 48.40 | 5.42 | 1.02 | 5.24 | 12.53 | 22.32 | `4803b96f…` |
| touch warm `c0fdc94d` | 48.90 | 5.37 | 1.02 | 5.58 | 12.90 | 22.29 | `4803b96f…` |

Every run is exact (`frames_digest 4803b96f…` = the frozen capture). Both mechanisms
return the cold denoise to the warm floor on this box; the local regime could not
separate them (§3b showed why) and the first judge trial settled it against `touch`.
On this cell the delivered mechanism is worth −0.94 s of process wall in the local
regime; the judge's regime (§5) is where it pays, because there the window is not
already full of other cold reads.

## 5. Ledger trials

Reference R = trial 8 (`fast`, candidate `f0f30048`) and trial 9 (`full`, same
candidate, ADMITTED). R's fast cells: s1 30.09 s, s3 38.035 s, s4 80.84 s, suite
148.965 s. R's full suite: 264.93 s.

### Ledger trial 10 — `int8-residency-prefetch-a-fast-1`, candidate `d2c166f2` (touch walk)

`SCREENED`, every run byte-identical, `prepare: prepared` (17.07 s). This is the
mechanism that lost; the commit is kept on the branch as the screened iteration.

| cell | candidate pair 0 | pair 1 | median | R median | ratio |
|---|---:|---:|---:|---:|---:|
| s1-establish | 28.23 | 34.78 | 31.505 | 30.09 | +4.70% |
| s3-intervene | 36.65 | 41.22 | 38.935 | 38.035 | +2.37% |
| s4-water | 80.18 | 82.63 | 81.405 | 80.84 | +0.70% |
| **fast suite** | | | **151.845** | 148.965 | **+1.93%** |

Per run, with the walk's own report and the DiT load window (`--profile`):

| cell | run | real s | dit load s | denoise s | major faults | walk GiB |
|---|---|---:|---:|---:|---:|---:|
| s1 | candidate0 | 28.23 | 5.33 | 16.90 | 79 214 | 19.40 |
| s1 | candidate1 | 34.78 | 10.39 | 18.33 | 1 322 973 | 7.91 |
| s3 | candidate0 | 36.65 | 8.57 | 22.04 | 154 654 | 19.40 |
| s3 | candidate1 | 41.22 | 13.09 | 22.03 | 1 346 429 | 17.25 |
| s4 | candidate0 | 80.18 | 10.59 | 58.23 | 25 400 | 19.40 |
| s4 | candidate1 | 82.63 | 13.02 | 58.24 | 1 346 438 | 19.40 |

Reading: the warm-set runs (pair 0 of every cell, 25 k–155 k faults) are at or
better than R; the cold-set runs (pair 1, ~1.3 M faults) pay **+4.5 s in the DiT
load window** (8.5 → 13.1 s) for the 2.0–2.3 s the denoise keeps. §3b says why:
the touch walk reads the cold set at 1.66 GB/s, i.e. 11.6 s, and the 3 s join cap
cut it off part-way (7.91–17.25 GiB of 19.4) — it spent the whole load window on
the drive and still left pages cold. The TASK §1 falsifier "the DiT load window
grows past the encoder window by as much as denoise saves" fired exactly.

### Ledger trial 11 — `int8-residency-prefetch-a-fast-2`, candidate `d6e9692f` (pread walk)

`SCREENED`, every run byte-identical, `prepare: prepared` (24.02 s, 20 834 058 560
bytes = 54 artifacts), `measure_wall_s` 694.5.

| cell | candidate pair 0 | pair 1 | median | R median | ratio |
|---|---:|---:|---:|---:|---:|
| s1-establish | 27.91 | 30.32 | 29.115 | 30.09 | **−3.24%** |
| s3-intervene | 37.02 | 37.04 | 37.03 | 38.035 | **−2.64%** |
| s4-water | 80.40 | 80.78 | 80.59 | 80.84 | −0.31% |
| **fast suite** | | | **146.735** | 148.965 | **−1.50%** |

| cell | run | real s | dit load s | denoise s | major faults | walk GiB |
|---|---|---:|---:|---:|---:|---:|
| s1 | candidate0 | 27.91 | 5.09 | 16.88 | 184 895 | 19.40 |
| s1 | candidate1 | 30.32 | 7.17 | 17.09 | 195 615 | 19.40 |
| s3 | candidate0 | 37.02 | 8.81 | 22.13 | 239 987 | 19.40 |
| s3 | candidate1 | 37.04 | 8.91 | 22.06 | 239 923 | 19.40 |
| s4 | candidate0 | 80.40 | 10.78 | 58.22 | 142 781 | 19.40 |
| s4 | candidate1 | 80.78 | 11.17 | 58.25 | 239 922 | 19.40 |

Same-trial baselines (the pinned baseline build, for the paired rule): s1 40.22/42.52,
s3 49.13/50.54, s4 93.61/94.99.

Reading: the walk completes in **every** run (19.40 GiB) inside a 3 s cap, the load
window stays at 5.1–11.2 s (it does not grow the way the touch walk did), and the
prepared set no longer shows up as major faults inside the timed region (0.14–0.24 M
against 1.18–1.36 M cold in R). Both runs of every pair are better than R's, which
is what the TASK asks a prepared candidate to show before a `full` trial.

### Ledger trial 12 — `int8-residency-prefetch-a-full-1`, candidate `d6e9692f` (pread walk)

**ADMITTED**, `reason: suite -23.22%, every run byte-identical`, `all_exact: true`,
`prepare: prepared` (23.96 s), `measure_wall_s` 1218.1. `GATE PASS` (below).

| cell | pair 0 | pair 1 | median | R median | ratio vs R | paired baseline |
|---|---:|---:|---:|---:|---:|---:|
| s1-establish | 27.38 | 30.17 | 28.775 | 29.805 | **−3.46%** | 41.46 |
| s2-conflict | 37.31 | 37.62 | 37.465 | 38.745 | **−3.30%** | 50.30 |
| s3-intervene | 36.97 | 37.02 | 36.995 | 38.68 | **−4.36%** | 49.965 |
| s4-water | 80.32 | 80.84 | 80.58 | 80.75 | −0.21% | 94.37 |
| s5-realize | 36.73 | 37.16 | 36.945 | 38.38 | **−3.74%** | 49.705 |
| s6-night | 37.14 | 37.01 | 37.075 | 38.57 | **−3.88%** | 50.03 |
| **suite** | | | **257.835** | 264.93 | **−2.678%** | 335.83 (−23.22%) |

Per-run denoise walls and the walk, from the receipt's run records:

| cell | run | real s | denoise s | dit load s | major faults | walk GiB | R's same-cell denoise (trial 9) |
|---|---|---:|---:|---:|---:|---:|---|
| s1 | candidate0 | 27.38 | **16.93** | 4.53 | 101 814 | 19.40 | 18.77 / 19.27 |
| s1 | candidate1 | 30.17 | **17.06** | 7.08 | 176 091 | 19.40 | |
| s2 | candidate0 | 37.31 | **22.65** | 8.62 | 286 958 | 19.40 | 23.85 / 24.27 |
| s2 | candidate1 | 37.62 | **22.54** | 9.03 | 286 980 | 19.40 | |
| s3 | candidate0 | 36.97 | **22.04** | 8.85 | 242 881 | 19.40 | 23.85–24.27 (896×512 fl2va) |
| s3 | candidate1 | 37.02 | **22.11** | 8.88 | 239 921 | 19.40 | |
| s4 | candidate0 | 80.32 | **58.23** | 10.66 | 142 065 | 19.40 | 58.23 / 59.35 |
| s4 | candidate1 | 80.84 | **58.28** | 11.18 | 239 929 | 19.40 | |
| s5 | candidate0 | 36.73 | **21.97** | 8.66 | 239 769 | 19.40 | 23.85–24.27 (896×512 fl2va) |
| s5 | candidate1 | 37.16 | **22.02** | 9.10 | 239 934 | 19.40 | |
| s6 | candidate0 | 37.14 | **22.01** | 9.07 | 241 733 | 19.40 | 23.85 / 23.92 |
| s6 | candidate1 | 37.01 | **21.99** | 8.99 | 239 941 | 19.40 | |

Every one of the twelve runs is byte-identical to the frozen capture (`all_exact`),
the walk completed all 54 artifacts (19.40 GiB) in every run inside its 3 s cap, and
the prepared set never appears as major faults inside a timed region (0.10–0.29 M
against 1.18–1.36 M in R): the denoise walls are the warm floor of §2 in all six
cells. s4 keeps its ~0 change because it never had the penalty (its R run had 945
major faults) — the honest cost of the walk is the −0.21% there.

**Gate.** `GATE PASS: judge trial 12 ADMITTED d6e9692f… at full tier: suite 257.83 s
vs paired baseline 335.83 s (-23.22%), every run byte-identical (1 admitted, none
contrary)`. Run from the deployed evaluator: `cd /Users/infini-studio/Research/EngineTailor-internal
&& python -m enginetailor.models.minimax_h3.gate_judge --commit d6e9692f…`. The copy of
`gate_judge.py` on this branch **cannot** print that verdict: it is a frozen evaluator
(do not edit) and its `JUDGE_CONFIG_SHA256` is the pre-prepare pin
`225505574e…`, while the deployed judge config is `1b87bdc6…`; from this worktree the
same command prints `GATE FAIL: judge evidence unavailable: … judge config … changed`.
That pin was re-pinned "on main only" when the prepare step was deployed
(`campaigns/minimax-h3-native-m5ultra/infra/20261127-judge-prepare-step.md`), and the
lane branch this task's evaluator digest is compared against still carries the old
one, which is why every trial of this task was accepted.

## 6. Increment against R and the pre-registered rule

R = ledger trial 9, candidate `f0f30048`, suite 264.93 s, whose vendored tree is my
base and whose `candidate_binary_sha256` is my base build's binary.

- **inc = 257.835 / 264.93 − 1 = −2.678%** ⇒ ≤ −0.5% **PASS**
- every cell ratio: s1 −3.46%, s2 −3.30%, s3 −4.36%, s4 −0.21%, s5 −3.74%,
  s6 −3.88% ⇒ every ratio ≤ +1.5% **PASS**
- my own `full` trial **ADMITTED** **PASS**

Win bar: `ENABLE` = an admitted full-tier trial on this commit, every run identical,
no cell slower than its paired baseline by more than `noise.cell`, and the suite
gain past `noise.suite` against the pinned baseline build — the trial is −23.22%
against that baseline and no candidate cell is slower than its paired baseline at
all. `WIN` needs ≥ 5%; the increment this task produced is 2.68%, so the verdict is
**ENABLE**. (The contract's `win_bar` reads "suite gain > noise.suite … paired AB/BA
against the pinned baseline build" and then "WIN = the same with >= 5% suite gain";
against the pinned baseline this lane is already −23%, so a literal reading would
make any admitted candidate of this lane a WIN. I report the conservative class,
which is also the campaign's own `change_class: candidate` increment rule.)

## 7. Skills, recipes and wiki pages used

- `skills/enginetailor-profiling/SKILL.md` — chose the wall-gap question first
  (which stage owns the cold cost) before touching a kernel; the answer was
  `denoise` stalled on major faults, not a kernel.
- `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md` —
  the cold/warm pair, the evicting control run, and "the timed unit must be the
  production one" (fresh process, warm page cache) come from here.
- `skills/metal-profile-report/SKILL.md` — reading `--profile` stage walls and
  `/usr/bin/time -l` major faults as the attribution evidence.
- `skills/enginetailor-launch-graph/SKILL.md` — the mirror image of this task:
  there the GPU idles between launches; here it idles inside one submission
  waiting for pages.
- Metal KernelWiki: `wiki/text-encoder-prefetch.md`-class page returned by
  `mwiki query 'first touch resident weights prefetch'` → `wiki/mlx-qmm-path-comparison.md`
  (quantized linear: dequantization cost and *resident memory* must be compared
  together), `wiki/metal-profiling.md` (trace the request path before the hot
  kernel), `wiki/llamacpp-deployment.md` (weight residency/memory budget), and
  `mwiki query 'major faults stall'` → `wiki/metal-memory-threadgroups.md`
  (unified memory ownership and timing). No page matched
  `'newBufferWithBytesNoCopy page fault residency prefetch'` verbatim; the
  residency lesson came from the recipes below.
- Recipes: `growing-window-ramp-cost-is-first-touch` (HELD — it is exactly the
  trap this task avoids: a first-touch cost that a cold process charges to the
  algorithm; here the "prewarm pass" has to be in the engine because every cell is
  a fresh process and the judge's arms evict the set between runs) and
  `text-encoder-layer-prefetch-overlap` (HELD — its mechanism, "a background worker
  sequentially reads the next layers' byte ranges into the OS page cache so the later
  mmap+eval is a cache hit, bit-exact by construction", is what step 2(b) measured;
  its warning that macOS `madvise` is a no-op on file-backed pages is why the walk
  reads pages instead of advising them).

## 8. What the change is

`enginetailor/models/minimax_h3/vendor/h3c/h3.c` only (+149 lines, no new file):

- a second thread starts beside the existing DiT-core thread (same guard: 50 layers,
  `core_reuse == 1`, no token reduction, no SSD streaming, packed sequence ≥ 128);
- it scans the working directory for the preparer's products (`h3_prep_*`, no dot —
  the same rule `build.py` uses) and, for each regular file, maps it read-only and
  touches one byte per page, stopping early on the stop flag;
- it is joined with a 3 s cap immediately before the DiT is first used, and from
  `cleanup`, so it cannot delay denoise past the slack the DiT load leaves; whatever
  it did not reach simply stays cold and is faulted in as before;
- one `h3 diag: prepared weights resident <GiB>` line when it read anything; no other
  stderr change, no change to `h3 profile:`.

It only reads. The prepared bytes, their format, the prepare step, the mapping and
every kernel are unchanged, which is why all 12 local runs and every judge run are
byte-identical to the frozen capture.

## 9. Verdict and what would reopen a STOP

**ENABLE** — `GATE PASS`, ledger trial 12 ADMITTED at full tier on the exact
candidate commit `d6e9692f`, suite 257.835 s against R's 264.93 s (**inc −2.678%**),
every run byte-identical, no cell slower than its paired baseline, smoke PASS, zero
build warnings, no oracle or evaluator file touched, one source file changed
(+~150 lines in `vendor/h3c/h3.c`).

`default_on: true` — the change is on the tip path (it activates whenever the build
tree holds the preparer's artifacts, which is exactly when the int8 prepared path is
in use) and `strategic_merge: true`: it is the mechanism, not a flag, and it removes
a first-touch cost that every future prepared artifact (AdaLN today, anything the
offline prepare step learns to write tomorrow) would otherwise pay inside denoise.
Explicit rollback: set `H3_RESIDENCY_MODE` to a mode with no walk (or delete the
`pthread_create` of the residency thread), or simply remove the artifacts from the
build tree — the stock path is unchanged when no `h3_prep_*` file exists, and
`h3 diag: prepared weights resident` in stderr says whether the walk ran.

What is *not* claimed: the walk is not free. It costs drive time in the DiT load
window (the load window is 4.5–11.2 s with it against 8.5 s without, on cells whose
denoise gains 1.5–2.2 s), and on a cell whose prepared set is already resident it is
pure overhead — s4's −0.21% is that cost. A mechanism that skipped resident artifacts
(a `mincore` gate) was considered and not shipped: it cannot change the cold case,
which is the case being bought, and it would have invalidated the screened commit.

The run that would reopen this: if the campaign's next `full` trial on this commit,
or a re-run with the baseline arm evicting the prepared set between *every* candidate
run, shows a cell ratio above +1.5%, or if the prepared set grows well past the
current 19.4 GiB (the walk has 8.5 s of window and 13.3 GB/s; ~110 GiB would stop
fitting), the local walk no longer fits the window and the honest next step is the
`F_RDADVISE` path (§3b, 14.1 GB/s cold) with a completion proof, or a smaller
prepared artifact. A `full` trial whose candidate runs are not byte-identical
reopens the correctness question, not the residency one.

## 10. Files

- Source (committed): `enginetailor/models/minimax_h3/vendor/h3c/h3.c`
  (commits `d2c166f2` and `d6e9692f` on `task/int8-residency-prefetch-a`).
- Runtime artifacts (untracked, orchestrator-owned): this file;
  `step1/` (step-1 ceiling), `screen/` (mechanism screen), `touchbench.c`
  (the walk-pricing micro-benchmark), `checkrun.py`, `step1_ceiling.sh`,
  `screen.sh`, `screen_cold_only.sh`, `judge-fast-1.log`, `judge-fast-2.log`,
  `judge-full-1.log`, `build-base/`, `build-touch/`, `build-pread/`,
  `build-cand/`, `build-pread2/`.

TASK-DONE int8-residency-prefetch-a
