---
slug: dit-adaln-offline-a
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: suite_generate_s
metric_before: 341.11
metric_after: 284.96
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: disk-cache-derived-read-only-tensors=HELD;affine-q4-dense-preparation-preserves-loader-cast=NOT_APPLICABLE;ane-program-cache-content-addressed-and-sealed=HELD
direction_id: dit-adaln-schedule-offline
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Prepare the AdaLN schedule tables once, offline, and load them in every process instead of reading 24.22 GiB of AdaLN weights; the pinned full-tier judge admitted the exact candidate commit at suite 284.96 s against its paired baseline 341.11 s (-16.46%, every run byte-identical), which is -9.56% below the reference trial 4 (-7.63%) with every cell ratio at or below -4.44%, no cell slower, and the prepared bytes proven equal to the in-process tables for all four condition combinations.
direction_evidence: RESULT.md,runs/dit-adaln-offline-a/evidence/ledger-trial7-full-1-receipt.json,runs/dit-adaln-offline-a/evidence/ledger-trial6-fast-1-receipt.json,runs/dit-adaln-offline-a/evidence/table-equality.txt,runs/dit-adaln-offline-a/evidence/prepared-sha256-local.txt,runs/dit-adaln-offline-a/ab/summary.json,runs/dit-adaln-offline-a/evidence/gate.txt
direction_reopen_trigger:
summary: AdaLN schedule tables prepared once by `h3 --enginetailor-prepare` and loaded from cwd by the runtime; judge trial 7 ADMITTED at -16.46% (WIN), all 26 runs byte-identical to the frozen capture, prepare 7.1-7.8 s and 1.55 GB, byte-deterministic.
---

# dit-adaln-offline-a — prepare the AdaLN schedule tables once

**Verdict: WIN.** The pinned full-tier judge admitted the exact candidate commit
`9b779bd16e63b785dc98d10a34f27d13b367f6ea` (ledger **trial 7**,
`dit-adaln-offline-a-full-1`): suite **284.96 s** against its paired baseline
**341.11 s** = **−16.46%**, every candidate run byte-identical to the frozen capture,
no cell slower. That clears the campaign WIN bar (≥ 5% suite gain) and the increment
rule against the reference **R = trial 4** (`75ca31cf`, −7.63%): **inc = −9.56%**
(≤ −0.5%), worst per-cell ratio **−4.44%** (≤ +1.5%).

- Candidate commit: **`9b779bd16e63b785dc98d10a34f27d13b367f6ea`** on `task/dit-adaln-offline-a`
- Base / dispatch tip: `1dd32770fa97b713535486cde4cb159e00f7caf2` (`.task-base`)
- Candidate source digest `f015cedbab091f0c43de2217b57e4fb30af6a589855b7869de1a8bb42ee5da7d`,
  candidate binary sha256 `279edb09f3b842a31219180280ea450f82b913b6fa5f029c2ebbe762f89a02f2`,
  compiler Apple clang 21.0.0 (clang-2100.4.1.1), 0 warnings from the lane build.
- Judge: trial 6 `fast` SCREENED, trial 7 `full` ADMITTED. Nothing else was requested
  (the pre-registered budget is two `fast` and one `full`; one of each was used).

## 1. Evidence — where the time was, and where it went

The lane's own `--profile` split is the right altitude here: `dit-load-prep-c` runs the
text-independent DiT core (map weights, int8 quantize, **AdaLN schedule precompute**) on
a background thread behind the encoders, so no timeline tool can divide the wall. This is
the four-mode-style in-process decomposition `skills/enginetailor-profiling` §4b
prescribes for a deliberately overlapped engine.

Local ABBA (`runs/dit-adaln-offline-a/ab/`), `H3 DiT phase=load` wall, medians of 2:

| cell | candidate (prepared) | base (= R, 75ca31cf) | delta |
|---|---:|---:|---:|
| s1-establish | 14.60 s | 22.28 s | **−7.68 s (−34.5%)** |
| s2-conflict | 15.72 s | 24.09 s | **−8.38 s (−34.8%)** |

`Qwen text encoder` is unchanged (8.10–8.28 s vs 8.23–8.28 s) and `video VAE encoder`
is unchanged (5.51 vs 5.54 s) — the win is entirely inside the DiT load window, which is
the window the headroom citation names. Of the removed ~8 s, ~5 s reaches the wall; the
rest was overlapped behind the encoders. That matches the cited precompute cost
(4.87–5.82 s per cell, `evidence/dit-load-prep-b/worker-RESULT.md` §1) and the cited
DiT weight census (`adaln_proj.linear.weight` = 24.22 of 61.73 GiB, consumed only by
`h3_dit_schedule_precompute`).

No new kernel was written and no kernel was changed: the lever is data movement. There is
no "top kernel" to name — the removed work is a global-memory load of 24.22 GiB per
process plus one M≤41 × K=2688 × N=96768 BF16 projection per block that is now performed
once per artifact rather than once per process.

## 2. Hypothesis and lever

**Hypothesis.** The per-step AdaLN modulation tables are a pure function of
(transformer checkpoint, committed sources, `steps`, `visual_condition`,
`audio_condition`). Reading 24.22 GiB of `adaln_proj` weights in every fresh process to
rebuild ~0.4 GB of tables per flag combination is avoidable, and paying it once per
artifact is byte-identical. Falsifiers stated at dispatch: any run not exact,
`prepare.status != prepared`, local A/B < 2 s per cell, or `inc > −0.5%`. **None fired.**

**Lever.** Two halves, one mechanism:
1. `h3 --enginetailor-prepare -d MODEL_DIR` computes the four combinations with the
   **same** precompute internals and writes one file per combination into its cwd.
2. `h3_dit_schedule_precompute` opens the matching file in its cwd; when every header
   field and the checkpoint fingerprint agree it fills the tensors from the file and
   recomputes only the row maps (which come from the sigmas), skipping the weight reads.
   Otherwise it computes exactly as before and is byte-identical to the previous binary.

**Why byte-identical by construction.** A table row is `time_rows` BF16 values produced
by one `h3_gpu_linear_bf16` call with the runtime's own `time_rows`, its own
`time_embeddings` output, and its own weight. The prepare calls that kernel once per
combination with that combination's exact M (39/40/40/41 at steps = 20 — *not* batched
into one bigger M, which the task forbids precisely because the kernel is chosen by
shape). The row maps are never stored; they are recomputed from the sigmas in every
process, so they cannot drift.

## 3. File format and fingerprint

Names: `h3_prep_adaln_s<steps>_v<vc>a<ac>` in the process cwd (the run's build tree).
Written to `…_part` (also `h3_prep_*`, no dot) and renamed atomically at the end; no
other file is created and no existing file is touched.

80-byte header, little-endian, zero-padded then field-filled so every byte is
deterministic:

| offset | field |
|---:|---|
| 0 | magic `"H3ADALN1"` (8 bytes) |
| 8 | `version` = 1 |
| 12 | `steps` |
| 16 | `visual_condition` (0/1) |
| 20 | `audio_condition` (0/1) |
| 24 | `time_rows` |
| 28 | `block_output` = 96768 |
| 32 | `final_output` = 10752 |
| 36 | `blocks` = 50 |
| 40 | `fingerprint[32]` |
| 72 | `header_bytes` = 80 |
| 76 | `reserved` = 0 |

Payload: `blocks.0 … blocks.49`, each `time_rows × 96768` BF16, then the final table
`time_rows × 10752` BF16 — raw BF16, the same layout the GPU tensor holds.

At steps = 20 the four files measure exactly:

| file | time_rows | bytes |
|---|---:|---:|
| `h3_prep_adaln_s20_v0a0` | 39 | 378 233 936 |
| `h3_prep_adaln_s20_v0a1` | 40 | 387 932 240 |
| `h3_prep_adaln_s20_v1a0` | 40 | 387 932 240 |
| `h3_prep_adaln_s20_v1a1` | 41 | 397 630 544 |
| **total** | | **1 551 728 960 (1.55 GB)** |

**Fingerprint inputs** (sha256, exactly the five the task names, no full-weight read):
the transformer's `config.json` bytes; every safetensors shard's JSON header region
(`8 + header_size` bytes from offset 0, in the store's sorted-path order); the
`time_embedder.proj_out.bias` payload (2688-dim, F32); the
`blocks.0.adaln_proj.linear.bias` payload (96768-dim, BF16). The loader compares the
fingerprint, the magic, the version, `steps`, both flags, `time_rows`, `block_output`,
`final_output`, `blocks`, `header_bytes` **and** the file size before it uses a byte;
any mismatch falls back to computing. The weight store gained a directory accessor and a
shard-header accessor (`h3_weights.c/.h`) so the fingerprint can name the checkpoint it
was opened from.

## 4. Determinism and table equality

Full detail in `runs/dit-adaln-offline-a/evidence/table-equality.txt`.

- **Determinism.** In the candidate build tree, with the four files deleted between
  runs: run 1 `real 7.75 s`, run 2 `real 7.06 s`, **identical sha256 for all four
  files** (`evidence/prepared-sha256-local.txt`). The judge independently reproduced
  them: its trial-7 receipt lists exactly
  `c2d1119f…`/`227f0a5a…`/`5894408d…`/`1cafb3b4…`, identical to my local run, from its
  own frozen checkout.
- **Table equality.** An uncommitted diagnostic build (scratch copy of the candidate
  tree in `/tmp`, plus a `dump_adaln.c` linked against its `libh3.a`) called the
  **unchanged** `h3_dit_schedule_precompute` once per combination with cwd free of
  `h3_prep_*`, then read every block table and the final table back with
  `h3_gpu_tensor_read_bf16` and flattened them. Each payload compared with
  `tail -c +81 <prepared file> | cmp - <dump>`: **4/4 IDENTICAL** — the prepared bytes
  are the bytes this kernel produces in process.
- **End-to-end.** Same build, `s1-establish`, files moved aside vs present:
  51.41 s / 44.81 s, both `frames_digest = 106735d50d80d762`,
  both `audio_pcm_f32le_sha256 = 9f6258e013601ab6`, and `gate.judge_cell` against
  `testdata/h3-baseline-capture.json` returns `exact=True`, 22/22 frames,
  `audio_equal=True`, `problems=[]` on both arms.

## 5. Per-stage A/B (plan step 5) — ABBA, `s1-establish` and `s2-conflict`

Arms: candidate build with the four files present (produced by running
`--enginetailor-prepare` in that tree, the way the judge does) and the base build
unchanged. Order `cand, base, base, cand`. Every run exact against the frozen capture,
no suspicious stderr, peak footprint 19.2–21.8 GB.

| cell | cand0 | base1 | base2 | cand3 | cand median | base median | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| s1-establish | 45.63 | 53.61 | 51.77 | 43.70 | 44.67 | 52.69 | **−15.23%** |
| s2-conflict | 53.87 | 59.81 | 59.95 | 49.06 | 51.47 | 59.88 | **−14.05%** |
| two-cell sum | | | | | 96.13 | 112.57 | **−14.60%** |

This local A/B is candidate **vs R** (my base `1dd32770` carries `dit-load-prep-c` and
has the same vendor digest `e4d45f85…` as `75ca31cf`), i.e. it is already an increment
measurement, and it under-called the judge's trial 7 (−9.56% inc measured).

## 6. Judge ledger

Both trials are full$^1$/fast trials of the exact candidate commit, judged by the pinned
service against the pinned baseline `9fd52a1e`. Raw rows and receipts:
`evidence/ledger-rows.jsonl`, `evidence/ledger-trial6-fast-1-receipt.json`,
`evidence/ledger-trial7-full-1-receipt.json`.

$^1$ trial 6 is the `fast` tier (s1 + s3 + s4).

| | trial 6 `fast` | trial 7 `full` |
|---|---|---|
| status / verdict | measured / **SCREENED** | measured / **ADMITTED** |
| suite | 158.845 s vs 188.435 s = −15.70% | **284.960 s vs 341.110 s = −16.46%** |
| all runs exact | true | true |
| `prepare.status` | prepared | prepared |
| prepare wall / repeat | 7.821 s / 3.492 s | 7.132 s / 3.611 s |
| prepare bytes | 1 551 728 960 | 1 551 728 960 |
| trial wall | 747.0 s | 1304.9 s (measure 1290.6 s) |
| swap growth / max footprint | −0.01 GB / 21.79 GB | −0.03 GB / 20.37 GB |

**Trial 7 per-cell (candidate vs paired baseline):**

| cell | candidate median | baseline median | change |
|---|---:|---:|---:|
| s1-establish | 34.690 | 42.830 | −19.01% |
| s2-conflict | 41.515 | 51.330 | −19.12% |
| s3-intervene | 41.380 | 51.055 | −18.95% |
| s4-water | 84.700 | 94.950 | −10.80% |
| s5-realize | 41.270 | 50.435 | −18.17% |
| s6-night | 41.405 | 50.510 | −18.03% |

**`baseline_vs_reference`** (each baseline median against the pinned A/A reference
medians of trial 1) — this is the check that the candidate's 1.55 GB of artifacts and its
24 GiB prepare read do *not* tax the baseline arm:

| cell | s1 | s2 | s3 | s4 | s5 | s6 |
|---|---:|---:|---:|---:|---:|---:|
| baseline vs reference | −1.05% | −0.56% | −0.24% | −0.75% | −1.42% | −1.18% |

Every cell's baseline arm was **faster** than its trial-1 reference, so the win is not
page-cache pressure pushed onto the baseline. Trial 6 agrees: −0.46% / −1.17% / −0.94%.

**Order effect** (task §0; the judge's order is pair 0 = candidate-then-baseline, pair 1
= baseline-then-candidate, so pair 0's candidate follows a candidate run):

| cell | cand after cand (p0) | cand after base (p1) | baseline (both) |
|---|---:|---:|---:|
| s1-establish | 34.83 | 34.55 | 42.74 / 42.92 |
| s2-conflict | 41.22 | 41.81 | 51.26 / 51.40 |
| s3-intervene | 42.37 | 40.39 | 50.98 / 51.13 |
| s4-water | 85.10 | 84.30 | 94.85 / 95.05 |
| s5-realize | 42.01 | 40.53 | 50.40 / 50.47 |
| s6-night | 42.12 | 40.69 | 50.54 / 50.48 |

Unlike `dit-load-prep-b`/`-c`, the order effect is now small: suite from pair-0 candidates
**287.65 s** (−15.6%) and from pair-1 candidates **282.27 s** (−17.1%), against R's
325.81 s / 303.33 s. The likely reason is the one the task forecast: the process no
longer reads 24 GiB of AdaLN weights, so which pages survive from the predecessor matters
much less. Both pairings are far beyond the noise bar, so the production-relevant
(after-a-candidate) number is the admitted one and no caveat is needed.

## 7. Increment against the reference R = trial 4 (`75ca31cf`)

`inc = (1 + suite_change_candidate) / (1 + suite_change_R) − 1`
= (1 − 0.1646097) / (1 − 0.0762748) − 1 = **−9.5629%** ≤ −0.5% ✓

| cell | R (trial 4) | candidate (trial 7) | ratio candidate/R − 1 |
|---|---:|---:|---:|
| s1-establish | −1.6441% | −19.0054% | **−17.65%** |
| s2-conflict | −10.8952% | −19.1214% | **−9.23%** |
| s3-intervene | −9.0444% | −18.9502% | **−10.89%** |
| s4-water | −6.6488% | −10.7952% | **−4.44%** |
| s5-realize | −8.6485% | −18.1719% | **−10.43%** |
| s6-night | −8.7949% | −18.0261% | **−10.12%** |

Every ratio ≤ −4.44% ≤ +1.5% ✓ and the candidate's own full trial is ADMITTED ✓, so the
registered integration rule is met.

## 8. Gate

`runs/dit-adaln-offline-a/evidence/gate.txt` has the raw output.

```
$ cd /Users/infini-studio/Research/EngineTailor-internal
$ python -m enginetailor.models.minimax_h3.gate_judge --commit 9b779bd1…
GATE PASS: judge trial 7 ADMITTED 9b779bd16e63b785dc98d10a34f27d13b367f6ea at full tier:
suite 284.96 s vs paired baseline 341.11 s (-16.46%), every run byte-identical
(1 admitted, none contrary)                                                     exit 0
```

Its `--negative-control` convicts all six perturbed copies of the evidence
(unknown commit, flipped verdicts, changed evaluator digest, missing receipt,
contradicting trial, one inexact run) → `CONTROL PASS`.

**Pre-existing defect to hand to the manager (not this candidate).** Running the
contract's canonical argv from the *candidate worktree* prints
`GATE FAIL: judge evidence unavailable: ValueError: judge config … changed: sha256
1b87bdc6… != pinned 22550557…`. The campaign integration tip `1dd32770` (and the lane
branch `2ce37ea0`) predate main's `4470c951` "re-pin config for the prepare step", so the
lane's copy of the **protected** `gate_judge.py` still pins the superseded judge-config
sha256 while the live config is the re-pinned one. `gate_judge.py` is a frozen evaluator
and is not in `source_change_paths`, so the candidate must not and did not edit it; the
gate module is byte-identical in both checkouts and only the pin constant differs. The
fix is a manager action: get `4470c951` (or an equivalent re-pin) onto the integration
branch before the next dispatch. This does not affect the judge itself, which reads its
own config and admitted trials 6 and 7 normally.

## 9. Boundaries held

- Files changed (7, all inside `source_change_paths`):
  `vendor/h3c/h3_dit_schedule.c` (+475), `h3_dit_schedule.h` (+10),
  `h3_dit.c` (+29), `h3_dit.h` (+8), `h3_weights.c` (+17/−2), `h3_weights.h` (+6),
  `main.c` (+28). No new source file.
- Not touched: every `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`,
  `vendor/h3c/Makefile`, `vendor/h3c/tests/`, `orchestrate/minimax_h3_judge.py`, the judge
  config, the reference store. No package install, no remote push, no sudo.
- The task's schedule shortcuts (`--layers`, `--reuse`, `--core-reuse`,
  `--token-reduction`, `--ssd-streaming`, `--use-int8-row-fc2`) stay off; the change is
  arithmetic-identical and does none of them.
- `RESULT.md` and every `runs/**` artifact are left present but untracked/ignored; the
  commit carries source only.
- Smoke: `python -m enginetailor.models.minimax_h3.smoke` **PASS** before and after
  (`source_digest` moved `e4d45f85…` → `f015cedb…`). The vendor test targets
  (`h3_tests`, `h3_real_dit_schedule_test`, `h3_real_dit_test`, `h3_semantic_dit_test`)
  still build and `h3_tests` reports `ok: 1768 checks`.
- **Environment caveat (pre-existing, unchanged by this candidate):**
  `python -m enginetailor.smoke` cannot print SMOKE PASS in this environment because
  `torch` is absent and `torch` is not in the smoke module's
  `_OPTIONAL_DEPENDENCY_ROOTS`, so 31 backend modules report `FAIL ModuleNotFoundError`.
  The identical 31-module failure set was captured before and after this change
  (`diff` empty), i.e. the candidate adds no dead import; the lane's own CPU smoke is the
  structural floor that passes here.

## 10. Skills, recipes and knowledge library

Consulted and cited:

- `skills/enginetailor-profiling/SKILL.md` — the altitude ladder; §4b (in-process
  decomposition for a deliberately overlapped engine) is the method used in §1, because
  `dit-load-prep-c` hides the DiT core behind the encoders where no timeline tool can
  divide the wall. Also the base-availability table: the Qwen3-lane profilers are not in
  `base`, so the lane's own `--profile` is the available measurement.
- `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md` — cell
  design and the rule that a pre-registered pass line must be coarser than the design's
  own A/A noise. Satisfied: A/A trial 1 fixes `noise.suite` 3% / `noise.cell` 1.5% and
  the measured effect is −16.46%, an order of magnitude above it; the judge's paired
  AB/BA blocks plus byte-identity are a higher-precision oracle than any tolerance.
- `skills/metal-profile-report/SKILL.md` — cited for the overlapped-engine
  decomposition it owns; no new Metal capture was taken because the lane's phase split
  already names the bucket and the judge's paired trial is the acceptance authority.
- Metal KernelWiki (`mwiki`) queries, CPU only:
  `precomputed weights offline preparation cache` → `mlx-cache-persistence`,
  `mlx-cache-lifecycle`, `mlx-kv-cache`;
  `offline prepared artifact read back equals runtime compute` → `runtime-measurement`,
  `metal-capabilities`, `gemm-moe`;
  `large weight read page cache eviction cold start` → `mlx-cache-persistence`,
  `mlx-cache-lifecycle`.
  Pages used: **`mlx-cache-persistence`** (the central one — "read back a tensor ≠ being
  able to continue", i.e. a cached artifact read back is not automatically equivalent;
  this is why §4 dumps and compares the tables instead of assuming), **`runtime-measurement`**
  (verify the offline and runtime routes separately, and keep the evidence scopes
  distinct), **`mlx-cache-lifecycle`** (a cache key must name the strategy that changes
  the bytes — here: fingerprint + steps + both flags + format version),
  **`metal-capabilities`** (capability claims depend on the layer being measured).
  No page had a directly measured h3/DiT offline-preparation result; none was treated as
  acceptance.

Recipe outcomes (each changed something concrete):

| recipe | outcome | what it changed here |
|---|---|---|
| `disk-cache-derived-read-only-tensors` | **HELD** | Placed the lookup where the inputs go dead: the loader skips the weight reads entirely rather than reading them and discarding the result. Its "key missing a numerics-relevant config → stale hits served as bit-exact" failure mode drove the fingerprint to cover the checkpoint and the header to cover steps/format/flags. Its "cache at the point where inputs become dead" rule and its read-only-derived-tensor characterization are the whole shape of this change. |
| `affine-q4-dense-preparation-preserves-loader-cast` | **NOT_APPLICABLE** | It governs a Q4→BF16 precision-alignment decision and warns against attributing a gain to preparation without an ablation. This change moves no precision, no decode and no GEMM selection: bf16 tables stay bf16 and the same kernel runs. There is no loader cast to preserve, so the recipe had nothing to change. Its ablation warning *was* honored — §4 is an ablation that isolates exactly what the preparation does (the tables), rather than crediting the flag. |
| `ane-program-cache-content-addressed-and-sealed` | **HELD** | "Preparation belongs to model load, not request timing" — the prepare step runs once per trial, never inside a measured cell, and its time goes to the receipt only. "Content-addressed on everything that changes the compiled artifact" — the header + fingerprint key. "Atomic publish via temporary-directory rename" — the `…_part` temp name and `rename()`. "Sealed so a later build cannot silently replace the measured program" — the loader validates the key before use and falls back to computing otherwise, so a stale artifact can never be silently served. Its CoreML/ANE-specific machinery does not apply. |

## 11. Variants

One variant was implemented and submitted; the alternatives considered were rejected
before coding.

```
VERDICT: KEPT — "prepared tables loaded from cwd behind a full-key header check"
  h3 --enginetailor-prepare writes h3_prep_adaln_s<steps>_v<vc>a<ac>; the runtime
  loads a matching file and skips the AdaLN weight reads; a mismatch falls back to the
  unchanged compute path. Judge trial 7: ADMITTED, -16.46%.
VERDICT: REJECTED (not implemented) — "one combined file for the four combinations"
  One bigger M per kernel call would change the shape the runtime uses and break the
  byte-identity requirement the task states explicitly; rejected before coding.
VERDICT: REJECTED (not implemented) — "store the row maps in the file too"
  The row maps are derived from the sigmas, are free to recompute, and storing them
  would add a second thing that can drift from the sigmas; rejected.
VERDICT: REJECTED (not implemented) — "mmap the tables and let the kernels read host
  memory"
  The consumers are Metal kernels on GPU tensors; h3_gpu_tensor_read_file_bf16 already
  reads straight into the shared Metal buffer with no host staging copy, so the extra
  mechanism buys nothing; rejected in favor of the public backend API.
```

No other source variants were produced, so there is no loser to preserve. The full diff
is the branch `task/dit-adaln-offline-a` (one commit on `.task-base`).

## 12. Verdict

**WIN**, per TASK §0: an ADMITTED full-tier judge trial on the exact candidate commit,
every candidate run byte-identical to the frozen capture, no cell slower than its paired
baseline by more than `noise.cell`, suite gain −16.46% > `noise.suite` 3% and ≥ 5%, with
`inc = −9.56%` against R and every per-cell ratio ≤ −4.44%. GATE PASS from the trusted
checkout; smoke PASS; no reference-oracle edit; no regression.

`default_on: true` means the loader is unconditional — a run with a matching artifact in
its cwd uses it, a run without one takes the byte-identical compute path. The rollback is
to delete the `h3_prep_*` files (or not run the prepare step); there is no flag to unset
because there is nothing to disable. The artifact is a pure function of the pinned
checkpoint, the committed sources and the two condition flags — never of a cell's own
prompt, anchor, seed draw, shape, text embeddings, latents, frames or PCM.

**What would reopen a STOP** (none of it observed): any candidate run not byte-identical
to the frozen capture; `prepare.status != prepared`; a full-tier suite change above
−noise.suite or `inc > −0.5%`; a cell ratio above +1.5%; the prepare step becoming
non-deterministic, exceeding 15 min or writing anything other than top-level `h3_prep_*`
files; the baseline arm drifting above the trial-1 reference medians (the artifact
putting page-cache pressure on the paired baseline), which trial 7 measures at −0.24% to
−1.42%. A future change that breaks the fingerprint's coverage — for example an
un-pinned checkpoint revision whose `config.json` and shard headers are unchanged — would
reopen the safety argument even though it cannot reopen the measured gain.

TASK-DONE dit-adaln-offline-a
