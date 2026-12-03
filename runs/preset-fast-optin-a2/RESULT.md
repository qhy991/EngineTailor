---
slug: preset-fast-optin-a2
verdict: ENABLE
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: s1_alias_equivalence
metric_before: 0
metric_after: 1
metric_direction: higher
metric_level: L2
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: preset-fast-optin
direction_outcome: PARKED
direction_reason_code: DEPENDENCY_UNAVAILABLE
direction_reason: "eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8; D default path exact (frames_digest 106735d5… == capture, PCM 9f6258e0… == capture); P==E byte-identical frames_digest 09f69a09… and PCM sha 85de4590… (exact alias); O --core-reuse=1 wins over --preset (notice core_reuse=1, PCM == capture, worst-frame PSNR 58.413 dB >= 30)"
direction_reopen_trigger: manager optin-confirm judge trial on the kept commit, then owner review via minimax_h3_judge.py review
direction_evidence: RESULT.md,runs/preset-fast-optin-a2/local-checks.json
candidate_commit: eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8
summary: "--preset fast is a byte-exact alias of --use-bf16-vae --core-reuse=2; default path unchanged and Layer-E exact; no timing claim (exploration/archive_only)."
---

# RESULT preset-fast-optin-a2

**Answer.** One commit `eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8` adds the opt-in CLI alias
`--preset fast` (= `--use-bf16-vae --core-reuse=2`), **default OFF**, touching **only argument
parsing and usage text** in `enginetailor/models/minimax_h3/vendor/h3c/main.c`. The no-flag default
path is byte-identical to the frozen capture (Layer E exact) on `s1-establish`. `--preset fast` and
the explicit `--use-bf16-vae --core-reuse=2` produce identical `frames_digest` and PCM sha256 (exact
alias), and an explicit `--core-reuse` wins over the preset in any order. No judge request was made,
no m4/p362 run was made; acceptance is downstream (manager's optin-confirm trial → owner review →
confirmation task).

## 1. Commit and diff

- Commit: `eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8` on `task/preset-fast-optin-a2`
  (base `c2beccf3`), message `h3c: opt-in --preset fast (= --use-bf16-vae --core-reuse=2), default off`.
- `git diff --stat c2beccf3 HEAD`:
  `enginetailor/models/minimax_h3/vendor/h3c/main.c | 25 ++++++++++++++++++++++++` → **1 file, 25
  insertions, 0 deletions**. `h3.h` was not needed and is unchanged.
- What changed (all in `main.c`): the `OPT_PRESET` enum entry; the `{"preset", required_argument,
  NULL, OPT_PRESET}` long option; locals `preset_fast` and `core_reuse_given`; `core_reuse_given = 1`
  in `OPT_CORE_REUSE`; the `OPT_PRESET` case (rejects any non-`fast` name with exit 2 before any model
  load); a post-loop resolution block that sets `core_reuse=2` **only if** `--core-reuse` was not given
  and `use_bf16_vae=1`, then prints the §1.3 notice; and the two-line help entry after `--use-bf16-vae`.
  No engine code path, no `H3_PARAMS_DEFAULT` change.
- The §R a1 attempt patch was applied **main.c-only** (`git apply --include=…/main.c`); its forbidden
  `tests/` hunk was not applied — `git status --porcelain -- enginetailor/` lists only `main.c`.

Build (`python -m enginetailor.models.minimax_h3.build --out /tmp/preset-fast-optin-a2-build`):
`source_digest a711115bdfa2f9acce3e64070b6a4aa1f559ab01adeb2dc5e6bba0bc35ed8485`,
`binary_sha256 f99882754ec819b415d62f5848426cc741950820f2083aaf3800cb5396b9a217`, clang 21.0.0,
warnings 0. `python -m enginetailor.models.minimax_h3.smoke` → **SMOKE PASS** (run before the edit and
again after; both PASS, `source_digest=a711115bdfa2`).

## 2. §3 local checks — four `s1-establish` runs (`runs/preset-fast-optin-a2/local-checks.json`)

| run | extra flags | real_s | frames_digest | PCM sha256 | notice | verdict |
|---|---|---|---|---|---|---|
| D | none | 49.61 | `106735d50d80d762…` | `9f6258e013601ab6…` | — | **exact: true** (== capture) |
| P | `--preset fast` | 44.25 | `09f69a09a7ba7f67…` | `85de459048f95c1c…` | `h3: preset fast: use_bf16_vae=1 core_reuse=2` | alias anchor |
| E | `--use-bf16-vae --core-reuse=2` | 45.04 | `09f69a09a7ba7f67…` | `85de459048f95c1c…` | — | **== P (exact alias)** |
| O | `--core-reuse 1 --preset fast` | 49.61 | `13ef7ffb7f19926a…` | `9f6258e013601ab6…` | `h3: preset fast: use_bf16_vae=1 core_reuse=1` | explicit wins; PSNR 58.413 dB |

Full 64-hex digests: capture == D `106735d50d80d762787d51cb1a8c766531a0a01193ed2c51a7ee9405e6509108`;
P == E `09f69a09a7ba7f672a856eb664cf0495ee8c265446816ee3d9ab91dc435c485d`. PCM: capture == D == O
`9f6258e013601ab641c69de3ba212ff403df1efd389b7e530316ed55f3513017`; P == E
`85de459048f95c1c1cf8f2a5549d8dbae6b475acdde8a6296c8e0e495ce43fcb`. Peak footprint 20.64–20.71 GB
(ceiling 84 GB). PSNR is the `build_review_pack` MSE→PSNR formula over the 22 PPM frames of O against
D (D is Layer-E exact, so D's frames are the capture frames): `psnr_min 58.413 dB`, `psnr_med 58.485 dB`
— matching stage 2's 58.41 dB. All four runs came through `runner.run_cell` (which holds
`/tmp/enginetailor-metal.lock`); each is a foreground call. No m4/p362 run; no judge request.

Alias assertions (all true): `D_exact`, `P_notice_core_reuse_2`, `O_notice_core_reuse_1`,
`P_eq_E_frames_digest`, `P_eq_E_frames_sha`, `P_eq_E_pcm_sha`, `O_pcm_eq_capture`, `O_psnr_ge_30`.

## 3. CPU-only CLI checks (no model load)

- `h3 --help` → shows, after the `--use-bf16-vae` line:
  `--preset NAME      Opt-in profile bundle. fast = --use-bf16-vae with` / `--core-reuse 2; an explicit --core-reuse wins.`
- `h3 --preset turbo` → stderr `h3: --preset must be fast (got turbo)`, exit **2** (before any model load).
- `h3 --preset=fast` (no `-d`) → prints `h3: preset fast: use_bf16_vae=1 core_reuse=2` then the usage
  text, i.e. resolution and the notice happen before the model-dir check; `--preset=fast` syntax works.

## 4. Skills / recipes / knowledge used

- `skills/enginetailor-acceptance/SKILL.md` (TASK §5): this is the **faithful** class on the default
  path — the change is argument parsing only, so Layer-E bit-exactness is the strongest evidence
  (D exact). The **opt-in** path is the numeric/semantic class (bf16 VAE, core-reuse); per the skill
  the gate *bounds* it and owner review establishes quality — hence the O run keeps PCM bit-exact and
  reports worst-frame PSNR 58.413 dB (>= 30 dB guardrail) rather than a quality-parity claim.
- `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md`: bounded cell set
  (`s1-establish`), fresh process, warm page cache, no timing claim from four short runs; timing is
  the manager's optin-confirm trial.
- Recipe ids from the contract: `recipe_ids: none` → `recipe_outcomes: none` (nothing to classify).
- No Metal KernelWiki query was needed: this task edits CLI parsing, not a kernel; no kernel symptom.

## 5. Ambiguity

The session's generic instruction says run `python -m enginetailor.smoke`; that module imports
`torch`, which is absent from this native/Metal portable venv, so it exits 1 at `[2/3]` (op harness).
TASK §5 explicitly directs this task to `python -m enginetailor.models.minimax_h3.smoke` (the lane
smoke), which is what was run and PASSes. No package was installed (the shared venv is immutable).

## 6. Hygiene

`find runs/preset-fast-optin-a2 -type f -size +1M` (after cleanup) prints **nothing**:

```
```

Deleted after recording (sha256 / size in `runs/preset-fast-optin-a2/local-checks.json` per-frame):
`runs/preset-fast-optin-a2/local/{D,P,E,O}/frames/*.ppm` (22 files each ≈ 1,376,271 B),
`…/audio.f32le`, `…/out.mp4`. Kept: `local-checks.json`, each run's `record.json`, `stdout.log`,
`stderr.log`. `runs/preset-fast-optin-a2` is 200 KB, all untracked. `/tmp/preset-fast-optin-a2-build`
was deleted after recording `build.json` above. `git status --porcelain -- enginetailor/` is empty.

TASK-DONE preset-fast-optin-a2
