# Infra change 2026-11-27 (2) — a timed, deterministic `prepare` step for owner-admissible offline preparation

Authority:
- `OWNER-NOTE-20261127-manager-autonomy-economics.md` §1: offline preparation is admissible.
- §1 also says: "If the judge cannot yet build or locate such an artifact, the manager may extend the judge (for
  example a `prepare` step that runs once per trial, timed and recorded in the receipt)."
- §2 sets the procedure: a fresh `opus` review, a re-pin, and an A/A `fast` trial before any candidate trial.

## Why now

Directions `dit-adaln-schedule-offline` and `dit-int8-offline-prep` need it (`evidence/dit-weight-census.md`):
- the AdaLN projections are 24.2 GiB of the 61.7 GiB DiT, read in every process only to build a table of a few
  hundred MB;
- the int8 weights are a function of 35.9 GiB of BF16 that is re-quantized in every process.

Today the judge cannot run a candidate's preparation, and the runner fixes both the `h3` argv and the environment, so
no candidate can use a prepared artifact in a judged trial.

## Protocol (candidate-facing)

1. Once per trial, the judge runs `<candidate h3> --enginetailor-prepare -d <MODEL_DIR>`. It runs:
   - in the candidate's **build tree** (the same cwd every judged run of that candidate uses);
   - with the runner's pinned environment;
   - under the accelerator lock;
   - after both builds and before the warm-up run.
2. The judge then deletes everything the first run created and runs it **a second time**. The second run must
   reproduce every artifact byte for byte, which is the owner's determinism condition.
3. The binary may create only files whose names the lane's `build.py` classifies as build products: a name starting
   `h3_` without a dot (for example `h3_prep_adaln_v1`), or `.o .d .a .air .metallib`. Such files leave the source
   digest, and therefore `build.verify`, unchanged. The judge refuses the trial if the prepare step:
   - creates a non-product file or a symlink;
   - changes any existing file in the build tree;
   - exits 0 but writes nothing;
   - exits non-zero (other than "unsupported", below);
   - runs past 20 min;
   - fails to reproduce every artifact.
4. A binary without the option (every baseline-derived candidate) exits 2 with
   ``unrecognized option `--enginetailor-prepare'``. That is recorded as `prepare: {status: unsupported}`, and the
   trial runs as before.
5. The receipt and ledger row carry `prepare`:
   - `status`;
   - `wall_s` and `repeat_wall_s`;
   - total `bytes`;
   - every artifact's path, size and sha256.

   The prepare time is never inside a cell's measured wall. The owner's "one-time cost is measured and reported" is
   satisfied by the receipt; the task's RESULT must also report it.
6. The **baseline arm never prepares**. The trial's existing `finally` deletes the candidate build tree, with its
   artifacts, after the trial.

A candidate's binary finds its artifacts through its cwd, which the runner sets to the build tree. No evaluator, argv
or environment change is needed.

## Change

- `orchestrate/minimax_h3_judge.py` only: `prepare_candidate()`, its call before the warm-up, and `prepare` in the
  request summary.
- No evaluator file, testdata, reference store or baseline build is touched.
- The CSV columns are unchanged; `prepare` lives in the JSONL row and the receipt.

## Offline checks (CPU only)

- `infra/test_prepare_step.py`, with stub binaries: **11/11 PASS**. Covered outcomes:
  - unsupported → `unsupported`;
  - deterministic → `prepared`, with artifacts;
  - refused:
    - nondeterministic;
    - a non-product file at top level;
    - a non-product file in a subdirectory;
    - non-zero exit;
    - nothing written;
    - an existing build file edited;
    - a symlink;
    - "skip if present" with changing content (caught because the repeat starts from scratch);
  - "skip if present" with identical content → `prepared` (it really did rebuild).
- `infra/test_arm_vendor.py` still **15/15 PASS**.

## Deployment (after review, and only when the judge queue is empty)

The steps are the same as the first infra record:
1. Stop the service.
2. Fast-forward main and keep the control checkout on main.
3. Re-pin `judge.json`'s judge-script entry from `git show main:`.
4. Re-pin `gate_judge.JUDGE_CONFIG_SHA256` on main only.
5. CPU checks: `gate_judge --commit`, CONTROL, SMOKE.
6. Restart the service and run an A/A `fast` trial, which also exercises `prepare: unsupported` on a real binary.

The standing rule is unchanged: no merge of main into the lane or the integration branch, and no dispatch from main.

## Residual risk for the owner

This is the same class as the first record. The candidate's prepare code runs under the judge outside a worker fence.
It is additionally bounded to the build tree for anything it leaves behind. Writes elsewhere, for example `$HOME`, are
not mechanically prevented. Each candidate diff is reviewed before its trial.

## Review round 1 (fresh `opus` reviewer): APPROVE WITH CHANGES → all 9 required changes applied

The review is saved verbatim in `20261127-judge-prepare-step-REVIEW.md`. The protocol as deployed differs from the
first draft above in these points:

1. **"Unsupported" is verified.** The build tree must be unchanged, and the binary must exit within
   `UNSUPPORTED_MAX_S` = 10 s. Otherwise the trial is refused.
2. **`TreeGuard`.** After prepare, the judge snapshots the candidate build tree, the baseline build tree and
   `MODEL_DIR`. Each snapshot records, per entry: type, size, mtime_ns, inode and link count.
   - Every measured run, the warm-up included, must leave all three unchanged; otherwise the trial is refused.
   - Every artifact is re-hashed at the end of the trial.
   - This also closes a gap that existed before this change: a run writing an `h3_*` cache into its own build tree
     for later runs to reuse.
   - Honest runs satisfy it: the baseline build tree and the model directory were unchanged across the 22 runs of
     trials 1 and 3.
3. **`MODEL_DIR` is snapshotted around each prepare run.** Any change refuses the trial. (`h3_weight_store_open`
   loads every `*.safetensors` in a directory.)
4. **Process groups.** Prepare runs in its own session (`start_new_session`). The judge sends `killpg(SIGKILL)` on
   timeout and after exit. Timeouts are 15 min per run and 25 min for both runs. In the stub test, a detached
   grandchild that tried to write after the timeout did not.
5. **Chunked hashing** (4 MiB) for artifacts.
6. **Byte cap and sync.** New required config key `prepare_max_bytes`, set to 40 GiB (owner-delegated manager
   choice): about 18 GiB of int8 plus tables fits with margin, on a disk with 463 GiB free. Each timed run includes
   `os.sync()`.
7. **Artifact rules.** Only top-level regular files with link count 1, named `h3_prep_*` (no dot) or `*.metallib`.
   Directories, FIFOs, sockets, hard links, symlinks, dotted `h3_*` names and nested paths are refused.
8. **Drift reporting.** `baseline_vs_reference` records each cell's baseline median against the pinned A/A baseline
   medians of trial 1 (new config key `reference_baseline_medians_s`). This exposes page-cache pressure that
   prepared artifacts could put on the baseline arm. `measure_wall_s` records measurement wall time without prepare.
   `time -l` real time, peak footprint and max RSS of each prepare run are parsed into the receipt.
9. **Task-contract rule (manager, binding on every task that uses prepare).** A prepared artifact must be a pure
   function of the pinned checkpoint, the committed sources and the workload's **common** settings (steps, seed
   policy, condition flags that every cell of a mode shares), for example AdaLN tables or int8 weights.
   - Anything derived from a cell's own inputs is forbidden: prompt, anchor frame, seed draw, shape, text embeddings,
     latents, frames, PCM.
   - The task lists every artifact with what it depends on. RESULT reports prepare wall time, bytes and determinism.
   - The `rlar` reviewer and the manager check the prepare code path in the diff.
   - The `fast` trial a prepared candidate needs before any `full` trial is the first live positive control.

Also applied: **R3**, a committed product-named file under `vendor/h3c` is refused (`refuse_committed_products`). The
main tree and `75ca31cf` contain none.

Not adopted, recorded as **residual risk for the owner**:
- **R1, canary cell** (a random seed and prompt each trial). The runner fixes the frozen cells. Item 9 plus the diff
  review cover cell-keyed caches.
- **R2, `sandbox-exec`** for prepare and runs. Writes outside the build tree and the model directory (`$HOME`, `/tmp`)
  are still not prevented.
- **R4, killing leftover children after measured runs.** That needs a runner (evaluator) change.
- **R6, a dedicated positive-control candidate.** The first prepared candidate's `fast` trial plays this role at the
  same cost.

Offline checks: `infra/test_prepare_step.py` **26/26 PASS** (20 prepare stubs, a slow-unsupported cap, 3 tree-guard
cases, 2 committed-product cases). `infra/test_arm_vendor.py` **15/15 PASS**.

**Deployment config additions:**
- `prepare_max_bytes` = 42949672960;
- `reference_baseline_medians_s` = trial 1 baseline medians: s1 43.285, s2 51.62, s3 51.18, s4 95.665, s5 51.16,
  s6 51.115.

## Review round 2 (same reviewer): APPROVE (26/26 re-run)

Non-blocking nits, applied before deployment:
- **a.** `st_ctime_ns` is now in the tree state, so an in-place rewrite that restores mtime is detected.
- **b.** `killpg` runs in a `finally`. Child output is decoded with `errors="replace"`. The second `communicate`
  after a timeout is bounded to 30 s, which covers a child that left the group with `setsid` and still holds the
  pipes.
- **c.** `os.sync()` runs before the timer starts. The 10 s unsupported cap measures only the process lifetime.
- **d.** Residual risk is widened: the frozen `checkout/` and the trial directory are also unguarded writable places.
  That is the same class as `$HOME` and `/tmp` (R2).
- **e.** Deployment adds `prepare_max_bytes` and `reference_baseline_medians_s` together, then re-pins. The new
  `load_config` refuses a config without `prepare_max_bytes`.

## Deployed 2026-11-27T13:29Z — first trial under the prepare-step judge = **ledger trial 5**

`aa-prepare-step-fast-1` (fast, candidate `507f744e` = the baseline sources): `SCREENED`, every run exact,
`measure_wall_s` 800.2.

- `prepare`: `{status: unsupported, wall_s: 0.652}`. The tree guard passed on every run (it would otherwise have
  refused the trial).
- Cells:

  | cell | change | baseline vs trial 1 |
  |---|---:|---:|
  | s1 | **+1.5015%** | −1.53% |
  | s3 | +0.16% | −1.11% |
  | s4 | −0.65% | +0.15% |
  | suite | +0.05% | |

**Noise note.**
- s1's A/A change in this trial (+1.5015%) is marginally above `noise.cell` (1.5%). The earlier A/A values for s1 were
  −0.74% (trial 1) and +0.94% (trial 3).
- s1 is the smallest cell and the judge's warm-up cell. A candidate that is neutral on s1 therefore has a non-trivial
  chance of a full-tier REJECTED from s1 noise alone.
- The bar is not changed: it is pinned from the owner-approved A/A. This is recorded as a known risk.
- Candidate tasks are told to expect it. A REJECTED driven only by s1 within that band is reported as such, and is not
  re-run for a better draw.
