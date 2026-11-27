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
