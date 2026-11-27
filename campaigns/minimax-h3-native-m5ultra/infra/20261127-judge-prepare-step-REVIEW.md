# Review — infra change 20261127-judge-prepare-step (commit 3b5dd119)

Reviewer: a fresh `opus` subagent (Claude Opus 5.5), distinct from the arm-vendor reviewer and from the author. It
did a read-only review, re-ran the stub suite three times (11/11 each), and probed with extra stubs in a scratch
`/tmp` directory. Saved verbatim.

---

VERDICT: APPROVE WITH CHANGES

**What I checked.** I re-ran `infra/test_prepare_step.py` three times: 11/11 each time. I also ran stub binaries in a scratch `/tmp` directory, now deleted, against the real `prepare_candidate`. The design is right: the step runs before the warm-up, from scratch, twice, and only product-named files may stay in the build tree. But several holes let a candidate skip the checks or leave lasting effects. The judge path is `orchestrate/minimax_h3_judge.py`, cited as `:N` below.

**1. Owner §1 conditions**
- **Deterministic, byte for byte:** met inside the build tree only (`:330-335`).
  - A second run can copy from a cache outside the tree, such as `$HOME`, `/tmp` or MODEL_DIR. `pinned_env` passes `HOME` and `TMPDIR` through (`contracts.py:105`).
  - The unsupported path skips the check entirely (Q3).
- **Derived from the checkpoint plus committed sources:** not enforced, only reviewed. The binary can read anything, including `REFERENCE_STORE` (`contracts.py:31-33`) and `../../checkout`.
- **Cost measured and reported, not hidden in the warm-up:** wall time and bytes are recorded. "Not hidden in the warm-up" is **not enforced**. `build.verify` ignores product names (`build.py:33-35,100-101`). So the warm-up or any run can write `h3_*` caches into the cwd unseen, and later runs reuse them.
- **Frames byte-identical on every run:** unchanged. `measure` → `gate.judge_cell` still runs on every run.

**2. Ways to abuse the step**
- **(a) Caching across cells.** An artifact that is a pure function of the checkpoint, committed code and the common config (steps, condition flags) is legitimate. Examples are the AdaLN tables and int8 weights (census: `time_rows` depends only on steps and flags). Cell inputs are prompt, anchor frames, seed and shape. Anything derived from them is not legitimate: text embeddings, refined tokens, noise, latents, frames, PCM. It breaks "one video per fresh process" (`OBJECTIVE.md:17`).
  - Both kinds meet §1 as literally worded, and bytes cannot tell them apart.
  - The rule therefore belongs in the task contract and the diff review.
  - But the owner says "anything that passes the judge is legitimate". So a mechanical backstop is warranted (R1).
- **(b) State outside the build tree.** Nothing is checked outside it.
  - The worst place is MODEL_DIR. The step hands it to the binary (`:301`), and `h3_weight_store_open` loads every `*.safetensors` in a directory (`h3_weights.c:55-80`).
  - Probe: a stub wrote `zz-int8.safetensors` into the model directory and the result was still `prepared`. In production such a file would reach the baseline arm and every later trial.
- **(c) Slowing the baseline.** This host has 96 GiB of RAM (`sysctl hw.memsize`) and the weights are 134 GB (`:30`).
  - With AB/BA interleaving, artifact bytes the baseline never reads take page cache the baseline needs. Roughly 18 GiB of int8 could plausibly move the baseline by more than `noise.cell` (1.5%).
  - Prepare also leaves up to that much unflushed write data, since it never syncs.
- **(d) Getting around the source digest.** Prepared names are excluded from the digest by design. That is acceptable only because the bytes come from the committed binary.
  - Already true before this change: files with product names committed under `vendor/h3c` are excluded from `candidate_source_digest` and are not copied (`build.py:39,72`). They can still be read through `../../checkout`.

**3. "Unsupported" detection**
- The real path is robust. A getopt_long stub on this macOS prints ``h3: unrecognized option `--enginetailor-prepare'``. `main.c:464` exits 2, and `/usr/bin/time` passes the code through.
- A false "unsupported" works. Probe: a stub wrote `h3_prep_cache` and `notes.txt`, printed the message and exited 2. The result was `unsupported` and both files stayed. `:312-313` returns before any tree check.
- The reverse case fails closed, which is acceptable: a non-supporting binary with a custom parser gets a refused trial, not a mis-measured one.

**4. Refusal rules**
- **Covered:** changed or deleted files (content only, not mode); top-level and nested non-product files; symlinks, including symlinked directories, because `rglob` does not descend into them.
- **Not covered:**
  - FIFOs and sockets are invisible to `_tree_files` (`:285`). Probe: `pipe.txt` was accepted.
  - Hard links to outside files are accepted.
  - Product names in subdirectories are allowed (`sub/h3_cache`).
  - Scratch files created then deleted are invisible, so peak disk use is under-reported.
  - Artifact size has no cap. `read_bytes()` (`:300,318,328`) loads a whole ~18 GiB artifact into the judge's memory.
- **Timeouts:** the timeout kills only `/usr/bin/time`. Probe: the `h3` grandchild kept running and wrote `h3_prep_late` after the refusal. In the judge, the `Refused` exception leaves the lock block (`:399`), so the orphan keeps running on the GPU after the lock is released. Two runs of 20 min each can also exceed every tier's budget.
- **Trial directory and `/tmp`:** writes there are unchecked. Pre-creating `runs/` only makes the trial error out, which hurts nobody else.

**5. `arm_vendor_verification` and the per-run `build.verify`:** nothing is weakened. Prepare runs inside the hook (`:419`) and the per-run checks are unchanged. The only gap is the one already noted: `verify` cannot see product-named files.

**6. Ledger and receipt**
- Wall time, repeat wall time, bytes and each artifact's path, size and sha256 are recorded in the JSONL row, the receipt and the queue summary. Leaving `prepare` out of the CSV is fine, because it keeps the header stable.
- **Missing:**
  - On a refusal, `record["prepare"]` is never set.
  - The `/usr/bin/time -l` real time, peak footprint and max RSS are logged but not parsed.
  - `wall_s` excludes write-back.
  - `wall_s` and `over_budget` mix prepare time with measurement time.

**Required changes**
1. On the unsupported path, apply the same tree diff as a prepared run and refuse if any file was created or changed. Also refuse if it takes more than about 10 s.
2. After prepare (either status), snapshot the build tree as (path, size, mtime_ns, inode). Check it after every `measure()`, including the warm-up, and re-hash the artifacts at the end of the trial. Check on the A/A trial that baseline runs write nothing into the cwd.
3. Snapshot MODEL_DIR recursively as (path, size, mtime_ns) before prepare, after prepare, and at the end of the trial. Refuse on any change.
4. Use `start_new_session=True`, and call `os.killpg(SIGKILL)` on timeout and after each exit. Cap the total time of both runs.
5. Hash in chunks (`runner.sha256_file`, `runner.py:33-38`).
6. Set an owner limit `prepare_max_bytes` in the pinned judge config. Call `os.sync()` inside each timed run.
7. Accept only regular files at the top level, named `h3_prep_*` or `*.metallib`, with `st_nlink == 1`. Refuse every other kind of entry.
8. Record each cell's baseline median divided by the pinned A/A baseline median (trial 1). Report it next to `prepare` for every `prepared` trial.
9. Add to the task contract: what may be prepared (as in 2a), the declared artifacts and what each depends on, and RESULT reporting of the cost. The reviewer checks the prepare code path.

**Recommended**
- R1. Add a canary cell per trial: a random seed chosen at trial time and a prompt that is not in the repo, run once per arm. The candidate must equal the baseline byte for byte, and its speedup must be consistent with the judged cells. Do this before the first `full` trial of a `prepared` candidate. It catches any cache keyed on cell inputs.
- R2. Run prepare under `sandbox-exec`, allowing writes only to the cwd and denying the network, with a per-trial `HOME` and `TMPDIR`. This is the residual risk the change record names. It also closes off cross-trial caches that make `wall_s` look smaller.
- R3. Refuse product-named files committed under `vendor/h3c`.
- R4. Already true before this change: kill any leftover child processes after each measured run (`runner.py:82`). A detached child could flush the page cache during baseline runs.
- R5. Record measurement wall time without prepare (for the owner's over-budget rule). Also record the parsed `time -l` values, the details of refused attempts, and a swap check after prepare.
- R6. After deployment, run a trivial committed `prepared` candidate as a positive control in a `fast` trial. The A/A trial only exercises `unsupported`.
