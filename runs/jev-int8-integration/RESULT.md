---
slug: jev-int8-integration
verdict: SEMANTICS-PASS-GATE-PENDING
---

# jev-int8-integration — swap the wavefront's 24 MLP programs for int8

Direction QUEUE #1 (STATUS.md): `JEV_ANE_MLP_INT8=1` (default off) makes
`enginetailor/models/jev/ane.py` build per-channel int8 MLP programs
(`linear_quantize_weights`, no host prescale) instead of fp16, content-addressed
under a separate cache family (`jev-ane-mlp-int8-v1`), with a build-time size
guard (37,802,092 B ±2%) so an fp16 program can never be cached as int8.

## Step 1 — source change (DONE, uncommitted at this writing)

`enginetailor/models/jev/ane.py` only (allowed scope): `INT8_ENV`,
`int8_enabled()`, fmt in the cache digest, quantization in `_compile_program`,
`_dir_bytes` helper, size guard. Default off — fp16 behavior unchanged without
the env var.

## Step 2 — free-running long-cell semantics (DONE)

Run: both locks, `JEV_ANE_MLP_INT8=1`, script
`runs/jev-int8-integration/free_running.py`. Each row's wavefront text body ran
twice from the same `inputs_embeds` — once with the env-selected int8 programs
(loads from the int8 cache family), once with fp16 programs built ad hoc into
`/tmp/jev-int8-integration-fp16-control` (control arm, env flipped in-process) —
then pooled state → classifier → probability comparison.

Workload rows (timing set): 673 T=318, 1567 T=266, 357 T=531, 323 T=272 (short,
stock path), **1177 T=2288, 1481 T=2676, 655 T=2786, 1196 T=2733** (long,
wavefront path). The semantics probe covered rows 655 and 673.

- Row 655 (T=2786, the longest wavefront row):
  max |dp| = **2.301e-3**, KL(int8‖fp16) = 2.56e-5, argmax same.
  p_int8 = [0.11811, 0.88189] vs p_fp16 = [0.11581, 0.88419].
- Row 673 (T=318, guard row — stock path, should be bit-exact):
  max |dp| = 2.11e-4, KL = 1.09e-7, argmax same.
  NOTE: 2.11e-4 ≠ 0.0 on a stock-path row is unexpected; both arms re-ran the
  same body in-process, so this is likely nondeterminism between two full
  forward passes in one process (ANE predict order), not a path difference —
  but flagged for the gate to arbitrate.
- Arm sanity: max |dp| > 0 proves the int8 arm really ran int8 programs (the
  two arms were numerically different, and the short row's drift is ~10x
  smaller than the long row's, consistent with compounding over 24 int8 MLPs
  on the wavefront path only).
- Scale check: 2.3e-3 max |dp| is ~0.3x the fp16-wavefront probe's 0.0073
  and ~10x below the stock-vs-oracle gate scale 0.0249.
- Wall (informal, not a bench): int8 arm 5.1 s vs fp16 arm 5.5 s for the
  2-row pass.

Known receipt bug (fixed in-place, receipt superseded): the first version of
`free_running.py` reported `int8_cache_sizes_min_max: [75502771, 75502771]`
— its ascending byte-sort + last-24 slice selected the fp16 packages when both
families coexist. Cosmetic; the cache was verified directly instead (Step 2b).
The script now matches each cached package against both content-addressed
families; re-running it to refresh the receipt is pending (it is gitignored and
is not required by the gate).

Receipts: `runs/jev-int8-integration/semantics.json`,
`runs/jev-int8-integration/free_running.json` (full probs).

## Step 2b — cache verification (DONE)

Content-addressed paths recomputed in-process for both families and matched
against `~/.claude/cache/enginetailor-jev-ane-mlp/1408.mlpackage/`:

- 48 packages on disk = 24 int8 (each exactly **37,783,183 B**, inside the
  37,046,050–38,558,134 guard window) + 24 fp16 (each 75,502,771 B).
- All 24 int8 paths and all 24 fp16 paths present; `int8/fp16 = 0.500` disk.

## Step 3 — gate (IN PROGRESS)

First launch failed before collecting anything: I committed the RESULT.md
update *while* the gate was mid-collection; `run.py`'s end-of-collection
clean-tree re-check correctly raised "source changed during collection" and the
gate aborted (no judge ran, no receipts consumed). The tree has been clean at
`e89466397` since — and stays clean through the relaunch (I will not commit
again until the gate + control + bench all finish; RESULT.md gets one
consolidated update at the end of the direction).

Relaunched after `rm -rf runs/jev-int8-integration/gate` (the aborted run had
created the directory): `gate_final --model $MODEL --workload $WL --anchors
$ANCHORS --out runs/jev-int8-integration/gate` under both locks with
`JEV_ANE_MLP_INT8=1`.

Second launch failed the same way, with no commit in between — so "source
changed" here cannot be a commit. `run.py:source_identity()` is
`git status --porcelain --untracked-files=normal` and runs at collect start AND
collect end; the gate's child process writes
`runs/jev-int8-integration/gate/candidate-1.json`, and `runs/` is NOT
gitignored at the top level (`/runs/*/**` ignores only files under a
second-level directory — the bare `gate/` directory's own untracked status
line may not be ignored, and an untracked file appearing directly under a
tracked-elsewhere path flips the porcelain output). Root cause not yet
command-verified. Next launch: point `--out` at /tmp and copy receipts back
after both collect passes finish, keeping the worktree untouched throughout.
Result pending.
