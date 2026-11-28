# Why `freeze --add-cells p4-water-362` aborted (manager diagnosis for the owner, 2026-11-28T13:05Z; read-only, nothing changed)

**Cause.** `freeze.py:151` calls `build_mod.verify(record)` with the **default** `vendor = contracts.VENDOR_DIR`, which is
the control checkout's (main's) `enginetailor/models/minimax_h3/vendor/h3c`.

Since the stage-1 promotion, main's vendored tree holds the **stage-1 tip**, not the stock sources:
- main commit `8a01611f`, "target(minimax-h3-native-m5ultra-v1): promote campaign minimax-h3-native-m5ultra";
- it is the only commit after `9fd52a1e` that touches `vendor/h3c`.

So `build.verify` (`build.py:103`) compares the pinned stock build's `source_digest` with main's tip tree, and they
differ by design.

**Measured just now** (`build.source_digest`, read-only):

| tree | source digest |
|---|---|
| baseline build record (`~/Research/minimax-h3-judge/baseline/build/build.json`) | `6fe9b940b4bb` (binary `8040a0c6`) |
| baseline build tree (`record["cwd"]`) | `6fe9b940b4bb`, intact |
| pinned stock vendor tree `~/Research/minimax-h3-judge/baseline/9fd52a1e45fd/enginetailor/models/minimax_h3/vendor/h3c` (the judge's `baseline_vendor()`, extracted from `baseline_commit 9fd52a1e`) | `6fe9b940b4bb`, matches the pin |
| main's `vendor/h3c` (`b5cd9c76`) | `b0be1b59d943` = the stage-1 tip `fa12c653` |

**Nothing is wrong with the baseline or the capture.** Only the tree `verify` is pointed at changed.

**Precedent.**
- The judge solved the same problem for trials in stage 1 with `arm_vendor_verification`
  (`orchestrate/minimax_h3_judge.py:524-545`, infra `campaigns/minimax-h3-native-m5ultra/infra/20261127-judge-arm-vendor.md`).
  For the duration of a trial, each build is verified against its own vendored tree.
- The p362 pricing run (`/tmp/mgr-h3/p362/price_p362.py:24`) ran the same stock build under
  `judge.arm_vendor_verification(build_mod, {record["binary"]: base_vendor})`, with `base_vendor` = the pinned tree
  above. That is why it worked and the freeze does not.

**The same default bites twice inside `add_cells`.** `runner.run_cell` also calls `build_mod.verify(build_record)` with
the default tree. So a fix at line 151 alone would still abort at the first run.

**Options (owner-protected file; the manager changes nothing):**
1. **Run the freeze under the same hook as the pricing run.** A small wrapper imports the judge, checks
   `source_digest(base_vendor) == baseline_source_digest`, then calls `freeze.main()` inside
   `arm_vendor_verification(build_mod, {record["binary"]: base_vendor})`.
   - No repository file changes.
   - Every other `verify` check still runs: build-tree digest, binary sha256, shader sha256.
   - Unchanged: `--add-cells`' "same binary as the capture" refusal, its double-run byte identity, and its
     already-frozen refusal.
2. **Change `freeze.py` to verify against the pinned baseline tree.** Pass `vendor=` to `build.verify`, and wrap
   `run_cell` the same way. This is an infra change with review, like `20261127-judge-arm-vendor.md`.

**Do not rebuild.** A rebuild from main would produce the tip binary, which `--add-cells` correctly refuses.
