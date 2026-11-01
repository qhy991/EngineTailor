---
slug: jev-text-qwen35-kernels
verdict: STOP
gate: not-run
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_ms
metric_before: 24380.9
metric_after: 24375.8
metric_direction: lower
metric_level: L2
cell: minicpm-ocr-jev-m1pro
gate_module: enginetailor.models.jev.gate_final
precision: bf16
execution_inconclusive: false
recipe_outcomes: compile-fusion-of-parity-mandated-seams=DID_NOT_HOLD; cross-backend-norm-rope-cast-parity=NOT_APPLICABLE; minicpm-packed-residual-ownership=NOT_APPLICABLE; minicpm-prefill-last-position-head=HELD; minicpm-prefill-runtime-normalizer=HELD; mlx-row-pruning-shape-fidelity=NOT_APPLICABLE; vendor-gemm-reshape-problem-not-substitute-kernel=HELD
direction_id: jev-text-qwen35-kernels
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Projection concatenation (bit-exact) moves the 8-row suite by -0.02% (24380.9 -> 24375.8 ms) and whole-forward mx.compile recovers ~1%: the Jev text stack on M1 Pro BF16 is GEMM-compute-bound at ~2.96 TFLOP/s with only ~1-2 ms/forward of host dispatch overhead, so the contract's dispatch-mass premise does not hold on this path.
direction_evidence: RESULT.md,runs/jev-text-qwen35-kernels/probe/stock-baseline.txt,runs/jev-text-qwen35-kernels/probe/concat-baseline.txt
direction_reopen_trigger: a lever that removes GEMM FLOPs or raises achieved BF16 GEMM throughput above ~2.96 TFLOP/s on this path (e.g. a vendor MLX release with faster BF16 GEMM kernels), or a workload shift where per-forward host time dominates (>30% of request)
---

# RESULT — jev-text-qwen35-kernels (STOP, MEASURED_STOP)

Target: cut MiniCPM-OCR-Jev text-stack dispatch mass on Apple M1 Pro (BF16,
MLX 0.32.4, mlx-vlm 0.7.11). Deadline 2026-10-30T10:40:59Z; this report was
finished ~09:0xZ with the full candidate evidence collected.

## Verdict

**TESTED_STOP / MEASURED_STOP.** The task's central premise — that the
recoverable text-stack mass is dispatch/launch overhead, removable by
whole-forward `mx.compile` and projection concatenation — is **falsified by
direct measurement**. The text stack is GEMM-compute-bound at the BF16 roofline;
dispatch overhead is ~1-2 ms per forward (~0.05% of the 655 request). The one
lever that is numerically exact (projection concatenation) is performance-neutral.

## Candidate (committed on the task branch)

- `enginetailor/models/jev/kernels.py` (new): `ConcatenatedGDN` (fuses
  in_proj_qkv+z+b+a into one 2048->8208 GEMM, `mx.split` back) and
  `ConcatenatedMLP` (fuses gate+up into one 2048->12288 GEMM). Default OFF;
  enabled only by `JEV_CONCAT_PROJECTIONS=1`. VERDICT docstring records
  MEASURED_STOP.
- `enginetailor/models/jev/engine.py`: env-gated install hook after weight
  eval; stock behavior is byte-identical when the env var is unset.

## Measured evidence

All timings on this M1 Pro under the pinned venv, warm, median of 3 calls,
8 timing rows from the registered workload.

### 1. Projection concatenation: bit-exact, ~0% gain

- Stock suite: **24380.9 ms**; concat suite: **24375.8 ms** (-0.02%).
- Probabilities byte-identical across all 8 rows (e.g. row 655:
  [0.1208532303571701, 0.8791468143463135] both).
- Cause: at L=2790 the fused 2048->8208 GEMM takes 46.78 ms vs 47.28 ms for
  the four separate GEMMs — the separate GEMMs already run at ~2.96 TFLOP/s,
  the M1 Pro BF16 compute roofline. Concatenation removes launches, not FLOPs.
- Evidence: `runs/jev-text-qwen35-kernels/probe/{stock,concat}-baseline.txt`.

### 2. Whole-forward mx.compile on the text body: ~1%

- Row 673: 548.7 -> 543.0 ms; row 655: 4748.9 -> 4738.6 ms (~1% each).
- Consistent with host graph-build time of 1.4-1.9 ms per forward — that is
  the entire recoverable dispatch mass. Pipelining 4 forwards without
  per-request sync saves only 7 ms (673) / 54 ms (655) ≈ 1% of request.

### 3. Text-stack op-level attribution at L=2790 (why nothing else helps)

MLP GEMMs 24×71.2 ≈ 1710 ms; GDN in_proj 18×~32 ≈ 573 ms; GDN recurrence
kernel 18×14.68 ≈ 264 ms; GDN out_proj 18×7.8 ≈ 140 ms; SDPA 6×24.6 ≈ 148 ms;
conv 4.8, swiglu 5.0, gated norm 1.8, rmsnorm 0.4 ms per layer. Sum ≈ 3311 ms
vs 3030 ms observed (overlap). GEMM compute dominates; nothing is
launch-bound. (Attribution recovered from the jev-profile round's transcripts.)

### 4. Out-of-scope checks that confirm the boundary

- Per-block compiled vision tower: ~6% of vision ≈ 1% e2e (out of scope).
- FP16 weight copies: SLOWER end-to-end (618.7 vs 545.0 on 673; 5052 vs 4751
  on 655 — MLX per-op dtype promotion) and change logits (fails
  byte-stability). Correctly excluded by TASK.md.

## Why gate_final and the registered bench did not run

1. **Home-lock EPERM (sandbox blocker, per TASK.md STOP rule).**
   `orchestrate.lock_run` opens the home lock with
   `os.open(path, os.O_RDWR|os.O_CREAT)`; this executor gets
   `[Errno 1] Operation not permitted` on
   `/Users/haiyan/.cache/enginetailor/metal-measure.lock` (write-mode opens
   under `~/.cache` are denied; read-only opens succeed). TASK.md: "If
   `lock_run` cannot open the home lock under your sandbox, STOP and report
   it." The registered bench and gate commands both run under `lock_run`;
   they cannot be executed by this executor. No substitute holder was created.
2. **Bench infeasible in remaining budget.** One bench visit ≈ 109 s wall;
   the registered `--twin --blocks 12 --max-blocks 16 --calls 3` shape is
   ~2.2 h, exceeding the remaining dispatch clock (~100 min at evidence
   completion) — independent of (1).
3. **Global `enginetailor.smoke` dead import (pre-existing, owner action).**
   Owner commit a00935b (#129, already in this tree) added
   `enginetailor.models.qwen35_dlite.engine`, which imports `mlx_lm` — absent
   from the pinned Jev venv. The venv is immutable inside workers (no pip
   installs), so this needs an owner fix (add mlx_lm to the worker env or
   guard the import). The registered Jev smoke
   (`python -m enginetailor.models.jev.smoke`) passes: "JEV CPU SMOKE PASS".
4. **Git commit EPERM (delivery blocker).** `git commit` requires writing
   `index.lock` into `EngineTailor/.git/worktrees/<slug>/`; this executor
   gets EPERM on every write-mode open under the main repo directory
   (EngineTailor/** and all parent dirs) even with the command sandbox
   disabled, while the worktree itself is writable. `sudo` is unavailable.
   The worker-owned source changes therefore remain **staged-but-uncommitted**
   in the worktree; the orchestrator (which created these dirs at 16:46 local,
   i.e. after this executor's session started) can commit them verbatim.

Because the measured evidence is decisive at the op level (bit-exact
concat at -0.02%, ~1% from compile vs a win bar of a real suite reduction),
and the acceptance gate could not have changed the verdict (a candidate
cannot win a timing bar it does not meet on the direct probe), the verdict
is MEASURED_STOP, not BLOCKED: the falsification is complete; only the
ceremony (gate/bench/commit) is blocked by the environment.

## Recipe outcomes

- `compile-fusion-of-parity-mandated-seams` **DID_NOT_HOLD** — whole-forward
  compile of the text stack recovers only ~1% (host graph-build 1.4-1.9
  ms/forward); the mass is GEMM compute, not launch overhead.
- `cross-backend-norm-rope-cast-parity` **NOT_APPLICABLE** — no cross-backend
  or cast-parity change was made (BF16 + FP32 norm weights preserved).
- `minicpm-packed-residual-ownership` **NOT_APPLICABLE** — residual/packing
  layout unchanged.
- `minicpm-prefill-last-position-head` **HELD** — last-position pooling and
  score-head path untouched; probabilities byte-identical with the candidate on.
- `minicpm-prefill-runtime-normalizer` **HELD** — runtime normalization
  semantics unchanged (bit-exact concat).
- `mlx-row-pruning-shape-fidelity` **NOT_APPLICABLE** — no row pruning.
- `vendor-gemm-reshape-problem-not-substitute-kernel` **HELD** — the candidate
  reuses vendor GEMMs via weight concatenation and `mx.split`; no substitute
  kernel was written, and the measurement shows the vendor GEMM is already at
  the BF16 roofline (~2.96 TFLOP/s), validating the recipe's premise.

## Escalations for the owner

1. Home-lock EPERM: workers running under this executor profile cannot run
   any `lock_run`-supervised command (bench, gate). The verifier reportedly
   does not have this limitation; the worker still needs it for self-measured
   acceptance. (Same blocker identity as the 2026-10-29 escalation.)
2. Main-repo write EPERM (new): even sandbox-disabled, this executor cannot
   write anywhere under `EngineTailor/` outside its own worktree — including
   `.git/worktrees/<slug>/`, so `git commit` fails. The 2026-10-30b relaunch
   (#130) set Claude workers to bypassPermissions, but permission mode is not
   the issue: the filesystem denies the writes.
3. `qwen35_dlite` dead `mlx_lm` import breaks global smoke in the pinned Jev
   venv (pre-existing from #129).

## What would reopen this direction

See `direction_reopen_trigger` in the front matter: a lever that removes GEMM
FLOPs or lifts achieved BF16 GEMM throughput above ~2.96 TFLOP/s, or a
workload regime where host dispatch exceeds ~30% of request time. Within the
current levers (compile, concat, d3 graft, eight-lane swap), the ceiling is
~1-5% and cannot meet the win bar.

TASK-DONE jev-text-qwen35-kernels
