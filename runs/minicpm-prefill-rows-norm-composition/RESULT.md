---
slug: minicpm-prefill-rows-norm-composition
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_v2_final
precision: bf16
fp8_baseline_attr:
direction_id: minicpm-prefill-rows-norm-composition
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The composed source was implemented and passed CPU checks but the launch fence denies every shared-repository write, so the candidate cannot be committed and the registered gate cannot bind a commit or build its source worktrees
direction_evidence: RESULT.md,runs/minicpm-prefill-rows-norm-composition/evidence/candidate-composition.patch,runs/minicpm-prefill-rows-norm-composition/evidence/git-capability-probe.txt,runs/minicpm-prefill-rows-norm-composition/evidence/smoke-after-edit.log,runs/minicpm-prefill-rows-norm-composition/evidence/minicpm-smoke-after-edit.log
direction_reopen_trigger: A launch whose Seatbelt fence grants this linked worktree's shared objects, refs/heads/task, logs/refs/heads/task and worktrees directories (re-verified with git hash-object -w and git update-ref on the task branch), or a root-provided commit path; then reapply runs/minicpm-prefill-rows-norm-composition/evidence/candidate-composition.patch and run the registered screens and gate
summary: Implementation composed and CPU-verified, then PARKED because the dispatch fence denied commit/object/ref/worktree writes required by TASK section 1a; no gate, timing or semantic claim is made
execution_inconclusive: true
execution_cleanup_complete: true
---

# MiniCPM5-2B fresh-prefill composition — PARKED / IMPLEMENTATION_BLOCKED

## Fixed target and dispatch identity

- Target: openbmb/MiniCPM5-2B revision f97400052a43d642bbc6e9975e2397e3ae6a6b52,
  BF16, one Apple M4, batch one, fresh KV per request, native greedy
  non-thinking template, context <= 4096, output <= 256, DSpark OFF.
- `.task-base` and HEAD: `206ec958faf76750c183b90ba3dfad38ae36ba69` (no worker
  commit exists; the source tree is byte-identical to the dispatch base).
- Branch: `task/minicpm-prefill-rows-norm-composition`.
- Contract: `.task-contract.json` v2, metric
  `equal_category_geomean_request_latency_ms` (lower), registered gate
  `python -m enginetailor.models.minicpm.gate_v2_final --mode=gain`.

## What was implemented (preserved, uncommitted)

The only declared source path, `enginetailor/models/minicpm/candidate.py`, was
edited with the two requested mechanisms and is preserved verbatim as
`runs/minicpm-prefill-rows-norm-composition/evidence/candidate-composition.patch`
(141-line diff, 88 insertions / 5 deletions) because the fence prevented a
commit:

1. **Fresh-prefill last-layer row pruning.** A `fresh_prefill` path replaces the
   incumbent full-decoder call only for the exact fresh untapped prefill guard
   (`inputs` 2-D `[1, N]` int32, no embeddings, all 42 caches fresh `KVCache`).
   Layers 0..40 run the complete upstream block. In layer 41 the input norm and
   K/V projection/RoPE/publication cover all N rows, while Q projection, Q RoPE
   (offset N-1), one-query SDPA over all N keys, o_proj, residual,
   post-attention norm, MLP and residual run for the final row only; the
   existing bound final norm and untied head consume that row. Hit counters
   `prefill_last_layer_hits` added; `prefill_head_hits` retained.
2. **Stock multirow norm/RoPE.** Inside `LocalSeams.norm_call` / `rope_call`,
   calls with `x.shape[-2] > 1` now use `mx.fast.rms_norm` /
   `mx.fast.rope(traditional=False, base=rope.base, scale=rope.scale)`, matching
   the installed mlx-lm 0.31.3 `nn.RMSNorm` / `nn.RoPE`. One-row calls, decode,
   block and full-step bodies keep the reference-order seams; tapped
   verification keeps its prior arithmetic and never enters the pruning path.
   Counters `prefill_norm_hits` / `prefill_rope_hits` added.

Every variant retains a `VERDICT` docstring. No oracle, gate, harness, fixture
or measurement file was modified. No tokens, positions or questions are cached.

## Evidence produced before the block

- `python -m enginetailor.smoke` after the edit: **SMOKE PASS**
  (`evidence/smoke-after-edit.log`).
- `python -m enginetailor.models.minicpm.smoke`: **PASS**
  (`evidence/minicpm-smoke-after-edit.log`).
- Existing CPU MiniCPM tests: 130 passed, 17 subtests passed, 1 failed —
  `tests/test_minicpm_gate_v2_final.py::test_lock_proof_accepts_caller_lock_run_and_rejects_free_or_foreign_lock`,
  whose probe subprocess returns empty output because `ps`/`lsof` are denied by
  the same fence (this test does not touch `candidate.py`).
- The K/V diagnostic harness required by section 3a was written but **not run**
  (`runs/minicpm-prefill-rows-norm-composition/screens/composition_kv_check.py`):
  it compares all 16 frozen prompts' 84 K/V arrays for public vs the full
  candidate and public vs a pruning-only rebound-seam scratch check, plus seam
  hit counts and top1 agreement. Running it would not change the blocked
  verdict, so the TASK's "stop" instruction was honored instead of spending
  Metal time.

## Blocker (exact, measured)

TASK section 1a requires the worker to `git commit` on `task/<slug>` and to
create the paired collector's git worktrees. Both are refused by the launch
Seatbelt fence in this dispatch. Exact errors and probes are in
`runs/minicpm-prefill-rows-norm-composition/evidence/git-capability-probe.txt`:

```
fatal: Unable to create '.../EngineTailor/.git/worktrees/enginetailor-minicpm-prefill-rows-norm-composition/index.lock': Operation not permitted
error: unable to create temporary file: Operation not permitted
fatal: Unable to add (null) to database            # git hash-object -w
fatal: update_ref failed for ref 'refs/heads/task/probe-check': cannot lock ref ... Operation not permitted
```

Direct write probes to each path that root's fix a5e1ef11 grants for a linked
worktree (`.git/objects`, `.git/refs/heads/task`, `.git/logs/refs/heads/task`,
`.git/worktrees`) all return `errno 1 Operation not permitted`. The preflight at
`recovery-20261021/preflight/` passed because it chdir'd into a linked worktree
before constructing the agent; the measured fact here is that this launch's
fence has no shared-repository write grant. The inference that
`hmz_runtime.git_write_paths(Path.cwd())` returned `()` because the launcher
constructed the fence from a non-worktree cwd is **unverified** (`ps` is also
denied, so the launcher cwd could not be inspected).

Consequence: the candidate cannot be committed; the semantic collector binds a
commit; `paired.run`/`acceptance_runner` build detached source worktrees via
`git worktree add`. Therefore screens 3a/3b, semantic collection, the single
registered gain gate, the negative control and paired v3 were **not run**. No
latency, TTFT, decode, memory or correctness-admission number is reported
because none was measured.

## Decision, recipes and reopen

- Verdict: **STOP / PARKED / IMPLEMENTATION_BLOCKED** (not a falsified
  mechanism and not a correctness failure). No merge is requested; the worktree
  is clean at the dispatch base and the exact diff is archived for root.
- Recipes consulted: `minicpm-prefill-last-position-head` (precondition — the
  session consumes only the final logits row — holds; the narrowing is reused),
  `mlx-row-pruning-shape-fidelity` (informed the M=1 rounding risk and the
  full-gate-only admission rule), `rmsnorm-fused-kernel-substitution`
  (FP32-internal fused norm is a 1-ULP class change judged end to end, not by a
  bit-exact bar), `cross-backend-norm-rope-cast-parity` (MiniCPM's
  cast-before-weight-multiply boundary is retained for all non-multirow calls;
  the stock multirow substitution is the declared composition, gate v2 is the
  anchor). `recipe_outcomes` is intentionally omitted: an inconclusive Humanize
  STOP leaves them unassessed rather than inventing HELD/DID_NOT_HOLD without a
  measured gate (the handoff contract's designed waiver).
- Reopen trigger: a fence that grants this linked worktree's `objects`,
  `refs/heads/task`, `logs/refs/heads/task` and `worktrees` directories, or a
  root-provided commit path. Then reapply the archived patch, commit, run the
  K/V diagnostic, the cheap `gate_v2` screen, semantic collection, exactly one
  registered `gate_v2_final --mode=gain` and the negative control under the
  common Metal lock.
- Budget: ~35 min of the 150 min worker wall used; no GPU/Metal job was started.
  The dispatch deadline (2026-10-21T06:16:52Z) was not extended.

TASK-DONE minicpm-prefill-rows-norm-composition
