# READING-RULES — minicpm5-wf-probe-8 (issue #252, round 29)

Written and committed **before** any number in this run exists. The verdict
table in `RESULT.md` is scored against this file, and edits after the first
measurement are amendments, labelled as such.

## The question (from the owner, round 29)

Make the ANE wavefront pass the registered gate while keeping a ≥20% prefill
gain, or STOP with the mechanism. Attribution first, implementation later; no
large-scale implementation this round. The three named fix paths are
(a) mixed precision, (b) hybrid placement, (c) residual correction.

Settled history this run cites and does not re-measure: probe-2 (schedule,
overlap, bit-exact `gpu_k2`), probe-3 (residency), probe-4 (int8 decision,
layer-20 numerics), probe-5 (42-program residency and −32.53% timing), probe-6
(rotation cost bounded at ~1.2 points end-to-end, divergence deterministic),
probe-7 (real int8 ANE wavefront free-running output is non-language on both
long cells; `gpu_k2` token-identical to baseline on all 16 cases).

## Stage A — per-layer attribution table

On the captured production MLP inputs of `retrieve-en-exception` (T=2029, the
probe-1/probe-4 convention), per layer, against the FP64 oracle of the exact
stored weights (`probe_common.fp64_mlp`):

- `gpu_bf16_rel_rmse` — the incumbent GPU BF16 MLP (MLX), per layer;
- `ane_fp16_rel_rmse`, `ane_int8_rel_rmse` — the real ANE programs exactly as
  shipped in probe-5/7 (fixed `s_in = s_down = 8`, PAD 1024, K-split down);
- `budget = 1.05 × max(gpu_bf16_rel_rmse, ane_fp16_rel_rmse)` and
  `x_budget = ane_int8_rel_rmse / budget` (probe-4 §2's convention);
- overflow diagnostics: captured input absmax × 2^8, and the FP32-computed
  intermediate maxima (`256·g`, `256·u`, `256·silu(g)·u`), each against the
  FP16 ceiling 65504; NaN/Inf counts in ANE outputs; worst-row relative
  error; row-error concentration (share of squared error in the worst
  1% / 10% of rows).

The capture is the production prefill's own activations, so the table isolates
the ANE program's error from trajectory drift. The two readings the table
distinguishes:

- **H1 — a few layers amplify.** A small set of layers carries `x_budget` far
  above the median layer. Fix paths that replace few layers ((a), (b)) are
  cheap; the worst-first search in stage B is short.
- **H2 — uniform, compounding.** `x_budget` is similar across layers and the
  end-to-end failure is the 42-layer composition. (a) and (b) then have to
  replace most layers, and their cost arithmetic decides.

The table reports both the per-layer rows and the worst:median ratio; which
reading holds is stated from the numbers, not pre-judged.

## Stage B — configuration evaluations

A per-layer map `layer → {gpu, ane_fp16, ane_int8}` run on the real K=2
wavefront (probe-2's schedule and pinned k/v path, probe-7's harness lineage).

**Validity conditions** — checked first; their failure voids the *run*, and
the receipt says so instead of reporting candidate numbers:

- V1: the all-int8 map reproduces probe-7 — the 14 short cases bit-identical
  to baseline, both long cells failing `unreadable()` free-running;
- V2: the all-GPU map reproduces probe-7's attribution — KV and logits
  bit-exact against the production prefill on both long cells;
- V3: `full`-arm sentinel drift within the run < 2% (probe-5's discarded-cell
  rule), swapouts flat across every stage, `device_stop_reason: null`, both
  Metal locks held.

**Gate-admissibility prediction**, derived from the registered floors and the
verified length-gating (probe-7: the 14 sub-1024-token cases are bit-identical
across arms, so they contribute baseline's matched counts, zh 136/138 and en
220/220 from probe-4's `gate-baseline.json`):

- stability layer: teacher-forced top-1 on the long cells, needs
  **zh ≥ 30/33 and en ≥ 39/42** (which yields zh 166/171, en 259/262, overall
  ≥424/433 — the arithmetic is re-verified in the receipt);
- semantic layer: free-running greedy text on both long cells passes
  `gate_semantic_agent.unreadable()` mechanically **and** preserves the case's
  required facts on the reviewer's reading, recorded per case with excerpts.

A config is **predicted gate-admissible** iff both hold. This is a prediction
of the registered gate from the two cells the lever can touch, not a
substitute for running it; the implementation plan names the real gate run as
its acceptance step.

**Win retention**: wavefront vs `full` on `retrieve-en-exception`, medians of
6 interleaved rounds with arm order rotated per round (probe-5's discipline);
the config keeps the win iff the median is ≤ −20%. Every round is reported.

**Residency**: machine-wide page ledger (wired, free, inactive, compressor,
swapouts) at boot, after the engine, after all programs with one predict each,
and after the run. Zero swapouts is required; compressor growth is recorded as
a cost, per probe-5/6.

## Stage C — residual-correction feasibility

From stage A's row-error concentration, no new device run: if a small fraction
of rows carries most of the squared error, a GPU correction of those rows
costs ≈ that fraction of a full GPU MLP and the implied prefill gain is
stated; otherwise the correction is a full GPU MLP per corrected layer —
which is the work the wavefront exists to remove — and path (c) closes on
arithmetic. Both branches of this rule are decided by stage A numbers.

## Verdict

- **GO**: at least one configuration is predicted gate-admissible and retains
  ≥20%. RESULT then carries the implementation plan (what to wire, what the
  acceptance run is) for the owner's approval. No implementation this round.
- **STOP**: no such configuration exists, with the mechanism named per path —
  which path dies, of what, measured where.

Numbers go in the receipt as measured. A candidate failing an admissibility
rule is reported as failing; the rules are not tuned around a result.
