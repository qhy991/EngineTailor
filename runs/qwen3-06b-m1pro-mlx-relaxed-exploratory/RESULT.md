---
slug: qwen3-06b-m1pro-mlx-relaxed-exploratory
verdict: KEEP
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: synchronized_decode_ms_per_token
metric_before: 16.438178
metric_after: 15.400977
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_stage1: 126/128
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: Memoizing the accepted parity seams' recomputed RoPE tables cut synchronized runner decode 6.310% with every gate count identical; archive-only, and the contract's stock product denominator is structurally unreachable from the permitted change surface.
---

# Result: Qwen3-0.6B MLX relaxed-host exploratory optimization

## Decision

`KEEP`, default OFF, archive-only. One candidate cleared the unchanged gate and
beat the same-session baseline by **6.310%**, above the pre-registered 5% bar.

**This is not a product speedup claim.** Two independent reasons, both stated
before any numbers below are read:

1. `integration_policy: archive_only` and the relaxed-host framing forbid it.
2. **The contract's own primary metric cannot be moved from the permitted
   change surface.** `source_change_paths` is `omoe/mlx_runner.py`, but the
   contract's `benchmark_command` is `omoe.bench_mlx_stock`, which by design
   *"installs no variants"* (`omoe/bench_mlx_stock.py:185`) and drives the
   untouched `mlx_lm.generate.generate_step`. No edit to `mlx_runner.py` can
   change that number by any amount. The 6.310% is measured on the
   synchronized `MlxRunner` path — the path the gate actually verifies — and is
   reported as such. This is a contract defect to resolve before any successor
   task, not something the worker could measure around. See **Contract
   findings** below.

## Correction to this task's headroom citation

The contract cites *"prior MLX stock exact-stream profiling"* whose denominator
was `79.386327 ms/token`. **That denominator is superseded and should not be
carried forward.** Commit `b09138f` ("mlx: time stock generation on its exact
stream") is already on this branch's base, and the same untouched command now
measures `9.396356 ms/token`. The 8.4x gap was a *measurement artifact* — the
old harness timed the wrong stream — not host contention, which is how it was
partly characterized at the time. The stream-reconcile run had already
converged on `10.670465`; this session's `9.396356` is consistent with it.

## Five-step decision protocol

### 1. MEMORY

Recipes consulted (`recipes/INDEX.md`), and whether each held here:

- `cross-backend-norm-rope-cast-parity` (WIN) — **held, and is the direct
  ancestor of this work.** It is what installed the explicit RMSNorm/RoPE
  seams that the accepted `public` default runs. This task measured the
  *performance tax* those parity seams charge, and removed it without touching
  their numerics.
- `rmsnorm-fused-kernel-substitution` (WIN, launch-bound) — **held as a
  mechanism, inverted in direction.** It predicts launch-bound norm work is
  recoverable; here the accepted default had gone the *other* way (fused
  `mx.fast.rms_norm` → 9 explicit ops) for parity, so the recoverable role was
  recompute inside the seam rather than a kernel swap.
- `qk-norm-rope-fusion-under-graph` (CONDITIONAL) — **held.** It warns the
  fused-kernel payoff at B=1 is ~1% because GPU-busy share is small. Consistent
  with what was found: the win came from host dispatch, not GPU work.
- `residual-add-norm-fusion` (CONDITIONAL) — **precondition not met, skipped.**
  It requires checking gap exposure first; the launch count alone is not
  removable wall evidence.
- `attention-decode-kernel-swap` (ANTI) — **default-skipped**, preconditions
  unchanged. Attention is ~2% at short-context B=1 and no independent Metal
  attention share was measured here.
- `projection-weight-fusion` (CONDITIONAL) — **skipped, and its warning is
  already confirmed on this target.** "Keep unfused oracle — wider BF16 GEMM is
  not universally bit-exact" matches the recorded `fused-qkv-all` rejection
  (main 126/128 → 125/128).

`EXPERIENCE.md` held too: no already-losing candidate was re-run. The
judge-tailored `fused-qkv-short-context` composition was not reused.

### 2. EVIDENCE

**Environment.** SoundMind venv `$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv`,
Python 3.11.2, MLX 0.31.2, mlx-lm 0.31.3, torch 2.12.1, macOS-26.0-arm64,
Apple M1 Pro `applegpu_g13s`, 16 GiB unified. Model manifest sha256
`042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840` at the
pinned revision. No package was installed, upgraded, or mutated.

**Contracted relaxed stock baseline** (exact `benchmark_command`, unedited):

| sample | post-first ms/token | TTFT ms | e2e ms |
|---:|---:|---:|---:|
| 1 | 9.385508 | 206.124125 | 1398.083667 |
| 2 | 9.405322 | 206.350584 | 1400.826459 |
| 3 | 9.383197 | 211.526458 | 1403.192417 |
| 4 | 9.396356 | 201.719042 | 1395.056250 |
| 5 | 9.412717 | 202.339625 | 1397.754667 |
| **median** | **9.396356** | **206.124125** | **1398.083667** |

All five raw samples reported; no outlier removed. Artifact:
`evidence/relaxed-stock.json`.

**Host contamination — reported in full, as the contract requires.** Sampled
every 5 s throughout (`evidence/host-during-baseline.txt`, 86 samples;
`evidence/host-during-candidates.txt`, 27 samples):

| phase | 1-min load avg (min/median/max) | top foreign process, median %CPU (max) |
|---|---|---|
| baseline | 3.92 / 5.47 / 9.58 | `mediaanalysisd` 108.7 (572.7); `apfsd` 50.9 (68.5) |
| candidates | 3.92 / 4.77 / 6.77 | `mediaanalysisd` 107.9 (301.3); `apfsd` 52.9 (65.1) |

Also continuously present: `claude` (this agent), `Codex` helpers, `mds`,
`spindump`. `pmset -g therm` recorded no thermal or performance warning.
**The host was materially contended for the entire session** — this run would
not have been admitted by the quiescence sidecar that blocked
`qwen3-06b-m1pro-mlx-exact-v2-quiescent`.

**The headline exploratory finding is that it did not matter.** Despite
~108% median foreign CPU, the stock median spread was **0.32%**
(9.383197–9.412717) and every runner-path median landed within 1.4%. A
`public` re-measure at the *end* of the candidate block differed from the
opening one by **0.100%** (16.428271 → 16.411808). On this target, CPU-side
host contention did not perturb the GPU decode measurement at the resolution
this task needed. That is a calibration result the quiescence policy should
weigh; it is **not** a claim that quiescence is unnecessary in general, and it
is one session on one host.

**Bottleneck named before any code was written** (`omoe.profile_mlx`,
`evidence/profile-runner-public.json`), runner path, `public` variant:

| role | ms/token | share |
|---|---:|---:|
| `async_schedule` | 12.188044 | 61.27% |
| `sync_wait` | 4.017297 | 20.20% |
| `lazy_graph_build` | 3.678404 | 18.49% |
| **host/control zero-cost ceiling** | **15.873677** | **79.80%** |

Phase-share reconciliation `1.000000000000`. The decode step is
**host dispatch / graph-construction bound, not GPU bound** — sync wait is only
a fifth of the wall. Op-count reduction is therefore the indicated lever, and
no kernel or new dependency is warranted.

The specific recoverable role: the accepted `public` seams replace
`mx.fast.rms_norm` and `mx.fast.rope` with explicit op sequences for cast/order
parity. The RoPE seam re-derives `arange`, `inv_freq`, the outer product, a
concat, `cos`, and `sin` on **every** call — 56 rope calls per model call,
7,168 per request — although all of it depends only on position and the
layer's frozen `base`/`scale`. The RMSNorm seam re-casts `weight` to FP32 on
all 113 norm calls per model call.

### 3. HYPOTHESIS

1. Memoizing the position-only RoPE tables removes a large share of the
   dispatch-bound wall and is **bit-identical**, so gate counts will be
   unchanged rather than merely above threshold.
2. Memoizing the RMSNorm FP32 weight cast is also bit-identical but will be
   near-worthless, because one cheap cast sits next to the norm's own FP32
   reduction.

Both were supported.

### 4. TRY

Three candidates, all in `omoe/mlx_runner.py` only, all reuse-first (public
MLX array ops; no custom kernel, no new dependency), all added as *new*
selectable variants leaving the accepted `public` default byte-for-byte
unchanged on its own code path.

Bit-identity was proven **before** spending a gate
(`evidence/check_cached_seam_identity.py`): each memoized seam was driven
against its oracle-ordered original on synthetic inputs, including a decode
offset sweep crossing the 1024-row table-growth boundary, requiring bit-equal
outputs. Result: `BIT-IDENTITY PASS`, 17 RoPE cases and 9 RMSNorm cases.

Same-session A/B, contract-shaped (`warmup=2`, `repeats=5`, fresh cache per
sample), all raw samples, no outlier removal (`evidence/candidate-ab.log`):

| variant | raw ms/token | median | vs opening `public` |
|---|---|---:|---:|
| `public` (open) | 16.428271, 16.335284, 16.397373, 16.570220, 16.435683 | 16.428271 | — |
| **`cached-norm-rope`** | 15.443172, 15.376242, 15.474887, 15.413438, 15.469011 | **15.443172** | **−5.996%** |
| `cached-rope-tables` | 15.504858, 15.469946, 15.489536, 15.504574, 15.396748 | 15.489536 | −5.714% |
| `cached-norm-weight` | 16.386753, 16.381298, 16.360640, 16.433113, 16.605203 | 16.386753 | −0.253% |
| `public` (close, drift) | 16.380509, 16.464663, 16.515771, 16.411808, 16.410865 | 16.411808 | −0.100% |

The isolations settle attribution: **the RoPE table rebuild is the entire
lever** (−5.714% alone), and the RMSNorm weight cast is not one (−0.253%
against 0.100% measured drift — inside noise, reported as a reject).

### 5. JUDGE

**Unchanged gate**, candidate selected through its designed
`--candidate-variant` flag. No threshold, prompt, trajectory, oracle, or
workload argument was touched.

| stage | `public` (guardrail) | `cached-norm-rope` (candidate) |
|---|---|---|
| teacher-forced | 126/128 = 98.438% PASS | **126/128 = 98.438% PASS** |
| sequential B=4 | 63/64 = 98.438% PASS | **63/64 = 98.438% PASS** |
| split-prefill | 2/2 PASS | **2/2 PASS** |
| Paris probe | PASS | **PASS** |
| verdict | `GATE PASS` | **`GATE PASS`** |
| gate timing median | 16.438178 ms/token | **15.400977 ms/token** |
| peak memory | 1.601 GiB | 1.774 GiB |

Candidate gate samples: `[15.345059, 15.364198, 15.400977, 15.431728,
15.409948]`. Guardrail gate samples: `[16.425153, 16.522983, 16.438178,
16.522676, 16.426734]`.

Every correctness count is **identical**, not merely above threshold — the
signature of an algebraically-identical change, matching the unit check.

**Negative control** (`--negative-control`, candidate variant):
`negative_teacher_forced 0/128 FAIL`, `negative_batch 0/64 FAIL`,
`CONTROL PASS` — the gate can still convict a corrupted candidate.

**Win-bar arithmetic.** Back-to-back gate timing, same session, same tool:
16.438178 → 15.400977 = **−6.310%**. Independent bench A/B: 16.428271 →
15.443172 = **−5.996%**. Measured session drift 0.100%. Both exceed the 5% bar
by ~20x the drift. Bar **met** — on the synchronized runner path, with the
scoping caveat stated at the top.

## Contract findings (for the orchestrator, before any successor task)

1. **Unreachable primary metric.** `source_change_paths: omoe/mlx_runner.py`
   combined with `benchmark_command: omoe.bench_mlx_stock` is unsatisfiable:
   the stock bench deliberately installs no variant. A successor that wants a
   *product* number must either add
   `omoe/bench_mlx_product_ab.py`'s external-candidate module
   (`omoe.mlx_candidate_*`, the pre-registered `omoe.mlx_candidate.v1` hook) to
   `source_change_paths`, or set the benchmark to `omoe.bench_mlx`.
2. **Stale headroom citation.** The `79.386327 ms/token` denominator is a
   superseded measurement artifact (see above). Cell 11's stored numbers should
   be re-based on `9.396356`.
3. **Broken `.task-base`.** This worktree's `.task-base` contains the main
   worktree *path*, not a commit-ish, so `orchestrate/guard.py --worktree .`
   fails closed with `invalid .task-base`. I did **not** edit it — repairing
   the verifier's own input from inside the worktree would defeat it. Run
   `python -m orchestrate.guard task/qwen3-06b-m1pro-mlx-relaxed-exploratory`
   (merge-base fallback, base `6334466`), which reports
   `guard: PASS — judges and oracle untouched by this branch`.
4. **Relaxed-vs-quiescent calibration.** A contended host produced 0.32%
   spread here. Before spending another sidecar deadline, consider whether the
   admission policy is calibrated against the *reconciled* stream timing rather
   than the artifact-era variance.

## Validation

- pre-edit `python -m omoe.smoke`: **PASS**
- post-edit `python -m omoe.smoke`: **PASS** (incl. recipe schema)
- focused tests `tests/test_gate_mlx.py tests/test_bench_mlx_stock.py
  tests/test_bench_mlx_product_ab.py tests/test_profile_mlx_stock.py`:
  **67 passed**
- bit-identity unit check: **PASS**
- positive gates: **2 / 2** budget (candidate + guardrail), both `GATE PASS`
- negative controls: 1, `CONTROL PASS`
- candidates: **3 / 3** budget
- `git diff --check`: clean
- `orchestrate/guard.py` (merge-base): **PASS**

No oracle, gate semantics, threshold, prompt, workload argument, negative
control, stock benchmark, or site-package file was changed. The default variant
remains `public`; all three new variants are opt-in and every one is kept
runnable with a VERDICT docstring per AGENTS.md §6.

## Kept variants

| variant | verdict | why |
|---|---|---|
| `cached-norm-rope` | KEPT, ARCHIVE-ONLY | gated winner, −6.310%, all counts identical |
| `cached-rope-tables` | KEPT, NOT GATED | −5.714%; carries the whole lever; spent no gate budget |
| `cached-norm-weight` | KEPT, REJECTED AS LEVER | −0.253% vs 0.100% drift; the isolation that proves attribution |

## Recipe

Drafted `recipes/parity-seam-table-memoization.md` (+ `INDEX.md` line): *a
cross-backend parity seam that replaces a fused kernel with explicit ops also
converts position-only constants into per-call recompute; on a dispatch-bound
step, memoizing them bit-exactly is free wall-time.* Smoke validates the
schema. **Note for curation:** `recipes/` is outside this contract's
`source_change_paths`; it is committed because AGENTS.md §5 makes the draft a
worker duty. Drop it if you read the contract more strictly.

## Cost

~1h wall; 3 candidates (cap 3); 2 positive gates (cap 2); 1 negative control;
1 stock baseline; 1 profile; 1 four-arm A/B block. Within the ≤4h budget.

TASK-DONE qwen3-06b-m1pro-mlx-relaxed-exploratory
