---
slug: qwen3-06b-m1pro-mlx-norm-rope-land-r2
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: public_candidate_batch_sequential_top1_agreement
metric_before: 0.96875
metric_after: 0.984375
metric_direction: higher
sla_target: 0.98
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: Exact archived RMSNorm+RoPE recovery reproduces main 126/128 and repairs public B4 from frozen 62/64 FAIL to fresh 63/64 PASS.
---

# RESULT — exact landing recovery for uniform MLX RMSNorm+RoPE

## Outcome

**ENABLE.** The sole authorized candidate was cleanly recovered from archived
commit `10825772632b825546847ad32e3dec2e8f6429ba`. The exact configured
positive gate prints `GATE PASS`, and the exact negative control prints
`CONTROL PASS`.

The public MLX default uniformly uses oracle-ordered RMSNorm and RoPE operation
and cast order. The neutral implementation remains runnable as
`public-baseline`. This is durable correctness substrate at cross-backend
numerical seams, so `strategic_merge: true`; it is not a performance `WIN`,
and no latency claim or next-candidate recommendation is made.

## Contract and fixed target

`.task-contract.json` was read before `TASK.md`. It is a v1 contract with
`warnings: []`, so no legacy ambiguity required resolution.

- Model: `Qwen/Qwen3-0.6B` at revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Hardware: Apple M1 Pro, 14-core GPU, 16 GiB unified memory, Metal 4
  (`applegpu_g13s` observed by the gate).
- Workload: official BF16, B=1 greedy `/no_think`, prompt 512, output 128,
  max-context 2048; frozen sequential B4 is four rows with prompt 64 and 16
  steps per row.
- Primary metric:
  `public_candidate_batch_sequential_top1_agreement`, higher is better, one
  repeat, exact correctness counts.
- Acceptance: main and B4 top-1 at least 98%, split-prefill and Paris green,
  and the negative control convicted.
- Budget: at most two hours, exactly one recovery candidate, and at most two
  full positive gates.

The supplied immutable venv was used with
`ANE_MODEL_DIR=Qwen/Qwen3-0.6B` and `TMPDIR=/tmp/ane-mlx`. No package was
installed, removed, or upgraded; stock site-packages were not modified. No
CUDA vendor probe was run.

## Evidence provenance and authority

Four events must not be conflated:

1. **Prior worker claim.** The archived
   `qwen3-06b-m1pro-mlx-norm-cache-parity` worker reported main `126/128`, B4
   `63/64`, split-prefill `2/2`, Paris PASS, and negative-control counts
   `0/128` and `0/64`. Its inherited `evidence/` files are historical
   artifacts from that run.
2. **Prior supervisor infrastructure failure.** The supervisor did not run
   its independent guard, smoke, or gate because the old verifier used the
   unavailable macOS Bash `mapfile` builtin. Main
   `1f54ebccf8309408530abad628755b083eba7b36` repaired only that portability
   problem. The prior candidate therefore was archived, not independently
   verified and merged.
3. **This recovery's fresh worker evidence.** This run independently executed
   smoke, focused MLX tests, the oracle guard, the exact positive command, and
   the exact negative-control command. Those fresh results are recorded below.
4. **Later supervisor outcome.** Independent supervisor verification and the
   eventual merge decision remain outside this worker's authority.

## Five-step decision protocol

### 1. MEMORY

`recipes/INDEX.md`, `EXPERIENCE.md`, the archived result, and its commit record
were consulted before applying the candidate.

- `cross-backend-norm-rope-cast-parity` is the exact archived lesson. Its
  preconditions hold: BF16 cross-backend comparison, formula-equivalent fused
  primitives, and a frozen first divergence before attention/cache. The recipe
  is carried unchanged from the archive.
- `rmsnorm-fused-kernel-substitution` contributes its reduction-order/top-1
  warning, but its CUDA/FlashInfer launch-bound preconditions do not hold.
- `residual-add-norm-fusion` and `qk-norm-rope-fusion-under-graph` are
  conditional CUDA/graph performance recipes; their performance preconditions
  do not hold.
- `sdpa-layout-dispatch` was already satisfied by the public MLX 4-D native-GQA
  path. `kv-write-fusion-combined-buffer` had no fused-buffer prerequisite,
  and archived fresh-cache/split-prefill checks were green.
- `projection-weight-fusion` remains a default-skip: exact-target projection
  variants moved the two judged stages in opposite directions, and this task
  explicitly forbids projection changes.

The recipe-level `WIN` class describes a transferable correctness mechanism.
This campaign result remains `ENABLE`.

### 2. EVIDENCE

The profiling skill was read before candidate work. This task is an exact
correctness packaging recovery with `noise_budget: exact correctness counts;
no latency claim`; it forbids a new optimization cycle. Consequently there is
no latency wall share or top-kernel claim to profile. The preregistered
recoverable headroom is the correctness deficit:

- neutral public baseline: main `126/128`, B4 rows
  `16,15,16,15 = 62/64 = 96.875%`, overall FAIL;
- uniform archived composition: main `126/128`, B4
  `63/64 = 98.4375%`, overall PASS.

The archived same-input differential named the numerical seam. At the first
layer input RMSNorm, stock MLX differed from the oracle in 254/1024 and
255/1024 BF16 values on the two frozen B4 mismatch probes, with max absolute
difference `0.0078125`. The oracle-ordered implementation was exact there.
Explicit oracle-ordered Q/K RMSNorm and RoPE similarly removed the
same-input operation-order differences before attention or cache.

Archived held-out prompt lengths `63,64,65,127,128,129,512` had selected
composition counts `16,16,16,16,16,16,15` out of 16, identical to the neutral
public counts. The recovery contract requested fresh reproduction of the
default gate and control, not a second held-out search.

### 3. HYPOTHESIS

Falsifiable recovery claim: if the exact archived source is applied without
drift on the pinned model, runtime, and hardware, the unchanged gate will
reproduce main `126/128`, improve B4 from the frozen neutral `62/64` to
`63/64`, retain split-prefill `2/2` and Paris, and the deliberately rolled
negative control will score `0/128` and `0/64`.

Any source conflict, different agreement count, held-out evidence drift,
protected-surface change, smoke/test failure, or control escape would falsify
the claim and force `STOP`/`FAIL`; no tuning was permitted.

### 4. TRY

Exactly one candidate was tried: a clean
`git cherry-pick 10825772632b825546847ad32e3dec2e8f6429ba`. It produced
recovery commit `9b2724c3e7721f176fa3e672337d4f48b9c2238f` on parent
`1f54ebccf8309408530abad628755b083eba7b36`, with no conflict.

Source-identity proof:

| Item | Archive | Recovery |
|---|---|---|
| Commit | `10825772632b825546847ad32e3dec2e8f6429ba` | `9b2724c3e7721f176fa3e672337d4f48b9c2238f` |
| Parent | `024a0466ec94d92be205c24e2bb2b407f03733f0` | `1f54ebccf8309408530abad628755b083eba7b36` |
| `mlx_runner.py` before blob | `8ee7a29a55d6a1d81d96d9c3c8000bf885819f11` | `8ee7a29a55d6a1d81d96d9c3c8000bf885819f11` |
| `mlx_runner.py` after blob | `11cb4e8d3f1e3bd70f7d6c2b9989cfbc5a7bd768` | `11cb4e8d3f1e3bd70f7d6c2b9989cfbc5a7bd768` |

The isolated `omoe/mlx_runner.py` binary/full-index diff SHA-256 is
`d7f5d52d8e4ab5dc8323b89c2687936da6daea763675296fafc1f83f348d6e61`
for both commits. Its stable patch-id is
`f18e183850887678ad9644f77690e97fecb614a0`. The carried recipe blob is
identical at `48f0e25d8f5437d9adcf8970c4c83ac9b73d9d18`; the final index blob in
both commits is `df66f5af8e7a78f3d204e2686a7bc389d7747d52`.

Every runnable MLX variant remains named and carries an inline `VERDICT`
docstring:

| Variant | Retained verdict |
|---|---|
| `public` | MERGED/default: uniform norm+RoPE, main 126/128, B4 63/64 |
| `public-baseline` | KEPT neutral baseline, main 126/128, B4 62/64 |
| `oracle-rmsnorm` | KEPT default-OFF; B4 64/64 but held-out 512 regressed 15/16 to 14/16 |
| `oracle-rope` | REJECTED default-OFF; B4 stayed 62/64 and held-out 128 regressed |
| `oracle-norm-rope` | KEPT alias for the selected uniform composition |
| `fused-qkv-all` | REJECTED; main fell to 125/128 |
| `fused-gate-up-all` | REJECTED; B4 stayed 62/64 |
| `fused-qkv-gate-up-all` | REJECTED; main fell to 125/128 |
| `fused-qkv-short-context` | REJECTED as gate-tailored despite green judged cases |

The last four projection variants are inherited history and were not retried
or modified by this recovery.

### 5. JUDGE

The hypothesis is reproduced exactly, so the worker verdict is **ENABLE**.
The selected composition is default-on and strategically mergeable subject to
the supervisor's independent verification. `win_bar_met: false` reflects that
this is not a latency/performance `WIN`; the configured correctness SLA itself
is green.

## Fresh validation

### Mechanical and focused checks

- Initial `python -m omoe.smoke` before recovery: **SMOKE PASS**.
- `python -m omoe.smoke` immediately after the cherry-pick:
  **SMOKE PASS**, including the carried recipe schema.
- Final smoke after recovery report packaging: **SMOKE PASS**.
- `python -m pytest tests/test_gate_mlx.py tests/test_bench_mlx_stock.py -q`:
  **25 passed in 0.12s**.
- `orchestrate/guard.py task/qwen3-06b-m1pro-mlx-norm-rope-land-r2
  --worktree <this-worktree>`: **PASS — judges and oracle untouched**.
- `git diff --check` against dispatch base: **PASS**.

Smoke's FlashInfer entries were expected optional CUDA-backend skips; all
required MLX imports and focused tests passed.

### Exact positive gate

Command:

```bash
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048
```

Fresh result:

- Main teacher-forced: `126/128 = 98.4375%`, PASS.
- Sequential B4: `63/64 = 98.4375%`, PASS.
- Split-prefill: `2/2`, PASS.
- Paris: `The capital of France is **Paris**.`, PASS.
- Final line: **`GATE PASS top1=126/128`**.

The gate emitted timing samples
`[21.299253, 23.460202, 20.194875, 20.218423, 20.770839]` ms/token and median
`20.770839` ms/token. They are unpaired incidental output and are not used for
a latency claim.

### Exact negative control

The exact gate command above with `--negative-control` produced:

- negative teacher-forced: `0/128`;
- negative sequential B4: `0/64`;
- final line: **`CONTROL PASS: deliberately rolled candidate logits were
  convicted by both teacher-forced stages`**.

## Changed files and cost

Relative to dispatch base `1f54ebc`, the branch changes:

- `omoe/mlx_runner.py`: exact archived candidate-side norm/RoPE adapters,
  selection, variants, and verdicts;
- `recipes/cross-backend-norm-rope-cast-parity.md` and `recipes/INDEX.md`:
  exact archived transferable lesson and index entry;
- `RESULT.md`: this recovery's report, replacing the inherited prior report;
- `evidence/baseline_gate.log`, `boundary_matrix.jsonl`, `final_gate.log`,
  `first_divergence.md`, `mismatch_positions.jsonl`, and
  `negative_control.log`: unchanged historical artifacts carried by the
  archived source commit and explicitly not presented as fresh evidence.

No PyTorch oracle, gate, workload builder, prompt, threshold, denominator,
harness, benchmark, profile, verifier, projection, attention, cache semantic,
test, or stock dependency file changed.

Cost was approximately ten minutes wall-clock: one of one allowed recovery
candidates, one of two allowed full positive-gate invocations, one negative
control, and no dependency or vendor mutation. This is within the two-hour
budget.

Independent supervisor verification and merge outcome remain pending and
outside this worker report.

TASK-DONE qwen3-06b-m1pro-mlx-norm-rope-land-r2
