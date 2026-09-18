---
slug: qwen3-06b-m1pro-mlx-norm-rope-land-r3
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
summary: Exact archived RMSNorm+RoPE recovery keeps main at 126/128 and freshly repairs public B4 from 62/64 FAIL to 63/64 PASS.
---

# RESULT — fresh r3 landing recovery for uniform MLX RMSNorm+RoPE

## Outcome

**ENABLE.** The sole authorized source-identical recovery was applied without
conflict. The recovered `omoe/mlx_runner.py` has the required blob
`11cb4e8d3f1e3bd70f7d6c2b9989cfbc5a7bd768`. Fresh r3 evidence reproduces
the frozen neutral baseline and every required candidate count:

| Stage | Neutral baseline | Uniform `public` |
|---|---:|---:|
| Main teacher-forced | 126/128 PASS | 126/128 PASS |
| Sequential B4 | 62/64 = 96.875% FAIL | 63/64 = 98.4375% PASS |
| Split-prefill | 2/2 PASS | 2/2 PASS |
| Paris | PASS | PASS |
| Overall | GATE FAIL | **GATE PASS** |

The exact negative control is `0/128` on main and `0/64` on B4 and prints
`CONTROL PASS`. The seven held-out prompt lengths also freshly preserve every
neutral agreement count. This is durable correctness substrate, not a
performance `WIN`; no latency claim or next-candidate recommendation is made.

## Contract and fixed target

`.task-contract.json` was read before `TASK.md`. It is a v1 contract with
`warnings: []`, so there is no legacy ambiguity.

- Model: `Qwen/Qwen3-0.6B` at revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Hardware: Apple M1 Pro, 14-core GPU, 16 GiB unified memory, Metal 4;
  the gate reported `applegpu_g13s`.
- Workload: official BF16, B=1 greedy `/no_think`, prompt 512, output 128,
  max-context 2048; frozen sequential B4 is four prompt-64 rows with 16
  teacher-forced steps each.
- Primary metric:
  `public_candidate_batch_sequential_top1_agreement`, higher is better, one
  repeat, exact correctness counts.
- Acceptance: unchanged default gate with main and B4 at least 98%,
  split-prefill and Paris PASS, and the negative control convicted.
- Budget: at most two hours, exactly one source-identical recovery candidate,
  and at most two full positive gates.

The immutable venv
`$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv` was used with
`ANE_MODEL_DIR=Qwen/Qwen3-0.6B`, `TMPDIR=/tmp/ane-mlx`, and the shared Metal
lock. No package was installed, removed, or upgraded; stock site-packages were
not modified. No CUDA vendor probe was run.

## Evidence provenance and authority

The evidence chain is deliberately separated:

1. The archived `qwen3-06b-m1pro-mlx-norm-cache-parity` worker at
   `10825772632b825546847ad32e3dec2e8f6429ba` first claimed main `126/128`,
   B4 `63/64`, split-prefill `2/2`, Paris PASS, control `0/128 + 0/64`, and
   unchanged held-out counts.
2. Its supervisor never reached an independent gate because the verifier used
   Bash-4-only `mapfile`. The branch was archived rather than verified and
   merged.
3. The archived r2 recovery at
   `9b2724c3e7721f176fa3e672337d4f48b9c2238f` reproduced the same worker
   counts, but its supervisor again stopped before an independent gate because
   of Bash-3.2-unsafe empty-array expansion under `set -u`.
4. `EXPERIENCE.md`'s dated correction supersedes the misleading auto-written
   campaign-merge labels: neither earlier ENABLE was independently accepted;
   current dispatch main remained the neutral `62/64` path. Verifier-only
   repairs `1f54ebc` and `0da5847` are present in the r3 dispatch base.
5. This r3 run independently executed a fresh neutral baseline, source
   recovery, smoke/tests, held-out comparison, exact positive gate, exact
   negative control, and protected-path guard. Those results are the worker
   evidence below.
6. The later deterministic supervisor verification and merge outcome remain
   outside this worker's authority and are still pending after `TASK-DONE`.

The carried `evidence/first_divergence.md` and
`evidence/mismatch_positions.jsonl` are explicitly marked as archived
mechanism evidence from the original worker. They are not presented as fresh
r3 acceptance evidence.

## Five-step decision protocol

### 1. MEMORY

`recipes/INDEX.md`, `EXPERIENCE.md`, the archived r2 `RESULT.md`, and its
`commits.txt` were consulted before recovery.

- Exact-target experience says the neutral MLX path is main `126/128`, B4
  `62/64`, and that projection remedies are the only genuine STOP. Projection
  and judge-aware short-context QKV routing were therefore default-skipped, as
  the task also requires.
- `cross-backend-norm-rope-cast-parity` is the archived exact mechanism:
  formula-equivalent BF16 RMSNorm/RoPE implementations can differ at cast and
  operation-order seams. Its target preconditions hold. The draft is carried
  byte-for-byte from the archive and is not a new r3 lesson.
- `rmsnorm-fused-kernel-substitution` contributes the reduction-order/top-1
  warning, but its CUDA/FlashInfer launch-bound preconditions do not hold on
  Apple MLX.
- `qk-norm-rope-fusion-under-graph` is numerically relevant but its CUDA-graph
  performance preconditions do not hold.
- `projection-weight-fusion` remains a default-skip because wider BF16
  projections are not universally bit-exact and exact-target projection
  attempts already failed.
- `residual-add-norm-fusion` and
  `fp8-b1-stage1-razor-rejects-faithful-fusion` have CUDA/FP8 preconditions
  that do not hold for this official-BF16 correctness recovery.

### 2. EVIDENCE

The `omoe-profiling` skill was read before candidate work. This is not a
latency optimization task: the contract says `exact correctness counts; no
latency claim`, fixes the only candidate, and forbids a new optimization
cycle. Consequently a wall-share, top-kernel, nsys, or ncu claim would be
inapplicable rather than evidence. The measured headroom is the frozen
correctness deficit: one additional B4 agreement is needed to move
`62/64 = 96.875%` to `63/64 = 98.4375%`.

The fresh pre-change command in `evidence/baseline_gate.log` reproduced:

- main `126/128`, PASS;
- B4 rows aggregating to `62/64`, FAIL;
- split-prefill `2/2`, PASS;
- Paris PASS;
- final `GATE FAIL`.

The source conflict check found the exact archived pre-image:

`8ee7a29a55d6a1d81d96d9c3c8000bf885819f11`.

No candidate path had changed since the archived patch parent, so the complete
archived commit applied cleanly. No projection, attention, cache, oracle,
gate, workload, harness, benchmark, profile, or verifier semantic file is in
the branch diff.

### 3. HYPOTHESIS

Falsifiable recovery claim: applying the exact archived source on the pinned
model, runtime, and hardware will keep main at `126/128`, move only the frozen
B4 metric from `62/64` to `63/64`, retain split-prefill `2/2` and Paris, keep
all seven held-out neutral counts, and make the deliberately rolled control
score exactly `0/128` and `0/64`.

Any source conflict, blob drift, different correctness count, held-out
regression, protected-path change, smoke/test failure, or control escape would
force `STOP`/`FAIL`. The remedy would not be adjusted after observing a count.

### 4. TRY

Exactly one candidate was tried:

```text
git cherry-pick 9b2724c3e7721f176fa3e672337d4f48b9c2238f
```

It applied with no conflict and produced r3 recovery commit
`86d0bc9aef7da2bc87e56309d3173c88f14a0fc8` on dispatch base
`638962e8fc30d1dbb903b02b25a9daf0a025dd8a`.

Source-identity proof:

| Item | Archived candidate | Fresh r3 recovery |
|---|---|---|
| Source commit | `9b2724c3e7721f176fa3e672337d4f48b9c2238f` | `86d0bc9aef7da2bc87e56309d3173c88f14a0fc8` |
| `mlx_runner.py` before blob | `8ee7a29a55d6a1d81d96d9c3c8000bf885819f11` | `8ee7a29a55d6a1d81d96d9c3c8000bf885819f11` |
| `mlx_runner.py` after blob | `11cb4e8d3f1e3bd70f7d6c2b9989cfbc5a7bd768` | `11cb4e8d3f1e3bd70f7d6c2b9989cfbc5a7bd768` |
| Stable isolated patch-id | `f18e183850887678ad9644f77690e97fecb614a0` | `f18e183850887678ad9644f77690e97fecb614a0` |
| Full-index diff SHA-256 | `d7f5d52d8e4ab5dc8323b89c2687936da6daea763675296fafc1f83f348d6e61` | `d7f5d52d8e4ab5dc8323b89c2687936da6daea763675296fafc1f83f348d6e61` |

The carried recipe and index output blobs are also unchanged at
`48f0e25d8f5437d9adcf8970c4c83ac9b73d9d18` and
`df66f5af8e7a78f3d204e2686a7bc389d7747d52`.

Every runnable MLX variant remains named with an inline `VERDICT` docstring:

| Variant | Retained verdict |
|---|---|
| `public` | MERGED/default: uniform norm+RoPE; main 126/128, B4 63/64 |
| `public-baseline` | KEPT neutral baseline; main 126/128, B4 62/64 |
| `oracle-rmsnorm` | KEPT default-OFF; B4 64/64 but held-out 512 regressed |
| `oracle-rope` | REJECTED default-OFF; B4 stayed 62/64 and boundary 128 regressed |
| `oracle-norm-rope` | KEPT alias for the selected uniform composition |
| `fused-qkv-all` | REJECTED; main fell to 125/128 |
| `fused-gate-up-all` | REJECTED; B4 stayed 62/64 |
| `fused-qkv-gate-up-all` | REJECTED; main fell to 125/128 |
| `fused-qkv-short-context` | REJECTED as gate-tailored despite green judged cases |

The projection variants are inherited history; they were not retried or
modified by r3.

### 5. JUDGE

The exact hypothesis is reproduced, so the worker verdict is **ENABLE**.
The uniform composition is default-on and strategically mergeable subject to
the supervisor's independent verification. `win_bar_met: false` records that
this is not a performance `WIN`; the configured correctness SLA itself is
green. There is no second candidate and no continuation recommendation.

## Fresh validation

### Mechanical and focused checks

- Initial `python -m omoe.smoke` before recovery: **SMOKE PASS**.
- Required blob proof before candidate testing:
  `11cb4e8d3f1e3bd70f7d6c2b9989cfbc5a7bd768`.
- `python -m omoe.smoke` immediately after recovery: **SMOKE PASS**, including
  the carried recipe schema.
- `python -m pytest tests/test_gate_mlx.py tests/test_bench_mlx_stock.py -q`:
  **25 passed in 0.10s**.
- Fresh read-only held-out comparison at prompt lengths
  `63,64,65,127,128,129,512`: `public-baseline` and selected `public` both
  scored `16,16,16,16,16,16,15` out of 16. The final summary is
  `"preserved": true` in `evidence/boundary_matrix.jsonl`.
- `orchestrate/guard.py
  task/qwen3-06b-m1pro-mlx-norm-rope-land-r3 --worktree <this-worktree>`:
  **PASS — judges and oracle untouched**.
- Final smoke after evidence/report packaging: **SMOKE PASS**.
- `git diff --check` against the dispatch base: **PASS**.

Smoke's missing FlashInfer entries are expected optional CUDA-backend skips;
all required MLX imports and focused tests passed.

### Exact positive gate

Command:

```bash
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048
```

Fresh result in `evidence/final_gate.log`:

- Main teacher-forced: `126/128 = 98.4375%`, PASS.
- Sequential B4: `63/64 = 98.4375%`, PASS.
- Split-prefill: `2/2`, PASS.
- Paris: `The capital of France is **Paris**.`, PASS.
- Final line: **`GATE PASS top1=126/128`**.

The gate emitted five timing samples
`[27.489296, 26.906046, 27.707443, 28.810167, 29.85547]` ms/token and median
`27.707443` ms/token. Baseline and candidate timing were unpaired and visibly
noisy; these incidental values are not the task metric and support no latency
claim.

### Exact negative control

The same command with `--negative-control`, recorded in
`evidence/negative_control.log`, produced:

- negative teacher-forced: `0/128`;
- negative sequential B4: `0/64`;
- final line: **`CONTROL PASS: deliberately rolled candidate logits were
  convicted by both teacher-forced stages`**.

## Changed files, recipe provenance, and cost

Relative to dispatch base, the branch changes only:

- `omoe/mlx_runner.py`: exact archived candidate-side RMSNorm/RoPE adapters,
  default selection, retained neutral path, variants, and verdict docstrings;
- `recipes/cross-backend-norm-rope-cast-parity.md` and `recipes/INDEX.md`:
  byte-identical archived recipe draft and index entry;
- `evidence/baseline_gate.log`, `boundary_matrix.jsonl`, `final_gate.log`, and
  `negative_control.log`: fresh r3 evidence;
- `evidence/first_divergence.md` and `mismatch_positions.jsonl`: archived
  mechanism evidence with explicit provenance markings;
- `RESULT.md`: this r3 report.

No PyTorch oracle, `omoe.gate_mlx`, prompt, workload builder, threshold,
denominator, negative control, harness, benchmark/profile, verifier,
projection, attention, cache semantic, test, or dependency file changed.

Cost was approximately 50 minutes wall-clock: one of one recovery candidates,
two of two allowed full positive-gate invocations (fresh neutral baseline and
fresh selected candidate), one negative control, one read-only held-out
comparison, and no dependency or vendor mutation. This is within the two-hour
budget.

Independent supervisor verification and merge outcome remain pending and
outside this worker report.

TASK-DONE qwen3-06b-m1pro-mlx-norm-rope-land-r3
