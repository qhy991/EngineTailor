---
slug: qwen3-06b-m1pro-mlx-norm-cache-parity
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: "none in contracted correctness guardrails; no latency claim"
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
summary: Uniform oracle-ordered RMSNorm and RoPE repair public B4 from 62/64 FAIL to 63/64 PASS while main and held-out boundary counts remain unchanged.
---

# RESULT — uniform MLX norm/RoPE parity

## Verdict

**ENABLE.** The public MLX candidate now applies the frozen oracle's BF16
operation order uniformly to all 113 RMSNorm instances and all 28 RoPE
instances. The unmodified neutral implementation remains runnable as
`public-baseline`. The remedy does not change projections, attention, cache
semantics, prompts, rows, steps, thresholds, or the reference oracle.

The exact configured gate prints `GATE PASS`: main is unchanged at
`126/128`, sequential B4 improves from `62/64` FAIL to `63/64` PASS,
split-prefill remains `2/2`, and Paris remains green. The exact negative
control convicts both judged paths. This is a strategic Phase-0 correctness
remedy, not a latency `WIN`.

## Contract and target

`.task-contract.json` was read first. It is v1 with `warnings: []`; no field
required legacy resolution.

- Model/revision: `Qwen/Qwen3-0.6B` at
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Hardware: Apple M1 Pro, 14-core GPU, 16 GiB unified memory, Metal 4.
- Workload: B=1 greedy `/no_think`, prompt 512, output 128,
  max-context 2048; frozen sequential B4 is 4 rows x 16 steps.
- Metric: `public_candidate_batch_sequential_top1_agreement`, higher is
  better, one repeat, exact correctness-count SLA.
- Budget: at most four hours, three uniform remedies, and three full positive
  gates. This run used about 24 minutes, exactly three remedies, and exactly
  three full positive-command invocations (frozen baseline, candidate
  qualification, and final guard-clean packaging).
- Environment: the supplied immutable venv; MLX 0.31.2, mlx-lm 0.31.3,
  PyTorch 2.12.1, BF16 snapshot. No package install, CUDA probe, or stock
  site-package mutation occurred.

## Decision protocol

### 1. Memory

The exact-target history in `EXPERIENCE.md` established the neutral public
baseline and made every projection variant a default-skip. In particular,
`fused-qkv-short-context` was owner-rejected as gate-tailored, and this task
explicitly forbids projection changes.

Consulted recipes:

- `rmsnorm-fused-kernel-substitution`: the CUDA/FlashInfer performance
  preconditions did not hold, but its reduction-order/top-1 warning held.
- `residual-add-norm-fusion`: preconditions did not hold; no residual reorder
  or fusion was attempted.
- `qk-norm-rope-fusion-under-graph`: CUDA-graph performance preconditions did
  not hold; only its Q/K-norm and RoPE numerical sensitivity transferred.
- `sdpa-layout-dispatch`: its happy-path condition already held. Public MLX
  uses 4-D Q `[B,16,T,128]`, K/V `[B,8,L,128]`, native GQA, explicit
  `128**-0.5` scale, `"causal"` prefill mask, and `None` decode mask. No silent
  layout fallback was found.
- `kv-write-fusion-combined-buffer`: fused-projection prerequisites were
  absent, mismatch offsets were below the 256-token allocation boundary, and
  fresh-cache plus split-prefill controls were green. It was skipped.
- `projection-weight-fusion`: the exact-target transfer was already known to
  move the judge in opposite directions; task ownership and strict-proof
  requirements ruled it out.

The general lesson from this run is drafted as
`cross-backend-norm-rope-cast-parity`.

### 2. Evidence

The unchanged frozen baseline command is recorded in
`evidence/baseline_gate.log`. At that point the neutral implementation still
carried the `public` name; it is retained as `public-baseline` in final code:

| Stage | Public baseline |
|---|---:|
| Main teacher-forced | 126/128 = 98.4375%, PASS |
| Sequential B4 | 62/64 = 96.875%, **FAIL** |
| Split-prefill | 2/2, PASS |
| Paris | PASS |
| Gate verdict | **GATE FAIL** |

The two B4 mismatches, from `evidence/mismatch_positions.jsonl`, were:

| Row, zero-based step | Cache offset before -> after | Reference -> public | Reference margin | Public margin |
|---|---:|---|---:|---:|
| row 1, step 12 | 75 -> 76 | `32332` -> `25070` | 0.125 | 0.000 |
| row 3, step 4 | 67 -> 68 | `12` -> `12165` | 0.000 | 0.125 |

The main public mismatches were steps 6 and 99 (zero-based), at offsets 518
and 611.

The task-local same-input differential is in
`evidence/first_divergence.md`. The first divergence is layer 0 input
RMSNorm, immediately after the exact embedding lookup:

| Frozen mismatch | Shape/dtype | Public max abs / differing | Oracle-order max abs / differing |
|---|---|---:|---:|
| row 1, step 12 | `(1,1024)` BF16 | 0.0078125 / 254 | 0 / 0 |
| row 3, step 4 | `(1,1024)` BF16 | 0.0078125 / 255 | 0 / 0 |

On identical projected inputs, public Q/K RMSNorm differed by up to
`0.125`/`2.0`, and public Q/K RoPE differed by up to `0.125`/`0.0625`.
The oracle-ordered versions were exact in both mismatch probes. Attention on
identical Q/K/V was exact for row 3 and differed in one value by only
`7.45e-9` for row 1.

The divergence is present with a fresh cache because the first differing role
is cache-independent. A direct fresh-cache update advanced `0 -> 1` and
returned actual mismatch K/V exactly. The judged mismatch offsets 68 and 76
are below the first capacity boundary, and split-prefill stayed `2/2`; cache
semantics were therefore not rewritten.

Installed-source provenance:

| Source | SHA-256 |
|---|---|
| `mlx_lm/models/qwen3.py` | `2284df96ecb669109b281df4534470b18f285aa9a5e41735ad682f601f93c639` |
| `mlx_lm/models/base.py` | `61330e1c065739cd712bfeb09d673f33797cde7e613e95bf6d9ebbee9006f373` |
| `mlx_lm/models/cache.py` | `819ed95dcbf755652363cfdb15a639890447abb534a06dcefd52c7fff5055750` |
| MLX `normalization.py` | `92cfbc9ba53d4b2d7681a9096881d8cce4c7f5aff06ce054efbd6d454cf8c14f` |
| MLX `positional_encoding.py` | `876c69532e9caf946d03d20ea7dfedeb8bfec99a80955b05276abf0181d966fb` |
| Model snapshot manifest | `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840` |

### 3. Hypotheses

1. **RMSNorm cast boundary:** public MLX casts the FP32-normalized activation
   before multiplying the BF16 weight, while the oracle multiplies in FP32
   and casts at the end. Matching the oracle uniformly should repair B4
   without moving main below 98%.
2. **RoPE operation order:** MLX fused RoPE's last-bit arithmetic differs from
   the oracle's explicit BF16 rotate-half order. Matching it uniformly may
   remove residual early flips.
3. **Composition:** if each isolated remedy moves a different razor-thin tie,
   composing the two semantic matches should clear B4 while preserving the
   preregistered boundary matrix.

Each claim was falsifiable on the same frozen trajectories; no judge-aware
routing was allowed.

### 4. Tries

Every attempt remains a named `MLX_VARIANTS` entry with a `VERDICT` docstring:

| Variant | Main | B4 rows / aggregate | Decision |
|---|---:|---:|---|
| `public-baseline` | 126/128 | 16,15,16,15 = 62/64 FAIL | KEPT baseline |
| `oracle-rmsnorm` | 126/128 | 16,16,16,16 = 64/64 PASS | KEPT default-OFF; worsened held-out 512 slice |
| `oracle-rope` | 126/128 | 16,15,16,15 = 62/64 FAIL | REJECTED default-OFF |
| `public` (`oracle-norm-rope` alias) | 126/128 | 16,16,16,15 = 63/64 PASS | MERGED/default-ON |

The full deterministic 16-step held-out matrix is recorded in
`evidence/boundary_matrix.jsonl`; its `public` column names the frozen neutral
implementation before the final alias packaging:

| Prompt length | public | oracle-rmsnorm | oracle-rope | oracle-norm-rope |
|---:|---:|---:|---:|---:|
| 63 | 16/16 | 16/16 | 16/16 | 16/16 |
| 64 | 16/16 | 16/16 | 16/16 | 16/16 |
| 65 | 16/16 | 16/16 | 16/16 | 16/16 |
| 127 | 16/16 | 16/16 | 16/16 | 16/16 |
| 128 | 16/16 | 16/16 | 15/16 | 16/16 |
| 129 | 16/16 | 16/16 | 16/16 | 16/16 |
| 512 | 15/16 | 14/16 | 15/16 | 15/16 |

The selected composition exactly preserves every public boundary count while
crossing the B4 SLA. It is uniform across all layers, positions, lengths, and
sessions.

### 5. Judge

The decision is **ENABLE**, not STOP and not WIN. The composition exposed as
the final `public` default (and retained under the explicit
`oracle-norm-rope` alias) is the smallest tested uniform remedy that passes
both judged agreement stages and does not regress a preregistered boundary
count. Attention/cache hypotheses were falsified by same-input and fresh-cache
evidence, so no speculative rewrite followed.

Durable direction: keep cross-backend numerical contracts explicit at fused
normalization and positional-encoding seams, behind per-instance candidate
adapters that preserve the public model and cache APIs.

## Acceptance authority

Exact positive command:

```bash
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048
```

Result in `evidence/final_gate.log`: **`GATE PASS`**.

- Main: `126/128 = 98.4375%`, PASS.
- B4: `63/64 = 98.4375%`, PASS.
- Split-prefill: `2/2`, PASS.
- Paris: `The capital of France is **Paris**.`, PASS.
- Five gate-emitted timing samples:
  `[25.865183, 23.235402, 19.837619, 19.975786, 20.107269]`;
  median `20.107269 ms/token`.

The contract explicitly says `no latency claim`. Baseline and candidate timing
were neither paired nor an acceptance metric, so these emitted samples are
reported without interpreting a speed delta.

Exact negative-control command added `--negative-control`. Result in
`evidence/negative_control.log`: main `0/128`, B4 `0/64`, and
**`CONTROL PASS`**.

## Files, validation, and guard surface

Changed:

- `omoe/mlx_runner.py`: named uniform variants, per-instance private
  RMSNorm/RoPE adapters, selected default, and retained verdicts.
- `recipes/cross-backend-norm-rope-cast-parity.md` and `recipes/INDEX.md`.
- Task-local evidence logs and this result.

The sacred `omoe/model.py`, `omoe/harness.py`, gate, prompts, workload
builders, thresholds, denominators, benchmark, and profile semantics are
unchanged. Stock site-packages are unchanged.

Validation:

- Initial smoke before edits: PASS.
- Smoke after every source/recipe edit: PASS.
- `python -m pytest tests/test_gate_mlx.py -q`: 18 passed.
- `python -m pytest tests -q`: 107 passed, 14 existing deprecation warnings.
- `orchestrate/guard.py ... --worktree ...`: PASS; judges/oracle untouched.
- Exact positive gate: PASS.
- Exact negative control: CONTROL PASS.

Reopen a rejected standalone remedy only if a new MLX/runtime version changes
its held-out matrix. Reopen cache work only if a first divergence appears at a
cache boundary, a fresh-cache update is non-exact, or split-prefill turns red.

TASK-DONE qwen3-06b-m1pro-mlx-norm-cache-parity
