---
slug: qwen3-06b-m1pro-mlx-bringup
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: synchronized_decode_ms_per_token
metric_before:
metric_after: 11.759140417364785
metric_direction: lower
sla_target:
metric_level: L1
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: Trusted pinned Qwen3-0.6B MLX/Metal substrate meets the full correctness, control, benchmark, and profile SLA.
---

# RESULT — trusted Qwen3-0.6B MLX/Metal bring-up

## Verdict

**ENABLE.** The repository now has a reproducible, revision-pinned MLX/Metal
runner, correctness gate, negative control, synchronized benchmark, measured
profile artifact, focused tests, and operating runbook for the fixed
Qwen3-0.6B/M1 Pro workload. This is a durable new backend and calibration
surface. It is not a performance `WIN`: there was no pre-existing MLX path to
time, no performance candidate was authorized, and no speedup is claimed.

The existing engine default is unchanged (`default_on: false`). Inside the new
MLX-only tools, the trusted default is the retained
`fused-qkv-short-context` correctness variant described below.

## Contract and fixed target

`.task-contract.json` was read before `TASK.md`. It is legacy contract version
0 and warns that the task is prose-backed. The machine contract nevertheless
fixes the target, exact gate, exact benchmark, metric direction, five repeats,
noise policy, budget, and infrastructure acceptance bar. No operative field
was unknown. `TASK.md` supplied the rationale, BF16 precision, warm-up policy,
negative-control requirement, and the explicit meaning of the legacy
bootstrap. This is the only contract ambiguity; no target or acceptance rule
was inferred or relaxed.

- Model: `Qwen/Qwen3-0.6B`, official BF16 weights.
- Full revision used by both implementations:
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Resolved snapshot:
  `$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`.
- Snapshot size: 1,519,182,365 bytes; one cached snapshot, with no converted
  MLX weight copy. Cache disk use was approximately 1.4 GiB.
- `model.safetensors`: 1,503,300,328 bytes, SHA-256
  `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
- Hardware: MacBookPro18,3, Apple M1 Pro, 14 GPU cores, 16 GiB unified
  memory, Metal 4, macOS 26.0 (25A354).
- Workload: B=1 greedy `/no_think`, official Qwen3 chat template with
  `enable_thinking=False`, prompt=512, output=128, max-context=2048.
- Metric: synchronized decode milliseconds/token, lower is better, median of
  all five samples after two warm-ups. No sample was removed.
- Budget: at most four hours and zero performance candidates. The work stopped
  at the completed infrastructure SLA.

The official template produces the assistant prefix
`<think>\n\n</think>\n\n`; the user content ends in `/no_think`. After the
owner correction, every subsequent acceptance, control, and variant run used
that same fixed builder and reference trajectory. The 98% threshold remained
unchanged, and no alternate prompt or easier trajectory was searched.

## Environment and authorized dependency repair

All commands used:

```bash
source $HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv/bin/activate
export ANE_MODEL_DIR=Qwen/Qwen3-0.6B
export ANE_ACCELERATOR_LOCK=/tmp/ane-m1pro-metal.lock
export TMPDIR=/tmp/ane-mlx
```

The pinned environment was Python 3.11.2, PyTorch 2.12.1/MPS, MLX 0.31.2,
`mlx-lm` 0.31.3, Transformers 5.12.1, Tokenizers 0.22.2, Safetensors 0.8.0,
and `huggingface-hub` 1.20.1. PyTorch, MLX, and `mlx-lm` were not replaced or
upgraded; stock framework source was not modified.

The initial unchanged smoke exposed two missing service imports. Under the
explicit TASK allowance, the supplied venv received only:

- `uvicorn==0.51.0` with `--no-deps`;
- `fastapi==0.116.1`, which added `starlette==0.47.3`,
  `pydantic==2.13.4`, `pydantic-core==2.46.4`,
  `annotated-types==0.7.0`, and `typing-inspection==0.4.2`.

After those small runtime additions, the unchanged smoke passed. No CUDA
vendor probe, Nsight tool, CUDA event, CUDA Graph, or CUDA roofline was run.

## Decision protocol

### 1. Memory

The consulted recipes were:

- `projection-weight-fusion` — **HELD**. Concatenating algebraically
  identical projection weights changed BF16 top-1 because the changed GEMM
  width selected a different accumulation path. Its transfer record now
  includes this M1 Pro/MLX result.
- `sdpa-layout-dispatch` — preconditions not exercised; no attention backend
  or layout dispatch was changed.
- `attn-backend-gputime-under-graph` — CUDA Graph-specific ANTI mechanism did
  not transfer to Metal and was skipped.
- `header-jit-source-fusion` — CUDA/header-JIT/custom-kernel preconditions were
  absent and custom kernels were out of scope, so it was skipped.

`EXPERIENCE.md` contained no prior attempt for this fixed MLX/M1 Pro cell.
Public `mlx-lm` was therefore the reuse-first candidate.

### 2. Evidence

Before any correctness adapter was selected, the public backend was measured
on the fixed reference trajectory. It passed the primary main comparison but
failed the small batched guard: main 126/128, sequential B=4 62/64. The
contract profile later named the top measured synchronized wall roles:

| Rank | Measured wall role | Mean ms/token | Wall share |
|---:|---|---:|---:|
| 1 | `sync_wait_ms` | 7.933239623525878 | 65.550335% |
| 2 | `async_schedule_ms` | 2.9683541288250126 | 24.526753% |
| 3 | `lazy_graph_build_ms` | 1.1909558779734652 | 9.840565% |

These are host-observed wall roles, not GPU kernel timings. Full
Xcode/Instruments was unavailable: `/usr/bin/xcrun` and `/usr/bin/xctrace`
exist, but `xcrun xctrace list templates` reported that `xctrace` is not a
developer tool in the active installation. Consequently no kernel names,
occupancy, shader counters, or GPU-busy shares are claimed.

### 3. Falsifiable hypotheses

1. **Reuse hypothesis:** unmodified public `mlx-lm` will clear every stage at
   the unchanged >=98% teacher-forced bar. **Falsified** by B=4 62/64
   (96.875%), even though main was 126/128.
2. **Shape-scoped accumulation hypothesis:** universal fused QKV changes the
   BF16 accumulation choice, so it may repair the short-context batch guard
   while harming the long primary trajectory; restricting it to total context
   <=128 should compose the two green regions. **Supported** by the fixed
   matrix and then accepted only by the full gate.

### 4. Tries and retained variants

Every variant remains selectable through `--mlx-variant` and carries a
`VERDICT` docstring:

| Variant | Fixed main | Sequential B=4 | Verdict |
|---|---:|---:|---|
| `public` | 126/128 PASS | 62/64 FAIL, rows 16/15/16/15 | REJECTED as universal default |
| `fused-qkv-all` | 125/128 FAIL | 64/64 PASS | REJECTED |
| `fused-gate-up-all` | 126/128 PASS | 62/64 FAIL | REJECTED |
| `fused-qkv-gate-up-all` | 125/128 FAIL | 64/64 PASS | REJECTED |
| `fused-qkv-short-context` | 126/128 PASS | 64/64 PASS | ENABLE |

The selected variant uses public MLX operations to concatenate Q/K/V only at
total context <=128 and retains public `mlx-lm` at the fixed 512+128 primary
workload. Original projections remain available, the patch is restored when
the runner closes, and all universal alternatives are retained.

### 5. Judge

The full gate, negative control, benchmark, and profile all completed, so the
decision is **ENABLE**, not STOP and not a partial performance merge. The
first measured >=5% future candidate family is host graph
build/scheduling/scalar-control elimination, with a deliberately optimistic
zero-cost ceiling of 4.169276122411247 ms/token or 34.449665% of the profiled
wall. `sync_wait_ms` is excluded because it contains useful Metal execution.
This ceiling identifies a later measurement family; it is not an achieved
speedup or authorization to optimize in this zero-candidate task.

## Preserved rejected gate history

All runs below remain evidence; none was hidden or reclassified:

1. A 64/32 diagnostic passed but was never acceptance evidence.
2. The first full run used a noncanonical builder and scored **123/128 =
   96.094% FAIL** on main, with batch 32/32, prefix 2/2, and Paris passing.
   Its five timing samples were
   `[19.356563, 17.010104, 18.818234, 22.772976, 17.411580]`, median
   18.818234 ms/token. This rejected run is preserved exactly; correcting the
   builder was valid only to restore the contract's official fixed
   `/no_think` workload.
3. With the corrected official builder, public `mlx-lm` scored main
   126/128 but batch 31/32 = 96.875% and failed. Timing samples were
   `[13.271186, 14.845809, 15.712348, 15.562609, 16.411020]`, median
   15.562609 ms/token.
4. Expanding the same corrected B=4 rows from 8 to 16 steps preserved the
   failure at 62/64 = 96.875%, disproving a denominator-granularity
   hypothesis. Main remained 126/128. Timing samples were
   `[16.516022, 17.369597, 14.940664, 15.674902, 14.059462]`, median
   15.674902 ms/token.
5. The fixed-trajectory variant matrix above selected the shape scope. No
   prompt, threshold, reference tokens, or workload dimensions changed.

## Authoritative corrected positive gate

Exact command:

```bash
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx --model Qwen/Qwen3-0.6B --prompt-tokens 512 --steps 128 --max-context 2048
```

Result: **`GATE PASS`**.

- Teacher-forced main: **126/128 = 98.4375% PASS** at the unchanged >=98%
  bar.
- Sequential small batch: **64/64 = 100% PASS**, B=4, prompt=64, 16
  steps/row.
- Prefix regression: 2/2 full-vs-split and 2/2 oracle matches, PASS.
- Paris probe: `The capital of France is **Paris**.`, PASS.
- Gate timing samples:
  `[107.776570, 35.885885, 59.009580, 31.425773, 16.937178]`
  synchronized ms/token; median **35.885885 ms/token**, 27.866 tokens/s,
  127 timed decode tokens.
- MLX peak allocation: 2,194,538,752 bytes.

The raw gate timing was noisy from first-use/compilation effects and is
reported without sanitization. The separately warmed contract benchmark below
is the headline metric.

## Required negative control

The negative control reran the same corrected full builder and trajectory:

```bash
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx --model Qwen/Qwen3-0.6B --prompt-tokens 512 --steps 128 --max-context 2048 --negative-control
```

Deliberate candidate corruption produced main **0/128 FAIL** and batch
**0/64 FAIL**. The process printed **`CONTROL PASS`** and exited zero only
because both required comparisons convicted the corruption. It did not print
`GATE PASS`.

## Contract benchmark

Exact command:

```bash
flock /tmp/ane-m1pro-metal.lock python -m omoe.bench_mlx --model Qwen/Qwen3-0.6B --prompt-tokens 512 --steps 128 --max-context 2048 --warmup 2 --repeats 5
```

All synchronized samples, in ms/token:

```text
[11.500741464661537, 11.759140417364785, 13.852616141854572,
 11.569657480329509, 12.761267386083528]
```

Median: **11.759140417364785 ms/token**; throughput:
**85.0402295 tokens/s**; 127 timed decode tokens; MLX peak allocation:
1,959,657,728 bytes (about 1.825 GiB). Coverage moved from no runnable
MLX target path and no valid baseline metric to this trusted baseline; that is
an infrastructure before/after, not a latency delta.

## Profile and measured headroom

Exact command:

```bash
flock /tmp/ane-m1pro-metal.lock python -m omoe.profile_mlx --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --prompt-tokens 512 --steps 128 --max-context 2048 --output runs/profile/qwen3-06b-m1pro-mlx-bringup/profile.json
```

Artifact:
`runs/profile/qwen3-06b-m1pro-mlx-bringup/profile.json`
(`omoe.mlx_metal_profile.v1`, status `complete`).

- Cold prefill: 569.679208 ms; warm prefill: 198.311584 ms; delta:
  371.367624 ms. This is a first-use compilation/cache/allocation envelope,
  not isolated compiler time.
- Steady samples:
  `[12.014249677029182, 11.832102362293838, 13.28987795282082,
  12.005508527632685, 12.072925850488685]`; median
  **12.014249677029182 ms/token**, 83.2344946 tokens/s.
- The 16-step phase decomposition reconciled exactly to
  12.102515745937126 mean wall ms/token.
- Host/control zero-cost ceiling: 4.169276122411247 ms/token,
  **34.4496649%**. It includes graph construction, asynchronous scheduling,
  argmax construction, and scalar control, but excludes synchronization wait.
- Active MLX allocation after model load: 1,192,099,848 bytes. Peak:
  1,959,657,728 bytes. Allocator cache after steady decode: 172,155,220 bytes.
- Metal capture API was present, but capture was not requested for the
  canonical JSON run and compatible local Instruments analysis was
  unavailable. Command-buffer accounting is therefore
  `async_schedule_ms + sync_wait_ms`; public wall phases cannot split command
  submission, queue wait, and Metal kernel execution inside the wait.

## Validation

- Initial pre-edit smoke: blocked first on missing `uvicorn`, then missing
  `fastapi`; after the authorized dependency repair, **PASS**.
- Repeated smoke after implementation edits: **PASS**.
- Focused weight-free tests: `python -m pytest tests/test_gate_mlx.py -q`:
  **11 passed**.
- Maintained repository suite: `python -m pytest tests -q`: **92 passed**,
  with 14 existing PyTorch deprecation warnings.
- A bare repository-root `pytest` additionally collected two historical CUDA
  scripts under `scratch/`; they require a local CUDA model/device and failed
  during collection on this Metal-only box. The maintained `tests/` suite and
  task-specific suite are green; no scratch file was changed.
- Final smoke and diff/oracle audit are recorded by the completion commit.

The bootstrap intentionally adds protected gate/benchmark/profile
infrastructure and is therefore expected to trigger the protected-path guard.
`orchestrate/guard.py` was not changed or weakened. The sacred files
`omoe/model.py`, `omoe/harness.py`, and existing judges/oracles were not
edited.

## Files

Added:

- `omoe/mlx_runner.py`
- `omoe/gate_mlx.py`
- `omoe/bench_mlx.py`
- `omoe/profile_mlx.py`
- `tests/test_gate_mlx.py`
- `docs/MLX-METAL.md`
- `runs/profile/qwen3-06b-m1pro-mlx-bringup/profile.json`
- `RESULT.md`

Updated:

- `recipes/projection-weight-fusion.md` — appended the M1 Pro/MLX transfer
  result to the existing conditional recipe; no duplicate recipe was created.

Known limits are explicit: the B=4 regression is sequential because the
public baseline is B=1-only; phase roles are synchronized host walls rather
than kernel counters; unified-memory counters are allocator snapshots rather
than bandwidth; and no local `.gputrace` analysis was available. None weakens
the teacher-forced correctness comparisons or the fixed workload.

TASK-DONE qwen3-06b-m1pro-mlx-bringup
