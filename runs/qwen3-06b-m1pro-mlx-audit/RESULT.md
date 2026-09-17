---
slug: qwen3-06b-m1pro-mlx-audit
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: builtin_mlx_lm_decode_tokens_per_second
metric_before:
metric_after:
metric_direction: higher
sla_target:
metric_level: L1
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: Stock official-BF16 MLX reuse succeeded and five raw decode samples had a 91.706 token/s median, but no model gate or timed per-role ceiling exists in this audit worktree.
---

# Result — independent Qwen3-0.6B MLX/Metal audit

## Verdict

**STOP — measurement-only bootstrap.** No implementation candidate was
authorized or attempted, no default path changed, and no performance WIN is
claimed.

`gate: PASS` refers only to the exact legacy task gate command
`python -m omoe.smoke`, which prints `SMOKE PASS`. The v0 contract also names
canonical module `omoe.gate_mlx`, but that module is absent by design: this task
is independent from the sibling worker building the trusted MLX runner/gate.
No cross-framework model `GATE PASS` is claimed.

## Legacy contract ambiguity

- `.task-contract.json` is version 0 / `mode: legacy`.
- The exact benchmark command tokenizes to 23 prompt tokens, while `TASK.md`
  defines the workload of interest as prompt=512/output=128/max-context=2048.
  The primary five runs preserve the exact command; a separate stock 512→128
  shape diagnostic is reported but is not substituted for the metric.
- The machine contract's executable acceptance `argv` and `TASK.md`
  `gate_command` are `python -m omoe.smoke`, while
  `canonical_argv`/`gate_module` name `omoe.gate_mlx`.

## Decision protocol

### 1. MEMORY

Consulted `recipes/INDEX.md`, relevant recipe bodies, and `EXPERIENCE.md`.

- Portable hypotheses: revision/warm-up discipline, layout-dependent dispatch
  (`sdpa-layout-dispatch`), projection fusion versus downstream contiguity
  (`projection-weight-fusion`), and deleting unnecessary intermediate work.
- Metal re-measurement required: launch/fusion payoff
  (`residual-add-norm-fusion`, `qk-norm-rope-fusion-under-graph`), attention
  share (`attention-decode-kernel-swap`,
  `attn-backend-gputime-under-graph`), KV writes, compile/capture, and unified
  memory.
- Excluded: every CUDA timing/kernel conclusion, CUDA Graph/PTX/SASS/nsys/ncu,
  FlashInfer/SGL/Triton/DeepGEMM implementation result, FP8/INT8 recipe,
  Qwen3.5 GDN result, and B16/B64 conclusion.

ANTI/REJECTED families remain default-skips. No precondition has yet flipped:
there is no trusted Metal role share of at least 5%.

### 2. EVIDENCE

Environment:

- Apple M1 Pro, 14 GPU cores, 16 GiB unified memory, Metal 4;
- macOS 26.0 build 25A354;
- Python 3.11.2;
- PyTorch 2.12.1 with MPS built/available;
- MLX 0.31.2, mlx-metal 0.31.2, mlx-lm 0.31.3;
- MLX recommended working set 12,713,115,648 B.

The initial smoke exposed absent service dependencies. Under the explicit
campaign exception for unchanged smoke, the venv added `fastapi==0.116.1` and
repaired `uvicorn==0.51.0` with its transitive dependencies. PyTorch/MLX were
not changed; `pip check` and final smoke pass.

Official model:

- revision `c1899de289a04d12100db370d81485cdf75e47ca`;
- config declares Qwen3 BF16;
- one 1,503,300,328-byte `model.safetensors`;
- SHA-256
  `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`;
- cache allocated footprint 1,483,596 KiB (1.415 GiB);
- snapshot weight is a symlink to the single blob; no conversion, duplicate
  weights, or quantized copy.

Exact locked benchmark after warm-up:

| run | prompt token/s (23 tokens) | decode token/s (128 tokens) | MLX peak GB |
|---:|---:|---:|---:|
| 1 | 50.980 | 108.304 | 1.273 |
| 2 | 73.822 | 104.472 | 1.273 |
| 3 | 47.269 | 91.706 | 1.273 |
| 4 | 28.712 | 88.112 | 1.272 |
| 5 | 31.563 | 69.202 | 1.273 |
| **median** | **47.269** | **91.706** | **1.273** |

Decode CV was 16.7% and the host had about 14 GiB occupied swap, so these are
raw orientation values only.

Supplemental stock B1 512→128 benchmark (random IDs, built-in warm-up, five
in-process trials) produced prompt token/s
`2293.594, 2084.729, 2549.977, 2399.743, 2108.374` and decode token/s
`100.473, 98.470, 100.369, 92.201, 64.942`; medians were 2293.594 and 98.470.
This is not the contract metric.

Synchronized MLX diagnostic at B1×512:

| shape | phase | submit ms | lazy drain ms | synchronized wall ms |
|---|---|---:|---:|---:|
| prefill | cold | 8.957 | 2705.520 | 2714.477 |
| prefill | warm median-5 | 1.684 | 273.203 | 274.946 |
| decode at context 512 | cold | 3.166 | 37.273 | 40.439 |
| decode at context 512 | warm median-5 | 1.560 | 15.226 | 16.786 |

Cold/warm wall ratios were 9.87× prefill and 2.41× decode. Warm drain occupied
99.37% and 90.71% of explicit-sync wall respectively. This proves that
submission-only timing is invalid; it does not prove a recoverable production
share because stock generation pipelines with `mx.async_eval`.

Installed APIs and exact source citations are documented in
`docs/MLX-METAL-AUDIT.md`. Public primitives cover load/generate,
`mx.eval`/`mx.synchronize`, `mx.compile`, allocator counters, and
`mx.metal.start_capture`/`stop_capture`. Raw logits require calling the loaded
model, and explicit cache constructors are internal/version-coupled.

Top timed kernels or op roles are **not measurable on this host**. It has only
`/Library/Developer/CommandLineTools`; Xcode, Instruments, `xctrace`,
`gpucapture`, `gpudebug`, `metalperftrace`, and Metal counter tools are absent.
The `nsys` analogue is Instruments Metal System Trace; the `ncu` analogue is
Xcode GPU `.gputrace` plus Metal performance/shader counters. Neither can run
here. Source-visible qkv/norm/RoPE/SDPA/MLP/KV roles are not presented as timed
shares.

### 3. HYPOTHESIS

H1 — **direct backend reuse:** stock mlx-lm can load the official BF16 snapshot,
generate, and expose enough public MLX primitives for trusted-path bring-up
without conversion or duplicate weights.

H2 — **measurement correctness:** MLX lazy execution and first-shape warm-up
are material; a submission-only timer will substantially under-report wall,
and cold calls must be excluded before repeat-five timing.

Both audit hypotheses held. Neither is a performance implementation candidate.

### 4. TRY

- Ran initial smoke, repaired only the task-authorized missing smoke service
  dependencies, and reran to PASS.
- Loaded the immutable official BF16 snapshot directly.
- Ran one locked warm-up and five exact locked stock generations.
- Ran a clearly separated locked 512→128 stock shape diagnostic.
- Probed public `mx.eval`/`mx.synchronize` timing and allocator counters.
- Inspected installed MLX/mlx-lm sources and local Metal tool availability.
- Edited only this report and `docs/MLX-METAL-AUDIT.md`.

No implementation variant exists, so there is no variants-dict entry or
VERDICT docstring to retain. Creating one would violate the task's “no
implementation candidates” budget.

### 5. JUDGE

STOP. Four future families remain blocked:

1. public MLX layout/dispatch and unnecessary-work cleanup;
2. lazy/compile/command-buffer scheduling;
3. projection plus norm/RoPE/SwiGLU intermediate fusion;
4. KV/cache layout and unified-memory pressure.

Reopen only after the trusted sibling `omoe.gate_mlx` passes and a Metal
timeline/profile supplies a measured recoverable end-to-end ceiling of at least
5% for a specific family. Full Xcode/Instruments (or an equivalent trusted
Metal profiler) is also needed to turn source-level roles into timed evidence.

No recipe was drafted: no implementation candidate produced a transferable
mechanistic win or reject.

## Guardrail

Final configured command:

```text
python -m omoe.smoke
SMOKE PASS
```

See `docs/MLX-METAL-AUDIT.md` for the complete API/source map, profiling ladder,
raw evidence, memory findings, and CUDA-to-Metal classification.

TASK-DONE qwen3-06b-m1pro-mlx-audit
