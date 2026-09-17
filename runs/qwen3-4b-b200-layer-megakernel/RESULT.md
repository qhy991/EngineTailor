# RESULT: qwen3-4b-b200-layer-megakernel

## Outcome

STOP / PARTIAL. A reuse-first single-layer prelude fusion was correct and cut
launches substantially, but it did not meet the task's WIN bar. The kept opt-in
variant is `ANE_QK_BACKEND=sgl-fused`: SGL's fused Q/K RMSNorm + NeoX RoPE for
the B=1 `forward_static` graph path.

The task's acceptance threshold was graph decode <= 2.51 ms/tok (>=1.10x vs a
clean measured baseline). The best measured candidate was 2.76 ms/tok, so it is
not an accepted WIN.

## Environment / Manifest

- Started: `.task-started` = 2026-07-15T07:13:18Z
- GPU: NVIDIA B200 sm_100, `CUDA_VISIBLE_DEVICES=0` idle at start
- Python / torch / CUDA: Python 3.12.13, torch 2.11.0+cu130, CUDA 13.0
- Model: `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- TMPDIR: `/mnt/OS-oKqEXySb<repo>/tmp`

## Required Baseline

Commands were run in conda env `sglang` with the task environment exports.

| check | result |
|---|---|
| `python -m omoe.smoke` before edits | SMOKE PASS |
| `python -m omoe.gate 128` baseline | GATE PASS, top-1 128/128 = 100.0%, graph decode 2.80 ms/tok median of 5 (min 2.79 / max 2.81), 356.7 tok/s |
| `python -m omoe.gate --negative-control` | CONTROL PASS, broken kernel rejected, top-1 18/128 = 14.1% |
| `python -m omoe.count_launches` baseline | 1137 device kernel launches/token, summed kernel duration 3.319 ms/token |
| `python -m omoe.profile_ops --regime decode` baseline | total GPU-busy 3.230 ms, top roles: mlp.gate_up 0.8065 ms (25.0%), mlp.down 0.5171 ms (16.0%), attn.o_proj 0.3169 ms (9.8%), attn.core 0.2987 ms (9.2%), attn.qkv_proj 0.2914 ms (9.0%) |

The final default-path recheck after edits remained green: `python -m omoe.gate
128` GATE PASS, top-1 128/128 = 100.0%, graph decode 2.84 ms/tok median of 5
(min 2.84 / max 2.85). The small drift is ordinary same-box timing noise; the
new path is opt-in and default behavior remains the prior separate Q/K kernels.

## Recipes Consulted

- `rmsnorm-fused-kernel-substitution`: held as background; the current default
  already uses FlashInfer fused RMSNorm, so there was no remaining plain RMSNorm
  launch chain to harvest.
- `residual-add-norm-fusion`: held; it predicted sub-linear returns from further
  launch cuts under CUDA graph. The SGL QK fusion reduced launches by 368/token
  but moved e2e only about 1%.
- `attention-decode-kernel-swap`: held; short-context B=1 attention remains a
  small share of decode and graph-capturable dynamic attention swaps are not the
  right layer-megakernel route.
- `projection-weight-fusion`: held; QKV and gate/up projection fusion are already
  in the model, so the next rung had to attack remaining per-layer work.

New draft recipe: `qk-norm-rope-fusion-under-graph` records the reusable lesson
from this run.

## MegaQwen Lessons Applied / Rejected

Applied:
- Reuse the single-layer idea only as a scoped probe; do not attempt a 36-layer
  whole-model cooperative kernel.
- Treat launch reduction as insufficient by itself. MegaQwen's memory analysis
  showed cooperative kernels can be latency/sync-bound despite low bandwidth;
  here CUDA Graph already hides much launch overhead, so replacement kernel cost
  decides.
- Avoid grid-wide cooperative synchronization. The attempted candidate uses a
  library per-layer fused op inside the existing graph, not a cooperative
  all-SM megakernel.

Rejected for this target:
- MegaQwen-style whole-model cooperative grid sync is out of scope and poorly
  matched to Qwen3-4B/B200. Its own notes cite ~140+ grid barriers/token and
  low effective bandwidth from synchronization latency.
- Handwriting a full CUDA layer megakernel was not justified after the measured
  ledger: graph decode is already around 2.8 ms/tok, GEMM roles dominate, and a
  368-launch reduction only delivered a sub-threshold e2e change.

## Candidate Ledger

### Candidate A: Reuse survey

No existing whole transformer-block decode primitive was found in FlashInfer,
SGL, torch, or Triton that matched Qwen3-4B B=1 graph decode. Relevant installed
multi-op primitives:

- FlashInfer `fused_qk_rmsnorm_rope`: rejected for this task because the exposed
  API is a 3D video/DiT RoPE primitive, not Qwen3's 1D NeoX decode RoPE.
- SGL `fused_qk_norm_rope`: accepted for measurement. Signature matches packed
  QKV, Q/K head RMSNorm weights, NeoX mode, and int32 position ids.

### Candidate B: `ANE_QK_BACKEND=sgl-fused`

What it tried: replace the separate per-layer Q RMSNorm, K RMSNorm, and fused
q+k RoPE sequence in B=1 `forward_static` with
`sgl_kernel.fused_qk_norm_rope`, mutating packed QKV in place. The oracle
`forward`, `_attn`, judges, prefill, and batched decode paths were not changed.

Numerics probe before wiring: at real decode shape and bf16, `is_neox=True`
matched the existing FlashInfer norm+RoPE composition with max error 0.015625
for q and k; V was exact. `is_neox=False` was wrong and was not used.

Measurements:

| metric | baseline | `ANE_QK_BACKEND=sgl-fused` |
|---|---:|---:|
| gate top-1 | 128/128 = 100.0% | 127/128 = 99.2% |
| gate graph decode | 2.80 ms/tok | 2.76 ms/tok |
| device kernels/token | 1137 | 769 |
| launch delta | - | -368/token |
| profiler summed GPU duration | 3.319 ms/token | 3.529 ms/token |
| profile total GPU-busy | 3.230 ms | 3.304 ms |

Top candidate-profile roles remained GEMM dominated: `mlp.gate_up` 0.8252 ms
(25.0%), `mlp.down` 0.5322 ms (16.1%), `attn.o_proj` 0.3690 ms (11.2%),
`attn.core` 0.3024 ms (9.2%), `attn.qkv_proj` 0.2961 ms (9.0%). The fused SGL
kernel appeared as 36 calls totaling 0.1451 ms.

VERDICT: KEPT / PARTIAL, not a WIN. Correctness passes and launch count drops,
but e2e latency misses the <=2.51 ms/tok acceptance threshold. The measured
mechanism is that a graph-captured decode path does not automatically convert
large device-kernel-count reductions into wall-time speedup; the replacement
kernel's own cost and the still-dominant GEMM work decide.

## Launch-vs-Sync Ledger

The best candidate removed 368 device kernels/token from the graph body, but the
wall metric moved only from 2.80 to 2.76 ms/tok in the clean baseline comparison,
and the profiler's summed kernel duration rose from 3.319 to 3.529 ms/token.
That is consistent with the existing graph already absorbing much of the launch
gap. Unlike MegaQwen's cooperative whole-model kernel, there is no new grid.sync
tax here; the cost is simply that the fused QK kernel is not cheaper enough than
the separate FlashInfer kernels to matter against the GEMM-heavy layer body.

## Files Changed

- `omoe/backends/__init__.py`: added `ANE_QK_BACKEND=separate|sgl-fused`.
- `omoe/model.py`: added the opt-in SGL fused Q/K norm+RoPE helper and wired it
  only into B=1 `forward_static` when `ANE_QK_BACKEND=sgl-fused` and
  `ANE_ROPE_BACKEND=flashinfer`.
- `recipes/qk-norm-rope-fusion-under-graph.md`: new transferable lesson draft.
- `recipes/INDEX.md`: indexed the new recipe.

## Final Verification

- Post-edit `python -m omoe.smoke`: SMOKE PASS.
- Final opt-in `ANE_QK_BACKEND=sgl-fused python -m omoe.gate 128`: GATE PASS,
  top-1 127/128 = 99.2%, graph decode 2.76 ms/tok median of 5 (min 2.76 / max
  2.77), 362.3 tok/s.
- Final default `python -m omoe.gate 128`: GATE PASS, top-1 128/128 = 100.0%,
  graph decode 2.84 ms/tok median of 5 (min 2.84 / max 2.85), 351.6 tok/s.
- Negative control before edits: CONTROL PASS, broken kernel rejected at 18/128
  = 14.1% top-1.

No accepted WIN was claimed, so I did not run `scripts/bench_progress.sh`.
