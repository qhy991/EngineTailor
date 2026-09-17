# RESULT — Qwen3-4B / B300 / decode: RoPE + q/k-norm fusion (graph path)

**Verdict: SHIP.** FlashInfer fused RoPE on the graph decode path cuts the metric
**3.18 → 2.61 ms/tok (1.22x)** at **GATE PASS** (top-1 99.2%), and drops the
attention-block pointwise share (rope + qk_norm) from **25.6% → 7.4%** of decode
GPU-busy. Goal (≥1.1x vs `main` fi_norm) exceeded. Oracle `forward` untouched.

## Target metric + baselines (measured on this box, `main` fi_norm graph decode)

| Anchor | Value |
|---|---|
| Metric: graph decode ms/tok (gate, median of 5) — **baseline** | **3.18 ms/tok** (314 tok/s) |
| Baseline top-1 (gate) | 128/128 = 100.0% |
| Baseline rope share (profile_ops `--tag baseline`) | **0.8127 ms, 22.0%** |
| Baseline qk_norm share | 0.1327 ms, 3.6% |
| Baseline rope+qk_norm combined | **0.945 ms, 25.6%** (matches TASK's ~26%) |
| Baseline total decode GPU-busy | 3.690 ms |

Baseline config = current `main` graph path: `attn=sdpa`, `norm=flashinfer`,
rope = per-tensor reference (rotate_half). Artifacts: `runs/profile/qwen3-4b-b300/baseline/`.

## Candidates (cheapest → hardest, per TASK §5)

### 1. FlashInfer fused RoPE — **MERGED / WINNER**
Replace the per-tensor reference rope (q and k, ~10 pointwise kernels/layer:
mul·cos, rotate_half=neg+cat, mul·sin, add — ×2 tensors) with **one**
`flashinfer.rope.apply_rope_pos_ids(q, k, pos_ids, interleave=False,
rope_theta=1e6)` kernel per layer over all heads. `interleave=False` is the
NeoX / rotate_half form (matches the reference); cos/sin are computed inside the
kernel from `pos_ids`+theta, so the graph also stops building the cos/sin tables.
Wired on `forward_static` + `forward_static_batched` behind `ANE_ROPE_BACKEND`
(default `flashinfer`); the module-global `apply_rope` was overloaded so the
oracle's per-tensor call `apply_rope(q,cos,sin)` stays byte-identical reference
**and** the op profiler still attributes the fused kernel to the `rope` role.

| | before | after | Δ |
|---|---|---|---|
| **gate metric ms/tok** (median of 5) | **3.18** | **2.61** | **1.218x** |
| gate top-1 | 100.0% | **99.2% (127/128)** | one faithful 1-ULP argmax flip — PASS (bar 98%) |
| rope role (profile_ops) | 0.8127 ms / 22.0% | **0.0845 ms / 2.9%** | −0.728 ms (9.6× less) |
| qk_norm role | 0.1327 ms / 3.6% | 0.1336 ms / 4.5% | unchanged |
| **rope+qk_norm combined** | 0.945 ms / 25.6% | **0.218 ms / 7.4%** | **−0.727 ms** |
| total decode GPU-busy | 3.690 ms | 2.945 ms | −0.745 ms (−20%) |
| fused-rope device kernel | ~360 pointwise/token | **36/token** (`BatchQKApplyRotaryPosIdsHeadParallelismKernel`, 1/layer) | |
| rope `aten::add` device kernels/token | 73 | 1 | 72 rope adds removed |
| GPU-busy floor (count_launches) | 3.749 ms | 3.119 ms | −0.63 ms |

Numerics are the same faithful-fusion class as the merged rmsnorm: exact at
position 0, ≤1 bf16 ULP (max_err 1.56e-2) on ~20% of elements elsewhere — the
kernel rounds cos/sin once at fp32; the reference rounds them to bf16 first
(`ops.rope.rope_selftest`). Regression checks (Paris probe, batched-rows-identical,
prefix-cache-identical) all PASS; negative control still convicts (14.8%).
Sub-step follow-up: hoisting `positions.to(int32)` out of the per-layer loop
(one cast/token, not 36) took 2.65 → **2.61** ms/tok and rope 0.152 → 0.085 ms.
Artifacts: `runs/profile/qwen3-4b-b300/flashinfer_rope_final/`.

### 2. Batch the q/k RMSNorm — **ALREADY DONE (no headroom)**
q_norm/k_norm already run as **one** flashinfer.norm.rmsnorm call each over all
heads: `fused_rmsnorm` reshapes `(1,32,128)→(32,128)` / `(1,8,128)→(8,128)` so it
is 2 kernels/layer = 72/token (measured qk_norm = 0.1336 ms), not per-head. q and
k cannot merge into a single call — they use different weights (`q_norm.weight`
≠ `k_norm.weight`, both `(128,)`, broadcast per-call). No reuse kernel to add;
share is already the launch floor.

### 3. Fold qk-norm + RoPE into ONE fused kernel — **REJECTED (no reuse; gain sub-linear)**
No bf16 norm+rope fused primitive exists in flashinfer 0.6.14 (only the fp8
`mla_rope_quantize_*` family — wrong dtype/semantics). Would require a custom
Triton kernel. Combined qk_norm+rope is now 0.218 ms / 7.4%; fusing the two
would recover only launch overhead, which is **sub-linear under the CUDA graph**
(EXPERIENCE.md D2: the graph already hides inter-kernel gaps). Not justified by a
measured gap → reuse-first says stop.

### 4. RoPE-in-attention (`pos_encoding_mode=ROPE_LLAMA`) — **REJECTED (measured slower)**
Requires the flashinfer **paged** attention path. Measured on this build with the
fused rope active: `ANE_ATTN_BACKEND=flashinfer` = **2.77 ms/tok** vs the shipped
sdpa+fused-rope **2.61** — the paged path is net-slower on short decode (consistent
with EXPERIENCE.md 3.45 vs 3.31), and attention core is off the critical path
(~9%). Even folding rope in (saving ~0.085 ms) leaves it ≥2.69, above 2.61. Lose.

### 5. torch.compile the qk_norm+rope region — **NOT PURSUED (redundant)**
The flashinfer reuse already collapses rope to one kernel/layer — the exact launch
win torch.compile would chase — so it is redundant here, and adds compile↔capture
complexity plus the fp32-intermediate rounding that failed the old bit-exact bar.
Reuse-first: the win is already captured.

## Winner — what shipped
- **Candidate 1**, default `ANE_ROPE_BACKEND=flashinfer` on the graph decode path.
- Files:
  - `omoe/model.py` — overloaded module-global `apply_rope` (per-tensor
    reference for the oracle; fused q+k for the graph); `__init__` stores
    `rope_theta` + selects `rope_backend`; `forward_static` /
    `forward_static_batched` call the fused rope and skip cos/sin under flashinfer.
    Oracle `forward`, `linear`, `_cos_sin`, `_attn` **AST-identical to main**.
  - `omoe/backends/rope.py` (new) — `reference_qk` / `flashinfer_qk` + `get`.
  - `omoe/backends/__init__.py` — `ROPE_BACKENDS` + `rope_backend_from_env`.
  - `omoe/ops/rope.py` — kept-variant `rope_qk` Op (`flashinfer_fused`) +
    `rope_selftest` (frozen `reference`/`make_inputs` untouched).
- **Final number: 3.18 → 2.61 ms/tok = 1.22x**, top-1 99.2%, GATE PASS.

## Roofline note — is the pointwise path at its limit now?
**Yes, at the launch/kernel-count floor for reuse.** After candidate 1 the
attention-block pointwise path is: rope = **1** fused kernel/layer (36/token,
0.085 ms) and qk_norm = **2** fused kernels/layer (72/token, 0.134 ms), all
already flashinfer-fused/batched-over-heads. Combined 0.218 ms = 7.4% of the
2.945 ms decode GPU-busy, all launch/overhead-bound (negligible bytes/FLOPs → no
roofline floor). The only lever left on this path is fusing the ~108 remaining
kernels/token into a custom norm+rope kernel (candidate 3) — but launch reduction
is **sub-linear under the CUDA graph** here (D2), so that is custom code for a
fractional, graph-hidden gain. The decode step is now dominated by the
weight-GEMMs — `mlp.gate_up` 21.8%, `mlp.down` 16.7%, `attn.qkv_proj`/`o_proj`
~21% — memory-bound on weight bytes at batch=1 (GEMM quantization; out of scope).
The pointwise-kernel target set by TASK §1 (~26% of decode) is closed to 7.4%.

## Environment manifest (from the gate)
```
python 3.12.13  torch 2.13.0+cu130  cuda 13.0
gpu NVIDIA B300 SXM6 AC  268 GiB  sm_103
weight footprint 8.823 GB
```

## Cost
- Wall-clock (`.task-started` 2026-07-12T09:19:49Z → 2026-07-12T10:50Z): **~91 min**.
- Candidates: **5** evaluated (1 shipped, 1 already-done, 3 rejected — 2 by
  measurement/argument without custom code).
- Acceptance-gate runs: **5** (baseline 128, fused 128, fused+hoist 128,
  negative-control, paged-attn A/B 128) + 3 profile_ops + 2 count_launches.
- All numbers measured on the B300; no estimates.
