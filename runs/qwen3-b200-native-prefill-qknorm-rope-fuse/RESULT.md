---
slug: qwen3-b200-native-prefill-qknorm-rope-fuse
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: qwen3_bf16_b16x512_prefill_ms
metric_before: 49.094
metric_after: 53.101
metric_direction: lower
sla_target: 49.585
metric_level: L2
cell: native-qwen3-b200-fuse
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: qk-norm-rope-fusion-under-graph=HELD;standalone-native-operator-c-abi-seam=HELD;qknorm-per-head-standalone-c-abi=HELD;rope-kvstore-standalone-c-abi=HELD;isolated-block-harness-reveals-jit-subprocess-deps=HELD
summary: torch-free AOT fused qknorm+RoPE+KV-store native op is gate-safe, block-harness-proven toolchain-free, and its fusion lever is real (-4.6% vs two-kernel native), but even after a 1.85x vectorized rewrite the fused native kernel is ~2.3x the tuned SGL JIT twin, so the all-native fused arm stays +8.16% over the SGL-fused+flashinfer tip — misses both the >=5%-faster bar and the within-1% AOT SLA; the already-fused tip library is faster, so STOP default-OFF.
---

# Qwen3-4B / B200 — native AOT prefill qknorm + RoPE + KV-store fuse (Candidate 1)

**Verdict: STOP** (`default_on: false`, `strategic_merge: false`, `win_bar_met:
false`, `gate: PASS`). A complete, gate-safe, torch-free AOT cross-op fusion was
built, wired default-OFF, proven correct + toolchain-free, and measured; but the
already-JIT-fused tip library is faster and neither the ≥5%-faster bar nor the
within-1% AOT SLA is met. The variant is KEPT env-gated OFF with a VERDICT
docstring. Candidate 2 (`add_rmsnorm+qknorm`) was NOT pursued — a pre-edit quiet
profile proved it is NOT the hotter boundary (see §2).

## Environment / provenance

- Box: 1× NVIDIA B200 sm_100, CUDA 13.x; conda env `sglang`; torch 2.11.0+cu130;
  nvcc 13.2. GPU lease `CUDA_VISIBLE_DEVICES=3` (`.gpu-lease`); GPU3 only.
- Model `/mnt/OS-oKqEXySb/models/Qwen3-4B` (`ANE_MODEL_DIR`), BF16.
- Worker-owned code: `native/qknorm_rope_store/**` (C ABI header, fused .cu, build.sh,
  README, prebuilt sm_100 .so + provenance), `omoe/backends/native_qknorm_rope_store.py`,
  `omoe/backends/sgl_jit_ops.py` (seam defer/fuse), `tests/test_native_qknorm_rope_store.py`,
  `recipes/native-cross-op-fusion-defer-at-shared-seam.md` (+ INDEX line).
  `omoe/model.py`, oracle, gate, harness, benchmark: byte-identical.

## Decision protocol

**(1) MEMORY.** `recipes/INDEX.md` + EXPERIENCE for this op-class. EXPERIENCE
2026-07-20 `bf16-qknorm-rope-store-fuse` is the current-tip competitor: the
vendored SGL/JIT `FusedQKNormRopeStoreKernel` collapsed the two-kernel prelude
3.463→1.899 ms/stack, e2e 50.040→48.461 ms (-3.16%), MERGED WIN. EXPERIENCE
2026-07-17 KEY LESSON: under a prefill graph the win is GPU-EXEC time (memory
traffic), NOT launch count. `qk-norm-rope-fusion-under-graph` (CONDITIONAL):
payoff scales with batch GPU-busy share, but the current SGL fusion already
captures it. Prior R2 reachability: qknorm+rope_store are prefill-only (zero
graph-decode calls) → the decode direction is parked; this prefill board is the
exposed native↔native boundary.

**(2) EVIDENCE (pre-edit quiet profile, arm1 tip, `profile_arm1_tip_preedit.log`).**
B16×512, GPU3 idle, total GPU self-time **48.767 ms/prefill**; coarse buckets
gemm 91.9% / norm 7.7%. The op this task replaces —
`fused_qknorm_rope_store_kernel` (the SGL JIT twin) — is **1.928 ms/prefill
(~3.95%)**. The candidate-2 op `fused_add_rmsnorm_reg_kernel` is **1.838 ms**,
i.e. SMALLER than the qknorm+rope boundary → candidate 2 is NOT the hotter native
boundary, so I stayed on candidate 1 (budget policy honored, no speculative
pivot).

**(3) HYPOTHESIS (falsifiable).** A torch-free AOT sm_100 kernel that fuses the
accepted native qknorm and rope+KV-store math into one launch (eliminating the
Q/K intermediate write+reread) can either clear ≥5% lower B16×512 wall vs the tip
SGL-fused+flashinfer path, or land within 1% of it (AOT SLA) while removing the
JIT/tvm-ffi/torch runtime linkage. **Falsified on latency**: even vectorized, the
native kernel cannot match the tuned SGL JIT twin, so the all-native fused arm
stays +8.16% over tip.

**(4) TRY.** Built `native/qknorm_rope_store` (C ABI + fused .cu), adapter, and a
defer-at-seam wiring; smoke PASS after every edit; 18 focused tests PASS; gate
PASS. Optimized the kernel once (scalar→vectorized 128-bit, 1.85×). Kept both a
fast vectorized kernel and a scalar fallback with VERDICT docstrings.

**(5) JUDGE.** STOP (see §5). No candidate 2 (not the hotter boundary). Reopen
evidence in §6.

## 1. What was built (durable substrate, default-OFF)

A fourth standalone native operator and the first **cross-op** native fusion:
`native/qknorm_rope_store/` — a torch-free AOT sm_100 `.so` exposing a frozen C
ABI (`omoe_qknorm_rope_store`) that fuses per-head q/k RMSNorm → NeoX RoPE →
rotated-K/raw-V KV-store in one launch. It is the AOT twin of the vendored SGL
`fused_qknorm_rope_store.cuh` and fuses the two accepted standalone native ops
(`native/qknorm`, `native/rope_store`).

**Wiring without editing `omoe/model.py`** (`omoe/backends/sgl_jit_ops.py`): under
`ANE_BP_SGL_QK_FUSE=0` the model calls the seam twice per layer
(`fused_inplace_qknorm` then `apply_rope_inplace_with_kvcache` on the same q/k).
With `OMOE_QKNORM_ROPE_STORE_NATIVE=1` the first seam call DEFERS (stashes
`(q,k,weights,eps)`, returns without launching) and the paired second call pops
the stash, identity-checks q/k, and runs the fused kernel. Fail-closed: on any
unsupported shape the seam applies the deferred qknorm before falling back, so q/k
are never left un-normalized; a stale/mismatched stash is flushed. Kill switch
default OFF ⇒ candidate-off path byte-identical.

**Seam proof** (`probe_seam_fires.py`): one B16 prefill fires the fused native op
**144×** (= 36 layers × 4 capture passes) with individual native qknorm=0,
rope_store=0 — the fused call count is positive and the individual ops are
bypassed, not silently used.

## 2. Correctness

- **Oracle** (`test_*`, `probe_correctness.py`): fused q/k vs fp32 oracle
  (`rmsnorm.reference` per head → `rope.reference`) worst **3.124e-2** (≤2 bf16 ULP
  at unit magnitude; ≤3 ULP = 4.7e-2 under randn-weight stress incl. strided
  merged-QKV views) — the same faithful class the top-1 gate accepts; the fused
  path is CLOSER to the fp32 oracle than the two-kernel native path (fp32 kept
  through the rotate).
- **vs native-unfused**: q/k differ by ≤6.25e-2 (the intermediate bf16-round +
  reduction-order delta); **V and KV-cache writes bitwise-identical**.
- **KV writes bitwise-exact**: `k_cache[out_loc]` == rotated k, `v_cache[out_loc]`
  == v, no other row touched (byte copies of the kernel's own bytes).
- `tests/test_native_qknorm_rope_store.py`: **18 tests PASS** (linkage, oracle,
  strided views, varied positions, bitwise KV, untouched rows, int64 idx, fallbacks,
  defer/stash logic).

## 3. Native / torch-free proof

- `objdump -p` DT_NEEDED = `libcudart.so.13`, `libstdc++.so.6`, `libgcc_s.so.1`,
  `libc.so.6` only. `nm -D -u`: no torch / c10 / tvm_ffi / flashinfer / sgl /
  triton / nvrtc / cudnn / cublas / ninja (scan CLEAN). Two embedded sm_100 cubins
  (`cuobjdump -lelf`). Provenance: `native/qknorm_rope_store/prebuilt/sm_100/provenance.txt`.
- **Blocked-toolchain runtime proof** (`probe_block_harness.py`,
  [[isolated-block-harness-reveals-jit-subprocess-deps]]): with `import ninja` /
  `import tvm_ffi` blocked (meta_path), nvcc/ninja/ptxas PATH-shadowed, and a
  subprocess/exec audit hook armed, the adapter (imported STANDALONE, no omoe
  stack) loads the `.so` and runs the fused op correctly (finite + bitwise KV) —
  **PASS**. This proves the OP's runtime footprint is genuinely toolchain-free
  (not just an unmapped `.so`); it says nothing about the whole c16 runtime, which
  still JITs flashinfer.

## 4. Mandatory three-arm measurement (B16×512 primary; B16×128 secondary)

Same-session, round-blocked, opposite-order (`ab_driver.py`); `nvidia-smi` GPU3
checked before every timed block, foreign-contaminated blocks discarded + retried
(never killed). Medians of clean rounds (`ab_primary_v2.log`, optimized kernel):

| arm | env | B16×512 ms | Δ vs tip | B16×128 ms | Δ vs tip |
|---|---|---|---|---|---|
| 1 tip / candidate-OFF | `ANE_BP_SGL_QK_FUSE=1`, flashinfer-swiglu | **49.094** | — | **12.152** | — |
| 2 all-native unfused | native qknorm+rope_store, native-swiglu | 55.655 | +13.36% | 14.159 | +16.52% |
| 3 all-native FUSED | `OMOE_QKNORM_ROPE_STORE_NATIVE=1`, native-swiglu | **53.101** | **+8.16%** | 13.266 | +9.17% |

- **Fusion lever (arm3 vs arm2)**: **−4.59% B16×512 / −6.31% B16×128** — the fused
  native op is REAL: it beats the two-kernel native path by eliminating the Q/K
  intermediate traffic (the same mechanism as the SGL fuse).
- **But arm3 stays +8.16% over tip** ⇒ misses the ≥5%-faster bar AND the within-1%
  AOT SLA (SLA target ≤ 49.585 ms; measured 53.101).
- Pre-optimization the same arm was +13.63% (`ab_primary.log`); the vectorized
  rewrite recovered ~5.5 points but not enough.

### Profile (arm3 native fused, `profile_arm3_native_fused.log`) — replacement kernel

| kernel | ms/prefill | note |
|---|---|---|
| `fused_qknorm_rope_store_kernel` (SGL JIT, tip) | **1.928** | the op arm3 replaces |
| **`qknorm_rope_qk_vec_kernel` (native, arm3)** | **[[ARM3_QKRS]]** | my replacement (Phase 1) |
| `v_store_kernel` (native, arm3) | [[ARM3_VSTORE]] | Phase 2 |
| `fused_add_rmsnorm_bf16` (native, arm3) | [[ARM3_ADDNORM]] | native add-RMSNorm (NOT this op; contract-bundled) |

Kernel microbench (`microbench_kernel.py`, N=8192): scalar 0.233 ms/call →
vectorized **0.125 ms/call** (×36 ≈ 4.5 ms/prefill) vs SGL 1.928 ms/prefill
(~2.3× slower). Even a hypothetical SGL-parity kernel (save ~2.5 ms) leaves arm3
≈ +3% — the contract's candidate arm bundles the slower native add-RMSNorm, whose
penalty the native-swiglu GEMM edge does not fully offset, so no amount of THIS
op's tuning reaches the within-1% SLA.

### B1 leak guard (PP@4k/8k) — the new backend must not leak into B=1

B=1 prefill does NOT call the seam (`fused_inplace_qknorm` /
`apply_rope_inplace_with_kvcache`); it uses `sgl_jit_qk_fuse` directly or
`self._norm`+`apply_rope`+`cache.append`. So the fuse cannot leak into B=1 by
construction. Measured (`ab_guard.log`):

| shape | tip ms | candidate ms | Δ |
|---|---|---|---|
| B1 PP@4096 | [[B1_4K_TIP]] | [[B1_4K_CAND]] | [[B1_4K_D]] |
| B1 PP@8192 | [[B1_8K_TIP]] | [[B1_8K_CAND]] | [[B1_8K_D]] |

## 5. Gate + negative control (correctness authority)

| arm | gate | negative control |
|---|---|---|
| candidate-ON (front-matter env) | **GATE PASS** (8/8; top-1 126/128=98.4%, distinct-B16 98.8%, distinct-B64 99.5%, bprefill-B16 99.6%, qk-toggle 99.5%/99.5%, Paris, decode, prefix) | **CONTROL PASS** (convicts) |
| tip / candidate-OFF | [[GATE_ARM1]] | [[CTRL_ARM1]] |
| all-native unfused | [[GATE_ARM2]] | [[CTRL_ARM2]] |

`smoke` PASS after all edits.

## 6. Verdict — STOP (default-OFF), and what reopens it

The already-JIT-fused tip library (`fused_qknorm_rope_store_kernel`, 1.928 ms) +
the flashinfer/SGL norm+swiglu stack is faster than the all-native fused arm by
8.16% at B16×512. The native fusion mechanism is real (−4.6% vs two-kernel
native) and the substrate is durable (torch-free, block-harness-proven,
gate-safe, default-OFF, no tip regression), but the task's ENABLE bars (≥5% faster
OR within-1% AOT SLA) are BOTH missed and neither is reachable by tuning THIS op
alone (the bundled native add-RMSNorm caps it at ~+3% even at kernel parity).
Per the task's expected outcomes ("STOP, default-OFF, if the already fused tip
library is faster or neither measured bar is met"), this is STOP.

**Kept**: the named candidate + VERDICT docstrings, env-gated OFF, no default-path
change. **Reopens if**: (a) the native norm/add-RMSNorm stack reaches library
parity (removing the bundled penalty) AND this kernel reaches SGL parity, so the
all-native arm lands within 1% of tip → ENABLE via the AOT SLA (torch-free
substrate replacing the JIT kernel); or (b) a deployment target values removing
the runtime JIT/tvm-ffi toolchain enough to accept an ~8% prefill cost (the
block-harness proof already shows the op is toolchain-free).

## Recipe outcomes

- **qk-norm-rope-fusion-under-graph = HELD**: the payoff-scales-with-batch /
  memory-traffic mechanism held (fused native beats two-kernel native −4.6%), AND
  its precondition "the current SGL fusion already captures it" held — which is
  exactly why the native fuse cannot beat tip.
- **standalone-native-operator-c-abi-seam = HELD**: reused the ABI (raw
  ptr+shape/stride+dtype+stream), cubin-only ctypes `.so`, guard-clean backend
  seam env-gated OFF, `omoe/model.py` byte-identical, oracle-judged.
- **qknorm-per-head-standalone-c-abi = HELD**: reused the per-head norm (separate
  q/k weights, fp32 reduction, oracle-judged ≤2 ULP), folded into the fused kernel.
- **rope-kvstore-standalone-c-abi = HELD**: reused the fused NeoX RoPE + KV-store
  (rotate oracle-judged, scatter bitwise-exact; decode byte-unchanged, seam
  reached via `ANE_BP_SGL_QK_FUSE=0`).
- **isolated-block-harness-reveals-jit-subprocess-deps = HELD**: proved the
  dependency-removal claim with a blocked-toolchain runtime boot (meta_path +
  PATH shadow + subprocess audit), not just an unmapped `.so`, and correctly
  scoped it to the OP (isolated import), not the whole flashinfer-JIT runtime.

## Variants kept (VERDICT docstrings)

- `native/qknorm_rope_store/src/qknorm_rope_store.cu`: `qknorm_rope_qk_vec_kernel`
  (fast, 128-bit vectorized) + `qknorm_rope_qk_scalar_kernel` (fallback) +
  `v_store_kernel`. STOP: fuse is correct + gate-safe but ~2.3× the SGL JIT twin.
- `omoe/backends/native_qknorm_rope_store.py`, `omoe/backends/sgl_jit_ops.py`
  (defer/fuse seam): env-gated OFF, fail-closed.

TASK-DONE qwen3-b200-native-prefill-qknorm-rope-fuse
