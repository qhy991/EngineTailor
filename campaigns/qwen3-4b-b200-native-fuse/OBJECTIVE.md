# OBJECTIVE — Qwen3-4B B200 native assemble + multi-op fusion

## Owner-authorized campaign cell

- **Cell:** `native-qwen3-b200-fuse`
- **Status:** **OPEN**, explicitly opened by the owner on 2026-07-25.
- **Backlog:** `NE1`, **ELIGIBLE**.
- **Predecessor:** `qwen3-4b-b200-native-engine` (status=done, max_tasks hit).
  That campaign landed a torch-free, env-gated operator library covering the
  four SGL JIT seam ops plus SwiGLU (all default-OFF). This campaign **does not
  reopen** closed Qwen performance cells (serve c16 / B=1 TG-PP). It starts the
  floor at **Phase 2 `tpot`**: assemble those ops and raise fusion freedom for
  measurable decode progress.

## Inherited substrate (do not re-land)

Already on tip (default-OFF unless noted):

| Op | Flags / seam |
|---|---|
| fused add-RMSNorm A/B | `OMOE_RMSNORM_NATIVE_A` / `_B` via `sgl_jit_ops.fused_add_rmsnorm` |
| per-head q/k RMSNorm | `OMOE_QKNORM_NATIVE` via `fused_inplace_qknorm` |
| NeoX RoPE + KV store | `OMOE_ROPE_STORE_NATIVE` via `apply_rope_inplace_with_kvcache` |
| bare KV `store_cache` | `OMOE_KVSTORE_NATIVE` via `store_cache` |
| SwiGLU activation | `ANE_MLP_BACKEND=native-swiglu` |

Pattern authority: guard-clean backend seam (no `model.py` edits), torch-free
`.so` (objdump/nm), oracle-judged correctness, top-level `gate: PASS` in RESULT.

## Fixed target

- **Model:** Qwen3-4B
- **Hardware:** 1× NVIDIA B200, sm_100, CUDA 13.x
- **Precision:** BF16
- **Workload:** OpenAI-compatible continuous batching, capacity **16**,
  max length **2048**, greedy T=0, pad bucket 2.0, distinct prompts
- **Weights:** `/mnt/OS-oKqEXySb/models/Qwen3-4B`
- **Correctness authority:** `python -m omoe.gate 128` + negative control
- **Primary metric:** `qwen3_bf16_c16_graph_decode_ms_per_tok` (lower better)
- **Secondary:** isolated native fragment wall (CUDA-event) when claiming fuse

Baseline (record in PLAN on first task from a quiet GPU): tip graph decode and
c16 throughput with **all native flags OFF** (byte-default path).

## Goal

Use the merged standalone native operators to:

1. **Assemble** a partial native decode fragment (RMSNorm → q/k-norm →
   RoPE+KV / store → SwiGLU where wired) under one harness, proving end-to-end
   torch-free kernel calls on that fragment with gate/control green.
2. **Fuse** adjacent native ops in-source (same `.so` / one kernel or one
   launch family) to remove intermediate bf16 traffic — the freedom unlocked
   by owning the CUDA rather than calling FI/SGL JIT.
3. Only after a gate-green fuse clears the bar, consider **default-ON** for
   that fused path (kill switch required).

GEMM (QKV / gate_up / down) and decode attention remain **out of the first
wave** unless a measurement task proves a ≥5% e2e lever that is still
guard-safe. Prefer non-GEMM fuse first.

## First mandated experiment

Phase 2 begins with a **partial-assembly proof**, not a greenfield megakernel:

1. Turn ON the existing native flags for the seam ops that already exist;
2. Run gate + control + graph decode A/B vs all-OFF tip;
3. Name the hottest remaining intermediate write between native ops;
4. Dispatch the first multi-op fuse that removes that write (expected first
   candidate: `qknorm + rope_store` or `add_rmsnorm + qknorm` on the native
   surface).

Do not claim Phase-2 WIN from assembly alone. Assembly without a ≥5% default
path (or a documented phase SLA clear) is at most ENABLE.

## Acceptance classes

- **WIN:** fused / assembled path is default-ON (or owner-approved default),
  same-session A/B clears **≥5%** on the primary metric (or an explicit SLA in
  the task), gate/control PASS, regressions ≤1% on TG/c16 guards.
- **ENABLE:** gate-safe assembly or fuse substrate, default-OFF, no tip
  regression, named next consumer (fuse or default-ON flip).
- **STOP:** incorrect, slower beyond guardrail, or cannot exercise the native
  path under the fixed workload.

Every RESULT must include top-level `gate: PASS|FAIL` (not only `gate_flag_*`).

## Budget

- `max_parallel_workers: 2`
- `max_tasks: 12`
- `max_wall_hours: 48`
- `min_e2e_gain: 0.05`
- `max_consecutive_stops: 3`
- `auto_merge: true`

Workers: prefer `codex` / `gpt-5.6-sol` / `xhigh` unless the manager records a
reason to deviate.

## Explicitly out of scope

- Weakening oracle/gates;
- Relanding Phase-0/1 inventory/AOT work already merged;
- Claiming torch-free full decode while GEMM/attention still import torch/FI;
- Llama / Qwen3.5 work in this campaign;
- Tip-tree patches outside `orchestrate/campaign` dispatch.
