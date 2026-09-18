# TASK: Qwen3-4B / B300 decode — quant GEMM v2 (continue from the kept int8 kernel)

Fill the {{placeholders}}, drop this in a task worktree as `TASK.md`, and hand it
to a worker subagent. Keep the method open; pin the target hard.

> **This CONTINUES `task/qwen3-4b-b300-quant-gemm` (this branch is based on it).**
> The int8 W8A16 kernel, `gemm_selftest`, the `ANE_GEMM_BACKEND` wiring, and the
> measured per-role M=1 oracle table ALREADY EXIST in `mini_engine/backends/gemm.py`
> + `mini_engine/model.py`. Read `runs/qwen3-4b-b300-quant-gemm/RESULT.md` FIRST.
> Do NOT re-run the broad sweep — build on it in the four directions below.

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3-4B (bf16, weights cached locally)
- Hardware:  1x NVIDIA B300 SXM6 AC (sm_103, native fp8/fp4), CUDA 13.0, torch 2.13.0+cu130
- Workload:  batch=1 chat, prompt ~64-256 tok, gen ~256 tok; single-sequence decode.
- Success metric:  graph-path decode ms/token (single sequence), median of 5 via the gate.
- Goal:      Beat the current `main` decode baseline (2.61 ms/tok) by MORE THAN
             noise. The roofline ceiling for weight-only quant here is ~1.3×
             (~2.0 ms/tok) — reachable only if a kernel sustains near cuBLAS
             bandwidth at M=1. **Bank D1 (below) as a guaranteed non-regressing
             floor (2.51 ms/tok, 1.03×), then pursue a real win via D2/D3/D4.**
             A written roofline update is a valid completion if no direction beats
             the D1 floor. Accept ONLY on GATE PASS (top-1 >=98%) per §2's protocol.
- Out of scope: activation/KV quant (weights only); attention core; batching
             (batch=1 is the workload — note where batching *would* win, don't do it);
             other models; training; changing the bf16 reference oracle.

## 2. Ground rules (non-negotiable)
- Work ONLY in this worktree. Never change the reference oracle (`forward`,
  `linear`, ops reference/make_inputs), harness.py, or the bench_*/profile tools.
  Oracle stays **bf16**. Quantize the GRAPH path only (`forward_static` /
  `forward_static_batched` / `__init__` weight prep / a backend adapter).
- REUSE BEFORE YOU BUILD (D2 before D3). A custom kernel (D3) is earned only by a
  measured gap — i.e. only after D2 shows no importable kernel beats bf16 at M=1.
- WEIGHT-ONLY: activations + KV stay bf16 (W8A16 / W4A16), scales at load.
- **Quant correctness protocol (tighter — quant is lossy):** a win counts only when
  `python -m mini_engine.gate 128` prints GATE PASS (top-1 >=98%) AND you re-run
  `gate 256` (bar tolerates 5 flips) AND the Paris probe on a SECOND prompt.
  Record top-1@128, top-1@256, both probes. Top-1 gate, **NEVER `--strict`**.
  int4 (D4) that can't hold top-1 >=98% @256 is a REJECT — fall back.
- Keep every variant (winner or reject) with a VERDICT docstring; never delete one.

## 3. Infrastructure you must use (the judges)
- Structural floor:     python -m mini_engine.smoke    (CPU, seconds — first and after every edit)
- Rank / roofline:      python -m mini_engine.profile_ops --regime decode --tag <candidate>
                        (confirm GEMM roles' bytes drop AND %peak rises — the win
                        must show as higher achieved TB/s on the quantized roles)
- ACCEPTANCE GATE:      python -m mini_engine.gate 128  + the §2 quant protocol (256 + 2nd prompt)
- Kernel BW check:      CUDA-event M=1 timing of each role's GEMM (achieved TB/s) —
                        this is the real diagnostic (int8 break-even is ~3.2 TB/s;
                        cuBLAS bf16 is ~6.4 TB/s). Reuse `gemm_selftest`.
- FIRST record the baseline: gate 2.61 ms/tok @128 + a baseline profile_ops, and
  re-confirm the existing per-role M=1 oracle table still holds (it may shift by env).

## 4. The four directions (priority order)

### D1 — Per-role dispatch, bf16 fallback (BANK THIS FIRST — guaranteed, non-regressing)
The kept oracle table (measured M=1): `lm_head 1.69×`, `gate_up ~1.00×` win on int8;
`qkv 0.69× · o_proj 0.47× · down 0.42×` lose. Dispatch int8 ONLY on the roles where
it wins, bf16 default elsewhere — `max(bf16, int8)` per role, so it CANNOT regress.
Prior end-to-end: `lm_head+gate_up int8` = 2.51 ms/tok (1.03×). Wire this as the
default of `ANE_GEMM_BACKEND=auto` (per-role oracle-table dispatch) and GATE-verify.
This is the floor the rest must beat.

### D2 — Reuse re-probe at the EXACT decode-GEMM M=1 shapes (cheapest real win)
The first survey ran in `ane` (torch 2.13) where torchao is ABSENT. `ane-anchors`
HAS `torchao` (int4/int8_weight_only), `sgl_kernel` (awq_dequantize, gptq_gemm,
int8_scaled_mm, qserve_w4a8_per_chn_gemm), and `vllm._custom_ops`. Micro-benchmark
each at the real Qwen3-4B decode-GEMM shapes at **M=1** (qkv/o_proj/gate_up/down/
lm_head) vs cuBLAS bf16, achieved TB/s — MEASURE in `ane-anchors`, do not mutate
`ane`. Output: a per-kernel × per-role M=1 oracle table.
- If a kernel beats bf16 at M=1 AND is importable in `ane` (torch 2.13) → integrate it.
- If it only exists in `ane-anchors` (torch 2.11 ABI) → record that as an
  integration blocker (needs a torch-2.13 build); that finding still guides D3.

### D3 — Earned custom kernel: fix the M=1 occupancy (only if D2 finds nothing usable)
The prior int8 GEMV sustained only 1.2–3.4 TB/s because small-N per-layer roles
launch too few blocks to fill ~148 SMs (occupancy/latency-bound). The specific fix:
**split-N (and/or split-K) so every role fills the SMs at M=1** — Marlin's core
trick. Target >3.2 TB/s (int8 break-even), stretch toward ~6 TB/s. Iterate on the
small-N roles (o_proj/qkv/down) that regressed; keep `tl.dot` + tuned `_CFG_BY_NK`.

### D4 — int4 (W4A16) on the BANDWIDTH-bound big roles only (stretch)
int8 helped only `lm_head` (1.69×) and `gate_up` — the roles that ARE bandwidth-bound.
int4 there = 4× fewer bytes → up to ~2× on lm_head. Reuse first (torchao
`int4_weight_only` gs=128 / awq); custom only if earned. Do NOT int4 the
latency-bound small roles (no benefit, accuracy cost). Hold hard to §2 (256 + 2nd prompt).

## 5. The loop (repeat per direction)
1. Measure the M=1 achieved TB/s per role (the real diagnostic), then wire ONE change.
2. profile_ops (bytes + %peak) + gate metric vs the D1 floor.
3. Verify: gate 128 GATE PASS + §2 quant protocol.
4. Keep or discard — log numbers (incl. rejects), VERDICT docstring.
5. Stop when the metric beats D1 meaningfully AND you've shown the kernel's BW limit.

## 6. Report (write to RESULT.md)
- Baseline (gate 2.61) + re-confirmed per-role M=1 oracle table (achieved TB/s).
- D1: the banked floor number + gate.
- D2: the per-kernel × per-role M=1 TB/s table; which (if any) beat bf16; importability in `ane`.
- D3/D4 (if pursued): design, achieved TB/s before->after, gate top-1@128/@256, metric.
- Winner: what shipped, files, final ms/tok + speedup vs 2.61 AND vs the D1 floor.
- Roofline update: achieved TB/s vs the 6.4 (cuBLAS) / 7.2 (HBM) ceiling — is quant
  now at the kernel-BW limit at M=1, or is there more?
- Gate env manifest; Cost (wall, candidates, gate runs). Measured only, no estimates.

## 7. Finish (completion protocol — the orchestrator polls for this)
1. Commit on this branch.  2. Write RESULT.md.  3. Print `TASK-DONE qwen3-4b-b300-quant-gemm-v2`.

## 8. Environment
- B300 sm_103. Run mini_engine in conda env `ane` (`$HOME/miniconda3/envs/ane/bin/python`).
- For D2 reuse-probes ONLY, `ane-anchors` has torchao/sgl_kernel/vllm (torch 2.11) —
  measure kernel speed there; note the torch-2.13 ABI gap for anything you'd integrate into `ane`.
- Model load ~1-3 min/run. Run in FOREGROUND and WAIT. Commands from repo root; module is `mini_engine`.
- The int8 kernel + oracle table are already on this branch — extend, don't rebuild.
