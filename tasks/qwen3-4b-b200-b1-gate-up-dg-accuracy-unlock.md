# TASK: Unlock a second DeepGEMM block-scale role (`gate_up`) for Qwen3-4B B=1 FP8 prefill on B200

Reuse-first. Work ONLY in this worktree. Never edit the reference oracle
(`forward`/`_attn`/`_cos_sin`/`linear` in model.py), `harness.py`, `gate.py`, or
the bench/profile tools — they are the judges.

## 1. Target (fixed — do not change)
- Model:     Qwen/Qwen3-4B (bf16 weights cached at `$ANE_MODEL_DIR`)
- Hardware:  1× NVIDIA B200 (sm_100)
- Workload:  B=1 prefill, PP@4k and PP@8k (graph path), fp8
  (`ANE_PREFILL_GEMM=fp8`). Cell 2 (B=1 PP) — OPEN.
- Success metric: B=1 fp8 **PP@8k ms** (median-of-5, interleaved A/B), with
  PP@4k reported alongside; TG guardrail unregressed.
- Goal: land a **second** DeepGEMM block-scale role (priority `gate_up`;
  stretch `{gate_up, down}` = `mlp`, or `all`) on top of the merged `down`-only
  path, clearing **PP@8k ≤ down-only median − 1.0 ms** (hard) at a GATE PASS,
  OR a written STOP that no accuracy-safe scale recipe exists.
- Headroom (measured — REQUIRED): `runs/explore-8/sm100-gemm-frontier/REPORT.md`
  §5.1/§6 — `gate_up` second role recovers **~2.5 ms @8k (~4.7%)** vs the
  accepted `down`-only wall; optimistic `all`-DG floor **~3.5 ms (~6.7%)**.
  Denominator = accepted B=1 fp8 PP **23.67 / 52.95 ms** @4k/8k
  (`runs/qwen3-4b-b200-b1-selective-deepgemm/RESULT.md`).
- Budget (REQUIRED): ≤1 GPU-evening, ≤5 candidates, ≤2 full gate runs. Bar
  missed within budget → record STOP in RESULT.md and finish; do NOT self-extend
  or pivot — new levers go to BACKLOG.md.
- Out of scope: decode / batched defaults / full-model NVFP4 / bf16 path /
  lm_head B=1 fp8 (UE8M0 coarseness STOP stands).

## 2. Why this is a precondition-FLIP, not a re-run of the B28 STOP
- **B28 (`b1-selective-deepgemm`, MERGED-WIN 2026-07-21):** the maximal
  gate-green SLA-clearing role subset for the **group-128 UE8M0** batched
  weights was **`down` alone**; every 2+ role combo (down+qkv 125, gate_up+qkv
  123, mlp/all stage-1 ≤125/128) went **gate-red** — a *diffuse* B=1
  residual-stack top-1 margin, each block-scaled role spending a slice.
- **B26 (`fp8-rowwise-deepgemm-rootfix`, STOP 2026-07-21):** at rowwise
  granularity UE8M0 exponent rounding adds only ~0.3% rel-L2; the B=1 DeepGEMM
  deficit is the **coarser block granularity** (1×128 act / 128×128 wt), NOT the
  scale format. It explicitly names the real cure: **"quant-side (offline
  SmoothQuant / channel equalization to shrink block dynamic range) or finer
  block granularity"** — neither has been tried for a second role.
- **The untried precondition:** a *finer or mixed* act-quant scale
  (group-64, or gate_up-rowwise + down-block, or SmoothQuant-equalized weights)
  that shrinks the block dynamic range enough for `gate_up` to hold stage-1
  ≥126/128. That is a new mechanism, so this is dispatchable — not a skip.

## 3. RISK — prove the cheap gate before the dear one
The B26 rootfix hit two walls you must dodge or confirm early:
1. **`_C.so` host rebuild:** a DeepGEMM FP32/finer-epilogue path needed a host
   `.so` rebuild (header-only edits were insufficient). If your finer-scale path
   requires that, it is likely out of budget → note it and pivot to the
   **mixed-role** recipe (keep gate_up rowwise `_scaled_mm`, only add a *second*
   block role you can express in the existing graph-capturable quant kernel).
2. **CUTLASS ordinary-fp8 stage-1 = 97.7% FAIL** — do not reach for
   `sgl_kernel.fp8_scaled_mm` as the "finer" path; it is already a known gate
   loser at B=1.

**Order (cheap → dear):**
1. **Microbench only** (idle GPU, `flock /tmp/ane-b200-gpu-*.lock`,
   `nvidia-smi --query-compute-apps` clean first): `gate_up`/`down` @ M=4096/8192
   — rowwise `_scaled_mm` vs DeepGEMM-group128 vs candidate group-64/mixed scale.
   Record ms + max-rel vs bf16. Confirm the candidate is **graph-capturable with
   no host sync** (emits its scale in one kernel) BEFORE any gate.
2. **Stage-1-only scan** (128 prompts, `omoe.gate` stage-1 slice — NOT full
   gate): masks {`down`, `gate_up`, `mlp`} × scale recipe. GEMM rows are
   M-independent, so the short T≈136 trajectory faithfully predicts T=4k/8k
   numerics (B28 mechanic).
3. **Only if a mask reaches stage-1 ≥126/128:** same-session interleaved A/B
   PP@4k/8k (median-of-5) + at most **1** full `python -m omoe.gate 128`.

## 4. Ground rules (non-negotiable)
- REUSE BEFORE YOU BUILD. Prefer the existing `*_w_dg` weights + the
  graph-capturable SGL group-quant kernel over new kernels. Custom code must be
  justified by a measured gap.
- Every accepted change passes the teacher-forced top-1 gate (≥98%,
  `python -m omoe.gate 128` → GATE PASS) on both the fp8 default and the bf16
  default (kill-switch). Faster-but-wrong = FAILED.
- Keep every variant with a VERDICT docstring; a reject is a re-scorable
  hypothesis, never deleted. Env-gate the role selection
  (extend `ANE_B1_FP8_DG_ROLES` / add a scale-recipe env), default unchanged
  (`down`) unless a candidate clears the WIN bar at GATE PASS.
- `python -m omoe.smoke` first and after every edit — must PASS.

## 5. WIN bar / STOP
- **WIN:** stage-1 ≥126/128 AND full gate PASS (fp8 + bf16) AND PP@8k ≤
  down-only median − **1.0 ms** (hard; stretch −2.5 ms toward `all`-DG) AND TG
  unregressed. Then merge-eligible (default flip or opt-in per the margin).
- **STOP (record + finish, do not extend):** no scale recipe holds
  mlp/gate_up ≥126/128; OR a green mask yields PP@8k gain <0.5 ms; OR the only
  finer path needs a `_C.so` rebuild outside budget; OR Gate A max-rel blows the
  fp8 error class. Say what evidence reopens it (e.g. a graph-capturable
  non-UE8M0 SM100 block path, or SmoothQuant-equalized weights landing).

## 6. Report (RESULT.md) + Finish
- Target metric + measured `main` baseline (down-only PP@4k/8k, this box, gate).
- Each candidate: scale recipe, stage-1 %, full gate verdict, before→after ms —
  include rejects. Winner (if any): files, final number, speedup. Roofline note.
- The gate's environment manifest block, pasted. Cost: `.task-started`→now
  (UTC), candidates, gate runs. Recipes consulted (held/didn't):
  `blockscaled-fp8-scope-by-M`, `norm-quant-fold-blockscale-fp8`.
- Measured numbers only. Then: commit on this branch, write RESULT.md, print
  `TASK-DONE qwen3-4b-b200-b1-gate-up-dg-accuracy-unlock`.

## 7. Environment
```bash
source $HOME/miniconda3/etc/profile.d/conda.sh && conda activate sglang
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
```
GPU: single idle B200 via `flock` on `/tmp/ane-b200-gpu-<n>.lock`; verify idle
with `nvidia-smi --query-compute-apps` before trusting any wall A/B (flock does
not exclude non-lock foreign processes — a repeated EXPERIENCE measurement trap).
Run all commands from repo root; module is `omoe`.
