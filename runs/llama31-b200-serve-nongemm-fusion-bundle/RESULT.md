---
slug: llama31-b200-serve-nongemm-fusion-bundle
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 2921.71
metric_after: 3332.27
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
recipe_outcomes: kv-write-fusion-combined-buffer=HELD;residual-add-norm-fusion=HELD;gemm-swiglu-epilogue-fusion=DID_NOT_HOLD
summary: A guard-safe non-GEMM decode bundle (combined-KV single-scatter write + fused_add_rmsnorm) lifts exact same-session VibeSys c16 by +8.97-15.96% per pair (pooled +14.05%, both pairs+pooled >=5%, 0 failed) at faithful B=16 batched-graph top-1 98.32-98.85% (KV bit-identical, add-norm <=1 ULP); silu_and_mul DID_NOT_HOLD the 98% razor and is dropped; default flipped ON with an ANE_LLAMA_DECODE_NONGEMM_FUSION=0 byte-identical rollback.
---

# RESULT — LS18 non-GEMM decode-gap fusion bundle (combined-KV write + fused_add_rmsnorm)

Campaign `llama31-8b-b200-serve-structural`, backlog **LS18**, cell 10, direction
`non-gemm-decode-fusion`, floor 4.2. The LS16 board's **RANK 1 (~8.9%)** lever,
resurrected after the overlap + async-SSE host WINs flipped the c16 decode loop to
GPU-decode-bound (translation ~1.0×, up from 0.19×). One guard-safe bundle in the
`forward_static_batched` graph body, kill switch `ANE_LLAMA_DECODE_NONGEMM_FUSION`.

**Tip base:** `c4574b9` (`.task-base`). Worker commit adds the bundle
(`omoe/model_llama.py` body + `omoe/backends/nongemm_fusion.py` +
`omoe/backends/fp8_gemm.py` additive `fuse_silu` kwarg). Branch
`task/llama31-b200-serve-nongemm-fusion-bundle`.

## Decision protocol
1. **MEMORY** — recipes `kv-write-fusion-combined-buffer` (WIN, bit-identical),
   `residual-add-norm-fusion` (CONDITIONAL, "check gap exposure first"),
   `gemm-swiglu-epilogue-fusion` (WIN prefill; decode = standalone silu_and_mul).
   The struct-gap-probe (LS10) named the exact bundle + component breakdown.
2. **EVIDENCE** — the served c16 decode step is 99.9% GPU-busy (postfp8-board);
   the non-GEMM gap = KV-write (index scatter ×2) + unfused SwiGLU + separate
   residual-add/norm. Sized each with a round-blocked B=16 CUDA-event decode A/B
   (§4). Top removable: combined-KV write + fused add-norm.
3. **HYPOTHESIS** — a guard-safe {combined-KV write, fused_add_rmsnorm}(+opt
   silu_and_mul) bundle removes ≥0.32 ms/step of non-GEMM decode ⇒ ≥5% c16 at
   ~1.0× translation, ≤1-ULP faithful.
4. **TRY** — implemented behind one kill switch with per-fusion sub-gates; smoke
   after each edit; the B=16 batched-graph top-1 razor is the accept authority
   (gate_llama does not exercise `forward_static_batched`).
5. **JUDGE** — WIN: combined-KV (bit-identical) + fused_add_rmsnorm (≤1 ULP) clear
   the razor with margin and the c16 bar; standalone silu_and_mul DID_NOT_HOLD the
   per-fusion 98% razor (dropped, kept opt-in).

## 1. Baseline + guardrails (GREEN)
| check | result |
|---|---|
| GPU lease / exclusivity | `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`); GPU0 **0 MiB / 0%** idle at start and between every c16 arm |
| host loadavg | ~29–35 (shared host; recorded per arm) |
| `python -m omoe.smoke` | **SMOKE PASS** (before + after every edit) |
| `python -m omoe.gate_llama 128` | **GATE PASS** — top-1 127/128 = 99.2%, B=4 64/64 = 100%, prefix-KV OK, "Paris" PASS; eager decode 4.80 ms/tok |
| `... --negative-control` | **CONTROL PASS** — B=1 89.1% + B=4 92.2% both correctly REJECTED |
| B=1 TG (tip) | first BENCH-INVALID (host noise), VALID on retry: TG@4096 4.971 / TG@8192 5.218 ms/tok |
| env | python 3.12.13, torch 2.11.0+cu130, CUDA 13.0, B200 sm_100 178 GiB; norm=flashinfer; fp8 decode-GEMM default-ON (served tip) |

## 2. Guard self-check
```
$ python orchestrate/guard.py task/llama31-b200-serve-nongemm-fusion-bundle --worktree $PWD
guard: PASS — judges and oracle untouched by this branch.
```
Body-only edits to `forward_static_batched` + editable `omoe/backends/*`;
function-local imports; frozen `linear/_llama_rmsnorm/_llama3_inv_freq/__init__/
_cos_sin/_attn/forward/forward_batched` AST-identical; no ambient/`__init__`
change. `_cand_norm` untouched (reused unchanged). No WARN/VIOLATION.

## 3. The bundle (each fusion, faithfulness)
Kill switch `ANE_LLAMA_DECODE_NONGEMM_FUSION` (read ONCE at capture, baked into
the decode graph). OFF ⇒ byte-identical current tip. Sub-gates `ANE_NGF_KV /
_ADDNORM / _SWIGLU` for A/B isolation. Reached only when a combined `kv_buf` is
provided + FlashInfer fused entrypoints exist (else the tip fallback ⇒ smoke /
B=1 / prefill / oracle exact).

- **combined-KV write (HELD, bit-identical).** The served decode already stores KV
  in one `(B,max_len,2,n_kv,d)` buffer (`k_buf`/`v_buf` are index-0/1 views). The
  tip still writes them with two advanced-index scatters. Rotating q/k with the
  **in-place** FlashInfer RoPE (verified bit-exact to the out-of-place fused RoPE,
  max|Δ|=0) leaves `[k|v]` contiguous in the `qkv` tail ⇒ ONE scatter of the free
  `(B,2,n_kv,d)` view. Same bytes at the same positions, and it also drops the
  out-of-place RoPE's two `.contiguous()` copies. **B=16 top-1 vs tip = 100.000%
  on both test batches (2560/2560, 4096/4096).**
- **fused_add_rmsnorm (HELD, ≤1 ULP).** Folds each residual add into the next
  RMSNorm (`residual += delta` bit-exact bf16; `rmsnorm(residual)*w` ≤1 ULP vs the
  tip's flashinfer `_cand_norm`). **B=16 top-1 vs oracle 98.32% (batch A, +9 tok)
  / 98.85% (batch B, +35 tok) — ≥ the tip on both; vs tip 98.71% / 98.90%.**
- **silu_and_mul (DID_NOT_HOLD).** Standalone `flashinfer.silu_and_mul` scored
  **97.93% < 98%** vs the oracle on the hard batch A (−3 tok) — fails the
  per-fusion 98% razor. Dropped from the shipped bundle; kept opt-in default-OFF
  (`ANE_NGF_SWIGLU=1`) with a DID_NOT_HOLD note.

**Shipped bundle = combined-KV write + fused_add_rmsnorm.** Focused B=16 top-1
(the faithfulness authority — `forward_static_batched` batched graph, teacher-
forced on the eager oracle):

| batch | tip | KV+ADDNORM (bundle) | neg-control |
|---|---|---|---|
| A (in48/out160, 2560) | 2510/2560 = 98.05% (+2) | 2517/2560 = **98.32% (+9)** | ON+broken 4.98% (REJECTED) |
| B (in64/out256, 4096) | 4047/4096 = 98.80% (+33) | 4049/4096 = **98.85% (+35)** | — |

`gate_llama 128` PASS (eager path unchanged) + negative control convicts (§6).

## 4. Focused decode A/B (GPU time under graph, round-blocked)
Served config (fp8 decode-GEMM ON, attn-scale ON, max_len=2048, B=16, in=128);
CUDA-event GPU time over K=400 replays/arm, round-blocked interleave.

| arm | median ms/step | Δ vs OFF | % of OFF |
|---|---|---|---|
| OFF (tip) | 4.2848 | — | — |
| KV only | 4.0064 | +0.2791 | +6.51% |
| ADDNORM only | 4.1887 | +0.0969 | +2.26% |
| **BUNDLE (KV+ADDNORM)** | **3.9123** | **+0.3725** | **+8.69%** |

Realized **+0.373 ms/step == the board's ~0.37 ms RANK-1 estimate**, even without
silu_and_mul — combined-KV over-delivers (+0.279 vs ~0.18 board est) because the
in-place RoPE also removes the two `.contiguous()` copies + fresh q/k allocations.
(Below the 0.50 ms/step alt-bar, so the WIN rests on the ≥5% c16 primary bar.)

## 5. Exact opposite-order c16 A/B (2 pairs + pooled)
Same leased GPU0, global prewarm + 3 warmups/arm (discard) + 5 measured (median),
VibeSys accuracy PASS per arm, GPU proven idle between arms. ON =
`ANE_LLAMA_DECODE_NONGEMM_FUSION=1`; OFF = unset (byte-identical tip). fp8 decode
default-ON on both arms.

**Run 1 — one INVALID pair (retried per contract).** pair1's ON arm suffered two
host-contention collapses (run2 1699.5 / run3 1718.7, completed 272 vs ~528 — a
transient loadavg-~35 throughput halving); its median was dragged to 3114.4 ⇒
pair1 −0.54%. pair1 OFF clean (3131.3), pair1 ON clean-run median 3316.5 ⇒ +5.91%,
matching pair2 (clean, **+5.96%**), pooled +5.36%, 0 failed, accuracy PASS all
arms. Contaminated ON arm ⇒ invalid pair ⇒ retry once (evidence/c16/).

**Run 2 (retry, authoritative):**

| pair | OFF median | ON median | Δ% |
|---|---|---|---|
| pair1 (OFF→ON) | 2920.08 | 3386.16 | +15.96% |
| pair2 (ON→OFF) | 3020.97 | 3291.82 | +8.97% |
| **pooled** | 2921.71 | 3332.27 | +14.05% |

Total failed requests: 0. All VibeSys accuracy PASS: yes (4/4 arms). Each arm
reproduces within 5% across pairs (OFF 2920 vs 3021 = 3.4%; ON 3386 vs 3292 =
2.9%); both pairs + pooled clear ≥5%. pair2 (+8.97%) matches the focused decode
A/B (+8.69%); pair1/pooled are higher off the lower pair1-OFF baseline — the
conservative claim is the smallest clean pair, **+8.97%**. All GPU0 idle (0 MiB)
between arms; loadavg ~29–32. (evidence/c16v2/; run-1 raw in evidence/c16/)

## 6. Final guardrails
- `python -m omoe.smoke` → **SMOKE PASS**
- `python -m omoe.gate_llama 128` (default path, bundle default-ON) → **GATE PASS**
  top-1 127/128 = 99.2%, B=4 64/64 = 100%, prefix-KV OK, "Paris" PASS; eager
  decode 4.80 ms/tok
- `... --negative-control` → **CONTROL PASS** (B=1 89.1% + B=4 92.2% REJECTED)
- guard self-check → PASS (§2, re-run after the default flip)
- **service-semantic parity (OFF vs ON, 16 concurrent temp=0 streams):**
  **finish_reason 16/16 match**, 7/16 byte-identical over free-running 128-token
  gens. OFF is byte-identical to the tip by construction (master OFF = tip loop);
  the 9 divergences are the expected ≤1-ULP argmax cascades from fused_add_rmsnorm
  (combined-KV is bit-identical) — free-running byte-identity is not expected for
  a ≤1-ULP fusion (P≈0.983^128), the same faithfulness class as the merged
  fp8-decode / RoPE / norm WINs. The teacher-forced B=16 top-1 (98.32–98.85%) is
  the faithfulness authority, and all 4 c16 arms passed VibeSys accuracy (§5).
- **B=1 TG (candidate default-ON vs tip):** TG@4096 4.903 ms/tok (0.986× tip
  4.971), TG@8192 5.060 ms/tok (0.970× tip 5.218) — within ×1.01 (the bundle is
  decode-B=16-only; `forward_fast`/B=1 does not read the flag ⇒ unchanged modulo
  host noise).

## 7. recipe_outcomes
- **kv-write-fusion-combined-buffer = HELD.** Combined-KV single scatter via
  in-place RoPE; bit-identical (100% vs tip both batches, RoPE max|Δ|=0);
  +0.279 ms/step (+6.51%).
- **residual-add-norm-fusion = HELD.** `flashinfer.norm.fused_add_rmsnorm` folds
  add+norm; residual bit-exact, norm ≤1 ULP; +0.097 ms/step (+2.26%); B=16 top-1
  ≥ tip (+9/+35 margin). The recipe's "check gap exposure first" caution was
  honored — the gap is real under the GPU-bound step (attributed +2.26%).
- **gemm-swiglu-epilogue-fusion = DID_NOT_HOLD.** The true GEMM-epilogue fusion is
  a prefill/large-M lever; at decode M=16 the reachable form is standalone
  `silu_and_mul`, which broke the per-fusion 98% razor (97.93% on the hard batch).
  Dropped; kept opt-in default-OFF.

## 8. Verdict, files, env, cost
- **WIN** — the guard-safe bundle {combined-KV write + fused_add_rmsnorm} clears
  the ≥5% c16 bar (both pairs + pooled), faithful-at-98% on the batched decode
  path (KV bit-identical, add-norm +9/+35), guard-clean, all guardrails green.
  Default flips **ON**; `ANE_LLAMA_DECODE_NONGEMM_FUSION=0` = byte-identical
  rollback. `default_on: true`, `win_bar_met: true`.
- **Worker-owned files (committed):** `omoe/model_llama.py` (`forward_static_batched`
  body), `omoe/backends/nongemm_fusion.py` (new), `omoe/backends/fp8_gemm.py`
  (additive `fuse_silu` kwarg, default False).
- **Vendor/env:** shared pinned conda env `sglang` (flashinfer fused ops:
  `rope.apply_rope_with_cos_sin_cache_inplace`, `norm.fused_add_rmsnorm`,
  `silu_and_mul`); no pip install/upgrade; DeepGEMM fp8 decode default-ON untouched.
- **Cost:** one worker session, < 6 h wall, 1 bundle candidate + 1 dropped fusion.

TASK-DONE llama31-b200-serve-nongemm-fusion-bundle
