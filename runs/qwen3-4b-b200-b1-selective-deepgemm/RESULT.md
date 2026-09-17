# RESULT — B=1 selective DeepGEMM for Qwen3-4B FP8 prefill (B200)

**Slug:** `qwen3-4b-b200-b1-selective-deepgemm`
**Branch:** `task/qwen3-4b-b200-b1-selective-deepgemm` (from tip `4f57486`)
**Date:** 2026-07-21 · 1× NVIDIA B200 (`sm_100`), `conda activate sglang`.
**Verdict:** **WIN (MERGE-READY, opt-in `ANE_B1_FP8_DG_ROLES=down`).**
Closes the external SGLang FP8 PP-parity SLA at both depths with margin, gate
PASS, TG untouched.

---

## TL;DR

The accepted B=1 `forward_prefill` runs rowwise `sgl_per_token_quant_fp8` +
`torch._scaled_mm`. Full-role B=1 DeepGEMM is a known stage-1 FAIL (124/128).
This task ran the missing **role/layer rollback matrix** and found the maximal
gate-green subset that also clears the SLA is exactly the **`down` projection**:

| metric (same-session, GPU3 idle) | rowwise (accepted) | `down` DG | delta | SLA | met |
|---|---|---|---|---|---|
| **PP@4k** median | 26.194 ms | **23.672 ms** | **−2.52 ms** | ≤24.71 | ✓ (1.04 ms) |
| **PP@8k** median | 58.076 ms | **52.953 ms** | **−5.12 ms** | ≤54.92 | ✓ (1.97 ms) |
| paired Δ (rowwise−down), median-of-15 | — | — | +2.47 / +4.96 ms | — | — |
| TG@4k / TG@8k ms/step | 2.89 / 2.95 | unchanged (B=1 path) | 0 | — | ✓ |

The A4 WIN bar (PP@4k ≤24.71 **and** PP@8k ≤54.92, no TG regression) is **MET**.
The recovered win (−2.52/−5.12 ms) is 3.7×/2.9× the SGLang gap it had to close
(0.68/1.78 ms).

- **Gate (authority):** `ANE_PREFILL_GEMM=fp8 ANE_B1_FP8_DG_ROLES=down python -m
  omoe.gate 128` → **GATE PASS**, all 8 stages; stage-1 (B=1) **126/128 = 98.4%**.
- **Dual fp8 gate** (`--fp8-baseline-attr=_b1_fp8_dg`) → **PASS**: implementation
  512/512 = 100.0% (the B=1 toggle does not perturb the batched path), candidate
  vs BF16 98.2%, drop +0.0%.
- **bf16 default gate** → **PASS**, stage-1 back to 127/128 (DG inert), decode
  2.73 ms/tok — default path untouched.

---

## Environment manifest

- python 3.12.13 · torch 2.11.0+cu130 · cuda 13.0 · sgl_kernel + deep_gemm present.
- GPU: NVIDIA B200, 178 GiB, sm_100, SM clock pinned 1965 MHz.
- Model: Qwen/Qwen3-4B bf16 checkpoint (`ANE_MODEL_DIR`), runtime FP8 prefill.
- Baseline tip (`4f57486`, task book): omoe FP8 PP 25.391/56.700 ms; SGLang FP8
  24.710/54.923 ms. This session's same-session rowwise re-measure: 26.19/58.08 ms
  median (box slightly hotter; the paired Δ is the drift-robust number).

## Diagnosis: the required B=1 role/layer matrix

Same stage-1 teacher-forced trajectory as the gate (128 steps, bar 98% =
126/128) + same-session captured-graph PP@4k/8k. One model load
(`scratch/b1_dg_matrix.py`), clean run on idle GPU3 (`matrix_clean.txt`):

| mask | stage-1 | verdict | PP@4k | PP@8k |
|---|---|---|---|---|
| rowwise-baseline | 127/128 99.2% | PASS | 25.222 | 56.284 |
| all (`qkv,o,gate_up,down`) | 124/128 96.9% | **FAIL** | 22.005 | 49.426 |
| `qkv` | 126/128 98.4% | PASS | 25.300 | 56.417 |
| `o` | 124/128 96.9% | **FAIL** | 25.344 | 57.011 |
| `gate_up` | 127/128 99.2% | PASS | 24.674 | 53.954 |
| **`down`** | **126/128 98.4%** | **PASS** | **23.507** | **53.599** |
| `mlp` (gate_up+down) | 124/128 96.9% | **FAIL** | 22.952 | 50.453 |
| `attn` (qkv+o) | 126/128 98.4% | PASS | 24.963 | 56.040 |

Combination probes (`--` combos run): `down+qkv` 125/128 FAIL, `gate_up+qkv`
123/128 FAIL, `qkv+gate_up+down` 123/128 FAIL.

**Reading of the sensitivity:** it is **diffuse / compounding**, not role-local
or layer-local. `o` is the single poison role — gate-RED alone (124/128) *and*
zero latency benefit (its 2560×4096 shape is DeepGEMM's worst, dg/rowwise≈1.19,
+0.7 ms @8k). But dropping `o` is not sufficient: every 2+ role combo still
drops below 126/128 because each block-scaled role spends a little of the
razor-thin B=1 residual-stack top-1 margin, and they add up. The only masks that
both PASS the gate and clear the SLA at 8k are single-role `down` and
`gate_up`; `down` wins on latency (−2.69 vs −2.33 @8k, and a comfortable 4k
margin where `gate_up`'s is thin). Layer banding was therefore unnecessary — the
whole-model `down` mask is green; the band knob (`ANE_B1_FP8_DG_LAYERS`) is
retained for future re-score but not used by the accepted policy.

**Why `down` is safe where `all` is not:** GEMM rows are independent, so a role's
per-row numerics are identical at the short gated M and the long deployed M — the
gate at T≈136 faithfully predicts the T=4096/8192 behaviour. `down` alone perturbs
only the MLP output delta (one of four adds into the residual per layer), keeping
enough teacher-forced margin (126/128); adding a second block-scaled role tips it.

## Final same-session A/B (drift-robust, `ab_b1_down.py`)

One rowwise graph + one `down` graph captured per depth, replays alternated
A,B,A,B (any thermal/clock drift hits both equally), median-of-15:

```
depth   rowwise med/min     down med/min      Δmed     paired Δ med   SLA(down)
 4096   26.194 / 25.339    23.672 / 23.314   +2.522     +2.466       23.672<=24.71 PASS
 8192   58.076 / 57.003    52.953 / 52.045   +5.123     +4.957       52.953<=54.92 PASS
```

Prior run (box slightly loaded) gave the same paired Δ (+2.72/+5.16 ms), medians
inflated on both arms — confirming the delta, not the absolute, is the signal.
`down` median clears both SGLang anchors (24.710 / 54.923 ms) by 1.04 / 1.97 ms.

## Implementation

- `omoe/backends/fp8_gemm.py`: **unchanged** — reuses existing `dg_quantize_act`,
  `dg_mm_prequant`, `dg_linear`, `dg_swiglu_quant_act` helpers.
- `omoe/model.py` `Qwen3.__init__`: parse `ANE_B1_FP8_DG_ROLES` (roles
  `{qkv,o,gate_up,down}` + aliases `all/attn/mlp`) and optional
  `ANE_B1_FP8_DG_LAYERS=lo:hi`; set boolean master toggle `self._b1_fp8_dg`
  (the `--fp8-baseline-attr`). Default OFF (empty env → pure rowwise). Reuses the
  batched `*_w_dg` / `*_w_dgs` block-scale weights already built under
  `_bp_fp8_dg` — **no extra ~4 GB copy**.
- `omoe/model.py` `forward_prefill` fp8 branches: each of qkv/o/gate_up/down
  routes through DeepGEMM iff `_b1_use_dg(role, i)`, else the accepted rowwise
  path. `down` uses `dg_swiglu_quant_act` (fused SwiGLU+group-128 quant) →
  `dg_mm_prequant`. Batched path, bf16 path, decode graph, and reference oracle
  are all untouched.
- `_b1_use_dg` carries the full-matrix VERDICT docstring (rejected masks kept).

Kill switch / selectability: `ANE_B1_FP8_DG_ROLES` unset or `=off` → rowwise
(default). Any rejected mask is reproducible by setting the env; nothing was
deleted from the evidence matrix.

## Gate numbers (before → after)

```
ANE_PREFILL_GEMM=fp8 ANE_B1_FP8_DG_ROLES=down  python -m omoe.gate 128
  -> GATE PASS   [1] 126/128=98.4% (B=1)  [2..8] all PASS  decode 2.73 ms/tok
ANE_PREFILL_GEMM=fp8 ANE_B1_FP8_DG_ROLES=down  ... --fp8-baseline-attr=_b1_fp8_dg
  -> GATE PASS   fp8 parity impl 512/512=100.0%  drop +0.0%
python -m omoe.gate 128   (bf16 default, DG inert)
  -> GATE PASS   [1] 127/128=99.2%   decode 2.73 ms/tok
```
Logs: `gate_down.log`, `gate_down_dual.log`, `gate_bf16.log`.

## Cost

- Wall: ~1.3 h (well under 5 h budget).
- Gate-bearing candidates: 1 accepted (`down`) + 2 verification gates
  (dual fp8, bf16) = **3 gate runs** (≤10 budget). Role/combo matrix used the
  cheap stage-1 scan, not full gates (as the task directed).
- Extra memory: 0 (reuses batched `*_w_dg`).

## Recipes consulted

- `recipes/INDEX.md` → `blockscaled-fp8-scope-by-M`,
  `selective-lm-head-fp8-decode`, `norm-quant-fold-blockscale-fp8`.
- `runs/qwen3-4b-b200-deepgemm-fp8-prefill/RESULT.md` (batched DG win; B=1 STOP
  premise), `runs/qwen3-4b-b200-fp8-rowwise-deepgemm-rootfix/RESULT.md` +
  `docs/fp8-precision-rowwise-vs-blockscale.md` (the "coarse block GRANULARITY,
  not UE8M0 mantissa" correction — heeded; matrix scanned granularity per role).

## Generalizable draft

`selective-blockscale-fp8-by-role`: when full-role block-scale FP8 fails a
short-prompt top-1 gate but wins latency, scan the per-role rollback matrix on
the *gate's own* stage-1 trajectory (rows are M-independent, so the short scan
predicts long-M numerics). Reject roles that are both gate-red and latency-flat
(here `o`, whose N×K shape is the block scheduler's worst); the accept set is
often a single role whose residual contribution is small enough to hold the
top-1 margin. Reuse the batched block-scale weights — no extra weight copy.

## STOP / follow-ups

- Multi-role B=1 DG is STOP (diffuse 98%-edge sensitivity; every 2-role combo
  gate-fails). Reopen only if the B=1 residual-stack fidelity improves (e.g. a
  finer act-quant group or a per-row scale path in DeepGEMM) enough to absorb a
  second block-scaled role.
- `gate_up` is a green fallback (−2.33 ms @8k) if a future change regresses
  `down`; both retained via the role mask.
