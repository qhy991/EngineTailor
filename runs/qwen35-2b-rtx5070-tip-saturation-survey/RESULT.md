---
slug: tip-saturation-survey
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: tip_gen_tps_4k
metric_before: 76.9
metric_after: 84.6
metric_direction: higher
cell: 6
metric_level: L1
gate_stage1: 127/128
gate_module: omoe.gate_qwen35
precision: bf16
fp8_baseline_attr:
summary: Phase-6 tip survey; decode gemm 85%; PP GEMM~60%; auto VRAM thrash; next=C1 SGL prefill-diff
---

# RESULT — tip-saturation-survey (manager self-run)

**Date:** 2026-07-24  
**Tip:** `36fc6c1`  
**Verdict:** MEASUREMENT — Phase 6 opener for `qwen35-2b-rtx5070-beat-sglang`  
**Env pin required:** `OMOE_SGL_JIT_ROOT=<ane-anchors>/sglang/jit_kernel` (without it smoke/gate FAIL on dead `sgl_jit_*` imports after origin/main SGL packaging)

## Gate / smoke

| check | result |
|---|---|
| smoke (with `OMOE_SGL_JIT_ROOT`) | PASS |
| `gate_qwen35 128` | PASS 127/128, graph decode 13.77 ms/tok (72.6 t/s short) |
| negative control | CONTROL PASS 86.7% |

## Tip bench (clean, post-profile)

`bench_ollama_std` graph @4k n_gen=128 median-of-3:

| metric | value |
|---|---:|
| prompt_tps | **8326.5** |
| gen_tps | **84.6** (83.9 / 84.6 / 87.3) |

Morning Board B (`omoe-vs-sglang-20260724`): tip gen **76.9** / PP **7890** vs SGL fp8 **80.58** / **13161**.  
This session tip is **hotter** on both metrics — **do not** claim Board B win without same-session SGL unload re-anchor.

## Decode Kineto @4k (`forward_static` body)

| bucket | ms/step | share |
|---|---:|---:|
| **gemm/fp8** | 11.372 | **85.1%** |
| elementwise | 1.040 | 7.8% |
| gdn | 0.389 | 2.9% |
| attn | 0.278 | 2.1% |
| repair/tail | 0.163 | 1.2% |
| norm | 0.109 | 0.8% |

Top leaves: bf16 `gemvx` **9.45** ms/step; Cutlass lm_head fp8 **1.75**; `_gdn_recurrent_step` 0.39; flash-decode 0.27.  
CUDA-event body 22.1 ms/step vs kineto busy 13.4 (eager timing gap; graph replay is the e2e path).

**Implication:** decode still **weight-HBM dominated**. Reaffirms STOP on bf16 GEMV/megakernel/CuteDSL-GDN e2e/body-bytes without new precondition. Board B decode ≤5% is a same-day re-anchor + tiny residual problem, not a fusion goldmine.

## Prefill Kineto @4k (tip bf16)

Wall median prompt_tps ≈ **7437** (eager-ish setup); kineto total **501.6** ms.

| bucket (heuristic) | ms | share |
|---|---:|---:|
| gemm (Cutlass bf16 GEMM leaf) | 303.6 | **60.5%** |
| other (copies/reduces/misc) | 122.4 | 24.4% |
| full.attn_core (+ FI GDN leaf mis-tag) | 26.4 | 5.3% |
| gdn.conv1d | 24.7 | 4.9% |
| swiglu (silu) | 21.1 | 4.2% |

Top leaf: `cutlass_*_bf16_*gemm*` **302.8 ms**. FI `FullyFusedDeltaRuleSm120` appears in top10 (~11 ms).  
**Implication:** PP absolute board is **GEMM/bitwidth-bound**, not launch-bound. Closing vs SGL fp8 **13161** needs precision-matched body/prefill fp8 story and/or faster GEMM epilogues — not more graph topology.

## Opt-in auto A/B (interleaved, noisy)

| arm | PP med | gen med | note |
|---|---:|---:|---|
| bf16 | 7723.6 | 67.4 | baseline |
| auto (`mlp_gate_up`) | 5008.4 (0.65×) | 55.2 | **VRAM thrash** — round2 auto PP=265; round3 auto PP=8508 but gen=33 |

Reaffirms **default-on auto STOP**. Do not dispatch default-on reopen. C2 (sgl-kernel/NVRTC) only justified if it **reduces VRAM** or yields clean ≥1.05× PP **without** decode capture thrash — else park behind C1.

## Ranked next (manager)

| rank | lever | decision |
|---:|---|---|
| 1 | **Same-day SGL prefill kernel-diff (C1)** + optional decode re-anchor | **DISPATCH next** — PP gap still ~1.6× vs morning SGL; name SGL full-fp8 kernels |
| 2 | Env hygiene: pin/vendor `OMOE_SGL_JIT_ROOT` / `vendor/sgl_jit` so `ane` smoke/gate work without anchors path | ENABLE substrate (human/env) |
| 3 | C2 sgl-kernel NVRTC / fused act-quant | **WAIT** until C1 + a **clean** auto A/B (unload between arms) proves ≥5% without gen−12% |
| 4 | gdn.conv1d custom (~5% this profile; was ~12% post-FI residual era) | low priority vs GEMM 60% |
| — | body-bytes / GEMV / CuteDSL GDN / DeepGEMM / FA4 / partial-RoPE / default-on auto | **STOP** (no precondition flip) |

## Artifacts

- `console2.log`, `smoke.log`, `gate128.log`, `gate_control.log`
- `omoe_profile_4k.txt`, `prefill_ab.log`, `omoe_tip_bench_4k.log`, `run_survey.py`

## Cost

~18 min GPU under `flock /tmp/ane-rtx5070-gpu.lock` (gate×2 + profile + A/B + tip bench).


TASK-DONE tip-saturation-survey
