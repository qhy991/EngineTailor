# RESULT — qwen35-2b-rtx5070-migrate-cutedsl-gdn

**Date:** 2026-07-22  
**Tip:** `868a9e4` (post Board-B archive)  
**Verdict:** **STOP-PARTIAL** — CuteDSL GDN **compiles and runs** on sm_120 with Qwen3.5 decode shapes, but **e2e WIN bar (≥1.03×) is unreachable** from this bucket alone (GDN ≈ **1.7%** of tip GPU-busy; Board B gap ≈ **1.2%**). No engine wiring shipped.

## Evidence

### API / shapes (ane-anchors)
`cutedsl_fused_sigmoid_gating_delta_rule_update` accepts:

- `q,k`: `(N,1,H,K)` bf16 · `v`: `(N,1,HV,V)` · `a,b`: `(N,1,HV)`
- `A_log`: `(HV,)` fp32 · `dt_bias`: `(HV,)` bf16
- `initial_state_source`: `(pool,HV,K,V)` fp32 · `indices`: `(N,)` int32

Qwen3.5-2B: `H=HV=16`, `K=V=128` → **OK** (`out (1,1,16,128)`).

### Microbench (host-inclusive; not CUDA-event leaf)
| path | ms/call | ×18 layers |
|---|---:|---:|
| CuteDSL | 0.103 | 1.85 |
| omoe Triton `fused_gdn_recurrent_step` | 0.202 | 3.64 |

Cute ≈ **0.51×** omoe in this harness, but tip Kineto already measures **all 18 GDN layers = 0.248 ms/step** (~0.014 ms/layer). Micro is **host-overhead dominated**; do not claim 2× e2e.

### Roofline vs Board B
- Tip profile: GDN **1.7%**, gemm/fp8 **88.9%**
- Same-day Board B: omoe 82.1 vs SGL fp8 83.11 (~1.2%)
- Even **zeroing** GDN GPU-busy saves ≪ 1.03× wall requirement

SGLang production path logs **`TritonGDNKernel`**, not CuteDSL — so CuteDSL is an *optional* third backend, not the Board-B delta owner.

## Decision
- **Do not** default-on or spend a wiring cycle for e2e this tip.
- **Reopen** if: (1) GDN share rises (longer/hotter decode), or (2) owner wants opt-in research wiring with CUDA-event leaf A/B + gate.

## Artifacts
- `api_probe.txt`, `microbench_probe.log`, `microbench_vs_omoe.log`

`TASK-DONE qwen35-2b-rtx5070-migrate-cutedsl-gdn`
