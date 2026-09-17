---
slug: llama31-b200-pp-swiglu-epilogue
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: pp8k_ms
metric_before: 124.98
metric_after: 109.39
metric_direction: lower
metric_level: L3
cell: 8
gate_module: omoe.gate_llama
precision: bf16
summary: ported the DeepGEMM SwiGLU epilogue fusion to Llama gate_up N=28672 (re-specialize only); same-session paired A/B PP@4096 -13.8% (59.50->51.29 ms), PP@8192 -12.5% (125.09->109.39 ms), GATE PASS 126/128 on default+kill-switch, TG untouched
---

# RESULT — Llama-3.1-8B B=1 BF16 prefill: MLP SwiGLU epilogue fusion

**Task:** `llama31-b200-pp-swiglu-epilogue` (Phase-3 optimization #1 for the
reopened PP scope of cell 8). Worker `claude-opus-4-8[1m]`, 2026-07-23.
**Verdict: WIN, default-ON** with the `ANE_BP_SRC_SWIGLU=0` kill switch.

## TL;DR

The attribution task proved B=1 BF16 prefill is compute-bound and named the MLP
SwiGLU as the top lever. This task ported the existing DeepGEMM SwiGLU-epilogue
fusion (WIN on Qwen3-4B, recipe `gemm-swiglu-epilogue-fusion`) to Llama by
re-specializing it for Llama's gate_up `N = 2·14336 = 28672`. It is a **pure
wiring + N re-specialization** port — no new kernel — exactly as the TASK framed
it.

Same-session paired exclusive A/B (9/9 clean reps each arm, per-rep PID gating):

| depth | two-kernel (tip) | fused (default) | Δ ms | Δ % |
|---|---:|---:|---:|---:|
| PP@4096 | 59.50 | **51.29** | **−8.21** | **−13.8%** |
| PP@8192 | 125.09 | **109.39** | **−15.70** | **−12.5%** |

Both depths clear the win bar (≥5% **and** ≥1 ms) by a wide margin. The
two-kernel arm (59.50 / 125.09) reproduces the attribution tip (58.99 / 124.98),
so the comparison is against the real shipped path. Against the same-day SGLang
anchor (47.10 / 98.74 ms) this closes **69% / 60%** of the tip→SGLang gap.

## 1. The one shape blocker — and why it was only a re-specialization

The vendored kernel was compiled for `SWIGLU_N = 19456` (Qwen's 2·9728). Llama's
gate_up `N = 2·14336 = 28672`. I discovered, by reading the JIT-generated
`kernel.cu` for a stock `bf16_gemm_nt` at Llama's shape
(`~/.deep_gemm/cache/kernel.sm100_bf16_gemm.8a327bf5…`):

```
sm100_bf16_gemm_impl< Major::K, Major::K,
    SHAPE_M=0, SHAPE_N=28672, SHAPE_K=0,      # compiled_dims='n' bakes only N
    BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, ... bfloat16_t, sm=100 >
```

- **BLOCK_N = 256 for Llama's N=28672 — identical to Qwen's 19456.** So the
  granularity-128 `[gate|up]` interleave and the whole fused store geometry
  transfer **unchanged**; the store epilogue `.cuh` was not touched.
- **SHAPE_M = 0 (M runtime)** → M=2048/4096/8192 all resolve to the SAME kernel
  hash. One offline interleave serves every prefill depth.
- `14336 % (BLOCK_N/2 = 128) == 0` → interleave divisibility holds.

So the only change is adding 28672 as a second compile-time sentinel.

## 2. The DeepGEMM patch (provenance + diff)

- **Stock package:** `deep_gemm 0.1.4`
  (`site-packages/deep_gemm`), NVRTC header-JIT. Never mutated; the patched copy
  materializes to `vendor/deep_gemm_omoe` at runtime (gitignored, derived).
- **Store epilogue** `omoe/kernels/deepgemm_swiglu/sm100_store_cd_swiglu.cuh`:
  **unchanged** — it is N-agnostic (parameterized on BLOCK_M/BLOCK_N templates),
  so it already tiles N=28672 at BLOCK_N=256 with no edit.
- **Re-specialization** lives entirely in `omoe/backends/dg_swiglu.py`, which
  generates the header patch applied to `impls/sm100_bf16_gemm.cuh`:

  - `SWIGLU_N` (single hardcoded constant) → `SWIGLU_NS = (19456, 28672)` + a
    `supports_n(n)` helper. Callers key off the model's `2*intermediate_size`;
    they never hardcode an N.
  - The compile-time selector changed from
    `SHAPE_N == DG_OMOE_SWIGLU_N` to an OR over every sentinel:

    ```cuda
    // emitted into vendor/deep_gemm_omoe/include/deep_gemm/impls/sm100_bf16_gemm.cuh
    #define DG_OMOE_SWIGLU_N0 19456
    #define DG_OMOE_SWIGLU_N1 28672
    ...
    } else if constexpr ((SHAPE_N == DG_OMOE_SWIGLU_N0 or SHAPE_N == DG_OMOE_SWIGLU_N1) and
                         cute::is_same_v<cd_dtype_t, cutlass::bfloat16_t> and
                         not kWithAccumulation) {
        epilogue::sm100_store_cd_swiglu<...>(...);   // fused SwiGLU store
    } else {
        epilogue::sm100_store_cd<...>(...);          // stock identity store
    }
    ```

    Every shape that is **not** a sentinel keeps the stock identity store —
    zero runtime cost, no `_C.so` rebuild.
  - The N sentinels are folded into the build stamp (`_stamp_key`), so changing
    `SWIGLU_NS` re-derives the vendored copy (previously only the epilogue `.cuh`
    hash was stamped, which would have missed a change to the *other* file).
- **Silu formulation:** default `DG_OMOE_SWIGLU_IMPL=2` (`tanh.approx.f32`
  identity, recipe `epilogue-transcendental-lowering`), unchanged.

Fused-kernel op-level correctness at Llama's shape (bf16-rounded operands, fp32
activation — the faithful class): allclose vs the two-kernel reference,
bit-identical 100.00% @M=4096 and @M=8192; Qwen's 19456 still 100.00% (no
regression). At M=1024 DeepGEMM picks BLOCK_N=224 → the epilogue static-asserts
by design → `shape_ok` returns False → two-kernel fallback (and T<2048 is gated
off anyway).

## 3. Model wiring (`omoe/model_llama.py`)

Prefill-only, mirroring the Qwen `forward_prefill` port:

- `__init__`: build `gate_up_w_swiglu[i] = interleave_gate_up_w(gate_up_w[i])`
  once; enable `_src_swiglu` iff cuda + `dg_swiglu.enabled()` +
  `supports_n(2*intermediate_size)` + `available()`. Env:
  `ANE_BP_SRC_SWIGLU=0` (master kill switch, shared with Qwen) and
  `ANE_LLAMA_PP_SRC_SWIGLU=0` (Llama-only A/B switch). A runtime flag
  `_src_swiglu_runtime` lets the paired A/B toggle arms on one resident model.
- `forward_fast_eager` (the path `forward_fast` uses for T>1): grow-only compact
  `[T+1, I]` scratch; a per-T `shape_ok` probe on the eager path (never inside a
  captured graph); T<2048 → two-kernel fallback. When it fires, the MLP is one
  kernel — `dg_swiglu.gate_up_swiglu` applies `silu(gate)*up` inside the GEMM
  epilogue and writes only `intermediate`, feeding `down_proj` directly.
- Decode (`forward_static` / the CUDA-graph path) is **byte-identical** —
  untouched — so TG cannot move.

## 4. Evidence contract

**Exclusivity.** Per-rep PID/UUID gating (attribution §3.1): a rep counts toward
the clean median only if my PID is alone on the physical GPU immediately before
AND after its timed forward. A/B: 9/9 clean each arm at both depths; TG: 7/7.
All samples retained in JSON. GPU `NVIDIA B200 sm_100`.

**Smoke / vendor env.** `python -m omoe.smoke` PASS (before + after every edit).
`scripts/probe_vendor_env.py --require` GREEN — deep_gemm 0.1.4, flashinfer
0.6.12, sgl_kernel 0.4.4, sglang 0.5.15, triton 3.6.0. No installs / no upgrades.
→ `runs/llama31-b200-pp-swiglu-epilogue/vendor-env.md`.

**Never edited** the oracle `forward`, `gate_llama`/`gate_llama_hf`, `harness`,
`bench_llama`, or fixtures. Changes: `omoe/backends/dg_swiglu.py` (candidate),
`omoe/model_llama.py` (candidate `forward_fast_eager`, not the oracle),
`recipes/`.

**Paired A/B** — table in TL;DR. `runs/…/pp-ab.json` (medians, spans, all reps,
exclusivity flags). Two-kernel arm cross-checks the attribution tip within noise.

**Kernel evidence** (`runs/…/kernel-presence.json`, torch profiler, T=8192):

| arm | silu-family kernels | silu-family GPU time |
|---|---:|---:|
| fused (default) | **0** | **0.0 µs** |
| two-kernel | 1 (`elementwise_kernel`, ×32) | **11 086 µs** |

The standalone silu kernel (11.09 ms/prefill across 32 layers) is **deleted**
and folded into the GEMM epilogue. This also explains why the model A/B win
(15.70 ms @8k) exceeds the op-decomp prediction (below): the real Llama tip uses
torch `F.silu(gate)*up`, whose silu kernel alone is 11.09 ms, not flashinfer
`silu_and_mul`.

**GEMM deficit vs cuBLAS** (`runs/…/op-decomp.json`, CUDA events):

| M | cuBLAS gate_up | DeepGEMM identity | DG/cuBLAS | fused epilogue |
|---|---:|---:|---:|---:|
| 4096 | 0.588 ms | 0.599 ms | 1.020× (0.98× cuBLAS) | 0.630 ms |
| 8192 | 1.312 ms | 1.372 ms | 1.045× (0.957× cuBLAS) | 1.288 ms |

**Precondition #1 MET:** DeepGEMM dense bf16 at N=28672 is 0.98× / 0.957×
cuBLAS — within the recipe's ~0.96× cap. Net wall win = silu_removed −
GEMM_deficit is comfortably positive.

## 5. Guardrails (all green)

- **Gate — default (fused):** `omoe.gate_llama 128` **GATE PASS**, top-1
  126/128 = **98.4%**, B=4 64/64=100%, prefix-KV reuse identical, "Paris" probe.
  Negative control **CONTROL PASS** (convicts at 89.1% / 92.2%).
  → `gate-default.log`, `gate-default-negctl.log`.
- **Gate — kill switch (`ANE_BP_SRC_SWIGLU=0`):** **GATE PASS** 126/128=98.4%,
  negative control **CONTROL PASS**. → `gate-killswitch.log`,
  `gate-killswitch-negctl.log`.
- **Long-prompt T≥2048 teacher-forced vs oracle** (the fuse only fires at large
  M; the standard gate prefills <2048): fused path **fired** at both depths;
  fused-vs-oracle top-1 **99.95% @4k, 99.95% @8k**; fused-vs-unfused 99.9%
  (tanh.approx within the accepted faithful class). → `longprompt.json`.
  (On *random* tokens even the faithful two-kernel candidate scores ~97% —
  input fragility, not the fusion; hence the coherent-text check, as the Qwen
  port required.)
- **TG (prefill-only change → must be untouched):** graph-decode exclusive wall,
  default **4.420 / 4.523 ms/tok** @4k/8k vs kill-switch **4.424 / 4.530** —
  identical within noise (0.1%), within +1% of the accepted tip (4.401/4.506)
  and better than the attribution baseline (4.472/4.593). → `tg-default.json`,
  `tg-killswitch.json`.

## 6. VERDICT docstrings

Every variant retains a VERDICT block: `Llama.__init__` (the `_src_swiglu`
wiring, WIN/default-ON with the A/B numbers), `dg_swiglu.py` module docstring
(multi-model note), and the recipe `transfer:` line (HELD on Llama-3.1-8B).
`ANE_BP_SRC_SWIGLU=0` / `ANE_LLAMA_PP_SRC_SWIGLU=0` restore the exact two-kernel
path; `DG_OMOE_SWIGLU_IMPL=0` restores the bit-identical IEEE-divide epilogue.

## 7. Verdict

**WIN, default-ON.** Paired A/B clears ≥5% and ≥1 ms at BOTH depths (−13.8% /
−12.5%); gate + long-prompt + TG guardrails all green on default and kill switch;
the epilogue is gate-clean (faithful class). Shipped default-ON behind the
`ANE_BP_SRC_SWIGLU=0` kill switch. `default_on: true`, `win_bar_met: true`.

**NEXT (for BACKLOG):** the remaining tip→SGLang gap at 8k (109.39 vs 98.74 ms,
1.11×) is now dominated by attention + the DeepGEMM-vs-cuBLAS body gap at
N=28672 (0.96×), not the MLP pointwise. A faster dense bf16 GEMM at this N, or an
attention-prefill lever, would reopen headroom.

TASK-DONE llama31-b200-pp-swiglu-epilogue
