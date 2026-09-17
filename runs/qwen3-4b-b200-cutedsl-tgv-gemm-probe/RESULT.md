# RESULT — qwen3-4b-b200-cutedsl-tgv-gemm-probe

**VERDICT: STOP (WIN condition #2 — complete tactic×shape table proves no role
clears 1.05× at the batched-prefill M=8192 regime; closes the CuteDSL TGV lever).**

No production code changed. The only new file is the probe harness
`scratch/bench_cutedsl_tgv_gemm.py`. The accepted tip gate stands unchanged.

## 1. Hypothesis (from TASK)
SGLang now ships an **editable** CuteDSL TGV bf16 GEMM
(`sglang.jit_kernel.cutedsl_bf16_gemm`) with explicit `use_2cta` / tactic
configs. Premise: this "different API" is a **precondition flip** for the
GEMM-side residual — the merged-QKV N=6144 role lost cuBLAS's 2×2 multicast
(EXPERIENCE 2026-07-20 `bf16-gemm-tail` / `merged-qkv-cluster-pin` STOP), and
TGV's explicit `use_2cta=True` 2-CTA cluster might recover 2×2-class throughput.

Falsifiable claim: **≥1 hot role where TGV ≥ 1.05× cuBLAS at M=8192** (then wire
opt-in + wall A/B + gate), OR STOP with a tactic×shape table showing none clears
1.05×.

## 2. Evidence — microbench (median-of-30 CUDA-event, warm, idle B200 GPU2)
All 29 tactics (16 one-CTA + 13 two-CTA) swept per role. cuBLAS = `F.linear`.
TGV via the kernel's own `_run_tgv(x, w.t(), None, out, pdl=False, tactic=t)`.
**Every tactic is bit-exact vs cuBLAS (maxabs = 0.000e+00).**

| Role (M=8192) | K | N | cuBLAS ms / TF/s | Best TGV tactic | Best TGV ms / TF/s | **best ratio** |
|---|---|---|---|---|---|---|
| merged_qkv | 2560 | 6144  | 0.1580 / 1631 | tac15 (128,128,1cta) | 0.2930 / 879 | **0.539×** |
| o_proj     | 4096 | 2560  | 0.1189 / 1444 | tac28 (128,128,2cta) | 0.1890 / 909 | **0.629×** |
| gate_up*   | 2560 | 19456 | 0.4834 / 1688 | tac28 (128,128,2cta) | 1.1488 / 710 | **0.421×** |
| down       | 9728 | 2560  | 0.3056 / 1335 | tac28 (128,128,2cta) | 0.3550 / 1149 | **0.861×** |

\* gate_up is already owned by the default-on DeepGEMM SwiGLU epilogue
(`ANE_BP_SRC_SWIGLU=1`, model.py:994/1252); its cuBLAS path is not even taken in
the default bf16 batched prefill. Probed for completeness only.

**Best role over the whole 4×29 grid is `down` at 0.861× — still 16% SLOWER than
cuBLAS. Nothing approaches 1.05×.** The 2-CTA (`use_2cta=True`, 2×1 cluster)
tactics do NOT recover 2×2-class throughput: for merged-QKV the best 2-CTA tactic
(tac28) is 0.3080 ms vs cuBLAS 0.1580 ms (0.51×), and cuBLAS at N=6144 already
runs 1631 TF/s (near this box's ~1650 TF/s bf16 ceiling for these roles).

## 3. Mechanism — why the premise is falsified
The shipped decision function `use_cutedsl_bf16_gemm(m, n, k)` returns **False for
all four task shapes** and its own comment states it is "CUPTI-measured on B300
under CUDA graph capture (cold L2), conservative." Its accept region is
`m ≤ 512` (mostly `m ≤ 64`): **TGV is a low-latency small-M (decode-class)
kernel** — warp-specialized, **one output tile per CTA, no persistence**. At
M=8192 that produces a many-wave grid (e.g. cta_n=8 → 1024 kernel-N tiles) with
no tile reuse, so it tops out ~0.4–1.1 PFLOP/s while cuBLAS's throughput nvjet
tiling holds 1.3–1.7 PFLOP/s.

TGV's `use_2cta=True` is a **2×1** cluster (`cluster_shape=(2,1,1)`), structurally
NOT the cuBLAS **2×2** tile that the merged-QKV role lost — so it can never close
the cluster gap that STOPPED `merged-qkv-cluster-pin`. The "different API" changes
nothing about the underlying capability.

**Harness faithfulness check (M=32, TGV's design point):** the shipped gate flips
to `use_cutedsl_bf16_gemm=True` for o_proj, and the best TGV tactic reaches
0.918× on merged_qkv — i.e. TGV becomes competitive exactly where it is designed
to run. This confirms the microbench measures TGV correctly; the M=8192 loss is
real, not a harness artifact.

## 4. Decision
- **STOP.** No role clears the 1.05× microbench filter at M=8192, so there is
  nothing to promote to the mandatory e2e wall A/B + gate. Wiring
  `ANE_BP_CUTEDSL_GEMM=1` would only regress batched-prefill wall time
  (best-case −16% throughput on the down role, worse elsewhere), so no opt-in
  flag was added — an opt-in that can only lose is not worth the surface area.
- No oracle / production edits. Smoke PASS (before and after).

### Reopen if
- SGLang/FlashInfer ships a **large-M throughput** CuTe-DSL dense bf16 GEMM that
  exposes a **2×2** cluster (4-CTA TMA multicast on both M and N) with a
  programmable epilogue — the same gate that would reopen the DeepGEMM body STOP.
- The TGV kernel gains a persistent / stream-K scheduler (tile reuse) that lifts
  it above cuBLAS at M≥2048. As shipped it is decode-latency-only.

## 5. Cost
1 session; 1 probe harness; 4 roles × 29 tactics swept at M=8192 + an M=32
faithfulness sanity pass; no gate needed (zero production change). Budget: well
under 4h.

Files: `scratch/bench_cutedsl_tgv_gemm.py` (VERDICT docstring). Tip `1564db4`.
