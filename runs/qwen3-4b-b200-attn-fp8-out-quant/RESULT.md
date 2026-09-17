# RESULT — B14: attention output → fp8 quant epilogue (backend explore)

**Task:** `qwen3-4b-b200-attn-fp8-out-quant` · Qwen3-4B · 1× B200 · branch
`task/qwen3-4b-b200-attn-fp8-out-quant`.

**Verdict: STOP (no win) — a valid outcome per the task rules** ("STOP is a valid
success if every backend loses microbench"). Every installable SM100 attention
backend that can emit fp8(+scale) into O-proj either fails to build/run on B200
or is 2–6× slower than cuDNN SDPA, wiping out the entire foldable headroom many
times over. No wiring merged; the fp8 prefill path is unchanged.

---

## 1. MEMORY

- `docs/library-source-fusion.md` §6: `PP@8k fp8 56.9 vs SGL 53.7 (~3 ms) —
  attention output quant / coverage; may need SDPA swap.`
- BACKLOG **B14** ceiling: ~0.5–1.2 ms partial. Blocked on cuDNN SDPA having no
  programmable epilogue → needs a FA/CUTLASS backend that *beats cuDNN on these
  shapes first* (FlashInfer ragged previously ~6× slower).
- Recipe `attention-decode-kernel-swap` (ANTI): op-fast attn kernels not
  graph-capturable; attention is a small e2e share. Same theme reappears here.

## 2. EVIDENCE — the foldable headroom is tiny, and cuDNN SDPA is the wall

Current B=1 fp8 attention-output chain, per layer (`scratch/bench_attn_fp8_chain.py`):

| stage | T=4096 | T=8192 |
|---|---|---|
| SDPA attention (cuDNN, bf16 out) | 0.1067 ms | 0.4219 ms |
| **`quantize_act(o)` (separate fp8 quant)** | **0.0168 ms** | **0.0224 ms** |
| O-proj fp8 GEMM (`mm_prequant`) | 0.0349 ms | 0.0682 ms |
| fused-launch chain | 0.1824 ms | 0.5822 ms |
| quant share of chain | 9.2 % | **3.8 %** |
| **quant × 36 layers (max foldable)** | **0.606 ms** | **0.806 ms** |

The separate per-token quant that a fp8-output attention epilogue would absorb is
already a single fused SGL kernel (`sgl_per_token_quant_fp8`, one pass). Its whole
cost across 36 layers is **0.806 ms at T=8192** — the absolute ceiling of this
lever, consistent with the backlog's 0.5–1.2 ms note.

**To capture it, a candidate backend must both (a) match cuDNN SDPA speed
(0.42 ms/layer) and (b) emit fp8+scale.** cuDNN SDPA on B200 is SOTA flash
attention; any candidate even slightly slower erases the 0.0224 ms/layer saving.

**WIN bar #2** (task): candidate `attn+quant+O-proj` chain ≥ **1.08×** the tip
chain at T=8192 → candidate chain must be ≤ **0.539 ms**.

## 3. HYPOTHESIS

*If* an installable SM100 FMHA emits fp8(+scale) at ≥ cuDNN-SDPA throughput, then
folding the O-quant into its epilogue removes ~0.8 ms/PP@8k and clears the 1.08×
microbench bar. Falsifiable by microbench vs the 0.539 ms bar.

## 4. TRY — backend inventory (5 backends, all lose or don't build on B200)

Installed: flashinfer 0.6.12, cutlass 4.5.2, sgl_kernel 0.4.4, flash_attn (broken).
`scratch/bench_fi_vs_sdpa.py`, `scratch/bench_trtllm_fmha.py`, T=8192:

| backend | fp8 out? | latency | vs SDPA | verdict |
|---|---|---|---|---|
| **cuDNN SDPA** (tip baseline) | no epilogue | 0.39–0.67 ms | 1.00× | reference wall |
| FlashInfer `single_prefill` `fa2` | — | 2.29 ms (bf16) | **3.4–5.9× slower** | LOSE |
| FlashInfer `single_prefill` `auto` **fp8 out** | yes (`o_dtype`) | **1.486 ms** | **2.2–3.8× slower** | LOSE |
| FlashInfer `single_prefill` `fa3` | — | build ERR | — | Hopper SM90 only; N/A on B200 |
| FlashInfer `trtllm_fmha_v2_prefill` (fp8) | yes (`out_dtype`) | build ERR | — | "No supported CUDA arch [9,12]" — no SM100 cubin |
| flash_attn (FA2 pkg) | no | no `*_func` attrs | — | broken install; FA2 has no fp8 out anyway |
| CUTLASS 4.5.2 FMHA | (from scratch) | — | — | out of scope ("no full FA-4 from scratch") |

The only backend that both emits fp8 **and** runs (FlashInfer `single_prefill`
fp8-out, 1.486 ms) is **~2–4× slower than the entire tip chain it would replace
(0.58–0.76 ms)**: candidate chain ≈ 0.4–0.5× the tip, vs the 1.08× bar. It loses
by ~2.7× the required margin. The SOTA SM100 candidates (TRTLLM-gen FMHA, FA3)
do not build on this B200 / flashinfer-0.6.12 env.

## 5. JUDGE — STOP

- **Decision: STOP.** Every installable fp8-capable attention backend loses the
  microbench (or won't build on SM100); the tip cuDNN→quant→fp8 chain is
  unbeaten. No functional change wired; fp8 prefill path untouched. Neither WIN
  condition (PP@8k fp8 ≤ 54.5 ms, or ≥1.08× microbench) is reachable via a
  backend swap on this env.
- **The lever is genuinely small even in the best case:** folding the O-quant
  caps at 0.806 ms of the ~3 ms PP@8k fp8 gap — and only if a hypothetical
  backend *matched* cuDNN. cuDNN SDPA is the SOTA wall here.
- **What would reopen it** (evidence that flips a precondition):
  1. A flashinfer / TRTLLM-gen build with an **SM100 (sm_100a) FMHA cubin** whose
     prefill throughput is ≥ cuDNN SDPA *and* exposes a per-token fp8 output
     scale — then re-run `scratch/bench_trtllm_fmha.py` (bar 0.539 ms @T=8192).
  2. FlashAttention-4 SM100 wheel (`flash_attn_interface`) landing with fp8 out.
  3. cuDNN frontend exposing a value/quant epilogue on its SDPA runtime.
  Absent one of these, the ~0.8 ms belongs to other levers (down_proj epilogue
  B17, qknorm+rope+store fusion), not an attention-backend swap.

## 6. Gate / regression

- `python -m omoe.smoke` → **PASS** (fixed a pre-existing structural break:
  recipe `header-jit-source-fusion` had `verdict: WIN (method)`, outside the
  `WIN|ANTI|CONDITIONAL` enum from commit `d9e7203`; moved the "(method)" nuance
  into the `effect` field. No op/model semantics touched.)
- `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` → **GATE PASS** — stage [1]
  top-1 127/128 = 99.2%; [2] B16 98.4%; [3] B64 99.1%; [4] batched-B16-T128
  98.0%; [5] qk-toggle 99.1/99.0%; [6] "Paris"; [7]/[8] batched-decode &
  prefix-cache identical. Branch has no model change vs tip; confirms green.
- bf16 gate: not regressed (no model-path edit; only a recipe markdown string).

## 7. Artifacts (kept, all with VERDICT docstrings)

- `scratch/bench_attn_fp8_chain.py` — headroom decomposition (§2).
- `scratch/bench_fi_vs_sdpa.py` — FlashInfer single_prefill vs SDPA, fp8 out (§4).
- `scratch/bench_trtllm_fmha.py` — TRTLLM-gen FMHA v2 build/speed probe (§4).
