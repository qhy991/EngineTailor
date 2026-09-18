# Baseline: Qwen3.5-2B on RTX 5070 Laptop (WSL2)

**Status:** canonical GPU-vs-GPU baseline for omoe optimization  
**Date:** 2026-07-16T11:34:29Z  
**Do not compare against** earlier CPU / mixed runs listed below.

## Methodology (locked)

| Item | Value |
|------|-------|
| Standard | Ollama official timers (`prompt_eval_*` / `eval_*`) |
| Command | `python -m omoe.models.llama.bench_ostd --depths 4096,8192 --n-gen 128 --repeats 3 --warmup 1 --engine both` |
| Model (omoe) | HF `Qwen/Qwen3.5-2B` bf16 (oracle / default serving reference) |
| Model (ollama) | **`qwen3.5:2b-bf16` (F16 GGUF)** — precision-matched peer for bf16 omoe |
| Placement | **GPU only** (`size_vram > 0`); CPU runs rejected |
| Host | `OLLAMA_HOST=127.0.0.1:11434` (user GPU install, not snap) |
| Hardware | NVIDIA GeForce RTX 5070 Laptop GPU 8GB (WSL2) |
| Prompt pack | `Hello world.` filler + **unique salt per warmup/repeat trial** (no shared text — avoids Ollama PP cache pollution) |
| Metric | median of timed trials after warmup |

### Dual scoreboard (lossy / fp8 claims)

When omoe enables **fp8** (or any lossy path), do **not** treat “beats ollama F16”
as an absolute win. Report **two boards**:

| Board | Purpose | omoe side | External peer |
|-------|---------|-----------|---------------|
| **A — optimization A/B** | Did *this* change help? | same tip, bf16 fallback vs fp8 (e.g. `ANE_QWEN35_DECODE_LM_HEAD=bf16\|fp8`) | none required |
| **B — precision-matched absolute** | Is omoe competitive under the *same* bitwidth class? | fp8 (or lossy) path | **SGLang `--quantization fp8`** (preferred); not ollama F16 |

Local Ollama inventory (2026-07-17):

- `qwen3.5:2b-bf16` → **F16** — fair peer for **bf16** omoe only.
- `qwen3.5:2b` → **Q8_0** GGUF — a *lossy* peer, **not** fp8-equivalent; may be cited as “vs Ollama Q8” but must not be labeled fp8-parity.

B200 precedent: `scripts/bench_fp8_fairness.sh` + EXPERIENCE `fp8-fair-anchors`
(CLAIM-DOWNGRADE when prior wins mixed omoe-fp8 vs SGLang-bf16).

> **PP cache pollution (fixed 2026-07-17):** earlier Ollama PP@4k/~11.7k and @8k/~23k
> tok/s reused the same packed text across warmup+repeats, so later trials hit
> prompt cache. Clean salt/trial rebaseline: Ollama PP ≈ **4.2k tok/s at both
> depths**; gen unchanged (~66 tok/s). See
> `BASELINE_ollama_nocache_20260717T025200Z.json`.

Formulas:

```
prompt_tps = prompt_eval_count / prompt_eval_duration_s
gen_tps    = eval_count / eval_duration_s
ms/tok     = 1000 / gen_tps
```

## Canonical numbers (use these)

Source snapshot: [`scratch/bench_results/BASELINE_gpu_ollama_std_20260716T113429Z.json`](../scratch/bench_results/BASELINE_gpu_ollama_std_20260716T113429Z.json)  
Also in `docs/progress.jsonl` @ `ts=2026-07-16T11:34:29Z` (note: `GPU vs GPU ollama-std after user install`).

| stack | depth | prompt t/s | gen t/s | ms/tok | gap vs ollama (gen) |
|-------|------:|-----------:|--------:|-------:|--------------------:|
| **ollama** (F16, GPU) | 4096 | 11695.5 | **68.3** | 14.63 | 1.00× |
| omoe (bf16, GPU) | 4096 | 3912.8 | **32.8** | 30.47 | **0.48×** |
| **ollama** (F16, GPU) | 8192 | 23470.2 | **66.3** | 15.07 | 1.00× |
| omoe (bf16, GPU) | 8192 | 3141.0 | **28.8** | 34.77 | **0.43×** |

Primary optimization target: **decode `gen_tps` @ depth=4096** (baseline **32.8** → chase ollama **68.3**). **REACHED 2026-07-16:** omoe graph decode now edges ollama in same-session head-to-head @4k (67.7 vs 66.9, 1.01×); @8k 62.4 vs 65.7 (0.95×) remains the open frontier. **8k FRONTIER CLOSED 2026-07-16 (split-K flash-decode):** omoe now EXCEEDS ollama at BOTH depths — @4k 71.5 vs 69.2 (1.03×), @8k 67.2 vs 66.3 (1.01×). **PUSHED FURTHER 2026-07-16 (in-graph argmax, sync-free decode):** greedy feedback moved onto the device so decode is a pure graph-replay loop with no per-token host sync — @4k 71.6 vs 67.2 (1.07×), @8k 68.6 vs 65.6 (1.05×).

## Optimization log (append after each win)

| date | change | gen@4k | gen@8k | pp@4k | pp@8k | note |
|------|--------|-------:|-------:|------:|------:|------|
| 2026-07-16 | baseline | 32.8 | 28.8 | 3913 | 3141 | vs ollama 68.3 / 66.3 |
| 2026-07-16 | CUDA-graph decode (`GraphDecoderQwen35`) | **56.0** | **42.9** | 4138 | 3468 | 1.63×/1.46× vs eager; gap vs ollama 0.48→**0.82** / 0.43→**0.59**. GATE PASS 128/128, Paris, control convicts (84.4%). Opt-in `--omoe-engine graph`; prefill unchanged (eager). |
| 2026-07-16 | manual-GQA decode attention (`_full_attn_static`) | **61.7** | **57.7** | 3837 | 3194 | head_dim=256 blocks all fused SDPA (head_dim≤128) → math backend; replaced with 2 batched matmuls over n_kv heads (no repeat_interleave, fp32 softmax). Attn op ~4×@4k / ~9×@8k faster; gap vs ollama **0.92** / **0.88** (+34% gen@8k). GATE PASS 126/128, Paris, control convicts (85.2%). |
| 2026-07-16 | Triton fused GDN recurrent decode (`_gdn_static` + `fused_gdn_recurrent_step`) | **62.8** | 57.4 | 3926 | 3191 | Whole per-token GDN recurrence → one Triton launch (state stepped in place). Marginal at depth (graph already collapsed launch overhead; fusion only recovers exec time) but large at short ctx: gate decode 67.1 t/s. gap vs ollama **0.92** / 0.88 (unchanged). GATE PASS 126/128, Paris, control convicts (85.9%). |
| 2026-07-16 | flashinfer `gemma_rmsnorm` in graph paths (`gemma_rmsnorm_fast`) | **67.1** | **61.3** | 3969 | 3246 | Replaced the ~6-op torch `gemma_rmsnorm` (49 sites/step incl. q/k norms) with flashinfer's single-kernel gemma norm (byte-identical, verified 0.0 err). These were occupancy-bound tiny kernels → fusing recovers real GPU time even under the graph. gap vs ollama **0.98** / **0.94** (near parity @4k). GATE PASS 126/128, Paris, control convicts (84.4%). Add-fusion (`gemma_fused_add_rmsnorm`) tried on top → 73 t/s but GATE FAIL 125/128 (norms fp32 sum vs oracle bf16-rounded residual); reverted. |
| 2026-07-16 | fused Triton `rmsnorm_gated` in GDN (`fused_rmsnorm_gated`, `_gdn_static`) | **67.7** | **62.4** | 3856 | 3135 | GDN gated RMSNorm (18 layers, ~8 torch ops each) → one Triton kernel/layer (byte-identical, 0.0 err). Head-to-head **omoe 67.7 vs ollama 66.9 @4k → 1.01× (EXCEEDS)**; confirmed over 2 runs (66.9 vs 66.2). @8k 62.4 vs 65.7 = 0.95× (still behind: full-attn cost scales with max_len). GATE PASS 126/128, Paris, control convicts. |
| 2026-07-16 | split-K flash-decode attention (`omoe/ops/attn_decode.py`, `_full_attn_static`) | **71.5** | **67.2** | 3997 | 3181 | **EXCEEDS ollama at BOTH depths: @4k 71.5 vs 69.2 (1.03×), @8k 67.2 vs 66.3 (1.01×, 7-repeat median).** Explicit-scores path `.float()`'d the WHOLE bf16 KV buffer/step → full-attn scaled with max_len (6 layers 1.44 ms@4k→2.30 ms@8k, ~0.85 of the +1.24 ms 4k→8k falloff). Replaced with a streaming flash-decode split over the KV length (grid=H×n_splits + combine): memory-bound, 6 layers 0.37 ms@4k / 0.61 ms@8k (~flat like ollama). fp32 accumulate (isolation err ~1e-8). GATE PASS 126/128, Paris, control convicts. NOTE: earlier single-program-per-head version REJECTED (occupancy-bound); split-K is the fix. |
| 2026-07-16 | in-graph argmax — sync-free `generate()` (`graph_decode_qwen35.py`) | **71.6** | **68.6** | 3758 | 3405 | Moved greedy feedback INTO the captured graph: the step argmaxes its own logits, writes the token back to `input_id`, advances `idx`, and logs it to `out_tokens[step_ctr]` — all on device. Bench decode is now a pure `graph.replay()` loop with ZERO per-token host sync (vs step()'s `int(argmax)` device→host stall, ~0.6 ms@4k / ~1.1 ms@8k). @4k 71.6 vs 67.2 (1.07×), @8k 68.6 vs 65.6 (1.05×). 8k gains most (bigger sync gap). `step()` kept intact for the gate (teacher-forced overwrites input_id each call). GATE PASS 126/128, Paris, control convicts; generate↔step token parity 48/48. |
| 2026-07-17 | **hygiene:** unique salt/trial (no Ollama PP cache); split-K empty-split NaN guard; gate `max_len≥1040`; CALIBRATION §1c | **74.3** | **70.6** | ollama PP **4527/4232** | — | Clean h2h (`BASELINE_h2h_graph_nocache_20260717T025351Z.json`): omoe-graph still ahead on gen (74.3 vs 67.2 @4k; 70.6 vs 65.6 @8k). Ollama PP demystified to ~4.2–4.5k (was cache-inflated). GATE 128/256 PASS; CONTROL PASS 85.9%. pp=4000 vs 4096 eager: 3729.7 vs 3640.1 tok/s (no cliff). |
| 2026-07-17 | selective graph `lm_head` fp8 + top4 bf16 repair | **84.2** | **81.3** | (see dual board) | — | **Board A (fair):** vs omoe bf16 fallback 1.11×/1.13× gen. **Board B:** vs ollama F16 (~1.27× @4k) is **mixed-precision** — do not treat as absolute; need SGLang fp8 (or explicit Q8 peer) for precision-matched absolute claims. Gate 127/128 + 254/256. |
| 2026-07-17 | Board B + `dot` lm_head repair (`fp8-fair-decode`) | (noisy ~84–87) | (noisy ~82–88) | vs SGLang fp8 **89.4/89.2** | — | Precision-matched: omoe still ~4–6% behind SGLang fp8 on gen; shipped `ANE_QWEN35_DECODE_LM_HEAD_REPAIR=dot` default (matched A/B ≥1.03× vs linear). Gate 127/128. |
| 2026-07-24 | same-day dual board vs SGLang (`omoe-vs-sglang-20260724`) | tip **76.9** / bf16 **71.1** | — | tip PP **7890**; SGL fp8 PP **13161** | — | **Board B (mixed tip vs SGL fp8):** gen 76.9 vs **80.58** = **0.95×** (~4.6% behind). **Fair bf16:** omoe 71.1 vs SGL best **70.89** ≈ parity (SGL `mem=0.85` VRAM-tight; `mem=0.5` OOM). Tip = body bf16 + lm_head fp8 only — not full-stack fp8. Archive `runs/qwen35-2b-rtx5070-omoe-vs-sglang-20260724/`. |
| 2026-07-25 | C3 declared prefill-fp8 mask `0-14,16-23` | — | — | bf16 **8353** → fp8 **9488** (+13.6%) | — | Board A ENABLE; Board B vs SGL fp8 **17238** = **0.55×**. Recipe `prefill-fp8-role-layer-mask-razor-recovery`. |
| 2026-07-25 | C4 residual attribution | — | — | fp8-mask **8427** vs SGL **16134** (0.52×) | — | ~40% still-bf16 proj + ~13% act-quant + ~10% MFU. Design ENABLE. |
| 2026-07-25 | C5 DeepGEMM VRAM guard (`7be4c10`) | — | — | declared board **0.996×** bf16 | — | **No PP win**; safety ENABLE. C4 “416 crater” = warmup artifact. |
| 2026-07-25 | C6 Triton fused act-quant | — | — | torch **8833** → Triton **9112** (~+3.2%) | — | **ENABLE** (op 39.7× bit-exact; e2e ≥5% WIN not reproducible on 8GB noise). Do not cite early +14% cross-session pair. |
| 2026-07-25 | C7 role-widen gu+gdn | — | — | bf16 **8361** → widen **11025** (+31.9% / +18.9% reverse) | — | **ENABLE** opt-in (gate 127/128); Board B ~0.68× SGL fp8. Tip `611d514`. |

### Current tip precision (2026-07-25)

| path | default |
|------|---------|
| decode body GEMMs | **bf16** |
| decode `lm_head` | **fp8** + top4 bf16 repair (`dot`) |
| prefill GEMMs | **bf16** (`ANE_QWEN35_PREFILL_GEMM`; opt-in `fp8` + layer mask) |
| fp8 act-quant | **Triton** when `sgl_kernel` absent (`ANE_FP8_ACT_QUANT=auto`, C6 **ENABLE**) |

**Paper packs:** [`docs/TIP-SCOREBOARD-qwen35-2b-rtx5070.md`](TIP-SCOREBOARD-qwen35-2b-rtx5070.md) · [`paper/QWEN35-2B-RTX5070-SYSTEMATIC-RESULTS.md`](../paper/QWEN35-2B-RTX5070-SYSTEMATIC-RESULTS.md) · [`paper/RESULTS-INDEX.md`](../paper/RESULTS-INDEX.md).

Re-measure after meaningful changes with the same command; append a row and a new `progress.jsonl` entry.

## Superseded / do-not-use runs

These are in `progress.jsonl` for history only — **not** the optimization baseline:

| ts | why invalid for vs-Ollama |
|----|---------------------------|
| 2026-07-16T09:57:48Z | omoe-only (Ollama failed / incomplete) |
| 2026-07-16T10:14:29Z | omoe-only; Ollama incomplete |
| 2026-07-16T10:26:11Z | omoe-only; Ollama incomplete |
| 2026-07-16T10:36:53Z | Ollama on **CPU** (`placement=cpu`) — unfair vs GPU omoe |

## How to re-bench

```bash
source ~/.local/bin/ollama-gpu-env   # OLLAMA_HOST=127.0.0.1:11434
conda activate ane
cd ~/omoe
python -m omoe.models.llama.bench_ostd --depths 4096,8192 --n-gen 128 --engine both \
  --note "after <your-change>"
```

Confirm log line shows `placement=gpu` before trusting numbers.
