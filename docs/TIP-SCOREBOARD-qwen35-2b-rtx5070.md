# Tip scoreboard — Qwen3.5-2B / 1×RTX 5070 Laptop (8GB, WSL2)

**As of 2026-08-02** · tip decode board still C10r3 `4c652e8` · BF16 peer row
refreshed then **self-relativized** (`runs/qwen35-2b-rtx5070-bf16-peer-refresh-20260802/`;
stale 1.22× removed) · prior camera-ready `f323316` retained for PP / tip-fp8 rows ·
C7 role-widen **ENABLE**/opt-in · campaign `qwen35-2b-rtx5070-beat-sglang` ·
SGLang 0.5.15 · torch cu130 · sm_120.

**Environment manifest:** `rtx5070-qwen35-2b-camera-ready-20260725`
([index](../paper/ENVIRONMENT-INDEX.md) ·
[JSON](../paper/manifests/rtx5070-qwen35-2b-camera-ready-20260725.json) ·
`runs/qwen35-2b-rtx5070-camera-ready-unload-board/evidence/`).
Omoe env Torch **2.13**; SGLang comparator env Torch **2.11** — do not cite
`environments/requirements-lock.txt` alone as the Board B environment.

This is the **live consumer-GPU** B=1 PP/TG dual board for Paper 1 edge cell.
Companion packs:

- Systematic paper pack: [`paper/QWEN35-2B-RTX5070-SYSTEMATIC-RESULTS.md`](../paper/QWEN35-2B-RTX5070-SYSTEMATIC-RESULTS.md)
- Methodology / Ollama baseline: [`docs/BASELINE-qwen35-2b-rtx5070.md`](BASELINE-qwen35-2b-rtx5070.md)
- Datacenter peers (do **not** mix rows into one table):  
  [`TIP-SCOREBOARD-qwen3-4b-b200.md`](TIP-SCOREBOARD-qwen3-4b-b200.md),  
  [`TIP-SCOREBOARD-llama31-8b-b200.md`](TIP-SCOREBOARD-llama31-8b-b200.md)

## Dual-board rule (mandatory)

| Board | Question | omoe | External peer |
|---|---|---|---|
| **A** | Did this change help? | tip A/B (bf16 ↔ fp8-mask / Triton) | none |
| **B** | Precision-matched absolute? | same bitwidth class | SGLang matching quantization |

Tip is **mixed**: decode body bf16 + `lm_head` fp8+top4+`dot`; prefill default
bf16; declared prefill-fp8 is **opt-in** (`ANE_QWEN35_PREFILL_GEMM=fp8` + layer
mask). Do **not** claim full-stack fp8 parity from tip defaults.

## Headline (B=1 graph @ depth 4096)

Higher is better for tok/s.

| Metric | omoe | Peer | Relative | Board / claim |
|---|---:|---|---|---|
| gen@4k tip (lm_head fp8) | **~91.4** warm / **89.2** cold | SGLang fp8 **88.73** | **~1.03×** warm; cold under ×1.01 | B C10r3 07-26 tip `4c652e8` |
| gen@4k tip (camera-ready) | **82.2** | SGLang fp8 **81.98** | **1.003×** (+0.3%) | B camera-ready 07-25 tip `f323316` |
| gen@4k/8k bf16 | **68.4** / **62.7** | *(peer delta removed)* | self-relative | P0 refresh 08-02; SGL@8k BA crater — not paper peer |
| gen@4k tip vs Ollama F16 | **~74–84** (ladder) | Ollama F16 **~67–69** | **ahead** | edge headline vs Ollama |
| PP@4k tip bf16 | **8131** | SGLang bf16 **7864** / fp8 **13141** | **1.03×** bf16; **0.62×** fp8 | B camera-ready 07-25 |
| PP@4k declared fp8-mask | **9488** (C3) / Triton **9112** / C7 widen **11025** | SGLang fp8 **17238** / **16134** | **~0.52–0.68×** | B fp8 PP — C7 best **~0.68×** |
| PP@4k fp8-mask Board A (C6) | Triton **9112** vs torch **8833** | — | **~+3.2%** (op 39.7×) | **A ENABLE** (not ≥5% WIN; noise-limited) |
| PP@4k C7 role-widen Board A | tip bf16 **8361** → widen **11025** | — | **+18.9–31.9%** | **A opt-in ENABLE** (gate 127/128; not tip default) |

### Sources

| row | provenance |
|---|---|
| gen tip vs SGL (C10r3) | `runs/sglang-decode-residual-close-r3/` tip `4c652e8`; warm-steady ~91.4 vs SGL fp8 88.73; gate **127/128**; `flashinfer-cudnn-tail` −8.7% same-session |
| gen tip / bf16 + PP vs SGL (camera-ready) | `runs/qwen35-2b-rtx5070-camera-ready-unload-board/` tip `f323316`; gate **127/128**; SGL 0.5.15 mem fp8=0.5 / bf16=0.85 |
| gen bf16 peer refresh (08-02) | `runs/qwen35-2b-rtx5070-bf16-peer-refresh-20260802/` tip `7b379030`; omoe 68.4/62.7 @4k/8k; SGL 4k 57.42 but 8k BA crater → **no peer-row update**; gate **127/128** |
| gen tip / bf16 vs SGL (historical 07-24) | `runs/qwen35-2b-rtx5070-omoe-vs-sglang-20260724/` tip `f6fa4cd` |
| PP C3 Board A/B | `/home/anonymous/ane-prefill-fp8-board-beat-sgl/RESULT.md` (ENABLE; campaign escalate infra) |
| PP C4 residual | `runs/sglang-pp-gap-rootcause-plan/RESULT.md` |
| C5 VRAM guard | tip `7be4c10`; recipe `prefill-fp8-board-8gb-vram-guard-not-a-pp-footgun` |
| C6 Triton ENABLE | final RESULT (ENABLE, ~+3% e2e); recipe `prefill-fp8-triton-fused-act-quant` |
| C7 role-widen ENABLE | tip `611d514`; recipe `prefill-fp8-role-widen-unblocked-by-triton-actquant`; archive `runs/prefill-fp8-gemm-vendor-sm120/` |

### Defaults that produce headline numbers

```bash
export ANE_MODEL_DIR=.../Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc
export CUDA_VISIBLE_DEVICES=0
# tip decode: lm_head fp8 (default); body bf16
# tip prefill: bf16 (default)

# Declared prefill-fp8 board (opt-in; C7 widened roles + C3 L15 skip):
export ANE_QWEN35_PREFILL_GEMM=fp8
export ANE_FP8_GEMM=rowwise
export ANE_QWEN35_PREFILL_FP8_ROLES=mlp_gate_up,gdn_out,gdn_qkv
export ANE_QWEN35_PREFILL_FP8_MLP_GATE_UP_LAYERS=0-14,16-23
# C6: ANE_FP8_ACT_QUANT=auto → Triton when sgl_kernel absent

flock /tmp/ane-rtx5070-gpu.lock -c '
  python -m omoe.models.llama.bench_ostd --engine omoe --omoe-engine graph \
    --depths 4096 --n-gen 128 --repeats 3 --warmup 1
'
# SGLang peer (conda ane-anchors): scripts/measure_sglang.py --quantization fp8 mem=0.5
```

Gate (camera-ready 07-25): `python -m omoe.models.qwen35.gate 128` → **PASS 127/128**;
`--negative-control` → **CONTROL PASS** (111/128 rejected).

## Optimization ladder (mechanism → number)

| Stage | Lever | Board A Δ | Board B note |
|---|---|---|---|
| 07-16 | graph decode → split-K → in-graph argmax | gen 32.8→**71.6** vs Ollama | beats Ollama F16 |
| 07-17 | lm_head fp8 + `dot` repair | gen ~+11% vs bf16 fallback | still ~4–6% behind SGL fp8 |
| 07-24 | same-day SGL dual board | — | tip gen 0.95× SGL fp8; PP 0.60× |
| C1 | SGL prefill kernel-diff | STOP (design) | gap = fp8 GEMM bitwidth (~61% bf16 GEMM) |
| C3 | fp8 `mlp_gate_up` + L15 mask | PP **+13.6%** (8353→9488) | still **0.55×** SGL fp8 |
| C4 | residual attribution | ENABLE design | ~40% still-bf16 proj + ~13% act-quant + ~10% MFU |
| C5 | DeepGEMM VRAM guard | **0.996×** (no PP win) | safety ENABLE on tip |
| C6 | Triton fused act-quant | op **39.7×**; e2e **~+3%** (ENABLE) | unblocks skinny role widen |
| C7 | role-widen gu+gdn (opt-in) | PP **+19–32%** vs bf16 | Board B ~**0.68×** SGL fp8; no new GEMM |
| C10r3 | same-day decode residual close | tip evolution → ~**1.03×** SGL fp8 | legal levers exhausted; cudnn-tail regress |

## What is *not* a performance claim

| Topic | Status | Safe paper language |
|---|---|---|
| Tip vs SGLang full fp8 PP | ~0.52–0.68× (C7 best) | “Precision-board residual; rowwise `_scaled_mm` MFU vs SGL CUTLASS” |
| C4 416 t/s “crater” | warmup artifact | Do not cite as VRAM footgun; C5 corrected |
| Silent default-on `ANE_QWEN35_PREFILL_GEMM=auto` | STOP (thrash) | Keep opt-in / kill-switch |
| Mixing 5070 rows with B200 ms tables | forbidden | Separate cells; transfer narrative only |

## Follow-up

- Prefill Board B still open (~0.62× tip-bf16 vs SGL fp8 on camera-ready; C7 opt-in ~0.68× vs older SGL anchors).
- Camera-ready same-day unload board **closed** 2026-07-25 (`runs/qwen35-2b-rtx5070-camera-ready-unload-board/`).
- Decode Board B residual **closed on tip default** 2026-07-26 (C10r3 `runs/sglang-decode-residual-close-r3/`); no further legal decode lever without STOP-list reopen.
