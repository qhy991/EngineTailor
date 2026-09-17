# Tip scoreboard — π₀.₅ (Pi05) / 1×Jetson Orin (sm_87)

**As of 2026-07-25** · tip ≥ `8a4990a` (beat-PhyAI stack + FUSED_A2 default-ON) ·
torch 2.11.0+cu130 · CUDA 13.x · weights `/home/wwxq/Projects/models/pi05_libero_base`.

**Environment:** fair PhyAI cell is **FROZEN** —
`paper:pi05-orin:fair-phyai-cuda-event`
(`runs/pi05-omoe-orin-fair-remeasure-beat/evidence/environment.json`,
`manifest_id` `sha256:a109e4c2…`). See
[`paper/ENVIRONMENT-INDEX.md`](../paper/ENVIRONMENT-INDEX.md).
AGX Orin Developer Kit · nvpmodel MAXN · CUDA Event warmup=3 / timed=5.

This is the **live** B=1 cold action-chunk board (3 cameras, 10 flow steps,
bf16, dense L-prefill **M=968**). Anchors: **mizar-robo** (external, never edited)
and **PhyAI** (independent Pi05 engine: FlashInfer + whole-step CUDA graph).
Campaign is **RUNNING** toward ~200 ms cold tip (`campaigns/pi05-omoe-orin/PLAN.md`);
**beat-PhyAI already MERGED**.

**Per-task detail:** `EXPERIENCE.md` + `runs/pi05-omoe-orin-<slug>/RESULT.md`.
**Cell status:** `CAMPAIGNS.md`.
**Paper index:** `paper/RESULTS-INDEX.md` · evidence ledger:
`paper/dai2026/RESULTS-EVIDENCE-LEDGER.md` · env index:
`paper/ENVIRONMENT-INDEX.md` (Orin fair cell **FROZEN**).
Local install≠paper: `docs/ENV-orin-pi05.md` (Torch **2.11**, not lock 2.13).

## Headline (B=1 e2e, cold action chunk)

| 指标 | Omoe tip | Anchor | 结论 |
|---|---:|---:|---|
| Phase-0 → tip | **866.2 → 313.27** ≈ **2.77×** | — | gate-safe ladder；oracle 未改 |
| **Fair PhyAI (canonical)** | **313.27** ms CUDA-Event | PhyAI **333.88** | **omoe beats PhyAI by 20.61 ms** (same protocol) |
| Historical fair (pre-stack) | 364.7 ms | PhyAI 332.8 | attribution baseline only（**do not cite as tip**） |

### Canonical fair protocol (REQUIRED for any omoe↔PhyAI claim)

Use **one** timer and **one** sample plan on **both** sides:

| field | value |
|---|---|
| timer | **CUDA Event** around model step only (`forward_candidate` / `engine.step`) |
| warmup / timed | **warmup=3, timed=5** |
| report | **median**, plus min / max / mean (IQR when reps printed) |
| contract | B=1, bf16, 10 flow steps, 3 cams, dense **M=968** (`--phyai-lang-lens 200`) |
| harness | `scratch/align_pi05_omoe_vs_phyai.py --side {omoe\|phyai}` |

Reproduce:

```bash
export ANE_MODEL_DIR=/home/wwxq/Projects/models/pi05_libero_base
export CUDA_VISIBLE_DEVICES=0
# tip defaults (all default-ON):
#   COMPILE=1 STAGES=LA CUSTOM_OPS=down GRAPH=1
#   ADARMS_TABLE=1 ORCH_CACHE=1 FUSED_A=1 FUSED_A2=1
flock /tmp/ane-b200-gpu-0.lock -c '
  python scratch/align_pi05_omoe_vs_phyai.py --side omoe
  python scratch/align_pi05_omoe_vs_phyai.py --side phyai --phyai-lang-lens 200
'
```

### Beat-PhyAI — canonical fair remasure (REQUIRED paper numbers)

**Same protocol on both sides:** CUDA Event · warmup=3 · timed=5 · M=968 · tip
`FUSED_A=1 FUSED_A2=1` (+ prior tip defaults). Artifacts:
`runs/pi05-omoe-orin-fair-remeasure-beat/{omoe,phyai}_align.log`, `SUMMARY.md`.

| side | median | IQR | range [min,max] | reps |
|---|---:|---:|---|---|
| **omoe tip** | **313.27** | 6.29 | [309.46, 320.35] | 320.35, 314.34, 312.64, 313.27, 309.46 |
| **PhyAI** | **333.88** | 1.43 | [333.33, 334.90] | 333.33, 333.51, 334.90, 333.88, 334.78 |

**Δ = +20.61 ms** (PhyAI − omoe). Paper/abstract must cite **these** medians +
IQR/range, not the mixed-protocol WIN snapshot below.

#### Historical mixed-protocol WIN snapshot (superseded for fair claims)

| side | timer | warmup/timed | median | source |
|---|---|---|---:|---|
| omoe FUSED_A=1 | wall 8/25 | **316.00** | `fused-a-expert-runner/evidence/bench1_clean.log` |
| omoe same run | CUDA Event 8/25 | 315.64 | same (`gpu_med`) |
| PhyAI | CUDA Event 3/5 | 332.54 | `fused-a-expert-runner/evidence/phyai_anchor.log` |

### Sources (SHA + artifacts)

| row | provenance |
|---|---|
| tip ≥ `8a4990a` | `git rev-parse` after merge `pi05-omoe-orin-fused-a-residual-kvcat` |
| **fair remasure 313.27 vs 333.88** | `runs/pi05-omoe-orin-fair-remeasure-beat/` · frozen manifest `sha256:a109e4c2…` |
| fused-A WIN 316.00 / GPU 315.64 | `runs/pi05-omoe-orin-fused-a-expert-runner/` · candidate `e109b99` |
| FUSED_A2 ENABLE | `runs/pi05-omoe-orin-fused-a-residual-kvcat/RESULT.md` · archive `8a4990a` |
| historical fair 364.7 vs 332.8 | `runs/pi05-omoe-orin-fair-anchor/` — **superseded tip**, attribution only |
| mizar 383.4 / 103.7 | `runs/pi05-omoe-orin-scoreboard/`（103.7 = identical-obs 复用，非冷路径） |

## Defaults that produce the tip

```bash
export ANE_PI05_CUSTOM_OPS=down     # Triton bf16 down_proj；kill: =0
export ANE_PI05_COMPILE=1
export ANE_PI05_COMPILE_STAGES=LA
export ANE_PI05_GRAPH=1
export ANE_PI05_ATTN=sdpa           # or ATTN_L=eager ATTN_A=sdpa
export ANE_PI05_ADARMS_TABLE=1
export ANE_PI05_ORCH_CACHE=1
export ANE_PI05_FUSED_A=1           # AdaRMSNorm+RoPE fused Triton；kill: =0
export ANE_PI05_FUSED_A2=1          # residual FMA + KV-cat；kill: =0
```

Gate: `omoe.gate_pi05` @ **8e-3** — fused tip relerr **3.906e-3** PASS
(`runs/pi05-omoe-orin-fused-a-expert-runner/evidence/gate_final.log`).

## Optimization ladder (merged, before→after)

| step | e2e (ms) | slug / verdict | mechanism |
|---|---:|---|---|
| Phase-0 bring-up | 866.2 | `bringup` ENABLE | eager oracle port |
| + SDPA attn | ~840 | `attn-sdpa` WIN | mem-eff SDPA |
| + A-denoise CUDA-graph | 446.2 | `compile-graph` WIN | 10-step A replay |
| + compile-L | 414.4 | `torch-compile` WIN | inductor L-prefix |
| + compile-A | 383.9 | `compiled-a-accept` WIN | ≈ mizar cold parity |
| + Triton bf16 down_proj | 340.9 | `bf16-custom-ops` WIN | sm_87 large-K NT |
| fair-anchor baseline | **364.7** vs PhyAI **332.8** | `fair-anchor` ENABLE | M=968 CUDA-event protocol |
| + AdaRMS mod table | ~352 | `adarms-mod-table` ENABLE→ON | project-once table |
| + orch cache | ~348 | `orchestration-trim` ENABLE→ON | build-once masks/RoPE |
| + fused-A (norm+RoPE) | **316.0** wall / **315.6** GPU | `fused-a-expert-runner` **WIN★** | kernel-count fuse in A-graph |
| + fused-A2 (resid/kvcat) | **313.27** fair CUDA-Event | `fused-a-residual-kvcat` ENABLE→ON | residual FMA (+ kvcat neutral); fair remasure |

### Doors closed (STOP / ENABLE-only)

| slug | verdict | 结论 |
|---|---|---|
| `graph-lprefix` | STOP | L-prefix replay 仅 1.03× |
| `bf16-swiglu` / `bf16-attn-v` | STOP | bf16 compute / attn floor |
| `native-int8-ops` | STOP | owner 弃 naive INT8 |
| `flashinfer-attn` | ENABLE (default-OFF) | e2e 回归 |
| `fullstep-graph` | STOP | 整步 graph 非残差根因 |

## Follow-up

- **Same-protocol fair remeasure** → `runs/pi05-omoe-orin-fair-remeasure-beat/` (align w3/t5 both sides).
- **`nsys-squeeze`** (running): nsys timeline → next bf16/fp16 custom-op squeeze toward ~200 ms.
