---
slug: pi05-omoe-orin-bf16-attn-v
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_infer_ms
metric_before: 340.9
metric_after: 340.5
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: "screen-first STOP — attn+V+qkv/o all at the sm_87 bf16 compute floor (no shape ≥1.2× vs cuBLAS/inductor; a head_dim-256 Triton flash is 0.50× mem-eff SDPA); tip unchanged at 340.5 ms, gate PASS relerr 5.859e-3, kill switch restores 383.7 ms."
---

# RESULT — Pi05 omoe Orin: custom bf16 attention / V GEMMs (screen-first STOP)

**Task:** `pi05-omoe-orin-bf16-attn-v` (backlog `P1-BF16-ATTN-V`, cell 10,
`path_bringup`). Worker `claude-opus-4-8[1m]`, 2026-07-24, 1× Jetson Orin
(**sm_87**, Ampere), venv-gr00t, torch 2.11.0+cu130 (cuda 13.0), Triton 3.6.0,
leased `CUDA_VISIBLE_DEVICES=0`. **Verdict: STOP** — the 340.9 ms tip is at the
sm_87 bf16 compute floor for the legal levers. `consecutive_stops = 2 of 3`.

## TL;DR

Following the campaign's learned heuristic — *microbench every candidate shape
vs cuBLAS/inductor FIRST; only wire a ≥1.2× kernel* — I re-profiled the 340.9 ms
tip and screened every remaining non-`down`, non-`gate/up` surface (attention,
SigLIP V GEMMs, L qkv/o). **None clears the ≥1.2× bar.** Every projection GEMM is
already **88–96 % of the sm_87 bf16 peak** (or tiny); the only Triton>cuBLAS shape
is SigLIP `fc2` at **1.10×** (< 1.2×, ~1 ms e2e). For attention, a hand-written
head_dim-256 Triton flash is **0.50× mem-eff SDPA** (shared-memory bound), and the
tip's inductor-fused *eager* attention already beats mem-eff SDPA in-context — plus
total L attention (~15 ms) is **below the 17 ms win bar** regardless. So the tip
stays `ANE_PI05_CUSTOM_OPS=down` (340.5 ms), gate PASS. The distinct new mechanism
(the Triton flash) is kept env-gated-OFF with a VERDICT docstring.

- **Win bar** (≥5 %/≥17 ms or ≥20 ms vs 340.9 ms): **MISS** — no legal shape has
  the headroom; no path merged.
- **Microbench screen bar** (≥1.2× vs cuBLAS/inductor on a real shape, median-25
  warm): **not cleared by any remaining shape**.

## 1. Memory (recipes + EXPERIENCE consulted)

- `recipes/bf16-gemm-nt-largek-sm87-cublas-fallback` (WIN, the down_proj win) —
  **HELD and BOUNDED here.** Its lesson ("cuBLAS bf16 has no good large-K NT
  kernel on sm_87; microbench per-shape; small/mid-K GEMMs are at the inductor
  floor") predicts exactly this screen: the down shape (K=16384) is the *only*
  under-peak NT GEMM. Re-verified on new shapes — SigLIP `fc2` (K=4304) reaches
  only **1.10×** (K not large enough), `fc1`/`mm_proj`/`qkvo` all < 1.0×.
- `recipes/geglu-frontend-fusion-sm87-compute-floor` (ANTI) — HELD: the "measure
  the ceiling before writing the kernel; GEMMs already ~95 % peak" logic is the
  same floor hit here for q/o (88–90 %) and gate/up (96 %).
- `recipes/attn-backend-gputime-under-graph` (ANTI, B200) — HELD in spirit: a low
  "%peak" for attention is **not** recoverable headroom when the incumbent SDPA is
  already the best backend; measure the real path, not an isolated wall number.
- `recipes/sdpa-relerr-acceptance-bar-vla` / `sdpa-layout-dispatch` — consulted;
  the L-prefix already runs the accepted SDPA/eager-compiled attention class.
- `EXPERIENCE.md` down_proj WIN + graph-lprefix STOP — the tip anchor (340.9 ms)
  and the pre-registered reopen conditions.
- **New recipe drafted:** `recipes/triton-flash-headdim256-sm87-shared-mem-floor`
  (ANTI) — the generalizable head_dim-256/sm_87 shared-memory lesson.

Vendor env (`runs/.../vendor-env.md`): **Triton 3.6 present; flashinfer / deep_gemm
/ sgl_kernel / sglang / cuDNN-SDPA / FLASH-SDPA absent** on sm_87 → Triton is the
only in-tree kernel-authoring surface, and mem-efficient is the only fast SDPA
backend (confirmed below).

## 2. Evidence — re-profile the 340.9 ms tip (CUPTI blocked → CUDA-event timing)

`torch.profiler` CUDA activities are unavailable on this box
(`CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`), so all per-op numbers are CUDA-event
median (warm), and stage splits are `perf_counter` medians.
`runs/pi05-omoe-orin-bf16-attn-v/profile_tip.py`, `mb_attn_lprefix.py`.

**Stage split (B=1 libero, prefix_len 968):**

| stage | isolated | note |
|---|---|---|
| V-stage `embed_prefix` (SigLIP+lang) | **45.9 ms** | eager; not compiled in the tip |
| L-stage `run_lm_prefix` (Gemma-2B ×18) | **276 ms** eager-sdpa / **236.5 ms** compiled-eager | the tip lever |
| L-prefix compiled, attn=**eager** | **236.5 ms** | ← tip choice |
| L-prefix compiled, attn=**sdpa** | 243.6 ms | *slower* than eager-compiled |

The L-stage dominates; its cost is the MLP GEMMs (gate/up/down) + attention. The
V-stage is ~13 % and eager.

## 3. Microbench screen — custom (Triton NT / flash) vs cuBLAS & inductor

median-25 warm, real `F.linear` layout (weight `(N,K)`); sm_87 bf16 peak probe
(4096³ cuBLAS) = **29.1 TFLOP/s**. `mb_screen.py`, `mb_tune_fc2.py`, `mb_flash.py`.
Custom = best of the in-tree NT Triton kernel across 15 configs.

### 3a. GEMMs

| surface | M | K | N | cuBLAS | inductor | best custom | %peak | custom-vs-bestref | verdict |
|---|---|---|---|---|---|---|---|---|---|
| L down (merged WIN) | 968 | 16384 | 2048 | 6.41 | 6.52 | 2.56 | 35 % | **2.51×** | wired (`down`) |
| L q/o_proj | 968 | 2048 | 2048 | 0.320 | 0.384 | 0.402 | 88–90 % | 0.80× | floor |
| L k/v_proj | 968 | 2048 | 256 | 0.102 | 0.200 | 0.127 | 34 % | 0.81× | floor (0.1 ms) |
| L gate/up | 968 | 2048 | 16384 | 2.33 | 2.46 | 2.34 | 96 % | 1.00× | floor |
| **V siglip fc2** | 768 | 4304 | 1152 | 0.454 | 0.541 | 0.411 | 58 % | **1.10×** | < 1.2× bar (~1 ms e2e) |
| V siglip fc1 | 768 | 1152 | 4304 | 0.374 | 0.455 | 0.400 | 72 % | 0.94× | floor |
| V mm_proj | 768 | 1152 | 2048 | 0.210 | 0.283 | 0.234 | 59 % | 0.90× | floor |
| V attn qkvo | 768 | 1152 | 1152 | 0.149 | 0.215 | 0.183 | 48 % | 0.82× | floor |

Relerr (custom vs fp32) 0–6.3e-3 on all — faithful; the reject is speed, not numerics.

### 3b. Attention (candidate *a*) — L-prefix, head_dim 256, GQA 8:1, block mask

Q[1,8,968,256], K/V[1,1,968,256], additive mask, scale 0.0625. `mb_flash.py`.

| kernel | ms/call | ×18 | vs mem-eff SDPA | relerr vs fp32 |
|---|---|---|---|---|
| mem-eff SDPA (EFFICIENT_ATTENTION) | **0.916** | 14.9 ms | 1.00× (incumbent) | — |
| eager fp32 math | 4.18 | 76 ms | 0.22× | — |
| **hand-written Triton flash (best, BM64/BN64/w8)** | **1.848** | 33 ms | **0.50×** | 5.85e-3 |
| Triton flash BM128 | — | — | `OutOfResources` 230 KiB > 164 KiB | — |

FLASH and cuDNN SDPA backends report **"no kernel"** on sm_87 (confirmed via
`sdpa_kernel`); mem-efficient is the only fast backend and it **beats** a
hand-written head_dim-256 flash by 2×. The tip does not even use mem-eff SDPA for
L — it uses inductor-fused eager attention, which is faster still (§2).

**Why attention cannot clear the bar:** total L-prefix attention is ~15 ms of the
340.9 ms tip = 4.4 %. Even a *free* attention saves < the 17 ms (5 %) win bar.

## 4. e2e paired A/B — tip unchanged (no path merged)

`confirm_ab.py` (block median-24, 2 alternating rounds, one model load — the
`ab_final.py` methodology from the down WIN). Timing is `forward_candidate`.

| config | e2e | relerr vs oracle |
|---|---|---|
| kill-switch `ANE_PI05_CUSTOM_OPS=off` | **383.7 ms** (min 382.8/max 386.6) | 7.812e-3 |
| tip default `=down` | **340.5 ms** (min 338.5/max 342.6) | 5.859e-3 |
| Δ(off→down) | **+43.2 ms / +11.3 %** | (the retained down WIN) |

No regression: the tip is bit-for-bit the merged down path; this task adds no
default-path change.

## 5. Gate — 3 runs @ bar 8e-3 (`omoe.gate_pi05`, unmodified)

| run | env | stage 1 self-consist | stage 2 relerr | verdict |
|---|---|---|---|---|
| default (tip) | `=down` | 0.000e+00 | **5.859e-3** | **GATE PASS** |
| kill-switch | `=off` | 0.000e+00 | **7.812e-3** | **GATE PASS** |
| negative-control | `--negative-control` (skip_L) | — | 1.169e+0 → convicted | **CONTROL PASS** |

Logs: `runs/pi05-omoe-orin-bf16-attn-v/gate_{default,killswitch,negctrl}.log`.

## 6. Variants kept (never deleted)

- **`flash_attention()`** in `omoe/backends/pi05_bf16_ops.py` — the head_dim-256
  GQA Triton flash. **VERDICT: REJECTED** (0.50× mem-eff SDPA; BM≥128 overflows
  164 KiB shared mem; faithful 5.85e-3). Env-gated OFF, **not model-wired** (a
  confirmed 2× loss); reproduce via `mb_flash.py`. Reopen conditions in the
  docstring + recipe.
- **V-stage `fc2` / qkv-o / L k-v NT-GEMM screens** — kept as the documented
  screen table (§3a) + `mb_tune_fc2.py`; the winning `down` kernel already exists,
  so these are shape-screens (1.10×/0.9×/0.8×), not new code, per the down-task
  precedent (rejected shapes documented, only winners wired).

## 7. Judge — STOP, and the partner ~200 ms escalation

**STOP** is the pre-registered outcome (§3 of TASK): *no remaining shape is ≥1.2×
under-peak → the tip is at the sm_87 bf16 compute floor for the legal levers.*
Screened: attention (flash 0.50×, SDPA already best), V GEMMs (fc2 1.10× < bar,
rest < 1.0×), L qkv/o (0.80×, 88–96 % peak). Total legal recoverable across all
under-peak-but-<1.2× surfaces is ≈ 1 ms (fc2) — far under the win bar.

**Escalating the partner ~200 ms (~1.7×) tension.** With every legal bf16 GEMM at
88–96 % peak and attention already at its best available kernel, **340.9 ms is the
bf16 compute floor for this `(model, sm_87, B=1)` on the in-scope levers.** A
~200 ms partner number must come from a mechanism **out of current scope**:
1. **Quantization** (INT8/fp8) — the only way to cut the 88–96 %-peak GEMM wall is
   to reduce the bit-width (halves the down/gate/up/attn-proj FLOP-bytes). Forbidden
   by this TASK (no quant / no INT8). This is the single most likely source of the
   gap and should be the next cell if the owner opens quant on Orin.
2. **A-stage reduction** — the 10-step flow-matching A-stage (Gemma-300M ×18 ×10)
   is ~130 ms of the 340.9; a partner may use fewer denoise steps, a distilled
   head, or a fused/quantized expert. Out of this task's attn/V/qkv-o scope.
3. **A harness/workload difference** — e.g. an identical-observation KV-reuse path
   (cf. the mizar "cold 385 = distinct-obs; 102 = identical-obs REUSE" anchor), a
   different prefix length, or fewer flow steps. A ~1.7× that is a measurement
   artifact would not survive this gate's distinct-obs, faithful-numerics contract.

**Recommended reopen evidence:** (a) owner authorizes INT8/fp8 on sm_87 (attacks
the peak-bound GEMM wall the bf16 floor cannot); (b) a head_dim-256 FLASH/cuDNN
SDPA backend appears on sm_87; (c) an A-stage step-count / distillation lever is
opened. Absent those, the bf16 attn/V/qkv-o surface is closed.

## 8. Reproduce

```bash
export ANE_MODEL_DIR=/home/wwxq/Projects/models/pi05_libero_base
export TMPDIR=/home/wwxq/anonymous/ane-data/tmp
source /home/wwxq/Projects/users/caozhisen/mizar-robo/.venv-gr00t/bin/activate
python -m omoe.smoke
python runs/pi05-omoe-orin-bf16-attn-v/mb_screen.py       # GEMM + attention screen
python runs/pi05-omoe-orin-bf16-attn-v/mb_tune_fc2.py     # per-shape config tuning
python runs/pi05-omoe-orin-bf16-attn-v/mb_flash.py        # flash vs mem-eff SDPA
python runs/pi05-omoe-orin-bf16-attn-v/confirm_ab.py      # tip A/B (down vs off)
python -m omoe.gate_pi05                                  # default PASS
ANE_PI05_CUSTOM_OPS=off python -m omoe.gate_pi05          # kill-switch PASS
python -m omoe.gate_pi05 --negative-control              # CONTROL PASS
```

TASK-DONE pi05-omoe-orin-bf16-attn-v
