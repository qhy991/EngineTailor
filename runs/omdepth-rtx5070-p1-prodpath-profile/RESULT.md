---
slug: omdepth-rtx5070-p1-prodpath-profile
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: median_latency_ms_per_pair@1280
metric_before: 289.56
metric_after: 288.16
metric_direction: lower
sla_target:
metric_level: L1
cell: omdepth-rtx5070-latency
gate_module: omoe.gate_omdepth
precision: fp16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: omdepth-p1-prodpath-profile
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: On-box profile localizes 56% of GPU-busy to GEMM served by Ampere sm_80 cutlass kernels on sm_120 and fixes the mono ViT-L attribution (profile_modules read 0%, real 54%); the production depth-TIFF path steady-state (296.07 ms/pair) matches the harness (288.16 ms) within the 5% noise budget, so the 289.56 ms tip holds on the production path, not harness-only.
direction_evidence: RESULT.md,runs/omdepth-rtx5070-p1-prodpath-profile/evidence.json,runs/omdepth-rtx5070-p1-prodpath-profile/profile_busy_correct.json,runs/omdepth-rtx5070-p1-prodpath-profile/prodpath_warm_median.json,runs/omdepth-rtx5070-p1-prodpath-profile/profile_wall_gpu_mono.json
direction_reopen_trigger: a merged Phase-2/3 win shifts the tip; re-run this profile because the 43/21/29 anchor already expired to 54/18/23 (ceiling-estimates-expire-when-the-tip-moves)
summary: Production depth-TIFF steady-state 296 ms/pair matches harness within 5%; forward is 94% GPU-busy with GEMM the dominant 56% bucket on sm_80 kernels, mono ViT-L 54% (anchor 43% stale), attention already flash, channels-last a no-op.
---

# OMDepth P1 — production-path e2e timing + on-box headroom profile

**Task class:** `measurement` / `archive_only`. Measurement + profiling only — no
OMDepth/omoe source edits, no default-path or precision changes, **zero commits**
(HEAD == `.task-base`). Every GPU step ran under `flock /tmp/ane-rtx5070-gpu.lock`
on the leased `CUDA_VISIBLE_DEVICES=0`.

**Box:** 1× RTX 5070 Laptop GPU 8 GiB, WSL2, sm_120 · torch 2.13.0+cu130 · cuda 13.0 · conda `ane`.
**Default production path:** `DEFAULT_OPT = "cudnn,tf32,clast,monohalf,compile"` —
i.e. cudnn.benchmark + TF32 + **channels-last** + mono-fp16 + **torch.compile** on
`mono`, `stereo_encoder`, `align_0`, `align_1` are ALL already on by default.

## Gate / control / guardrail (quality honesty — all GREEN)

| Check | Result |
|---|---|
| `omoe.gate_omdepth` | **GATE PASS** — self-consistency max\|Δ\|=0.000e+00; candidate vs oracle EPE=0.0123, D1=0.03%; shape/finite OK |
| `omoe.gate_omdepth --negative-control` | **CONTROL PASS** — broken `break_stereo` convicted (EPE=49.2345, D1=100%) |
| `check_disp_regression.py` (guardrail) | **PASS** — mean EPE=0.7725, D1=0.59% (bars EPE≤0.95, D1≤1.5) |
| `omoe.smoke` (CPU structural) | **SMOKE PASS** |
| `probe_vendor_env --require` | exit 0 (tip-critical present; missing `deep_gemm`/`sgl_kernel`/`flash_attn` are LLM tip-*recommended*, irrelevant to this torch-only depth task — see `vendor-env.md`) |

**Harness re-anchor (contract `bench_latency.py`, retain 3 → 60 samples):**
median **288.16 ms/pair**, mean 287.23, peak **1286.47 MiB** — matches the Phase-0
baseline (289.56 ms / 1286.5 MiB) within 0.5%, inside the 5% noise budget.

---

## Deliverable #1 — Production-path e2e (OBJECTIVE #3): tip HOLDS on the production path

Ran the depth-TIFF path (`infer_depth_tif.py`, `--repeat 3`, GT+mask eval) on the
20-pair board. **Quality is identical to the harness** (prod mean EPE=0.7728 / D1=0.59%
vs guardrail 0.7725 / 0.59%) → same forward, same disparities.

**The production CLI's own summary is misleading.** It reports `平均推理: 0.818 s/pair`
(818 ms) — **2.8× the harness** — but that is a **warmup artifact**, not a real slowdown:
`infer_depth_tif.py` has **no warmup loop**, so cold pair #1 (cudnn autotune + lazy
CUDA init + torch.compile trace) took ~32 s wall and dominates the *mean* the script
prints. The script never emits a median.

To recover the number the task asks for, I reproduced the CLI's **exact timed region**
(same DEFAULT_OPT model, same imageio→process_image→cv2.resize INTER_LINEAR
preprocessing, same `cuda.synchronize()`/repeat-3 infer timer) per-pair, with a warmup
(`tools/measure_prodpath_median.py`, measurement-only, under `runs/`):

| Path | median ms/pair | Δ vs harness (288.16) | within 5%? |
|---|---|---|---|
| Harness `bench_latency.py` | 288.16 | — | — |
| **Production path (warm)** | **296.07** | **+2.74%** | **YES** |
| Production CLI mean (as-shipped) | 818 (cold pair #1) | warmup-polluted | n/a |

**Verdict:** the tip claim (289.56 ms/pair @1280 fp16) **holds on the production
depth-TIFF path** — steady-state agrees with the harness within the 5% noise budget;
it is *not* harness-only. Actionable production note for the manager: the shipping
`infer_depth_tif.py` mis-reports steady-state latency ~3× because it lacks a warmup;
any future latency claim off that script must exclude cold pair #1.

## Deliverable #2 — On-box per-module profile (floor 1.1): the anchor split has drifted

`scripts/profile_modules.py` under-instruments the dominant module: it registers a
**forward hook on `model.mono`**, but the forward calls `self.mono.infer(...)` (not
`__call__`/`forward`) and `self.mono` is **torch.compiled** — so the ViT-L compute is
invisible and reads **0.00 ms**, leaving **59.5 % / 170 ms "unaccounted."** I closed
the gap by timing `model.mono.infer()` directly (CUDA events, warmed compiled module):

| Module | ms | % of 278.76 ms forward | anchor |
|---|---|---|---|
| **mono (DINOv2 ViT-L)** | **149.88** | **53.8 %** | ~43 % |
| stereo_encoder | 48.99 | 17.6 % | ~21 % |
| align_0 + align_1 (cross-attn align) | 65.04 | 23.3 % | ~29 % |
| heads + padding/interp/normalize glue | ~14 | ~5.3 % | — |

**The ~43/21/29 anchor split is stale → now ~54/18/23.** mono grew to the majority of
the forward; stereo and align shrank. Recipe **`ceiling-estimates-expire-when-the-tip-moves`
HELD**: the ceiling estimate expired, and the un-fixed `profile_modules` hook would have
mapped the biggest bucket to 0 % — exactly the "kernel→site mapping the evidence does
not establish" failure the recipe warns against.

## Deliverable #3 — Wall vs GPU-busy / host-sync: compute-bound, attention already FLASH

Corrected GPU-busy from device-only kernel events (no aten/kernel double-count,
`tools/profile_busy_correct.py`):

- **wall 274.99 ms ≈ GPU-busy 259.70 ms → 94.4 % GPU-busy** (gap **15.29 ms / 5.6 %**).
  The hot path is **compute-bound**; there is **no large per-pair host-sync stall**.
- **2311 kernel launches/iter**; the WSL2 `Command Buffer Full` marker appears ×464/iter
  — the ~15 ms gap is launch/submission overhead, recoverable by graph capture.
- **SDPA backend: FLASH, not MATH.** `aten::_flash_attention_forward` +
  `pytorch_flash::flash_fwd_kernel` fire ×24 (the ViT-L's 24 blocks), 43.1 ms total.
  **No silent slow-MATH fallback.**

Kernel-class device time (of 259.70 ms GPU-busy):

| Class | ms/iter | % busy | note |
|---|---|---|---|
| **GEMM** | **146.6** | **56.5 %** | on **Ampere `cutlass_80_*` / `sm80_xmma`** kernels (sm_120 falls back to sm_80 tiles) |
| elementwise/other | 54.8 | 21.1 % | gelu, copy, norm, fused triton |
| attention (flash) | 43.1 | 16.6 % | already optimal backend |
| conv | 11.6 | 4.5 % | cudnn NHWC |
| misc | 3.5 | 1.4 % | |

## Deliverable #4 — channels-last / cudnn read (informational, no default change)

- **`profile_modules --channels-last --cudnn-benchmark` are redundant no-ops** — the
  model is loaded via `from_pretrained` → `DEFAULT_OPT` already sets `clast`+`cudnn`.
  TOTAL 285.76 → 296.21 ms is within run noise (mono still reads 0.00; same hook miss).
- **Meaningful A/B (`OMDEPTH_OPT` clast ON vs OFF), same session:**
  ON = **293.58 ms**, OFF = **291.51 ms** → **−0.7 % (channels-last gives nothing)**.
  Mechanism: the path is GEMM-bound (56 %); channels-last only helps the 4.5 % conv
  bucket, which is already NHWC. Early read for `omdepth-cnn-channels-last`: **no headroom**.

## Deliverable #5 — Direction recommendation (prose only; NOT self-dispatched)

Ranked by profile-cited headroom among the three registered directions:

1. **TOP — `omdepth-torch-compile-maturity`.** Attacks the two largest measured
   buckets (**GEMM 56 % + elementwise 21 % = 77 %**). The GEMMs run on **Ampere
   `cutlass_80` / `sm80_xmma` kernels on a Blackwell sm_120 GPU** under
   `torch.compile(mode="default")` — wrong-arch tiles with real headroom. Concrete
   levers with numbers: (a) **CUDA graphs** recover the **~15 ms / 5.6 %** launch gap
   and collapse the 2311 launches/iter (WSL2 `Command Buffer Full`); (b) **max-autotune /
   sm_120-native GEMM tiles** on the 146 ms GEMM class; (c) **epilogue fusion** of the
   55 ms (21 %) elementwise. Even a 15 % GEMM improvement ≈ 22 ms (8 %); + graphs ≈ 15 ms.
2. **PARK — `omdepth-cnn-channels-last`.** conv is only **4.5 % (11.6 ms)**, already
   NHWC by default, and the clast A/B measured **−0.7 %**. Ceiling < 5 %. *Reopen* only
   if a future tip shifts cost into convs.
3. **DEPRIORITIZE/PARK — `omdepth-vit-attention-backend`.** Attention is 16.6 %
   (43 ms) but **already on `flash_fwd_kernel`** (no MATH fallback); a backend swap has
   bounded upside versus the GEMM bucket, and mono's cost is GEMM- not attention-bound.
   *Reopen* only if an ncu pass shows flash is inefficient at ViT-L's specific
   seq/head shape, or FA3/cuDNN-fused beats flash on sm_120.

**Unregistered idea (reported, NOT self-dispatched, per policy):** the deepest single
lever is the **mono ViT-L projection/MLP GEMMs** (the bulk of the 146 ms, on sm_80
kernels, frozen fp16 weights). A future direction — GEMM autotune or lower-bitwidth
(W8/fp8) for the *frozen* ViT-L — could exceed compile-maturity, but requires the
manager to register it and a quality re-gate (the ViT-L feeds the depth prior).

## Verdict

**ENABLE** (`strategic_merge: true`). This profile is durable substrate: it fixes the
mono attribution (0 %→54 %), refutes two of three candidate directions with measured
mechanism (attention already flash; channels-last a no-op), and localizes 56 % GEMM
headroom on sm_80 kernels — unblocking `omdepth-torch-compile-maturity` as the next
Phase-2/3 direction. **No e2e latency WIN is claimed** (`win_bar_met: false`,
`default_on: false`); this is a measurement SLA. GATE PASS + CONTROL PASS + guardrail
PASS. `archive_only` — no source merge.

## Reproduce

Env: `runs/omdepth-rtx5070-p1-prodpath-profile/env.sh`. All GPU steps under
`flock /tmp/ane-rtx5070-gpu.lock`. Evidence: `evidence.json` (consolidated),
`gate.log`, `gate_control.log`, `guardrail.log`, `harness_bench.log`,
`prodpath_cli.log`, `prodpath_warm_median.json`, `profile_modules_baseline.log`,
`profile_modules_flags.log`, `clast_ab.log`, `profile_wall_gpu_mono.json`,
`profile_busy_correct.json`, `vendor-env.md`; measurement helpers under `tools/`.

recipe_outcomes: none (TASK `recipe_ids` empty). Consulted informationally:
`ceiling-estimates-expire-when-the-tip-moves` — **HELD** (anchor 43/21/29 → 54/18/23).

TASK-DONE omdepth-rtx5070-p1-prodpath-profile
