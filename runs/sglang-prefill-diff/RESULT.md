---
slug: sglang-prefill-diff
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: pp4k_prompt_tps
metric_before: 8700.5
metric_after: 8700.5
metric_direction: higher
sla_target:
metric_level: L1
cell: 7
gate_module: omoe.gate_qwen35
precision: bf16
fp8_baseline_attr:
summary: PP@4k gap vs SGL fp8 is GEMM-bitwidth-bound (~61% bf16 GEMM); SGL prefill graph is DISABLED yet 1.93x faster => precision-board, not topology; no bf16-board lever clears the bar.
---

# RESULT — sglang-prefill-diff (cell 7, C1)

**Date:** 2026-07-24
**Tip:** `fdfe142` — **code-identical to C0 survey tip `36fc6c1`** (`git diff 36fc6c1..fdfe142`
touches zero `omoe/` source; docs + runs/ artifacts only). So C0 profiles are same-engine-SHA.
**Verdict:** MEASUREMENT / ATTRIBUTION only (no speedup candidates, per TASK). Mirrors the decode
`sglang-decode-diff` method for prefill.

## Env / hygiene (resolved ambiguity)

- conda `ane` for omoe (tip graph prefill, bf16 default); conda `ane-anchors` for SGLang 0.5.15.
- **All GPU under `flock /tmp/ane-rtx5070-gpu.lock`**; single lease `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`).
- Stacks run in **separate processes** (natural unload between omoe and SGLang); SGL `--mem-fraction-static 0.5`.
- **Smoke/gate env pin:** `OMOE_SGL_JIT_ROOT=<ane-anchors>/lib/python3.12/site-packages/sglang/jit_kernel`.
  Without it, `omoe.smoke` FAILs on dead `sgl_jit_ops` / `sgl_jit_runtime` imports (the `ane` env has no
  `sglang` distribution to resolve the JIT assets). This is the **same pin C0 documented**; it is a
  first-class loader override (not a pip install / upgrade), points at assets already on the box, and does
  **not** touch the qwen35 RTX-5070 prefill dispatch (that path imports & runs without `sgl_jit`). Recorded
  per the "resolve ambiguity in RESULT" instruction.
- **Dual-scoreboard hygiene (mandatory):** omoe tip is **MIXED** — prefill GEMMs are **all bf16**
  (`prefill_gemm=bf16`, `roles=set()` observed in the profile), decode `lm_head` is fp8+top4+dot.
  SGLang `--quantization fp8` is **FULL-STACK fp8**. The PP gap below is therefore an **apples-to-oranges
  bitwidth comparison**, not an omoe topology deficiency.

## 1+2. Board B @4096 — same calendar day, unload between stacks

| stack | PP@4k prompt_tps | decode gen t/s (guardrail) | notes |
|---|---:|---:|---|
| **omoe** graph tip (bf16 prefill) | **8700.5** | 85.4 | `bench_ollama_std` median-of-3: 8046.0 / **8700.5** / 8885.3 |
| **SGLang** 0.5.15 `--quantization fp8` | **16836** | 74.05 | process median-of-3: 16296 / **16836** / 16952; `mem=0.5`, `measure_sglang.py`, in=4096 out=16 |

- **Same-session PP Δ:** omoe = **0.517× SGL** (SGL **1.93× faster**) — the authoritative gap.
- **Historical** (2026-07-24 morning, tip `f6fa4cd`, `runs/…omoe-vs-sglang-20260724/`): 7890 vs 13161 =
  0.60× (SGL 1.67×). Both stacks are faster this (cooler) session; the ratio **widened slightly** — fp8
  tensor-core throughput scales up more than bf16 as the box de-thrashes.
- **Decode is guardrail only.** Note omoe decode (85.4) ≥ SGL decode here (74.05, short out=16 sample;
  morning anchor 80.58) — i.e. decode is ~parity/omoe-ahead while prefill is ~0.5×. This asymmetry is the
  attribution signal: decode is HBM/bandwidth-bound (bf16 weight floor is shared), prefill is
  **compute-bound** (fp8 tensor cores are SGL's lever).
- Optional auto one-shot **not re-run** (defaults unchanged): C0 same-code-SHA already showed
  `ANE_QWEN35_PREFILL_GEMM=auto` = **VRAM thrash** on 8GB (round1 PP 5008=0.65×, round2 PP 265, round3
  PP 8508 but gen 33) — does not help PP, craters gen. Cited, not repeated.

## 3. SGLang fp8 named prefill kernels (startup log)

- `quantization=fp8` — whole-stack **online W8A8-fp8** linear method (fp8 tensor-core GEMMs).
- Full attention: `triton_attn` (`Linear attention kernel backend: … prefill=triton`).
- Linear attention / GDN (hybrid GDN model): **`extend=TritonGDNKernel`** (`GDN kernel dispatcher:
  decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True`) — the
  prefill/extend analogue of the decode `TritonGDNKernel` named in `sglang-decode-diff`.
- **`Disable prefill CUDA graph` / `Breakable CUDA graph is incompatible with multimodal model`** — SGL
  runs prefill **eager (no graph)** and is *still* 1.93× faster. This rules out graph/launch topology as
  the driver; the edge is **fp8 GEMM compute**.

## 4. omoe prefill role table @4k (Kineto, graph prefill, tip bf16 — same session, refresh of C0)

`profile_prefill_4k.py`: `prefill_wall_med_s=0.4775` (prompt_tps 8578.6), `kineto_prefill_total_ms=458.4`.

| bucket | ms | share |
|---|---:|---:|
| **gemm (bf16 Cutlass tensorop)** | 279.1 | **60.9%** |
| other (copy / reduce / elementwise) | 111.5 | 24.3% |
| full.attn_core | 24.9 | 5.4% |
| gdn.conv1d | 22.9 | 5.0% |
| swiglu (silu) | 17.1 | 3.7% |
| gemm (cuBLAS leaf) | 3.0 | 0.7% |

Top leaf: `cutlass_80_tensorop_bf16_s16816gemm…` = **278.2 ms** (single bf16 tensorop GEMM class dominates).
Consistent with C0 (60.5% GEMM). FI GDN delta-rule leaf (`…FullyFusedDeltaRuleSm120…` 10.7 ms) and
flash prefill (11.8 ms) fall under attn/gdn buckets.

## Attribution

The PP@4k gap is **GEMM-bitwidth-bound**. ~61% of omoe prefill GPU-busy is bf16 CUTLASS `s16816` tensorop
GEMM; SGLang runs the *same* GEMMs in **fp8** at ~2× tensor-core throughput. The non-GEMM buckets are small
and roughly kernel-comparable across stacks (attn ~5% both triton/FI; GDN ~5% vs SGL TritonGDNKernel;
swiglu 4% already epilogue-fused/default-on). SGL's prefill graph being *disabled* while still winning 1.93×
confirms the delta is precision (fp8 vs bf16 GEMM), **not** topology, launch, or fusion. ⇒ ~60% of prefill
time is exactly the fp8↔bf16 GEMM board difference — the single dominant driver of the ~1.9× gap.

## 5. DISPATCH table — which omoe levers could close named deltas

| named delta (share) | omoe lever | verdict on **bf16 board** | note |
|---|---|---|---|
| **bf16 GEMM (~61%)** | prefill body/GEMM **fp8** | **REQUIRES full-stack prefill fp8** = a **precision-board change**, not a bf16-board win | only lever with mass; `ANE_QWEN35_PREFILL_GEMM=auto` (gate_up-only fp8) is **OBJECTIVE STOP** (default-on: PP≲bf16, gen−12%, 8GB VRAM thrash — reconfirmed by C0). Closing to SGL requires a **declared prefill-fp8 board + re-gate**, stated openly (not a silent claim). |
| full.attn_core (~5%) | FA4 / cuDNN prefill attn | **STOP** | `attn-backend-gputime-under-graph` ANTI: FA4 "1.5×" is eager launch mirage; ties cuDNN under graph; e2e −0.33 ms. Below 5% share bar. |
| gdn.conv1d (~5%) | custom causal-conv | **low priority** | ~5% share < 5% recoverable bar; C0 & prefill-residual: cuDNN causal-conv symbol missing this env. Not justified. |
| swiglu (~4%) | gate·up epilogue fuse | **DONE** | `gemm-swiglu-epilogue-fusion` already **default-ON WIN**; no residual headroom. |
| topology / launch / graph | more graph capture | **N/A** | SGL wins with prefill graph **disabled** — not the bottleneck. |

**Win-bar decision.** win_bar = nominate one PP consumer only if a named delta implies ≥5% e2e PP recoverable
share *without reopening the STOP list*, **or** a concrete SLA path to omoe PP ≤ SGL fp8 ×1.05. On the
current **bf16 board there is no such lever**: the only mass (61% GEMM) is unrecoverable without a
precision-board change, and the auto-fp8 shortcut is STOP on 8GB. **Nominated (honest, board-changing)
consumer:** a **declared prefill-fp8 board** (full body/prefill fp8 + fresh gate + dual scoreboard) — the
sole path to PP ≤ SGL fp8 ×1.05. Everything else is <5% and/or ANTI/STOP. Hence **verdict STOP** for the
bf16 board: the hypothesis "the PP gap is closable on the bf16 board via fusion/topology" is **falsified**;
it is a bitwidth/precision-board gap.

**What would reopen it:** (a) an approved prefill-fp8 precision board (then re-run this diff under fp8 with
`fp8_baseline_attr` set), or (b) a clean, unload-between-arms auto A/B on a box with >8GB (or a
memory-safe fp8 prefill path) proving ≥5% PP without the gen−12% / thrash penalty C0 measured.

## Correctness / environment

| check | result |
|---|---|
| `omoe.smoke` (with `OMOE_SGL_JIT_ROOT`) | **PASS** |
| `omoe.gate_qwen35 128` | **GATE PASS** — top-1 127/128 = 99.2% (bar 98%), "Paris" probe PASS |
| `omoe.gate_qwen35 128 --negative-control` | **CONTROL PASS** — convicts broken kernel 111/128 = 86.7% |
| omoe tip / SGLang | no engine, oracle, gate, or default-path edits |

## Artifacts (`runs/qwen35-2b-rtx5070-sglang-prefill-diff/`)

`smoke.txt`, `omoe_tip_4k.log`, `sglang_fp8_4k_try{1,2,3}.log`, `omoe_profile_prefill_4k.txt`,
`profile_prefill_4k.py` (prefill-only refresh of C0 `run_survey.py`), `gate128.log`, `gate_control.log`.

## Cost

~30 min GPU (omoe bench + SGL×3 + prefill profile + gate + control), well within the 2.5 h budget.

TASK-DONE sglang-prefill-diff
