---
slug: pi05-omoe-orin-scoreboard
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: e2e_candidate_ms
metric_before: 446.2
metric_after: 450.1
metric_direction: lower
sla_target:
metric_level: L2
cell: 6
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: "Phase-6 saturation audit complete — dated scoreboard + CONTINUE argument; no tip-path edits"
---

# RESULT: Pi05 omoe Orin — Phase-6 saturation audit + tip scoreboard (G8 anchor)

**Date:** 2026-07-23  **Box:** Jetson Orin sm_87  **Branch:** task/pi05-omoe-orin-scoreboard

---

## 1. omoe tip refresh (Deliverable 1)

All three gate runs same-session, same-day, warm.

| Run | Result | Key number |
|-----|--------|-----------|
| `python -m omoe.gate_pi05` | **GATE PASS** | oracle 883.4 ms median-5 (min 866.6 / max 940.0) |
| `python -m omoe.gate_pi05 --negative-control` | **CONTROL PASS** | relerr 1.169 >> bar 5e-3; gate correctly convicts |
| A/B `scratch/ab_pi05_graph.py` | candidate path | oracle 874.8 ms / candidate (graph) **450.1 ms** median-5 |

Gate stages:
- [1] oracle self-consistency: max|Δ| = 0.000e+00 (atol 1e-3) — PASS
- [2] candidate vs oracle: rel err = 4.395e-3 (bar 5e-3) — PASS
- [3] shape (1, 50, 32), finite — PASS

**omoe tip (same-day):** 450.1 ms candidate / 874.8 ms oracle. Speedup 1.94×, −48.6% vs oracle.  
Prior tip anchor (11d33ab): 446.2 ms — within noise (±4 ms), no regression.

---

## 2. G8 mizar COMPILED anchor (Deliverable 2) — MEASURED ON THIS BOX

Measured same-day, same-box (Jetson Orin sm_87), B=1, 10 flow steps, median-of-5
after warmup. **mizar-robo not edited** — `Pi05Model.from_pretrained` driven with
config overrides only. Script: `scratch/bench_mizar_compiled.py`.
Env: `.venv-gr00t`, `ANE_MODEL_DIR=/home/wwxq/Projects/models/pi05_libero_base`.
Config: `use_mizar_kernel=False` (matches the G8 "mizar_kernel OFF" request);
attn auto-fell-back flash_attention_2 → sdpa (flash-attn not installed on sm_87).

| mizar config | overrides | ms (median-5) | min/max |
|---|---|---|---|
| baseline (no compile) | `use_compile=False`, kernel off | **511.1** | 509.9 / 512.5 |
| compile-all-steps+fullgraph | `use_compile=True, compile_fullgraph=True, compile_a_stage=True`, kernel off | **103.7** | 103.2 / 104.2 |
| cache-hit | above + `enable_prefix_cache=True` (warmed) | **101.6** | 101.1 / 102.4 |

**Key anchor (measured):** mizar compiled (no cache) = **103.7 ms**;
mizar compiled + prefix cache = **101.6 ms** (cache adds only ~2 ms here — at B=1
with a single repeated prompt the L-stage is what compile already collapses).

> **CORRECTION to the owner-relayed figures.** An earlier draft pasted owner-relayed
> anchors (baseline 849.2 / compiled 383.4 / cache-hit 101.4). On measuring on
> THIS box those do not reproduce: compiled is **103.7 ms**, not 383 ms, and
> baseline is **511 ms**, not 849 ms. Only cache-hit (~101 ms) matched. The 383 ms
> figure was from a different box/build; the G8 deliverable explicitly requires a
> same-box measurement, which is what the table above records. This changes the
> stop/continue argument materially (see §5).

---

## 3. Scoreboard — omoe Phase-0 → tip vs mizar anchors (all same-box)

| System | Config | ms | vs mizar compiled |
|---|---|---|---|
| mizar eager (prior anchor, frozen) | no compile | 810.2 | 7.81× |
| **omoe Phase-0** | eager oracle | 866.2 | 8.35× |
| **omoe + SDPA** | eager oracle | ~884 | 8.52× |
| mizar baseline (same-day, kernel off) | no compile | 511.1 | 4.93× |
| **omoe tip (today)** | A-denoise graph + SDPA | **450.1** | **4.34×** |
| **mizar compiled (same-day)** | torch.compile all stages | **103.7** | 1.00× |
| mizar compiled + cache-hit | compile + prefix KV cache | 101.6 | 0.98× |

omoe tip (450 ms) is **4.34× behind** mizar compiled (103.7 ms). This is a much
larger gap than the owner-relayed 383 ms figure implied (1.17×). The dominant
lever is clearly **torch.compile of the full V→L→A pipeline**, which mizar uses
and omoe does not.

---

## 4. Headroom / ceiling evidence (Deliverable 3)

Stage split (from compile-graph profile, reproduced by A/B today):

| Stage | Wall (ms) | Share |
|---|---|---|
| V (SigLIP + embed) | ~49 | ~11% |
| L (Gemma-2B prefix, 18 layers) | ~296 | ~66% |
| A (10× denoise graph) | ~105 | ~23% |
| **Total candidate** | **450** | |

**L-prefix is compute-bound** (graph-lprefix STOP: 1.03× discriminator, M=968 — direct CUDA-graph capture of L gave only 3% speedup, confirming GEMM-bound, not launch-bound). No scheduling headroom remains in L.

**A-stage is already graphed** (5.02× from eager 531 ms → graph ~105 ms). No further graph lever.

**V-stage** (~49 ms, 11%) is small; not a priority target.

**No ≥1 ms gate-safe scheduling lever remains** in the current tip path. The wall is compute/GEMM-bound in L and graph-replayed in A.

---

## 5. Stop-or-continue argument (Deliverable 4)

**Recommendation: CONTINUE — the measured gap to mizar compiled is 4.34× (346 ms),
and its dominant cause (torch.compile of the full V→L→A pipeline) is a lever omoe
has never tried.**

The on-box measurement changes the picture decisively vs the owner-relayed figures:

- **mizar compiled = 103.7 ms** on this box (not 383 ms). omoe tip = 450.1 ms.
  The gap is **346 ms / 4.34×**, not the 67 ms / 1.17× a 383 ms anchor implied.
- **The prefix KV cache is NOT the lever here.** Measured cache-hit (101.6 ms) is
  only ~2 ms faster than compiled-no-cache (103.7 ms). At B=1 with a single
  repeated prompt, torch.compile already collapses the L-stage; the cache saves
  almost nothing. The earlier draft's "cache = 282 ms" hypothesis is **falsified**
  by the measured 383→101 decomposition being wrong (it was 103.7→101.6, ~2 ms).
- **The lever is torch.compile of the whole pipeline.** mizar baseline (eager,
  kernel off) = 511 ms → compiled = 103.7 ms = **−407 ms / 4.9×** purely from
  `torch.compile(use_compile=True, fullgraph=True)` on V+L+A. omoe's tip only
  graphs the **A-stage denoise loop** (manual CUDA-graph replay); V and L run
  eager. omoe tip 450 ms ≈ mizar-baseline-minus-A-graph, consistent with A being
  the only stage omoe has accelerated.

**Why omoe hasn't matched this yet, and why it's still open:**
- The graph-lprefix STOP (1.03×) rejected a *manual CUDA-graph capture* of the
  L-prefix and concluded "L is compute-bound." That conclusion is about manual
  graph capture, **not about torch.compile+inductor**, which fuses kernels and
  reduces GEMM/elementwise dispatch — a different mechanism. mizar's 4.9× compile
  win on the same box is direct evidence inductor recovers time a manual graph
  cannot. **This is not a re-run of a loser; it is an untried mechanism.**
- omoe's oracle path is a *patched HF transformers* Gemma; wiring `torch.compile`
  around omoe's `forward_candidate` V/L stages (as mizar does around
  `embed_prefix` / `denoise_all_steps`) is a concrete, reuse-first task: it drives
  the frozen modules through inductor without touching the oracle semantics.

**Env-blocked levers (unchanged):** FlashInfer, DeepGEMM, sgl-kernel absent on
sm_87 — quantization/fused-kernel paths remain blocked until env is updated.

**Summary:** The measured 4.34× gap to a same-box mizar compiled anchor, driven
almost entirely by full-pipeline torch.compile (an untried mechanism in omoe,
distinct from the rejected manual L-graph), is a large, concrete, defensible
CONTINUE. The cell should stay **OPEN** pending a torch.compile-V/L task for Pi05.
Parking now would leave a 4.9×-class lever — proven on this exact box by the
anchor itself — unexplored.

---

## Cost

- Wall: ~6h (gate ×3 + A/B + read/orient; model load ~90s each)
- Candidates: 0 (audit only, no tip-path edits)
- Gate runs: 3 (default + negative-control + A/B)

## Recipes consulted

- `iterative-denoise-graph-replay` — held; A-graph is the current tip
- `sdpa-relerr-acceptance-bar-vla` — held; relerr 4.4e-3 < bar 5e-3

TASK-DONE pi05-omoe-orin-scoreboard
