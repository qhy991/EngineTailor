---
slug: pi05-omoe-orin-orchestration-trim
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: e2e_candidate_ms
metric_before: 351.97
metric_after: 346.76
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
recipe_outcomes: iterative-denoise-graph-replay=HELD;torch-compile-fusion-reopens-graph-replay-stop=NOT_APPLICABLE
summary: bit-identical build-once/reuse of the invariant per-call orchestration (prefix+A masks, RoPE, all_conds, compile-entry clones) reclaims +5.08 ms incremental (368.44->347.92 cumulative with adarms, +20.53 ms); gate PASS @8e-3, relerr 5.859e-3 unchanged
---

# RESULT — Pi05 omoe Orin: per-call orchestration trim (beat-PhyAI #3, clean-room)

**Verdict: ENABLE** — a faithful, **bit-identical** build-once/reuse cache of the
invariant per-call orchestration, wired env-gated **default-OFF**
(`ANE_PI05_ORCH_CACHE`). Measured **+5.08 ms** incremental reclaim on the #2
(adarms) stack; the adarms+orch stack reaches **+20.53 ms** cumulative. Gate
`omoe.gate_pi05` **PASS @ 8e-3**, relerr **5.859e-3 UNCHANGED** (adds zero drift).
Recommend the orchestrator flip the tip env `ANE_PI05_ORCH_CACHE=1` (mirroring
`ANE_PI05_ADARMS_TABLE=1`) — a strict, free, stacking improvement toward <332.8.

Environment note: per TASK §5 / `.task-contract.json`, all omoe/gate/bench runs
used **`.venv-gr00t`** (torch 2.11.0+cu130, sm_87); `python -m omoe.smoke` PASSes
there. The PhyAI reference benchmark ran under **`phyai/.venv`** (read-only, live
anchor). GPU lease `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`) honored throughout.

---

## (1) MEMORY — recipes + experience consulted

- **`iterative-denoise-graph-replay` (WIN)** — HELD. Its precondition "constants
  (KV, masks, positions, RoPE) are reusable across steps" is exactly the
  invariance I extend from *across-steps* to *across-calls*: the A-stage denoise
  cache (masks/positions/RoPE) and `all_conds` are reused across forward calls,
  not rebuilt. The persistent-graph KV/denoise-cache substrate this recipe built
  is what I cache into.
- **`torch-compile-fusion-reopens-graph-replay-stop` (WIN)** — NOT_APPLICABLE to
  the lever's axis: I do not re-test the fusion-vs-replay question. I *do* reuse
  its documented compile-entry mechanic ("torch.compile cannot consume
  inference-mode tensors → clone to normal") — the cache builds its tensors under
  `inference_mode(False)+no_grad()` so the compile entry consumes them **without**
  the per-call clone — but that is a mechanic I inherit, not the recipe's claim.
- **`adarms-modulation-table-precompute`** (the #2 stack this builds on) and
  memory `pi05-omoe-orin-phyai-stage-gemm-attr` (#1 attribution: the +18.4 ms
  per-call orchestration bucket, PhyAI ~0) framed the target. Nothing in
  EXPERIENCE marks orchestration-caching a loser.

## (2) EVIDENCE — where the orchestration time is

`scratch/profile_pi05_orch.py` (runs/.../profile_orch.log) isolates the invariant
per-call rebuild under the TIP env (`COMPILE=1 STAGES=LA CUSTOM_OPS=down GRAPH=1
ADARMS_TABLE=1`), full `forward_candidate` = **350.9 ms**, M=968, pad_true=650:

| component (sync'd-wall, isolated) | ms | invariant? |
|---|---|---|
| `embed_prefix` (V compute + pad/att glue) | 46.23 | no (V compute varies) |
| prefix mask+pos (`make_att_2d` + `where→bf16[1,1,968,968]`) | 0.49 | **yes** |
| compile-entry mask clones (ppm+pm4+ppos) | 0.13 | **yes** |
| `_denoise_cache` (A mask [1,1,50,1018] + RoPE) | 1.30 | **yes** |
| `refresh_denoise_cache` copy | 0.14 | **yes** |

Isolated ≈ **2 ms** of GPU work + the host-serialized launch of ~30 kernels; plus
`_all_conds` recomputed every call yet **dead under `ADARMS_TABLE=1`** (the
captured norms read the modulation table via `step_idx`; `all_conds` is only used
on the non-table branch). The isolated-component sum over-counts (each pays its
own sync, misses in-flight overlap) — the **true** reclaim is the full-candidate
**paired A/B**, below.

## (3) HYPOTHESIS (falsifiable)

For the fixed contract (B=1, 3 cam, dense M=968, 10 steps) the observation
layout + attention masks + RoPE tables + `all_conds` are **invariant across
calls** — pure functions of the padding pattern and frozen shapes, not the
pixels/tokens/noise. **Claim:** caching them once (keyed on an exact `torch.equal`
of the padding masks) and reusing — plus skipping the compile-entry clone (build
as NORMAL tensors) and the persistent-graph refresh copy after the first — is
**bit-identical** (cached==rebuilt max|Δ|=0, gate relerr stays 5.859e-3) and
reclaims host/GPU orchestration time on `forward_candidate`.

## (4) TRY — implementation (env-gated, default-OFF)

New `omoe/backends/pi05_orch_cache.py` (`Pi05OrchCache`, kill switch
`ANE_PI05_ORCH_CACHE`, default **OFF**), wired at three candidate seams:
- `model_pi05.py::forward_candidate` — reuse cached `prefix_mask_4d` /
  `prefix_position_ids` (NORMAL) instead of `make_att_2d_masks` +
  `_prepare_attention_masks_4d` per call.
- `model_pi05.py::_denoise_compile_forward` — skip the clone of already-NORMAL
  cached masks (`is_inference()` gate); content-varying inputs (embs, noise)
  still clone.
- `compile_pi05.py::Pi05Compiled.run` (tip path) and
  `model_pi05.py::_denoise_graph_forward` — reuse cached `denoise_cache` +
  `all_conds`; do the persistent-buffer refresh copy **once per graph**
  (keyed on `id(graph)`), skip it thereafter.

Faithfulness: cache tensors built by the **same** frozen helpers under
`inference_mode(False)+no_grad()`; keyed on an exact `torch.equal` of the padding
masks so a changed pattern/shape **rebuilds**. The default path
(`ANE_PI05_ORCH_CACHE=0`) runs the original rebuild verbatim (byte-identical). No
frozen oracle / `gate_pi05` / harness edit.

**Smoke** PASS before and after every edit.

### (0) Faithfulness unit check — `scratch/ab_pi05_orch_cache.py`
```
cached orchestration vs fresh per-call rebuild:  tensors=7 -> max|Δ| = 0.000e+00  BIT-IDENTICAL
```
(prefix mask, prefix positions, A mask, A positions, RoPE cos, RoPE sin, all_conds.)

### Same-session paired A/B (ONE model load, warmup 8, timed 40)

**(1) Incremental — TIP + `ADARMS_TABLE=1`, `ORCH_CACHE` 0 vs 1 (paired per-rep,
drift-cancelling; toggling ORCH does not change the compiled/graph structure so
the same warm objects serve both arms):**

| metric | A (orch=0) | B (orch=1) | reclaim |
|---|---|---|---|
| wall (ms) | 351.97 (min 334.68) | 346.76 (min 333.38) | **+5.08** (paired median), +5.21 (median-of-medians) |
| GPU-time / CUDA-event (ms) | 351.13 | 346.42 | **+4.59** (paired) |
| relerr vs oracle (bar 8e-3) | 5.859e-3 | 5.859e-3 | identical ⇒ faithful, **PASS** |

**(2) Cumulative stack — arm OFF (`ADARMS_TABLE=0 ORCH_CACHE=0`, pre-#2 baseline)
vs FULL (`=1 =1`), separate builds:**

| arm | wall (ms) | GPU (ms) | relerr |
|---|---|---|---|
| OFF (adarms+orch off) | 368.44 (min 358.89) | 368.45 | 5.859e-3 PASS |
| FULL (adarms+orch on) | 347.92 (min 325.08) | 347.85 | 5.859e-3 PASS |
| **cumulative gain** | **+20.53 ms (+5.6%)** | +20.60 | unchanged |

The cumulative +20.53 is internally corroborated: #2 adarms measured +15.4 ms
(367.3→351.9) and this lever adds +5.08 paired → ~+20.5 expected. It **meets the
win_bar's cumulative-stack ≥20 ms criterion**, but marginally (noise budget 20 ms)
and only by stacking on the already-merged #2 — so this lever is classified
**ENABLE** on its own robust +5.08 ms incremental (the pre-registered 5–12 ms
band), not a standalone WIN. The other win_bar OR-clause (tip < remeasured PhyAI
~332) is NOT met: FULL tip 347.92 > PhyAI.

## (5) GATE + guards

| run | env | result |
|---|---|---|
| **acceptance (arm B)** | TIP + `ADARMS_TABLE=1 ORCH_CACHE=1` | **GATE PASS** — [1] self-consist 0.0, [2] relerr **5.859e-3** @8e-3, [3] shape/finite OK |
| **default path** (exact `verify.sh` cmd) | none (`ORCH_CACHE=0` default) | **GATE PASS** — relerr 5.859e-3 (byte-identical default) |
| **negative control** | arm B + `--negative-control` | **CONTROL PASS** — gate convicts `skip_L` (broken path REJECTED) |

Guard: no oracle / `gate_pi05` / harness edit; all changes on candidate seams +
a new backend module. Default path (`ORCH_CACHE=0`) byte-identical. Diff: 2
candidate files (`model_pi05.py`, `compile_pi05.py`) + new
`backends/pi05_orch_cache.py`; frozen-function grep clean.

## PhyAI live anchor (remeasured same-box, `phyai/.venv`, fair dense M=968)

Remeasured (not the frozen 332.8): `engine.step`, flashinfer + cuda_graph,
lang_lens=200 → prefix M=968 (768 img + 200 lang). **PhyAI e2e median = 331.87 ms**
(mean 332.09, std 0.67, min 331.39 / max 332.96; warmup 3, timed 5, CUDA Event) —
confirms the frozen anchor. FULL omoe tip (adarms+orch) **347.92 ms** → gap
**+16.05 ms**. The beat-PhyAI stack has closed the fair gap from **+31.9 ms**
(fair-anchor 364.7 vs 332.8) to **+16.0 ms**: adarms banked ~15 ms, orch adds
~5 ms. Tip is still above PhyAI → the "tip < PhyAI" WIN clause is not met; the
residual is the diffuse memory-bound A-stage expert glue (recommended_next).

## (6) JUDGE

**ENABLE.** Faithful, bit-identical orchestration cache wired default-OFF;
measured **+5.08 ms** incremental (relerr unchanged 5.859e-3, gate PASS), lifting
the adarms+orch stack to **+20.53 ms** cumulative. Not a STOP (the cache is
faithful within 8e-3, reclaim > 2 ms). Not a standalone WIN (incremental below a
20 ms bar; tip 347.92 > PhyAI). Recommend **default-ON via tip env**
`ANE_PI05_ORCH_CACHE=1` — a strict, free, bit-identical improvement that stacks.

**recommended_next** (pre-registered): the remaining ~15 ms gap to <332.8 is the
diffuse memory-bound A-stage expert glue → `fused-A-expert-runner` (clean-room:
fuse activation×gate, fold gated-residual into a fused multiply-add, merge expert
QKV/MLP projections, padding-free paged attention over the small action-token
set — self-implemented) OR an A-stage quant cell (owner reopen). NOT
vision-static-graph / lean-lprefix-runner (refuted).

## Variants kept (VERDICT docstrings)

- `omoe/backends/pi05_orch_cache.py::Pi05OrchCache` — **VERDICT: ENABLE** (module
  docstring). Build-once/reuse invariant orchestration; bit-identical; env-gated
  default-OFF. The single implementation (no rejected sub-variants); kill switch
  `ANE_PI05_ORCH_CACHE=0` = rebuild-per-call.
- Harnesses: `scratch/profile_pi05_orch.py` (component evidence),
  `scratch/ab_pi05_orch_cache.py` (faithfulness + paired A/B + cumulative).

## recipe_outcomes

- `iterative-denoise-graph-replay` = **HELD** — extended reuse-of-invariant-
  constants from across-steps to across-calls (the A denoise cache / RoPE reuse).
- `torch-compile-fusion-reopens-graph-replay-stop` = **NOT_APPLICABLE** — the
  fusion/replay axis was not the lever; I reuse only its compile-entry
  inference→normal tensor mechanic to skip the per-call mask clone.

New recipe drafted: `recipes/per-call-orchestration-cache-fixed-contract.md`
(CONDITIONAL) + INDEX row.

TASK-DONE pi05-omoe-orin-orchestration-trim
