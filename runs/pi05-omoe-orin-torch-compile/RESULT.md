---
slug: pi05-omoe-orin-torch-compile
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_candidate_ms
metric_before: 450.1
metric_after: 414.4
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: torch.compile/inductor FUSION of the L-prefix (compile over EAGER attn) + bit-identical manual A-graph over sdpa — same-session paired 450.8 -> 414.4 ms (-8.1%), candidate-vs-oracle relerr 3.906e-3 < 5e-3 (below the tip's own 4.395e-3). Default-ON, kill switch ANE_PI05_COMPILE=0. compiled-A (384 ms) wired but default-OFF (razor 7.8e-3 > bar).
---

# RESULT — Pi05 omoe Orin: torch.compile / inductor over the L-prefix (close the gap)

**Slug:** `pi05-omoe-orin-torch-compile` · **Hardware:** 1× Jetson Orin (sm_87),
`--gpu 0` · **Model:** π₀.₅ (`pi05_libero_base`), bf16 · **Workload:** B=1 libero
obs, 10 flow-matching steps · **Acceptance authority:** `omoe.gate_pi05` (bar 5e-3).
**Worker:** `claude-opus-4-8[1m]`, 2026-07-24, env `.venv-gr00t`, torch 2.11.0+cu130.

## TL;DR

The `graph-lprefix` STOP concluded the L-prefix (Gemma-2B, M=968, ~66% of wall) is
**compute-bound** — a manual CUDA-graph replay of it recovered only **1.03×**. That
tested the *wrong axis* for `torch.compile`: graph replay recovers launch overhead;
**inductor fusion** cuts the compute/memory traffic (norm/activation/residual/RoPE
merged into fewer kernels). On this box inductor fires cleanly (130–147 fused
triton kernels, **0 graph breaks**) and the L-prefix drops **277 → 243/237 ms
(12–15%)** — the sanctioned reopen of the STOP.

The lever is razor-limited, and the fix is the attention backend: compiled-L over
**sdpa** stacks fusion drift onto sdpa's 4.4e-3 base → **5.9e-3 > the 5e-3 bar**;
compiled-L over **EAGER** attention (oracle math, no reorder base) carries only
fusion drift → **3.9e-3 < bar** (and eager is even faster than sdpa under compile
here). Keep the A denoise on its **bit-identical manual graph** (adds 0 drift, sdpa
for speed). Net **default-ON WIN**:

| path | e2e (paired median-5) | Δ vs tip | relerr | gate |
|---|---|---|---|---|
| tip (SDPA-L eager + manual A-graph) | **450.8 ms** | — | 4.395e-3 | PASS |
| **WIN: compiled-L(eager) + A-graph(sdpa)** | **414.4 ms** | **−36.4 / −8.1%** | **3.906e-3** | **PASS** |
| compiled-L(sdpa) + A-graph | 419.2 | −31 | 5.859e-3 | OVER |
| compiled-L+A (eager-L/sdpa-A) | 384.4 | −65.6 / −14.6% | 7.812e-3 | OVER (default-OFF) |

Win bar (≥5% **or** ≥20 ms) **MET** (8.1% and 36.4 ms). Gap to the owner's
comparable G8 anchor (mizar compiled `test_perf_configs --quick` ~**383.4 ms**)
narrows **1.17× → 1.08×**. Not claiming parity with the ~101–103 ms cache-hit
regime (prefix-reuse, a different lever — owner note 2026-07-24).

## 1. MEMORY (recipes / experience consulted)

- **`iterative-denoise-graph-replay` (WIN, this campaign)** — the A-stage manual
  graph is the tip. Reused **verbatim** here as the razor-safe A path (bit-identical,
  relerr 0) — no re-implementation.
- **`graph-lprefix` STOP (2026-07-23)** — "L is compute/GEMM-bound, 1.03× replay."
  Its **pre-registered reopen (a)**: "the lever that unblocks it is making the GEMMs
  cheaper, which shifts launch:compute." Inductor **fusion** is exactly that (cuts
  compute, not launch) — the scoreboard CONTINUE also named it. **Not a re-run of a
  loser: an untried mechanism.** Held: replay-launch STOP does not bind compile-fusion.
- **`sdpa-relerr-acceptance-bar-vla` (WIN)** — bar is 5e-3; tip sits at 4.395e-3
  (0.6e-3 margin). Directly predicted the razor risk that decided eager-vs-sdpa here.
- **EXPERIENCE 2026-07-11 qwen3 torch.compile REJECTED** (ANTI, bit-exact bar) —
  "compile keeps fp32 intermediates → pointwise loses per-op bf16 rounding." Its
  precondition **flipped**: the Pi05 gate is 5e-3 relerr, not bit-exact top-1, so the
  fusion-drift class the qwen3 bar rejected is acceptable here **iff** kept off sdpa's
  base (measured: 3.9e-3).
- **mizar compile shape** (read-only, not imported): compiles `embed_prefix` /
  `denoise_all_steps`, reduce-overhead + fullgraph; flags `_KVBuffer.copy_` breaks
  Dynamo cudagraphs. Reproduced exactly (see §4).

## 2. EVIDENCE (inductor fires; fusion cuts compute) — `scratch/probe_pi05_compile.py`

CUPTI GPU-busy is blocked on Orin, so I measured stage wall directly (median-5,
`no_grad`, normal tensors). **Inductor-fired proof (floor 1.8):**
`torch._inductor.metrics.generated_kernel_count` = **130–147**, dynamo
`graph_break` = **0** — not a silent eager fallback. ("Not enough SMs to use
max_autotune_gemm mode" is inductor *running*, declining GEMM autotuning.)

| stage | variant | ms (median-5) | inductor | note |
|---|---|---|---|---|
| L-prefix | eager-sdpa (tip) | 277.1 | — | |
| L-prefix | eager-eager (oracle math) | 294.3 | — | |
| L-prefix | **compiled default sdpa** | **243.4** | k=130, breaks=0 | −34 ms / −12% |
| L-prefix | compiled reduce-overhead sdpa | 243.9 | k=130 | ≡ default (cudagraph skipped: KV `.copy_` mutated input) |
| L-prefix | **compiled default eager** | **236.6** | k=147, breaks=0 | −41 ms / −15%, faster than sdpa |
| A denoise | manual-graph sdpa (tip) | 126.0 | — | bit-identical replay, relerr 4.39e-3 |
| A denoise | compiled RO sdpa | 97.7 | k=133 | −28 ms but relerr 7.81e-3 |
| A denoise | compiled default sdpa (no cudagraph) | 181.8 | k=133 | slower — A needs cudagraphs |
| A denoise | compiled RO eager | 115.2 | k=145 | relerr 7.81e-3 |

The L-prefix 12–15% fusion cut on a stage a graph gave 1.03× **is** the reopen: the
two mechanisms are orthogonal (replay = launch, fuse = compute). The A-stage needs
cudagraphs to beat its manual graph (default mode 181.8 > 126), and every compiled-A
variant breaches the razor (7.81e-3) regardless of attention → the A fusion drift,
not the attn backend, is what breaches.

## 3. HYPOTHESIS (falsifiable)

*Claim:* driving the frozen L-prefix through `torch.compile` fuses its non-GEMM work
and cuts ≥5% / ≥20 ms e2e, gate-safe (relerr ≤ 5e-3), where the manual L-graph could
not — **provided** the attention backend keeps the stacked drift under the razor.
*Falsifier (pre-registered TASK §3.1/§4):* inductor silently eager-falls-back (k=0) →
STOP; or every fast combo exceeds 5e-3 with none passing → env-gate OFF + escalate.

## 4. TRY / RESULTS — same-session paired A/B (`scratch/ab_pi05_compile{,_win}.py`)

Multi-combo sweep (one load; oracle drift +6.8 ms bracketed) then a drift-tight
back-to-back paired median-5 for the winner:

| combo | e2e ms | relerr | verdict |
|---|---|---|---|
| tip (graph-A + sdpa-L) | 450.8 | 4.395e-3 | baseline (PASS) |
| **compiled-L(eager) + graph-A(sdpa)** | **414.4** | **3.906e-3** | **WIN (default-ON)** |
| compiled-L(eager) + graph-A(eager) | 431.9 | 3.906e-3 | gate-safe, −18 ms < bar (eager A-graph slower) |
| compiled-L(sdpa) + graph-A | 419.2 | 5.859e-3 | razor-OVER |
| compiled-L+A (sdpa) | 390.9 | 7.812e-3 | razor-OVER |
| compiled-L+A (eager-L/sdpa-A) | 384.4 | 7.812e-3 | razor-OVER (wired, default-OFF) |

The winner is **compiled-L over eager attention + the manual A-graph over sdpa** —
the eager-L removes sdpa's 4.4e-3 base (leaving only 3.9e-3 fusion drift, *below the
tip's own margin*), and decoupling A→sdpa buys the fast bit-identical graph (126 vs
eager-graph's ~145 ms) with **no** relerr cost (the max deviation is dominated by L).

**Mechanics that decided the implementation:**
- `torch.compile` raises *"Inference tensors cannot be saved for backward"* on the
  HF stack under `torch.inference_mode()`. The compile path re-enters
  `inference_mode(False)` + `no_grad()` and clones inputs to normal tensors; the
  persistent KV / denoise-cache are allocated as normal tensors.
- reduce-overhead **cannot** cudagraph the L-prefix (shared-`_KVBuffer.copy_` =
  mutated input → "skipping cudagraphs"), so default ≡ reduce-overhead (fusion only).
- Compile the **single** `denoise_step`, not a 10× `denoise_all_steps` — the unrolled
  180-layer graph hung inductor lowering.

## 5. Gate — the acceptance authority (3 runs, same session)

All `python -m omoe.gate_pi05`, same box/session, `runs/.../gates.log`:

| run | command | result | detail |
|---|---|---|---|
| **default (compile-ON, WIN path)** | `python -m omoe.gate_pi05` | **GATE PASS** | [1] self-consist 0.000e+00 · [2] candidate-vs-oracle **3.906e-3** ≤ 5e-3 · [3] shape (1,50,32)/finite · oracle 874.5 ms |
| kill switch (→ tip) | `ANE_PI05_COMPILE=0 python -m omoe.gate_pi05` | **GATE PASS** | [2] candidate-vs-oracle **4.395e-3** (the SDPA+A-graph tip; ≠ default's 3.906e-3 ⇒ compile path genuinely taken by default) · oracle 885.9 ms |
| negative control | `python -m omoe.gate_pi05 --negative-control` | **CONTROL PASS** | broken `skip_L` relerr **1.169 ≫ 5e-3** → correctly REJECTED (gate convicts through the eager reference body) |

Default (3.906e-3) and kill-switch (4.395e-3) differ ⇒ the default path is the
compile path, and `ANE_PI05_COMPILE=0` restores the tip. Import sweep: only the
pre-existing `serve_openai`/uvicorn env-limit skipped (baseline-identical).

## 6. JUDGE — WIN (default-ON), compiled-A parked default-OFF

Default-ON: `ANE_PI05_COMPILE=1` (default), `STAGES=L`, compile-path attention
`L=eager / A=sdpa`. Clears the win bar (−8.1% / −36.4 ms), gate PASS at 3.9e-3
(safer razor margin than the tip). Kill switch `ANE_PI05_COMPILE=0` → the 450 ms
SDPA + A-graph tip; any compile/capture failure falls back cleanly; negative-control
/ CPU take the eager reference body so the gate still convicts.

**compiled-A (STAGES=LA): STOP-as-default, kept wired (default-OFF).** It reaches
**384.4 ms (−14.6%)** but its fusion drift is **7.812e-3 > the owner-set 5e-3 bar**,
independent of attention backend. Per TASK §4 this is an **owner bar-relaxation call,
not a worker edit** — I did not touch `omoe.gate_pi05`. Reopen: if the owner relaxes
the VLA bar to ≥8e-3 (or a faithful-fusion A path lands under 5e-3), flip
`ANE_PI05_COMPILE_STAGES=LA` for another ~30 ms.

## 6b. Variants kept (VERDICT docstrings, env-gated)

- `omoe/compile_pi05.py::Pi05Compiled` — **WIN**, default-ON `STAGES=L`. Header VERDICT.
- compiled-A path (`STAGES=LA`) — **STOP/default-OFF** (razor 7.81e-3), wired + documented.
- `ANE_PI05_COMPILE=0` kill switch → prior tip, unchanged.
- `scratch/probe_pi05_compile.py`, `scratch/ab_pi05_compile{,_win}.py` — measurement harnesses.

## 7. Guardrails / non-negotiables

- Oracle `Pi0Network.forward` and every frozen helper (`embed_prefix`,
  `run_language_model_prefix`, `run_action_expert_forward`, `denoise_step`, …)
  **byte-identical** — edits are additive (`forward_candidate` compile branch +
  new `_denoise_compile_forward` + new `omoe/compile_pi05.py`); all imports local,
  no `__init__` / module-data change (guard `_review_required_diffs`-safe).
- `omoe.gate_pi05` **untouched** (bar 5e-3 is owner-set).
- **No `pip install` / no site-packages edits** — torch-native inductor only
  (`scripts/probe_vendor_env.py --require` PASS, torch-only path;
  flashinfer/deep_gemm/sgl_kernel absent but irrelevant to compile).
- mizar-robo read for compile-shape reference only; never imported at runtime.
- Smoke: PASS modulo the pre-existing `serve_openai`/uvicorn env-limit import
  (unchanged from baseline; `compile_pi05` imports clean).

## 8. Cost

- Wall: within budget (`.task-started` 2026-07-24T01:36:14Z). Candidates: compiled-L
  (WIN) + compiled-A (STOP/OFF) = 2 built. Model loads ~90s each.
- Gate runs: 3 (default / kill-switch / negative-control) + 1 evidence probe + 2 A/B.
- Vendor env: torch-native compile; no new deps.

## 9. Anchors

| system | ms | note |
|---|---|---|
| omoe tip (SDPA + A-graph) | 450.1 | prior |
| **omoe compiled-L WIN** | **414.4** | this task, default-ON |
| omoe compiled-L+A (parked) | 384.4 | razor-OVER, default-OFF |
| mizar compiled (owner G8, `test_perf_configs --quick`) | ~383.4 | comparable cold anchor; gap now 1.08× |
| mizar cache-hit (prefix reuse) | ~101–103 | different regime; NOT claimed |

TASK-DONE pi05-omoe-orin-torch-compile
