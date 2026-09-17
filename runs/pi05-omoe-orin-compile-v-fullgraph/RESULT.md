---
slug: pi05-omoe-orin-compile-v-fullgraph
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: e2e_infer_ms
metric_before: 384.7
metric_after: 376.6
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: "Compile-V + fullgraph-L/A, the two owner-ranked untried levers past cold-compile parity. Both wired env-gated + gate-safe (relerr unchanged 7.812e-3 @ bar 8e-3) but BELOW the win bar, so the tip default stays STAGES=LA. Best gate-safe lever: STAGES=VLA + VMODE=reduce-overhead = 384.7->376.6 ms (+8.5 ms / 2.2%, MISS >=5%/>=20 ms). fullgraph=True COMPILES on L/A/both (sm_87) but is a pure latency no-op (the LA compile already ran break-free). V compile recovers only ~8 of embed_prefix's 46 ms; the rest is SigLIP GEMM compute -> residual is compute-bound, no >=5% gate-safe lever left. Feeds the Phase-1 STOP proposal."
---

# RESULT — Pi05 omoe Orin: compile the V stage + fullgraph L/A (past parity)

**Task:** `pi05-omoe-orin-compile-v-fullgraph` (cell 10, backlog `P1-COMPILE-V`).
Worker `claude-opus-4-8[1m]`, 2026-07-24, 1× Jetson Orin (sm_87), venv-gr00t,
torch 2.11.0+cu130 (cuda 13.0). **Verdict: ENABLE** — both owner-ranked untried
levers (compile-V, fullgraph L/A) are wired behind env gates and gate-safe, but
neither clears the WIN bar, so the shipping default is **unchanged** (STAGES=LA,
384.7 ms, gate PASS). Kill switches retained.

## TL;DR

The 383.9 ms tip (`STAGES=LA`: inductor-compiled L-prefix + compiled A-step,
split attn) sits at cold-compile parity with the mizar anchor and leaves exactly
two eager/untuned surfaces the owner flagged: the **V stage** (`embed_prefix` =
SigLIP-400M vision + Gemma language embed, the last eager stage) and the fact
that L/A compile **without** `fullgraph=True`. This task attacked both.

- **Lever 1 — compile V.** `embed_prefix` is **45.95 ms** eager (~12% of the tip).
  Inductor-compiling it (new `STAGES=VLA`) recovers only **~7–9 ms**:
  `VMODE=default` → **+6.6 ms (1.7%)**, `VMODE=reduce-overhead` (cudagraphs) →
  **+8.5 ms (2.2%)**, the best of the two and gate-clean. Both **MISS** the
  ≥5% / ≥20 ms win bar: the SigLIP forward is largely GEMM compute, not fusible
  launch/pointwise overhead, so only ~1/6 of its wall is recoverable.
- **Lever 2 — fullgraph=True on L/A.** Surprising result: `fullgraph=True`
  **COMPILES cleanly** on L, on A, and on both on sm_87 (no HF control-flow
  break). But it is a **pure latency no-op** (Δ ≤ ±0.2 ms = noise) — because the
  existing `STAGES=LA` compile *already* traces with **0 graph breaks**
  (confirmed by the earlier torch-compile campaign: `generated_kernel_count`
  130–147, 0 breaks). Forcing "no breaks" when there are none buys nothing.
- **relerr is identical (7.812e-3) across every combo** — the candidate-vs-oracle
  max-error is entirely the A-stage inductor fusion; neither V-compile nor
  fullgraph adds a single ULP of drift. So the razor headroom to 8e-3 is
  untouched (the V-compile levers do **not** risk the bar).
- **Lever 3 — residual.** After compile-V the wall is ~377 ms of SigLIP + Gemma
  GEMM compute. No ≥5% gate-safe lever remains without touching bitwidth/oracle.
  This **feeds the Phase-1 STOP proposal** (cell 10 is at the compute floor for
  the levers in scope).

Per TASK §2 ("default-ON only if it clears the bar + WIN"), the default path is
**not** changed. V + fullgraph ship env-gated (default-OFF), gate-safe, as a
durable substrate: `STAGES=VLA VMODE=reduce-overhead` is a certified −8.5 ms
option, and the fullgraph flags give an enforce-no-breaks knob.

## 1. Memory (recipes + EXPERIENCE consulted)

- `memory/pi05-omoe-orin-torch-compile-win` — the tip is `STAGES=LA`, bar 8e-3,
  ~384 ms; relerr razor is per-stage and STACKS; compile fails under
  `inference_mode` → run under `inference_mode(False)+no_grad` with cloned normal
  tensors; inductor fires on sm_87 with **0 graph breaks**; mizar cold anchor 385
  ms ⇒ omoe ≈ parity. `graph-lprefix` STOP (compute-bound) — do NOT rerun; 101 ms
  = identical-obs reuse regime — out of scope.
- `recipes/torch-compile-fusion-reopens-graph-replay-stop` — inductor FUSION (not
  graph replay) is the compute lever; compile over EAGER attn dodges the sdpa
  razor base. Confirms the mechanism this task extends to V.
- `EXPERIENCE.md` — no prior V-stage-compile or fullgraph experiment for pi05
  (grep `embed_prefix`/`siglip`/`fullgraph`/`vision` empty) ⇒ genuinely untried,
  as TASK states. Not re-running a loser.

## 2. Evidence / bottleneck (`runs/.../ab_matrix.log`, Part A/B)

Isolated stage wall (median-10, B=1 libero, bf16, one load):

```
V embed_prefix (eager)   45.95 ms   median-10 (min 45.82 / max 46.18)
```

`embed_prefix` = `torch.cat` of 3 image views → `paligemma.embed_image` (SigLIP
vision transformer, 3×256 tokens) → `embed_language_tokens` (200 tokens) → cat.
The SigLIP forward dominates; it is a stack of attention + MLP GEMMs, not a
launch-bound pointwise chain. That predicts a *small* compile payoff (fuse the
norms/GELU epilogues around GEMMs already at cuBLAS efficiency) — confirmed below.

fullgraph compile probe (Part B) — force `fullgraph=True`, trigger a compile:

```
fullgraph L    : COMPILES ✓   (out (1, 50, 32))
fullgraph A    : COMPILES ✓   (out (1, 50, 32))
fullgraph both : COMPILES ✓   (out (1, 50, 32))
```

## 3. Hypothesis (falsifiable)

1. **Compile-V:** if `embed_prefix`'s 46 ms is launch/pointwise-bound, inductor
   fusion cuts ≥20 ms e2e (clears the bar). **FALSIFIED** — only ~8 ms; SigLIP is
   GEMM-bound.
2. **fullgraph:** if the `STAGES=LA` compile leaves residual graph breaks,
   `fullgraph=True` removes them and shaves ≥1 ms. **FALSIFIED** — 0 breaks
   already; Δ = noise. (Also disproves the sub-hypothesis that fullgraph would
   *raise* on the HF stack: it compiles.)

## 4. Try — the changes (env-gated, oracle frozen, kill switches intact)

Two files, +95/−14 lines, **oracle `forward` untouched** (only `forward_candidate`
+ new helpers + `compile_pi05` env parsing):

- `omoe/compile_pi05.py`:
  - `compile_stages()` now accepts **"V"** (`{"V","L","A"}`); default still "LA".
  - new `compile_fullgraph()` → `(fg_L, fg_A)` from `ANE_PI05_FULLGRAPH_L/_A`
    (default `False`).
  - `Pi05Compiled` threads `fg_l`/`fg_a` into `torch.compile(..., fullgraph=…)`
    for the L-prefix and the denoise step.
- `omoe/model_pi05.py`:
  - `forward_candidate` routes the V embed through new `_embed_prefix_candidate`
    (compiled iff `"V" in STAGES` and compile live; else eager oracle helper).
  - `_embed_prefix_compiled` compiles `embed_prefix` under
    `inference_mode(False)+no_grad` with cloned normal tensors (same dance as
    `_denoise_compile_forward`), `fullgraph=False` (Python att-mask glue),
    `VMODE` from `ANE_PI05_COMPILE_VMODE` (default "default").
  - `_denoise_compile_forward` passes `fg_l/fg_a` and folds them into the compile
    signature so a mode change rebuilds cleanly.

Every variant carries a `VERDICT`/docstring; negative-control & CPU still take
the eager reference body (`v_active`/`use_compile` require `break_stage is None`).

## 5. Paired same-session A/B (win metric) — `runs/.../ab_matrix.log` Part C

Interleaved tip(`STAGES=LA`) vs candidate, median-5, drift-cancelled, relerr vs
the eager oracle (gate stage-2 quantity), bar 8e-3:

| candidate | tip LA | candidate | Δ | % | win bar | relerr | class |
|---|---|---|---|---|---|---|---|
| V1  VLA, V=default          | 384.4 | 377.8 | +6.6 | +1.7% | MISS | 7.812e-3 PASS | gate-safe <bar |
| **V2  VLA, V=reduce-overhead** | 385.1 | **376.6** | **+8.5** | **+2.2%** | MISS | 7.812e-3 PASS | gate-safe <bar (best) |
| F1  LA, fullgraph_L          | 385.1 | 384.9 | +0.2 | +0.1% | MISS | 7.812e-3 PASS | no-op |
| F2  LA, fullgraph_A          | 384.8 | 384.7 | +0.1 | +0.0% | MISS | 7.812e-3 PASS | no-op |
| F3  LA, fullgraph_L+A        | 384.7 | 385.0 | −0.2 | −0.1% | MISS | 7.812e-3 PASS | no-op |

Win bar = ≥5% (~19 ms) or ≥20 ms vs 383.9. **None met.** Best is V2 at +8.5 ms
(2.2%), above the 5 ms/2% noise floor but far under the bar.

## 6. Guardrails — gate battery (acceptance authority) — `runs/.../gate_*.log`

Four fresh loads. The gate times the **oracle** (878 ms — a known harness caveat;
the candidate tip ~384/376 ms comes only from the Part-C A/B), and convicts on
candidate-vs-oracle relerr at bar 8e-3.

| gate run | env | stage-2 relerr | result |
|---|---|---|---|
| **default** (tip) | `STAGES=LA` (default) | 7.812e-3 ≤ 8e-3 | **GATE PASS** |
| **kill switch** | `ANE_PI05_COMPILE=0` (SDPA + manual A-graph) | 4.395e-3 ≤ 8e-3 | **GATE PASS** |
| **negative control** | `--negative-control` (skip_L) | 1.169e+00 ≫ 8e-3 | **CONTROL PASS** (convicts) |
| **ENABLE path** | `STAGES=VLA VMODE=reduce-overhead` | 7.812e-3 ≤ 8e-3 | **GATE PASS** |

All non-negative gates: self-consistency `max|Δ| = 0.000e+00`, shape `(1,50,32)`,
finite=True. The ENABLE V-compile path is gate-clean (relerr byte-identical to the
tip 7.812e-3) and the tip default + kill switch both hold — **no regression**.

## 7. Judge

- **WIN?** No — best lever +8.5 ms / 2.2% ≪ ≥5%/≥20 ms bar.
- **STOP?** Not for the levers themselves (they compile + are gate-safe), but the
  *hypotheses are falsified* and the **residual is compute-bound**: after
  compile-V the ~377 ms wall is SigLIP + Gemma GEMM, with no ≥5% gate-safe lever
  left in scope (bitwidth/oracle are out of bounds). This is the evidence the
  Phase-1 STOP proposal needs.
- **ENABLE (chosen).** Both levers are durable substrate: `STAGES=VLA
  VMODE=reduce-overhead` is a certified gate-safe −8.5 ms option (available to
  compose with any future L/A win), and `ANE_PI05_FULLGRAPH_L/_A` give an
  enforce-no-breaks guarantee knob. Merged **default-OFF** (tip stays STAGES=LA)
  because TASK §2 forbids a default flip below the WIN bar. `strategic_merge:
  true`.
- **Reopen conditions:** (a) a future L or A win that shrinks the GEMM wall so V's
  ~8 ms recovery crosses ≥5% of the *new* tip; (b) an fp8/lower-bitwidth SigLIP
  path (out of this cell's scope) that makes V's compute fusible for a real cut;
  (c) owner reopening bitwidth on the V stage.

## 8. Environment / vendor

- venv-gr00t, torch 2.11.0+cu130, Orin sm_87 (kernels JIT/fallback; inductor
  fires — `Not enough SMs to use max_autotune_gemm` is an autotune downgrade, not
  a failure). `runs/.../vendor-env.md`: flashinfer/deep_gemm/sgl_kernel absent
  (expected on Orin); levers here are **torch-native inductor**, no vendor deepen.
- No `pip install`, no site-packages edits, no mizar edits, oracle/gate untouched.

## 9. Artifacts (`runs/pi05-omoe-orin-compile-v-fullgraph/`)

- `vendor-env.md` — Phase-0 probe (exit 0, torch-only path clear).
- `baseline_ab.log` — tip reproduction (STAGES=LA 384.9 ms, relerr 7.812e-3).
- `ab_matrix.log` — Part A (V wall), Part B (fullgraph probe), Part C (the A/B).
- `gate_default.log`, `gate_killswitch.log`, `gate_negctrl.log`,
  `gate_vla_enable.log` — the gate battery.
- `scratch/ab_pi05_compile_v_fullgraph.py` — the one-load measurement harness.

TASK-DONE pi05-omoe-orin-compile-v-fullgraph
