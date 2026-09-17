---
slug: pi05-omoe-orin-flashinfer-attn
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: e2e_candidate_ms
metric_before: 365.21
metric_after: 365.21
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: FlashInfer landed on sm_87 (hd256 supported) + wired env-gated default-OFF, gate PASS; attn kernel is 1.497x vs SDPA but e2e -56.7ms because it forces eager-L (opaque to compile) — the +31.9ms residual is graph-coverage, not a swappable kernel.
---

# RESULT — pi05-omoe-orin-flashinfer-attn (FlashInfer sm_87 land + paged-attn probe)

**Verdict: ENABLE** (durable, default-OFF substrate). FlashInfer is landed on this
Orin sm_87 box and wired env-gated into the L-prefill, gate-safe at 8e-3. The
attention *kernel* clears the ≥1.2× screen, but the e2e is a regression under
omoe's compile-fused-L architecture, so it merges as substrate — not a WIN —
default OFF. The scientific finding: the +31.9 ms omoe-vs-PhyAI residual is
**whole-step CUDA-graph coverage**, not a swappable attention kernel.

## Contract ambiguity (resolved per directive)

`.task-contract.json` names `primary_metric: e2e_candidate_ms` with
`benchmark.shell_command: "python -m omoe.bench_pi05 10"`, but `bench_pi05`
(and `gate_pi05`) both time the **frozen oracle** `net.forward` (~859–890 ms ≈
mizar anchor 810 ms), not the candidate. The tip anchor 340.9 ms and the
fair-anchor 364.7 ms are `forward_candidate` (model-step) numbers. I resolved the
metric from TASK.md's explicit anchors ("omoe tip 340.9 ms … fair-anchor
matched-M=968 364.7 ms") and measured `forward_candidate` directly as the honest
`e2e_candidate_ms`, running the contract's `gate_pi05` verbatim as the accept
authority. Recorded here per the directive.

## Environment (resolved)

Directive `/goal` said "conda env sglang"; TASK.md §5 and `.task-contract` say the
worker python is mizar's `.venv-gr00t`. TASK.md §5 is authoritative for env — used
`.venv-gr00t` (py 3.12.3, torch 2.11.0+cu130, CUDA 13.2, sm_87). Lease
`CUDA_VISIBLE_DEVICES=0` honored throughout.

## Decision protocol

1. **MEMORY.** `pi05-omoe-orin-fair-anchor-phyai` (+31.9 ms flashinfer-only
   residual; FlashInfer ABSENT from `.venv-gr00t`) + `bf16-attn-v-floor` /
   `triton-flash-headdim256-sm87-shared-mem-floor` (hand Triton flash 0.50× at
   hd256 — an ANTI to screen against, but a *different mechanism* from FlashInfer).
2. **EVIDENCE.** The PhyAI read-only reference `.venv` already has a working
   FlashInfer 0.6.12 on the **identical** torch/py stack; its JIT cache
   `~/.cache/flashinfer/0.6.12/87` already holds a compiled
   `batch_prefill_..._head_dim_qk_256_head_dim_vo_256_...` kernel for arch **87**.
   → the 10 h source build is unnecessary; the build is effectively landed.
3. **HYPOTHESIS.** *FlashInfer paged/ragged prefill at head_dim 256 clears ≥1.2×
   on the real L shape and, wired into the tip, closes ≥20 ms of the residual.*
   Falsifiable on both the microbench and the e2e.
4. **TRY.** Backend module + env-gated wiring; smoke after every edit (PASS).
5. **JUDGE.** Kernel hypothesis-half CONFIRMED (1.497×); e2e-half FALSIFIED
   (−56.7 ms). ⇒ ENABLE, and the residual is re-attributed to graph coverage.

## §0 head_dim 256 on sm_87 — SUPPORTED (not dead-on-arrival)

FlashInfer JIT-compiles a dedicated bf16 `batch_prefill … head_dim_qk_256
head_dim_vo_256 … arch 87` kernel; it runs on the real shape with relerr 1.47e-3
vs mem-eff SDPA. The `triton-flash-headdim256-sm87-shared-mem-floor` ANTI was a
*hand* Triton flash (164 KiB shared overflow); FlashInfer's tuned FA2-class kernel
is a different mechanism and does not hit that wall.

## §1 Land FlashInfer — provenance (zero `.venv-gr00t` mutation)

- **Package:** `flashinfer-python==0.6.12`; torch 2.11.0+cu130; CUDA 13.2; arch
  sm_87. JIT sources ship in the package (`flashinfer/data/{csrc,cutlass,include}`);
  kernels cache in `~/.cache/flashinfer/0.6.12/87` (shared, already populated).
- **Import mechanism:** `omoe/backends/pi05_flashinfer_attn.py` appends a pinned
  build's `site-packages` to the **TAIL** of `sys.path` (so the active env's own
  torch always wins) — **no pip install/upgrade of any tip package, stock
  site-packages untouched.** Default pin = the on-box PhyAI reference `.venv`
  (read-only, identical stack); override with `ANE_FLASHINFER_SITE=<site-packages>`.
  This is the documented editable pin per `docs/library-source-fusion.md` (layer
  B, OSS precompiled, API-reuse — not a source patch).
- Smoke: `import flashinfer` + a hd256 prefill executes on Orin. ✅

## §2 Microbench gate (≥1.2× decides WIRE) — CLEARS at 1.497×

Real L shape: M=968, num_qo_heads 8, num_kv_heads 1 (GQA 8:1), head_dim 256, bf16,
omoe block-causal prefix mask. Paired, CUDA-event median, warmup≥5. `×18` = 18 L
layers. (`scratch/fi_microbench3.py`.)

| backend (which fired) | L attn ×18 | ratio vs A | relerr |
|---|---|---|---|
| **A** mem-eff SDPA (omoe tip class, additive mask) | 20.0 ms | 1.00× | — |
| **B** FlashInfer ragged, custom_mask @ plan (**auto**→FA2-class) | **13.3 ms** | **1.497×** | 1.47e-3 |
| B FlashInfer ragged, forced `fa2` template | 19.5 ms | 1.02× | 1.47e-3 |
| (trap) FlashInfer `single_prefill`, dense custom_mask per call | 50.7 ms | 0.35× | 1.47e-3 |
| (n/a) FlashInfer `fa3` template | FAILS (sm_90 TMA) | — | — |

**≥1.2× → clears the wiring gate.** Lesson: amortize the mask at `plan()`;
`single_prefill`'s per-call dense-mask packing is a 0.35× trap.

## §3 Wire + e2e (paired `forward_candidate`, same session, `scratch/ab_pi05_flashinfer.py`)

Tip env: `ANE_PI05_COMPILE=1 STAGES=LA CUSTOM_OPS=down GRAPH=1`. Only
`ANE_PI05_ATTN_L` flipped. GPU-time via CUDA events (honest under the A-graph).

| arm | wall ms | gpu ms |
|---|---|---|
| **A** tip (`ATTN_L=eager`, compiled-eager L) | 365.5 / 365.0 (recheck) | 365.2 / 364.8 |
| **B** flashinfer-L (`ATTN_L=flashinfer`, eager L + FI attn) | 422.3 | 421.9 |
| **Δ (B−A)** | **+56.8 ms** | **+56.7 ms → 0.866×** |

FlashInfer verified **firing 18× (one per L layer), no silent fallback**
(`scratch/fi_probe_fire.py`). Gate `omoe.gate_pi05` with `ATTN_L=flashinfer`:
**GATE PASS**, candidate-vs-oracle relerr **5.859e-3 @ 8e-3** (unchanged bar); the
attn-only relerr vs eager is 2.977e-3 (`scratch/fi_attn_unit.py`) — the max-relerr
is dominated by the A-stage/down-op drift, so the L-attn swap is invisible to it.

**Why e2e regresses despite a 1.5× kernel:** the tip `torch.compile`s the *whole*
L-prefix over *eager* attention (inductor fuses attention into the surrounding
GEMMs/norms — ~66 % of wall). FlashInfer is opaque to `torch.compile`, so
selecting it drops "L" from the compiled stages and runs the L-prefix eager.
Buying 1.5× on ~15–20 ms of attention while losing whole-prefix fusion nets
+56.7 ms. This is exactly the graph-coverage caveat TASK §2 flagged.

## §4 Verdict — ENABLE

- **Not WIN:** e2e −56.7 ms (0.866×) < the +5 %/+20 ms bar (it regresses).
- **Not a science STOP:** the paged-attn kernel measured **1.497× ≥ 1.2×** on the
  real hd256/M=968 shape — the sm_87 attention ceiling is NOT confirmed; the kernel
  has headroom, it just can't be exploited under compile-fused-L.
- **ENABLE:** FlashInfer sm_87 build lands + imports + hd256 paged-attn runs +
  wired env-gated (`ANE_PI05_ATTN_L=flashinfer`, **default OFF**, kill-switch
  `=eager/sdpa`) + gate-safe @ 8e-3. Default tip path is byte-identical (guard
  PASS: oracle untouched; default-path gate PASS 5.859e-3). `strategic_merge:true`
  — durable substrate: the first working FlashInfer path on this box, which a
  full-step-graph consumer needs.

## recommended_next (for the Manager)

The +31.9 ms residual is **whole-step CUDA-graph coverage**, not a swappable
attention kernel. PhyAI graphs the entire step (V-free prefill + denoise) as one
CUDA graph; omoe compiles L (inductor) and graphs A separately. The WIN lever is a
**full-step CUDA graph over the L-prefill** (or making the L-prefix graph-captured
end-to-end). Under such a graph, FlashInfer's already-landed 1.5× hd256 kernel
would land *without* forfeiting fusion — this task is the substrate that unblocks
it. Do NOT re-run the FlashInfer-kernel-swap angle in isolation: it is
graph-coverage-bound, not kernel-bound (recipe
`flashinfer-lprefill-attn-sm87-graph-coverage-not-kernel`, CONDITIONAL).

## Variants kept (env-gated, VERDICT docstrings)

- `omoe/backends/pi05_flashinfer_attn.py` — FlashInfer L-prefill attn backend,
  VERDICT: ENABLE, default OFF.
- `scratch/fi_microbench3.py` (§2), `scratch/fi_attn_unit.py` (correctness),
  `scratch/fi_probe_fire.py` (fires 18×), `scratch/ab_pi05_flashinfer.py` (e2e A/B).

TASK-DONE pi05-omoe-orin-flashinfer-attn
