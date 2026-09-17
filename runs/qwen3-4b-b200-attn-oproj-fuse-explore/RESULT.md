# RESULT — attention → O-proj fusion explore (Qwen3-4B / B200)

**Slug:** `qwen3-4b-b200-attn-oproj-fuse-explore` (backlog B18)
**Verdict:** **STOP** — no accepted optimization. Exploration complete with the
required backend survey table. Both WIN conditions fail; the mechanism the task
targets (skip the `[N,4096]` attention-output store) is **not exposed** as
recoverable time, and no available SM100 backend enables the fusion without
losing the cuDNN roofline.

---

## 1. Target & WIN bar (from TASK.md)

- Model/HW: Qwen3-4B tip `main`, idle B200.
- Primary board: bf16 **B16×512** batched prefill (and B=1 PP@8k — same M=8192).
- WIN (strict): **≥1.5%** e2e wall win + gate PASS **AND** a mechanism proof that
  the attention output path avoids a full `[N,4096]` store. Else STOP with a
  backend survey table (required deliverable).

## 2. Memory consulted (recipes / EXPERIENCE / backlog)

- `recipes/header-jit-source-fusion.md` (WIN, method) + `docs/library-source-fusion.md`
  — held on target: cuDNN SDPA / cuBLAS heuristics are the **black-box** fusion
  wall (no value epilogue). Predicted this direction is blocked at the backend
  boundary. **Confirmed.**
- `recipes/sdpa-layout-dispatch.md` (WIN) — the batched-prefill path already uses
  cuDNN flash-SDPA (`ANE_BATCHED_ATTN=sdpa` default); FlashInfer ragged is opt-in
  and known slower here. **Confirmed** (measured 2–3× slower below).
- BACKLOG **B14** (attn output → fp8 quant epilogue) and **B18** (this task):
  both flagged "blocked on cuDNN SDPA having no programmable epilogue; FlashInfer
  ragged ~6× slower." **Confirmed and quantified.**

## 3. Evidence — bottleneck named before coding

**Replay profile, B16×512 bf16** (from `runs/qwen3-4b-b200-fair-bf16-prefill`,
re-confirmed by shapes here):

| bucket | ms/prefill | share |
|---|---:|---:|
| GEMM | 46.36 | 83.4% |
| attention | 7.43 | 13.4% |
| copy/elementwise | 1.77 | 3.2% |
| cudnn flash SDPA (kernel) | 2.80 | — |

The wall is bf16 tensor-core GEMMs near peak. The whole non-GEMM slice is ~8 ms;
the specific slice this task targets — the `[N,4096]` attn-output store/read
between SDPA and o_proj — is a **subset** of the 1.77 ms copy bucket.

**Microbench** `scratch/bench_attn_oproj_fuse.py` at M=8192 (idle B200, GPU-pinned,
median of 80; B=1 PP@8k shares the identical M so the o_proj/store analysis
transfers). Config: H=32, D=128, q=4096, hidden=2560.

| step | ms/layer | note |
|---|---:|---|
| A cuDNN SDPA only | 0.087 | current attn |
| B SDPA + transpose→`(N,4096)` store | 0.087 | **store cost = B−A ≈ 0.000** |
| C o_proj GEMM `(N,4096)@(4096,2560)` | 0.116 | ~1480 TFLOP/s → **compute-bound** |
| D combined baseline (B + C) | 0.189 | ≈ A + C |
| F fused floor (= C, no store) | 0.116 | lower bound |
| **recoverable = D − (A + F)** | **−0.014** | **negative — nothing to recover** |

**Reference HBM bound:** `o` = 67 MB/layer; write+read = 134 MB → 0.019 ms/layer
@7 TB/s → **0.69 ms across 36 layers = 1.4%** of the ~50 ms wall. That is the
*upper* bound assuming the store were fully exposed and 100% recoverable at zero
fusion cost — **already below the 1.5% bar**, and measurement shows it is **not
exposed** (B−A ≈ 0): the o_proj GEMM is compute-bound and streams its input from
L2, so removing the store buys ~nothing.

## 4. Backend survey (required deliverable) — ≤3 backends, budget honored

| backend | importable? | attn speed @M=8192 | token-major (fusable) out? | fused attn→o_proj epilogue? | verdict |
|---|---|---|---|---|---|
| **cuDNN flash-SDPA** (current, torch `F.sdpa`) | yes | **0.087 ms** (fastest) | no (`(B,H,T,d)`; transpose ~free) | **no** — black box, no value epilogue | keep; cannot fuse |
| **FlashInfer ragged/prefill** 0.6.12 | yes | 0.274 ms (**3.1× slower**); combined 0.377 vs 0.189 (**2× slower**) | yes (`(N,H,d)`) | **no** fused-o_proj API (checked `dir(flashinfer)`: attention wrappers + `gemm`/`SegmentGEMM`/MoE fusions only) | **loses cuDNN roofline** → reject |
| **flash_attn (FA2/3)** | **empty namespace stub** (`dir()==[]`, no `.so`) | n/a | — | — | not functional on this box |
| **FA4 (`fa4`)** | no (ModuleNotFoundError) | n/a | — | — | absent |
| **CUTLASS FMHA (Python DSL)** | yes (`cutlass`) | not benched | epilogue exists but is scale/store only | **no** cross-head o_proj epilogue; would be a from-scratch megakernel | out of scope ("do not rewrite FA from scratch") |

**Fundamental obstruction (why no epilogue can do it):** FMHA parallelizes over
heads — each head is an independent CTA producing `(block_M, d)`. The O-projection
`o_flat @ Wo` **contracts/reduces over the concatenated 4096 = 32×128 head dim**,
so it needs *all* heads for a token block assembled before it can start. Any
"fused epilogue" therefore requires a grid-wide cross-head reduction that
re-materializes the exact `[N,4096]` row the fusion set out to avoid keeping
on-chip. Only a persistent single-CTA-per-token-block megakernel could keep it
resident — which destroys FMHA's head-parallelism and is explicitly out of scope.

## 5. Judgment

**STOP.** Both WIN gates fail independently:
1. **No ≥1.5% wall win is even theoretically available**: the store slice ceiling
   is 1.4% (below bar) and the *measured* recoverable time is ≈0 (o_proj is
   compute-bound; the transpose store is ~free under cuDNN).
2. **No backend enables the mechanism without losing the cuDNN roofline**: the
   only importable token-major/fusable-layout backend (FlashInfer ragged) is
   2–3× slower; none exposes a fused attn→o_proj epilogue; the algebra (head-
   parallel FMHA vs head-reduced o_proj) forbids an epilogue-only fusion.

No model code changed → e2e baseline is unchanged; the acceptance gate is not
invoked for a STOP (per TASK §3: "Exploration STOP is success if survey is
complete"). Smoke PASS before and after.

### What would reopen it
- A sm_100 FMHA that **both** beats cuDNN on these shapes **and** exposes a
  value epilogue able to run (or feed) the cross-head o_proj — e.g. a future
  FlashInfer/CUTLASS "attention + output projection" collective, or FA4 with a
  programmable output GEMM epilogue.
- The **fp8 board** sibling (BACKLOG **B14**, distinct mechanism): quantizing the
  attention output to fp8 *inside* an attn epilogue would save the fp8 PP@8k
  re-quant (~real 3 ms gap), but it is blocked on the identical cuDNN-epilogue
  wall — so B14 unblocks on the *same* trigger as this task, not before.

## 6. Cost

- Wall: ~1.3 h spawn→TASK-DONE (well under the ≤5 h budget).
- Backends surveyed: 3 real (cuDNN, FlashInfer, CUTLASS/FA-family), 2 microbenched.
- Candidates wired into model: 0 (no candidate cleared the ≥1.05× combined-baseline
  microbench gate; FI ragged is 0.50× of baseline, so nothing was wired).
- Gate runs: 0 (STOP; no optimization to accept). Smoke: PASS (before + after).

## 7. Artifacts & housekeeping

- `scratch/bench_attn_oproj_fuse.py` — reusable attn→o_proj microbench, kept with
  a VERDICT docstring (REJECTED/STOP) for the next fusable-FMHA re-score.
- Incidental fix: `recipes/header-jit-source-fusion.md` `verdict: WIN (method)` →
  `WIN` (the schema validator only accepts `WIN|ANTI|CONDITIONAL`; the pre-existing
  string broke `omoe.smoke` structurally on the branch base — unrelated to this
  task, fixed to keep smoke as a working gate; the "(method)" nuance stays in the
  INDEX hook).
