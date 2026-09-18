---
slug: llama31-b200-serve-postoverlap-attribution
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 2386.78
metric_after: 2386.78
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: Re-derived the post-overlap B=16 decode role table (graph GPU union 5.460 ms/step, step now GPU-bound); every role's share of the wall step grew a uniform 1.60x because the 3.42 ms/step host gap that diluted them is gone; decode GEMM is already at SGLang's cuBLASLt nvjet choice (no bf16 kernel swap); nominate batched RoPE fusion (measured 0.5521 ms/step, ~8% post-overlap c16 ceiling) re-landed guard-safe via a function-local import in forward_static_batched.
---

# TASK: Re-attribute the Llama-3.1-8B c16 decode step on the post-overlap tip

**Measurement task — 0 optimization candidates, no product-source edits, no
merge.** `verdict: STOP` = the attribution cycle is complete (not a rejection).
This RESULT re-derives the served B=16 continuous-batch decode role breakdown now
that the merged `ANE_SERVE_DECODE_RETIRE_OVERLAP` WIN (commit `1199a107`, archive
`55b8eef`) collapsed the host-serialized inter-graph gap (**3.726 → 0.306
ms/step**) and made the decode step **GPU-bound**. It compares omoe's decode GEMM
to SGLang's actual M=16 choice, maps each candidate lever's call site to
frozen-guard-root vs editable-backend, and nominates exactly one next lever.

Commit: `674315e0145d5ffa15176bc927050daf09553ce0` (task base == tip; no source
edits to any product surface). Branch `task/llama31-b200-serve-postoverlap-attribution`.

---

## 0. Evidence-integrity note (contract-path ambiguity, resolved)

Three paths named in `TASK.md` **do not exist** in this checkout; I resolved each
to the governing on-disk file and record the ambiguity here per the worker
directive (legacy-contract resolution):

| named in TASK.md | on disk | used instead |
|---|---|---|
| `campaigns/llama31-8b-b200-serve-structural/OBJECTIVE.md` | absent | `campaigns/llama31-8b-b200-serve-cbatch/OBJECTIVE.md` (LS0-era) + ranked roles from the attribution RESULT |
| `campaigns/llama31-8b-b200-serve-structural/PLAN.md` | absent | `campaigns/llama31-8b-b200-serve-cbatch/PLAN.md` + guard.py×rope-fuse cross-reference |
| `runs/llama31-8b-b200-serve-structural/vendor-env.md` | absent | `runs/llama31-b200-serve-cbatch-retire-overlap/evidence/vendor-env.md` |

The `LS4/LS5/LS6` and `serve-structural` labels exist only inside the RESULT
front-matter/prose of the three run dirs; no ranked-lever table or "guard-surface
finding" document is committed. All numbers below are measured this session or
quoted from files that do exist. The on-disk campaign cell (`campaign_state.json`)
is **cell 10 OPEN, phase_index 4**; `.task-contract.json` gate/benchmark/budget
are the dispatch-time authority and were followed exactly.

---

## 1. Baseline + guardrails (unchanged tip)

**GPU lease / exclusivity.** Leased device `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`
== `0`), UUID **`sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`**, 0 MiB used before my
runs (exclusive). I never inspected/selected another GPU (device 2 held another
lease's 57 GiB — untouched).

**Environment.** conda `sglang`; python 3.12.13; torch 2.11.0+cu130 (CUDA 13.0);
B200 sm_100; flashinfer 0.6.12, sglang 0.5.15, sgl_kernel 0.4.4, triton 3.6.0,
deep_gemm 0.1.4. Manifest: `evidence/env-manifest.txt`.

| check | result |
|---|---|
| `python -m omoe.smoke` | **PASS** — all imports + op harness + 21 recipe schemas |
| `python -m omoe.gate_llama 128` | **GATE PASS** — top-1 127/128 = **99.2%** (bar 98%); B=4 distinct 64/64 = 100%; prefix KV reuse OK; probe "Paris" OK |
| `python -m omoe.gate_llama 128 --negative-control` | **CONTROL PASS** — gate convicts the broken kernel (B=1 89.1%, B=4 92.2%, both REJECTED) |
| B=1 TG guardrail (declared) | **noise-valid on retry**: TG@4096 **4.975 ms/tok** (min 4.940/max 5.021, span 0.080 < 0.30), TG@8192 **5.168 ms/tok** (span 0.15 < 0.30). First capture was NOISE-INVALID (TG@4096 span 1.230 > 0.30); retried once per budget → valid. |

**B=1 TG ×1.01 vs accepted control.** This task makes **zero** edits to the B=1
path (`forward_fast`/`forward_static` are byte-identical to the merged tip; the
retire-overlap WIN only touched the serve loop). Current-tip TG@4096 4.975 vs the
recorded pre-overlap-base tip control 4.921 (`runs/…b16-rope-fuse/evidence/tg-baseline-tip.json`)
= **×1.011** — session-to-session noise on an unchanged kernel path, not an
edit-induced regression. Guardrail intent (detect a B=1 regression from my change)
is satisfied trivially; noise-valid PASS. Artifact: `/tmp/llama31-postoverlap-attribution-tg.json`.

**c16 baseline (declared client, discard 1 warmup, median of 5).** VibeSys
concurrency=16, duration=20, max_tokens=128, temperature=0, against
`serve_openai --arch llama --port 18133 --capacity 16 --max-len 2048`. `/health`:
`mode=cbatch, capacity=16, retire_overlap=true` (merged default ON), 0 failed.

- Discarded cold warmup run: 1255.5 tok/s (server cold-start; TTFT p99 3551 ms).
- Batch A (runs 0–4, still ramping the request pipeline, completed 320→384):
  [1988.1, 2142.9, 2318.6, 2414.3, 2359.6], median **2318.6**, 0 failed.
- Batch B (runs 5–9, steady): [2402.5, 2386.8, 2369.6, 2406.8, 2280.5], median
  **2386.78 tok/s**, spread 5.29%, **0 failed**, tpot_p50 median ~6.0 ms.

**Accepted c16 baseline = 2386.78 tok/s** (steady median of 5). This is the
post-overlap ~2357 regime (+1.24% vs the accepted tip 2357.6), **not** the
pre-overlap ~1558 regime, and tpot_p50 ~6.0 ms/step (pre-overlap tpot was ~9 ms):
the merged `ANE_SERVE_DECODE_RETIRE_OVERLAP` default is confirmed ON. Reproduces
the accepted baseline within 5%. Raw: `evidence/c16_r{0..9}.json`.

---

## 2. Post-overlap B=16 steady-state decode role breakdown

### Method (reuses the LS0 attribution + b16-rope-fuse method)

The retire-overlap WIN **did not change the decode graph** (graph GPU union
5.415 → 5.415 ms/step in its RESULT §6). So the per-role *GPU self-times* are the
same kernels; what changed is each role's *share of the realized wall step*
(9.139 → 5.721 ms/step). I therefore measured, on the exclusive leased GPU:

1. **Graph GPU union** — captured the real served decode graph
   (`BatchedGraphDecoder` → `Llama.forward_static_batched`) at the **server shape
   (B=16, max_len=2048)** and CUDA-event–timed **160 contiguous steady full-B16
   replays**.
2. **Eager union + GEMM split** — one eager `forward_static_batched` step under
   Kineto with `record_shapes` → split the fused GEMMs (qkv/o_proj/gate_up/down/
   lm_head) by output width and named the kernels.
3. **Per-role micro-probes** — isolated Kineto CUDA-self-time loops at the exact
   decode shapes for rope / kv-write / attention / rmsnorm / silu (role-clean, no
   name ambiguity), rolled up by the served per-step counts.

Helper (committed): `scripts/profile_postoverlap_roles.py`. Raw: `evidence/roles.json`,
`evidence/roles_run.log`. **Key structural fact:** at capacity=16 (<64) the decode
graph uses **no bucketing** (`BatchedGraphDecoder`: `use_decode_buckets` requires
`batch_size >= 64`), so attention reads the **full max_len=2048** key buffer behind
a mask every step regardless of the real context — attention cost is fixed by
max_len, not by the ~50–350-token live context (≈85% of the attention work is
masked-out).

### Graph union and the GPU-bound confirmation

| quantity | value |
|---|---|
| Graph GPU union (160 replays, exclusive) | **5.460 ms/step** (min 5.442 / max 5.548) |
| Micro role sum | 5.186 ms/step |
| Residual (union − micro sum: residual adds + argmax/next_id feedback) | 0.274 ms/step |
| Live steady per-token step (clean tpot_p50, no nsys) | ~6.0 ms/step |
| Post-overlap step cadence (retire-overlap authoritative) | 5.721 ms/step |
| Residual host/overlap gap (retire-overlap authoritative) | **0.306 ms/step** |
| Pre-overlap step cadence (stale) | 9.139 ms/step |

**GPU-bound: confirmed.** Exclusive graph union 5.460 ms/step vs post-overlap step
5.721 ms/step ⇒ the step is **~95% GPU-busy** (residual gap 0.306 ms/step, ~5%),
versus pre-overlap ~58% GPU-busy (5.33 union / 9.14 step, 3.73 ms host gap, 42%).
My independent decomposition (union 5.460 + gap ~0.3 ≈ 5.72 ≈ clean tpot ~6.0
minus SSE framing) corroborates the retire-overlap step-correlated 0.306 ms/step.

**nsys caveat (transparency).** I spent the 2 budgeted step-correlated captures on
the *live* overlap server, but **nsys instrumentation destroys the host/GPU
overlap the WIN depends on**: capture #1 (c16 load) drove the nsys-slowed server
into admission flooding (29,725 client failures, prefill-heavy trace) and its
densest 100 ms window shows only **23.4% GPU-busy**; capture #2 (16 long requests,
delay/duration window) under-sampled and caught a prefill pass (flashinfer
`BatchQKApplyRotary` + `sdpa_sm80` prefill signatures, not the decode
`rope_ref`/`sdpa_sm100`). That nsys itself collapses GPU-busy to 23% is direct
evidence the loop is overlap-sensitive and the *un-instrumented* gap is small. The
GPU-bound conclusion rests on the exclusive union + clean-tpot decomposition +
the retire-overlap authoritative 0.306, not on a degraded nsys gap. Traces:
`runs/nsys/llama31-b200-serve-postoverlap-attribution/{live,decode}.nsys-rep`.

### Post-overlap decode role table (B=16, max_len=2048, exclusive)

Roles are GPU self-time per served decode step. "% union" = of the 5.460 ms GPU
union; "% step" = of the 5.721 ms post-overlap wall step; "% pre-step" = of the
stale 9.139 ms host-bound step; **growth** = (% step) / (% pre-step).

| role | nodes/step | ms/step | % union | % step (post) | % pre-step (stale) | **growth** | kernel (M=16) |
|---|---:|---:|---:|---:|---:|---:|---|
| gate/up GEMM | 32 | **1.345** | 24.6% | 23.5% | 14.7% | **1.60×** | cuBLASLt `nvjet_sm100_tst_256x16_64x6_4x1_v_bz_TNT` |
| RoPE | 320 | **0.861** | 15.8% | 15.1% | 9.4% | **1.60×** | `rope_ref` cat/mul/add elementwise (64 calls) |
| attention + mask | 32 | **0.833** | 15.3% | 14.6% | 9.1% | **1.60×** | cuDNN `cudnn_generated_fort_native_sdpa_sm100_flash` |
| down GEMM | 64 | **0.790** | 14.5% | 13.8% | 8.6% | **1.60×** | cuBLASLt `nvjet_…splitK_TNT` + `splitKreduce_kernel` |
| o_proj GEMM | 32 | **0.349** | 6.4% | 6.1% | 3.8% | 1.60× | cuBLASLt `nvjet_sm100_tst_32x64_64x16_4x1_v_bz_TNN` |
| KV write | 64 | **0.252** | 4.6% | 4.4% | 2.8% | 1.60× | `index_put`/`index_elementwise` (2 writes/layer) |
| qkv GEMM | 32 | **0.236** | 4.3% | 4.1% | 2.6% | 1.60× | cuBLASLt `nvjet_sm100_tst_64x16_64x16_4x1_v_bz_TNT` |
| SiLU (act) | 32 | **0.183** | 3.4% | 3.2% | 2.0% | 1.60× | fused `silu`×`up` elementwise |
| RMSNorm | 65 | **0.177** | 3.2% | 3.1% | 1.9% | 1.60× | flashinfer `RMSNormKernel` |
| lm_head GEMM | 1 | **0.160** | 2.9% | 2.8% | 1.8% | 1.60× | cuBLASLt `nvjet` (M=16, N=128256) |
| residual adds + argmax/feedback | ~66 | **0.274** | 5.0% | 4.8% | 3.0% | 1.60× | vectorized add + argmax |

### Which roles GREW in share (the whole point)

**Every role's share of the realized wall step grew by the SAME 1.60× factor**
(9.139 / 5.721 = 1.597). The GPU-union shares barely moved (the graph is
unchanged — e.g. gate/up 24.6% now vs 23.39% stale, attention 15.3% vs 15.68%,
down 14.5% vs 13.95%, RoPE 15.8% vs 13.93/16.03%). What changed is the
**share-of-wall-step**: the 3.42 ms/step host gap that used to dilute every role
is gone, so each role now owns ~1.6× the fraction of the wall step it did
pre-overlap (gate/up 14.7% → 23.5%, RoPE 9.4% → 15.1%, attention 9.1% → 14.6%,
down 8.6% → 13.8%). **Causal consequence:** a decode GPU-time saving of Δ ms/step
now shrinks the wall step ~1:1 (the step is GPU-bound), so it translates to c16;
pre-overlap the same Δ was masked by the host gap (this is exactly why the
b16-rope-fuse 0.5521 ms/step saving realized only +0.80% c16 then).

### Ideal-headroom ceilings (post-overlap, GPU-bound)

Zero-cost full-removal c16 ceiling = `x/(1−x)` with `x = decode_ledger_share
(0.781) × role_ms / step_ms (5.721)`, matching the LS0 attribution's definition
(non-additive, ideal). These are **upper bounds** (full removal at zero cost, which
no real fusion achieves):

| role | ideal full-removal c16 ceiling | reachable? |
|---|---:|---|
| gate/up GEMM | +22.5% | **No** — already at SGLang cuBLASLt choice (§3), bf16 memory-bound |
| RoPE | +13.3% (full) / **+8.2% realized** (0.5521 ms measured) | **Yes** — guard-safe surface exists (§4/§5) |
| attention + mask | +12.8% (full) / ~+8.9% (bucket est.) | Partial — needs B<64 decode-bucket correctness proof |
| down GEMM | +12.1% | **No** — cuBLASLt choice, memory-bound |

---

## 3. SGLang decode-GEMM kernel/layout comparison at M=16 (ranked-lever #1 precondition)

**omoe path.** All four decode projections go through the frozen module-level
`linear(x, w) = x @ w.T` called from `forward_static_batched` → plain torch matmul
→ cuBLASLt. Measured kernels at M=16 (from the eager-split, §2 table).

**SGLang 0.5.15 path.** For unquantized (BF16) Llama, every dense projection
(`QKVParallelLinear`/`ColumnParallelLinear.forward:471`, `RowParallelLinear.forward:1540`,
`MergedColumnParallelLinear`) calls `UnquantizedLinearMethod.apply()`
(`srt/layers/quantization/unquant.py:181-220`), which — with `is_hip=False`,
`_use_aiter=False`, `bf16_gemm_backend=AUTO` (all off on this box) — falls through
to **`return F.linear(x, layer.weight, bias)`** (`unquant.py:220`), i.e. cuBLASLt.
`server_args.py:1353` documents the default: *"'auto' … uses cuBLAS via
torch.nn.functional.linear"*. DeepGEMM/sgl-kernel/cutlass appear only in
FP8/quantized/MoE paths, never BF16 dense decode.

**Head-to-head (same box, M=16, BF16).** omoe `x @ w.T` and SGLang `F.linear`
dispatch the **identical `nvjet_sm100` cuBLASLt kernel with identical timing**:

| proj | (N,K) | kernel | omoe µs/call | SGLang µs/call |
|---|---|---|---:|---:|
| qkv | (6144,4096) | `nvjet_sm100_tst_64x16_64x16_4x1_v_bz_TNT` | 7.4 | 7.5 |
| o_proj | (4096,4096) | `nvjet_sm100_tst_32x64_64x16_4x1_v_bz_TNN` | 11.0 | 11.1 |
| gate_up | (28672,4096) | `nvjet_sm100_tst_256x16_64x6_4x1_v_bz_TNT` | 41.1 | 41.2 |
| down | (4096,14336) | `nvjet_…splitK_TNT` + `splitKreduce` | 20.5 | 20.3 |

**Verdict:** omoe is **already at SGLang's installed-kernel choice** for BF16
decode GEMM. There is **no reachable end-to-end-qualified GEMM opportunity** (kernel
swap / layout / epilogue) at M=16 BF16 — both are cuBLASLt nvjet, memory-bound
(gate_up loads 235 MB weights/step ≈ 33 µs roofline vs 41 µs measured, near
memory-bound optimum). The prior `torch-out` / `tinygemm-narrow` GEMM candidates
were both REJECTED (`backends/gemm.py`). The only divergence is SGLang's
**non-default `--bf16-gemm-backend cutedsl`** opt-in, which at M=16 would route
**only qkv (0.236) + o_proj (0.349)** onto a JIT CuTe-DSL TGV tcgen05 kernel
(gate_up/down exceed its n>12288 / k>6144 thresholds → stay on cuBLAS). That is an
unproven, opt-in vendor kernel touching 0.585 ms/step of the smallest GEMMs — noted
as a future vendor-deepen probe, **not** a bf16 kernel-swap the objective would
qualify before the RoPE lever below.

---

## 4. Guard-safe surface map (the decisive deliverable)

**Frozen guard roots** for `omoe/model_llama.py` (`orchestrate/guard.py`
`MODEL_SPECS:84-93`): `linear`, `_llama_rmsnorm`, `_llama3_inv_freq`,
`Llama.__init__`, `Llama._cos_sin`, `Llama._attn`, `Llama.forward`,
`Llama.forward_batched` (+ AST-reachable helpers). The guard also **auto-rejects any
ambient change** (`_review_required_diffs:148-189`): module-level imports/assignments,
class-level data, and any `__init__` body (WARN by default; hard violation under
`--warnings-as-errors`, which the auto-merge supervisor uses).

**Served decode path** (verified): `ContinuousBatchEngine._loop_overlap` →
`BatchedGraphDecoder._run`/`replay_overlap_launch` → **`Llama.forward_static_batched`**
(`model_llama.py:550-614`). `forward_static_batched` is **NOT a frozen root** and is
**not reachable from any frozen root** (the oracle path is `forward`/`forward_batched`;
the graph decode path is separate) → its **body is editable**. Its frozen callees
`_cos_sin` (line 564) and `linear` must keep their AST identical (I propose no change
to them).

| lever | role ms/step | call site in served decode | frozen root? | guard-safe fusion surface? |
|---|---:|---|---|---|
| **RoPE** | 0.861 | `forward_static_batched:588-589` `rope_ref(q…)`,`rope_ref(k…)`; cos/sin from frozen `_cos_sin(idx)` | **editable method** (not frozen); cos/sin producer `_cos_sin` frozen (unchanged) | **YES** — see below |
| gate/up + down GEMM | 1.345 / 0.790 | `forward_static_batched:608,610` `linear(x, gate_up_w)`, `linear(silu*up, down_w)` | call site editable; `linear` itself frozen | wiring surface exists (function-local backend swap, like `ANE_GEMM_BACKEND`), but **no faster kernel** (§3) → not eligible |
| attention + mask | 0.833 | `forward_static_batched:600` `F.scaled_dot_product_attention(qh, kh_full, …)` | editable method; bucketing gate in `graph_decode.py` (editable, not frozen) | surface exists but requires a **B<64 decode-bucket / paged-attn correctness proof** (unproven) |
| KV write | 0.252 | `forward_static_batched:594-595` `k_buf[i][batch_idx,idx]=k` | editable method | surface exists (combined-KV, Qwen-style) but role **below the 0.50 ms/step bar** |

### The decisive RoPE resolution (the exact LS4 re-land question)

**Is the batched-decode RoPE application inside a frozen root or an editable
method?** → **Editable method** (`forward_static_batched:588-589`, not in
`MODEL_SPECS`). The angles come from the **frozen** `_cos_sin` (llama3-scaled),
which the proven `apply_rope_with_cos_sin_cache` backend consumes exactly (no
inv_freq recompute) — so the fusion is faithful without touching the frozen
producer.

**Why a naive re-land auto-rejects (matches TASK.md's "LS4 auto-rejected").** The
b16-rope-fuse candidate (`runs/…b16-rope-fuse/diff.patch`) wired the fused batched
RoPE with a **module-level import** `from .backends import rope as _batch_rope_be`
(model_llama.py:37). That is an **ambient change** ("module/class bindings
changed") → guard auto-reject under `--warnings-as-errors`.

**Why a guard-safe surface nevertheless EXISTS.** The already-merged prefill fused
RoPE uses a **function-local import inside the method body** (`forward_fast_eager:343`:
`from .backends import rope as rope_be; q,k = rope_be.llama_apply_rope_fused(...)`)
— explicitly commented *"Local import keeps __init__ + module scope guard-frozen"*.
Re-landing the batched fusion the same way — the proven-faithful backend fn
`llama_apply_rope_fused_batched` (kept in `backends/rope.py` scope, editable) called
from `forward_static_batched` via a **function-local** `from .backends import rope`
behind kill switch `ANE_LLAMA_BATCH_ROPE_FUSED` (default OFF) — changes **no frozen
root's AST, adds no module-level import / class data / `__init__` change** →
**guard-clean**. LS4's proven-faithful RoPE fusion **can be re-landed guard-safe**
now that its host mask is gone.

---

## 5. Deliverable: one ranked next-lever recommendation

Ranked by (reachable post-overlap ceiling × guard-safe feasibility):

1. **RoPE fused batched decode** — **NOMINATED.** Measured **0.5521 ms/step**
   focused B=16 decode saving (b16-rope-fuse §4, gate-validated 1-ULP faithful,
   320→32 nodes/step); post-overlap c16 ceiling **~+8.2%** (`0.781×0.5521/5.721`,
   throughput-gain formula) — clears **both** the ≥0.50 ms/step and ≥5% c16 bars.
   Causal reason it now translates: the step is GPU-bound (§2), so the GPU-time
   saving that was masked by the 3.73 ms host gap pre-overlap (realized +0.80% then)
   now shrinks the wall step ~1:1. Guard-safe surface (§4): `llama_apply_rope_fused_batched`
   in `omoe/backends/rope.py` wired into `forward_static_batched` via a
   **function-local import** behind `ANE_LLAMA_BATCH_ROPE_FUSED`, mirroring the
   merged prefill pattern — no frozen-root/ambient change.
2. (runner-up, not nominated) **attention decode-bucket / paged KV** — attention
   wastes ~85% of its 0.833 ms/step on masked-out max_len=2048 positions at B=16
   (no bucketing below B=64). Plausible ~0.6 ms/step ceiling, but requires a
   variable-length decode-bucket or FlashInfer paged-decode correctness proof at
   B<64 continuous-batch (the existing bucket machinery was KEPT/PARTIAL, not a WIN,
   even at B=64) → higher risk, unproven. Reopen if a B<64 bucket A/B lands faithful.
3. (not eligible) **gate/up + down GEMM** — biggest roles (1.345/0.790) but
   **saturated**: already at SGLang's cuBLASLt nvjet choice (§3), bf16 memory-bound,
   no reachable kernel swap. Only weight quantization would cut the memory traffic
   — forbidden here (changes numerics / protected surface).
4. (not eligible) **KV write** — 0.252 ms/step, below the 0.50 ms/step bar even
   with combined-KV halving.

**STOP.** The attribution is complete; product code is unchanged; the single
nominated lever (RoPE fused batched decode) has a measured ≥0.50 ms/step + ≥5% c16
ceiling AND a named guard-safe surface. This is measurement-complete, not a
rejection. Evidence that would reopen a *different* lever: a faithful B<64
decode-bucket/paged-attention A/B (unlocks the attention ceiling), or a proven
CuTe-DSL small-M BF16 GEMM beating cuBLASLt at M=16 (unlocks qkv/o_proj).

---

## 6. Consulted recipes / skills / prior art

- `.agents/skills/omoe-profiling/SKILL.md`, `.agents/skills/nsys-omoe/SKILL.md` —
  method authority (live-wall → op-role → nsys altitude; steady-state only).
- `recipes/INDEX.md`: `qk-norm-rope-fusion-under-graph` (CONDITIONAL — preconditions
  "path graph-captured" + "RoPE regains large GPU-busy share" HELD at 15.8%; Qwen
  q/k-norm half inapplicable to Llama), `kv-write-fusion-combined-buffer`
  (precondition FALSE — KV write 0.252 < 0.50 ms/step), `attention-decode-kernel-swap`
  (needs batch/context criticality — the B<64 bucket precondition), `gemm-swiglu-epilogue-fusion`
  (bf16 M=16 memory-bound, cuBLAS-saturated per §3).
- `runs/llama31-b200-serve-cbatch-retire-overlap/RESULT.md` (LS5 WIN, the post-overlap
  loop + authoritative 0.306 gap), `runs/llama31-b200-serve-cbatch-attribution/RESULT.md`
  (stale pre-overlap role method), `runs/llama31-b200-serve-b16-rope-fuse/RESULT.md`
  (the 0.5521 ms/step masked RoPE saving + reopen condition (a), now met).

## 7. Cost / files / env

- Cost: 1 worker session, ~2.3 h wall; 10 c16 client runs + 1 warmup; 1 exclusive
  role probe (160 replays + micro); 2 nsys captures (both budgeted; degraded by
  nsys overhead as documented — analysis-only reuse, no third capture); SGLang
  source + M=16 probe. Within the ≤3 h / ≤2-capture / 0-candidate budget.
- **No source edits** to `model_llama.py`/`model.py`/GEMM/attention/RoPE/KV/
  admission/quantization/oracle/gate/harness/VibeSys. Guard-frozen roots untouched.
- Worker-owned commit: `scripts/profile_postoverlap_roles.py` (new profiling helper).
- Orchestrator-owned (untracked): this `RESULT.md`, `runs/llama31-b200-serve-postoverlap-attribution/evidence/**`,
  `runs/nsys/llama31-b200-serve-postoverlap-attribution/**`.

TASK-DONE llama31-b200-serve-postoverlap-attribution
