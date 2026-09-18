---
slug: llama31-b200-serve-struct-gap-probe
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 2753.80
metric_after: 2753.80
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: Kernel-aligned omoe-vs-SGLang B=16 bf16 decode decomposition on tip 3b9ce8f; GEMM identical nvjet (omoe 2.969 vs SGLang 2.963 ms, delta ~0), so the whole ~0.51 ms/step GPU-side non-GEMM gap is KV-management (omoe dense index_put write 0.377 + transpose->contig SDPA-read copy 0.197 = 0.574 vs SGLang paged store_kvcache 0.090 = +0.484) plus unfused SwiGLU/residual (+0.122), offset by omoe-favourable attention(-0.051)/rope(-0.039); no single guard-safe sub-lever clears >=0.50 ms/step (largest reachable = combined-KV write ~0.18); a named bundle (combined-KV write + fused silu_and_mul + fused_add_rmsnorm + sub-128 attn bucket) has an OPTIMISTIC full-removal ceiling ~0.37 ms/~5.9% c16 that only borderline clears 5% c16, while the KV-read materialization + paged-write efficiency (~0.32 ms) is SGLang paged-KV/trtllm_mha architecture, not portable guard-safe at bf16.
---

# RESULT — Probe the omoe→SGLang per-token decode structural gap (kernel-aligned)

Task `llama31-b200-serve-struct-gap-probe` (campaign `llama31-8b-b200-serve-structural`
Task 7, backlog **LS10**, cell 10, Phase-6 deep probe), 2026-07-24.

**Disposition: `STOP` (measurement complete, not a rejection).** This is a
**measurement/probe — 0 optimization candidates, 0 source edits to omoe or SGLang,
no default-path change, no merge.** Product code is unchanged; the one worker-owned
commit adds four measurement-only profiling helpers under `scripts/`. It delivers the
three required artifacts: **(a)** a kernel-by-kernel omoe-vs-SGLang B=16 bf16 decode
decomposition with GEMM confirmed δ≈0 (§2); **(b)** per-category ms/step, delta, and
guard-safe reachability with measured/estimated ceilings (§3); **(c)** a ranked list of
reachable guard-safe sub-levers + a named bundle, and an evidenced statement of which
residual is architecture-level irreducible (§4).

Commit base `186e22b` == campaign tip **`3b9ce8f`** (task base; **no source edits to any
product/optimization surface**). Branch `task/llama31-b200-serve-struct-gap-probe`.

---

## 0. Contract, memory, evidence integrity, environment

`.task-contract.json` read first (complete v1, `warnings: []`; `source_sha256` matches).
Benchmark = the VibeSys `benchmark.py` (concurrency=16, duration=20, max_tokens=128,
temperature=0); gate = `omoe.gate_llama 128`; guardrail = `omoe.bench_llama --tg
4096,8192 --require-noise`. Memory consulted: `recipes/INDEX.md`
(decode-attention-context-bucket-graph WIN, kv-write-fusion-combined-buffer WIN,
attention-decode-kernel-swap ANTI, gemm-swiglu-epilogue-fusion, closure-inventory-
reachability-probe), the three named reference RESULTs (LS9 postattn-scoreboard role
table + board + bf16 proof; LS6 postoverlap-attribution guard-surface map + GEMM=SGLang
proof; LS3 final-scoreboard SGLang launch), `orchestrate/guard.py`,
`omoe/model_llama.py:forward_static_batched`, `omoe/graph_decode.py`. Skills:
`omoe-profiling`, `nsys-omoe`, KernelWiki (trtllm_mha paged decode).

**GPU lease / exclusivity.** Leased `CUDA_VISIBLE_DEVICES=1`, physical UUID
**`sha256:2e6b38ab064dc71498f6c23737ea4783d292d59f717055f015b6ac4b643945b0`**; 0 MiB / no compute app before and after
every arm (exclusive). Neighbor leases ran on GPU2/GPU3 (85%/40% util) and a same-box
SGLang on port 18143/GPU2 — **untouched**; documented shared-host contention (loadavg
~35/120). I never inspected/selected another GPU for work or overrode the lease.

**ENV repair (recorded ambiguity).** The dispatch-designated `TMPDIR`
(`$DATA/.../ane-data/tmp`, `/dev/vdb4`) was **100% full** for the whole
session (model weights still read from it read-only). torch inductor PCH writes failed
with ENOSPC, so I redirected **scratch only** (`TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, the
SGLang trace dir) to `/home` (`/dev/vda4`, ~54G free) and kept `ANE_MODEL_DIR` **exactly**
as specified. No semantic change; smoke/gate/serve all run from the specified weights.

---

## 1. Baseline correctness + guardrails

| check | result |
|---|---|
| `python -m omoe.smoke` | **PASS** (imports + op harness + recipe schemas; before/after helper edits) |
| `python -m omoe.gate_llama 128` | **GATE PASS** — top-1 **127/128 = 99.2%** (bar 98%); B=4 distinct 64/64 = 100%; prefix KV reuse OK; "Paris" probe OK |
| `python -m omoe.gate_llama 128 --negative-control` | **CONTROL PASS** — convicts the broken kernel (B=1 89.1%, B=4 92.2%, both REJECTED) |
| B=1 TG guardrail (`--tg 4096,8192 --require-noise`) | **medians within tip ×1.01; both captures noise-fail on the shared-host tail** — see below |

**B=1 TG (noise + ×1.01).** cap1 TG@4096 **5.173** / TG@8192 **5.283**; cap2 (retry)
TG@4096 **4.886** / TG@8192 **5.010** ms/tok. Medians straddle the LS9 tip reference
(4.921 / 5.168) and are **within tip ×1.01** (cap2 is *below* tip). Each capture
noise-**fails** only on whichever tail the shared-host jitter hits (cap1 @8k span 0.503;
cap2 @4k span 0.961) — the identical LS9 signature. **This task makes 0 edits to the B=1
fast path** (`forward_fast`/`forward_static` byte-identical to tip), so the guardrail's
protective intent is satisfied trivially: median perf unchanged, within ×1.01. One retry
used → STOP per budget. Not a FAIL. Raw: `evidence/tg_guardrail{,_retry}.{log,json}`.

**Same-session c16 board (leased GPU, sequential A/B; discard warmup, median of 5).**

| metric | omoe (tip, wins ON) | SGLang 0.5.15 (bf16) | omoe/SGLang |
|---|---:|---:|---:|
| **aggregate output tok/s** | **2753.80** | **4142.30** | **0.6648** |
| tpot_p50 (ms/step) | 4.977 | 3.469 | — |
| completed / failed | 448 / **0** | 656 / **0** | — |

- omoe accepted arm (`omoe3`, **2 warmups discarded** then 5): [2753.8, 2785.6, 2701.2,
  2796.6, 2731.7], median **2753.80**, **0 failed**, span 3.5%. **Reproduces LS9's 2798.18
  within 1.6%** (0.984×). `/health` confirmed all three wins ON (`retire_overlap`,
  `batch_rope_fused`, `attn_scale=[256,512,1024,2048]`). Accuracy PASS (sentinel 6/6,
  known 7/8, determinism 4/4, 0 transport errors). (A 1-warmup arm1 median 2499.3 was
  request-pipeline-ramp-contaminated under today's heavier host load — [2288..2804]; its
  steady tail 2737/2804 already matched the regime, so a clean 2-warmup re-run is the
  accepted baseline.)
- SGLang arm (exact LS3 launch `--dtype bfloat16 --mem-fraction-static 0.8
  --disable-radix-cache`): [4163.8, 4035.4, 4142.3, 4073.0, 4166.4], median **4142.30**,
  **0 failed**, span 3.2%. **Reproduces LS9's 4130.92 within 0.3%.** `server_info`:
  `dtype=bfloat16, quantization=None, kv_cache_dtype=auto→torch.bfloat16,
  attention_backend=trtllm_mha, bf16_gemm_backend=auto (F.linear/cuBLAS), page_size=64` —
  **fully BF16, paged KV** (re-confirms LS9: 0% precision gap).

**Parity 0.6648** (per-token 1.434× × occupancy 1.08×). The GPU-side per-token gap is
what this probe decomposes.

---

## 2. Kernel-aligned B=16 bf16 decode decomposition (both engines)

**Method (GPU-time under graph, not wall).** *omoe:* `scripts/profile_struct_gap_omoe.py`
drives the real served path (`ANE_LLAMA_DECODE_ATTN_SCALE=1` →
`BatchedGraphDecoder.capture` → `attn_scale_graphs`), CUDA-event times each bucket-graph
replay (authoritative total, no profiler overhead) and torch-profiler splits the served
**256-bucket** graph replay per kernel. *SGLang:* `scripts/profile_struct_gap_sglang.py`
fires 16 concurrent long requests → steady **B=16** decode (`serve.log`:
`#running-req: 16, cuda graph: True`), then `/start_profile num_steps=40 activities=[GPU]`
writes a chrome trace whose GPU-kernel device times are summed per kernel. Both engines'
per-kernel times are bucketed by the **identical** `scripts/struct_gap_classify.py` rule
(role-first priority; raw per-kernel tables kept for hand-verification). The CUDA-graph
was **not** opaque — every real kernel is named (nvjet, `fmhaSm100…PagedKvCausal`,
`store_kvcache`, `fused_add_rmsnorm`, `act_and_mul`, `fused_rope`).

Real VibeSys c16 context is short (prompt pool mean 15 words + ≤128 gen ⇒ per-row ctx
≤~183 < 256), so omoe's served step is **always the 256 bucket**. The omoe **CUDA-event
graph union@256 = 4.2915 ms/step** (min 4.282; matches LS9 4.260 within 0.7%); union@512
4.421, @1024 4.571, @2048 4.902. Numbers below are per-decode-step GPU self-time
(SGLang normalized by the 39 decode steps actually in the 40-pass window).

| category | omoe ms | SGLang ms | Δ (omoe−SGL) | mechanism |
|---|---:|---:|---:|---|
| **GEMM** (qkv/gate_up/down/o_proj/lm_head) | **2.969** | **2.963** | **+0.006 ≈0** | identical cuBLASLt `nvjet_sm100` + `splitKreduce` on both (LS6 §3 re-confirmed) |
| **KV write** | 0.377 | 0.090 | **+0.287** | omoe `index_put` ×2/layer into dense (B,max_len,n_kv,d) vs SGLang paged `store_kvcache` |
| **KV read materialize** | 0.197 | 0.000 | **+0.197** | omoe `direct_copy` ×2/layer: `k_buf.transpose(1,2)`→contig for cudnn SDPA; SGLang trtllm_mha reads pages natively (zero) |
| **act SwiGLU** | 0.357 | 0.149 | **+0.208** | omoe unfused `F.silu(gate)`+`*up`+2 residual adds vs SGLang fused `act_and_mul` |
| norm | 0.193 | 0.279 | −0.086 | omoe flashinfer `RMSNormKernel` vs SGLang `fused_add_rmsnorm` (folds the residual add in) |
| **attention** | 0.212 | 0.263 | −0.051 | omoe cuDNN SDPA over 256-bucket vs SGLang `trtllm_mha` paged @ctx~300 (411 µs @ctx~880) |
| rope | 0.072 | 0.110 | −0.039 | both fused; omoe flashinfer rope cheaper |
| sampling | 0.041 | 0.030 | +0.011 | omoe in-graph `reduce`/argmax vs SGLang flashinfer sampling |
| embed/copy/other | 0.025 | 0.040 | −0.015 | plumbing |
| **GEMM total** | **2.969** | **2.963** | ≈0 | — |
| **non-GEMM total** | **1.474** | **0.962** | **+0.512** | — |

**GEMM δ≈0 confirmed** (raw-kineto both, same method: 2.969 vs 2.963), so re-checking
occupancy/shape is unnecessary — the entire GPU-side per-token gap is non-GEMM.

**Where the ~0.51 ms/step non-GEMM gap lives (super-category roll-up):**

1. **KV management = +0.484 ms (≈95% of the net non-GEMM gap).** omoe's dense
   `(B,max_len,n_kv,d)` KV buffer forces (a) a scatter `index_put` **write** (0.377) and
   (b) a transpose→contiguous **read** materialization (0.197) to feed cudnn SDPA — total
   **0.574 ms** — vs SGLang's paged `store_kvcache` write + native-layout paged read =
   **0.090 ms**.
2. **Fusion (SwiGLU + residual/norm) = +0.122 ms.** omoe runs silu, `*up`, the 2 residual
   adds and rmsnorm as **separate** elementwise kernels (0.357+0.193=0.550); SGLang fuses
   into `act_and_mul` + `fused_add_rmsnorm` (0.149+0.279=0.428).
3. **omoe is already ahead** on attention (−0.051, LS8 256-bucket ≈ SGLang paged at the
   real short ctx) and rope (−0.039, LS7 fusion). Attention is **not** the gap.

Reconciliation caveat: SGLang's kineto sum (3.925 ms) slightly exceeds its wall TPOT
(3.469) from ~7% kernel-overlap inflation + the capture landing at ctx~300 (real workload
~150); the omoe CUDA-event union (4.292) is overhead-free. The **category deltas** are
robust (GEMM matches to 0.2%, KV/act/rope/norm are context-independent, attention is
context-matched); the union→TPOT residual (0.57 ms omoe host/framing) is the **host-sync
envelope LS5 already consumed** and is out of scope per the budget.

Raw: `evidence/omoe_decode_kernels.json`, `evidence/sglang_decode_kernels{,_ctx190}.json`,
`evidence/decode_comparison.txt`, `evidence/sglang/{server_info,running_req*}.json/txt`.

---

## 3. Reachability + guard-safe surface per category

Guard roots for `omoe/model_llama.py` (`orchestrate/guard.py`): `linear`, `_llama_rmsnorm`,
`_llama3_inv_freq`, `Llama.__init__/._cos_sin/._attn/.forward/.forward_batched` are frozen;
**`forward_static_batched` body, `graph_decode.py`, and `omoe/backends/*` are editable**
with **function-local imports only** (no module-level/ambient/`__init__` change — the
auto-merge supervisor runs `--warnings-as-errors`). All levers must be CUDA-graph-capturable
and pass `gate_llama` (98% top-1). c16 ceiling uses the LS6/LS9 gain formula
`0.781 × Δms / TPOT(4.977)` (≥0.50 ms/step ≈ 7.8% c16; 5% c16 ≈ 0.319 ms/step).

| category (Δ ms) | concrete guard-safe change | surface exists? | ceiling (ms / c16%) | clears bar? |
|---|---|---|---:|---|
| KV write (+0.287) | **combined-KV single write** (`[k\|v]` in one `index_copy`); `kv_buf` is **already plumbed into `forward_static_batched`** but `del`'d ("no combined path on Llama yet"); Qwen uses it (`use_combined_kv`) | **YES** (editable body, function-local) | **~0.18 / ~2.8%** | no |
| KV read (+0.197) | drop the transpose→contig copy: either KV **layout reorg** to `(B,n_kv,max_len,d)` (moves cost to a strided write — uncertain net) or a **paged/flashinfer native-layout decode-attention** read | reorg editable but **net uncertain**; native paged read = architecture | ≤0.197 realized ~0 (reorg) | **no / architecture** |
| act SwiGLU (+0.208) | **fused `silu_and_mul`** — `omoe/backends/mlp.py` already has `sgl_swiglu`/`flashinfer_swiglu` behind `ANE_MLP_BACKEND` (default `torch`, unfused) | **YES** (backend exists, default-off) | **~0.078 / ~1.2%** | no |
| residual+norm (part of +0.122) | **`fused_add_rmsnorm`** (`omoe/backends/sgl_jit_aot.py` + `flashinfer.fused_add_rmsnorm`, importable) to fold the 2 residual adds into the norm read | **YES** (backend exists; `_cand_norm` candidate path editable, `_llama_rmsnorm` oracle untouched) | **~0.03–0.12 / ~0.5–1.9%** (needs gate re-val) | no |
| attention (−0.051, omoe ahead) | add a **128 bucket** to `ANE_DECODE_ATTN_SCALE_SIZES` for the real ctx~90–150 | YES (config/`graph_decode.py`) | ~0.06 / ~0.9% (absolute, not gap-closing) | no |
| rope (−0.039) / sampling (+0.011) / GEMM (≈0) | — | — | below bar | no |

**Architecture-level (irreducible guard-safe at bf16).** The KV-**read** materialization
(0.197) and the residual paged-**write** efficiency (combined-KV ~0.18 still ≫ SGLang
`store_kvcache` 0.090, gap ~0.12) are consequences of SGLang's **paged-KV memory layout +
`trtllm_mha`** paged decode kernel. omoe's dense-buffer + cudnn-SDPA design cannot avoid
the read materialization guard-safe; adopting paged KV requires page-table management + a
native-layout paged decode-attention kernel (omoe's existing `ANE_BATCHED_ATTN=flashinfer`
ragged path was measured ~6× slower for these shapes and needs a B=16 continuous-batch
correctness proof). **~0.32 ms/step of the 0.512 non-GEMM gap is architecture-level.**

---

## 4. Deliverable — ranked reachable sub-levers, named bundle, irreducibility verdict

**Ranked reachable guard-safe sub-levers (each with ceiling):**

1. **combined-KV write** — ~**0.18 ms / ~2.8% c16**. Surest: `kv_buf` already plumbed into
   `forward_static_batched`; mirrors the merged Qwen `use_combined_kv`. Function-local, no
   frozen/ambient change; algebraically identical (same values, one kernel).
2. **fused `silu_and_mul`** — ~**0.078 ms / ~1.2% c16**. `omoe/backends/mlp.py` already
   wires it behind `ANE_MLP_BACKEND`; flip/route in `forward_static_batched`. 1-ULP,
   gate-checkable.
3. **`fused_add_rmsnorm`** (residual+norm) — ~**0.03–0.12 ms / ~0.5–1.9% c16**. Backend
   exists; folds the 2 residual adds into the candidate norm read. Needs `gate_llama`
   re-validation (fusion numerics; `_llama_rmsnorm` oracle stays untouched).
4. **sub-128 attention bucket** — ~**0.06 ms / ~0.9% c16**. Config-only; absolute headroom,
   not gap-closing (omoe already ≈ SGLang on attention).

**No single guard-safe sub-lever clears ≥0.50 ms/step** (largest = combined-KV write ~0.18)
**or ≥5% c16.**

**Named bundle for one consumer — `kv-write-swiglu-norm-attn-fusion-bundle`:** combined-KV
write + fused `silu_and_mul` + `fused_add_rmsnorm` + sub-128 bucket. **Optimistic
full-removal ceiling ≈ 0.37 ms/step ≈ 5.9% c16** — it only **borderline** clears the ≥5%
c16 consumer bar, and these are upper bounds: the LS9 cutedsl precedent realized ~⅓ of a
naive estimate, and #3 needs a gate proof. **Recommendation:** scope one consumer on the
top-2 lowest-risk, algebraically-clean levers first — **combined-KV write + fused
`silu_and_mul` (ceiling ~0.26 ms / ~4.1% c16)** — and measure c16 before committing the
full bundle; if that A/B lands ≥3% c16 it justifies adding #3/#4 to reach the 5% bar.

**Irreducibility verdict (the decisive part).** The **single largest** structural gap
category — **KV management, +0.484 ms/step (95% of the net non-GEMM gap)** — is dominated
by SGLang's **paged-KV + `trtllm_mha`** architecture. Its guard-safe-reachable portion is
only the combined-KV **write** (~0.18 ms); the KV-**read** transpose-materialization
(~0.197 ms) and the paged-write efficiency (~0.12 ms) — **~0.32 ms/step total** — are
**architecture-level irreducible for omoe guard-safe at bf16**: they require paged KV
memory + a native-layout paged decode-attention kernel that omoe cannot adopt without a
reference/KV-management change and a B=16 correctness proof. This returns the
**park-vs-fp8** decision to the owner: at bf16 the reachable guard-safe bundle sits right
at the 5% c16 edge on optimistic estimates, while the durable remainder is SGLang's paged
architecture, not a portable bf16 kernel swap. (fp8 weight-quant on the two dominant GEMMs
remains the only lever that moves the 67%-GEMM step — gated, owner Phase-5, out of scope
here.)

---

## 5. Verdict, cost, files

**`STOP` — measurement complete, not a rejection.** `default_on: false`,
`win_bar_met: false`, `strategic_merge: false`, `sla_target:` blank. Not WIN/ENABLE
(nothing merges). Not FAIL: exclusivity, smoke, gate, negative control all GREEN; B=1 TG
medians GREEN within tip ×1.01 (documented shared-host tail miss, 0 B=1-path edits); no
protected/optimization surface touched.

Evidence that would reopen a lever: (i) a same-session c16 A/B of the top-2 bundle
(combined-KV write + fused `silu_and_mul`) landing ≥3% c16 — promotes the full bundle to a
scoped consumer; (ii) a faithful B=16 paged/native-layout decode-attention A/B — unlocks
the ~0.32 ms architecture-level KV residual; (iii) a faithful Llama B=16 **fp8** weight-quant
A/B on gate_up+down — the only lever on the 67% GEMM step (owner Phase-5).

| budget item | used | contract |
|---|---:|---:|
| wall | ~2.9 h | ≤4 h |
| optimization candidates / product-source edits | **0 / 0** | 0 / 0 |
| omoe timeline captures | 1 (offline role/kernel) | ≤2 |
| SGLang timeline captures | 2 (ctx~880 + matched ctx~300 retry) | ≤2, 1 retry |
| c16 server arms | omoe 2 (1 ramp + 1 clean) + SGLang 1 | ~1+1 |
| positive gate / negative control | 1 / 1 PASS | both PASS |
| fp8 / quant entered | **no** | forbidden |

**Worker-owned commit (this branch):** `scripts/struct_gap_classify.py` (shared kernel→role
classifier), `scripts/profile_struct_gap_omoe.py`, `scripts/profile_struct_gap_sglang.py`,
`scripts/struct_gap_compare.py` (all measurement-only; no product import).
**Orchestrator-owned (untracked):** this `RESULT.md` and all
`runs/llama31-b200-serve-struct-gap-probe/evidence/**`.

TASK-DONE llama31-b200-serve-struct-gap-probe
