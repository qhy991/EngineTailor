---
slug: llama31-b200-serve-postattn-scoreboard
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 2798.18
metric_after: 2798.18
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: Fresh same-session board omoe 2798.18 vs SGLang 4130.92 tok/s = 0.677 parity; post-attention B16 step is now GEMM-dominated (67%, gate_up+down 49.5%), attention collapsed 0.821->0.174 ms/step and RoPE 0.858->0.068 via the two merged wins; no bf16 role clears the >=0.50 ms/step / >=5% c16 bar with a guard-safe surface (cutedsl TGV on qkv+o_proj realizes only 0.20 ms/step / ~+3.3% c16, bit-exact) so bf16 structural levers are exhausted; SGLang ran FULLY bf16 (no fp8/quant) so ~0% of the 32.3% shortfall is precision and ~100% is structural (per-token decode 1.40x + occupancy 1.06x).
---

# RESULT — Phase-6 post-attention scoreboard + re-attribution + fresh SGLang anchor

Task `llama31-b200-serve-postattn-scoreboard` (campaign
`llama31-8b-b200-serve-structural` Task 6, backlog **LS9**, cell 10, floor
Phase 6), 2026-07-24.

**Disposition: `STOP` (measurement complete, not a rejection).** This is a
measurement/report task — **0 optimization candidates, no default-path change,
no merge.** Product code is unchanged; the one worker-owned commit adds a
profiling helper (`scripts/profile_postattn_roles.py`) and refreshes the tip
scoreboard doc. It delivers the four required artifacts:

- **(a)** a fresh same-session omoe-vs-SGLang exact c16 board with the parity
  ratio (§2): **omoe 2798.18 / SGLang 4130.92 = 0.6774**;
- **(b)** the re-derived post-attention B=16 decode role table with GPU-time
  ms/step and share (§3): the step is now **GEMM-dominated (67%)**;
- **(c)** the single-largest-remaining-bf16-lever determination (§4): **no bf16
  role clears the ≥0.50 ms/step or ≥5% c16 bar with a guard-safe surface** — the
  cutedsl TGV opt-in realizes only **0.20 ms/step / ~+3.3% c16** (bit-exact), so
  the **bf16 structural levers are exhausted**;
- **(d)** the precision decomposition (§5): the fresh SGLang anchor ran **fully
  bf16** (hard evidence), so **~0% of the 32.3% shortfall is precision and ~100%
  is structural**.

Per the objective's constraint I do **not** declare saturation or close the cell
from this scoreboard alone. `verdict: STOP` = the audit is complete.

Commit: `3b9ce8f31a821bacd8cfdcb507ef83666f9407d1` (task base == tip; **no source
edits to any product/optimization surface**). Branch
`task/llama31-b200-serve-postattn-scoreboard`.

---

## 0. Contract, memory, evidence integrity

`.task-contract.json` was read first: a complete v1 contract, `warnings: []` — no
target/benchmark/metric-direction/repeats/budget/gate field needed legacy
inference. `source_sha256` matches the compiled contract. The benchmark
(`4a620ebc…`) and accuracy checker (`b36b0c12…`) SHA256s are **identical** to
those recorded in `runs/llama31-b200-serve-final-scoreboard/RESULT.md`, so the
reused VibeSys c16 + accuracy method is byte-for-byte the same.

Memory consulted: `recipes/INDEX.md` (decode-attention-context-bucket-graph WIN,
attention-decode-kernel-swap ANTI, kv-write-fusion-combined-buffer WIN,
qk-norm-rope-fusion CONDITIONAL, gemm-swiglu-epilogue-fusion, projection-weight-fusion
CONDITIONAL), `EXPERIENCE.md` (qwen3-4b fp8 = STOP at the 98% B=16 gate edge — the
governing prior for a Llama fp8 reopen), and the two named reference RESULTs
(LS6 pre-attention role table + method; LS3 final-scoreboard SGLang launch +
board format). Skills: `.agents/skills/omoe-profiling/SKILL.md`,
`.agents/skills/nsys-omoe/SKILL.md` (live-wall → op-role → graph-union altitude).

---

## 1. Baseline correctness + guardrails

**GPU lease / exclusivity.** Leased device `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`
== `0`), UUID **`sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`**. I never inspected
or selected another GPU. A neighboring lease ran a bursty RL rollout on the
**other** physical GPU (index 2, UUID `GPU-df8b1d78…`, 63 GiB ray actor + vLLM
worker) — untouched by me, but its shared-host CPU/PCIe contention (loadavg ~36)
is the documented source of the TG@8k tail and one SGLang board dip below. Every
pre-boot and post-shutdown snapshot on the leased UUID had **0 MiB / no compute
process**; both server arms and the profiler ran with the leased GPU exclusive.

**Environment** (`evidence/env-manifest.txt`): conda `sglang`; python 3.12.13;
torch 2.11.0+cu130 (CUDA 13.0); B200 sm_100; flashinfer 0.6.12, sglang 0.5.15,
sgl_kernel 0.4.4, triton 3.6.0, deep_gemm 0.1.4. Weights bf16 at the fixed path;
`config.json` `torch_dtype=bfloat16`, `quantization_config=None`.

| check | result |
|---|---|
| `python -m omoe.smoke` | **PASS** (before, after each edit, and final — all imports + op harness + recipe schemas) |
| `python -m omoe.gate_llama 128` | **GATE PASS** — top-1 127/128 = **99.2%** (bar 98%); B=4 distinct 64/64 = 100%; prefix KV reuse OK; "Paris" probe OK |
| `python -m omoe.gate_llama 128 --negative-control` | **CONTROL PASS** — convicts the broken kernel (B=1 89.1%, B=4 92.2%, both REJECTED) |
| B=1 TG guardrail (declared) | **medians GREEN (within tip ×1.01); raw @8k span noise-invalid on both captures** — see below |

**B=1 TG guardrail (noise + ×1.01).** Command exactly as declared
(`bench_llama --pp= --tg 4096,8192 --decode 128 --path fast --repeats 5
--noise-pct 1 --noise-ms 0.3 --require-noise`).

| context | capture 1 median | capture 2 (retry) median | tip ×1.01 ref | perf | noise |
|---:|---:|---:|---:|---|---|
| TG@4096 | **4.9238** ms/tok | **4.9392** ms/tok | ~4.97 (tip 4.921) | **GREEN** (×1.004) | span 0.090 / 0.100 → **OK** |
| TG@8192 | **5.1031** ms/tok | **5.0778** ms/tok | ~5.22 (tip 5.168) | **GREEN** (×0.983–0.987) | span 0.702 / 1.145 → **FAIL** |

Both captures noise-**failed** on the **TG@8k tail only** (isolated max samples
5.73 / 6.01 / 6.22 ms; TG@4k is clean both times). The **medians are rock-stable
across both captures** (Δ ≤ 0.5%) and **within tip ×1.01**. Root cause: shared-host
jitter from the neighbor lease's RL rollout hitting TG@8k's longer per-token host
residency (TG@4k, shorter host residency, escapes it). **This task makes 0 edits
to the B=1 fast path** (`forward_fast`/`forward_static` byte-identical to tip), so
the guardrail's protective intent — detect a B=1 regression from my change — is
satisfied trivially: median performance is unchanged and within ×1.01. Per the
budget ("one invalid capture retried once then STOP") I used my one retry and
STOPPED retrying TG. This is **not** a FAIL (median perf GREEN, 0 protected-surface
edits); it is a documented noise-budget miss on a shared box. Raw:
`evidence/tg_guardrail{,_retry}.json`.

---

## 2. Fresh same-session exact c16 board (omoe vs SGLang)

Sequential same-GPU A/B on the one leased GPU. Each arm: boot → `/health`
(omoe) / `/health_generate` + `/server_info` (SGLang) → VibeSys accuracy (require
PASS) → **1 discarded warmup** → **5 retained literal c16 runs** → clean shutdown
→ prove idle. Literal client command per the contract
(`benchmark.py --concurrency 16 --duration 20 --max-tokens 128 --temperature 0`).

**omoe** launched exactly as required: `python -m omoe.serve_openai --arch llama
--host 127.0.0.1 --port 18133 --capacity 16 --max-len 2048`. `/health` confirmed
**all three wins default-ON**: `retire_overlap=true`, `batch_rope_fused=true`,
`attn_scale=true` with `attn_scale_buckets=[256,512,1024,2048]`
(`evidence/omoe/health_initial.json`). Accuracy PASS (sentinel 6/6, known 7/8=88%
≥75%, determinism 4/4, 0 transport errors).

**SGLang 0.5.15** launched with the exact LS3 command: `python -m
sglang.launch_server --model-path $ANE_MODEL_DIR --host 127.0.0.1 --port 18133
--dtype bfloat16 --mem-fraction-static 0.8 --trust-remote-code
--disable-radix-cache`. Accuracy PASS (6/6, 8/8, 4/4, 0 errors).

### Board (per-column independent medians of 5; warmup discarded)

| metric | omoe (tip, wins ON) | SGLang 0.5.15 (bf16) | omoe/SGLang |
|---|---:|---:|---:|
| **aggregate output tok/s** | **2798.18** | **4130.92** | **0.6774** |
| request tok/s (req/s) | 21.861 | 32.273 | 0.6774 |
| completed / failed (median) | 448 / **0** | 656 / **0** | — |
| TTFT p50 / p99 (ms) | 78.4 / 404.5 | 42.4 / 341.9 | — |
| TPOT p50 / p99 (ms) | 4.859 / 7.325 | 3.480 / 3.593 | — |
| discarded warmup (tok/s) | 1687.7 | 3837.2 | — |

- **omoe** 5 runs: [2677.0, 2798.2, 2905.0, 2847.1, 2773.8], median **2798.18**,
  **0 failed** all runs. Steady runs 1–4 reproduce within 4.7%; run 0 (2677) is
  the documented request-pipeline ramp (same behavior LS3/LS6 recorded). This is
  the **~2742 accepted regime** (+2.0% vs the LS8 headroom-cited 2741.7 — the tip
  reproduces, slightly better).
- **SGLang** accepted arm (retry): [4122.2, 4157.9, 4130.9, 3839.0, 4203.4],
  median **4130.92**, **0 failed**. 4/5 runs within ~2%; r3 (3839) is a single
  host-contention dip. The first arm (attempt1, preserved
  `evidence/sglang/attempt1/`) had median 4171.5 (parity 0.671) but a 19% span
  from two contention dips → I used my one board-arm retry for a cleaner arm.
  Both attempts and the LS3 anchor (4196.6) agree within ~1.6%.

**Parity ratio omoe/SGLang = 0.6774** (gap 1332.7 tok/s, **32.26% shortfall**).
This is above the LS8 headroom-cited ~0.65× because the three merged wins moved
omoe to 2798 while my SGLang median sits slightly under the pristine 4196.6.
Both servers shut down clean (GPU 0 → 0 MiB, no compute proc, port closed); raw
JSONs `evidence/{omoe,sglang}/c16_r{0..4}.json`. The dated board is written to
`docs/TIP-SCOREBOARD-llama31-8b-b200.md`.

---

## 3. Post-attention B=16 decode role table (re-derived on the current tip)

**Why re-derived.** The LS8 attention-context-bucketing WIN
(`ANE_LLAMA_DECODE_ATTN_SCALE`, default-ON, serve-scoped) makes the B<64 served
decode graph bucket the whole step to the real live context (256/512/1024 +
max_len fallback) instead of reading the full max_len=2048 KV behind a mask. Plus
the LS7 batched-RoPE-fusion WIN (`ANE_LLAMA_BATCH_ROPE_FUSED`, default-ON) folds
the per-layer RoPE into one fused flashinfer kernel. Both post-date the LS6
pre-attention table, so every share had to be re-expressed on the (smaller) step.

**Method (reuses LS6 `profile_postoverlap_roles.py`).** New helper
`scripts/profile_postattn_roles.py` drives the real served
`BatchedGraphDecoder.capture` with `ANE_LLAMA_DECODE_ATTN_SCALE=1`, which captures
the same `attn_scale_graphs=[(256,g),(512,g),(1024,g),(2048,g)]` the served
overlap path dispatches. It (1) CUDA-event times **each bucket graph union** over
160 steady full-B16 replays, (2) Kineto-splits an eager step for kernel naming,
(3) micro-probes each role's GPU self-time at the served shapes — **using the
served FUSED batched RoPE** (not the LS6 unfused `rope_ref`) and attention at each
key length. Two captures (the ≤2 budgeted timeline captures); numbers below are
their medians. Raw: `evidence/roles/roles_cap{1,2}.json`,
`evidence/roles/fused_rope_micro.log`.

### Graph GPU union per bucket (160 replays, exclusive, CUDA-event)

| bucket | union ms/step | notes |
|---:|---:|---|
| **256 (served, real ctx ≤191)** | **4.260** | the representative served step |
| 512 (after a row crosses 255) | 4.375 | +0.115 vs 256 |
| 1024 | 4.547 | |
| 2048 (full max_len = LS6-equivalent) | 4.885 | |

**Under-graph attention saving (union@2048 − union@256) = 0.625 ms/step**, matching
the LS8 recipe's focused 0.611 ms/step (4.872→4.261). The served step
(4.260 ms/step graph union) vs the LS6 union (5.460 full-max_len, unfused RoPE):
the two merged wins shaved **−1.20 ms/step** off the decode GPU union.

### Role table (median of 2 captures, GPU self-time, served 256 bucket)

| role | ms/step | % union@256 | vs LS6 (pre-attention) | kernel (M=16) |
|---|---:|---:|---|---|
| **gate/up GEMM** | **1.334** | **31.3%** | 1.345 (≈flat) | cuBLASLt `nvjet_sm100_tst_256x16…` |
| **down GEMM** | **0.776** | **18.2%** | 0.790 (≈flat) | cuBLASLt `nvjet_…splitK` + `splitKreduce` |
| o_proj GEMM | 0.349 | 8.2% | 0.349 (flat) | cuBLASLt `nvjet_sm100_tst_32x64…TNN` |
| KV write | 0.252 | 5.9% | 0.252 (flat) | `index_put` ×2/layer |
| qkv GEMM | 0.236 | 5.5% | 0.236 (flat) | cuBLASLt `nvjet_sm100_tst_64x16…TNT` |
| SiLU (act) | 0.184 | 4.3% | 0.183 (flat) | fused `silu`×`up` |
| RMSNorm | 0.177 | 4.2% | 0.177 (flat) | flashinfer `RMSNormKernel` |
| **attention + mask** | **0.174** | **4.1%** | **0.833 → 0.174 (−0.66, bucketed)** | cuDNN flash SDPA over 256 keys |
| lm_head GEMM | 0.160 | 3.8% | 0.160 (flat) | cuBLASLt `nvjet` (M=16,N=128256) |
| **RoPE** | **0.068** | **1.6%** | **0.858 → 0.068 (−0.79, fused)** | 1 fused flashinfer `apply_rope_with_cos_sin_cache`/layer |
| residual adds + argmax/feedback + embed + mask | 0.550 | 12.9% | 0.274 (grew: absorbs the fused-RoPE eager-vs-graph attribution slack) | vectorized add + argmax |
| **GEMM total** | **2.855** | **67.0%** | — | five cuBLASLt nvjet kernels |

### How the shares shifted (the whole point)

- **The step is now overwhelmingly GEMM-bound: five GEMMs = 2.855 ms/step = 67%
  of the union** (gate/up + down alone = 49.5%). In LS6 the four attention-side
  roles (attention 0.833 + RoPE 0.861) were 31% of the union and rivaled the
  GEMMs; the two merged wins **collapsed attention 0.833→0.174 (−0.66) and RoPE
  0.858→0.068 (−0.79)**, so the residual step is dominated by the memory-bound
  BF16 decode projections that LS6 §3 already proved are at SGLang's cuBLASLt
  choice.
- **Attention** is now the **8th** role (was 3rd), tied with RMSNorm; **RoPE** is
  the **smallest** role (was 2nd). The two levers LS6 nominated/anticipated are
  spent and no longer move the step.
- Non-attention/RoPE roles are byte-identical kernels to LS6 (they do not depend
  on key length or the RoPE fusion), and re-measure flat — confirming the method.

---

## 4. Remaining-lever determination (the decisive deliverable)

Bar for a next consumer WIN: **≥0.50 ms/step decode saving OR ≥5% exact c16**,
with a **guard-safe surface** (`orchestrate/guard.py`). Evaluated per role on the
**current** step:

| role | ms/step | guard-safe surface? | clears the bar? |
|---|---:|---|---|
| gate/up GEMM | 1.334 | wiring surface exists (function-local backend swap) but **no faster bf16 kernel** | **NO** — at SGLang cuBLASLt nvjet (LS6 §3), memory-bound (~235 MB/step ≈ roofline); cutedsl **rejects** it (N=28672 > 12288) |
| down GEMM | 0.776 | same | **NO** — cuBLASLt nvjet, memory-bound; cutedsl **rejects** it (K=14336 > 6144) |
| o_proj + qkv GEMM | 0.349 + 0.236 = **0.585** | function-local `--bf16-gemm-backend cutedsl`-style swap in `forward_static_batched` (guard-safe, mirrors the merged RoPE reland) | **measured below** |
| attention + mask | 0.174 | editable graph-capture layer | **NO** — already bucketed (LS8); further exact-length buckets save <0.174 |
| KV write | 0.252 | editable method (combined-KV) | **NO** — below 0.50 even halved |
| RoPE / SiLU / RMSNorm / lm_head | ≤0.184 each | — | **NO** — all far below the bar |

### The cutedsl TGV tcgen05 opt-in — **realized measurement** (LS6's open question)

I benchmarked SGLang 0.5.15's `sglang.jit_kernel.cutedsl_bf16_gemm` (the CuTe-DSL
TGV tcgen05 kernel `--bf16-gemm-backend cutedsl` routes to) vs cuBLAS `F.linear`
at the exact decode M=16 shapes (`evidence/roles/cutedsl_probe.log`).
`use_cutedsl_bf16_gemm(16,N,K)` accepts **qkv (N=6144,K=4096)** and **o_proj
(N=4096,K=4096)**; it **rejects gate_up** (N>12288) and **down** (K>6144),
confirming LS6.

| proj | cuBLAS µs | cutedsl µs | speedup | maxΔ |
|---|---:|---:|---:|---:|
| qkv (6144,4096) | 7.39 | 6.24 | 1.18× | **0 (bit-exact)** |
| o_proj (4096,4096) | 10.89 | 5.81 | 1.88× | **0 (bit-exact)** |
| gate_up / down | 42.03 / 24.85 | rejected | — | — |

**Realized decode saving = (18.29 − 12.05) µs × 32 layers = 0.1996 ms/step**
(bit-exact, maxΔ=0). c16 ceiling (GPU-bound throughput-gain formula
`0.781 × 0.1996 / 4.859`, matching LS6): **~+3.3% c16**.

**Verdict: it clears NEITHER bar** — 0.20 ms/step < 0.50 ms/step, and ~+3.3% < 5%
c16. (It also fails the alternate "≥0.50 ms/step decode saving plus ≥3% c16" arm.)
It is a real, bit-exact, guard-safe partial, but sub-bar.

### Conclusion: **bf16 structural levers are exhausted at the headline bar.**

The only roles large enough in size to clear ≥0.50 ms/step are **gate/up (1.334)
and down (0.776)**, and they have **no reachable bf16 surface** — both are already
on SGLang's own cuBLASLt nvjet kernel choice (LS6 §3, re-confirmed: SGLang's
`bf16_gemm_backend=auto` → `F.linear` → the identical nvjet kernels), memory-bound
at M=16, and outside cutedsl's eligible shape window. The single largest
**reachable** bf16 lever with a guard-safe surface is the cutedsl TGV opt-in on
qkv+o_proj at **0.20 ms/step / ~+3.3% c16** — sub-bar. Every other role is
≤0.252 ms/step. **No bf16 structural lever clears the bar on the current step.**
Only a **precision** change (fp8/quant) can cut the memory traffic of the two
dominant GEMMs — out of scope here (owner reopen, §5).

---

## 5. Precision decomposition of the residual gap

The task framed this as "quantify where SGLang runs fp8/quant while omoe runs
bf16." **The fresh SGLang anchor runs no fp8/quant** — hard evidence from
`evidence/sglang/server_info.json` + `serve.log`:

- `dtype='bfloat16'`, `quantization=None`, `modelopt_quant=None`;
- `bf16_gemm_backend='auto'` → `F.linear`/cuBLAS (the **identical** nvjet kernels
  omoe uses, LS6 §3), **not** cutedsl;
- `attention_backend='trtllm_mha'` runs bf16;
- `kv_cache_dtype='auto'` → log: **"KV Cache … dtype: torch.bfloat16"**;
- model `config.json`: `torch_dtype=bfloat16`, `quantization_config=None`.

**So the measured board is a same-precision (both BF16) comparison.**
Decomposition of the 32.26% shortfall:

- **Precision contribution ≈ 0%.** SGLang uses no lower precision at any of
  GEMM / attention / KV; it cannot be the source of the measured gap.
- **Structural contribution ≈ 100%.** The 1/0.6774 = **1.476× throughput gap
  factors cleanly into 1.396× per-token (TPOT 4.86 vs 3.48 ms) × 1.058× batch
  occupancy** (measured aggregate/`(16/tpot)` = omoe 85.0% vs SGLang 89.9%). The
  per-token factor dominates and is structural at bf16: the decode BF16 GEMMs are
  the identical cuBLAS nvjet kernels on both engines (§3/§4, LS6 §3), so the
  1.40× per-step difference comes from SGLang's **paged `trtllm_mha` decode
  attention** (reads only real KV pages vs omoe's SDPA over a 256-key masked
  bucket), **paged KV management**, and **tighter intra-step kernel scheduling**;
  the residual 1.06× is SGLang's overlap scheduler filling the batch marginally
  fuller. None of these is precision.

**fp8 as a FUTURE omoe lever (Phase-5 reopen, not the measured gap).** Because the
current step is 67% memory-bound bf16 GEMM, the one precision lever that could
move the headline is **fp8 weight quantization on gate/up + down** (the two roles
above the size bar with no bf16 surface). Rough ceiling: fp8 weights ~halve the
dominant weight-load traffic; a ~40% GEMM-time cut would save ~1.0–1.2 ms/step →
TPOT ~4.86→~3.7 → c16 ~+30% → parity ~0.88 — necessary but likely **not
sufficient** for parity, because the ~1.06× occupancy and part of the attention
structural gap remain. And it is **gated**: the objective requires a Llama-specific
B=16 fp8 gate, and the governing prior (`EXPERIENCE.md`, qwen3-4b fp8) is **STOP**
— the fp8 B=16 argmax sits right on the 98% floor (497–501/512), so a Llama fp8
port needs its own faithful-at-98% proof before it is a WIN. This is evidence for
an owner Phase-5 decision, **not** implemented here.

---

## 6. Verdict, cost, files

**`STOP` — measurement complete, not a rejection.** Product defaults unchanged;
`default_on: false`, `win_bar_met: false`, `strategic_merge: false`, `sla_target:`
blank. Not a WIN/ENABLE (nothing merges). Not a FAIL: exclusivity, smoke, gate,
negative control all GREEN; the B=1 TG guardrail medians are GREEN within tip
×1.01 (only the shared-host @8k tail missed the noise budget, with 0 B=1-path
edits); no protected/optimization surface was touched.

Evidence that would reopen a lever: (i) a faithful-at-98% Llama B=16 **fp8**
weight-quant A/B on gate/up+down (the only ≥0.50 ms/step roles) — owner Phase-5;
(ii) if a future workload pushes real context toward max_len, the attention
bucket saving shrinks and the table shifts. The cutedsl TGV opt-in is a
bit-exact but sub-bar (0.20 ms/step) partial — reopen only if stacked with other
qkv/o_proj savings to jointly clear the bar.

| budget item | used | contract |
|---|---:|---:|
| wall | ~1.7 h | ≤4 h |
| optimization candidates / product-source edits | **0 / 0** | 0 / 0 |
| c16 server arms (omoe + SGLang) | 2 (+1 SGLang board retry) | 1+1, ≤1 retry |
| retained c16 samples / discarded warmups | 10 / 2 | 5 per arm / 1 per arm |
| omoe steady-full-B16 timeline captures | **2** | ≤2 |
| TG guardrail attempts / retries | 2 / 1 | ≤1 retry |
| positive gate / negative control | 1 / 1 PASS | both PASS |
| fp8 / quant entered | **no** | forbidden |

**Worker-owned commit (this branch):** `scripts/profile_postattn_roles.py` (new
profiling helper) + `docs/TIP-SCOREBOARD-llama31-8b-b200.md` (dated post-attention
serving board refresh). **Orchestrator-owned (untracked):** this `RESULT.md` and
all `runs/llama31-b200-serve-postattn-scoreboard/evidence/**`.

TASK-DONE llama31-b200-serve-postattn-scoreboard
