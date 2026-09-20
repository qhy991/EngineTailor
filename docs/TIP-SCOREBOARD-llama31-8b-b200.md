# TIP scoreboard — Llama-3.1-8B-Instruct @ 1×B200

**Model:** `meta-llama/Llama-3.1-8B-Instruct` (weights obtained from the ungated
`NousResearch/Meta-Llama-3.1-8B-Instruct` mirror because the official repo is
gated 401 with no `HF_TOKEN` on this box; official shard-hash equivalence was
not independently established).
**Path on disk:** `$HOME/ane-data/models/Llama-3.1-8B-Instruct`
(the canonical `$DATA/models/` is root-owned / not writable).
**HW:** NVIDIA B200, sm_100, 178 GiB. **Weights:** BF16; the current omoe
serving policy selectively uses block-scaled FP8 for decode `gate_up,down`,
while SGLang is BF16. **Batch:** B=1 for PP/TG; capacity/concurrency 16 for
HTTP serving. **Latest update:** 2026-07-28. **sglang:** 0.5.15. **torch:**
2.11.0+cu130 / CUDA 13.0.

**Environment manifest:** `b200-llama31-8b-ls9-c16-partial-20260725`
([index](../paper/ENVIRONMENT-INDEX.md) ·
[JSON](../paper/manifests/b200-llama31-8b-ls9-c16-partial-20260725.json)).
The latest valid HTTP authority is LS19 **3464.807 vs 4171.200 =
0.83064994×** on the LS18R product tip (2026-07-28). LS21 is an archived
invalid-board audit and does not replace it. LS16 **3103.12 vs 4156.70 =
0.747×** and LS9 **2798.18 vs 4130.92** remain historical ladder anchors.

This began as the Phase-0 bring-up board for omoe's second model family. The
Llama-compatible CUDA-graph runtime is now **merged and default-ON** for B=1
decode; `ANE_LLAMA_DECODE=eager` restores the preserved baseline. SGLang
remains the external reference engine (CUDA graph + paged decode). A fresh
exclusive same-GPU rerun now establishes **TG parity at both 4k and 8k**.

**Recovery status (2026-07-22):** the table below preserves the original
Phase-0 measurement, but its exact values are provisional. Independent reruns
confirmed the direction while exceeding the task's 0.5% / 0.3 ms noise budget,
and the original archive contains no raw per-repeat samples. Do not use these
numbers as an optimization acceptance baseline; rerun with `--json-out` under
an exclusive GPU lease first.

## B=1 bf16 board (median of 5)

| metric | omoe (eager) | SGLang 0.5.15 | omoe relative throughput |
|---|---|---|---|
| PP@4k (prefill 4096 tok, ms) | 63.32 | 46.68 | 0.74x |
| PP@8k (prefill 8192 tok, ms) | 132.53 | 99.25 | 0.75x |
| TG@4k (ms/tok) | 21.07 (47.5 t/s) | 4.49 (222.7 t/s) | 0.21x |
| TG@8k (ms/tok) | 20.43 (49.0 t/s) | 4.52 (221.1 t/s) | 0.22x |

The final column is `omoe tok/s / SGLang tok/s` (equivalently inverse latency),
not `omoe latency / SGLang latency`.

SGLang prefill numbers are the warm (2nd) `one_batch` run; the cold run pays
graph capture. omoe TG uses the eager per-token candidate path (fused flashinfer
RMSNorm + causal-SDPA prefill), no CUDA graph.

## Exclusive decode attribution (campaign L0)

The provisional wall board is still not an acceptance baseline, but a clean
steady-state Nsight Systems capture now qualifies the first optimization lever.
On exclusive GPU0, both 4k and 8k traces cover 16 post-warmup decode steps:

| metric | TG@4k | TG@8k |
|---|---:|---:|
| trace wall (ms/token) | 23.292 | 29.716 |
| summed GPU kernels (ms/token) | 7.553 | 9.723 |
| GPU busy | 32.43% | 32.72% |
| kernels / token | 1,132 | 1,132 |
| explicit launch API residence (ms/token) | **5.733** | **7.846** |

The launch residence is the conservative static-graph ceiling used to unblock
L1. It excludes memcpy and all synchronization residence and is still
24.6–26.4% of trace wall. Independent owner verification on exclusive GPU2:
guard PASS, smoke PASS, `omoe.models.llama.gate` 126/128, B=4 64/64, prefix and Paris
PASS, negative controls convict. Full raw evidence:
`runs/llama31-b200-tg-headroom-r2/RESULT.md`.

## CUDA-graph adapter qualification (campaign L1 ENABLE)

Commit `ddad121` merged `Llama.forward_static` as a default-OFF substrate that
reuses the existing `GraphDecoder` without Llama-inapplicable q/k norm. Owner
verification and the archived worker evidence show:

| check | TG@4k | TG@8k |
|---|---:|---:|
| teacher-forced graph agreement | 128/128 | 128/128 |
| directional replay median (ms/token) | 4.450 | 4.598 |

The full Llama gate remains 126/128 = 98.4%, B=4/prefix/Paris pass, and both
negative controls convict. This is not yet an accepted performance row: graph
samples were stable, but the deliberately host-launch-bound eager comparison
exceeded the prior max-minus-min noise budget. The active consumer task measures
the actual runtime API over nine paired 256-step blocks and requires every
pair—plus worst-case distribution separation—to exceed 5% or 1 ms.
Artifact: `runs/llama31-b200-cuda-graph-land-r3/RESULT.md`.

## Accepted default-on graph WIN

The guard-clean runtime landed in `8311b66`. Same-session exclusive paired wall
measurement and independent supervisor verification establish:

| metric | eager baseline | default graph | reduction / speedup | provisional SGLang |
|---|---:|---:|---:|---:|
| TG@4k (ms/token) | 24.442 | **4.744** | 80.6% / 5.15x | 4.49 |
| TG@8k (ms/token) | 21.634 | **4.900** | 77.4% / 4.42x | 4.52 |

Every accepted pair cleared the WIN bar; graph teacher forcing is 128/128 at
both depths, the full gate is 126/128 = 98.4%, B=4/prefix/Paris pass, and
negative controls convict. PP remains on the preserved eager implementation;
the qualification guardrails were 62.698/129.579 ms at 4k/8k and showed no
attributable regression. The SGLang column is the historical provisional
Phase-0 anchor, not the parity claim; the fresh same-GPU closure below
supersedes it. Artifacts:
`runs/llama31-b200-{graph-decode-winqual,graph-default-land-r2}/RESULT.md`.

## Fresh same-day parity closure

The post-graph campaign reran omoe and SGLang 0.5.15 sequentially on physical
GPU1 (`sha256:2e6b38ab064dc71498f6c23737ea4783d292d59f717055f015b6ac4b643945b0`). Every accepted wall,
trace, anchor, gate, and control record had empty pre/post compute-app lists,
zero foreign-PID events, and return code zero.

| metric | omoe graph tip | SGLang 0.5.15 | omoe gap |
|---|---:|---:|---:|
| TG@4k (ms/token) | **4.401755** | 4.385269 | +0.016487 (+0.376%) |
| TG@8k (ms/token) | **4.506246** | 4.489926 | +0.016320 (+0.363%) |

Both differences are far inside the 0.3 ms noise allowance. The clean omoe
wall used seven 64-step blocks; the 4k/8k spans were 0.021/0.176 ms. The full
gate remained 126/128 = 98.4%, B=4/prefix/Paris passed, and controls convicted.
The top executable residual is a 320-kernel RoPE + K/V-store seam costing only
0.652/0.656 ms/token. Because parity is met and even its zero-cost ceiling is
below the objective's >=1 ms continuation rule, the campaign parks that port
and closes. Artifact: `runs/llama31-b200-postgraph-profile/RESULT.md`.

## PP scope reopened — campaign `llama31-8b-b200-pp` (2026-07-23)

Cell 8 was reopened for the deferred **prefill** gap. Fresh exclusive attribution
(`runs/llama31-b200-pp-attribution/`) established B=1 BF16 prefill is
**COMPUTE-BOUND** (GPU busy 96.7%/99.0%, launch gap only 1–3% → a bucketed-graph
lever is ANTI), tip PP **58.99/124.98 ms** vs same-day SGLang **47.10/98.74**
(1.25×/1.27×). The top lever — the MLP **SwiGLU epilogue fusion** — is now
**merged default-ON** (commit `64a769d`;
`omoe/backends/dg_swiglu.py::llama_mlp_gate_up` re-specialized for Llama's gate_up
N=28672; kill switch `ANE_BP_SRC_SWIGLU=0`).

**Three fusions landed default-ON**, each faithful (gate ≥98%, TG untouched),
guard-clean, kill-switch-guarded:
1. **SwiGLU epilogue** `64a769d` — folds the ×32 `silu(gate)*up` kernel (10.23 ms)
   into the gate_up GEMM (DeepGEMM re-specialized for N=28672). `ANE_BP_SRC_SWIGLU=0`.
2. **RoPE q+k fusion** `cc9ff8f` — one flashinfer `apply_rope_with_cos_sin_cache`
   over omoe's llama3-scaled angles; 320→32 kernels/forward. `ANE_LLAMA_PP_ROPE_FUSED=0`.
3. **lm_head last-token slice** `84dbbe9` — prefill lm_head GEMM M=T→M=1, bit-identical
   for `logits[-1]` (`torch.equal` True). `ANE_LLAMA_PP_LMHEAD_SLICE=0`.

**Final same-day exclusive parity** (`runs/llama31-b200-pp-final-parity/RESULT.md`,
2026-07-23; 9/9 clean reps/depth; supervisor verify ALL GREEN):

| metric | eager two-kernel start | 3-fusion tip (default) | Δ | SGLang 0.5.15 | omoe/SGL |
|---|---:|---:|---:|---:|---:|
| PP@4k (ms) | 58.99 | **43.97** | −25.5% | 45.25 | **0.97× (ahead)** |
| PP@8k (ms) | 124.98 | **94.47** | −24.4% | 100.85 | **0.94× (ahead)** |

omoe is **faster than SGLang at both depths** → the SLA (omoe ≤ SGLang×1.01
same-session) is met with margin. Gate 126/128 = 98.4%, negative control convicts,
TG untouched. Per-lever same-session A/B: SwiGLU −13.0/−13.2%, RoPE −10.2/−8.8%,
lm_head slice −4.4/−5.0% (all bit-identical or ≤1-ULP faithful class).

> **Record corrections:** two merge branches committed the wrong RESULT.md —
> `swiglu-epilogue-land` (`64a769d`) committed a graph-decode doc (`tg4k 24.44→4.74`,
> cell 1), and `lmhead-slice` (`84dbbe9`) committed the rope doc. The PP rows above
> (from `…-postfuse-confirm` and `…-final-parity`) are the authoritative numbers.
> Code on those commits is correct and guard-clean; only the records were mislabeled.

**Residual is saturated:** SDPA is cuDNN-flash near-roofline (FA4 ANTI); the bf16
GEMMs (gate_up/down/qkv/o) are irreducible at B=1; block-scale fp8 is ANTI at B=1
(stage-1 razor, G9). No gate-safe ≥1 ms lever remains → **cell 8 PP scope
CLOSED-PARITY (2026-07-23)**.

## HTTP continuous-batch c16 serving — current valid authority board (LS19, 2026-07-28)

**Cite this table for current-tip serving claims.** Campaign
`llama31-8b-b200-serve-mechanism` task LS19 measured product base
`e7a8ca34b14945fb9cefb1927792394acb98f47b` after the verified LS18R
non-GEMM bundle WIN. The exact OpenAI HTTP workload is capacity/concurrency
16, duration 20 s, max tokens 128, temperature 0, and distinct prompts.
Fresh omoe and SGLang servers ran sequentially on B200
`sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`; each passed accuracy, discarded
three warmups, retained five literal JSON clients, shut down cleanly, and
returned the GPU idle. The first whole board was preserved as invalid because
omoe spanned 6.0505%; its one allowed whole-board retry produced the valid
rows below.

| metric | omoe LS18R tip | SGLang 0.5.15 BF16 | omoe / SGLang |
|---|---:|---:|---:|
| aggregate output tok/s | **3464.8072** | **4171.2003** | **0.83064994×** |
| request throughput (req/s) | **27.0688** | **32.5875** | 0.8306× |
| completed / failed requests | **545 / 0** | **656 / 0** | — |
| TTFT p50 / p99 (ms) | 70.4499 / 154.3016 | **40.9917 / 60.7183** | — |
| TPOT p50 / p99 (ms) | 3.9790 / 4.6803 | **3.4906 / 3.5978** | — |
| e2e p99 (ms) | 646.4507 | **501.1119** | — |

Retained spans were 2.8887% for omoe and 0.8940% for SGLang, with zero
request failures. The 0.99× target is 4129.4883 tok/s, leaving a valid
664.6810 tok/s gap or **19.1838%** uplift from omoe. Guard, smoke, faithful
gate (B=1 127/128, B=4 64/64, prefix and Paris), convicted negative control,
B=1 TG, board accuracy, and model-backed `batched_graph_decode` reachability
were green. Artifact:
`runs/llama31-b200-serve-post-ls18-attribution/RESULT.md`
(RESULT SHA-256
`7871e719a0788ff413263cb05b7abeef29c9ff98acdc0d2b2198eafa1961d3ec`).

The omoe row is not a pure BF16 structural comparison: BF16 weights use
selective block-scaled FP8 through DeepGEMM for decode `gate_up,down`.
`o_proj` and `qkv` remain excluded because widening was device-time negative
at served M=16; `ANE_LLAMA_DECODE_GEMM_FP8=0` restores the BF16 path.
LS18R combined-KV/in-place-RoPE and fused-add-RMSNorm are default-ON behind
`ANE_LLAMA_DECODE_NONGEMM_FUSION=0`; async SSE and retirement overlap remain
default-ON with their own rollbacks. The unmerged LS19C producer-store
candidate is absent/default-OFF.

### LS21 terminal audit — `BENCH_INVALID`, not an authority row

LS21 re-attested the same product source and defaults at base
`396a531dc4d9e1498934257ce39056b3bfed4b79`, but its fixed opposite-order
board exhausted the sole whole-pair retry without two valid pairs. Pair-1
attempt 0's omoe arm spanned **6.341%**; the retry was valid at 3258.172
versus 4133.091 tok/s. The reverse-order pair then had a **6.493%** omoe span,
so timing stopped. All 30 retained clients across six measured arms had zero
failed requests, and source/default/path/accuracy/gate/control guardrails were
green, but there is no valid pooled throughput, parity, regression, or
saturation result. Diagnostic medians and ratios from that run must not be
cited as performance. Supervisor verification was ALL GREEN; archive
`runs/llama31-b200-serve-terminal-saturation-audit/RESULT.md`, commit
`2ade5d20`, RESULT SHA-256
`9fc34bce9c06daf154b71027d503241cbf0c4dd8b13d3d1bb1f0a1d1280a5807`.

## HTTP continuous-batch c16 serving — historical authority board (LS16, 2026-07-26)

This is retained as a historical pre-LS18R ladder row; cite LS19 above for the
latest valid tip. Campaign
`llama31-8b-b200-serve-structural` Task **LS16** (`post-fp8-tip-board`, cell 10)
re-anchored exact VibeSys c16 (`concurrency=16`, `duration=20`,
`max_tokens=128`, `temperature=0`) on one exclusive B200, **current 5-WIN tip
`a12e259`** (retirement-overlap + RoPE-fuse + attn-context-bucket + async-SSE +
fp8 block-scale decode-GEMM, all default-ON, `/health` attested incl fp8
deepgemm). Sequential same-session same-GPU A/B; 3 discarded warmups + 5 retained
runs per arm (high host loadavg ~28 needs 3 warmups — memory
`omoe-c16-ab-warmup-ramp`); gate 127/128, negative control convicts, 0 failed
requests both arms. Artifact: `runs/llama31-b200-serve-postfp8-board/RESULT.md`.

| metric | omoe tip (5 WINs default-ON) | SGLang 0.5.15 bf16 | omoe / SGLang |
|---|---:|---:|---:|
| aggregate output tok/s (median of 5) | **3103.12** | **4156.70** | **0.7465×** (−25.3%) |
| TTFT p50 / p99 (ms) | 75.62 / 163.01 | **41.70** / **58.39** | +81% p50 |
| TPOT p50 / p99 (ms) | 4.463 / 5.214 | **3.491** / **3.597** | +27.8% p50 |

omoe samples `[2942.1, 3047.0, 3188.4, 3148.0, 3103.1]` (span 7.9%; runs 2–5
4.6%); SGLang `[4156.7, 4116.7, 4182.1, 4123.2, 4168.6]` (span 1.6%). SGLang
`server_info`: dtype bf16, `quantization=None` → the −25.3% residual is
**structural, not precision**. Parity moved **0.677× (LS9) → 0.747×** from the
SSE-async (+11%) + fp8 (+7.24%) WINs. **Re-attribution (LS16):** steady c16
decode is **99.9% GPU-busy** (nsys nvtx-proj), cadence **4.16 ms/step** =
GPU-graph time, inter-graph gap **≈0.003 ms/step** (LS5 overlap fix now
complete). **GPU→c16 translation ratio ≈1.0×** (was 0.19× when host-bound) —
fp8's 7.05% GPU-decode saving → +7.24% c16. Host/GIL seams (async-delivery
~0.15, marshal+tolist ~0.06, detok ~0.037 ms/step; total ~0.25 ms/step) are
**fully hidden in the GPU shadow** → no host lever left. fp8 decode GEMM budget:
graph GEMM ~2.51 ms/step (fp8 gate/up+down saved 0.346 ms vs 2.97 ms bf16),
non-GEMM ~1.5 ms.

## HTTP continuous-batch c16 serving — authority board (LS9, 2026-07-24)

**Cite this table for Paper 1 serving claims.** Post-structural campaign
`llama31-8b-b200-serve-structural` Task LS9 re-anchored exact VibeSys c16
(`concurrency=16`, `duration=20`, `max_tokens=128`, `temperature=0`) on one
exclusive B200: one discarded warmup + five retained runs per arm, gate
127/128, negative control convicts. Artifact:
`runs/llama31-b200-serve-postattn-scoreboard/RESULT.md`.

| metric | omoe tip (all wins default-ON) | SGLang 0.5.15 bf16 | omoe / SGLang |
|---|---:|---:|---:|
| aggregate output tok/s | **2798.18** | **4130.92** | **0.677×** (−32.3%) |
| TTFT p50 (ms) | 78.4 | **42.4** | +84.9% |
| TPOT p50 (ms) | 4.859 | **3.480** | +39.6% |

Ladder context (same protocol): pre-structural **1526.6 → 2798.2** (+83.3%)
still leaves a **structural** residual to SGLang (LS9: ~0% precision / ~100%
structure after attention+RoPE+overlap wins). Reproduction:
`runs/llama31-b200-serve-struct-gap-probe/RESULT.md` (2753.80 vs 4142.30).

**Tip requal status:** a fresh B=1 `gate_llama` + exact c16 board on *current*
`main` tip still needs an exclusive B200 with
`$DATA/.../Llama-3.1-8B-Instruct`. Runbook:
`scripts/llama31_b200_tip_requal.sh`. Until that lands, LS9 remains the
citable c16 authority (do **not** prefer the pre-structural 1526.6 row below).

### Historical pre-structural Phase-6 board (2026-07-23) — do not cite as tip

Campaign `llama31-8b-b200-serve-cbatch` measured the pre-structural BF16 path
(before overlap / RoPE / attention ladder). Kept only as ladder baseline.

| metric | omoe cbatch tip | SGLang 0.5.15 | omoe / SGLang |
|---|---:|---:|---:|
| aggregate output tok/s | **1526.586** | **4196.609** | **0.3638×** |
| request throughput (req/s) | 11.926 | 32.786 | 0.3637× |
| TTFT p50 / p99 (ms) | 99.457 / 464.558 | 41.078 / 57.674 | — |
| TPOT p50 / p99 (ms) | 9.503 / 12.557 | 3.480 / 3.589 | — |
| e2e p99 (ms) | 1673.930 | 498.758 | — |

Artifact: `runs/llama31-b200-serve-final-scoreboard/RESULT.md`.

The same pre-structural run also found a then-current-main TG guard regression:

| TG guard | current main | accepted tip | accepted ×1.01 limit | result |
|---|---:|---:|---:|---|
| TG@4k (ms/token) | **4.910837** | 4.401755 | 4.445773 | RED (+11.57%) |
| TG@8k (ms/token) | **5.067751** | 4.506246 | 4.551309 | RED (+12.46%) |

Both five-sample runs were exclusive and noise-valid. The absolute drift
(~0.51/~0.56 ms/token) is below the serving objective's ≥1 ms threshold for
reopening closed B=1 work, so no B=1 task was dispatched; the regression is
preserved as an open guardrail rather than silently calling current tip
parity-clean.

## Reading the gaps

- **Decode (TG):** the accepted graph closure row was within ~0.36% of SGLang,
  but the later Phase-6 serving guard measures current main at
  4.911/5.068 ms/token, 11.57%/12.46% above accepted tip. Cell 8's historical
  closure remains the accepted record; current tip is not parity-clean until
  this sub-1 ms drift is requalified or the owner widens its reopen scope.
- **Prefill (PP):** was ~1.35x on the eager two-kernel path; three merged fusions
  (SwiGLU epilogue + RoPE q+k + lm_head slice) took it to **0.97×/0.94×** — omoe
  now *ahead* of SGLang at both depths (see PP-scope section above). CLOSED-PARITY.
  Residual is saturated: SDPA near-roofline, bf16 GEMMs irreducible, fp8 ANTI at B=1.
- **HTTP c16 serving:** cite LS19 **3464.807 / 4171.200 = 0.83064994×**.
  LS21 is a verified `BENCH_INVALID` session and does not supersede that row;
  LS16/LS9 are historical ladder anchors, not the latest tip authority.

## Reproduce

```bash
export ANE_MODEL_DIR=$HOME/ane-data/models/Llama-3.1-8B-Instruct
export ANE_MODEL_REPO=meta-llama/Llama-3.1-8B-Instruct
export TMPDIR=$HOME/ane-data/tmp
conda activate sglang

python -m omoe.models.llama.gate_hf 128                  # oracle + candidate vs HF
python -m omoe.models.llama.gate 128                     # B=1 + B=4 + prefix + Paris
python -m omoe.models.llama.gate 128 --negative-control  # B=1 and B=4 must reject
python -m omoe.models.llama.bench --pp 4096,8192 --tg 4096,8192 --decode 64 --path fast \
  --require-noise --json-out runs/llama31-8b-b200-recovery/bench-raw.json
python scripts/measure_sglang.py --model "$ANE_MODEL_DIR" --batch 1 --input-len 4096 --output-len 64 --mem-fraction-static 0.8
python scripts/measure_sglang.py --model "$ANE_MODEL_DIR" --batch 1 --input-len 8192 --output-len 64 --mem-fraction-static 0.8
```
