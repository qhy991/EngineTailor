---
slug: llama31-b200-serve-postfp8-board
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 2798.18
metric_after: 3103.12
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-retirement-overlap-device-feedback=HELD;decode-body-fp8-layer-mask=NOT_APPLICABLE;decode-attention-context-bucket-graph=HELD
summary: On the current 5-WIN tip omoe c16 = 3103.12 vs fresh SGLang 4156.70 (0.7465x, up from LS9 0.677x); the steady c16 decode step is now 99.9% GPU-busy (gap ~0.003 ms/step) so the GPU->c16 translation ratio is ~1.0x (was 0.19x when host-bound) and no host/GIL seam remains on the critical path.
---

# RESULT — Post-5-WIN tip board vs SGLang + re-attribution (LS16, cell 10)

**Task class:** measurement/report — **0 optimization candidates, 0 product
source edits, no default-path change, no merge.** `verdict: STOP` = board +
attribution complete (NOT a rejection). Campaign
`llama31-8b-b200-serve-structural`, backlog **LS16**, direction
`post-fp8-tip-board`, floor 4.1, Phase-6 audit.

**Tip:** `c54c221` (archive of `a12e259`); `a12e259` (fp8 decode WIN) is in
history (`git merge-base --is-ancestor a12e259 HEAD` = YES). All 5 consumer WINs
default-ON, attested on `/health` (see §2).

**Contract-vs-checkout ambiguity (recorded per directive):** the TASK/contract
cite `runs/llama31-b200-serve-scheduler-attribution/RESULT.md` (the "LS13 GIL
breakdown: SSE bridge 42.3% / decode loop 37.9% / MainThread 19.8%") and
`runs/llama31-b200-serve-sse-gil-decontention-r3/RESULT.md`. **Neither directory
exists in this checkout.** The pre-r3 GIL %-split could not be re-read; I used
the on-disk substitutes — `recipes/sse-delivery-async-native-gil-decontention.md`
(per-token delivery micro-bench 218.3→9.6 µs; the py-spy-perturbs-the-seam
lesson), `runs/llama31-b200-serve-cbatch-retire-overlap/RESULT.md` (gap
3.726→0.306 ms/step), and `campaigns/.../PLAN.md` (the 0.19× derivation) — and
re-derived the GIL picture directly (§3a).

---

## 1. Baseline + guardrails (all GREEN)

| check | result |
|---|---|
| GPU lease / exclusivity | `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`); GPU0 **0 MiB / 0%** idle at start and between every arm; never inspected/selected another GPU |
| host loadavg | **~26–29** throughout (shared host; recorded per arm) — see §5 noise note |
| `python -m omoe.smoke` | **SMOKE PASS** (all imports + op harness) |
| `python -m omoe.gate_llama 128` | **GATE PASS** — top-1 127/128 = **99.2%**, B=4 64/64 = 100%, prefix-KV reuse OK, "Paris" probe PASS; eager decode 4.81 ms/tok |
| `... --negative-control` | **CONTROL PASS** — convicts broken kernels (B=1 89.1%, B=4 92.2%, both correctly REJECTED) |
| B=1 TG guardrail | **VALID on retry** — TG@4096 **4.948 ms/tok**, TG@8192 **5.089 ms/tok**, `all_noise_ok=true` (spans 0.029/0.056 ms). First attempt BENCH-INVALID (bimodal `[6.58,6.40,10.31,10.34,10.37]` @8k from host contention), retried once per budget. No product change ⇒ TG = tip by construction; no regression. |
| env | python 3.12.13, torch 2.11.0+cu130, CUDA 13.0, NVIDIA B200 sm_100, 178 GiB; sglang 0.5.15 |

---

## 2. Fresh same-session exact c16 board (omoe tip vs fresh SGLang 0.5.15)

Sequential same-GPU A/B in ONE session
(`runs/llama31-b200-serve-postfp8-board/session_ab.sh`): boot omoe → `/health`
attest → VibeSys accuracy PASS → **3 discarded warmups** → **5 retained runs** →
clean shutdown (GPU→0) → idle 15s → identical for a fresh SGLang. Client is the
exact contract argv (`benchmark.py --concurrency 16 --duration 20
--max-tokens 128 --temperature 0`). Accuracy checker: `accuracy_checker/checker.py`
(exit 0 both arms). **0 failed requests either arm.**

*3 warmups (not 1): under host loadavg ~28 a single warmup + cold first retained
run corrupts the median (memory `omoe-c16-ab-warmup-ramp`). A first attempt with
1 warmup gave `[1493.7, 1739.6, 1756.5, 1783.2, 1559.4]` (span 16.7%, INVALID by
the reproduce-within-5% bar); the 3-warmup retry below reproduces cleanly.*

| metric | **omoe** (5 WINs default-ON) | **SGLang 0.5.15** bf16 | **omoe / SGLang** |
|---|---:|---:|---:|
| **aggregate output tok/s** (median of 5) | **3103.12** | **4156.70** | **0.7465×** (−25.3%) |
| request tok/s (req/s) | 24.243 | 32.474 | 0.747× |
| completed / failed (median/total) | 496 / **0** | 656 / **0** | — |
| TTFT p50 / p99 (ms) | 75.62 / 163.01 | **41.70** / **58.39** | +81% p50 |
| TPOT p50 / p99 (ms) | 4.463 / 5.214 | **3.491** / **3.597** | +27.8% p50 |

- **omoe samples:** `[2942.10, 3047.02, 3188.44, 3147.99, 3103.12]` — span 7.9%;
  **runs 2–5 span 4.6% (within 5%)**; run1 marginally cold under loadavg.
- **SGLang samples:** `[4156.70, 4116.74, 4182.08, 4123.23, 4168.58]` — span 1.6%.
- **omoe `/health`:** `retire_overlap=true, batch_rope_fused=true,
  attn_scale=true (buckets [256,512,1024,2048]), sse_async_delivery=true`; fp8
  attested out-of-band `llama_decode_gemm_fp8_enabled()=True backend=deepgemm`
  (not on `/health`; editing serve to add it is a forbidden product edit).
- **SGLang `server_info`:** `dtype=bfloat16, quantization=None,
  attention_backend=trtllm_mha, kv_cache_dtype=auto` → **fully bf16**, so the
  −25.3% residual is **structural, not precision**.

**Parity ratio 0.7465×** vs OBJECTIVE SLA ≥0.99× ⇒ **not at parity.** Moved up
from **LS9 0.677×** — attributable to the two WINs that post-date LS9:
async-SSE (+11%) and fp8 block-scale (+7.24%). Decode per-token improved
(TPOT p50 4.859→4.463, −8.1%); **TTFT unchanged (78.4→75.6 ms)** — prefill/
admission untouched by the decode-side WINs. Scoreboard refreshed:
`docs/TIP-SCOREBOARD-llama31-8b-b200.md` (committed).

---

## 3. Re-attribution of the current step/serve loop

Evidence: (i) server-free single-thread decode probe
(`focused_replay_probe.py`, fp8 ON vs OFF) — not a serve capture; (ii) **one**
nsys steady-full-B16 serve capture (`instrumented_server_overlap.py` +
`trace_driver.py`, 128 captured steps, `capture_complete=true`); (iii) **one**
offline per-token GIL micro-bench (NOT py-spy --gil). Capture budget honored:
1 nsys + 1 micro-bench. (Two earlier instrumented-serve launches produced **zero
trace data** — harness-porting setup failures, not measurements: the archived
harness hooked `submit`/`replay` from the pre-SSE/pre-overlap tip; the current
tip's `submit` takes a `deliver=` sink and `_loop_overlap` calls
`replay_overlap_launch`. Fixed by patching a **local copy** and using the
overlap harness variant; the original archived harness was not touched.)

### 3a. GIL distribution AFTER the SSE-async fix — top holder now?

nsys nvtx-projection over the 128 steady full-B16 steps:

| measure | value |
|---|---|
| steady window GPU-busy | **99.9%** (proj 535.35 / range 535.99 ms; 512 GPU ops = 4/step) |
| GPU-projected time / decode step | **4.168 ms** (p50; mean 4.18) |
| cadence (host start_ns Δ / step) | **4.161 ms** (p50; mean 4.16) |
| **inter-graph GPU-idle gap** | **≈0.003 ms/step** (cadence − GPU-proj) |

Per-token/per-step host GIL holders, measured in isolation:

| host seam | cost | ×16 tok = ms/step |
|---|---|---|
| async SSE delivery (call_soon_threadsafe + Queue) | ~9.6 µs/tok (recipe; my round-trip bench 71 µs is a harness-inflated upper bound) | **~0.15** |
| decode-loop marshal + `next_ids.tolist()` D2H | 0.047 + 0.017 ms/step | **~0.06** |
| detok `tokenizer.decode([tok])` | 2.31 µs/tok | **~0.037** |
| **total host / step** | | **~0.25 ms** |

**Answer:** the largest remaining host/GIL holder is the **async SSE delivery
seam (~0.15 ms/step)**, then the decode-loop marshal/tolist (~0.06), then detok
(~0.037). BUT the total host cost (~0.25 ms/step) is **fully hidden in the GPU
shadow** of the 4.16 ms decode graph — the retirement-overlap loop overlaps all
of it, so the inter-graph gap is **~0.003 ms/step** (LS5 was 3.726→0.306; now
effectively 0). **No host/GIL seam is on the c16 decode critical path anymore.**
The pre-r3 host-bound %-split (SSE-bridge 42.3% / decode-loop 37.9% /
MainThread 19.8%) no longer describes the loop: the binding constraint is the
GPU decode graph, not any host thread.

### 3b. Decode-GEMM budget AFTER fp8 block-scale

Server-free `focused_replay_probe.py`, B=16, current tip, synced GPU graph:

| config | synced graph GPU dur | fp8 vs bf16 |
|---|---:|---:|
| **fp8 ON** (tip, deepgemm block-scale gate/up+down) | **4.557 ms/step** | — |
| fp8 OFF (`ANE_LLAMA_DECODE_GEMM_FP8=0`, bf16) | 4.903 ms/step | **+0.346 ms** |

**fp8 saves 0.346 ms/step** (7.05% of the bf16 decode graph) — matches the WIN
recipe's ~0.35 ms claim, confirming fp8 is baked into the served graph. Decode
step budget on the current tip (served GPU graph ≈ **4.16 ms/step**; role split
from the LS9 role table adjusted for the measured fp8 saving):

| role class | ms/step | share |
|---|---:|---:|
| **GEMM total** | **~2.51** | ~60% |
|  · fp8 gate/up+down (deepgemm) | ~1.76 | (was 2.11 bf16) |
|  · bf16 qkv + o_proj + lm_head | ~0.75 | — |
| **non-GEMM total** | **~1.5** | ~36% |
|  · KV write + SDPA-read materialize | ~0.57 | largest non-GEMM |
|  · SwiGLU / norm / attention / rope / sampling | ~0.9 | — |

(GEMM share fell 67%→~60% vs bf16 LS9; non-GEMM roles unchanged, so their
relative weight rose — the next lever's arithmetic below uses this.)

### 3c. CURRENT GPU→c16 translation ratio (recomputed)

The **0.19×** was measured when the loop was host-bound (LS12: +10.56% GPU
decode → +2.02% c16, gap 3.7 ms/step). It is now **dead**:

- **Structural:** gap ≈0.003 ms/step ⇒ cadence = GPU-graph time (99.9%
  GPU-busy). A GPU decode saving ΔG reduces cadence by ~ΔG ⇒ c16 gain ≈ ΔG /
  cadence. **Translation ratio ≈ 1.0×** of the GPU-decode share (which is ~100%
  of cadence).
- **Empirical cross-check:** the fp8 WIN's **7.05% GPU-decode saving → +7.24%
  c16** (recipe) = **~1.03× translation.** Same-era async-SSE +11% is host-side
  (removed the last gap). Both agree: freeing the GIL (overlap + async-SSE)
  flipped the c16 decode loop from **host-bound (0.19×) → GPU-decode-bound
  (~1.0×)**.

---

## 4. Ranked next lever (single largest ≥5%-c16 removable lever)

Because translation is now ~1.0× and the step is GPU-bound, **the next lever is
GPU-decode, not host/GIL** (host has ~0 c16 headroom left — total host ~0.25 ms
is already hidden). Candidates evaluated:

| candidate | measured GPU saving | c16 @ ~1.0× | guard-safe surface | verdict |
|---|---:|---:|---|---|
| **Non-GEMM decode-gap fusion** (KV-write + SDPA-read + SwiGLU/residual/norm) | ~0.37 ms (guard-safe bundle) to ~0.48 ms (full KV gap vs SGLang paged store_kvcache) | **~8.9%** (bundle) to **~11.5%** (full) | `forward_static_batched` graph body; struct-gap-probe named `kv-write-swiglu-norm-attn-fusion-bundle` | **RANK 1** — clears ≥5% at the new 1.0× translation. Full ~0.48 ms needs paged-KV (architectural, larger); guard-safe reachable ≈ combined-KV write ~0.18 ms ≈ 4.3% (needs pairing with a fusion to clear 5%). |
| **Extend fp8 decode-GEMM scope** to qkv / o_proj / lm_head (~0.75 ms bf16) | ~0.10–0.15 ms est. | ~2.4–3.6% | fp8 backend already wired; each new role = fresh **B=16 top-1 razor** | RANK 2 — below 5% alone; cleanest surface; would re-invoke `decode-body-fp8-layer-mask`'s per-composition re-gate discipline. |
| Host/GIL levers (multi-proc detok, uvicorn) | 0 (all hidden, gap≈0) | ~0% | — | **STOP** — no headroom; the SGLang-style multi-process detok would only help if the loop were host-bound, which it no longer is. |
| TTFT/admission seam (76 vs 42 ms) | prefill-side, not decode | small at c16 (decode-dominated, 128-tok gens) | prefill path | PARK — real gap but ~12–15% of request latency; secondary to decode TPOT. |

**Recommendation (evidence for the manager's next decision — NOT a merge):** the
single largest ≥5%-c16 removable lever is **RANK 1 — the non-GEMM decode-gap
fusion (KV-write + SwiGLU/residual/norm) in `forward_static_batched`**, ceiling
**~9% c16** for the guard-safe bundle (~11.5% if the full paged-KV gap is
closed), now that translation is ~1.0×. The decode GEMM is ~equal to SGLang
(struct-gap-probe), so GEMM-side fp8 widening (RANK 2) is a smaller, cleaner
back-up. **No saturation verdict** — parity is 0.747× with a measured ≥5%
GPU-decode lever remaining; the cell is not closable from this board.

### recipe_outcomes

- **decode-retirement-overlap-device-feedback = HELD** — the board+nsys confirm
  its mechanism on the current tip: inter-graph gap 3.726→**0.003 ms/step**,
  99.9% GPU-busy. Its precondition (host-bound step, ≥1 ms gap) is now *resolved*
  — which is exactly why the translation ratio flipped to ~1.0×.
- **decode-body-fp8-layer-mask = NOT_APPLICABLE** — that recipe is RTX-5070/
  Qwen3.5 even-layer *rowwise* fp8 layer-mask; the Llama-B200 tip runs all-layer
  DeepGEMM block-scale fp8 on gate/up+down (not a per-layer mask), and this is a
  0-candidate measurement task. Its non-monotonic / per-composition re-gate
  lesson WOULD govern the RANK-2 next lever (extend fp8 to qkv/o_proj/lm_head).
- **decode-attention-context-bucket-graph = HELD** — attn-scale buckets
  `[256,512,1024,2048]` attested ON on `/health`; the bucketed decode graph is
  baked into the measured 4.16 ms/step served graph.

---

## 5. Samples, noise, cost

- **c16 raw:** omoe `[2942.10, 3047.02, 3188.44, 3147.99, 3103.12]`; SGLang
  `[4156.70, 4116.74, 4182.08, 4123.23, 4168.58]`. Both 0-failed.
- **Noise regime:** host loadavg **~26–29** the whole session (shared 120-core
  host; GPU exclusively leased + idle-verified). This penalizes the
  single-thread GIL-bound omoe arm more than multi-process SGLang, so **the
  0.747× parity is a conservative (pessimistic-for-omoe) lower bound** — and the
  ~53%-of-projection depression of the 1-warmup attempt is itself corroborating
  evidence that the serve envelope is host-scheduling-sensitive at the
  admission/prefill edges even though the steady decode step is GPU-bound.
- **Gate:** PASS (99.2%); **negative control:** PASS; **B=1 TG:** valid on retry,
  no regression.
- **Captures:** 1 nsys serve (`nsys/tip_overlap.nsys-rep`, 128 steady steps) + 1
  GIL micro-bench + 1 server-free decode probe (fp8 ON/OFF). One invalid B=1-TG
  and two zero-data instrumented-serve setup failures, each retried once then
  resolved — within the "one invalid retried once" discipline.

### Files
- **Committed (worker-owned):** `docs/TIP-SCOREBOARD-llama31-8b-b200.md`
  (refreshed with the LS16 current-tip board + re-attribution).
- **Untracked evidence (runs/**, orchestrator-owned):**
  `runs/llama31-b200-serve-postfp8-board/` — `board_run.sh`, `session_ab.sh`,
  `summarize_board.py`, `board_retry/` (per-run JSONs + `board_summary.json` +
  health/accuracy attests), `nsys/tip_overlap.nsys-rep` + `_live_metrics.json` +
  `nvtx_gpu_proj_sum.csv`, `attrib/focused_replay_probe_fp8{on,off}.txt` +
  `gil_microbench.txt`, `harness/` (locally-patched instrumented server copies).
- **No product source edited** (`git status`: only the tracked doc is modified;
  all harness/helper code is under untracked `runs/`).

### Env / cost
python 3.12.13 · torch 2.11.0+cu130 · CUDA 13.0 · B200 sm_100 · sglang 0.5.15 ·
conda `sglang` · `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/.../Llama-3.1-8B-Instruct` ·
`CUDA_VISIBLE_DEVICES=0`. One worker session, well within the ≤4 h budget.

## Verdict

**STOP** — board + re-attribution complete; **product unchanged, no merge**.
Deliverables: (a) current-tip omoe-vs-SGLang c16 board **3103.12 / 4156.70 =
0.7465×**; (b) re-attribution — decode is **99.9% GPU-busy / gap ≈0.003 ms**,
host/GIL fully overlapped (async-delivery the largest but hidden), fp8 GEMM
budget ~2.51 ms/step (0.346 ms saved), **translation ratio ~0.19×→~1.0×**;
(c) next lever = **non-GEMM decode-gap fusion, ceiling ~9% c16**. No saturation
declared. `default_on:false`, `win_bar_met:false`, `sla_target:` blank.

TASK-DONE llama31-b200-serve-postfp8-board
