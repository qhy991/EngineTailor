---
slug: llama31-b200-serve-scheduler-attribution
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 2792.66
metric_after: 2792.66
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-retirement-overlap-device-feedback=HELD
summary: c16 is GIL-bound single-process; the per-token run_in_executor SSE bridge holds 42% of the one GIL (0.769 ms/step removable) and is the largest guard-safe retirement-preserving seam — SGLang's win is multi-process GIL isolation.
---

# c16 serve-loop host/scheduling attribution (the 0.19× limiter)

**Attribution / measurement task — 0 optimization candidates, 0 product-source
edits, no merge.** `verdict: STOP` = attribution complete (not a rejection). This
RESULT delivers the causal host/scheduling decomposition, the omoe↔SGLang
scheduler comparison, and the single ranked ≥5%-c16 removable/overlappable host
seam with a guard-safe surface + retirement-preservation argument.

## TL;DR (the finding)

The c16 serve throughput is **not decode-graph-bound** — it is bound by **one
process, one GIL**. omoe runs the decode loop, the 16 SSE token consumers, the
per-token `asyncio.run_in_executor(None, queue.Queue.get)` bridge, the SSE JSON
framing and the uvicorn socket writes **all in a single Python process sharing a
single GIL**. The decode thread blocks ~3.8 ms/step in a `cudaStreamSynchronize`
(GIL **released**), during which the 16 HTTP workers consume the previous step's
tokens; but that consumption is itself GIL-serialized and nearly as expensive as
the graph. So when a GPU decode saving shrinks the graph, the freed time is
re-absorbed by GIL-bound host work → **GPU savings translate to c16 at only
~0.19×** (LS12). The **single largest cleanly-removable seam** is the per-token
`run_in_executor` SSE-delivery bridge: **42.3% of all GIL-held time**, an isolated
**0.769 ms/step (48.07 µs/token × 16)** of removable plumbing, guard-safe editable
in `serve_openai.py`, and retirement-preserving (the B=1 path already ships the
cheaper pattern). SGLang reaches 4132 tok/s (0.676× parity, comparable decode
graph) precisely because it puts tokenize / detokenize / HTTP-SSE in **separate
processes with separate GILs**, so its GPU scheduler never contends with SSE.

---

## 1. Exclusivity, environment, guardrails (Phase 0)

- **GPU lease honored:** `.gpu-lease = 2`; `CUDA_VISIBLE_DEVICES=2` →
  physical GPU index 2, **UUID `sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7`**.
- **Exclusivity proof:** at session start and end index 2 = **0 MiB used, 0 %
  util**, no compute-apps (the only other tenants are on *physical* GPUs 0 and 1,
  which CVD=2 hides; never inspected/selected another GPU).
- **loadavg:** 28–36 over **120 cores** (~24–30 %) throughout — a **shared host**
  (neighbor GPUs busy). This CPU contention is itself part of the host envelope
  being characterized and is recorded per-run.
- **Commit / env:** base `3b9b914`; conda `sglang`; Python 3.12.13; torch
  2.11.0+cu130; cuda 13.0; B200 sm_100; norm backend flashinfer; BF16.
- **`python -m omoe.smoke`: PASS** (before any work and after adding the helper).
- **`python -m omoe.gate_llama 128`: GATE PASS** — top-1 **127/128 = 99.2 %**
  (bar 98); B=4 distinct **64/64 = 100 %**; prefix-KV reuse OK; probe "Paris" OK;
  eager decode 4.72 ms/tok.
- **`--negative-control`: CONTROL PASS** — broken kernel correctly REJECTED
  (89.1 % / 92.2 %). The gate convicts.
- **B=1 TG guardrail:** first capture noise-INVALID (span 0.33/0.75 ms > 0.30,
  shared-box CPU jitter); **retried once → clean**: TG@4096 **4.892 ms/tok**,
  TG@8192 **5.070 ms/tok** — both **within tip ×1.01** (LS12 tip 4.966 / 5.106;
  measured *below* tip). No product edit was made, so B=1 TG cannot regress from
  this task; the guardrail confirms box health.

## 2. Exact current-tip c16 baseline + parity

Unmodified tip server (`serve_openai --arch llama --capacity 16 --max-len 2048`;
/health confirms the tip path: `retire_overlap=true, batch_rope_fused=true,
attn_scale buckets [256,512,1024,2048], batched_prefill=true, pad_bucket=true`).
VibeSys c16 (concurrency 16, duration 20, max_tokens 128, temp 0), 1 warmup
discarded + 5 retained:

| arm | reps (agg tok/s) | median | TPOT p50 | TTFT p50 |
|---|---|---|---|---|
| **omoe tip** | 2492.8 / 2491.1 / 2817.0 / 2792.7 / 2831.1 | **2792.66** | 4.84 ms | 84.4 ms |
| **SGLang 0.5.15** (this session) | 4148.9 / 4132.3 / 4088.0 | **4132.33** | 3.49 ms | 44.0 ms |

- omoe median **2792.66** reproduces LS9 (2798.18, 0.2 %) and LS10 (2753.80,
  1.4 %); the "~2624 regime" LS12 dense number is a lower-session draw. Reps r1/r2
  show a warm transient (bucket capture + shared-box); the fully-warm steady window
  r3–r5 ≈ 2817. Within-run span 12.2 % reflects the shared host — acceptable for an
  attribution baseline (the median reproduces the regime within 5 %).
- SGLang median **4132.33** (measured *under py-spy overhead*, so conservative)
  reproduces LS9 4130.92 within **0.03 %**.
- **Parity omoe/SGLang = 2792.66 / 4132.33 = 0.676×** — matches LS9 0.677×.
- Effective cadence: omoe **5.729 ms/step**, SGLang **3.872 ms/step**
  (= 16000 / agg). The 1.857 ms/step (1.48×) gap is the object of this attribution.

**Trace budget used (within the noise budget):** two omoe steady-c16 traces
(one `nsys` cuda+nvtx+osrt+CPU-sample; one `py-spy` wall+gil), one omoe app-level
monkeypatch host-budget capture (lightweight, not a system trace), one delivery-
primitive micro-characterization (CPU-only, no serve loop), and one allowed SGLang
0.5.15 reference trace (py-spy `--subprocesses`). One invalid TG capture retried
once. Zero optimization candidates. All raw artifacts under
`runs/llama31-b200-serve-scheduler-attribution/evidence/`.

## 3. Causal decomposition of the c16 host/scheduling envelope

### 3a. The per-step host timeline (nsys, real streaming c16, single decode thread)

`cuda_api_sum` over the 200-step steady window is dominated by **one blocking call
per step**. A representative pure-decode slice (thread `omoe-cbatch`, tid 2193623):

```
cudaGraphLaunch        ~160 µs   launches the decode graph (ASYNC — returns fast)
cudaEventSynchronize     ~8 µs   read_pinned() of the PREVIOUS step (graph already done)
cudaStreamSynchronize ~3810 µs   host BLOCKS here — this is ~the whole step
```

- `cudaStreamSynchronize` = **88.2 % of all CUDA-API time**, ~1.2/step, median
  **3.81 ms** (bimodal: min 7.5 µs when the GPU is already done, max 4.0 ms).
- `cudaGraphLaunch` is fast/async (160 µs) — the graph launch does **not** block.
- The decode graph's kernels are **opaque inside `cudaGraphLaunch`** (no
  node-level graph trace), so per-kernel GPU busy is read from prior focused work
  (LS10/LS12: graph GPU ≈ 4.3–4.9 ms/step); the 3.81 ms `cudaStreamSynchronize`
  **is** the host waiting on that graph.

The blocking `cudaStreamSynchronize` originates in the launch path's position
marshal `self.idx.copy_(torch.tensor(idx_host, device=...))`
(`graph_decode.py:1013`): a **pageable H2D** ordered behind the just-launched
graph, so the host blocks until the graph retires. Because CUDA syncs **release
the GIL**, the 16 HTTP workers run during this 3.81 ms window.

### 3b. Where the decode thread's wall goes (py-spy WALL, all threads)

| thread role | wall share | dominant leaf frames |
|---|---|---|
| `omoe-cbatch` (decode loop) | **76.1 %** | `replay_overlap_launch` @`graph_decode.py:1013` (idx marshal → streamSync) **37.1 %**; `_attn_prefill_batched` **19.5 %** + `_attn_prefill` **7.3 %** (admission prefill on the decode thread) |
| `ThreadPoolExecutor-*` (per-token `sync_q.get` hop) | **22.4 %** | `_worker` (`concurrent/futures/thread.py`), `queue.get` |
| `MainThread` (asyncio/uvicorn/SSE) | 1.5 % | `_stream_completion_text`/`_token_queue_cbatch` |

### 3c. What holds the single GIL (py-spy `--gil` — the *binding* resource)

| GIL holder | GIL-held share | what it is |
|---|---|---|
| **`ThreadPoolExecutor-*` (per-token `run_in_executor(None, q.get)`)** | **42.3 %** | `_worker` / `set_result` / `_call_set_state` / `set_running_or_notify_cancel` / futures machinery — the per-token cross-thread bridge |
| `omoe-cbatch` (decode loop) | 37.9 % | idx marshal, prefill Python, detok, `_emit` |
| `MainThread` (asyncio/uvicorn/SSE) | 19.8 % | starlette `stream_response`, uvicorn h11 `send`, `_token_queue_cbatch`, asyncio futures |

### 3d. Per-step budget table (ms/step; cadence anchor 5.729 ms/step clean)

Absolute ms/step carry measurement-overhead uncertainty (instrumentation slows the
loop 15–40 %); **shares are robust**, and the two cleanest *absolute* anchors are
the clean cadence (5.729 ms/step) and the isolated delivery micro-benchmark
(0.769 ms/step). Concurrency note: the delivery/SSE host work runs on *other*
threads and **overlaps** the decode thread's GPU wait via GIL release — it is not
naively additive; the **GIL is the serialization point**.

| component | ms/step | evidence | required vs removable |
|---|---|---|---|
| Decode-graph GPU dependency wait (`cudaStreamSynchronize` @ idx marshal 1013; host waits for the graph to retire the 16 argmax tokens) | ~3.8 | nsys med 3.81; py-spy 37.1 % of decode wall; read_pinned wait only 0.035 ms ⇒ graph done at commit | **REQUIRED** — per-token retirement dependency (objective: D2H/dep out of scope) |
| Admission prefill (new-request `forward_prefill` runs on the decode thread, serializing the loop) | ~1.0–2.0 amort. | py-spy 26.8 % decode wall; monkeypatch prefill ≈29 ms × 334 / 4585 steps | REQUIRED work, **OVERLAPPABLE** (SGLang chunks/overlaps prefill) |
| **Per-token SSE-delivery bridge** `run_in_executor(None, sync_q.get)` ×16 + futures machinery | **0.769 removable** (0.966 total) | py-spy GIL **42.3 %**; micro-bench 48.07 µs/tok removable ×16 | **REMOVABLE / OVERLAPPABLE** |
| SSE JSON framing (`_sse`/`json.dumps`) + uvicorn socket send ×16 | ~0.14 (json) + socket | py-spy GIL 19.8 % MainThread; monkeypatch sse_json 0.135 | REQUIRED (protocol), partly offloadable |
| detok (`tokenizer.decode`) ×16 + `_emit` (`queue.put`) ×16 + retire logic | ~0.3 | monkeypatch detok 0.034 + emit 0.077 + commit 0.179 | REQUIRED (must detok/emit real tokens) |
| tokenize (`tokenizer.encode`, per request, HTTP thread) | ~0.06 amort. | monkeypatch submit_tokenize 0.063 | REQUIRED |

### 3e. Proof the c16 cadence is host/GIL-bound (the 0.19× mechanism)

1. **Host-sensitivity:** throughput drops monotonically as *host-only* overhead is
   added on the same exclusive GPU — clean **2792** → monkeypatch **2374** →
   py-spy wall **1843** → py-spy gil **1696**. A GPU-bound loop would be insensitive
   to host sampling; this loop is not → **host-bound**.
2. **The graph is already done at commit:** `read_pinned` (event.sync) waits only
   **0.035 ms/step** → the GPU is not the commit-time bottleneck; it sits idle
   waiting for the host to come back around.
3. **Mechanism:** decode step = launch graph → `cudaStreamSynchronize` (GIL
   released, 16 workers consume prior tokens) → the decode thread must **re-acquire
   the GIL** to marshal + launch the next graph. The 16-token consumption
   (executor-hop 42 % + SSE/uvicorn 20 % of GIL) is ~as costly as the graph, so
   shrinking the graph does **not** shrink the GIL-serialized consumption → the
   decode thread stalls on GIL re-acquire and the GPU saving is re-absorbed. This
   is exactly LS12's measured **+10.56 % GPU → +2.02 % c16 = 0.19×**.

## 4. SGLang scheduler comparison (same c16 shape, read-only)

Same config as LS3/LS9 (`--dtype bfloat16 --mem-fraction-static 0.8
--disable-radix-cache`; server_info: `attention_backend=trtllm_mha, page_size=64,
quantization=None, disable_overlap_schedule=False`). LS10 already showed the
**decode GEMM is identical** (cuBLASLt nvjet, δ≈0) — so the 1.48× throughput gap
is **not** the graph. It is the serving architecture:

| dimension | omoe | SGLang 0.5.15 |
|---|---|---|
| process model | **single process, single GIL** | **multi-process**: TokenizerManager (HTTP+tokenize) ‖ Scheduler (GPU) ‖ DetokenizerManager — separate GILs |
| GIL of the GPU-driving loop | shared with 16 SSE consumers + executor-hop + uvicorn | **isolated**: scheduler proc = 27.8 % of tree GIL; frontend SSE/tokenize/IPC = 70.7 % on a *different* GIL; detok proc = 1.5 % |
| scheduler/GPU overlap | depth-1 device-feedback (LS5) hides the inter-graph gap, but launch re-serializes on the GIL | zero-overhead **overlap scheduler** (`disable_overlap_schedule=False`) runs next-batch CPU scheduling under current-batch GPU compute |
| token delivery | per-token `run_in_executor(None, queue.Queue.get)` on the shared GIL | frontend process streams SSE (`stream_response`, `model_dump_json`) off the scheduler's GIL entirely |
| result | 2792 tok/s, TPOT 4.84 ms, TTFT 84 ms | 4132 tok/s, TPOT 3.49 ms, TTFT 44 ms |

py-spy of the SGLang tree (GIL, steady c16) confirms the isolation: the frontend
process holds **70.7 %** of tree GIL (`stream_response`, `generate_request`,
`model_dump_json`, `recv_pyobj`), the **scheduler process only 27.8 %** — and they
are **different GILs**, so the frontend's SSE/JSON work never stalls the GPU loop.
This is precisely what omoe cannot do in one process: its SSE/executor work (62 %
of its single GIL) directly gates the decode thread's next launch.

## 5. Deliverable — ranked removable seam

**Seam #1 (largest, cleanly removable): the per-token `run_in_executor` SSE-delivery
bridge.**

- **What / where:** `serve_openai.py:_token_queue_cbatch` (lines 858–866) awaits
  `loop.run_in_executor(None, sync_q.get)` **once per token per stream**, bridging
  the decode thread's `queue.Queue` (`_emit`, line 275) to the SSE coroutine. This
  threadpool round-trip (worker wake → `queue.get` → `set_result` → asyncio
  callback) is the **single largest GIL consumer at 42.3 %**.
- **Measured ceiling:** isolated primitive characterization (same 16-stream shape,
  no GPU): current executor-hop **60.39 µs/token** vs the direct
  `call_soon_threadsafe`→`asyncio.Queue.get` bridge **12.32 µs/token** →
  **removable = 48.07 µs/token × 16 = 0.769 ms/step = 13.5 % of the 5.729 ms/step
  cadence** (upper bound if fully on the critical path; realistic translation is
  large because the loop is host/GIL-bound, per §3e). This clears the
  **≥5%-c16 removable/overlappable** naming bar.
- **Guard-safe surface:** `serve_openai.py` is editable serve-layer code (the
  campaign guard's frozen roots are `linear`, `_llama_rmsnorm`, `_llama3_inv_freq`,
  `Llama.__init__/._cos_sin/._attn/.forward/.forward_batched`, and the oracle/gate/
  harness — **none** of which is the HTTP delivery layer). No protected module.
- **Retirement-preservation (the objective's gate):** the change is **delivery-only**.
  The decode thread's `_commit_overlap` still computes each token's exact per-token
  device argmax, applies EOS / max_tokens / max-context retirement at the *same*
  boundary, and calls `_emit` in the *same* order. Only the cross-thread handoff
  changes — threadpool blocking `queue.Queue.get` → `loop.call_soon_threadsafe(
  asyncio.Queue.put_nowait, item)` pushed by `_emit`, consumed by `await
  asyncio.Queue.get()`. **This exact pattern already ships** in
  `serve_openai.py:_token_queue_b1` (the B=1 path), which is proven service-correct.
  No token is added, dropped, or reordered; finish reasons and emission order are
  byte-identical; the D2H / per-token dependency is untouched.
- **Consumer bar note (honest):** 0.769 ms/step is below the alternate ≥1.0 ms/step
  live-replay bar *alone*, but is the largest single removable seam (42 % of the
  binding GIL). Combined with moving SSE JSON framing / socket writes off the
  decode-driving GIL (the +19.8 % MainThread share) — i.e. the SGLang-style
  frontend/scheduler split — the removable envelope exceeds 1.0 ms/step. The exact
  c16 translation must be measured by the manager's causal live-replay A/B (an
  optimization candidate, **out of scope** for this attribution).

**Not the seam (per objective, correctly out of scope):**
- The **~3.8 ms/step `cudaStreamSynchronize`** and the position marshal at
  `graph_decode.py:1013` are the **required** per-token retirement/dependency wait
  (the host must wait for the graph's argmax to retire the token). A pinned/pre-
  staged position buffer could move *where* the wait manifests but not remove the
  required GPU dependency → not a throughput lever guard-safe.
- The **LS5 inter-graph GPU-idle gap** is already consumed (read_pinned wait
  0.035 ms/step; GPU kept busy) — not re-litigated.
- **Admission prefill** (~27 % of decode-thread wall) is required work; making it
  overlap decode (SGLang-style chunked/overlapped prefill) is a larger architectural
  direction, not a small guard-safe seam.

**Verdict:** a ≥5%-c16 removable/overlappable host seam **does exist** (it is *not*
irreducible): the single-process/single-GIL SSE-delivery architecture, whose
largest lever is the per-token `run_in_executor` bridge. It is host/scheduling, not
decode-graph; guard-safe; retirement-preserving. The park-or-new-direction decision
returns to the owner with this evidence.

## 6. recipe_outcomes

- `decode-retirement-overlap-device-feedback` = **HELD**. Its claim (device-feedback
  overlap collapses the inter-graph GPU-idle gap) is confirmed by this session's
  trace: `read_pinned` event-sync waits only **0.035 ms/step** and the per-step
  block is the graph itself (`cudaStreamSynchronize` 3.81 ms), not an idle gap — the
  overlap is working as shipped. It **extends**: the same host-sync-elimination
  technique family now points at a *new* host seam — the per-token `run_in_executor`
  SSE bridge (§5) — which the recipe did not address (it overlapped
  detok/retire, not the token-delivery threadpool hop).

## 7. Files, env, cost

- **Committed (worker-owned):** `scripts/serve_host_attrib.py` — reusable host-
  attribution launcher (runtime monkeypatch of measurement boundaries; never
  imported by the shipped server; `default_on: false`).
- **Uncommitted evidence (orchestrator-owned, under
  `runs/llama31-b200-serve-scheduler-attribution/`):** this `RESULT.md`; `gate.txt`,
  `tg_guardrail*.txt`; `evidence/baseline/` (c16 median-of-5 + /health + accuracy);
  `evidence/hostattrib/` (host budget JSON + delivery micro-bench);
  `evidence/nsys/omoe_c16.nsys-rep` (+ sqlite, live metrics);
  `evidence/pyspy/{wall,gil}.folded`; `evidence/sglang/` (server_info, pstree,
  c16 reps, scheduler gil folded); `evidence/harness/` (bash drivers +
  instrumented servers + `delivery_primitive_microbench.py`).
- **Env:** conda `sglang`; ANE_MODEL_DIR=…/Llama-3.1-8B-Instruct; TMPDIR set;
  `CUDA_VISIBLE_DEVICES=2` (lease). No tip package installed/upgraded.
- **Cost:** one worker session, well under the 4 h budget; 0 optimization
  candidates; 0 product-source edits; 1 SGLang reference launch; 1 invalid TG
  capture retried once.

TASK-DONE llama31-b200-serve-scheduler-attribution
