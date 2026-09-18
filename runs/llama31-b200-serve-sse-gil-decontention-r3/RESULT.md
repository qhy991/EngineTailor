---
slug: llama31-b200-serve-sse-gil-decontention-r3
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 2487.94
metric_after: 2787.36
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-retirement-overlap-device-feedback=HELD
summary: async-native SSE delivery (call_soon_threadsafe + asyncio.Queue) replaces the per-token run_in_executor bridge; exact opposite-order c16 +11.14%/+9.86%, pooled +12.03%, 0 failures, SERIAL parity 45/45 byte-identical.
---

# RESULT — Remove the per-token SSE-delivery GIL bridge (llama31-b200-serve-sse-gil-decontention-r3)

**VERDICT: WIN.** Replacing the per-token `await loop.run_in_executor(None, sync_q.get)`
SSE-delivery bridge with an async-native path — the decode thread hands each item to a
per-request `asyncio.Queue` via one `loop.call_soon_threadsafe(q.put_nowait, item)`, the
SSE coroutine `await q.get()`s it natively — improves the exact same-session VibeSys c16
aggregate tok/s by **+11.14% (OFF→ON) and +9.86% (ON→OFF)**, **pooled +12.03%**
(2487.94 → 2787.36), with **0 failed requests**, byte-identical service semantics, and
GATE PASS. Both opposite-order pairs and the pooled median clear the ≥5% primary bar.
Default flips **ON** (`ANE_SERVE_SSE_ASYNC_DELIVERY=1`) with a byte-identical `=0` rollback.

Decision protocol: (1) MEMORY — serve-structural campaign recipes (overlap, attn-bucket,
rope-fuse) all WINs on the c16 host/scheduling envelope; the delivery seam was the next
host lever. (2) EVIDENCE — the seam is literally in the source (`serve_openai.py:859`
`await loop.run_in_executor(None, sync_q.get)` per token) + a per-token delivery
micro-bench sized it at ~20×/~200–300 µs/token. (3) HYPOTHESIS — the per-token executor
hop + futures machinery is GIL-serialized host tax that re-absorbs the overlap loop's GPU
savings at c16; an async-native queue removes it. (4) TRY — one candidate, env-gated,
smoke after each edit. (5) JUDGE — WIN (both pairs + pooled ≥5%, all guardrails green).

## 1. Environment, exclusivity, loadavg

| field | value |
|---|---|
| box | 1× NVIDIA B200 sm_100, 178 GiB |
| leased GPU | `sha256:2e6b38ab064dc71498f6c23737ea4783d292d59f717055f015b6ac4b643945b0` (physical index 1) via `.gpu-lease` = `CUDA_VISIBLE_DEVICES=1` |
| env | conda `sglang`; Python 3.12.13; torch 2.11.0+cu130; CUDA 13.0; BF16 |
| model | `$HOME/ane-data/models/Llama-3.1-8B-Instruct` |
| base commit | `3b9b91481674580482464a75c20a5ca9a135d62a` |
| server | `python -m omoe.serve_openai --arch llama --host 127.0.0.1 --port 18133 --capacity 16 --max-len 2048` |

**Exclusivity proof:** across all four A/B arms, `nvidia-smi --query-compute-apps` filtered
to the leased UUID showed exactly **1** compute app (my server) per arm; the only other
process on the box (pid 670304, ~30 GiB) sits on a *different* physical GPU
(`GPU-30b619de`), never the lease. `loadavg` during the A/B ranged ~25–30 (shared-box CPU
load from other GPUs' work; the leased GPU itself was idle between arms). The paired
opposite-order design + median-of-5 cancels shared-host drift; OFF-arm and ON-arm medians
reproduce within 3.24% / 2.06% across the two pairs (bar ≤5%).

## 2. Baseline (current tip, before edit)

- `python -m omoe.smoke` → **SMOKE PASS**.
- `python -m omoe.gate_llama 128` → **GATE PASS**: top-1 127/128=**99.2%** (bar 98%), B=4
  64/64=100%, prefix-KV-reuse PASS, "Paris" probe PASS; eager decode 4.70 ms/tok.
- `python -m omoe.gate_llama 128 --negative-control` → **CONTROL PASS** (broken kernel
  convicted: B=1 89.1% / B=4 92.2%, both rejected).
- B=1 TG guardrail (`bench_llama --pp= --tg 4096,8192 --decode 128 --path fast --repeats 5`)
  → TG@4096 **4.997** ms/tok, TG@8192 **5.120** ms/tok (noise-valid).
- One exact c16 baseline arm (pipeline validation) ≈ 2249 tok/s at loadavg ~40.

## 3. Implementation (diff confined to `omoe/serve_openai.py`)

Single candidate, kill-switch `ANE_SERVE_SSE_ASYNC_DELIVERY` (default **ON** after WIN;
`=0` = byte-identical legacy bridge). +104/−3 lines, one file. Guard: `python -m
orchestrate.guard main` → **PASS — judges and oracle untouched**.

- `_AsyncDelivery(loop, asyncio.Queue)` — a `__slots__` sink whose `.put(item)` does one
  `loop.call_soon_threadsafe(q.put_nowait, item)`. It **duck-types the `.put` half of the
  `queue.Queue`** the decode thread already uses via `_emit` / `_finish` / `_fail`, so the
  admit/retire loop is **byte-unchanged** — only the sink object differs.
- `submit(..., *, deliver=None)` — when a sink is passed, `_Job.out = deliver` (else the
  legacy `queue.Queue`). No change to tokenize, admission, prefill, or retirement.
- `_token_queue_cbatch` — ON branch: create the per-request `asyncio.Queue`, `submit` with
  an `_AsyncDelivery` sink, `await aq.get()` (no `run_in_executor`, no per-token future).
  OFF branch is the **verbatim** original `run_in_executor` loop.
- `/health` surfaces `sse_async_delivery` for A/B attestation.

`call_soon_threadsafe` is the correct decode-thread→loop bridge; `put_nowait` runs on the
loop thread (queue never mutated cross-thread); the queue is unbounded (like the legacy
`queue.Queue`) so nothing blocks/drops. This is the **same pattern `_token_queue_b1`
already used** in this file, extended to the cbatch path.

## 4. Service-semantic parity (OFF vs ON) — HTTP streaming path

Deterministic battery (45 cases: max_tokens=1 first-token retire, natural-EOS, 24-way
mixed concurrent turnover, 16-way same-length capacity-boundary). Each case records the
ordered per-chunk `(text, finish_reason)` sequence + count. Driver:
`runs/…/evidence/parity_http.py` (drives the REAL streaming path).

| comparison | result | interpretation |
|---|---|---|
| **SERIAL OFF vs ON** (concurrency=1, deterministic slots) | **45/45 byte-identical**, 2873 chunks each, 0 errors, all finish="length" | **transport is exact** — no dropped/duplicated/reordered/extra tokens; identical finish reasons + counts |
| CONCURRENT OFF vs OFF (determinism control) | 40/45 (5 flips) | the *same* OFF path disagrees on 5/45 purely from batch-position slot-race attention numerics (near-tie greedy flip) |
| CONCURRENT OFF vs ON | 39/45 (6 flips) | statistically identical to the OFF-vs-OFF control (6 vs 5) → the concurrent variation is inherent engine nondeterminism, **not** the delivery change |

The delivery swap moves already-computed `(piece, finish)` tuples and provably cannot alter
token content; the SERIAL 45/45 isolates and proves that, and the OFF-vs-OFF control
quantifies the pre-existing concurrent-batch greedy-flip rate. Total chunk count is
conserved (2873) in every comparison.

## 5. GIL / seam-removal proof

**Per-token delivery micro-bench** (`runs/…/evidence/micro_delivery_bench.py`, the faithful
reproduction of the attribution's µs/token methodology — isolates moving one tuple from a
producer thread to an asyncio consumer):

| regime | OFF µs/tok | ON µs/tok | removed µs/tok | speedup |
|---|---|---|---|---|
| idle | 218.33 | 9.61 | 208.72 | **22.72×** |
| GIL-contended | 316.42 | 16.22 | 300.20 | **19.51×** |

The async path is ~20× cheaper per token; the per-token `run_in_executor` round-trip is the
removed seam, and it amplifies under GIL contention (the LS13 serialization point).

**`py-spy --gil` OFF vs ON** (`runs/…/evidence`, `gil_aggregate.py` over the raw profiles):
serving-GIL share is decode-loop-dominated in both arms (OFF 92.1% / ON 93.0%),
http+asyncio-infra OFF 7.5% / ON 6.8%, and the SSE-delivery frames register **0.0% in
BOTH arms**. This is an **instrument limitation, recorded honestly**: `py-spy --gil`
stop-the-world sampling serializes the single process (it even crashed the ON load under
it), so it cannot resolve the seam — whose cost is *cross-thread scheduling latency*, not
GIL-holding compute. The micro-bench above (and the end-to-end c16 A/B below) are the
faithful quantitative instruments. The attribution's "42.3% / 48.07 µs/token / 0.769
ms/step" figure was itself a micro-bench, which the table above reproduces in kind.

## 6. Clean-exclusive exact c16 A/B (primary acceptance)

Two opposite-order pairs, fresh server per arm baked to the arm (health-attested
`sse_async_delivery`), 1 discarded warmup + **5 retained** literal client runs
(`benchmark.py --concurrency 16 --duration 20 --max-tokens 128 --temperature 0`). Driver:
`runs/…/c16_ab.sh`; summary: `c16_summary.py`.

| arm | delivery | run1 | run2 | run3 | run4 | run5 | **median** | failed |
|---|---|---|---|---|---|---|---|---|
| p1_off | False | 2325.76 | 2422.50 | 2458.19 | 2621.62 | 2517.69 | **2458.19** | 0 |
| p1_on  | True  | 2651.88 | 2712.19 | 2839.54 | 2731.96 | 2873.45 | **2731.96** | 0 |
| p2_on  | True  | 2576.38 | 2794.61 | 2796.03 | 2788.18 | 2786.54 | **2788.18** | 0 |
| p2_off | False | 2242.50 | 2436.41 | 2597.54 | 2537.88 | 2620.68 | **2537.88** | 0 |

| comparison | OFF | ON | Δ |
|---|---|---|---|
| **pair 1 (OFF→ON)** | 2458.19 | 2731.96 | **+11.14%** |
| **pair 2 (ON→OFF)** | 2537.88 | 2788.18 | **+9.86%** |
| **pooled median** | 2487.94 | 2787.36 | **+12.03%** |

- Both pairs AND the pooled median clear the ≥5% primary bar. **0 failed requests** across
  all 20 retained runs (bar 0). Reproducibility: OFF p1-vs-p2 3.24%, ON p1-vs-p2 2.06%
  (bar ≤5%). Exclusivity + loadavg attested per arm.
- **Latency also improves** (median across each arm's 5 runs, ms):

| arm | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | e2e p99 |
|---|---|---|---|---|---|
| p1_off | 106.21 | 559.68 | 5.26 | 8.73 | 1183.56 |
| p1_on  | 74.17 | 412.67 | 4.97 | 7.68 | 1026.38 |
| p2_on  | 76.78 | 413.99 | 5.00 | 7.53 | 1029.64 |
| p2_off | 111.82 | 547.61 | 5.18 | 6.23 | 1173.66 |

TTFT p50 drops ~107→~75 ms and e2e p99 ~1178→~1028 ms ON — consistent with removing the
per-token host serialization from the SSE path. OFF arms also show higher run-to-run
spread (12–15%) than ON (8%), the expected signature of a GIL-contention-sensitive path.

## 7. Final guardrails (post-edit, default path = ON)

- `omoe.smoke` → **SMOKE PASS** (incl. new recipe `sse-delivery-async-native-gil-decontention` OK).
- `omoe.gate_llama 128` → **GATE PASS**: 127/128=**99.2%**, B=4 100%, KV-reuse PASS,
  "Paris" PASS; eager 4.72 ms/tok. (Model path untouched by a serve-only change.)
- `omoe.gate_llama 128 --negative-control` → **CONTROL PASS** (89.1% / 92.2% rejected).
- Service parity → SERIAL 45/45 byte-identical (§4).
- B=1 TG guardrail (noise-valid re-run): TG@4096 **4.857** (0.972× baseline), TG@8192
  **5.035** (0.983× baseline) — both **within tip ×1.01** (in fact below baseline; the
  bench path does not touch `serve_openai.py`). The first attempt flagged NOISE FAIL
  (host-contention span 0.372>0.300 ms on the shared box), retried once → noise-valid.

## 8. recipe_outcomes

- `decode-retirement-overlap-device-feedback` = **HELD** — the overlap/retirement loop
  stays in place and beneficial; this task removes the host SSE-delivery seam that was
  re-absorbing its GPU savings at c16, so the two compose (overlap frees GPU time, async
  delivery keeps the host from re-serializing it).
- `sse-delivery-async-native-gil-decontention` = **WIN** — new recipe added
  (`recipes/sse-delivery-async-native-gil-decontention.md` + INDEX).

## 9. Files / notes / cost

- **Committed (worker-owned):** `omoe/serve_openai.py` (+104/−3),
  `recipes/sse-delivery-async-native-gil-decontention.md`, `recipes/INDEX.md`.
- **Uncommitted (orchestrator-owned, this dir):** `RESULT.md`, `runs/…/` (drivers
  `c16_ab.sh`, `c16_driver.sh`, `gil_only.sh`, `parity_full.sh`, `parity_session.sh`,
  `gil_parity_session.sh`; analyzers `c16_summary.py`, `gil_aggregate.py`; `evidence/`
  `parity_http.py`, `micro_delivery_bench.py` + all JSON/raw samples and logs).
- **Contract-citation ambiguity (recorded per directive):** the TASK headroom cites
  `runs/llama31-b200-serve-scheduler-attribution/RESULT.md §§3b–3c`, which is **not present
  on this box** (runs/** are untracked and archived after verification). The seam it
  describes is nonetheless *literally in the source* (`omoe/serve_openai.py:859` in the
  base, `await loop.run_in_executor(None, sync_q.get)` per token), so the mechanism, edit
  surface, and micro-bench methodology were resolved directly from the source + TASK.md.
  `.task-contract.json warnings` was empty.
- **Kill switch / rollback:** `ANE_SERVE_SSE_ASYNC_DELIVERY=0` restores the byte-identical
  legacy `run_in_executor` bridge.
- **Cost:** one worker session; ≈3 h wall (baselines + 1 implementation candidate + parity
  + micro/py-spy + 4-arm c16 A/B + guardrails), well under the ≤5 h budget.

TASK-DONE llama31-b200-serve-sse-gil-decontention-r3
