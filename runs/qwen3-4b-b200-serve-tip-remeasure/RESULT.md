---
slug: qwen3-4b-b200-serve-tip-remeasure
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 1796.0
metric_after: 2882.1
metric_direction: higher
sla_target:
metric_level: L2
cell: 9
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-retirement-overlap-device-feedback=DID_NOT_HOLD;sse-delivery-async-native-gil-decontention=HELD
summary: current-tip Qwen c16 is 2882 tok/s (+60% vs stale 1796) but only 0.52x fresh SGLang 0.5.15; the two inherited switches attribute small on Qwen (retire +2-4%, SSE +3.5% throughput but REQUIRED for stable sustained c16), and the c16 envelope is host/prefill-bound (decode graph = 47% of wall), so S4 focused-decode savings transfer at a heavy ~0.19x discount.
---

# RESULT — S2: Qwen c16 inherited-WIN board + switch attribution + SGLang anchor

**Measurement/attribution task — 0 optimization candidates, 0 product source
edits, no merge. `verdict: STOP` = measurement complete (NOT a rejection).**
This board replaces the stale 2026-07-23 row (omoe 1796 vs VibeSys 1609) and
adds the SGLang 0.5.15 parity anchor cell 9 never had, plus the OFF↔ON
attribution of the two arch-generic switches merged since that row.

## 0. Exclusivity / environment / guardrails

| item | value |
|---|---|
| Leased GPU (`.gpu-lease`) | `CUDA_VISIBLE_DEVICES=2` → physical idx 2, **UUID `sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7`** |
| Exclusivity | leased GPU 0 MiB / 0% before every arm; 0 MiB after every clean shutdown (proven each arm; other GPUs never touched) |
| loadavg (session span) | **26.0 → 33.2** (rose over session; other co-tenant CPU load — relevant, see §5) |
| commit | `c54c221c4812a9ddafc940b56264407b457b4e7f` (task branch tip) |
| env | conda `sglang`; torch **2.11.0+cu130** (cuda 13.0); py 3.12.13; **sglang 0.5.15**; flashinfer-python 0.6.12; 1× B200 sm_100 |
| `python -m omoe.smoke` | **PASS** (all imports + op harness) |
| `python -m omoe.gate 128` | **GATE PASS** — top-1 126/128 = 98.4%; all 8 stages PASS; "Paris" probe ✓; graph decode 2.70 ms/tok |
| `python -m omoe.gate 128 --negative-control` | **CONTROL PASS** — convicts broken B=1 + batched kernels (14.8% / 12.1%) |
| B=1 TG guardrail (`bench_pp_tg`) | @4k **2.671** ms/step (tip 2.671, ratio 1.000), @8k **2.815** ms/step (tip 2.805, ratio 1.004) — both within tip ×1.01 ✓ |
| serve path (`probe_serve_path.py --expect batched_graph_decode`) | **SERVE PATH PASS** on every omoe arm — model-backed `batched_graph_decode` graph replay, eager decode stayed off |

Product source unchanged (`git status`: only untracked `runs/**` + dispatch
state). All measurement helpers live untracked under
`runs/qwen3-4b-b200-serve-tip-remeasure/` (`arm.sh`, `sglang_arm.sh`,
`nsys_capture.sh`, `collect.py`, `micro_sse.py`).

## 1. Same-session exact VibeSys c16 board — current tip (omoe), REPLACES 1796 row

omoe server: `python -m omoe.serve_openai --arch qwen3 --port 18150 --capacity 16
--max-len 2048`; `/health` attests `arch qwen3, capacity 16, serve_path
batched_graph_decode, retire_overlap true, sse_async_delivery true, batched_prefill
true, pad_bucket true`. VibeSys accuracy check **PASSED**. Protocol: server
prewarm (45 s) → 1 warmup rep discarded → **median of 5** literal client JSONs,
concurrency 16 / duration 20 / max_tokens 128 / temp 0. 0 failed requests.

| metric | current tip (omoe) | stale 2026-07-23 row | Δ |
|---|---:|---:|---|
| **aggregate output tok/s (median of 5)** | **2882.1** | 1796.0 | **+60.5 %** |
| samples (5 reps) | 2918.2 / 2893.7 / 2882.1 / 2850.5 / 2862.4 (spread 2.35 %) | — | |
| request throughput | 22.52 req/s | — | |
| TTFT p50 / p99 | 144.2 / 379.6 ms | 181.2 / — ms | faster |
| TPOT p50 / p99 | 4.237 / 6.13 ms | 7.51 / — ms | faster |
| e2e p99 | 889.7 ms | — | |
| completed / failed (5 reps) | 2288 / **0** | — | |

**Reproduce-within-5%:** the tip config (retire+SSE ON) was measured on 6
independent boots; the 4 well-warmed arms cluster **2814–2882 tok/s (2.4 %
spread)** ✓. Two arms dipped to ~2603 during loadavg spikes (33+) — these are
the box-load-drift outliers that drive §3/§5. **Warmup note:** under loadavg ~26+
a single discarded warmup is insufficient (rep1 still ramps: 2278→2524→~2590);
an explicit 45 s server prewarm before the 6 reps was required to land the
median-of-5 on the steady plateau (memory `omoe-c16-ab-warmup-ramp`). This is a
measurement-hygiene device (server warming), not a workload change.

## 2. Switch attribution — OFF↔ON opposite-order pairs (Qwen path)

Each arm: fresh boot with the switch **baked in** and attested by `/health`,
accuracy PASS, prewarm, 1 warmup discarded, median of 5, 0 failed (except the
legacy-SSE failure documented below, which is itself the finding).

### 2a. `ANE_SERVE_DECODE_RETIRE_OVERLAP` (SSE async ON in both arms)

| pair | order | OFF tok/s | ON tok/s | Δ agg | Δ TPOT p50 |
|---|---|---:|---:|---:|---:|
| P1 | OFF→ON | 2531.6 | 2875.7 | **+13.59 %** | +7.57 % |
| P2 | ON→OFF | 2548.7 | 2605.8 | **+2.24 %** | +3.49 % |
| P3 | ON→OFF | 2688.2 | 2602.6 | **−3.18 %** | — |
| **pooled (n=3 each)** | | **2548.7** | **2605.8** | **+2.24 %** | **+3.52 %** |

The per-pair aggregate Δ (**−3 % … +14 %**) **exceeds the ±10 % box-load drift
band** (identical-config reboots span 2603–2882), so retire-overlap's realized
c16 **throughput** share on Qwen is **≤ the noise floor — central estimate low
single-digit % (+2–4 %)**. The more drift-robust TPOT p50 says +3.5 % faster
decode cadence. Pairs do **NOT** agree within 5 % on aggregate (they bracket the
effect); they agree that it is *small*.

**vs Llama +51.30 % → heavily discounted / DID_NOT_HOLD.** Mechanism: the
recipe's precondition is "a live trace shows a ≥1 ms/step host-serialized
inter-graph GPU-idle gap." On Llama that gap was **3.726 ms/step** because it was
measured against the **old `run_in_executor` SSE** (heavy GIL contention). On
current Qwen tip the async-SSE fix is **already ON in the retire-OFF baseline**,
so the contention that created the gap is already gone — the §5 trace shows the
steady decode cadence is **already a tight 3.59 ms/step with no host gap** even
with retire ON. There is almost nothing left for retire-overlap to overlap → the
two switches are **partial substitutes** for the same host seam, and retire's
*inherited marginal share* on Qwen is small.

### 2b. `ANE_SERVE_SSE_ASYNC_DELIVERY` (retire ON in both arms)

Two findings — a stability finding (dominant) and a drained-throughput Δ.

**Stability (the headline):** under genuine **sustained** c16 (6×20 s reps
back-to-back, no gaps), the legacy path `=0` **FAILED** — arm `sse_off_p1`
rep4/rep5 returned **41199 / 40688 failed requests** ("All connection attempts
failed": the single event loop can no longer `accept()` under the per-token
`run_in_executor` load → connection refusals cascade). The async path `=1`
sustained all reps clean at *higher* throughput, so this is **server-side and
specific to the legacy path**, not client port exhaustion. **Async delivery is
REQUIRED for stable sustained c16 on Qwen, not merely a throughput bump.**
(Invalid capture retried once per contract: re-run with 8 s inter-rep drain
recovers to clean 0-failure reps → the failure is cumulative executor/backlog
exhaustion that recovers with idle time.)

**Drained throughput Δ** (8 s inter-rep drain, clean 0-fail both arms):

| pair | order | OFF tok/s | ON tok/s | Δ agg | Δ TPOT p50 |
|---|---|---:|---:|---:|---:|
| S1 | OFF→ON | 2710.9 | 2814.3 | **+3.81 %** | — |
| S2 | ON→OFF | 2753.2 | 2841.3 | **+3.20 %** | — |
| **pooled** | | **2732.1** | **2827.8** | **+3.50 %** | **+4.48 %** |

SSE pairs **agree within 5 %** (+3.81 % / +3.20 %). **vs Llama +12.03 % →
discounted to +3.5 % throughput, but the mechanism HELD** (below) and the
stability benefit is a *stronger* Qwen finding.

**Per-token delivery micro-bench** (the recipe method — NOT py-spy `--gil`, which
perturbs the seam to ~0 % in both arms; `runs/.../micro_sse.py`):

| path | idle us/tok | note |
|---|---:|---|
| ON (`call_soon_threadsafe`+`asyncio.Queue`) | **9.78** | matches recipe's 9.6 |
| OFF (`run_in_executor` per token) | **70.95** | **7.3× seam**, single-consumer *lower bound* |

The single-consumer bench under-states the seam vs the recipe's 218 us (16-way);
the true 16-way manifestation is the **arm failure** above. (GIL-contended
numbers — ON 4067 / OFF 14500 us/tok, 3.6× — are inflated by an over-aggressive
spin thread under loadavg 33 and reported as directional only.) **Mechanism
HELD:** the async sink is measurably ~7× cheaper per token and demonstrably
required for stability.

## 3. Pinned SGLang 0.5.15 c16 parity anchor (same box, same day, same benchmark.py)

`python -m sglang.launch_server --model-path $ANE_MODEL_DIR --port 18151 --dtype
bfloat16 --mem-fraction-static 0.8 --trust-remote-code --disable-radix-cache`
(sglang **0.5.15**). Same VibeSys `benchmark.py`, distinct PROMPT_POOL prompts
(G4). 0 failed.

| metric | omoe tip | SGLang 0.5.15 | omoe/SGLang |
|---|---:|---:|---:|
| **aggregate output tok/s** | **2882.1** | **5579.2** | **0.517×** |
| samples spread | 2.35 % | **1.02 %** | — |
| TPOT p50 | 4.237 ms | **2.495 ms** | 1.70× slower |
| TTFT p50 | 144 ms | **43 ms** | 3.3× slower |
| e2e p99 | 890 ms | 431 ms | — |
| completed / failed (5 reps) | 2288 / 0 | 4400 / 0 | — |

**omoe is at 0.52× fresh SGLang c16 — far below the parity goal (≥0.99×).** The
comparison is **fair**: both generate the full 128 tok/req at temp 0 (omoe
2882/22.5=128; SGLang 5579/44=127), so SGLang's ~1.93× is real per-token and
per-request speed, not token-count inflation. SGLang's accuracy check "FAILED"
only because it serves Qwen3 in **thinking mode** (`<think>…` verbosity buries the
short known-answer/sentinel targets) — the server is functionally correct (0
transport errors, determinism 4/4). SGLang's **1.02 % spread** (vs omoe's up to
20 % under the same box load) is itself decisive host-bound evidence: SGLang's
multi-process arch (separate tokenize/schedule/detokenize) is immune to the
single-process GIL contention that makes omoe load-sensitive. This inverts the
stale VibeSys comparison (VibeSys ≠ SGLang): against the strong reference, cell 9
omoe is behind, consistent with the Llama structural finding (0.677× vs SGLang
paged-KV).

## 4. Residual G=1 admit share (steady c16, from `/health` admit counters)

Over the tip board's 6 steady reps (benchmark-only delta):

| level | total | batched (G≥2) | **G=1 (singleton) share** |
|---|---:|---:|---:|
| admit **groups** | 1793 | 523 (29.2 %) | **70.8 %** |
| admit **rows** | 2736 | 1466 (53.6 %) | **46.4 %** |

**Most prefill admits are singletons (70.8 % of groups), but batched groups carry
the majority of rows (53.6 %).** Interpretation for S5: prefill admission
batching is *partially* effective at the row level, yet the c16 workload
(max_tokens=128 → constant request turnover) forces a large singleton-group
stream (one request finishes, one arrives, admitted alone). The residual
singleton share is **material headroom** for admission/prefill batching →
**S5 stays UNBLOCKED** (the dominant lever is prefill/admission, see §5), while
noting that ~54 % of rows already batch.

## 5. Host-bound vs GPU-bound verdict + transfer discount (≤2 traces)

One valid nsys trace (`--trace=cuda,nvtx,osrt --sample=cpu`, `--delay=78
--duration=8`) of the steady c16 loop (first capture invalid = truncated during
report finalization; retried once → valid 6.7 MB `.nsys-rep`). This nsys build
did not emit GPU kernel-exec rows for graph-captured kernels, but the CUDA-API +
memop timeline is decisive.

**Steady window (7.79 s):**
- Decode-graph replay cadence (inter-`cudaGraphLaunch`): **median 3.592 ms/step**
  (p10 3.572, p90 3.615 — extremely tight); D2H token-readback cadence matches at
  3.593 ms. → **The steady DECODE inner loop is GPU-bound**: cadence = graph exec,
  **no host idle gap** — retire-overlap's mechanism *does* hold on the inner loop.
  (B=1 graph is 2.70 ms/tok; B=16 cadence only 3.59 ms → decode is
  bandwidth-bound, batching nearly free.)
- **BUT decode-graph replays occupy only 1031 × 3.59 ms = 3.70 s = 47.5 % of the
  window.** The other ~52.5 % is **eager prefill**: 116 705 `cudaLaunchKernel` +
  14 101 `cuLaunchKernelEx` + 8 977 `cudaLaunchKernelExC` = ~140 k host-side eager
  launches in 7.79 s (~18 k/s), plus `cudaStreamSynchronize` totalling 3.23 s
  (72 % of API time). Constant request turnover (max_tokens=128) + 70.8 %
  singleton admits → constant, un-batched, eager prefill serialized against decode
  on the one process/GIL.

**Verdict: the Qwen c16 THROUGHPUT ENVELOPE is HOST/PREFILL-bound**, even though
the decode inner loop is GPU-bound. The async-SSE fix freed the decode step's GIL
seam (steady cadence is clean), so the envelope is no longer *decode-gap*-bound —
it is now bound by **prefill/admission host serialization** (decode runs only
~47 % of wall) and the single-process GIL, exactly what SGLang's multi-process
1.93× lead + immunity to load confirms.

**Transfer discount for S4:** a focused-decode GPU saving touches only the ~47 %
decode duty cycle and is further Amdahl-limited by the ~53 % host-serialized
prefill. **Do NOT assume ~1× translation.** Apply the LS12 **~0.19× discount**
(hard ceiling ~0.47× = decode duty cycle) to any S4 focused-decode ms/step
saving. A later consumer WIN needs ≥5 % exact same-session c16 or ≥0.50 ms/step
focused-decode saving *plus* ≥3 % exact c16 — and on this host-bound envelope the
higher-leverage direction is **prefill/admission batching (S5)**, not decode.

## 6. recipe_outcomes

- **`decode-retirement-overlap-device-feedback` = DID_NOT_HOLD.** Precondition
  (≥1 ms/step host-serialized inter-graph gap) is **not met** on Qwen tip: async
  SSE already removed the GIL contention, so the retire-OFF baseline decode
  cadence is already tight (trace 3.59 ms, no gap) and OFF→ON gives only +2–4 %
  c16 (within noise) vs Llama +51.30 %. The device-feedback *mechanism* is sound
  (it keeps the inner loop tight) but its **inherited Qwen c16 share is small**
  because its precondition was pre-consumed by the sibling switch.
- **`sse-delivery-async-native-gil-decontention` = HELD.** The per-token seam
  reproduces (micro-bench 7.3× cheaper, ON 9.78 vs OFF 70.95 us/tok, matching the
  recipe's ON≈9.6), and on Qwen the legacy path additionally **fails under
  sustained c16** — so the async sink is required for stability. Throughput share
  discounts from +12.03 % to +3.5 %, but the mechanism + a stronger stability
  benefit hold.

## 7. Files / cost

- Untracked helpers + evidence: `runs/qwen3-4b-b200-serve-tip-remeasure/`
  (`arm.sh`, `sglang_arm.sh`, `nsys_capture.sh`, `collect.py`, `micro_sse.py`;
  `arms/*/` literal client JSONs + `/health` snapshots + accuracy/probe logs;
  `nsys/c16.nsys-rep`; `logs/` gate/control/TG/micro-bench).
- Client JSONs: `/tmp/qwen3-serve-tip-remeasure-c16.json` (last),
  TG `/tmp/qwen3-serve-tip-remeasure-tg.jsonl`.
- Cost: 1 worker session, ~3.5 h wall, 1 leased B200. 0 optimization candidates,
  0 product source edits, no default-path change, no merge.
- Referenced-but-absent-in-worktree (background rationale only, not
  machine-critical; contract had no warnings): `campaigns/qwen3-4b-b200-serve-transfer/OBJECTIVE.md`,
  `docs/MANAGER-BRIEF-qwen3-serve-transfer.md`. All machine authorities
  (`.task-contract.json`, gate, benchmark, guardrail) were present and honored.

## 8. New levers for BACKLOG (via RESULT, not an extended run)

1. **Prefill/admission batching is the dominant Qwen c16 lever** (decode is only
   47 % of wall; 70.8 % singleton admits). A prefill-side batching/scheduling win
   would translate near-1× where a decode win translates ~0.19×.
2. **Single-process GIL / prefill↔decode serialization** is the structural gap to
   SGLang (0.52×). A multi-stream or process-separated prefill (SGLang-style
   overlap of prefill with decode) is the high-ceiling direction.
3. SSE legacy-path **failure under sustained c16** confirms async delivery must
   stay default-ON; consider a `/health`-surfaced accept-backlog watchdog.

TASK-DONE qwen3-4b-b200-serve-tip-remeasure
