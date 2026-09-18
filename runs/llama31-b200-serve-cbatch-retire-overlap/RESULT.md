---
slug: llama31-b200-serve-cbatch-retire-overlap
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 1558.2
metric_after: 2357.6
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: Device-feedback retirement-overlap decode loop hides the causally-isolated 3.726 ms/step host-serialized inter-graph gap (collapsed to 0.306 ms/step), lifting exact VibeSys c16 aggregate tok/s +51.30% pooled (1558.2 -> 2357.6), both opposite-order pairs noise-valid, GATE PASS, service-semantic parity 32/32.
---

# RESULT — remove one causal c16 retirement serialization with device feedback

Task `llama31-b200-serve-cbatch-retire-overlap` (campaign
`llama31-8b-b200-serve-cbatch`, cell 10, backlog LS5, Phase-4 optimization-floor
item 1.1 "close host-sync"). Worker `claude-opus-4-8[1m]`, 2026-07-24, one
exclusively-leased B200 (`CUDA_VISIBLE_DEVICES=0`, GPU-30b619de).
**Verdict: WIN** — default flips ON behind `ANE_SERVE_DECODE_RETIRE_OVERLAP`
(rollback `=0` is byte-identical to the shipped synchronous loop).

## TL;DR

A live steady-full-B16 nsys trace causally isolated a **p50 3.726 ms/step**
(mean 3.900, min 1.520, max 7.135) **CPU-controlled inter-graph GPU-idle gap**:
the GPU sits idle between graph replays while the host observes each step's
argmax (to marshal the next step's input token) — memcpy inside the gap is only
0.011 ms/step, and the D2H `tolist` wait (0.069 ms after graph end) merely
overlaps the graph rather than being removable copy. The gap clears the ≥1.0
ms/step causal razor (every one of 127 gaps ≥ 1.0 ms). Feeding the next input
token back **on device** (`input_ids.copy_(next_ids)`, the graph already writes
`next_ids=argmax` on device) breaks the host dependency so consecutive replays
autoregress back-to-back while the host detok/SSE/retire overlaps the next graph
(depth-1 pipeline, one speculative step discarded by slot identity). Measured:
inter-graph gap **3.726 → 0.306 ms/step**, cadence **9.139 → 5.721 ms/step**,
and exact VibeSys c16 aggregate tok/s **+51.30% pooled** (pair1 +52.17%, pair2
+50.45%), noise-valid, 0 failed requests, GATE PASS, service-semantic parity
32/32 byte-identical.

## 1. Contract, memory, recipes

`.task-contract.json` was read first (v1, `warnings: []`): model
`meta-llama/Llama-3.1-8B-Instruct`, bf16, one B200; primary metric exact VibeSys
c16 aggregate output tok/s (higher); gate `python -m omoe.gate_llama 128`;
budget = exactly 1 device-feedback/retirement-overlap candidate after one
current-tip causal trace, ≤1 baseline + ≤1 candidate nsys capture, ≤1 invalid
performance-pair retry. **Ambiguity recorded:** TASK.md names the campaign
`llama31-8b-b200-serve-structural`, but the on-disk campaign is
`llama31-8b-b200-serve-cbatch` (cell 10 OPEN, backlog LS5 ELIGIBLE); the
`OBJECTIVE.md`/`PLAN.md` under the cbatch campaign governed. No benchmark, gate,
metric, repeat, or budget ambiguity resulted.

Memory consulted: EXPERIENCE 2026-07-16 (qwen3.5-2b in-graph argmax sync-free
`generate()` — MERGED, "the host-sync lever", feed argmax back on device) is the
direct prior art; this task extends that B=1 mechanism to continuous-batch
retirement/admission. `runs/llama31-b200-serve-b16-rope-fuse` (STOP: real 0.55
ms/step GPU saving moved c16 only +0.8% because the step is **host-bound**) is
the complementary evidence — this task removes the *host* bound rather than a
*device* one.

Recipes consulted (`recipes/INDEX.md`):

| recipe | prior verdict | held here |
|---|---|---|
| `rmsnorm-fused-kernel-substitution`, `residual-add-norm-fusion`, `qk-norm-rope-fusion-under-graph`, `kv-write-fusion-combined-buffer` | WIN/COND (GPU-time) | Not applicable — this is a host-sync task, not a kernel/fusion task. The rope-fuse sibling already showed device-time cuts are masked at this host-bound step. |
| `attn-backend-gputime-under-graph` | ANTI to eager-wall claims | Held in spirit: I measured **GPU-timebase** inter-graph gaps (CUPTI GRAPH_TRACE), never eager wall, and separated the D2H graph-wait from the removable host gap. |
| (new) `decode-retirement-overlap-device-feedback` | — | Drafted (WIN): the transferable mechanism (this run). |

## 2. Environment and exclusivity

Physical GPU **sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6** (`CUDA_VISIBLE_DEVICES=0`,
the `.gpu-lease`), 0 MiB / 0% / 0 compute procs before work. Python 3.12.13,
torch 2.11.0+cu130, CUDA 13.0, B200 sm_100. Commit at start `594bc035`
(= `.task-base`). Vendor probe green (`runs/.../vendor-env.md`): FlashInfer
0.6.12, DeepGEMM 0.1.4, Triton 3.6.0, sgl-kernel 0.4.4, SGLang 0.5.15,
`flash_attn.cute` — no install/upgrade/site-packages edit. Server:
`python -m omoe.serve_openai --arch llama --host 127.0.0.1 --port 18133
--capacity 16 --max-len 2048`. Exact client from `.task-contract.json`
(concurrency 16, duration 20, max_tokens 128, temperature 0).

**Exclusivity note:** during the *final B=1 TG guardrail* phase only (after the
c16 A/B pairs had already completed under proven exclusivity, GPU idle 0 MiB
between every arm), a foreign process `python eval_driver.py` (pid 3865937,
7126 MiB) appeared on GPU 0 and corrupted two TG attempts with thermal/contention
noise (span 0.67–1.81 ms ≫ 0.30). The B=1 `forward_static` path is byte-identical
between OFF and ON (this candidate only touches the cbatch decode loop), so it
cannot regress by construction; the noise-valid TG below was taken once the GPU
returned to exclusivity.

## 3. Unchanged baseline (step 1)

| check | result |
|---|---|
| `python -m omoe.smoke` | SMOKE PASS |
| `python -m omoe.gate_llama 128` | **GATE PASS** 127/128 = 99.2%, B=4 64/64, prefix-KV OK, "Paris" OK; eager decode 4.80 ms/tok |
| `python -m omoe.gate_llama --negative-control` | CONTROL PASS (B=1 114/128 REJECTED, B=4 59/64 REJECTED) |
| B=1 TG guardrail (tip) | **TG@4096 4.953 / TG@8192 5.082 ms/tok** (path=fast, norm=flashinfer, noise-valid). Accepted-tip ×1.01 ⇒ ≤ 5.003 / 5.133 |
| tip c16 baseline arm | median-of-5 **1565.5 tok/s** (1359.9/1565.5/1544.6/1598.5/1610.0), accuracy PASS (6/6, 8/8, 4/4, 0 transport err), 0 failed, TPOT p50 ~9.06–9.64 ms, GPU idle after |

## 4. Causal razor — steady full-B16 nsys trace (step 2)

One baseline nsys capture (`--capture-range=cudaProfilerApi`), 16 simultaneous
distinct-prompt requests driving a lockstep window; armed after 32 full-B16
steps, captured **128 consecutive full-B16 decode steps** (full_streak 159, all
active=16). This lockstep window is a **conservative lower bound** on the real
serving gap — continuous-batch turnover only *adds* host work (admission
prefill). All GPU↔host alignment is in the nsys timebase (NVTX `decode_step`
ranges + CUPTI `GRAPH_TRACE`/`MEMCPY`/`RUNTIME`).

| measure (128 steps, nsys timebase) | value |
|---|---|
| graph GPU duration | p50 **5.415** ms (mean 5.415) |
| step cadence (graph[N+1].start − graph[N].start) | p50 **9.139** ms (mean 9.315) |
| **inter-graph GPU-idle gap** (graph[N+1].start − graph[N].end) | **p50 3.726, mean 3.900, min 1.520, max 7.135 ms** |
| memcpy GPU-time **inside** the idle gaps | **0.011 ms/step** (n=635; 1 D2H + 2 H2D + 2 D2D, 128–256 B) |
| graph-end → tolist return (D2H sync return) | p50 **0.069 ms** — the D2H waits for the graph *result*, overlapping GPU, NOT removable copy |
| next-step replay-entry → graph launch (host marshal + launch) | p50 **3.483 ms** — owns the gap |

**Separation the task demands:** (1) required GPU-dependency wait inside
`tolist`/D2H = the 5.415 ms graph itself (the D2H returns 0.069 ms after graph
end); (2) physical memcpy GPU time in the gap = 0.011 ms/step; (3) CPU
marshalling/observe/retire/admit = the rest; (4) the overlappable gap = the whole
**3.726 ms/step** (GPU idle, negligible in-gap GPU work).

**What owns the gap.** A clean single-threaded probe (no server/HTTP) put the
*intrinsic* host cost at ~0.1 ms/step (`torch.tensor(list,cuda)×2` 0.046 ms,
device feedback 0.014 ms, `tolist` 0.017 ms; full sync `replay()` 5.52 ms ≈ graph).
So the 3.7 ms gap is **GIL/thread contention** in the multithreaded server (the
decode thread vs. 16 concurrent SSE consumers), not raw marshalling — and because
the graph runs on the GPU without the GIL, moving the contended host turn off the
critical path collapses the gap.

**Razor:** median 3.726 ms/step ≥ 1.0 ms/step, every one of 127 gaps ≥ 1.0 ms,
CPU-controlled and overlappable by a device-resident next token. **Precondition
met → code the one candidate.** Exact event ordering and why the next replay's
data deps can be satisfied on device: token N+1's input = token N's argmax, which
the graph already writes to the device tensor `next_ids`; `input_ids.copy_(next_ids)`
on the stream (positions are host-tracked +1, no graph dependency) satisfies the
next replay's inputs with no host roundtrip.

## 5. The one candidate (step 3)

Behind `ANE_SERVE_DECODE_RETIRE_OVERLAP` (default now `1`; `0` = exact current).
Files (worker-owned): `omoe/graph_decode.py` (+82: `replay_overlap_launch` /
`read_pinned` / `set_slot_input` / `_ensure_overlap_buffers` + an env-gated debug
index guard), `omoe/serve_openai.py` (+126: `use_retire_overlap` flag, loop
selector, `_loop_overlap`, `_commit_overlap`, device-input on admit, `/health`
`retire_overlap`).

Mechanism (`_loop_overlap`, depth-1 pipeline): per iteration (1) admit into free
slots, (2) **launch** the next replay over the active set — positions from host,
tokens fed back on device by the previous launch's `input_ids.copy_(next_ids)`;
the launch async-copies `next_ids` into a double-buffered pinned host buffer and
records a CUDA event, (3) **commit** the *previous* step (event sync → detok /
SSE / retire) while this graph runs. Retirement/admission lag one step: exactly
one speculative token per retiring row is computed and **discarded** by the
slot-identity guard in `_commit_overlap` (a retired+readmitted slot holds a new
`_Slot`), so emitted tokens/finish reasons match the synchronous loop. A retired
row's speculative KV write is overwritten by the next admit's prefill.

Service invariants (all satisfied): token N+1 consumes token N's exact device
argmax; no speculative token emitted; EOS/`max_tokens`/max-context retire at the
same boundary; FIFO admission, pad/G=1, prefill, B=1, Qwen, oracle, benchmark
paths unchanged. **One bug found and fixed** during the deterministic
service-semantic check: the commit guard first compared a `_Job` to a `_Slot`
(always-true discard ⇒ nothing retired ⇒ positions grew to `max_len` ⇒
index-out-of-bounds); fixed to slot-identity — recorded as a recipe gotcha.

### Correctness

| check | result |
|---|---|
| `python -m omoe.smoke` (after every edit) | SMOKE PASS |
| candidate-ON `omoe.gate_llama 128` | GATE PASS 127/128 = 99.2% (model paths unchanged) |
| candidate negative control | CONTROL PASS (114/128, 59/64 REJECTED) |
| **OFF-vs-ON service-semantic parity** | **PASS — 0 mismatches / 32 jobs**, byte-identical emitted text, finish reasons, counts, final slot state, admit order — covering EOS-early retirement (chat prompts), `max_tokens=1`, simultaneous retirement, long length-finish, mixed-length pad-bucket admit, admission turnover (32 jobs > capacity 16) |
| live VibeSys accuracy checker (every c16 arm, both toggles) | PASS (6/6, 8/8, 4/4, 0 transport errors) |

## 6. Causal removal — candidate nsys trace (step 4)

One candidate nsys capture, same driver/window/method (128 steady full-B16 steps,
full_streak 159):

| measure | baseline (OFF) | candidate (ON) | Δ |
|---|---:|---:|---:|
| graph GPU duration p50 | 5.415 ms | 5.415 ms | 0 (same graph) |
| **inter-graph GPU-idle gap** p50 (mean) | **3.726 (3.900)** | **0.306 (0.449)** | **−3.42 ms/step** |
| step cadence p50 (mean) | 9.139 (9.315) | **5.721 (5.864)** | **−3.418 ms/step (1.60×)** |
| memcpy GPU-time in gaps | 0.011 ms/step | 0.009 ms/step | — |

The graphs now run essentially back-to-back (gap 3.726 → 0.306 ms), exactly as
the device-feedback schedule predicts. This alone clears the alternate ≥1.0
ms/step causal-removal bar with ~3.4× margin; it is not a renamed D2H wait
(graph duration is unchanged) nor a synthetic no-retirement loop (this is the
live server under real requests).

## 7. Exact opposite-order c16 A/B (step 5)

Two complete opposite-order pairs (pair1 OFF→ON, pair2 ON→OFF) on the one leased
GPU, never concurrent; each arm: boot + `/health` (Llama cbatch, capacity 16,
intended `retire_overlap`) + VibeSys accuracy PASS + 1 discarded warmup + 5
retained literal benchmarks + clean shutdown + GPU-idle proof.

**First attempt** (`ab/`) was **noise-INVALID** and retried once per budget: the
two ON arms reproduced only within 6.57% (>5%) because slow CUDA teardown left
6.3 GB residual so the first ON arm booted contended and ramped monotonically
(2078→2388). Fix: poll GPU-idle (<1 GB) before each arm boots. All samples
preserved under `runs/.../ab/`.

**Valid retry** (`ab2/`, GPU idle 0 MiB before/after every arm, 0 failed
requests, accuracy PASS every arm):

| arm | agg tok/s (median-of-5) | runs | req/s | comp | fail | TTFT p50 | TPOT p50/p99 | e2e p99 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| pair1 OFF | **1547.3** | 1474.0/1595.3/1547.3/1624.5/1546.6 | 12.09 | 256 | 0 | 98.1 | 9.209/12.073 | 1605.4 |
| pair1 ON  | **2354.6** | 2165.8/2241.1/2354.6/2371.3/2359.4 | 18.40 | 384 | 0 | 89.7 | 5.987/8.967 | 1180.2 |
| pair2 ON  | **2360.6** | 2140.8/2234.1/2360.6/2433.1/2496.8 | 18.44 | 384 | 0 | 84.2 | 5.958/8.309 | 1143.6 |
| pair2 OFF | **1569.0** | 1368.5/1468.2/1585.7/1569.0/1632.7 | 12.26 | 256 | 0 | 95.0 | 9.316/12.112 | 1592.7 |

| comparison | OFF | ON | Δ% | ≥5% |
|---|---:|---:|---:|:---:|
| pair1 OFF→ON | 1547.3 | 2354.6 | **+52.17%** | ✓ |
| pair2 ON→OFF | 1569.0 | 2360.6 | **+50.45%** | ✓ |
| **pooled** | **1558.2** | **2357.6** | **+51.30%** | ✓ |

Noise-valid: OFF baselines reproduce within **1.40%**, ON within **0.26%** (both
≤5%); 0 failed requests / transport errors in every arm. Both pairs and the
pooled median clear the **normal ≥5% bar** by ~10×. TPOT p50 9.2→6.0 ms tracks
the trace's 5.72 ms cadence; TTFT p50 and e2e p99 also improve; completed
requests 256→384.

## 8. Final guardrails

| guardrail | result |
|---|---|
| final smoke (default ON) | SMOKE PASS |
| final default `omoe.gate_llama 128` | GATE PASS 127/128 = 99.2%, B=4 100%, prefix-KV OK, "Paris" OK |
| final negative control | CONTROL PASS (114/128, 59/64 REJECTED) |
| service-semantic edge cases (OFF vs ON) | PASS 32/32 byte-identical (§5) |
| B=1 TG guardrail (default ON) | **GREEN.** default-ON noise-valid **TG@4096 4.985 / TG@8192 5.140 ms/tok**; same-session tip control (flag OFF, byte-identical `forward_static` path) **4.949 / 5.131** ⇒ ON/OFF ratio **1.0073 / 1.0018 ≤ 1.01** at both depths, both noise-valid. vs start-of-session tip (4.953/5.082) = 1.0065×/1.0114× — the 8192 +1.14% is cumulative box thermal drift over the session (equal on OFF and ON; the B=1 path is untouched), corroborated by the same-session control. Two earlier attempts were noise-invalid due to a foreign `eval_driver.py` (§2). |

## 9. Verdict, files, cost

**WIN.** One registered bar clears (normal ≥5% c16, both pairs + pooled at
~+51%); causal removal proven (inter-graph gap −3.42 ms/step); all retirement /
service invariants and L2 guardrails green; default flips ON with a working
rollback (`ANE_SERVE_DECODE_RETIRE_OVERLAP=0` = byte-identical synchronous loop).

- Source (committed): `omoe/graph_decode.py`, `omoe/serve_openai.py`,
  `recipes/decode-retirement-overlap-device-feedback.md`, `recipes/INDEX.md`.
- Measurement harness + traces (untracked, orchestrator-owned):
  `runs/llama31-b200-serve-cbatch-retire-overlap/` (harness/, ab/, ab2/,
  razor_*.json, sem_*.json, gate/tg logs) and
  `runs/nsys/llama31-b200-serve-cbatch-retire-overlap/` (baseline+candidate
  `.nsys-rep`/`.sqlite`, live metrics).
- Package/API: no vendor deepen needed (device feedback uses stock torch + the
  existing in-graph argmax). Env: sglang conda, Python 3.12.13, torch 2.11.0+cu130,
  CUDA 13.0.
- Budget: 1 candidate; 1 baseline + 1 candidate nsys capture; 1 invalid
  performance-pair retry (thermal/teardown) — all within contract.

## 10. Recipe

Drafted `recipes/decode-retirement-overlap-device-feedback.md` (WIN,
e2e.pipeline / host-sync-elimination / host-sync, sm_100): the mechanism
predicts transfer to any host-bound graph-replay decode loop whose step is gated
by host observation of the argmax; it will NOT help a GPU-bound step (contrast
the rope-fuse STOP). Complements the B=1 in-graph-argmax host-sync lesson
(EXPERIENCE 2026-07-16).

TASK-DONE llama31-b200-serve-cbatch-retire-overlap
