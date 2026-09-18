# RESULT — qwen3-4b-b200-serve-cbatch-ttft (S1 / cell 9)

- Date: 2026-07-23
- Worktree / tip tree: `$HOME/Agents-Native-Engine` (executed in-session)
- GPU: B200 `CUDA_VISIBLE_DEVICES=2` (serve A/B), gate on GPU3
- Model: `$DATA/models/Qwen3-4B` bf16
- Spec: `tasks/qwen3-4b-b200-serve-cbatch-ttft.md`

## Verdict: **ENABLE** (not WIN)

Batched admit path landed default-ON with kill-switch; **did not clear the
≥5% `aggregate_throughput` WIN bar** under the VibeSys protocol (Poisson
`rate=1`, diverse prompt lengths → micro-batch hit rate too low for e2e).
Microbench shows the kernel path is correct and large; e2e is arrival-shape
limited. No tip regression in a fair same-session pair.

## Baseline (tip serve, `ANE_SERVE_BATCHED_PREFILL=0`)

| run | aggregate_throughput | notes |
|---|---:|---|
| tip (earlier) | 1258.0 | TTFT p50 304.8 |
| tip2 (paired) | 1061.0 | TTFT p50 405.0 |
| tip3 ×3 median | **1378.2** | runs 1118.3 / 1414.4 / 1378.2 |

Session noise on the primary metric is large (~±15%). WIN bar vs tip3 median
≈ **1447 tok/s**.

## Candidates

### C1 — Length-priority group admit + per-call KV alloc
- **REJECTED (e2e regress).** Allocating staging KV every admit (multi-GB) crushed
  TTFT. Even after fixing alloc, length-reordering vs FIFO hurt aggregate
  (−9% to −15% vs tip in early pairs).
- Lesson / ANTI: never allocate full-capacity staging tensors on the admit hot
  path; do not reorder the waiting queue by length under this arrival process.

### C2 — FIFO opportunistic same-length prefix + reused staging buffers
- **ENABLE.** `BatchedGraphDecoder.prefill_slots` + serve admit groups only the
  leading same-length FIFO prefix. Staging KV grow-once / reused. Warm touch at
  startup.
- Kill-switch: `ANE_SERVE_BATCHED_PREFILL=0`.
- Microbench (exclusive GPU3, after graph capture):

  | G,T | batched ms | serial ms | speedup |
  |---|---:|---:|---:|
  | 2,16 | 7.69 | 53.09 | 6.9× |
  | 4,32 | 9.55 | 120.33 | 12.6× |
  | 8,64 | 12.20 | 224.81 | 18.4× |
  | 8,128 | 13.79 | 228.34 | 16.6× |

- Same-session tip2 vs cand4 (FIFO+reuse): **both 1061.0 tok/s** (Δ 0%); cand
  TTFT p50 354 vs tip 405 (−12.6% TTFT, not the primary metric).
- Accuracy checker: PASS (sentinel 100% / known 88% / det 100%).

### C3 — `ANE_SERVE_ADMIT_GATHER_MS=5` coalesce window
- **Measurement INVALID this session** (server started from wrong cwd →
  `No module named omoe`; bench saw ConnectError / 0 tok/s). Code path retained
  default-OFF (`gather_ms=0`). Re-score eligible as NEXT.

## Guardrails

- `python -m omoe.smoke` → SMOKE PASS (imports include `omoe.serve_openai`).
- `python -m omoe.gate 128` → **GATE PASS** (GPU3): stage-1 127/128=99.2%;
  distinct B16/B64 and batched-prefill stages PASS; Paris PASS; graph decode
  **2.73 ms/tok** median of 5.
- B=1 TG tip path untouched (no edits to `forward_static` / B=1 GraphDecoder).

## Files changed

- `omoe/graph_decode.py` — `BatchedGraphDecoder.prefill_slots`
- `omoe/serve_openai.py` — `ContinuousBatchEngine` FIFO batched admit +
  `ANE_SERVE_BATCHED_PREFILL` / `ANE_SERVE_ADMIT_GATHER_MS`
- Ledgers: `CAMPAIGNS.md` cell **9 OPEN**, `BACKLOG.md` **S1**, task + manager brief

## Why no WIN (honest)

VibeSys protocol arrivals (`rate=1`, mixed prompt token lengths) rarely present
a same-length FIFO prefix of G≥2 at admit time, so the 7–18× microbench win
almost never fires on the e2e path. Remaining gap to VibeSys (~1592) is not
closed by this lever alone.

## NEXT (for BACKLOG)

1. **S1b** — Pad-to-bucket admit (needs masked/padded `forward_prefill_batched`
   or length-bucket graphs) to raise G under diverse prompts.
2. **S1c** — Re-score `ANE_SERVE_ADMIT_GATHER_MS` with correct cwd / flock.
3. **S1d** — Capacity-bucket decode graphs (B=1/2/4/8/16) if nsys shows partial
   fill waste under this protocol.
4. Same-day VibeSys re-anchor on exclusive GPU when claiming parity.

## Finish

`TASK-DONE qwen3-4b-b200-serve-cbatch-ttft`
