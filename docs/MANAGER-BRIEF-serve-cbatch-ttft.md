# Manager brief — dispatch `qwen3-4b-b200-serve-cbatch-ttft`

Owner-facing one-pager. Full worker spec:
[`tasks/qwen3-4b-b200-serve-cbatch-ttft.md`](../tasks/qwen3-4b-b200-serve-cbatch-ttft.md).

## Cell / backlog (register before spawn)

| Field | Value |
|---|---|
| backlog_id | **S1** |
| status | **ELIGIBLE** (registered 2026-07-23) |
| cell | **9 — serving continuous-batch (VibeSys protocol)** OPEN |
| phase | serving-c16-bringup (floor Phase 4.1 applied to serve admit) |
| tip prerequisite | `serve_openai` ContinuousBatchEngine already on tip (capacity=16) |

Suggested `BACKLOG.md` one-liner (already appended):

> **S1 — Serve cbatch TTFT / VibeSys c16 gap (cell 9).** ELIGIBLE.
> Tip cbatch HTTP = 1276 tok/s vs VibeSys 1592 (+24.8% recoverable);
> TTFT p50 323 vs 152 ms. Attack: wire `forward_prefill_batched` into
> `ContinuousBatchEngine` admit. Spec:
> `tasks/qwen3-4b-b200-serve-cbatch-ttft.md`.

## Dispatch

```bash
# from Agents-Native-Engine tip (or campaign root)
orchestrate/spawn.sh qwen3-4b-b200-serve-cbatch-ttft \
  tasks/qwen3-4b-b200-serve-cbatch-ttft.md
orchestrate/watch.sh qwen3-4b-b200-serve-cbatch-ttft
```

Single worker. Do **not** parallelize FP8 / B=1 fuse tasks into this slug.

## What “done” looks like for the manager

Independent verify (do not trust worker alone):

1. `python -m omoe.smoke` + `python -m omoe.models.qwen3.gate 128` + negative control on the
   **candidate branch**.
2. Boot candidate `serve_openai --arch qwen3 --capacity 16`, confirm
   `/health` → `mode=cbatch`.
3. Re-run exact VibeSys accuracy +  
   `benchmark.py --concurrency 16 --duration 20 --max-tokens 128 --temperature 0`.
4. Compare `aggregate_throughput` to **same-session tip baseline** in RESULT
   (must be ≥ +5%).
5. Spot-check B=1 `bench_pp_tg` depths 64,4096 (≤3% regress).

Merge class:

| Outcome | Action |
|---|---|
| WIN (≥5% c16) | default-ON merge to tip if gate+guardrails green |
| ENABLE (Δ≈0 but unlocks batched admit) | merge gated OFF only if kill-switch clean; spawn consumer |
| STOP | archive; tip serve unchanged; append NEXT levers to BACKLOG |
| FAIL | no merge |

## Do not dispatch as this task

- Closing B=1 TG vs SGLang (already tip-strong).
- FP8 prefill tip scoreboard cells.
- Claiming win via identical-prompt B=64 fastpath.
- Optimizing VibeSys’s `main.py` instead of omoe serve.
