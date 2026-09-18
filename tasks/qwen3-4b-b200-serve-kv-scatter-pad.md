---
campaign_phase: serving-c16-residual
campaign_cell_status: OPEN
backlog_id: S1c
backlog_status: ELIGIBLE
win_bar: ">=5% VibeSys-protocol aggregate_throughput vs same-session tip (S1b pad-bucket default-ON); stretch = TTFT p50 not worse by >5% vs tip"
headroom_citation: "Frontier 2026-07-23: kv_copy_probe e2e save 7.6–40% on G=2..8 padded/uniform staging mirror (runs/qwen3-4b-b200-frontier-20260723/kv_copy_probe.json). Occupancy shows 98.8% steps at B=16 — capacity-bucket graphs are STOP for this cell. Pad/gather neighbors of tip ANE_SERVE_PAD_MAX_RATIO=2.0 / ADMIT_GATHER_MS=0 may move TTFT/throughput Pareto."
budget_limit: "1 worker session, <=6h wall, <=4 candidates; miss bar → STOP"
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Qwen3-4B / B200 — S1c serve KV indexed-scatter + pad/gather Pareto

## 0. Why

S1b WIN closed cell 9 vs VibeSys on throughput. Frontier residual still shows
**Python per-slot staging→sparse KV mirror** costing ≥5% of admit wall when
`G≥2` (`kv_copy_probe.json`). Capacity-bucket decode is **STOP** (98.8% of
decode steps already B=16 — see FRONTIER.md). Do **not** implement batch-size
graph buckets.

Read first (absolute tip evidence — worktree may not contain untracked runs/):
- `$HOME/Agents-Native-Engine/runs/qwen3-4b-b200-frontier-20260723/FRONTIER.md`
- `$HOME/Agents-Native-Engine/runs/qwen3-4b-b200-serve-cbatch-pad/RESULT.md`
- `omoe/graph_decode.py` (`prefill_slots`, `prefill_slots_padded`)
- `omoe/serve_openai.py` (`ContinuousBatchEngine` admit)

## 1. Target (fixed)

- Model: `Qwen/Qwen3-4B`, serve path as tip (do not flip primary claim to fp8)
  - `ANE_MODEL_DIR=$DATA/models/Qwen3-4B`
- Hardware: 1× B200 exclusive + `flock /tmp/ane-b200-gpu-$N.lock`
- Env: conda `sglang`
- Workload: VibeSys OpenAI HTTP c16 exactly
- Out of scope: capacity-bucket B=1/2/4/8/16 graphs; length-reorder queue;
  per-admit multi-GB KV alloc; identical-batch fastpath as a “win”;
  editing gate/oracle/harness

## 1b. Metric block

```yaml
cell: 9
primary_metric: vibesys_c16_aggregate_throughput_tok_s
l1_command: |
  python -m omoe.serve_openai --arch qwen3 --host 127.0.0.1 --port 18140 \
      --capacity 16 --max-len 2048
  # VibeSys workspace:
  # $HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace
  .venv/bin/python accuracy_checker/checker.py --url http://127.0.0.1:18140
  .venv/bin/python benchmark/benchmark.py --url http://127.0.0.1:18140 \
      --concurrency 16 --duration 20 --max-tokens 128 --temperature 0 \
      --output-json /tmp/omoe_s1c.json
l2_guardrails: |
  python -m omoe.smoke
  python -m omoe.gate 128
  python -m omoe.gate --negative-control
  # pad correctness (if present): python scratch/test_pad_bucket_correct.py
repeats: 5
noise_budget: "median of 5 duration=20; WIN only if cand ≥1.05× same-session tip; TTFT p50 must not regress >5% vs tip unless throughput gain ≥10%"
```

**WIN:** L1 ≥5% vs same-session tip median **and** accuracy PASS **and** gates green.

## 2. Required approach (choose levers inside this box)

1. **MEMORY:** S1 ANTIs still apply (no length-reorder; grow-once staging).
2. **EVIDENCE:** re-run `scratch/probe_kv_copy.py` (or equivalent) on your GPU;
   record `/health` admit + optional active occupancy if you add hist.
3. **HYPOTHESIS / TRY (preferred order):**
   - A) Replace Python per-slot KV mirror in `prefill_slots` /
     `prefill_slots_padded` with **indexed scatter** (`k_buf[i][idx,:T]=...`)
     or fused/indexed equivalent; keep real `[:Ti]` semantics for padded rows.
   - B) Low-cost Pareto sweep: `ANE_SERVE_PAD_MAX_RATIO∈{1.5,2.0,3.0}` ×
     `ANE_SERVE_ADMIT_GATHER_MS∈{0,0.2,0.5,1.0}` — pick throughput/TTFT point;
     **reject** wins that only wait longer for batching.
4. **DO NOT** implement capacity-bucket decode graphs (frontier STOP).
5. Kill-switches for any new default path; tip S1b pad-bucket stays recoverable.

## 3. Success criteria

1. Same-session tip vs cand median agg ≥1.05×.
2. VibeSys accuracy_checker PASS; smoke + gate 128 + negative-control.
3. Pad/KV correctness: real positions match serial/`prefill_slot` class
   (bit-exact or gate-faithful); pad must not leak.
4. B=1 TG@64/@4096 regress ≤3%.

Miss → **STOP** with numbers; microbench-alone ≠ WIN.

## 4. Done

Commit on `task/<slug>`, write `RESULT.md`, print `TASK-DONE <slug>`.
