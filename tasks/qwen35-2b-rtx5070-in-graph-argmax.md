# TASK: Qwen3.5-2B / RTX 5070 decode throughput — in-graph argmax (sync-free decode)

## 0. STATUS — COMPLETED / MERGED (retrospective record)
- Result:   **MERGED to main** (`b82c5b0`). Lever 7 of 7 — the host-sync lever.
- Metric:   gen@4k **71.5 → 71.6** t/s (vs ollama 67.2 = **1.07×**),
            gen@8k **67.2 → 68.6** t/s (vs ollama 65.6 = **1.05×**).
- Gate:     GATE PASS 126/128 = 98.4%, Paris, negative control convicts (85.9%);
            `generate()`↔`step()` greedy token parity 48/48.
- Built in-session on `main` (ASSISTED, EXPERIMENT.md §5b). Retrospective spec.

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3.5-2B (bf16, HF cache)
- Hardware:  1x RTX 5070 Laptop GPU 8GB (WSL2), sm_120, env `ane`
- Workload:  batch=1 chat; **decode gen_tps @ 4096 / 8192** (ollama-std, n_gen=128).
- Success metric:  graph-path `gen_tps` via `bench_ollama_std ... --engine both`.
- Goal:      Close the WALL-vs-GPU-busy gap. The roofline diagnosis (memory floor
             11.56 ms/tok = **86.5 t/s ceiling** @ 325.6 GB/s HBM, 3.76 GB weights/tok)
             showed `step()`'s per-token `int(argmax)` device→host sync costs ~0.6 ms@4k
             / ~1.1 ms@8k of CPU stall before each relaunch. Greedy decode is inherently
             sequential, so the only way to hide the sync is to feed the argmax back
             ON DEVICE.
- Candidate family (this task): **in-graph argmax feedback + sync-free `generate()`**
             (`omoe/graph_decode_qwen35.py`).
- Out of scope: oracle `forward`; the GPU-busy tail (fragmented tiny kernels);
             weight quantization (would move the ceiling itself — separate target,
             see `qwen35-2b-rtx5070-ceiling.md`).

## 2. Ground rules (non-negotiable)
- Graph path only. Keep `step()` intact for the gate — it teacher-forces (overwrites
  `input_id` before each replay) and host-reads the argmax; the gate is not
  perf-timed, so its sync is fine.
- idx-increment MOVES into the graph (capture RECORDS without executing, so idx stays
  cur_len until the first replay); `step()` must stop setting idx or it double-advances.
- Teacher-forced top-1 gate (≥98%) + negative control convicts + generate/step parity.

## 3. Infrastructure you must use (the judges)
- `python -m omoe.smoke`; `python -m omoe.gate_qwen35 128` (+ `--negative-control`).
- Token parity: `generate(n)` vs a greedy `step()` loop must match 1:1
  (`scratch/check_generate.py`).
- `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 2 --engine both --omoe-engine graph`.
- Roofline: `scratch/roofline_decode.py` (weight-bytes floor + pure graph-replay time).
- FIRST record the post-split-K baseline (71.5 / 67.2).

## 4. The loop (repeat per candidate)
1. Add in-graph argmax → `input_id` write, `idx.add_(1)`, `out_tokens[step_ctr]` log
   inside the captured step; add a `generate(n)` pure-replay loop; keep `step()`.
2. Verify generate↔step parity (48/48).
3. Measure gen@4k/8k vs baseline.
4. Verify GATE PASS + control convicts.
5. Stop when the host sync is off the timed path.

## 5. Option space (what shipped)
- Inside the captured graph, after the logits: `argmax = logits[-1].argmax()`,
  `out_tokens.index_copy_(0, step_ctr, argmax)`, `step_ctr.add_(1)`,
  `input_id.copy_(argmax)`, `idx.add_(1)` — so a bare `graph.replay()` loop
  autoregresses with ZERO host interaction; tokens read from the on-device
  `out_tokens` buffer afterward.
- `bench_ollama_std` `once_graph` timed loop switched from the `step()` loop to
  `dec.generate(next_id, n_gen)`.

## 6. Report (write to RESULT.md) — summary
- Baseline: 71.5 / 67.2. Winner: in-graph argmax → 71.6 / 68.6 (1.07× / 1.05× vs
  ollama). 8k gains most (bigger sync gap); at 4k the added in-graph argmax cost
  nearly offsets the sync removal. GATE PASS 126/128, control 85.9%, parity 48/48.
- Files: `omoe/graph_decode_qwen35.py` (`out_tokens`/`step_ctr` + capture feedback
  block + `generate()` + `step()` idx removal), `omoe/bench_ollama_std.py`.
- Roofline note: honest sync-free number (71.6/68.6) sits below the bare-replay bound
  (~74.7/72.8) because the in-graph argmax/index_copy/copy/add cost real GPU time —
  the replay bound had no argmax, so it was optimistic. Remaining gap to 86.5 t/s is
  the GPU-busy tail + irreducible bf16 weight bandwidth (needs quant; out of scope).

## 7. Finish (completion protocol)
Done: merged to main (`b82c5b0`); EXPERIENCE line recorded.

## 8. Environment
- RTX 5070 Laptop 8GB, WSL2, CUDA on, sm_120.
- `source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane`
- HF `Qwen/Qwen3.5-2B` (cached); ollama peer `qwen3.5:2b-bf16` @127.0.0.1:11434.
  Package `omoe`; run from repo root.
