# TASK: Qwen3.5-2B / RTX 5070 decode throughput — CUDA-graph decode path

## 0. STATUS — COMPLETED / MERGED (retrospective record)
- Result:   **MERGED to main** (`e8e78b0` feat + `4f32332` merge). Lever 1 of 7 in
            the qwen3.5-2b/rtx5070 decode campaign.
- Metric:   gen@4k **32.8 → 56.0** t/s (1.63×), gen@8k **28.8 → 42.9** t/s (1.46×);
            gap vs ollama-F16 0.48 → **0.82** @4k, 0.43 → **0.59** @8k.
- Gate:     GATE PASS 128/128 = 100%, Paris probe, negative control convicts (84.4%).
- Built in-session on `main` (ASSISTED cell, EXPERIMENT.md §5b) — not on a
  `task/` branch. This file is a retrospective spec in task format.

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3.5-2B (bf16, HF cache on this laptop)
- Hardware:  1x NVIDIA GeForce RTX 5070 Laptop GPU 8GB (WSL2), sm_120, env `ane`
- Workload:  batch=1 chat; **decode gen_tps @ depth 4096 and 8192** (ollama-std
             timers, n_gen=128). Prefill secondary.
- Success metric:  graph-path `gen_tps` median via
             `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both`.
- Goal:      Collapse the per-token CPU launch/host-sync overhead that puts eager
             decode ~2× above the memory roofline, by capturing a whole decode
             step ONCE as a CUDA graph and replaying it.
- Candidate family (this task): **CUDA-graph capture of a fixed-shape decode step.**
- Out of scope: changing oracle `forward`/`_full_attn`/`_gdn` semantics; other models;
             training; prefill (stays eager).

## 2. Ground rules (non-negotiable)
- Work only on the graph path. The eager oracle (`Qwen35.forward`, `_full_attn`,
  `_gdn`) is the byte-for-byte correctness reference the gate compares against —
  never edit its semantics. Add a parallel static path (`forward_static`,
  `_full_attn_static`, idx-driven fixed shapes) instead.
- The graph wrinkle: GDN carries recurrent + conv state that advances IN PLACE and
  is not position-indexed; capture RECORDS without executing, but warmup executes.
  Snapshot/restore GDN state around warmup so post-capture state == post-prefill.
- Capture EXACTLY ONE graph and reuse it (re-prefill in place); a second capture in
  the same process aliases the first's pinned conv/recurrent buffers → garbage.
- Every change passes the teacher-forced top-1 gate (≥98%) + negative control.

## 3. Infrastructure you must use (the judges)
- Structural floor:     `python -m omoe.smoke`
- ACCEPTANCE GATE:      `python -m omoe.gate_qwen35 128` (+ `--negative-control`, must convict)
- Head-to-head metric:  `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph`
                        (confirm ollama `placement=gpu`; peer `qwen3.5:2b-bf16`)
- FIRST record the eager `main` baseline (32.8 / 28.8) before the change.

## 4. The loop (repeat per candidate)
1. Build the static decode step + `GraphDecoderQwen35` (prefill eager, capture, replay).
2. Measure gen@4k/8k vs the eager baseline.
3. Verify GATE PASS + control convicts.
4. Keep or discard — log numbers either way.
5. Stop when a verified win ships.

## 5. Option space (what shipped)
- `GraphDecoderQwen35` (new `omoe/graph_decode_qwen35.py`): prefill through the
  eager oracle to populate the `HybridCache`; snapshot GDN state; warm on a side
  stream at a scratch row; restore GDN; capture one `forward_static` step; `step()`
  writes input_id/idx, replays, host-argmaxes the token.
- `forward_static` / `_full_attn_static` (new in `model_qwen35.py`): T==1 fixed-shape
  step; full-attn writes this step's K/V at row `idx` and attends the WHOLE max_len
  buffer under a `key_pos <= idx` additive mask (shape independent of cache.len).
  GDN reuses `_gdn`'s decode branch unchanged (already fixed-shape).
- Opt-in via `--omoe-engine graph`; eager prefill unchanged.

## 6. Report (write to RESULT.md) — summary
- Baseline (eager): gen@4k 32.8, gen@8k 28.8.
- Winner: CUDA-graph decode → 56.0 / 42.9 t/s (1.63× / 1.46× vs eager);
  gap vs ollama 0.48→0.82 @4k, 0.43→0.59 @8k. GATE PASS 128/128, Paris, control 84.4%.
- Files: `omoe/graph_decode_qwen35.py` (new), `omoe/model_qwen35.py`
  (`forward_static`/`_full_attn_static`), `omoe/gate_qwen35.py` (new gate).
- Roofline note: launch overhead collapsed; remaining gap is real GPU work
  (attention math backend, tiny norm kernels) — see subsequent levers.

## 7. Finish (completion protocol)
Done: merged to main (`4f32332`); EXPERIENCE line recorded. Slug:
`qwen35-2b-rtx5070-decode-throughput` (campaign).

## 8. Environment
- RTX 5070 Laptop 8GB, WSL2, CUDA on, sm_120.
- `source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane`
- Weights: HF `Qwen/Qwen3.5-2B` (cached). Ollama peer `qwen3.5:2b-bf16` on
  `OLLAMA_HOST=127.0.0.1:11434` (GPU install). Package `omoe`; run from repo root.
