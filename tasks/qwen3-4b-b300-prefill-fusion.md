# TASK: Optimize Qwen/Qwen3-4B on 1x NVIDIA B300 for prefill (TTFT) — norm + rope fusion

Fill the {{placeholders}}, drop this in a task worktree as `TASK.md`, and hand it
to a worker subagent. Keep the method open; pin the target hard.

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3-4B (bf16, weights cached locally)
- Hardware:  1x NVIDIA B300 SXM6 AC (sm_103), CUDA 13.0, torch 2.13.0+cu130, flashinfer 0.6.14
- Workload:  batch=1 chat, prompt ~64-256 tok, gen ~256 tok. This task owns the
             PREFILL half (TTFT = time to first token); the decode half is a
             separate parallel task — DO NOT touch the decode path.
- Success metric:  PREFILL latency ms for prompt lengths {64, 128, 256}, median of 5
             (wall, sync'd) — measured on the OPTIMIZED prefill path you wire in.
- Goal:      Prefill/TTFT is unoptimized: the graph engine prefills through the
             bf16 REFERENCE norm + REFERENCE rope (per earlier profiling: rmsnorm
             ~20%, qk_norm ~17%, rope ~13% of prefill GPU-busy — ~50% in unfused
             pointwise kernels; at 64-256 tok prefill is launch/kernel-count-bound,
             ~11 ms regardless of length). Wire the ALREADY-PROVEN fused kernels
             (flashinfer rmsnorm/add_rmsnorm + fused rope `apply_rope_pos_ids`) into
             an OPTIMIZED prefill path. Ship >= 1.2x prefill vs the current baseline
             at 64/128/256, OR a written roofline argument it is at the launch floor.
             Accept ONLY on GATE PASS (decode top-1 >=98% — prefill feeds decode).
- Out of scope: the DECODE path (`forward_static` / graph replay / decode ms/tok —
             a parallel worker owns it); weight quantization; attention core;
             throughput/batching; other models; training; changing the oracle.

## 2. Ground rules (non-negotiable)
- Work ONLY in this worktree. Never change the reference oracle (`forward`,
  `linear`, ops reference/make_inputs), harness.py, or the bench_*/profile tools.
  **`model.forward` is the sacred bf16 prefill ORACLE** — it stays byte-identical;
  it is the correctness reference your fast prefill is checked against. Add a NEW
  optimized prefill (e.g. `forward_prefill`) and route `GraphDecoder.prefill`
  through it; leave `forward` untouched.
- REUSE BEFORE YOU BUILD. The winning kernels already exist in this repo/deps:
  fused rmsnorm + fused add_rmsnorm (flashinfer, on the decode path via
  `self._norm`/`self._add_norm`) and fused rope (`flashinfer.rope.apply_rope_pos_ids`,
  merged for decode). Wire THOSE into prefill. Custom code needs a measured gap.
- Every change passes the **teacher-forced top-1 gate** (>=98%): `python -m
  mini_engine.gate 128` drives the graph path (which now prefills through YOUR
  `forward_prefill`) and compares decode argmax vs the oracle trajectory — a
  faithful fused prefill's ≤1-ULP KV drift is a few isolated flips, not a cascade.
  Use the top-1 gate, NOT `--strict` (fusion, not algebraic). Keep the Paris probe
  green (it does a real prefill+decode). Faster-but-wrong = FAILED task.

## 3. Infrastructure you must use (the judges)
- Structural floor:     python -m mini_engine.smoke    (CPU, seconds — first and after every edit)
- Rank bottleneck ops:  python -m mini_engine.profile_ops --regime prefill --prefill-len 128 --tag <candidate>
                        (confirm the rmsnorm/qk_norm/rope prefill roles' share drops)
- ACCEPTANCE GATE:      python -m mini_engine.gate 128   (GATE PASS — top-1 >=98%,
                        Paris, batched/prefix; this is the correctness authority)
- Metric measurement:   time the OPTIMIZED `GraphDecoder.prefill(prompt)` for
                        prompt lengths 64/128/256, median of 5, sync'd — write a
                        small timing harness (do NOT edit bench_prefill; it times
                        the bf16 oracle and stays as the reference number).
- FIRST record the baseline: current `GraphDecoder.prefill` (oracle path) median
                        ms at 64/128/256, + a `profile_ops --regime prefill` baseline.

## 4. The loop (repeat per candidate)
1. Reuse: wire ONE fused kernel (start with the norm — biggest prefill share) into
   `forward_prefill`; leave `forward` untouched.
2. Measure: your prefill-timing harness (64/128/256) + profile_ops prefill shares.
3. Verify: `python -m mini_engine.gate 128` -> GATE PASS (decode top-1 >=98%).
4. Keep or discard — log numbers either way (incl. rejects), keep as a named variant
   with a VERDICT docstring (never delete a variant).
5. Stop when the metric is hit OR you've shown prefill is at the launch/kernel floor.

## 5. Option space (reuse-first menu — cheapest -> hardest)
For each: first check the kernel is importable here; if not, note it and move on.
1. **Fused rmsnorm in prefill** — route `forward_prefill`'s input/post/q/k norms
   through `self._norm` (flashinfer fused rmsnorm, already the decode default)
   instead of the reference. Biggest prefill share (~20% + qk_norm 17%). Start HERE.
2. **Fused add_rmsnorm in prefill** — carry (residual, delta) like `forward_static`
   so each block's residual add folds into the next norm (`self._add_norm`).
3. **Fused rope in prefill** — `flashinfer.rope.apply_rope_pos_ids(q,k,pos_ids,...)`
   over all heads (the merged decode win), replacing the per-tensor reference rope
   and the `_cos_sin` table build. Note prefill has T>1 positions — pass the full
   `pos_ids` vector.
4. **CUDA-graph / bucketed prefill** (stretch) — prefill length varies, so a static
   graph needs padding/bucketing; only if fusion alone leaves a launch-bound gap
   and a measured case justifies the complexity.

## 6. Report (write to RESULT.md)
- Target metric + measured baseline (oracle-path GraphDecoder.prefill ms @64/128/256).
- Each candidate: implementation, gate verdict (decode top-1 % / PASS-FAIL),
  before->after prefill ms @64/128/256 AND before->after profile_ops prefill shares
  — INCLUDE rejects.
- Winner: what shipped, which files, final numbers + speedup. Confirm decode ms/tok
  is UNCHANGED (you didn't touch the decode path).
- Roofline note: is prefill at the launch/kernel-count floor now, or is there more?
- The gate's environment manifest block (python/torch/cuda/GPU), pasted.
- Cost: wall-clock (`.task-started` -> now, UTC), candidates tried, gate runs.
- Measured numbers only. No estimates.

## 7. Finish (completion protocol — the orchestrator polls for this)
When done (metric hit or floor shown):
1. Commit your changes on this branch.
2. Write the full report from section 6 to `RESULT.md` in this directory.
3. Print, on its own line:  `TASK-DONE qwen3-4b-b300-prefill-fusion`

## 8. Environment
- B300 sm_103, CUDA on. torch/safetensors/tokenizers/flashinfer installed. Weights cached.
- Run in conda env `ane` (`$HOME/miniconda3/envs/ane/bin/python`), or `conda activate ane`.
- Anything loading the model = ~1-3 min/run. Run in FOREGROUND and WAIT.
- Run all commands from this repo root; the module is `mini_engine`.
- A separate parallel worker owns the decode/quant path — keep your edits to the
  prefill path so the two branches merge cleanly.
