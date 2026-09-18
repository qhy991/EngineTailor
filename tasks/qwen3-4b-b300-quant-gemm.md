# TASK: Optimize Qwen/Qwen3-4B on 1x NVIDIA B300 for decode — weight quantization of the GEMMs

Fill the {{placeholders}}, drop this in a task worktree as `TASK.md`, and hand it
to a worker subagent. Keep the method open; pin the target hard.

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3-4B (bf16, weights cached locally)
- Hardware:  1x NVIDIA B300 SXM6 AC (sm_103, native fp8/fp4), CUDA 13.0, torch 2.13.0+cu130, flashinfer 0.6.14
- Workload:  batch=1 chat, prompt ~64-256 tok, gen ~256 tok; decode latency dominates.
             Graph decode path, default backends (norm=flashinfer, attn=sdpa, rope=flashinfer).
- Success metric:  graph-path decode ms/token (single sequence), median of 5 via the gate.
- Goal:      Decode is MEMORY-BOUND: each token reads all 8.823 GB of bf16 weights
             once. The GEMMs are ~60% of decode GPU-busy (mlp.gate_up 22%, mlp.down
             17%, attn.o_proj 12%, attn.qkv_proj 10%). WEIGHT-ONLY quantization cuts
             the bytes read per token → moves the memory-bound floor down. Ship
             >= 1.2x vs the current `main` baseline (2.61 ms/tok) on the metric —
             fp8/int8 weight-only (2x fewer weight bytes) targets ~1.6-2.0 ms/tok;
             int4 (4x) is the stretch — OR a written roofline argument. Accept ONLY
             on GATE PASS (top-1 >=98%) **re-confirmed per §2's quant protocol**.
- Out of scope: activation/KV-cache quantization (weights ONLY this cycle);
             attention core; throughput/batching; other models; training; changing
             the reference oracle's dtype (oracle stays bf16).

> SCOPE NOTE: weight quantization was previously out-of-scope; the orchestrator
> has EXPANDED scope to it for this task (decode is at the bf16 GPU floor —
> 2.61 ms/tok, ~vLLM/SGLang parity — so fewer weight bytes is the only big lever
> left). It is the first substantially-LOSSY change; §2 tightens the gate for it.

## 2. Ground rules (non-negotiable)
- Work ONLY in this worktree. Never change the reference oracle (`forward`,
  `linear`, ops reference/make_inputs), harness.py, or the bench_*/profile tools.
  The oracle stays **bf16** — it is the correctness reference you quantize AGAINST.
  Quantize the GRAPH path only (`forward_static` / `forward_static_batched` /
  `__init__` weight prep / a backend adapter).
- REUSE BEFORE YOU BUILD. Prefer a proven quant GEMM (FlashInfer fp8, torchao
  int8/int4/fp8 weight-only, CUTLASS/Marlin int4, cuBLASLt fp8) over a custom
  kernel. Custom code must be justified by a measured gap.
- **WEIGHT-ONLY** this cycle: activations and the KV cache stay bf16; quantize the
  weight tensors, dequant-in-GEMM (W8A16 / W4A16). Symmetric per-channel (or
  per-group) scales computed at load from the bf16 weights — no calibration set
  needed for fp8/int8; int4 may need AWQ/GPTQ-style grouping — reuse if so.
- **Quant correctness protocol (tighter than a fusion — this is the crux):**
  a win counts ONLY when `python -m mini_engine.gate 128` prints GATE PASS
  (top-1 >=98%), AND — because quant is lossy, per CALIBRATION §1's suspicious-win
  rule — you ALSO re-run `python -m mini_engine.gate 256` (bar tolerates 5 flips)
  AND the Paris probe on a SECOND prompt. Record all of top-1@128, top-1@256, both
  probes. Use the **top-1 gate, NEVER `--strict`** (quant is not algebraic).
  If int4 can't hold top-1 >=98%, that's a REJECT — record it and fall back to
  fp8/int8. Faster-but-wrong = FAILED task.

## 3. Infrastructure you must use (the judges)
- Structural floor:     python -m mini_engine.smoke    (CPU, seconds — run first and after every edit)
- Rank bottleneck ops:  python -m mini_engine.profile_ops --regime decode --tag <candidate>
                        (confirm the GEMM roles' bytes/roofline actually drop — the
                        win must show as fewer weight-bytes / higher %peak on the GEMMs)
- ACCEPTANCE GATE:      python -m mini_engine.gate 128   (GATE PASS) + the §2 quant
                        protocol (gate 256 + second prompt)
- Weight-memory check:  the model weight footprint printed by profile_ops must drop
                        (~8.823 GB bf16 -> ~4.4 GB fp8/int8 -> ~1.1 GB int4) — this
                        is the physical lever; if bytes don't drop, the metric won't.
- FIRST record the `main` baseline: gate 2.61 ms/tok @128 + a baseline profile_ops.

## 4. The loop (repeat per candidate)
1. Reuse: wire in ONE quant scheme (fp8 first — lowest risk on B300) on the graph path.
2. Measure: profile_ops (GEMM bytes/%peak + weight footprint) + gate metric vs baseline.
3. Verify: gate 128 GATE PASS, THEN the §2 quant protocol (gate 256 + 2nd prompt).
4. Keep or discard — log numbers either way (incl. rejects), keep as a named variant
   with a VERDICT docstring (never delete a variant).
5. Stop when the metric is hit OR you've shown the quant path is at its accuracy/limit.

## 5. Option space (reuse-first menu — cheapest -> hardest)
For each: first check the library/kernel is importable here; if not, note it and move on.
1. **fp8 (e4m3) weight-only** — native on B300/sm_103, lowest accuracy risk, 2x fewer
   weight bytes. Reuse a fp8 W8A16 GEMM (FlashInfer fp8 / torchao `float8_weight_only`
   / cuBLASLt fp8). Per-channel scales from bf16 weights at load. Start HERE.
2. **int8 weight-only (W8A16)** — torchao `int8_weight_only`; also 2x. Compare
   accuracy/speed vs fp8; pick the better on this box.
3. **int4 weight-only (W4A16)** — the 4x stretch. Reuse Marlin / torchao
   `int4_weight_only` (group size 128) / AWQ. Higher accuracy risk — hold to the
   §2 protocol; a top-1 <98% here is a REJECT, fall back to fp8/int8.
4. Quantize only the LARGE GEMMs first (gate_up, down, lm_head) if a scheme is
   borderline on accuracy — they're the most bytes; o_proj/qkv can stay bf16.
5. Custom dequant-in-epilogue kernel — ONLY if a measured gap vs the reuse kernels
   justifies it.

## 6. Report (write to RESULT.md)
- Target metric + measured `main` baseline (gate) AND baseline weight footprint / GEMM %peak.
- Each candidate: scheme, weight footprint after, gate top-1@128 AND @256 + 2nd-prompt
  probe, before->after metric ms/tok, before->after GEMM bytes/%peak — INCLUDE rejects.
- Winner: what shipped, which files, final number + speedup, and the accuracy margin.
- Roofline note: new weight-bytes floor vs achieved; near the quant limit now, or more?
- The gate's environment manifest block (python/torch/cuda/GPU), pasted.
- Cost: wall-clock (`.task-started` -> now, UTC), candidates tried, gate runs.
- Measured numbers only. No estimates.

## 7. Finish (completion protocol — the orchestrator polls for this)
When done (metric hit or limit shown):
1. Commit your changes on this branch.
2. Write the full report from section 6 to `RESULT.md` in this directory.
3. Print, on its own line:  `TASK-DONE qwen3-4b-b300-quant-gemm`

## 8. Environment
- B300 sm_103 (native fp8/fp4), CUDA on. torch/safetensors/tokenizers/flashinfer installed. Weights cached.
- Run in conda env `ane` (`$HOME/miniconda3/envs/ane/bin/python`), or `conda activate ane`.
- Anything loading the model = ~1-3 min/run. Run in FOREGROUND and WAIT.
- Run all commands from this repo root; the module is `mini_engine`.
- torchao may need install; if a scheme's library isn't importable, note it and move to the next.
