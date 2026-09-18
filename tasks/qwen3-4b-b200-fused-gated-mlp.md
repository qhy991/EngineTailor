# TASK: Qwen3-4B / B200 — fuse the fair-batch gated MLP

## 1. Target (fixed; do not change)

- Model: Qwen/Qwen3-4B, bf16
  - `ANE_MODEL_DIR=$DATA/models/Qwen3-4B`
  - hidden=2560, intermediate=9728, 36 layers
- Hardware: 1x NVIDIA B200 (`sm_100`); use an idle GPU after checking
  `nvidia-smi` (`CUDA_VISIBLE_DEVICES=0` is preferred if idle).
- Environment: conda `sglang`, torch `2.11.0+cu130`.
- Primary workload: **fair distinct-prompt** static graph decode,
  `B=64, in=64, out=256`.
- Secondary workload: `B=64, in=2048, out=64`.
- Regression rows: B={1,16}, same two shapes.
- Metric: median decode ms/step, >=3 repeats after warmup, seeded distinct
  prompts, `identical_batch=False`.

Current merged-main anchors:

| workload | main | target |
|---|---:|---:|
| B=64, in=64, out=256 | ~3.61-3.64 ms/step | **<=3.50 ms/step** |
| B=64, in=2048, out=64 | ~6.35 ms/step | **<=6.15 ms/step** |

SGLang fair anchors remain ~3.52 / 6.01 ms/step. Stretch goal: beat both.

## 2. Why this direction

Previous tasks established:

- host gap is effectively zero; the work is inside the captured graph;
- FlashInfer decode attention and torch-out buffers regress or stay flat;
- reducing Q/K norm+RoPE launches by 368/token moved B=1 wall only ~1%;
- at B=64 short context, `mlp.gate_up + mlp.down` was ~28.3% of GPU-busy;
- existing `gate_up_w` already combines gate/up weights into one GEMM, but
  `gate_up.chunk -> SiLU(gate) * up` still materializes the 2*9728 output and
  launches a separate activation/multiply before down projection.

Probe a different mechanism: a Blackwell gated dual GEMM / fused SwiGLU
epilogue that keeps gate/up accumulators in TMEM/registers and writes only the
9728-element activated product. This attacks intermediate traffic and kernel
work, not merely graph launch count.

Relevant local prior art:

- KernelWiki page `kernel-gated-dual-gemm`
  (`$HOME/.claude/skills/KernelWiki/wiki/kernels/gated-dual-gemm.md`)
- artifact bundle
  `$HOME/.claude/skills/KernelWiki/artifacts/kernels/gated-dual-gemm/`
- `$HOME/llm_flops/bench_glm5_decode.py`: reusable CUDA Graph
  warmup/replay timing and DeepGEMM tensor/scaling methodology.

The cited B200 gated-dual result is NVFP4 at a different shape; it is a
technique reference, **not** evidence that it wins here.

## 3. Acceptance criteria

Claim WIN only if all are true:

1. Primary fair B64 short <=3.50 ms/step.
2. Secondary fair B64 long <=6.15 ms/step.
3. B={1,16} rows regress <=3%.
4. Accepted timings prove seeded prompts are distinct and
   `identical_batch=False`.
5. `python -m omoe.gate 128` prints GATE PASS and negative control convicts.
6. Task-local B64 correctness compares candidate against current-main batched
   graph on the same trajectory:
   - exact top-1 for all rows/steps is preferred;
   - for reduced precision, >=99% row-step top-1 plus finite outputs and a
     documented logit error check is required.
7. Report both op-level CUDA Graph latency and end-to-end decode. An op-only
   microbenchmark win is not an accepted engine WIN.

STOP/PARTIAL is valid if no implementation meets the e2e bar. Do not call a
prequantized-only result a win when runtime activation quantization is omitted.

## 4. Ground rules

- Work only in this worktree.
- Never edit `Qwen3.forward`, `_attn`, `linear`, `_cos_sin`, gate semantics,
  benchmark judges, or progress parsers.
- Keep the current torch path as default until a full accepted WIN.
- New candidates must be explicit backends, e.g.
  `ANE_MLP_BACKEND=torch|sgl-swiglu|deepgemm-fp8|cutlass-gated`.
- Keep every attempted implementation re-scoreable with a VERDICT docstring.
- Reuse before custom code. If custom CUDA/CuTe is needed, justify it with the
  measured gap and put build artifacts outside the repo.
- Benchmark on an idle GPU; do not compare under contention.

## 5. Required baseline and harness

```bash
export CUDA_VISIBLE_DEVICES=0
export ANE_MODEL_DIR=$DATA/models/Qwen3-4B
export TMPDIR=$HOME/ane-data/tmp
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sglang

python -m omoe.smoke
python -m omoe.gate 128
python -m omoe.gate --negative-control
python scratch/bench_distinct_decode.py \
  --batch 1,16,64 --shape 64:256,2048:64 \
  --repeats 3 --warmup 1 --seed 20260715
```

Before implementation, write a task-local `scratch/bench_gated_mlp.py` derived
from the **method**, not GLM-5 shapes, in `llm_flops/bench_glm5_decode.py`:

- M={1,16,64}, K=2560, N=9728;
- real Qwen bf16 gate/up weights where possible;
- CUDA Graph capture/replay, 5 warmups, >=20 repeats;
- include runtime quantization in every FP8/FP4 timing;
- compare `linear(x, gate_up_w).chunk -> silu*up` against each candidate;
- report latency, output bytes avoided, max/mean error and top-1 proxy.

Profile the merged main B64 short row and confirm MLP remains material before
coding. If its share has shifted below 15%, stop and retarget in RESULT.md
instead of forcing this hypothesis.

## 6. Candidate order

1. **Installed fused primitives survey.**
   - Check `sgl_kernel.silu_and_mul`, FlashInfer `silu_and_mul`, CUTLASS/CuTe
     exposure, and any installed gated GEMM.
   - A standalone `silu_and_mul` only replaces PyTorch pointwise work; measure
     it cheaply but do not confuse it with true GEMM-epilogue fusion.

2. **DeepGEMM BF16/FP8 at M={16,64}.**
   - Use `deep_gemm.bf16_gemm_nt` / `fp8_gemm_nt` with persistent outputs.
   - Include quantization and `silu_and_mul`; this is a screening baseline even
     if it is not a true fused epilogue.
   - Do not repeat the rejected M=1-only FP8 campaign; this task is B64-first.

3. **True BF16 gated epilogue fusion.**
   - Reuse or adapt a CUTLASS/CuTe SM100 kernel that computes packed gate/up
     GEMM and emits only `SiLU(gate)*up`.
   - Shape-specialize for M=64, K=2560, N=9728. Preserve a fallback for B!=64.
   - Prefer TMEM dual accumulators / fused epilogue; avoid an extra global
     gate_up tensor.

4. **Reduced-precision Blackwell path (only after BF16 screening).**
   - NVFP4/FP8 is allowed behind an opt-in backend.
   - Weight conversion must happen once at model init; activation quantization
     must be inside the timed graph.
   - Meet the task-local row-step correctness criterion before e2e scoring.

5. **Optional down-projection fusion** only if the gated candidate wins locally
   but e2e remains limited by the materialized activated product. Do not attempt
   a whole-layer megakernel.

Change one variable at a time and record every reject.

## 7. Report (`RESULT.md`)

- Fresh fair baselines and MLP role share.
- Gated-MLP microbench table for M={1,16,64}, including quantization.
- Candidate ledger with correctness, op latency, e2e short/long latency.
- Winner or STOP rationale.
- KernelWiki/artifact/`llm_flops` methods used and their shape/dtype caveats.
- Gate manifest, negative control, wall-clock cost.

## 8. Finish

1. Commit task-relevant changes on this branch.
2. Write `RESULT.md`.
3. Print exactly:

`TASK-DONE qwen3-4b-b200-fused-gated-mlp`
