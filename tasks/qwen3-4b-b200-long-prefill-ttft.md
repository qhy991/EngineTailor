# TASK: Qwen3-4B / B200 - long-context prefill / TTFT

## 1. Target (fixed; do not change)
- Model:     Qwen/Qwen3-4B (bf16)
             `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Hardware:  1x NVIDIA B200
- Env:       conda `sglang` on this box (torch 2.11.0+cu130). The documented
             `ane` env may not have torch installed; verify before use.
- Workload:  single-stream long prompt prefill / TTFT, prompt lengths
             **2048 and 4096**, followed by short decode (`out=64`).
- Success metric: `omoe` matrix prefill ms at `prefill_len=2048,4096`, plus
             decode context matrix rows for `shape=2048:64,4096:64`.
- Goal:      beat SGLang TTFT/prefill at `in=2048` if the anchor is runnable;
             otherwise deliver >=1.20x vs current `main` at `prefill_len=2048`
             with no decode regression >3%, or write a measured stop argument.
- Out of scope: B=1 decode GEMM M=1 backends, short-prefill-only tuning
             (64/128/256 already won via bucketed graph capture), vLLM install.

## 2. Why this task

The short-prefill B200 task already merged bucketed CUDA-graph prefill:
`prefill@64/128/256 15.356/15.540/15.501 -> 3.790/4.245/5.000 ms`.
That recipe is proven for fixed short buckets, but it does not prove long-context
scaling. The current progress ladder historically records only `batch=1`,
`input=64`, `output=256`; the new matrix harness must be used for this task.

Seed dry-run measurements on B200 (2026-07-14, one repeat, not appended to
`docs/progress.jsonl`):

| stack | shape | metric | value |
|---|---|---|---:|
| omoe | prefill_len=2048 | prefill | 22.46 ms |
| omoe | prefill_len=4096 | prefill | 52.39 ms |
| omoe | in=2048,out=16 | decode | 3.06 ms/step |
| omoe | in=4096,out=16 | decode | 3.15 ms/step |
| SGLang | in=2048,out=16 | prefill | 15.46 ms |
| SGLang | in=2048,out=16 | decode | 3.11 ms/step |

The 2k prefill gap is about 1.45x in favor of SGLang on this quick check. Treat
that as a targeting signal; final claims need median/repeated runs.

Consult these before changing code:
- `recipes/prefill-bucket-graph-capture.md` - WIN, but check transfer to 2k/4k.
- `recipes/sdpa-layout-dispatch.md` - prefill attention dispatch can silently
  fall off a fast path when layout changes.
- `EXPERIENCE.md` B200 gemm-headroom STOP and B200 prefill-ttft MERGED rows.

## 3. Ground rules
- Work only in the task worktree. Do not edit the reference oracle (`Qwen3.forward`),
  `harness.py`, gate semantics, or progress parsers to manufacture a win.
- Reuse first: FlashInfer, torch SDPA layout choices, existing `omoe/backends/*`,
  and already-merged graph-prefill machinery before writing custom kernels.
- Acceptance authority remains `python -m omoe.gate 128`; matrix rows are
  measurement/targeting, not correctness acceptance.
- Keep every tried variant with a VERDICT docstring. Do not delete rejects.

## 4. Required first measurements

Run from the worktree:

```bash
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
export ANE_PROGRESS_MODEL=/mnt/OS-oKqEXySb/models/Qwen3-4B
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
source <home>
conda activate sglang

python -m omoe.smoke
python -m omoe.gate 128
python -m omoe.gate --negative-control

# Main matrix baseline. Use --dry-run until the run looks sane.
ANE_CONDA_OMOE=sglang ANE_CONDA_ANCHORS=sglang \
ANE_PROGRESS_BATCHES=1 \
ANE_PROGRESS_SHAPES=2048:64,4096:64 \
ANE_PREFILL_LENS=2048,4096 \
scripts/bench_progress.sh --matrix --dry-run

# If SGLang graph capture is too slow during exploration, restrict capture lists
# for a quick check only; do not use this for final anchor claims.
ANE_CONDA_ANCHORS=sglang \
ANE_PROGRESS_BATCHES=1 \
ANE_PROGRESS_SHAPES=2048:64 \
ANE_PREFILL_LENS=2048 \
ANE_SGLANG_EXTRA_ARGS='--cuda-graph-bs-decode 1 --cuda-graph-bs-prefill 2048' \
scripts/bench_progress.sh --matrix --anchors-only --dry-run
```

Record the raw `omoe` and SGLang rows in `RESULT.md`. If SGLang fails, record
the failure and still optimize against the `omoe` long-prefill baseline.

## 5. Candidate space (cheapest to hardest)
1. Verify whether the existing bucketed graph-prefill path captures 2048/4096
   cleanly or pays excessive capture/replay memory overhead. Compare
   `ANE_PREFILL_EAGER=1` and default graph path.
2. Profile long prefill with `python -m omoe.profile_ops --regime prefill
   --prefill-len 2048 --tag long-prefill-baseline`; identify whether attention,
   qk_norm/rope, KV writes, or GEMMs dominate at T=2048.
3. Check SDPA layout / backend dispatch for long prefill. Use the
   `sdpa-layout-dispatch` recipe before custom kernels.
4. Reuse FlashInfer prefill attention if dispatch/head layout makes it a clear
   measured win at 2048. Gate before claiming.
5. If graph capture memory/capture-time dominates at 4096, design a bucket policy
   or eager fallback with a measured threshold; do not regress 64/128/256.

## 6. Report requirements (`RESULT.md`)
- Environment manifest and git SHA.
- Baseline matrix rows for `prefill_len=2048,4096` and `shape=2048:64,4096:64`.
- SGLang anchor rows or exact failure output.
- Each candidate: what changed, gate verdict, matrix before/after, rejects too.
- Final `python -m omoe.gate 128` and `python -m omoe.gate --negative-control`.
- Final `scripts/bench_progress.sh --matrix --omoe-only --note <slug>` command
  output; if a real progress append is appropriate, coordinate with orchestrator.
- Recipes consulted and whether they transferred.
- Cost: wall time, candidates tried, gate runs.

## 7. Finish
Commit; write `RESULT.md`; print:

```text
TASK-DONE qwen3-4b-b200-long-prefill-ttft
```
