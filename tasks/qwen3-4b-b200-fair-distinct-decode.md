# TASK: Qwen3-4B / B200 — close the FAIR distinct-prompt batched-decode gap

## 1. Target (fixed; do not change)
- Model: Qwen/Qwen3-4B, bf16
  - `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Hardware: 1x NVIDIA B200 (`sm_100`)
- Environment: conda `sglang`, torch `2.11.0+cu130`
- Workload: **distinct-prompt** static batched graph decode (SGLang-aligned).
  Each batch row must have a different prompt token sequence (seeded RNG is fine),
  same lengths within a shape. Do **not** use `[prompt] * B`.
- Primary: `B=64, in=64, out=256`
- Secondary: `B=64, in=2048, out=64`
- Also track: `B=16` same two shapes (must not regress).
- Primary metric: median decode `ms/step` and aggregate tok/s, ≥3 repeats after
  warmup, idle GPU.

## 2. Why this task exists (read carefully)

`main` now contains a proven-identical B≥64 fast path
(`ANE_IDENTICAL_BATCH_FASTPATH=auto`). It correctly speeds up **identical-row**
batches used by the old matrix harness, but that is **not** comparable to SGLang
`one_batch`, which uses distinct synthetic prompts.

Independent fair audit on this box (distinct prompts, ordinary batched graph):

| workload | omoe distinct | SGLang 0.5.15 | gap |
|---|---:|---:|---|
| B=1, in=64 | 2.912 | 2.988 | omoe leads |
| B=16, in=64 | 3.354 | 2.943 | SGLang ~12% faster |
| **B=64, in=64** | **3.866** | **3.520** | **SGLang ~9% faster** |
| B=1, in=2048 | 3.025 | 3.011 | ~parity |
| B=16, in=2048 | 4.074 | 3.695 | SGLang ~9% faster |
| **B=64, in=2048** | **6.640** | **6.009** | **SGLang ~9.5% faster** |

Identical-fastpath numbers (~2.91 / ~3.02 ms at B=64) are **out of scope** for this
task and **cannot** be used as success evidence.

## 3. Success criteria

Accept a WIN only if **all** are true:

1. Primary B=64 short-context distinct decode **≤ 3.55 ms/step** (within ~1% of
   the 3.520 SGLang fair anchor, or better). Stretch: beat SGLang.
2. Secondary B=64 long-KV distinct decode **≤ 6.10 ms/step** (within ~1.5% of
   6.009, or better).
3. B=16 short and long distinct decode regress by no more than 3% vs the fair
   audit baselines above (3.354 / 4.074).
4. B=1 short/long stay within 3% of 2.912 / 3.025.
5. During every accepted timing run, prove the identical fast path did **not**
   engage (`identical_batch` / `_run_identical` false / env force-off is not
   enough alone — prompts must be distinct so equality checks fail).
6. `python -m omoe.gate 128` → GATE PASS; `python -m omoe.gate --negative-control`
   still convicts.
7. Task-local correctness: distinct-prompt B=64 decode runs to full `out` length
   without crash/OOB; rows that share prefixes may share KV where intended, but
   mixed content must not silently collapse to a broadcast token.

If criterion 1 cannot be reached after honest candidates, stop with PARTIAL/STOP
and keep re-scoreable variants. Do **not** manufacture a WIN via identical prompts.

## 4. Ground rules
- Work only in the task worktree.
- Never edit the reference oracle `Qwen3.forward`, `_attn`, gate semantics,
  harness judges, or progress parsers.
- You **may** add a task-local measurement helper (e.g. under `scratch/` or a
  clearly named script) that builds distinct prompts like SGLang
  `np.random.randint` / torch RNG. Prefer teaching `bench_*` a non-default
  `--distinct` flag only if surgical and documented; default stock matrix may
  remain identical-prompt for regression continuity.
- Do not disable or delete the identical fast path; it must remain available for
  identical-row callers. This task optimizes the **ordinary** distinct path.
- REUSE BEFORE BUILD: FlashInfer / SGLang / Torch / existing `omoe/backends/*`
  before custom kernels.
- Keep every attempt as a named variant with a VERDICT docstring.
- Benchmark on an idle GPU only.

## 5. Required first measurements

```bash
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
export ANE_PROGRESS_MODEL="$ANE_MODEL_DIR"
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
export CUDA_VISIBLE_DEVICES=0
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sglang

python -m omoe.smoke
python -m omoe.gate 128
python -m omoe.gate --negative-control
```

Before editing, establish a **distinct-prompt** baseline (same seeds every run)
for B∈{1,16,64} × shapes `64:256` and `2048:64`, and confirm identical fast path
is inactive. Close the wall ledger for hot shapes:
- graph replay vs full `BatchedGraphDecoder.step`
- GPU-busy vs wall
- top kernels / `other`
- short vs long KV

Optional SGLang re-anchor on the same idle GPU with `measure_sglang.py` /
`one_batch` for the same shapes (record in RESULT.md).

## 6. Candidate order (cheapest first)

1. **Workload-aware attention** for distinct B=16/64 (FlashInfer paged decode,
   Triton decode, SDPA backends). Preserve whatever wins per (B, ctx) bucket;
   global flips only if no regression.
2. **True usable length / mask / padding** on the distinct path — avoid
   attending future zero pads without changing numerics.
3. **Fused q/k norm + RoPE** if profile shows recoverable share at B=64 distinct.
4. **Batched GEMM / epilogue** only after M=64 distinct profile proves headroom.
5. **Custom kernel** only with measured gap + reference check + e2e path.

Change one variable at a time. For each candidate record distinct B=64 short/long
ms/step, fast-path-inactive proof, gate verdict.

## 7. Report (RESULT.md)
- Fair baselines (yours) + SGLang anchors
- Each candidate: VERDICT, numbers, rejects kept
- Winner files + final distinct ms/step / tok/s
- Explicit statement that identical fast path was inactive for accepted numbers
- Gate manifest + cost (`.task-started` → done)

## 8. Finish
1. Commit on this branch.
2. Write RESULT.md.
3. Print on its own line: `TASK-DONE qwen3-4b-b200-fair-distinct-decode`
