# TASK: Post-dot decode residual — Qwen3.5-2B @ RTX 5070

ASSISTED edge cell (EXPERIMENT.md §5b A3). After Board B (omoe still ~4–6%
behind SGLang fp8) and shipping `ANE_QWEN35_DECODE_LM_HEAD_REPAIR=dot`,
**re-profile the default path**, then ship **one** reuse-first decode candidate
that closes measurable residual — or STOP with a hard ledger.

Do **not** claim wins vs ollama F16 as absolute. Keep `nvidia-cutlass-dsl==4.5.3`.
Use `python -m omoe.gate_qwen35` (not `omoe.gate`).

## 1. Target (fixed)
- Model:     Qwen/Qwen3.5-2B
- Hardware:  1x RTX 5070 Laptop 8GB (WSL2), sm_120a
- Workload:  batch=1 decode; depths **4096 and 8192**, `n_gen=128`
- Success metric:
  1. Deliver a **post-dot** decode GPU-busy profile @4k (default env:
     `DECODE_LM_HEAD=fp8`, `TOPK_BF16=4`, `REPAIR=dot`).
  2. **If** any single actionable bucket is still ≥5% of GPU-busy **or** omoe
     remains ≥5% behind the last Board-B SGLang fp8 peer (~89.4/89.2 gen):
     ship **ONE** candidate that recovers ≥**1.03×** gen_tps at the lagging
     depth(s) vs same-session current-tip control, with
     `python -m omoe.gate_qwen35 128` GATE PASS + `--negative-control`.
     Lossy paths also run `gate_qwen35 256`.
  3. **Else:** STOP with profile + (optional) body-role M=1 microbench ledger
     proving no ≥1.1× reuse win — methodology deliverable still counts.
- Out of scope: oracle `forward` / `_full_attn` / `_gdn`; attention kernel swap;
  cutlass 4.6; co-resident Ollama; widening MLP/GDN fp8 without a passing M=1
  microbench (≥1.1×) first; K=1 repair (already GATE FAIL).

## 2. Context (orchestrator)
- Tip defaults: lm_head fp8 + top4 + **dot** repair.
- Prior profile was **linear** repair: repair/tail **18.8%**, body bf16 GEMV ~73%.
  Dot shipped without a fresh profile — **that is the first deliverable**.
- Board B (archive): omoe ~85.4/83.9 vs SGLang fp8 ~89.36/89.20 gen @4k/8k.
- Rejected on this target (do not re-run as primary): pure fp8 lm_head;
  TOPK=1; TOPK=2 (no board win); decode MLP M=1 fp8 (regressed);
  `gemma_fused_add_rmsnorm`; attention swaps; single-pass flash-decode.
- 8 GiB WSL: unload Ollama (`keep_alive:0`) before omoe; if @8k thrash /
  `dxgkio_make_resident -12`, cool + free VRAM or report @4k-primary with note.
- Helper (optional): `scratch/profile_qwen35_decode_lmhead.py` buckets Kineto
  leaves into gemm/fp8 | repair/tail | gdn | attn | norm | elementwise | other.

## 3. Candidate menu (cheapest → hardest; pick ONE after profile)
1. **Slim/fuse lm_head repair** (preferred if repair/tail still ≥5%):
   fused gather+dot (Triton), fewer topk/scatter launches, or margin-gated
   skip of repair when fp8 margin is large — keep K=4 gate-safe; do not drop to K=1.
2. **Body decode fp8 for ONE role** only if M=1 microbench ≥1.1× on that role
   and VRAM stays single-copy (no bf16+fp8 dual residence). Stop immediately on
   e2e regression or gate fail.
3. **STOP** if neither path shows an actionable ≥5% / ≥1.1× lever after honest
   measurement.

Recipes: `selective-lm-head-fp8-decode` (CONDITIONAL); ANTI
`attention-decode-kernel-swap`. Dual-scoreboard: absolute peer = SGLang fp8
only; Ollama Q8/F16 only as labeled side columns.

## 4. Judges / loop
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane
export OLLAMA_HOST=127.0.0.1:11434 CUDA_HOME=/usr/local/cuda
# unload ollama models before GPU work
python -m omoe.smoke
python scratch/profile_qwen35_decode_lmhead.py  # or equivalent Kineto
# control bench
python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 \
  --engine omoe --omoe-engine graph --note postdot-control
# ONE candidate → smoke → gate → control → re-bench
python -m omoe.gate_qwen35 128
python -m omoe.gate_qwen35 128 --negative-control
```

## 5. Report → RESULT.md
Profile table (post-dot); control vs candidate gen@4k/8k; gate/control; rejects;
files; recipes; cost; precision labels on every peer. Print `TASK-DONE` line.

## 6. Finish
1. Commit on branch `task/qwen35-2b-rtx5070-decode-postdot`
2. Write RESULT.md
3. Print: `TASK-DONE qwen35-2b-rtx5070-decode-postdot`

## 7. Environment
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane
export OLLAMA_HOST=127.0.0.1:11434 CUDA_HOME=/usr/local/cuda
# NOT the B200 sglang env. Weights: HF Qwen/Qwen3.5-2B.
```
