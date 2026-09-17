# TASK: Qwen3-4B / B200 — cut prefill / TTFT (leave decode-GEMM alone)

## 1. Target (fixed; do not change)
- Model:     Qwen/Qwen3-4B (bf16)
             `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Hardware:  1x NVIDIA B200
- Env:       conda `sglang` (torch 2.11.0+cu130). No vLLM. No separate `ane` env.
- Workload:  single-stream chat; **PREFILL / TTFT** dominates this task
             (decode GEMM chase STOP'd — see runs/qwen3-4b-b200-gemm-headroom/).
- Success metric: `GraphDecoder.prefill` median-of-5 ms @ prompt lengths
             **64 / 128 / 256** (`python -m omoe.time_prefill` path).
- Baseline (MEASURED 2026-07-14, this box, OPTIMIZED `forward_prefill`):
  | prompt | ms | tok/s |
  |---:|---:|---:|
  | 64 | **15.614** | 4099 |
  | 128 | 15.818 | 8092 |
  | 256 | 15.507 | 16509 |
- Goal: **≥1.30×** on the 64-token cell (≤12.0 ms), with 128/256 also improved
  or within 5% of the 64-cell speedup, **OR** a written argument the launch-bound
  norm/rope/qk_norm slice is already at its practical floor on this stack.
- Out of scope: decode-GEMM backends (TinyGEMM/FP8/int8 already STOP'd);
             attention decode-kernel swaps; vLLM; host-sync / in-graph argmax.

## 2. Why this target (from profiling — do not re-argue)

`python -m omoe.profile_ops --regime prefill` (measured B200 peaks, artifact
`runs/profile/qwen3-4b-b200/prefill-baseline/`):

| role | share of prefill GPU-busy |
|---|---:|
| **rmsnorm** | **20.5%** |
| **attn.qk_norm** | **17.4%** |
| other | 13.8% |
| **rope** | **13.6%** |
| mlp.gate_up | 9.3% |
| attn.core | 5.3% (ideal compute headroom — NOT the first knife) |

Launch-bound norms + qk_norm + rope ≈ **65%**. B300 already shipped
`forward_prefill` fusion (~6.6 ms class there); this B200 cell is still ~15.6 ms —
find what is still unfused / mis-wired / slower on sm_100, reuse first.

## 3. Ground rules
- Work ONLY in the task worktree. Oracle `Qwen3.forward` / judges are sacred.
- REUSE FIRST: FlashInfer rmsnorm / fused_add_rmsnorm / apply_rope_pos_ids /
  qk-norm paths already in `omoe/backends/` and B300 recipes; wire before inventing.
- Decode gate must stay green: after any change,
  `ANE_MODEL_DIR=... python -m omoe.gate 128` → **GATE PASS** and decode ms/tok
  must not regress >3% vs 2.79 (decode is not the goal, but must not regress).
- Prefill win is accepted only with `time_prefill` median-of-5 numbers in RESULT.md.
- Keep variants + VERDICT docstrings; never delete rejects.

## 4. Judges / first measurements
```bash
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
conda activate sglang
cd <worktree>

python -m omoe.smoke
python -m omoe.time_prefill          # re-record baseline
python -m omoe.gate 128              # decode floor
python -m omoe.gate --negative-control

# Required context (ledger — do not optimize SGLang):
python -m sglang.benchmark.one_batch \
  --model-path "$ANE_MODEL_DIR" \
  --batch-size 1 --input-len 64 --output-len 256 \
  --dtype bfloat16 --mem-fraction-static 0.5
# paste the decode ms/tok into RESULT.md as the B200 SGLang anchor row
```

## 5. Option space (cheapest → hardest)
1. Diff B200 `forward_prefill` vs B300-winning recipe: confirm flashinfer
   norm/add_norm/rope actually fire; measure kernel counts
   (`count_prefill_launches` / torch profiler).
2. Attack **qk_norm** (17%): fuse with rope or with adjacent RMSNorm if a
   reuse kernel exists; otherwise Triton only after reuse survey fails.
3. Collapse remaining pointwise launches in the prefill path (rms / add-rms).
4. Only then consider flashinfer **prefill** attention — e2e share is 5%;
   do not lead with it.
5. If nothing ≥1.30×: write the stop argument with before/after profile_ops
   shares and launch counts.

## 6. Report → RESULT.md
- Baseline table + final table @64/128/256; gate decode before/after
- SGLang one_batch anchor number for this box
- Each candidate: gate + time_prefill; INCLUDE rejects
- Files touched; recipes consulted/drafted; cost

## 7. Finish
Commit; write RESULT.md; print:
`TASK-DONE qwen3-4b-b200-prefill-ttft`

## 8. Environment notes
- Weights: `/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Prior STOP: `runs/qwen3-4b-b200-gemm-headroom/RESULT.md`
- Prefill profile: `runs/profile/qwen3-4b-b200/prefill-baseline/`
