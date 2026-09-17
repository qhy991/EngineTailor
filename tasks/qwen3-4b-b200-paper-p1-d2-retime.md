# TASK: Clean D2 retime — fused add+RMSNorm median-of-5 (paper P1)

> **Paper-close P1.** EXPERIENCE marks D2 ~1.03× as **PROVISIONAL** (B200
> contended during verify). Re-measure on an **uncontended** GPU before citing
> in the paper. Measurement only — do not change kernels unless a smoke/gate
> regression is discovered (then STOP and report).

## 1. Target (fixed)
- Model / HW: Qwen3-4B bf16 on 1x B200 (exclusive).
- Metric: graph decode ms/tok, gate median-of-5, n=128 (also report n=256).
- Goal: freeze the **final main** D2 timing number + launch-count confirmation.
- Out of scope: new fusions; re-opening the launch-count optimize cycle.

## 2. Procedure
0. Exclusive GPU — abort if utilization/memory indicates contention; wait or
   pick another idle GPU via `CUDA_VISIBLE_DEVICES`.
1. `python -m omoe.smoke` PASS.
2. Record environment: `python -m omoe.gate 128` once for manifest (torch/cuda/GPU).
3. Confirm fused add+rmsnorm is active on main (EXPERIENCE D2 / CALIBRATION §2).
4. Timing protocol (median of **5** wall repeats after ≥2 warmup), uncontended:
   - `python -m omoe.gate 128` — record ms/tok + top-1.
   - `python -m omoe.gate 256` — record ms/tok + top-1.
   - If `count_launches` is present: reconfirm kernels/token vs pre-D2 1059 /
     post-D2 987 narrative.
5. Optionally `scripts/bench_progress.sh --omoe-only --note qwen3-4b-b200-paper-p1-d2-retime`.
6. Update EXPERIENCE.md line for D2: replace PROVISIONAL with the new median and
   date; do **not** invent speedups.

## 3. Report
- Idle proof, ms/tok median/min/max for n=128 and 256, top-1, launch count if run.
- Compare to provisional 13.22 / ~1.03× — state whether confirmed, weaker, or noise.
- `TASK-DONE qwen3-4b-b200-paper-p1-d2-retime`
