# TASK: Selective DeepGEMM for Qwen3-4B B=1 FP8 prefill on B200

## 1. Target (fixed; do not change)
- Model: Qwen3-4B, local bf16 checkpoint with runtime FP8 prefill.
- Hardware: 1x NVIDIA B200 (`sm_100`).
- Workload: batch=1 prompt prefill at 4096 and 8192 tokens; generation is a
  regression guard, not the optimization target.
- Success metric: `omoe.bench_pp_tg` B=1 FP8 PP milliseconds at 4k and 8k,
  same-session against the current rowwise path.
- External-anchor goal: close FP8 PP parity with same-box SGLang 0.5.15 at both
  depths: **PP@4k <=24.71 ms and PP@8k <=54.92 ms**, with no TG regression
  beyond noise. This explicit external-anchor SLA is the A4 WIN bar.
- Current tip baseline (`842a897`, median-of-5, 2026-07-21):
  omoe FP8 PP 25.391/56.700 ms at 4k/8k; SGLang FP8 24.710/54.923 ms.
- Headroom: DeepGEMM at the exact aggregate `M=8192` projection shapes reduces
  GEMM-only total to ~0.81x rowwise and reduced B16x512 e2e
  38.939→33.680 ms (−5.259 ms, −13.5%), measured in
  `runs/qwen3-4b-b200-deepgemm-fp8-prefill/RESULT.md`. B=1 T=8192 has the same
  projection M/shapes, but full DeepGEMM previously failed stage-1 124/128.
  The recoverable ceiling therefore exceeds the 1.78 ms SGLang gap if a
  gate-green projection/layer subset exists.
- Budget: one worker session, <=5h wall, <=10 gate-bearing candidates. Missing
  the anchor within budget is STOP; do not pivot to norm fusion or SmoothQuant.
- Out of scope: batched prefill, decode optimization, bf16 kernels, attention
  backend changes, new GEMM kernels, DeepGEMM `_C.so` rebuild, rowwise
  norm→quant fusion, channel equalization/SmoothQuant.

## 2. Required diagnosis before implementation
The B26 task requested but did not report a role/layer rollback matrix. Complete
that missing diagnostic first. The accepted B=1 path is rowwise
`sgl_per_token_quant_fp8 + torch._scaled_mm`; all-role DeepGEMM block-scale is a
known stage-1 FAIL. Do not repeat the false UE8M0-mantissa premise: B26 showed
the meaningful contract difference is coarse block granularity plus a
razor-thin trajectory margin.

Measure, at minimum, these B=1 role masks against the same gate trajectory:

1. rowwise baseline (no DeepGEMM);
2. all roles (`qkv,o,gate_up,down`) to reproduce the known failure;
3. each role family alone: `qkv`, `o`, `gate_up`, `down`;
4. `gate_up+down` (MLP) and `qkv+o` (attention projections).

If a role family is fast but gate-red, use at most three additional candidates
for coarse layer bands or minimal sensitive-layer rollback (for example
0:12/12:24/24:36). Do not exhaustively overfit 128 prompts.

## 3. Implementation contract
- Reuse the already initialized DeepGEMM block-scale weights and helpers in
  `omoe/backends/fp8_gemm.py`; do not write a new GEMM.
- Add a B=1-only, default-OFF dispatch policy with an explicit kill switch /
  role mask (suggested `ANE_B1_FP8_DG_ROLES`). The current default rowwise path,
  batched DeepGEMM path, bf16 path, and reference oracle must remain unchanged.
- A candidate must be selectable and retained after rejection. Record a
  VERDICT comment/docstring for the role/layer policy and its measured gate
  result. Do not delete failed masks from the evidence matrix.
- Avoid duplicating the ~4 GB DeepGEMM weight copy: use the copy already built
  when DeepGEMM is available.

## 4. Judges and measurement
- Before edits: `python -m omoe.smoke`.
- Baseline and final latency:
  `ANE_PREFILL_GEMM=fp8 python -m omoe.bench_pp_tg --arch qwen3
  --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 2 --engine omoe
  --no-record --json`.
- Acceptance authority for every kept candidate:
  `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` must print `GATE PASS`.
- For the final implementation also run the precision-matched dual gate using
  a boolean candidate attribute that disables all B=1 DeepGEMM dispatch when
  false (`--fp8-baseline-attr=<attr>`), plus the ordinary bf16 gate.
- Run same-session interleaved rowwise/candidate A/B with enough repeats to
  distinguish the 0.68 ms 4k gap from noise. Report medians and paired deltas.
- Never edit `forward`, `_attn`, `harness.py`, `gate.py`, `bench_pp_tg.py`, or
  profiling/benchmark judges.

## 5. Reuse and prior evidence
- Consult `recipes/INDEX.md`, especially FP8 dispatch/precision recipes.
- Read:
  - `runs/qwen3-4b-b200-deepgemm-fp8-prefill/RESULT.md`
  - `runs/qwen3-4b-b200-fp8-rowwise-deepgemm-rootfix/RESULT.md`
  - `docs/fp8-precision-rowwise-vs-blockscale.md`
  - `omoe/backends/fp8_gemm.py`
- Treat full B=1 DeepGEMM as a diagnostic control, not an assumed winner.

## 6. Report and finish
Write `RESULT.md` containing:
- environment manifest and current baseline;
- complete role/layer matrix: mask, stage-1 score, full-gate verdict, PP@4k/8k;
- rejected candidates as well as the winner;
- final same-session A/B and comparison with the pinned SGLang anchors;
- whether the remaining precision sensitivity is role-local, layer-local, or
  diffuse;
- cost: wall time, candidate count, gate count;
- recipes consulted and any genuinely generalizable draft.

Commit all task changes and print:

`TASK-DONE qwen3-4b-b200-b1-selective-deepgemm`
