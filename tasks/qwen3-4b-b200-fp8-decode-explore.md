# TASK: fp8 decode GEMM explore — B=1 TG floor vs memory roofline — Qwen3-4B / B200

> Prefill fp8 already wins PP@4k/8k. Decode/TG still bf16 and already beats
> SGLang (~18–20%), but GEMMs are ~60%+ of the step and sit on the **bf16 HBM
> roofline**. Explore **opt-in fp8 (or weight-only) decode GEMMs** under the
> CUDA-graph path; accept only if gate-green and TG improves ≥3% without
> regressing short-ctx fairness vs vLLM (post vllm-decode-gap).

## 1. Target (fixed)
- origin/main + exclusive B200.
- Primary metric: graph decode ms/tok @ gate shape and TG@4096/8192
  (`bench_pp_tg --engine omoe`).
- WIN:
  1. Opt-in env (e.g. `ANE_DECODE_GEMM=fp8`) improves TG@4k **and** TG@8k by
     ≥3% vs bf16 default on same day, median-of-5.
  2. `ANE_DECODE_GEMM=fp8 python -m omoe.gate 128` GATE PASS ≥98%.
  3. Distinct B=16/64 decode (vllm-gap shapes) no regress >2% vs current main.
  4. bf16 default unchanged and still gate-green.
- STOP OK with closed roofline if fp8 decode is gate-noisy or ≤1% gain.

## 2. Ground rules
- Never edit oracle. Prefill fp8 path must keep working.
- REUSE existing fp8 weight quant helpers from prefill if possible.
- Exclusive GPU; RESULT with bitwidth / MFU / gate tables.

## 3. Loop
1. Baseline bf16 TG + gate + distinct B16/B64.
2. Prototype decode fp8 → gate → TG → distinct scoreboard.
3. WIN or STOP with numbers.

## 4. Done
`TASK-DONE qwen3-4b-b200-fp8-decode-explore`.
