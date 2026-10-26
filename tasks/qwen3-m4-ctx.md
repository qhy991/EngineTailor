---
task_contract_version: 2
worker_executor: hmz_flame_chase
change_class: candidate
source_change_paths: "enginetailor/models/mlx/candidate_fusion.py,enginetailor/models/mlx/fusion_kernels.py,tests/test_mlx_candidate_fusion.py"
integration_policy: automated
model: "Qwen/Qwen3-0.6B BF16, revision c1899de289a04d12100db370d81485cdf75e47ca (local HF cache, no quantization)"
hardware: "1x Apple M4 GPU (applegpu_g16g), 16 GB unified memory"
accelerator_count: 1
workload: "enginetailor/models/mlx/testdata/context-tiers.json: real-document prompts of exactly 1024, 4096 and 16384 tokens, 128 generated tokens, batch 1, greedy, fresh KV per request"
primary_metric: "suite_tpot_ms"
metric_direction: lower
benchmark_command: "python -m enginetailor.models.mlx.bench_context run --out runs/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion"
benchmark_repeats: 10
noise_budget: "A/A twin in every run must be usable under rank_stats calibration; 1K dry run 2026-10-24 (contended, load ~7): twin/baseline TPOT within 0.3 %"
metric_level: L2
win_bar: "ENABLE/WIN (owner amendment 2026-10-24: the MLX floor reports, it does not veto): bench_context bench-context.json against the dispatch base (.task-base) with valid_blocks >= 10 ABBA/BAAB blocks and tpot.admitted by rank_stats.timing_verdict (suite_tpot_ms = sum of the three tier TPOTs, one-sided exact Wilcoxon p <= 0.05, Hodges-Lehmann gain > 0, no tier significantly slower by > 1 % at Bonferroni); ttft.no_cell_regression (no tier significantly slower by > 1 %); tpot_twin and ttft_twin usable; tokens_ok; and GATE PASS from gate_questions. A BENCH REJECT whose only reason is the MLX floor is admitted. Every RESULT reports tpot_mlx_ratio and ttft_mlx_ratio per tier; ratio <= 1.00 at every tier stays the target"
headroom_citation: "M4 context sweep (mini, 2026-10-23, pre-seams fusion): ET/MLX total-time ratio 1.15-1.17 at 1K-4K and 1.13 at 16K; decode 57 vs 66 tok/s at 1K, 25 vs 29 at 16K. Starting source carries the M1 Pro seams win (mx.fast norm/RoPE, compiled block off; M1 Pro 2026-10-25 v2 bench: suite TPOT +7.8 %, TTFT +2.9 %, gate 218/218), whose M1 Pro TPOT/MLX ratio is still 1.19/1.15/1.08. Pipelined decode (async_eval) measured +16 % on the M1 Pro Graft profile; not yet admitted on either chip."
budget_limit: "one worker session per task, <= 150 min wall (<= 60 min of work plus one registered bench run and gate), <= 3 candidates"
gate_module: enginetailor.models.mlx.gate_questions
gate_command: "python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion"
precision: bf16
---

# TASK: Qwen3-0.6B BF16 on the Apple M4, TPOT and TTFT over 1K/4K/16K context

## 1. Target (fixed)

- Model: `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`,
  original BF16 checkpoint from the local HF cache. Never download or convert
  weights. No quantization of weights or KV cache; W8 and any precision change
  are out of scope.
- Hardware: one Apple M4 (`applegpu_g16g`, 16 GB). Both Metal locks for
  every model process (`/tmp/enginetailor-metal.lock` and
  `~/.cache/enginetailor/metal-measure.lock`); at most 12 GiB per process.
- Workload: `enginetailor/models/mlx/testdata/context-tiers.json` (SHA-256
  pinned in `bench_context.SUITE_SHA256`): one real-text prompt per tier, cut
  from `docs/ENGINETAILOR-ENGINE-PLATFORM.md`, `AGENTS.md` and
  `docs/TARGET-LIFECYCLE.md` at 52693e6f, inside the Qwen3 no-think chat
  envelope, exactly 1024, 4096 and 16384 token ids. 128 generated tokens
  (EOS does not stop), greedy, batch 1, fresh KV per request. 32768 is not a
  tier: on the 16 GB M4 the same model paged at 32K and failed on swap at 40K.
- Metrics, per request: TTFT = synchronized start to the first token id on the
  host (prefill included); TPOT = first to 128th token id on the host / 127.
  Primary: `suite_tpot_ms`, the sum of the three tier TPOTs (every tier
  weighted 1). Secondary guard: TTFT per tier, no significant regression.
- Engine: `enginetailor.models.mlx` runner, variant `fusion` (the external
  candidate slot, `candidate_fusion.py`). `public` is the frozen original.
- Out of scope: quantization, batching, serving, other chips, prompt or
  output-length changes, speculative decoding that changes outputs.

## 1b. Gate and benchmark

- Gate (unchanged, registered): `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`.
  16 frozen bilingual real questions, PyTorch/MPS teacher-forced trajectories,
  >= 98 % top-1 overall and per language. `--negative-control` must print
  `CONTROL PASS`. Thresholds are not to be changed.
- Benchmark: `bench_context run` (see its docstring). Arms: the dispatch base
  (`.task-base`, exported with `git archive`), this checkout, stock MLX
  (`mlx_lm.load` + `generate_step`, same weights and prompts) and an A/A twin.
  Palindromic ABBA/BAAB blocks, swap/thermal-contaminated blocks void, judged by
  `skills/enginetailor-measurement-design/scripts/rank_stats.py`. It prints
  `BENCH ADMIT` only under the whole `win_bar`. One run costs about 40 min.
- A candidate may export `generate_tokens(runner, prompt_ids, max_tokens)` from
  `candidate_fusion.py` (for example pipelined decode); the bench then times it
  and requires its tokens to equal the trusted session loop. The gate keeps
  judging the session path, so a custom generator must use the same forward.

## 1c. Starting point

`fusion` at 83275551: the M1 Pro campaign's admitted seams fast path
(`mx.fast.rms_norm`/`mx.fast.rope` seams, compiled decoder block off). It is
measured on the M4 for the first time by this campaign; nothing from the M1
Pro numbers transfers as admission evidence. Measured gap and levers: see
`headroom_citation`. The campaign must go further at the operator level:
fused decode-block Metal kernels, attention over long KV (16K), GEMV for the
B=1 projections and the tied LM head, and prefill chunking for TTFT.

## 2. Ground rules

- `bench_context.py`, `testdata/`, `gate_questions.py`, `runner.py`,
  `runtime.py`, `variants.py`, `contracts.py`, `rank_stats.py`, the target
  directory and `tests/test_mlx_bench_context.py` are protected. Candidates
  change only `source_change_paths`.
- Both Metal locks around every device run. Delete raw outputs after each
  step; keep the JSON receipts (`bench-context.json`, gate output).
- Stop a run on swap growth over 4 GiB or free disk under 8 GiB (the bench
  enforces both).
