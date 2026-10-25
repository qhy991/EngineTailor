# Qwen3-0.6B BF16 on the Apple M4: TTFT and TPOT over 1K/4K/16K context, 24 h

## Owner objective and decisions (2026-10-25)

The owner, after the M1 Pro context-tier campaigns admitted the seams fast path
under the v2 bench, asked to continue optimizing from that source with
EngineTailor for 24 hours on the mini (Apple M4, 16 GB), using Codex now that
its quota has reset: "同意你的，我觉得又一些worker可以使用gpt-6.1-sol high".

- Same lane as `targets/qwen3-06b-m1pro-bf16-ctx`, other chip: metrics, tiers,
  gate, bench (v2, untimed warm-up request per visit), semantic review and the
  MLX-floor rule (reported, not a veto) are unchanged. M1 Pro numbers are not
  pooled with M4 numbers, and none of them is admission evidence here.
- Metrics are TTFT and TPOT at context tiers 1024, 4096 and 16384 tokens, 128
  generated tokens. TPOT (`suite_tpot_ms`) is primary; TTFT is a per-tier
  guard. 32768 is not a tier: on this 16 GB M4 the model paged at 32K.
- Same-precision BF16 only. W8, KV quantization and any precision change are
  out of scope.
- Roles: manager Claude Opus 5.5 through Infini-AI's Anthropic endpoint;
  Humanize flame-chase workers Codex — first chaser `gpt-6-astra` xhigh,
  second chaser `gpt-6.1-sol` high. Workers use
  `worker_executor: hmz_flame_chase`.
- The manager decides which task to dispatch and in what order from the
  evidence. Ask the owner only for gate or rule changes, installs or
  irreversible actions.
- Timing needs no reboot. Label runs contended when the host is loaded; the
  rules do not change.

## Fixed target

- Model `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`,
  original BF16 checkpoint. `ENGINETAILOR_MODEL_DIR` is set by the launcher;
  never download or convert weights.
- One Apple M4 GPU (`applegpu_g16g`), 17179869184 bytes unified memory,
  macOS 27. Target id `qwen3-06b-m4-bf16-ctx`. The M4 target
  `qwen3-06b-m4-bf16` (512 -> 128) and the M1 Pro context target are
  different lanes; do not merge their numbers with these.
- Workload `ctx-1k-4k-16k-o128-b1`:
  `enginetailor/models/mlx/testdata/context-tiers.json`, real-document prompts
  of exactly 1024, 4096 and 16384 token ids, 128 generated tokens, greedy,
  batch one, fresh KV per request.
- Engine: the `enginetailor.models.mlx` runner, variant `fusion` (external
  candidate slot `enginetailor/models/mlx/candidate_fusion.py`). `public` is
  the frozen original for output comparison.

## Acceptance

1. Numerics: the registered gate, unchanged:
   `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`
   (16 frozen bilingual real questions, PyTorch/MPS teacher-forced
   trajectories, >= 98 % top-1 overall and per language). The negative
   control adds `--negative-control` and must print `CONTROL PASS`.
2. Timing:
   `python -m enginetailor.models.mlx.bench_context run --out runs/<slug>/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion`
   (report schema v2). Admission (WIN/ENABLE) reads `bench-context.json`:
   `valid_blocks >= 10`, `tpot.admitted`, `ttft.no_cell_regression`,
   `tpot_twin.usable` and `ttft_twin.usable`, and `tokens_ok`. A
   `BENCH REJECT` whose only reason is `candidate TPOT slower than MLX at ...`
   is admitted. A rejected bench is a STOP, never relabelled or re-run until it
   passes.
3. Semantic review against this campaign's frozen original answers
   (`campaigns/<name>/original-output`); never regenerate them.

Every RESULT reports TPOT and TTFT medians and `tpot_mlx_ratio` /
`ttft_mlx_ratio` per tier for the candidate and the base. Closing the gap to
stock MLX (ratio <= 1.00 at every tier) is the campaign's goal.

## Search direction

1. First task: measure the starting source on the M4 (a read-only measurement
   task under the registered bench: base = candidate = this tip, plus MLX) to
   get this chip's TPOT/TTFT MLX ratios per tier and a fresh profile at 1K and
   16K. Do not assume the M1 Pro ratios.
2. Then, by measured share: pipelined decode (`mx.async_eval` of the next step
   before reading the current token, exported as `generate_tokens` from
   `candidate_fusion.py`); fused decode-block Metal kernels (norm + QKV +
   qk-norm + RoPE + KV write); attention over long KV at B=1 (split-K /
   flash-decoding style for 16K); GEMV for the B=1 projections and the tied
   151936x1024 LM head; prefill chunking/scheduling for TTFT at 4K/16K.
3. MLX's own kernels are admitted building blocks (intake), but reuse alone
   cannot beat the floor.

Profiling: `python -m enginetailor.models.mlx.profile --candidate-variant fusion --output runs/<slug>/profile.json`
under both locks. Keep only JSON summaries.

## Resources and stop contract

- Budget: 24 h wall from campaign init, at most 24 tasks, one worker at a
  time, worker limit 2.5 h. Start the last independent verification at least
  1.5 h before the end.
- Both Metal locks for every model process: `/tmp/enginetailor-metal.lock`
  and `~/.cache/enginetailor/metal-measure.lock`. `bench_context` takes both
  itself. For other manual device runs use
  `python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock -- <command>`.
  No resident model between jobs.
- Per process at most 12 GiB. Stop on swap growth over 4 GiB or free disk
  under 8 GiB. Delete raw outputs (traces, logs, tensors) after each step;
  keep JSON receipts.
- Immutable pinned venv; no installs, upgrades or downloads.
- Never edit the gate, `bench_context.py`, its testdata, `rank_stats.py`,
  `runner.py`, `runtime.py`, `variants.py`, `contracts.py`, the oracle, or
  any orchestration file. Candidates change only the task's
  `source_change_paths`.
- Keep `campaigns/<name>/FLOW-INCIDENTS.md`: one entry per incident.
- This clone never pushes. The campaign ends at its clock with every task
  archived and an honest report; an incomplete search is
  `stopped_incomplete`, not saturation.
