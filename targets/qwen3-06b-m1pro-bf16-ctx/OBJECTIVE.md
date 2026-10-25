# Qwen3-0.6B BF16 on the Apple M1 Pro: TTFT and TPOT over 1K/4K/16K context, 24 h

## Owner amendment 2026-10-25 13:40 CST: bench warm-up visit, and a 20 h second window

The owner, after task `m1pro-ttft-slowmode` attributed the 1K TTFT slow mode
(+210 ms in 3-tier schedules, also on base and twin) to macOS memory-compressor
decompression paid by an arm after idling through another arm's 16K visit:
"同意，选4吧，然后延长现在的campaign，再执行20h" and "同意" to the
bench-protocol fix. The first campaign `qwen3-m1pro-ctx-20261024` is closed
(frontier in `EXPERIENCE.md`, commit af0e424e); the tooling cannot extend a
campaign in `replan_required`, so the second window is a new campaign,
`qwen3-m1pro-ctx-20261025`, 20 h, launched from this main.

- Bench protocol change (owner-authored, this commit): every timed visit now
  starts with one untimed request at the smallest tier, whose tokens must also
  match the warmup. Admission rule, tiers, blocks, contamination rule, gate and
  semantic review are unchanged. Report schema is
  `enginetailor.mlx_bench_context.v2`; v1 numbers are not pooled with v2.
- First task of the new window: re-qualify the verified-but-unmerged seam win
  under the v2 bench, exactly the source of `a94d02ff`
  (task `m1pro-seams-blocksoff`, branch `task/m1pro-seams-blocksoff`; TPOT
  64.24 -> 59.60 ms, +7.8 %, gate 218/218). If it is admitted, it lands through
  the normal verification and merge; if the 1K TTFT guard still rejects, report
  it, do not re-run until it passes. `08e12ce4` (+12.6 % TPOT) may be tried next
  the same way.
- Then continue the unresolved directions from the new tip, at the operator
  level: m1pro-pipelined-decode, m1pro-op-level-16k, m1pro-prefill-chunk,
  m1pro-decoder-block-validate.
- Everything else in this objective stands, including the 2026-10-24
  amendment (the MLX floor reports, it does not veto).

## Owner amendment 2026-10-24 16:00 CST: the MLX floor is a target, not a veto

The owner, after task `qwen3-m1pro-ctx` (direction `m1pro-parity-seams-fastpath`)
measured suite TPOT 64.237 -> 57.228 ms (-10.9 %, p = 0.00098) with GATE PASS
218/218 and was archived as STOP only because of the per-tier MLX floor:
"我觉得这个快了，就应该采纳，然后继续优化吧，请你给我继续优化"
("this is faster, it should be adopted; then keep optimizing").

This amendment supersedes the MLX-floor wording below; everything else stands.

- Admission (WIN/ENABLE): the candidate beats the dispatch base under the
  unchanged paired rule, passes the unchanged gate and semantic review, and has
  no significant per-tier TTFT regression. Read it from the bench's
  `bench-context.json` verdict: `valid_blocks >= 10`, `tpot.admitted`,
  `ttft.no_cell_regression`, `tpot_twin.usable` and `ttft_twin.usable`, and
  `tokens_ok`. A `BENCH REJECT` whose only reason is
  `candidate TPOT slower than MLX at ...` is admitted under this amendment.
  The bench code is unchanged.
- The MLX ratios stay mandatory: every RESULT reports `tpot_mlx_ratio` and
  `ttft_mlx_ratio` per tier for the candidate (and the base). Closing the gap
  to stock MLX (ratio <= 1.00 at every tier) remains the campaign's goal; it no
  longer blocks admission.
- The archived candidate `08e12ce4` (task `qwen3-m1pro-ctx`, candidate_fusion.py
  sha256 6a2afd11...) is to be admitted through the normal flow: a
  re-qualification task that lands exactly that source on the dispatch base,
  re-times it with the registered bench, reruns gate and semantic review, and
  reports WIN; then the supervisor's independent verification and merge make
  it the new tip. The campaign clock and counters are not reset.
- After it lands, continue the remaining directions from the new tip, at the
  operator level: m1pro-pipelined-decode, m1pro-decoder-block-validate,
  m1pro-op-level-16k (the measured residual is ~0.7-1.0 ms/token of per-layer
  Python/seam dispatch vs `mlx_lm.generate_step`, ~1.9 ms/token at 16K) and
  m1pro-prefill-chunk.

## Owner objective and decisions

Run a governed source-optimization campaign in tmux for 24 hours on the
user's MacBook Pro (Apple M1 Pro, 16 GB). Iterate profiling, operator work,
correctness review and paired timing until the frontier or the budget is
exhausted. Dispatching one task is not done. The user evaluates the inference
engine; an original answer can be factually wrong, and an unchanged mistake is
not an optimization regression.

Owner decisions (2026-10-24):

- Metrics are TTFT and TPOT at context tiers 1024, 4096 and 16384 tokens,
  128 generated tokens. TPOT is primary because decode is where EngineTailor
  loses to MLX. TTFT is a guarded secondary.
- **MLX floor**: a win must also be no slower than native MLX (stock
  `mlx_lm` load + `generate_step`, same weights and prompts) in TPOT at every
  tier. This rule is authorized by the user for this campaign.
- Same-precision BF16 only. W8, KV quantization and any precision change are
  out of scope.
- Roles, all through Claude Code on Infini-AI's Anthropic endpoint: manager,
  worker and second chaser Kimi K3 (`kimi-k3`); first chaser DeepSeek V4.1
  Flash (`deepseek-v4.1-flash-1017`). Workers use
  `worker_executor: hmz_flame_chase`. No OpenAI.
- The manager decides which task to dispatch and in what order from the
  evidence. Ask the owner only for gate or rule changes, installs or
  irreversible actions.
- Timing needs no reboot. Label runs contended when the host is loaded; the
  rules do not change.

## Fixed target

- Model `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`,
  original BF16 checkpoint. `ENGINETAILOR_MODEL_DIR` is set by the launcher;
  never download or convert weights.
- One Apple M1 Pro GPU (`applegpu_g13s`), 17179869184 bytes unified memory,
  macOS 27. Target id `qwen3-06b-m1pro-bf16-ctx`. The M4 target
  `qwen3-06b-m4-bf16` (512 -> 128) is a different lane; do not merge its
  numbers with these.
- Workload `ctx-1k-4k-16k-o128-b1`:
  `enginetailor/models/mlx/testdata/context-tiers.json`, real-document prompts
  of exactly 1024, 4096 and 16384 token ids, 128 generated tokens, greedy,
  batch one, fresh KV per request. 32768 is not a tier: on the 16 GB M4 the
  same model paged at 32K and failed on the swap limit at 40K
  (mini `mlx-model-baselines/devlocal/ctx-sweep-20261023/RESULTS.md`).
- Engine: the `enginetailor.models.mlx` runner, variant `fusion` (external
  candidate slot `enginetailor/models/mlx/candidate_fusion.py`). `public` is
  the frozen original for output comparison.

## Acceptance

1. Numerics: the registered gate, unchanged:
   `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`
   (16 frozen bilingual real questions, PyTorch/MPS teacher-forced
   trajectories, >= 98 % top-1 overall and per language). The negative
   control adds `--negative-control` and must print `CONTROL PASS`. Do not
   change thresholds.
2. Timing:
   `python -m enginetailor.models.mlx.bench_context run --out runs/<slug>/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion`.
   Arms: the dispatch base (`.task-base`), the candidate (HEAD), stock MLX
   and an A/A twin of the base, in palindromic ABBA/BAAB blocks; blocks with
   swap growth, swap-outs or thermal pressure are void. ENABLE needs
   `BENCH ADMIT`, which requires all of:
   - `suite_tpot_ms` (sum of the three tier TPOTs) admitted by
     `rank_stats.timing_verdict`: one-sided exact Wilcoxon p <= 0.05,
     Hodges-Lehmann gain > 0, no tier significantly slower by > 1 %;
   - TTFT: no tier significantly slower by > 1 % (same per-tier rule);
   - MLX floor: per tier, median per-block candidate/MLX TPOT ratio <= 1.00;
   - A/A twin usable; tokens equal to the trusted session loop and stable.
   A run takes about 40 min. A rejected bench is a STOP, never relabelled.
3. Semantic review against this campaign's frozen original answers
   (`campaigns/<name>/original-output`), as in every MLX campaign: pass
   `--reference "$ENGINETAILOR_SEMANTIC_REFERENCE"`; never regenerate them.

Every metric belongs to one candidate commit. Report both the TPOT and TTFT
medians and the MLX ratios per tier in RESULT.md.

## Measured starting point (cite, do not re-derive)

- Graft profile, M1 Pro, 2026-10-24 (contended): ET `fusion` vs MLX decode
  ratio 1.16 / 1.21 / 1.13 at short / 1K / 4K. Two oracle-alignment seams
  explain most of it: the FP32-weight RMSNorm (about 0.10 of the ratio) and
  the explicit BF16 RoPE (about 0.06). Replacing both with `mx.fast.rms_norm`
  and `mx.fast.rope` gave 1.02 / 1.04 / 1.00 and still passed the gate at
  216/218. Pipelined decode (`mx.async_eval` of the next step before reading
  the current token) gave +16 %. Host graph build and token readback are not
  the gap.
- Dry run of `bench_context` at 1K on this laptop, 2026-10-24 (contended,
  load about 7): `fusion` TTFT 510 ms, TPOT 14.6 ms; MLX TTFT 427 ms, TPOT
  11.3 ms (TPOT ratio 1.30, TTFT 1.2). The A/A twin agreed within 0.3 %.
- M4 context sweep (mini, 2026-10-23): ET/MLX total-time ratio 1.15-1.17 from
  1K to 4K and 1.13 at 16K; decode tok/s 57 vs 66 at 1K, 25 vs 29 at 16K.

## Search direction

Flipping the known switches is the first task, not the campaign:
1. Replace the two seams with `mx.fast` norm/rope and add pipelined decode
   through an exported `generate_tokens` in `candidate_fusion.py`. Expect most
   of the 1K gap to close; verify each part under the bench.
2. Then go to the operator level, guided by a fresh profile at 16K:
   fused decode-block Metal kernels (norm + QKV + qk-norm + RoPE + KV write),
   attention over long KV at B=1 (split-K / flash-decoding style for 16K),
   GEMV for the B=1 projections and the tied 151936x1024 LM head, and prefill
   chunking/scheduling for TTFT at 4K/16K.
3. Every candidate must beat MLX per tier on TPOT to be admitted; MLX's own
   kernels are allowed building blocks (admitted in the intake), but reuse
   alone cannot beat the floor.

Profiling: `python -m enginetailor.models.mlx.profile --candidate-variant fusion --output runs/<slug>/profile.json`
under both locks; the metal-profile-report and enginetailor-profiling skills
describe Metal System Trace collection. Keep only JSON summaries.

## Resources and stop contract

- Budget: 24 h wall from campaign init, at most 24 tasks, one worker at a
  time, worker limit 2.5 h. Start the last independent verification at least
  1.5 h before the end.
- Both Metal locks for every model process: `/tmp/enginetailor-metal.lock`
  and `~/.cache/enginetailor/metal-measure.lock`. `bench_context` takes both
  itself (or keeps an ancestor's). For other manual device runs use
  `python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock -- <command>`.
  No resident model between jobs.
- Per process at most 12 GiB. Stop on swap growth over 4 GiB or free disk
  under 8 GiB. Delete raw outputs (traces, logs, tensors) after each step;
  keep JSON receipts.
- Immutable pinned venv; no installs, upgrades or downloads. New dependencies
  need the owner.
- Never edit the gate, `bench_context.py`, its testdata, `rank_stats.py`,
  `runner.py`, `runtime.py`, `variants.py`, `contracts.py`, the oracle, or
  any orchestration file. Candidates change only the task's
  `source_change_paths`.
- Keep `campaigns/<name>/FLOW-INCIDENTS.md`: one entry per incident (UTC
  time, component, what happened, evidence path, impact, legal path taken).
  Do not edit orchestration to work around an incident.
- This branch never pushes. Promotion and publication are out of scope. The
  campaign ends at its clock with every task archived and an honest report;
  an incomplete search is `stopped_incomplete`, not saturation.
