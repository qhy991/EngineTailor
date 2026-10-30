# Campaign qwen35-dlite-m4-20261030: Qwen3.5-4B + DLite speculative decoding on the Apple M4

Owner request 2026-10-29/30: support `Qwen/Qwen3.5-4B` with the `SJTU-DAI-Sys/Qwen3.5-4B-DLite` draft on
the M4 mini, across every workload, and optimize it. Agents: GLM-5.3 (manager, worker, second chaser)
and DeepSeek V4.1 Flash (first chaser).

## Target

`targets/qwen35-4b-dlite-m4-bf16-v1` (README.md, CALIBRATION.md, ecosystem/intake.json). Serial B1 BF16
greedy decoding of 26 frozen cases: 16 short agent cases (tool use, coding, retrieval, conversation; zh
and en) and 10 long-context cells (documents 1K-32K, agent 4K-32K), up to 256 output tokens, EOS stops.
Original path: `enginetailor.models.qwen35_dlite.engine` (mlx-lm 0.32.0 target + MLX port of DLite).

## Measurement (fixed, protected)

- Metric: weighted complete-request ms over the 10 timing cases (owner weights: agent-type about 60 %,
  retrieval/documents/conversation about 40 %); `enginetailor.models.qwen35_dlite.bench` against the
  dispatch baseline, fresh process per visit, ABBA/BAAB, `rank_stats.timing_verdict`.
- Gate: `enginetailor.models.qwen35_dlite.gate_final`: teacher-forced FP32-oracle agreement >= 98 % overall
  and per language through prefill + 8-row verification, speculative self-consistency >= 98 %,
  `--negative-control` rejected.
- Complete-answer semantic review of every changed answer against `reference/originals.json`.
- Admission is the registered bench verdict plus GATE PASS plus the semantic review. Probes and
  attributions choose levers; they never admit.

## Starting point (10-29 sweep, same engine, stock mlx-lm as reference)

DLite vs stock mlx-lm decode, geometric mean per category: agent long context 1.91x, tool use 1.57x,
coding 1.56x, retrieval 1.25x, documents 1.17x, conversation 0.91x; overall 1.34x. Mean acceptance 2.1-4.4
tokens per round. Rollback re-runs take 28-38 % of decode time in every cell. Six cells are slower than
stock (acceptance below about 2.5: Chinese conversation and retrieval, documents-32K).

## Directions, in order (the manager may reorder on measured evidence)

1. **dlite-profile**: per-round attribution (draft block, sequential head, 8-row verify, rollback re-run,
   host sync) on one short and one long cell. Archive-only; it ranks the levers below.
2. **dlite-gdn-state-rollback**: keep the GDN/conv intermediate state of every verified row so partial
   acceptance needs no re-run.
3. **dlite-batched-verify-projections**: batch the 8-row verification projections, reusing the MiniCPM5
   DSpark padded-batch lane (`metal-library`, `mlx-padded-batch-retains-m1-projection-reduction`).
4. **dlite-sequential-head**: cut the 7 serial 248320-row output projections (fused or quantized draft head;
   the target still decides every token).
5. **dlite-adaptive-off**: when the measured acceptance stays low, fall back to plain decode, so no case is
   slower than stock.
6. **dlite-compose**: qualify the composed tip on all 26 cases.

## Ground rules

- One model process at a time on this 16 GB host; both Metal locks for every device stage; keep every
  process under 12 GB; stop a stage if swap grows 4 GB or free disk drops below 8 GB.
- Candidates change only `enginetailor/models/qwen35_dlite/engine.py` and `kernels.py`. The prompts, chat
  template, greedy acceptance rule, EOS set and 256-token budget stay as the original path defines them.
- Precision changes (int8 or FP16 weights, quantized draft head) are allowed when declared and judged by the
  registered gate plus the semantic review (owner 2026-10-27).
- A bench visit times all 10 timing cases once (about 5 minutes per arm); size each worker so 10 blocks fit
  its wall with margin.
