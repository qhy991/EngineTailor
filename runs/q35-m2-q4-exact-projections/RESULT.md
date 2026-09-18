---
slug: q35-m2-q4-exact-projections
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: balanced_q4_candidate_over_fallback_tg128_ratio
metric_before: 1.0
metric_after: 1.0267093228428914
metric_direction: higher
sla_target: 1.05
metric_level: L3
cell: 17
gate_stage1: 63/63 (100.000%)
gate_module: omoe.gate_llamacpp_metal
precision: q4_k_m
fp8_baseline_attr:
recipe_outcomes: decode-m1-gemv-vs-e2e-hbm=HELD;weight-only-w8-scoped-by-m-metal=HELD
direction_id: q35-m2-q4-exact-projections
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The faithful q4 profile preserved correctness and prompt throughput but produced only a 1.0267093228428914 paired tg128 ratio with 3 of 6 positive blocks.
direction_evidence: RESULT.md
direction_reopen_trigger: Reopen only for a newly pinned source or build revision with a distinct measured mechanism that increases stable same-binary decode headroom; do not retry this frozen board automatically.
summary: Faithful q4 correctness and prompt guardrail passed, but the balanced decode board missed both frozen performance thresholds.
---

# Q35 M2 Q4 exact-projection qualification

## Verdict

**STOP.** The frozen q4 profile is correct, but it did not qualify as a stable
performance win. The authoritative board reported a median paired tg128 ratio
of `1.0267093228428914` against the `1.05` SLA and only `3/6` directionally
positive blocks against the required `5/6`. The prompt ratio passed at
`1.0032040163534857` against the `0.97` floor.

No samples were removed, no schedule or cooldown was changed, and no command
was retried.

## Decision protocol

1. **MEMORY.** Consulted `recipes/INDEX.md`, `EXPERIENCE.md`,
   `decode-m1-gemv-vs-e2e-hbm`, and `weight-only-w8-scoped-by-m-metal`.
2. **EVIDENCE.** The registered seed measured the strict Q4_K projection
   boundaries at `1.75x` for 2048->6144, `1.46x` for 6144->2048, and `1.17x`
   for 2048->2048. These are the named hot exact-shape MUL_MAT boundaries, not
   acceptance evidence. The task contract prohibited extra implementations or
   profiling runs; the full Metal board below tested whether that local
   headroom composed end to end.
3. **HYPOTHESIS.** Enabling only the exact B=1 Q4_K projection shapes would
   preserve the same-quant oracle and yield at least `1.05x` balanced tg128
   throughput while retaining at least `0.97x` pp128 throughput.
4. **TRY.** Measured the already pinned `q4` profile against its same-binary
   native kill-switch fallback. This read-only task added no implementation.
5. **JUDGE.** Correctness held and prompt throughput held, but the decode claim
   was falsified by the configured L3 board. The direction is `TESTED_STOP`.

## Provenance and environment

- OMoE measured source: `2ee9c09dfe08f2c6af4caf7147b69b7211a1a99b`.
- Worker handoff commit: `15277ee7` (empty commit; zero file content changes).
- llama.cpp checkout/head: `dafeb464e6fae6779a362f37d22aa18af6d61a34`,
  branch `codex/qwen35-m2-metal`, clean before and after measurement.
- llama.cpp base: `030ebb558a5820b444a8f836ed5cdd46c9b4bd7a`.
- Build identity: llama.cpp version `10359 (dafeb464e)`, AppleClang
  `17.0.0.17000013`, Darwin arm64.
- Required binary SHA-256 values: `llama-perplexity`
  `de9ca4802606aa1042fde7008bc543c5148bd5d7d8828c7393b5837e5b88b296`;
  `llama-completion`
  `c2177ee576d8ef8cc760ece308d746da5a7589044779f85af8c664e630c7c7a4`;
  `llama-bench`
  `0d0cae3d7b62e45d84ba3d66aaae1113af625ea2cb1e8465e0a843a917b17d21`;
  `test-backend-ops`
  `3c0d310eba1e194b6fe38738d1358034033a6f1b26e668b3879b40a1d0588c09`.
- Model: `Qwen_Qwen3.5-2B-Q4_K_M.gguf`, `1,396,198,496` bytes,
  SHA-256 `57a1085840f497d764a7fc5d346922dbde961efb54cc792ea81d694fd846a1d8`.
- Host: macOS `15.7.3` (`24G419`), Darwin arm64, MacBook Air `Mac14,2`,
  Apple M2, 16 GB unified memory. Initial state was AC power, battery 100%,
  with no recorded thermal or performance warning.
- Frozen environment: `ANE_LLAMA_DIR=$HOME/Documents/Codex/2026-08-11/gei-w/work/llama-qwen35-m2`,
  `ANE_LLAMA_BUILD_DIR=$HOME/Documents/Codex/2026-08-11/gei-w/work/llama-qwen35-m2/build-m2-opt`,
  `ANE_MODEL_DIR=$HOME/Documents/Codex/2026-08-11/gei-w/work/models/Qwen_Qwen3.5-2B-Q4_K_M.gguf`,
  `ANE_LLAMACPP_PROFILE=q4`, `TMPDIR=/tmp/ane-qwen35-m2`, and the dispatch
  lease `CUDA_VISIBLE_DEVICES=0`.
- Campaign state recorded `max_parallel_workers=1`; no concurrent Metal
  benchmark/gate process was present before the board.

The task contract was v2 with no warnings or unresolved legacy ambiguity:
`change_class=measurement`, `integration_policy=archive_only`,
`source_change_paths=[]`, profile `q4`, and six repeats.

## Correctness and control

- Pre-board target smoke: `SMOKE PASS`, profile `q4`, head `dafeb464e`.
- Faithful gate: `GATE PASS`, teacher-forced top-1 `100.000%`, Paris `PASS`,
  fixed output `EXACT` (`Paris.\nA. True\nB`), operator tests `PASS`.
- Negative control: `CONTROL PASS`; all `63` corrupted candidate rows were
  convicted at `0.000%` top-1.
- Post-board target smoke: `SMOKE PASS`, profile `q4`, head `dafeb464e`.

## Full balanced board

Retained authority: `evidence/q35-m2-q4-balanced-board.json`  
SHA-256: `59802505c47fbe258e2b6bfcce56570cc33414cb020cda85e5548703a4486829`

Structural validation passed for schema `omoe.llamacpp-metal-board.v1`, profile
`q4`, `quick=false`, schedule
`ABBA,BAAB,ABBA,BAAB,ABBA,BAAB`, six decode blocks, six prompt blocks,
`24` raw decode samples, `24` raw prompt samples, `48` thermal snapshots,
`5.0` second arm cooldown, `20.0` second block cooldown, and pinned provenance.

The following values are copied from the retained JSON without recomputation:

| Decode block | Order | Fallback median tok/s | q4 median tok/s | Paired q4/fallback |
|---:|:---:|---:|---:|---:|
| 1 | ABBA | 35.409749500000004 | 38.029102 | 1.0739726357002328 |
| 2 | BAAB | 39.65419850000001 | 38.8391465 | 0.9794460099855502 |
| 3 | ABBA | 21.7396945 | 10.534285 | 0.4845645370039584 |
| 4 | BAAB | 18.2534745 | 19.7092515 | 1.0797534189997637 |
| 5 | ABBA | 22.632627 | 20.43766 | 0.9030175772348478 |
| 6 | BAAB | 19.6106345 | 26.561839 | 1.3544609686137385 |

Harness-reported decode summary:

- Median fallback arm throughput: `24.098169 tok/s`.
- Median q4 arm throughput: `20.775042999999997 tok/s`.
- Median paired ratio: `1.0267093228428914` (`+0.026709322842891403`).
- Directionally positive blocks: `3/6`.
- `win_bar_met=false`.

| Prompt block | Order | Paired q4/fallback |
|---:|:---:|---:|
| 1 | ABBA | 1.0707179314046027 |
| 2 | BAAB | 0.9604869797039246 |
| 3 | ABBA | 0.9605524279153098 |
| 4 | BAAB | 0.9961288505574504 |
| 5 | ABBA | 1.010279182149521 |
| 6 | BAAB | 1.027948079500594 |

Harness-reported prompt summary: candidate/fallback `1.0032040163534857`,
regression fraction `0.0`, and `prompt_guardrail_met=true`.

## Recipe outcomes and variant verdict

- `decode-m1-gemv-vs-e2e-hbm=HELD`: the `1.17-1.75x` isolated exact-shape
  results did not establish an e2e win. The full board, not the local GEMV
  measurements, correctly decided qualification.
- `weight-only-w8-scoped-by-m-metal=HELD`: the B=1 Metal weight-bandwidth
  mechanism applies, while the M1 Pro/MLX/W8 absolute results did not transfer
  into this Q4_K metric.
- Existing external `q4` profile verdict: **STOP** -- correct at `100.000%`
  top-1, but only `1.0267093228428914x` with `3/6` positive decode blocks.
  The candidate remains preserved at pinned llama.cpp commit `dafeb464e`; its
  native fallback remains reachable by the frozen kill switch.

No new variant was implemented because the contract permitted zero source
edits and zero new implementations. Reopen only after a newly pinned revision
provides a distinct measured mechanism and a newly authorized board; variance
in this run is not permission to discard samples or retry the same candidate.

## Source and vendor boundary

The final target smoke passed. Both OMoE and llama.cpp had empty tracked and
staged diffs; the llama.cpp checkout also had an empty porcelain status. The
worker commit is empty, and `RESULT.md` plus the raw JSON remain ignored and
uncommitted for orchestrator archive.

`docs/library-source-fusion.md` and `scripts/probe_vendor_env.py` were
consulted. Per owner clarification, this macOS task uses `ANE_SHELL_SETUP=true`
and the frozen host `python3`; CUDA/conda vendor probing is inapplicable. No
package was installed, upgraded, or modified, and no `vendor/` or stock
site-packages path was touched.

TASK-DONE q35-m2-q4-exact-projections
