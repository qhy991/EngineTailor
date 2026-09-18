---
slug: q35-m2-swiglu-f32-float4
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: balanced_swiglu_candidate_over_fallback_tg128_ratio
metric_before: 1.0
metric_after: 0.9995234378235369
metric_direction: higher
sla_target: 1.05
metric_level: L3
cell: 17
gate_stage1: 63/63 (100.000%)
gate_module: omoe.gate_llamacpp_metal
precision: q4_k_m
fp8_baseline_attr:
recipe_outcomes: swiglu-activation-standalone-c-abi=HELD
direction_id: q35-m2-swiglu-f32-float4
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The faithful swiglu profile preserved correctness and prompt throughput but produced a 0.9995234378235369 paired tg128 ratio with only 3 of 6 positive blocks.
direction_evidence: RESULT.md
direction_reopen_trigger: Reopen only for a newly pinned source or build revision with a distinct measured mechanism that increases stable same-binary decode headroom; do not retry this frozen board automatically.
summary: Faithful SwiGLU correctness and prompt guardrail passed, but the balanced decode board missed both frozen performance thresholds.
---

# Q35 M2 F32 SwiGLU float4 qualification

## Verdict

**STOP.** The frozen `swiglu` profile is correct, but it did not qualify as a
stable performance win. The authoritative board reported a median paired
tg128 ratio of `0.9995234378235369` against the `1.05` SLA and only `3/6`
directionally positive blocks against the required `5/6`. The prompt ratio
passed at `0.9738622156040357` against the `0.97` floor.

No samples were removed, no schedule or cooldown was changed, and no command
was retried.

## Decision protocol

1. **MEMORY.** Consulted `recipes/INDEX.md`, `EXPERIENCE.md`, the prior
   `q35-m2-q4-exact-projections` archive, and
   `swiglu-activation-standalone-c-abi`.
2. **EVIDENCE.** The registered exact-shape seed measured the single-row F32
   SwiGLU width-6144 primitive at `5.72 us` for `kernel_swiglu_f32_4` versus
   `6.69 us` for the native scalar-width `kernel_swiglu_f32` fallback
   (`1.17x`). That fixed-shape, vectorized activation boundary was the sole
   named source of headroom. It was not acceptance evidence. The task and
   owner clarification prohibited extra profiling; the full Metal board below
   tested whether the local headroom composed end to end.
3. **HYPOTHESIS.** Enabling only the single-row F32 SwiGLU `float4` path at
   width 6144, while forcing all strict Q4_K projections to native fallback,
   would preserve the same-quant oracle and yield at least `1.05x` balanced
   tg128 throughput, at least `5/6` positive decode blocks, and at least
   `0.97x` pp128 throughput.
4. **TRY.** Measured the already pinned `swiglu` profile against its
   same-binary `GGML_METAL_SWIGLU_F32_4_DISABLE=1` fallback. This read-only
   task added no implementation or source change.
5. **JUDGE.** Correctness and prompt throughput held, but the decode claim was
   falsified by the configured L3 board. The direction is `TESTED_STOP`.

## Provenance and environment

- OMoE measured source: `94aaac6c6a40bc345186f2a26bfd41f1a3ae6d0e`.
- Worker handoff commit: `77cd070212400860d0c29880ea2ae5a856dcbabf`
  (empty commit; zero file-content changes).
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
  Apple M2, 16 GB unified memory. Initial and final state were AC power,
  battery 100%, with no recorded thermal or performance warning.
- Frozen environment: `ANE_SHELL_SETUP=true`, host
  `$HOME/homebrew/bin/python3` (Python `3.14.6`),
  `ANE_LLAMA_DIR=$HOME/Documents/Codex/2026-08-11/gei-w/work/llama-qwen35-m2`,
  `ANE_LLAMA_BUILD_DIR=$HOME/Documents/Codex/2026-08-11/gei-w/work/llama-qwen35-m2/build-m2-opt`,
  `ANE_MODEL_DIR=$HOME/Documents/Codex/2026-08-11/gei-w/work/models/Qwen_Qwen3.5-2B-Q4_K_M.gguf`,
  `ANE_LLAMACPP_PROFILE=swiglu`, and `TMPDIR=/tmp/ane-qwen35-m2`.
  Dispatch metadata retained `CUDA_VISIBLE_DEVICES=0`; no CUDA API or probe
  was used for this Metal task.
- Campaign state recorded `max_parallel_workers=1`; no concurrent Metal
  benchmark or gate process was present before the board.

The task contract was v2 with no warnings or unresolved legacy ambiguity:
`change_class=measurement`, `integration_policy=archive_only`,
`source_change_paths=[]`, profile `swiglu`, and six repeats.

## Correctness and control

- Pre-board custom smoke: `SMOKE PASS`, profile `swiglu`, head `dafeb464e`.
- Faithful gate: `GATE PASS`, teacher-forced top-1 `100.000%`, Paris `PASS`,
  fixed output `EXACT` (`Paris.\nA. True\nB`), operator tests `PASS`.
- Negative control: `CONTROL PASS`; all `63` corrupted candidate rows were
  convicted at `0.000%` top-1.
- Post-board custom smoke: `SMOKE PASS`, profile `swiglu`, head `dafeb464e`.

## Full balanced board

Retained authority: `evidence/q35-m2-swiglu-balanced-board.json`  
SHA-256: `44871ea726573622b92b824c0a4db4bcfcee44f0ce0da7b968370a4d2f4cf04e`

Structural validation passed for schema `omoe.llamacpp-metal-board.v1`, profile
`swiglu`, `quick=false`, schedule
`ABBA,BAAB,ABBA,BAAB,ABBA,BAAB`, six decode blocks, six prompt blocks,
`24` raw decode samples, `24` raw prompt samples, `48` thermal snapshots,
`5.0` second arm cooldown, `20.0` second block cooldown, and pinned provenance.
Every thermal snapshot returned successfully and reported no recorded thermal
or performance warning.

The following values are copied from the retained JSON without recomputation:

| Decode block | Order | Fallback median tok/s | SwiGLU median tok/s | Paired SwiGLU/fallback |
|---:|:---:|---:|---:|---:|
| 1 | ABBA | 35.702933 | 35.7339465 | 1.0008686541242984 |
| 2 | BAAB | 9.211057499999999 | 6.6588335 | 0.722917374036586 |
| 3 | ABBA | 11.2368885 | 10.982008 | 0.9773175198810597 |
| 4 | BAAB | 9.7383185 | 10.365822999999999 | 1.0644366375981642 |
| 5 | ABBA | 11.043329499999999 | 11.023211 | 0.9981782215227755 |
| 6 | BAAB | 12.048221 | 12.9662955 | 1.0762000049633884 |

Harness-reported decode summary:

- Median fallback arm throughput: `11.043329499999999 tok/s`.
- Median SwiGLU arm throughput: `11.026368999999999 tok/s`.
- Median paired ratio: `0.9995234378235369`
  (gain fraction `-0.0004765621764630801`).
- Directionally positive blocks: `3/6`.
- `win_bar_met=false`.

| Prompt block | Order | Paired SwiGLU/fallback |
|---:|:---:|---:|
| 1 | ABBA | 1.0196675182537087 |
| 2 | BAAB | 0.9377378467229994 |
| 3 | ABBA | 0.9890544849363778 |
| 4 | BAAB | 0.9693754087909111 |
| 5 | ABBA | 0.9783490224171604 |
| 6 | BAAB | 0.9545229555619638 |

Harness-reported prompt summary: candidate/fallback `0.9738622156040357`,
regression fraction `0.02613778439596426`, and
`prompt_guardrail_met=true`.

## Recipe outcome and variant verdict

- `swiglu-activation-standalone-c-abi=HELD` only for the transferable
  fixed-shape decode reachability, vectorized-memory, and end-to-end guardrail
  mechanism. Its CUDA C-ABI implementation and absolute B200 latency do not
  transfer to llama.cpp/Metal and were not used as performance evidence.
- Existing external `swiglu` profile verdict: **STOP** -- correct at
  `100.000%` top-1 and prompt-safe at `0.9738622156040357x`, but only
  `0.9995234378235369x` with `3/6` positive decode blocks. The pinned candidate
  remains preserved at llama.cpp commit `dafeb464e`; its native fallback
  remains reachable through `GGML_METAL_SWIGLU_F32_4_DISABLE=1`.

No new variant was implemented because the contract permitted zero source
edits and zero new implementations. Reopen only after a newly pinned revision
provides a distinct measured mechanism and a newly authorized board; variance
in this run is not permission to discard samples or retry the same candidate.

## Source and vendor boundary

The final target smoke passed. Both OMoE and llama.cpp had empty tracked and
staged diffs; llama.cpp also had an empty porcelain status. The worker commit
is empty, and `RESULT.md` plus the raw JSON remain ignored and uncommitted for
orchestrator archive.

`docs/library-source-fusion.md`, `scripts/probe_vendor_env.py`, and the
`omoe-profiling` decision tree were consulted. Per owner clarification, this
frozen macOS task uses `ANE_SHELL_SETUP=true` and host `python3`; conda, CUDA
vendor probing, generic OMoE smoke, profiling, source edits, and package
installation were inapplicable and were not run.

TASK-DONE q35-m2-swiglu-f32-float4
