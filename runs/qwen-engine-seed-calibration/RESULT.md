---
slug: qwen-engine-seed-calibration
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_before: 215.42698577944242
metric_after: 214.55470570460733
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
fp8_baseline_attr:
recipe_outcomes: feedback-rollout-gate-length-must-match-production=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: qwen-engine-seed-calibration
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Unchanged accepted seed passes its single complete worker calibration and control; bounded consumer observation does not establish removable selected-schedule headroom.
direction_evidence: RESULT.md,runs/qwen-engine-seed-calibration/evidence/calibration-measurement.json,runs/qwen-engine-seed-calibration/evidence/complete-output-audit.json,runs/qwen-engine-seed-calibration/evidence/diagnostic-summary.json
direction_reopen_trigger: A separately registered changed-source calibration condition or distinct causal diagnostic; never redraw this unchanged source to obtain a favorable outcome.
summary: Read-only worker calibration passed all40 arms and1920 answer joins with unchanged source; archive-only STOP and no speedup claim.
---

The bounded measurement task completed at exact dispatch HEAD
`d77067686dc74e8a7481c1455f15aabdab9e5021`. There are zero source changes and
zero commits. The worker result is STOP/archive-only, as required for successful
measurement. Independent supervisor full40 confirmation remains a separate
requirement before phase0.2 closure or source nomination. This report does not
claim that confirmation, an engine speedup, or campaign completion.

## Contract, environment and preservation

The compiled v2 contract has no legacy warnings. Its exact registered absolute
controller commands were used once each, in order, with `--mode=calibrate` and
then `--mode=calibrate --negative-control`. Both use the common Metal lock through
`orchestrate/lock_run.py`; the semantic collector and each diagnostic own their
own non-nested lock. No CUDA vendor probe, installation, download, package edit,
runtime candidate, oracle change, recipe edit, or other GPU selection occurred.

The environment is the pinned `enginetailor-mac-venv`, MLX0.31.2, MLX-LM0.31.3,
macOS27.0.1/build26A434, SDK15.4, PYTHONNOUSERSITE=1 and the specified local
Qwen3-0.6B c1899de checkpoint. PYTHONSAFEPATH=1 was used for absolute controller
scripts. The frozen original request records macOS27.0; the stage's BOOTSTRAP
explicitly adopts27.0.1. Original answers were preserved, not regenerated.

Before model work, the worker independently checked all11 BOOTSTRAP runtime
bindings, all7 frozen artifacts, all7 checkpoint files, installed versions,
20,527 package files against RECORD, OS/build, suite and complete prompt-token,
template, generation-setting and EOS equality. Every check passed. The same
runtime, frozen, checkpoint, package and producer bytes were rechecked afterward.
See `evidence/preflight.json`, `evidence/package-files.json`, and
`evidence/final-preservation-audit.json` under this task's run directory.

The original corpus remains source-bound to
`df22b0b8cf10bd820643a0b5325a33b53b99b32b`:

- original.json SHA256 `2965375d2082ef7727b677ab1cfe7a35e45c2d9ed6a3b2f4d0038ede9a179144`
- suite SHA256 `502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a`
- frozen inputs SHA256 `92442b1598e3a6974da9c79b96d111a6cb5124138e9c2ba1c9bcec54ceff261b`
- checkpoint manifest SHA256 `1db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f`

The benchmark canonical inputs digest is separately
`f8880fb6240859848da46d6c877480795fe18ce1c07e273a04abb9e5288f64dd`, including
the trusted category/language augmentation. Exact prompt IDs and protocol match
the frozen semantic inputs; the two serialization hashes are not interchangeable.

Trusted producer hashes before and after collection match:

| Producer | SHA256 |
|---|---|
| gate_realqa.py | `84427409118efcb4c479513a7d40b3e7fecc92f2de03ca526aea027cea31c6c6` |
| bench_realqa.py | `0bdc5fd84557341670deacdf7532d9da145fddf6d763963230f10b5758370be3` |
| gate_semantic_realqa.py | `b667f01dffec1d089149b4cb9769ca4924b1f99ec5e86b49813d7b64392d870e` |
| gate_m4.py | `b00a5212e8ef3b3af1346100d8bce1df0c1fcf0f50dab00ad36d8353c0a56542` |
| semantic_compare.py | `1a59c6a3b930472f2772a9624fb5ac30f0063cc882483bb8ab9ce0c611f76497` |
| lock_run.py | `501f3426acc408d7b222e28eb86c2111415301d60e423bbd8b504b0b98cf3246` |

## Hypotheses and registered evidence

The falsifiable calibration claim was that accepted async-prefix source would
pass one same-source full40 A/A set: ten counterbalanced ABBA/BAAB quartets,
df9 Student-t interval containing1, every case median ratio<=1.03 and available
aggregate TTFT/TPOT ratios<=1.03. All samples were retained. No redraw, trimming,
pooling, mode change, threshold change, optional stopping or favorable subset
was used. The earlier df22 calibration and84ab qualify draws were untouched.

The second question was whether the bounded existing observer identifies a
complete consumer with credible removable work. It measured consumer walls but
did not establish selected-schedule physical headroom or nominate source code.

The exact benchmark ran from15:55:46 to16:09:21 UTC, 815 seconds including quality,
process startup, all40 arms, cleanup and semantic joins. It exited0 and printed
`GATE PASS`. Evidence is `evidence/calibration.log`, its extracted
`evidence/calibration-measurement.json`, and
`realqa/calibrate-1791561385869825000-85322/` with all raw arms and sealed receipt.
Receipt SHA256 is `97d9acfdfb37608501b48929b038b01234481db1341c5d4240bdc679d23bcd8b`.

| Registered quantity | Result |
|---|---:|
| A-label complete-answer latency | 215.42698577944242 ms |
| B-label complete-answer latency | 214.55470570460733 ms |
| B/A geometric ratio | 0.9959509247568078 |
| df9 lower/upper one-sided95% ratio bounds | 0.981046938602555 / 1.0110813310695115 |
| Worst case median ratio, platform-en | 1.0244322919211006 |
| Aggregate TTFT ratio | 1.002868334257269 |
| Aggregate TPOT ratio | 1.0011305742017025 |
| Calibration / case / aggregate guards | PASS / PASS / PASS |

Both labels execute the identical source. These before/after numbers are sampling
variation, not an optimization gain. All ten quartet ratios, all16 case ratios,
all raw timings and the confidence calculation remain in the summary.

Both Session and selected-stream numerical paths pass220/222 overall,
108/109 Chinese and112/113 English, each above98%. The exact negative control ran
once from16:09:38 to16:10:01 UTC, exited0 and printed `CONTROL PASS`. Both corrupt
paths scored0/222, Chinese0/109 and English0/113. See `evidence/control.log`
and `evidence/control-measurement.json`.

CPU smoke passed before model work, before the draw, after diagnostic-script
preparation and after collection. The source/oracle guard passed before and
after. Final logs are `evidence/smoke-final.log` and `evidence/guard-final.log`.

## Complete answer review, resources and cleanup

The trusted semantic collector used `--runtime mlx-m4`, both variants fusion,
the exact df22 baseline and the existing frozen reference. Codex /root read
all16 complete bilingual pairs and recorded per-case reasons and complete
excerpts in `semantic/review.json`. All16 are identical in text, tokens and EOS.
The trusted `--check-review` printed `SEMANTIC REVIEW ACCEPTED`.

This is answer preservation, not factual correctness. Unchanged original errors
include the Chinese house answer's Ministry of Magic, incorrect station/platform
answers, both wrong Voldemort names, both false Slytherin-premise affirmations,
the Chinese Ron context contradiction and the English breakfast answer's
unsupported claim and omissions. Correct school, retrieval and remaining
reasoning/unknown answers are also fully preserved. There are no changed-answer
excerpts, new refusals, unreadable text or newly damaging truncations.

The trusted gate joined all1,920 primary occurrences to those reviewed full
answers. The worker independently audited640 warm HTTP,640 measured HTTP and640
native outputs for exact tokens, raw text, visible text where present, prompt
IDs and finish reasons. All43 sealed receipt artifacts rehash correctly.
Another33 diagnostic outputs,16 plain plus16 observed plus one consumer answer,
join the same reviewed corpus. No new payload was encountered.
`evidence/complete-output-audit.json` retains the per-occurrence joins.

The maximum measured benchmark allocator peak is1,351,636,200 bytes; the quality
peak is1,798,520,964 bytes. The control and diagnostic peaks are also below
17,179,869,184 bytes. Host swap observations changed during24 arms and are retained
without excluding samples. These counters describe the whole host, not causal
process attribution. No quiet-window veto was invented.

All40 service lifecycle records reach runner_close_done and reaped with exit0.
Both diagnostics exited0. Their retained live tensors at runner.close are
diagnostic-owned and were released when the processes exited. No model service
remains and the common Metal lock is free, proven by
`evidence/final-process-audit.json`. The broad process search in
`final-preservation-audit.json` matched its own shell's source text; that false
observation is preserved, and the executable-qualified follow-up resolves it.
All other preservation checks in that audit pass.

## Bounded consumer observation and its limits

The authorized archived scripts were reused. Only native_diagnostic.py's TREE
literal changed; its output path follows the task evidence directory. The other
two scripts are byte-identical copies. `compare_complete_head.py` invokes
consumer_diagnostic_v2.py once; the consumer was not run separately. Source hashes
and the one-line diff are in `evidence/diagnostic-script-bindings.json`.

Native observation took20.252 seconds and the complete-head wrapper3.821 seconds,
16:10:31–16:10:55 UTC, far below the ten-minute cap. Each subprocess had a280-second
timeout and the combined budget was bounded below580 seconds. Full outputs,
state comparisons and all raw13-iteration consumer samples remain in evidence.

The observed complete consumer is ordered final RMSNorm on BF16[1,1,1024],
FP32 norm weights, tied BF16 head[151936,1024], full BF16 logits[1,1,151936], then
argmax. The captured state is the first real question's final prompt token.

| Supplemental isolated consumer | Median completion wall |
|---|---:|
| Selected final compiled norm | 0.201167 ms |
| Native tied head | 3.490688 ms |
| Norm plus native head | 3.496792 ms |
| Complete norm/head/logits/argmax | 3.651896 ms |
| Same-expression complete compiler baseline | 3.805333 ms |
| Prefix rounded residual plus ordered norm, dual output | 0.211750 ms |
| Same-order compiler residual consumer | 0.190146 ms |
| Prefix gate/up projections | 0.398521 / 0.393667 ms |

Full head logits and argmax agree bitwise. The residual compiler consumer also
agrees bitwise. Neither isolated comparison is a registered end-to-end source
trial or a measured recoverable wall share.

The instrumented native run exposes211 consumed top1 steps. Their summed API
walls are3128.408 ms in eval,583.549 ms in model construction,12.428 ms in explicit
synchronize and0.617 ms in scalar readback. The16 prefix observations add442.373 ms
of model construction,441.949 ms of cache eval and18.186 ms of allocator clearing.
These are instrumented API walls, not physical GPU kernels or additive removable
time. Preparation with the Python observer took6471.588 ms, including546.048 ms
reported loading; compilation/parity checks and instrumentation are confounded
in the remainder. First-use versus steady-state costs are not causally isolated.

The observer's plain/observed totals are3771.320/4654.008 ms, with every case's
observed/plain ratio above1, ranging1.022–1.607. Plain always preceded observed,
so order and warming remain confounds. More importantly, these archived scripts
construct MlxSession directly, bypassing the accepted LazyPrefillSession async
prefix. Thus they refresh consumer/state observations on the current runtime
bytes but do not measure the accepted prefix schedule's removable wall share.
Bias on that selected schedule remains unknown.

All896 full-capacity KV key/value comparisons pass bitwise across28 layers and16
questions; offsets equal consumed token counts. There are448 initial layer-cache
allocations, no capacity growth and no cross-request KV reuse. Session creation
totals1.151 ms. Actual copy traffic and allocator work inside MLX remain unknown.

Current graph scopes remain distinct:

- Local ordered RMSNorm and RoPE expressions use MLX compilation and retain their
  precision-preserving cached FP32 weights/position tables.
- Eligible M1 decoder blocks compile the full pure block with explicit hidden,
  KV, index and weight inputs. Python publishes KV and offsets; prefix shapes
  and unsupported state use the fallback. Source inspection establishes this
  selection; Python trace counts are not physical dispatch counts.
- Full decode-step compilation is not enabled. Embedding, final norm/head,
  top1 feedback and host state publication remain outside a single whole-step
  compiled boundary. The async-prefix schedule is enabled, but is not proof of
  full-step compilation or physical overlap.

Physical GPU busy/idle time, kernel ranking, cache/copy traffic, bandwidth roof,
occupancy, instruction counts, selected-schedule instrumentation bias and a
causal recoverable latency share remain unmeasured. Full-step, block geometry,
host feedback, state ownership, local seams, pointwise and attention directions
remain unresolved. Stage01 exclusions remain in force: single-pass/fully-lazy
prefill, KV128/64, fresh-prefix block compilation, exact-key preparation cache,
TM8/BM4 head screens and unchanged full-step confirmation are not retried.

## Memory, disposition and handoff

Read recipes/INDEX.md, the two declared recipes, EXPERIENCE.md, stage02
OBJECTIVE/PLAN/coverage/BOOTSTRAP and the stage01 report. Both recipe outcomes
are HELD as method discipline. The rollout-length recipe required retaining the
complete fixed questions and natural EOS trajectories; its Oasis-specific
numerical mechanism is not claimed to transfer here. The ceiling-expiry recipe
prevented importing df22 headroom or treating API walls as a current physical
ceiling after async-prefix source changed. No new generalizable runtime mechanism
was demonstrated, so no recipe was drafted.

No worker-owned code exists to commit. Existing runtime variants and their
VERDICT documentation are untouched. RESULT.md and every runs/** artifact stay
uncommitted for supported archival. The worker uses the earlier contract handoff
bound16:50:47 UTC, before dispatch deadline16:52:17 UTC, with the final ten-minute
reserve intact. Gate/control collection cost838 seconds; diagnostic model work
cost24.073 seconds. Setup, review, preservation checks and reporting also count
against the worker clock, which began at15:52:23 UTC.

The report is ready for supported worker_handoff and at least one supervisor
poll. Independent full40 results must be assessed separately and must not be
pooled with this worker draw. A failure there requires preserving it and a
distinct registered causal diagnostic, not an unchanged redraw. Even if that
draw passes, the selected-schedule consumer attribution gap above remains
explicit before any source nomination.

TASK-DONE qwen-engine-seed-calibration
