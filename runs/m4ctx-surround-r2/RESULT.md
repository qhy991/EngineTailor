---
slug: m4ctx-surround-r2
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
execution_inconclusive: true
execution_cleanup_complete: true
regressions: not assessed; no source change
metric_name: suite_tpot_ms
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_outcomes: qk-norm-rope-fusion-under-graph=NOT_APPLICABLE;kv-write-fusion-combined-buffer=NOT_APPLICABLE;rope-kvstore-standalone-c-abi=NOT_APPLICABLE;cross-backend-norm-rope-cast-parity=NOT_APPLICABLE
direction_id: m4ctx-surround-fusion
direction_outcome: BLOCKED
direction_reason_code: DEPENDENCY_UNAVAILABLE
direction_reason: The documented MLX native extension route requires nanobind, whose import fails in the immutable worker environment; the prescribed composed candidate remains unimplemented.
direction_evidence: RESULT.md,runs/m4ctx-surround-r2/kv-api/canary.json,runs/m4ctx-surround-r2/native-api/inspection.json
direction_reopen_trigger: Manager prepares and re-freezes a compatible native-extension environment and authorizes a separately bounded continuation; the worker cannot install the missing dependency or extend the original deadline.
summary: Archive-only implementation-blocked STOP at unchanged verified base; no composed candidate, registered performance result, gate, or semantic acceptance.
---

# Native extension prerequisite blocks the prescribed composition

The branch remains `task/m4ctx-surround-r2` at dispatch base `8f14a13ca9485c6b8e510d1da2c353a6000d2661`. No tracked source, test, recipe, oracle, evaluator, environment, or contract changed. No worker commit was manufactured. This report and all evidence remain uncommitted for the supervisor.

This turn performed one bounded prerequisite inspection. It did not implement or measure the composed Q/K fusion, direct KV store, and per-request pre-sizing candidate. The explicit worker rule says a missing import requires STOP and manager repair of the frozen environment. The native extension binding dependency is missing, so execution stops here. This does not establish that the optimization is impossible or that its performance mechanism is falsified.

## Fixed authority and verified parent

`.task-contract.json` was read before `TASK.md`. It is v2 with no legacy warnings or unresolved fields. The target remains Qwen3-0.6B BF16 revision `c1899de289a04d12100db370d81485cdf75e47ca`, one Apple M4, fresh batch-one requests with 1024, 4096, and 16384 prompt tokens and 128 greedy output tokens. The metric is lower `suite_tpot_ms`, with ten valid paired blocks and the exact acceptance rule unchanged. The original absolute deadline remains `2026-10-25T20:10:14Z`.

The latest trusted campaign state reported the campaign and task running. The caller-owned closure marker was absent and was not created or modified. `native-api/inspection.json` validates the green independent `m4ctx-prefill-r1` receipt hash and its merge record. All three allowed source files at dispatch base equal the independently measured parent's files at `84639e756b989baf6359f3ca58fddd10e68439c6`. This binds the integrated base to verified evidence rather than assuming HEAD is best.

Own-execution `orchestrate.campaign.hmz_executor.submission_preflight` returned `not_configured`. No `trusted-judge.json` exists, so there is no configured external evaluator `best` action. The independent campaign receipt and merge chain supply the verified parent. Own target preflight passed using the immutable user-specified venv:

`python -m orchestrate.reproduce_campaign check /Users/haiyan-mini/Agent4Kernel/et-qwen3-m4-ctx-24h/EngineTailor/targets/qwen3-06b-m4-bf16-ctx/optimization-v2.json --offline`

## Bounded evidence and hypothesis

The prior turn's zero-model public-API canary is preserved under `kv-api/`. At each of the three cache capacities, a patch-only custom output lost every populated prefix element while correctly writing the new row. Direct input assignment failed compilation because the generated input is const. Those observations rule out that tested interface for a safe direct store. They do not rule out a native primitive with correct ownership and lazy dependencies. The prior canary was not repeated.

This turn checked the hypothesis that the installed stack supports the documented native-extension route needed to express that ownership safely. Installed `mlx/include/mlx/array.h` exposes `is_donatable` and `copy_shared_buffer`. The intake-pinned upstream [extension build](https://github.com/ml-explore/mlx/blob/68cf2fddd8de5edd8ab3d926391772b2e2cedad8/examples/extensions/CMakeLists.txt) requires nanobind, and its [Python bindings](https://github.com/ml-explore/mlx/blob/68cf2fddd8de5edd8ab3d926391772b2e2cedad8/examples/extensions/bindings.cpp) use nanobind. Exact fetched files, source URLs, and hashes are retained under `native-api/`.

The reproducible zero-model inspection command was:

`python runs/m4ctx-surround-r2/native-api/inspect_native.py`

It observed `ModuleNotFoundError: No module named 'nanobind'`, no nanobind headers under the pinned venv's site-packages, and an available `/opt/homebrew/bin/cmake`. No native extension was compiled. No unsafe const cast, private Python-object layout, dependency download, stock-package mutation, or alternate device was used. The missing dependency blocks this documented route in this environment. Other routes have not been proved impossible.

## Performance and correctness are unassessed

The profiling skill, task recipes, relevant index and EXPERIENCE entries, prior handoff, and r1 report were read. No CUDA vendor probe, Nsight tool, new model profile, model request, screen, registered bench, gate, control, or semantic collection ran in this turn. The prior r1 Q/K-only draw remains spent and was not redrawn. Its barriered wall-role attribution is historical scheduling evidence, not GPU kernel timing or a measured recoverable share for the unbuilt composition.

Before -> after suite TPOT and TTFT are **not measured** for r2. Exactness counts, per-tier peak model memory, MLX ratios, valid blocks, twin usability, token equality, and numerical/semantic acceptance are **not collected**. There is no BENCH verdict to quote. All r2 acceptance draws remain unused. A Q/K-only or pre-sizing-only candidate was not substituted for the prescribed composition.

CPU smoke passed before work and after the diagnostic script. The latter full output is `native-api/smoke.txt`. These checks establish structure only. They do not qualify a target or imply `GATE PASS`.

## Recipe consultation and disposition

All four declared recipes are `NOT_APPLICABLE` to an acceptance transfer in this unimplemented candidate. No recipe is reported falsified:

- `qk-norm-rope-fusion-under-graph`: launch reduction still needs paired end-to-end evidence. The existing rejected Q/K-only draw was reused as history.
- `kv-write-fusion-combined-buffer`: its packed producer and compatible consumer are preconditions, not evidence of an MLX mutable-output API. No combined cache was built.
- `rope-kvstore-standalone-c-abi`: a byte-exact store needs a valid native buffer boundary. The tested Python custom-output interface does not provide it; the documented extension route lacks its binding dependency.
- `cross-backend-norm-rope-cast-parity`: any future composition must preserve the frozen BF16 arithmetic and table order. This turn changed no arithmetic and collected no new parity transfer.

The evidence-bound note under `native-api/recipes/` records an environment preparation lesson only. It is neither an accepted runtime recipe nor a claim about hardware limits. The Prove It Works principle changed the decision from assuming native support to checking the actual import, installed headers, verified source blobs, and receipt binding.

## Terminal handoff

Disposition is STOP, direction BLOCKED, archive only. Manager repair and environment re-freezing are required before a separately authorized bounded continuation. The original deadline, frozen correctness corpus, untouched acceptance protocol, and spent r1 evidence remain authoritative. This report does not authorize a retry or extension and makes no next-candidate recommendation.

No model, server, background agent, inner campaign loop, or resident device allocation was started. All foreground diagnostic/preflight/smoke commands exited. Source inputs remain clean. GitHub tracking retains the previously observed stable metadata blocker `github-tracking-unavailable`, HTTP 403; this is separate from the native dependency block. No credentials or environment-file contents were printed or saved. The user single-turn worker contract supersedes pstack delegation and PR steps. Independent verification and archival remain supervisor responsibilities.

TASK-DONE m4ctx-surround-r2
