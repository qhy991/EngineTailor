---
slug: clef-mlx-mlp-compile-v2
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none in restored stock runtime; isolated timing gains inconsistent
metric_name: screen6_geomean_request_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L1
cell: clef-flash9b-m1pro-text-b1-4k
gate_module: enginetailor.models.clef_flash.explore_gate
precision: mlx_affine_q4_g64
recipe_outcomes: compile-fusion-of-parity-mandated-seams=DID_NOT_HOLD;torch-compile-fusion-reopens-graph-replay-stop=NOT_APPLICABLE
direction_id: clef-compile-boundaries
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete stock MLP compilation was exact but failed the prospective isolated filter at layer31 T1873; larger compiler scopes remain untested.
direction_evidence: RESULT.md,runs/clef-mlx-mlp-compile-v2/PLAN.md,runs/clef-mlx-mlp-compile-v2/filter-summary.json,runs/clef-mlx-mlp-compile-v2/filter-samples.jsonl,runs/clef-mlx-mlp-compile-v2/completion-evidence.json
direction_reopen_trigger: A changed compiler or consumer boundary with measured recoverable overhead and a new bounded contract; no redraw of this source.
summary: STOP at the isolated MLP filter; all36 comparisons exact, inconsistent completed-work gains, zero complete-model requests, stock runtime restored.
---

The fixed complete-MLP hypothesis did not establish a consistent useful gain in its isolated filter. TASK.md explicitly permits STOP with gate N/A at this stage. The registered L1 end-to-end metric has no before or after measurement. No GATE PASS, ENABLE, source qualification, or full-suite quality claim is made.

Final worker commit is `01826054ee349cdf14cb486da528338b866b6b72`. Its only changed path is `enginetailor/models/clef_flash/engine.py`, where a VERDICT docstring records the rejection. Executable AST matches dispatch base `a12463d0fb7a303a72cf5329095e8eab570a7488`. The rejected runtime remains only in the uncommitted evidence as `tested-engine.py` and `candidate.patch`, with tested engine SHA256 `bab4698ade9631e5cb1d336747b69c26639b8c8751c85289090f3907bd8e4b13`. No failed implementation remains selectable.

The target was the pinned Clef-Flash 9B affine Q4/group64 backbone and BF16 head on Apple M1 Pro, 16 GiB. The model environment was `/Users/haiyan/Documents/Infinity/Agent4Kernel/clef-flash-env`; weights were `/Users/haiyan/Documents/Infinity/Agent4Kernel/models/clef-flash-4bit-b5adbe2`. Installed packages and all consumed weight files passed the unchanged environment and stock-loader checks. No package, checkpoint, input, reference, gate, loader, request meter, or cache limit changed. The inherited dispatch lease stayed `CUDA_VISIBLE_DEVICES=0`.

Memory and evidence preceded the hypothesis. The earlier dense-MLP and 1 GiB cache trials were archived FAIL and were excluded. The pinned bootstrap profile measured complete-MLP diagnostic totals 2220.355957, 9722.896874000002, and 18506.994458 ms at 405, 1873, and 3514 tokens across 32 layers. GDN and full attention were the other large consumers. These intervention totals rank consumers; they are not additive GPU shares or measured recoverable host overhead. The canonical `bootstrap/COMPILE-BOUNDARY-REVIEW.md` matched its TASK SHA256. The admitted `mlx-core` and `mlx-vlm` entries in the focused intake define the reuse scope.

The tested code created 32 persistent `mx.compile(original.__call__, shapeless=True)` callables during model construction. Each complete-MLP wrapper retained the exact original gate/up/down module objects, packed arrays, operation order, and existing compiled SwiGLU. The compiled callable received each hidden array explicitly. The parameter tree retained all 1260 names and array identities. The observed callable type was `mlx.gc_func`; the selected wrapper was `engine._compile_mlps.<locals>.CompiledMLP`. Only layers 0 and 31 were invoked by the filter. The full model forward and joint head were never invoked. There was no global class patch, dense-weight materialization, per-request wrapper construction, or new kernel.

The prospective filter is recorded in `PLAN.md`; `filter.py` is its reproducible script. Each layer and length used one separate first-use pair, then five fixed alternating BA/AB pairs. Every pair received different seeded synthetic BF16 input with shape `[1,T,4096]`. Both arms evaluated their complete output and synchronized the default stream before timing ended. The following numbers are isolated consumer milliseconds, not `screen6_geomean_request_ms`.

| Layer | Tokens | Stock median ms | Compiled median ms | Median paired gain | Positive pairs |
|---|---|---|---|---|---|
| 0 | 405 | 58.746875 | 58.641125 | 1.041146324% | 4/5 |
| 0 | 1873 | 261.060375 | 258.971708 | 0.206173900% | 4/5 |
| 0 | 3514 | 487.958041 | 485.486583 | 0.528433961% | 3/5 |
| 31 | 405 | 58.499625 | 59.363708 | 0.949747974% | 3/5 |
| 31 | 1873 | 260.036208 | 260.646084 | -0.081072452% | 2/5 |
| 31 | 3514 | 494.877042 | 479.926084 | 3.140898179% | 4/5 |

The geometric aggregate reduction of the six arm medians was `0.004752716025379855`, or 0.4752716025379855%. Layer31 at 1873 tokens had median paired gain `-0.0008107245175843492`, which failed the prospective positive-per-case filter. All six conditions contained at least one negative pair. Timing ranges overlap; this is an inconclusive small aggregate effect, not a stable speedup. The TASK's frozen end-to-end noise threshold `0.04074596377288886` was unchanged and was not applied to these different microbenchmark measurements.

All 36 output pairs were finite and bit-exact, with max and mean absolute error zero. All same-shape changed-value checks changed their output hash. The run made 72 isolated MLP invocations and zero complete-model requests. Post-release active memory stayed exactly 6194253304 bytes in every sample. Peak active memory was 6453333496 bytes and maximum cache memory was 759462156 bytes. No memory exception occurred. This covers the bounded two-layer sequence, not sustained full-model memory behavior.

The first compiled calls at T405 had host construction times 0.17175 ms for layer0 and 0.24625 ms for layer31. Their completed times were 58.769458 and 58.6515 ms. These include tracing and execution after the stock arm; they do not isolate pure compilation cost or prove cold-start improvement. First-use records for every length remain in the summary. Across steady samples, host call medians were 0.0412915 ms stock and 0.0255625 ms compiled, against completed times of roughly 58 to 499 ms. Source and those timings support limited construction overhead here. No GPU pipeline census was collected, so this run does not identify a fused QMM kernel or attribute completed-time variation to a specific GPU mechanism.

The only model process ran under `/tmp/enginetailor-metal.lock` through `orchestrate.lock_run` and the canonical `bootstrap/run-bounded.py --seconds 600`, with timeout started after lock acquisition. It exited 0 with `FILTER STOP`. System load at measurement was 4.55/6.55/7.61 on an eight-core host. Alternating order limits systematic ordering bias but does not eliminate thermal or background noise. An initial launcher omitted `/usr/sbin` from PATH and failed to find `sysctl` during environment validation, before weight loading or any MLP call. Its error and log are preserved in `launcher-error.json` and `filter.log`. Adding the standard system directory fixed the launcher without changing the candidate or schedule. Successful execution is in `filter-execution.log`.

No real-request original/candidate output pairs exist for this trial. Semantic answer review, full probability/logit comparison, SystemOne review, and CPU corrupt-output controls therefore remain unrun, not passed. The frozen 542 originals were not recollected or overwritten. The canonical round ledger was absent at completion because no full model call was issued; all 16 worker and 4 independent verifier requests remain unused. The registered gate was not invoked after the negative filter. No extra full-model preflight or historical qualification was run.

Recipe `compile-fusion-of-parity-mandated-seams` DID_NOT_HOLD as a useful gain transfer to this complete packed MLP. It prompted exact-output, retained-memory, and broader-boundary checks. This target lacks that recipe's parity-expanded pointwise chain; SwiGLU was already compiled. Recipe `torch-compile-fusion-reopens-graph-replay-stop` is NOT_APPLICABLE to this MLX execution path and no Inductor or GEMM-epilogue result is transferred. It informed the separation of compilation from replay. No new recipe is proposed: these limited mixed timings do not establish a new general mechanism.

Required KernelWiki pages `mlx-execution`, `fusion`, and `mlx-swiglu` were read at exact revision `8e3f14dbc198a9379e55dee5a31938dde085101f`, along with its skill, README, and workflow. They changed the measurement boundary to evaluated output completion and kept the installed compiled activation as baseline. Their M4 numbers are not M1 Pro evidence.

Local complete-MLP compilation is now screened and stopped for this exact source. Complete decoder-block compilation remains open and untested. It needs explicit real positions/masks, separate GDN and full-attention behavior, and careful handling of Python shape arithmetic. Whole backbone-plus-joint-head compilation remains open and untested. The protected head uses `tolist()` for split offsets and the outer logits entry calls `mx.eval`; direct tracing across these host operations needs a separately admitted adapter. Neither scope is closed by this local result. There is no decode loop on this target.

Structural smoke passed before the edit, on the tested implementation, and after stock restoration. The logs are `smoke-before.log`, `smoke-candidate.log`, and `smoke-final.log`. `guard.log` reports PASS for unchanged judges and oracle. `completion-evidence.json` verifies the final executable AST, tested-source hash, complete sample inventory, and zero complete-model requests. RESULT.md and all runs evidence remain uncommitted for supervisor archival.

TASK-DONE clef-mlx-mlp-compile-v2
