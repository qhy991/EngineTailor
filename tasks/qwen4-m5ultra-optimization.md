---
task_contract_version: 2
change_class: measurement
integration_policy: archive_only
source_change_paths: ""
model: "Qwen/Qwen4-35B-A3B-FP8, revision pinned at dispatch; 40 layers, hidden 2048, 256 routed experts top-8 plus one gated shared expert, moe_intermediate_size 512, 30 Gated DeltaNet layers plus 10 sparse-attention layers in a fixed 3:1 pattern, full-attention interval 4, indexer top-2048 budget, 10 KV-cache layers only, one MTP layer present but unused, max_position_embeddings 1048576, vocab 248320 untied"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4, applegpu_g17d dual-die"
accelerator_count: 1
workload: "text-only decode at batch 1 and concurrency 1, 128 output tokens, EOS does not stop generation, greedy, fresh request cache per visit, weights resident and warm. Input at exactly 1024 / 4096 / 16384 tokens cut from this repository's EXPERIENCE.md, the same windows the inkling-2 lane froze. No vision tower, no n-gram prefill helper, no MTP"
primary_metric: suite_tpot_ms
metric_direction: lower
benchmark_command: "python -m enginetailor.models.qwen4.bench --out runs/bench-qwen4 --twin --blocks 5   # module created by the substrate task; see Gate readiness"
benchmark_repeats: 5
noise_budget: "calibrated on the A/A twin in the substrate task before this one dispatches. Unusable twin, drift above 0.5 %, is a STOP, not a smaller gain. Priors on this chip from the inkling-2 native lane: 5-block twin within 0.5 % on suite_tpot_ms, and the shader-profiler table drops dispatches, so idle and stall claims use the GPU command-buffer interval table"
metric_level: L2
workload_coverage_policy_version: 1
workload_coverage: '{"kind":"text","scope":"Text-only decode at batch 1 and concurrency 1, 128 output tokens, at exactly 1024 / 4096 / 16384 input tokens. Each case is a decode-cycle profile, not a scored mix.","production_source":"No production distribution is declared for this target. The three lengths are the inkling-2 bring-up tier set (tasks/inkling2-mini-m5ultra-bringup.md front matter). Aggregation is per case only.","metrics":{"prefill":{"not_applicable":"This task optimizes the decode cycle. Prefill is reported as a guard by the bench but no prefill candidate is admissible."},"ttft":{"not_applicable":"TTFT is dominated by prefill, which this task does not optimize. The bench reports it as a guard."},"tpot":{"protocol":"suite_tpot_ms: decode wall time divided by 127 tokens after the first, over the frozen windows, EOS not allowed to stop generation. The metric boundary includes the decode visit schedule, command buffer submission, and the gap to the next decode step."},"request_latency":{"not_applicable":"Request latency is prefill plus decode. This task claims a decode-cycle change only, so request latency is reported but not used for admission."},"peak_memory":{"protocol":"mlx peak allocation in bytes per request plus process RSS and swap growth before and after the run. A candidate that grows swap is a resource STOP."}},"supported_input_lengths":[1024,4096,16384],"excluded_lengths":[{"input_tokens":2048,"reason":"Outside the frozen three-tier set the bench and capture tooling are built on.","evidence":"tasks/inkling2-mini-m5ultra-bringup.md front matter workload"},{"input_tokens":8192,"reason":"Outside the frozen three-tier set.","evidence":"tasks/inkling2-mini-m5ultra-bringup.md front matter workload"},{"input_tokens":32768,"reason":"Outside the frozen three-tier set, and QSA index and KV cost have no measured model on this chip yet.","evidence":"Qwen4 config full_attention_interval=4, indexer top-2048 budget"}],"cases":[{"id":"e1k","role":"guard","weight":0,"input_tokens":1024,"output_tokens":128,"max_context_tokens":1048576,"batch":1,"concurrency":1,"cache_state":"Fresh request cache per visit; weights resident and warm","input_suite":"Window of EXPERIENCE.md at exactly 1024 tokens, cut and hashed in the substrate task.","correctness_protocol":"Registered qwen4 gate, frozen capture from the unmodified runtime, teacher-forced top-1, and complete original/candidate answer review.","regression_rule":"No case may regress tpot beyond the calibrated twin margin. A per-case regression above the margin blocks admission even when the aggregate is positive."},{"id":"e4k","role":"guard","weight":0,"input_tokens":4096,"output_tokens":128,"max_context_tokens":1048576,"batch":1,"concurrency":1,"cache_state":"Fresh request cache per visit; weights resident and warm","input_suite":"Window of EXPERIENCE.md at exactly 4096 tokens, cut and hashed in the substrate task.","correctness_protocol":"Same as e1k.","regression_rule":"Same as e1k."},{"id":"e16k","role":"guard","weight":0,"input_tokens":16384,"output_tokens":128,"max_context_tokens":1048576,"batch":1,"concurrency":1,"cache_state":"Fresh request cache per visit; weights resident and warm","input_suite":"Window of EXPERIENCE.md at exactly 16384 tokens, cut and hashed in the substrate task.","correctness_protocol":"Same as e1k.","regression_rule":"Same as e1k, plus a swap-growth guard: any increase in swapped-out bytes is a resource STOP."}],"aggregation":{"kind":"per_case_only","reason":"No production distribution is known, and this task profiles decode cycles rather than serving traffic. Each case is reported on its own; no weighted aggregate may be emitted.","evidence":"docs/WORKLOAD-COVERAGE.md permits per_case_only when no production distribution is known."}}'
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "qwen4-metal"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "metal-shader-table-drops-dispatches,dependent-dispatch-boundary-grows-with-grid,tile-major-dispatch-dedups-repeated-expert-reads,exact-row-local-producer-consumer-fusion,moe-sorted-combine-one-kernel-bit-exact,mlx-token-lookahead-presized-kv"
direction_id: "qwen4-decode-cycle"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "qwen4-35b-a3b-fp8-m5ultra-decode-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/qwen4-35b-a3b-fp8-m5ultra-decode-v1/ecosystem/intake.json"
optimization_intake_sha256: "ce2f6f15f2b606aa3733340e4a1dac64c8b6680b30ae2b55245eedc4e2793a4d"
ecosystem_candidate_ids: "none"
win_bar: "ENABLE = the registered qwen4 gate prints GATE PASS and CONTROL PASS, semantic review passes, the A/A twin is usable, and the paired candidate/baseline suite_tpot_ms difference is positive and stable under the predeclared pairing rule on all three cases. No minimum effect size is required for ENABLE. WIN = ENABLE plus a suite_tpot_ms reduction of at least 5 % against the dispatch baseline, reported with the paired block counts and the twin drift."
headroom_citation: "The dispatch-boundary measurements that bound decode work on this chip are the inkling-2 native lane, measured at tip dd4cfdf3: verify glue fusion removed 9.33 %, true lookahead removed 5.49 %, and KV presizing removed launch cost, all at dispatch or launch boundaries. The MoE combine, expert-qmv, loop-mix, and MTP-verify gains were architecture specific to Inkling2Loop and are not priced for Qwen4. The in-tree Gated DeltaNet floor is enginetailor/models/d3lite/kernels.py with template parameters Dk, Dv, Hk, Hv, and the block-fp8 loader is enginetailor/backends/qwen35_moe.py at BLOCK = 128 and float8_e4m3fn. The recoverable share is whatever the substrate task's decode-cycle profile attributes to host dispatch, GDN recurrence, QSA index, selected attention, or the MoE expert path at the measured shapes. If the profile cannot name a dominant class, propose a bounded diagnostic; do not invent a share."
budget_limit: "one worker, <= 8h wall, <= 4 candidates, staged: Stage A prices the five decode cost classes and writes the option menu. Stage B runs at most three candidates from that menu against the dispatch baseline. Bar missed within budget -> record STOP in RESULT.md, leave the dispatch baseline as the anchor, do not self-extend. Candidates that need new source paths outside source_change_paths go to BACKLOG.md."
gate_module: enginetailor.models.qwen4.gate
gate_command: "ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.gate --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8"
precision: fp8
fp8_baseline_attr: "omlx_qwen4_checkpoint_native_blockwise_fp8"
---

# TASK: Optimize the Qwen4 decode cycle on the Apple M5 Ultra

**Slug:** `qwen4-m5ultra-optimization`
**Role:** bounded decode-cycle optimization, reuse-first, gate-accepted.
**Predecessor:** `tasks/qwen4-m5ultra-scoping.md`, which decides whether the lane exists and freezes the baseline.
**Gate readiness:** `enginetailor.models.qwen4.gate` must be registered in `orchestrate/gate_registry.py` by the substrate task before this task dispatches. The benchmark module and workload windows come from the same task.

## 1. The decision this task implements

Qwen4-35B-A3B-FP8 is a hybrid MoE. Thirty of forty layers are Gated DeltaNet linear attention. Ten are sparse attention with an indexer-selected, data-dependent mask. Only those ten layers hold a KV cache. The MoE has 256 routed experts at top-8 plus one gated shared expert. This task does not optimize prefill, MTP, the vision tower, or the n-gram prefill helper. It optimizes the batch-1 decode cycle at three fixed input lengths.

The inkling-2 native lane is the reference for method, not for effects. Its dispatch and launch cuts transfer. Its loop-specific MoE and teacher-forced gate calibration do not.

## 2. How this task is run — read first

The ordinary dispatcher refuses this task until `enginetailor.models.qwen4.gate` is registered. That registration is a protected-infrastructure change and belongs to the substrate task. Do not invent a gate, do not relabel the change class, and do not weaken a gate to obtain a speedup.

Before dispatch, confirm all of the following. Each is a blocker, not a warning.

| prerequisite | check |
| --- | --- |
| Substrate | `enginetailor/models/qwen4/` exists, imports, and passes `python -m enginetailor.smoke` |
| Gate | `enginetailor.models.qwen4.gate` is in `orchestrate/gate_registry.py` for precision `fp8` |
| Baseline | The dispatch baseline `suite_tpot_ms` and the A/A twin drift are recorded from the frozen three-tier suite |
| Capture | The frozen capture from the unmodified runtime is on disk and content-addressed |
| Intake | `targets/qwen4-35b-a3b-fp8-m5ultra-decode-v1/ecosystem/intake.json` exists and its sha256 replaces `PENDING_SUBSTRATE` |
| Recipes | Every `recipe_ids` entry exists in `recipes/INDEX.md`; drop the entry if it does not |

Run the contract check after those land:

```bash
python -m orchestrate.task_contract tasks/qwen4-m5ultra-optimization.md \
  --strict --require-workload-coverage
```

## 3. Stage A — name the bottleneck

Profile the decode cycle on the dispatch baseline before writing a candidate. Attribute wall time to the five classes this model actually has.

| class | what it contains |
| --- | --- |
| GDN recurrence | 30 Gated DeltaNet layers, causal conv, q/k norm, recurrent state read and write |
| QSA | 10 indexers, key compression, score, top-k selection, mask construction |
| Selected attention | 10 sparse-attention layers, gathered block read, weighted sum |
| MoE expert path | router, top-8 selection, 8 routed experts plus the shared expert, combine |
| Host dispatch | Python visit schedule, array materialization, command buffer gap |

For each class report its share of one decode cycle at e1k and e16k. Use the GPU command-buffer interval table for idle and stall claims. The inkling-2 measurement on this exact GPU showed the shader-profiler table drops dispatches and overstates idle threefold. Cite that recipe before using a shader row as evidence.

Compare the MoE expert path against a measured dense fp8 peak at the same total M before proposing a GEMM change. Compare the GDN recurrence against the d3lite kernel at matched dimensions before proposing a recurrence kernel.

Write the option menu as a table. For each candidate, name the class it attacks, the measured share, the source paths it needs, and the falsifier. Stop Stage A when the menu is written. Stage A produces no candidate.

## 4. Stage B — run at most three candidates

For each candidate, follow the loop below. Run candidates in order of cheapest to most invasive. A candidate that cannot run within its source paths is not a candidate; route it to `BACKLOG.md`.

1. Record one hypothesis, the evidence, and the decision each possible result changes.
2. Implement one candidate inside `source_change_paths`.
3. Run the authorized evidence stages in order. Preserve compile, correctness, resource, and timing failures separately. Never record an aborted run as latency.
4. Run the registered gate. Acceptance is `GATE PASS` plus `CONTROL PASS`. The op-level harness is a filter, never acceptance.
5. Record the exact-case result, including rejects and unknowns.
6. Finish when the budget or the declared evidence goal is reached.

A green op-level filter with a red or unrun gate is not a win.

## 5. Option menu — reuse first

Edit this menu after Stage A prices it. The entries below are the mechanisms the existing tree can express. They are ordered cheapest to most invasive. Cite the recipe that each one comes from and record whether it held on this target.

| candidate | class attacked | reuse point | recipe |
| --- | --- | --- | --- |
| Dispatch-boundary fusion at measured producer grids | host dispatch | the inkling-2 verify glue fusion pattern; `dependent-dispatch-boundary-grows-with-grid` prices the boundary by grid | `dependent-dispatch-boundary-grows-with-grid`, `metal-shader-table-drops-dispatches` |
| True lookahead and KV presizing for the decode visit | host dispatch, KV read | `enginetailor/models/d3lite/` and the inkling-2 lookahead pattern; the d3lite kernels take Dk, Dv, Hk, Hv as template parameters | `mlx-token-lookahead-presized-kv` |
| Tile-major threadgroup remap for repeated expert pairs at verify or small-batch decode | MoE expert path | `enginetailor/models/inkling2/vendor/kernels.py` gather_qmv_dedup, adapted to 256 experts and the Qwen4 expert shapes; requires per-pair array_equal | `tile-major-dispatch-dedups-repeated-expert-reads` |
| Fused un-sort, weighted top-k sum, and cast on the sorted prefill route | MoE combine | `enginetailor/models/inkling2/vendor/kernels.py` moe_combine_sorted, adapted to top-8 and hidden 2048; decode does not sort, so this only reaches the prefill guard | `moe-sorted-combine-one-kernel-bit-exact` |
| GDN recurrence kernel at matched dimensions against the d3lite price | GDN recurrence | `enginetailor/models/d3lite/kernels.py` gated_delta_four_values and gated_delta_eight_lanes with Qwen4 dimensions; requires a measured gap to the d3lite price | d3lite README and kernel template parameters |
| QSA fused score and selection at the indexer boundary | QSA | `oMLX` qwen4_exp `qsa_fast.py` native gates as the prior art; the in-tree implementation is built by the substrate task | substrate task evidence |
| Hyper-connection fused stream norm and projections | host dispatch, projection | `oMLX` qwen4_exp `hc_fused.py` as prior art; the in-tree implementation is built by the substrate task | substrate task evidence |

Out of scope for this task: MTP, the n-gram prefill helper, the vision tower, prefill optimization, throughput or batching, other models, and training. Each is a separate lane question.

## 6. Ground rules

- Work only in this worktree. Never change the reference oracle, harness, bench, profile, or gate judge. They are the judges.
- Reuse before building. Wire in an existing implementation before writing custom code. Custom code needs a measured gap.
- Do not mutate stock `site-packages`. Vendor under `vendor/` or a documented editable pin, and record the package version, path, and hash in `RESULT.md`.
- Do not install or upgrade packages in-session. If an import fails, preserve the failure and report the blocked stage.
- Run `python -m enginetailor.smoke` before and after every edit.
- Pin what you cannot get from Git: external inputs, oracle content, and the frozen capture.
- Bind every measurement to one candidate commit and one workload case.
- A candidate that grows swap is a resource STOP.
- A token mismatch against the frozen capture is a STOP. Attribute it to a named op or layout difference. Do not edit the capture.

## 7. Report (write to `RESULT.md`)

- Target metric, timing boundary, and the immutable dispatch baseline binding.
- The Stage A table: one row per cost class, share at e1k and e16k, the tool and command, and whether the peak or interval it came from was measured.
- The option menu as dispatched and as revised, with the reason for each revision.
- The coverage table for every declared case, including unmeasured cases. Record baseline and candidate suite_tpot_ms, TTFT, request latency, peak memory, sample counts, the twin drift, and the numerical, semantic, and resource verdicts.
- One row per candidate commit and workload case: attempted evidence stage, verdicts, paired comparison, acceptance state, and raw artifact paths. Include rejects, aborted runs, and unmeasured cases.
- Phase outcome: predicted removable work versus measured decode-cycle result. Explain added costs and unresolved attribution.
- The gate's environment manifest for the actual runtime and accelerator.
- Disposition: observed candidate, independently accepted source, or rejected or incomplete. Name the supporting authority.
- Remaining headroom: measured limits, inferred causes, and unknown scopes.
- Cost: wall clock, candidates tried, gate runs.
- Recipes: ids consulted and whether each held on this target; drafts written or `none`.
- `recipe_outcomes` maps every `recipe_ids` entry to `HELD`, `DID_NOT_HOLD`, or `NOT_APPLICABLE`.
- `direction_outcome`, `direction_reason_code`, and `direction_evidence` bind the conclusion to `qwen4-decode-cycle`.

## 8. Finish

1. Write the report from section 7 to `RESULT.md`.
2. Commit candidate changes on this branch. A read-only measurement task leaves HEAD at its dispatch base.
3. Print on its own line: `TASK-DONE qwen4-m5ultra-optimization`

## 9. Environment

- Apple M5 Ultra, 96 GB unified memory, macOS 27.0, Metal 4, `applegpu_g17d`.
- The interpreter with `mlx`, `mlx_lm`, `mlx_vlm`, `transformers`, and `tiktoken` is named by the substrate task. This checkout's `.venv` is Python 3.9.6 and has none of them. State the interpreter in `RESULT.md`.
- Run every model command under the Metal locks: `python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock -- <command>`.
- The model is large. Each trial holds the full checkpoint in unified memory. Do not start a second in-process load while a trial runs.
