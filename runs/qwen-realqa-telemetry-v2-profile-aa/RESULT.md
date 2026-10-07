---
slug: qwen-realqa-telemetry-v2-profile-aa
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: registered calibration aborted on first bridge cleanup; no numerical or answer regression observed
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: qwen-realqa-resource-recovery
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: Registered v2 calibration retained first-arm outputs but bridge exited -9 and failed cleanup, leaving zero complete arms and no calibration confidence interval.
direction_evidence: RESULT.md,runs/qwen-realqa-telemetry-v2-profile-aa/evidence/gate.log,runs/qwen-realqa-telemetry-v2-profile-aa/evidence/analysis.json
direction_reopen_trigger: Separately reviewed trusted bridge cleanup repair and a newly registered complete calibration task; no redraw of this failed draw.
summary: Archive-only FAIL at immutable df22b0b8; numerical220/222, corrupt0/222 and full-answer reviews pass individually, but first bridge cleanup blocks full40 calibration.
---

Worker completion is a terminal failed experiment, not successful calibration or phase-0 closure. The exact registered benchmark and corrupt-control commands each ran once. No failed redraw, reduced acceptance set, target-source change, candidate, recipe edit, dependency mutation or source commit occurred. HEAD remains dispatch base `df22b0b8cf10bd820643a0b5325a33b53b99b32b`. RESULT and all evidence remain uncommitted under `runs/qwen-realqa-telemetry-v2-profile-aa/`.

Dispatch clock: start `2026-10-07T09:44:55Z`, hard worker deadline `2026-10-07T10:29:55Z`. The report and handoff are prepared with more than five minutes reserved. The deadline is unchanged. There are no legacy-contract warnings or unknown benchmark parameters. Task-specific zero-source/archive-only rules take precedence over generic source-commit and CUDA-worker boilerplate; this is Apple M4, not a CUDA target. No CUDA probe or device selection occurred.

## Exact authority, commands and outcome

The existing immutable sixteen bilingual inputs, native no-thinking template, greedy BF16 generation, fresh KV, context2048/output160 and checkpoint EOS were used throughout. Model revision is `c1899de289a04d12100db370d81485cdf75e47ca`. Shared venv remains MLX0.31.2/MLX-LM0.31.3, torch2.12.1, Python3.14.3, macOS27.0/arm64. The owner amendment and all five trusted controller hashes match TASK exactly; see `evidence/bindings.json`. The model manifest is `1db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f`. The request retains the exact new `enginetailor.realqa_pair.v2` protocol digest and source/runtime/environment hashes. The frozen corpus was copied through its trusted historical receipt, never regenerated or replaced.

The two manual authorities used the required single caller-owned absolute lock wrapper and safe import environment:

```sh
PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=calibrate
PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=calibrate --negative-control
```

| Authority | Actual evidence |
|---|---|
| CPU smoke before/after evidence edits and at final handoff | SMOKE PASS logs in `evidence/` |
| Trusted guard against exact dispatch base | `guard: PASS — judges and oracle untouched by this branch` |
| Faithful Session and selected-stream teacher forcing | 220/222 =99.099%; EN112/113 =99.115%; ZH108/109 =99.083%; each registered threshold passed |
| Separate corrupt control | `CONTROL PASS`, 0/222 agreement, exit0 |
| Full semantic collection and identified complete-pair review | Sixteen exact original/candidate pairs; trusted `--check-review` accepted |
| Registered calibration | Exit1 exception: `source arm failed or lacks complete bound evidence; no redraw` |
| Actual gate terminal marker | No `GATE PASS` or `GATE FAIL` printed: exception aborted the gate. Machine report is FAIL, not a fabricated printed verdict |
| Full40 confidence/stability/per-case/TTFT/TPOT decision | Missing, because zero complete arms were accepted |
| Independent supervisor confirmation | Pending at handoff; worker failure cannot qualify phase0 or authorize a candidate |

Raw numerical and control records are extracted without changing them into `evidence/quality-extracted.json` and `evidence/control-extracted.json`; the complete original logs remain retained. The faithful gate's fixed synthetic P512/O128 diagnostic median16.942866ms/token is supplementary, not the registered realQA metric.

The only attempted arm is `realqa/calibrate-1791366467124653000-53811/arm00.json.partial.json`. It retains sixteen full HTTP warmup answers, sixteen full measured HTTP answers and sixteen full native diagnostic answers. Its server return code is `-9`; recorded error is `ValueError: owned bridge failed cleanup or source/checkpoint changed`. Source and checkpoint bindings remain intact in the preserved receipts. The trusted `_owned_server` sends TERM, waits0.2seconds, then sends KILL; `_run_arm` rejects every nonzero server exit. This is a concrete cleanup-path investigation for the controller owner. The evidence does not prove OOM, a specific destructor cause, or whole-host paging causality. I did not edit that judge or retry its failed draw.

Completed accepted arms: **0/40**. Retained first-arm answers: **48/1920**; HTTP occurrences32/1280 (including warmup). Thirty-nine prescribed arms were not reached, and the first arm is invalid for admission. Complete before→after values, candidate/base ratio and Student-t df9 interval are **null**. No speed gain, stability, saturation or source admission is claimed. The 16 measured rows within the failed arm give diagnostic equal-category HTTP234.129263ms and later native224.536677ms. They are explicitly incomplete-arm descriptive values. Native followed HTTP in one lifetime; their difference cannot establish additive transport overhead. Every per-case wall is retained in `evidence/analysis.json`.

## Meaning review and occurrence coverage

Reviewer: Codex worker qwen-realqa-telemetry-v2-profile-aa, agent. I read all complete prompts, rubric context, original and candidate answers, EOS records and token counts; checked claims, contradictions, omissions, false-premise behavior, grounding, readability and damaging truncation. All sixteen pairs are identical. The review records case-specific reasoning in `semantic/review.json`, with complete text in `semantic/pairs.md` and JSON. Existing errors include Chinese house “魔法部”, English platform “London Eye, platform1”, incorrect Voldemort names, acceptance of both false premises, incorrect Chinese Ron inference and unsupported English breakfast claims. They were retained baseline errors, not introduced regressions. Correct grounded assignments and successful unknown-information responses also remain unchanged. There are no changed-answer excerpts because there are no changed answers.

All 48 retained failed-arm occurrences and all 32 plain/instrumented full native outputs were checked against those reviewed complete outputs, including exact tokens, prompt IDs when present, raw decoded text and normalized EOS/stop reasons. The failed consumer observer's one answer and corrected consumer observer's one answer also join exactly. `evidence/occurrence-review.json` records **98** reviewed joins including the16 semantic outputs. This is full-output reuse after human-readable pair review, not keyword similarity. It cannot substitute for any of the missing184? primary cases: the precise missing prescribed occurrence count is1872/1920.

## Native selected-path attribution

I reused the archived `runs/qwen-realqa-baseline-profile-aa/evidence/native_diagnostic.py`, adapting only task/evidence paths, the v2 failure explanation, observational API-span collection and per-case resource telemetry. Original and final script hashes are in `evidence/profile-adaptation.json`; the executed final script's own SHA is in `native-diagnostic.json`. No runtime callable was replaced. The observational Session subclass preserves the selected arithmetic/eval/sync/scalar ordering; all16 plain/instrumented answers and **896** full-capacity final KV arrays compare bitwise equal, with matching offsets. Each diagnostic owns the exact common Metal lock once and closes the runner before process exit. Native diagnostic flock wait0.003167ms is separate from client work. The mandatory absolute gate wrapper does not emit lock-wait duration; exact gate/control lock waits are unavailable and are not folded into client latency or guessed. Their elapsed lifetime remains inside the fixed worker budget.

Plain complete native suite summed3734.181ms; instrumented suite summed4654.052334ms, about24.63% more. These observations therefore do not estimate uninstrumented component shares. The phase table is a decomposition of the instrumented Session's disjoint API intervals, with all raw samples retained:

| Phase | Calls | Construction wall | Eval/submission wall | Remaining observed boundaries |
|---|---:|---:|---:|---|
| Prefill prefix/cache-only materialization |16|386.677372ms (45.73%)|442.588208ms (52.34%)|Allocator clear15.333210ms; sync0.840124ms; input construction0.213251ms |
| Prefill final token |16|2.698750ms/call (15.10%)|15.105656ms/call (84.51%)|Sync0.054797ms/call; scalar0.002453ms/call |
| Decode |195|2.989874ms/call (16.66%)|14.886790ms/call (82.93%)|Sync0.061705ms/call; scalar0.002611ms/call; array/argmax/slice records retained |

Eval wall includes frontend submission, queueing, waiting and device progress. Synchronize wall is not physical GPUbusy. Nested Python API spans must not be summed as independent operation costs. Physical GPUbusy, dispatch counts, occupancy, bandwidth, launch gaps and actual recoverable model share remain **UNKNOWN**. No physical Metal trace was collected; optional capture was not required.

Observed request-state creation sums1.149503ms over16 requests. There are448 initial layer-cache allocations and zero native capacity-growth events. The current real questions remain inside one256-token native KV capacity and1024-row cached RoPE-table bucket. No table-growth benefit can be claimed on these runs. Preparation total6292.113833ms under Python instrumentation includes loading/cold imports/installation; runner's load interval is535.504291ms. These are separate from request timing.

Compilation coverage and dispositions remain separate:

- **Local subgraphs:** `kernels.py` selects compiled oracle-ordered FP32 norm/weight multiplication and BF16 RoPE rotation. Immutable norm FP32 weights and instance-owned1024-row tables are already hoisted. Installed MLX-LM SwiGLU uses `mx.compile(shapeless=True)`, so a new activation-only “fusion” would duplicate existing work. The native `mx.fast.rms_norm` casts normalization back to T before weight multiplication; it is not a valid replacement for this target's FP32-weight-before-final-cast seam.
- **Complete block:** selected pure B1/L1/BF16/None-mask body includes norm, seven projections, QK/RoPE, cache slice updates, attention, rounded residuals and compiled SwiGLU. Its host wrapper owns cache offsets/state publication. Instrumented generation observes5908 eligible M1 block calls and448 public prefix fallback calls. There are no Python body retraces observed during the instrumented pass after the preceding plain pass warmed each geometry. This is warm reuse evidence, not proof of zero first-use compilation cost or a physical dispatch count.
- **Full step:** embedding, all28 block wrappers, final ordered norm, tied head, argmax and host state/control remain outside a single compiled step. This task evaluates the selected implementation only. Previous complete-step attempts had non-admitted stability results; they remain unresolved for this new actual workload, not saturated. No new full-step source was authored.
- **Prefill/preprocessing/state/backend:** real prefix lengths vary and use native public multirow fallback with local seams; final token/decode use compiled blocks. Prefix-only logits/final norm/head can be constructed lazily but are not consumed when only cache state is evaluated. Removing such lazy-dead work is not a measured device saving. Tokenization/template and weight loading stay outside HTTP client intervals; caches remain request-owned. Native GEMV is already the M1 backend path.

## Consumer ranking and concrete next MSL nomination

The separate `consumer_diagnostic_v2.py` captures real first-layer prefix residual inputs and the real final-token final-norm/tied-head inputs through observational tracing, retaining their lifetimes only for diagnostics. The M1 sample is the **prefill final token**, not a steady decode sample: the raw script's generic “decode tensors” limitation is imprecise and corrected here. Subsequent decode uses the same selected M1 geometry. Metadata-only MSL verifies actual GPU strides; this is not a candidate math kernel.

| Selected complete isolated consumer | Actual input/output geometry | Median completion wall (10 warm samples) |
|---|---|---:|
| Ordered compiled final norm |BF16[1,1,1024], FP32 W[1024]|0.263292ms |
| Native BF16 tied head |BF16[1,1,1024] × BF16 W[151936,1024]^T|3.497605ms |
| Final norm plus tied head |Same true final-token norm input through full logits|3.525958ms |
| Rounded residual + ordered compiled norm, both outputs retained |BF16 x/r/h[1,31,1024], FP32 W[1024]|0.194250ms |
| Same-order whole-consumer compiler baseline, both outputs retained |Same live prefix tensors|0.191730ms |
| Native prefix gate/up projections |Actual normalized first-layer prefix[1,31,1024], W[3072,1024]|0.377708/0.371667ms |

Raw first/warmup/measured construction, eval and sync walls are retained. Whole-prefix residual/norm compiler baseline is bitwise equal on the captured outputs; its approximately0.00252ms isolated difference is not an E2E gain. The first consumer observer failed with `KeyError: head` after its norm samples; its script, log, partial output and exit1 remain intact. v2 corrects capture at the selected final-norm return and saves a new separately named diagnostic. Neither observation is a registered primary draw or favorable calibration retry.

Actual prefix strides are[31744,1024,1]; M1 input strides[1024,1024,1]; head weight strides[1024,1],311164928bytes. No hidden dtype/layout conversion is excluded in the isolated native `x @ W.T`; metadata diagnostics are outside timing. The current public custom-kernel signature is `metal_kernel(name,input_names,output_names,source,header='',ensure_row_contiguous=True,atomic_outputs=False)`. Installed0.31.2 has no `compile_options`; no M5 feature was assumed. M4 device info is applegpu_g16g/16GiB. MSL address-space, strides, tails, active-thread reduction and barrier rules were consulted.

**Nominated next actual MSL experiment:** a source-distinct fixed M1 BF16 tied-head GEMV consumer at the selected final-norm→head boundary, retaining the native rollback and raw-logit/argmax semantics. Head completion wall3.497605ms [3.466458,3.817791] is the largest measured isolated envelope here; adding ordered norm gives3.525958ms [3.480083,3.708417]. The generous complete-consumer envelope is at most that observed API wall; true recoverable device or model share is unknown and cannot be multiplied by token count to predict speedup. Numerically this nomination is a test, not a verified mechanism or an admission.

The pinned MLX0.31.2 `matmul.cpp` already routes min(M,N)==1 to `gemv`, with native layout checks, batching, threadgroup selection and temporaries. A custom MSL GEMV must beat this mature baseline on the complete output consumer, including any conversion/packing/temporary and downstream argmax costs; merely renaming a GEMV or counting fewer source operations is insufficient. Preserve BF16 inputs/output rounding, FP32 accumulation/reduction and weight order; maintain the oracle's exact norm multiplication seam, full logits where the raw Session API requires them, and request state ownership. Preserve arbitrary unsupported-shape fallback and full quality/answer/control checks.

Falsifier: no lower complete selected-consumer wall against native under a prospectively registered filter, numerical/meaning/state failure, or failure of the complete40-arm positive-gain stability/per-case/TTFT/TPOT rule and separate fresh independent confirmation. Any of those rejects the source trial. There is no positive effect-size floor. This nominates one bounded source direction for the manager; the worker does not self-dispatch. Before any source choice, the failed controller cleanup must be separately resolved and new full40 worker plus full40 independent calibration completed. Residual+norm ranks below this head consumer because it is already inside the accepted block for M1 and the actual prefix dual-output baseline is already locally compiled; its historical M4 trials also failed paired admission. Norm/RoPE/state changes need a new concrete exposure rather than deleting existing fusion or lazy-dead work.

Consulted memory: `recipes/INDEX.md`, `EXPERIENCE.md`, `residual-add-norm-fusion`, `compile-fusion-of-parity-mandated-seams` and projection-transfer notes. They prevent relabeling prior residual/QKV/whole-step misses, requiring source-distinct actual-workload evidence. TASK declares recipe_ids=none, so no structured recipe adoption or new recipe is claimed. Consulted metal-kernelwiki pages: measurement, mlx-custom-rms, mlx-swiglu, metal-memory-threadgroups, msl-programming and msl-optimization. Public [MLX0.31.2 GEMV dispatch](https://github.com/ml-explore/mlx/blob/v0.31.2/mlx/backend/metal/matmul.cpp), [native RMSNorm rounding](https://github.com/ml-explore/mlx/blob/v0.31.2/mlx/backend/metal/kernels/rms_norm.metal), [MLX-LM0.31.3 compiled SwiGLU](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/models/activations.py) and [fixed-version custom-kernel API](https://github.com/ml-explore/mlx/blob/v0.31.2/docs/src/dev/custom_metal_kernels.rst) were inspected; raw source hashes are retained under `evidence/primary-sources/`. Wiki primitive observations are scope-limited external references, not this model's acceptance evidence.

## Resource telemetry, preservation and incomplete work

The prospective policy is **host-swap-telemetry-v1**: valid nonnegative/nondecreasing whole-host counters and actual allocator peak≤17179869184bytes; paging increments are telemetry, never a veto or a process attribution. Faithful lifetime Swapins48282158→48282198 (+40), control48282202→48282206 (+4), native profile48282234→48282246 (+12), corrected consumer48282262→48282262 (+0); recorded Swapouts remain60392683. Phase observations and before/after raw usage strings are retained. No CPU zero-swap quiet window, paging threshold or unrelated application closure was introduced.

Actual allocator peaks: faithful1798520964bytes; control1348834536; native profile1380717800; consumer1287015232. All are below16GiB. The failed arm cannot supply a completed terminal peak/after-counter receipt; that missing lifecycle evidence remains a failure, not synthesized from later observations. Diagnostic post-close allocator observations can retain tensor aliases (consumer~318MB) until its process exits; this is documented instrumentation lifetime, not a resident server. All owned model/bridge/profile processes are terminal before handoff; only the campaign supervisor remains live. Exact process and common-lock cleanup checks are retained at final handoff.

Remaining acceptance work is explicit: full40 worker calibration, all1920 prescribed occurrences/lifecycle telemetry, Student-t containment/per-case/TTFT/TPOT guards and full fresh independent40 confirmation. None is replaced by the individual numerical/control passes or supplemental profiles. Physical trace and bandwidth/occupancy headroom remain unknown; no saturation claim is made. Reopen only through supported controller ownership, reviewed cleanup evidence and a separately registered fresh task; preserve this failed attempt unchanged. No controller, oracle, installed wheel, protected profile or campaign state was edited. All source variants and their existing VERDICT docstrings remain unchanged.

TASK-DONE qwen-realqa-telemetry-v2-profile-aa
