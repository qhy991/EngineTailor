---
slug: clef-gdn-packed-reuse-v2
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: T405 isolated recurrence won only three of five timing pairs
metric_name: screen6_geomean_request_ms
metric_direction: lower
metric_level: L1
cell: clef-flash9b-m1pro-text-b1-4k
gate_module: enginetailor.models.clef_flash.explore_gate
precision: mlx_affine_q4_g64
recipe_outcomes: gdn-prefill-flashinfer-conventions=HELD;hybrid-shared-register-state-residency=NOT_APPLICABLE
direction_id: clef-gdn-scheduling
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Pinned packed recurrence matched VLM outputs and state but failed the prospective T405 four-of-five paired timing rule
direction_evidence: RESULT.md,runs/clef-gdn-packed-reuse-v2/filter-protocol.json,runs/clef-gdn-packed-reuse-v2/filter-results.json,runs/clef-gdn-packed-reuse-v2/filter-process.json
direction_reopen_trigger: A new bounded task with prospective evidence that resolves short-length timing variability or an independently admitted scheduling mechanism
summary: Exact isolated recurrence fidelity on nine cases; useful-gain filter STOP at T405; zero complete-model requests and no gate claim
---

STOP. The single admitted packed-recurrence hypothesis failed its prospective
operator timing filter. The T405 case won three of five pairs; the fixed rule
required at least four wins at every tested length. The median improvement does
not override that rule. No threshold was changed and no timing draw was repeated.

The registered request metric, `screen6_geomean_request_ms`, is **N/A before and
after**. The configured `python -m enginetailor.models.clef_flash.explore_gate`
was not invoked, as TASK.md explicitly requires STOP/N/A after a filter failure.
There is no GATE PASS, model-level speedup, semantic qualification, integration
recommendation, or final quality claim.

Dispatch base: `9c5ef43cb79a4dfa3a9d8478606cca739c496089`.
Final worker source commit: `2e4a5a7d`.
Only `enginetailor/models/clef_flash/engine.py` changed. The default remains stock.
The rejected experiment is available only with `ENGINETAILOR_CLEF_PACKED_GDN=1`
for reconstruction; its exact filtered source diff is archived separately.
This flag selects the experiment at construction. It does not change the
upstream `MLX_GDN_PACKED` flag or permit the direct packed call to fall back.

Memory consultation and evidence

The reviewed intake is `intake.gdn.json`, SHA256
`45d2a3e8f20be5c20b3d20c90b75e4916d4cf8c17cd6c22c6a6a8b64df2af95a`.
The OBJECTIVE, request-cap-v2 amendment, source review, both recipe entries,
recipe index and experience ledger were read before implementation.

- `gdn-prefill-flashinfer-conventions`: HELD for its boundary-preservation lesson.
  The candidate preserves VLM Q/K normalization, positive decay, beta dtype,
  FP32 state layout, projections, convolution, gated norm, and output projection.
  Every isolated Y and final-state value matched. This is not a transfer claim
  for FlashInfer, its CUDA implementation, or its published performance.
- `hybrid-shared-register-state-residency`: NOT_APPLICABLE. The incumbent Metal
  source already loads state before its token loop and stores it afterward.
  Repeated global state traffic was not established. No CUDA register/shared
  partition or performance claim was imported.

The owner Metal KernelWiki checkout was verified at
`8e3f14dbc198a9379e55dee5a31938dde085101f`. Its skill, README, optimization workflow,
`msl-optimization`, `msl-programming`, and `measurement` informed the filter.
The relevant guidance was to preserve reduction semantics, check generated
routes, and time completed outputs. M4 observations were not treated as M1 Pro
results. No KernelWiki runtime code was copied.

The frozen stock profile records 24 complete GDN consumers totaling
868.905540 / 3828.296456 / 7849.426123 ms at T405 / T1873 / T3514. Those inclusive,
synchronized diagnostics include projection, convolution, normalization,
recurrence, and output work. They identify a consumer to investigate, but do not
measure recurrence-only wall share or its recoverable request saving.

Hypothesis and implementation

Packing eight value rows into a SIMD group may reduce completed recurrence time
while preserving the incumbent's prepared inputs and outputs. The reused kernel
keeps its upstream arithmetic, grid `(32,16,32)`, and threadgroup `(32,2,1)`.
No geometry sweep, chunked recurrence, cache policy, compiler wrapper, or MLP
candidate was combined with it.

`packed_recurrence()` resolves the private
`mlx_lm.models.gated_delta._gated_delta_kernel_packed` object directly. The filter
verified object identity and evaluated both returned arrays after every call.
The Metal kernel name is `gated_delta_step_packed_btree`. The actual measured
inputs met the pinned BF16 Q/K/V/beta and FP32 g/state contract, with no mask,
Hk16/Hv32 and Dk=Dv128. Eligibility mismatches raise an error.

The target-owned selected GDN forward preserves the original module and
parameter objects and checks every backbone parameter alias at construction.
It changes only the prepared recurrence call and retains the stock path for
cache, mask, training, or non-B1 calls. The MIT notice accompanies the adapted
VLM forward. This full-model selection was source-reviewed but **not executed**,
because the mandatory isolated filter stopped the hypothesis first. No claim
is made that the 24 model instances reached packed during inference.

Imported private source dependencies are fixed as follows:

| File | SHA256 | Use |
| --- | --- | --- |
| MLX-LM 0.32.0 `models/gated_delta.py` | `f69e837ea68641dbb06fdb5dcc024a9a7e1d9353f08ae58c05275253a0c39428` | `_gated_delta_kernel_packed`; immutable revision `a9bd8af5c02118882af735cef60705d2efce9fd0` |
| MLX-VLM 0.7.4 `models/qwen3_5/gated_delta.py` | `c3eca0ae56026626a3302a08b8ce8a69f7fe7fdb08b41d94f27ad012d6c3270c` | Original `_compute_g_beta`; actual `gated_delta_kernel` comparator |
| MLX-VLM 0.7.4 `models/qwen3_5/language.py` | `bdeb2cb3e01338b9cfdb2a5fac7f021265dda62d81d75b952136d38839d4b953` | Adapted forward; inherited `_normalize_qk`, `_project_gates`, and single-token convolution helper |

The VLM revision is `00093678a1f6bd513212d94778ffc381d6d731bf`.
Packages, weights, reference, gates, request meter, and frozen inputs were not
edited. No package installation occurred.

Try: fixed isolated filter

`runs/clef-gdn-packed-reuse-v2/filter-protocol.json` was written before observing
candidate output or timing. `filter.py` uses seed 20261010 with distinct values
for each length and family. Nine cases cover T405/T1873/T3514, zero initial
state, random nonzero state, and cancellation across four-element reduction
partials. No full model or joint head is loaded.

For every Y element the fixed error bound was `1e-4 + 0.008*abs(reference)`, with
mean absolute error at most `1e-5`. For every state element it was
`1e-5 + 1e-4*abs(reference)`, with mean at most `1e-6`. Shape, dtype, and finiteness
were also required. All 75,890,688 compared elements matched exactly. All nine
Y hashes and all nine FP32 final-state hashes matched their VLM counterparts.
Same-shape changed inputs produced different output hashes. Inputs and both
outputs retain shapes, dtypes, finiteness, max/mean errors, and canonical FP32
value hashes in `filter-results.json`. Conversion to FP32 represents all BF16
values exactly; these are value hashes, not raw BF16 storage hashes.

Timing creates fresh output graphs, evaluates Y and final state, and synchronizes
before stopping the clock. Prepared inputs are evaluated before timing. Each
normal-zero case receives a separately recorded first call, two warmups per
side, and five alternating AB/BA pairs. A is actual VLM and B is packed.

| T | Pair | VLM ms | Packed ms | Gain % |
| --- | --- | --- | --- | --- |
| 405 | 1 | 3.341708 | 3.826583 | -14.5098 |
| 405 | 2 | 4.282291 | 2.842709 | 33.6171 |
| 405 | 3 | 3.582792 | 3.058792 | 14.6255 |
| 405 | 4 | 3.312000 | 3.563375 | -7.5898 |
| 405 | 5 | 4.387791 | 3.282167 | 25.1977 |
| 1873 | 1 | 17.519083 | 15.489166 | 11.5869 |
| 1873 | 2 | 17.439958 | 15.730875 | 9.7998 |
| 1873 | 3 | 17.470500 | 15.293042 | 12.4636 |
| 1873 | 4 | 17.221792 | 14.291709 | 17.0138 |
| 1873 | 5 | 17.929416 | 14.187875 | 20.8682 |
| 3514 | 1 | 41.616834 | 25.003458 | 39.9198 |
| 3514 | 2 | 43.993458 | 27.549875 | 37.3773 |
| 3514 | 3 | 49.195792 | 28.905833 | 41.2433 |
| 3514 | 4 | 41.868541 | 27.085958 | 35.3071 |
| 3514 | 5 | 46.550000 | 24.725042 | 46.8850 |

| T | VLM median [min,max] ms | Packed median [min,max] ms | Paired wins |
| --- | --- | --- | --- |
| 405 | 3.582792 [3.312000,4.387791] | 3.282167 [2.842709,3.826583] | 3/5, FAIL |
| 1873 | 17.470500 [17.221792,17.929416] | 15.293042 [14.187875,15.730875] | 5/5 |
| 3514 | 43.993458 [41.616834,49.195792] | 27.085958 [24.725042,28.905833] | 5/5 |

The first completed T405 calls were 15.714208 ms for VLM and 361.918167 ms for
packed. These include first-use compilation, execution, and synchronization;
they do not isolate compiler-only time. All first calls and warmup samples remain
in the raw evidence. No cached output or unconsumed lazy graph was timed.

Released active memory was 1,032 bytes after every case, with zero growth.
Peak active memory reached 294,880,264 bytes. Final allocator cache was
532,152,324 bytes after the length sweep. Both implementations and diagnostic
arrays share this process, so these are process figures, not isolated per-arm
peaks. No allocator or wired-memory limits were changed.

The host was Apple M1 Pro, 16 GiB, Metal architecture `applegpu_g13s`, using the
pinned `clef-flash-env`, MLX 0.32.3, MLX-LM 0.32.0 and MLX-VLM 0.7.4.
Host load averages before the filter were 5.80/6.02/7.13 on eight CPU cores.
WindowServer, suggestd, and the Codex/ChatGPT UI were active. They were not killed.
The alternating schedule limits order bias but does not establish the cause of
T405 variability. No profiler was run, so there is no measured occupancy,
register-spill, bandwidth, or causal resource claim.

The filter establishes completed core costs for these synthetic prepared
inputs only. It establishes no measured recurrence share inside the real model
and no complete-GDN or complete-request saving. Multiplying a synthetic core
saving by 24 would be a projection, not an observed model result.

Judge, request accounting, and handoff

The external filter process exited 2 with `FILTER STOP` after about 14.3 seconds,
well inside the 600-second timeout. `orchestrate.lock_run` held
`/tmp/enginetailor-metal.lock`; the timeout began only after acquisition. There
was no nested lock. The dispatch-visible device remained `CUDA_VISIBLE_DEVICES=0`.
The task targets Metal and did not launch a CUDA job or inspect another GPU.

Complete-model requests consumed: worker 0, verifier 0, total 0 of 20. The round
ledger does not exist because no authorized model call or gate was begun. The
16-worker/4-verifier allocation is untouched. There are no original/candidate
model answer pairs or model corruption controls to review for this stopped
operator filter. The frozen 542 originals were neither recollected nor changed.
This explicit pre-gate STOP follows the task-specific rule and supersedes the
generic instruction to collect semantic pairs for every terminal candidate.

CPU smoke passed before source edits, after the candidate edit, and after the
final default-OFF disposition. `guard.py` passed on the committed branch and
confirmed the judges and oracle were unchanged. Logs remain under the run
folder. `worker_handoff` is the final delivery check; its output is retained in
`handoff.log`.

Reopen only through a new bounded task with prospective evidence that resolves
the short-length variability or an independently admitted scheduling change.
This result does not abandon the GDN direction and does not close compiler,
attention, or whole-step optimization coverage. No new recipe is proposed:
the observation confirms an existing boundary lesson but does not establish a
new portable resource mechanism.

Reproduction artifacts are `filter.py`, `filter-protocol.json`, `bounded.py`,
`filter.log`, `filter-results.json`, `filter-process.json`, `filtered-source.json`,
and `filtered-candidate.diff` under `runs/clef-gdn-packed-reuse-v2/`. The process
receipt records the exact interpreter and filter command. The filter used
`python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --` followed
by the pinned interpreter, `bounded.py 600`, receipt path, interpreter, and
`filter.py`. Future GPU replay requires its own task authorization and does not
change this failed draw. The final committed source differs from the filtered
version only in documentation and the default-OFF construction switch.

RESULT.md and runs/** remain uncommitted for supervisor archival.

TASK-DONE clef-gdn-packed-reuse-v2
