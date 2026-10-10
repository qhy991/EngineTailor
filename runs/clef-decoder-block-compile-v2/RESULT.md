---
slug: clef-decoder-block-compile-v2
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: Isolated timing filter failed in four of six conditions; compiled captured state replaced original parameter-array identities. Accepted executable source restored.
metric_name: screen6_geomean_request_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L1
cell: clef-flash9b-m1pro-text-b1-4k
gate_module: enginetailor.models.clef_flash.explore_gate
precision: mlx_affine_q4_g64
recipe_outcomes: compile-fusion-of-parity-mandated-seams=DID_NOT_HOLD;torch-compile-fusion-reopens-graph-replay-stop=NOT_APPLICABLE
direction_id: clef-decoder-block-compile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete shape-specialized block compilation kept all36 output pairs exact but missed the fixed filter in four of six conditions and replaced parameter-array identities.
direction_evidence: RESULT.md,runs/clef-decoder-block-compile-v2/PLAN.md,runs/clef-decoder-block-compile-v2/filter-summary.json,runs/clef-decoder-block-compile-v2/filter-samples.jsonl,runs/clef-decoder-block-compile-v2/filter-error.json,runs/clef-decoder-block-compile-v2/alias-probe.json,runs/clef-decoder-block-compile-v2/completion-evidence.json
direction_reopen_trigger: A separately contracted boundary that preserves original array identities and demonstrates useful completed-consumer gain while keeping decoded weights temporary; no redraw of this source.
summary: STOP at the isolated complete-block filter; all36 output pairs exact, four nonpositive timing conditions, array-identity violation, zero full-model requests, accepted runtime restored.
---

The complete-block hypothesis stopped at the prospective operator filter. The registered model gate and `screen6_geomean_request_ms` benchmark were not run. Gate is n/a, not PASS. There is no end-to-end speedup, quality qualification, or accepted source change. Whole-forward compilation remains open. This experiment does not establish that compiler optimization cannot help this workload.

Final worker commit is `c6767dee3070e6f230142de7f7bd9fe8842804ba`. Only the module VERDICT docstring in `enginetailor/models/clef_flash/engine.py` differs from dispatch base `1e325f76104119642398a6d43d724b72c02cdea8`. The executable AST matches that exact base. Its selected per-call MLP and exact 1 GiB cache-limit policy remain unchanged. The rejected wrapper is retained in `runs/clef-decoder-block-compile-v2/tested-engine.py` and `candidate.patch`, with engine SHA256 `4db1a10384a6bf67e66a36ac6c16dc931883858ba38ff93ea2220394e9834b00`. It is absent from the final runtime.

## Memory, evidence and hypothesis

I read the task contract, philosophy, architecture, recipe index and declared recipes, the archived `clef-mlx-mlp-compile-v2/RESULT.md`, and `bootstrap/COMPILE-BOUNDARY-REVIEW.md` in the canonical archive-main checkout. The earlier packed-MLP compilation trial had mixed completed-work gains despite exact outputs and reduced host construction. It did not settle this complete-block composition. The current base includes the independently accepted per-call dense MLP and 1 GiB cache policy; the historical rejected implementations were not restored.

The pinned bootstrap stock profile names MLP, GDN and full attention as the major consumers. At T405/1873/3514, its MLP totals were 2220.355957/9722.896874/18506.994458 ms, GDN totals 868.905540/3828.296456/7849.426123 ms, and attention totals 246.202334/1228.961207/2417.724209 ms. These historical synchronized interventions rank consumers. They are not additive device shares or calibrated recoverable overhead on the accepted dense-MLP base. No fresh full-model profiling request was issued.

The one hypothesis was that compiling the whole unchanged block could reduce graph construction and pointwise execution while retaining the accepted weight lifetime. The selected boundary includes input norm, selected GDN or full attention, first residual, post norm, accepted MLP and final residual. It calls the original block implementation. Thirty-two persistent `mlx.gc_func` wrappers were constructed once, with `shapeless=False` and `inputs=original` so original packed parameter arrays enter the compiled graph. No newly decoded dense parameter portfolio was constructed. The wrapper passes x, mask, position IDs and optional position-embedding arrays explicitly and requires cache=None. All original child modules, parameter names and initial array identities were checked; `is_linear` and the full-attention rotary object remained accessible.

The installed source and [MLX compilation documentation](https://ml-explore.github.io/mlx/build/html/usage/compile.html#pure-functions) informed the explicit captured-input choice. The documentation is not performance evidence. The candidate kept existing compiled activations, GDN recurrence, attention provider, precision, weight files, head, input pipeline and environment unchanged.

## Fixed isolated filter

`PLAN.md` was written before measurements. `filter.py` loads the exact dispatch-base engine once and invokes only block0 GDN and block3 full attention. It never calls the complete backbone, head, logits or predict path. Shapes are BF16 [1,T,4096], T405/1873/3514. Source mask helpers produce None for GDN and causal for attention, with cache=None. Positions are canonical text positions [3,1,T]. This installed rotary path has fused_apply enabled, so the stock caller supplies no separate embedding arrays. That optional interface remains explicit in the wrapper but its non-None path was not separately exercised.

Each condition has one AB first-use pair and five fixed BA/AB/BA/AB/BA pairs. Every pair has a different recorded input seed. Both output evaluation and stream synchronization occur before completed-work timing stops. All 72 complete BF16 output tensors are preserved. The separate operator denominator is 6 conditions, 30 steady pairs plus 6 first-use pairs, 72 block calls. No failed redraw or second candidate was run.

The diagnostic rule required finite BF16 outputs of the original shape, relative L2 <=0.005, max absolute difference <=0.125, and changed outputs for changed same-shape input values. All36 comparisons were stronger than those tolerances: byte-exact, max absolute error0 and relative L2 error0. The CPU audit independently read and compared every saved output. Same-shape changed-input outputs had distinct hashes.

The timing filter required a positive median paired gain in every condition and a positive geometric aggregate of arm medians. It introduced no effect-size floor and did not alter the registered strict >80% E2E rule or frozen 0.04074596377288886 noise floor. The following are isolated completed-block milliseconds, not the TASK's E2E metric.

| Block | T | Base median ms | Compiled median ms | Median paired gain | Positive steady pairs |
|---|---:|---:|---:|---:|---:|
| GDN0 | 405 | 87.634709 | 85.629708 | 2.287907409% | 4/5 |
| GDN0 | 1873 | 345.185166 | 343.296916 | 0.226129657% | 3/5 |
| GDN0 | 3514 | 649.897958 | 649.900458 | -0.000384676% | 2/5 |
| Attention3 | 405 | 78.242125 | 80.035167 | -5.319666524% | 2/5 |
| Attention3 | 1873 | 332.398709 | 337.805500 | -2.435862735% | 1/5 |
| Attention3 | 3514 | 622.856833 | 626.671875 | -0.025500985% | 2/5 |

The geometric aggregate of the six arm medians was -0.2715873222754128% gain, or 0.2715873222754128% slower. Four of six median paired gains were nonpositive. Timing ranges overlap and background activity was present, so this is a failed screening rule, not a precise causal slowdown claim. The 0.000003846758 fractional loss at GDN3514 is effectively flat; the two attention medians at 405/1873 are clearer negative observations. There was no GPU pipeline census or device-time attribution. The remaining bottleneck cannot be quantitatively split from these wall measurements.

Steady host-construction medians across the balanced conditions were 0.1743335 ms base and 0.0615625 ms compiled, compared with completed work in tens to hundreds of milliseconds. That measured host reduction did not establish useful completed-work recovery. First-use complete costs were retained separately and include tracing, kernel compilation and execution. At T405, compiled GDN took2178.074083 ms versus184.797916 ms base; compiled attention took810.790750 ms versus202.403167 ms base. These are not isolated compiler-time measurements.

Every slower sample, including first use, is below. The complete timings, memory fields, ranges and all faster samples remain in the raw JSONL and summary. Iteration0 is first use; iterations1–5 are steady pairs.

| Block | T | Iteration | Base ms | Compiled ms |
|---|---:|---:|---:|---:|
| GDN0 | 405 | 0 | 184.797916 | 2178.074083 |
| GDN0 | 405 | 3 | 80.359750 | 81.439083 |
| GDN0 | 1873 | 2 | 347.245917 | 347.996375 |
| GDN0 | 1873 | 5 | 345.268917 | 354.013833 |
| GDN0 | 3514 | 0 | 633.522584 | 648.568708 |
| GDN0 | 3514 | 1 | 649.897958 | 649.900458 |
| GDN0 | 3514 | 4 | 632.462416 | 639.177584 |
| GDN0 | 3514 | 5 | 643.223417 | 668.356084 |
| Attention3 | 405 | 0 | 202.403167 | 810.790750 |
| Attention3 | 405 | 1 | 77.464875 | 83.588458 |
| Attention3 | 405 | 2 | 75.602333 | 79.624125 |
| Attention3 | 405 | 3 | 78.242125 | 86.729083 |
| Attention3 | 1873 | 0 | 332.529292 | 363.557417 |
| Attention3 | 1873 | 1 | 332.398709 | 364.168791 |
| Attention3 | 1873 | 2 | 329.029542 | 337.044250 |
| Attention3 | 1873 | 3 | 325.188250 | 338.223500 |
| Attention3 | 1873 | 4 | 332.704875 | 337.805500 |
| Attention3 | 3514 | 1 | 627.426750 | 627.586750 |
| Attention3 | 3514 | 2 | 622.856833 | 652.146208 |
| Attention3 | 3514 | 3 | 619.551583 | 626.671875 |

## Memory and object identity

Initial active memory was6194253296 bytes. Maximum released active growth over that pretrace baseline was66 bytes, with maximum active peak7136593188 bytes below the device recommended working set12713115648 bytes. The largest recorded released allocator cache was1098635476 bytes. The selected cache-limit setting stayed1073741824 bytes throughout; a cache limit setting is not a guarantee that every observed allocator value is at most that number. No allocator clearing or cache-policy change was made. This bounded two-block sequence shows no resident decoded-weight growth; it does not qualify all32 blocks under real requests.

Initial parameter-tree validation passed for all1260 backbone arrays. After all36 output comparisons, the final assertion that every parameter-array object was identical to its precompile object failed. The filter therefore exited1, after preserving all planned samples. `filter-error.json` and `filter.log` retain that failure. The final parameter names still matched. The process ended before recording which specific target handles differed; no claim about their exact set is made.

`alias-probe.py` then reproduced the captured-state identity behavior in one CPU-only4x4 linear call, with no target model load or request. The layer's weight object changed identity after `mx.compile(layer.__call__, inputs=layer)`, while weight values and outputs stayed exactly equal. This supports a capture/marshaling explanation for the identity failure. It is not evidence of altered checkpoint bytes. The TASK requires original parameter objects, so the tested boundary does not satisfy that invariant. No alternate wrapper or second performance draw was attempted. `filter-summary.json` was computed afterward from the original saved rows, because the final assertion prevented the filter's normal summary write.

## Runtime and request accounting

All target work used `/Users/haiyan/Documents/Infinity/Agent4Kernel/clef-flash-env` and the pinned model directory `/Users/haiyan/Documents/Infinity/Agent4Kernel/models/clef-flash-4bit-b5adbe2`. The unchanged environment validator and stock loader verified the package payloads, hardware and model assets before the filter. The inherited dispatch visibility remained CUDA_VISIBLE_DEVICES=0; the hardware is Apple M1 Pro16GiB, not CUDA. No packages or site-packages were changed.

The target filter ran once through `python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- python ../archive-main/campaigns/clef-flash9b-m1pro-mlx-12h-20261010/bootstrap/run-bounded.py --seconds 600 -- python runs/clef-decoder-block-compile-v2/filter.py`. PATH selected the pinned Clef Python and retained system directories. Timeout began after lock acquisition. The process is terminal with exit1 from the final alias assertion, not a timeout. The CPU alias probe also used the lock and a60-second external bound. There is no broker job ID because this is the dispatched local Metal lane. Load at filter start was5.19/6.65/6.70 on8 logical CPUs; shared-lock exclusion does not remove desktop or thermal noise.

Full-model requests: worker0/16, verifier0/4, total0/20. The canonical round ledger and its head file are absent, as checked by the audit. There was one target weight load,72 isolated block calls, and one small CPU compiler probe. The frozen542 originals were neither recollected nor overwritten. Real-request output comparisons, semantic reviews, unchanged quality bars and corrupt-output controls remain unrun. They are not relabeled as passes. TASK explicitly requires gate n/a after a filter STOP.

## Recipes and verification

`compile-fusion-of-parity-mandated-seams=DID_NOT_HOLD`: it prompted the complete boundary, cast preservation, explicit inputs and post-execution memory/identity checks. The exact output transfer held, but useful completed-work gain did not. This target has no established parity-expanded pointwise seam or dispatch-bound condition. `torch-compile-fusion-reopens-graph-replay-stop=NOT_APPLICABLE`: it helped distinguish compilation from replay; no PyTorch, Inductor, epilogue-fusion or numerical result transfers to this MLX target. The reusable captured-state identity diagnostic is drafted in `recipe-transfer.md` for manager curation of the existing recipe. No new recipe is justified by noisy timing alone, and recipe source edits are outside this engine.py-only contract.

The generic smoke command failed in the pinned Clef venv because PyTorch is absent. Its full log is `smoke-target-env.log`. The unchanged generic smoke passed before the edit, on the candidate and after restoration using the existing supervisor reference interpreter `/Users/haiyan/Documents/Infinity/Agent4Kernel/qwen-tts-env/reference-venv/bin/python`; these are `smoke-before.log`, `smoke-candidate.log` and `smoke-final.log`. Clef CPU contract smoke passed in the pinned Clef venv. No package was installed to repair the generic environment. The source guard passed against the exact dispatch base. The strict task contract compiled successfully. `completion-evidence.json` proves that the final executable AST equals base, the only committed path is engine.py, all planned raw output pairs are finite and exact, and the model request count is zero.

## Supervisor archive action

RESULT.md and all runs/** files are untracked. The72 output tensors occupy1138762752 bytes, exceeding the default134217728-byte archive limit. They have also been copied without alteration to `/Users/haiyan/Documents/Infinity/Agent4Kernel/EngineTailor-artifacts/clef-decoder-block-compile-v2/outputs`. `EXTERNAL-ARTIFACTS.json` is the repository's schema-v1 absolute-path/size/SHA256 manifest, built and verified against all72 external files using `orchestrate.external_evidence --verify-files`.

The worker addendum forbids the worker from moving or deleting runs artifacts, so the original local tensor copies remain present. Before archive.sh, the supervisor must verify the external manifest again, then remove only the duplicate `runs/clef-decoder-block-compile-v2/outputs/*.npy` copies under its artifact ownership. Preserve the external objects and manifest. The sample JSONL paths map by filename to that manifest; `audit.py` supports that external fallback. This is an archive preparation action, not permission to discard measurements or enlarge Git with raw tensors. The required worker_handoff outcome is recorded in `handoff.log`.

TASK-DONE clef-decoder-block-compile-v2
