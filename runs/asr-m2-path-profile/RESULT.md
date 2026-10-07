---
slug: asr-m2-path-profile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 1132.128775590864
metric_after: 1226.78217117831
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE;single-launch-bytes-set-the-bandwidth-roofline=HELD;vendor-gemm-reshape-problem-not-substitute-kernel=HELD;geglu-frontend-fusion-sm87-compute-floor=NOT_APPLICABLE;residual-add-norm-fusion=HELD;attention-decode-kernel-swap=NOT_APPLICABLE;sdpa-layout-dispatch=HELD;projection-weight-fusion=HELD;prefill-bucket-graph-capture=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD;host-constant-hoist-unblocks-denoise-capture=HELD;attention-tile-quantization-not-bandwidth=NOT_APPLICABLE;prestage-across-the-guard-drain=NOT_APPLICABLE;cross-backend-norm-rope-cast-parity=HELD
direction_id: asr-m2-path-profile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete unchanged-source baseline and two-pass actual-path diagnosis; source consumers and state barriers measured; no optimization candidate or source gain.
direction_evidence: RESULT.md,runs/asr-m2-path-profile/context-1.json,runs/asr-m2-path-profile/context-2.json,runs/asr-m2-path-profile/diagnostic.json,runs/asr-m2-path-profile/analysis.json,runs/asr-m2-path-profile/provenance.json,runs/asr-m2-path-profile/semantic/receipt.json
direction_reopen_trigger: Separately registered follow-up with a prospectively fixed causal measurement or source candidate, calibrated paired anchor and independent confirmation; retain all prior controls.
calibration_status: unresolved
summary: Sixty stock rows and two complete diagnostic suite passes collected on immutable dispatch HEAD; smoke, numerical gate, corrupt control and six frozen-original reviews pass.
---

# ASR M2 actual-path diagnosis

Completed this **read-only diagnostic task with STOP / TESTED_STOP / MEASURED_STOP**. Zero source candidates were authorized or tried. The two headline values are separate unchanged-source stock contexts, not before/after source arms. No speedup, calibration acceptance, runtime integration, frontier closure, final source qualification or target delivery is claimed.

HEAD remains **67687ffbc7423bbaa5fc6eb2362d3e7c0c711c2b**, dispatch tree **fa57b9ce8f77d836ca5d532ad8d7bd7a6db120dd**, branch `task/asr-m2-path-profile`. Tracked/index state and the exact dispatch-base diff are clean. No source, recipe, oracle, gate, benchmark, suite, frozen corpus, installed environment or knowledge repository was edited; **no commit was made**, as the bounded TASK explicitly requires unchanged HEAD and no commits. Root RESULT.md and runs/** remain untracked for supervisor collection. A new maintained variant or recipe would contradict this measurement contract.

## Contract, decision protocol and collection

Read .task-contract.json before TASK; trusted-main REPLAN-20261007-THREE-CONTROLS.md and OWNER-METAL-KERNELWIKI-20261007.md; docs/PHILOSOPHY.md, docs/ARCHITECTURE.md; recipes/INDEX.md, EXPERIENCE.md and every one of the fourteen declared recipes; skills/enginetailor-profiling/SKILL.md; installed Metal KernelWiki skill, knowledge README/workflow and measurement guidance. Recipe hashes are in provenance.json. Canonical intake path/hash/selected ids stay targets/qwen3-asr-17b-m2-bf16-offline-v1/ecosystem/intake.json / 65969b9bd717f85fc53c0d6c0acd777c8207e6d41e5713232bfa3d0e5c4828c0 / mlx,sglang-omni. No newly discovered dependency was admitted.

Memory → evidence: preserve the three failed controls and use stock synchronized phase envelopes as diagnostic starting evidence. Hypotheses: actual QKV/MLP complete consumers and changing KV state may expose bounded future compiler/projection work; repeated per-layer scalar drains would indicate host-control overhead, whereas one required output drain per prediction cannot be deleted under this contract. Setup versus request lifetime and case position might explain different regimes but require causal controls. Try: two exact stock CLI contexts, then one uninstrumented full-suite warmup and two bounded observation passes through original Engine/Session/modules. Judge: real consumers and growth were observed; per-layer scalar-drain speculation did not hold. Missing device attribution and unresolved calibration prevent a source-gain claim. All decisions stay with this task; no self-dispatch occurred.

Pinned target: Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16, Apple M2 applegpu_g14g, one Metal GPU, 17179869184 unified-memory bytes, macOS15.7.3. Venv `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv`, Python3.12.14; actual versions MLX/MLX-Metal0.31.2, Torch2.12.1, Transformers4.57.6, qwen-asr0.0.6, NumPy2.4.3. Model dir `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B`; only dispatch-owned CUDA_VISIBLE_DEVICES=0 retained. This is a Metal target; no CUDA probe, scheduler or device selection was substituted.

All model-bearing commands were serialized under `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`. Stock contexts and diagnostics used `python -m orchestrate.lock_run`; numerical gate/control each used that entry; trusted-main semantic_compare.py owned the same explicit lock itself. No nested locks, concurrent model loads or idle service remain. `contexts.py`, `diagnostic.py` and `checks.sh` retain exact reproduction commands. Model runtime imports resolve from this task worktree, recorded in diagnostic.json/source_binding and analysis.json source hashes. Evidence helpers exist only under runs/asr-m2-path-profile/.

## Authoritative stock contexts and unresolved timing

Exact command, twice in separate process/single-Engine contexts: `python -m enginetailor.models.qwen3_asr.bench --variant=candidate --repeats=5`. The registered benchmark alone owns request timing, complete trajectory prediction checks, alternate forward/reverse suite order, full-suite warmup, medians and equal-language geometric mean. All thirty rows in each context remain in context-1.json/context-2.json and complete logs. No operation hooks were active in those processes. External CPU host observers ran at ten-second boundaries; they are recorded observer overhead and cannot prove isolation.

| Observation | Context1 | Context2 |
|---|---:|---:|
| Primary equal-language geomean ms | 1132.128775591 | 1226.782171178 |
| Complete measured case rows | 30 | 30 |
| Peak MLX memory bytes | 4307249672 | 4307249672 |
| External process lifetime s | 62.799979 | 66.174339 |
| Start through first emitted measured row s | 20.428476 | 19.556278 |
| Audio-preparation raw-total wall share | 0.997% | 1.136% |
| Encoder + LM prefill raw-total wall share | 22.787% | 26.910% |
| Decode raw-total wall share | 76.216% | 71.954% |

Shares are sums over all raw rows, not a decomposition of the geomean or device-busy share. Median TTFT plus median decode need not equal median request latency. Context2/context1=1.083606563, +8.360656%; identical source and workload. Every raw sample, suite slot, order, preparation/TTFT/decode and descriptive association is in analysis.md/analysis.json without trimming or normalization.

| Case (prompt/output) | Context1 median request ms | Context2 median request ms | TTFT ratio2/1 | Decode ratio2/1 |
|---|---:|---:|---:|---:|
| qwen-zh (73/8) | 558.988916 | 686.105833 | 1.559676 | 1.017196 |
| funasr-zh (90/12) | 779.311500 | 806.009417 | 1.053816 | 1.013989 |
| wenet-aishell-zh (74/7) | 498.214375 | 540.616500 | 1.116445 | 1.038275 |
| qwen-en (214/45) | 2669.758125 | 2804.041292 | 1.238850 | 1.008986 |
| whisper-jfk-en (161/27) | 1728.992333 | 1853.819750 | 1.223708 | 1.038925 |
| wenet-librispeech-en (132/36) | 2101.742250 | 2193.473041 | 1.273662 | 0.999767 |

Context1 qwen-zh forward slot0 versus reverse slot5 request medians558.989/556.135ms; context2 they are690.995/618.713ms, while decode347.946/346.132ms. Opposite-sign/order associations also occur in other cases; three forward versus two reverse repeats are unequal groups. These observations support a **separately registered, fixed-source, counterbalanced case-order/model-owner/setup control with TTFT/prepare/decode retained**, and host-memory observations aligned to setup and each request. They do not prove order bias. This task does not collect that control or a fourth formal calibration.

## Comparison with every archived control

Read complete analysis files and all40 arms/240 measured case rows from **each** prior control, plus each canonical stock five-repeat baseline. Source bindings match the dispatch source. Their paths/content hashes, all criteria, every case ratio, quartets and unselected phase summaries remain in analysis.json. Earlier compiled contracts/data/verdicts are unchanged.

| Archive regime | Stock primary ms | Label A aggregate ms | Label B aggregate ms | B/A | Calibration |
|---|---:|---:|---:|---:|---|
| asr-m2-aa-calibration | 1160.902906 | 1566.546022 | 1638.341265 | 1.045830280 | FAIL |
| asr-m2-aa-persistent-process | 1188.185617 | 1681.204626 | 1734.520301 | 1.031712782 | FAIL |
| asr-m2-aa-resident-engines | 1162.387927 | 1567.098987 | 1586.016921 | 1.012071946 | FAIL |

The first fails all three unchanged criteria; persistent-process passes only the log90% interval; two resident Engines pass interval/aggregate but fail qwen-zh and funasr-zh case bands. Current stock contexts lie around the prior stock regime, below the historical arm-label aggregates, yet themselves differ8.36%. No isolated causal or source-speed comparison follows across these regimes. The prior resident record reports8.152GB active parameters,9% free-memory observation and load1-minute5.85–22.01; this task's one Engine holds4,076,104,960 parameter bytes and both canonical peaks are4,307,249,672 bytes.

External context host observations include full ps/RSS reports, load, vm_stat and swap. Context1 one-minute load3.499–4.354 and context2 3.538–3.910; free-memory samples vary24–73% and25–65%, including before/after lifecycle boundaries. Context1 swap usage9428.12→10233.69MiB; context2 10233.69→10145.69MiB. System cumulative swap-in/page-in/compression deltas are retained; context1 swapouts+57192 pages versus context2 zero, while both have substantial compression/decompression. These are system counters, with unknown GPU thermal/frequency, physical page attribution and non-cooperating applications. They do not prove GPU quiescence, memory causality or a removable paging cost. No unrelated app, memory/thread/compile/power limit or environment was changed.

## Setup, original path and phase boundaries

In the separately instrumented process, original corpus validation **9.314564s, original Engine/processor/weight construction **1.456671s, then the unchanged trusted measure_case full-suite warmup **9.484597s. Validation recomputes official CPU inputs and verifies checkpoint/asset hashes; Engine loads/evaluates one BF16 model and checks tied-head equality. These exact setup timings are outside request timing and come from the diagnostic context, not per-stage instrumentation of either canonical CLI. The stock first-row elapsed observations include setup/warmup plus the first request; they do not independently isolate those components.

Process owns one Engine/weight set; every new Session creates28 fresh request-owned KV caches. No request or answer is cached across cases. Official CPU preparation remains reference.prepare_inputs → qwen_asr.normalize_audio_input → official chat/tokenizer/Whisper features and CPU NumPy outputs. Session casts trimmed features to BF16, executes audio tower, inserts its embeddings, and calls all text blocks then last-row norm/tied head/argmax/item. All casts, masks, operations and supplied teacher tokens stay original.

Pass1 counted actual calls/shapes/source transitions and lazy construction return, with no leaf completion drains added. Pass2 preserved the same operations but evaluated input arrays before selected original complete consumers, evaluated their outputs, and synchronized the default stream. Selected text layers0/13/27 and audio layers0/11/23 expose representative complete consumers; all layer/native-call counts and cache states cover the full actual trajectories. The trusted Session prediction scalar boundaries remain present. Wrapper/trace/JSON-metadata costs are inside diagnostic walls. Leaf/parent walls are nested and **not additive device time**; pass1 return time is not completion. No capture or compiled executable was created.

| Pass2 case | CPU prepare ms | Audio tower complete ms | LM prefill complete ms | Full prefill ms | Full decode ms |
|---|---:|---:|---:|---:|---:|
| qwen-zh | 11.700708 | 94.923292 | 176.258625 | 272.309166 | 415.542248 |
| funasr-zh | 3.746334 | 95.461459 | 192.618416 | 289.185500 | 772.552583 |
| wenet-aishell-zh | 5.577417 | 80.312958 | 182.231084 | 263.940542 | 403.660500 |
| qwen-en | 16.261625 | 192.805792 | 345.503959 | 539.631125 | 2801.873999 |
| whisper-jfk-en | 27.440792 | 345.422167 | 277.058542 | 623.821417 | 1585.374666 |
| wenet-librispeech-en | 7.560667 | 136.763667 | 289.335875 | 427.518166 | 2129.094415 |

Raw pass1 and pass2 rows, every decode-step wall, input/output shape/dtype observations, construction/return/tail waits and all cache updates are in diagnostic.json; analysis.md retains complete derived tables. Both diagnostic prediction sets independently satisfy the trusted score134/135. Observed physical strides/contiguity are null: installed mlx.core.array exposes shape/itemsize/size but no public stride or allocation-identity accessor. Logical layout/source transformations are recorded below and cannot prove zero-copy.

## Actual calls, shapes and layout

Counts below are **per complete suite pass**, identical in both passes. Native function calls are API reachability, not GPU launch/kernel counts. Text prefill comprises6 forwards; decode129 forwards over the fixed trajectories. Audio uses9 grouped window forwards through24 layers, preserving window boundaries.

| Reached operations | Audio encoder | LM prefill | Decode |
|---|---:|---:|---:|
| Linear calls (excludes tied as_linear) | 1314 | 1176 | 25284 |
| Native LayerNorm | 438 | 0 | 0 |
| Native RMSNorm | 0 | 678 | 14577 |
| Native RoPE | 0 | 336 | 7224 |
| Native SDPA | 216 | 168 | 3612 |
| Compiled GELU / compiled SiLU | 240 / 0 | 0 / 168 | 0 / 3612 |
| Residual add operations, source-derived | 432 | 336 | 7224 |
| Tied last-row as_linear / argmax | 0 / 0 | 6 / 6 | 129 / 129 |

Residual operations are two original residual expressions per dynamically observed concrete layer call; raw Python line transitions revisit multiline expressions and overcount expressions (audio864, prefill504, decode10836). Those raw counters remain preserved and are not relabeled as operation or dispatch counts.

Text:28 layers, width2048, MLP6144; Q projection2048, K/V1024 each, reshaped BLHD and transposed BHLD; Q/K native RMSNorm over D128 then two original NeoX RoPE calls at Python cache.offset. Prefill observed Q[1,16,L,128], K/V[1,8,L,128] for L73/90/74/214/161/132 with string causal mask. Decode Q[1,16,1,128], live-prefix K/V[1,8,offset,128], maskNone, offset ending80/101/80/258/187/167. Native GQA is used without K/V head tiling. The exact tied head sees[1,1,2048] and returns[1,1,151936], then the last row is selected; no full-prompt LM-head work exists to remove.

Audio:24 layers,width1024,H16,D64; observed 4D BF16 attention window lengths55,72,56,92,104,39,10 with no cross-window attention. Source projections reshape BLHD→BHLD; SDPA output transposes back before projection. Conv weights retain the reviewed OIHW→OHWI load conversion; ordinary MLX Linear uses stored [N,K] weight transposed into matmul/addmm. GELU is already compiled in installed MLX, just as SiLU is; these baseline helpers are not new optimization wins. Shape evidence corroborates downstream projection output widths, while aggregation of some identical-input Linear shape signatures means per-site output layout is also resolved through the original source and downstream norm/activation/cache observations.

## KV ownership, growth and byte evidence

Both passes record3,780 updates, all28 layers at135 predictions, for7,560 total. Each request begins offset0 with no arrays. Prefill reaches two original zeros per layer, initializes capacity256 and performs original slice assignments. Every decode appends one supplied token and returns `self.keys[..., :offset, :]` / corresponding values. All prefill allocations and the long-English growth path are reached; they are not hypothetical.

At qwen-en decode step43, every layer is observed at offset256/capacity256 before append, then offset257/capacity512 after original zeros + concatenation + slice assignment. Step44 ends offset258. One 256-capacity K+V pair is1,048,576 logical bytes per layer,28 layers=29,360,128 bytes (28MiB). Growth makes capacity58,720,256 bytes (56MiB); final258-token live payload is29,589,504 bytes. The source growth expression concatenates old256-token K/V prefixes with a256-token zero extension: old-prefix logical payload29,360,128 bytes, same-size extension. This is a logical source copy/reallocation opportunity, **not measured DRAM traffic, physical copy volume, allocator latency or alias proof**. Python ids, logical nbytes and construction intervals cannot settle those questions; source-selected arrays may be lazily optimized. No rotating/truncated/quantized cache or prefix reuse is admissible in this fixed protocol.

Raw cache events include per-layer owner, before/after offset/capacity/object ids, append/returned shapes,dtypes,logical bytes, construction return and growth detection. Complete selected attention consumers include original KV write and returned live-prefix lifetime costs. These data support state-specialization follow-up after calibration; missing physical copy analysis remains unknown rather than zero headroom.

## Three distinct compilation scopes

Installed0.31.2 signatures/source in provenance.json and diagnostic.json are authoritative: mx.compile takes array/tree arguments and explicit captured input/output trees; captured non-array leaves are ignored. Shape/dtype/input-rank changes can specialize/recompile; shapeless cannot repair Python first-shape branches. mx.fast.rope accepts int or scalar/vector array offset, and mx.slice_update accepts array-valued start_indices. Installed SDPA has no force_fused argument; no newer0.32.3 flag is injected.

| Scope | Pure tensor boundary and reached consumer | State/shape barrier and concrete disposition |
|---|---|---|
| Local operator / MLP | Already compiled SiLU and GELU; candidate-only pure original `down(silu(gate(x))*up(x))` could receive x plus immutable weights or close over the fixed instance, with a tensor output | Preserve BF16 intermediate rounding, separate vendor GEMM outputs and split/layout costs. Native fast norm/RoPE are already selected. Whole-MLP compilation and residual/norm composition remain source-feasible, unimplemented and unmeasured as candidates. |
| Complete decoder block | Hidden[1,1,2048], full K/V buffers and tensor offset/valid length in; final hidden, full updated K/V and next offset out, with original QKV→norm/RoPE→cache→SDPA→residual→norm→MLP→residual order | Current Session passes mutable cache objects, Python integer offsets, assignments and dynamically sliced live prefixes; growth and varying key lengths cross256. Keep ownership/growth publication outside a prospective pure boundary or prove explicit array-state replacement. Fixed-capacity masking must preserve exactly the live prefix and no padded contribution. Existing APIs are supporting source evidence, not a successful block compile. |
| Complete decode step | Teacher token tensor→embedding→all28 explicit-state blocks→last-row norm→tied head→argmax; prediction plus56 K/V outputs and offsets | Current method creates host teacher-token arrays, mutates cache objects and returns int(item). Growth/shape specialization must be covered across every real trajectory. Real generation depends on prior prediction and EOS; the benchmark loops/required drains cannot be changed. Keep required host output outside a prospective compiled tensor function while inside unchanged request timing. No full-step compilation/replay was attempted or qualified. |

Local scope does not close block/full-step scope. Missing CUDA is not a graph-disposition argument. Python state mutation and changing live-prefix sizes are concrete design constraints, not proof of compiler impossibility. Current timing variation must be resolved under a separately registered paired protocol before any of these can be admitted. No startup/JIT amortization, compiled memory cost, new logits/cache correctness or speed result exists for a candidate.

## Complete sibling/activation consumer opportunity and drains

All source-selected sibling calls share original hidden input. Original gate/up outputs remain[1,M,6144], nn.silu(gate) returns before its multiply with up, and the product's original down projection returns[1,M,2048]. Pass2 measures the **complete original front-half into the live down input** and the **complete original MLP through down output**, with input materialization outside each enclosing interval. QKV prefix measurements include projection, per-head norm, reshape/transpose and both RoPE outputs before original cache update; enclosing attention also includes KV, SDPA, output transpose/projection. This preserves consumer lifetime/cast/layout costs and avoids a leaf-GEMM-only recommendation.

| Selected layer | Decode MLP front median ms (n129) | Decode complete MLP median ms (n129) | Decode QKV/norm/RoPE prefix median ms (n129) | Decode complete attention median ms (n129) |
|---|---:|---:|---:|---:|
| 0 | 0.891833 | 1.464583 | 0.633792 | 1.149833 |
| 13 | 0.915958 | 1.472042 | 0.694250 | 1.202958 |
| 27 | 0.911209 | 1.481625 | 0.689917 | 1.191083 |

Per-phase,per-layer full min/median/max and every raw interval are preserved, including all six actual prefill lengths. These are measured reachable consumer envelopes sufficient to justify a **bounded complete-consumer compiler or sibling-projection follow-up**, after a valid calibration anchor. They do not estimate recoverable gain: selected synchronized boundaries disturb schedule; regions overlap; no alternate implementation, measured transfer-size regime, DRAM counters, instruction path or frequency exists. In particular, no bytes/bandwidth roofline or multiplication of isolated timings into an E2E savings claim is made. Extra weight storage, split-view normalization, BF16 reduction changes and capacity/mask output lifetime remain candidate costs that a future task must measure and gate.

Each pass reaches six sinusoidal_positions(13,1024) calls: twelve float32 aranges, six exp/sin/cos sets and concatenations followed by the original BF16 cast; the input tuple is invariant across these actual requests. The shape-only constant has a concrete source consumer; no isolated completed-time interval was collected, so its recoverable cost is **unknown**, not a graph blocker proven expensive. A follow-up may memoize the original callable/output with unchanged dtype/shape ownership; no formula rewrite or table cache was implemented here.

Exactly135 output `.item()` source-line intervals occur per pass (six prefill plus129 decode), **no per-layer scalar drains**. Pass1 decode item-line median49.465833ms; pass2 median0.217000ms because pass2 explicitly completes work earlier. Waiting moved across the diagnostic boundaries; it did not disappear. These source-line host intervals combine original completion and conversion; they cannot isolate GPU execution versus CPU blocking. Loader's tied-weight equality `.item()` is outside requests. Next-step embedding and EOS in actual generation depend on the prior predicted token, so that required output drain is not a removable constant. No independent pre-drain interval was evidenced for prestaging; frozen teacher-loop timing cannot be weakened.

## Profiler and precise unknowns

Actual tool discovery in diagnostic.json: xcode-select reports `/Library/Developer/CommandLineTools`; `xcrun --find xctrace` and `xcrun --find metal` both exit72 with unable-to-find-utility errors. Installed mx.metal exposes start_capture/stop_capture but no public device timestamp counter in its Python API. No capture export was substituted for analyzed shader timeline or executable graph replay. No additional kernel sweep or tool installation was authorized.

**Unknown:** GPU-busy/idle share, shader/dispatch identities and fusion, physical strides/aliasing, allocation and copy device costs, achieved transfer-size bandwidth, exact thermal/frequency state, paging causality, source candidate correctness/memory/performance. Missing hardware attribution does not close any mechanism. A bounded next device observation requires an available reviewed Metal profiling toolchain, actual-suite completion boundaries and source/shape mapping; it is manager-owned and not launched by this worker.

## Metal KernelWiki evidence and applicability

Installed skill `/Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/SKILL.md` and repository `/Users/haiyan-infiniai/Agent4Kernel/metal-kernelwiki` were read. Observed clean repository revision **3187b040f81d98873446cd7e9a8e1ea919eb802a** matches the owner pin; skill SHA and installed-source hashes are in provenance.json. Executed actual query `MLX compile KV cache async` (successful relevant hit, first mlx-kv-cache) then `get measurement`, `get mlx-execution`, `get mlx-kv-cache`, `get mlx-async-evaluation`, each --follow-sources. Exact commands/output and applicability receipt are under metal-kernelwiki/.

| Pages and registered source IDs | Version/device/workload/evidence scope | Used or rejected mechanism on this M2 path |
|---|---|---|
| measurement; mlx-execution / mlx-lazy-evaluation, mlx-eval-api, mlx-synchronize-api | Official documented lazy/eval/default-stream mechanisms; registered live MLX0.32.3 metadata, checked2026-10-07 | Installed0.31.2 signatures and actual completed output govern local collection. Kept load/warmup outside trusted request timing; retained construction versus tail wait and all raw samples. No global-stream or quiescence claim. |
| mlx-execution / mlx-compilation, mlx-compile-fusion-0312, mlx-lm-swiglu-0313 | Official docs0.32.3 and source-reported v0.31.2 compiler/v0.31.3 MLX-LM helper; no installed shader analysis | Inspected actual0.31.2 compile, array offset/slice-update and already compiled nn.silu/GELU. Assessed three tensor/state scopes. Fusion eligibility or a compiled primitive is not whole-step success; no compiler implementation or gain is transferred. |
| mlx-kv-cache / mlx-fast-kv-cache, mlx-cache-code, mlx-generate-code, mlx-lm-readme | Documented live0.32.3 guide and source-reported mutable MLX-LM main; other cache ownership/defaults | Identified this target's own256-step request KV, observed growth and live-prefix consumers. Did not apply MLX-LM rotating/max-size defaults, prefix reuse, quantization or a CUDA-specific256/cuDNN condition to Metal ASR. |
| mlx-async-evaluation / mlx-async-eval-api, mlx-eval-implementation-0312, local-mlx-boundaries-20261007 | Documented live API, source-reported v0.31.2 scheduling; locally measured model-free M4/MLX0.31.2/macOS27.0 probes with dependent/independent workloads | Required tail completion and operand-dependency reasoning. Observed one scalar result wait per prediction, not per-layer synchronization. No async schedule change or M4 ratio is adopted. |
| measurement / apple-mlx-m5-research; mlx-execution / local-mlx-m4-r1, local-mlx-residual-rms-20261007, local-mlx-custom-rms-20261007, local-mlx-rope-qk-20261007, local-mlx-swiglu-20261007 | M4/M5 external study and model-free local M4/MLX0.31.2/macOS27.0 primitive observations, not M2 ASR qualification | Retained scope and rounding/layout cautions. No external unpublished artifact replay, M4/M5 speed transfer, shader count or model-qualification claim. |

Registered source URLs are retained in full in the page logs: [MLX lazy evaluation](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html), [compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html), [fast KV guide](https://ml-explore.github.io/mlx/build/html/usage/kv_cache.html), [v0.31.2 evaluation implementation](https://github.com/ml-explore/mlx/blob/v0.31.2/mlx/transforms.cpp), [v0.31.2 compiler fusion source](https://github.com/ml-explore/mlx/blob/v0.31.2/mlx/compile.cpp), and mutable [MLX-LM cache source](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py). These are registered context, not a claim of newly browsed or replayed evidence. Versioned upstream C++ is not shipped in the installed wheel; local binary dispatch correspondence remains unverified.

Relevant external unpublished artifact_refs retained in registered logs include `2026-10-07-mlx-m4-r1/validation/results.json`, `2026-10-07-mlx-boundaries/summary.json`, `2026-10-07-mlx-residual-rms/derived/summary.json`, `2026-10-07-mlx-custom-rms/derived/summary.json`, `2026-10-07-mlx-rope-qk/derived/summary.json`, `2026-10-07-mlx-swiglu/derived/summary.json`, and cache-specific `2026-10-07-mlx-qvm-cache/results-summary.json` / `2026-10-07-mlx-quantized-attention/derived/summary.json`. They are logical external references; this task did not possess or independently replay them. Retrieval structure is evidence custody, not authority over numerical, semantic or paired timing admission.

## Every declared recipe

HELD below identifies the stated structural or measurement lesson actually applied; it never means an unimplemented optimization passed. NOT_APPLICABLE identifies the recipe's original precondition mismatch; translated remaining MLX mechanisms stay open. No DID_NOT_HOLD optimization verdict is fabricated when zero source candidates were permitted.

| Recipe | Outcome | Target-specific evidence / changed preconditions |
|---|---|---|
| compile-fusion-of-parity-mandated-seams | NOT_APPLICABLE | The recipe repairs explicit parity-mandated norm/RoPE chains. This seed reaches native fast RMSNorm/RoPE instead; no such chain is present. Local MLP, explicit-state block and whole-step compilation remain separate open scopes; M1/M4 gains and old effect-size floors do not transfer. |
| single-launch-bytes-set-the-bandwidth-roofline | HELD | Used its measurement discipline: no measured M2 transfer ladder or DRAM traffic exists, so logical weight/KV bytes are not a bandwidth roofline. No B200 intercept, slope, datasheet peak or copied percentage is used to admit a consumer. |
| vendor-gemm-reshape-problem-not-substitute-kernel | HELD | Actual text Q/K/V and gate/up sibling calls share each original input; selected complete consumers are measured. This holds the structural candidate precondition, not the CUDA bandwidth explanation or a fusion gain. MLX reduction, split layouts, prefill/decode and ownership need a separate trial. |
| geglu-frontend-fusion-sm87-compute-floor | NOT_APPLICABLE | This is M2 SwiGLU and compiled MLX GELU, not the measured SM87 GeGLU large-M compute floor. No local calibrated peak or activation-only device share was collected, so the Orin floor cannot close the front-half direction. |
| residual-add-norm-fusion | HELD | Concrete layer calls reach both original residual additions and following norms in prefill/decode. The adjacency is real, while exposed dispatch gaps and a preserved-BF16 fusion gain remain unknown. Native fast RMSNorm is already selected; launch-count savings are not assumed linear. |
| attention-decode-kernel-swap | NOT_APPLICABLE | Short B1 context is shared, but the ANTI CUDA-graph/host-kv-length backend precondition is absent on eager MLX. Actual native 4D GQA is reached; its device critical share and replacement benefit are unknown. This does not authorize a Metal swap or import CUDA kernels. |
| sdpa-layout-dispatch | HELD | Observed audio and text attention use 4D BF16 Q/K/V with native GQA Hq16/Hkv8 and no pre-tiling. Source mask/layout rules are preserved. Physical strides, fallback choice, shader identity and fused dispatch remain unknown; the B200 speed ratio is not transferred. |
| projection-weight-fusion | HELD | Reached separate Q/K/V and gate/up projections, downstream Q/K norms/RoPE, cache writes, and full MLP consumers on actual M1 decode and six prefill lengths. Complete-consumer measurements justify bounded follow-up after calibration; widening N may change BF16 reduction/layout and is not a proven win. |
| prefill-bucket-graph-capture | NOT_APPLICABLE | No CUDA capture or fixed-address graph is selected. Prompt lengths, fresh KV and audio windows differ. Translated MLX local/block/full-step boundaries are explicitly assessed below; they need state/shape specialization, startup accounting and numerical/E2E qualification. |
| native-fragment-reachability-gates-fuse | HELD | Used actual phase-split module/native-call counts rather than flags: audio-only GELU/LayerNorm, text prefill and decode norms/RoPE/SDPA/MLP, and tied head are reached on their named phases. Counts prove consumers, not device launch count or an additive savings ceiling. |
| host-constant-hoist-unblocks-denoise-capture | HELD | Observed six identical (13,1024) audio sinusoidal constructions per suite pass, each reaching two aranges plus exp/sin/cos. Shape-only memoization is source-feasible and must call the original with the same FP32-to-BF16 seam. Its removable completed-time interval was not isolated; one required output drain per prediction is retained. |
| attention-tile-quantization-not-bandwidth | NOT_APPLICABLE | No Metal shader tile, occupancy, instruction counter or achieved-transfer measurement exists. Source short-window shapes cannot establish the B200 binary mechanism or manufacture bandwidth headroom; no kernel sweep was performed. |
| prestage-across-the-guard-drain | NOT_APPLICABLE | The selected real generator needs the prior predicted token for embedding and EOS; no proven independent saturated body precedes that drain. The frozen benchmark has known teacher operands but its loop/drains are sacred. No removable independent interval or safe prestaging gain was measured. |
| cross-backend-norm-rope-cast-parity | HELD | Kept original cast, norm, RoPE, mask and cache order. The unchanged gate remains 134/135 and all six frozen-original answers are identical. The prior M1 norm/RoPE repair is not installed as an M2 optimization or proof of bit-exact new fusions. |

## Correctness and semantic evidence

Registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate`: **GATE PASS**,134/135=99.259259%; zh27/27=100%,en107/108=99.074074%, both meet unchanged98% floor. qwen-en step0 is the same baseline mismatch; other cases agree at every step. Separate unchanged `--control`: **CONTROL PASS**, corrupted actual predictions0/135. Complete logs bind source/suite/reference/snapshot hashes; every stock repetition and both diagnostic passes also passed the trusted numerical score. No numerical threshold or judge changed.

CPU smoke first PASS; final smoke PASS is required and retained in smoke-final.log. No source edits required implementation tests. Root-source clean/base comparison and task scope are separately checked by worker_handoff.

Trusted-main semantic_compare.py used runtime qwen3-asr-mlx, configured six-clip suite/snapshot and frozen original-output corpus, baseline67687ff/public and candidate67687ff/candidate. Originals were not regenerated. Complete pairs, raw text, token IDs, EOS, corpus/source/output hashes and receipt are in semantic/. Read **all six complete pairs** and record reviewer identity and per-case reason in semantic/review.json. `--check-review` produced **SEMANTIC REVIEW ACCEPTED** (semantic-check.log). All complete outputs are identical; the validator binds evidence/review, while judgment remains the named Codex worker's responsibility.

| Case | Status | Complete-pair review |
|---|---|---|
| qwen-zh | identical | Both complete statements that trading almost stopped are identical, including punctuation, every token and EOS. No new claim, omission or truncation. |
| funasr-zh | identical | Both complete welcomes to experience the speech-recognition model released by Damo Academy are identical. The organization, model, punctuation, every token and EOS are preserved; no entity change or omission. |
| wenet-aishell-zh | identical | Both complete Guangzhou real-estate intermediary association analysis fragments are identical. The original fragment is retained without added material, new shortening or an entity change; every token and EOS match. |
| qwen-en | identical | Both complete transcripts preserve the opening interjections, his initial-popularity negation, solo-music success negation, and success writing for others. The original awkward phrase but and is unchanged. All clauses, words, punctuation, tokens and EOS match. |
| whisper-jfk-en | identical | Both complete transcripts preserve both country/citizen clauses and ask not with its negation. Every word, punctuation mark, token and EOS matches; no reversal, omitted clause or new claim. |
| wenet-librispeech-en | identical | Both complete sentences preserve the first-sorrow statement and the contrast between loss of cotton and the fantasy, hopes and dreams built around it. Negation, wording, punctuation, all tokens and EOS match; no omission, contradiction or new truncation. |

## Terminal handoff and remaining frontier

The diagnostic collection satisfies its unchanged-source acceptance anchor. No runtime code exists to commit. RESULT and all raw evidence remain untracked, within archive limits, for independent supervisor verification/archive. HANDOFF READY is checked after this report's final marker; the worker claims no independent supervisor result or source integration. All model-bearing processes exited and Engine.close synchronized/released their weights. Evidence collection and analysis finished within the60-minute dispatch budget; no extension or additional formal calibration was taken.

Calibration remains unresolved; TTFT/setup/order/memory causality, physical cache allocation/copy, local/block/full-step compilation, complete projection/activation/fusion gains and hardware profiling remain manager-owned follow-ups. A future source experiment needs its own bounded registered contract, calibrated paired stability and independent confirmation plus the same gate/control/frozen-original semantic review. Neither this profile nor prior flat metrics declare saturation or abandon a hardware-supported direction.

TASK-DONE asr-m2-path-profile
