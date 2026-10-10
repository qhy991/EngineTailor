---
slug: clef-projection-dense-explore-r3
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: no runtime change retained; both local projection families failed the fixed timing filter
metric_name: screen6_geomean_request_ms
metric_direction: lower
cell: clef-flash9b-m1pro-text-b1-4k
gate_module: enginetailor.models.clef_flash.explore_gate
precision: mlx_affine_q4_g64
recipe_outcomes: bf16-gemm-nt-largek-sm87-cublas-fallback=NOT_APPLICABLE;single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE
direction_id: clef-continuation-same-precision-gemm
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Each fixed complete-consumer family improved only 3 of 5 timed pairs at T405, below the required 4, so both stopped before larger lengths.
direction_evidence: RESULT.md,runs/clef-projection-dense-explore-r3/summary.json,runs/clef-projection-dense-explore-r3/observations.json,runs/clef-projection-dense-explore-r3/saved-audit.json
direction_reopen_trigger: A separately authorized experiment needs evidence explaining the observed order dependence and a prospectively fixed protocol; no redraw of this task and no automatic reuse of the positive medians.
complete_model_requests: 0
numerical_acceptance: NOT_RUN
semantic_acceptance: NOT_RUN
request_performance_acceptance: NOT_RUN
summary: Both fixed projection families rejected locally; baseline source restored; zero complete-model calls and no acceptance claim.
---

Both families are TESTED_STOP under the preregistered local timing rule. There is
no surviving implementation to queue for evaluation. GDN and attention each had
three positive and two negative timed pairs at T=405; four positive pairs were
required. T=1873 and T=3514 are NOT_RUN because failure at any length stops that
family. The positive medians do not override that rule. No sample was omitted,
redrawn or replaced, and no threshold was adjusted.

Final commit `a751e33d96ab633e937686f9453c80ff40924cdc` is an empty lifecycle
commit after restoring the source. Its complete Git tree equals dispatch base
`ef0b4421f2ffef73dc40dda7a6384415fa799e39`, tree
`5b76972081c59fb89583753eb57e00f3db706acb`. This satisfies the required post-base
worker commit without retaining a rejected implementation or committing evidence.
The accepted per-call MLP and 1 GiB cache policy remain byte-identical. The attempted
engine and exact diff exist only in uncommitted evidence. RESULT.md and runs/**
remain untracked. No protected source, shared package or campaign binding changed.

The fixed target was `mlx-community/clef-flash-4bit`, revision
`b5adbe2c3a95200d4bf04a0727c8ec457157d5e1`, Apple M1 Pro with 16 GiB unified
memory, MLX 0.32.3, MLX-LM 0.32.0 and MLX-VLM 0.7.4. The pinned
`clef-flash-env` and `models/clef-flash-4bit-b5adbe2` were used. The dispatch lease
remained `CUDA_VISIBLE_DEVICES=0`. The task's full workload remains text-only,
serial batch 1, max_total_input=4096, truncate=False, complete raw probabilities.
This exploration did not execute that full workload.

Memory and evidence preceded the hypothesis. I read the current canonical
OBJECTIVE/PLAN, BASELINE-INHERITANCE, TASK-INTENTS, both historical MLP/cache
reports, POST-PROFILE-OPTIONS, recipe INDEX/EXPERIENCE and the two declared
recipes. The owner Metal KernelWiki at
`8e3f14dbc198a9379e55dee5a31938dde085101f` supplied measurement,
mlx-qmm-path-comparison and quantized-matmul-validation guidance. Source and
binding hashes are in [provenance.json](runs/clef-projection-dense-explore-r3/provenance.json).
The inherited gate's campaign binding problem remains outside worker authority.
No bypass prediction entry or gate invocation was used.

The inherited stock profile has SHA256
`eeaddc9c5c18ffe1a7d30ac7e3be1c3887a4b63ebaf1af43141e1c62a12e099b`.
It records complete GDN diagnostic totals of 868.906/3828.296/7849.426 ms and
full-attention totals of 246.202/1228.961/2417.724 ms at T=405/1873/3514.
These synchronized interventions nominate consumers; they are not additive
GPU shares, projection-only costs or calibrated recoverable ceilings. No
bandwidth or end-to-end speedup was inferred from them.

The hypothesis was that native per-call dequantization followed by BF16 dense
matmul could amortize conversion inside the remaining complete GDN/attention
consumers. It reused the original Q4/group64 values. Existing MLP and recurrence
trials were not repeated. Before candidate coding, one model load under
`/tmp/enginetailor-metal.lock` exposed the actual modules and saved
[inventory.json](runs/clef-projection-dense-explore-r3/inventory.json).
All selected projections are QuantizedLinear, uint32 packed weights and BF16
scales/offsets, affine mode, no additive bias.

| Family | Selected projection | Logical weight N x K | Full-model count |
|---|---|---:|---:|
| GDN | in_proj_qkv | 8192 x 4096 | 24 |
| GDN | in_proj_z, out_proj | 4096 x 4096 each | 24 each |
| Attention | q_proj | 8192 x 4096 | 8 |
| Attention | k_proj, v_proj | 1024 x 4096 each | 8 each |
| Attention | o_proj | 4096 x 4096 | 8 |

Small GDN in_proj_a/in_proj_b stayed packed. The diagnostic changed only the
call class of the existing selected projection objects, preserving all parameter
owners, paths and array identities. The complete upstream consumer remained
unchanged, including head dimensions, gate, norm, rotary and recurrence. The
candidate subclass called native dequantize inside every call, then matmul,
with the original post-matmul bias order if present. No new quantization,
compilation, concatenation, batching, custom MSL or retained decoded portfolio
was introduced. The temporary decoded weights total 128 MiB per selected GDN
consumer and 112 MiB per selected attention consumer by shape accounting.
Those totals are not peak-memory measurements.

[PREREGISTRATION.md](runs/clef-projection-dense-explore-r3/PREREGISTRATION.md)
was sealed before candidate execution, SHA256
`077c1fb28de0d506066946c849728979d31659b686c7f09e5bf89a9bf9894a47`.
It fixed complete consumers layers.0.linear_attn and layers.3.self_attn;
BF16 inputs [1,T,4096]; ascending lengths; seed formula; one first-use AB pair;
five timed pairs AB,BA,AB,BA,AB; and distinct values for every pair. A and B
received the same values within each pair. Inputs were synthetic normal data,
not captured model activations. Source-faithful cache=None produced GDN mask=None;
attention used the installed mask helper, text positions [3,1,T], and the
provider's optional rotary inputs. All outputs were evaluated and synchronized
inside each complete-consumer timer. Input preparation, checks and disk writes
were outside. No standalone projection timing replaced the consumer measurement.

| Complete consumer, T=405 | A median ms [min,max] | B median ms [min,max] | Median paired reduction | Positive pairs | Decision |
|---|---:|---:|---:|---:|---|
| GDN layer 0 | 39.075458 [35.230250,49.099750] | 31.763083 [29.078166,43.039542] | 19.241129% | 3/5 | TESTED_STOP |
| Attention layer 3 | 35.329417 [29.497000,40.993417] | 28.279459 [24.250333,38.829375] | 19.954923% | 3/5 | TESTED_STOP |

These are host completion intervals, not GPU kernel times or request timings.
First-use pairs are separate in [samples.md](runs/clef-projection-dense-explore-r3/samples.md).
Every AB timed pair favored B and every BA pair favored A. That order dependence
prevents a stable gain claim and is consistent with the failed fixed criterion.
The run did not isolate a causal explanation. Desktop processes were active;
load averages were about 5.9/6.3/7.2 on eight CPU cores before loading. The Metal
lock serialized cooperating jobs but did not isolate the desktop or control
thermal state. No profiler trace or calibrated device roofline was collected.
A new recipe or universal token threshold would overstate this evidence.

All 12 paired local comparisons passed the frozen diagnostic tolerances. GDN's
six complete output pairs, including first-use, were bit-exact. Attention's
largest pairwise max absolute error was 0.03125, largest mean absolute error
was 0.0000335014400, largest global relative L2 was 0.000816654673, and largest
per-token relative L2 was 0.004307650754. The fixed bounds were global and
per-token relative L2 <=1/128 and max absolute error <=max(1,maxabs(A))/64.
BF16 unit roundoff motivated those local diagnostic bounds; they are neither
model-quality thresholds nor a forward error guarantee. All outputs had the
required shape/dtype and were finite. CPU nibble unpack and BF16 rounding
matched native dequantization exactly on three fixed rows of every selected
projection. This is an arithmetic check, not a complete-model oracle.

Complete selected-consumer parameter hashes and every backbone/head parameter
identity were unchanged. B's maximum observed incremental peak over its
pre-call active bytes was 176865298 bytes for GDN and 166131624 for attention.
The corresponding A maxima were 42647572 and 42039208 bytes. Maximum absolute
B peaks were 6374444548 and 6363712494 bytes, below the device's 12713115648-byte
recommended working set. After releasing input/output graphs, active memory
was at most two bytes above the initial 6194253296-byte model baseline.
No B call added retained active bytes. The final active/cache values were
6194253298/224064770 bytes. This supports temporary decoded-weight lifetime
in this isolated draw, not the unrun final request memory guard. Raw per-call
before/after/released readings are preserved in observations.json; VM snapshots
are system-wide and do not identify a candidate-specific paging effect.

The complete run made one model load and 24 isolated consumer calls: two families
x six pairs x two arms. It made ZERO complete-model calls, including warmups,
activation capture, synthetic full forward, head composition, real requests,
gate/control, or benchmark requests. The canonical round ledger remains absent;
it was not initialized, reset or consumed. Numerical acceptance, semantic review,
request performance, independent anchor, corruption control and final qualification
are all NOT_RUN. The registered screen6_geomean_request_ms is unmeasured.
`gate: n/a` follows this explicit exploration contract; no GATE PASS is claimed.

The raw evidence contains 101 files, 270445032 bytes, stored externally under
`/Users/haiyan/Documents/Infinity/Agent4Kernel/experiment-artifacts/clef-projection-dense-explore-r3/`.
It includes selected complete-module parameters, every used input, full A/B
outputs, signed error arrays, positions and arithmetic checks. The compact
[raw-manifest.json](runs/clef-projection-dense-explore-r3/raw-manifest.json)
binds paths, hashes, sizes, shapes and storage/semantic dtypes. No raw array is
duplicated under runs. The CPU-only [audit_saved.py](runs/clef-projection-dense-explore-r3/audit_saved.py)
verified all hashes, regenerated all seeded BF16 inputs, recomputed complete
errors and both fixed rejection decisions. It passed without inference.
[REPRODUCE.md](runs/clef-projection-dense-explore-r3/REPRODUCE.md) documents saved
evidence replay and source reconstruction for a separately authorized task.

Generic smoke passed before the edit, with the attempted candidate, and after
restoration using qwen-tts-env/reference-venv/bin/python. Provider Clef smoke
passed before loading and after restoration with the pinned Clef Python under
the Metal lock. The provider child exited 0 within its 1800-second timeout after
lock acquisition. The protected-source guard passed with warnings-as-errors.
The recorded attempted source and probe are unchanged after measurement.

Both declared recipes are NOT_APPLICABLE to their literal CUDA mechanisms.
The sm87 large-K NT recipe prompted exact shape/layout inspection, but neither
its cuBLAS fallback nor Triton remedy transfers to this admitted MLX route.
The B200 bytes-per-launch recipe prevented a datasheet-based bandwidth ceiling;
no target calibration supports such a claim. Both informed measurement discipline,
not an asserted transfer or a new kernel candidate. No new recipe is drafted
because the observed order dependence has no demonstrated causal mechanism.

The tested families are rejected under this draw; the broader same-precision
GEMM direction is not declared impossible or saturated. Reopening requires a
separate authorized experiment with evidence explaining the order dependence
and a fixed prospective protocol. Neither a new slug nor a positive median
permits replaying this exhausted draw. Full-model evaluation additionally requires
the owner binding repair and its own legal request budget.

TASK-DONE clef-projection-dense-explore-r3
