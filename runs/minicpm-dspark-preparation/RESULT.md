---
slug: minicpm-dspark-preparation
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1668.5824294090064
metric_after: 1668.5824294090064
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-dspark-preparation
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact qualified no-draft source passes quality and all16 frozen-answer reviews; this read-only preparation admits no runtime or speedup.
direction_evidence: RESULT.md,runs/minicpm-dspark-preparation/measurement-summary.json,runs/minicpm-dspark-preparation/source-audit.json,runs/minicpm-dspark-preparation/semantic/review.json,runs/minicpm-dspark-preparation/draft-audit.json
direction_reopen_trigger: Manager registers a separately bounded native BF16 DSpark bring-up task after reviewed independent gate/guard adaptation; preserve these frozen originals and source-bound oracle.
summary: Read-only no-draft preparation with green registered gate/control,16 unchanged reviewed answers,80 primary samples,full EOS/profile evidence and strict official BF16 draft artifact audit; no source adoption or gain.
---

# Read-only preparation result

STOP is the TASK's successful measurement verdict, with default_on=false and
strategic_merge=false. No optimization source, judge, dependency, recipe,
suite, template or generation protocol was changed. HEAD remains the full
dispatch base `6247e326454e347f594ace9e0d3c2f1008d2ff4e`. Zero source candidates
were authorized. There are no worker-owned source changes to commit; creating
a commit would violate this measurement contract. RESULT.md and all runs
evidence remain uncommitted for independent supervisor verification/archive.
Worker results do not substitute for the supervisor's independent green archive.

Target: openbmb/MiniCPM5-2B revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, Apple M4 / 16GiB unified memory,
BF16 B1, agent-v1-b1-ctx4096-o256. Sixteen bilingual real requests have four
equal-weight categories; native non-thinking chat template, greedy generation,
fresh KV per request, EOS or max256, context<=4096. Generated code/tools remain
text. The v2 contract has no legacy warnings or unresolved parameter ambiguity.
Both baseline and selected candidate are explicitly variant=candidate; internal
public is the older rollback and was never used as this campaign baseline.

## Memory -> evidence -> hypothesis -> try -> judge

**Memory.** Consulted recipes/INDEX.md, EXPERIENCE.md and the required
`native-fragment-reachability-gates-fuse` recipe. Historical MiniCPM records
show selected full-step compilation shadows decoder-block calls and earlier
prefill/projection/storage trials require exact consumer and numerical evidence.
No previously rejected source trial was repeated. The recipe HELD as a
measurement discipline: flags/classes are not execution proof, and eager
fragment barriers cannot establish the selected compiled path's removable cost.
No numeric CUDA fuse ceiling transfers to M4 and no new recipe is warranted.
Consulted file hashes are in `consulted-evidence-manifest.json`.

**Evidence.** Read `skills/enginetailor-profiling/SKILL.md` and used the TASK's
MiniCPM selected-source tools; Qwen3, CUDA vendor probes, nsys and ncu do not
match this target. `source-audit.json` verifies all9 runtime hashes against the
seed audit, plus the exact trusted semantic/complete-answer/profile scripts.
Guard PASS and CPU smoke PASS before/after. The dispatch-supplied ecosystem
data match main and intake SHA256
`782fbb07692457c2d5a11e0eacc98b6ba47da6dd25f3051fd2dcc7eb43612df9`.

**Hypothesis.** H1: unchanged exact-seed candidate/no-draft execution preserves
the campaign's own complete original answers and >=98% overall/per-language
teacher-forced quality, while its actual decode consumer is the outer compiled
step. Falsifiers were any changed/regressed answer, red gate/control, source
hash drift, or compiler counters showing a different consumer. All measured
requirements pass. H2: selective official draft math has reuse seams on the
old public MLX/cache APIs, while wholesale installation conflicts with the
immutable old stack. The source/API/artifact seam is established; native draft
math, block verification, boundary correctness and gain are **untested** here.

**Try.** Read-only original capture -> independent MPS reference capture ->
registered gate -> separate corrupt control -> full repeats5 benchmark ->
complete EOS wall -> selected-path profile -> candidate semantic collection
and full review. Official draft download/header/shape inspection was CPU-only
after the original corpus completed. No draft was loaded or run. All commands,
stdout/stderr, process IDs/groups, wall bounds and terminal codes are retained.

**Judge.** Archive-only TESTED_STOP/MEASURED_STOP, unchanged HEAD. This prepares
future real DSpark work; it does not adopt a runtime, enable a default, establish
gain, qualify DSpark support, close the campaign or declare search saturation.
Reopen only through the manager's bounded task after trusted gate/guard review;
the worker does not self-dispatch.

## Frozen evidence and numerical correctness

Trusted MAIN semantic collector SHA256:
`1a59c6a3b930472f2772a9624fb5ac30f0063cc882483bb8ab9ce0c611f76497`.
It owns the common lock and was never wrapped. Original preparation alone
unset ENGINETAILOR_SEMANTIC_REFERENCE; explicit full baseline SHA and both
candidate selectors were supplied. Its completed original-only receipt binds
all16 full native raw answers, token IDs, EOS/length, inputs, template, model,
generation, environment and source. No regeneration/overwrite occurred.

Live originals:
`/Users/haiyan-mini/Agent4Kernel/EngineTailor/campaigns/minicpm5-m4-dspark-24h/original-output`.
Byte-identical archive copy: `runs/minicpm-dspark-preparation/original-output/`.
Frozen original.json SHA256:
`36609a05864fa86fcb2a7d94aabfef4c41b239ea8fa282b42c3e59f1d07cf412`.
Original receipt: `original-output/receipt.json`; all16 outputs finish EOS.

Separately captured unchanged BF16 Transformers/PyTorch MPS oracle:
`reference/oracle.json` and `reference/oracle.receipt.json`, mirrored from the
new campaign's live reference directory. Corpus SHA256:
`8b46f1702cafb2f6bea4f66bad0be313ba40a6d9ce65165525d192c336617443`.
This independently generated16-case corpus binds this exact source and model;
it is not a renamed old oracle. `oracle-comparison.json` shows all16 prompt,
token/text and finish trajectories equal the old independent MPS corpus.

The **existing registered gate, benchmark and old diagnostic scripts still
bind the historical oracle** SHA256
`622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8`.
Those checks are supplementary historical-reference evidence until the manager
reviews the new DSpark gate binding. This worker did not rebind or edit a judge.
Trajectory equality does not itself perform that trusted adaptation.

| Check | Observed exact-source result |
|---|---|
| Registered gate | GATE PASS;430/433=99.307159% overall |
| English |262/262=100% |
| Chinese |168/171=98.245614% |
| Separate corrupt command |CONTROL PASS;0/433, both language populations0% |
| Guard |PASS, oracle/judges untouched |
| CPU smoke |PASS before and after |
| Complete semantic pairs |16/16 identical, all EOS, no replacement characters/unexpected controls |
| Trusted semantic review check |SEMANTIC REVIEW ACCEPTED |

Historical qualified numeric result430/433 -> this exact unchanged source430/433;
no before/after source change. Acceptance command was exactly
`python -m enginetailor.models.minicpm.gate --candidate-variant=candidate`;
the separate control adds `--negative-control`. Their numerical authority is
independent of the semantic judgments recorded by the agent.

Reviewer: Codex `/root` (minicpm-dspark-preparation worker). I read every full
original/candidate answer, message history, tool schema, rubric, XML/JSON/code,
token sequence and finish reason. `semantic/review.json` records per-case
meaning and limitations, bound to pairs SHA256
`eedbab5eaaf0f1ea9d5d6367b5bbe9a7606336b97353dad8cb2aec676197dd4b` and
exact candidate source. No changed answer needs a difference excerpt.
The frozen originals are regression references, not factual gold. Existing
errors remain: Chinese dry_run=false, the wrong None/falsy equivalence,
missing owners in the B/C array, several incomplete absolute paths/constraints
and the stale Chinese docs correction. These are explicitly recorded, not
silently treated as correct model answers. There are no optimization regressions,
new omissions/refusals, unreadable output or damaging truncation.
`complete-original-comparison.json` additionally proves all16 complete-EOS
diagnostic raw texts, token IDs and finish reasons equal these frozen originals.

## Measurements and actual selected compiler reachability

Exact benchmark:
`python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=5`.
All80 raw measured rows and the complete JSON payload are in bench.stdout.log
and bench.json; warmup includes every16 actual shape, with alternating pass
order. Metric direction is lower. The report's before/after fields are the
same absolute baseline number; there was no A/B experiment or gain claim.

| Measurement | Absolute baseline |
|---|---:|
| Equal-category geometric request latency |1668.582429409ms |
| Geometric TTFT over per-case medians |302.083945534ms |
| Geometric decode ms/token over per-case medians |58.181973441ms |
| Complete-EOS answer wall,16 cases |1709.351995247ms |
| Complete-EOS TTFT |301.313242344ms |
| Complete-EOS TPOT |60.057993597ms |
| MLX peak |5,837,574,252 bytes (same benchmark/complete/profile) |

Complete-answer timing includes native output decoding, preserves warmup/model
preparation outside timing, uses fresh KV, and has a task-bounded deadline.
Input preparation5188.748375ms, model preparation790.561792ms, whole-suite
warmup33254.343042ms. These absolute diagnostic numbers are separate from the
fixed historical teacher-trajectory benchmark and from historical comparison
results; they are not paired evidence or causal estimates.

Selected profile (`selected-profile.json`, unchanged trusted script) observes:

- Warmup full-step415/417 decode hits,4 traces, capacities256/512/2048/2304;
  two native growth fallbacks. After diagnostic profiling454 hits,4 traces,
  three growth fallbacks; no added full-step traces. Compiled block0 hits/0
  traces; native prefill/growth fallbacks remain active.
- Local norm1 / rotation32 traces remain unchanged after profiling. All16
  separately inspected fresh-prefill shapes retain all42 caches at exactly
  prompt-length offsets, with0 full-step hits/traces added. State is request-owned.
- Owner preparation17.605625ms; first-use full-step construction18.064666ms;
  position tables2,097,152 bytes. Counts are logical compiler/consumer evidence,
  not physical shader counts or kernel busy/bandwidth measurements.
- Selected decode probes: tool-zh-search59.222355ms median, construction
  fraction3.789473%; retrieve-en-exception63.577167ms,3.403297%. Selected
  prefill construction4.661167/5.784042ms versus synchronized total
  507.971042/3040.529917ms. Construction may overlap device work; these are
  not isolated CPU busy shares, additive removable time or a roofline ceiling.
- Diagnostic full-row head barriers66.475958/798.212833ms are **not** the
  selected last-position head's cost. No fusion direction is nominated from
  these unreachable full-row measurements.

Thus actual compiled decode and longer-context prefill are measured wall costs;
physical kernel attribution/recoverable headroom for DSpark remains missing.
Fresh measurements define a baseline for the next bounded task, not saturation.

## Official draft pin, compatibility and boundaries

Official repo `openbmb/MiniCPM5-2B-DSpark`, exact revision
`114a20fdbf53220712c7fbdd7dccddbf1dedebb4`. CPU-only files reside in
`/Users/haiyan-mini/.cache/enginetailor/minicpm5-dspark-114a20fd`.
Full model.safetensors:647,558,522 bytes, SHA256
`ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97`.
`draft-audit.json` retains full-file/config/README/license hashes, original
file locations and config; `draft-header.json` and `draft-shape-audit.json`
independently validate exactly62 BF16 tensors/323,776,001 parameters, complete
keys/shapes and contiguous byte coverage. No remote auto_map execution.
Pinned README declares Apache-2.0. The draft repository has no standalone
LICENSE sibling; the admitted upstream MiniCPM Apache text is retained with
explicit supplementary provenance, not mislabelled as a file from that revision.

The slow HTTP attempt was deliberately terminated and its error/raw log/partial
cache preserved; the same exact official weight was retrieved with installed
huggingface_hub1.8.0/hf-xet1.6.0. No substituted GGUF, quantized or unrelated
model, and no installation/upgrade/site-packages change.

`NATIVE-REUSE-ASSESSMENT.md` supplies precise source citations, shape mapping,
existing0.31.2 public API seams, and independent future gate tests. Core seams:
zero-based POST-layer taps[1,10,20,30,39], shared target embedding/head,
hidden_norm(fc(concatenated taps)), five q/k-normalized Qwen3 draft layers,
bidirectional block7 GQA/RoPE, sequential rank256 Markov correction. Wholesale
mlx-dspark requires MLX>=0.32 and MLX-VLM; selectively reuse public primitives
without changing the qualified old environment. Explicit BF16, strict local
loading, lookup off and parking off are future requirements. The seven trained
backbone positions must remain even when emissions are clamped at a short tail.

Proposal participation, reject-all/partial/all acceptance, all42 target/five
draft KV rollback/absolute offsets, EOS-middle cache terminal state, remaining
output budgets1..7, context<=4096 and request isolation require concrete real
drafter/target independent tests in the future trusted gate. Synthetic state
tests only supplement them. This task did not execute the draft and cannot
claim any of those boundaries pass. No DSpark support/adoption/gain is qualified.

## Environment, serialization and handoff

The shared venv is immutable:
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`.
Environment before/after inventories are byte-identical, preserving package
versions, package paths and RECORD hashes, including MLX0.31.2/MLX-LM0.31.3,
Torch2.12.1 and Transformers5.4.0. `public-api-inventory.json` records native
API signatures/source paths/hashes, without model/draft execution.
`provenance.json` binds source/model/suite/template/settings/SDK hashes;
SDKROOT is `/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`.
Model snapshot manifest SHA256:
`c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b`;
suite SHA256:
`9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842`.
Locked device inventory confirms Apple M4/applegpu_g16g and17,179,869,184
bytes unified memory. Dispatch CUDA_VISIBLE_DEVICES=0 was inherited unchanged;
no CUDA command, vendor probe or other GPU selection occurred.

Every actual Metal/MPS command used exactly one common lock at
`/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`.
Gate/bench/reference/complete/profile/device/API calls were wrapped once in
`python -m orchestrate.lock_run`; trusted semantic collection owns its lock.
No model was loaded while waiting for another job. CPU download was concurrent
as TASK permits. run_stage.py bounded subprocess groups and total wall including
lock wait, retaining process/raw logs and exit codes. Collection cutoff07:18:35Z
reserves15 minutes before canonical task deadline07:33:35Z; owner campaign hard
end/source cutoff were not extended. Canonical dispatch was05:33:35Z.

Final source/receipt/sample/artifact audit, final guard/smoke and canonical
worker_handoff evidence are adjacent. Independent supervisor verification and
green archive remain its authority. Keep this task's unchanged source and
immutable originals; no worker source commit, self-dispatch or branch cleanup.

TASK-DONE minicpm-dspark-preparation
