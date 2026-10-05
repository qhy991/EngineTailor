---
slug: minicpm-lm-nested-stack-screen
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1538.900691741832
metric_after: 1538.900691741832
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-lm-nested-stack-screen
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: All four source-bound full quality scopes pass; the complete four-block Latin diagnostic gives descriptive B/A 0.998484092439296, C/B 0.9971780467942502 and D/C 1.020551464523532, without the two required forty-arm admission collections.
direction_evidence: RESULT.md,runs/minicpm-lm-nested-stack-screen/completion-audit.json,runs/minicpm-lm-nested-stack-screen/completion-supplement.json
direction_reopen_trigger: A separately registered source-bound stable-gain task with both complete forty-arm worker and independent manager collections, all case guardrails, full numerical and semantic quality, and environment bindings.
integration_policy: archive_only
successful_source_qualification: false
summary: Complete read-only nested software screen; all64 full answer pairs are identical, all320 primary/auxiliary rows and256 Latin rows retained, accepted source and defaults unchanged.
---

# Complete non-admitting screen

Task contract v2 has no legacy warnings or unresolved command/metric ambiguity.
HEAD remains the immutable dispatch base
`df295dd7f4c309fb0e30315f81ece536c746c76e` on
`task/minicpm-lm-nested-stack-screen`. There is no worker source commit or source
diff: the compiled contract permits zero source candidates. Runtime, oracle,
frozen originals, dependencies, defaults, generation protocol and acceptance
sets remain unchanged. RESULT.md and all runs/** evidence remain uncommitted.

Target: openbmb/MiniCPM5-2B, snapshot
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, Apple M4 with16GiB unified memory,
BF16, batch1, ctx4096/o256, sixteen bilingual real requests with four equal
category weights, greedy non-thinking, native chat template, fresh request KV,
checkpoint EOS and frozen-original teacher trajectories.

All required collection completed before the original dispatch deadline
`2026-10-05T21:36:23Z`; the deadline was never extended. The bounded launcher
reserves15minutes before that deadline for optional diagnostic collection and
8minutes before it for required collection/report/handoff. Each process receipt
retains actual start/end, argv, selected Python, PID/PPID/PGID, owned descendants,
exit status, lock/deadline and stdout hash. All40 model jobs are terminal and
their recorded intervals are disjoint. No model service, idle resident model,
package installation, private compiler-state operation, alternate wheel or
additional agent was used.

## Memory, evidence and hypotheses

Read recipes/INDEX.md, EXPERIENCE.md, the ANTI recipe
`native-fragment-reachability-gates-fuse`, and
`skills/enginetailor-profiling/SKILL.md`. Also read the trusted manager's
LM-STACK-TRIAL-REVIEW, installed/upstream/core/wheel bindings, final C/D
environment receipts and environment-controls audit. Pinned copies and exact
hash validation are in `runs/minicpm-lm-nested-stack-screen/preparation/` and
`preparation-manifest.json`. No CUDA vendor probe or unrelated Qwen profiler
was run on this Metal target.

Two prospective attribution hypotheses were tested without source edits:

1. Changing only core/Metal in A→B could change the unchanged selected engine's
   latency while preserving full input, numerical and meaning parity. B→C
   controls the required five-package loading/tokenization group together.
2. With core/loading held at C, C→D changes only MLX-LM. Its changed public
   KVCache.state getter could change actual evaluation roots and state
   round-trip growth/selection, while preserving the original generation
   schedule and answers. It does not select upstream streaming generation.

The owner's54.69 versus49.12ms/token external decode observations and the
historical core screen mix source/software/schedules and are context only.
Current physical top-kernel ranking, GPU-busy wall share, removable bandwidth
and recoverable physical headroom remain UNKNOWN. No speedup was coded or
physical ceiling inferred. The current measured consumers are the actual
selected fresh-head/full-step/native-growth path and42 cache state getters,
with untimed counters and full/live state descriptors below.

The recipe HELD as reachability discipline: upstream generation changes were
not assigned to the Engine's own Session loop, and logical roots/hit counts were
not treated as physical kernel counts, traffic, busy share or removable cost.
The existing recipe changed the decision to observe the selected path and reuse
the accepted runtime rather than author a kernel or nominate an unrelated
upstream generation schedule. No recipe/runtime modification is permitted or
needed for this measurement task.

## Exact environments, inputs and source

| Role | Core/Metal | MLX-LM | Transformers / Tokenizers | Other group changes |
|---|---|---|---|---|
| A, registered accepted environment |0.31.2|0.31.3|5.4.0 /0.22.2|Original41 pins |
| B |0.32.3|0.31.3|5.4.0 /0.22.2|Only core/Metal |
| C |0.32.3|0.31.3|5.18.0 /0.23.2|Hub1.33.0, SafeTensors0.8.0, Click8.5.0 |
| D |0.32.3|0.32.0|Identical to C|Only LM versus C |

Each job binds actual sys.executable/sys.prefix and an explicit role-specific
bin PATH, all41/42 distributions, every RECORD and seven installed LM source
hashes. C/D RECORD hashes match the trusted audited receipts, including only
the four declared exact-prefix console-script relocations. Final source and
installed RECORD/source rehashes pass. The accepted and cloned environments
were consumed immutably; no clone activation or inherited console script was
used. SDKROOT remains `/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`;
HF/Transformers remain offline. CUDA_VISIBLE_DEVICES remains the dispatch-owned
`0`; no CUDA device was inspected or selected.

Every role's `protocol.json` retains complete messages/tools, rendered templates,
prompt IDs, generation/EOS, tokenizer settings and asset bindings. All16 inputs
match the frozen original and teacher corpus. All rendered templates, generation
settings, special tokens, public tokenizer attributes and the complete public
backend serialization match across roles. Complete backend object hash:
`a398a033908253211986eb954143442bbecd48c703094c12229fcb5772cfb5ef`.

A/B init_kwargs omit `local_files_only`; C/D retain `local_files_only=True`.
This raw metadata difference is preserved in protocol/settings evidence. The
unchanged protected loader explicitly passes `local_files_only=True` and
`trust_remote_code=False` for every role. The source and identical complete
public backend/settings prove the same effective offline tokenizer protocol;
no metadata/RECORD drift was silently normalized. See `completion-supplement.json`
and each role's `tokenizer-settings.json`.

Frozen authorities were reused, never regenerated or replaced:

- Original source92b318dcfb524b3bd05d8cbe58c8834c4dd57363, public;
  original.json SHA`c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673`.
- Suite SHA`9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842`.
- Numerical oracle SHA`622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8`.
- Snapshot manifest SHA`c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b`.

Three dispatch-local, untracked preparation helpers initially blocked the
code-input cleanliness check. Their exact bytes were preserved under
`runs/minicpm-lm-nested-stack-screen/dispatch-preparation-sidecars/`, with original
URI/SHA and byte-identical trusted-main comparison in the sidecar audit and
preservation receipts. They were not imported by task jobs; trusted-main
originals and all target runtime bytes remain unchanged. The supported
worktree-input check is now clean.

## Registered quality and complete real-answer review

Registered A gate command:
`python -m enginetailor.models.minicpm.gate --candidate-variant=candidate`.
Separate control adds `--negative-control`. Each B/C/D uses those identical
unchanged commands through its pinned absolute Python, retaining its own scope.
Gate/control/benchmark/native-wall/state run exactly once under
`orchestrate.lock_run` with the common Metal lock. The trusted main semantic
collector owns its own lock and was never wrapped a second time.

| Role | Overall teacher positions | English | Chinese | Separate corrupt control | Complete semantic pairs |
|---|---:|---:|---:|---:|---:|
| A |430/433 PASS|262/262 PASS|168/171 PASS|0/433, CONTROL PASS|16 identical, reviewed |
| B |430/433 PASS|262/262 PASS|168/171 PASS|0/433, CONTROL PASS|16 identical, reviewed |
| C |430/433 PASS|262/262 PASS|168/171 PASS|0/433, CONTROL PASS|16 identical, reviewed |
| D |430/433 PASS|262/262 PASS|168/171 PASS|0/433, CONTROL PASS|16 identical, reviewed |

Overall99.307159% and Chinese98.245614% satisfy the unchanged overall AND
per-language≥98% thresholds; English is100%. Every full trajectory has433
positions. Guard and smoke pass before/after each role and at final source.

Reviewer: Codex worker `/root`, individually identified for A/B/C/D. Read all64
complete original/candidate answer pairs, rubrics, native XML/JSON/code, claims,
path constraints, EOS reasons and full output identities. All64 are identical,
with no changed-answer excerpt or unresolved/regressed case. Per-case reasons
are recorded in each `semantic/review.json`, including the unchanged original
incorrect dry_run=false, None/not-x claim, None-as-mutable explanation, omitted
table owners and incorrect/relative history paths. Original mistakes were not
reclassified as optimization regressions. All four trusted `--check-review`
commands print SEMANTIC REVIEW ACCEPTED.

The first A review-validation call rejected the worker's schema label `pass`.
Its failed process/log remains preserved. The existing pairs were not redrawn:
the editable review was corrected to the required `identical` status and
validated. This was a review-schema correction, not a gate retry or erased
version failure. No version quality, input/protocol or runtime incompatibility
was observed; no required collection is missing.

Canonical A semantic evidence is also copied byte-identically to
`runs/minicpm-lm-nested-stack-screen/semantic/`, the registered supervisor path,
and separately passes trusted check-review there. Its binding receipt identifies
A explicitly. Auxiliary green B/C/D evidence never substitutes for A's
registered supervisor gate. The canonical CPU check finished before D's native
measured pass; the supplement preserves that timestamp binding.

## Full benchmark and native EOS wall

Registered command:
`python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=5`.
Each role retains all80 raw rows (16 cases×5), all433 original positions per
pass, the unchanged full16-case warmup, native fresh KV and category weighting.
No row, language, category, warmup or answer was dropped, trimmed or replaced.

| Role | Five-repeat absolute metric, ms | Raw rows | Separate full-EOS wall, ms | Native output tokens |
|---|---:|---:|---:|---:|
| A, registered |1538.900691742|80|1522.013715599|433 |
| B, auxiliary |1543.247531434|80|1532.897182893|433 |
| C, auxiliary |1562.143723795|80|1565.642753670|433 |
| D, auxiliary |1537.803645574|80|1623.516289757|433 |

The headline A before→after is1538.900691741832→1538.900691741832ms: one
unchanged-source absolute draw, not an A/A calibration, paired comparison or
gain. Auxiliary absolute draws also do not establish a version effect.

Native wall uses the exact trusted `measure_complete_answers.py` producer,
SHA`bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580`.
Each role retains all16 full-EOS raw outputs and per-case full wall/TTFT/decode/
token/finish data. Every full output matches that role's canonical semantic
tokens/text/finish/prompt exactly. Each role's raw JSON separately records input
preparation, model load plus construction, full-suite warmup and peak memory;
isolated loading time was not substituted for model preparation.

| Role | Input preparation, ms | Model load/construction, ms | Full-EOS warmup, ms | Peak MLX bytes |
|---|---:|---:|---:|---:|
| A |5261.743958|747.416375|30506.944125|5837574252 |
| B |5387.895542|666.539042|30537.450250|5837574252 |
| C |5884.949000|759.629584|30988.935667|5837574252 |
| D |5888.548833|729.699375|30998.004542|5837574252 |

Native wall values above use the same equal-category geometric aggregation
over complete-answer wall, but remain a separate absolute diagnostic. Frozen
teacher benchmark and free-running EOS wall were not interchanged.

## Fixed Latin diagnostic — descriptive only

Exactly16 fresh owned processes completed in the prospective order ABCD,
BCDA, CDAB, DABC. Each role occupies every ordinal once. Each arm uses unchanged
protected bench with candidate variant and repeats1, all16 cases/all433 original
positions and its complete original warmup. All256 measured rows, full stdout,
source/environment/protocol bindings and process/lock receipts remain present.
No substitute, extra or replacement arm was collected.

| Block/order | A ms | B ms | C ms | D ms | B/A | C/B | D/C |
|---|---:|---:|---:|---:|---:|---:|---:|
|1 ABCD|1542.410987|1543.743927|1554.981714|1574.586697|1.000864192|1.007279567|1.012607854 |
|2 BCDA|1537.578988|1585.312854|1535.780724|1618.652995|1.031044822|0.968755612|1.053961004 |
|3 CDAB|1542.305697|1530.499921|1539.596097|1531.814335|0.992345372|1.005943271|0.994945582 |
|4 DABC|1582.976273|1536.467789|1547.663534|1581.069747|0.970619595|1.007286677|1.021584932 |

Across-block geometric ratios are B/A0.998484092439296,
C/B0.9971780467942502 and D/C1.020551464523532. A/B describes core+Metal;
B/C describes the five-package group, not individual dependency effects;
C/D describes the LM group on identical C dependencies. These are descriptive
attributions on this fixed source. Four blocks cannot establish admission
confidence, stable positive gain, ENABLE/WIN or replacement of A. Both complete
registered40-arm worker and independently collected40-arm manager acceptance
sets remain unchanged and unexecuted for any later adoption. No fixed positive
effect-size floor was invented, and no physical impossibility was inferred.

## Untimed state and ownership

Only after all timed scope, each role ran the fixed tool-zh-search P342 and
retrieve-en-exception P2029 cases once with20 reference-token decode inputs.
Every role retains21 primary snapshots per case: all42 offsets, all84 full and
84 live K/V descriptors with shapes, BF16 dtype, public-buffer strides and
complete raw-bit hashes. Hashes use equal-width public uint16 views in logical
C order; no unsupported pointer or physical-allocation inference is reported.
All primary offsets are prompt length+step. P342 capacity stays512; P2029 grows
2048→2304 on the twentieth reference-input step. No raw state is overwritten.

The observed public getter is live keys/values in A/B/C (full when the live end
equals capacity), and full keys/values plus offset in D. Actual getter root
shapes, hashes, scalar state, object relationships and getter/setter source
are recorded. Public setter round trips use separately owned sessions. Both
subsequent same-input predictions and every live K/V hash match in all eight
role-case round trips. Old getters restore smaller live capacity and naturally
grow on the next input; D retains native full capacity. Capacity identity is
not a correctness law.

Counters below cover these two untimed cases plus separately labeled round-trip
continuations, not the complete timed suite or physical shader launches:

| Role | Fresh-head hits | Full-step hits | Native growth/state fallbacks | Block hits | Compiled capacity traces |
|---|---:|---:|---:|---:|---:|
| A/B/C, each |2|41|3|0|3:512/2048/2304 |
| D |2|43|1|0|3:512/2048/2304 |

The two extra old-stack fallbacks come from restored live-slice state; all roles
retain the real P2029 growth fallback. This establishes state/selection
mechanics, not removable physical latency or traffic. No full tensor dumps were
needed: all complete descriptors/hashes and the source/input/producer bindings
are retained for reproduction, without long-lived observer array aliases.

Sessions/observer aliases were dropped, public Engine.close restored and dropped
the engine's owned closures/model, and two ordinary GC/sync/clear cycles ran
inside each live process. Every role stabilizes at8 active bytes/0 cached bytes,
with peak5837082696bytes. This is the actual public allocator observation, not
a claim of allocator zero or a process-exit release. No private compiler clear
was used. Address/logical-byte/state observations do not quantify physical
bandwidth, Metal busy or a scientific ceiling.

## Evidence, reproduction and handoff

All role artifacts are under `runs/minicpm-lm-nested-stack-screen/<A|B|C|D>/`:
gate/control measurement JSON and full logs, protocol/settings, canonical full
semantic pairs and identified reviews,80-row benchmark, complete-answer-wall,
four Latin arms, state diagnostic, per-job environments and process receipts.
The main completion audit validates all64 reviews, every80/16-row set, every
native output identity, all frozen/source bindings,20-step state/stride coverage,
both public teardown cycles, exact process terminal statuses and deadline, and
model-job non-overlap. The supplement validates all public tokenizer settings,
all final installed/source/job bindings and the canonical A supervisor path.

Reproduction uses the absolute Python paths in TASK.md and every job's exact
command_argv/launcher_argv and environment receipt. The preserved external
`job_entry.py`, `launch-v1.py`, `launch-v2.py`, current `launch.py`, `protocol.py`,
`state_diagnostic.py`, `tokenizer_settings.py` and audit producers are evidence
helpers under runs, never target runtime. `launch-v1.py` preserves the initial
review-schema validation attempt; v2 preserves all timing/state producer bytes
before the CPU-only tokenizer-settings addition. The pinned preparation
producer and trusted native-wall producer are also preserved with exact hashes.

Final guard and smoke PASS. The supported worker handoff must report HANDOFF
READY against this unchanged HEAD, final report marker, clean code inputs,
complete recipe/direction fields and unchanged dispatch lease. No live-source
integration, dependency adoption, gain, phase advance, delivery, final source
qualification or scientific saturation is claimed. Source/public qualification
and any future version admission remain separate manager-owned work.

TASK-DONE minicpm-lm-nested-stack-screen
