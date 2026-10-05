---
slug: minicpm-one-storage-qkv
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1587.5188493597507
metric_after: 1618.409757118119
metric_direction: lower
metric_level: L2
metric_scope: separate absolute retained-runtime draws; no paired gain claim
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: projection-weight-fusion=DID_NOT_HOLD;native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-projection-fusion
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: One-storage QKV preserves exact fallback storage and reaches the selected complete decode consumer, but the fixed non-admitting ABBA filter gives short/long B/A 0.999548/1.003054 and does not nominate measured headroom; the task-authorized pre-coding STOP rule applies.
direction_evidence: RESULT.md,runs/minicpm-one-storage-qkv/evidence/filter-summary.json,runs/minicpm-one-storage-qkv/evidence/completion-audit.json,runs/minicpm-one-storage-qkv/semantic/review.json
direction_reopen_trigger: A separately registered complete-consumer mechanism with reproducible synchronized headroom on the same real rows and state, followed by the unchanged numerical/control/semantic checks and both complete forty-arm admission sets.
successful_source_qualification: false
source_admission: none
optimization_stop_stage: negative precommit selected-consumer filter
admitting_worker_arms: 0
independent_manager_arms: 0
summary: One-storage QKV stopped at the authorized negative filter; accepted arithmetic retained with exact-final-commit gate/control, sixteen complete semantic reviews and native-EOS evidence.
---

The bounded one-storage QKV hypothesis is STOP. No optimized executable source
is nominated or admitted. The sole worker commit
`a1fcd585758ce1e18e845147ac09513ca69c8971` adds only a module-level VERDICT to
`enginetailor/models/minicpm/candidate.py`. The nine MiniCPM runtime modules have
identical executable ASTs to immutable dispatch base
`bee04dc4c4f3f4655bd0cbb0f5d342414911cd09`; the other eight files are byte-identical.
`evidence/completion-audit.json` records the comparison and exact source hashes.
The public rollback, selected arithmetic, oracle, gates, frozen corpora and
generation protocol are unchanged. RESULT and all runs evidence remain
uncommitted for the supervisor; there is one worker-owned commit and no later
source or recipe commit.

## Target, memory and prior evidence

The machine contract was read first and has no legacy warnings or unknown
target/metric/repeat/gate fields. This is MiniCPM5-2B BF16 revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52` on Apple M4, 16 GiB unified memory,
macOS 27 arm64. The workload remains batch one, context 4096, output limit 256,
sixteen bilingual real requests, four equal-weight categories, original native
chat template, greedy non-thinking generation, fresh KV and frozen teacher
trajectories. No CUDA tool or alternate GPU was probed; dispatch lease `0` is
unchanged.

The immutable old environment is
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`, Python 3.14.3,
MLX/Metal 0.31.2 and MLX-LM 0.31.3. The original local BF16 snapshot, offline HF,
TMPDIR and SDKROOT `/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`
were retained. Initial/final package inventories are identical. Nothing was
installed, upgraded, removed or patched in site-packages. Source/corpus/model
bindings include:

- Teacher corpus SHA256 `622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8`.
- Semantic frozen original SHA256 `c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673`, exact `92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public` selection.
- Suite SHA256 `9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842`.
- Snapshot manifest SHA256 `c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b`.
- Dispatch intake SHA256 `0d6f1cc82a983a8abbf024de20aff5486d9fe39a60ab9c320d79ae8a812f000d`, admitted reused candidates `mlx` and `mlx-lm` only.

I read PHILOSOPHY, ARCHITECTURE, TASK, the profiling skill, recipes/INDEX,
EXPERIENCE, both registered recipes and all four required trusted-main
measurement reviews. Copies of those reviews, the comparison brief and its
manifest are in `evidence/trusted-prior/`. The supporting COPY-MANIFEST path in
TASK resolves under `continuation-24h/comparison-evidence/`, not directly under
the campaign directory. This is a documentation-path correction, not a task or
acceptance-contract change. The external comparison mixes MLX/MLX-LM versions
and service schedules; its 11.35% decode gap is not a source-level QKV ceiling.

The accepted-tip profile records short/long synchronized decode
54.379646/54.646292 ms and construction intervals 1.178895%/1.101950% of elapsed
time. Those intervals are not additive recoverable host time. The selected
full-step body contains three shared-input Q/K/V BF16 products in each of 42
blocks, Q/K/V output rows 2048/256/256, input width 2048. This is the reachable
projection role tested here. Physical top shaders, GPU-busy share, bandwidth
and calibrated removable QKV share remain UNKNOWN. Logical expression counts
and the separate forced full-sequence-head diagnostic were not used as gain
evidence. The earlier incomplete gate/up screen is preserved and not redrawn
or pooled with this distinct QKV group.

## Hypothesis and complete-consumer filter

H1 was prospectively recorded in `evidence/hypothesis.json`: concatenate Q/K/V
once into BF16 `(2560,2048)` before any compiler closure exists, replace all
native fallback attributes with exact row views, and use one native product
only in the selected full single-token step. Preserve native prefill/growth,
local/block/public fallback arithmetic, ordered RoPE, GQA/mask/scaling, norms,
residual/SwiGLU, full vocabulary head and all 84 explicit moving KV roots.
No gate/up fusion, bitwidth change, custom Metal, answer/activation caching or
question/language-dependent arithmetic was attempted.

The fixed non-admitting screen has one separate untimed real-row diagnostic
process and four fresh-process A/B/B/A timing arms. Both real short P342 and
long P2029 consumers had to show positive geometric median improvement to
nominate headroom; no fixed effect-size floor was imposed. This screen can
stop the hypothesis, never admit source. The eventual admission rule remains
the unchanged ten-quartet/40-arm v2 rule and a separate manager confirmation.

`evidence/probe_qkv.py`, both generated complete-step bodies, all five raw JSON
records and the full log are preserved. The prototype changes exactly the
three full-step projection expressions and adds the packed weight to the
existing trace loop; all other selected computation and Session evaluation,
publication, top1 and scalar readback are preserved. Extra hidden roots occur
only in the untimed diagnostic process, which exits before the timing arms.

The diagnostic captures all 42 actual last-prefill normalized rows and all 42
actual first-decode normalized rows for each real request. All 168 comparisons
on `(1,1,2048)` BF16 rows are bit-identical: 430,080 projected elements, zero
changed elements and maximum absolute difference zero. This operator-boundary
result does not replace full prototype numerical/semantic qualification, which
was not collected or claimed after the negative screen.

Each combined arm packs before LocalSeams creates norm/block/step closures.
Public Python buffer-protocol addresses on uint16 byte views verify all 42
fallback triplets share their own packed allocation at byte offsets
0/8,388,608/9,437,184, with byte strides `(4096,2)`, original BF16 values and
exact row order. Each packed matrix uses 10,485,760 bytes; total live backing
storage is 440,401,920 bytes, exactly the original Q/K/V total. After releasing
original references and clearing allocator cache, active allocation is
5,033,512,968 bytes both before and after packing. No original weights were
captured by earlier compiler closures.

The packing diagnostic transient peaks at 5,049,242,004 bytes, 15,729,036 bytes
above its initial live allocation, including value/alias validation work.
Packing wall is 563.101291/562.473250 ms in the two B arms; model preparation is
1,608.701584/1,426.004917 ms versus A 705.413250/745.230625 ms. All arms have
5,035,610,120 active bytes after preparation and 5,035,610,172 after warmup.
Clean timed-consumer peak rises from 5,837,082,732 to 5,853,696,108 bytes
(+16,613,376); single weight storage does not imply identical transient memory.
All four timing processes close to 8 active bytes and zero cached bytes, then
exit. The separate extra-root diagnostic retains 438,312,968 bytes until its
process exits; its highwater is not assigned to either clean timing role.

Each timing arm runs one full sixteen-case original-trajectory warm pass, then
twenty synchronized reference-driven decode steps for each of the two real
prompts. Every one of the 160 raw timing samples is retained; no trimming,
redraw, pooling, optional stopping or bias subtraction occurred.

| Fixed arm | Short median ms/token | Long median ms/token |
| --- | ---: | ---: |
| A0 accepted | 54.305896017 | 55.291146011 |
| B0 combined | 54.387437471 | 57.209687511 |
| B1 combined | 53.930062510 | 54.950416030 |
| A1 accepted | 54.059896007 | 56.511437520 |

Descriptive sqrt(B0*B1/(A0*A1)) is **0.999548025310** short and
**1.003053983410** long: apparent gains +0.045197%/-0.305398%. Ordered geometric
medians 54.182756402/55.897961888 become combined 54.158267167/56.068673336 ms.
The fixed screen therefore does not nominate measured complete-consumer
headroom. Four exploratory arms cannot establish a causal slowdown, a shader
count, a hardware limitation or statistical source admission.

All four arms have 415 selected warm decode hits, four reused capacity traces
256/512/2048/2304, two native growth fallbacks, local norm/rotation traces 1/32,
zero block hits and sixteen fresh-prefill-head hits. The two probes reach 454
step hits and a third growth fallback with no extra capacity trace. Final
offset/capacity is short 362/512 and long 2049/2304. All 84 BF16 cache arrays,
their metadata and complete bytes (SHA256), both first predictions and every
measured decode prediction are equal across A/B. `filter-summary.json`
independently checks those records and the negative nomination.

## Exact-final-commit quality and absolute performance

CPU smoke passes before the experiment, after helper edits, before/after the
sole documentation commit and before final collection. Both task and current
trusted-main guards pass on the exact branch; the oracle/judges are untouched.
Final quality collection runs only after the sole final commit and records all
commands, timestamps and zero exit codes in `evidence/quality-collection.json`.

The registered final gate prints **GATE PASS**, 432/433 (99.769053%), English
262/262 and Chinese 170/171 (99.415205%). The inherited mismatch is
retrieve-zh-exception teacher step 22. The trusted prior bee04dc4 review also
records 432/433, EN262/262 and ZH170/171; that baseline is prior evidence, not a
new worker draw. Separate actual corrupt-output collection prints
**CONTROL PASS**, 0/433, EN0/262 and ZH0/171. These qualify the retained
executable runtime, not the rejected packed prototype.

Before any target edit, the exact immutable-base benchmark completes the
registered `python -m enginetailor.models.minicpm.bench --candidate-variant=candidate
--repeats=1`, with one full warm pass followed by all sixteen measured cases.
The same registered final-commit benchmark completes another full warm pass
and all sixteen measured cases. Both 16-row raw sets, logs, hashes and exact
source bindings are retained. Primary **1587.518849 -> 1618.409757 ms** is two
separate absolute retained-runtime observations, not a speedup or paired
regression finding. Executable source did not change. No acceptance confidence
interval or per-case 40-arm gain guard is claimed.

| Category | Immutable base absolute ms | Final retained runtime absolute ms |
| --- | ---: | ---: |
| Tool use | 1495.966064 | 1543.932866 |
| Coding | 1847.629234 | 1879.696052 |
| Retrieval | 2256.755429 | 2323.604147 |
| Conversation | 1018.250189 | 1017.362599 |

Trusted `measure_complete_answers.py`, required SHA256
`bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580`, runs one
whole-suite native warmup and one full native-EOS pass on the exact final
commit. All sixteen prompt IDs, output IDs, complete native text/raw text and
finish reasons exactly match the reviewed candidate pairs. All finish at EOS,
435 generated tokens total. Equal-category geometric complete-answer wall is
1606.270896 ms, synchronized generation 1606.092190 ms, TTFT 288.971628 ms and
decode 55.924125 ms/token. Input preparation 4553.187875 ms, model preparation
673.829250 ms and warmup 31813.793792 ms are separate. Final benchmark and native
wall both peak at 5,837,574,252 MLX bytes. Different teacher/native output token
counts are not used to claim faster generation.

| Native case | EOS tokens | TTFT ms | Decode ms/token | Complete wall ms |
| --- | ---: | ---: | ---: | ---: |
| tool-zh-search | 25 | 474.133 | 60.775 | 1932.929 |
| tool-en-read | 21 | 475.122 | 54.061 | 1556.523 |
| tool-zh-json | 19 | 152.081 | 54.220 | 1128.141 |
| tool-en-route | 26 | 149.989 | 53.940 | 1498.654 |
| code-zh-fix | 26 | 150.587 | 54.388 | 1510.473 |
| code-en-fix | 44 | 153.376 | 56.667 | 2590.270 |
| code-zh-review | 20 | 151.010 | 53.007 | 1158.243 |
| code-en-test | 45 | 152.528 | 53.118 | 2489.855 |
| retrieve-en-exception | 42 | 2781.851 | 58.032 | 5161.372 |
| retrieve-zh-exception | 35 | 2846.235 | 64.725 | 5047.255 |
| retrieve-en-summary | 41 | 178.949 | 54.645 | 2364.922 |
| retrieve-zh-table | 7 | 169.780 | 54.677 | 497.947 |
| history-zh-plan | 36 | 243.276 | 55.078 | 2171.165 |
| history-zh-correction | 5 | 247.570 | 56.613 | 474.073 |
| history-en-plan | 38 | 246.954 | 56.376 | 2333.451 |
| history-en-correction | 5 | 241.717 | 55.643 | 464.383 |

## Complete answer review, recipe disposition and boundary

Trusted main semantic_compare.py owns its lock and collected the exact final
source against the unchanged frozen original; the original was not regenerated.
Codex /root read every complete answer pair, prompt/rubric context, native
XML/JSON/Python, token sequence and finish reason. `semantic/review.json` records
each case's reasoning, original limitations, complete excerpts and reviewer
identity. **14 identical / 2 equivalent / 0 regressed / 0 uncertain**.
`--check-review` prints **SEMANTIC REVIEW ACCEPTED** with exact source, suite,
checkpoint, original corpus and output bindings.

For code-zh-fix, original “This returns a new sorted list without modifying the
original.” becomes “This function returns a new sorted list without modifying
the original.” Python is identical and input immutability is preserved.
For history-zh-plan, “输出路径：docs/cache.md。” becomes
“输出完整路径：docs/cache.md。” The actual relative destination and the other
steps remain the same. Both outputs retain the original omissions of full root,
offline constraint and explicit proposal-before-edit qualification; the label
change introduces no new destination or operation.

All remaining answers preserve complete meaning and native structure. Original
mistakes are explicitly retained in the review: preview dry_run=false; None
called mutable; wrong None/falsy equivalence and counterexample; table owners
omitted; no-file-loss statement omitted; Chinese guides correction ignored;
relative paths and premature finalize/commit. They are not relabeled factual
gold or attributed to this optimization. No generated tool call or Python
answer was executed.

`projection-weight-fusion=DID_NOT_HOLD`: the old Qwen/M4 QKV STOP had duplicated
weights and a different width/consumer. This distinct target flips the storage
precondition by packing before capture and physically proves exact single
backing allocations. Its real-row numerical boundary holds, but the task's
complete consumer does not establish positive headroom. No transferable
physical rejection cause was isolated.
`native-fragment-reachability-gates-fuse=HELD`: selected full-step reachability,
real local shape, state publication and synchronization were measured, rather
than assuming a flag or eager-module hook changes the metric. Logical
three-to-one expressions do not prove physical shader reduction or gain.
No new recipe is drafted: existing recipes cover the demonstrated storage and
reachability precautions, and an unexplained negative draw is not a new
mechanism. No routine reject is added to the live runtime portfolio; its exact
prototype and evidence remain reconstructable in runs.

No admitting worker set began, and no manager confirmation was requested for
this non-nominated source. Neither registered forty-arm set was shortened or
replaced by the screen. No source integration, successful_source_qualification,
scientific saturation, optimization-floor closure, target promotion or public
delivery is claimed. Workers did not self-dispatch. Reopening requires new
bounded complete-consumer evidence and the unchanged complete quality and
paired admission protocol; this STOP is not hardware-level abandonment.

## Clock, lock and handoff

All model-bearing base/filter/gate/control/benchmark/native-wall commands use
one common Metal lock wrapper. The four exploratory arms are sequential fresh
processes inside that wrapper. Semantic collection owns its lock and was never
wrapped. No idle model service remains. Initial process observation confirms
the live campaign loop and supervisor PID57180. Final collection finishes
2026-10-05T11:29:40.478575Z, before both its conservative 13:50Z bound and the
immutable worker deadline **2026-10-05T14:13:04Z**. Canonical dispatch start is
11:13:04Z; .task-started records launch one second later, without changing that
deadline. The full 180-minute clock, required fifteen-minute report reserve
and supervisor-poll reserve were honored; no deadline was extended.

An inline CPU provenance command was rejected before execution by automatic
command review as supposed direct KerSor hook execution. No hook was invoked;
the inspectable standalone CPU audit completed the same work. An attempted
read-only pip inventory found no pip module; the standard-library package
inventory provided the initial/final comparison without an environment repair.
An initial guard help query was unsupported and interpreted as a branch name;
proper branch/worktree invocations subsequently passed both task and trusted
guards. These setup records did not create measurement redraws or alter source.

Trusted-main compiler and handoff __file__ paths were verified explicitly in
`evidence/trusted-control-imports.txt`. Handoff uses only command-scoped main
PYTHONPATH with old absolute Python and `-P`; target tools keep importing the
task source. `evidence/handoff.log` and the supervisor observation retain the
actual readiness/collection results. Root RESULT and all runs remain present
and untracked for the supervisor. No source edit or commit follows final quality.

TASK-DONE minicpm-one-storage-qkv
