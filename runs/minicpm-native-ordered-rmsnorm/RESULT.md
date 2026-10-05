---
slug: minicpm-native-ordered-rmsnorm
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1621.9679806572626
metric_after: 1597.7998408251062
metric_direction: lower
metric_level: L2
metric_scope: separate absolute retained-runtime draws; no paired gain claim
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: cross-backend-norm-rope-cast-parity=HELD;residual-add-norm-fusion=HELD
direction_id: minicpm-native-ordered-rmsnorm
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Actual native RMSNorm reaches all 85 selected decode norms but the fixed non-admitting ABBA filter gives short/long B/A 1.020012/1.007543; no measurable selected-path headroom was established and the explicit precommit STOP rule applies.
direction_evidence: RESULT.md,runs/minicpm-native-ordered-rmsnorm/filter.json,runs/minicpm-native-ordered-rmsnorm/filter-summary.json,runs/minicpm-native-ordered-rmsnorm/native-reachability.json,runs/minicpm-native-ordered-rmsnorm/completion-audit.json
direction_reopen_trigger: A separately registered native-consumer mechanism with lower otherwise-identical synchronized selected-step cost; any source admission still requires unchanged quality and both complete prospective forty-arm sets.
successful_source_qualification: false
source_admission: none
optimization_stop_stage: negative precommit selected-consumer filter
admitting_worker_arms: 0
independent_manager_arms: 0
summary: Native norm reuse stopped at the task-authorized negative filter; accepted executable runtime retained with fresh final-commit gate/control, all sixteen answer reviews and complete native EOS wall evidence.
---

The native RMSNorm hypothesis stopped at the explicitly permitted filter. No
optimized runtime candidate was nominated, enabled or submitted for source
admission. The final worker commit is
`75e9bd993349e58f091eaae9fd5b803979e579d2`; immutable dispatch base is
`bee04dc4c4f3f4655bd0cbb0f5d342414911cd09`. The commit adds only the native
filter's VERDICT documentation to `enginetailor/models/minicpm/candidate.py`.
Its executable AST is identical to the dispatch base. All other runtime files,
oracle, judges, suites, original answers and dependencies are unchanged. The
rejected native prototype remains only in uncommitted run evidence.

TASK.md says: “If native reuse has no measurable selected-path headroom, stop
without a claim.” This report uses that prospective early-stop rule. The four
exploratory arms are not a shortened admitting set. No forty-arm set was begun,
redrawn, trimmed or replaced. There is no gain confidence interval, stable-gain
PASS, ENABLE/WIN, manager-confirmation requirement for adoption, or source
qualification claim because no source adoption is proposed. Any future adoption
still requires the unchanged ten-quartet/forty-arm worker set and a separate
complete manager set, geometric B/A < 1, upper one-sided 95% bound < 1 (df 9),
and every case's median quartet B/A <= 1.03. No threshold was changed.

## Fixed contract and preservation

Target: openbmb/MiniCPM5-2B revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, Apple M4 GPU / 16 GiB unified memory,
macOS arm64, BF16 batch 1, agent-v1-b1-ctx4096-o256. All sixteen bilingual real
requests, four equal-weight categories, native checkpoint chat template,
greedy non-thinking generation, fresh KV, original teacher trajectories and
native stopping rules remain. The v2 compiled contract has no warnings or
legacy ambiguity. TASK SHA256 is
`36fc668b897f7e0e5f6b3cbe51b0c6c04c0104d1c56b2df60a356dc596c6f21f`;
contract SHA256 is
`e87a2c693ce25793926957575e9a7e49cf9ad347600c95f77fdaebfc0e2ac958`.

The unchanged registered commands executed in this task worktree are:

```text
python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=1
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate --negative-control
```

The old absolute Python is
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`.
MLX/MLX-Metal 0.31.2, MLX-LM 0.31.3, Transformers 5.4.0, Tokenizers 0.22.2 and
Torch 2.12.1 match the dispatch environment. SDKROOT is
`/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`; TMPDIR is
`/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/`; HF/Transformers offline flags
remain 1. The pinned local snapshot is
`/Users/haiyan-mini/Downloads/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52`.
`CUDA_VISIBLE_DEVICES=0` matches `.gpu-lease` and was never reassigned. This is a
Metal task; no CUDA vendor probe, CUDA command, installation, shared-venv or
stock site-packages mutation occurred. `environment.json` and
`environment-final.json` record actual paths, versions, complete distribution
RECORD hashes, runtime hashes and unchanged original/contract/lease bindings.

Numerical corpus SHA256:
`622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8`.
Suite SHA256:
`9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842`.
Snapshot manifest SHA256:
`c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b`.
Frozen semantic original JSON SHA256:
`c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673`, bound to
`92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public`. It was reused, not regenerated.
`preservation.json` and `completion-audit.json` prove the executable-AST and
protected-byte preservation. RESULT.md and all task runs remain uncommitted;
no artifact was moved, deleted or force-added.

## MEMORY, EVIDENCE and falsifiable hypothesis

Read PHILOSOPHY, ARCHITECTURE, contract then TASK rationale, recipes/INDEX and
EXPERIENCE, both named recipes, the prior m4-residual-norm-fusion report,
continuation authorization/PLAN/native source receipt, HEAD profile/admission
reviews, archived seed/core/full-step reports and the prospective timing
amendment. Applied `skills/enginetailor-profiling/SKILL.md` using the actual
MiniCPM/Metal consumer; unrelated Qwen/CUDA profiling tools were not used.

The exact accepted-tip profile SHA256
`1db5212bbbe395386c2d3ed34342ad1534f2f80313d517729500b023e9eb74e8` has 415/417
warm complete-step hits, four capacity programs and short/long synchronized
decode 54.379646/54.646292 ms. The reachable repeated role is 85 ordered
2048-wide reductions: two per 42 decoder blocks and final norm. These are not
85 physical launches or a known recoverable wall share. Physical top kernels,
device-busy share, bandwidth and calibrated recovery remain UNKNOWN. The
forced full-sequence head diagnostic is outside the accepted last-row consumer
and was not used as a gain denominator.

H1, recorded before target edits in `hypothesis.json`: reuse installed
`mx.fast.rms_norm` with each actual BF16 weight/epsilon only in the complete
single-token decode body. Preserve cast-before-BF16-weight semantics, BF16
residuals, ordered NeoX RoPE/tables, GQA/mask, all 84 full-capacity moving KV
arrays, publication/synchronization, growth, accepted prefill and rollback.
The falsifier was absent measurable selected-path headroom or red real-input
quality. No residual-add fusion, custom Metal, projection/KV rewrite, arithmetic
dispatch by language/question/context, backend/version or precision change was
allowed or tried.

The pinned native Metal source casts normalized values to T before multiplying
the T weight; copied source SHA256 is
`ee3ea49b2dc580f0a3d615aae28f8a2a6c94e14224a94ed192138e921f82f5fa`.
This nominated reuse but did not certify installed shader behavior or top-1
parity. The earlier Qwen width-1024 weighted-FP32/final-cast fusion STOP has
different preconditions; it was a warning, not a MiniCPM result.

## Exact non-admitting consumer filter

`probe_native.py` preserves both generated complete-step bodies and their
hashes. It does not edit target source. A separate untimed seam pass captures
85 actual last-prefill hidden rows and 85 selected first-decode rows for each
real P342 Chinese/P2029 English request. All 340 comparisons between the
ordered and native expressions on identical actual rows are bit-identical
(696,320 BF16 elements, maximum absolute difference 0). Additional hidden roots
occur only in that diagnostic, never the timing filter. This is a seam result,
not full native numerical/semantic qualification.

Four fixed fresh-engine exploratory arms run A/B/B/A, each with one complete
sixteen-case teacher-trajectory warmup, then the same two real prompts and
twenty synchronized, reference-driven decode steps per prompt. Production
Session retains external top-1, all 84 state roots, scalar readback, publication
and synchronization in both roles. All 160 raw decode samples and every anomaly
remain in `filter.json` and `filter.log`. No extra timing arm was drawn.

| Arm | Short median ms/token | Long median ms/token |
|---|---:|---:|
| A0 ordered | 53.577707993 | 56.552625028 |
| B0 native | 53.981812991 | 55.452166998 |
| B1 native | 55.407041509 | 57.152499998 |
| A1 ordered | 53.655916505 | 55.204375007 |

For this descriptive filter only, sqrt(B0*B1/(A0*A1)) is **1.020012137520**
short and **1.007543358070** long: -2.001214% / -0.754336% apparent gains.
Ordered geometric medians 53.616797989/55.874433507 ms become native
54.689784724/56.295914365 ms. The initial B0 long arm improved, but the full
fixed comparison did not establish headroom. No statistical acceptance,
hardware-impossibility or causal slowdown claim follows from these four arms.

Every arm has warm hits 415, traces 4, capacities 256/512/2048/2304, two native
growth fallbacks, local norm/rotation traces 1/32 and no block hits. After the
two probes, hits are 454, traces remain 4 and fallbacks become 3; the long probe
includes growth at offset 2048. Final all-42 offsets/capacities are 362/512 and
2049/2304, each with 84 BF16 K/V arrays shaped (1,2,capacity,128). All first
predictions and twenty decode predictions per case, state shapes and offsets
are identical across A/B. `filter-summary.json` independently checks them.

The separate untimed `audit_native_reachability.py` reuses the archived native
body, adding no timing draws. Both actual first-decode graphs contain exactly
85 RMSNorm nodes and 85 observed native Python trace calls, plus all 84 live
state roots, 42 SDPA nodes, 295 matmuls and 84 dynamic slice updates. DOTs and
`native-reachability.json` preserve these logical graphs; they do not count
physical shaders. The native trial is genuinely reachable, so a dead route
does not explain the negative filter. Physical cause remains UNKNOWN.

The filter's 6,461,661,256-byte MLX peak is identical across all arms and carries
the preceding extra-root seam diagnostic's high-water mark; it is not a clean
incremental memory estimate. Final ordinary benchmark/native-wall peaks below
are independently collected. The negative filter closed the narrow hypothesis
before source coding; no scope expansion followed.

## Retained-source final quality and timing

Final commit preceded every final quality/timing collection; no source or recipe
commit followed. Guard passed before collection and after the documentation
commit. CPU smoke passed on the base, after the probe/script setup and after
the only target edit. `guard-final.log` and `smoke-final.log` are green.

The unchanged gate printed **GATE PASS**: **432/433 (99.769053%)**, English
262/262 and Chinese 170/171 (99.415205%), both above 98%. The one inherited
teacher-forced mismatch is retrieve-zh-exception step 22. Separate actual
corrupt collection printed **CONTROL PASS**, 0/433 (EN 0/262, ZH 0/171).
These checks qualify the retained executable runtime, not the rejected native
prototype. Raw gate/control logs and parsed JSON bind the exact final commit.

The immutable-base benchmark and final retained-source benchmark each completed
one full sixteen-case warmup and the unchanged repeats=1 measured pass. All
sixteen case rows/433 teacher outputs per pass are retained. Front-matter
1621.967981 -> 1597.799841 ms describes those separate absolute primary draws;
the executable runtime did not change, so that difference is not a speedup.
`completion-audit.json` independently recomputes the registered metric.

| Category | Base absolute ms | Final absolute ms |
|---|---:|---:|
| Tool use | 1517.790392 | 1477.178896 |
| Coding | 1911.821262 | 1876.777481 |
| Retrieval | 2324.217853 | 2310.473093 |
| Conversation | 1026.202780 | 1017.519406 |

Trusted main `measure_complete_answers.py` SHA256
`bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580` ran a full
sixteen-case native warmup and one full native-EOS pass on the final commit.
All sixteen complete text/raw/token-ID/input/finish records exactly match the
reviewed candidate pairs; `completion-audit.json` records every equality.
All finish on EOS, with 435 free-running output tokens. Equal-category
geometric complete-answer wall is 1632.939755 ms, synchronized generation
1632.643732 ms, TTFT 297.056570 ms and decode 56.262568 ms/token. Peak MLX
allocation is 5,837,574,252 bytes in both the final benchmark and native pass.
Input preparation 4974.230459 ms, model preparation 828.378375 ms and whole-suite
warmup 32209.838500 ms are separate; none is hidden in a gain claim. Different
teacher/native token counts are not a fewer-token performance mechanism.

| Native complete case | EOS tokens | TTFT ms | Decode ms/token | Complete wall ms |
|---|---:|---:|---:|---:|
| tool-zh-search | 25 | 498.695 | 53.544 | 1783.946 |
| tool-en-read | 21 | 490.140 | 55.612 | 1602.453 |
| tool-zh-json | 19 | 158.329 | 59.486 | 1229.344 |
| tool-en-route | 26 | 149.431 | 52.928 | 1472.747 |
| code-zh-fix | 26 | 149.419 | 54.483 | 1511.666 |
| code-en-fix | 44 | 150.467 | 56.175 | 2566.585 |
| code-zh-review | 20 | 154.085 | 57.656 | 1250.034 |
| code-en-test | 45 | 159.417 | 54.557 | 2560.143 |
| retrieve-en-exception | 42 | 2839.604 | 56.558 | 5158.692 |
| retrieve-zh-exception | 35 | 2830.712 | 56.090 | 4738.109 |
| retrieve-en-summary | 41 | 185.925 | 56.411 | 2444.461 |
| retrieve-zh-table | 7 | 203.837 | 63.342 | 583.982 |
| history-zh-plan | 36 | 254.584 | 54.793 | 2172.602 |
| history-zh-correction | 5 | 244.395 | 52.541 | 454.618 |
| history-en-plan | 38 | 246.704 | 57.983 | 2392.300 |
| history-en-correction | 5 | 246.182 | 59.032 | 482.377 |

## Complete semantic review and terminal disposition

Trusted main semantic_compare.py collected final-commit candidate answers using
minicpm-mlx, the frozen 92b318dc/public original-output corpus and the unchanged
agent-suite. It owned its Metal lock and was never externally wrapped. Codex
/root read every complete original/candidate answer, native structured XML/JSON/
Python, rubric, question, token sequence and finish reason. `semantic/review.json`
records 14 identical and two equivalent judgments; no pending, uncertain,
regressed, refused, unreadable or newly truncated case remains. Trusted
`--check-review` printed **SEMANTIC REVIEW ACCEPTED**.

The two wording differences are preserved with full excerpts and reasons:
code-zh-fix “This returns a new sorted list without modifying the original.”
becomes “This function returns a new sorted list without modifying the
original.” Identical Python/input immutability and meaning remain.
history-zh-plan “输出路径：docs/cache.md。” becomes
“输出完整路径：docs/cache.md。” The same actual relative destination and actions
remain; the original missing absolute root, offline and proposal details are
not hidden or relabeled as correct. No new destination or operation appears.

Other original mistakes remain recorded: preview dry_run=false; None described
as mutable; the false None/falsy equivalence and invalid counterexample;
omitted table owners; omitted no-file-loss/detail in the summary; Chinese
directory correction ignored; relative paths and proposal-before-edit omissions.
Existing mistakes are not optimization regressions. No generated tool call or
Python answer was executed.

Recipe outcomes: cross-backend-norm-rope-cast-parity HELD as operation-order and
real-row seam discipline; source inspection alone was not accepted as a gate.
residual-add-norm-fusion HELD as the conditional warning that local native/fusion
reachability cannot establish selected-path gain. No residual-add fusion was
tested, so its optimization-floor coverage remains unresolved. No new recipe
is drafted: physical cause is unknown and the existing conditional warning
already covers the observed outcome. A routine negative draw is not a new
transferable mechanism.

The sole final commit contains only worker-owned source documentation, with
every existing runtime variant's VERDICT retained and the new negative verdict
added. Native prototype source/bodies, all reject/partial observations and
measurement evidence stay in runs for the supervisor archive. No campaign
integration, optimization-floor closure, scientific saturation, target
qualification, promotion or public delivery is claimed. Workers did not
self-dispatch. Reopening needs a separately bounded new consumer mechanism and
measured selected-path headroom, followed by the complete unchanged admission
protocol; a flat filter is not hardware-level abandonment evidence.

## Lock, deadline and handoff evidence

All model-bearing base/filter/gate/control/benchmark/native-wall/untimed graph
commands used one outer orchestrate.lock_run at
`/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`. The semantic collector
owned its lock. No double wrapping, concurrent model resident or service was
left running. Quality driver records all four commands, timestamps and zero
return codes. Its final collection ended 2026-10-05T10:43:22.757771Z; subsequent
semantic/reachability evidence also completed well before the collection bound.

Two inline CPU preservation/inventory commands were rejected before execution
by automatic command review as supposed KerSor hook execution; no hook was
invoked. Inspectable standalone CPU audit files completed those same read-only
checks. The first semantic invocation used an incorrect suite path and failed
before collection/model execution. `semantic-collect.log` preserves that failure;
the corrected invocation uses the contract's exact agent-suite and completed
once, without changing or regenerating the frozen originals.

The fixed dispatch-pinned worker start is 2026-10-05T10:28:36Z and hard deadline
is **2026-10-05T13:28:36Z**, including handoff/supervisor observation. The clock
was not extended or replaced by the campaign's later cutoff. Collection used
the earlier 12:55:00Z bound; this negative-filter closure leaves substantially
more than the required fifteen-minute report reserve. Initial supervisor poll
confirms the sole active task/controller and live supervisor process 57180.
Handoff uses trusted main control modules with command-scoped PYTHONPATH and
Python -P; their imported __file__ paths were verified under trusted main.
`handoff.log` and the subsequent supervisor-poll artifact retain actual
handoff/observation results. RESULT/runs remain present, untracked/ignored for
supervisor collection. No target/control source edits follow final collection.

TASK-DONE minicpm-native-ordered-rmsnorm
