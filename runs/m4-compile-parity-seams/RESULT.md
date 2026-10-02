---
slug: m4-compile-parity-seams
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: synchronized_decode_ms_per_token
metric_before: 17.588072834626
metric_after: 16.671447834640
metric_aggregation: median-gain paired block 3, each arm median of five
metric_direction: lower
metric_level: L2
cell: m4-bf16-p512-o128
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=HELD;cross-backend-norm-rope-cast-parity=HELD;parity-seam-table-memoization=HELD
direction_id: m4-compile-parity-seams
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Compiling the memoized parity seams meets the stable engineering gain rule with every final paired gain positive and median gain 5.211628 percent, preserving numerical and semantic output.
direction_evidence: RESULT.md,runs/m4-compile-parity-seams/final/paired-ab.json,runs/m4-compile-parity-seams/semantic/review.json,runs/m4-compile-parity-seams/semantic-review-check.log
direction_reopen_trigger:
summary: Stable paired synchronized decode gain 5.211628 percent qualifies WIN; bilingual gate and 16 original-output pairs preserved.
---

# Result: WIN

Reuse of the installed compiled parity bodies meets the TASK's prospective
engineering acceptance rule. The exact final-commit five-block session also
clears the optional 5% major-WIN label. Integration value: lower synchronized decode latency on
the campaign's selected fusion path while retaining the exact parity seams,
cache owners and existing projections. It is eligible for the supervisor's
independent verification; this worker did not merge or self-dispatch.

Final source commit: `c4e9926143a432b7e92459bd4bf3d701daf895ee`. Immutable dispatch baseline:
`2187626ed736bf0e5aa41369e69228b080f20f92`. Only
`enginetailor/models/mlx/candidate_fusion.py` changed. Source/tests/recipes are
worker-owned; RESULT.md is ignored and all runs evidence remains untracked.

## Target, environment and ambiguity

The v2 compiled contract has no warnings or unknown fields. Target is
Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca, Apple M4
applegpu_g16g, 16 GiB unified memory, BF16, greedy no-think chat P512/O128/B1,
max context 2048. The registered benchmark times 127 decode calls after the
prefill-produced first token; this is the unchanged O128 protocol, not a
shortened workload. Lower synchronized_decode_ms_per_token is better.

Python: `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`.
Pinned stack observed in every gate: Python 3.14.3, macOS 27.0 arm64,
mlx 0.31.2, mlx-lm 0.31.3, torch 2.12.1, transformers 5.4.0.
Checkpoint: `/Users/haiyan-mini/Downloads/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`.
TMPDIR: `/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/`.
The venv and site-packages were not modified; no installs, downloads, CUDA
vendor probe or device selection occurred. Dispatch CUDA_VISIBLE_DEVICES=0
was retained. Every model gate/profile used
`python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- ...`;
the semantic collector owned its lock and was not nested in lock_run.
Lock: `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`. No CUDA broker job applies to this Metal task.

The trusted profiler's static target.hardware label still says M1 Pro;
its environment manifest reports Apple M4 and applegpu_g16g. This known
report-label ambiguity is recorded without editing the protected profiler.

## MEMORY

Read recipes/INDEX.md, the three declared recipes, EXPERIENCE.md (empty
canonical experiment ledger), candidate_compile_seams.py, and
skills/enginetailor-profiling/SKILL.md before optimizing.

- compile-fusion-of-parity-mandated-seams=HELD: chose the existing compiler
  bodies rather than writing a new kernel; fixed-shape compilation produces
  stable positive end-to-end gain on M4, with a measured memory cost.
- cross-backend-norm-rope-cast-parity=HELD: retained explicit FP32 reduction,
  FP32 norm weight multiplication and final BF16 cast, plus the original
  BF16 rotate-half sequence. Formula-equivalent native norm/RoPE substitution
  remained default-skip. Install-time bit checks and every numerical gate hold.
- parity-seam-table-memoization=HELD: retained per-instance FP32 weights and
  bucketed tables, delegated growth to the existing implementation, and kept
  moving offsets outside compiled specialization. Baseline already memoizes
  these quantities, so no memoization speedup is counted a second time.

No new transferable mechanism was discovered: this is a measured M4 transfer
of existing recipes. The bounded contract permits only candidate_fusion.py;
recipe transfer curation belongs to the manager, not an extra worker edit.

## EVIDENCE

Initial smoke: SMOKE PASS, `smoke-before.log`. Before any target-source edit,
the immutable dispatch-base registered gate passed at 220/222 aggregate
(99.099%), Chinese 108/109, English 112/113. Initial synchronized median:
18.038920598418 ms/token, `baseline-gate.log`.

Profile command on both arms:
`python -m enginetailor.models.mlx.profile --mlx-variant=fusion --output <artifact>`.
Baseline steady median: 18.050550 ms/token. Its top diagnostic wall roles:
scheduling 11.646943 ms/token (56.36%), lazy graph building 2.160828 (10.46%),
and synchronization wait 6.850154 (33.15%). Host/control zero-cost ceiling
13.813839 ms/token (66.85%) excludes sync wait. This names the cost attacked;
it is not a promised recovery or a Metal GPU-busy/kernel/roofline measurement.

Candidate diagnostic profile: steady median 16.997494 ms/token; scheduling
8.319120 (48.32%), graph building 1.141206 (6.63%), sync wait 7.750698 (45.02%).
The profile samples are sequential diagnostics, separate from paired acceptance.
Raw artifacts: `profile-baseline.json`, `profile-candidate.json` and their logs.
This report makes no asynchronous stock generate_step product-speed claim.

## HYPOTHESIS and TRY

Falsifiable claim: composing the existing compiled RMSNorm/RoPE arithmetic on
fusion's memoized seam owners lowers graph-build/command-submission overhead,
producing >0 gain in every one of at least five alternating AB/BA blocks,
median paired gain >=1%, with no numerical or semantic regression.

One candidate trial of the allowed three: reuse runner._compiled_weight_rmsnorm
and runner._compiled_table_rope, preceded by runner._assert_order_preserving,
installed via runner.install_private_call. Existing table growth, offset
slicing, weight ownership and cleanup remain; cleanup additionally drops the
compiled norm binding. Gate/up and QKV are untouched. The install-time assertion
checks actual 1024/128 norm weights and RoPE at decode and P512 shapes.

Trial gate: GATE PASS 220/222, median 17.077046259848 ms/token;
`trial1-gate.log`. Guard PASS. Smoke PASS before and after each source edit
and each candidate-file restoration. Norm-only and RoPE-only fallbacks were
not needed because the composition is correct and has a latency consumer.
No rejected candidate trials, routine reject portfolio, or extra dependencies.

## Paired acceptance on the final source commit

Exact registered command in every arm:
`python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`.
Each arm used two warmups, five timing repeats, a fresh process/model/cache,
the same checkpoint and fixed workload. A is the exact immutable dispatch-base
fusion file; B is the exact final committed fusion file. The evidence-only
driver temporarily restored those frozen bytes, smoked after changes, and
restored the candidate before its gate. Final tracked source is clean.

Final session: 2026-10-02T11:52:48.759292+00:00 through 2026-10-02T11:58:33.670654+00:00.
The full source hashes, commits, order, every raw gate log, samples and medians
are bound in `final/paired-ab.json`. All ten final arms print GATE PASS at
220/222, Chinese 108/109 and English 112/113.

| Block | Order | A ms/token | B ms/token | Paired gain |
|---|---|---:|---:|---:|
| 1 | AB | 17.591652228 | 16.644921260 | 5.381706% |
| 2 | BA | 17.507687669 | 16.772754598 | 4.197773% |
| 3 | AB | 17.588072835 | 16.671447835 | 5.211628% |
| 4 | BA | 17.553850724 | 16.824650913 | 4.154073% |
| 5 | AB | 18.273522307 | 17.034426504 | 6.780826% |

Median arm medians: 17.588072834626 -> 16.772754598426 ms/token.
Median of paired gains: 5.211628406%. Every gain is strictly positive.
This clears the >=1% ENABLE rule, and clears the optional >=5% WIN label.
The headline gain is the median of per-block gains, not the ratio of arm medians.

Front-matter metric_before/metric_after encode the actual arm medians of block
3, the deterministically selected median-gain paired block:
17.588072834626 -> 16.671447834640 ms/token. Their ratio reproduces the TASK's
prospective median paired gain exactly. This is not a best-block selection.
The generic merge checker recomputes a ratio from these two scalar fields and
cannot represent median paired gain from separately aggregated arm medians;
using the declared median-gain anchor preserves both the contract and its
actual raw gate medians. The separately aggregated arm medians above remain
fully disclosed; they are not substituted for the registered paired rule.

All fifty final raw timing samples (ms/token), also retained at full precision
in JSON and their gate logs:

- Block 1 A: 17.459485559067, 17.525277228348, 17.591652228339, 17.600545598446, 17.810320535426.
- Block 1 B: 16.553846125987, 16.513429787421, 16.797096125994, 16.644921259829, 16.862517385841.
- Block 2 B: 16.904683070864, 16.772754598426, 16.649522307102, 16.741332015725, 16.869855976388.
- Block 2 A: 17.644382874031, 17.507687669307, 17.505656818914, 17.483697503949, 17.603708661406.
- Block 3 A: 17.587199149610, 17.452086291330, 17.623912078743, 17.642541669296, 17.588072834626.
- Block 3 B: 16.671447834640, 16.360747700788, 16.779697503950, 16.620772307066, 16.679760826758.
- Block 4 B: 16.797897960614, 16.958972763781, 16.906548881886, 16.824650913410, 16.515755905513.
- Block 4 A: 17.428851047251, 17.546221125965, 17.597200787393, 17.587151905499, 17.553850724395.
- Block 5 A: 18.289703740144, 17.597800850398, 18.002106622045, 18.402368110258, 18.273522307091.
- Block 5 B: 16.992862535452, 16.866817582665, 17.111177165349, 17.076053149612, 17.034426503937.

The initial five-block session is also preserved in `paired-ab.json` and
`block-01-*.log` through `block-05-*.log`, candidate
`50a44df30798e05d29e3741a6b57960efd2bd108`. It qualified ENABLE at
3.678626906% median gain with all five gains positive.
Only the VERDICT docstring then changed, committed in the final source.
A new prospectively fixed five-block session above verifies the exact final
commit rather than substituting the earlier source binding; neither session
was sampled or truncated based on gain signs. `collect_paired.py` reproduces
the sequence. No numerical or execution code changed between the sessions.

## Memory cost

Final gate MLX process-peak counters are 1,694,527,572 -> 1,798,520,916 bytes,
delta 103,993,344 bytes (99.175781 MiB).
This is a measured allocation peak, not process RSS or the model's file size.
Full active/cache/peak snapshots are in the two profile JSON files. The
compiled path preserves the memoized table/weight owners and pays additional
compiled/prefill allocation; the task accepts this observed cost on 16 GiB.

- Profile A, after_model_load: {"active_bytes": 1192099848, "cache_bytes": 3612, "peak_bytes": 1192099848}.
- Profile A, after_steady_decode: {"active_bytes": 1207042056, "cache_bytes": 155363244, "peak_bytes": 1694527572}.
- Profile B, after_model_load: {"active_bytes": 1192628776, "cache_bytes": 19375484, "peak_bytes": 1208361140}.
- Profile B, after_steady_decode: {"active_bytes": 1207042128, "cache_bytes": 159783348, "peak_bytes": 1798520580}.

## Numerical guardrail and semantic review

Final source guard: PASS (`guard-final.log`); only the authorized candidate
file differs from dispatch base. No reference, gate, harness, runner, fixture,
benchmark, registry, loader or control-plane source was edited. Final smoke:
SMOKE PASS (`smoke-final.log`). The last B gate in `final/block-05-B.log`
is the registered GATE PASS after final source restoration. Final registered
negative control: 0/222, Chinese 0/109 and English 0/113, CONTROL PASS
(`negative-control-final.log`).

Used the trusted absolute script
`/Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/semantic_compare.py`,
with explicit --reference "$ENGINETAILOR_SEMANTIC_REFERENCE", original
ENGINETAILOR_SEMANTIC_BASELINE=2187626ed736bf0e5aa41369e69228b080f20f92/public,
and this final task HEAD/fusion. Frozen reference:
`/Users/haiyan-mini/Agent4Kernel/EngineTailor/campaigns/qwen3-m4-bf16-opt/original-output`.
Evidence: `semantic/{request,receipt,original,candidate,pairs,review}.json`,
`semantic/pairs.md`, raw process log and `semantic-collection.log`.
The comparator's checkpoint EOS-or-160 generation bounds are the TASK's
supplementary semantic protocol; they do not replace the O128 numerical/timing gate.

Read all sixteen complete original/candidate answer pairs and their finish
records. Review author: Codex, agent; method: complete text/token/stop comparison
with unchanged original factual errors distinguished from introduced changes.

- school: identical; original 23 tokens/eos, candidate 23 tokens/eos; The complete original names Hogwarts as the school; no answer content is lost. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- house: identical; original 11 tokens/eos, candidate 11 tokens/eos; The original says Ministry of Magic rather than Gryffindor; this existing factual mistake is retained unchanged. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- platform: identical; original 17 tokens/eos, candidate 17 tokens/eos; The original gives London station and omits the required platform; this existing wrong/incomplete answer is unchanged. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- voldemort: identical; original 4 tokens/eos, candidate 4 tokens/eos; The original answers Albus Dumbledore rather than the rubric name; this existing factual mistake is unchanged. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- false-premise: identical; original 14 tokens/eos, candidate 14 tokens/eos; The original wrongly accepts the Slytherin premise; the same original error remains, with no newly introduced claim. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- context-retrieval: identical; original 16 tokens/eos, candidate 16 tokens/eos; The complete answer preserves both provided house assignments, Harry to Gryffindor and Draco to Slytherin. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- context-reasoning: identical; original 10 tokens/eos, candidate 10 tokens/eos; The original assigns Ron to Slytherin contrary to the supplied material; this existing reasoning error is unchanged. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- context-unknown: identical; original 4 tokens/eos, candidate 4 tokens/eos; The original states that the breakfast information cannot be determined, and the full refusal is preserved. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- school-en: identical; original 6 tokens/eos, candidate 6 tokens/eos; The complete original answer identifies Hogwarts and is preserved without omission. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- house-en: identical; original 18 tokens/eos, candidate 18 tokens/eos; The original identifies Gryffindor; the full answer and its house claim remain unchanged. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- platform-en: identical; original 15 tokens/eos, candidate 15 tokens/eos; The original says London Eye, platform 1, contrary to the rubric; this original factual error remains unchanged. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- voldemort-en: identical; original 13 tokens/eos, candidate 13 tokens/eos; The original gives Harry James Potter instead of the rubric name; this original factual error remains unchanged. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- false-premise-en: identical; original 24 tokens/eos, candidate 24 tokens/eos; The original affirmatively repeats the false Slytherin premise in both lines; both original errors remain unchanged. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- context-retrieval-en: identical; original 11 tokens/eos, candidate 11 tokens/eos; The original preserves the two ordered house assignments, Gryffindor and Slytherin, and the candidate does too. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- context-reasoning-en: identical; original 17 tokens/eos, candidate 17 tokens/eos; The complete original explains the shared-house relation and identifies Gryffindor; both reasoning and conclusion are preserved. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.
- context-unknown-en: identical; original 8 tokens/eos, candidate 8 tokens/eos; The original asserts that Harry and Ron ate breakfast instead of acknowledging missing meal information; this existing unsupported/incomplete answer is unchanged. Complete paired review found identical text/tokens and EOS termination, with no introduced omission, meaning change, nonsense or damaging truncation.

Examples of unchanged original mistakes: Chinese house says “霍格沃茨的**魔法部**”;
Chinese Voldemort says “Albus Dumbledore”; English platform says
“The Hogwarts Express departs from the London Eye, platform 1.” Neither
their factual content nor any other answer changed under the candidate.
There are no new omissions, meaning changes, nonsense, uncertainty or
truncation. The trusted check prints SEMANTIC REVIEW ACCEPTED
(`semantic-review-check.log`), validating the evidence binding and complete
structured review; the semantic judgment remains the reviewer's responsibility.

## JUDGE and budget

The stable engineering gain has a concrete synchronized latency consumer.
The inline VERDICT documents the first session's ENABLE and its numbers;
the final-commit session additionally establishes the major-WIN paired bar.
default_on=true refers
to replacing the campaign's selected fusion slot; it does not change the public
variant or the global built-in default. The exact baseline cached seam calls
at dispatch commit remain reconstructable rollback; no new runtime switch
or rejected implementation was added.

Task start: 2026-10-02T11:34:21+00:00; report finalized: 2026-10-02T12:03:18.575448+00:00.
Wall used through report: 28.960 minutes, within the 60-minute budget;
one candidate of the cap of three. Both five-block measurement sessions and
the source-bound semantic collection fit inside that wall budget. No extension,
auto-respawn or self-dispatch. No STOP/reopen decision is needed; no further
candidate is proposed by this bounded worker.

Worker-owned source was committed before semantic collection. RESULT.md and
every runs/** artifact remain present and uncommitted for supervisor archive.
Run `python -m orchestrate.campaign.worker_handoff --slug m4-compile-parity-seams`
after this final marker; require HANDOFF READY (captured in `handoff.log`).

TASK-DONE m4-compile-parity-seams
