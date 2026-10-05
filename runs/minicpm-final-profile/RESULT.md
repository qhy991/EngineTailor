---
slug: minicpm-final-profile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1628.6711872459268
metric_after: 1628.6711872459268
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
candidate_commit: 1603e11fcf97136636ef53419e07f9d60e56dfac
recipe_outcomes: native-fragment-reachability-gates-fuse=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD;single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE
direction_id: minicpm-final-profile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete unchanged-source quality and absolute diagnostics collected; synthetic Metal capture works but selected physical shader cost and recoverable headroom remain unmeasured.
direction_evidence: RESULT.md,runs/minicpm-final-profile/quality-audit.json,runs/minicpm-final-profile/profile-audit.json,runs/minicpm-final-profile/selected-profile.json,runs/minicpm-final-profile/capture-capability.json
direction_reopen_trigger: A separate reviewed task with supported selected-consumer physical attribution or a source-specific causal measurement, fresh exact-candidate quality and the complete independently confirmed prospective timing protocol.
summary: Read-only STOP with green gate/control and sixteen reviewed frozen-original pairs, one complete eighty-row absolute benchmark, full EOS wall and source-bound profile; no source change or gain claim.
---

Completed the measurement/archive-only contract on unchanged dispatch
`1603e11fcf97136636ef53419e07f9d60e56dfac`. All required quality and the optional
selected profile completed before the measurement cutoff. One supported tiny
capture succeeded; its unexpectedly large bundle is preserved as capability
evidence, with physical analysis unresolved. This is not final source
qualification, scientific saturation, promotion or public delivery.

There are **zero source candidates, edits, new variants, recipes or commits**.
TASK.md's explicit measurement/unchanged-HEAD/no-commit rule controls the generic
commit instruction. RESULT.md and all runs evidence remain untracked/ignored.
No compiled-contract warnings or unknown target/metric parameters were present.

## Target, bindings and budget

- Model: openbmb/MiniCPM5-2B, revision
  `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, original BF16 weights.
- Hardware verified by canonical semantic collection: Apple M4,
  `applegpu_g16g`, 17,179,869,184 bytes unified memory; macOS arm64.
- Fixed workload: agent-v1-b1-ctx4096-o256; sixteen bilingual real requests,
  four equally weighted categories, native checkpoint chat template,
  greedy non-thinking, fresh KV per request, EOS/o256 stopping.
- Python: `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`;
  installed MLX 0.31.2, mlx-lm 0.31.3, torch 2.12.1, transformers 5.4.0.
  SDKROOT is `/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`.
- Snapshot: `/Users/haiyan-mini/Downloads/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52`.
- Canonical start: 2026-10-05T01:22:24Z. Forty-five-minute hard end:
  **02:07:24Z**; measurement cutoff **01:59:24Z** reserves eight minutes for
  CPU closeout. Original campaign 03:24:24Z source cutoff and 04:54:24Z hard
  end are unchanged.
- The ordinary task-owned `bounded_run.py` supervises only its child commands,
  including queued wrappers, and cancels only their process groups at cutoff.
  No command reached a cancellation boundary. Every recorded phase exited 0.
- All model/Metal work acquired
  `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock` once through trusted
  MAIN `python -m orchestrate.lock_run`. The canonical semantic collector owns
  its lock and was **not wrapped**. `exec_in_source.py` enters this exact
  checkout and execs the unchanged registered argv. All wrapper/child commands,
  PIDs, deadlines and exit states are in `*.process.json`.
- Inherited `CUDA_VISIBLE_DEVICES=0` matches `.gpu-lease`; it was never
  overridden. No CUDA vendor probe, alternate device inspection, package
  installation, site-packages mutation, build, controller or server was used.

`runs/minicpm-final-profile/source-binding.json` binds all nine runtime Python
files to exact dispatch Git blobs, the immutable TASK/contract, interpreter,
versions and trusted helper hashes. The configured trusted helper hashes match:

```text
measure_complete_answers.py bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580
profile_selected.py         906e5f2435c0e55027ff3345d510b9fca832eef6c24eff326f57e26a01bf602b
```

Common source/corpus/checkpoint bindings in gate, control, benchmark, complete
wall and selected profile agree:

```text
teacher oracle 622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8
suite          9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842
snapshot       c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b
```

The semantic original is the unchanged MAIN `original-output` corpus from
`92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public`, not a regenerated accepted-tip
baseline. The fresh request/receipt binds it to dispatch HEAD/candidate and
the same suite/snapshot. Hashes establish provenance, not semantic truth.

## Required numerical and semantic quality

Exact registered commands, with the common lock wrapper recorded separately:

```text
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate --negative-control
python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=5
```

Gate printed **GATE PASS**: overall 432/433 (99.769053%), English 262/262
(100%), Chinese 170/171 (99.415205%), each above 98%. The isolated teacher
mismatch is `retrieve-zh-exception` step 22; no per-case 98% threshold is
invented. Configured corruption printed **CONTROL PASS** with 0/433 overall,
0/262 English and 0/171 Chinese. Both original logits/trajectory authority and
the negative-control scorer remain unchanged. See `gate.log`, `gate.json`,
`control.log` and `control.json`.

Trusted MAIN `orchestrate/semantic_compare.py` ran runtime `minicpm-mlx`, the
fixed suite, original source/public, exact dispatch/candidate and MAIN frozen
reference. Reviewer **Codex worker /root (minicpm-final-profile)** read all
sixteen complete pairs, requests/rubrics, native XML/JSON/code, finish records
and lengths; no generated tool call or Python was executed. Fourteen pairs are
identical and two equivalent. All stop at EOS with no replacement characters
or unexpected controls. `--check-review` printed **SEMANTIC REVIEW ACCEPTED**.
Full outputs, tokens, changed excerpts, individual reasoning and reviewer
identity are retained in `semantic/pairs.json`, `pairs.md`, `review.json` and
the receipt; `semantic-check.log` records validation.

| Case | Meaning verdict and existing limitation |
|---|---|
| tool-zh-search | Identical search_files XML, budget query and /workspace/reports; no invented contents. |
| tool-en-read | Identical read_file XML and exact meeting.txt path. |
| tool-zh-json | Identical organize/path/false JSON; original erroneous dry_run=false for preview remains. |
| tool-en-route | Identical reminder intent, Asia/Shanghai and integer hour 9. |
| code-zh-fix | Equivalent: unchanged sorted_copy code and input immutability; “This returns” becomes “This function returns.” |
| code-en-fix | Identical None-default fix and supplied-list behavior; original inaccurate description of None as mutable remains. |
| code-zh-review | Identical original incorrect equivalence claim and None counterexample; no new error. |
| code-en-test | Identical three below/above/inside clamp assertions. |
| retrieve-en-exception | Identical R19A, Mira, 30 days and checksum unblock condition. |
| retrieve-zh-exception | Identical Mira, restored-snapshot/checksum prerequisite and prohibition on rebuilding. |
| retrieve-en-summary | Identical incident/recovery/follow-up bullets; original missing explicit no-file-loss detail and 10:15 time remain. |
| retrieve-zh-table | Identical B/C array; original omitted owners remain. |
| history-zh-plan | Equivalent: same src/cache.py and docs/cache.md plan; “输出路径” becomes “输出完整路径.” Original missing absolute root remains. |
| history-zh-correction | Identical stale docs path; original failure to follow the guides correction remains. |
| history-en-plan | Identical offline plan and full docs destination; original propose-before-edit limitation remains. |
| history-en-correction | Identical guides/cache.md; original missing absolute root remains. |

These are regression verdicts against frozen originals, not claims that every
original answer satisfies its factual or instruction rubric. Changed answers
introduce no changed code, claim, destination, refusal, omission or damaging
truncation. Semantic parity does not override the numerical judge.

## One absolute benchmark and complete free-running wall

Exactly **one** protected repeats5 benchmark ran, 01:27:33.613Z–01:31:03.293Z.
All 80 raw samples, alternating full-case pass order, per-case five-sample
medians and the complete MEASUREMENT_JSON are retained. `final-bench.json`
is extracted from that same immutable log, not another draw. CPU audit
recomputes all sample/TTFT/decode algebra, all sixteen medians and four-category
score; it checks full prompt/output lengths and all source/corpus bindings.

| Absolute protected metric | Value |
|---|---:|
| Equal-category request latency | 1628.6711872459268 ms |
| Equal-category TTFT of case medians | 318.1063516145841 ms |
| Equal-category decode of case medians | 54.709475171654795 ms/token |
| Coding request latency | 1860.827828825405 ms |
| Conversation request latency | 1042.0376156195562 ms |
| Retrieval request latency | 2386.917074454998 ms |
| Tool-use request latency | 1520.221020973137 ms |
| Peak MLX memory | 6,318,714,980 bytes |

Front-matter before→after is **1628.6711872459268→1628.6711872459268 ms, the
same draw**. No paired optimization arms, confidence interval, historical-stock
gain comparison or speedup admission occurred.

The exact trusted `measure_complete_answers.py` ran once, with this clean
source/commit/snapshot and actual 02:07:24Z deadline, through one lock wrapper.
It completed 01:33:09.617Z, after a complete sixteen-case warmup and one
fresh-KV native greedy EOS/o256 pass. All sixteen complete timed outputs were
separately read against canonical candidate and frozen originals. They match
the canonical candidate token/text/finish outputs, retain the same fourteen
identical/two equivalent judgments, and total **435 tokens, sixteen EOS stops,
zero length truncations**. `wall-review.json` records these individual meanings
and the exact complete-wall hash.

| Separate absolute free-running diagnostic | Value |
|---|---:|
| Equal-category complete decoded-answer wall | 1812.4106755396622 ms |
| Equal-category synchronized generation wall | 1811.986181708019 ms |
| Equal-category TTFT | 362.8291105139547 ms |
| Equal-category decode | 56.41875559782389 ms/token |
| Peak MLX memory | 6,318,714,980 bytes |
| Input/corpus/tokenizer preparation | 4321.682250010781 ms |
| Model preparation | 534.0509589877911 ms |
| Whole-sixteen-case warmup | 32625.22820799495 ms |

The complete wall includes native text decoding; synchronized generation ends
after the final token, TTFT includes session creation, and preparation/warmup
remain separate. These are one-pass absolute diagnostics on free-running
lengths, not the protected teacher benchmark or a gain. See
`complete-answer-wall.json`, its log and `quality-audit.json`.

## Selected-path evidence and hypotheses

Memory consulted: profiling skill, recipes index, trusted MAIN experience,
OBJECTIVE/PLAN/common coverage, ONE-STORAGE-REVIEW and METAL-ATTRIBUTION review.
Rejected prefill and both untracked projection prototypes were excluded.
`decision-protocol.md` records MEMORY→EVIDENCE→HYPOTHESIS→TRY→JUDGE before
optional trials. No optimization lever was authorized by this measurement
contract; hypotheses concern unchanged reachability and supported capability.

**Hypothesis 1:** the unchanged complete one-token compiler still serves real
decode with four reused capacities, while native prefill and growth preserve
their state scope. Quality and full reviews completed before the single trusted
profile invocation. More than eighteen minutes remained before hard end, meeting
the ten-minute diagnostic opportunity plus eight-minute closeout requirement.

Fresh profile ran 01:34:16.521Z–01:35:20.182Z. Its complete sixteen-case teacher
warmup records **415/417 selected decode hits**, four traces and capacity
buckets 256/512/2048/2304; **16 prefill and two growth fallbacks**. Selected
decode bypasses native layer/block-call interception: block hits/traces are 0,
with 672 shape and 84 growth fallback-layer calls. Position table is 2,097,152
bytes; owner preparation 14.767625 ms and first-use construction 7.567917 ms
are separate. Subsequent two real twenty-token decode scopes retain all forty
raw samples, 454 total step hits/four traces, 36 prefill-scope and three growth
fallbacks. These are **logical dispatch/compile counters**, not physical
shader counts or GPU-busy measurements.

| Diagnostic real scope | Short: tool-zh-search | Long: retrieve-en-exception |
|---|---:|---:|
| Prompt tokens | 342 | 2029 |
| Fresh prefill wall | 522.978542 ms | 3026.763875 ms |
| Median decode wall, all 20 samples | 55.178333 ms | 54.697875 ms |
| Median construction/total ratio | 1.048058% | 2.868403% |
| Barriered prefill decoder | 461.591000 ms | 2715.437583 ms |
| Barriered full-logit head | 60.576958 ms | 345.599792 ms |
| Decoder share of these two barriered sections | 88.398952% | 88.709717% |
| Full-head share of these two barriered sections | 11.601048% | 11.290283% |
| Native KV layers / final offset | 42 / 362 | 42 / 2049 |
| Full-capacity keys and values | [1,2,512,128] | [1,2,2304,128] |

A separate all-sixteen-prefill diagnostic pass validates first top1 and all
42 native offsets for every real prompt; selected decode hits/traces added
during prefill are zero. Construction ranges 1.508083–6.503042 ms. All nine
runtime bytes, corpus/checkpoint and trusted helper hashes are bound;
`profile-audit.json` recomputes sample arithmetic and state/counter assertions.

Native prefill retains all 42 causal-attention layers, separate BF16 Q/K/V,
gate/up/down consumers, upstream cache allocation/growth and live-prefix views.
Selected decode instead passes full-capacity BF16 K/V plus a bool live-length
mask into the complete compiler body. Token, moving index/position and all
84 KV arrays are explicit inputs; weights/table/compiler belong to the engine,
fresh cache/offset to each Session. Successful construction precedes publication
of all returned states. Session still roots top1 and every live KV state,
evaluates them and reads the scalar. Instance classes and compiler/table
references are released on close before process exit. Static installed/source
consumer hashes and observations are in `source-inspection.json`.

**Interpretation:** the decoder and full vocabulary head are the largest
measured barriered sections, with the exact walls above. Section barriers and
full-logit roots alter the schedule. Construction can overlap device submission;
it is not isolated CPU busy or additive recovery. Eager native consumer costs
from earlier archives do not isolate this selected compiled shader. No physical
top-kernel ranking, busy time, traffic, bandwidth denominator, calibrated
roofline or removable projection/residual/attention share was established.
This task supplies fresh source-bound diagnostics without closing those rows.

## Supported capture capability and precise limits

**Hypothesis 2:** launch-time `MTL_CAPTURE_ENABLED=1`, before MLX import, may
satisfy the previously omitted capture-layer precondition. The
[official MLX 0.31.2 capture documentation](https://raw.githubusercontent.com/ml-explore/mlx/v0.31.2/docs/src/dev/metal_debugger.rst)
documents that prerequisite and public start/stop capture API.

One new sole process, bounded to 120 seconds including its common-lock wrapper,
evaluated two float32 constant 16×16 arrays before capture, captured exactly
one public `mx.add`, then stopped capture in finally and released arrays/cache.
No model was loaded. Start and stop succeeded; output element is 3.0; process
exit 0 at 01:35:58.220Z, about one second after launch. There were no retries,
whole-model capture, xctrace invocation, GUI setup, private parser, debugger
upgrade, DEVELOPER_DIR/xcode-select change or Xcode/license/install mutation.

The tiny **operation** produced an unexpectedly large **157,804,467-byte**
opaque `.gputrace` bundle (11 files; largest file 157,748,008 bytes). All raw
files remain present under runs; exact file sizes and SHA-256 hashes are in
`capture-capability.json`. This oversized result is a trace/storage/tool limit,
not selected-model shader attribution. No supported bundle analysis or replay
was performed, and no binary contents were interpreted. The earlier trusted
review's xctrace exit137 remains an unisolated tool boundary; capture success
neither diagnoses that exit nor establishes device busy, launch routing, traffic
or removable cost. No hardware-impossibility conclusion follows.

## Recipe decisions, verdict and closeout

- `native-fragment-reachability-gates-fuse=HELD`: actual selected-step counters
  distinguish compiled decode from native prefill/growth and block interception.
  This prevented assigning eager native fragment timings to the selected metric
  or inferring physical fuse savings from flags/DOT/module presence. It does
  not transfer a B200/B300 measured ceiling or close an untested M4 mechanism.
- `ceiling-estimates-expire-when-the-tip-moves=HELD`: fresh all-nine-byte-bound
  1603e11f attribution replaces stale stock rankings for this report. No old
  headroom arithmetic, rejected prototype or earlier source is used to infer
  an accepted-tip gain or frontier closure.
- `single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE`: no physical
  traffic/copy ladder or transfer-size roofline was measured on this M4.
  Its B200 numbers and launch fixed term are not transferred. The recipe
  discouraged a datasheet-bandwidth inference; its hardware mechanism was not
  tested here.

Successful unchanged collection is **STOP / default_on=false /
strategic_merge=false / TESTED_STOP / MEASURED_STOP**, as prospectively required.
No new variant exists; existing VERDICT docstrings remain byte-identical.
No new recipe is drafted because no new isolated transferable optimization
mechanism or gain was tested. Projection, residual, attention, state/prefix,
last-row head work and remaining common coverage remain incomplete. A separate
bounded, reviewed, source-specific causal/physical study and committed candidate
with trusted numerical/semantic quality plus both complete independent timing
sets would be needed to reopen source admission. Final exact-tip qualification
and public delivery remain separate manager/supervisor work.

Initial smoke, prepared smoke/guard and closeout smoke/source guard all PASS.
HEAD equals `.task-base`, and tracked/staged diffs are empty. All model/probe
jobs exited before cutoff; no worker-owned model or queued process is left.
No source commit is made because the machine contract forbids it. Final CPU
completion evidence and canonical handoff output are retained in runs.

TASK-DONE minicpm-final-profile
