---
slug: minicpm-prefill-runtime-normalizer
verdict: STOP
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1532.5894802767118
metric_after: 1540.0734431590718
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=HELD;prefill-bucket-graph-capture=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-prefill-runtime-normalizer
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete worker40 misses the prospectively fixed gain rule despite faithful source quality; no source integration or gain admission.
direction_evidence: RESULT.md,runs/minicpm-prefill-runtime-normalizer/completion-audit.json,runs/minicpm-prefill-runtime-normalizer/pairs/receipt.json,runs/minicpm-prefill-runtime-normalizer/diagnostic.json
direction_reopen_trigger: A separately registered distinct source or changed backend/schedule precondition with measured recoverable headroom and the same complete quality, meaning, ownership and independently confirmed40-arm rule; never redraw this set.
successful_source_qualification: false
independent_manager40: not_run_worker_STOP
auto_merge: false
summary: STOP; quality 430/433 and 16 identical originals; all 1344 full KV arrays equal; ordinary A/B/B release 8 active/0 cached; complete worker40 ratio 1.004883214311, upper 95% 1.009328993737.
---

# Worker decision and exact source

Complete worker40 misses the prospectively fixed gain rule despite faithful source quality; no source integration or gain admission. This is a worker recommendation, not an integration receipt.
The independent supervisor must verify source, full semantic evidence and the
registered gate/control. A positive worker set additionally requires a fresh
separate manager40 on exactly the same source pair before integration.
No final source qualification, public delivery, phase advance, physical busy,
traffic, saturation or cumulative gain is claimed.

There is one production composition and one worker-owned commit:
`f4af4b46a9221f16737881e56ec4d982143f16cf` from immutable dispatch
`df295dd7f4c309fb0e30315f81ece536c746c76e`. Only candidate.py and the new conditional recipe
plus its INDEX entry changed. Source/recipe edits finished before that commit;
there were no later source or report commits. `default_on:true` accurately
describes this experimental commit's candidate selection, not an admitted
campaign/main default. Public remains the unchanged original selection; the
accepted fresh-last-row fallback, T1 packed residual/full-step, local/block
fallback and native cache growth remain. A STOP keeps this exact source in
the archived experiment only, with no promotion to the integration lane.

The contract is v2 with no legacy warnings or unknown metric/command fields.
The exact worker clock is 20:47:12–23:47:12 UTC, 2026-10-05, including lock waits,
collection, report/handoff and supervisor observation. Work cutoff 23:32:12
reserves 15 minutes; the later campaign dates do not extend it.

# Evidence, reuse and falsifiable hypothesis

Before edits, CPU smoke/guard passed and the immutable dispatch source ran its
full433 gate/control, all16 frozen-original meaning review, one complete80-row
repeats5 baseline and native-EOS wall. Baseline primary is
1536.001016140623ms; geometric per-case-median TTFT is
286.188139180672ms. The reviewed previous df diagnosis recorded
1544.448140423ms and287.651318665ms TTFT. These locate a prefill-containing wall
regime; they do not establish its physically removable share. Top shader busy
time and a physical recoverable ceiling remain UNKNOWN. No CUDA vendor probe,
Qwen3 profiler or unrelated backend was run.

I read the profiling skill, recipes/INDEX and EXPERIENCE, committed
REPLAN-20261005T2043, the diagnosis report, manager meaning review, raw audit
and source receipts. The numerical bottleneck was the shape-specific compiled
norm boundary: all16 instrumented first differences were norm, and13 equal-input
predictions matched the old seven-digit inverse-count scalar. The sole claim
was that an explicit exact FP32 runtime-array argument could restore complete
fresh-prefill fidelity and allow a useful whole-graph request gain.

The implementation reuses the archived complete42-block arithmetic/schedule
with explicit BF16 weights, native full-capacity zeros, live-prefix causal
SDPA and all84 K/V outputs. Every block norm and final norm uses FP32
square/sum times a prepared four-byte factor, then rsqrt(variance+eps), then
BF16 normalized-before-weight multiplication. It returns final-row logits;
offset=P is published only after pure graph construction succeeds. Guards
retain fresh empty native KV, offset0, B1/int32, P>1/P<=4096 and no embeddings.
The factor is an actual compiled-function array argument, not a captured
Python float or closure scalar, and ordinary close releases it and the graph.

# Uncut causal counterfactual

One authorized detached old8d23 source changed only its norm mechanism and
factor input/lifetime plumbing. Its old head, decode, Session, weights/cache,
oracle, suite and gate remained unchanged. No output cuts or second
intervention were used. The preserved old independently reproduced red is
429/433, EN262/262, ZH167/171. The one new uncut gate passes432/433,
EN262/262, ZH170/171; its only mismatch is retrieve-zh-exception step22.
This supports causality within that source/suite, not a universal compiler or
executed-shader explanation, production gain or current source qualification.

`aux-normalizer.patch`, all nine full runtime source files, source hashes,
original source bundle, unchanged gate stdout/exit/counts and command/environment/
PID/deadline receipts are retained. The task-owned auxiliary checkout was
restored after byte-for-byte preservation and removed normally; no force
cleanup or candidate ref rewrite occurred. The old red was not redrawn.

# Exact final quality, meanings, state and ordinary ownership

| Check | Result |
|---|---|
| Final registered gate | GATE PASS; 430/433 = 99.307159%; EN 262/262, ZH 168/171 = 98.245614% |
| Before→after numerical outcomes | 430/433→430/433; all 433 positional match/mismatch outcomes unchanged |
| Separate corrupt gate | CONTROL PASS; 0/433, both languages rejected |
| Frozen-original review | 16/16 full raw/text/token/EOS answers identical; trusted SEMANTIC REVIEW ACCEPTED |
| Untimed state diagnostic | All 16 prompts, 42 offsets/84 full+live BF16 K/V arrays each; 1344 full arrays equal, padded tails zero |
| Native schedule | 16 prefill hits/15 exact shapes and 415 full-step decode hits per candidate cycle; two native growth fallbacks retained |
| Runtime argument consumption | Same compiled trace with one changed array input changes 22776 layer-0 K elements and 130429 logits; no source cut or new candidate |
| Public A/B/B close | Private instance classes restored, all owned model/weight/state/factor/compiler fields released; two GC/sync/cache cycles; each ends 8 active/0 cached, below fixed 65544-byte B bound |
| Structural preservation |Smoke/guard PASS; accepted T1 body/local seams AST exact; eight other runtime files byte-exact |

The runtime-input challenge is one untimed dependency witness on the same final
graph. It proves the executed graph consumes the argument; it does not identify
shader time or replace the uncut full quality gate. State equality is an observed
result, not a newly imposed acceptance threshold.

I read every complete original/candidate answer, raw and decoded text, IDs and
finish reasons, every message/tool/rubric, and both full forty-entry retrieval
inputs. Case-specific assessments, full excerpts and reviewer identity are
in semantic/review.json. The XML calls retain tools and exact paths; JSON retains
its fields/booleans; list functions and assertions retain behavior; extraction
retains R19A/Mira/30days/checksum and the rebuild prohibition; conversation paths,
constraints and corrections are compared in full. No claim, omission, refusal,
unreadability or truncation was introduced.

Original errors remain separate: preview-only dry_run=false; the false equivalence
of x is None and not x; the explanation calling None mutable; omitted task owners;
the summary's missing no-deletion fact; missing project roots; Chinese correction
still returning docs; and the English plan's finalize/commit instruction. These
unchanged answers are regression references, not factual gold. No corpus was
regenerated or overwritten.

The clean unobserved native-EOS wall is
1557.482371910612ms, peak
5838622874bytes; all16 final outputs equal the reviewed
candidate. The unchanged trusted helper has SHA256
bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580.
Preparation, TTFT, decode, native text/EOS and full output identity are retained.
A supplementary public function-return observer retains all16 warmup/all16
final raw outputs,32/32equal to the reviewed candidate and ordinary teardown;
its instrumented timings never replace the original clean wall or acceptance
samples.

# Complete prospective performance set

Exactly one trusted MAIN balanced collector used immutable baseline/candidate
above, mode gain, pinned snapshotf974, arm-timeout600 and the original23:47:12Z
deadline. It owned the common Metal lock and was never lock-wrapped.
All40 arms/ten fixed alternating ABBA/BAAB quartets/640 measured rows remain.
Each unchanged registered benchmark warms all16 teacher trajectories then
measures all16 once (`--candidate-variant=candidate --repeats=1`). No redraw,
trim, pooling, bias correction, optional stopping or threshold change occurred.

| Metric | Complete worker set |
|---|---:|
| A geometric primary | 1532.589480276712 ms |
| B geometric primary | 1540.073443159072 ms |
| Geometric quartet B/A | 1.004883214311 |
| Upper one-sided 95%, fixed df 9 | 1.009328993737 |
| Point gain | -0.488321431% |
| Worst median case quartet B/A | 1.019678243095 |
| Full worker gain rule | STOP |

Quartet ratios: 1.006703181738, 0.995384634018, 1.004454131151, 1.000159302588, 0.997719261451, 1.001985422505, 1.013894983549, 0.998366149817, 1.018033896926, 1.012393704924.
The rule is ratio<1 and upper95%<1 and every case median<=1.03, with no
positive effect-size floor. completion-audit.json independently reconstructs
every raw metric, quartet, interval, case ratio, source/stdout/process binding,
complete populations and environment. All per-case ratios and peak evidence
remain in pairs/receipt.json and raw arms. A point gain alone is not admission.
No independent manager timing set was run: this failed worker40 already blocks integration. A passing worker set would additionally require a separate manager40 after supervisor GREEN; these samples cannot be pooled or redrawn.

# Recipe outcomes, environment and handoff boundary

compile-fusion-of-parity-mandated-seams=HELD: preserve ordered casts and reuse
public graph compilation; exact scalar input is required for this larger static
consumer. Its historical local gain did not predict current whole-prefill gain.
prefill-bucket-graph-capture=NOT_APPLICABLE: MLX shape-specific compilation with
fresh native allocations is not address-stable CUDA capture/replay; its correctness,
state and warmup cautions were used, but its numeric CUDA gain was not transferred.
native-fragment-reachability-gates-fuse=HELD: actual fresh-prefill hits and retained
decode/growth routing were measured; logical counts were not called physical
shader counts or a removable ceiling. The new conditional normalizer recipe
records the independently bounded fidelity mechanism, with no unproved speed claim.

Old Python/MLX-Metal0.31.2/MLX-LM0.31.3, all41 package versions/RECORDs, five
METADATA/WHEEL bindings, seven upstream source/AST bindings, SDK15.4, offline
controls and checkpointf974 remain unchanged before/after. There were no installs,
uninstalls, upgrades, stock-site patches, model downloads or lease overrides.
CUDA_VISIBLE_DEVICES=0 remains exactly the dispatch lease; no other GPU was
inspected or selected. Every resident model command used the one common Metal
lock; semantic and paired helpers owned their locks, all others were wrapped once.
Queued wrapper lifetimes are not simultaneous resident model intervals.

Three dispatch-existing untracked executable sidecars matched trusted MAIN
exactly, were preserved in dispatch-helper-sidecars, and only redundant task
copies removed for strict source-input cleanliness. Two automatic CPU-command
review rejections could not resolve dynamic inline targets; explicit reviewed
artifact scripts completed those actions. No failed model measurement was
discarded or repeated.

Worker code/recipe commit is complete. Root RESULT.md and every runs measurement
remain uncommitted and untracked/ignored for the supervisor. Source is clean and
within declared paths. Report prepared 2026-10-05T21:51:26.929592+00:00.
The trusted command-scoped MAIN worker_handoff check follows this final marker;
supervisor observation is retained separately, without changing this report.

TASK-DONE minicpm-prefill-runtime-normalizer
