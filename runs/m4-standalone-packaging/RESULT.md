---
slug: m4-standalone-packaging
verdict: STOP
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: independent paired block 4 exceeds the 1.03 latency ratio limit
metric_name: synchronized_decode_ms_per_token
metric_before: 16.818340220598607
metric_after: 16.80182316523837
metric_direction: lower
metric_level: L2
cell: m4-bf16-p512-o128
gate_module: enginetailor.models.mlx.gate_m4
precision: bf16
fp8_baseline_attr:
direction_id: m4-standalone-packaging
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Standalone source closure and quality pass, but independent paired block 4 has B/A 1.0367108580722764 above the fixed 1.03 limit; the conjunction of both sets fails.
direction_evidence: RESULT.md,runs/m4-standalone-packaging/closure-audit.json,runs/m4-standalone-packaging/pairs-recomputed.json,runs/m4-standalone-packaging/independent-pairs/report.json,runs/m4-standalone-packaging/semantic/completed/review.json
direction_reopen_trigger: A separately authorized task with new prospective evidence of a concrete latency or measurement mechanism; no redraw, source pivot, or tolerance amendment in this task.
summary: STOP; packaging source bound is 28 files and 175011 bytes including generated allowance, gate/control and 16 exact original answers pass, but the independent maximum latency ratio is 1.036710858.
---

# Decision

Do not integrate or deliver this candidate. The worker's fixed five-pair set
passes, but the independently collected set fails its individual-ratio limit.
Packaging acceptance requires **both** sets to pass. Its positive median cannot
override the failing pair. No retry, extra paired draw, outlier deletion, pooled
decision, optimization search, or prospective-rule change was performed.

One worker-owned source commit: `ab8021d684254ce7db0aa8a77fccce432ebe5d3f`,
on `task/m4-standalone-packaging`. The source diff is limited to
`enginetailor/models/mlx/m4/engine.py`,
`enginetailor/models/mlx/m4/kernels.py`, and `tests/test_m4_engine.py`.
The implementation remains on this rejected experiment branch for exact
archive/reconstruction; it is not eligible for source integration. No main,
campaign, base, target, oracle, judge, publisher, shared environment, or protected
support source was changed. `default_on: true` describes the experimental M4
runner's fusion default; it does not declare promotion. The registered M4 CLI
already selected fusion on the immutable bridge, and both measured arms select
the same accepted implementation.

# MEMORY -> EVIDENCE -> HYPOTHESIS

Read `.task-contract.json` before `TASK.md`; read the repository philosophy,
architecture, OBJECTIVE, PACKAGING-PLAN, recipes/INDEX.md and EXPERIENCE.md.
This is a bounded extraction, not a new accelerator optimization. The compiled
v2 contract has no warnings or unknown metric/gate/repeat/budget fields.
Draft prose placeholders do not supersede the exact compiled pins.

Consulted recipes and their concrete effect:

| Recipe | Outcome for this extraction | Decision |
| --- | --- | --- |
| closure-inventory-reachability-probe | HELD for source inventory and fresh-process reachability; Linux `/proc`/CUDA mapping details are not applicable | Reuse the reviewed spec/audit, independently recount the old Git tree, and record actual inference imports plus separate installed-package/model sizes. |
| compile-fusion-of-parity-mandated-seams | HELD as a preserved implementation, no new latency transfer claimed | Keep the accepted compiled norm/RoPE seams and explicit-state decoder-block boundary unchanged. |
| cross-backend-norm-rope-cast-parity | HELD | Retain ordered FP32 reduction/weight multiplication, BF16 rotation/cast boundaries and exact arithmetic ASTs. |

The contract's registered recipe list is empty, as permitted specifically for
this packaging direction. Consultation was still performed. EXPERIENCE's M4
residual/projection/QK/attention/cache/head/full-step rejects were not retried.
No new generalizable mechanism was discovered; no redundant recipe was drafted.

Read `skills/enginetailor-profiling/SKILL.md`. The measured headroom here is
deployment footprint, not GPU-busy share or inference speed. CUDA Qwen3
profilers, CUDA vendor probing, nsys and ncu are inapplicable to this Apple M4
packaging-only contract and were not run.

Independent `git ls-tree -rl` recount of delivered commit
`3028693663bdb44ff11d42d1e6a29a059f181aef` proves **41 Git files / 384711
uncompressed blob bytes**, identical to the infrastructure inventory. The top
old blobs were Qwen3 `model.py` 112263 bytes, MLX `runner.py` 55659, CUDA
`fp8_gemm.py` 32759 and `variants.py` 18657. These name the footprint seams;
they are not measured kernel wall shares. The reviewed M4 reference extraction
is retained; the oracle is not a deletion candidate.

Before edits, froze the decision in
`runs/m4-standalone-packaging/decision-before-source.md`. Falsifiable claim:
reuse the prepared extraction to reach <=32 proposed delivered files and
<=300000 bytes including generated allowance, remove unrelated runtime imports,
retain every original answer/token/stop, pass gate/control, and meet each fixed
five-pair set's median B/A<=1.01 and maximum<=1.03. The latency conjunct was
falsified; the other worker checks passed.

# TRY: exact reuse and checks

Reused `campaigns/m4-standalone-delivery/candidate.patch`, verified SHA256
`ad49d99537a579f3e950b85ed4a155bc83646c0f90b80cd65ba856bacaa87546`.
The only further runtime edits add inherited VERDICT documentation. The extraction
tests normalize documentation/helper-import relocation and compare the selected
seams, decoder bodies/install, and lifecycle methods to the unchanged accepted
implementation. Weight loading remains `lazy=False, return_config=True`, evaluated
and synchronized before installation. Precision, native request-owned KV caches,
capacity fallback, table growth, generation and synchronization are preserved.
Unsupported selections and checkpoint identities fail before optional loading.
No rejected alternatives or registry/backend fallback enter this standalone code.

CPU smoke passed before edits, after patch application, and after the final
documentation edits. Final committed source is the same byte content checked
by `smoke-final-source.log`. Focused checks: **72 passed** across
`test_m4_engine.py`, `test_m4_protocol.py`, `test_m4_closure.py` and
`test_m4_packaging.py`. The guard reports PASS: judges and oracle untouched.
These structure checks do not substitute for real-model quality.

Environment: immutable
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`, Python 3.14.3,
MLX 0.31.2 / mlx-lm 0.31.3, macOS 27 arm64, Apple M4, 17179869184 bytes
unified memory. Used only the pinned local Qwen/Qwen3-0.6B revision
`c1899de289a04d12100db370d81485cdf75e47ca` and manifest
`1db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f`.
Snapshot safetensors are BF16; both loaded runners have 310 BF16 parameters.
`CUDA_VISIBLE_DEVICES=0` remains equal to `.gpu-lease`; this target executes
Metal, with no CUDA device probe, selection, broker bypass, or model download.
No package installation/uninstallation/upgrade or site-packages edit occurred.
Model jobs use the shared Metal lock; the two paired sets ran sequentially
under one uninterrupted lock per set.

# Gate and corrupt control

Exact registered gate:
`python -m enginetailor.models.mlx.gate_m4 --candidate-variant=fusion`.
Control adds `--negative-control`. Logs retain all per-question counts.

| Check | Immutable bridge A | Committed candidate B |
| --- | --- | --- |
| Teacher-forced real-question agreement | 220/222, 99.099% | 220/222, 99.099% |
| Chinese | 108/109 | 108/109 |
| English | 112/113 | 112/113 |
| Numerical gate | GATE PASS | GATE PASS |
| Corrupted predictions | 0/109 Chinese, 0/113 English | 0/109 Chinese, 0/113 English |
| Corrupt-output authority | CONTROL PASS | CONTROL PASS |
| Gate timing median, ms/token | 17.63774507874293 | 16.724341535458606 |

The gate timing numbers are unpaired observations, not a speedup claim or the
latency-admission authority. Threshold remains >=98%; no original answers or
teacher trajectories were regenerated after source edits.

# Fixed paired latency sets

Registered benchmark:
`python -m enginetailor.models.mlx.bench_m4 --candidate-variant=fusion --prompt-tokens=512 --steps=128 --max-context=2048 --warmup=2 --repeats=5`.
The unchanged reviewed `check_m4_packaging.py` invokes bench_m4 with those
source-pinned workload defaults. Its parser and the recomputation check the
exact P512/O128/context2048/B1 workload, two warmups, five raw repeats, 127
synchronized decode calls, snapshot, dtype, device and package identity in every
arm. Prefill and setup remain outside primary timing. No EOS early stop affects
the engineering timing workload.

A is immutable dispatch base `7713698bbaa160353a7a47e6daec5d288ec0ad59`;
B is `ab8021d684254ce7db0aa8a77fccce432ebe5d3f`. All arm outputs, repeat
samples, timestamps, source pins and log hashes are retained. The worker used
one temporary detached baseline checkout, safely removed by the trusted context.
The independent collector used the unchanged campaign worktree at the same A
commit. Its distinct process collected the independent set before the worker's
lock became available; the worker neither dispatched nor redrew that set.

| Set | Block/order | A ms/token | B ms/token | B/A |
| --- | --- | ---: | ---: | ---: |
| Worker | 1 AB | 17.311900268 | 16.930895016 | 0.977991714 |
| Worker | 2 BA | 17.062545276 | 16.801823165 | 0.984719624 |
| Worker | 3 AB | 16.818340221 | 16.530706693 | 0.982897627 |
| Worker | 4 BA | 16.522463913 | 16.858955047 | 1.020365675 |
| Worker | 5 AB | 16.710880575 | 16.674987205 | 0.997852096 |
| Independent | 1 AB | 17.446227039 | 17.163659780 | 0.983803532 |
| Independent | 2 BA | 17.344592520 | 17.319838913 | 0.998572834 |
| Independent | 3 AB | 17.487633858 | 17.608155512 | 1.006891822 |
| Independent | 4 BA | 17.224569882 | 17.856898622 | **1.036710858** |
| Independent | 5 AB | 17.452048551 | 17.006097441 | 0.974447062 |

Worker median ratio **0.9847196238267774**, maximum **1.020365675232487**:
PASS. Independent median ratio **0.9985728343757277**, maximum
**1.0367108580722764**: **FAIL**. Independent block 4 exceeds the maximum
by 0.006710858 in ratio units. No mechanism proving that pair invalid is asserted;
the prospective contract excludes removing it or retrying it.

Front-matter headline numbers are the worker set's medians of arm medians
(16.818340220598607 -> 16.80182316523837), only descriptive. Independent arm
medians are 17.446227039404828 -> 17.319838913326247. Admission is computed
from individual paired ratios separately in each set, never from these aggregate
latency differences. `pairs-recomputed.json` validates every raw log/hash and
recomputes both original decisions. Copies of the independently collected
report/logs are retained in `runs/m4-standalone-packaging/independent-pairs/`.

# Source closure, setup and memory

Trusted source-bound audit uses unchanged reviewed
`campaigns/m4-standalone-delivery/target-spec.json`, SHA256
`14e1c434a99a679d5e8767991acd409b3299ad738627694cddaac3d078e138ea`.
Ran `python -m scripts.audit_m4_closure --spec ... --output ...` against the
clean committed candidate. The direct-file invocation initially could not
resolve the repository's `orchestrate` package; module invocation resolves it
without modifying source or the environment.

**Proposed source size check passes:** 22 specified source/support/license/lock/
suite files plus **all six generated files** = **28 files**. Source blobs total
**109475 bytes**; reserve for the six generated files is **65536 bytes**, giving
**175011 bytes** as a conservative pre-publication bound. Compared with the
recounted old delivery, that bound removes 13 files and at least 209700 local
blob bytes. The bound is not an actual published blob count: generated output
has not been published or hardware-qualified, and final publication must
recount every real generated blob. The proposed spec still contains draft
semantic-reference fields; only the orchestrator may finalize that delivery
spec after source qualification. This STOP does not authorize publication.

Static transitive import audit from gate/bench/delivery roots reaches exactly
the specified local Python modules and no legacy runner, variants,
candidate research modules, Qwen3 CUDA model, backend/operator registry, other
family, or campaign machinery. A fresh real-weight inference process's import
census additionally confirms the candidate has only its m4 engine/kernels/
runtime/support plus MLX contracts/snapshot and package parents. Baseline
imports included runner, variants and candidate_fusion; candidate imports do
not. Both probes return initial token IDs [16,13].

| Setup/memory observation | A | B |
| --- | ---: | ---: |
| Runner construction including installation, seconds | 1.723119875 | 1.647800917 |
| Weight loading/eval/sync, seconds | 0.345242750 | 0.321680875 |
| Active memory after load, bytes | 1192886312 | 1192886312 |
| Peak after load, bytes | 1208361652 | 1208361652 |
| Peak after prefill/decode probe, bytes | 1798520480 | 1798520480 |
| Benchmark peak, all ten arms in each set, bytes | 1798520612 | 1798520612 |
| Gate peak, bytes | 1798520964 | 1798520964 |

Setup is one observation per arm, no setup speed claim. The probe's cached
allocation differs by only 6116 bytes (71586324 -> 71592440); active and peak
are unchanged. No material memory change was observed. An initial setup-script
call omitted the required resolve_snapshot model argument and failed before
loading; its empty artifact remains, followed by the corrected complete probe.
The probe was unchanged between its complete A and B runs.

The snapshot is **1519182365 bytes**, separate from local Git source. Installed
distribution censuses in setup.json remain separate too: e.g. MLX Metal
183603126 bytes, torch 378677366, mlx-lm 1564868; these are installed-file
censuses, not a summed minimal external runtime closure. No claim includes
weights or third-party binaries in the 175011-byte source bound, or removes a
dependency merely by editing the lock.

# Complete-answer review and provenance

Retained the experiment's frozen public original corpus without regeneration:
`/Users/haiyan-mini/Agent4Kernel/EngineTailor/campaigns/m4-standalone-delivery/original-public-output`,
receipt SHA256
`453f9eef78d3f0f3bdcb5c648a432ae630d025b11ca330b237ea59887cd40256`.
The original source is the dispatch base above. Supplementary
`baseline/answer-parity.json` retains the parent's full sixteen-answer binding
to the prior immutable originals and accepted bridge fusion.

The trusted mlx-m4 collector reuses that exact original and collects only the
committed candidate. Reviewer **Codex /root, worker m4-standalone-packaging**
read every complete original/candidate pair and recorded case-specific analysis
in `semantic/completed/review.json`. **16/16 match complete token IDs, decoded
text, raw text, prompt IDs, generated-token counts and EOS finish.** No new
claim, contradiction, omission, refusal, unreadability or truncation appears.
All answers finish at EOS; no answer reaches the 160-token budget.

Reviewed cases: school, house, platform, voldemort, false-premise,
context-retrieval, context-reasoning, context-unknown, and all eight `-en`
counterparts. The preserved original errors include the ministry-as-house
Chinese answer, both erroneous Voldemort names, false Slytherin agreement,
incorrect platform responses, Chinese Ron-house deduction and unsupported
English breakfast assertion. Those predate extraction and are not relabeled
as optimization failures. Complete pairs, not keywords, are the review evidence.

Trusted `--check-review --output runs/m4-standalone-packaging/semantic/completed`
prints **SEMANTIC REVIEW ACCEPTED**. Suite hash:
`502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a`;
input hash `92442b1598e3a6974da9c79b96d111a6cb5124138e9c2ba1c9bcec54ceff261b`;
original output hash
`3ff8664e76f8ab6faa838a5bb99047a53fb764d8c05f6c09995495627c8d40ff`;
candidate output hash
`7bc7a4128374e06c5257c33ea7b530bca97d31ad2149c9ade19028fab7ccc57a`.
The receipt binds checkpoint contents, source commit, generation protocol,
trusted collector hash and all paired files. `source-bindings.json` separately
binds the task, authorized source, spec, reviewed scripts, dependency lock,
suite and frozen reference bytes.

The first semantic collection attempted while a previous model job still held
the Metal lock. It collected no answers and left an immutable failed receipt
at `semantic/receipt.json`. Following the no-overwrite/no-move/no-delete rule,
it remains intact. The fresh completed, validated evidence is **under
`semantic/completed/`**. Archive both attempts. The supervisor's flat default
`semantic/` review path refers to the failed lock receipt; it must not be
treated as a successful comparison. The explicit nested path above validates
the actual complete evidence without editing the judge or overwriting records.
This path handling issue cannot make the latency-failed candidate eligible.

# JUDGE and handoff boundary

STOP is the measured conclusion, not scientific saturation or hardware
impossibility. Reopening requires a new manager-authorized bounded task with
concrete measured recovery or a prospectively reviewed measurement mechanism;
not a retry of these draws or an after-the-fact tolerance change. No next task
was dispatched, and this task does not spend the campaign's final-qualification
slot on a different implementation.

Independent verifier must retain/recompute both sets, guard the source,
verify the exact candidate gate/control and semantic binding, and archive the
rejected diff plus all bounded evidence. It cannot integrate this source under
the present contract. No source-only closure projection, gate timing estimate,
or worker self-report is a delivered hardware-qualified target.

Worker-owned files are committed. RESULT.md and every runs/** artifact remain
untracked for the orchestrator archive. Final worker_handoff is recorded in
`runs/m4-standalone-packaging/handoff.log`; no completion marker is printed to
the TUI before HANDOFF READY.

TASK-DONE m4-standalone-packaging
