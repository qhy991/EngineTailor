---
slug: minicpm-decode-pipelined-session
candidate_commit: 5bc57e7ad13c8252cea3e378a11d11c68e522a92
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: equal_cell_tpot_ms_sum
metric_before: 335.306811835076
metric_after: 315.693702747657
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-retirement-overlap-device-feedback=HELD
direction_id: minicpm-decode-pipelined-session
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Exact candidate 5bc57e7ad13c8252cea3e378a11d11c68e522a92 preserves all768 synchronous-parent tokens and passes the full registered10-valid-block TPOT bench (HL gain6.135023percent, p0.0009765625, both cell guards true), final gate/control, six-cell review and fresh16-agent semantic validation; worker recommends default-on ENABLE, subject to independent supervisor verification.
direction_evidence: RESULT.md,runs/minicpm-decode-pipelined-session/bench/bench-longctx.json,runs/minicpm-decode-pipelined-session/final-gate.log,runs/minicpm-decode-pipelined-session/final-control.log,runs/minicpm-decode-pipelined-session/longctx-review.json,runs/minicpm-decode-pipelined-session/semantic/receipt.json,runs/minicpm-decode-pipelined-session/semantic-validation.log
direction_reopen_trigger:
summary: Request-owned device-feedback decode at5bc57e7a reduces equal-cell TPOT medians sum335.306812->315.693703ms (-5.849302percent); BENCH ADMIT, final gate/control, all768 parent tokens, six-cell review and16-agent review pass; independent supervisor verification pending.
---

# Pipelined MiniCPM5 Session decode

Worker result: **ENABLE**, default-on, strategic_merge true, for source
`5bc57e7ad13c8252cea3e378a11d11c68e522a92`. One complete registered bench printed **BENCH ADMIT**.
The sum of six per-cell TPOT medians is **335.306812 → 315.693703 ms**
(**5.849302% lower**). The paired Hodges–Lehmann gain is
**6.135023%**, exact one-sided Wilcoxon **p=0.0009765625**.
Final **GATE PASS**, **CONTROL PASS**, all-six-cell complete-answer PASS and
fresh **SEMANTIC REVIEW ACCEPTED** are bound to that exact clean commit.
These are worker measurements and review, not an independent supervisor rerun,
campaign merge, source promotion or hardware-qualified delivery.

## Fixed scope and preparation

Read the compiled contract first, then TASK, AGENTS, the OBJECTIVE's13:30Z
amendment, philosophy, architecture, contribution policy and decision-critical
source. Applied profiling, engine-design, measurement-design (including Metal),
hillclimb and acceptance skills. Consulted recipes/INDEX.md and the MiniCPM and
retirement-overlap EXPERIENCE entries. `runs/LATEST.md` and prior handoffs did
not exist in this newly dispatched worktree. Read the previous capacity trial's
corrected terminal report from the trusted controller archive; its source
43b0e9af remains rejected and was not imported.

Role is WORKER on `task/minicpm-decode-pipelined-session`. The trusted controller
campaign status/state identifies **661ca2b5b9a0ce344e236ad505e09bf9950f60e6** as
the integration head and immutable dispatch parent. The local worker has no
campaign-state copy; its initial status lookup was resolved from the trusted
controller root, not guessed from HEAD. `submission_preflight` reports
`not_configured`: there is no trusted-judge descriptor, tests/submit.py or
external best/preflight action in this package. The trusted absolute oracle
guard ran from worker permissions and passed before device work. Local scratch
creation at the common .git root was denied EPERM; actual scoped git add and
both source commits succeeded. git commit emitted a packed-refs.lock housekeeping
warning but returned0 and advanced this task ref. No permission widening or
sandbox bypass occurred. See preparation.json, preflight-guard.log and host.json.

Target: MiniCPM5-2B snapshot f97400052a43d642bbc6e9975e2397e3ae6a6b52,
Apple M4 16GiB, immutable enginetailor-mac-ane-venv, MLX0.31.2/MLX-LM0.31.3.
The exact six frozen longctx cells use B1, fresh KV and128 fixed greedy outputs,
including continuation after EOS. Declared precision remains bf16, with the
already-admitted int8 gate-projection selection unchanged. Source delta is only
engine.py (+58 lines); candidate.py, capacity4096, int8 roles/offset envelope,
oracle, judges, bench, frozen corpus and originals are unchanged.

The v2 contract has no legacy warnings or unknown metric/repeat/gate fields.
Its `target.workload` longctx-v1 and six-cell TASK define this trial; the intake's
older agent-v1 metadata is not substituted for that workload. No calibration
was dispatched. **Calibration r2 is TTFT-only:** twin A/A HL−0.0768%, SD0.3196%,
two-sided sign-p0.7539 on10 blocks (runs/minicpm-ctx-calibration-r2/RESULT.md).
It proves no TPOT noise budget. TPOT admission uses the unchanged bench's own
registered stability verdict; no positive effect-size floor was introduced.

GitHub tracking remains unavailable: the Project README/API returned HTTP403
rate-limit denial and web access failed. The previous task records the same
repository-access blocker. No issue, PR, Project-policy text, checkpoint update
or remote publication is claimed. This limitation changes no acceptance rule.

## Evidence, hypothesis and ownership designs

Before source edits, diag/collect.py measured the accepted synchronous parent
on all six inputs with complete128-token outputs. It splits host graph
construction from eval/readback using the original arithmetic/sync sequence;
this instrumentation measures host wall intervals, not GPU-busy or shader time.

| cell | host construction ms/token | construction share | baseline diagnostic TPOT ms |
|---|---:|---:|---:|
| documents1024 |1.105|2.18%|50.746|
| documents2048 |1.312|2.62%|50.022|
| documents4096 |3.441|5.83%|59.075|
| documents8192 |3.910|6.32%|61.917|
| agent4096 |4.092|6.91%|59.271|
| agent8192 |3.873|6.28%|61.742|

Thus the selected bottleneck is exposed per-token host construction/readback
serialization. GPU idle time and exact kernel-busy shares remain unmeasured.
No CUDA profiler/vendor probe or unrelated Qwen profile was used on this Metal
target. No device peak or nominal roofline was presented as measured headroom.

**Prospective falsifiable claim:** queue step t+1 from the lazy device argmax
before reading token t, following installed mlx_lm.generate_step's actual
mx.async_eval ordering. Hide part of that exposed host interval while preserving
all six complete token streams, Session offsets/rollback/verification and the
unchanged numerical dispatch envelope. Any inequality, state discrepancy,
resource stop, failed quality stage or BENCH REJECT blocks admission. The M1Pro
1.3–1.6ms expectation was a transfer forecast, not M4 evidence. design.md retains
the prospective choice and its correction history.

Compared synchronous ownership, a request-owned immutable cache fork and one
physical request cache. Initial forked-cache commit9364b82b preserves all768
tokens, but exploratory8K TPOT worsens61.917→65.143 and61.742→64.248ms. Retaining
old array handles preventing KV donation is an **inference**, not measured
traffic attribution. Its exact source patch and raw outputs are preserved in
diag/forked-cache.patch, candidate.json, candidate.log and equality-initial.json.
It received no admission benchmark or win claim and is absent from final source.

The selected one-cache design retains a pending top1 and pre-lookahead allocation
capacities, without old KV-array snapshots. Only the unused next row changes.
Every cache offset is restored to the logical consumed offset before return.
Matching caller feedback promotes that row; a changed continuation discards it.
trim_to first drops lookahead and restores speculative native capacity, because
capacity also selects numerical execution near4096. The same state cannot leak
to another request. Abandonment releases request-owned handles; already submitted
device work remains stream-ordered and cannot publish logical state elsewhere.
Tapped verification stays on the unchanged synchronous path, including logits,
hidden taps, multirow verification and rollback. Untapped last_logits/taps retain
their original None behavior.

Prefill is unchanged and queues no extra decode, preserving the TTFT boundary.
The first decode primes lookahead; there is one unused final device step.
The unchanged bench measures Session.prefill_top1 then Session.decode_top1, and
already drains lookahead after its timed token stream. No alternate generation
entry or benchmark arm was added. `ENGINETAILOR_MINICPM_PIPELINE=0` selects the
original synchronous candidate loop; public and tapped engines remain synchronous.
The new method has a VERDICT docstring referring to these exact-source results.

The registered recipe decode-retirement-overlap-device-feedback **HELD** as a
device-feedback/host-retirement mechanism. Its CUDA/GIL-specific42.8% result
does not transfer as a number or measured causal share. The recipe motivated
reuse of the installed schedule, explicit pending-state identity and rollback;
the final M4 gain is established by the registered paired experiment below.

## Registered timing: one draw, complete acceptance set

Exact benchmark, repeats1 (not a single timing sample):

`python -m enginetailor.models.minicpm.bench_longctx run --out runs/minicpm-decode-pipelined-session/bench --primary tpot --baseline-ref 661ca2b5b9a0ce344e236ad505e09bf9950f60e6`

All device stages run through `python -m orchestrate.lock_run` with BOTH
`/tmp/enginetailor-metal.lock` and `~/.cache/enginetailor/metal-measure.lock`.
The benchmark uses one fresh model process per visit, palindromic paired order,
and the accepted parent as baseline. Source is clean at5bc57e7ad13c8252cea3e378a11d11c68e522a92; raw JSON explicitly
records dirty=false and that candidate commit. No optional stopping or redraw.
Timing duration5480.403s (91.34min). **10/10 valid admission blocks**, cap14;
**3/3 valid MLX comparison blocks**, zero contaminated blocks in either stage.
tokens_ok true, all native-Session checks true and all six baseline/candidate
warmup token hashes equal. bench.log ends BENCH ADMIT; full data are
bench/bench-longctx.json, with timing-summary.json as a derived view.

The following baseline/candidate medians are from the10-block admission cohort.
MLX medians come from its separate3-block floor cohort. The candidate/MLX ratios
are the bench's paired floor estimates, not ratios formed by mixing those medians.

### TTFT medians (ms)

| cell | parent | candidate | MLX | candidate/MLX paired ratio |
|---|---:|---:|---:|---:|
|documents-1024|1272.396|1273.729|1300.698|0.979953|
|documents-2048|2695.688|2700.913|2673.835|1.007412|
|documents-4096|5988.618|5989.667|5923.464|1.009094|
|documents-8192|14139.178|14121.697|13533.777|1.046866|
|agent-4096|6021.546|6040.265|5845.780|1.035289|
|agent-8192|14182.242|14169.533|13520.232|1.048497|

### TPOT medians (ms/token)

| cell | parent | candidate | MLX | median reduction | candidate/MLX paired ratio |
|---|---:|---:|---:|---:|---:|
|documents-1024|47.867608|46.097822|49.759035|3.6973%|0.927381|
|documents-2048|48.843177|47.380559|50.477191|2.9945%|0.935863|
|documents-4096|58.408933|54.073760|51.957862|7.4221%|1.043040|
|documents-8192|60.961260|57.116502|54.497946|6.3069%|1.051607|
|agent-4096|58.173834|53.858815|52.077801|7.4175%|1.036581|
|agent-8192|61.052001|57.166243|54.513715|6.3647%|1.049755|

Paired statistics: **TPOT HL gain+6.135023%**, p_faster0.0009765625,
p_slower1.0, no_cell_regression=true. All six cell-level TPOT p_faster values
are0.0009765625. **TTFT HL gain−0.037287%**, p_faster0.75390625,
p_slower0.2783203125, no_cell_regression=true. TTFT itself is not admitted as
a speedup (its admitted=false); it passes the registered TPOT guard. The sums
of per-cell TTFT medians are44299.667708→44295.802729ms, a different descriptive
statistic from the paired HL estimator.

There is a small observed agent4096 TTFT shift6021.546→6040.265ms (+0.311% in
these medians); its paired cell median_gain is−0.422547%, p_slower0.009765625.
It does not meet the unchanged per-cell corrected alpha0.05/6 and1% slowdown
rule. This is reported rather than hidden by the green aggregate guard; cause
is unmeasured. No guard threshold was changed. All reported per-cell latency
improvements are worker measurements, not separate independent confirmations.

## Correctness, complete-answer reviews and source binding

Initial and post-edit smoke checks PASS (smoke-initial.log,
smoke-pipeline.log and smoke-single-cache.log). Relevant CPU suite: **53 passed**
(cpu-tests.log). Synthetic native-KV checks pass for prompt lengths1/255/256/4095,
changed continuations, native growth, trim/resume, invalid-call invariance,
logical cache contents/offsets and abandoned-request release. Actual MiniCPM
checks at255/1023/4095 prefixes preserve tokens through native growth, changed
inputs and trim; the4096 compiled/eager boundary is covered. A separate tapped
model preserves multirow verify_top1 and trim. See diag/*state-checks*.

Fresh post-benchmark diag/final-candidate.json is collected from the final clean
commit. **Every one of768 tokens equals the original synchronous dispatch
parent's complete128-token outputs** (diag/baseline.json). All benchmark warmup
baseline/candidate hashes agree too, using its unmodified Session reference.
longctx-review.json binds the final commit, frozen corpus/original hashes and
complete outputs; longctx-pairs.md retains every original/parent/final triple.
Reviewer: **Codex worker /root (agent)**, read all complete pairs. All six PASS:
four are token-identical to the frozen original, and two short-document answers
are meaning-equivalent with differences inherited from the accepted int8 parent.
For example original documents1024 says “独立运行” versus the inherited “运行”;
documents2048's fixed research-source wording becomes the formal comparison plan.
This scheduling change introduces none of those differences. Both agent cells
retain the exact original amounts and complete forced-EOS continuation. Original
non-JSON arithmetic and noisy fixed128-token continuation are unchanged defects,
not a claim that the model's original answers are factual gold.

Before edits and after the final commit, exact registered
`python -m enginetailor.models.minicpm.gate_ane --variant=candidate` prints
**GATE PASS**. Confident-token agreement remains **1.0→1.0**, with103/89 confident
positions. RMS errors remain0.021166676717740182/0.019844648415486745 against
budgets0.021558138164575476/0.021161104612505248. Worst-position errors remain
0.056196421816700516/0.04173214645315714. This gate covers document1K/2K only;
the full six-cell equality/meaning protocol supplies the longer output coverage.
Final exact command with `--negative-control` prints **CONTROL PASS**, preserving
public anchors and rejecting gross corruption and both realistic degradations.
See baseline-gate.log, final-gate.log, final-control.log and final-guard.log.

After the benchmark, the unchanged absolute controller semantic_compare.py
collected the fresh **16-case agent-suite** receipt under semantic/. It uses the
dispatch-pinned public frozen original (661ca2b5), suite, snapshot and candidate
variant. Both Metal locks were held throughout. semantic-launch.py passes an
inherited /dev/fd/N alias of the already-held canonical lock to avoid reopening
it; no collector source or lock was bypassed. Collection only reuses the frozen
original, never regenerates it. receipt.json, pairs.json/md, candidate.json and
review.json bind the exact final commit. All16 complete original/candidate pairs
were read: **13 identical,3 equivalent**, no pending/uncertain/regressed cases.

Changed-pair review excerpts and reasoning:

- code-zh-fix: “This returns a new sorted list” becomes “This function returns
  a new sorted list”; identical return sorted(items) preserves input immutability.
- retrieve-zh-exception: “无法进行文档分区的重建” becomes “无法进行任何重建操作，直到该异常解除”;
  Mira, restored snapshot and checksum prerequisites are unchanged, and the
  source exception itself prohibits rebuilding while open.
- history-en-plan: “Finalize and commit” becomes “Update docs if needed”;
  complete review, offline validation and /workspace/atlas/docs/cache.md remain.
  The original unrequested commit is removed; the original lack of an explicit
  proposal step is not worsened.

Original wrong dry_run=false, contradictory None-equivalence claim and ignored
Chinese path correction are byte-identical and recorded as inherited defects.
The trusted CPU receipt check prints **SEMANTIC REVIEW ACCEPTED** in
semantic-validation.log. It validates provenance and structured review, not an
independent proof of semantic judgment. No later source commit changed bindings.

## Resources, portfolio and handoff

One resident model process at a time, same immutable environment, no dependency
installation or stock-site-packages change. All device stages used both locks.
No12GiB footprint/4GiB swap-growth/8GiB free-disk guard fired. The benchmark's
swap-out counter is11400370→11400370, swap used1192.38→1184.38MiB; all block
thermal observations are nominal, max observed one-minute load3.1753 and the
run is contended=false. Minimum block-boundary free disk57.454GiB. Individual
timed-arm memory peaks are checked by the protected harness but not retained in
its block JSON; no fabricated benchmark-wide peak is claimed. Final six-cell
diagnostic peaks are4,968,464,384 bytes RSS and6,706,123,332 bytes MLX, not an
isolated causal memory delta.

Only engine.py is committed. RESULT and all runs evidence remain ignored/
untracked, present for supervisor archiving. The final maintained source has
one pipelined selection and the required environment rollback; the rejected
fork design exists only in history/evidence. A transferable draft lives at
runs/minicpm-decode-pipelined-session/recipes/mlx-lookahead-logical-kv-retirement.md
for manager curation; recipes/INDEX and EXPERIENCE edits are outside the compiled
allowlist. The draft distinguishes local results, inferred donation mechanism
and independent acceptance, which remains pending.

The original **2026-10-28T16:53:58Z** deadline and180-minute cap are unchanged.
The full registered draw, final checks and report finish before that deadline,
with supervisor-observation reserve. Worker recommendation is **ENABLE** under
the task's stable-positive-gain policy; scientific saturation, campaign closure
and target delivery are not declared. The deterministic supervisor must now
independently verify the exact candidate, evidence and semantic binding before
any integration. This handoff authorizes no additional experiment or retry.

TASK-DONE minicpm-decode-pipelined-session
