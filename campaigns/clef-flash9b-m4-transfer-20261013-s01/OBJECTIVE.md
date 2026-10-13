# CLEF Flash9B / M4: bounded Metal experience transfer

The user explicitly requested transferring feasible optimization experience from
all current Metal branches to CLEF, then selected a new experiment on this M4
mini. This is a new target, not renewal of any M1 Pro task or its budget.

## Target

- ID: clef-flash9b-4bit-m4-text-b1-4k-v1.
- Model: mlx-community/clef-flash-4bit at b5adbe2c3a95200d4bf04a0727c8ec457157d5e1.
- Model path: /Users/haiyan-mini/Agent4Kernel/models/clef-flash-4bit-b5adbe2.
- Environment: /Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python;
  MLX 0.32.3, MLX-LM 0.32.0, MLX-VLM 0.7.4. Verify installed lock before execution.
- Apple M4 Mac16,10, 16 GiB unified memory; this host only.
- Serial text-only SystemOne records, batch 1, <=4096 encoded tokens, no
  truncation. Preserve all joint-head logits/probabilities and question order.
  This is decision classification, not autoregressive text generation.

## Outcome and budget

Establish one stock M4 reference and try at most one source-supported transfer
candidate, then independently verify if eligible. Maximum 2 wall hours from
campaign initialization, at most 3 tasks and 1 worker. Reserve the final 30
minutes for verification and evidence. Stop incomplete when preparation cannot
fit; do not continue indefinitely, inherit old budgets or declare saturation.
Keep source changes on campaign/task branches. No remote publication requested.

## Read first and reconcile

Use current root AGENTS.md, lifecycle, design/acceptance skills, EXPERIENCE,
CAMPAIGNS and BACKLOG. Inspect trusted current status before starting work.
The main reports/clef-metal-transfer-20261013 report is preparation only.
Pinned research reference origin/codex/clef-msl-reviewed-20261011 at343936c1
contains docs/research/layer-optimization-20261013. Its archive verify.py passed
89 files and320 timing blocks on CPU. Read its BASELINE, IMPLEMENTATIONS,
NEXT-TASK, lessons and actual sources/evidence. M1 Pro r01-r06 are not_admitted;
never claim a successful transfer by rerunning unchanged rejected candidates.
Origin/codex/mini-metal-experience atcaa4f812 and current main recipes provide
additional BF16 lifecycle, profiling and numerical caveats. Inventory other
relevant local refs and cite exact source commits. Do not mix M1 Pro/M4 timing.

## Preparation before any optimization

Register a broad ecosystem snapshot/intake under the exact new target before
dispatch. Official model page was checked and exact Hub revision resolved;
this alone is not a complete intake. Consult official MLX/MLX-VLM and model
sources along with local recipes; record deferred/incompatible candidates.

Fresh base does not contain CLEF. Establish a reviewed trusted reference and
gate adaptation from the exact upstream loader and archived reference sources,
without altering their computational semantics or any historical judge. The
M1 Pro protocol hardcodes environment, corpus and dates: do not monkeypatch it
into accepting M4 or claim the draft native-hmz adapter is runnable. Bootstrap
trusted infrastructure separately before source candidate dispatch; if review
cannot complete within budget, retain a precise preparation result and stop.
Use repository preparation/lifecycle interfaces, never improvise task refs.

Freeze a small meaningful Chinese/English SystemOne suite before source edits,
including choice/score/noul outputs, short/long state and multi-question cases.
Save exact input serialization/tokens, complete stock outputs and all hashes.
Review original/candidate full outputs semantically, preserving unchanged model
mistakes. Independent finite/shape/order checks and a corrupt-output negative
control are mandatory. Prospectively select numerical criteria from reviewed
CLEF evidence; never apply the Qwen3 98% language-token threshold. No candidate
may alter the reference, suite, head, stopping/truncation or acceptance rule.

First establish resource feasibility and reference A/A timing. Preserve complete
request work in timing, including required dequantization and output evaluation.
Measure a source-bound bottleneck before choosing the single candidate. Local
operator filtering does not admit source. An exact shape/state check alone is
not full-model correctness. Do not claim original542 qualification unless its
exact assets are available and actually run; a new small suite is scoped evidence.

## Candidate disposition

Qwen Image packed Q4 output-row concatenation with scales/biases is a conditional
idea, not a CLEF win; archived CLEF packed b/a fusion already failed fidelity.
Only a distinct, source-supported region qualifies for a new trial. Prepared
resident BF16 cannot be silently substituted for the archived per-call dense
MLP baseline; new lifetime changes require explicit target/measurement review.
MSL recurrence is screened research, not a qualified33% gain. Do not repeat
compile-boundary or stream-count variants without a new removable-cost basis.
Assess local/block/whole-forward graph scope separately and retain open items.

Before timing, freeze randomized paired repeats, directional stability rule and
resource guardrails. Any stable positive E2E gain may qualify ENABLE; no arbitrary
1%/5% integration floor. Require independent paired confirmation, semantic review,
registered numerical gate and exact source binding. On inconclusive or failed
results retain rollback and evidence; do not redraw until significance appears.

## Device ownership

All model load, GPU compilation, correctness, profiling and timing use the shared
/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock with bounded queue and
inside-lock runtime deadlines. Verify all relevant current Metal users use that
same lease; the historical /tmp/enginetailor-metal.lock alone does not serialize
this host. No competing model services. Stop broad CPU activity during timing.
No swap/wired-memory tuning, system repair or large trace capture is authorized
as an implicit workaround. Keep one checkpoint copy and bound memory on16GiB.

## Liveness and finish

Start via campaign start, with a Codex tracked Goal manager and deterministic
supervisor. Manager handles routine choices and verified terminal events, never
asks the user to choose ordinary next experiments. Qualify, archive and report
exact results; publish/promote only through lifecycle when independently eligible.
An unresolved gate adaptation or unavailable hardware is an honest incomplete
outcome, not permission to bypass it. No remote push.

## Initialization recovery binding

Prior zero-task initialization is terminal escalated, with INITIALIZATION-REVIEW.md
under campaigns/clef-flash9b-m4-transfer-20261013. This s01 uses freshly verified
base0f0e9e8b. Absolute hard deadline remains2026-10-13T16:38:07Z (2026-10-14
00:38:07 Asia/Shanghai), source cutoff16:08:07Z. Earlier preparation time is
not refunded. Model download is already running outside GPU; inspect exact files
and Hub local metadata before loading. Do not launch duplicate downloads.
Isolated environment installation completed; record its exact package lock.
Root launcher shell pins Xcode compiler plus matching SDK for CPU torch smoke.
