# Qwen3-ASR M2 — 24-hour intensive MSL performance continuation

On2026-10-08 the user requested another24hours of optimization, explicitly using
his metal-kernelwiki skill and continuing to pursue maximum performance. Keep
GPT-6-Astra/xhigh, local Apple M2/Metal and actual authored MSL. This is a fresh
successor budget, not a mutation of any prior frozen TASK or failed sample set.

## Target, authority and concrete outcome

Preserve qwen3-asr-17b-m2-bf16-offline-v1: original ModelScope Qwen3-ASR-1.7B BF16,
Apple M2/16GiB, MLX0.31.2, six real zh3/en3 audio inputs, batch1, supplied language,
empty context, greedy/max256 and checkpoint EOS151643/151645. The existing trusted
suite,checkpoint manifest,environment lock,official trajectory and judge own exact
semantics. No package/precision/model/audio/output change can masquerade as a gain.
Use the existing downloaded model and environment. Baseline source is an exact
copy of independently qualified stock b46ed5c; original transcripts are frozen
once for this successor and never replaced with candidate answers.

Primary objective: the largest reproducible positive improvement in complete
request latency on that fixed target, not only correct kernels or fewer graph
nodes. Keep TTFT/decode/memory and full-request timing separate. Ordinary timing
includes real preparation,encoder,prefill,decode,state and completion; no profiler
time,partial-output time or historical candidate context substitutes for it.
Do not promise an optimum or declare saturation from a finite failed search.

## Mandatory actual use of the user's skill

Manager and EVERY implementation/measurement worker must read:
/Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/SKILL.md
and its knowledge/README.md and references/optimization-workflow.md. Installed
knowledge repository is /Users/haiyan-infiniai/Agent4Kernel/metal-kernelwiki,
reviewed revision3187b040f81d98873446cd7e9a8e1ea919eb802a. Record actual observed
revision; do not silently update this checkout or the runtime environment.

Perform an actual relevant query and retrieve the best1–3 mechanism pages with
--follow-sources before selecting/implementing a mechanism. MSL changes require
msl-programming and msl-optimization plus the applicable mechanism page; matrix,
attention,normalization,layout and scheduling work must use its relevant pages.
Retain commands/output, page/source IDs, versions, evidence class, M2 applicability,
and the mechanism used or rejected in TASK evidence and RESULT. A skill name in
prose alone is insufficient. Manager checks retrieval evidence at terminal review.
Local M4/M5 observations and unpublished artifact_refs are not M2 speed evidence;
installed M2/MLX0.31.2 and measured execution govern the current trial.

## Reuse completed code and preserve negative evidence

Do not repeat the old capability ladder. Reuse exact source and immutable proofs
where contracts and bytes are unchanged, then collect fresh quality for changed
candidate commits. Previous correct but unadopted archives include:
- ceffcb74: actual TG256 residual+RMSNorm MSL and both live outputs.
- c279dac1,fa1b6cca,19b7f552: local consumer,decoder block,complete decode-step graphs.
- 649e8f5: decode gate/up consolidation,correct but mixed local performance.
- 4b8db51: complete audio encoder compilation,correct but locally mixed.
- 0b3d264: full text prefill compilation,correct but locally mixed.
- 8045e5e: actual Q/K RMSNorm/RoPE MSL,exact state and mixed local block timing.
- 0781f2c: TG256 attention source exists but timed out before independent handoff;
  treat it as unqualified until a new bounded source-bound check succeeds.
Resolve full SHAs and exact diffs through their run archives before reuse. An
archive-only commit is not an accepted integration base or a new performance win.
Native stock remains available. TG32 residual geometry's local loss is preserved;
reopen only on changed measured preconditions. Preserve all eight failed controls,
all incomplete12/40 and29/40 source comparisons and startup failures unchanged.

## Feasible measurement and task budget — required correction

Previous reports demonstrated under-budgeted measurements: a geometric headline
was multiplied by480requests, while the actual arithmetic request sum and observed
complete-arm wall envelopes required substantially more time. Use preserved
manager-evidence/source-pair-budget-diagnosis.json from the10hour run, not a new
unnecessary pilot, to calculate a prospective task budget.

Default worker hard cap is2hours. Before dispatch, budget preparation/JIT, actual
sum of warmup+measured request durations, full quality and semantic collection,
analysis, report, handoff and independent-verification margin. Use conservative
observed arm envelopes and explicit uncertainty, not geomean×request count.
Reserve at least20minutes of the worker budget for final quality/report/handoff;
reserve more when the bound requires it. Do not start a fixed set that cannot fit.
If a stage fails or no longer fits, write an honest finished RESULT and handoff
with uncompleted requirements explicit; do not spend the final minutes polishing
prose until the task has no report. Save compact progress artifacts during work;
only publish terminal RESULT/TASK-DONE after its actual disposition is settled.

The two previous source comparisons are incomplete, not valid unfavorable full
sets. A new independently identified complete set under a prospectively enlarged
budget and justified apparatus is permitted. Never append rows to old sets,
resume an interrupted draw, infer missing rows or select a new sample count after
seeing outcomes. Completed failed calibration sets must not be redrawn unchanged.

First priority is obtaining a feasible, complete, contemporaneous stock/candidate
comparison with proven immutable-weight ownership and actual full outputs. The
corrected shared-weight observation has positive/negative checks and707parameter
proofs; reuse and independently validate its boundary rather than repeating the
unsupported BF16 DLPack export. Source/binding/precheck failure must stop before
expensive timing. This comparison can be exploratory while apparatus is unqualified,
but must be clearly labelled and cannot by itself admit a gain.

## Performance search and acceptance

Prioritize measured critical-path consumers and removed work: complete attention,
projection/MLP,output head,encoder/prefill,KV/state/layout,constant construction and
host scheduling as supported by evidence. Use real shapes and complete consumers.
A source-level vector,barrier removal,cache reuse or graph node count is not proof
of the hardware effect. For new MSL retain actual source,generated signatures,
templates,launch geometry,compiled/evaluated outputs and model-path selection.
Avoid disconnected microbenchmarks and unbounded parameter sweeps.

Explore promising source changes even if the performance apparatus remains
unqualified; keep such trials archive-only/defaultOFF. Once a measurement
arrangement is qualified, use an actual performance-admission TASK rather than
marking every task archive-only by construction. Any stable positive gain may be
ENABLE;5percent is an optional major-WIN label,not a minimum integration floor.
The starting admission protocol remains prospectively fixed ten paired quartets,
upper one-sided95percent mean-log ratio<0 and3percent per-case guards, with fresh
independent confirmation. A separately specified apparatus change needs concrete
new evidence and prospective review. No post-hoc threshold relaxation, trimming,
normalization, optional stopping or redrawing until a favorable result appears.

All source acceptance also requires unchanged teacher-forced top1>=98percent
overall AND per language, corrupt control, complete before/after transcript review,
source/model/audio/corpus identity, CPU smoke and independent supervisor checks.
Worker cannot modify oracle,gate,benchmark,semantics or frozen originals. Preserve
all failed source and measurements in archives; no routine reject remains live.
Faster wrong/incomplete outputs are failures. Caller/provider failures are not
numerical-model failures or evidence against a kernel hypothesis.

SGLang-Omni comparisons must match model,assets,stopping,hardware,precision policy
and timing scope. The old standalone native and synchronous replay numbers have
different boundaries and intermediate precision; refresh a same-day matched
anchor before claiming parity or superiority. No HTTP claim from standalone code.

## Reliable execution, custody and finish

Manager and workers: gpt-6-astra,xhigh,fast0,observable tracked Goal with actual
activity. Use the existing clean-client-context launcher recorded by the prior
manager; never change model/effort to work around startup. A ready banner/Goal
creation is insufficient if the exact worker Goal has zero work and is blocked.
Check actual Goal activity promptly; diagnose a startup failure within a bounded
few minutes rather than burning a2hour task budget. Preserve failed attempts and
never count them as tested source hypotheses. No package or auth-secret changes.

Start via canonical campaign loop,one manager,deterministic supervisor and one
worker at a time. Every model/device command holds the existing global lock
/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock; no nested locks,
parallel model loads,unrelated-app termination or system power/memory changes.
CPU preparation and knowledge retrieval need no device ownership. Keep observation
proportionate and record it; host load/swap/thermal reports do not alone prove cause.

Budget24hours wall from creation,max128tasks safety bound,default worker2hours.
Reserve final90minutes for exact accepted-source qualification,independent archive,
reproduction and final report. No silent deadline extension or early six-task cap.
After every terminal event review exact evidence and dispatch the next legal
experiment or evidence-close/replan. Three STOPs require a reasoned replan while
budget remains; they do not declare scientific completion. Do not ask the user
for routine next-task choices already authorized by this objective.

Tensor/device binaries stay outside Git with URI/hash/size/producer/reproduction
manifests. Preserve all existing source,corpora and evidence. Use canonical
recovery for archival representation failures, not deletion or false receipt.
Qualified source promotion and actual ASR public delivery remain separate gates;
existing audio-interface/export limitations must be reported accurately. No remote
push is requested. Final report must distinguish tested MSL, correctness, complete
comparative evidence,accepted performance,selected runtime and unresolved headroom.
