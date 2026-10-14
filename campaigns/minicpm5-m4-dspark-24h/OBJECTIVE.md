# MiniCPM5-2B official DSpark / Apple M4 / 24-hour campaign

## Owner authority and immutable clock

The owner explicitly requested this new campaign in Codex chat
01a10fa7-e2c9-7ab3-a6cf-588880e8b75d, delegated from
01a10974-914e-7b83-a02c-68be9f488f61. Complete native official DSpark support,
independent verification, and local qualified delivery; do not stop at a plan.
Actual work/Goal began 2026-10-06T05:20:37Z. Hard end is
2026-10-07T05:20:37Z (24 hours, including preparation). Reserve at least the final
two hours for final source qualification, full comparison/review, archive,
promotion and public hardware qualification. Source-search cutoff is
2026-10-07T03:20:37Z. Never extend this clock, shorten an acceptance set, or
mistake incomplete search for saturation. Init's later timestamp cannot extend
the owner deadline. Maximum 40 tasks, one Metal worker; ordinary bounded worker
budget 120 minutes, longer only prospectively justified within the hard clock.

Old minicpm5-m4-agent-18h is formally stopped_incomplete and delivered. Do not
continue/reopen it or edit its clock/contracts/state. New campaign uses supported
init --existing-target-ref 6247e326454e347f594ace9e0d3c2f1008d2ff4e, after exact
runtime hash review against the independently qualified source
df295dd7f4c309fb0e30315f81ece536c746c76e / promotion
45a9bf9b3e6a73842f8d040d0fcad990439fbcff. Existing delivered orphan target
1dc682fcde3a80cd6917d0b06d124a79caa112aa has a real M4 qualification receipt
2026-10-06T03:47:50Z; it is never an experiment base.

## Fixed target and real implementation

- Stable target ID minicpm5-2b-m4-bf16-agent-v1; model openbmb/MiniCPM5-2B,
  revision f97400052a43d642bbc6e9975e2397e3ae6a6b52.
- Apple M4, 16 GiB unified memory, B1, BF16 target, greedy/nonthinking,
  context <=4096, output <=256, same native template and 16 bilingual real
  agent questions/four categories, fresh request KV. Generated tools are text,
  never executed.
- Target snapshot /Users/haiyan-mini/Downloads/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52.
- Required official drafter openbmb/MiniCPM5-2B-DSpark: 5 layers,
  323776001 parameters, block_size 7, target_layer_ids [1,10,20,30,39].
  Pin actual upstream revision, config, license and downloaded file hashes.
- Real EngineTailor native drafter -> target verification -> prefix acceptance /
  tail rejection -> KV rollback/position update. Historical ngram proposals,
  ordinary unrelated small-model drafting, calling an existing llama server,
  dummy smoke, API flags alone, or silent disabling are not DSpark support.
- Preserve all five adopted mechanisms: local norm/RoPE compilation,
  decoder-block compilation, complete decode-step compilation, final-position
  prefill head, packed BF16 residual/norm, with explicit compatible selection
  during block verification and exact OFF rollback.

## Reuse and dependencies

Read official local docs at
/Users/haiyan-mini/LocalModels/MiniCPM5-2B-official/docs/MiniCPM5-2B-DSpark-README.md
and MiniCPM5-2B-DSpark-config.json. Existing GGUF is
/Users/haiyan-mini/LocalModels/MiniCPM5-2B-official/models/dspark/MiniCPM5-2.6B-DSpark.gguf.
Review https://github.com/ARahim3/mlx-dspark first: exact commit/license,
MiniCPM support, layer indices, weight mapping and BF16 behavior. Inspect
https://huggingface.co/openbmb/MiniCPM5-2B-DSpark and official llama.cpp DSpark
algorithm. Upstream claimed speeds are not this M4 evidence. Do not retry
SGLang MPS DSpark already rejected by its CUDA/NPU checks; record the boundary.
Only this official 323M BF16 drafter may be downloaded into an isolated cache;
no unrelated large models. Record broad/focused snapshots and generic intake.
The bootstrap CPU reviewer writes campaigns/minicpm5-m4-dspark-24h/ecosystem;
consume/review its files when ready, without allowing discovery to admit itself.

Pinned baseline environment is
/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv (MLX 0.31.2, MLX-LM 0.31.3),
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk. Never overwrite
the qualified shared environment. Any necessary newer MLX/MLX-LM environment
must be isolated, inventoried and separately measured under unchanged precision.

## Before runtime source edits

First freeze THIS campaign's own original full answers, token IDs, finish
reasons, input/settings/template/output/source/weights/environment hashes from
the exact qualified no-draft candidate engine on all 16 questions. Do not
silently select the older public rollback variant. Old frozen answers are only
supplementary evidence. New baseline generation is mandatory before any target
runtime edit. Freeze a BF16 independent oracle corpus for this experiment with
unchanged original teacher-forced semantics; baseline answer collection and
independent reference teacher trajectory remain distinct authorities.

Review the independent DSpark gate adaptation and guard registration separately
as trusted infrastructure before worker candidate edits. Manager may perform
controlled reviewed infrastructure adaptation in an isolated integration lane,
then promote only the reviewed trusted tooling through supported policy; no
worker edits a judge, oracle, benchmark or frozen inputs to pass. Infrastructure
tests cannot qualify runtime. Main target runtime editing is prohibited.

## Mandatory correctness and evidence

Keep trusted BF16 teacher-forced agreement >=98% overall AND per language,
independent corrupt-output negative control, and all complete semantic pairs.
Rare rounding-related isolated top-1 differences follow the original rule;
free-running token bit identity is not a replacement numerical gate. Report
same-source ON/OFF token differences separately as diagnostics. Read ALL full
answer pairs, record reviewer identity/reasons/changed excerpts; uncertain or
regressed cases block acceptance. Bind every review to exact candidate and
output hashes; later commits need fresh collection/review.

Additional DSpark tests must independently exercise actual proposal/verification,
accepted prefix/rejected tail, reject-all/partial/all-accept, correct KV rollback
and offsets, EOS inside a proposed block, output-budget tails, request isolation,
actual block7, and appropriate ctx<=4096 limits. Synthetic state-machine tests
supplement real drafter tests. Require nonzero actual drafter participation,
proposal and accepted counts, output tokens per verify, fallback counts, timing
and peak memory within 16GiB. Fail unsupported configurations explicitly.

## Performance and comparison

First obtain correct selectable DSpark. Primary performance is normal-EOS
complete-answer latency, same precision/version/template/cold KV, EngineTailor
DSpark ON versus OFF. Report TTFT, TPOT, prefill/draft/verify wall shares,
acceptance and peak memory. Do not reward shortened wrong answers.

Prospective default-ON admission rule: ten full counterbalanced ABBA/BAAB
quartets (40 arms), each arm a whole-suite untimed warmup followed by one
measured normal-EOS complete-answer pass; equal-category geometric mean
candidate/OFF ratio <1 with one-sided 95% upper bound <1 on the 10 quartet log
ratios (df9), each case median ratio <=1.03, all quality/resource guards; repeat
the full independent set before admission. Any stable positive gain may ENABLE,
no minimum effect-size floor; >=5% is merely major WIN. Keep all raw rows and
anomalies, no redraw/trimming/optional stopping. Calibrate this new protocol
prospectively with A/A before gains if necessary. Correct support without
stable speedup may integrate as reviewed default-OFF durable support with an
explicit manual option and measured cost; do not label it a speedup or silently
enable it. Preserve no-draft rollback.

Also collect this campaign's ET OFF and ON using the existing comparison method:
16 questions x 5 repetitions normal EOS max256 AND fixed64 diagnostic, retaining
all warmup/measured outputs and full reviews. Do not reduce this set. Historical
SGLang/llama.cpp/MLX results are not remeasured:
/Users/haiyan-mini/LocalModels/MiniCPM5-2B-official/comparison-runs/20261005T021757.251371Z.
Recent df refresh is reports/minicpm-df295dd7-refresh/REPORT.md with adjacent
comparison-summary.json/audit.json/quality-review.json/FINAL-MANIFEST.json;
raw run 20261006T032551.710346Z under that comparison-runs parent. Its
TTFT291.9083/TPOT54.3048/E2E1569.0024ms is historical context, not paired gain.
Historical llama F16+DSpark 292.49/39.33/1167.90 uses another date/precision;
F16 improvement and Q4 regression do not predict our BF16 result.

## Lifecycle, liveness and delivery

Read AGENTS.md, philosophy, architecture, source map, lifecycle, intake,
EXPERIENCE/CAMPAIGNS/BACKLOG and optimization-floor common coverage. Keep old
unresolved directions as context, not reasons to exhaust time on unrelated
optimization. Register a new DSpark preparation direction and bounded TASK.
Use campaign dispatch/task worktrees, strict contracts, Goal managers/workers,
and campaign start (persistent manager plus deterministic supervisor). At
replan_required, write evidence-backed replan and resume; never blindly reset.
After start the tmux manager is sole planner/controller. Bootstrap chat only
reads status and supplies preparation results, does not race PLAN or dispatch.

Every actual Metal model/service/benchmark/qualification uses the ONE common
/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock. Never run two Metal
measurements on shared16GiB. Public run.py and semantic_compare own their lock;
do not nest an external lock. CPU downloads/review may run concurrently.

Keep existing main local modifications and unrelated untracked files intact.
No broad staging, reset, stash, foreign commits or remote pushes. Archive every
terminal task and independently verify; integrate only eligible exact source.
Final read-only source qualification, supported promotion, reviewed schema3
publish-target, actual M4 public run.py check/gate/control/bench/infer and
exact-commit qualification receipt are mandatory. Include DSpark model license,
revision/hash/dependency closure and usable options/reproduction. Report any
budget-blocked portion honestly, preserve verified support, never claim
saturation or complete delivery without actual green evidence.
