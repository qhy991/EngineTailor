# MiniCPM5 M4 wavefront transfer: bounded G6 research lane

Issue: https://github.com/qhy991/EngineTailor/issues/148

## Authorization and ownership

Owner request, 2026-11-02: complete the six wavefront paper experiment groups and concurrently start cross-model transfer on Mac mini or haiyan-mac. This lane owns the pure-attention MiniCPM5 component of G6. The Jev study lane owns G1–G5 and the original hybrid-model component of G6. The root is the sole Issue/Project writer and owns remote controller preparation and launch.

Do not alter an existing campaign, worker, deadline, task contract or baseline. Do not stop, pause, renice or compete with a foreign hardware job. No new environment installation, judge changes, source promotion or target publication is authorized by this research objective. Archive negative results and incomplete evidence without relabelling them as wins.

## Fixed target and trusted seed

- Model: `openbmb/MiniCPM5-2B`, revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52`; pure causal Llama-style attention, 42 layers, hidden 2048, intermediate 6144, 16 query heads and 2 KV heads.
- Hardware: Apple M4, 16 GiB unified memory, Mac mini. One serial request and one model process at a time.
- Stable existing target: `minicpm5-2b-m4-bf16-agent-v1`.
- Runtime seed: trusted merged main `76703822f1b34c7e94e9c33d1e95f023e1e02bdd`. Use `campaign init --existing-target-ref` through the canonical lifecycle. Never use unqualified `705aa2a` or import its private long-context evaluator/runtime into this study.
- Snapshot, already present: `/Users/haiyan-mini/Agent4Kernel/models/MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52`.
- Workload: the exact sixteen bilingual real inputs in `targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json`. Preserve native chat/tool templates, greedy non-thinking generation, checkpoint EOS, output cap 256 and context cap 4096. Preserve complete decode, complete answers and finish reasons.
- Existing trusted numerical corpus: `targets/minicpm5-2b-m4-bf16-agent-v1/reference/oracle.json`, content digest `622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8`. Do not replace or regenerate it.
- Main corpus prompt lengths are 76–2032 tokens. The two long actual cells are `retrieve-en-exception` (2029) and `retrieve-zh-exception` (2032); other prompts are 76–342. They drive the first transfer probe; all sixteen remain quality and regression guards. Context capacity 4096 does not establish that 4096-token inputs were measured. New 1K/4K cases require a separately identified, frozen real-input extension before use; 8K/16K/32K are excluded by this target contract.

## Prepared runtime and agent profile

Use existing `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python` for both GPU baseline and Core ML probe. CPU metadata inspection found MLX 0.32.3, MLX-LM 0.32.0, CoreMLTools 9.0, NumPy 2.5.4 and Transformers 5.19.0. Recheck the full inventory and boot at task preparation. This runtime is not automatically qualified by the historical target environment lock. Collect a new source-bound baseline under this environment before candidate diagnostics.

Do not install CoreMLTools into `/Users/haiyan-mini/Agent4Kernel/et-transfer-verify-env-20261101`. Do not use the older `enginetailor-mac-ane-venv` (MLX 0.31.2, MLX-LM 0.31.3) as an interchangeable timing arm.

Prepared profile: `/Users/haiyan-mini/.config/enginetailor/agent-profile-glm-ds.json`. It selects GLM-5.3/high for manager and worker, DeepSeek-v4.1-flash-1017/xhigh for first chaser, GLM-5.3/high for second chaser. Read the profile through existing launch machinery; never copy credentials or env-file contents into task artifacts.

## Bounded budget and lifecycle

- Total campaign wall: 24 hours from initialization, no automatic renewal.
- At most eight bounded tasks; at most four hours per worker; one worker on this host.
- First task is a transfer fit/placement/quality/speed probe, `change_class: measurement`, `integration_policy: archive_only`, no runtime source edits, HEAD fixed at the immutable dispatch base. Diagnostic code lives under its run evidence tree.
- All required preparation and later tasks remain within the same 24-hour budget. Reserve at least 90 minutes for final review/archive. A busy upstream campaign does not extend the clock.
- Canonical `campaign start` owns manager and supervisor liveness. The manager must not equate first-probe completion with G6 completion. It reports tested, rejected and unmeasured steps separately.
- No runtime admission occurs in this archive-only lane. A later source candidate needs a separate compiled contract, unchanged registered gate/control, complete semantic review, independently confirmed paired performance and final qualification.

## Deferred device-start predicate

CPU-only preparation and manager startup may proceed now. Keep `minicpm5-wf-prefill-transfer` blocked until the CPU-only `wait_for_host.py` watcher writes this lane's source-bound `host-release.json`, uses canonical `set-direction` to release that direction and notifies the manager. The watcher is the sole release-receipt writer; the manager may prepare contracts but must not self-authorize device dispatch. A release receipt is required before every first device dispatch in this lane. Before writing it, the watcher verifies and records all of the following:

1. Foreign campaign `/Users/haiyan-mini/Agent4Kernel/et-transfer-minicpm-verify-20261101/campaigns/minicpm5-m4-semantic-verification-20261102/campaign_state.json` is terminal under its actual canonical schema. Do not stop or finalize it. Its second confirmation and independent verification may still run after the first worker ends.
2. Every task owned by that campaign is terminal/archived and there is no live manager-owned model, benchmark, profiler or verifier using the device. Cross-check state against process, owner and terminal receipts. A stale status or momentary gap between benchmark arms is not release.
3. BOTH `/tmp/enginetailor-metal.lock` and `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock` are free. A new device process then acquires both in the established order with bounded queue time and holds them for its complete device lifetime. Recheck for any other foreign owner.

At intake, the foreign task `minicpm-semantic-primary-fixed-20261102` was running; its worker deadline was 2026-11-02T02:43:43Z and the campaign deadline was 2026-11-02T06:24:15Z. These timestamps are historical observations, not a timer-based authorization to start. Read current state again at dispatch.

Root starts `wait_for_host.py` separately with the prepared interpreter. It polls every30seconds, stops at the new campaign deadline or after24hours, and records unknown/missing state as waiting. Its nonblocking lock probe does not reserve the device after release; each task still acquires both locks and rechecks for foreign owners. `launch.sh` only starts the canonical CPU manager/supervisor loop. Its optional `--replace-manager` is reserved for an explicit root invocation and affects this lane's manager only.

Use one model process, a 1 GiB MLX cache cap and a 12 GiB process-footprint cap. Stop the new task's device stage on 4 GiB new swap growth, thermal pressure or free disk below 8 GiB. Freeze block invalidation prospectively using main's #136 rule. Preserve invalid blocks and bounded replacement caps. Never change the rule after observing candidate gains.

## Existing verifier and measurement readiness

The trusted seed contains registered `enginetailor.models.minicpm.gate`, its >=98% teacher-forced agreement scorer overall and per language, corrupt-output control and `enginetailor.models.minicpm.smoke`. The gate consumes the unchanged original reference trajectories. Run the known-candidate gate and control after device release under the selected current environment. A baseline failure is input/runtime preparation failure, not permission to loosen the gate.

The seed's `enginetailor.models.minicpm.bench` reports synchronized TTFT, decode milliseconds per token and whole fixed-reference request latency. It is a single-arm diagnostic, not a paired A/A acceptance harness. Reuse its timed boundary without claiming it provides paired admission. A run-local prospective comparison wrapper must prepare and calibrate baseline/twin pairs before a speed claim; pin the wrapper and rank-statistics implementation. No unmerged `bench_longctx`, `gate_ane` or semantic-primary source is required or permitted.

The natural generation loop is present in `orchestrate/target_minicpm.py:infer`: it starts with `Session.prefill_top1`, consumes each model-produced token through `decode_top1`, stops at checkpoint EOS or 256 tokens, and retains raw text and finish reason. Use that generation contract for new frozen baseline answers and candidate answer pairs. Fixed-reference timing and teacher-forced logits do not replace complete free-running answers.

Read `enginetailor-measurement-design`, its Metal reference, `apple-ane` and lessons, `enginetailor-engine-design`, and applicable acceptance/profiling skills. Run CPU-only host_check and prospective admission-power analysis. Preserve source, environment, boot, corpus, weight identity and profile facts with every receipt.

## First archive-only transfer probe

1. **Fresh baseline before any patch.** On the trusted seed in the selected environment, collect all sixteen complete natural answers once, bind inputs/template/generation/source and freeze them outside the runtime source tree. Run trusted numerical gate/control and baseline timing. Do not overwrite the historical oracle or any foreign corpus. Complete semantic baseline review.
2. **One-layer fit before 42 programs.** Capture production MLP inputs and corresponding mixer state from a long real request. Start with one representative layer, not all 42. Build bounded static shapes relevant to actual K=2 chunks, such as PAD1024 for the two approximately 2030-token cases; use a second shape only if a measured comparison requires it. Verify executable placement with the supported compute-plan mechanism, compare against an FP32 calculation of the exact stored weights and captured inputs, and report Core ML internal and Python wall times separately. Record compilation, logical weight bytes, process memory and swap. Unsupported placement or numerical failure is NO-GO.
3. **Matched computation.** The trusted target keeps BF16 weights. ANE FP16 execution is a numerically different candidate, not a free precision conversion. Keep the main BF16 path as end-to-end comparator. If using FP16 GPU/ANE for mechanistic comparison, include a GPU-FP16 control and label its separate scope. Never attribute BF16-to-FP16 arithmetic gains to overlap. Do not change the protected gate or anchor budget.
4. **Price actual overlap.** On captured real activations, measure GPU mixer/MLP, ANE fused whole-MLP and their composition at the selected shape. Submit only ready GPU work. Measure after materialization and under the actual bridge. Distinguish prepare, predict wall, device service and join; do not count nested intervals twice. Reject a probe whose useful gain is not distinguishable from overhead/noise under prospective calibration.
5. **GPU-only chunking correctness.** Use actual native KV objects and original RoPE offsets. Preserve all42 layers, residual/norm order, output-head behavior, prefill offset and subsequent decode cache. Compare full/chunked logits and KV at boundaries before introducing ANE. The Jev MLX-VLM class patch is not a MiniCPM adapter and must not be copied blindly.
6. **Bounded wavefront prototype only on GO.** Begin with K=2 on real long cells, retaining the selected main candidate for all short prompts and all decode steps. Compare unchanged GPU, GPU K=2, same-shape serial ANE and cross-layer lookahead using identical chunks/programs/bridge in the relevant arms. Check numerical and full-output behavior before performance measurement. Probe-local patching must be reversible and request state isolated. An unchanged-tip gate PASS does not qualify a monkey-patched diagnostic arm.

## Required reports and G6 completion boundary

Each task RESULT names exact source/runtime/program shape, actual cells, gate and control scope, complete output pairs and semantic verdicts, placement, resource observations, paired samples/noise, rejected variants and remaining work. Include absolute TTFT, complete request latency and decode cost per case; preserve one-time load and cold-first-request cost separately. Keep operator, forward, fixed-trajectory and natural-generation evidence distinct.

The lane's final G6 report must say which parts of the causal prefill schedule transfer from Jev, which state/bridge changes were needed, and whether the selected path improves the full declared workload under quality and decode guards. A representative-layer win is not model transfer. A negative or resource-limited transfer is a valid bounded conclusion if its failing mechanism and missing cases are explicit. Cross-model gains must be compared within each model's own baseline; do not pool Jev classification and MiniCPM generation statistics.

Whole-model ANE setup is conditional on measured fit. The42-layer program payload may be materially larger than Jev's24-layer payload; loaded object count is not physical residency evidence. Keep only one selected shape family during first full-stack pricing where possible. Additional shapes, tensor partitions or K=4 require a bounded task and budget, not automatic expansion.

Final numerical/semantic/performance admission remains independent and source-bound. This research lane does not publish a new target or claim general decode acceleration.

## G6 evidence completion amendment, 2026-11-02

Jev on M1 plus MiniCPM5 on M4 is the first transfer pair, but it changes model and chip together. That pair alone does not complete G6's independent model/hardware test. Prepare at least a third cell: the same model on both chips, so that one chip also hosts both model structures. First inspect existing prepared Jev-on-M4 or MiniCPM5-on-M1 assets and environments without model loads. Register any additional tuple as a separate bounded target campaign, never change this campaign's fixed target or borrow another target's qualification. Keep extra work within the overall study deadlines and serialize on each host. Existing environments and references remain immutable; any missing environment/data preparation needs an explicit source-bound bootstrap task before inference. If the third cell cannot be prepared or measured within the declared budget, mark G6 partially completed with that exact missing cell. Do not infer architectural generality from the confounded two-cell pair or call the group complete.

Only root may apply independently reviewed controller infrastructure repairs. Managers/workers must not change commit-pin validation, numerical gates or frozen source/evidence semantics to work around a dispatch refusal. The reviewed producer fix is tracked in PR150. Continue CPU contracts while waiting for the source-bound release receipt; no device stage is authorized by a time estimate or a blank lock interval alone.
