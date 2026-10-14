---
slug: qwen-extreme-os2701-calibration
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none introduced; same-source calibration only
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_before: 216.28933042270734
metric_after: 216.23757259534256
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
fp8_baseline_attr:
recipe_outcomes: feedback-rollout-gate-length-must-match-production=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: qwen-extreme-os2701-calibration
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete same-source worker full40 meets new-OS calibration rules with quality/control and all1920 answer joins; archive only, no source admission, independent confirmation still required.
direction_evidence: RESULT.md,runs/qwen-extreme-os2701-calibration/evidence/analysis.json,runs/qwen-extreme-os2701-calibration/evidence/gate.log,runs/qwen-extreme-os2701-calibration/evidence/control.log,runs/qwen-extreme-os2701-calibration/evidence/occurrence-review.json,runs/qwen-extreme-os2701-calibration/evidence/profile-analysis.json
direction_reopen_trigger: No identical redraw; manager may advance only after independent full40 and exact binding/answer/profile audit. Failed confirmation requires a causally distinct diagnosis or separately reviewed changed condition.
summary: Worker macOS27.0.1 calibration PASS with full quality/control/meaning/resource evidence and bounded profile; STOP/archive-only at unchanged df22, zero source commits.
---

**STOP / TESTED_STOP, GATE PASS, archive only.** One registered same-source calibration in macOS27.0.1/build26A434 completed. HEAD remains `df22b0b8cf10bd820643a0b5325a33b53b99b32b`, equal to `.task-base`. No runtime, oracle, judge, dependency, controller, recipe or variant was changed. No worker-owned source exists to commit; zero commits is the explicit measurement contract. RESULT.md and task evidence remain untracked for supervisor archival. Existing VERDICT documentation is untouched.

**Supervisor independent full40 and its audit remain pending at handoff.** The worker gate field named `independent_measured_answer_review` records this draw's1920 joins, not a second draw. This report cannot close floor0.2, nominate source, declare saturation or qualify/deliver a target.

The earlier manager bound 01:45:53Z governs this worker, with the final ten minutes reserved for handoff. Independent full40/quality/control/review/archive remains supervisor-owned. No clock extension or shortened acceptance set.

## Fixed contract and custody

Read .task-contract.json first, TASK.md, PHILOSOPHY/ARCHITECTURE, controller campaign OBJECTIVE/PLAN/OPTIMIZATION-COVERAGE and ENVIRONMENT-EPOCH, and METAL-OPTIMIZATION-PROGRAM. contract-audit.log independently compiles TASK and compares every target, benchmark argv/environment, repeat, metric/direction, acceptance, policy and complete noise/budget field. No legacy ambiguity.

Target: Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca, M4/16GiB, BF16 fusion, MLX0.31.2/MLX-LM0.31.3/Python3.14.3; 16 bilingual real questions/four equal categories, B1/concurrency1, ctx2048/max160, greedy native no-thinking template, normal EOS and fresh KV. Pinned venv/checkpoint/TMPDIR follow TASK. No package changes, downloads, CUDA probe or device reselection.

Smoke and trusted source/oracle guard pass. All task evidence is beneath runs/qwen-extreme-os2701-calibration/. evidence/bindings-audit.json rehashes actual checkpoint/frozen artifacts, retokenizes all16 prompts/EOS, records41 package versions and647 MLX/MLX-LM/Metal package-file hashes with applicable RECORD validation, platform/sw_vers and producer pins. evidence/runtime-inventory.json verifies all280 repository runtime blobs against dispatch Git blobs. Current hashes do not prove historical installed byte equality. The initial custody helper failed on an unused nonexistent import; its log is preserved. Removing that unused import yielded bindings-audit-complete.log PASS before model work.

Frozen original SHA2562965375d2082ef7727b677ab1cfe7a35e45c2d9ed6a3b2f4d0038ede9a179144; suite502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a; inputs92442b1598e3a6974da9c79b96d111a6cb5124138e9c2ba1c9bcec54ceff261b. No original regenerated. Trusted bench0bdc5fd84557341670deacdf7532d9da145fddf6d763963230f10b5758370be3 and gate84427409118efcb4c479513a7d40b3e7fecc92f2de03ca526aea027cea31c6c6 match historical studies.

## Hypothesis and memory

Hypothesis: the single complete new-OS unchanged-source full40 meets the registered df9 interval-containing1 criterion, per-case ratio<=1.03, TTFT/TPOT<=1.03 and quality/meaning/resource/cleanup checks. OS change is the sole new-draw trigger, not an assumed cure. Old macOS27.0 worker PASS and independent FAIL remain separate and immutable; independent ratio0.9951712176311537 and interval0.9914753442409858–0.9988808679449692 remain FAIL.

Consulted INDEX/EXPERIENCE and repository profiling skill. feedback-rollout-gate-length-must-match-production applies as full trajectory discipline, without importing its Oasis numerical effect. ceiling-estimates-expire-when-the-tip-moves requires current consumer evidence, without importing old3.979ms as removable time. Prior one-row/SIMD and unchanged full-step rejects are excluded. No new source lever, recipe or runtime variant.

## Pre-model invocation failure

Initial semantic parent used python -P, which did not propagate to its child. Candidate import failed00:55:15Z before candidate.json or model collection. The failed receipt and six artifacts remain. CPU import-collision.log reproduces cProfile resolving adjacent profile.py and missing profile.run; import-safe.log proves inherited PYTHONSAFEPATH=1 restores AutoTokenizer import without package change. This is an invocation error, not a model exit or calibration draw.

Escalated through supported campaign notify for controller-owned recovery because workers cannot move/delete evidence. An initial direct-script notify invocation failed a relative import; the supported module invocation succeeded. Controller recovery at01:05:16Z preserved all six failed files under `semantic-import-failed-20261009T005508Z` with identical hashes and released canonical semantic/. `evidence/controller-semantic-recovery.json` records custody. The worker did not move/delete those files. Recovered canonical collection used PYTHONSAFEPATH=1 inherited by the child and completed normally. This repaired an invocation before model outputs or timing collection; no failed model exit or acceptance draw was forgiven.

## Exact execution and complete acceptance

Benchmark invoked **once**,01:07:22–01:20:52Z, exit0:

```sh
PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=calibrate
```

Exact guardrail is that command plus `--negative-control`, invoked once01:21:34–01:21:59Z, exit0. Full logs and start/finish/exit files are in evidence/. The older task-local gate was not substituted. All model jobs held the common Metal lock once: semantic collection and profile observers own theirs; benchmark/control use the exact wrapper. No nested lock, resident model between jobs, parallel model/heavy build, unrelated application termination or quiet-window veto. Inherited CUDA_VISIBLE_DEVICES=0 stayed untouched. No clock extension, shortened protocol, trimming, pooling, favorable redraw or optional stopping.

I read all16 complete original/candidate answers, prompts and rubric in `semantic/pairs.md` and recorded identified case-specific judgments and full excerpts in `review.json`. All complete token/text/raw-text/EOS outputs are identical, with no replacement/control characters or introduced refusal/truncation. Original errors remain visible: Chinese house says 魔法部; Chinese platform omits the platform; English platform says London Eye/platform1; both Voldemort names are wrong; both false-premise answers affirm Slytherin; Chinese Ron reasoning is wrong; English breakfast response is unsupported and omits Draco. These are original errors, not new regressions. Correct retrieval, English reasoning and Chinese unknown-information behavior remain unchanged. Trusted `--check-review` prints SEMANTIC REVIEW ACCEPTED.

| Check | Current worker result |
|---|---|
|Teacher-forced overall, both paths|220/222 =99.099%, PASS|
|English, both paths|112/113 =99.115%, PASS|
|Chinese, both paths|108/109 =99.083%, PASS|
|Corrupt control, both paths|0/222; EN0/113, ZH0/109; CONTROL PASS|
|Registered primary A-label → B-label|216.289330423 →216.237572595ms|
|B/A ratio|0.999760700968|
|Registered df9 interval endpoints|0.992802115454,1.006768059457; contains1|
|Largest per-case median ratio|1.015396427622 <1.03|
|Aggregate TTFT|48.625995209 →48.288816628ms; ratio0.993065878036|
|Aggregate TPOT|15.550067714 →15.507841278ms; ratio0.997284485417|
|Coverage|40/40 arms, ten counterbalanced ABBA/BAAB quartets|
|Complete answer occurrences|640 warmupHTTP+640 measuredHTTP+640 native =1920/1920|

The primary is the registered geometric mean across arm scores, distinct from the category score of per-case medians. Identical A/B source means this difference is **sampling variation, not a speedup or source admission**. Every raw sample remains in `realqa/calibrate-1791508082695895000-87137/`; receipt SHA256 `53d1832142a97ec1574b62697f2169b065e87f6977d1cf9b637fa5cd367229fa`. `evidence/analysis.json`, full gate/control JSON/logs, `occurrence-review.json` and `lifecycle-analysis.json` support the table.

The trusted gate joined all1920 outputs to this exact source's reviewed answers. Separate CPU audit rechecked every receipt artifact hash, prompt, full token/raw-text/text/finish join, all40 source/environment bindings and all40 successful server exits. Term-to-reap min/median/max428.9395/468.9442/674.3452ms; normal runner close, source validation and reap events remain in raw logs. No failed exit was forgiven. Max primary allocator1,348,834,536bytes; quality including fixed-shape diagnostic1,798,520,964bytes. All host swap counters are valid and nondecreasing; host-wide swap remains telemetry.

## Fresh bounded selected-consumer profile

Only after worker PASS, copied the three prescribed archived observers. `profile-adaptation.json` records original/current hashes: only native observer TREE changed; consumer observer and complete-head wrapper are byte-identical. The native observer retains an obsolete historical bridge-failure reason literal; it does not describe this green draw. Native observer ran once, then head wrapper once (which runs consumer observer); no separate consumer launch. Both owned the common lock and exited0. `profile-execution.json`:01:22:28.561–01:22:53.210Z,24.649seconds within the600-second limit and handoff reserve. No runtime prototype or source candidate.

`profile-analysis.json` verifies32 plain/instrumented native answers plus the consumer answer against the16 fully read payloads: **1953 reviewed occurrences total**, no distinct unreviewed payload. All896 full-capacity KV arrays and offsets match bitwise;448 initial layer cache allocations, zero growth. BF16 KV[1,8,256,128], offsets35–95, RoPE table capacity1024. Profile peak1,380,734,184bytes; head/consumer peak1,287,015,232bytes. Cached allocation is zero after close; small native diagnostic arrays and captured head tensors remain referenced until their bounded processes exit, both exit0.

Compilation scopes remain separate:

- **Local:** ordered compiled RMSNorm/RoPE selected with cached FP32 norm weights and BF16 tables. Preparation observed four norm body traces, width1024/128 at lengths1/512, and two RoPE traces. Original cast/order semantics remain.
- **Decoder block:**28 private wrappers with explicit hidden/KV/offset state;6356 observed calls comprise448 prefix public fallbacks and5908 eligible M1 calls. No new decoder-body trace in instrumented requests after the paired plain run warmed that shape. Counts are Python observations, not physical kernel counts; first plain block compilation is unobserved.
- **Full decode step:** embedding, wrapper/offset host work, final norm/head, argmax and eval/sync/item remain outside one compiled step. Full-step compilation remains unresolved. The compiler head comparison is only a local diagnostic.

Instrumented195 decode steps have median model construction2.755291ms, eval14.626625ms, sync0.051000ms, scalar readback0.002833ms; array construction0.004000ms and argmax construction0.002416ms. Prefix mean construction24.828693ms, cache eval27.682180ms, sync0.056854ms, allocator clear1.190432ms. Observed preparation6785.313875ms includes load620.035583ms plus install/parity/instrumentation. These walls overlap device progress and include observer perturbation; they are not additive removable time, physical GPU busy, idle gap, bandwidth or a roofline ceiling. Prefix cache-only evaluation leaves final norm/head lazy-dead, so constructed prefix head calls cannot be counted as device savings.

| Actual selected consumer | Median completion ms |
|---|---:|
|M1 ordered compiled final norm|0.1868545|
|M1 native BF16 tied head|3.5608540|
|Ordered norm + native head|3.6695210|
|Prefix rounded residual + ordered norm, both outputs|0.2065630|
|Same prefix expression compiled, both outputs|0.1933750|
|Prefix native gate/up projections|0.4008755 /0.3941040|
|Complete norm/head/full logits/argmax native|3.6070215|
|Same complete expression compiler|3.6164585|

Real captured final-prompt-token hidden[1,1,1024] BF16 strides[1024,1024,1]; tied W[151936,1024] BF16 strides[1024,1],311,164,928bytes; final norm weights[1024] FP32; prefix[1,31,1024] BF16. Complete logits and argmax match bitwise for both head expressions; prefix dual outputs also match bitwise. The head wrapper retains3 warmup pairs and10 alternating-order measured pairs, with every construction/eval/sync sample. First observed complete native/compiled calls4.109458/3.636541ms are retained; this is not an isolated cold-process compiler cost. View/output allocations remain inside expressions. Head wall identifies a current consumer envelope, not proven removable time. The same-expression compiler has no median reduction here. No physical trace, occupancy, instructions, traffic, measured bandwidth or stable source gain was collected.

## Memory disposition and handoff

Recipe outcomes are both HELD as scoped measurement discipline: `feedback-rollout-gate-length-must-match-production` kept the complete declared trajectory/answers without importing its Oasis effect; `ceiling-estimates-expire-when-the-tip-moves` required fresh source/environment-bound consumers, keeping old3.979ms and3.8257085ms historical only. No new transferable mechanism was implemented or isolated, so no new recipe is drafted. Prior one-row/SIMD and unchanged full-step rejections remain excluded; TM8/BM4/TN4 is still an untested conditional idea, not a worker-dispatched candidate.

Initial/pre-collection/pre-gate/pre-profile smoke and trusted oracle guard passed. Final smoke/guard/semantic validation and supported worker_handoff logs are retained in evidence/. `bindings-final.json` at01:23:51Z rehashes all initial runtime/producer/frozen/checkpoint/package bytes after model work: unchanged, empty tracked diff, zero source commits and report/evidence untracked. The six failed pre-model artifacts remain preserved with matching hashes.

Supervisor still owns independent full40 under identical source/environment, quality/control, all1920 joins, full receipt/binding/profile audit and archive. Failed/incomplete confirmation keeps floor0.2 incomplete and requires causally distinct diagnosis, not an identical redraw or phase exception. No final qualification/delivery/saturation claim. Physical attribution and first-plain compile counts remain explicitly unmeasured diagnostic limits.

TASK-DONE qwen-extreme-os2701-calibration
