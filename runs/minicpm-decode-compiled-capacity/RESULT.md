---
slug: minicpm-decode-compiled-capacity
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: long-cell token inequality and changed financial amounts on both agent cells
metric_name: equal_cell_tpot_ms_sum
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=DID_NOT_HOLD
direction_id: minicpm-decode-compiled-capacity
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: Capacity 4096 to 8448 removes offset_bound fallbacks, but only one of four required long cells preserves all greedy tokens and both agent answers change amounts; mandatory correctness prerequisite fails before the registered bench.
direction_evidence: RESULT.md,runs/minicpm-decode-compiled-capacity/diag/equality-final.json,runs/minicpm-decode-compiled-capacity/longctx-review.json,runs/minicpm-decode-compiled-capacity/diag/final-candidate.json,runs/minicpm-decode-compiled-capacity/final-gate.log,runs/minicpm-decode-compiled-capacity/semantic/receipt.json
direction_reopen_trigger: A separately authorized source-bound candidate must preserve the dispatch baseline numerical selection at long offsets and reproduce all four required long-cell token sequences before the full unchanged TPOT bench; also resolve the six remaining native growth fallbacks if every-step compilation is required literally.
summary: STOP after the required long-cell equality failed on three of four cells and both agent answers regressed; final numerical gate/control and 16-case agent receipt pass, no admission benchmark or source integration.
---

# Rejected capacity-only trial

The bounded experiment is complete with **STOP / correctness failure**, not a performance admission.
The rejected worker source is committed at `43b0e9af5047dd6bd1d702d7595c4c80cb742811` on `task/minicpm-decode-compiled-capacity`.
Only `enginetailor/models/minicpm/candidate.py` changed: `LocalSeams.capacity` 4096 → 8448
(8192 + 128 rounded to the native 256-position KV step), plus its rejection VERDICT.
No oracle, judge, dependency, frozen input or original output was changed. This rejected source
is for archival; do not integrate it. The campaign incumbent remains `661ca2b5b9a0ce344e236ad505e09bf9950f60e6`.

## Authority, preparation and hypothesis

Read order was compiled contract, TASK, AGENTS, frozen OBJECTIVE including its 13:30Z amendment,
repo philosophy/architecture/contribution rules, recipes index and MiniCPM experience/history.
Read the profiling, engine-design, measurement-design + Metal reference, hillclimb and acceptance
skills and the decision/source APIs directly. `runs/LATEST.md` and prior handoffs did not exist
at dispatch. Historical `minicpm-gpu-longkv-decode` was reused as memory: its 9/10-block TTFT run
had no verdict and is not an admission or a spent TPOT draw for this exact int8-containing tip.

Trusted campaign status queried from the controller identified `661ca2b5b9a0ce344e236ad505e09bf9950f60e6` as both integration
head and immutable substrate. The Humanize submission-preflight reports `not_configured`;
there is no `tests/submit.py`, separate external evaluator or callable `best`/`preflight` action
in this package. Do not invent one: the trusted campaign status is the incumbent authority here.
Ran the trusted absolute guard from this worker's permissions (PASS), CPU host check, and smoke
before device work and after target-source edits (PASS). See `preparation.json`, `host.json`,
`preflight-guard.log`, `smoke-initial.log`, `smoke-capacity.log`, `smoke-final.log`.

GitHub tracking could not be completed: authenticated-CLI project README access returned HTTP 403
rate-limit denial; the connected repository issue search returned HTTP 422 inaccessible repository.
No issue, PR, Project policy text or checkpoint update is claimed. No remote publication was attempted.

**Falsifiable hypothesis:** reuse the existing MLX compiled step over the extended position window,
remove the four long cells' eager offset-bound fallback, and improve the registered TPOT metric
while exactly preserving all four required long-cell baseline token streams. Any inequality,
semantic regression, resource guard, failed gate or BENCH REJECT blocks admission.

**Recipe disposition:** `compile-fusion-of-parity-mandated-seams=DID_NOT_HOLD` for this exact
capacity-only composition's required parity. It selected the existing compiler path and removed
fallback, but did not preserve long outputs. This does not refute compiler fusion in general.
No new backend or custom kernel was introduced; no ANTI candidate was retried unchanged.

Calibration r2 measures **TTFT noise only**: A/A twin HL −0.0768%, SD 0.3196%, two-sided sign-p
0.7539, 10 blocks (`runs/minicpm-ctx-calibration-r2/RESULT.md`, preserved r0 twin evidence).
**TPOT admission is solely the unchanged registered `bench_longctx --primary tpot` verdict.**
No calibration was run and no positive effect-size threshold was substituted.

## Measured bottleneck and execution boundary

Before target-source edits, the single baseline process collected all six cells and complete
128-token outputs. `diag/collect.py` copies the production Session decode arithmetic/sync sequence
and splits graph construction from evaluation/readback; these timings are instrumented diagnostics,
not GPU kernel time or the registered benchmark. At 4K/8K, every one of 127 decode steps was an
`offset_bound` fallback. The 1K/2K cells had 126 compiled hits plus one native KV growth fallback.
Host construction averaged 2.783–3.933 ms/token (4.73–6.36% of wall) on long cells, versus
1.160–1.264 ms/token (2.28–2.49%) on short cells. No shader/kernel attribution or GPU-busy share
was collected; host xctrace is unavailable. The eager-device dispatch share remains unmeasured.

The table below reports **one diagnostic request per arm/cell, not medians or paired estimates**.
The arms ran in separate processes; each process visited every frozen cell and emitted 128 fixed
greedy tokens. The initial trial was at the same runtime AST as the final commit; a final committed
production-Session correctness collection independently reproduced every trial token sequence.

| cell | TTFT ms baseline → trial | TPOT ms baseline → trial | construction ms/token | construction wall share |
|---|---|---|---|---|
| documents-1024 | 1628.149 → 1627.674 | 50.838 → 50.842 | 1.160 → 1.266 | 2.28% → 2.49% |
| documents-2048 | 2643.385 → 2624.089 | 50.701 → 49.179 | 1.264 → 1.119 | 2.49% → 2.28% |
| documents-4096 | 5711.054 → 5691.675 | 58.853 → 51.651 | 2.783 → 1.317 | 4.73% → 2.55% |
| documents-8192 | 13304.582 → 13422.582 | 61.873 → 54.740 | 3.933 → 1.198 | 6.36% → 2.19% |
| agent-4096 | 5700.403 → 5825.043 | 58.740 → 51.245 | 3.730 → 1.185 | 6.35% → 2.31% |
| agent-8192 | 13350.887 → 13921.906 | 61.807 → 54.938 | 3.807 → 1.307 | 6.16% → 2.38% |

Files: `diag/baseline.json`, `diag/candidate.json` (initial diagnostic),
`diag/final-candidate.json` (final `43b0e9af5047dd6bd1d702d7595c4c80cb742811`, actual `Session.prefill_top1` / `Session.decode_top1`).
The final production collection is correctness confirmation, not another admission draw.

The final candidate has **126 compiled hits + one `growth_or_state` fallback per cell**;
`offset_bound` falls to zero on all six cells. Thus 756/762 decode steps compile, not literally
every decode step. Native cache growth remains outside the compiled body and was not modified.
Do not label this complete every-step execution coverage.

`Engine` owns `LocalSeams` and its position tables/compiled functions until `close`; each Session
owns fresh native KV, and the same full BF16 keys/values and offsets are published by the compiled
step. Position tables grow from 4096 to 8448 rows; logical cosine+sine storage grows from
2,097,152 to 4,325,376 bytes. No session or scheduling API changed. Source inspection establishes
that the newly reachable compiled body also consumes the existing int8 gate-projection copies,
whereas the old long-offset fallback uses native BF16 projections. Compiled residual/attention
boundaries change as well. This makes a capacity extension a change to the numerical selection
envelope. **Which operator caused the first changed argmax was not isolated**; int8 alone is not
a demonstrated causal explanation.

## Required equality and complete-answer review

Required four-cell equality: **1/4 passes**. Documents-8192 and both agent cells fail.
The table uses `bench_longctx.ids_sha256`, SHA-256 of comma-separated decimal token IDs.
All 128 IDs and complete raw decoded answers are preserved, including EOS/noise after EOS.
The final candidate matches the initial trial on all six cells.

| cell | baseline token SHA-256 | final candidate token SHA-256 | comparison |
|---|---|---|---|
| documents-1024 | `4ba48532bca22e3f27579c123639a6f6ed6040afea12f31e60a5c3f307126f50` | `4ba48532bca22e3f27579c123639a6f6ed6040afea12f31e60a5c3f307126f50` | equal |
| documents-2048 | `97c60bca5fa2f4a9544d9c102843a52fbb5e75a8283a20cc764f0d45bae3c427` | `97c60bca5fa2f4a9544d9c102843a52fbb5e75a8283a20cc764f0d45bae3c427` | equal |
| documents-4096 | `31a292903d1e397e28337137e761922cf9bbb8dc3d89b1796dca70e810fd3705` | `31a292903d1e397e28337137e761922cf9bbb8dc3d89b1796dca70e810fd3705` | equal |
| documents-8192 | `42ad28ce69faa58f13457d0f9480eaf40386c585e111144e71730c6eab550552` | `f33b3e53f3390bc72097ffc0c671b6aa436e64d4473afc9abdadec799b9ab0d4` | FAIL at token 25 (zero-based) |
| agent-4096 | `a45c21b6bacacfe371703b30b6d05739fd80c31daefee0cbff0655c99c73bcf0` | `1979c62373bb755f9b55855fa94c6ca8f0cb253d20b9bd326b06b511d9d9d020` | FAIL at token 71 (zero-based) |
| agent-8192 | `26ed1da1de7657fd0b2bae4cbe0ba9945fd190be434a3493080bdb4cbeb5e484` | `b331b55df5f2df21fa1ab862b9d8aa2d5cc17b79433ea856f22d32cb7bb8d16e` | FAIL at token 64 (zero-based) |

The frozen public originals are retained unchanged in
`targets/minicpm5-2b-m4-bf16-agent-v1/longctx/originals.json` (SHA-256 `73e1153079942be7a6d3d9eec62bd6f2301c7c96bc1787bff50c72d27e36b374`).
The four long baseline outputs equal those frozen originals exactly; the short baseline answers
already differ in wording because the incumbent is the admitted int8 candidate.
Read **all six complete original/baseline/final-candidate triples**. The structured review and full
pairs are `longctx-review.json` and `longctx-pairs.md`, bound to the final source, corpus and outputs:

- documents-1024/2048: equivalent to the frozen originals, unchanged from dispatch baseline;
  differences in source-list/plan wording and the fixed-output cutoff are inherited from the incumbent.
- documents-4096: identical to both references.
- documents-8192: **uncertain**, therefore blocks acceptance. Frozen original names
  `--verify-weights`; candidate changes the verification instruction and ends at `--manifest`.
  The isolation/environment/snapshot prose otherwise preserves meaning, but an incomplete changed
  verification command cannot be declared equivalent.
- agent-4096: **regression**. Original `"software": 85.10 * 100` becomes `"software": 84.10`,
  and the total expression becomes `"total_cents": 30270`. Candidate adds a new user marker and an
  unfinished second JSON object after EOS. Original expressions instead of JSON and noisy EOS
  continuation already existed; these do not excuse changed amounts and new malformed continuation.
- agent-8192: **regression**. Original meals `86.35 + 12.80 + 43.65` and software `29.90 + 55.10`
  become `152.55` and `84.00`, with total `13412.55`, followed by an unfinished self-correction.
  Original unit/JSON problems are pre-existing; the new numerical claims and continuation regress.

Reviewer: **Codex worker /root (agent)**. The review compares claims, arithmetic, omissions,
format and complete truncation, not keywords. This judgment is worker evidence, not independent
supervisor acceptance. Long-context semantic review: **FAIL**.

## Gate, controls and separate 16-case receipt

Ran the registered numerical command before edits and after the final commit, each under both
Metal locks:

`python -m enginetailor.models.minicpm.gate_ane --variant=candidate`

Both print **GATE PASS**. Confident-token agreement is 1.0 → 1.0 (103 + 89 confident positions,
English document cells 1024 and 2048 only); RMS is 0.021166676717740182 → 0.021166676717740182
at 1K (budget 0.021558138164575476), and 0.019844648415486745 → 0.019844648415486745 at 2K
(budget 0.021161104612505248). Worst-position errors remain 0.056196421816700516 and
0.04173214645315714. The same final commit's registered `--negative-control` prints
**CONTROL PASS**: public anchor passes, gross corruption and both realistic degradations fail.
See `baseline-gate.log`, `final-gate.log`, `final-control.log`, `final-guard.log`.
The two-cell FP32 gate has no 4K/8K numeric coverage; its PASS cannot override failed long-cell
equality or semantic review.

After the final source commit, ran the unchanged trusted absolute
`/Users/haiyan-mini/Agent4Kernel/et-minicpm5-ane-ctx/EngineTailor/orchestrate/semantic_compare.py`
with `minicpm-mlx`, the dispatch-pinned agent suite/reference, public baseline and candidate variant.
Both canonical Metal locks were held by `orchestrate.lock_run`. `semantic-launch.py` passed the
collector an inherited `/dev/fd/N` alias of that already-held lock to avoid reopening/deadlocking
it; the collector source was unchanged. A bounded CPU lock compatibility probe confirmed descriptor
reuse before collection; no standard lock was bypassed.

Fresh agent-suite receipt: `semantic/receipt.json`; review: `semantic/review.json`;
full pairs: `semantic/pairs.json` and `semantic/pairs.md`; trusted check:
`semantic-validation.log` (**SEMANTIC REVIEW ACCEPTED**). Read all 16 complete pairs:
13 identical, 3 equivalent. `code-zh-fix` only adds “function”; the Chinese exception keeps Mira,
restored snapshot/checksum and the same blocked rebuild; the English history plan keeps offline
validation and `/workspace/atlas/docs/cache.md`, replacing an unrequested commit step with a
conditional update. Wrong original dry-run boolean, None/falsy claim and ignored Chinese path
correction are unchanged, not newly introduced regressions. This separate 16-case PASS does
not replace the six-cell long-context FAIL.

## Registered benchmark disposition and resources

The mandatory pre-bench token-equality prerequisite failed, so the expensive registered benchmark
was **not run**. Exact command retained:

`python -m enginetailor.models.minicpm.bench_longctx run --out runs/minicpm-decode-compiled-capacity/bench --primary tpot --baseline-ref 661ca2b5b9a0ce344e236ad505e09bf9950f60e6`

No BENCH ADMIT/REJECT exists. Admission valid blocks: **0**; contaminated blocks: **0 collected**;
MLX floor blocks: **0**. Registered per-cell TTFT/TPOT medians, both paired Hodges–Lehmann gains
and exact Wilcoxon p-values, TTFT/TPOT no-cell-regression verdicts and candidate/MLX ratios are
**not measured**. The diagnostic before→after timings above are not substitutes. The unchanged
10-valid-block / cap14 / three-floor-block acceptance set was not shortened or redrawn.

All device collections and gates ran with one resident model process under both canonical Metal
locks, using the immutable task venv and pinned model snapshot. No CUDA probe or package mutation.
Peak RSS baseline/trial/final was 4,970,397,696 / 4,838,080,512 / 4,647,632,896 bytes;
peak MLX was 6,706,123,332 / 6,834,114,628 / 6,834,114,628 bytes. Every diagnostic arm had zero
swap growth, zero swap-outs, nominal thermal observations and >61.7 GB disk free. These observed
process peaks are not an isolated causal memory delta. No 12 GiB / 4 GiB swap / 8 GiB disk guard
fired. Original worker deadline **2026-10-28T16:32:59Z** remains unchanged; stopped early after
correctness failure, with ample report/supervisor reserve.

## Disposition and handoff

No source integration, deployment or performance win is claimed. The source-only rejected commit
is preserved on the worker branch. RESULT and every runs artifact remain ignored/untracked.
Draft transferable lesson: `runs/capacity-8448/recipes/compile-capacity-widens-numeric-selection.md`;
it separates source-established selection changes, local measurements and unisolated causal
hypotheses. Public recipe/index/EXPERIENCE edits are outside the source allowlist and left to
manager curation.

**Reopen only in a separately bounded task** after a source change preserving the original long-offset
numerical envelope reproduces all four frozen baseline token streams and removes damaging answer
changes. Only then spend the complete unchanged paired TPOT bench and final checks. A green short
gate, lower diagnostic TPOT or larger capacity alone cannot reopen or admit this rejected trial.
The manager/supervisor should independently verify and archive this STOP and keep the trusted
campaign tip unchanged. This report grants no retry or new experiment.

TASK-DONE minicpm-decode-compiled-capacity
