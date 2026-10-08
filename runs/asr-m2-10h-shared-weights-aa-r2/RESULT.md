---
slug: asr-m2-10h-shared-weights-aa-r2
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none observed in unchanged stock quality checks; apparatus preparation failed
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: null
metric_after: null
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: asr-m2-10h-shared-weights-aa
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: MLX BF16 DLPack export raised TypeError during the first parameter storage audit; no source-view functional precheck or timing arm ran.
direction_evidence: RESULT.md,runs/asr-m2-10h-shared-weights-aa-r2/evidence/terminal.json,runs/asr-m2-10h-shared-weights-aa-r2/evidence/preparation-audit.json,runs/asr-m2-10h-shared-weights-aa-r2/evidence/lifecycle.json
direction_reopen_trigger: A separately registered successor with a verified BF16-compatible storage audit that preserves original checkpoint conversions and proves shared backing before timing; no unchanged redraw or source admission.
summary: Shared-weight source-view apparatus preparation STOP at BF16 DLPack metadata export, zero of forty arms collected, unchanged source and no latency result.
---

This is a **preparation STOP**, archive-only and default-OFF. The apparatus did not reach its prerequisite storage/equality proof, so A/A calibration is **incomplete / not evaluated**, not a measured neutrality failure or a performance result. There is no gain, source adoption or scientific saturation claim. The immutable dispatch HEAD remains `b46ed5c2417d43ca1151633130472dcd703d4765`. This measurement contract prohibits source/recipe commits; none were made. All helpers, exact source mirrors and evidence are under uncommitted `runs/`; this report remains uncommitted.

## Contract and environment

Qwen/Qwen3-ASR-1.7B revision `d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, original BF16, Apple M2 Metal with 17179869184 bytes unified memory and macOS 15.7.3. Use the assigned venv `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv` and checkpoint `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B`. `CUDA_VISIBLE_DEVICES=0` matches `.gpu-lease`; all device work was serial under `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`. The canonical semantic collector owned its lock without an outer nested lock. No package, model, system setting, memory limit or unrelated application was changed.

The exact workload is six pinned real clips (three Chinese, three English), batch 1, supplied language hint, empty context, greedy generation, max_new_tokens 256, EOS 151643/151645, fresh request KV, frozen official numerical trajectories. Corpus validation succeeded once in the apparatus in **13.414339292 s**. The separate canonical quality commands performed their own unchanged validation. Source/model/suite/reference hashes, package versions, function identities and source namespace mapping are in `evidence/provenance.json`; full checkpoint identity is in `evidence/validation.json`.

Dispatch was `2026-10-08T08:27:48Z`; collection cutoff was `09:02:48Z`, hard cap `09:12:48Z`. The sole collector attempt terminated at `08:33:55.674297Z`, after **18.558517292 s**. No deadline was extended and no control set was restarted.

## Memory -> evidence -> hypothesis -> try -> judge

1. **Memory.** Read recipes/INDEX.md, EXPERIENCE.md, the trusted campaign replan/protocol, enginetailor-profiling, and Metal KernelWiki `measurement` plus its optimization workflow. Applicable source IDs are `mlx-eval-api` and `mlx-synchronize-api`: preserve actual completion boundaries. Existing shared-engine/full-step A/A failures do not permit a favorable redraw. `recipe_ids:none`; no recipe or kernel implementation was added. M4/M5 performance observations are not M2 evidence.
2. **Evidence.** The registered manager headroom citation reports 1731.405136 s for the earlier incomplete 12-arm source comparison, including 635.572785 s measured requests and 1095.832351 s outside them. Separate prior setup observations are 27.246607 s validation and 7.835512 s load. These are reported apparatus costs, not a diagnosis of thermal, paging or interpreter causes. No additional profiling or source trial was run in this task.
3. **Hypothesis.** Two isolated exact-stock source namespaces could share one immutable checkpoint backing set, preserve full original request behavior and satisfy the unchanged forty-arm neutrality protocol. Sharing and complete-output equivalence are prerequisites, not assumptions.
4. **Try.** Reused the earlier shared-engine collector's `plan` and `analyze` formulas. Replaced its one-Engine ownership with two original public Engine constructors; B loads exact Git blobs for `engine.py` and `mlx_model.py`, with byte-verified canonical aliases for protected `reference` and `contract`. A construction-scoped exact-shard `mx.load` cache was restored in `finally` before the planned parameter audit. No hot method, judge, request preparation, forward, generation or timing function was rewritten. Host observations occur only before and after the collector; no dense per-row observers were retained. The collector and 40-arm plan were frozen before construction and stayed unchanged.
5. **Judge.** The attempted BF16 DLPack storage audit failed before its first parameter record. The prerequisite could not be established by this frozen collector, so the task follows its explicit preparation-STOP path. The source direction is PARKED for an implementation limitation, not abandoned as physically impossible. Quality checks on unchanged source remain separate from this apparatus result.

## Earliest failure and evidence limits

Both original Engine constructors returned. At `construct_shared`, the first `torch.utils.dlpack.from_dlpack(a)` call delegated to MLX `__dlpack__` and raised:

```
TypeError: bfloat16 arrays cannot be converted to NumPy.
```

See `evidence/collect.log` and the full traceback in `evidence/terminal.json`. This establishes an unsupported BF16 metadata-export path in the attempted apparatus; it does **not** establish a model arithmetic failure or prove that shared BF16 storage is impossible.

The preparation audit proves both mirrored source blobs still exactly match dispatch Git blobs, all runtime source hashes remain unchanged, the collector hash matches the frozen plan, and no timing files/arms were produced. Runtime parameter equality and shared storage remain **unproved**. The transient load-counter and per-construction memory observations were held in a local dictionary; the exception occurred before `ownership.json` was written. Those observations are therefore **missing evidence**, not reported measurements. The two-view complete greedy precheck was not reached and has no output pairs to review. The separate canonical semantic comparison below does not fill that two-view proof gap.

Both views were closed in `finally`. `evidence/lifecycle.json` records A/B model references cleared, **8 bytes** active MLX allocation, **0 bytes** allocator cache after close, and **5009641276 bytes** process peak MLX memory. Peak memory alone is not a per-parameter backing proof. The collector process exited with status 2 before separate quality jobs started.

## Fixed control disposition

The retained plan has exactly ten alternating ABBA/BAAB quartets, canonical warmup order, quartet rotation `q mod 6`, forward case order in positions 0/1 and reverse in 2/3, with balanced case positions. Its intended sampling remains 240 warmup plus 240 measured rows.

Observed: **0/40 completed arms, 0/240 warmup rows, 0/240 measured rows**. No pilot, partial timing set, redraw, trimming, normalization, extra benchmark or source comparison occurred. The registered n=10, df=9, t=1.8331129326536335 interval, aggregate 3% bound, per-case [1/1.03,1.03] bands and every-arm scores cannot be evaluated. `metric_before` and `metric_after` are null because no trusted timed request ran, not because latency was zero.

## Unchanged-source quality

- CPU smoke before the helper, after its creation and after collection: **SMOKE PASS** (`evidence/smoke-before.log`, `smoke-after-helper.log`, `smoke-after.log`).
- Source guard: **PASS**, judges and oracle untouched (`evidence/guard.log`).
- Exact registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate`: **GATE PASS**, 134/135 = **99.259259%**, Chinese 27/27, English 107/108. The sole official-trajectory mismatch is qwen-en step 0; the stock source is unchanged. Raw values are in `evidence/gate.json` and `gate.log`.
- Exact registered corrupt control: **CONTROL PASS**; corrupted predictions match **0/135**, so the unchanged gate rejects them (`evidence/control.json`, `control.log`). Both commands exit 0.
- Canonical `qwen3-asr-mlx` semantic collection completed against the campaign's frozen b46ed5c/public original, with unchanged b46ed5c/candidate. All six complete texts, raw texts, token sequences and EOS finish reasons are identical. Full artifacts are in `semantic/`; the identified review is `semantic/review.json`.

I read all six complete original/candidate pairs. The qwen-zh trading-stagnation statement, funasr-zh Damo Academy model invitation and wenet-aishell-zh Guangzhou association statement are unchanged. qwen-en preserves every clause and negation about solo music and writing for others, including the original disfluency “but and”. The JFK transcript preserves both the “ask not” inversion and the second request about serving one's country. LibriSpeech preserves both sentences and the contrast between loss of cotton and the fantasy, hopes and dreams around it. No additional claims, omissions, unreadability or truncation were introduced. These are frozen regression references, not newly certified audio gold labels. Complete excerpts and per-case reasoning are retained in the review.

Canonical `--check-review` output and exit status are retained in `evidence/semantic-check.log` and `semantic-check.exit`; final handoff evidence is retained in `evidence/handoff.log`. The task's requested source-view pairs remain absent for the explicit preparation failure reason above.

## Delivery scope

Only the supervisor may independently verify and archive this terminal result. No shared campaign state or ref was mutated. No source commit, empty commit, recipe, default activation or target publication was made. The report and `runs/**` remain outside the Git index. `evidence/preparation-audit.json` binds the observed failure and explicit missing stages; source guard, quality receipts and the canonical worker handoff bind the unchanged candidate.

TASK-DONE asr-m2-10h-shared-weights-aa-r2
