---
slug: minicpm-aa-calibration
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1715.7657061423872
metric_after: 1704.553518268071
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=HELD
direction_id: minicpm-aa-calibration
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Identical-source ten-block A/A interval excludes 1, falsifying the prescribed calibration anchor despite passing numerical, semantic and per-case checks.
direction_evidence: RESULT.md,runs/minicpm-aa-calibration/aa/receipt.json,runs/minicpm-aa-calibration/aa-summary.md,runs/minicpm-aa-calibration/gate.log,runs/minicpm-aa-calibration/control.log,runs/minicpm-aa-calibration/semantic/review.json,runs/minicpm-aa-calibration/semantic-check.log
direction_reopen_trigger: Manager reviews a separately identified prospective timing protocol addressing observed drift and order dependence, then registers a new bounded calibration while preserving this failed set.
summary: Complete immutable A/A collection failed its interval-containing-1 criterion; gate, corrupt control, sixteen frozen-original reviews and CPU smoke pass; unchanged source and no gain claim.
calibration_pass: false
control: PASS
semantic_review: PASS
---

# Result

The bounded measurement task is complete with **STOP**. Numerical and semantic quality pass, but the timing protocol is blocked: `calibration_pass=false`. Its interval excludes 1 even though A and B select identical source. The apparent B/A improvement is not an optimization gain. No source integration, default-path change, WIN/ENABLE claim, redraw, outlier removal, optional stopping or protocol revision occurred.

Branch: `task/minicpm-aa-calibration`. Dispatch base and final HEAD are both `92b318dcfb524b3bd05d8cbe58c8834c4dd57363`. There are zero source candidates and zero worker-owned source changes. No commit is made: this measurement contract explicitly requires unchanged HEAD. Root RESULT.md and all runs/** remain uncommitted for supervisor archival. Tracked source, oracle, judges, recipe, environment and frozen original answers were not edited.

The compiled v2 contract has `warnings: []`; no legacy ambiguity was resolved. The exact registered metric is equal-category geometric mean synchronized request latency, lower is better, benchmark repeats=1 per arm. The sixteen bilingual cases cover four equally weighted categories, batch 1, BF16, maximum context 4096/output 256, native chat template, greedy non-thinking generation, checkpoint EOS, fresh KV per request and frozen reference trajectories. Multi-turn history cases still use cold prefill; no warm-prefix gain is claimed.

## Memory, evidence, hypothesis, try, judge

**Memory:** Read recipes/INDEX.md, EXPERIENCE.md and `growing-window-ramp-cost-is-first-touch`. Prior M4 optimization rejects belong to another target and were not retried. The named recipe changed measurement practice: warm every actual bounded shape/trajectory before **each** arm. Its transferred measurement-discipline precondition **HELD**: trusted `bench.py` runs one untimed pass over all sixteen cases before its single measured pass in every arm. This does not prove the recipe's CUDA allocator/autotuning mechanism on Metal, nor imply warmup guarantees unbiased measurements. No recipe/source edit is authorized or needed.

**Evidence:** Read the trusted main campaign bootstrap RESULT.md and stock-profile.json, which are absent from this dispatch checkout. The original five-repeat stock metric was 1684.585808 ms. Diagnostic decode was about 57 ms/token, with host construction share 7.4–8.2%. Instrumented 2029-token prefill took 3105.561167 ms; decoder and full vocabulary-head sections were 2814.775999984704 and 340.43679101159796 ms. Section synchronization changes execution: these are source-bound search clues, not additive or calibrated recoverability claims. Read skills/enginetailor-profiling/SKILL.md; this Apple M4 MiniCPM measurement task does not use Qwen/CUDA profiling, Nsight or the CUDA vendor probe. Zero source candidates are allowed.

**Hypothesis:** Identical source/selection with per-arm whole-suite prewarming and exactly ten alternating AB/BA blocks will produce bounds containing 1, absolute median ratio deviation <=3%, and every case median B/A <=1.03. This was prospectively fixed by TASK; the worker's decision record is [decision-protocol.md](runs/minicpm-aa-calibration/decision-protocol.md).

**Try:** Ran the prescribed trusted main helper once. It alone owned `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`, created immutable detached source arms, warmed each actual case, measured one pass and removed its temporary source checkouts safely. Both arms use `candidate` at the exact dispatch commit. All 20 arms completed; all 320 measured case samples and 40 raw JSON/log artifacts remain. Receipt and artifact hashes were independently checked, along with source, repeats, selection, trajectory and case coverage. `cleanup_errors=[]`.

```sh
/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python /Users/haiyan-mini/Agent4Kernel/EngineTailor/scripts/measure_minicpm_pairs.py --mode aa --baseline 92b318dcfb524b3bd05d8cbe58c8834c4dd57363 --candidate 92b318dcfb524b3bd05d8cbe58c8834c4dd57363 --snapshot /Users/haiyan-mini/Downloads/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52 --output runs/minicpm-aa-calibration/aa --deadline 2026-10-05T04:54:24Z
```

**Judge:** The helper receipt has `status=completed` and exits 1 because calibration failed. Retain this failed set and report the precise protocol blocker to the manager through this handoff. The manager must review a new prospective protocol before future gain admission; this worker does not redraw, weaken criteria, self-extend or self-dispatch. This does not close source-search directions or establish scientific saturation.

## Complete A/A outcome

A/A arm geometric means: **1715.7657061423872 -> 1704.553518268071 ms**. These are A and B summaries across the ten blocks, not an optimized before/after claim.

- Geometric paired B/A: **0.993465198754016**.
- Median paired B/A: **0.9935293957979683**.
- Absolute median deviation: **0.6470604202031716%**, passes <=3%.
- Lower one-sided 95% bound: **0.9890564647958136**.
- Upper one-sided 95% bound: **0.9978935847096584**.
- Bounds contain 1: **FAIL**. These are the helper's two one-sided bounds, not a two-sided 95% interval.
- Every case median B/A <=1.03: **PASS**; maximum 1.0010993977773928.
- Overall calibration: **FAIL**.

| Block | Order | Full-precision paired B/A |
|---|---|---|
| 0 | AB | 0.983520342706119 |
| 1 | BA | 1.0036908083664473 |
| 2 | AB | 0.9950823275269897 |
| 3 | BA | 0.9947350766456099 |
| 4 | AB | 0.9923237149503267 |
| 5 | BA | 0.9917804951844895 |
| 6 | AB | 0.9983206362672106 |
| 7 | BA | 0.9914566111396569 |
| 8 | AB | 0.9802108851807584 |
| 9 | BA | 1.0037940735428046 |

| Case | Median of ten paired B/A ratios |
|---|---|
| code-en-fix | 0.9860952167611632 |
| code-en-test | 0.9945818307636507 |
| code-zh-fix | 0.9951436446416887 |
| code-zh-review | 1.0010993977773928 |
| history-en-correction | 0.9959918836113594 |
| history-en-plan | 0.9955114723787376 |
| history-zh-correction | 0.9870226899152849 |
| history-zh-plan | 0.9902556448253435 |
| retrieve-en-exception | 0.9929223649471369 |
| retrieve-en-summary | 0.9934779710159871 |
| retrieve-zh-exception | 0.9957034755215075 |
| retrieve-zh-table | 0.9936528025003644 |
| tool-en-read | 0.9976293682023609 |
| tool-en-route | 0.9983917216728395 |
| tool-zh-json | 0.9943679125537555 |
| tool-zh-search | 0.9959382617276076 |

Collection ran 2026-10-04T11:37:01.971316Z through 12:01:43.008078Z, **1481.0367622375488 seconds**. AB-order geometric ratio is 0.989867487776519, versus BA-order 0.9970759857486945. Chronological first-four versus last-four arm metric geometric means are 1680.7380925090683 and 1732.2702352851836 ms, a **1.0306604241349622** ratio. This is visible drift and order-associated variation; temperatures and causal thermal effects were not measured. The Student-t interval assumes independent approximately normal paired log-ratios (df=9); that assumption is a limitation, and the failed A/A anchor prevents gain admission under this protocol.

All arm timestamps, primary metrics, per-case request wall latency, TTFT and decode ms/token are reported separately at full precision in [aa-summary.md](runs/minicpm-aa-calibration/aa-summary.md). Peak MLX memory was **6271513704 bytes in every arm**. Model loading and untimed warmup are excluded from the primary metric. Full raw evidence and authoritative bindings remain in [aa/receipt.json](runs/minicpm-aa-calibration/aa/receipt.json), the adjacent twenty arm JSON/log pairs, [aa-collector.log](runs/minicpm-aa-calibration/aa-collector.log) and [aa-diagnostics.json](runs/minicpm-aa-calibration/aa-diagnostics.json).

## Quality and semantic review

Ran the registered commands separately, each under `python -m orchestrate.lock_run --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock --`; no nested locks:

```sh
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate --negative-control
```

The actual gate printed **GATE PASS**, exit 0: **430/433 = 0.9930715935334873** overall; Chinese **168/171 = 0.9824561403508771**, English **262/262 = 1.0**. Both required language floors and the overall >=98% threshold pass. This matches the reviewed bootstrap counts, with the same three isolated mismatch steps: code-zh-fix 14, retrieve-zh-exception 22, history-zh-plan 27. Bootstrap counts are context; [gate.log](runs/minicpm-aa-calibration/gate.log) and [gate.json](runs/minicpm-aa-calibration/gate.json) are this worker's run.

The separately executed damaged prediction control scored **0/433**, with 0/171 Chinese and 0/262 English. Its scorer correctly returns `passed=false`, and the command prints **CONTROL PASS**, exit 0. Evidence: [control.log](runs/minicpm-aa-calibration/control.log) and [control.json](runs/minicpm-aa-calibration/control.json).

Trusted main orchestrate/semantic_compare.py collected at the canonical [semantic](runs/minicpm-aa-calibration/semantic) directory with runtime `minicpm-mlx`, the pinned suite/checkpoint, original commit `92b318dcfb524b3bd05d8cbe58c8834c4dd57363` variant `public`, unchanged candidate variant `candidate`, and the campaign's frozen original-output directory. It owned its Metal lock; originals were reused without regeneration. Both original and candidate commits are exact dispatch base. No generated tool calls were executed.

Reviewer **Codex /root, minicpm-aa-calibration worker** read every complete original/candidate pair, including raw native XML, complete code/JSON and EOS. **All sixteen full answers, token IDs and finish reasons are identical.** Every case has a content-specific verdict and reason in [review.json](runs/minicpm-aa-calibration/semantic/review.json). Existing mistakes were preserved explicitly, including `dry_run=false` for preview, the incorrect None/not-x equivalence, incomplete Chinese retrieval/table fields, missing history root paths and failure to apply the Chinese guides correction. There are no changed-answer excerpts because no answer changed; the review also stores complete original/candidate text excerpts and assessments. None was marked uncertain or regressed.

The trusted `--check-review` command printed **SEMANTIC REVIEW ACCEPTED**, exit 0. This validates provenance and review coverage; the recorded semantic judgments remain the agent's responsibility. Evidence: [pairs.json](runs/minicpm-aa-calibration/semantic/pairs.json), [pairs.md](runs/minicpm-aa-calibration/semantic/pairs.md), [semantic receipt](runs/minicpm-aa-calibration/semantic/receipt.json), [semantic-check.log](runs/minicpm-aa-calibration/semantic-check.log).

CPU smoke passed before and after the measurement/quality work: [smoke-before.log](runs/minicpm-aa-calibration/smoke-before.log), [smoke-after.log](runs/minicpm-aa-calibration/smoke-after.log). Optional CUDA-specific backend skips are unrelated to the selected MLX target; no required target import is missing. Git diff against the dispatch base is empty. Existing public/candidate selections remain unchanged; no new live variant or VERDICT is introduced.

## Environment, provenance and delivery boundary

Used the existing immutable `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`: Python 3.14.3, MLX 0.31.2, mlx-lm 0.31.3, torch 2.12.1, transformers 5.4.0, tokenizers 0.22.2, safetensors 0.7.0; macOS 27.0 arm64. Hardware is Apple M4, `applegpu_g16g`, **17179869184 bytes** unified memory. Dispatch-owned `CUDA_VISIBLE_DEVICES=0` was inherited unchanged; it does not select this Metal device. No package installation, upgrade, download or site-packages mutation occurred. TMPDIR is `/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/`. Environment facts: [environment.json](runs/minicpm-aa-calibration/environment.json) and semantic request.json.

Checkpoint: `openbmb/MiniCPM5-2B`, revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, at `/Users/haiyan-mini/Downloads/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52`. Weight SHA256: `14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c`. Source, corpus and checkpoint identity were validated by both trusted collectors and the gate.

| Binding | SHA256 |
|---|---|
| Snapshot manifest | c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b |
| Frozen teacher oracle | 622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8 |
| Pinned suite | 9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842 |
| Semantic inputs | 1699362543cd3ec34e7eaceb8c1d24312cb5bb7d87e84510a85ea8869c7730a4 |
| Frozen original output | c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673 |
| Paired semantic outputs | eedbab5eaaf0f1ea9d5d6367b5bbe9a7606336b97353dad8cb2aec676197dd4b |
| Completed semantic review | b0818784970fbdeb98c3c98a6839aeb167f26c0d4a00f980cbc2ea11f1c40d62 |
| Trusted A/A helper | f5f1d800a42bb17c51e93fb470fc12d1566d50c74936be777cc20eaf5932a52e |
| Completed A/A receipt | 393b37fb20bcf191c17728ea20cb3a6fa3f73d75f2d092598cdb15e16d57f1ac |
| Completed semantic receipt | 6dc0b709df32d29cc1fdb313821b015d8e7d53e69137638864efeb470b072ac9 |

The 90-minute worker budget began at dispatch 2026-10-04T11:30:28Z; all collection and final checks completed within it and before the absolute campaign deadline. Handoff validation is retained at runs/minicpm-aa-calibration/handoff.log. Source promotion and supervisor archival are outside this worker's scope. The reopen condition is a manager-reviewed new prospective measurement protocol followed by its own bounded A/A calibration; this failed evidence must remain immutable.

TASK-DONE minicpm-aa-calibration
