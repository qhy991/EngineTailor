---
slug: minicpm-prefill-final-layer-rows
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1475.00
metric_after: 1466.81
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_v2_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: minicpm-prefill-last-position-head=HELD;mlx-row-pruning-shape-fidelity=HELD
direction_id: minicpm-prefill-final-layer-rows
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Last-layer row pruning kept all 84 K/V arrays bit-exact, passed gate v2 numerics (max 0.9534x budget, 0 confident flips) and the complete-answer review (16/16 identical), and admitted a paired +0.703% Hodges-Lehmann request-latency gain (one-sided p=0.00098, no case regression) on 10/10 valid quartets.
direction_evidence: RESULT.md,runs/minicpm-prefill-final-layer-rows/gate-gain.log,runs/minicpm-prefill-final-layer-rows/gate-v2-final/paired-gain-1792558129054785000/receipt.json,runs/minicpm-prefill-final-layer-rows/kv-equality-summary.json,runs/minicpm-prefill-final-layer-rows/semantic/review.json
direction_reopen_trigger:
summary: Layer41 Q/attention/o_proj/post-norm/MLP/residual for prompt rows 0..N-2 are consumed by nothing; pruning them preserved every K/V bit and admitted a stable +0.70% end-to-end gain.
---

# Fresh-prefill last decoder-layer row pruning — MiniCPM5-2B, Apple M4, BF16

**Candidate:** `f69a648eb892d50b0adc1e58558b627d20cf5292` (`task/minicpm-prefill-final-layer-rows`)
**Dispatch base:** `206ec958faf76750c183b90ba3dfad38ae36ba69` (`.task-base`)
**Target:** `openbmb/MiniCPM5-2B` @ `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, BF16, one Apple M4,
16 GiB, batch 1, fresh KV, greedy non-thinking, ctx ≤ 4096, output ≤ 256, DSpark OFF.
**Stack:** mlx 0.31.2, mlx-lm 0.31.3, Python 3.14 (`enginetailor-mac-venv`). No package change.
**Verdict:** **ENABLE** — `GATE PASS`, HL gain **+0.703%** (< 5% WIN bar), stable positive
gain, `strategic_merge: true`, default path updated; rollback is the dispatch base.

No ambiguity required resolution: `.task-contract.json` is complete (`task_contract_version: 2`)
and carries no legacy warning.

## 1. Evidence altitude and hypothesis

Prior measured evidence (unchanged, not re-profiled this turn): the per-layer prefill profile
`runs/minicpm-native-consumer-profile/RESULT.md` gives layer-41 MLP 8.68/43.16 ms and attention
3.40/17.10 ms at P342/P2029; the stock profile `runs/minicpm-flow21-v3-calibration-r2/evidence/stock-profile.json`
gives P2029 prefill 2944 ms of a 5572 ms request. The contract headroom citation bounds the
removable work at ~98% of layer-41 per-row GEMM params (~2.3% of prefill FLOPs). The new role
medians below confirm the expected location: the long-context retrieval cases gain ~1.2–1.5%
total latency and ~2.1–2.5% TTFT, while decode ms/token is flat.

Falsifiable claim: in `LocalSeams.step_call`'s fresh `offset == 0, keys is None` branch, layer 41
publishes K/V for all N prompt rows but only row N-1 feeds the final norm/head. Computing the
unconsumed rows' Q, RoPE, SDPA, o_proj, post-attention norm, MLP and residual is dead work.
Removing it must (a) leave every published K/V array bit-identical, (b) pass gate v2 numerics,
(c) keep all 16 complete answers identical, and (d) produce a positive paired cold-prefill
request-latency gain. The known counter-risk (recipe `mlx-row-pruning-shape-fidelity`) is that the
final row moves from M=N to M=1 kernels and changes BF16 rounding; only gate v2 may admit that.

## 2. Implementation (worker-owned source)

Only `enginetailor/models/minicpm/candidate.py` changed (`git diff 206ec958 --` = +75/−7). The
change is exactly the preserved pruning half of `e8ffbc56`; the composition's stock multirow
norm/RoPE seams were **not** ported and no `mx.fast.rms_norm`/`mx.fast.rope` code exists in the file
(`grep` clean). `norm_call`, `rope_call`, block, decode, growth, tapped-verification and fallback
paths are byte-identical to `.task-base`.

- `fresh_prefill`: layers 0..40 run the complete upstream block; in layer 41 the input norm (bound
  seam) and K/V projection, RoPE (offset 0) and `update_and_fetch` cover all N rows, while Q
  projection/RoPE (offset N−1) is the final row only, one-query SDPA runs over all N keys with no
  mask, and o_proj + residual + post-attention norm + MLP + residual run for that row. The existing
  final norm and untied head follow.
- `prefill_last_layer_hits` counts the new branch once per fresh prefill; `prefill_head_hits` is
  retained. Tapped verification still takes the incumbent full decoder.
- `VERDICT` docstrings were added at module and function level; public remains the rollback.

Commit-path probe (TASK §0): `git worktree add --detach <TMPDIR>/proof-* HEAD` and
`git worktree remove` both succeeded. Git printed a benign
`packed-refs.lock: Operation not permitted` warning (the shared clone's packed-refs is read-only to
this fence) but the worktree was created and removed. Not a denial; no PARKED condition.

## 3. Screen 3a — K/V equality (pass)

`runs/minicpm-prefill-final-layer-rows/kv_equality.py` dumped the base (`206ec958`, variant
candidate) and this candidate in separate worktrees for all 16 prompts. BF16 was widened to
float32 (exact) before comparison.

| check | result |
|---|---|
| cases | 16 |
| arrays compared | 84 (42 layers × K,V) |
| exact | **true** |
| max abs diff | **0.0** |
| changed arrays | **0** |
| `prefill_head_hits` per prompt | 1 on all 16 |
| `prefill_last_layer_hits` per prompt | 1 on all 16 |

Summary: `runs/minicpm-prefill-final-layer-rows/kv-equality-summary.json`; hits:
`kv-hits.json`. Large `.npz` dumps (32 files, 1,062,604,736 bytes) stay under `$TMPDIR`; path,
SHA-256 and size are recorded in `kv-tensor-manifest.json`. The base worktree was removed after the
comparison.

## 4. Screen 3b — gate v2 numerics (pass, screen only)

`python -m enginetailor.models.minicpm.gate_v2 --oracle-tensors ~/.cache/enginetailor/minicpm-oracle-fp32/logits.safetensors --candidate-variant candidate run`
under the common lock: **GATE PASS**. Public anchors pass, realistic negatives rejected, corrupt
rejected. max rms/budget = **0.953375**; max worst/budget = 0.500000; **0 confident flips**
(non-confident flips at positions [19,22] retrieve-zh-exception, [3,34] retrieve-en-summary, [7]
history-en-plan, identical to the earlier pruning-only screen).

| case | rms | budget | ratio | worst | worst budget | confident | nonconfident | v1 |
|---|---|---|---|---|---|---|---|---|
| tool-zh-search | 0.027902 | 0.029297 | 0.9524 | 0.039624 | 0.080289 | 0 | — | 25/25 |
| tool-en-read | 0.029591 | 0.031075 | 0.9523 | 0.050641 | 0.101283 | 0 | — | 21/21 |
| tool-zh-json | 0.021798 | 0.022888 | 0.9524 | 0.032901 | 0.065802 | 0 | — | 19/19 |
| tool-en-route | 0.023833 | 0.025779 | 0.9245 | 0.038135 | 0.085539 | 0 | — | 26/26 |
| code-zh-fix | 0.020609 | 0.021639 | 0.9524 | 0.033772 | 0.067544 | 0 | — | 25/26 |
| code-en-fix | 0.021368 | 0.022436 | 0.9524 | 0.040496 | 0.094183 | 0 | — | 44/44 |
| code-zh-review | 0.017962 | 0.019955 | 0.9001 | 0.024855 | 0.058660 | 0 | — | 20/20 |
| code-en-test | 0.017555 | 0.020895 | 0.8402 | 0.047564 | 0.095127 | 0 | — | 45/45 |
| retrieve-en-exception | 0.030353 | 0.032349 | 0.9383 | 0.074223 | 0.148445 | 0 | — | 42/42 |
| retrieve-zh-exception | 0.023276 | 0.024446 | 0.9521 | 0.039253 | 0.079840 | 0 | [19, 22] | 32/33 |
| retrieve-en-summary | 0.032345 | 0.034158 | 0.9469 | 0.161922 | 0.342529 | 0 | [3, 34] | 41/41 |
| retrieve-zh-table | 0.030297 | 0.034782 | 0.8711 | 0.050675 | 0.105491 | 0 | — | 7/7 |
| history-zh-plan | 0.017702 | 0.018587 | 0.9524 | 0.027820 | 0.059066 | 0 | — | 35/36 |
| history-zh-correction | 0.019675 | 0.020638 | 0.9534 | 0.026255 | 0.052511 | 0 | — | 5/5 |
| history-en-plan | 0.017105 | 0.019189 | 0.8914 | 0.030234 | 0.082496 | 0 | [7] | 38/38 |
| history-en-correction | 0.016873 | 0.018173 | 0.9284 | 0.020887 | 0.042578 | 0 | — | 5/5 |

Machine summary: `gate-v2-per-case-summary.json`; log: `screen-gate-v2.log`.

## 5. Semantic review (complete, accepted)

`orchestrate/semantic_compare.py --runtime minicpm-mlx --baseline 206ec958 --baseline-variant public
--candidate-variant candidate --reference <controller>/campaigns/minicpm5-m4-flowtest-20261021/original-output`
was collected and every complete pair was read. All **16/16** cases are token/text identical
(`Exact output identical: True`, same EOS, same token counts). `review.json` records an identified
agent reviewer and a case-specific reason for each pair; `--check-review` printed
`SEMANTIC REVIEW ACCEPTED`.

Preserved original errors (unchanged, therefore not optimization regressions): `code-zh-review`
claims `not x` is equivalent to `x is None` and gives `x = None` as a counterexample;
`history-zh-correction` returns `docs/cache.md` despite the correction to `guides`;
`history-en-plan` steps are generic; `retrieve-zh-table` omits owner names. No new wrong claim,
contradiction, lost answer or truncation was introduced.

## 6. Registered gain gate (exactly one run)

Command (trusted controller, common Metal lock held by `lock_run.py`; the gate used a private
collector lock exactly as designed):

```
python <controller>/orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock -- \
  python <controller>/orchestrate/acceptance_runner.py --timeout-seconds 5400 <worktree>
```

Result **GATE PASS** (`gate-gain.log`; paired receipt under
`runs/minicpm-prefill-final-layer-rows/gate-v2-final/paired-gain-1792558129054785000/`):

| field | value |
|---|---|
| protocol | `minicpm-paired-quartets-v3` |
| valid quartets | **10** (5 ABBA, 5 BAAB); none invalid, cap 15 unused |
| futility stop | none (not reached; positive from quartet 1) |
| quartet log gains | 0.005702, 0.003785, 0.011024, 0.002874, 0.002660, 0.008315, 0.007602, 0.014034, 0.008051, 0.007671 (all positive) |
| Hodges-Lehmann workload gain | **+0.007033 (+0.7033%)** |
| one-sided exact Wilcoxon p(faster) | **0.0009765625** (1/1024) |
| p(slower) | 1.0 |
| no case significantly slower by >3% | **true** (largest case median ratio 0.999177) |
| admitted | **true** |
| pair geometric ratio (v2 continuity, reported only) | 0.992854 |
| semantic | accepted |
| numerics | passed |

Per-case median gains (B/A, positive in every case): code-en-fix 0.99592, code-en-test 0.99569,
code-zh-fix 0.99730, code-zh-review 0.99086, history-en-correction 0.98717, history-en-plan 0.99773,
history-zh-correction 0.99606, history-zh-plan 0.99601, retrieve-en-exception 0.98627,
retrieve-en-summary 0.99822, retrieve-zh-exception 0.98350, retrieve-zh-table 0.99425,
tool-en-read 0.99266, tool-en-route 0.99918, tool-zh-json 0.99667, tool-zh-search 0.99740.

## 7. Per-role timing and memory (worker numbers)

Medians across the 20 A arms (baseline) and 20 B arms (candidate) of the registered run. The
primary metric is the equal-category geometric mean request latency: baseline **1475.00 ms**,
candidate **1466.81 ms**, median-of-arms ratio 0.99445. The registered decision statistic is the
paired HL gain above, which is authoritative.

| case | A latency | B latency | A ttft | B ttft | A dec/tok | B dec/tok | B/A lat |
|---|---|---|---|---|---|---|---|
| tool-zh-search | 1671.7 | 1665.3 | 472.1 | 463.1 | 50.060 | 50.045 | 0.99618 |
| tool-en-read | 1470.9 | 1458.1 | 472.7 | 461.6 | 49.793 | 49.844 | 0.99131 |
| tool-zh-json | 1041.7 | 1039.5 | 148.9 | 146.9 | 49.599 | 49.547 | 0.99791 |
| tool-en-route | 1388.6 | 1384.2 | 149.0 | 146.5 | 49.596 | 49.524 | 0.99681 |
| code-zh-fix | 1387.7 | 1384.1 | 147.3 | 144.7 | 49.637 | 49.583 | 0.99736 |
| code-en-fix | 2282.0 | 2275.4 | 148.2 | 145.6 | 49.635 | 49.542 | 0.99711 |
| code-zh-review | 1092.4 | 1087.6 | 147.4 | 144.7 | 49.725 | 49.611 | 0.99561 |
| code-en-test | 2341.6 | 2332.3 | 149.1 | 146.5 | 49.824 | 49.666 | 0.99602 |
| retrieve-en-exception | 4904.4 | 4845.1 | 2779.2 | 2721.8 | 51.805 | 51.739 | 0.98791 |
| retrieve-zh-exception | 4459.7 | 4391.8 | 2799.7 | 2730.7 | 51.927 | 51.901 | 0.98478 |
| retrieve-en-summary | 2156.6 | 2150.8 | 171.8 | 169.2 | 49.634 | 49.543 | 0.99731 |
| retrieve-zh-table | 464.1 | 461.6 | 167.1 | 164.2 | 49.436 | 49.476 | 0.99458 |
| history-zh-plan | 1985.3 | 1978.0 | 243.1 | 237.4 | 49.753 | 49.739 | 0.99633 |
| history-zh-correction | 440.4 | 437.3 | 240.5 | 237.2 | 49.669 | 50.071 | 0.99293 |
| history-en-plan | 2074.8 | 2070.2 | 240.4 | 234.9 | 49.596 | 49.621 | 0.99776 |
| history-en-correction | 438.1 | 431.5 | 238.9 | 234.2 | 49.822 | 49.526 | 0.98504 |

Category geomeans (median across arms, ms): A tool_use 1373.17, coding 1690.45, retrieval 2162.93,
conversation 943.38; B tool_use 1369.31, coding 1681.16, retrieval 2144.43, conversation 937.56.

Peak MLX memory (median across arms): A 5,837,574,252 B; B 5,835,477,104 B (~5.84 GiB, −0.04%).
No swapouts and thermal 0 in every arm's host record. Decode arithmetic is untouched, so its
~50 ms/token plateau is expected and intact.

## 8. Controls, tests and environment

- Negative control through the same runner (`--negative-control`): **CONTROL PASS**
  (`control_passed: true`; corrupt and realistic degradations rejected, public anchors pass).
- `python -m enginetailor.smoke`: **SMOKE PASS** before and after the edit.
- `python -m enginetailor.models.minicpm.smoke`: **MiniCPM trusted scorer CPU smoke PASS**.
- MiniCPM CPU tests (8 files): **130 passed, 17 subtests passed, 1 failed** —
  `test_minicpm_gate_v2_final.py::test_lock_proof_accepts_caller_lock_run_and_rejects_free_or_foreign_lock`,
  a pre-existing sandbox fence (`/bin/ps`/`lsof` probe returns empty) unrelated to `candidate.py`;
  recorded identically by the earlier composition run. The full `pytest tests` collection also
  errors on 19 unrelated modules importing the absent `cryptography` package; not caused by this
  change and not required by the contract.
- No `pip install`/upgrade, no stock `site-packages` mutation, no model download, no oracle edit.
  `.gpu-lease` (`0`) is irrelevant on this Apple-M4 target and was not touched.

## 9. Verdict mapping, merge and rollback

`GATE PASS` with HL gain +0.703% is below the ≥5% WIN bar, so the verdict is **ENABLE** with
`strategic_merge: true`: a stable, independently checkable positive E2E gain with unchanged
K/V history and unchanged complete answers. The path is default-ON; **rollback = the dispatch base
`206ec958`** (or `--variant public` for the original engine). Supervisor confirmation on the same
source pair is required before promotion to `main`; the numbers above are worker measurements and
are kept separate from the supervisor's independent r3 receipt.

Both recipe ids are classified **HELD**:
`minicpm-prefill-last-position-head` (this task is its fresh-session consumer; the final-row head
precondition holds) and `mlx-row-pruning-shape-fidelity` (row pruning was applied only after the
complete registered gate, including BF16 rounding changes, accepted it; K/V stayed bit-exact).

## 10. Artifacts

| artifact | path |
|---|---|
| candidate source commit | `f69a648eb892d50b0adc1e58558b627d20cf5292` |
| dispatch base | `206ec958faf76750c183b90ba3dfad38ae36ba69` |
| KV equality script / summary / hits | `runs/minicpm-prefill-final-layer-rows/kv_equality.py`, `kv-equality-summary.json`, `kv-hits.json` |
| tensor manifest (TMPDIR dumps) | `runs/minicpm-prefill-final-layer-rows/kv-tensor-manifest.json` |
| gate v2 screen | `runs/minicpm-prefill-final-layer-rows/screen-gate-v2.log`, `gate-v2-per-case-summary.json` |
| semantic evidence | `runs/minicpm-prefill-final-layer-rows/semantic/` |
| registered gate | `runs/minicpm-prefill-final-layer-rows/gate-gain.log`, `gate-v2-final/paired-gain-1792558129054785000/` |
| negative control | `runs/minicpm-prefill-final-layer-rows/negative-control.log` |
| CPU tests | `runs/minicpm-prefill-final-layer-rows/cpu-tests.log` |

TASK-DONE minicpm-prefill-final-layer-rows
