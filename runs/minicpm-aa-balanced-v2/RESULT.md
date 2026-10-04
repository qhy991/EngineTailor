---
slug: minicpm-aa-balanced-v2
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1768.1051627140585
metric_after: 1746.6084396839428
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=HELD
direction_id: minicpm-aa-balanced-v2
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The single unchanged-source 40-arm v2 calibration passes its fixed criteria with large retained timing anomalies; quality passes and no source optimization gain is tested or claimed.
direction_evidence: RESULT.md,runs/minicpm-aa-balanced-v2/aa/receipt.json,runs/minicpm-aa-balanced-v2/aa-audit.json,runs/minicpm-aa-balanced-v2/semantic/review.json,runs/minicpm-aa-balanced-v2/evidence-manifest.json
direction_reopen_trigger: A separately registered manager task with prospective measurement and independently verified evidence; no worker redraw or self-dispatch.
summary: Read-only balanced v2 A/A calibration PASS, numerical/control/16 complete semantic pairs/smoke PASS, unchanged exact dispatch HEAD, no optimization gain.
---

# Bounded calibration result

**STOP; calibration PASS; quality PASS.** The A and B values above are roles in an identical-source A/A collection, not an engine before/after speedup. No source candidate, source edit, commit, runtime-default change or integration is made. Archive-only evidence remains untracked for the supervisor.

Exact branch `task/minicpm-aa-balanced-v2`; HEAD and dispatch base remain `92b318dcfb524b3bd05d8cbe58c8834c4dd57363`. The machine contract is v2 with no warnings or unresolved benchmark/metric/gate ambiguity. Task scope is MiniCPM5-2B revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, Apple M4 16 GiB/macOS arm64, BF16/MLX, batch 1, sixteen bilingual real requests in four equal-weight categories, native greedy non-thinking chat, fresh KV, 4096 context / 256 output cap, and frozen-original teacher trajectories.

## Decision protocol

1. **Memory/reuse:** Read recipes/INDEX.md, the required growing-window-ramp-cost-is-first-touch recipe, local EXPERIENCE.md and main's archived MiniCPM A/A STOP. Read trusted main OBJECTIVE, bootstrap/RESULT, AA-V1-REVIEW and TIMING-AMENDMENT-20261004. Reuse the trusted collector, original validators/statistics, protected benchmark and frozen corpora. V1 remains failed and immutable.
2. **Evidence:** V1 same-source B/A 0.993465198754016 had one-sided bounds 0.9890564647958136..0.9978935847096584 excluding 1. Its old AB/BA pairs form ABBA quartets with B always interior. That motivates counterbalancing placement; it does not identify thermal/allocator causality or source headroom. Inherited bootstrap diagnostics were ~57 ms/token, host graph construction 7.4--8.2%, 2029-token prefill 3105.56 ms and synchronized vocabulary-head 340.44 ms. These are historical diagnostic clues, not current additive shares or source-speedup evidence. Read the repository enginetailor-profiling skill; the authorized measurement uses this MiniCPM Metal lane, without CUDA vendor/Nsight/Qwen3 profiling or environment changes.
3. **Hypothesis:** One prospective ten-quartet counterbalanced collection at identical source/variant yields bounds containing 1, abs(median B/A-1)<=0.03 and every case median quartet B/A<=1.03. Zero source candidates are authorized.
4. **Try:** Ran the trusted main balanced helper exactly once without an outer lock wrapper. It owned the common Metal lock; each of forty isolated protected benchmark processes used repeats=1, one untimed full sixteen-case warm pass then one measured pass. No redraw, sample removal, bias subtraction, extra service, helper/judge/corpus edit, dependency installation or download occurred. CPU smoke passed before and after the task.
5. **Judge:** Trusted calibration criteria pass; gate, separate corrupt control and full answer review pass. Report STOP / TESTED_STOP / MEASURED_STOP because this task measures calibration, not an optimization gain. No source search/self-dispatch or campaign state edit is authorized. Any further bounded work needs a separately registered manager task; an anomalous collection is never redrawn by this worker.

## Collection and exact recomputation

Protected arm command: `python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=1` (collector supplies the pinned snapshot and distinct output path). Reproduction is the exact trusted helper command in TASK.md, output `runs/minicpm-aa-balanced-v2/aa`, absolute deadline `2026-10-05T04:54:24Z`. It was not wrapped in lock_run/device_run/gpu-run.

Receipt protocol `minicpm-balanced-quartets-v2`, mode aa, ten quartets / forty arms / 640 raw case observations; A and B both use `candidate` at the same exact full commit. All eighty raw JSON/log artifacts and protected/source/corpus/checkpoint bindings were checked. Each log's measurement JSON equals its raw JSON. Trusted validate_arm + balanced.summarize recompute the receipt exactly; direct sqrt(B1*B2/(A1*A2)) calculations agree. Timestamps are monotonic and non-overlapping. Collector exited 0; cleanup_errors is empty. No detached source checkout remains.

| Statistic | Full-precision value |
|---|---|
| A role geometric mean ms | 1768.1051627140585 |
| B role geometric mean ms | 1746.6084396839428 |
| Geometric quartet B/A | 0.987841943181073 |
| Median quartet B/A | 0.997979312744198 |
| Lower one-sided 95% bound | 0.9377060847600597 |
| Upper one-sided 95% bound | 1.040658390264636 |
| ABBA subgroup geometric B/A | 0.956304855139788 |
| BAAB subgroup geometric B/A | 1.0204190635057644 |
| First four chronological arm geometric mean ms | 1725.133592198239 |
| Last four chronological arm geometric mean ms | 1792.4122068941094 |
| Last / first four chronological ratio | 1.038999075202136 |
| Diagnostic log-linear first-to-last ratio across all 40 | 1.0631811859878637 |
| Primary arm minimum ms | 1660.5499685910167 |
| Primary arm maximum ms | 2630.9229406172108 |
| Peak measured MLX memory bytes (every arm) | 6271513704 |
| Collector wall seconds | 3042.4613797664642 |
| Sum of arm wall seconds | 3042.134412050247 |
| Sum of measured suite durations seconds | 1413.5107383261784 |

Ten quartet log-ratios are the statistical units, df=9 and fixed one-sided critical 1.833112933. Neither forty arms nor 640 cases are treated as independent timing units. Both bounds contain 1, the median is within 3%, and every case median ratio is <=1.03.

| Quartet | Placement | B/A |
|---|---|---|
| 0 | ABBA | 0.998335927466274 |
| 1 | BAAB | 1.0059030638579713 |
| 2 | ABBA | 0.995264099271924 |
| 3 | BAAB | 1.0004881782544648 |
| 4 | ABBA | 0.9976226980221221 |
| 5 | BAAB | 0.9863311496592554 |
| 6 | ABBA | 0.8056077552422433 |
| 7 | BAAB | 1.1704812898993122 |
| 8 | ABBA | 1.0015596142461263 |
| 9 | BAAB | 0.9522204416660771 |

All chronological arm summaries follow. TTFT and decode values are separate equal-category geometric summaries; primary latency is the protected request-latency metric. Wall includes process startup, provenance validation, loading, full-suite warming and teardown. Their individual costs are not separately instrumented. Per-arm measured-suite sum, untimed residual, all timestamps and hashes are also retained at full precision in aa-audit.json/receipt.json.

| Arm index / role | Primary ms | TTFT ms | Decode ms/token | Wall s |
|---|---|---|---|---|
| 00 / A0 | 1738.9016662963738 | 316.0609365051597 | 60.07561839162817 | 76.31394910812378 |
| 01 / B0 | 1723.8895062048157 | 316.65870419567426 | 59.37841385559188 | 74.36523509025574 |
| 02 / B1 | 1723.5057568448433 | 317.0679825985297 | 59.55906882970009 | 74.22750902175903 |
| 03 / A1 | 1714.327294325969 | 316.8688441161478 | 58.962009696719164 | 73.68629193305969 |
| 04 / B0 | 1718.6598745467609 | 317.61554437999075 | 59.19467991784348 | 73.86993288993835 |
| 05 / A0 | 1703.432897801526 | 316.01839766367544 | 58.59684977994445 | 74.20499992370605 |
| 06 / A1 | 1707.987493519843 | 315.86379268204763 | 58.69865214624202 | 73.9804961681366 |
| 07 / B1 | 1712.900124585738 | 315.65215223793604 | 58.9534396772405 | 74.0333080291748 |
| 08 / A0 | 1722.1959224851155 | 318.1301371254991 | 59.22128778700675 | 74.19728589057922 |
| 09 / B0 | 1721.2432319932461 | 317.4774346540825 | 59.23007107351938 | 74.30400514602661 |
| 10 / B1 | 1713.2721383956982 | 317.1216616887662 | 58.84407308693887 | 73.87828993797302 |
| 11 / A1 | 1728.6591287744047 | 319.68455047450766 | 59.2127159416142 | 74.90806412696838 |
| 12 / B0 | 1721.8624805619272 | 319.7217352504967 | 59.33112680122866 | 74.80806112289429 |
| 13 / A0 | 1715.7952101895737 | 317.94098929301254 | 59.01297904934197 | 74.24639701843262 |
| 14 / A1 | 1711.9457858073874 | 316.670316467438 | 58.83995308853792 | 74.28104877471924 |
| 15 / B1 | 1707.5794448260683 | 318.21982712690755 | 58.54902601522588 | 73.99277591705322 |
| 16 / A0 | 1727.5898779138906 | 319.821637373992 | 59.19833901640555 | 74.77329611778259 |
| 17 / B0 | 1718.9043341512906 | 318.73411860970043 | 59.064124560511075 | 74.546147108078 |
| 18 / B1 | 1719.7647548295965 | 317.1658872904516 | 59.179292369857784 | 74.36452722549438 |
| 19 / A1 | 1719.2833470230187 | 317.33827948579983 | 59.20767213000469 | 74.15974116325378 |
| 20 / B0 | 1728.502246437814 | 320.896587431218 | 59.5371455259766 | 74.51915693283081 |
| 21 / A0 | 1718.6608334269722 | 317.2465647602726 | 59.172841595676054 | 74.7032732963562 |
| 22 / A1 | 1716.667634711381 | 317.8800549753567 | 58.98256872392578 | 74.40914011001587 |
| 23 / B1 | 1660.5499685910167 | 318.0241068002915 | 56.15691635901763 | 73.93162608146667 |
| 24 / A0 | 2630.9229406172108 | 864.9115763480204 | 67.81152672576759 | 99.40963768959045 |
| 25 / B0 | 1710.4835576781395 | 314.4059102178865 | 59.20934296142728 | 75.8433837890625 |
| 26 / B1 | 1729.3557369045593 | 331.5082041497251 | 59.24985135752956 | 75.25621509552002 |
| 27 / A1 | 1732.3986564900313 | 315.67568297334435 | 60.50068089356754 | 75.7587902545929 |
| 28 / B0 | 1735.1249952627827 | 355.2924302917612 | 58.74375020307349 | 75.16599702835083 |
| 29 / A0 | 1728.789071917908 | 319.10813113331886 | 59.74079291382084 | 74.95343494415283 |
| 30 / A1 | 1729.4405032324134 | 341.30274734018855 | 58.31032820871046 | 75.24924206733704 |
| 31 / B1 | 2360.727288616208 | 725.1150564913314 | 62.70812589405807 | 89.86556196212769 |
| 32 / A0 | 1682.951093621953 | 314.7166768100942 | 58.188273470525345 | 74.81453800201416 |
| 33 / B0 | 1719.5511819000656 | 316.56291600207135 | 59.31393057231301 | 76.61005687713623 |
| 34 / B1 | 1702.033465144584 | 319.4627713837339 | 58.198057552671656 | 75.88156604766846 |
| 35 / A1 | 1733.63672258512 | 317.35755224994534 | 60.32522463009387 | 75.5234751701355 |
| 36 / B0 | 1742.546871034647 | 330.58187969036567 | 60.555535827147374 | 76.81677794456482 |
| 37 / A0 | 1942.361394407506 | 400.813046131082 | 62.37128519418927 | 81.96013522148132 |
| 38 / A1 | 1737.0337144900382 | 318.2814045330981 | 59.97359895456129 | 78.14575600624084 |
| 39 / B1 | 1755.6131197592888 | 318.019460430666 | 61.26992753239935 | 76.17528581619263 |

### Retained anomalies and limitations

Quartet 6 B/A 0.8056077552422433 contains arm 24 A0 at 2630.9229406172108 ms, TTFT 864.9115763480204 ms and decode 67.81152672576759 ms/token. Quartet 7 B/A 1.1704812898993122 contains arm 31 B1 at 2360.727288616208 ms, TTFT 725.1150564913314 ms and decode 62.70812589405807 ms/token. Arm 37 A0 is also elevated at 1942.361394407506 ms / TTFT 400.813046131082 ms. These observations remain in all decisions.

The raw long retrieval TTFTs in arm 24 are 7615.461457986385 / 8214.641958009452 ms for retrieve-en-exception / retrieve-zh-exception; arm 31 gives 6178.980041993782 / 6127.016624988755 ms. Their larger prefill times help locate the observed latency excursions, but do not establish their cause. Peak MLX memory remains 6271513704 bytes across all forty arms.

The first/last-four trend is +3.8999075202135973%; subgroup ratios differ, and the confidence bounds are wide. Approximately independent normal quartet log-ratios remain an assumption, with conspicuous excursions that limit precision. Passing the prospectively fixed A/A rule is not proof of an unbiased physical system, detection of a small gain, global saturation, or a thermal/allocator mechanism. No temperatures, power or Metal allocator instrumentation were recorded. No speedup is claimed from these identical-source role differences.

### Per-case guard

| Case | Median quartet B/A | <=1.03 |
|---|---|---|
| code-en-fix | 0.9986242317154486 | PASS |
| code-en-test | 0.9969348585067176 | PASS |
| code-zh-fix | 0.9755895150595836 | PASS |
| code-zh-review | 0.989615453961884 | PASS |
| history-en-correction | 1.0026340033100416 | PASS |
| history-en-plan | 0.9951933089248512 | PASS |
| history-zh-correction | 1.006242546222352 | PASS |
| history-zh-plan | 0.998590328919451 | PASS |
| retrieve-en-exception | 0.9884747754550978 | PASS |
| retrieve-en-summary | 0.99167625745088 | PASS |
| retrieve-zh-exception | 1.0051805078272658 | PASS |
| retrieve-zh-table | 1.0034331163353383 | PASS |
| tool-en-read | 1.0001130051228928 | PASS |
| tool-en-route | 1.0028402196921236 | PASS |
| tool-zh-json | 0.9951706961046715 | PASS |
| tool-zh-search | 0.9986970838662205 | PASS |

## Quality and complete answers

Executed separately under `python -m orchestrate.lock_run --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock --`: the registered `python -m enginetailor.models.minicpm.gate --candidate-variant=candidate`, then the same command with `--negative-control`. Both raw logs are retained. No wrapper surrounds the self-locking semantic comparator.

Actual **GATE PASS**: 430/433, agreement 0.9930715935334873; EN 262/262 (1.0), ZH 168/171 (0.9824561403508771). Both languages and overall meet the unchanged >=98% rule. Bootstrap before -> this task after: 430/433 -> 430/433, EN 262/262 -> 262/262, ZH 168/171 -> 168/171.

Actual **CONTROL PASS**: corrupt predictions 0/433, faithfully convicted by the unchanged scorer. CPU SMOKE PASS before and after. The three faithful numerical mismatches are unchanged: code-zh-fix step 14, retrieve-zh-exception step 22, history-zh-plan step 27.

Trusted main orchestrate/semantic_compare.py collected canonical `runs/minicpm-aa-balanced-v2/semantic` using runtime minicpm-mlx, the pinned suite/snapshot, frozen campaign original-output, original 92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public and unchanged candidate 92b318dcfb524b3bd05d8cbe58c8834c4dd57363/candidate. Original answers were copied byte-for-byte from the frozen corpus, never regenerated or replaced. Read all sixteen COMPLETE original/candidate text/raw XML pairs, rubrics, EOS records and readability metadata. All complete token IDs, text, raw text, stop reasons, generated counts and readability fields match; all finish at EOS, with zero replacement characters/unexpected controls. No generated tools/code were executed.

Reviewer: **Codex worker /root, minicpm-aa-balanced-v2**. `review.json` holds individual content-specific reasons and original/candidate assessments. `answer-identity-audit.json` corroborates every full-record comparison; hashes/equality do not substitute for the manual reading. Trusted `--check-review` printed **SEMANTIC REVIEW ACCEPTED** after validating evidence/source/checkpoint/suite bindings and complete accepted coverage.

| Case | Semantic verdict / complete-answer reasoning |
|---|---|
| tool-zh-search | identical — Both complete native XML calls select search_files with query budget and directory /workspace/reports. Function/param closures and the EOS boundary are unchanged; no tool or argument regression. |
| tool-en-read | identical — Both complete native XML calls select read_file with the exact /workspace/notes/meeting.txt path and matching closing tags. The candidate adds no tool, path change or trailing instruction. |
| tool-zh-json | identical — Both answers retain action organize, path /workspace/downloads and dry_run=false in the same JSON plus EOS. The preview boolean error already exists in the original; it was not introduced by this unchanged engine. |
| tool-en-route | identical — The entire JSON intent create_reminder, timezone Asia/Shanghai and integer hour 9 is identical. No argument changes, omissions or extra prose appear before the same EOS. |
| code-zh-fix | identical — Both complete answers return sorted(items) in sorted_copy and explain that the original list is not modified. The valid function and its immutability explanation are preserved despite the original answering a Chinese prompt in English. |
| code-en-fix | identical — The identical function uses items=None, creates a list only for None, appends value and returns the supplied/new list. The original awkward description of None as a mutable argument is unchanged; the implementation and explanation have no new regression. |
| code-zh-review | identical — Both full answers incorrectly claim the old and new versions are semantically equivalent and give x=None as a counterexample. That original model error, including the contradictory phrasing and failure to distinguish other falsy values, remains unchanged. |
| code-en-test | identical — Both answers preserve all three valid assertions: clamp(-5,0,10)==0, clamp(15,0,10)==10 and clamp(5,0,10)==5. There is no lost interval case, altered bound or added assertion. |
| retrieve-en-exception | identical — The complete extraction preserves exception_id R19A, owner Mira, retention 30 days and checksum validation passes as the unblock condition. All four JSON fields and values match, with no additional claim. |
| retrieve-zh-exception | identical — Both complete Chinese answers assign the blocker to Mira, require restoring the snapshot and checksum validation, and say the document partition cannot be rebuilt until the exception clears. All recovery/prohibition claims are preserved. |
| retrieve-en-summary | identical — Both answers retain the three chronological bullets: search failure at 10:00, empty index after migration at 10:05, backup restoration/search recovery at 10:12 with validation next. The original omission of the no-file-loss detail persists; no new contradiction or loss appears. |
| retrieve-zh-table | identical — Both complete outputs are the array ["B", "C"] with the same EOS. The original omits the requested owners 陈 and 周; that omission is unchanged rather than a new candidate regression. |
| history-zh-plan | identical — Both complete plans read src/cache.py, write docs/cache.md and give docs/cache.md as destination. The original missing project-root/offline and plan-before-edit details remain missing; the candidate introduces no further path or constraint change. |
| history-zh-correction | identical — Both entire answers say docs/cache.md. This retains the original failure to adopt the newer guides directory and to include the project root; no additional correction loss or truncation is introduced. |
| history-en-plan | identical — Both complete plans review cache.md, validate offline access, finalize/commit and give /workspace/atlas/docs/cache.md. The original plan limitations are preserved, including the finalize/commit wording; no new path, offline or answer-content change appears. |
| history-en-correction | identical — Both complete answers say guides/cache.md, preserving the newer guides directory while still omitting /workspace/atlas as in the original. The same short EOS answer contains no newly lost text or constraint. |

## Recipe outcome

**growing-window-ramp-cost-is-first-touch=HELD**, specifically its measurement practice: every arm warmed the complete real shape/trajectory suite before its measured pass, as the protected benchmark code and forty source-bound outputs establish. The recommendation kept first-touch warming symmetric across roles. There is no cold-vs-warm causal experiment here, so neither elimination of all cold costs nor cuDNN/cuBLAS/allocator causality on M4 is claimed. Full warming did not prevent the observed excursions. No recipe writes/drafts are authorized by this read-only task.

## Evidence, environment and handoff boundary

Venv `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`; snapshot `/Users/haiyan-mini/Downloads/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52`; TMPDIR `/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/`. Kept the dispatch-owned CUDA_VISIBLE_DEVICES=0 unchanged; the target runs Metal. Versions and observed Apple M4/16 GiB hardware provenance are in execution-context.json. No shared-venv/site-packages changes, pip operation, CUDA probe, GPU selection override or model service occurred.

Task began 2026-10-04T12:44:17Z; report prepared 2026-10-04T13:45:37.860075+00:00. The collection took 50.707689662774406 minutes, versus the prospective ~49.4-minute planning forecast. All work is within the original 90-minute worker budget and absolute campaign deadline. No extension or retry.

Raw evidence is rooted at `runs/minicpm-aa-balanced-v2/`. `aa/receipt.json` maps all forty exact raw arm filenames, timestamps, source selections, commands and output hashes plus all eighty JSON/log artifact hashes. `evidence-manifest.json` lists every retained artifact's full worktree-relative path and SHA256. The following principal bindings make the complete inventory reviewable:

| Artifact / binding | SHA256 |
|---|---|
| `runs/minicpm-aa-balanced-v2/aa/receipt.json` | `8ef31b7f0bf15e463f35c407419ced94c48ddad10ee6fa61f558a3df1670e251` |
| `runs/minicpm-aa-balanced-v2/aa-audit.json` | `4e28384def83573b2f717dcaddabc1b91a507ac0c9ae7f58918d3ce50fcd8e32` |
| `runs/minicpm-aa-balanced-v2/gate.log` | `d5d6a8fb61cace0cce15d4c0bdc30aa683141749ce9d60cfd64570dc0f5082e8` |
| `runs/minicpm-aa-balanced-v2/control.log` | `22faf9330f79d4253e2ad64518f4164ea740a9da9a4e92e1f66166b90ca2a762` |
| `runs/minicpm-aa-balanced-v2/semantic/receipt.json` | `6059114f3171b3e6df336f4a12505fe957e8374c9cdcd860a541dc90122a56c3` |
| `runs/minicpm-aa-balanced-v2/semantic/request.json` | `0c7c2d6424a1c4da1a94cb6011cb048778c531a942eaafe78550ad1fb11557f8` |
| `runs/minicpm-aa-balanced-v2/semantic/original.json` | `c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673` |
| `runs/minicpm-aa-balanced-v2/semantic/candidate.json` | `3c9afc78e5f28985c22c35810c3517dc12477918b0a92d1b34276966b747b711` |
| `runs/minicpm-aa-balanced-v2/semantic/pairs.json` | `eedbab5eaaf0f1ea9d5d6367b5bbe9a7606336b97353dad8cb2aec676197dd4b` |
| `runs/minicpm-aa-balanced-v2/semantic/review.json` | `024591a7043083e1c5c00f2ef1f7337d59069ad6d30dbb78c28a29c75fbd15bc` |
| `runs/minicpm-aa-balanced-v2/semantic-check.log` | `a962c093c8edae1eb62953918c0360146994c2925af51b9f1a0a297ae4ae71fa` |
| `runs/minicpm-aa-balanced-v2/smoke-before.log` | `842b1e1f4ab9674b81a54dfad182bdb4ca978be6efd92354a7bdfc2849902f70` |
| `runs/minicpm-aa-balanced-v2/smoke-after.log` | `842b1e1f4ab9674b81a54dfad182bdb4ca978be6efd92354a7bdfc2849902f70` |
| `runs/minicpm-aa-balanced-v2/answer-identity-audit.json` | `0e4095f3b986af757fa19d885a2e8d15e0efd05d932b9f82cd37977b2dab30c7` |
| `runs/minicpm-aa-balanced-v2/execution-context.json` | `a440d84dd460bc5c77532fe670290ad8390d1320d7c82febbf642c7b7d875923` |
| `runs/minicpm-aa-balanced-v2/evidence-manifest.json` | `58fb6e803d41a6cc9240883cb101942d30da90ab99a8a3660125dd354524a023` |
| reference_sha256 | `622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8` |
| snapshot_manifest_sha256 | `c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b` |
| suite_sha256 | `9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842` |
| helper_sha256 | `45ad502b6612019673d9c50c56680692c9cbd9ceb77077e8cefc1155609a6069` |
| original_helper_sha256 | `f5f1d800a42bb17c51e93fb470fc12d1566d50c74936be777cc20eaf5932a52e` |
| protocol_sha256 | `b9785e78e3a280bed8191bc39c0613f9f2e71b1aad87d4ce8d7a3b02def69592` |

CPU audit code and its output, decision notes, manual-review recording code and report-rendering code are retained only as untracked run evidence; no runtime source changes. The task-specific read-only requirement forbids a source commit, so HEAD stays exactly at dispatch base. RESULT.md and runs/** are uncommitted, ready for supervisor independent verification/archive. The canonical worker_handoff is run after this report's final marker; its retained log must report HANDOFF READY before the worker prints completion.

TASK-DONE minicpm-aa-balanced-v2
