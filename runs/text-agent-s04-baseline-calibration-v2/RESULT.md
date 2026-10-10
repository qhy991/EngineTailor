---
slug: text-agent-s04-baseline-calibration-v2
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: text_agent_perf8_geomean_complete_response_ms
metric_before: 10501.23727609288
metric_after: 10509.449863859683
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-text-agent32-v1
gate_module: enginetailor.models.mlx.gate_agent_text
precision: bf16
fp8_baseline_attr:
recipe_outcomes: feedback-rollout-gate-length-must-match-production=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: text-agent-baseline-calibration
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete same-source worker A/A and semantic review pass; independent numerical, control and timing verification remain pending.
direction_evidence: RESULT.md,runs/text-agent-s04-baseline-calibration-v2/validation.json,runs/text-agent-s04-baseline-calibration-v2/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/worker/summary.json
direction_reopen_trigger: Only the supervisor registered numerical gate, independent complete draw and corrupt control can establish successful calibration; any later source experiment needs a new bounded dispatch.
summary: Complete 12-arm A/A calibration and 32 identical full-answer reviews; source unchanged, archive-only, independent acceptance pending.
---

The worker measurement is complete. The one prescribed six-pair A/A draw passed every registered calibration and resource guard, and the trusted semantic checker accepted all 32 complete answer reviews. This is STOP with gate n/a, as TASK.md requires. The supervisor still owns fresh round32 numerical/semantic evidence, its independent twelve-arm draw and corrupt-output control. No independent GATE PASS, speedup, source admission or complete phase212 qualification is claimed.

HEAD remains the immutable dispatch base `060c58b20e40faffe3f70b4c220f21a8d85c6b08` on `task/text-agent-s04-baseline-calibration-v2`. There are no runtime, oracle, test, recipe or dependency edits, and no worker commit. RESULT.md and runs/ remain uncommitted. The selected BF16 fusion implementation and its existing rollback/VERDICT documentation are unchanged.

The falsifiable measurement hypothesis was that the fixed fusion source preserves the 32 frozen public-answer meanings and that all six same-source aggregate ratios lie in [1/1.03, 1.03], with every case E2E and defined length TTFT/TPOT median ratio at most 1.03. The worker evidence supports both parts. A source optimization was not authorized by this measurement contract.

## Exact execution and scope

The model is Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca, BF16, Apple M4 16 GiB, macOS 27.0.1. Recorded versions are Python 3.14.3, MLX 0.31.2, MLX-LM 0.31.3, torch 2.12.1, transformers 5.4.0 and tokenizers 0.22.2. The shared venv was not modified. Checkpoint manifest SHA256 is `1db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f`. The complete environment is in [validation.json](runs/text-agent-s04-baseline-calibration-v2/validation.json) and each collection manifest.

The registered benchmark was executed exactly once from this worktree:

```sh
/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python -P /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python -P /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_agent_text.py --runtime-worktree . --mode=calibrate --measure-only --deadline-utc=2026-10-10T18:50:00Z
```

Its registered 18:50 UTC option was preserved. An inherited `ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC` imposed the stricter 2026-10-10T18:38:00Z model cutoff; the trusted deadline guard takes the minimum. The dispatch-pinned handoff deadline remains 2026-10-10T18:42:21Z. It was never extended. The candidate32 collector used the same stricter cutoff and the exact ordered 32 IDs from `.task-contract.json`, with `--no-resume`, candidate role and expected dispatch-base commit.

All model work used the common `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`. The candidate collector acquired it itself; the draw used the registered single lock_run wrapper and inherited real descriptors. No extra profile, benchmark, faithful gate, control, package install or CUDA probe was run. The trusted controller entries were used by absolute path with the pinned Python and `-P`; the older runtime branch was not populated with newer gate tools.

The cohort remains 16 families, 16 cases per language, and short/2K/8K/32K counts 14/6/6/6. Perf8 is the exact prescribed bilingual synthesis/summary/memory/semantic-retrieval set. Every arm used a fresh process, eight fixed warmups followed by eight measurements, fresh KV, greedy no-thinking generation, checkpoint EOS, the native template and unchanged output caps.

## Performance evidence

The primary equal-weight perf8 geometric mean is **10501.237276093 → 10509.449863860 ms**, B/A **1.000782059061**. Both labels execute the same source and fusion selection. This difference is calibration noise, not a source gain.

All 12 arms, 96 measured requests and 96 warmup requests completed. All 192 full token/text/finish payloads joined exactly to the accepted full-answer review through the unchanged trusted `join_outputs`. Trusted `load_draw` recomputed the complete receipts, order and summary from raw evidence. No sample was trimmed, pooled, retried, discarded or replaced. [CPU validation](runs/text-agent-s04-baseline-calibration-v2/validation.json), [raw draw](runs/text-agent-s04-baseline-calibration-v2/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/worker/receipt.json), [draw log](runs/text-agent-s04-baseline-calibration-v2/draw.log).

| Pair | Order | A score ms | B score ms | B/A |
|---|---|---:|---:|---:|
| 1 | AB | 10590.426946 | 10457.604876 | 0.987458289 |
| 2 | BA | 10480.465244 | 10564.894990 | 1.008055916 |
| 3 | AB | 10480.996832 | 10438.291711 | 0.995925471 |
| 4 | BA | 10512.590546 | 10522.177648 | 1.000911964 |
| 5 | AB | 10541.943261 | 10532.345318 | 0.999089547 |
| 6 | BA | 10401.974496 | 10541.983539 | 1.013459853 |

All six ratios lie within 0.970873786408 to 1.03. The largest guard ratio is short TTFT at 1.020946033. The complete guard set follows.

| Guard | Median paired B/A |
|---|---:|
| synthesis-zh--short--natural | 0.982519169 |
| synthesis-en--short--natural | 0.997482838 |
| summary-zh--2k--middle | 0.986615901 |
| summary-en--2k--middle | 0.998938759 |
| memory-zh--8k--middle | 1.002908922 |
| memory-en--8k--middle | 1.003297843 |
| semantic_retrieval-zh--32k--middle | 1.003019694 |
| semantic_retrieval-en--32k--middle | 1.005286955 |
| ttft_ms:short | 1.020946033 |
| ttft_ms:2k | 1.014157871 |
| ttft_ms:8k | 1.000037660 |
| ttft_ms:32k | 1.002858946 |
| tpot_ms:short | 0.996660670 |
| tpot_ms:2k | 0.997781102 |
| tpot_ms:8k | 1.016703222 |
| tpot_ms:32k | 1.008754870 |

Per-case medians below are descriptive summaries of all six samples per source label. The acceptance guard above is the registered median of paired ratios, not the ratio of these medians. Output counts include EOS when present.

| Case | Input / output tokens | Finish per 12 measurements | A E2E ms | B E2E ms | B TTFT ms | B TPOT ms |
|---|---:|---|---:|---:|---:|---:|
| synthesis-zh--short--natural | 321 / 257 | stop:12 | 4425.026 | 4389.123 | 136.293 | 16.409 |
| synthesis-en--short--natural | 304 / 403 | stop:12 | 6730.844 | 6752.251 | 132.417 | 16.381 |
| summary-zh--2k--middle | 1536 / 512 | length:12 | 10174.961 | 10062.424 | 941.390 | 17.817 |
| summary-en--2k--middle | 1551 / 296 | stop:12 | 5829.645 | 5860.477 | 619.252 | 17.747 |
| memory-zh--8k--middle | 7243 / 30 | stop:12 | 5079.930 | 5086.033 | 4333.044 | 25.947 |
| memory-en--8k--middle | 7169 / 36 | stop:12 | 5180.980 | 5217.288 | 4327.241 | 25.488 |
| semantic_retrieval-zh--32k--middle | 30809 / 31 | stop:12 | 50386.974 | 50539.084 | 48847.393 | 56.527 |
| semantic_retrieval-en--32k--middle | 30720 / 256 | length:12 | 63086.644 | 63416.875 | 48654.074 | 57.937 |

The measured requests retain 72 EOS stops and 24 length finishes; warmups retain the same proportions. Length-capped answers are task-quality failures where appropriate, not fast successful answers. No request ended with a collection error or timeout.

MLX peak active allocation was **5686194536 bytes**, and maximum observed same-snapshot active plus cache was **9606912136 bytes**, both below 17179869184. Checking every preparation/before/after observation across warmups and measurements yielded the same maxima. Full-lifetime reserved-memory peak remains unknown; no active peak was added to a cache observation from another time.

## Selected consumer and bounded attribution

The collector recorded `Session.prefill_top1/decode_top1`. Its source path is `agent_text_eval.selected_stream` to the task's `m4/engine.py:MlxRunner.new_session`, selecting `LazyPrefillSession` for fusion. `prefill_schedule.py` admits its asynchronous prefix form only for eligible fresh 2–513-token inputs. Longer prompts use the inherited `m4/runtime.py` 512-token cache-only chunks, explicit evaluation/synchronization and cache clearing, followed by the final prompt token. Decode consumes one selected token at a time through the session top1 boundary.

`m4/kernels.py` installs compiled ordered RMSNorm/RoPE subgraphs and a compiled decoder-block body for supported B1/T1/BF16/native-cache states, with the captured public fallback for other shapes and states. These local and decoder-block mechanisms are selected in source. There is no measured whole-decode-step compilation/replay coverage in this task. CUDA absence does not close that Metal coverage item.

The request boundary excludes model loading and tokenization and includes fresh KV, the selected generation schedule, terminal drain, synchronization and complete text decode. TTFT is the first visible token arrival. TPOT uses the first-to-last visible-token interval divided by visible tokens minus one. The residual below includes terminal EOS work where present, cleanup/synchronization and final decoding; it is not a measurement of removable handoff cost.

The following shares divide summed recorded wall intervals by summed E2E for the same 24 measurements per length. They are descriptive wall shares, not a replacement for the registered primary metric.

| Length | TTFT / prefill-plus-first-token share | Visible decode share | Terminal residual share |
|---|---:|---:|---:|
| short | 2.4861% | 96.5782% | 0.9357% |
| 2k | 9.9755% | 89.8935% | 0.1310% |
| 8k | 84.0296% | 15.4757% | 0.4947% |
| 32k | 85.6051% | 14.3365% | 0.0584% |
| all | 71.3629% | 28.4766% | 0.1605% |

The measured 32K requests account for 75.2400% of summed request wall time; 85.6051% of their own wall time is before the first visible token. Short and 2K cases instead spend 96.5782% and 89.8935% in visible decode. This identifies different consumer phases by length. GPU-busy shares, top physical kernels, physical traffic, compiler cost inside those intervals and recoverable headroom remain unknown. API wall intervals and historical real-QA profiles cannot establish any of those quantities. No extra diagnostic was admitted by this task.

## Correctness and complete denominators

All 32 complete original/candidate answer pairs were read. Every pair has identical full text, raw text, token IDs and finish reason. The semantic checker returned `SEMANTIC REVIEW ACCEPTED`; all six rubric-scored cases have every criterion and critical-failure item assessed for both roles. The recorded reviewer is Codex /root worker text-agent-s04-baseline-calibration-v2. No changed-answer excerpt was needed because no answer changed.

Absolute round32 quality is **6 passed, 26 failed** on both paths. There are 25 EOS stops and 7 length finishes. Unchanged failures include fenced rather than raw JSON, repeated/truncated join and aggregate output, incorrect policy/memory/untrusted-text answers, omitted Atlas summary facts, and synthesis citation/structure problems. These remain failures; identical reproduction does not establish agent capability. The complete case-specific reasons are in [review.json](runs/text-agent-s04-baseline-calibration-v2/semantic/review.json), with all full outputs and inputs in [pairs.json](runs/text-agent-s04-baseline-calibration-v2/semantic/pairs.json).

The phase212 candidate denominator remains **212: 6 passed, 26 failed, 180 unknown/uncollected**. Behavioral comparison is 32 identical and 180 unreviewed. This is explicitly incomplete phase212 evaluation. The retained public212 original corpus is unchanged; the manager's prior absolute assessment of that corpus remains 15 pass, 196 fail and 1 uncertain. No candidate212 collection and no full212 numerical qualification were performed or inferred.

Numerical overall/per-language/per-length agreement against the frozen MPS32 trajectory and the corrupt control are pending the supervisor. The worker timing draw and semantic equality do not substitute for that authority.

## Recipes and prior exclusions

`feedback-rollout-gate-length-must-match-production` HELD as coverage discipline: all long contexts and original output caps were retained; no short-case proxy qualified the 32K scope. This does not claim a new test of the recipe's Oasis shape-drift mechanism.

`ceiling-estimates-expire-when-the-tip-moves` HELD as evidence discipline: old real-QA ceilings and schedule numbers were not transferred to the new long-context consumer. Attribution comes only from this exact source and workload. No numeric physical ceiling is established.

Consulted recipes/INDEX.md, both declared recipes, EXPERIENCE.md, stage04 RESTART-REVIEW.md and the pinned stage03 recipe/scope review. Stage01 async-prefill success and stage02 schedule/TTFT/TPOT failures remain historical evidence for their original workloads. No failed source candidate was retried. BF16 and Apple Metal exclude the concrete CUDA/quantization implementations; local, decoder-block and whole-step Metal mechanisms remain separate assessments. This task produces calibration evidence, not a new generalizable mechanism, so no recipe or runtime variant was added.

## Provenance, cost and cleanup

The four dispatch-pinned frozen artifacts and all trusted tools in preflight.json had unchanged hashes after the draw. No new frozen originals were generated. The numerical approval, materialized suite and public212 originals were validated by the trusted pin loader. Exact source is `060c58b20e40faffe3f70b4c220f21a8d85c6b08`; exact tool hashes and before/after checks are in [preflight.json](runs/text-agent-s04-baseline-calibration-v2/preflight.json) and [validation.json](runs/text-agent-s04-baseline-calibration-v2/validation.json).

| Pinned artifact | SHA256 |
|---|---|
| manifest | `1086ceb6676323ebaabd973c779e70a154121bab597cee0046dfd918f2b27271` |
| reference | `c1f9adb1e81496c6deb9df566493d5e6f78cd475bd7dba043281b5e4df03776e` |
| numerical | `abeb6cac3cb9814fffc54cbce112af123a7d34e3cea6a53e1358461a2929612c` |
| oracle_review | `5a2a49f22f33966e73d29aafe929170ecfebce498326d36d092494a88c70940f` |

| New evidence | SHA256 |
|---|---|
| semantic/candidate/receipt.json | `3b7925c552997f4b79e08e15e62eb9a083aafb0ffc81c440a64ede9b1252d826` |
| semantic/pairs.json | `d9b83cf121b158ee79c90ac19f59b0e32a574a3229e510d42d1eb45109561498` |
| semantic/review.json | `c7d4f8aa4c15f03ee60a09128bf28b2a02a4d9abe705a6728a1776058ba833cb` |
| text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/worker/receipt.json | `20fac1eec8d063793f184c1792fa32e3410e9f4757af7d5ed22c6f5d44d11647` |
| text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/worker/summary.json | `b513cf7a80355efb0fa9ed9f433fdee4d50a4e495b4fb5be7c103b0c7259eecc` |
| validation.json | `a101eaf8421721d8536e05da721056a46ad596c9b0a2535e2a670110b8485b43` |

The single worker draw ran **17:23:10–18:25:49 UTC**, 62 minutes 39 seconds, and exited 0. Its complete 192 native request intervals sum to 60.561295 minutes. Candidate32 native request intervals sum to 7.288270 minutes. Request sums exclude loads and preparation; the observed draw wall includes those costs. At report assembly 2026-10-10T18:29:02.946485+00:00, elapsed time from recorded task start 17:12:29 UTC is 76.566 minutes. Handoff is still bounded by the earlier dispatch-pinned 18:42:21 deadline, with time reserved for the supervisor poll.

[Host telemetry before](runs/text-agent-s04-baseline-calibration-v2/telemetry-before.txt) and [after](runs/text-agent-s04-baseline-calibration-v2/telemetry-after.txt) retain vm_stat, swap, thermal status and background processes. Swap used was 6457.38 MiB before and 6229.19 MiB after; macOS reported no thermal/performance warning. Background Logitech, WindowServer and Codex processes were present. This was not an idle-host claim, and those observations do not identify a causal noise mechanism. CPU smoke, broad reads and validation were kept outside the timing draw; during it only bounded progress-log polls were performed.

Both [initial smoke](runs/text-agent-s04-baseline-calibration-v2/smoke-before.log) and [final smoke](runs/text-agent-s04-baseline-calibration-v2/smoke-after.log) report SMOKE PASS. The recorded collector/gate/lock supervisor PIDs were absent after completion, and [lock-after.txt](runs/text-agent-s04-baseline-calibration-v2/lock-after.txt) is empty. [Owned-process check](runs/text-agent-s04-baseline-calibration-v2/owned-processes-after.txt) contains only its header. No model service or resident model was left behind.

The trusted worker handoff checker is the final delivery check. Its output is retained in runs/text-agent-s04-baseline-calibration-v2/worker-handoff.log. The report and all runs evidence remain untracked; only the supervisor may archive them. The exact command is:

```sh
(cd /Users/haiyan-mini/Agent4Kernel/EngineTailor && /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python -m orchestrate.campaign.worker_handoff --worktree /Users/haiyan-mini/Agent4Kernel/enginetailor-text-agent-s04-baseline-calibration-v2 --slug text-agent-s04-baseline-calibration-v2)
```

The next acceptance action belongs to the supervisor, not a new worker draw. Successful independent numerical, full paired timing and corrupt-control verification would establish calibration. A failed independent result remains failed and requires manager disposition; it cannot be repaired by trimming, threshold edits, a favorable redraw or extending this task's clock.

TASK-DONE text-agent-s04-baseline-calibration-v2
