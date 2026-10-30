---
slug: r2-final-tip-r2
verdict: FAIL
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: Registered A/A 4K TTFT guard failed; only nine of ten required valid blocks; source unchanged
metric_name: suite_ttft_ms
metric_before: 25803.10745380314
metric_after: 25990.69446881555
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-control-family-alarm-is-not-hardware-diagnosis=HELD
direction_id: r2-final-tip
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: The sole registered timing draw retained nine valid blocks and failed the 4K TTFT guard despite unchanged source and passing numerical and semantic checks
direction_evidence: RESULT.md,runs/r2-final-tip-r2/bench-context/bench-context.json,runs/r2-final-tip-r2/gate-summary.json,runs/r2-final-tip-r2/semantic/receipt.json,runs/r2-final-tip-r2/prefill-decomposition.json
direction_reopen_trigger: A separately authorized measurement contract and fresh bounded budget; no redraw under this task
summary: Final-tip measurements collected; benchmark guard failed and calibration is incomplete; gate and control pass; sixteen semantic pairs identical
---

# Final integrated-tip measurement

The task ends FAIL because its registered A/A timing draw has nine valid blocks instead of ten and fails the 4K TTFT regression guard. Numerical correctness and negative control pass. The sixteen semantic answer pairs are identical. All prescribed collections and the diagnostic are complete, but the final performance anchor is not qualified. No source, tests, tracked recipes, oracle, judge, dependencies or variants changed. No source admission, delivery qualification or saturation is claimed.

## Fixed identity and bounded execution

WORKER branch `task/r2-final-tip-r2` retains dispatch HEAD `12f417ac73cf119dd906272d4d6043b48d0a9c56`. Baseline and candidate both use this exact source, variant `fusion`. Target is Qwen3-0.6B BF16 revision `c1899de289a04d12100db370d81485cdf75e47ca`, one Apple M4 with 16 GB unified memory. The registered workload is batch one, fresh request KV, real-document inputs of 1024, 4096 and 16384 tokens, and 128 greedy output tokens. MLX 0.31.2 and mlx-lm 0.31.3 are recorded in the benchmark receipt. The shared venv and stock packages remained immutable.

`.task-contract.json` was read before TASK.md. It contains no legacy warnings or unknown metric parameters. The contract requires STOP for a completed calibration unless a guard fails. The failed TTFT guard therefore requires FAIL. `TESTED_FAIL` with `VERIFIER_REJECTED` describes rejection by the registered timing judge, not a numerical correctness failure or a claim that independent supervision has already run. This supersedes the success-path `TESTED_STOP` example in TASK section 4.

The native turn performed exactly one unspent device action, the prescribed prefill decomposition, then prepared the terminal report and handoff. Earlier turns consumed the sole benchmark, numerical gate, negative control and semantic collection; none was repeated. Both Metal locks protected every model action. The user-provided model snapshot, venv, TMPDIR, PATH and SDKROOT were used. No CUDA probe or GPU selection ran.

Trusted preflight was called from this session and returned `not_configured`. There is no external evaluator best endpoint. The dispatch and campaign integration identity were reconciled, and the earlier CPU/GPU split's independent green source-admission receipt was rechecked. That receipt does not qualify this exact final tip. The current campaign and task were running before the diagnostic, with no closure marker. `decomposition-preflight.json` retains these observations. GitHub Project README retrieval through gh again failed with HTTP 403 rate limiting, so tracking checkpoints could not be updated. No credential values or environment-file contents were read or saved.

The conservative task-work limit is 10:01:13 UTC, counted from dispatch at 08:01:13 UTC. The absolute host deadline remains 2026-10-26T10:31:13Z, including supervisor handoff. No extension, inner campaign loop or background agent was used.

## Registered benchmark

Exactly one foreground TASK sandbox launcher ran the compiled command, replacing only the entry point as expressly prescribed:

```text
python -u runs/r2-final-tip-r2/bench_launcher.py run --out runs/r2-final-tip-r2/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion --primary ttft
```

The launcher digest is `3af94926a5fb39c5bb18640c5fcc4124a82a4f9cd73874e3ee93a05addf6ea4b`. The complete raw receipt digest is `2a0d1405e765773a19b32287850e8bd289c4952054be7bd3adb4eb2ee488eaa4`. The run took 3190.975 seconds and exhausted all fourteen attempts. It printed `BENCH REJECT reasons=9 valid blocks < 10; TTFT verdict not admitted`. Its zero shell exit is not acceptance. Raw samples and exclusions remain in `bench-context/bench-context.json`; `bench.log` and `bench-round.md` retain the execution and analysis.

The following are descriptive visit medians from the nine valid blocks, with eighteen visits per arm and tier. They do not replace the missing tenth block.

| Input tokens | Baseline TTFT ms | Candidate TTFT ms | Twin TTFT ms | MLX TTFT ms | Baseline TPOT ms | Candidate TPOT ms | Twin TPOT ms | MLX TPOT ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 319.849083 | 320.518979 | 319.819583 | 329.447062 | 14.857272 | 14.768413 | 14.744880 | 14.830101 |
| 4096 | 1600.882083 | 1649.133354 | 1627.941855 | 1714.315625 | 18.747629 | 18.600127 | 18.645309 | 18.747498 |
| 16384 | 14220.001416 | 14202.368333 | 14188.302396 | 14974.881375 | 33.635031 | 33.511730 | 33.654975 | 33.792432 |

The ratios below are the registered median of per-block geometric-mean arm/MLX ratios. They are not ratios of the visit medians above.

| Input tokens | Baseline TTFT/MLX | Candidate TTFT/MLX | Baseline TPOT/MLX | Candidate TPOT/MLX |
| --- | --- | --- | --- | --- |
| 1024 | 0.967664591 | 0.974920624 | 0.991603210 | 0.998454719 |
| 4096 | 0.934166243 | 0.953043447 | 0.993286693 | 0.992500719 |
| 16384 | 0.948888879 | 0.955619135 | 0.987705954 | 0.994978176 |

Suite TTFT is the unnormalized 16/4/1-weighted sum of each block's per-tier two-visit geometric means. The headline values are medians of the nine block totals, independently reconstructed from the raw visits during finalization.

| Arm | Suite TTFT median ms | Minimum block ms | Maximum block ms |
| --- | --- | --- | --- |
| baseline | 25803.107453803 | 25645.214740695 | 26182.592052832 |
| candidate | 25990.694468816 | 25695.796273218 | 26538.981082548 |
| twin | 25788.754917585 | 25670.603380309 | 26049.698240132 |
| mlx | 27160.804001882 | 26873.780041820 | 27215.601368265 |

TTFT workload gain is -0.6850603%, with p_faster 1.0 and p_slower 0.001953125. The 4K paired median gain is -1.5362699%, with p_slower 0.009765625. It fails the fixed greater-than-1% slowdown guard at Bonferroni 0.05/3. `ttft.no_cell_regression=false`. TPOT workload gain is -0.0126418%, with p_faster 0.544921875 and `no_cell_regression=true`. No source-change effect can be attributed because both source arms are identical.

Both same-process twins are usable. TTFT twin gain is +0.0682738%, p_faster 0.3671875 and p_slower 0.673828125. TPOT twin gain is +0.1289793%, p_faster 0.28515625 and p_slower 0.751953125. `tokens_ok=true`; all six baseline/candidate `tokens_match_session` entries are true. Stock MLX token digests differ at all three tiers. Token/session equality is separate from semantic and numerical checks.

Valid blocks are 2, 3, 5, 6, 7, 9, 10, 12 and 14. Void blocks 1, 4, 8, 11 and 13 all have positive swap-out counter deltas. No exclusions or samples were changed. `contended=true` because maximum observed load was 4.07373046875 against threshold 4.0. Thermal pressure was zero in stored snapshots. Maximum swap growth was 492.06 MB against the 4096 MB stop limit. Minimum free disk was 43.909943 GiB. The run did not record a resource stop. The benchmark enforces its 12 GiB per-request guard but does not retain exact peak request memory in the raw receipt.

## Numerical and semantic correctness

The registered `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion` ran once, then once with `--negative-control`. Both exited zero. The normal gate printed GATE PASS with 220/222 overall top-1 agreement, 108/109 Chinese and 112/113 English, all above the registered 98% bars. The corrupt predictions scored 0/222 and printed CONTROL PASS. Full logs are `gate.log` and `control.log`; their hashes and machine results are in `gate-summary.json`.

The gate's incidental five-repeat synchronized decode median was 16.649250331 ms/token after two warmups, with 16.167022961 to 16.884314307 ms/token observed. This 512-input-token engineering diagnostic is not the context-tier performance metric. Its peak MLX memory was 2,701,000,848 bytes. The existing optional DeepGEMM fallback warning was retained; the protected MPS reference and gate completed without environment changes.

The trusted semantic collector ran once through actual fusion `generate_tokens`, against frozen public originals at `b0dec95a782145b3df9451d3a27fd34dbf53921f`. Greedy no-think generation stops at checkpoint EOS or 160 new tokens. All sixteen pairs are identical in complete text, tokens and finish reason; every answer ended at EOS, with 211 tokens total. The identified agent reviewed every complete pair and recorded case-specific judgments in `semantic/review.json`. The trusted CPU validator printed SEMANTIC REVIEW ACCEPTED. This validates evidence binding and review coverage; independent semantic acceptance remains with the supervisor.

The current session read all full pairs and the retained review without recollecting outputs or changing the review. Original factual errors remain errors. Both Chinese Voldemort answers say `Albus Dumbledore`; both English platform answers say `The Hogwarts Express departs from the London Eye, platform 1.` These are unchanged original errors, not optimization-induced changes. `semantic/pairs.md`, `semantic/pairs.json`, `semantic/review.json` and `semantic/receipt.json` retain full evidence. The copied originals remain byte-equal to the campaign frozen originals and were never regenerated. The collection used 2,300,510,208 bytes maximum RSS and observed no swap growth.

## Prefill decomposition

Reused the unchanged main-checkout `campaigns/qwen3-m4-ctx-20261026-r2/analysis/prefill_decomposition.py` with task-root imports, redirecting only its `OUT` destination. `decomposition_launcher.py` retains the invocation and resource monitoring. Both locks protected the complete run, including one warmup and all three registered repeats per tier. The action finished in 115.893 seconds against its 600-second bound. `prefill-decomposition.json` retains every repetition and chunk. `decomposition.log`, `decomposition-execution.json` and `decomposition-summary.json` bind the execution and derived table.

The falsifiable diagnostic claim was that cache-only prefill chunks dominate and the separate final-token pass is a small share. This is a source-bound wall-time claim. No kernel-level profile or optimization lever was introduced. The start-window values below are the TASK's fixed historical comparators. They are unpaired with the new observations and do not establish a gain or regression.

| Input tokens | Start-window TTFT ms | Tip TTFT median ms | Tip TTFT range ms | Start-window tail eval ms | Tip tail eval ms | Tip tail build ms | Tail share % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 314.5 | 320.753 | 318.755 to 323.059 | 15.3 | 15.920 | 2.240 | 5.797 |
| 4096 | 1607.6 | 1595.330 | 1577.131 to 1616.117 | 27.0 | 31.600 | 1.735 | 2.007 |
| 16384 | 14000.5 | 14454.063 | 13576.357 to 14468.541 | 45.7 | 41.689 | 1.756 | 0.310 |

Tail share is the median of each repeat's final-token build-plus-evaluation time divided by that repeat's barriered diagnostic total. All normal and decomposed first tokens agree, with 16 at 1K and 4K, and 785 at 16K.

| Input tokens | Barriered total ms | Chunk build sum ms | Chunk eval sum ms | Chunk clear sum ms |
| --- | --- | --- | --- | --- |
| 1024 | 319.088 | 1.459 | 297.218 | 2.313 |
| 4096 | 1683.791 | 2.389 | 1643.204 | 4.312 |
| 16384 | 14317.335 | 9.399 | 14251.824 | 9.992 |

Each phase column is its own median over three repeats; columns need not add to the median total. Per-chunk medians are:

| Input tokens | Chunk | Rows | Build ms | Eval wait ms | Clear ms |
| --- | --- | --- | --- | --- | --- |
| 1024 | 1 | 1023 | 1.459 | 297.218 | 2.313 |
| 4096 | 1 | 4095 | 2.389 | 1643.204 | 4.312 |
| 16384 | 1 | 4096 | 1.942 | 1613.175 | 3.113 |
| 16384 | 2 | 4096 | 2.383 | 2882.777 | 2.357 |
| 16384 | 3 | 4096 | 2.501 | 4162.488 | 2.129 |
| 16384 | 4 | 4095 | 2.398 | 5546.296 | 2.380 |

The diagnostic `generate_tokens` call requests two output tokens, times the first host token and drains the generator. Its replica preallocates KV before timing, then synchronizes and clears the allocator cache after each chunk. Production TTFT includes request allocation and uses the registered 128-token workload. These different boundaries prevent equating diagnostic totals with benchmark TTFT. Chunk evaluation waits include device completion and synchronization, not pure GPU-busy time. In particular, this evidence does not separate attention, projection, CPU-stream work and GPU idle time.

Peak MLX allocation was 5,143,134,324 bytes. Maximum process RSS was 3,040,608,256 bytes. Both are below 12 GiB, with different accounting scopes. The resource monitor observed zero swap growth and final free disk 45,962,948,608 bytes. Pre-run host load was 3.11 on ten logical cores. These resource checks do not explain the earlier A/A process difference.

## Measured facts, inferred causes and unknowns

Measured facts are the nine valid timing blocks, failed 4K TTFT guard, usable twins, stable engine tokens, numerical gate and control passes, sixteen identical semantic pairs, and the diagnostic chunk/tail times. The long-context barriered evaluation waits dominate this diagnostic. The separate final-token pass is a small measured fraction, not a complete engine ceiling.

The limited inference is that this exact timing draw cannot qualify the final performance anchor. There is no causal implementation comparison because the two source arms are identical. A larger cache prefix is consistent with the longer successive 16K chunk waits, but operator attribution and a physical cause are unmeasured. No hardware instability, saturation, recoverable kernel share or source regression is inferred.

Unknowns include the cause of separate-process A/A variation and host swap-outs, pure device-time attribution, and independent supervisor acceptance. Supported 1K, 4K and 16K cases all have partial benchmark samples and complete diagnostic samples on this exact candidate; none has a fully qualified ten-block timing set. No 2K, 8K or 32K measurement was authorized. Those lengths remain excluded for the contract's declared workload or capacity reasons.

## Memory, delivery boundary and handoff

The ceiling-estimate recipe required fresh evidence on the moved integration tip instead of carrying forward an old profile or closure. The native-control recipe required retaining all failed controls and timing guards without diagnosing hardware or retrying until pass. Both applications are recorded under `runs/r2-final-tip-r2-decomposition-20261026T0927Z/recipes/decomposition.md`. No new transferable runtime mechanism or tracked recipe is warranted.

The Prove It Works principle changed the finalization step to reconstruct suite numbers from raw visits, check actual gate/control logs, verify evidence digests and frozen originals, and inspect the source diff. The benchmark checklist restricted the interpretation to descriptive timing and synchronized wall phases. Cross-model trail review remains pending independent supervision because the user forbids background agents. No self-review is presented as independent acceptance.

No worker-owned source change exists to commit. HEAD stays at the dispatch base. RESULT.md and every runs artifact remain untracked or ignored, present in place for orchestrator archival. The complete prior decision trail and failed benchmark are preserved. All one-time measurement permissions are spent. This task must not redraw the benchmark, recollect correctness data, restart the campaign or extend its deadline. Reopening would require a separate manager-authorized contract and budget, not another trial in this package. No next task is ranked or recommended.

The final handoff check is `python -m orchestrate.campaign.worker_handoff --slug r2-final-tip-r2`; its actual output is retained separately in `worker-handoff.log`. Handoff readiness is a delivery check and cannot turn the timing failure into qualification. Independent verification, archival and campaign disposition belong to the supervisor and manager. The caller-owned closure marker is untouched.

TASK-DONE r2-final-tip-r2
