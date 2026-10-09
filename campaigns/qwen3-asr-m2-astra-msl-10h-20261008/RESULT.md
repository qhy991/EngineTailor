# Ten-hour Qwen3-ASR M2 MSL campaign result

Campaign state: running; all 17 tasks are archived, awaiting the fixed wall-budget transition.

Accepted source remains stock **b46ed5c2417d43ca1151633130472dcd703d4765**. Zero WINs, zero ENABLEs, zero source promotions and no admitted speedup. The deadline is2026-10-08T11:45:46Z. Optimization coverage is incomplete, not saturated. No remote publication or public ASR hardware-qualified deployment was performed.

## Final exact-source quality

The canonical supervisor independently verified final qualification ALL GREEN at11:38:11Z and archived it at11:38:15Z. See ../../runs/asr-m2-10h-final-qualification/RESULT.md and its retained evidence. The selected implementation is stock BF16 MLX; no archived authored-MSL prototype is enabled by default.

Teacher-forced agreement is134/135=99.259259%, Chinese27/27 and English107/108. The corrupt control produces0/135 matches and is rejected. All six complete frozen-original/candidate texts, raw texts, token sequences and EOS results are identical. Smoke and source guard passed. The original five-repeat benchmark retained30measured rows; its3734.362681943ms equal-language geometric mean is an unpaired current context,not before/after evidence or a gain. Peak MLX allocation4307249672bytes.

Schedule compliance is separate: final qualification missed its20minute model-work and25minute handoff milestones. RESULT was written11:31:48.321762Z,4.322seconds beyond its30minute task cutoff. Independent quality verification does not erase that violation. The QK trial also missed its35minute device milestone by2m46s while finishing within its45minute outer cap.

## Source trials and comparisons

| Trial | Preserved source/evidence | Disposition |
|---|---|---|
| M1 gate/up fusion | 649e8f57522d62bbca7adfb69a7386aad815c14b;18real states,720local samples;9/18lower medians | Independent quality PASS;STOP,archive-only |
| Complete audio encoder compile | 4b8db51f31071e4b508559b91cd63fd538673447;six exact BF16 outputs;240local samples;5/6lower medians,funasr+11.709% | Independent quality PASS;STOP,archive-only |
| Complete text prefill compile | 0b3d2641c5ddf71ae795f6b6acfea7bba3503a01;full56KV state;240local samples,mixed3/6lower medians | Independent quality PASS;STOP,archive-only |
| Authored TG32 QK RMSNorm/RoPE | 8045e5e54deb02986121fb705dc7173b184920dd;27real states,648local samples,exact local state,mixed17/27lower medians | Independent quality PASS;STOP,archive-only;milestone violation retained |
| Authored TG256/eight-SIMD decode attention | 0781f2cfc6e671465816460299ff82e4ac43da9d;retained810warmup/measured local rows and worker quality/execution artifacts | Timed out without RESULT/handoff;manager recovered FAIL archive;no independent verification |
| First stock/full-step comparison | 58175a53853c5f3929ac6ad4fa086b34f546c374;12/40arms | Incomplete and timed out;FAIL archive;never resumed |
| Shared-weight A/A preparation | unchanged stock;BF16 DLPack export failed before parameter proof;0/40arms | Independent stock quality PASS;preparation STOP;calibration unevaluated |
| Corrected shared-weight source pair | 21982ce5f176f9e026f5ef618a0024a0b1a75d39;707shared parameters,12output prechecks;29/40arms plusonepartial,180warmup+176measured rows | Incomplete and timed out without report/handoff;FAIL archive;no valid comparative statistic |

Four new source refinements received independent full-quality verification. The attention implementation and both source comparisons retain worker artifacts without an independent completed acceptance. Eight other launches did not start scientific work. All17terminal tasks were archived through the canonical path and their owned task worktrees/refs were safely cleaned. Exact task reports,contracts,diffs and evidence are under runs/<slug>/;the final audit binds their hashes and archive commits.

Actual authored MSL was exercised in the candidate forward paths. Prior local/block/full-step proofs were reused by source identity rather than relabeled as new accepted optimizations. Every new candidate stayed default-off/archive-only. Graph capability and quality do not establish beneficial performance.

## Unresolved work and failure diagnosis

Five registered directions remain unresolved: attention completion/qualification,constant preparation,host scheduling,shared-weight A/A calibration,and the incomplete shared-weight source comparison. All101snapshotted recipes are classified,but five relevant recipes remain tied to unresolved directions. Whole-step/local/block graph performance,state/fusion/prefill/backend adoption and calibration remain incomplete. Neither a flat point estimate nor missing measurement closes a mechanism.

The final source-pair collector spent1768.772428s and retained1687.769037s of completed request rows. Its29complete-arm envelopes consumed1665.944788s versus1662.612718s of request work. The geometric headline was an inadequate wall-budget estimator:bootstrap480requests×2627.937976ms projects1261.410228s,whereas its actual arithmetic mean projects1749.994096s before setup,quality and reporting. These are budget diagnostics,not a partial-draw speed estimate or proof of host-drift causality. See manager-evidence/source-pair-budget-diagnosis.json. Future work needs a separately registered viable budget/apparatus,not resumption or redraw of these fixed sets.

CLI readiness was intermittently unreliable. All failed launches remain distinct from source failures. Direct current-client account/online probes and isolated no-task terminals supported bounded retries;no single environmental cause was proved. The campaign-local launcher clears stale inherited client metadata while retaining required Astra/xhigh/fast0 and canonical Goal dispatch. No credential,package,system-power/memory setting or unrelated application was changed.

Frozen model revision,originalBF16,M2/16GiB,MLX0.31.2,six real clips,greedymax256,EOS,official trajectories,original transcripts and the global Metal lock were preserved. No accepted performance anchor or SGLang superiority claim exists. Public ASR delivery remains separately unsupported until a reviewed real-audio interface/spec and exact public-entry hardware receipt exist.

TERMINAL-AUDIT.json is authoritative only after the canonical terminal event and successful audit. It proves management custody and final exact-source quality,not full schedule compliance,scientific saturation or optimization success.
