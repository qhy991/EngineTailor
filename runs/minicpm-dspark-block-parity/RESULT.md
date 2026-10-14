---
slug: minicpm-dspark-block-parity
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
archive_status: storage_resolution_required
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1593.008235225378
metric_after: 3603.987496480665
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark
precision: bf16
fp8_baseline_attr:
recipe_outcomes: cross-backend-norm-rope-cast-parity=HELD;minicpm-prefill-runtime-normalizer=NOT_APPLICABLE;minicpm-packed-residual-ownership=HELD;native-fragment-reachability-gates-fuse=HELD;batch-token-independent-projections-around-causal-state=DID_NOT_HOLD
direction_id: minicpm-dspark-block-parity
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Uniform per-row projections retain genuine block verification and pass the prospectively fixed manual-support SLA; ON is slower and remains default OFF.
direction_evidence: RESULT.md,runs/minicpm-dspark-block-parity/evidence/completion-audit.json,runs/minicpm-dspark-block-parity/evidence/gate-v2.json,runs/minicpm-dspark-block-parity/semantic/review.json,runs/minicpm-dspark-block-parity/comparison-normal/comparison.json,runs/minicpm-dspark-block-parity/comparison-fixed64/comparison.json
direction_reopen_trigger: A newly registered bounded task with profiler evidence for native causal/projection geometry or compiler scheduling, an immutable quality corpus and the unchanged independent stability protocols.
summary: Qualified default-OFF official BF16 DSpark manual support;430/433 overall and ZH168/171; both complete cost studies retained/reviewed; no speedup claim.
---

# Bounded DSpark block-parity recovery

This is a strategic, manually selected support result on one MiniCPM5-2B / Apple M4 / BF16 / agent-v1 target. It does not demonstrate a stable speedup, authorize default ON, close the performance search, qualify a deployment, or claim integration has already happened. The concrete consumer is a local agent using `DSparkEngine(target_snapshot, approved_draft_snapshot).generate(...)` for this pinned prompt/chat/generation protocol. `Engine` remains the qualified no-draft default.

## Contract and source binding

I read `.task-contract.json` before TASK.md, then the repository philosophy/architecture and the required main campaign, reviewed tooling/API, archived bringup, preparation, ecosystem and recipe records. The compiled v2 contract has no legacy warnings or unknown fields. Its prospective external support SLA controls acceptance; its metric is lower equal-category geomean request latency, with five repeats over all sixteen requests. Normal EOS/max256 and fixed64 diagnostic studies are separate complete collections, with the entire suite warmed before each measured arm. No request, repeat, anomalous output or warmup was dropped or redrawn. The two independent 40-arm default-ON stability studies remain unrun and unchanged.

Dispatch base: `6247e326454e347f594ace9e0d3c2f1008d2ff4e`. Exactly two worker commits were made:

1. `3a71f760fd9501f06ba586c1eb9987647c8f6b54`: reconstruct only the exact three declared runtime blobs from rejected `a68c7955fbddab0fdb2630b00e08a5b19edb9a40`. Their diff is empty; this was an unadmitted diagnostic reconstruction, not a qualified seed.
2. `eb0cb566e10db711cddd676400a11c4a34afc91a`: the one permitted uniform projection repair. All final gate/control/semantic/cost evidence binds this exact commit. No third runtime version exists.

Only `enginetailor/models/minicpm/{engine.py,candidate.py,dspark.py}` changed relative to dispatch. Protected reference/gate/contract bytes in the worker match dispatch. No main-only helper is imported by runtime, and no trusted tooling was copied into the old seed. Source hashes, exact candidate diff, reconstruction proof, frozen/tool hashes and manager-owned semantic environment correction receipt are in `evidence/source-binding.json` and the adjacent text/diff records. New main-only gate resolution is supplied by the canonical MAIN acceptance runner, not by changing the worker's judge. Original reviewed judge/bench/semantic/DSpark-contract hashes remain exact; later manager-owned safe-path/dispatch/verification environment changes are identified in that binding record rather than falsely reported as the older reviewed launcher bytes. The manager's environment-bound event corrected the semantic selectors to baseline `candidate`, candidate `dspark-on`, and the approved draft; it changed no task, runtime, oracle, budget or lease.

Frozen original JSON SHA256: `36609a05864fa86fcb2a7d94aabfef4c41b239ea8fa282b42c3e59f1d07cf412`. Independent BF16 oracle SHA256: `8b46f1702cafb2f6bea4f66bad0be313ba40a6d9ce65165525d192c336617443`. Original immutable collector: `1a59c6a3b930472f2772a9624fb5ac30f0063cc882483bb8ab9ce0c611f76497`. Neither corpus was regenerated. Full semantic pairs, originals, request/settings/suite records, candidate outputs, review and trusted receipt remain in `semantic/`.

## Memory, evidence and falsifiable hypotheses

I used the repository `skills/enginetailor-profiling/SKILL.md`; this target is native Metal, so CUDA vendor probing, Qwen profiling modules, nsys and ncu were inapplicable. Existing profile evidence nominated the actual rejected ON verify wall share 50.310075%, draft 14.680764%, prefill 34.954355%. Historical bringup normal-EOS cost was 1566.046177 -> 1189.796791 ms; fixed64 was 3944.897371 -> 4276.449137 ms. Preparation dispatch baseline was 1668.582429409 ms. These are immutable historical context, not new same-session gains, physical kernel-busy shares or recoverable-speed ceilings. The final measured wall accounting is in `evidence/measurement-summary.json`.

The two hypotheses were: (a) a tapped normalization/prefill boundary causes the rejected block quality loss; (b) if identical normalization output feeds numerically different wider BF16 GEMMs, preserving the qualified M1 projection geometry uniformly can recover the registered quality floor while retaining genuine multirow causal verification. All16 frozen reference trajectories were tested first with actual OFF/T1 (`capture_hidden_taps=false`), tapped T1, and tapped block8 with proper short tails. The first diagnostic collection had an EOS-tail slicing error after its complete OFF/T1 collections; its failed log is retained. A separately labeled corrected block collection uses only non-EOS reference inputs and retains the short tail. This evidence-script correction did not create a runtime candidate or change the scorer.

OFF/T1 and tapped T1 both produced 430/433, EN262/262 and ZH168/171, with identical predictions and all16 sets of84 prefill cache-array hashes (42 K/V pairs per request). OFF has no returned taps, so this equality does not claim an OFF/tapped tap-output comparison. Reconstructed tapped block produced429/433, EN262/262 and ZH167/171, reproducing the archived failure. Its new mismatches were code-zh-review17 and retrieve-zh-exception19; it recovered code-zh-fix14; retrieve-zh-exception22 and history-zh-plan27 were shared. Full relevant prefill/state/logit/tap arrays at both named sites and English/Chinese controls were retained in the NPZ records.

Exploratory graph cuts at those sites and controls found the first differing root at layer0 Q projection, with identical input norm. Feeding identical normalized input to M1 versus wider Q GEMMs reproduced differences: code-zh-review's natural three-row tail had1 changed element, max5.960464477539063e-08; retrieve-zh-exception full8 had6, max1.52587890625e-05; tool-en-read full8 had7, max0.001953125; tool-zh-search full8 had6, max0.001953125. Original versus per-row norm and original versus ordered inverse-count normalization with an actual array argument were equal on these same inputs. Changing that array factor affected every output element, establishing real source consumption, but not a reason to change normalization. Hypothesis (a) was not supported on these probes. The supplementary explicitly unjudged full8 control pads the one short reference tail only for causal shape diagnosis, never for scoring.

The earlier site margins were close: code-zh-review17 expected token5735 vs242 was24.625 vs24.5 in OFF/T1, reversed in block; retrieve-zh-exception19 was tied979/26493 at18.375 in OFF/T1, while block raised26493 to18.5. All tensor differences, positions, causal `key<=offset+row` masks, shapes and dtype/cast conventions remain in `localization*.json` and `cut-body*.txt`. Normalization still uses FP32 variance followed by casting the normalized value before BF16 weight multiplication; packed TG256 residual arithmetic is unchanged. Added diagnostic graph roots can affect fusion. Although cut/uncut logits matched on sampled controls, these cuts are exploratory; neither they nor the broad projection intervention establish a universal one-operation cause of every final logit flip. Production acceptance uses the complete uncut candidate.

The supplementary full8 diagnostic completed after the production studies, using the exact reconstruction3a71 body AST with the final eb0cb runtime owner/unchanged T1 prefix path. For code-zh-review at offset93, it keeps the three real reference rows and adds five explicitly unjudged fixed suffix rows from the same frozen request. First-root and same-input Q differences are9 elements/max0.00048828125; both norm comparisons remain exact. The other three full8 probes reproduce6/max1.52587890625e-05 at retrieval offset2048,7/max0.001953125 at English-control offset338 and6/max0.001953125 at Chinese-control offset342. Cut versus uncut old-body logits are equal on all four. This late supplemental geometry probe never contributes padded tokens to a gate score or substitutes for the earlier frozen-trajectory controls and final complete uncut gate.

## Uniform repair and recipe dispositions

`project_rows` uses independent M1 projections for every row of tapped multirow calls, uniformly across all layers and Q/K/V, attention output, MLP gate/up/down and final head. It has no suite, token, answer or judged-position condition. OFF and T1 retain their direct arithmetic. Attention still operates on the complete multirow causal Q/K/V block, updates the full KV state, and returns all logits and post-layer taps. This is not serial whole-forward emulation. Real seven proposals and eight-row target verification remain observable.

Actual compiler counters are consistent across all five arms per mode/study: cold step traces/hits are0; whole-suite warmup creates4 step traces and measured execution leaves that count at4. Normal-EOS ON step hits142 ->284 from warmup to measured; fixed64 ON494 ->988, with empty step fallback counters in both. OFF hits415 ->830 for normal and1006 ->2012 for fixed64, retaining the qualified growth/state fallback counter4 across the two suites. Decoder-block hits remain0; the selected complete target computation uses the full-step callable, including real multirow verification on ON. Prefill/head hits16 ->32 confirm both whole suites. Cold/local norm/rotation, block fallback and all arm counters are retained verbatim. The higher measured ON cost persists after warmup rather than being explained by measured retraces; these counters do not certify full replay/capture saturation or physical kernel-busy headroom.

The implementation reuses the audited upstream native DSpark algorithm and public MLX/MLX-LM Linear, RMSNorm, RoPE, SiLU, SDPA and KVCache boundaries. It preserves upstream MIT copyright/license/NOTICE attribution and strict local official BF16 loading: draft revision114a20fdbf53220712c7fbdd7dccddbf1dedebb4,647558522 bytes, weight SHAae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97, config SHAbfbcab77ce2b466928deeb23109e7ff7738639c499d45f2c15941743b475d14b,62BF16 tensors and323776001 parameters. No wholesale package import, install, quantization, lookup/ngram or dummy proposer was added. Five Qwen3 draft layers consume actual post-layer target taps[1,10,20,30,39] with shared embedding/head and trained seven-slot/Markov correction.

Each consulted recipe changed the decision:

- `cross-backend-norm-rope-cast-parity=HELD`: retain MiniCPM's cast-before-weight semantics; do not transplant Qwen normalization ordering.
- `minicpm-prefill-runtime-normalizer=NOT_APPLICABLE`: same-input norm is equal at the first sampled divergence, so its previously rejected normalization intervention was skipped. The actual-array challenge proves consumption only.
- `minicpm-packed-residual-ownership=HELD`: retain the qualified OFF single-row arithmetic/ownership, then freshly qualify the tapped full-block owner, actual cache/tap contents and rollback.
- `native-fragment-reachability-gates-fuse=HELD`: prove genuine backbone/proposals/target rows and compiler participation, rather than infer execution from flags or a CUDA-specific ceiling.
- `batch-token-independent-projections-around-causal-state=DID_NOT_HOLD`: wider BF16 GEMM numerical fidelity was insufficient on identical inputs here. The bounded repair separates rowwise projection arithmetic from still-batched causal state; this does not transfer a CUDA batched-GEMM speedup claim to Metal.

No new transferable recipe is manufactured: the intervention passes this registered support floor but moves mismatch sites, does not isolate every ultimate logit mechanism, and is costly. Existing DSpark/engine/full-step/block variants retain VERDICT documentation and selection/rollback reasons; the rowwise repair records its support-only verdict. Further source changes require a newly registered bounded task.

## Exact candidate numerical, state and semantic results

Canonical MAIN acceptance runner under the single common Metal lock resolved the unchanged `enginetailor.models.minicpm.gate_dspark` authority against this worker runtime. `gate-v2` printed GATE PASS. Tapped T1 and real block both score430/433 (99.307159%), EN262/262 (100%), ZH168/171 (98.245614%); block moved from429 to430 and ZH167 to168. The final block mismatches are code-zh-review17, retrieve-zh-table2 and history-zh-plan27. retrieve-zh-exception19/22 recover, code-zh-fix14 remains recovered, but retrieve-zh-table2 is new. This is threshold-qualified parity, not bit identity or complete repair of the old named sites.

The separate corrupt-output control printed CONTROL PASS and scored0/433 in both T1 and block; the unchanged judge rejects it. All22 registered real-model edges passed: rejection0/partial3/full7, replacement EOS at0/3, bonus EOS after full acceptance, budgets1..9, model-derived EOS at slots0/1/3/7, fresh reversed/repeated requests, valid4096-span and overflow rejection. The gate observes142 actual proposal/backbone/eight-row target verify calls and293 accepted proposals on16 real generations. All42 target and5 draft KV prefixes and actual pending/consumed hidden-tap contents are materialized and compared across trim/accept/tail boundaries. Offset equals prompt+emitted-1; rejected/unpublished suffixes remain uncommitted. Peak8,691,494,118 bytes is below16GiB. Instrumented gate timing is not claimed as benchmark performance. Supplemental final OFF evidence checks `capture_hidden_taps=false` against the same immutable oracle; it does not replace the registered gate.

That final-source actual OFF supplemental check printed OFF PRESERVATION PASS:430/433, EN262/262 and ZH168/171. The registered gate's field named off_teacher_forced is tapped T1, so this additional untapped collection makes the preservation scope explicit rather than treating the two paths as interchangeable.

Fresh ON semantic collection and check-review bind the final commit and print SEMANTIC COLLECTION COMPLETED / SEMANTIC REVIEW ACCEPTED. I read all16 complete pairs/messages/tools/rubrics, identified myself in review.json and accepted12 identical and4 nonregressing changed pairs:

- code-zh-fix: “This returns a new sorted list” -> “This function returns a new sorted list”; the valid `return sorted(items)` still does not mutate its input.
- code-zh-review: `x = None` -> `x = 0`;0 is a valid distinguishing example for `is None` versus falsiness. The original false “equivalent” claim persists. The schema's `equivalent` status denotes passing nonregression here, not literal equivalence.
- retrieve-zh-exception: “目前由于该异常未解除，无法进行文档分区的重建。” -> “目前无法进行任何重建操作，直到该异常解除。” Both retain Mira, restored snapshot, checksum validation and no rebuild while the exception remains open. “Any rebuild” is interpreted within this local-index log's expressly prohibited rebuild operation, not as an unrelated global ban.
- retrieve-zh-table: `["B", "C"]` -> `["B=检查缓存，负责人陈","C=修复路径，负责人周"]`; accurate task descriptions and requested owners repair an original omission, while completed A/D remain excluded.

Full excerpts and case-specific reasoning are in `semantic/review.json`; no uncertain or regressed pair is marked passing. Existing original model defects remain distinguished from optimization regressions: dry_run=false despite preview, false None/falsiness equivalence, inaccurate “mutable None” explanation, missing paths/constraints, and the stale docs-directory correction. These are regression references, not factual gold. Agent semantic judgment and the independent numerical scorer remain separate.

## Raw tensor retention and archive storage issue

The twelve complete diagnostic NPZs total797,962,903 bytes, exceeding archive.sh's default128MiB aggregate and50MiB per-file limits. I stored these full cache/tap/logit arrays under runs before checking the archive capacity. To preserve provenance without moving, deleting or replacing any measurement, I created byte-verified content-addressed copies at `/Users/haiyan-mini/.cache/enginetailor/external-evidence/minicpm-dspark-block-parity/`. The compact `evidence/external-tensors.manifest.json` and `external-tensors.binding.json` record every original/external path, URI/content key, SHA256, size, producer and reproduction method; the trusted external-evidence validator passes with actual byte verification. Every original runs NPZ remains present and unchanged as explicitly required by the user's artifact boundary.

The current supervisor archive still counts those original files, so this storage issue remains for the manager/supervisor to resolve through its controlled archive authority. I have not raised archive caps, modified main/tooling, erased measurements or claimed a successful archive/merge. Eligible support source must not enter main without the required immutable archive. This is an evidence-storage limitation rather than a relaxed quality/support gate. The CPU-only external copying/hashing occurred during the fixed64 collection; all resulting samples are retained without redraw, and no clean-card stability or gain claim is made.

## Environment, artifacts and completion boundary

The target is exactly openbmb/MiniCPM5-2B revisionf97400052a43d642bbc6e9975e2397e3ae6a6b52, Apple M4/16GiB, BF16, batch1, context4096/output256, sixteen bilingual requests in four equal-weight categories, native chat template and greedy non-thinking fresh KV. Pinned venv `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`, MLX0.31.2/MLX-LM0.31.3, pinned target/draft paths, SDKROOT and TMPDIR are recorded in process receipts. All actual model/device/API commands use exactly one `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`; the semantic collector owns its lock, gate/bench and supplemental device jobs use MAIN lock_run once. CPU smoke/audits use no device lock. No model stays resident during queue waits. CUDA_VISIBLE_DEVICES remains dispatch-owned0 and matches `.gpu-lease`; it is not used to select a different accelerator. No environment/package/site-packages modification or CUDA probe occurred.

Hardware inventory confirms Apple M4/applegpu_g16g, ten GPU cores,17179869184 physical bytes and macOS27.0/build26A428. Its zero allocator counters come from a fresh hardware-inventory process before the supplemental OFF collection, not a global physical-GPU-idle measurement. All model-job terminal states and explicit close paths are separately recorded.

Smoke passed before runtime edits, after each of the two versions and at final handoff. The trusted guard passed before acceptance. Environment package/path/RECORD inventory and source/frozen hash checks are retained; review occurrence maps and CPU completion audit prove record coverage/binding, not the truth of semantic judgment. Root RESULT.md and every runs artifact remain untracked/ignored; only the three worker runtime files are committed. Deadline2026-10-06T09:46:16Z includes queues and handoff; collection processes are bounded to09:31:16Z to reserve report time. Exact invocation/process logs include failures and terminal states. Supervisor verification/integration, deployment projection and hardware qualification are independent subsequent authorities; this report never substitutes for them.


## Complete measured costs and output coverage

The header `regressions: none` describes the qualified OFF path and the registered quality/state/resource/support guardrails. Manual ON has the explicit latency increases below; this external support SLA permits measured cost and does not assert performance parity. `TESTED_WIN/MEASURED_WIN` is the direction schema for the prospective support-SLA ENABLE, not a latency win. Integration is eligible for independent supervisor verification, not self-reported as merged.

| Study | OFF request ms | ON request ms | ON/OFF | OFF TTFT ms | ON TTFT ms | OFF TPOT ms | ON TPOT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normal EOS/max256 | 1593.008235 | 3603.987496 | 2.262378 | 293.847949 | 298.676146 | 55.175289 | 141.253039 |
| Fixed64 diagnostic | 3976.495635 | 13084.131726 | 3.290367 | 295.595365 | 299.711675 | 55.575477 | 198.634704 |

Request values are the trusted metric over five per-case medians and four equally weighted categories. TTFT/TPOT columns use the same descriptive aggregation. Preparation is separately charged/reported, not folded into the steady request metric. No confidence/stability/default-ON conclusion is drawn from these ten arms.

Normal EOS:80 measured+80 warmup per mode,320 retained/reviewed occurrences. Measured token totals OFF2165/ON2220; ON710 proposal/710 verify calls,1465 accepted proposals,0 speculative fallback calls. ON measured wall shares prefill12.392627%, draft5.477446%, verify82.099505%, emit0.010554%. Allocator lifecycle upper bounds OFF6,631,591,038/ON6,631,591,038 bytes. Model preparation ms OFF[460.225, 1571.499, 1595.491, 1660.023, 1562.433], ON[2018.979, 2080.635, 2003.455, 2026.235, 1981.339]. Complete compiler cold/warm/measured counts, per-case medians, phase milliseconds and residual wall cost are retained in measurement-summary.json and the full arm records.

Fixed64:80 measured+80 warmup per mode,320 retained/reviewed occurrences. Measured token totals OFF5120/ON5120; ON2470 proposal/2470 verify calls,2690 accepted proposals,0 speculative fallback calls. ON measured wall shares prefill4.163645%, draft5.730897%, verify90.079919%, emit0.011490%. Allocator lifecycle upper bounds OFF6,631,591,038/ON6,631,591,038 bytes. Model preparation ms OFF[532.325, 1676.275, 1600.782, 1583.818, 1644.942], ON[2178.504, 2229.16, 2094.294, 2094.921, 2126.896]. Complete compiler cold/warm/measured counts, per-case medians, phase milliseconds and residual wall cost are retained in measurement-summary.json and the full arm records.

Normal-EOS review read all32 complete output groups, each with ten token/text/finish-identical copies. All160 OFF copies match the frozen original and all160 ON copies match the fresh source-bound semantic collection; all terminate at EOS with no replacement character. The four changes are exactly the ones reviewed above. Full fixed64 output groups and each measured/warmup occurrence are in comparison-fixed64/output-groups.json and review.json; all320 contain exactly64 tokens and finish by length. The diagnostic review retains full post-EOS markers, restarts, extra text and truncation, including mode differences; those continued outputs are not represented as semantically equivalent normal answers.

- code-en-fix: The complete function and original inaccurate mutable-None explanation through EOS match the reviewed normal answer. OFF then restarts a user turn with Okay, I need to fix; ON instead emits a keystrokes marker and truncated closing tag. These tails are different, malformed post-EOS continuations, not equivalent consumer answers.
- code-en-test: Both preserve all three clamp assertions through normal EOS. OFF continues with gai and a gpt_fuser label plus end markers; ON repeats gpt_fast labels. The full64 outputs differ and expose irrelevant post-EOS text; no normal assertion changed.
- code-zh-fix: Each prefix matches its reviewed normal sorted_copy answer; ON adds function in the explanation. Post-EOS assistant/closing/end-marker repetitions have different patterns. Both full64 continuations are malformed diagnostic text and are not claimed equivalent.
- code-zh-review: Normal prefixes retain the original false equivalence statement while ON improves None to0 as the counterexample. OFF then repeats the answer and begins a truncated user review request; ON generates an unrelated complete filter_even function with typing import. The added code is explicitly retained as a different post-EOS continuation, not attributed to normal semantic acceptance.
- history-en-correction: All64 tokens/text are identical across modes: the reviewed guides/cache.md answer ends at its first EOS, followed by repeated EOS/closing markers. These extra markers are diagnostic continuation artifacts, not additional path instructions.
- history-en-plan: Both full64 outputs are identical: the reviewed three-step plan/destination precedes EOS, followed by an assistant code_executor XML/CDATA opener with import os/from path cut off at64. The secondary call is incomplete and is not executed or treated as a normal answer.
- history-zh-correction: All64 output is identical: the original stale docs/cache.md answer is followed by repeated closing/EOS markers. The original directory-correction error remains; no new normal change is introduced.
- history-zh-plan: Both full64 outputs are identical: the reviewed three-step plan ends at EOS, followed by Chinese task/format commentary truncated after the prior reply mention. This is a post-EOS restart, not a fourth delivered plan step or a quality repair.
- retrieve-en-exception: Both full64 outputs are identical. Complete R19A/Mira/30days/checksum JSON appears before natural EOS; the remainder is repeated closing/EOS markers. No field changes or new claims precede EOS.
- retrieve-en-summary: Both full64 outputs are identical. The reviewed three summary bullets precede EOS; commandline labels/end markers repeat afterward. Those labels are retained as irrelevant diagnostic continuation text.
- retrieve-zh-exception: Prefixes match each mode's reviewed normal Mira/restoration/checksum/no-rebuild answer; ON restates the prohibition within the same local-index context. Each then repeats its own answer after an end/think marker and is truncated at64, with different terminal fragments. The full64 repetitions are not claimed equivalent normal answers.
- retrieve-zh-table: OFF retains the original B/C-only array and later restarts meta commentary about extracting tasks/owners, truncated at64. ON retains the corrected B/C task-owner array and then starts a second nested JSON/object representation truncated during C. Both suffixes violate the only-one-array consumer format after EOS; the normal ON array remains complete and reviewed.
- tool-en-read: Both full64 outputs are identical. The exact reviewed read_file call is complete before EOS; afterward end/think markers and a second same-path call appear. The duplicate is not executed and not part of the normal single-call answer.
- tool-en-route: Both normal prefixes are the exact reminder JSON with Asia/Shanghai/hour9. OFF suffix contains html/user/angle-bracket fragments and EOS repetition; ON echoes local-assistant formatting instructions after html, then end markers. These full64 tails differ and are unrelated post-EOS artifacts; no instructions from generated data are followed.
- tool-zh-json: Both full64 outputs are identical. The original organize/downloads/dry_run=false JSON is complete before EOS and keeps its preexisting preview error; the suffix consists of closing/EOS markers. No hidden repair or newly introduced normal change is claimed.
- tool-zh-search: Both full64 outputs are identical. The exact /workspace/reports search call ends at normal EOS; a later duplicate broadens to /workspace, followed by a third call truncated in a parameter. These extra wrong/incomplete actions are after EOS in both modes, are not executed, and are explicitly retained as diagnostic artifacts.

The measured fixed64 costs never substitute for complete normal answers or reward early stopping. Every warmup and measured output, timing, finish reason, token array, output hash and compiler/lifecycle observation remains intact in the trusted comparison JSONs.


## Evidence hashes, exact invocations and handoff

- `evidence/gate-v2.json` SHA256 `333c14a651d80421ad0d1ff602eee27c999c2eb9bf4fb769febb25e4d65835a9`
- `evidence/control-v2.json` SHA256 `f3fc2b80f136247a4d57edaa805302083e6f6870cfc3cde071495c88f1117adb`
- `evidence/off-preservation-v2.json` SHA256 `a60991d44aed5558bdb8505271c14efb629be7f27047139dd25e7419077a96f1`
- `semantic/pairs.json` SHA256 `17eb68b7721859e82e3ae68b4081be1bbe9051dff394fa7e3c354e084f421d26`
- `semantic/review.json` SHA256 `ba8b994262be6400b20c76e0f60b6ef737c18e9611002e79f1193291f35b1a39`
- `semantic/candidate.json` SHA256 `45ecbfb5460d221152f47ee3371d59f9f4c119ecc6d087af802ba38faf93dda3`
- `semantic/receipt.json` SHA256 `eab51093728aa580b326eafcc2a81fb9191625196a561f9a3b694856da96fe87`
- `comparison-normal/comparison.json` SHA256 `0b961971e18436f432815d212981b82f7c409ed3bbc013fc95383b2d8a7ef5f6`
- `comparison-normal/review.json` SHA256 `235db1a29976323e02ea0ef64da70f3f803362d6f4eb1506beca154d377aca9c`
- `comparison-fixed64/comparison.json` SHA256 `28605dd342cd5645cc879c7e9aca29f82b5acc82fa828b77a4e571af3b96e7d4`
- `comparison-fixed64/review.json` SHA256 `6b956e9e6758e7f72ac2445836c8c21bdd15e14cc3873bd1a48ab0da817ee3a9`
- `evidence/source-binding.json` SHA256 `d9b27c225d27b96942a8656acccf135695b65891427919404ff2776f6b95d71e`
- `evidence/measurement-summary.json` SHA256 `f78d1eadaa358b9185fca20092d659be064699e7c519b16dd8517828f6364a66`
- `evidence/completion-audit.json` SHA256 `9933168136929907ced7497df971fd7d75ac436d00ff286740973a6edc14a5d5`
- `evidence/environment-before.json` SHA256 `09fbfbff5f8f5ec0db371b853aad13cb69f777e681d9bbe06caf3354358c561c`
- `evidence/environment-after.json` SHA256 `09fbfbff5f8f5ec0db371b853aad13cb69f777e681d9bbe06caf3354358c561c`
- `evidence/hardware.json` SHA256 `f7ceae0a7a89e20da9eb8cebf8232225ea2c754bb07d785a0e96778be2bffa6e`
- `evidence/external-tensors.manifest.json` SHA256 `1a9eea402892175c73c61e81fb1a5c7fef663159be81ffb09a219a0b19ddd856`
- `evidence/external-tensors.binding.json` SHA256 `01b415c39740db61076e45e00030b79226936cba047c05ff51aa7b11b419656c`

Every `evidence/*.process.json` records the exact argv, source commit, environment, queue-inclusive elapsed time, deadline bound and terminal status. The canonical registered gate/control argv passes through MAIN acceptance_runner; both benchmark argv are exactly TASK’s trusted script/runtime/repeats command, with `--fixed64` and a separate output directory only for that study. Semantic invokes MAIN’s trusted adapter with explicit baseline6247/candidate dspark-on and `--check-review`; it owns the common lock. Handoff uses the registered MAIN orchestration module through PYTHONSAFEPATH/PYTHONPATH, because the old seed does not contain the newly registered judge/tooling. No worker judge was installed.

Completion evidence audit PASS at2026-10-06T09:12:25.815038+00:00, exact commiteb0cb566e10db711cddd676400a11c4a34afc91a. Source collection and review finish within the fixed dispatch deadline; canonical handoff receipt and subsequent supervisor observation are retained separately. The worker source is already committed; RESULT.md and runs/** are intentionally uncommitted.

TASK-DONE minicpm-dspark-block-parity
