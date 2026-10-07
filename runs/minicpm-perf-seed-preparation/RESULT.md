---
slug: minicpm-perf-seed-preparation
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1611.437151309389
metric_after: 1112.1106215310022
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-perf-seed-preparation
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete unchanged-source seed preparation; native ON has lower aggregate cost but Chinese retrieval ratios 1.223032 and 1.280873, so no source gain or default-ON admission.
direction_evidence: RESULT.md,runs/minicpm-perf-seed-preparation/comparison-normal/comparison.json,runs/minicpm-perf-seed-preparation/complete-output-review.json,runs/minicpm-perf-seed-preparation/profile-off.json,runs/minicpm-perf-seed-preparation/profile-on.json
direction_reopen_trigger: Controller-reviewed own-corpus numerical/admission authority and a new measured consumer with a prospectively fixed complete independent source-pair protocol.
summary: Read-only seed preparation complete; frozen OFF/MPS/ON evidence, supplementary quality/control, all320 normal-EOS reviews and selected OFF/ON attribution retained; default OFF and source unchanged.
---

This is successful archive-only preparation at immutable dispatch HEAD
`df22b0b8cf10bd820643a0b5325a33b53b99b32b`. No runtime, oracle, judge,
benchmark, dependency, recipe, fixture, template or generation source changed;
there are zero worker source candidates and zero commits. Front-matter
before/after numbers describe **OFF and manual ON at the same source**, not an
optimization gain. Default OFF, public rollback and qualified manual support
remain as dispatched. There is no source promotion, default-ON, competitive
parity or final-qualification claim.

The fixed target is openbmb/MiniCPM5-2B revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, Apple M4/16GiB, BF16,
fresh batch-one KV, sixteen bilingual agent-v1 requests in four equally weighted
categories, checkpoint-native greedy non-thinking chat, context<=4096 and
natural EOS/output<=256. Dispatch is 2026-10-07T04:08:37Z; hard worker deadline
is **2026-10-07T05:23:37Z** (13:23:37 Asia/Shanghai), unchanged. The collector
reserved the last ten minutes and included all common-lock waiting in its clock.

The exact registered command was
`python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/minicpm/bench_dspark.py --runtime-worktree . --repeats=5 --output runs/minicpm-perf-seed-preparation/comparison-normal`.
Its first launch failed **before model loading, output-directory creation or
sampling**, because the direct script directory's `profile.py` shadowed Python's
standard-library `profile`. Required imports exist in the pinned environment.
CPU import/help checks confirmed the standard interpreter's process-local
`PYTHONSAFEPATH=1` resolves the collision. The successful retry kept the exact
registered argv, complete acceptance set and deadline; it changed no package or
source bytes and collected one complete measurement draw. The failed attempt
and recovery remain in `comparison-normal.log`,
`comparison-normal-recovery.log`, `benchmark-launch-recovery.json` and
`jobs.jsonl`. There are no legacy-contract warnings or unknown metric fields.

All model commands used exactly one common
`/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock` scope. Trusted
semantic collection owns its lock; other model processes use the trusted
`orchestrate/lock_run.py` once. Jobs close engines and exit before the next job;
no worker model service remains resident. CUDA/vendor probes, package changes,
downloads, remote hardware, peer benchmarks, fixed64 studies and rejected
source-candidate reruns were not performed. Local job PIDs, commands, terminal
states and swap observations are retained in `jobs.jsonl` and
`collection-context.json`; this Metal target has no GPU-broker job id.

Own OFF originals were frozen first, using explicit candidate/OFF at the full
dispatch SHA and trusted MAIN semantic tooling. All16 complete answers, tokens,
finishes, inputs, request, receipt and standard-answer text are retained in
`original-output/`, byte-identical to the new campaign's MAIN corpus. The
independent unchanged BF16 PyTorch/MPS reference then captured all16 cases/433
tokens in `reference/oracle.json`, with its receipt and byte-identical MAIN copy;
`oracle-validation.json` validates the complete source/input/checkpoint binding.
These trajectories are distinct from the OFF semantic regression originals.
`seed-on.json` records all16 actual ON outputs/444 tokens from
`DSparkEngine(block_size=7, lookup=False)`, fresh request state, natural stops,
timing/state/compiler counters and full provenance. `seed-review.json` retains
all complete original/ON pairs with reviewer identity and individual reasons.
No completed corpus was regenerated, replaced or overwritten.

The registered historical candidate gate prints **GATE PASS**, 430/433 overall
(99.307159%), English262/262 and Chinese168/171 (98.245614%), with its built-in
damaged-output negative control rejected. The separate registered corrupt
process prints **CONTROL PASS**, with actual corrupted agreement0/433. See
`gate.log`, `control.log` and the extracted `*-measurement.json` files. This
gate binds the historical `622b5c...` oracle and is **supplementary**, not
numerical qualification against this campaign's newly frozen MPS corpus. The
manager owns that reviewed authority adaptation. Canonical candidate/OFF
collection in `semantic/` uses the new full-SHA originals; all16 complete pairs
are exactly identical and individually reviewed. Trusted `--check-review`
prints **SEMANTIC REVIEW ACCEPTED** in `semantic-check.log`.

Every complete unique benchmark answer was read with its full input/rubric.
`complete-output-review.json` binds all **320 occurrences** (160 measured,
160 warmup) to **20 distinct case/content groups**, complete raw tokens/text/
finishes, full original pairs, individual meaning assessments and content hashes.
All 80 OFF and 80 ON measured occurrences retain five measurements
per case; each of ten arms also retains its complete16-case warmup. The review
is the named Codex agent's judgment; content hashes establish provenance, not
independent semantic truth. Known original errors remain visible, including
preview `dry_run:false`, the false Chinese equivalence claim, missing owners,
and incorrect or incomplete conversation paths/plans. Generated XML remains
text and was never executed as a tool call.

Four ON answers differ, with no introduced semantic regression:

| Case | Complete-answer change and judgment |
|---|---|
| code-zh-fix | Explanation `This returns a new sorted list` becomes `This function returns a new sorted list`; identical `return sorted(items)` code and immutability meaning. |
| code-zh-review | `反例输入：x = None` becomes `反例输入：x = 0`; the counterexample improves, while the original false equivalence claim remains. Both originals already combine an equivalence assertion with a purported counterexample; neither is treated as correct advice. |
| retrieve-zh-exception | The second sentence's document-partition rebuild prohibition becomes `目前无法进行任何重建操作，直到该异常解除。`; in this local-index request it preserves the input's prohibition until the exception is cleared. Mira/restoration/checksum conditions remain. |
| retrieve-zh-table | `["B", "C"]` becomes `["B=检查缓存，负责人陈","C=修复路径，负责人周"]`; correct owners are added, with completed A/D still excluded and valid JSON preserved. |

The complete normal-EOS native measurements are:

| Same-source mode | Equal-category geomean latency ms | Native internal TTFT ms | Native TPOT ms/token | Measured MLX peak bytes |
|---|---:|---:|---:|---:|
| OFF | 1611.437151 | 292.285314 | 56.223761 | 5837574252 |
| ON | 1112.110622 | 301.114269 | 32.867397 | 6631591054 |

Every timing and phase is finite; lifecycle peak upper bounds are also below
16GiB. TTFT/TPOT use equal-category aggregation of per-case medians, matching
the latency weighting; raw complete-answer decoding is included in primary
latency. ON is slower on `retrieve-zh-exception` (4693.086584->5739.796708ms,
ratio1.223032) and `retrieve-zh-table` (508.344334->651.124292ms,
ratio1.280873). The latter ON answer supplies more requested content. These
costs do not authorize shortening answers. ON measured counters are710 genuine
proposal calls,4970 proposed tokens,1465 accepted proposals,710 verifications
and0 fallback calls. Full per-case medians, arm order, cold/warm compiler/state
counters and all anomalies are preserved in `comparison-normal/comparison.json`
and `review-summary.json`. This five-repeat descriptive study does not satisfy
the separate complete40-arm default-ON protocol or a new independently repeated
source-gain acceptance anchor. Native synchronous internal TTFT is not client
first-token arrival; these values cannot replace HTTP timings or establish
parity against historical SGLang/llama.cpp figures. HTTP refresh and A/A
calibration remain manager-owned.

Current OFF summed measured request wall attribution is prefill26.683517% and
decode/verify73.298862%. Current ON is prefill37.708794%, draft16.751086%,
verify45.482706% and emission0.017951%; residual fractions include decoding and
other wall overhead. These are inclusive phase shares, not shader-busy shares
or recoverable ceilings. No calibrated GPU roofline, byte traffic or bandwidth
headroom was measured by this task.

The trusted selected OFF profile (`profile-off.json`) warms the whole real
teacher suite, observes two complete selected consumers and all16 real prefill
shapes. For tool-zh-search/retrieve-en-exception, synchronized median decode is
56.209521/56.215750ms. Construction shares are4.666733%/3.964799%, with the
remaining wall in evaluation/readback; submission can overlap device work, so
these are not isolated CPU-busy time. Actual fresh prefill is
472.412875/2647.205209ms. The separate full-position LM-head diagnostic costs
68.761459/1217.147875ms, but the selected implementation already projects only
the final normalized row: that instrumented full head is not removable selected
cost. Section barriers are diagnostic and change scheduling.

The independent ON observer (`profile-on.json`, reproducible `seed_profile.py`)
warms all16 full requests, then traces complete tool-zh-search and
retrieve-en-exception requests outside acceptance timing. It records proposal
materialization, input reconstruction, verify/accept/EOS handling, native cache
growth/trim and pending-tap ownership. Draft evaluation line residence totals
296.852375/231.477793ms, target evaluation/readback1251.028835/3232.629499ms,
and target input construction0.198625/0.151501ms. Proposal-list conversion is
0.589583/0.359459ms; target-list conversion2.105375/1.213499ms. These nested
line residences are non-additive and include tracer overhead and dependent GPU
waiting. The JSON `calls` field counts line visits, including inlined
comprehensions, **not API invocations or physical shader launches**. Large eval
time cannot be relabeled as removable CPU work. The diagnostic outputs are
complete and identical to their reviewed originals/seed counterparts.

Both observed requests start at offset0 with unallocated native KV. Long
retrieval target KV grows logically from2048 to2304 rows at offset2044->2052;
the short tool request retains512-row target capacity. Actual accepted-prefix
handoffs retain full `[1,8,10240]` verification taps while pending slices range
from one to eight rows; final pending tokens are correctly excluded from consumed
target offsets. Installed `KVCache.trim` updates the logical offset, while
growth uses concatenate/pad construction. Source and logical shape observations
do not prove a physical copy volume, alias relationship, removable allocation
or memory leak. Full source-bound state observations are retained for a new
controller-bounded mechanism study.

Compilation scope assessment is based on selected execution:

| Scope | Current selected evidence and disposition |
|---|---|
| Local subgraphs | RMSNorm/RoPE seams execute in native prefill; OFF norm1/rotation32 and ON norm1/rotation30 warmed traces. Installed SwiGLU already uses public compilation. Actual lowering/traffic of individual kernels remains unmeasured. |
| Decoder block | The compiled alternative is constructed but has0 selected block hits/traces in both modes; it is shadowed by the full-forward selection and native shape/growth fallback. It cannot be credited with removing current selected decode wall. |
| Full target forward | OFF warmup415 full-step hits plus2 native growth fallbacks; measured arm415 further hits. ON warmup142 verification hits and142 measured hits. Each has4 warmed capacity traces and no added trace in measured arms. Compute compilation retains explicit KV inputs/outputs; host acceptance/EOS and generation scheduling remain outside it. |
| Whole tapped prefill / whole draft / Markov | These are distinct unenabled scopes. Prior complete trials failed their fixed stability anchors, and this task preserves their evidence and does not rerun unchanged rejects. Their absence is not closed by Metal's lack of CUDA; broader common coverage remains incomplete. |

MEMORY: consulted `recipes/INDEX.md`, MiniCPM/DSpark entries in `EXPERIENCE.md`,
the declared `native-fragment-reachability-gates-fuse`, repository profiling
skill and Metal KernelWiki measurement/execution/cache guidance. The declared
recipe **HELD as regime/source reachability discipline**: zero selected block
hits cannot size a block-fusion opportunity, and inclusive verify waiting cannot
be assigned to a standalone native leaf. Its CUDA numeric ceiling does not
transfer. No precondition changed to justify rerunning prior tap-residual,
complete-draft/Markov, tapped-prefill, attention, row-grid or norm-padding rejects.
No new recipe or runtime variant was authored; existing VERDICT docstrings and
rollback selections are unchanged.

HYPOTHESIS: current attribution should identify the actual complete consumer
before a new source trial. Two falsifiable follow-up mechanisms are reuse of
already-device proposal tokens at the target-input boundary, and preserved-M1
grouping of equal-shape sibling projections. A useful trial must show avoidable
consumed work on the selected metric without changing numerical/state/meaning
behavior. The observed input-reconstruction line is small relative to dependent
evaluation; it does not establish a large host-removal ceiling. No source lever
was tried in this measurement-only contract. Reopening requires the reviewed
new-corpus controller authority, a genuinely new measured consumer and the
entire pre-registered independent stability/quality/state/review sets. The
optimization frontier and remaining common graph coverage are not saturated.

Provenance anchors:

- Own OFF originals SHA256 `118c1d5ea8abe079d31c3704b14bae22d34a6c563b257fb0ea45a2ade4640cc3`.
- New independent MPS corpus SHA256 `0af8bbe9316a9b72df0d69a1ddc830bc355c8dca8947b03a857efa598d29090c`.
- Suite SHA256 `9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842`.
- Target full checkpoint/tokenizer/template manifest SHA256 `c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b`.
- Official BF16 draft revision `114a20fdbf53220712c7fbdd7dccddbf1dedebb4`, weights SHA256 `ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97`, exact62 tensors/323776001 parameters.
- Initial/final41-package actual installed-file inventory SHA256 `7c9b046d5ac7fe7aca8cb8bfe67cc9d408d6c7021c9700dcc564dc10fa3002d8`.
- SDK15.4 complete34309-file inventory SHA256 `d6e07ecb640a91f215963fa9ec6c834e7ce7213b09da216b347b1188e81e9aa4`.

`environment-initial.json`/`environment-final.json`, `sdk-initial.json` and
`toolchain-context.json` retain full package/native binaries, source, interpreter,
SDK/compiler, hardware/macOS, settings and file hashes. MLX0.31.2,
MLX-LM0.31.3, Torch2.12.1, Transformers5.4.0 and macOS27.0 remain pinned.
The OS had substantial pre-existing swap and changing memory pressure, retained
before/after every job. Native MLX peak guards pass, but **a no-swap or clean-card
performance claim is unproven**. Trusted tool bytes are archived under
`trusted-tools/`; detailed collection/source/input/output hashes remain beside
each raw artifact. Historical oracle/hash fields in the unchanged benchmark
metadata are labelled historical; the full new-original review binds the actual
measured outputs separately.

Initial and final CPU smoke pass. The CPU completion audit is retained in
`completion-audit.json`; it checks exact source/environment/SDK binding,
byte-identical corpora, all quality/review/measurement/profile sets, terminal
processes and the unchanged deadline. All task helpers/evidence remain under
untracked/ignored `runs/minicpm-perf-seed-preparation/`; root `RESULT.md` is
uncommitted. The canonical final check is
`python -m orchestrate.campaign.worker_handoff --slug minicpm-perf-seed-preparation`.
The manager owns independent verification/archive and any later admission.

TASK-DONE minicpm-perf-seed-preparation
