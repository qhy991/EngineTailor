---
slug: asr-m2-24h-kv-growth-consumer
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 1204.475947625915
metric_after: 1204.475947625915
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prestage-across-the-guard-drain=NOT_APPLICABLE
direction_id: asr-m2-24h-kv-growth-prestage
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: All28growth states were captured but later original appends changed retained full owners; full-tail and live-alias prerequisites failed for56K/V states, so0of224replay calls ran and completed-consumer cost remains untested.
direction_evidence: RESULT.md,runs/asr-m2-24h-kv-growth-consumer/evidence/capture-coverage.json,runs/asr-m2-24h-kv-growth-consumer/evidence/capture-proof.json,runs/asr-m2-24h-kv-growth-consumer/evidence/replay-status.json,runs/asr-m2-24h-kv-growth-consumer/evidence/analysis.json,runs/asr-m2-24h-kv-growth-consumer/evidence/source-assessment.json
direction_reopen_trigger: A separately registered observer must preserve the exact full growth-return state across later original appends and prove every K/V element and live-view owner relationship before its fixed consumer replay; no redraw of this task.
summary: Complete24stock timing calls and28growth captures; full-state capture proof invalid,0of224replay calls, fresh quality passes; mandatory archive-only STOP and untested consumer direction PARKED.
---

Closed this bounded task through its prescribed **STOP / archive_only / defaultOFF** path. The direction is **PARKED / IMPLEMENTATION_BLOCKED**. Both fixed request contexts completed, but the complete growth-return ownership proof failed, so the planned224consumer invocations were **not run**. This is an incomplete consumer diagnosis with preserved evidence, not a successful consumer-cost measurement, numerical model failure or proof of no headroom.

HEAD remains exactly **b63d5d6f236303834d81efe21fad8ef46ecc9a3a**, the immutable dispatch base. All tracked source is unchanged. The task explicitly forbids a source or empty commit, so none was created. RESULT.md and runs/** remain uncommitted for supervisor custody. The independent supervisor verification/archive is not claimed by this worker.

All evidence references below are relative to runs/asr-m2-24h-kv-growth-consumer/. The original frozen records remain unchanged; CPU interpretation is in evidence/analysis.json and evidence/source-assessment.json.

**Memory -> evidence -> hypothesis -> try -> judge.** Read the compiled task first, then TASK, philosophy/architecture, the trusted third-three replan and manager KV review/source manifest, path-profile report/collector/raw evidence, host-envelope report/source assessment, constant-source-pair report/original consumer, recipe INDEX/EXPERIENCE and prestage-across-the-guard-drain. evidence/prior-inspection.json binds24consulted artifacts. Prior ASR memory guided fixed-set preservation and explicit final handoff; current source and fresh observations determine this result. No historical corpus or result was changed.

The prior path profile observed28qwen-en transitions per pass at offset256/step43 and construction medians0.080438/0.078125ms. Those intervals do not measure completed growth or removable request time. Pinned source routes zeros through Full and Scalar copy allocation/dispatch, while concatenate separately allocates/copies. The falsifiable hypothesis was that retaining actual source-entry/return arrays would preserve full step43state through original completion and enable bounded replay. The trace reached every layer, but the full-state and alias checks falsified this capture prerequisite. No source speedup was attempted. evidence/decision-protocol.md preserves the prospective decision.

**Actual skill use.** Used the required metal-kernelwiki skill, its README and optimization workflow, and the repository enginetailor-profiling guidance. Wiki revision **3187b040f81d98873446cd7e9a8e1ea919eb802a**. Executed `python /Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/scripts/wiki.py query 'MLX KV cache lazy evaluation' --limit 5`, then `get --follow-sources` for mlx-kv-cache, mlx-execution, measurement and mlx-async-evaluation. Exact argv/full output are evidence/wiki-use.json and wiki-*.txt. Relevant source IDs include mlx-fast-kv-cache, mlx-lazy-evaluation, mlx-eval-api, mlx-synchronize-api and mlx-eval-implementation-0312. Mutable0.32.3docs and M4primitive observations supplied mechanism questions, not current M2measurements. CUDA/cuDNN256cache conditions, M5capabilities and speculative scheduling claims were not transferred. No package or knowledge repository was modified.

**Fixed scope and timing.** Qwen3-ASR-1.7B original BF16 revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec; Apple M2 applegpu_g14g with17179869184bytes unified memory; macOS15.7.3 build24G419; MLX0.31.2, torch2.12.1, transformers4.57.6, qwen-asr0.0.6. Used the dispatch venv/model directory and only leased CUDA_VISIBLE_DEVICES=0. All diagnostic/model commands held the existing global Metal lock through lock_run; canonical semantic collection owned its own lock and was not nested.

The source/observer/plan/target freeze preceded both contexts. Dispatch was 2026-10-08T20:57:05+00:00; freeze 2026-10-08T21:03:16.648878+00:00; collection started 2026-10-08T21:03:16.737721+00:00 and terminated 2026-10-08T21:04:19.180101+00:00. Preparation took 6.196minutes, within20minutes; 58.804minutes remained to the65minute cutoff, above30required. All capture/audit stopped before cutoff 2026-10-08T22:02:05+00:00. No extra context, redraw, selected layer, trimming, normalization or calibration was introduced.

U PID15367 exited0 before C PID15688 started. Each used one original public Engine, original loading and fresh request KV, six unobserved canonical warmups and six canonical measured requests. Original validate_corpus, measure_case, summarize and score were used unchanged. There are **12warmup+12measured=24complete timing-path calls**. U had no operation/source observer. C enabled only the bounded original update_and_fetch entry/line/return trace during its measured pass, retaining objects, source positions and memory counters without eval, synchronize or scalar exports inside the forward. Audio/features, encoder, prefill, complete official trajectory and final synchronization remain inside the original benchmark boundary.

| Case | U clean request ms | C observed request ms |
|---|---:|---:|
| qwen-zh | 613.661500 | 632.010625 |
| funasr-zh | 837.371417 | 863.393542 |
| wenet-aishell-zh | 522.414625 | 545.391667 |
| qwen-en | 2779.580583 | 3024.950291 |
| whisper-jfk-en | 1857.845750 | 2065.997000 |
| wenet-librispeech-en | 2202.609625 | 2236.545041 |

Equal-language geometric mean: **U 1204.475947625915ms**, **C 1268.171167779626ms**. U zh/en means are645.090696870/2248.927655365ms; C zh/en667.647495903/2408.843170469ms. All phase times, predictions, rows and scores remain in evidence/U.json and C.json. C/U=1.052882102195 is a context association only. Trace work and references can alter donation, lifetimes, memory and allocations; these two serial contexts cannot identify causal observer overhead. U is the sole clean request context. The front-matter before/after both deliberately use the same U value because source did not change; they are not a measured optimization pair.

**Actual capture and failure boundary.** evidence/capture-coverage.json proves exactly28unique layers0..27 at qwen-en step43, entry offset/capacity256/256 and return257/512. Actual new K/V are BF16[1,8,1,128], old owners and original zero-padding[1,8,256,128], full arrays[1,8,512,128], returned live views[1,8,257,128]. The helper observes the original bound method and never replaces its implementation, precomputes its zeros or mutates model state to create a transition.

Reused the original four model-free CPU observer controls: same object and independent transposes of one source were accepted; distinct equal backing and distinct equal transposes were rejected; original bits stayed unchanged. evidence/bf16-observer/ retains the exact probe, result and pinned CPU View/export source. The same-itemsize BF16-to-uint16 CPU View path preserves strides/shared backing in that source. Original array, CPU view and DLPack tensor owners remained retained through the audit. No direct BF16 export, value cast or contiguous copy was used as storage proof. Serialized tensor content is used only as value evidence.

After the whole C pass, every one of56original padding arrays had all-zero bits,524288accessible bytes, positive contiguous strides[262144,32768,128,1], storage offset0 and a pointer distinct from the original prefix and retained later full-cache array. Pointers, strides, offsets, accessible span and actual source identities for every array are in evidence/capture-proof.json. This establishes materialized observed-context padding at audit; it does not establish U's allocation schedule or physical launch count.

All56K/Vstates preserve the old256rows exactly and row256exactly equals the actual captured new projection. All56returned live views equal the first257rows. However, **all56full arrays fail the remaining255rows-zero check and all56live/full pairs fail the required pointer alias check**. Each full array has exactly1024nonzero elements in row257; rows258..511are zero. The fixed45-token teacher trajectory performs one original decode after the step43growth. Retaining a Python array object did not preserve an immutable snapshot of the full growth-return owner through that next original update. The returned live view remains a separate older backing at audit. No regenerated tensor or copied replacement was substituted.

C exited2 with `ValueError('captured ownership/value proof invalid; replay is untested')` after saving all28proofs and external tensors. This is the declared diagnostic prerequisite stop, not a failed trusted numerical gate. evidence/replay-status.json records **PARKED,0calls**; no replay.jsonl exists. The planned84warmup+140measured consumer calls, input-immutability-through-replay checks and completed-consumer timings remain untested. No zero duration, additive headroom, performance rejection or successful completion is inferred for that missing scope.

**Value and memory custody.** Twenty-eight actual retained-state safetensor files remain outside Git under `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/asr-m2-24h-kv-growth-consumer/`, total **147053116bytes**. evidence/tensor-manifest.json records URI, SHA256, size, producer source/hash and reproduction. evidence/analyze.py checks all file hashes and parses the saved BF16bytes on CPU, checking every prefix/append/padding/live element and identifying row257as the sole changed tail row in every state. It does not reconstruct the missing growth snapshot or run another model context.

The actual retained logical payload is **147030016bytes**, computed by unioning each positive-stride element-byte range, without double-counting aliases. The accessed-address-span union is172619776bytes, including holes in non-contiguous live views. The frozen C.json field `logical_payload_without_live_view_duplicates=117555200` prospectively excluded live views, but the actual alias proof failed; it is therefore not a valid final retained-payload total. The CPU audit explicitly corrects that derived interpretation without changing the frozen raw record.

U active bytes after load/request/close:4076133640/4076133658/26. C after load/request/capture-audit:4076133640/4252998938/4252998938; before close4082461978, after close6328346, cache0. Both peak4698463496bytes. C's last loop-local captured owners remained live until process exit; Engine.close did not itself remove those local references. Export-owner lists were released, both diagnostic PIDs exited before quality, and no concurrent model residency occurred. Memory counters, logical payload and accessible spans measure different things and do not attribute physical pages or traffic. No replay-boundary memory exists because replay never began.

**Dependency judgment and recipe.** Shape/dtype/offset metadata for two next padding tensors are available without the next token value. The next embedding and projected K/V depend on the actual greedy prediction and the host EOS decision. Session.item() triggers lazy evaluation and waits; the unchanged stock path provides no proven active overlap interval. Introducing asynchronous submission would be a new implementation requiring completion, ownership, unused-EOS and full quality proofs. Materialized padding alone does not satisfy useful overlap or harmless speculation. Therefore `prestage-across-the-guard-drain=NOT_APPLICABLE` to adoption here. No source lever is proposed without the missing completed consumer measurement. The manager may register a new bounded observer diagnosis that preserves full growth-return state across later original appends; this worker does not self-dispatch or abandon the direction.

**Fresh quality.** After both diagnostic children exited, the exact registered candidate command printed **GATE PASS**,134/135=99.259259percent; zh27/27,en107/108. Numerical before-to-after is134/135->134/135; all four warmup/measured context scores also match. The known qwen-en step0teacher-forced mismatch remains unchanged. The separate registered `--control` printed **CONTROL PASS**, rejecting0/135corrupt predictions. Exact sequential argv/PIDs/times/exits are in evidence/quality-receipt.json, with full logs and source/suite/reference/model-manifest binding. Gate/control are quality evidence, not completion of the missing replay.

The trusted semantic collector compared fresh candidate output against this campaign's original frozen corpus. Every complete pair was read. Reviewer: Codex worker asr-m2-24h-kv-growth-consumer. All six complete texts, raw text, token IDs and EOS match. The structured review records full excerpts and case-specific reasoning: qwen-zh preserves the degree qualifier 几乎; FunASR preserves 达摩院 and the invitation/model relation; AISHELL preserves its original fragment without fabricating a conclusion; qwen-en preserves weak solo reception versus successful writing for others and the original awkward but and; JFK preserves ask not and the reversed country/citizen relation; LibriSpeech preserves the cotton-versus-hopes/dreams contrast and complete ending. The qwen-en official45teacher tokens remain distinct from its46greedy output. Original transcripts are regression references, not independently asserted audio gold. Canonical check-review output is evidence/semantic-check.log; all complete pairs/review/receipt remain in semantic/.

Initial, precollection and final CPU smoke pass. Source guard passes with no oracle/judge changes. evidence/completion-audit.json records the explicit terminal requirements, missing replay and authorized PARKED disposition, source/lease/quality checks and report marker. Canonical worker_handoff output is retained in evidence/worker-handoff.log; the visible completion marker follows HANDOFF READY. No accepted source, apparatus qualification, calibrated speedup, scientific saturation or target delivery is claimed.

TASK-DONE asr-m2-24h-kv-growth-consumer
