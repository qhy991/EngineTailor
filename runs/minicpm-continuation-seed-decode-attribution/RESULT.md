---
slug: minicpm-continuation-seed-decode-attribution
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1620.38752010462
metric_after: 1620.38752010462
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-continuation-seed-decode-attribution
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Unchanged migrated seed passes all fresh local quality and timing checks; selected full-step reachability is confirmed, while the version/schedule gap has UNKNOWN recoverable cost and no source admission.
direction_evidence: RESULT.md,runs/minicpm-continuation-seed-decode-attribution/gate.json,runs/minicpm-continuation-seed-decode-attribution/benchmark.json,runs/minicpm-continuation-seed-decode-attribution/selected-profile.json
direction_reopen_trigger: A separately registered exact-source version/schedule experiment with frozen environments, real-input quality, selected-consumer attribution and complete prospective worker plus independent paired timing sets.
successful_source_qualification: true
source_qualification_scope: worker-local exact-source checks; independent supervisor verification and archive pending
hardware_qualified: false
summary: Read-only migrated-seed qualification PASS with all16 reviewed answers,80 primary samples and complete EOS wall; no optimization or source change.
---

The worker completed the read-only contract at unchanged HEAD `a1c78e9a56cc9ff283b580d645b026f800cece4c` on
`task/minicpm-continuation-seed-decode-attribution`. The nine target files match independently qualified
`1603e11fcf97136636ef53419e07f9d60e56dfac` byte for byte. This is a fresh local
qualification of the migrated commit, not a new source gain, dependency adoption,
public delivery receipt or scientific saturation. STOP/default_on=false records
no worker default change; it does not disable the campaign's existing candidate.
Independent green supervisor verification/archive remains the supervisor's next
authority. There are no worker-owned source/test/recipe changes to commit:
measurement policy requires unchanged HEAD. RESULT and all runs evidence remain
untracked/ignored for archive.

Canonical start was 2026-10-05T06:01:14+00:00; hard end 2026-10-05T07:31:14+00:00;
collection end 2026-10-05T07:16:14+00:00 reserves15 minutes. All GPU-bearing
collection completed by 2026-10-05T06:17:16.222797+00:00, final driver smoke by
2026-10-05T06:17:21.853738+00:00; no deadline extension or missing check.
The bounded ordinary `collect.py` records exact argv, start/end, owned groups and
terminal exit0 for nine stages in `collection-events.json`. It terminates only
owned groups on timeout; no timeout occurred. `cleanup-audit.json` finds no live
owned group or resident model. Each gate/control/benchmark/full-wall/profile had
exactly one `orchestrate.lock_run` around the common Metal lock; trusted semantic
collection owns its lock and was never wrapped. This is Apple M4 Metal, not CUDA:
no CUDA vendor probe, other accelerator selection or visibility override. The
dispatch lease and inherited CUDA_VISIBLE_DEVICES remained0. No broker job applies.

The venv was `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`, Python3.14,
MLX0.31.2/MLX-LM0.31.3, torch2.12.1, transformers5.4.0 on macOS27.0/26A428,
Apple M4 arm64 with17179869184bytes memory. SDKROOT remained
`/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`; TMPDIR and snapshot use
the exact user/task pins. The optional `python -m pip freeze` inventory probe
found no pip module; model dependencies all loaded successfully. Metadata-based
`pinned-installed-packages.json` replaces that optional inventory; no install,
repair, upgrade or site-packages mutation occurred. `provenance.log` preserves
that failed optional probe and `provenance-success.log` the completed byte audit.
No legacy contract warnings exist. continuation-spec.json is absent from this
dispatch checkout, so the required committed spec was read at trusted main's
absolute path and its SHA is recorded; no contract inference or repair occurred.

MEMORY: read recipes/INDEX.md, EXPERIENCE.md's MiniCPM/M4 history and
native-fragment-reachability-gates-fuse. Prior prefill compilation failed the
Chinese numerical floor; prior single-storage projection screens did not admit
a gain. Neither was retried. The recipe HELD as source/regime discipline:
selected full-step decode bypasses bound decoder-block/local module consumers,
so old eager M1 scope timings cannot price compiled removable work. Its CUDA
numeric ceiling does not transfer to M4. No runtime variant or recipe was added;
existing VERDICT documentation remains byte-identical.

EVIDENCE/HYPOTHESIS/TRY/JUDGE: applied `skills/enginetailor-profiling/SKILL.md`'s
lane-specific altitude rule and used the task's trusted selected Metal profiler,
not Qwen/CUDA tools. H1 predicted the byte-preserved seed retains full T1 compiled
decode, native prefill/growth fallbacks and reused moving-position/KV traces;
gate/semantic/profile observations support that anchor. H2 nominates a version
versus schedule investigation: Llama Python AST is identical, but underlying
MLX versions, parity arithmetic, attention extent and async lookahead differ.
Source differences alone cannot convict a cause. Zero source candidates were
tried under the measurement contract. Judge is TESTED_STOP/MEASURED_STOP with
green local qualification; no WIN/ENABLE, paired gain, cumulative gain or adoption.

`guard.log` PASS precedes every model load; CPU smoke PASS before and after.
Registered `python -m enginetailor.models.minicpm.gate --candidate-variant=candidate`
prints GATE PASS:432/433=99.769053%, EN262/262=100%, ZH170/171=99.415205%.
Only teacher-forced retrieve-zh-exception step22 differs; both language floors
and overall floor independently exceed98%. The separate exact command with
`--negative-control` prints CONTROL PASS, corrupt0/433, including EN0/262 and
ZH0/171. `gate.json`/`control.json` preserve complete per-case scores/timings and
raw MEASUREMENT_JSON remains in their logs. Gate cold first-use timings are not
substituted for the warmed primary benchmark.

Canonical semantic collection reused `92b318dcfb524b3bd05d8cbe58c8834c4dd57363`
public originals without regeneration. Codex /root read all16 full texts, output
token IDs, EOS reasons, native XML/JSON/Python and rubrics.14 are identical and2
equivalent. `code-zh-fix`: “This returns a new sorted list without modifying the
original.” becomes “This function returns a new sorted list without modifying
the original.”; identical sorted(items) code, immutability and completion.
`history-zh-plan`: “输出路径：docs/cache.md” becomes “输出完整路径：docs/cache.md”;
same three actions/path, with the original missing absolute root and explicit
constraints unchanged. All16 finish EOS, no damaged truncation/new refusal or
unreadable text. Existing errors remain honestly recorded: dry_run=false despite
preview, false None/falsy equivalence, missing table owners, relative paths and
Chinese directory correction failure. No generated tool call or code was run.
Named per-case reasons/assessments and changed-answer excerpts reside in
semantic/review.json; trusted --check-review prints SEMANTIC REVIEW ACCEPTED.
Full pairs and receipt bind original/candidate commits, original bytes, settings,
inputs, tokenizer/template and every output. Semantics is the agent's judgment,
independent of the numerical gate.

Exactly one registered `python -m enginetailor.models.minicpm.bench
--candidate-variant=candidate --repeats=5` completed. All80 unique(case,repeat)
samples remain:16 cases×5,433 reference steps/pass,2165 total predictions;
417 decode steps/pass. One complete real-shape warmup precedes samples;
alternate full passes reverse case order. Primary 1620.387520ms is the
equal-category geometric mean of each case's five-repeat median. Before→after
is 1620.387520→1620.387520ms because there is one unchanged-source absolute
anchor, not two measurements or a zero-gain A/B. Category values(ms):
tool_use1501.964971, coding1831.635792, retrieval2415.399317,
conversation1037.499017. Secondary aggregate TTFT316.964295ms,
decode54.862367ms/token, peak6318714980bytes. Variability and all raw samples
are retained; notably retrieve-zh-exception ranges4901.534..5932.379ms with
MAD255.108ms. No sample removal, redraw, pooling or confidence/gain claim.

Trusted full-answer helper SHA
bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580 completed
one whole16-case warmup then one native EOS pass. `complete-answer-wall.json`
binds this commit and all nine bytes. Equal-category diagnostic fullWall
1618.231934ms, TTFT315.821431ms, decode54.616793ms/token,
peak6318714980bytes; input preparation
5044.419ms, model preparation
494.381ms, warmup
32342.021ms are separate. All16 complete token/text/raw
text/finish/input records exactly match the canonical reviewed candidate, as
`complete-output-check.json` proves; they inherit the same complete meaning
review. Native EOS wall is a separate single-pass diagnostic, not teacher-forced
acceptance or a before/after gain. The following table retains each case's
primary median/MAD/range and native complete measurement.

| Case | Primary p50 / MAD / min..max(ms) | Native O / TTFT / decode(ms/token) / fullWall(ms) |
|---|---|---|
| tool-zh-search | 1822.325 / 13.487 / 1808.838..1938.335 | 25 / 518.330 / 54.250 / 1820.481 |
| tool-en-read | 1601.035 / 10.593 / 1590.441..1619.547 | 21 / 522.637 / 53.946 / 1601.732 |
| tool-zh-json | 1144.820 / 5.637 / 1125.361..1163.641 | 19 / 171.780 / 53.684 / 1138.232 |
| tool-en-route | 1523.616 / 17.603 / 1501.472..1721.865 | 26 / 165.742 / 54.828 / 1536.586 |
| code-zh-fix | 1524.059 / 29.699 / 1494.360..1560.735 | 26 / 166.468 / 54.334 / 1524.958 |
| code-en-fix | 2467.108 / 27.283 / 2429.914..2658.066 | 44 / 165.602 / 53.815 / 2479.833 |
| code-zh-review | 1189.255 / 5.952 / 1166.187..1298.887 | 20 / 162.663 / 54.187 / 1192.326 |
| code-en-test | 2517.047 / 17.470 / 2481.042..2550.245 | 45 / 164.824 / 54.312 / 2554.685 |
| retrieve-en-exception | 5412.095 / 13.683 / 5324.315..5433.041 | 42 / 3035.080 / 56.884 / 5367.654 |
| retrieve-zh-exception | 5175.771 / 255.108 / 4901.534..5932.379 | 35 / 3099.173 / 58.992 / 5105.137 |
| retrieve-en-summary | 2364.366 / 15.937 / 2303.613..2399.191 | 41 / 188.812 / 54.874 / 2383.939 |
| retrieve-zh-table | 513.926 / 11.214 / 493.186..532.283 | 7 / 184.769 / 53.631 / 506.688 |
| history-zh-plan | 2174.317 / 26.142 / 2136.086..2235.575 | 36 / 272.490 / 53.272 / 2137.147 |
| history-zh-correction | 487.302 / 7.396 / 479.906..499.969 | 5 / 268.751 / 56.380 / 494.323 |
| history-en-plan | 2275.181 / 10.038 / 2238.053..2492.990 | 38 / 269.638 / 53.512 / 2250.192 |
| history-en-correction | 480.633 / 7.452 / 465.528..618.095 | 5 / 265.211 / 53.283 / 478.392 |

Selected profile is one trusted profile_selected.py run, SHA
906e5f2435c0e55027ff3345d510b9fca832eef6c24eff326f57e26a01bf602b.
Whole-suite warmup reaches415/417 full-step decode hits, four traces/capacities
256,512,2048,2304;16 prefill fallbacks and2 growth fallbacks. Bound blocks have
zero hits/traces,42×16=672 prefill and42×2=84 growth fallback counts. After all
diagnostics step hits454, traces still4, block hits still0; local norm1/rotation32
trace counts unchanged. Thus moving positions and native KV capacity reuse
do not cause per-token retracing. Owner preparation10.739ms,2MiB position tables;
first-use26.040ms is construction/tracing only, not compilation-inclusive GPU wall.
All16 real prefills have zero step hits/new traces and correct first-reference
top1; all42 cache offsets equal prompt length. Two tracked decode sessions own
42 K/V pairs (84 arrays), shapes(1,2,512,128) offset362 and
(1,2,2304,128) offset2049, including native growth at2048. Full source shows
tokens, all84 arrays and moving mx.int32 index are explicit step inputs; immutable
weights/tables belong to the engine closure. Pure step returns logits plus all
updated states before Python publishes each cache offset. Session argmax is
outside full-step compilation; mx.eval(top, all cache states) and top.item()
preserve publication/readback. Bypass of module methods does not mean their
arithmetic vanished:42 layers' Q/K/V/O, ordered norms/RoPE, two residuals,
SwiGLU gate/up/down, masked native-capacity GQA, final norm and full130560 head
remain inside selected compiled body. Prefill/growth execute accepted upstream
fallback, including local compiled norm/RoPE; bound block presence is not a hit.

| Measured diagnostic | tool-zh-search P342 | retrieve-en-exception P2029 |
|---|---:|---:|
| Selected decode median wall(ms),20 samples | 55.229979 | 56.154500 |
| Construction median(ms) | 1.701375 | 0.883188 |
| Evaluate/readback median(ms) | 53.107958 | 54.773688 |
| Median per-sample construction fraction | 3.064627% | 1.412264% |
| Native fresh prefill(ms) | 522.314291 | 3141.055708 |
| Barrier-separated prefill decoder(ms) | 460.483208 | 2778.537834 |
| Barrier-separated full-sequence head(ms) | 59.821833 | 338.203250 |

These are measured wall sections, not physical Metal shader counts/busy shares.
Decoder dominates the split prefill, with head about11.50%/10.85% of the
barrier-separated sum. The evaluation section includes GPU compute, lazy
dispatch and scalar/state completion; physical top kernels, GPU busy share,
bandwidth and calibrated roofline are UNKNOWN. CPU construction can overlap
GPU work; section barriers alter the lazy schedule, medians are not additive,
and these fractions are not recoverable headroom or a compiler speedup.
Existing eager M1 probes, logical DOT nodes and analytical bytes cannot repair
that missing selected-kernel attribution. Current construction timings alone
do not prove the entire approximately5.5755ms/token external system gap is host
dispatch. No added profiling beyond the contracted once-only selected run.

Comparison audit reads the full copied REVIEWED-REPORT, plan, all relevant
quality-review/review-binding entries,64 per-case rows (both modes),320 raw
measured BF16 records and all32 unique original/candidate groups.12 copied
file hashes match the original run;160 natural answer sample bindings validate.
`comparison-audit.json` preserves all relevant full raw records and token events;
`comparison-full-pairs.txt` preserves full unique texts/rubrics/prior reasons.
The reviewer read each complete group rather than using the old summary alone.
EngineTailor and MLX BF16 preserve regression meaning on16/16 in that comparison;
MLX changes code-zh-review's inadequate None counterexample to a valid0 while
retaining the model's wrong equivalence claim. Its shorter retrieve-en-summary
still preserves fault/migration/backup recovery and validation follow-up;
history-zh-plan changes a path label without repairing original path omissions.
These full-output differences and lengths prevent treating natural completion
as an identical-trajectory arithmetic comparison. External original_answer
fields are bound to that run's oracle corpus622b5c1e..., whereas this worker's
canonical frozen semantic corpus is the92b318dc public corpusc8b0de5e...;
neither was regenerated or substituted for the other.

| External configuration/mode | TTFT(ms) | TPOT(ms/token) | Completion(ms) |
|---|---:|---:|---:|
| EngineTailor1603 BF16 native EOS | 321.635474 | 54.693380 | 1630.896604 |
| MLX BF16 native EOS | 384.142247 | 49.117878 | 1555.615951 |
| EngineTailor1603 BF16 fixed64 | 317.278525 | 54.946362 | 3975.408382 |
| MLX BF16 fixed64 | 381.842483 | 49.094522 | 3634.264607 |

All five-repeat per-case medians/MAD/ranges/output lengths remain in the audit,
with no excluded samples. Both BF16 adapters emit one native token/event in
these records and every request reports cold cached_tokens0; HTTP chunk counts
were checked against token arrays, not used as token counts. Largest prompts
P2029/P2032 have EngineTailor native TTFT medians3043.047/3013.739ms versus
MLX2693.453/2700.247ms; decode medians56.730/57.207 versus50.109/50.904ms.
EngineTailor retrieve-en-exception round1 has296.769ms max native interarrival
and64.080ms mean TPOT; round2 retrieve-zh-exception has204.505ms max versus
most intervals around56ms. Short-case TTFT also varies: code-zh-review
167.055..716.019ms, tool-zh-search520.698..959.576ms(MAD132.337ms). All are
retained and corroborated against full native events; they do not establish a
source cause. MLX's changed summary is34 visible tokens versus EngineTailor40;
history-zh-plan34 versus35, code-zh-review20 versus19. EOS remains recorded in
raw token arrays while external visible counts exclude it; native wall here
includes EOS. Five-repeat descriptive numbers carry no gain interval/admission.

CPU source inspection compared actual installed pinned0.31.3 with comparison
0.32.0, never importing or executing the comparison stack. Source SHA paths for
Llama/cache/generate/base/RoPE plus sampler/MLX core/library/normalization and
positional helpers are in provenance.json/additional-source-bindings.json;
full version diffs are retained. Llama ASTs are identical (copyright differs).
Both use dense42-layer16Q/2KV heads, separate QKV/gate/up projections, two
residuals, untied full head and256-row KV growth.0.32.0 introduces
keys_and_values() and state=(full keys,full values,offset);0.31.3 state returns
valid-length sliced arrays and separates offset metadata. Allocation and update
logic remain equivalent. Serialization/quantized/batch-cache changes are not
automatically selected B1 BF16 cost. Core Metal versions differ0.31.2 versus
0.32.3; Python AST identity does not prove identical binary kernels.

| Execution boundary | EngineTailor selected source | External MLX BF16 adapter |
|---|---|---|
| Norm/RoPE | Explicit reference BF16 cast before norm weight multiply and separately rounded rotary products, compiled locally/inside full step | Native nn.RMSNorm→mx.fast.rms_norm and nn.RoPE→mx.fast.rope |
| Prefill | Full prompt model call, full-sequence head constructed, eval top1 and all states | generate_step handles P-1 in chunks≤2048, evaluates cache only, clears allocator cache, then final prompt token for top1 |
| Decode/attention | Full step compiles immutable weights with explicit native-capacity84 KV arrays and moving index; boolean mask excludes unused capacity | Upstream Python Llama consumes cache.update_and_fetch valid-length KV, ordinary T1 mask is None |
| Head/sampling | Full130560 logits return then argmax; no logprobs materialization | Last-row logits, logsumexp normalization and greedy argmax; evaluates logprobs as well |
| Host/synchronization | New host token array each Session call; validates42 caches, publishes84 arrays/42 offsets; mx.eval(top,states), synchronous item before next call | New thread-local generation stream in0.32.0; builds/async-evaluates next token before current y.item/yield, keeps generated arrays on device |
| Completion/service | Serial loopback Session adapter sends current token and computes next only after generator resumes | Same serial HTTP adapter consumes upstream generate_step lookahead; wired_limit and stream synchronization; may finish already-submitted lookahead at EOS cleanup |

The0.31.3 upstream generate_step already has async lookahead;0.32.0 adds an
explicit stream argument/default thread-local stream and keeps the yield loop
inside the stream context. The inspected changes do not justify assigning the
gap to that version alone. No draft is enabled for either BF16 row. Other
reviewed configurations only nominate separately identified methods: Q4 adds
3..5/16 regressions and cannot replace this gate; F16 DSpark native acceptance
and grouped emissions belong to its own precision/protocol. Fixed64 suppresses
EOS logits in llama ignore_eos but EngineTailor/MLX permit EOS continuation;
it fixes length, not trajectories or identical stopping-token selection. HTTP
client latency includes service and arrival scheduling; primary teacher-forced
measurements here have neither HTTP nor grouped emissions. No warm-prefix versus
cold-baseline claim, stock subtraction, fixed64 substitution or concatenated
historical gain is made.

Nominate next only to the manager: a separately pinned same-source/same-trajectory
runtime-version×schedule investigation, preserving the old shared venv and
public APIs. Falsifiable expectation: if underlying MLX0.32.3 reduces the current
selected body's cost independently of scheduling, synchronized teacher-forced
latency falls on identical source/positions/KV/argmax publication; if asynchronous
lookahead is the lever, isolated schedule arms reduce exposed dispatch without
changing trajectory, EOS or quality. Concrete missing measurement is a controlled
version/schedule matrix, selected physical-kernel timeline and complete paired
worker/independent confirmation; recoverable version/schedule cost UNKNOWN.
An additional head/prefill direction can test eliminating full-P head publication
while preserving last-row arithmetic: the59.822/338.203ms barrier-separated
full-head observations justify measuring that exact selected composition but
cannot promise those savings. Fresh real-input gate and full semantic review
remain mandatory; prior Chinese-red whole-prefill implementation is still a
skip until parity failure is minimized. No self-dispatch or source adoption.

Source/evidence binding: runtime table below is immutable across gate, full wall,
profile and final audit. Original public corpus SHA
c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673 and
original receipt4bcfb2553c3a653425f0ca26444ffa49f418ffce06876933d2b3805eb23f702d
are unchanged. Numerical corpus622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8,
suite9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842,
snapshot manifestc3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b
bind raw measurements. provenance.json verifies all8 preserved experiment
inputs and all9 old Git blobs; semantic receipt binds full template/settings/
input/output hashes. `evidence-manifest.json` inventories every retained run
artifact; this report is orchestrator-owned and uncommitted. Final HANDOFF READY
is required after this report marker. No independent source promotion or public
hardware qualification is claimed by the worker.

| Runtime file | SHA256 |
|---|---|
| __init__.py | bc09f27b779008164988f3b2d8155dfb35e87683619724460433e378df1f3db8 |
| bench.py | 7029469b3a4318b25e780cb27e83b6846b0515dd9b1024c2dfd5689ebf52c12e |
| candidate.py | 2e7fb54e20870405d43dbbef29a8cc91bc05d9028fd311b70af63beea2ad5441 |
| contract.py | 560328a1f463cf2c2b45105cb9b266cfea7c692a3506e844b9f88a5d23df85a0 |
| engine.py | 596a418a0875ace1663064d475cb37cf64ef44f600d1e75d518f24f5e18a3650 |
| gate.py | f6a46078c044de9abec559ade4d1c65e75cd21e72452b2aa49f89d2b9f342b7e |
| profile.py | 5b234a453c68c961a0648ea92429162a5c99497608bed0c22dad8e167856359b |
| reference.py | a09cd4987b2d9307fdf4c2478fa2b25b31403e00d4200bcc3a5524ee7e6e3984 |
| smoke.py | 5a600b2709c23ab552c8135dfa3db0fa560e884389fcf5a167e8ed99ecc968c8 |

TASK-DONE minicpm-continuation-seed-decode-attribution
