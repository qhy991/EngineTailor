---
slug: qwen-realqa-baseline-profile-aa
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: No source or answer regression; registered no-swap resource guard rejected both quality lifetimes.
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: qwen-realqa-baseline-profile-aa
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: The unchanged dispatch source passes bilingual numerical thresholds but the registered gate aborts on system swapping before its first calibration arm; the measurement SLA is incomplete and cannot support admission.
direction_evidence: RESULT.md,runs/qwen-realqa-baseline-profile-aa/faithful-gate.log,runs/qwen-realqa-baseline-profile-aa/corrupt-control.log,runs/qwen-realqa-baseline-profile-aa/terminal-audit.json,runs/qwen-realqa-baseline-profile-aa/native-summary.json
direction_reopen_trigger: Manager establishes a no-swap target environment and issues a separately identified bounded measurement task; preserve this failed authority invocation and do not redraw this task.
summary: Archive-only FAIL at unchanged df22b0b8; resource rejection precedes every primary arm, with complete semantic review and supplemental native/state evidence retained.
---

This task terminates with a failed registered resource guard and an **incomplete measurement SLA**. There is no primary before/after measurement, A/A confidence interval, stable-gain result, saturation claim, source admission or new recipe. HEAD remains the exact dispatch base `df22b0b8cf10bd820643a0b5325a33b53b99b32b`. No worker-owned source/tests/recipes changed, so the task-specific prohibition on source commits applies. RESULT and all evidence remain uncommitted.

The pinned worker start was 2026-10-07T04:58:28Z and deadline remains 2026-10-07T06:13:27Z. The deadline was not extended. The compiled contract has no legacy warnings. Its benchmark and TASK's prospective refinement prescribe one worker faithful gate, rather than a duplicate worker study. Exactly that one invocation was attempted; it failed before `run_pair`. All forty arms, ten ABBA/BAAB quartets, full sixteen-question warmup/measured/native suites, df9 statistics and original guardrails remain required and unchanged, rather than shortened to accommodate the failure.

Evidence is under `runs/qwen-realqa-baseline-profile-aa/`.

| Required authority | Actual evidence | Outcome |
|---|---|---|
| CPU smoke | `smoke-final.log` | SMOKE PASS; initial smoke also passed before model work |
| Source/oracle guard | `guard.log`, `terminal-audit.json` | guard PASS; clean tracked source, HEAD equals dispatch base |
| Frozen-original semantic comparison | `semantic/pairs.md`, `review.json`, `receipt.json`, `semantic-check.log` | All sixteen complete bilingual pairs read and explicitly reviewed; SEMANTIC REVIEW ACCEPTED |
| Registered faithful numerical/performance command | `faithful-gate.log`, `faithful-started-utc.txt` | Exit 1: `system swapped during numerical quality lifetime`; neither GATE PASS nor GATE FAIL was emitted before the exception |
| Original Session numerical authority | Same faithful log | 220/222 (99.099%); EN112/113 (99.115%), ZH108/109 (99.083%); both language thresholds pass |
| Supplemental selected-stream teacher forcing | Same faithful log | Same 220/222, EN112/113, ZH108/109; selected API is Session.prefill_top1/decode_top1 |
| Separate registered corrupt control | `corrupt-control.log`, `control-started-utc.txt` | Original and selected-stream scorers both convict 0/222, EN0/113, ZH0/109; command nevertheless exits 1 on the same no-swap guard and emits no CONTROL PASS |
| Complete prospective calibration | No arm/draw files exist | **0/40 arms**, 0/1280 HTTP warmup/measured answer occurrences and 0/640 per-arm native occurrences; no primary values, CI or case/TTFT/TPOT ratios available |
| Separate native diagnostics | `native-diagnostic.json`, `.log`, `native-summary.json` | Sixteen plain and sixteen instrumented complete answers retained and exactly joined to the reviewed corpus; supplemental only |
| All-layer state diagnostic | Same native artifacts | All 896 full-capacity BF16 key/value arrays bit-equal, with equal offsets; not a replacement for numerical/semantic/performance acceptance |

The exact faithful command was:

```sh
python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=calibrate
```

The separate control used the same reviewed trusted entry and caller-owned lock, with `--negative-control`. The contract's shorthand module command is resolved through this documented trusted-controller entry because the immutable df22 worker predates the controller adapter, and its CLI requires `--runtime-worktree .`. No acceptance semantics were changed. The semantic adapter owns its common lock; each faithful/control/native job had exactly one outer common lock, without nesting. There is no CUDA workload or vendor probe. The dispatch-owned `.gpu-lease` remains `0` and CUDA_VISIBLE_DEVICES was not changed.

The venv `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv` and local c1899de Qwen snapshot were consumed unchanged. No installation, upgrade, uninstall or site-packages edit occurred. `terminal-audit.json` records Python, package versions and installed distribution RECORD/METADATA hashes; source/controller/installed-runtime hashes; the complete runtime binding; exact TASK/contract hashes; and validated frozen-reference receipt hashes. The frozen campaign originals were never regenerated or replaced.

A first semantic launch used a wrong suite pathname and failed before collection. The corrected absolute-script launch then failed before model inference because its directory's `profile.py` shadowed stdlib `profile` through Torch's `cProfile` import. Normal AutoTokenizer import in the same pinned venv passed: this was not a missing dependency. The manager confirmed `PYTHONSAFEPATH=1`, matching the supervisor's trusted-entry launcher. Only this safe launch setting was added. `semantic-collection.log`, `semantic-collection-selected.log`, `semantic-failed-launch-preserved/` and the successful `semantic-recovery/` retain every prior startup log/receipt and successful collection. Successful trusted evidence was copied to the required `semantic/` location after preserving the failed-location bytes; no evidence was moved or deleted. The immutable source, command argv, statistics and frozen original answers stayed unchanged. This was pre-inference collection recovery, not a performance redraw.

The no-swap rejection is a real acceptance failure. The subsequent supplemental native lifetime independently observed +24 system swapins and zero swapouts. No process-specific cause is established: global counters cannot assign this to EngineTailor, a particular peer or a particular phase. Existing swap usage is not itself the delta criterion; the registered authority rejects changes in its captured swapin/swapout counters. The numerical invocation aborts before printing its structured quality receipt, so exact original-run counter deltas and lifetime peak are unavailable. This absence is preserved, not reconstructed as a passing receipt.

The sixteen complete meanings were reviewed individually in `semantic/review.json`, not by keyword matching. Original failures remain unchanged: e.g. the Chinese house answer says “魔法部”, the Chinese Voldemort answer says “Albus Dumbledore”, both false-premise answers wrongly affirm Slytherin, and the English platform answer gives “London Eye, platform 1.” These are original model errors, not optimization regressions or factual gold. All tokens/raw text/EOS match. `native-summary.json` also binds every one of the 32 supplemental occurrences by complete tokens, text, raw text and finish reason to those reviewed answers. No primary occurrence exists to join; that required coverage remains missing.

The separately labeled native observer executes the same forward arithmetic and fresh request cache. Its diagnostic subclass spells out unchanged Session phase boundaries; `sys.setprofile` observes Python calls without replacing runtime callables. Its timer retains state for the later equality inspection, and its plain calls include fresh-runner/per-shape first touches rather than the registered full-suite warmup. These walls are diagnostic and cannot substitute for the primary selected-stream cleanup/client timing, quantify transport overhead or admit gain. `native_diagnostic.py` and `audit_evidence.py` are reproducible evidence scripts only under runs. They do not alter any target or judge file.

| Observed public phase | Mean diagnostic wall | Share of its instrumented phase envelope |
|---|---:|---:|
| Prefix cache materialization `mx.eval` | 27.835401 ms/request | 89.764% |
| Prefix model construction | 1.851568 ms/request | 5.971% |
| Prefix allocator cache clear | 1.226698 ms/request | 3.956% |
| Final prompt-token `mx.eval` | 15.414693 ms/request | 92.113% |
| Final prompt-token model construction | 1.240977 ms/request | 7.416% |
| Decode `mx.eval` | 15.302028 ms/token | 91.985% |
| Decode model construction | 1.249001 ms/token | 7.508% |
| Decode explicit synchronize | 0.074070 ms/token | 0.445% |
| Decode scalar readback | 0.002019 ms/token | 0.012% |

These are measured public API/host wall envelopes, **not GPU-busy shares, physical idle gaps or recoverable latency**. No physical Metal trace, calibrated bandwidth peak, kernel busy measurement or GPU traffic counter was collected. Physical recovery is UNKNOWN. `mx.eval` contains device execution/progress and waiting; deleting the later explicit synchronize cannot be assumed to recover its 15.3ms wall. Observer overhead perturbs construction and the whole request; none of these figures is an accepted speedup or an additive exact transport decomposition. Since the canonical gate collected zero client arms, fresh native-versus-HTTP attribution and streaming-flush/terminal-delivery profiling remain incomplete. Historical HTTP numbers are not substituted.

The instrumented native suite generated 211 tokens including EOS and constructed 227 model calls: sixteen N−1 prefixes plus 211 one-token calls. Measured call accounting gives **5,908 selected complete decoder-block invocations** and **448 public block fallbacks** for multi-token prefixes. There were 2,019 local compiled-norm wrapper calls and 896 local compiled-RoPE wrapper calls; the selected complete block contains its own norm/RoPE arithmetic. These Python construction counts include lazily dead work and are not executed kernel counts. No complete decode-step compiler is selected: embedding, final norm/tied head, layer loop/state publication, argmax and generation remain outside the block. Installed MLX fast SDPA and matmul are the backend consumers.

Actual BF16 projection weights are Q[2048,1024], K/V[1024,1024], O[1024,2048], gate/up[3072,1024], down[1024,3072], and tied vocabulary head[151936,1024]. Selected block attention constructs Q[1,16,1,128], full-capacity K/V[1,8,256,128] and a dynamic boolean mask[1,1,1,256]. Prefix shapes are [1,P−1,1024], with P30–88; the installed public attention path uses the live prefix context and causal mask. Ordered norms compute FP32 variance/weight multiply and cast back to BF16; residuals retain BF16 boundaries. The target uses default execution by source; an exact stream identity/physical timeline was not measured.

All sixteen diagnostic requests allocate 28 fresh native KV pairs, **448 initial cache allocations in total**, capacity256, and **zero capacity growths**. All 896 full arrays and offsets compare exactly against the plain same-source run. Python array replacement/publication does not establish a physical copy. Request state is owned by Session; there is no cross-request KV/prompt reuse. Position-only RoPE tables remain at1024 rows for every case; FP32 norm weights and compiled bodies are already memoized. Matching instrumented calls after their plain call show no additional observed Python body retraces; cold/per-shape traces during unobserved plain calls remain UNKNOWN. Preparation took 3569.549ms including observed install/parity/import work; model load was0.457087s, outside request timing. Native MLX peak was1,380,701,416bytes; ordinary runner close drained and cleared cache, leaving2,097,528 active bytes/0cached. These counters are not a no-swap qualification and do not measure physical storage traffic.

Memory/reuse was consulted before measurement: `recipes/INDEX.md`, EXPERIENCE.md, and the current controller SOURCE-ASSESSMENT/OBJECTIVE/PLAN/common coverage. Advisory recipes `compile-fusion-of-parity-mandated-seams`, `residual-add-norm-fusion` and `decode-retirement-overlap-device-feedback` informed preserving selected local/block compilation, skipping previously rejected unchanged residual/full-step/attention confirmations, and distinguishing physical idle-gap evidence from a synchronized wall envelope. The task binds recipe_ids none; recipe_outcomes none, no draft or source edit. The repository profiling skill was read and applied at the appropriate MLX native-wall altitude. CUDA Qwen3 profile/nsys/ncu commands were not applicable to this fixed M4 target.

Two distinct later hypotheses are documented for the manager, without a trial or self-dispatch:

1. An engine-owned device-token feedback schedule might hide an **exposed** observation/delivery/construction gap. The measured scalar itself is only about2 microseconds and the observer's construction envelope is about1.25ms; neither proves such a physical gap exists. Falsify with a physical consumer timeline or a new fully qualified source-bound normal-EOS client study including terminal drain and short-answer guards. Preserve teacher forcing, rollback and cache offsets; do not redraw the old full-step implementation.
2. One-pass prompt processing might remove the separately traversed final-token boundary. Its current observer wall is about16.73ms after an approximately31.01ms prefix boundary, but this is an upper observation envelope, not predicted savings: changed geometry and newly live prefix computations can offset it. The prefix's unused final norm/head are already lazy-dead; there is no measured full-L head saving to claim. Falsify on complete real-question language gates, state/append/fallback checks and prospective paired client TTFT/E2E evidence. The present KV equality compares the unchanged schedule only and does not qualify such a candidate.

Local compilation, block compilation, host/state/preparation and prefill now have bounded source/native observations. Full-step recovery, physical backend attribution, client transport/streaming exposure, all forty A/A arms and independent confirmation remain pending. Batching/concurrency changes, reused request KV and reduced precision would change this fixed B1/fresh-KV/BF16 workload. No common-floor saturation or scientific closure is claimed. This terminal outcome should be archived with the resource/startup failures and entire evidence; only the manager may establish new resource conditions and dispatch a new task. Worker handoff must report HANDOFF READY before the TUI completion marker.

TASK-DONE qwen-realqa-baseline-profile-aa
