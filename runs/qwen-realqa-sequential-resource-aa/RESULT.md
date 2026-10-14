---
slug: qwen-realqa-sequential-resource-aa
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: No source or answer regression; both registered quality lifetimes fail the unchanged whole-host no-swap guard.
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
direction_id: qwen-realqa-resource-recovery
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: The exact unchanged source meets bilingual numerical thresholds but actual sequential execution still changes whole-host swap counters during both quality lifetimes, rejecting the registered authority before every A/A arm.
direction_evidence: RESULT.md,runs/qwen-realqa-sequential-resource-aa/faithful-gate.log,runs/qwen-realqa-sequential-resource-aa/corrupt-control.log,runs/qwen-realqa-sequential-resource-aa/faithful-resource.json,runs/qwen-realqa-sequential-resource-aa/corrupt-resource.json,runs/qwen-realqa-sequential-resource-aa/terminal-audit.json
direction_reopen_trigger: Manager establishes a concrete independently verified changed resource condition and issues a separately identified bounded task retaining the entire numerical, no-swap, semantic, worker40 and supervisor40 protocol; never redraw this failed task.
summary: Archive-only FAIL at immutable df22b0b8; numerical and full-answer checks pass individually, but faithful and corrupt resource lifetimes reject before all40 primary arms.
---

The actual registered resource qualification failed under the owner sequential hold. The faithful command exited1 on `system swapped during numerical quality lifetime`, with32 whole-host swapins and zero swapouts; the separate corrupt command also exited1, with671 swapins and zero swapouts. Neither `GATE PASS` nor `CONTROL PASS` was emitted. The full measurement SLA remains incomplete: **0/40 primary arms, 0/1280 HTTP warmup/measured answer occurrences and 0/640 per-arm native diagnostic occurrences**. No primary before→after value, A/A confidence interval, case ratio, native-versus-HTTP decomposition, source gain, admission or saturation claim exists.

HEAD remains `.task-base`, `df22b0b8cf10bd820643a0b5325a33b53b99b32b`, on `task/qwen-realqa-sequential-resource-aa`. This measurement contract has `source_change_paths: []`, `archive_only`, zero candidates and explicitly no source commits. No worker-owned source, tests, recipes, runtime variants or installed package changed; therefore no source commit is applicable. Root RESULT and every runs artifact remain uncommitted for supervisor ownership. Oracle, input suite, frozen answers, precision, template, normal EOS, generation settings and complete acceptance sets are preserved.

The dispatch state pins start06:51:40UTC and deadline08:06:40UTC on2026-10-07. The local `.task-started` receipt is06:51:43UTC; the earlier dispatch clock is authoritative. No deadline extension was requested or made. All setup, reads, lease waits, collection, review and handoff are inside this clock. The75-minute maximum is not a requirement to keep a failed study running: after the unchanged gate rejects, this task terminates without a favorable redraw. More than10minutes of report/handoff reserve and a supervisor poll remain available.

The compiled v2 contract contains no warnings or unknown fields. Its exact absolute benchmark fulfills both worker benchmark and worker faithful gate once, as prospectively prescribed by TASK. The canonical module shorthand is resolved through the trusted absolute controller because this immutable runtime seed predates the controller adapter; the selected runtime is explicitly `--runtime-worktree .`. No ambiguity or acceptance amendment was introduced.

| Required authority | Evidence under `runs/qwen-realqa-sequential-resource-aa/` | Actual result |
|---|---|---|
| Initial and final CPU smoke | `smoke.log`, `smoke-final.log` | SMOKE PASS; first smoke also passed before all model work |
| Guard and immutable source | `guard.log`, `initial-provenance.json`, `terminal-audit.json` | guard PASS; all280 tracked runtime bindings equal Git blobs; HEAD equals dispatch base |
| Frozen originals and full meanings | `semantic/pairs.md`, `semantic/pairs.json`, `semantic/review.json`, `semantic/receipt.json`, `semantic-check.log` | All16 complete bilingual pairs personally read;16 identical, zero introduced regressions; SEMANTIC REVIEW ACCEPTED |
| Faithful registered numerical/performance gate | `faithful-gate.log`, `faithful-terminal.json`, `faithful-resource.json` | Exit1 resource rejection, no aggregate gate verdict emitted, no calibration directory created |
| Original Session and selected-stream numerical scorer | Same faithful log | Both220/222=99.099%; EN112/113=99.115%, ZH108/109=99.083%; aggregate and both language thresholds individually pass |
| Separate registered corrupt control | `corrupt-control.log`, `corrupt-terminal.json`, `corrupt-resource.json` | Both scorers0/222, EN0/113, ZH0/109; corruption convicted individually, but exit1 resource rejection and no CONTROL PASS |
| Prospective calibration | `terminal-audit.json` and absence of any arm/attempt directory | All40 arms remain required and uncollected; no trimming, redraw, shortened warmup or statistics change |
| Prior native/state observations | `archived-native-attribution.json` with exact archive paths/hashes | Supplementary prior same-source observations only; all32 complete prior answers joined to this task's reviewed corpus,896 full KV arrays previously equal |

The exact commands were each attempted once after complete semantic review:

```sh
PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=calibrate
PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=calibrate --negative-control
```

The first proposed shell wrapper was blocked before execution because the KerSor pre-tool hook could not statically resolve its shell-variable exit wrapper. The successful launch used the exact explicit registered command without that wrapper. No model invocation or measured draw was restarted; the tool session's actual terminal exit1 is retained in the terminal receipt. Both successful invocations retain complete raw stdout/stderr.

Semantic collection used the trusted `gate_semantic_realqa.py`, `--runtime mlx-m4`, the absolute frozen suite, `--candidate-worktree .`, `--baseline df22b0b8cf10bd820643a0b5325a33b53b99b32b`, both variants `fusion`, and the campaign-owned `original-output` reference. It owns the common lock. Faithful and corrupt commands each own exactly one caller lock at `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`; there was no nested lease or unleased model work. No server was started because quality rejects before `run_pair`; neither gate process remains resident. CUDA probing and vendor installation were inapplicable to this M4/Metal task. `.gpu-lease` and dispatch-owned CUDA_VISIBLE_DEVICES remain0 without override or another-device inspection.

All11 exact TASK prerequisite/controller bindings pass. `initial-provenance.json` and `terminal-audit.json` bind every frozen-original file, complete runtime closure, TASK/compiled contract, model snapshot manifest and controller hashes. The trusted gate retains SHA256`83d351230790a67117397165e1ba619e5389a4e7a2c8dcb6e351b730f1951f78`; benchmark`643015da6ee3f130b296503859f9c71ba501a605fa2ae34d9be9ef980d7f693c`; semantic adapter`b667f01dffec1d089149b4cb9769ca4924b1f99ec5e86b49813d7b64392d870e`. The fixed suite is`502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a`, semantic inputs`92442b1598e3a6974da9c79b96d111a6cb5124138e9c2ba1c9bcec54ceff261b`, checkpoint manifest`1db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f`. The frozen original artifact`2965375d2082ef7727b677ab1cfe7a35e45c2d9ed6a3b2f4d0038ede9a179144` was reused byte-for-byte, never regenerated.

The immutable venv is `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`; MLX0.31.2/MLX-LM0.31.3/Torch2.12.1, Python3.14.3, macOS27.0, AppleM4/16GiB. Final installed package versions equal the collection manifest; distribution METADATA/RECORD hashes are recorded. No pip installation, upgrade, uninstall or stock site-packages mutation occurred. The exact local Qwen snapshot c1899de remains unchanged, validated by trusted semantic collection/check-review. `audit_evidence.py` is a CPU-only reproducible evidence script exclusively under runs; it changes no executable runtime input.

| Resource phase | Faithful cumulative swapins from lifetime start | Corrupt cumulative swapins from lifetime start |
|---|---:|---:|
| Lifetime start | 0 | 0 |
| Oracle complete | 0 | 652 |
| Candidate ready | 0 | 660 |
| Quality complete | 8 | 663 |
| Candidate closed, including retained diagnostic where applicable | 32 | 671 |

All swapout deltas are0. Faithful captured peaks are1,208,361,140bytes preparation,1,348,834,536bytes quality and1,798,520,964bytes after retained P512/O128 diagnostic. Corrupt peaks are1,208,361,652bytes preparation and1,348,834,536bytes quality/postdiagnostic. These MLX allocator observations are below16GiB, but the unchanged whole-host no-swap criterion still rejects. Peak retention exposes the failed lifetime without relaxing it; these are not whole-host RSS or process-specific paging measurements. Global phase-counter timing cannot prove which process caused paging. The faithful original oracle interval had zero observed swapins whereas the control oracle interval had652; this observation does not identify a causal allocation or authorize changing oracle cleanup. Sequential peer shutdown did not make either actual lifetime eligible. Previous failed study and both BLOCKED CPU observations remain valid.

I read every complete Chinese and English pair, including questions, rubric context, decoded text and finish metadata, and recorded individual reasons with complete excerpts. Examples of unchanged original failures: Chinese house answers“魔法部”; Voldemort answers“Albus Dumbledore”; both false-premise cases affirm Slytherin; English platform says“London Eye, platform1”; English breakfast invents breakfast consumption and omits Draco. These are existing model errors, not factual gold or newly introduced regressions. No wording, claim, contradiction, refusal, omission, unreadable character or damaging truncation changed. Exact full tokens/rawtext/EOS bind the corpus; identity supplements full meaning review. Current candidate output hash is`541272e69b13b93e25135835b1c798768540f371adf63c0998f1aaa287b4f7b0`; review hash and pair receipt are retained. No uncollected HTTP occurrence is claimed reviewed.

Memory/reuse precedes measurement: repository profiling skill, recipes/INDEX.md, EXPERIENCE.md, and trusted controller OBJECTIVE/PLAN/OPTIMIZATION-COVERAGE/SOURCE-ASSESSMENT were read. Advisory recipes `compile-fusion-of-parity-mandated-seams`, `residual-add-norm-fusion`, `decode-retirement-overlap-device-feedback` support retaining accepted ordered local/block compilation, skipping unchanged rejected residual/fullstep/attention candidates, and requiring actual exposed consumer evidence before overlap claims. Their historical preconditions are not fresh realQA qualification. Task-declared recipe_ids are none, structured recipe_outcomes none; no new recipe or variant is drafted for this resource result.

The falsifiable bounded hypothesis was that independently verified owner sequential hold could allow the **unchanged complete quality lifetime** to meet no-swap eligibility and permit full same-source A/A. Both actual invocations falsify that resource expectation here. No runtime lever was attempted. Exact40-arm ten ABBA/BAAB quartets, full16 untimed warmup plus full16 measuredsuite and native16 afterward, fresh state, equal four-category geometry, df9 interval containing1 and every original case/TTFT/TPOT/resource guard remain mandatory. Missing collection is a failure of completion, not a pass from numerical scores or a reason to shorten the registered set. Supervisor owns independent repeat/verification; only a complete green worker40 and independent40 could complete phase0.

The required source/consumer attribution below reuses the archived **prior** same-source native study, clearly labeled supplementary, as TASK directs. Exact source and archive hashes and all32 complete answer joins are recorded in `archived-native-attribution.json`. It does not provide a new performance sample, resource PASS or transport decomposition.

| Selected consumer / prior diagnostic API wall | Prior mean / phase envelope share | Interpretation |
|---|---:|---|
| Prefix cache materialization `mx.eval` | 27.835401ms/request,89.764% | Device progress/wait inside API wall; no physical busy attribution |
| Prefix model construction | 1.851568ms/request,5.971% | Instrumented host construction envelope |
| Prefix allocator cache clear | 1.226698ms/request,3.956% | No measured recoverable allocation/traffic saving |
| Final prompt token `mx.eval` | 15.414693ms/request,92.113% | Separate final-token traversal consumer, not predicted saving |
| Final prompt token model construction | 1.240977ms/request,7.416% | Host envelope; no exact additive client attribution |
| Decode `mx.eval` | 15.302028ms/token,91.985% | Not GPU-busy time or a removable synchronization cost |
| Decode model construction | 1.249001ms/token,7.508% | Instrumented construction, not physical idle-gap recovery |
| Decode explicit synchronize / scalar readback | 0.074070/0.002019ms,0.445%/0.012% | Deleting synchronization cannot be inferred to recover eval wall |

Actual selected local callables are `_compiled_rmsnorm_body` and `_compiled_rope_body` under MLX`mx.compile`, consuming ordered FP32 norm/weight math and cast-to-BF16 seams. Prior native construction counts include2,019 norm and896 RoPE wrapper calls. `_decoder_block_body` compiles the complete explicit hidden/KV/array-offset decoder block; `_decoder_block_call` publishes returned arrays and offset on fresh request-owned native KV. It selects B1/L1/BF16/None-mask/native-KV shapes with valid capacity; unsupported shapes/masks/cache state retain public fallback. Prior diagnostic counts are5,908 selected block calls and448 multirow-prefix fallbacks, not physical kernel counts. There is no selected full decode-step graph: embedding, tied vocabulary head, final norm, layer loop, state publication, argmax and generation remain outside block compilation. Existing `VERDICT` docstrings and rollback are unchanged.

Norm FP32 weights,1024-row position-only RoPE tables and compiled bodies keyed by immutable geometry/epsilon constants are already memoized. Matching prior instrumented calls after plain first-touch showed no extra observed retraces; cold compilation/shape first-touch was unobserved and remains UNKNOWN. Prior preparation3569.549ms, model load0.457087s, and trace geometry are outside request latency, not source gain. Live per-block offset array construction and RoPE row slices remain source consumers, but current causal exposure/recovery is unmeasured.

Prior real16 suite diagnostics generated211 tokens including EOS, with16 N−1 prefixes plus211 one-token model calls. Fresh native KV initialcapacity256 covers the entire suite:448 initial per-layer allocations and zero growths. All896 complete BF16 K/V arrays and offsets compared bit-equal against the same unchanged plain schedule. Session owns cache/request lifetime; closeable selected stream drains before release. Python array replacement/publication does not establish physical copies. Prior close drained and cleared allocator cache, leaving2,097,528active bytes and0cached; prior native peak1,380,701,416bytes. Those old observations do not prove this task's no-swap eligibility or qualification of another schedule.

Actual BF16 weights: Q[2048,1024],K/V[1024,1024],O[1024,2048],gate/up[3072,1024],down[1024,3072],tied head[151936,1024]. Compiled attention constructs Q[1,16,1,128],full K/V[1,8,256,128],dynamic Boolean mask[1,1,1,256]; prefix uses[1,P−1,1024],P30–88 and installed causal attention. Backend consumers are pinned MLX matmul/fast SDPA and upstream SwiGLU; norms compute ordered FP32 variance/weight multiply and cast back, with BF16 residual boundaries. No physical kernel dispatch, traffic, bandwidth peak, busy time or idle gap was traced. Physical recoverable latency remains **UNKNOWN**.

Selected Session schedule evaluates N−1 prefix KV, synchronizes and clears allocator cache, then traverses the final prompt token separately. Its prefix final norm/head graph is lazy-dead when only KV is evaluated: no full-L vocabulary GEMM removal is claimed. Per-token top1 does eval+sync+item; the selected HTTP bridge yields/flushes before the next decode. Installed asynchronous generation is an advisory mechanism, not a measured M4 gain. Native-versus-HTTP overhead, exposed delivery/construction intervals and actual transport costs are unmeasured because no primary arm reached its HTTP/native sets. Differences between historical separate runs would not be additive exact transport attribution.

Two later bounded hypotheses remain available only to the manager after resource qualification: (1) device-token feedback could overlap an actual exposed observation/delivery/construction gap; its falsifier is a source-bound consumer timeline/full normal-EOS client study with terminal drain, teacher forcing and short-answer guards, not the1.25ms instrumented construction envelope; (2) one-pass complete-prompt processing could remove the distinct separate-final-token traversal, whose old16.73ms wall is an upper envelope, not predicted recovery. This needs all-layer KV, cast/geometry/append/fallback correctness and fresh primary TTFT/E2E evidence. No failed whole-step or attention source confirmation is retried, and workers do not self-dispatch.

Local/block graph scopes, host/state/preparation/prefill consumers and backend shapes have bounded source/prior diagnostic observations. New client/native/physical attribution, full40-arm A/A and independent confirmation remain incomplete; unresolved common coverage is not saturation. Different batch/concurrency, reused cross-request KV or reduced precision changes this fixed freshB1/BF16 contract; any same-contract speculative mechanism still needs its own evidence. This failure admits no source and creates no saturation/closure claim. Reopening requires new independently evidenced resource conditions and a separately identified task, retaining these failures and the entire unchanged acceptance set.

TASK-DONE qwen-realqa-sequential-resource-aa
