---
slug: m4-joint-qk-norm-rope
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none in retained source
metric_name: synchronized_decode_ms_per_token
metric_before: 16.943603669310182
metric_after: 16.995601708655645
metric_direction: lower
metric_level: L2
cell: m4-bf16-p512-o128
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: qk-norm-rope-fusion-under-graph=DID_NOT_HOLD;cross-backend-norm-rope-cast-parity=HELD
direction_id: m4-joint-qk-norm-rope
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Three numerical-gate-correct joint QK norm RoPE candidates each have only two of five positive paired gains and miss the all-positive one-percent rule; accepted compiled seams retained.
direction_evidence: RESULT.md,runs/m4-joint-qk-norm-rope/consumers.json,runs/m4-joint-qk-norm-rope/trial3/paired.json,runs/m4-joint-qk-norm-rope/final-gate.log,runs/m4-joint-qk-norm-rope/semantic-review-check.log
direction_reopen_trigger: Changed measured complete-consumer or in-engine scheduling recovery on the accepted BF16 M4 path sufficient to pass the same prospectively fixed paired/noise rule.
summary: Three numerical-gate-correct joint QK norm RoPE candidates each have only two of five positive paired gains and miss the all-positive one-percent rule; accepted compiled seams retained.
---

# Result: joint BF16 Q/K norm and RoPE on M4

STOP. All three candidate paths pass the unchanged bilingual numerical gate, but none passes the prospectively fixed paired latency rule. Restore the exact dispatch-base executable path; only a module-level STOP verdict annotation is committed. The source-bound final gate and semantic review qualify that retained accepted implementation, not the rejected prototypes.

## Contract and environment

Machine contract v2 has no legacy warnings or unknown parameters. Exact dispatch base `f9bc6092bff8cc8ed0192c4042d3785f299fa031/fusion`. Qwen/Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`; Apple M4 GPU, 16 GiB unified memory, BF16; B1/P512/O128, max context 2048, greedy non-thinking. The earlier compiled-seam WIN is retained and never counted again.

Registered command: `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`. Negative control adds `--negative-control`. Every arm has two warmups, five timing samples, and 127 synchronized post-prefill decode calls. ENABLE requires all five paired gains >0 and median gain >=1%; WIN additionally requires median >=5%. No substrate-only ENABLE. No anchor selection or repeated session to cross a label.

Pinned venv `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`; checkpoint `/Users/haiyan-mini/Downloads/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`; TMPDIR `/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/`. No installs, downloads, stock-package mutation, quantization, dependency change, CUDA vendor probe or alternate GPU inspection. Dispatch-owned `CUDA_VISIBLE_DEVICES=0` remained unchanged. This target uses Metal; CUDA broker job IDs are not applicable. All model-bearing commands used `orchestrate.lock_run` and `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`; each paired session held one continuous lock across all ten arms. Trusted semantic collection held its own lock without nesting.

## Memory and evidence before edits

Read PHILOSOPHY, ARCHITECTURE, .task-contract.json, TASK, profiling skill, recipes/INDEX.md, both declared recipes, current EXPERIENCE ledger, and trusted campaign after-projection/RESULT.md and QK-REUSE.md. The task worktree ledger is a substrate stub; the trusted campaign ledger supplies the independently archived compilation WIN and residual/projection STOPs. Their six unchanged rejected implementations were excluded. The full W8 installer was never invoked.

Initial immutable baseline gate: 220/222 overall, Chinese 108/109, English 112/113; samples `[19.340452755895107, 19.624445866146004, 19.7933674488328, 19.36441798422643, 19.42293405510837]`, median 19.422934055 ms/token; peak 1798520916 bytes. This unpaired observation is not a latency anchor.

Fresh protected profile (`python -m enginetailor.models.mlx.profile --mlx-variant=fusion --output runs/m4-joint-qk-norm-rope/base-profile.json`) on the exact source reports synchronized median 19.615838 ms/token. Top barriered diagnostic wall roles: scheduling 10.095724 ms/token (50.28%), synchronization wait 7.866612 (39.18%), graph build 2.109615 (10.51%). Host/control zero-cost ceiling 12.212703 ms/token (60.82%) excludes wait. These are coarse perturbative wall roles, not Q/K GPU-busy attribution, additive recovery or calibrated bandwidth. The profiler legacy M1 target text is not actual hardware; live mx.device_info identifies Apple M4/applegpu_g16g.

Actual projected BF16 Q/K rows were captured at layers 0,14,27 and cache offsets 512,575,638. Baseline includes reshapes, four accepted compiled norm/rotation seam calls and accepted table slices. Joined probes include shape/state eligibility, memo/table lookup, reshapes, fallback routing and low-level consumer. The integration wrapper additionally checks model geometry and tensor dtype/shape; its full overhead is included in all E2E arms. All nine Metal and compiled probe pairs match BF16 bits exactly. All local five-sample arrays and host-build samples remain in consumers.json.

| Layer | Offset | Accepted consumer ms | Metal consumer ms | Compiled consumer ms | All exact |
|---:|---:|---:|---:|---:|---|
| 0 | 512 | 0.567406200 | 0.592568800 | 0.253958400 | yes |
| 0 | 575 | 0.339581300 | 0.220889550 | 0.275735550 | yes |
| 0 | 638 | 0.253570750 | 0.205122900 | 0.239206250 | yes |
| 14 | 512 | 0.252187600 | 0.198285350 | 0.266791700 | yes |
| 14 | 575 | 0.326227000 | 0.195674900 | 0.292479050 | yes |
| 14 | 638 | 0.364618850 | 0.209802100 | 0.516993650 | yes |
| 27 | 512 | 0.561679150 | 0.247689500 | 0.283543850 | yes |
| 27 | 575 | 0.308535450 | 0.189849850 | 0.540116700 | yes |
| 27 | 638 | 0.617877000 | 0.186127100 | 0.622995850 | yes |

Diagnostic Attention lazy-build median sum across 28 layers: 1.283460000 ms; peak 1798520480 bytes. Local synchronized consumer walls include command submission and waits, are noisy and not additive over 28 layers. Prefill/warmup materialization is not claimed as new steady recovery. MLX DOT graphs count 26 accepted primitive nodes, five Metal nodes (two reshape, two table slices, one CustomKernel), and 24 compiled-join nodes. Primitive nodes are not exact Metal launches. Full DOTs and consumer-graphs.json are retained.

## Hypotheses and trials

Trial 1 reused only the existing fixed TG256/head-dim128 Metal Q/K consumer and unmodified helpers, with per-instance Attention dispatch and complete accepted fallback. It preserves Q/K/V projections, BF16 rows, cached FP32 norm weights, normalized BF16 rounding before BF16 rotate-half/multiply/add, SDPA/output projection, masks, cache offset/update order and rollout synchronization. Falsifiable claim: the graph reduction transfers into all-positive >=1% median paired synchronized decode gain with unchanged quality.

Trial 2 compiled one candidate-local joined installed-MLX expression with the same mandatory boundaries, selected because all nine local host-build costs were below the separate calls. Its local wall signs were mixed; that was acknowledged rather than treated as admission. The same quality and paired falsifier applied. decision-record.json records prospectively selected levers and dispositions.

A bounded subsequent probe compared direct memo/table routing around the same Metal kernel. It avoids the temporary routing dictionary and generator checks while retaining actual shape/dtype/epsilon/offset/table coverage decisions. Complete local samples are in lean-consumers.json.

| Layer | Offset | Accepted ms | Lean Metal ms | Accepted build ms | Lean build ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 512 | 0.225487500 | 0.190625100 | 0.014527000 | 0.012652150 |
| 0 | 575 | 0.227870800 | 0.171491650 | 0.014374950 | 0.012424850 |
| 0 | 638 | 0.235629200 | 0.195872900 | 0.014722900 | 0.015727100 |
| 14 | 512 | 0.307731000 | 0.227997900 | 0.031197900 | 0.027037350 |
| 14 | 575 | 0.244497950 | 0.185814600 | 0.015722850 | 0.013014500 |
| 14 | 638 | 0.236922850 | 0.183889600 | 0.015597950 | 0.013083350 |
| 27 | 512 | 0.231610550 | 0.178047900 | 0.016229400 | 0.013662550 |
| 27 | 575 | 0.237872850 | 0.169327100 | 0.015560450 | 0.013006200 |
| 27 | 638 | 0.239208350 | 0.170148000 | 0.015527200 | 0.013233250 |

Trial 3 reused the same fixed Metal kernel with direct accepted memo/table routing, selected prospectively because all nine lean probe walls were faster, eight of nine host builds were faster, and all BF16 outputs were exact. Median observed host-build delta was 0.0025146 ms; this was not multiplied by layer count into a promised gain. Integrated projection/memo/dtype guards are additionally included in the full registered E2E arms. The third trial was the final candidate slot.

## Complete paired gate evidence

Each A is the exact immutable dispatch-base file and B the preserved trial file, while other executable source stays fixed. Every arm/restoration is followed by smoke. HEAD during trials is dispatch base; the exact working-file SHA256, gate source provenance, UTC start/finish timestamps and logs bind each arm. Orders are AB/BA/AB/BA/AB. Gains are 100*(A_median-B_median)/A_median. All arms retain complete per-question counts and peak-memory fields in raw logs and paired.json. Ratios of aggregated arm medians are reported separately and never substitute for median paired gain.

### Trial 1

Session 2026-10-02T14:49:30.491034+00:00 through 2026-10-02T14:55:22.113921+00:00; HEAD `f9bc6092bff8cc8ed0192c4042d3785f299fa031`. A SHA256 `d2e74d40a5e457f4c4946fc67b48bb3686ed0dc3199186d7b9ce9b5a649c5e49`, B SHA256 `98d3e5e5436f13f48bcc2308ab5023cd7add87279e99872842e4aa043ca53731`. Full source and diff: trial1/candidate-source.txt and candidate.diff.

Median paired gain -0.234240939%; 2/5 positive. Median arm medians 16.959714236 -> 16.873449803 ms/token. Ratio of aggregated arm medians gain 0.508643199%. ENABLE rule met: False; WIN rule met: False.

| Block | Order | Paired gain % |
|---:|---|---:|
| 1 | AB | -1.306270369 |
| 2 | BA | 0.517676673 |
| 3 | AB | 3.308815640 |
| 4 | BA | -1.810289865 |
| 5 | AB | -0.234240939 |

| Block | Arm | Five samples ms/token | Median | Peak bytes | Quality agree/total |
|---:|---|---|---:|---:|---|
| 1 | A | `[16.757402559058278, 16.470211291325683, 16.589579070884117, 16.792926511784106, 16.857727685046985]` | 16.757402559 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 1 | B | `[17.30947834648115, 16.71681759055034, 17.047566929135442, 16.976299543305178, 16.693412732297652]` | 16.976299543 | 1798520900 | 220/222 (zh 108/109, en 112/113) |
| 2 | B | `[16.6218645039565, 16.873449803137277, 17.34796226773192, 17.02522506299621, 16.4799061732176]` | 16.873449803 | 1798520900 | 220/222 (zh 108/109, en 112/113) |
| 2 | A | `[16.961254259828326, 16.910048881896284, 16.9123779527667, 17.32957381891466, 17.004104330706067]` | 16.961254260 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 3 | A | `[17.076743440937452, 16.974169944903874, 16.959714236196934, 16.65242979526208, 16.925386157486997]` | 16.959714236 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 3 | B | `[16.335896653549216, 16.39854855903385, 16.73978870865998, 16.208807740146916, 16.821904850391054]` | 16.398548559 | 1798520900 | 220/222 (zh 108/109, en 112/113) |
| 4 | B | `[17.210264110234867, 16.350100393695563, 16.808268047247484, 16.54882742519748, 16.778899606311093]` | 16.778899606 | 1798520900 | 220/222 (zh 108/109, en 112/113) |
| 4 | A | `[16.891786086632674, 16.480553811017284, 16.912747700805234, 16.464824803168042, 16.43782611023112]` | 16.480553811 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 5 | A | `[17.076245078746656, 16.930586283477197, 17.024573818899647, 16.997318897644053, 17.01928870866463]` | 17.019288709 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 5 | B | `[16.534619425178466, 17.059154850400994, 17.004983267703555, 17.059239826768298, 17.35151082676731]` | 17.059154850 | 1798520900 | 220/222 (zh 108/109, en 112/113) |

### Trial 2

Session 2026-10-02T15:03:36.927253+00:00 through 2026-10-02T15:09:27.874845+00:00; HEAD `f9bc6092bff8cc8ed0192c4042d3785f299fa031`. A SHA256 `d2e74d40a5e457f4c4946fc67b48bb3686ed0dc3199186d7b9ce9b5a649c5e49`, B SHA256 `2dadb7d29f8c17ffc9ae158960f63dabace22ae7a78946927cafcb33158f5f28`. Full source and diff: trial2/candidate-source.txt and candidate.diff.

Median paired gain -0.098437851%; 2/5 positive. Median arm medians 16.948841866 -> 17.061661087 ms/token. Ratio of aggregated arm medians gain -0.665645602%. ENABLE rule met: False; WIN rule met: False.

| Block | Order | Paired gain % |
|---:|---|---:|
| 1 | AB | -2.557184297 |
| 2 | BA | 0.317403452 |
| 3 | AB | -0.098437851 |
| 4 | BA | 0.179034703 |
| 5 | AB | -0.665645602 |

| Block | Arm | Five samples ms/token | Median | Peak bytes | Quality agree/total |
|---:|---|---|---:|---:|---|
| 1 | A | `[16.189584314980586, 16.496894362187344, 16.68574934646897, 16.835918307087134, 16.922878606287775]` | 16.685749346 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 1 | B | `[17.161922897635016, 17.02623786612695, 17.077277889758243, 17.211502952762196, 17.112434708662736]` | 17.112434709 | 1798521124 | 220/222 (zh 108/109, en 112/113) |
| 2 | B | `[17.324012141710508, 16.71776837797301, 17.269847110239468, 16.925788385830003, 17.11288319685676]` | 17.112883197 | 1798521124 | 220/222 (zh 108/109, en 112/113) |
| 2 | A | `[17.167373031487102, 17.06330348031942, 17.080308070873127, 17.271432409433768, 17.235713582672684]` | 17.167373031 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 3 | A | `[17.006423228355462, 17.096532149602226, 17.024927165354217, 17.022803480329916, 16.900012795289744]` | 17.022803480 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 3 | B | `[16.81420964568255, 17.17572047242915, 16.966147637776167, 17.039560362195694, 17.178793637810493]` | 17.039560362 | 1798521124 | 220/222 (zh 108/109, en 112/113) |
| 4 | B | `[17.103570535427004, 16.67781102362888, 16.719029527555143, 16.57606233857223, 16.849380251982453]` | 16.719029528 | 1798521124 | 220/222 (zh 108/109, en 112/113) |
| 4 | A | `[17.03319947243765, 16.7334983622042, 16.6096295984384, 16.74901607873649, 16.93200066140381]` | 16.749016079 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 5 | A | `[17.017847110234765, 16.948841866147045, 16.660192913386567, 16.98228215745913, 16.44011679526893]` | 16.948841866 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 5 | B | `[17.112512133846437, 17.06166108662843, 17.010708330718177, 17.15729888188277, 16.946775267713274]` | 17.061661087 | 1798521124 | 220/222 (zh 108/109, en 112/113) |

### Trial 3

Session 2026-10-02T15:11:19.903071+00:00 through 2026-10-02T15:17:10.738458+00:00; HEAD `f9bc6092bff8cc8ed0192c4042d3785f299fa031`. A SHA256 `d2e74d40a5e457f4c4946fc67b48bb3686ed0dc3199186d7b9ce9b5a649c5e49`, B SHA256 `15b4d81178c2336bd2de288a01d2f3dec591f15bc07b825e3dda24f2e51843fd`. Full source and diff: trial3/candidate-source.txt and candidate.diff.

Median paired gain -0.733444361%; 2/5 positive. Median arm medians 16.943603669 -> 16.995601709 ms/token. Ratio of aggregated arm medians gain -0.306888903%. ENABLE rule met: False; WIN rule met: False.

| Block | Order | Paired gain % |
|---:|---|---:|
| 1 | AB | -3.018042082 |
| 2 | BA | -0.733444361 |
| 3 | AB | -0.978298176 |
| 4 | BA | 0.581538409 |
| 5 | AB | 1.954991804 |

| Block | Arm | Five samples ms/token | Median | Peak bytes | Quality agree/total |
|---:|---|---|---:|---:|---|
| 1 | A | `[16.763506236209537, 17.028296582664797, 16.407880582674828, 16.392073165353775, 16.66244488190809]` | 16.662444882 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 1 | B | `[17.165324480321413, 16.74789009450437, 17.181146653542317, 16.71241535432201, 17.20245964565052]` | 17.165324480 | 1798520900 | 220/222 (zh 108/109, en 112/113) |
| 2 | B | `[17.27557381890956, 17.250694228346756, 16.44921620474032, 17.362581692904364, 17.056324149604098]` | 17.250694228 | 1798520900 | 220/222 (zh 108/109, en 112/113) |
| 2 | A | `[17.12509121258393, 17.040881889765235, 17.1406089212387, 16.950590220468136, 17.134153874000667]` | 17.125091213 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 3 | A | `[16.613663708651117, 16.566558070871547, 16.844928480318554, 16.830944881889526, 16.98973064567398]` | 16.830944882 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 3 | B | `[17.319604330723664, 16.995601708655645, 16.588381236226812, 16.896690614183488, 17.092226047250332]` | 16.995601709 | 1798520900 | 220/222 (zh 108/109, en 112/113) |
| 4 | B | `[16.4801574803249, 16.85993635434475, 16.464734251956283, 16.84886679530197, 17.092413716540694]` | 16.848866795 | 1798520900 | 220/222 (zh 108/109, en 112/113) |
| 4 | A | `[17.10495046455886, 16.904281818903304, 17.001336614178964, 16.781507543295962, 16.94742256692312]` | 16.947422567 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 5 | A | `[16.943603669310182, 17.076658795282473, 16.940272637803563, 17.245376314943808, 16.82919356694118]` | 16.943603669 | 1798520916 | 220/222 (zh 108/109, en 112/113) |
| 5 | B | `[16.801482937020282, 17.09810859842481, 16.61235760631224, 16.081438314974697, 16.488928803146266]` | 16.612357606 | 1798520900 | 220/222 (zh 108/109, en 112/113) |

## Retained source and final authority

Final worker HEAD `2f703f101741ed30ab5c1a53bdd24d9a164c9506`, candidate_fusion.py SHA256 `e54eb5405ce42d05c3864742852ed73024a33d6c63293f6fa840a4be5ac3bf56`. Only the module-level verdict docstring differs from dispatch base. runtime-restoration.json proves the complete executable AST is identical after removing the module docstring. No rejected variant or inactive routine-reject code remains live.

Final configured gate GATE PASS: aggregate 220/222, zh 108/109, en 112/113. Samples `[16.65722966137091, 16.525193244114785, 16.80122277160646, 16.47296522045737, 16.647557417303414]`, median 16.647557417 ms/token, peak 1798520916 bytes. This final unpaired number does not establish a speedup. Corrupted control CONTROL PASS: aggregate 0/222, zh 0/109, en 0/113. final-gate.log and final-control.log retain all sixteen counts. Final guard PASS and smoke PASS; only the permitted candidate file is committed.

## Source-bound full-answer review

Ran trusted `/Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/semantic_compare.py` after the final source commit, with exact original `2187626ed736bf0e5aa41369e69228b080f20f92/public`, final HEAD/fusion, pinned snapshot and explicit frozen `--reference "$ENGINETAILOR_SEMANTIC_REFERENCE"`. Final collection is in runs/m4-joint-qk-norm-rope/semantic/final/. The first collection attempt encountered the worker final gate holding the nonwaiting Metal lock; its failure record is retained and no outputs were overwritten or deleted. Collection was rerun once in the fresh final directory after the gate/control completed. All sixteen complete raw answer pairs, token IDs and finish records were read. review.json retains complete source-bound case coverage and reviewer analysis; trusted --check-review reports SEMANTIC REVIEW ACCEPTED. The final review qualifies only the retained source, not rejected prototypes.

All sixteen complete final answers, token streams and finish records match the frozen original exactly. There are no changed answer pairs or newly introduced semantic errors; unchanged original model mistakes are preserved. This final review does not qualify any rejected trial.

## Recipe outcomes and direction

qk-norm-rope-fusion-under-graph=DID_NOT_HOLD: the recipe required measuring complete-consumer and E2E effects rather than inferring gain from graph/launch reductions. The actual BF16 M4 consumer existed and was exact; disposition follows the prospective paired rule. CUDA/SGL APIs and earlier W8/M1 product timings were not transferred as target evidence.

cross-backend-norm-rope-cast-parity=HELD: FP32 reduction and weighted norm followed by mandatory BF16 normalized rows and accepted BF16 rotation were preserved. All local seams were exact and the full bilingual numerical counts stayed at the accepted baseline. This arithmetic lesson changed both candidate bodies and excluded formula-only shortcuts.

No new recipe is drafted: the outcome reinforces the existing conditional fusion recipe's need for complete-consumer and E2E measurement, without establishing a new transferable hardware mechanism. Manager curation can append this BF16 M4 transfer to the existing recipe. A graph-node reduction and local synchronized speedup were insufficient to establish a stable integrated gain; the measurements do not isolate a hardware impossibility or a unique cause of the failure.

Direction is TESTED_STOP, not abandoned. Reopen only with changed measured complete-consumer or in-engine scheduling recovery on the then-accepted BF16 M4 path sufficient to survive the same paired/noise rule, or a materially changed implementation/toolchain precondition. No routine next task is self-dispatched and no campaign status/ref is changed.

## Budget and delivery

Task start 2026-10-02T14:44:38+00:00; report built 2026-10-02T15:32:38.980352+00:00; elapsed 48.016 minutes of the fixed 60-minute budget. 3 candidate trials of at most three; no self-dispatch, environment repair or budget extension. All prototypes, samples, source hashes, raw logs and semantic evidence are preserved for supervisor archival. RESULT.md and runs/** are orchestrator-owned uncommitted artifacts. HANDOFF READY is required before the TUI completion marker.

TASK-DONE m4-joint-qk-norm-rope
