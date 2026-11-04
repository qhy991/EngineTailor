# EngineTailor experience ledger

2026-10-23 — d3-lite M1 Pro MLX ADMITTED_RESEARCH (contended, load <= 4.6): Graft d3-mlx executor and its promoted point ported as enginetailor/models/d3lite (f16 + compile=model + ApxInf GDN eight-lane, conv, RoPE + Graft gdn_fused_prep). Probabilities byte-equal to Graft receipts on 48/48 gate cases for oracle, stock and promoted; gate passed (numerics differ; within budget), worst |dp| 2.51e-2 vs stock 2.32e-2. bench: 12/12 valid blocks, A/A -0.04 % (usable), candidate +25.8 % HL (p 2.4e-4), suite 3529 -> 2808 ms. No registered task gate; the workload is local prompts, not the Jev suite.

Qwen3-TTS-12Hz-1.7B-CustomVoice entries below cover both lanes; the full
table with commits, dead ends and result links is
[docs/research/qwen3-tts/LEDGER.md](docs/research/qwen3-tts/LEDGER.md).
No registered TTS gate exists, so none of them is a qualified engine change.

2026-10-22 — qwen3-tts M1 Pro Graft T2 point in the engine ADMITTED_RESEARCH: whole-frame compile + 944fd18d + fused stock-rounding Predictor q/k norm-RoPE (`--predictor-kernels promoted`). Proposed gate R1-R4 pass, codes differ from stock; bench_mlx 5/5 pairs positive, median +13.56 % (contended). Ledger row 15, branch task/qwen3-tts-m1pro-graft-promoted.

2026-10-15 — qwen3-tts M4 e2e final frontier ADMITTED_RESEARCH: Predictor MLP
944fd18d at five sites, 12/12 swap-clean A/T/B blocks, A/A −0.04%, suite
+1.66% (one-sided p 0.013), all 8 utterances byte-exact. fed144e32 / 6357a79d9.

2026-10-14 — qwen3-tts M4 e2e trial 1 and post-reboot A/A NO_CONCLUSION:
82e36cb6 exact audio, but every block grew swap (up to 1,986k swap-outs);
zero valid A/A or A/B blocks. d54fdc5eb, 6e295bd46.

2026-10-14 — qwen3-tts M4 Predictor MLP v2 10 h CONFIRMED_OPERATOR: FP64
oracle, Wilcoxon protocol; fused SwiGLU, M=1 row4 gate/up and down packs and a
compiled prepared graph, cumulative +11.8% per frame (944fd18d). 16 rejects
incl. unrolls, row8, M=2 packs, simd_sum. Operator only.

2026-10-14 — qwen3-tts M4 Predictor MLP v1 10 h OWNER_STOPPED: whole-MLP
compile, transpose views, dual-projection MSL all failed the all-positive
rule; protocol had too little power and a BF16 bit-exact gate.

2026-10-14 — qwen3-tts M4 Predictor MLP 4 h CONFIRMED_OPERATOR: compiled
FP32-SiLU seam 82e36cb6, ×1.068 M=1 / ×1.088 M=2 confirmation, exact BF16.

2026-10-13 — qwen3-tts M4 transfer 2 h NO_CANDIDATE: stock RTF 1.048; phases
Predictor 49%, Talker 43%, codec 6%, conditioning 1%. Blocked on gate authority.

2026-10-09 — qwen3-tts M1 Pro MLX/MSL 12 h ESCALATED: MPS reference repaired
and 8 originals frozen; native BF16 linear provider (11 and 51 consumers)
and RMS composition reverted; predictor 10,053/10,590 < 98% per case. 282adc1dc.

2026-10-08 — qwen3-tts M1 Pro MLX/MSL 10→24 h STOPPED_INCOMPLETE: three
rounding repairs kept; codec compile, FP32 projections, MSL QKV, predictor
cache, constant reuse all failed or inconclusive. 6bf838840.

2026-10-07 — qwen3-tts M1 Pro Metal 18 h ESCALATED: complete MLX path; whole
hot-frame compile +5.8%/+7.5% medians 5/5 (unqualified, later found to carry a
codec FP32 promotion); predictor-only compile 4/5; MSL SwiGLU slower. 83ad38f2d.

2026-10-08 — minicpm-astra-msl-query-qualification TESTED_STOP: exact query
RMSNorm128/native-order RoPE MSL restored as ee7c2575 on df22, manual DSpark ON.
Worker40 1100.502321→1102.245532ms, ratio1.001584014/upper95%1.004486708;
independent40 ratio0.9982930633/upper1.0039655503. Both stable-gain rules fail;
no pooling/redraw/source admission. Numerical430/433 (EN262/262,ZH168/171),
worker corrupt0/433/22edges and complete32+1280 meanings pass; inherited factual
errors retained. Primitive gain did not establish E2E gain or a causal ceiling.
Archive5139070c; independent receipt6534bb3a and manager reviewb86391bc.
No new isolated transferable mechanism; unchanged candidate cannot be retried.


2026-10-07 — qwen-astra-baseline-profile: same-source worker40 A/A PASS229.011663→230.001730ms, independent40 FAIL231.089613→229.973732ms (ratio0.995171218, interval[0.991475344,0.998880868] excludes1). All3840 primary outputs bind reviewed semantic16; numerical220/222 both draws and80 server exits0. Calibration false positive retained; no gain/merge/redraw. Archive6a22d29b; campaign CALIBRATION-FAILURE-REPLAN.md. Complete-head compiler diagnostic6/10 positive remains inconclusive, not a source win.


2026-10-05 minicpm-selected-projection-screen STOP/GREEN/archive: unchanged1603
absolute1573.695252ms; all16 meanings pass. Prototype432/433/all1344 finalKV
comparisons exact but only4/20 fixed arms, ratio/CI/nomination null.2.113GB
duplicate packed weights and local B-function reference survive engine close;
no timing cause or optimization gain established. Replan separate single-storage
row-view lifetime/fresh-process diagnostic; never redraw/pool archived partials.
See campaigns/minicpm5-m4-agent-18h/measurement-review/SCREEN-REVIEW.md.

This ledger records new experiments against the canonical source. Previous
experiment records are preserved under the [archive policy](docs/ARCHIVE.md).
Consult [recipes](recipes/INDEX.md) before proposing a repeated mechanism.

| Date | Target | Experiment | Outcome | Measurements | Evidence |
|---|---|---|---|---|---|

- 2026-10-02T12:04:33Z campaign-merge **m4-compile-parity-seams** [WIN] gate=PASS synchronized_decode_ms_per_token 17.588072834626->16.67144783464 — Stable paired synchronized decode gain 5.211628 percent qualifies WIN; bilingual gate and 16 original-output pairs preserved.

- 2026-10-02T13:20:20Z campaign-merge **m4-residual-norm-fusion** [STOP] gate=PASS synchronized_decode_ms_per_token 17.023816268->17.212648622 — Three gate-correct residual/norm trials failed latency admission; accepted dispatch-base runtime restored with complete evidence.

- 2026-10-02T14:21:34Z campaign-merge **m4-projection-fusion** [STOP] gate=PASS synchronized_decode_ms_per_token 17.102988188977235->17.284738519673574 — Three numerical-gate-correct candidates failed stable latency admission; accepted compiled parity seams retained with all sixteen original answers identical.

- 2026-10-02T15:32:45Z campaign-merge **m4-joint-qk-norm-rope** [STOP] gate=PASS synchronized_decode_ms_per_token 16.943603669310182->16.995601708655645 — Three numerical-gate-correct joint QK norm RoPE candidates each have only two of five positive paired gains and miss the all-positive one-percent rule; accepted

- 2026-10-02T16:42:48Z campaign-merge **m4-attention-consumer-compile** [STOP] gate=PASS synchronized_decode_ms_per_token 16.820326440898413->16.716311677204587 — Three numerical-gate-correct attention consumer candidates missed the one-percent median paired anchor; final composition had 5/5 positive gains and median0.622

- 2026-10-02T17:28:00Z campaign-merge **m4-cache-store-consumer** [STOP] gate=PASS synchronized_decode_ms_per_token 16.852722771653234->16.961775259843545 — One byte-exact and numerical-gate-correct compiled store candidate missed the all-positive one-percent anchor; accepted dispatch-base runtime retained.

- 2026-10-02T18:03:57Z campaign-merge **m4-final-qualification** [WIN] gate=PASS synchronized_decode_ms_per_token 17.97746883464178->16.87610662991674 — Read-only exact-tip qualification passes with 220/222 agreement, corrupt control conviction, 16 identical original-output pairs and 6.126347 percent median pair

- 2026-10-02T18:38:03Z campaign-merge **m4-bf16-head-gemv** [STOP] gate=PASS synchronized_decode_ms_per_token 16.684985889775465->16.772311354307163 — Bounded BF16 tied-head consumer trial stopped at the permitted first filter; accepted compiled norm/RoPE runtime retained and final gate/control/original-output

- 2026-10-03T01:33:54Z campaign-merge **m4-decoder-block-compile** [ENABLE] gate=PASS synchronized_decode_ms_per_token 19.16927033858869->18.722515417341743 — Complete explicit-state block enables a 2.095172 percent median paired synchronized decode gain; all five pairs positive, gate 220/222 unchanged and all sixteen

- 2026-10-03T02:13:05Z campaign-merge **m4-full-decode-step-compile** [STOP] gate=PASS synchronized_decode_ms_per_token 18.9280597087203->18.660707346426772 — STOP; whole-step immutable-weight closure median paired gain 0.913431 percent, 5/5 positive; final numerical and frozen-original review green.

- 2026-10-03T03:36:33Z campaign-merge **m4-continuation-final-qualification** [ENABLE] gate=PASS synchronized_decode_ms_per_token 18.761898944838208->18.327937330697722 — Exact final source quality qualified; incremental median paired gain 2.312994092 percent (5/5 positive), cumulative 15.220115089 percent (5/5 positive).

- 2026-10-04T09:16:59Z campaign-merge **m4-standalone-packaging** [STOP] gate=PASS synchronized_decode_ms_per_token 16.818340220598607->16.80182316523837 — STOP; packaging source bound is 28 files and 175011 bytes including generated allowance, gate/control and 16 exact original answers pass, but the independent ma

- 2026-10-04T10:21:30Z campaign-merge **m4-standalone-confirmation-packaging** [ENABLE] gate=PASS synchronized_decode_ms_per_token 16.55978362997682->16.55832349217779 — Packaging ENABLE at 28 files and 175011-byte conservative bound; both fresh20 confidence sets pass; no inference speedup claim.

- 2026-10-04T10:35:28Z campaign-merge **m4-standalone-confirmation-final** [ENABLE] gate=PASS synchronized_decode_ms_per_token 16.55978362997682->16.55832349217779 — Read-only exact-tip packaging qualification ENABLE; gate220/222, control0/222,16 identical frozen outputs,28 files/175011-byte bound and both archived20-pair co

- 2026-10-04T12:20:31Z campaign-merge **minicpm-aa-calibration** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1715.7657061423872->1704.553518268071 — Complete immutable A/A collection failed its interval-containing-1 criterion; gate, corrupt control, sixteen frozen-original reviews and CPU smoke pass; unchang

- 2026-10-04T13:47:44Z campaign-merge **minicpm-aa-balanced-v2** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1768.1051627140585->1746.6084396839428 — Read-only balanced v2 A/A calibration PASS, numerical/control/16 complete semantic pairs/smoke PASS, unchanged exact dispatch HEAD, no optimization gain.

- 2026-10-07T10:45:03Z campaign-merge **asr-m2-aa-calibration** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 1566.5460223535179->1638.3412647453301 — Forty valid same-source serial arms; A/A calibration FAIL, numerical and semantic correctness PASS, unchanged HEAD; STOP without a gain claim.

- 2026-10-07T11:26:41Z campaign-merge **asr-m2-aa-persistent-process** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 1681.2046256368274->1734.5203006376896 — Forty valid unchanged-source arms retained in one interpreter; calibration FAIL; gate/control/smoke and six frozen-original reviews PASS; unchanged dispatch HEA

- 2026-10-07T12:36:08Z campaign-merge **asr-m2-aa-resident-engines** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 1567.0989866349867->1586.0169206458722 — Forty valid serial arms from two label-owned BF16 Engines; calibration FAIL; gate/control and six complete frozen-original reviews PASS; unchanged dispatch HEAD

- 2026-10-07T13:38:28Z campaign-merge **asr-m2-path-profile** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 1132.128775590864->1226.78217117831 — Sixty stock rows and two complete diagnostic suite passes collected on immutable dispatch HEAD; smoke, numerical gate, corrupt control and six frozen-original r

- 2026-10-07T14:37:21Z campaign-merge **asr-m2-aa-case-balanced** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 1989.2928213703017->1986.663149108219 — Forty same-source arms and all 480 warmup/measured rows retained; calibration FAIL, numerical/control/semantic/smoke PASS, zero source candidates and unchanged 

- 2026-10-07T15:36:07Z campaign-merge **asr-m2-aa-shared-engine** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 1659.2466223069293->1721.159596472402 — Forty arms and 480 rows retained with one Engine; calibration FAIL, gate/control/semantic/smoke PASS, zero source candidates and unchanged dispatch HEAD.

- 2026-10-07T16:39:47Z campaign-merge **asr-m2-observer-boundary-profile** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 1406.9514041049974->1413.2984860739782 — Eight observer arms and eighteen actual BF16 dual-output captures complete; gate/control/semantic/smoke pass with unchanged dispatch HEAD, no source candidates 

- 2026-10-07T18:01:22Z campaign-merge **asr-m2-aa-case-local** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 1418.860545836212->1395.902949312526 — Forty logical arms and all 480 requests complete with one Engine and unchanged dispatch HEAD; two case bands fail while gate/control/six complete semantic revie

- 2026-10-07T19:06:11Z campaign-merge **asr-m2-aa-position-balanced** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 1443.7369314147331->1449.8321793784467 — Forty logical arms and all720 requests complete; exact case-position balance, numerical gate, corrupt control, six semantic reviews and smoke pass, but one fixe

- 2026-10-07T19:45:30Z campaign-merge **asr-m2-final-qualification** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 1165.8924986873933->1165.8924986873933 — Unchanged exact-tip numerical/control/semantic/source checks pass; all thirty original benchmark samples retained; STOP/defaultOFF/archive_only with unresolved 

- 2026-10-07T22:12:04Z campaign-merge **asr-m2-astra-msl-residual-rms** [STOP] gate=PASS — Correctness capability anchor satisfied on exact committed candidate; STOP archive-only default-off, with no accepted gain.

- 2026-10-07T22:36:13Z campaign-merge **asr-m2-astra-msl-single-simd** [STOP] gate=PASS — Correct default-off TG32 decode capability; all prescribed diagnostic samples retained, complete quality passed, archive-only STOP with no E2E gain admission.

- 2026-10-07T22:54:16Z campaign-merge **asr-m2-astra-msl-consumer-compile** [STOP] gate=PASS — Correct compiled-consumer capability on exact source with complete quality and execution proof; STOP archive-only default-off, without performance admission.

- 2026-10-07T23:17:29Z campaign-merge **asr-m2-astra-msl-block-compile** [STOP] gate=PASS — Correct explicit-state decoder-block capability with complete state, graph, primitive and model evidence; STOP archive-only default-off without performance admi

- 2026-10-07T23:43:05Z campaign-merge **asr-m2-astra-msl-full-step** [STOP] gate=PASS — Complete decode-step compilation capability is correct on the pinned ASR target; STOP archive-only default-off with full state primitive gate control and semant

- 2026-10-08T00:15:16Z campaign-merge **asr-m2-astra-full-step-aa** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 1626.482899847578->1626.9624620725415 — Forty-arm exact-source A/A calibration FAIL; numerical gate corrupt control and six frozen-original reviews pass; mandatory STOP archive-only default-off with n

- 2026-10-08T03:06:55Z campaign-merge **asr-m2-10h-full-step-paired** [FAIL] gate=n/a — Manager recovered immutable source and partial evidence after worker_timeout;12 of40 arms completed; no full paired statistics, semantic acceptance, independent

- 2026-10-08T03:20:56Z campaign-merge **asr-m2-10h-gateup-consumer** [FAIL] gate=n/a — Manager failure report for unstarted worker; no code change or device experiment; preserve launch and task evidence with independent verification absent.

- 2026-10-08T03:36:17Z campaign-merge **asr-m2-10h-gateup-consumer-r1** [FAIL] gate=n/a — Manager recovered blocked zero-activity worker; unchanged stock, no candidate or measurements, failure archive only.

- 2026-10-08T04:04:14Z campaign-merge **asr-m2-10h-gateup-consumer-r2** [FAIL] gate=n/a — Manager failure report for unstarted worker; no code change or device experiment; preserve launch and task evidence with independent verification absent.

- 2026-10-08T04:31:21Z campaign-merge **asr-m2-10h-gateup-consumer-r3** [STOP] gate=PASS — One decode gate/up fusion executes inside the unchanged authored MSL full-step path; full numerical/control/semantic quality passes, local18-state720-sample tim

- 2026-10-08T04:47:20Z campaign-merge **asr-m2-10h-audio-encoder-compile** [FAIL] gate=n/a — Unstarted encoder worker; unchanged stock and no experiment data; manager failure archive only.

- 2026-10-08T05:22:55Z campaign-merge **asr-m2-10h-audio-encoder-compile-r1** [STOP] gate=PASS — One stable complete audio encoder callable covers all six real inputs with exact BF16 outputs; numerical/control/semantic/smoke/guard pass on the committed cand

- 2026-10-08T06:09:46Z campaign-merge **asr-m2-10h-text-prefill-compile** [STOP] gate=PASS — Correct complete prefill graph with full explicit KV, six shape traces, unchanged MSL and M1 decoding; mixed local timings, mandatory STOP archive-only default-

- 2026-10-08T07:13:58Z campaign-merge **asr-m2-10h-msl-qk-norm-rope** [STOP] gate=PASS — Authored TG32 native-order QK RMSNorm/RoPE executes in full decode with exact local state and unchanged quality; archive-only STOP with no gain admission.

- 2026-10-08T08:08:38Z campaign-merge **asr-m2-10h-shared-weights-aa** [FAIL] gate=n/a — Unstarted control worker; zero samples and unchanged stock; manager failure archive only.

- 2026-10-08T08:17:14Z campaign-merge **asr-m2-10h-shared-weights-aa-r1** [FAIL] gate=n/a — Unstarted control worker; zero samples and unchanged stock; manager failure archive only.

- 2026-10-08T08:49:36Z campaign-merge **asr-m2-10h-shared-weights-aa-r2** [STOP] gate=PASS — Shared-weight source-view apparatus preparation STOP at BF16 DLPack metadata export, zero of forty arms collected, unchanged source and no latency result.

- 2026-10-08T09:02:52Z campaign-merge **asr-m2-10h-msl-attention-tg256** [FAIL] gate=n/a — Unstarted attention worker; zero samples and unchanged stock; manager failure archive only.

- 2026-10-08T09:15:58Z campaign-merge **asr-m2-10h-msl-attention-tg256-r1** [FAIL] gate=n/a — Unstarted attention worker; zero samples and unchanged stock; manager failure archive only.

- 2026-10-08T10:08:19Z campaign-merge **asr-m2-10h-msl-attention-tg256-r2** [FAIL] gate=n/a — Manager-recovered timeout FAIL; preserve committed TG256 source and all artifacts without source adoption or independent quality claim.

- 2026-10-08T10:58:12Z campaign-merge **asr-m2-10h-shared-weights-source-pair** [FAIL] gate=n/a — Manager-recovered timeout FAIL with29of40arms retained;metadata/precheck evidence improved but no complete comparison,calibration or gain admission.

- 2026-10-08T11:38:14Z campaign-merge **asr-m2-10h-final-qualification** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 3734.3626819427177->3734.3626819427177 — Stock exact-source quality PASS; STOP archive-only with unpaired timing and explicit schedule noncompliance.

- 2026-10-08T13:34:46Z campaign-merge **asr-m2-24h-shared-source-pair** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 3125.1346658856082->3094.177168730007 — Completed fixed40arm exploratory stock versus exact19b7 comparison and quality chain; mandatory STOP defaultOFF archive_only with no gain admission.

- 2026-10-08T14:42:40Z campaign-merge **asr-m2-24h-shared-view-aa** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 3042.6749566207272->2919.33676345816 — Complete fixed40arm calibrationFAIL with numerical/control/semantic/ownership/source checksPASS; unchanged stock HEAD, mandatory STOP archive_only defaultOFF.

- 2026-10-08T15:40:07Z campaign-merge **asr-m2-24h-attention-source-pair** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 3098.082122312715->2957.665253473502 — Complete exactTG256attention source comparison and fresh quality chain; mandatory STOP archive_only defaultOFF with no admitted gain.

- 2026-10-08T16:40:05Z campaign-merge **asr-m2-24h-encoder-source-pair** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 2987.99318656742->3023.6149164683466 — Completed40arms and480requests with707shared parameter proofs and fresh gate/control/semantic PASS; mandatory STOP archive_only defaultOFF, no performance admis

- 2026-10-08T17:36:10Z campaign-merge **asr-m2-24h-prefill-source-pair** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 3058.146356497347->2929.3438662055282 — All40arms and480requests completed with707shared parameter proofs, exact archived prefill source and fresh gate/control/semantic PASS; mandatory STOP archive_on

- 2026-10-08T18:25:28Z campaign-merge **asr-m2-24h-qk-source-pair** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 2858.6669613646013->2902.2035574311058 — Complete40arm exact stock/public versus8045/candidate comparison with fresh numerical/control/semantic PASS; mandatory STOP archive_only defaultOFF and no gain 

- 2026-10-08T19:26:56Z campaign-merge **asr-m2-24h-gateup-source-pair** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 2843.168627391469->2877.4349016815354 — Exact649 restored once; complete40arm original/prepared-source comparison, ownership and quality pass; descriptive performance conditions fail and mandatory STO

- 2026-10-08T20:05:07Z campaign-merge **asr-m2-24h-host-envelope** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 3462.858688743841->1775.53647909457 — All48stock timing-path calls and12observer-on greedy checks retained; actual M2 queue coverage, gate, corrupt control and semantic review pass; mandatory archiv

- 2026-10-08T20:50:28Z campaign-merge **asr-m2-24h-constant-source-pair** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 2868.6231774477396->2845.1493225205018 — One correct original-callable position-table candidate and complete fixed40arm exploration; fresh numerical/control/semantic PASS; mandatory STOP archive_only d

- 2026-10-08T21:13:14Z campaign-merge **asr-m2-24h-kv-growth-consumer** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 1204.475947625915->1204.475947625915 — Complete24stock timing calls and28growth captures; full-state capture proof invalid,0of224replay calls, fresh quality passes; mandatory archive-only STOP and un

- 2026-10-08T21:33:19Z campaign-merge **asr-m2-24h-kv-snapshot-consumer** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 2898.2783432896817->2898.2783432896817 — Complete immutable-descriptor diagnosis with all224original-consumer replay calls and fresh gate/control/semantic PASS; mandatory STOP archive_only defaultOFF,u

- 2026-10-08T22:24:02Z campaign-merge **asr-m2-24h-msl-kv-growth** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 2951.6066646446498->2847.8062076880956 — Actual fixedTG256 MSL growth preserves complete KV state and fresh quality; complete local and40arm exploration finishes mandatory STOP archive_only defaultOFF.

- 2026-10-08T22:54:19Z campaign-merge **asr-m2-24h-kv-init-consumer** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 1482.5995341637147->1482.5995341637147 — Complete first-KV diagnosis with12original requests,168exact states,144native replay calls and fresh gate/control/semantic PASS; mandatory STOP archive_only def

- 2026-10-08T23:47:08Z campaign-merge **asr-m2-24h-msl-kv-init** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 2795.943058962184->2807.656368250289 — Correct and reachable fixedTG256 initialization completes168state proofs,360local calls,707shared weights,40source arms and fresh quality; mandatory STOP archiv

- 2026-10-09T00:51:00Z campaign-merge **asr-m2-24h-msl-kv-init-vec4** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 3052.468314109225->3025.5411381149875 — Correct reachable vec4 candidate completes the fixed local and full-source exploration; mandatory STOP archive_only defaultOFF.

- 2026-10-09T04:10:50Z campaign-merge **asr-m2-op-mlp-gemv** [STOP] gate=PASS complete_mlp_consumer_latency_ms 2.665976699167899->3.1953260358191047 — One committed MSL mechanism;18real stock states,1584fixed complete-MLP calls and all outputs exact;3612selected real-ASR MSL calls;gate/control/semantic PASS;no

- 2026-10-09T04:30:08Z campaign-merge **asr-m2-op-head-consumer** [STOP] gate=PASS complete_output_head_consumer_latency_ms 28.2159323125->28.2159323125 — All 12 real captures and 4224 complete native calls are exact; fixed local control fails 7 state bands; fresh gate, corrupt control and six complete semantic ju

- 2026-10-09T05:03:09Z campaign-merge **asr-m2-op-head-tm8** [STOP] gate=PASS complete_output_head_consumer_latency_ms 30.5429895625->27.1528698125 — One committed TM8/BM4/TG128 MSL head; 12 exact fixtures, all 8448 full outputs exact, 135 selected ASR head calls, gate/control/semantic PASS; AA fails 5 states

- 2026-10-09T05:23:20Z campaign-merge **asr-m2-op-gqa-pair** [FAIL] gate=FAIL — Captured27real stock states and216exact native prerequisite calls; committed one paired-query TG1024 implementation; pipeline limit896 blocks all candidate outp

- 2026-10-09T06:15:07Z campaign-merge **asr-m2-op-gqa-layout** [STOP] gate=PASS complete_sdpa_projection_consumer_latency_ms 1.1445062275115319->1.2910661509750316 — One address specialization permits actual TG1024 execution; 27 restored native replays, 27 candidate prechecks and 19008 complete timed outputs are exact; 3612 

- 2026-10-09T07:26:38Z campaign-merge **asr-m2-op-encoder-qkv** [STOP] gate=PASS complete_audio_attention_consumer_latency_ms 1.7073176875->1.611611875 — Completed one default-off native QKV candidate, all 27 captures and 19008 fixed calls, 216 selected full consumers and fresh gate/control/semantic quality; AA f

- 2026-10-09T08:02:24Z campaign-merge **asr-m2-op-decoder-qkv** [STOP] gate=PASS complete_text_attention_consumer_latency_ms 1.3880736691354103->1.5769676606735965 — One committed segmented MSL QKV entry preserves all 707 original parameter owners;27 exact stock states and 19008 complete calls;3612 evaluated selected decode 

- 2026-10-09T08:29:49Z campaign-merge **asr-m2-op-encoder-quartet** [STOP] gate=PASS complete_audio_attention_consumer_latency_ms 2.039273375->1.9150518124999998 — Finished exact source restoration, fresh 27-state prechecks, all 19008 fixed calls, full quality and semantic review; quartet-end validation does not qualify lo

- 2026-10-09T09:59:32Z campaign-merge **asr-m2-op-head-packed** [FAIL] gate=PASS complete_output_head_consumer_latency_ms 18.201950437500003->20.7204295 — FAIL/incomplete canonical semantic delivery; completed8448-call draw fails AA and AB, numerical gate/control PASS, successor semantic collection complete with s

- 2026-10-09T10:31:44Z campaign-merge **asr-m2-op-head-receipt** [STOP] gate=PASS teacher_forced_top1_agreement_percent 99.25925925925925->99.25925925925925 — Exact-source recovery completed with fresh GATE PASS, CONTROL PASS, six-pair review and canonical SEMANTIC REVIEW ACCEPTED; STOP, default OFF, archive_only, wit

- 2026-10-09T11:20:26Z campaign-merge **asr-m2-op-mlp-down-packed** [STOP] gate=PASS complete_mlp_consumer_latency_ms 2.4071840911863336->2.478530811059933 — One committed down-only MSL mechanism; 18 exact filters and 12672 exact complete MLP calls; 3612 evaluated selected down outputs; gate/control/canonical semanti

- 2026-10-09T11:43:23Z campaign-merge **asr-m2-op-mlp-residual** [STOP] gate=PASS complete_post_attention_mlp_residual_latency_ms 1.1709520156606368->1.1806025659821087 — One committed residual epilogue;18exact states and12672exact full-consumer calls;AA PASS,AB no gain;3612 evaluated selected outputs;gate/control/canonical seman

- 2026-10-09T11:56:05Z campaign-merge **asr-m2-op-final-qualification** [STOP] gate=PASS equal_language_geomean_fixed_trajectory_request_latency_ms 1182.6107087483554->1182.6107087483554 — Stock exact-source quality PASS; complete original benchmark and six frozen-original reviews retained; STOP defaultOFF archive_only with unresolved search and p

- 2026-10-09T12:29:46Z campaign-merge **asr-m2-op-mlp-bm8** [STOP] gate=PASS complete_post_attention_mlp_residual_latency_ms 1.1855937834647312->1.2026588756032632 — One BM8/TG256 source;18exact full/direct filters;12672exact full-consumer calls;AA PASS,AB fails;3612evaluated down outputs;fresh gate/control/semantic review P
- 2026-10-04T16:35:57Z campaign-merge **minicpm-local-parity-compile** [ENABLE] gate=PASS equal_category_geomean_request_latency_ms 1730.5476888772143->1687.309261517551 — ENABLE worker candidate with 2.498540 percent stable primary latency gain; gate/control and all16 frozen-answer pairs pass; independent manager timing remains r

- 2026-10-04T16:35:58Z manager-admission **minicpm-local-parity-compile** [ENABLE] — Separate fresh40-arm confirmation1741.740576->1680.871553ms (B/A0.965052761791, upper95%0.972366721948); worker set B/A0.975014599345, upper95%0.979815145236. Both complete prospective v2 sets pass; gate430/433, Chinese168/171, corrupt0/433 and all16 complete frozen-answer pairs unchanged. Accepted b2b69a71 runtime equals measured bac1d330; peak increases47,201,228bytes. Local norm/rotation/table composition only, without isolated-lever or block/full-step claims. [Admission and both immutable receipts](campaigns/minicpm5-m4-agent-18h/measurement-review/LOCAL-ADMISSION-REVIEW.md); exact-tip/public delivery qualification remains pending.

- 2026-10-04T19:06:18Z campaign-merge **minicpm-decoder-block-compile** [ENABLE] gate=PASS equal_category_geomean_request_latency_ms 1655.756134688531->1621.655048664296 — Complete explicit-state decode-block compilation yields stable 2.059548 percent worker gain; independent manager timing remains required.

- 2026-10-04T19:06:19Z manager-admission **minicpm-decoder-block-compile** [ENABLE] — Fresh independent40-arm1637.895668->1605.060261ms (B/A0.979952687112, upper95%0.986432569990, worst case0.991216369086); separate worker ratio0.979404523825/upper0.983880568033. Gate432/433, EN262/262/ZH170/171, corrupt0/433; all16 complete frozen pairs reviewed (14 identical/two equivalent). Integrated f83f2432 runtime equals measured a2f600c9, peak+48bytes in paired sets. Absolute free-running complete-answer wall1616.383994ms is a separate one-pass diagnostic, not a gain. Canonical archive and safe cleanup completed. [Admission](campaigns/minicpm5-m4-agent-18h/measurement-review/BLOCK-ADMISSION-REVIEW.md); full-step/prefill/state/final public qualification pending.

- 2026-10-04T21:15:58Z campaign-merge **minicpm-full-step-compile** [ENABLE] gate=PASS equal_category_geomean_request_latency_ms 1608.678822378486->1576.42266475269 — Complete explicit-state full-step compilation yields stable 2.005133 percent worker gain; independent manager timing remains required.

- 2026-10-04T21:26:16Z manager-admission **minicpm-full-step-compile** [ENABLE] — Fresh independent40-arm1589.264219->1556.543901ms (B/A0.979411656213, upper95%0.986437789812, worst case0.996873518918); separate worker ratio0.979948665217/upper0.981769510163. Retained all ten quartets, including one above1; fixed confidence rule passes. Gate432/433, EN262/262/ZH170/171, corrupt0/433 and all16 complete frozen-original pairs pass (14 identical/two equivalent). Integrated1603e11f equals all9 measured8dd4e62b runtime files; paired peak6318714980bytes equal;89-file manager archive/88 listed hashes validated, safe cleanup complete. Absolute complete-answer wall1570.176443ms is separate diagnostic. [Admission](campaigns/minicpm5-m4-agent-18h/measurement-review/FULL-ADMISSION-REVIEW.md); native prefill/attention/projection/residual/state and exact-tip/public qualification unresolved.

- 2026-10-04T22:45:48Z campaign-merge **minicpm-prefill-compile** [FAIL] gate=FAIL equal_category_geomean_request_latency_ms 1583.777715394498->1586.043583009591 — Complete fresh-prefill compiler candidate is rejected by the per-language numerical gate; preserve source and evidence for archive only

- 2026-10-04T22:54:37Z manager-review **minicpm-prefill-compile** [FAIL/archive only] — Exact8d23d636 from1603e11f independently reproduces429/433 overall but Chinese167/171 below98%; corrupt0/433 convicted. Full40-arm audit ratio1.001430672747/upper95%1.004883792316 also misses fixed timing admission. Manager reads all16 complete originals/candidate pairs:13 identical, three nonregressing changes; meaning parity cannot override numerical RED. State/shape reuse succeeded but numerical root is unisolated; park faulty implementation with parity-fix reopen trigger, not compiler/hardware impossibility. Accepted tip unchanged. [Rejection and provenance](campaigns/minicpm5-m4-agent-18h/measurement-review/PREFILL-REJECTION-REVIEW.md); no new recipe without an isolated transferable mechanism.

- 2026-10-04T23:18:01Z campaign-merge **minicpm-native-consumer-profile** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1592.1066387163985->1592.1066387163985 — Unchanged dispatch source passes gate/control and complete semantic review; no source candidate, optimization gain or saturation claim.

- 2026-10-04T23:28:07Z manager-review **minicpm-native-consumer-profile** [STOP/archive only] — Complete16-pair manager meaning review PASS,14 identical/two equivalent; independently432/433 EN262/ZH170/control0. CPU audits validate all9 unchanged1603e11f bytes, full outputs/fresh corpus receipts,80 primary raw records/1592.106639ms absolute and84 consumer scopes/252 samples. Prefill module probes reach all42 layers; selected compiled decode bypasses them. EagerM1 decomposition cannot supply compiled removable share despite matching two top1s. [Review and limitations](campaigns/minicpm5-m4-agent-18h/measurement-review/NATIVE-CONSUMER-REVIEW.md). Remaining projection/residual/attention coverage unresolved; distinct same-schedule gate/up headroom screen follows, not source admission or saturation.

- 2026-10-04T23:57:33Z campaign-merge **minicpm-selected-projection-screen** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1573.6952517717464->1573.6952517717464 — Incomplete non-admitting headroom screen; preserve all partial data and unchanged1603e11f, no source adoption or gain claim.
# 2026-10-05 MiniCPM5/M4 single-storage screen closeout

minicpm-one-storage-projection-screen: unchanged1603e11f,read-only worker STOP,
independent archive pending.17/20fresh-process arms/272measuredrows;source/433
teachersteps/1344full-capacityhashes/single-storage filters pass. No CI/nomination,
repeats5missing after lock queue,full-wall23.697secondslate. ROOT reads14identical/
2equivalent complete original pairs. Four descriptivequartets favor unchangedA,
but incomplete data cannot admit/reject a full timing protocol or prove hardware
impossibility. No source/gain; evidence ONE-STORAGE-REVIEW.md/RAW-AUDIT.json under
campaigns/minicpm5-m4-agent-18h/measurement-review. Original deadline unchanged.

- 2026-10-05T01:14:18Z campaign-merge **minicpm-one-storage-projection-screen** [STOP] gate=PASS — Read-only STOP,17/20 screen arms, missing repeats5 benchmark and late full-wall completion; no source adoption or gain.

- 2026-10-05T01:44:45Z campaign-merge **minicpm-final-profile** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1628.6711872459268->1628.6711872459268 — Read-only STOP with green gate/control and sixteen reviewed frozen-original pairs, one complete eighty-row absolute benchmark, full EOS wall and source-bound pr

- 2026-10-05T02:06:24Z campaign-merge **minicpm-final-qualification** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1669.7617328045426->1669.7617328045426 — Successful read-only worker qualification at frozen1603e11f with green gate/control, sixteen complete reviewed pairs, eighty primary samples and full EOS wall; 

- 2026-10-05T06:30:19Z campaign-merge **minicpm-continuation-seed-decode-attribution** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1620.38752010462->1620.38752010462 — Read-only migrated-seed qualification PASS with all16 reviewed answers,80 primary samples and complete EOS wall; no optimization or source change.

- 2026-10-05T07:03:14Z campaign-merge **minicpm-mlx-core-version-screen** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1620.38752010462->1637.5439695660339 — Completed read-only core-only version screen with green worker quality,16 identical canonical full outputs,80 primary samples and full EOS/profile diagnostics; 

- 2026-10-05T10:14:12Z campaign-merge **minicpm-prefill-last-position-head** [WIN] gate=PASS equal_category_geomean_request_latency_ms 1976.221445885919->1615.8932656963043 — Complete worker40-arm set passes the fixed stability and case rule with 18.233188 percent geometric latency gain; independent manager confirmation remains requi

- 2026-10-05T10:56:35Z campaign-merge **minicpm-native-ordered-rmsnorm** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1621.9679806572626->1597.7998408251062 — Native norm reuse stopped at the task-authorized negative filter; accepted executable runtime retained with fresh final-commit gate/control, all sixteen answer 

- 2026-10-05T11:38:46Z campaign-merge **minicpm-one-storage-qkv** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1587.5188493597507->1618.409757118119 — One-storage QKV stopped at the authorized negative filter; accepted arithmetic retained with exact-final-commit gate/control, sixteen complete semantic reviews 

- 2026-10-05T12:33:33Z campaign-merge **minicpm-attention-live-key-view** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1576.685203976954->1585.0288430527098 — Task-authorized STOP at the fixed native attention view filter; accepted executable retained with final-commit numerical/control, sixteen complete answer review

- 2026-10-05T13:41:41Z campaign-merge **minicpm-rounded-residual-norm** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1605.874408600562->1611.6991417342554 — Task-authorized resource-filter STOP; accepted executable retained with final-commit gate/control, all16 frozen-answer meaning reviews and complete nativeEOS co

- 2026-10-05T14:46:44Z campaign-merge **minicpm-kv-and-prefix-diagnostics** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1622.3574659793665->1622.3574659793665 — Unchanged bee04dc4 passes full retained-source quality and80-row primary;40-step state observer and40-arm real-prefix shadow finish without source adoption or p

- 2026-10-05T17:24:59Z campaign-merge **minicpm-packed-residual-ownership** [ENABLE] gate=PASS equal_category_geomean_request_latency_ms 1593.658160821232->1581.002280969396 — Single packed BF16 residual/norm buffer passes public release and exact quality; full worker40-arm ratio 0.992058598159, upper95 0.998876441538; recommend admis

- 2026-10-05T18:20:07Z campaign-merge **minicpm-physical-decode-attribution** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1563.7333471804213->1563.7333471804213 — Read-only archive-only STOP; registered quality, all16 frozen-answer reviews,80-row primary and full nativeEOS wall pass; public query exposes timestamps only a

- 2026-10-05T19:46:24Z campaign-merge **minicpm-lm-nested-stack-screen** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1538.900691741832->1538.900691741832 — Complete read-only nested software screen; all64 full answer pairs are identical, all320 primary/auxiliary rows and256 Latin rows retained, accepted source and 

- 2026-10-05T19:58Z manager-review **minicpm-lm-nested-stack-screen** [STOP] ROOT64 complete meanings/raw320primary+256Latin/74env/40disjoint jobs PASS at df295dd7; descriptive B/A0.99848409,C/B0.99717805,D/C1.02055146 do not admit a dependency or establish stable gain. Old A retained; next source-bound prefill correctness diagnosis, with unchanged quality and both40-arm admission sets. Evidence: continuation-24h/NESTED-MANAGER-REVIEW.json,NESTED-ARCHIVE-RAW-AUDIT.json.

- 2026-10-05T20:39:30Z campaign-merge **minicpm-prefill-parity-diagnosis** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1544.4481404234627->1544.4481404234627 — Complete read-only STOP; current source remains green, archived prefill red reproduced once, bounded full16 norm localization retained without source or environ

| 2026-10-05 | minicpm-prefill-parity-diagnosis | MiniCPM5-2B/M4/BF16 agent-v1 | STOP read-only atdf:430/433/control0/16 identical complete meanings/80rows1544.448140ms/nativeEOS1540.817530ms; old8d23red429/433 ZH167 reproduced once. All16 instrumented earliestnorm drift,13 equal-input printed-inverse-count predictions; production causal root UNKNOWN. ROOT raw/full meanings audited after230GREEN/231archive. New runtime-normalizer source hypothesis, no adoption/gain. | runs/minicpm-prefill-parity-diagnosis/RESULT.md; campaigns/minicpm5-m4-agent-18h/continuation-24h/PREFILL-DIAGNOSIS-MANAGER-REVIEW.json |

- 2026-10-05T21:53:15Z campaign-merge **minicpm-prefill-runtime-normalizer** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1532.5894802767118->1540.0734431590718 — STOP; quality 430/433 and 16 identical originals; all 1344 full KV arrays equal; ordinary A/B/B release 8 active/0 cached; complete worker40 ratio 1.00488321431

- 2026-10-05T22:27:47Z campaign-merge **minicpm-cb-direct-interpreter-diagnostic** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1531.2092543467386->1531.2092543467386 — Archive-only resource STOP; unchanged-source quality/control/all16 answer reviews/80-row primary/full nativeEOS pass, but the sole direct-app observer probe cra

- 2026-10-05T23:43:31Z campaign-merge **minicpm-prefill-block-runtime-factor** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1585.8848005154468->1577.3737602255492 — STOP; gate430/433 and16 identical originals; all1344 fullKV arrays equal; public A/B/B release8active/0cached; complete worker40 ratio0.994633254391,upper95%1.0

| 2026-10-05 | minicpm-prefill-block-runtime-factor | MiniCPM5-2B/M4/BF16 agent-v1 | STOP archive-only at b2bfc754 from df: one shared fresh block/exact runtime factor retains430/433 EN262/ZH168,control0,all16 identical complete meanings,1344fullKV/672hidden equality,ordinaryA/B/B8active/0cache. Full worker40 1585.884801->1577.373760ms ratio0.994633254391 upper1.005395409723 fails stable gain; no manager redraw/source adoption. ROOT raw/source/environment/full meanings audited after244GREEN/245archive. Actual physical/compiler cause unresolved. | runs/minicpm-prefill-block-runtime-factor/RESULT.md; campaigns/minicpm5-m4-agent-18h/measurement-review/BLOCK-FACTOR-MANAGER-REVIEW.md |

- 2026-10-06T00:32:16Z campaign-merge **minicpm-one-storage-current-consumer-screen** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1560.5684704019613->1560.5684704019613 — Complete non-admitting20-arm screen at unchanged accepted df; nomination=false; no source adoption or optimization gain.

| 2026-10-06 | minicpm-one-storage-current-consumer-screen | MiniCPM5-2B/M4/BF16 agent-v1 | Complete20 non-admitting screen atdf: ratio0.998360745181 upper1.023348743892, worst case1.026403490392, nominationfalse. ROOT committed archive/source/process/41RECORD/166LM/80primary/433x42state/1344fullKV/reverseAST/ordinaryrelease replay and all16 complete meanings plus auxiliary32 outputs pass. No manager redraw, admission, final qualification or physical ceiling. | campaigns/minicpm5-m4-agent-18h/measurement-review/CURRENT-STORAGE-ROOT-REVIEW.md; independent GREEN255/archive256; main0ce44a6 |

- 2026-10-06T01:08:08Z campaign-merge **minicpm-cb-forwarded-device-diagnostic** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1563.9839792284279->1563.9839792284279 — Archive-only resource STOP; unchanged-source gate/control, all16 frozen-answer reviews,80-row primary and complete nativeEOS pass; sole instrumented tiny route 

- 2026-10-06T01:36:11Z campaign-merge **minicpm-cb-consumer-bound-diagnostic** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1555.8903553057116->1555.8903553057116 — Read-only STOP at unchanged df295dd7; full retained-source quality, 80 primary rows and native EOS pass; one tiny route passes and the complete auxiliary/four-a

- 2026-10-06T01:59:24Z campaign-merge **minicpm-continuation-final-qualification** [STOP] gate=PASS — Successful read-only worker qualification at unchanged df295dd7; gate/control and sixteen complete original-answer reviews pass, all eighty primary samples and 

- 2026-10-06T03:47:50Z manager-delivery **minicpm5-2b-m4-bf16-agent-v1** [QUALIFIED] — Actual parentless33-file target1dc682fc completes trusted public M4 qualification:430/433 EN262/ZH168/control0,16 full unchanged original answers,80raw absolute primary1577.837220ms/TTFT291.539278ms/decode54.531813ms,peak5837574252bytes. ROOT source/manifest/environment/receipt/raw-score/meaning audit PASS and main6ef0e82 archive. Integrationdf295dd7 promoted45a9bf9b with supported base recovery; no cumulative or new paired gain. Supported delivery direction closes its actual assessment; canonical stopped_incomplete31dispatch/1WIN/4ENABLE/25STOPorFAIL,30unique archives,7directions/3memory unresolved. [Final delivery and limits](campaigns/minicpm5-m4-agent-18h/continuation-24h/FINAL-DELIVERY-REPORT.md).

- 2026-10-06T06:00:58Z campaign-merge **minicpm-dspark-preparation** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1668.5824294090064->1668.5824294090064 — Read-only no-draft preparation with green registered gate/control,16 unchanged reviewed answers,80 primary samples,full EOS/profile evidence and strict official

- 2026-10-06T07:19:07Z campaign-merge **minicpm-dspark-native-bringup** [FAIL] gate=FAIL equal_category_geomean_request_latency_ms 1566.0461773357752->1189.796790751555 — FAIL archive-only; real BF16 DSpark state edges pass but Chinese numerical gate fails; full outputs and measured cost retained.

- 2026-10-06T09:53:45Z campaign-merge **minicpm-dspark-block-parity** [ENABLE] gate=PASS equal_category_geomean_request_latency_ms 1593.008235225378->3603.987496480665 — Qualified default-OFF official BF16 DSpark manual support;430/433 overall and ZH168/171; both complete cost studies retained/reviewed; no speedup claim.

-2026-10-06 MiniCPM5-2B/M4/BF16/B1 agent-v1: official BF16 DSpark7-proposal/8-row support ENABLE/default-OFF at95f6019 after exacteb0cb independent430/433 (EN262/ZH168), corrupt0,22 real state edges/full16 meanings and640 cost outputs; normal1593.008235->3603.987496ms and fixed3976.495635->13084.131726ms are slower support costs, no gain. Uniform M1 projections around multirow causal attention restore language gate; ordered norm controls equal and do not isolate a compiler-normalizer cause. Archive runs/minicpm-dspark-block-parity/main581723d, full raw independent receipt event122;12 original/external tensors retained, cleanup blocked. Residual profile and final/public qualification pending.

- 2026-10-06T12:10:26Z campaign-merge **minicpm-dspark-residual-profile** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1670.6196041861726->3724.8183643158036 — Complete exact-source measurement SLA; default-OFF DSpark support remains correct but ON costs 2.229603x normal and 3.337593x fixed64 OFF; archive only.

- 2026-10-06T15:22:10Z campaign-merge **minicpm-dspark-row-grid-batch** [STOP] gate=FAIL equal_category_geomean_request_latency_ms 3715.523645827978->3662.0665699275055 — One exact-source row-grid candidate preserves answers and state but fails stable source-gain admission; archive only, default OFF retained.
# 2026-10-06 row-grid source performance trial — STOP

MiniCPM5-2B/M4/BF16/fresh-B1 agent-v1, candidateab743d9873a34998a668984d8a73090a38685d49
against admitted95f6019: independent TG256 packed residual/norm row groups
preserved quality/state and reviewed answers, but stable source gain failed.
Worker aggregate3715.523646->3662.066570ms is descriptive; worker fifth pair
-0.962613% and fresh independent first pair -0.875141% reject admission. Both
complete five-pair draws and all1280 full-output occurrences are retained.
DefaultOFF and integration95f remain unchanged. No redraw, source adoption,
new recipe, physical-ceiling or broad impossibility claim. Archive:
[RESULT](runs/minicpm-dspark-row-grid-batch/RESULT.md), manager
[full review](campaigns/minicpm5-m4-dspark-24h/measurement-review/ROW-GRID-TERMINAL-FULL-REVIEW-20261006.json)
and [dated prose correction](campaigns/minicpm5-m4-dspark-24h/measurement-review/ROW-GRID-RESULT-CORRECTION-20261006.md).

- 2026-10-06T17:11:49Z campaign-merge **minicpm-dspark-batched-m1-projections** [ENABLE] gate=PASS equal_category_geomean_request_latency_ms 3599.8240156484985->1142.561838730638 — The worker nominates a stable engineering ENABLE for the existing manual-ON
2026-10-06T17:20:59Z — MiniCPM5-2B/M4/BF16 manualON padded-M1 projection batching **ENABLE**: b98f0229 integrated as a84f8e94 after worker3599.824016→1142.561839ms (68.303315percent median pair gain) and fresh independent3532.720564→1139.500639ms (67.845717percent), all ten actual fixed pairs positive/per-case source guards green. UntappedOFF/tappedT1/block430/433 EN262/ZH168, separate corrupt0,22 state edges and full1280 occurrence reviews pass. Compiled native diagnostics retain GEMV reduction/gridz8,2360→295 projection dispatches and all84 attention GEMMs; no traffic/roofline inference. DefaultOFF retained due separate ON/OFF protocol and documented per-case slowdowns. Archive98 compact files plus exact retained raw capture304 members; original worktree/ref remain, cleanup blocked. Main runtime/final/public qualification and broader search remain pending.

- 2026-10-06T18:40:32Z campaign-merge **minicpm-dspark-official-draft-graph** [STOP] gate=FAIL equal_category_geomean_request_latency_ms 1102.463256783833->1106.0395200160424 — Official full-proposal MLX compilation was faithful but failed its complete registered source-gain anchor; archive STOP only, default OFF.

- 2026-10-06T19:54:09Z campaign-merge **minicpm-dspark-tapped-prefill-graph** [STOP] gate=FAIL equal_category_geomean_request_latency_ms 1098.2663089936084->1092.1349972394944 — Archive-only STOP at1f47c2d3; one negative pair rejects source admission despite quality430/433 on all three paths.

2026-10-06T19:55:15Z — MiniCPM5/M4 tapped whole-prefill1f47c2d3 **STOP**:
worker1098.266309->1092.134997ms but pair3 -1.953298percent; independent
1093.438134->1084.958274ms/all five positive misses per-case1.03 guard.
Actual untappedOFF/tappedT1/block430/433 EN262/ZH168, worker corrupt0/all22
state edges and full1280 meanings/diagnostic occurrences reviewed. Rejected
runtime stays only in exact archived diff349c379a; admitted a84/defaultOFF
unchanged. Live norm-factor diagnostics re-establish a compiler arithmetic
precondition for this distinct fresh tapped body, not a source-gain admission,
unique compiler cause, broad prefill impossibility or hardware ceiling.

- 2026-10-06T21:09:07Z campaign-merge **minicpm-dspark-native-attention** [STOP] gate=FAIL equal_category_geomean_request_latency_ms 1097.6556303485029->1055.9944496359753 — One committed public native-SDPA geometry candidate; complete worker draw GATE FAIL due to Chinese code-review latency guard, with default OFF and all raw colle

- 2026-10-06T22:22:05Z campaign-merge **minicpm-dspark-markov-subgraph** [STOP] gate=FAIL equal_category_geomean_request_latency_ms 1085.3078350799722->1093.1371313368993 — Markov-only mx.compile preserves seven proposals, native state and full meanings but fails the fixed five-pair source-gain rule; archive source, default OFF, no

- 2026-10-06T22:40:44Z campaign-merge **minicpm-dspark-norm-padding-layout** [STOP] gate=n/a — Mandatory first10-minute feasibility STOP; all86 width8 outputs exact but4of12 positive diagnostic pairs and median paired gain negative0.140280percent; no targ

- 2026-10-06T23:34:11Z campaign-merge **minicpm-dspark-final-qualification** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1519.350355729461->1519.350355729461 — Successful unchanged-source worker qualification with GATE/CONTROL PASS, fresh32 reviewed semantic answers, complete640 reviewed comparison outputs and clean so

2026-10-07T03:21:04Z — MiniCPM5/M4 **tap-residual-reuse STOP**: first
width1..8 full-consumer filter keeps1,376 arrays exact but width8 medians
have opposite signs (+0.685001%/−0.297705%); physical work removal unproved.
No source nominated; empty945987c8 tree equals a84. The complete subsequent
worker and independent draws are explicitly A/A and fail stability/case guards;
independent median−2.738570%,2/5 positive. All1,280 full occurrence meanings
reviewed through exact complete prior payloads, plus fresh16 semantic answers;
65 canonical archive files9,911,052bytes match. Three numerical paths430/433
and22 edges pass, worker separate corrupt0/433; independent separate corrupt
invocation was not reached after timing failure. No redraw or source merge.
Qualifieda84/df20140e/defaultOFF retained. This is a narrow outcome, not a new
transferable lowering recipe or proof that generic fusion/host/state cannot help.

- 2026-10-07T03:18:56Z campaign-merge **minicpm-dspark-tap-residual-reuse** [STOP] gate=FAIL equal_category_geomean_request_latency_ms 1137.3169382642457->1122.430845900763 — Early source-nomination STOP; retained runtime is exactly the immutable a84 dispatch tree.

- 2026-10-07T04:52:59Z campaign-merge **minicpm-perf-seed-preparation** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1611.437151309389->1112.1106215310022 — Read-only seed preparation complete; frozen OFF/MPS/ON evidence, supplementary quality/control, all320 normal-EOS reviews and selected OFF/ON attribution retain

- 2026-10-07T05:11:41Z campaign-merge **qwen-realqa-baseline-profile-aa** [FAIL] gate=FAIL — Archive-only FAIL at unchanged df22b0b8; resource rejection precedes every primary arm, with complete semantic review and supplemental native/state evidence ret

- 2026-10-07T06:24:53Z campaign-merge **minicpm-perf-own-quality-calibration** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1113.2049943913794->1133.7840508007423 — Archive-only STOP; GATE/control/semantic PASS; all40 arms and1280 occurrences retained and reviewed; A/A failed host swap, no completed aa.json, no source commi

- 2026-10-07T07:03:06Z campaign-merge **qwen-realqa-sequential-resource-aa** [FAIL] gate=FAIL — Archive-only FAIL at immutable df22b0b8; numerical and full-answer checks pass individually, but faithful and corrupt resource lifetimes reject before all40 pri

- 2026-10-07T10:03:39Z campaign-merge **qwen-realqa-telemetry-v2-profile-aa** [FAIL] gate=FAIL — Archive-only FAIL at immutable df22b0b8; numerical220/222, corrupt0/222 and full-answer reviews pass individually, but first bridge cleanup blocks full40 calibr

- 2026-10-07T11:42:19Z campaign-merge **minicpm-perf-telemetry-v2-quality-profile-aa** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1141.7079872897527->1136.2233958270863 — Successful archive-only measurement STOP; zero source candidates or commits; default remains OFF; complete40 A/A calibration and own gate/control/meaning review

- 2026-10-07T14:52:51Z campaign-merge **minicpm-perf-msl-query-norm-rope** [FAIL] gate=n/a — Timed-out MSL trial025aa56a preserved; primitive-only observations and32 semantic files do not admit source or claim model speedup; qualified integration remain

- 2026-10-07T16:41:30Z campaign-merge **qwen-astra-baseline-profile** [STOP] gate=PASS equal_category_geomean_complete_answer_e2e_ms 229.01166266563197->230.0017303909085 — Complete passing worker calibration and focused profiles on immutable df22b0b8; archive only, zero source changes and zero admitted gain.

- 2026-10-08T01:37:25Z campaign-merge **minicpm-astra-os2701-calibration** [STOP] gate=PASS — Archive-only STOP with quality/control PASS,32 canonical answers reviewed and544 actual outputs reviewed; full40 calibration is incomplete and admits no source,

2026-10-08 — MiniCPM5/M4 BF16 agent-v1, minicpm-astra-os2701-calibration: STOP/archive9c7d4882, exactdf22 unchanged; independent quality/control PASS, but full40 A/A interrupted at17arms after outcome-blind malformed-contract invalidation78044a55. No complete calibration/performance number, source gain or floor transfer; manager incident addendum records controller root cause. Parked IMPLEMENTATION_BLOCKED, correctly compiled replacement registered; no new runtime recipe.

- 2026-10-08T02:52:52Z campaign-merge **minicpm-astra-os2701-calibration-v2** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1093.9728678029796->1095.7325251846346 — Full40 A/A calibration PASS, numerical and corrupt control PASS, canonical32 and all1280 occurrence reviews complete, unchanged dispatch HEAD, archive-only STOP

- 2026-10-08T07:08:41Z campaign-merge **minicpm-astra-msl-query-qualification** [STOP] gate=FAIL equal_category_geomean_request_latency_ms 1100.5023213937347->1102.2455324652296 — Measured STOP; full40 latency 1100.502321 to 1102.245532 ms fails gain admission, with quality/control/32 canonical and1280 actual output reviews complete; DSpa

- 2026-10-08T10:04:26Z campaign-merge **minicpm-astra-final-source-qualification** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1501.3597657146709->1501.3597657146709 — Successful read-only final source qualification at unchanged df22 with full32 plus320 answer coverage; scientific common optimization coverage remains incomplet

- 2026-10-08T11:43:03Z campaign-merge **minicpm-astra-tapped-consumer-dispatch-diagnostic** [STOP] gate=PASS complete_tapped_verification_consumer_latency_ms 8844.650659996396->9002.043297635013 — Completed read-only diagnostic with green quality/control/32 meaning reviews and all20 full-census arms; native observer bias prevents production attribution, s

- 2026-10-08T12:19:21Z campaign-merge **minicpm-astra-drafter-ffn-graph** [STOP] gate=n/a — Complete 20-arm pre-edit screen missed its fixed confidence bound; runtime unchanged, one authorized empty bookkeeping commit, no source admission.

- 2026-10-08T12:57:27Z campaign-merge **minicpm-astra-target-eval-roots** [STOP] gate=n/a — Incomplete pre-edit screen STOP at the fixed cutoff; all retained completed calls match full content/state, no source change or performance admission, one empty

- 2026-10-08T15:07:20Z campaign-merge **minicpm-astra-target-eval-roots-prepared** [STOP] gate=n/a — Complete fresh screen preserved all state but did not nominate the root change; unchanged runtime retained with one empty bookkeeping commit.

- 2026-10-09T01:42:12Z campaign-merge **qwen-extreme-os2701-calibration** [STOP] gate=PASS equal_category_geomean_complete_answer_e2e_ms 216.28933042270734->216.23757259534256 — Worker macOS27.0.1 calibration PASS with full quality/control/meaning/resource evidence and bounded profile; STOP/archive-only at unchanged df22, zero source co

- 2026-10-09T01:44Z manager audit **qwen-extreme-os2701-calibration**: independent full40 PASS218.303799901→217.457003963ms, A/A ratio0.996121021 interval[0.988766723,1.003530018]; worker PASS216.289330423→216.237572595ms. Archive d8d67051, unchanged df22, quality220/222 EN112/113 ZH108/109, corrupt0/222; all output joins and current package/checkpoint/source hashes audited. No source gain or causal OS-fix claim. Calibration0.2 satisfied; external anchor0.4 next, coverage incomplete. Existing method discipline applied; no new generalizable recipe mechanism.

- 2026-10-09T02:15:23Z campaign-merge **qwen-extreme-competitive-anchor** [STOP] gate=n/a — STOP/archive-only with resource-and-budget BLOCKED disposition; zero model draws, unchanged df22, preflight and final custody PASS; quality/performance acceptan

- 2026-10-09T02:18Z manager audit **qwen-extreme-competitive-anchor**: archive cd9a3271, zero source changes or model draws. Verification FAIL is missing semantic receipt after guard/smoke PASS; numerical gate never ran. Rehashed63 archived files,280 runtime blobs,647 ET package files,7 checkpoint/7 original artifacts,16,101 SGLang package/5,319 source files and retained source archive. Current direction BLOCKED on actual lock availability and a complete new budget envelope; floor0.4 unresolved. No peer ordering or transferable runtime lesson, no recipe added.

- 2026-10-09T03:04:20Z campaign-merge **qwen-extreme-competitive-available** [STOP] gate=PASS equal_category_geomean_complete_answer_e2e_ms 216.47584656801786->215.25754811883755 — STOP/archive-only with worker GATE and CONTROL PASS, full40 and1920 joins, eight clean peer services and256 reviewed outputs; two uncertain peer cases and resou

- 2026-10-09T03:10:11.425323+00:00 manager audit **qwen-extreme-competitive-available**: independent PASS/archive0296869e, unchanged df22; full40 214.444502277→214.438345877ms,1920 joins,220/222 and control0/222.463 archive files verified. Fixed peer ET217.111461/SG198.336202ms remains descriptive with two uncertain answers, differing software/lengths and unavailable allocator peaks. No source gain or new transferable runtime recipe. Phase0 exit evidence recorded for supported advance, three-STOP replan identifies lightweight host observation as missing prerequisite; coverage incomplete.

- 2026-10-09T03:50:16Z campaign-merge **qwen-extreme-host-boundary-diagnostic** [STOP] gate=PASS equal_category_geomean_complete_answer_e2e_ms 215.64924479672615->216.06661891432336 — Read-only STOP/archive-only; full40 GATE PASS, CONTROL PASS, all16 answer reviews and all160 observer joins pass at unchanged df22; source nomination inconclusi

2026-10-09 — qwen-extreme-host-boundary-diagnostic TESTED_STOP, archive dcff03de:
worker 40 215.649244797 -> 216.066618914 ms; independent 40 214.966543870 ->
215.164685300 ms, interval [0.994726621, 1.007155425], quality 220/222 and control
0/222. Unchanged df22, zero source commits; all 3,840 primary and 160 observer
outputs match 16 fully reviewed answers. All four second observer suites were
slower; pooled I/P 0.992847506 is not calibrated overhead. Serial API topology
holds across 780 decode boundaries; useful physical overlap remains unproven.
No new mechanism recipe or graph/host closure. Manager audits preserve complete
archive/source/package bindings; next distinct trial is single-pass prefill.

- 2026-10-09T04:22:55Z campaign-merge **qwen-extreme-single-pass-prefill** [STOP] gate=FAIL equal_category_geomean_complete_answer_e2e_ms 215.88628346399315->204.25732278299154 — Archive-only STOP; full40 aggregate 215.886283->204.257323ms cannot override the failed 1.03 case cap; no source admission.

2026-10-09T04:30Z — Manager reconciled **qwen-extreme-single-pass-prefill**
STOP/FAIL, archive 2a24f82b: full40 aggregate gain 5.386614% fails one immutable
case guard (1.03155356). All 1,920 outputs join 15 identical answers and one
equivalent +1-token answer. Independent verifier refuses before any draw;
diagnostic quality/control do not admit source. Current df22 unchanged.
CPU audit: campaigns/qwen3-m4-extreme-20261009-s01/preparation/SINGLE-PASS-PREFILL-TERMINAL-AUDIT.json.

- 2026-10-09T05:29:35Z campaign-merge **qwen-extreme-lazy-prefill-boundary** [ENABLE] gate=PASS equal_category_geomean_complete_answer_e2e_ms 215.9798634357275->213.86148060204414 — Native-shape async prefill preserves answers and state; two full40 worker draws pass with 1.168040percent and 0.980824percent complete-answer gains; supervisor 

2026-10-09T05:30Z — Manager audited **qwen-extreme-lazy-prefill-boundary** ENABLE: independent complete-answer214.813089438→213.283102580ms, ratio0.992877590178, upper95 0.998215703916; TTFT0.923498820086 and TPOT1.018101401562 pass fixed guards. All16 answers unchanged;5760 primary joins,279 archive files and42 raw state files verified. Integrated84ab19d7 exactly matches measured8d4fdb20; archive7e43c913. Native async-prefix ownership is admitted, while full-step/host-feedback coverage remains incomplete. Next: native KV allocation on the new base. Audit: campaigns/qwen3-m4-extreme-20261009-s01/preparation/LAZY-PREFILL-TERMINAL-AUDIT.json.

- 2026-10-09T06:09:07Z campaign-merge **qwen-extreme-kv-allocation-quantum** [STOP] gate=n/a — STOP after both complete fixed native filters; runtime restored to84ab, regression tests committed, state and answer evidence retained; no HTTP admission claime

- 2026-10-09 manager audit: KV allocation128/64 archive427873fa preserves448 complete native outputs and full populated state, but house1.062026736/house-en1.034597775 fail the fixed1.03 case guard despite aggregate0.990504632/0.996803285. No HTTP draw or runtime source admission; independent pre-model receipt rejection retained. Accepted84ab/native256 unchanged. Outcome-only curation; no general performance ANTI, no unchanged redraw. See campaigns/qwen3-m4-extreme-20261009-s01/preparation/KV-QUANTUM-TERMINAL-AUDIT.json.

- 2026-10-09T06:42:10Z campaign-merge **qwen-extreme-prefill-compilation** [STOP] gate=n/a — STOP after the complete one-form native screen; accepted runtime restored, regression tests committed, complete state and answer evidence retained, no HTTP gain


2026-10-09 manager audit: **qwen-extreme-prefill-compilation** STOP/archiveb813d935;
native283.893171768→284.280670563ms, ratio1.001364946, with school-en1.055019034
and voldemort-en1.045837619 failing1.03. All256 plain outputs and15,561 raw
state difference arrays audited; no HTTP draw or runtime admission. Supervisor
refuses missing worker receipt before independent collection. Accepted84ab
unchanged; no new general mechanism recipe or unchanged retry. Evidence:
campaigns/qwen3-m4-extreme-20261009-s01/preparation/PREFIX-BLOCK-TERMINAL-AUDIT.json.

- 2026-10-09T07:15:06Z campaign-merge **qwen-extreme-constant-preparation** [STOP] gate=n/a — STOP after the complete one-form native screen; only accepted-runtime regression tests committed, trial and all measurements preserved, no HTTP gain claimed.

2026-10-09 manager audit: **qwen-extreme-constant-preparation** STOP/archive3067d6ff; native409.113121182→415.784817956ms, ratio1.016307707 and four case-cap failures. All288 complete outputs and15,561 raw state arrays audited; no HTTP admission. Runtime restored to84ab, independent receipt rejected before model collection. Observer bias and CPU-test interference remain; no redraw or general mechanism conclusion. Audit: campaigns/qwen3-m4-extreme-20261009-s01/preparation/DECODE-PREPARATION-TERMINAL-AUDIT.json.

- 2026-10-09T08:05:36Z campaign-merge **qwen-extreme-head-row-mapping** [STOP] gate=n/a — STOP at the prospective fixed consumer filter; exact rejected source and all samples preserved, accepted runtime unchanged, ownership regression tests committed

2026-10-09 manager audit: **qwen-extreme-head-row-mapping** STOP/archive0011a94b.
The single full-head mapping is bit-exact on32 real states, but candidate/compiler
ratio1.005567067774 and nine case guards against each reference fail nomination;
candidate/native ratio0.983701627581 cannot override those guards. All771 samples,
96 complete BF16 arrays,64 full difference arrays and80 native answers checked.
No production install or HTTP draw; accepted runtime84ab unchanged. Supported
retention preserves the68,111,494-byte NPZ locally and externally; archive retry
adds no observation. No isolated physical mechanism or new recipe lesson.
Audit: campaigns/qwen3-m4-extreme-20261009-s01/preparation/HEAD-NOMINATION-TERMINAL-AUDIT.json.

- 2026-10-09T09:10:24Z campaign-merge **qwen-extreme-final-source-qualification** [STOP] gate=PASS equal_category_geomean_complete_answer_e2e_ms 252.72561224661672->253.22309050876302 — Complete worker full40 qualification and corrupt control passed with all1920 reviewed joins; independent supervisor verification remains pending.

2026-10-09 coordinator closeout: **qwen-extreme-final-source-qualification** independently ALL GREEN at09:10:19Z, archive790269fc; exact84ab runtime unchanged. Both full40 draws and3,840 output joins audited. Independent same-source252.794841→252.400100ms is descriptive only; gain/calibration/case flags remain false. Supported source promotion6639f523 and local target356799762765 are complete; public hardware verification remains pending. No new recipe or performance gain; search stopped_incomplete at12 attempts.

2026-10-09T09:42Z coordinator: public target **356799762765** has check/gate/control PASS but full40 FAIL after30 completed arms; arm30 service cleanup exit-9. All103 sealed artifacts and1,488 complete observed output joins retained at campaigns/qwen3-m4-extreme-20261009-s01/preparation/PUBLIC-DELIVERY-FAILURE-AUDIT.json. CPU-only grace probe reproduces a compatible mechanism, not an actual MLX cause. No redraw, judge change or hardware-qualified claim. Source promotion6639f523 remains independently qualified; public delivery blocked. Catalogue107 validates; no new recipe.

- 2026-10-09 — qwen3-m4-extreme-20261009-s01 final delivery: qualified runtime84ab19d7 promoted6639f523; old target356799 cleanup failure retained. Independently reviewed normal-retirement adapter97a57d0d (40+107+10 CPU checks, smoke) produced targetf09c886f, hardware-qualified after full40/1,920 joins and16 complete unchanged-answer reviews; gate220/222/control0/222. Public214.420196ms is descriptive, no new speed admission. Accepted source gain remains0.712241%;12-task stage stopped_incomplete with7 source directions/24 recipe associations open. Evidence: campaigns/qwen3-m4-extreme-20261009-s01/preparation/PUBLIC-REPAIRED-DELIVERY-AUDIT.json; report: reports/metal-optimization-20261009/QWEN-STAGE01.md.

- 2026-10-09T16:40:46Z campaign-merge **qwen-engine-seed-calibration** [STOP] gate=PASS equal_category_geomean_complete_answer_e2e_ms 215.42698577944242->214.55470570460733 — Read-only worker calibration passed all40 arms and1920 answer joins with unchanged source; archive-only STOP and no speedup claim.

2026-10-09T16:52Z manager: qwen-engine-seed-calibration archivef3deef35 is independently green on exactd770; independent213.098781->213.839229ms is same-source, not gain. Both40-arm draws and3840 original-output joins audited; quality220/222/control0/222. Calibration supported, selected-schedule attribution inconclusive because observer instantiated MlxSession instead of accepted LazyPrefillSession. Next: distinct causal selected-session diagnostic, no unchanged redraw or runtime admission. No new recipe. Evidence: campaigns/qwen3-m4-engine-8h-20261009-s02/preparation/CALIBRATION-TERMINAL-AUDIT.json.

- 2026-10-09T17:41:57Z campaign-merge **qwen-engine-selected-schedule-diagnostic** [STOP] gate=PASS equal_category_geomean_complete_answer_e2e_ms 212.9365757231909->213.94921795451478 — Unchanged-source canonical full40 and control pass; both complete native studies reject nomination on TTFT, with execution also losing complete-request latency.

2026-10-09 stage02 — qwen-engine-selected-schedule-diagnostic STOP/PASS,
archive e39f9be2, unchanged d770. Native execution R1.038813918 and graph-only
R0.991764783/U0.995548982 both fail TTFT (1.184524229/1.194176643). Both full
state/output checks pass; independent unchanged-source HTTP213.587653->213.991476ms
and all6400 total answer joins pass, no gain/source claim. Graph-only constructs
successor before first yield; actual native prefill_top1 is a distinct boundary
for one future prospective test. Physical cause remains unknown; no same-form redraw.
Evidence: campaigns/qwen3-m4-engine-8h-20261009-s02/preparation/SELECTED-SCHEDULE-TERMINAL-AUDIT.json.

- 2026-10-09T18:10:00Z campaign-merge **qwen-engine-decode-only-schedule** [STOP] gate=FAIL — STOP after complete native40; completion improves1.029151percent but TPOT regresses6.509512percent; production remains at dispatch base and gain admission is ab

2026-10-09 stage02 — qwen-engine-decode-only-schedule STOP/gate FAIL,
archive5e63c0fa, unchangedd770. NativeR0.989708490/U0.992749580/case1.001841846/
TTFT0.995148304 but TPOT1.065095120 rejects. All1280 outputs and21774 arrays
audited. Independent guard/smoke pass; historical rather than registered selected-
stream semantic collector causes receipt rejection before numerical work.
Handoff exact-base conflict repaired in trusted-main484ed59f without commit,
contract or gate fabrication. Existing arrival ledger/source justifies one
new yield-before-submit hypothesis, not recovery of the failed form.

- 2026-10-09T18:40:02Z campaign-merge **qwen-engine-yield-before-submit** [STOP] gate=FAIL — STOP after native nomination and incomplete production validation; native completion improves1.857884percent with all guards passing, but source gain authority 

2026-10-09 stage02 — qwen-engine-yield-before-submit STOP/gate FAIL: nativeR0.981421162/U0.985013751 and every guard pass; all1280 outputs/21774 arrays audited. Production observer accumulates released-object integer IDs and stops after228 arrays; no runtime fault or source gain established. Registered semantic binding passes; exact-base gain gate refuses. Preserve prepared source and incomplete production result. Evidence: stage02 preparation/YIELD-BEFORE-SUBMIT-TERMINAL-AUDIT.json. No new runtime recipe.

- 2026-10-09T19:24:33Z campaign-merge **qwen-engine-yield-prepared-recovery** [STOP] gate=FAIL equal_category_geomean_complete_answer_e2e_ms 212.1807774038725->211.55524379551292 — STOP after complete production correctness and both full worker HTTP draws; confirmation fails stability, so the exact committed candidate is preserved without 

2026-10-09 stage02 qwen-engine-yield-prepared-recovery — STOP/FAIL archived; exact60a candidate passes21774 full-array comparisons and3840 original joins. HTTP worker212.785704→209.483835ms passes, confirmation212.180777→211.555244ms failsU95=1.010439706; independent gate refuses redraw. No source admission; acceptedd770 retained. Physical cause unknown, no new recipe. Evidence: campaigns/qwen3-m4-engine-8h-20261009-s02/preparation/YIELD-RECOVERY-TERMINAL-AUDIT.json.

- 2026-10-09T20:02:09Z campaign-merge **qwen-engine-final-source-qualification** [STOP] gate=PASS equal_category_geomean_complete_answer_e2e_ms 213.1665518127681->214.40834922930142 — Exact unchanged dispatch source passes full worker qualification, corrupt control, complete semantic joins, provenance and cleanup; independent supervisor verif

2026-10-09 stage02 qwen-engine-final-source-qualification — STOP/PASS, independently green, unchanged d770, archive d37a0a44. Worker 213.166552→214.408349ms and independent 211.733328→212.105794ms are descriptive same-source results; 3,840 original joins/80 normal closures pass. No source gain or new public hardware qualification. Existing f09 delivery retained; broad search incomplete. Evidence: campaigns/qwen3-m4-engine-8h-20261009-s02/preparation/FINAL-SOURCE-QUALIFICATION-AUDIT.json.

2026-10-09 stage02 qwen3-m4-engine-8h-20261009-s02 — stopped_incomplete at 21:16:33Z through the original source cutoff. Six archived STOPs, zero source admissions. Final unchanged d770 source independently qualified; historical f09 delivery retained. Twelve directions and 37 relevant recipe entries remain unresolved; no speedup or saturation claim. Final report: campaigns/qwen3-m4-engine-8h-20261009-s02/SEARCH-REPORT.md.

2026-10-10 stage03 MPS reference infrastructure — fixed512 numerical32 preparation remains blocked by shape-dependent general-SDPA graph retention, not an engine regression. Bounded short/8K process-lifetime diagnostic preserves 50/50,36/36,36/36 original predictions with exact KV handoffs and failed corruption controls; no32K qualification or source gain. Cache-release failure mechanism curated as recipes/mps-sdpa-shape-cache-retention.md. Evidence: campaigns/qwen3-m4-text-agent-12h-20261010-s03/preparation/MPS-PROCESS-LIFETIME-REVIEW.md. Original212 frozen and untouched; fixed12h clock retained.

2026-10-10 stage03 final — original12h window ended stopped_incomplete with zero dispatched optimization/qualification tasks and unchanged060c58b2 integration. Public212 originals complete (15pass/196fail/1uncertain). A separately reviewed process-lifetime diagnostic completed30720input+256cap at1039.766s, max sampled MPS driver10,219,487,232bytes, exact75statehandoffs; output was truncated JSON, not a quality/numerical PASS. Trusted collector admission and numerical32/A-A never completed; manager stayed blocked after the diagnostic. No performance gain or saturation claim. Raw metadata and recipe transfer retained; heartbeat paused. Evidence: campaigns/qwen3-m4-text-agent-12h-20261010-s03/FINAL-STATUS.md.

- 2026-10-10T19:45:41Z campaign-merge **text-agent-s04-baseline-calibration-v2** [STOP] gate=n/a text_agent_perf8_geomean_complete_response_ms 10501.23727609288->10509.449863859683 — Complete 12-arm A/A calibration and 32 identical full-answer reviews; source unchanged, archive-only, independent acceptance pending.

2026-10-10 stage04 text-agent-s04-baseline-calibration-v2 — archived STOP, independently PASS at unchanged060c58b2. Worker perf8 complete-response10501.237276→10509.449864ms; independent10236.903399→10245.800763ms. Both complete12-arm A/A draws satisfy the fixed calibration and guardrails; independent teacher-forced3622/3637 passes all required language/length groups, and all32 full-answer pairs are identical. Calibration only: no gain, final qualification or public hardware receipt. Worker76.8333min and independent76.0177min anchor the remaining-chain forecast; no recoverable GPU share or new recipe mechanism was established. Evidence: campaigns/qwen3-m4-text-agent-12h-20261010-s04/preparation/CALIBRATION-INDEPENDENT-REVIEW.json.

- 2026-10-10T21:19:44Z campaign-merge **text-agent-s04-final-source-qualification** [FAIL] gate=FAIL text_agent_perf8_geomean_complete_response_ms 10301.7649235243->10279.155888087962 — All32 fresh answers, numerical32 and all12 performance arms completed; short TTFT rejected final source qualification, control admission failed, source unchange

2026-10-10 stage04 final text-agent qualification — archived FAIL at unchanged060c58b2. Complete worker12-arm draw10301.764924->10279.155888ms failed short TTFT1.088279606>1.03; all required numerical groups passed3622/3637 and32 full-answer pairs remained identical, including baseline failures. Worker control and independent verifier refused the prior failed confirmation; independent performance numbers are unknown and no successful control is claimed. No redraw, source admission or public execution. Exact archive76e07674 retains346files/74,367,603evidence bytes. Prospective TASKf3cdbf67 became issued2102ceb4 solely through canonical WORKER_ADDENDUM composition; preserve the original plan and advisory mismatch. No new recipe/transfer/INDEX claim: the TTFT variation cause and optimization headroom remain unknown. Evidence: campaigns/qwen3-m4-text-agent-12h-20261010-s04/preparation/FINAL-INDEPENDENT-REVIEW.json.

- 2026-10-11 — Qwen Image M4 exp01 scoped projection packing: candidate `a5b825db`, one image per affected size, 208.627 s / 482.558 s versus historical stock medians 202.176 s / 463.554 s. Exact RGB and root visual parity on both selected images; no observed speed lead, STOP/archive-only. Stable gain and full numerical qualification unknown, no source promotion. [Evidence](campaigns/qwen-image21-m4-12h-20261011-s01/hmz-evaluations/exp01-screen/ROOT-RESULT.md).

- 2026-10-11 — Qwen Image M4 exp02 modulation-vector preparation: `aa5c8bac`, one image per size, 213.158 s / 481.591 s vs descriptive stock 202.176 s / 463.554 s. Exact RGB/source/resource/root visual review passed; STOP2/archive-only, no observed lead. Attribution/stability/full numerical qualification unknown. [Evidence](campaigns/qwen-image21-m4-12h-20261011-s01/hmz-evaluations/exp02-screen/ROOT-RESULT.md).

- 2026-10-11 — Qwen Image M4 exp03 contiguous sibling batching `3d93b3ab`: 210.104 s / 482.691 s vs descriptive stock202.176 s /463.554 s. Exact RGB, resource checks and root visual parity; STOP3, no observed lead. Required replan switches mechanism for exp04; no source promotion or stable-gain claim. [Evidence](campaigns/qwen-image21-m4-12h-20261011-s01/hmz-evaluations/exp03-screen/ROOT-RESULT.md).

- 2026-10-11 — Qwen Image M4 exp04 decoded output projection `9ac58db2`:209.345 s/457.354 s vs descriptive stock202.176 s/463.554 s. Mixed single observations:small-3.5459%,wide+1.3374% saving; exact RGB and root visual parity. Small swap growth1,975,590,584bytes retained below2GiB guard. Stable gain/full numerical qualification unknown; no source integration or accepted recipe. [Evidence](campaigns/qwen-image21-m4-12h-20261011-s01/hmz-evaluations/exp04-screen/ROOT-RESULT.md).

- 2026-10-11 — Qwen Image exp05 `443e9dec`:wide-only decoded MLP output residency, small original arithmetic. Single images201.406 s/456.680 s vs stock202.176 s/463.554 s; point savings0.3810%/1.4823%, exact RGB/root visual parity, swap growth0. Small MLX peak5.81GB vs7.89GB prior. Selected for reserved final; no accepted/stable gain or numerical qualification. [Evidence](campaigns/qwen-image21-m4-12h-20261011-s01/hmz-evaluations/exp05-screen/ROOT-RESULT.md).

- 2026-10-11 Qwen Image exp05-final443e9dec:206.517s/468.113s vs descriptive stock202.176s/463.554s; exact RGB/resource pass, earlier screen gains not reproduced, stability unknown. Owner increased total quota6→64 with all six records retained and original clock unchanged; continue experimental search, no integration. Evidence: campaigns/qwen-image21-m4-12h-20261011-s01/hmz-evaluations/exp05-final/ROOT-REVIEW.json.

- 2026-10-11 Qwen Image exp06fb47585e: block-local transient decoded output + block compilation, one wide image456.291s vs descriptive463.554s, MLXpeak5.988GB vs7.889GB resident path. ExactRGB/resource and root visual pass; unpaired speed/stability and causal attributionunknown. Archive: campaigns/qwen-image21-m4-12h-20261011-s01/hmz-evaluations/exp06-screen/ROOT-REVIEW.json.

- 2026-10-24T07:53:52Z campaign-merge **qwen3-m1pro-ctx** [STOP] gate=PASS suite_tpot_ms 64.237->57.228 — The fused-seam fast path is a large, statistically solid win over the dispatch base with the gate green, but it still trails stock mlx_lm at all three tiers, so

- 2026-10-24T09:36:30Z campaign-merge **m1pro-residual-gap-16k** [STOP] gate=PASS suite_tpot_ms 53.119->57.177 — Archive-only attribution of the fusion-vs-stock-MLX TPOT residual on the M1 Pro. Same-process paired A/B (10 alternating repeats/tier, 128 greedy tokens, fresh 

- 2026-10-24T10:32:57Z campaign-merge **m1pro-requalify-seams** [STOP] gate=PASS suite_tpot_ms 64.3715->57.2034 — The pinned fusion fast path re-qualifies its 11.1 % TPOT win and 218/218 gate on the current base, but a reproducible, statistically significant 1K TTFT regress

- 2026-10-24T11:37:04Z campaign-merge **m1pro-seams-only** [STOP] gate=PASS suite_tpot_ms 64.3282->59.1223 — The seams-only split keeps the TPOT win (suite 64.3282 -> 59.1223 ms, +8.81 % HL, p=0.000977, gate 218/218, semantics clean) but does not clear the TTFT guard a

- 2026-10-24T14:21:17Z campaign-merge **m1pro-seams-blocksoff** [STOP] gate=PASS suite_tpot_ms 64.2358->59.5992 — Blocks-off keeps the TPOT win (suite 64.2358 -> 59.5992 ms, +7.81 % HL, p=0.000977, every tier faster; gate 218/218, semantics clean) but the registered three-t

- 2026-10-25T04:14:58Z campaign-merge **m1pro-ttft-slowmode** [STOP] gate=n/a ttft_1024_ms 487.65->701.31 — Read-only diagnostic on the unmodified dispatch base a2395d49 - the +210 ms 1K TTFT slow mode is a schedule/host-state artifact, not a candidate property; it re

- 2026-10-25T05:20Z **qwen3-m1pro-ctx-20261024 MEASURED FRONTIER (owner: record & stop; no terminal status change, campaign left in `replan_required`)** — Six tasks, all gate-green, none merged. **The win that exists but cannot be admitted under the current registered protocol:** the `mx.fast` norm/RoPE seams give a real, statistically solid suite-TPOT win over the dispatch base — full fast path `08e12ce4` +12.56 % HL (suite 64.37→57.20 ms), seams-only `878c73c1` +8.81 %, seams+blocks-off `a94d02ff` +7.81 % — every tier p=0.000977, gate 218/218, semantic review clean, A/A twin usable. The seams are 44.28 ms FASTER per 1K prefill by op probe (rope 12.88→2.06, norm 38.73→5.27 ms) and are TTFT-neutral by construction. **Admission is blocked solely by the unchanged 1K TTFT guard**, which fired on all five candidates. **Attribution (the campaign's real deliverable):** the 1K TTFT penalty is NOT the `generate_tokens` lookahead (removing it left the regression intact), NOT the seams (44 ms faster), NOT the compiled decoder-block install (blocks-off reproduced the same rate) — it is a **macOS memory-compressor decompression artifact of the multi-process 3-tier bench schedule** (`runs/m1pro-ttft-slowmode/RESULT.md`). An arm idles during another process's 16K visit; the kernel compresses its resident pages under memory pressure (compressor occupancy ~4.29 GB at the reproduced event vs ~3.07 GB fast-visit median); the next 1K visit's FIRST prefill chunk pays the decompression (+207.7 ms of the +213.7 ms in chunk 1, coincident with a 1.29 GiB / 163–177× decompression spike; 0 major faults, 0 swapins — host kernel work, not disk paging). It fires only under the 3-tier schedule (1K after another process's 16K), 0/20 under 1K-only, and hits the base (5–6/20) and twin (3/20) too — **a schedule/host-state artifact, not a candidate property**. The candidate is hit most often only because its fast-mode 1K baseline is lower (444–462 vs 477–503 ms), so the same absolute stall is a larger proportional regression — **the candidate is penalized for being faster**. **Protocol-fix recommendation (owner authority over the protected harness; NOT applied by the manager):** extend `rank_stats.contaminated` (void a block whose per-visit vm_stat shows a decompression step ≥10× the run median or compressor occupancy above a threshold — the same class of host-state guard already applied to swap-outs/thermal) OR issue one untimed warm 1K request to an arm immediately before its timed 1K so the measured visit is not the first-touch after the cross-process gap; tier-descending visit order (16K→4K→1K) is the cheapest equivalent. No engine-side fix is recommended (a keep-warm thread cannot stop the kernel compressing an idle process and would trade the artifact for a real resource cost). **Ceiling caveat:** the residual-gap diagnostic (`runs/m1pro-residual-gap-16k/RESULT.md`) shows fully recovering the fusion-vs-stock-MLX residual (padded-KV boolean-mask SDPA 42 % at 16K + session/seam host path 49 %) lands the candidate only AT the MLX floor (ratio 1.00), never below; per-layer Python dispatch was exonerated. **Blocked continuation (recorded for the next window):** the repo-native 20 h `orchestrate.campaign.cli continue` could not run — it requires a TERMINAL status but refuses while `consecutive_stops=3/3`, and the only streak-clearing verb (`resume-replan`) resets status to `running`, a mutually exclusive pair; and the bench-protocol fix is protected infrastructure the continuation forbids re-seeding. Owner chose to record the frontier and stop. Preserved branches: `task/qwen3-m1pro-ctx` (08e12ce4), `task/m1pro-seams-only` (878c73c1), `task/m1pro-seams-blocksoff` (a94d02ff); integration tip a2395d49. Unresolved directions: m1pro-pipelined-decode, m1pro-decoder-block-validate, m1pro-op-level-16k, m1pro-prefill-chunk. **Owner follow-up:** land the bench-protocol fix on main, then start a fresh 20 h window from main that re-qualifies `a94d02ff` first.

- 2026-10-25T08:27:21Z campaign-merge **m4ctx-baseline-profile** [STOP] gate=n/a — Humanize execution inconclusive

- 2026-10-25T10:30:50Z campaign-merge **m4ctx-baseline-r2** [FAIL] gate=PASS — Resource guard FAIL with unchanged source and prior gate/control PASS. Benchmark calibration and diagnostic coverage are incomplete. No performance win or sourc

- 2026-10-25T11:48:39Z campaign-merge **m4ctx-pipelined-generate** [FAIL] gate=PASS suite_tpot_ms 70.746840947->67.509132783 — One scheduling candidate completed its screen, registered benchmark, numerical gate, negative control and semantic review. Semantic rejection blocks acceptance.

- 2026-10-25T15:16:03Z campaign-merge **m4ctx-parity-seams-r2** [STOP] gate=PASS suite_tpot_ms 73.68894652359799->69.21708038384898 — STOP because TPOT twin calibration failed; gate 220/222, corrupted control 0/222, and all 16 frozen answers identical.

- 2026-10-25T15:53:02Z campaign-merge **m4ctx-fused-decode-r1** [STOP] gate=PASS suite_tpot_ms 69.7099834291093->66.05961778740041 — One bit-exact residual-fusion candidate failed the mandatory screening rule; no registered benchmark or source admission.

- 2026-10-25T17:09:41Z campaign-merge **m4ctx-prefill-r1** [WIN] gate=PASS suite_tpot_ms 69.27034137800898->65.72441798026396 — Worker WIN under the compiled floor amendment; suite TPOT 69.270341 to 65.724418 ms, 10 valid blocks, gate 220/222, control 0/222 and 16 identical answers; inde

- 2026-10-25T17:39:13Z campaign-merge **m4ctx-surround-r1** [STOP] gate=PASS suite_tpot_ms 65.44242027162608->65.06885777954145 — One exact Q/K fusion candidate failed the pre-registered screen; no formal benchmark or source admission, with numerical gate, control and frozen-output review 

- 2026-10-25T17:55:59Z campaign-merge **m4ctx-surround-r2** [STOP] gate=n/a — Archive-only implementation-blocked STOP at unchanged verified base; no composed candidate, registered performance result, gate, or semantic acceptance.

- 2026-10-25T18:57:18Z campaign-merge **m4ctx-surround-r3** [ENABLE] gate=PASS suite_tpot_ms 67.94956463779708->66.64931626772616 — Worker ENABLE with a stable 1.946210 percent paired gain, admitted by the prospectively authorized MLX-floor-only exception, with gate/control PASS and sixteen 

- 2026-10-25T19:18:15Z campaign-merge **m4ctx-addnorm-r2** [STOP] gate=PASS suite_tpot_ms 66.77988204728894->66.70328674407233 — One bit-exact residual-fusion candidate failed the prospective 16K screen; numerical and semantic checks pass, but no benchmark or source admission is justified

- 2026-10-25T20:49:14Z campaign-merge **m4ctx-final-tip** [STOP] gate=PASS suite_tpot_ms 66.60215664958841->66.5270910472813 — STOP measurement complete at unchanged verified integration tip; no source admission or speedup claim.

## Imported 2026-10-30 from campaign clones not yet on main

These lines were written on the M4 mini and M1 Pro campaign clones (MiniCPM5 M4 decode and ANE, Qwen3 M4 context round 2, Qwen3 M1 Pro decode bandwidth, MiniCPM5 M1 Pro context) and never reached GitHub main. They are copied verbatim, sorted by date; their run archives are under `runs/`.

- 2026-10-18T15:10:52Z campaign-merge **minicpm-flow-v3-calibration** [STOP] gate=n/a — Read-only calibration blocked before model execution by EPERM opening the mandatory Metal lock; source unchanged and CPU smokes PASS.

- 2026-10-21T00:27:00Z campaign-merge **minicpm-flow21-v3-calibration-r1** [STOP] gate=n/a — Humanize execution inconclusive

- 2026-10-21T01:15:38Z campaign-merge **minicpm-flow21-v3-calibration-r2** [STOP] gate=n/a — Blocked before any model timing by a missing frozen FP32 oracle tensor; CPU locks, smoke and semantic review all passed, and the one calibration draw remains un

- 2026-10-21T03:42:56Z campaign-merge **minicpm-flow21-v3-calibration-r3** [STOP] gate=n/a — Read-only calibration stopped before any timing arm; numerics and all 16 semantic pairs pass, CONTROL PASS is captured, and the registered gate exits GATE ERROR

- 2026-10-21T03:54:00Z campaign-merge **minicpm-prefill-rows-norm-composition** [STOP] gate=n/a — Implementation composed and CPU-verified, then PARKED because the dispatch fence denied commit/object/ref/worktree writes required by TASK section 1a; no gate, 

- 2026-10-21T06:12:16Z campaign-merge **minicpm-prefill-final-layer-rows** [ENABLE] gate=PASS equal_category_geomean_request_latency_ms 1475.0->1466.81 — Layer41 Q/attention/o_proj/post-norm/MLP/residual for prompt rows 0..N-2 are consumed by nothing; pruning them preserved every K/V bit and admitted a stable +0.

- 2026-10-21T06:27:35Z campaign-merge **minicpm-prefill-gemm-efficiency** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1497.8542788594204->1497.8542788594204 — Read-only diagnostic; unchanged dispatch HEAD passes qualify gate and control, all 16 answer pairs are byte-identical, and measured prefill-GEMM headroom is a 2

- 2026-10-21T06:35Z manager-note **minicpm-prefill-final-layer-rows** [NOT ADMITTED — timing inconclusive] — Correction to the campaign-merge line above, which copies the worker's front matter. Independent verification (campaigns/minicpm5-m4-flowtest-20261021/independent-verification/minicpm-prefill-final-layer-rows/20261021T053552.754826Z-0a557904) was RED: gate v2 numerics PASS (0.953× budget), semantic accepted, but paired v3 hit futility at quartet 8 (HL −0.138%, p_faster 0.727), so there was no merge. The worker's own draw was +0.703% (p 0.00098, 10/10). The mechanism is K/V bit-exact; its predicted ≈ +0.6% has ≈ 0.2 power at n=10 on this host. Do not redraw unchanged; reopen only under a higher-power protocol.

- 2026-10-21T06:35Z manager-note **minicpm-prefill-rows-norm-composition-r1** [FAIL] gate=FAIL — The stock mx.fast.rms_norm/rope on multirow prefill (decode unchanged) fails gate v2 numerics on 3/16 cases (1.023–1.049× budget) and drops one retrieve-en-summary bullet. Last-layer row pruning alone passes. Evidence: campaigns/minicpm5-m4-flowtest-20261021/preparation/evidence-composition-r1/.

- 2026-10-21T06:46:21Z campaign-merge **minicpm-prefill-small-m-gemm** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1497.8542788594204->1497.8542788594204 — Read-only prototype; unchanged HEAD 206ec958 passes smoke, the registered qualify gate and the negative control, all 16 answer pairs are byte-identical, and a h

- 2026-10-22T01:33:49Z campaign-merge **minicpm-ane21-calibration** [STOP] gate=PASS — Read-only calibration PASSED on the new ANE interpreter; A/A is usable at 10/10 valid quartets, numerics and 16/16 semantic pairs pass, CONTROL PASS, and the AN

- 2026-10-22T02:56:10Z campaign-merge **minicpm-ane-prefill-gemm-probe** [STOP] gate=PASS equal_category_geomean_request_latency_ms 1506.17->1506.17 — MiniCPM5 prefill MLPs run fully on the M4 ANE in FP16 and are 0.49-0.62x the GPU MLP wall per call at T>=512, but the all-layer fused in-engine screen fails one

- 2026-10-22T03:27:35Z campaign-merge **minicpm-ane-prefill-mlp** [STOP] gate=n/a equal_category_geomean_request_latency_ms 1517.62->2130.49 — Stage A-C pass (L*=39, gate v2 GATE PASS), but the stage-D arm screen stops the task - both B arms swap-contaminated and long-prompt TTFT 2.25-3.78x the A mean.

- 2026-10-22T05:16:17Z campaign-merge **minicpm-ane-prefill-bounded** [STOP] gate=n/a equal_category_geomean_request_latency_ms 1506.28->1539.78 — K*=21 ANE prefill MLP passed gate_v2 numerics (max rms/budget 0.9524) but the pre-registered ABBA screen failed D1 (one B arm swap-contaminated), D2 and D3; sto

- 2026-10-22T06:22:43Z campaign-merge **minicpm-ane-prefill-k12** [STOP] gate=n/a equal_category_geomean_request_latency_ms 1516.24->1511.69 — K=12 ANE prefill MLP passed gate_v2 numerics (max rms/budget 0.9524) and a swap-clean ABBA screen, but D2 failed on retrieve-en-exception (68-113 ms saved vs th

- 2026-10-22T06:47:00Z campaign-merge **minicpm-ane-decode-penalty** [STOP] gate=PASS — A registered read-only phase diagnostic on the unchanged HEAD did not reproduce the MLX decode slowdown after an ANE-bound prefill (ANE p_S2 0.984/0.996, p_S2b 

- 2026-10-26T01:02:09Z campaign-merge **r2-prefill-proj-concat** [STOP] gate=PASS suite_ttft_ms 26591.6641441072->26716.37372634723 — One exact-at-declared-context-shapes prefill concat candidate failed its fixed TTFT screen; numerical gate, negative control and semantic review pass, but no so

- 2026-10-26T01:38:18Z campaign-merge **r2-prefill-attn-exact** [STOP] gate=n/a — Humanize execution inconclusive

- 2026-10-26T02:44:57Z campaign-merge **m1pro-starting-source-measure** [STOP] gate=PASS suite_tpot_ms 52.667->52.705 — Read-only A/A measurement of the M1 Pro starting source; complete 10-valid-block bench (3 of 13 blocks void, contended), gate and control green, 1K/16K profiles

- 2026-10-26T03:00:18Z campaign-merge **r2-prefill-schedule** [STOP] gate=PASS suite_ttft_ms 26332.4374316572->26351.373842802583 — One bit-exact lazy-tail schedule failed formal TTFT admission; numerical gate, negative control and all sixteen frozen-answer comparisons passed.

- 2026-10-26T04:14:03Z campaign-merge **m1pro-hostsync-cleanup** [STOP] gate=PASS suite_tpot_ms 52.667->52.7247 — Preflight restored exact token equality (128/128 at 1K/4K/16K, deterministic) and the ported window-2 seam hoist is bit-identical (452 norm + 112 RoPE tensor pa

- 2026-10-26T04:25:01Z campaign-merge **r2-prefill-cpu-gpu-split** [ENABLE] gate=PASS suite_ttft_ms 26342.716511597155->25856.190259219846 — Worker ENABLE for the exact M4 BF16 context workload; independent supervisor verification remains required before source integration.

- 2026-10-26T05:15:08Z campaign-merge **r2-prefill-cpu-split-tune** [STOP] gate=n/a suite_ttft_ms 25671.330694480275->25618.27912400622 — Exact numerical parity passed but the sole prescribed screen rejected shared casts; no registered benchmark or quality acceptance claimed.

- 2026-10-26T05:34:15Z campaign-merge **r2-prefill-tail-merge** [STOP] gate=n/a — One committed prefill-tail candidate passed smoke, 82 focused tests and the source guard, then stopped on a frozen-reference collector provenance mismatch befor

- 2026-10-26T06:13:34Z campaign-merge **m1pro-starting-source-r8a6df469** [WIN] gate=PASS suite_tpot_ms 53.911->53.847 — Read-only A/A requalification of the unchanged M1 Pro dispatch source 8a6df469 on the amended bench; 10 valid blocks, tokens_ok true, twin usable, GATE PASS 216

- 2026-10-26T06:20:51Z campaign-merge **r2-prefill-tail-merge-r2** [STOP] gate=n/a — One reused tail-merge candidate passed smoke, 82 focused tests, source guard, local numerics and frozen-answer review, then failed the prescribed paired screen;

- 2026-10-26T07:47:16Z campaign-merge **r2-prefill-tail-merge-small** [STOP] gate=PASS suite_ttft_ms 25707.28287697978->25770.806449280783 — One scoped candidate passed identity checks, smoke, 90 tests, frozen-answer review, screen, numerical gate and corrupt control, but failed registered performanc

- 2026-10-26T07:59:23Z campaign-merge **r2-final-tip** [STOP] gate=n/a — Archive-only STOP with zero benchmark samples because the prescribed launcher could not import enginetailor; final-tip measurement remains incomplete.

- 2026-10-26T09:35:01Z campaign-merge **r2-final-tip-r2** [FAIL] gate=PASS suite_ttft_ms 25803.10745380314->25990.69446881555 — Final-tip measurements collected; benchmark guard failed and calibration is incomplete; gate and control pass; sixteen semantic pairs identical

- 2026-10-27T05:25:23Z campaign-merge **m1pro-decode-bw-profile** [STOP] gate=n/a — Humanize execution inconclusive

- 2026-10-27T08:17:18Z campaign-merge **m1pro-decode-bw-profile-r2** [STOP] gate=PASS suite_tpot_ms 53.847->52.541 — Read-only A/A baseline of the unchanged M1 Pro dispatch base fd488251 — 10 valid blocks, tokens_ok, both twins usable, no TTFT cell regression, GATE PASS 216/21

- 2026-10-27T08:48:04Z campaign-merge **m1pro-decode-bw-capture** [STOP] gate=PASS suite_tpot_ms 52.541->52.541 — Read-only capture attempt on the unchanged M1 Pro base fd488251 — semantic rerun is clean (16/16 identical, receipt accepted) but no Metal System Trace capture 

- 2026-10-27T09:32:01Z campaign-merge **m1pro-custom-metal-gemv** [STOP] gate=n/a suite_tpot_ms 52.541->52.541 — Custom Metal GEMV for the B=1/L=1 decode matvec shapes is falsified at the S2 microbenchmark stage — the MLX incumbent already runs at 89-157 GB/s (96% of the 1

- 2026-10-27T09:52:45Z campaign-merge **m1pro-decode-sdpa-16k** [STOP] gate=n/a — Humanize execution inconclusive

- 2026-10-27T10:59:47Z campaign-merge **m1pro-hostsync-carry** [STOP] gate=PASS suite_tpot_ms 45.8779->45.9267 — Re-landed the r3 seam host-prologue hoist alone on the token-equal tip (bit-identical, 73 unit tests, GATE PASS 216/218, CONTROL PASS, semantic 16/16 identical,

- 2026-10-27T12:16:06Z campaign-merge **minicpm-ctx-calibration** [STOP] gate=n/a — Humanize execution inconclusive

- 2026-10-27T12:29:49Z campaign-merge **minicpm-ctx-calibration** [STOP] gate=n/a — Humanize execution inconclusive

- 2026-10-27T14:52:49Z campaign-merge **minicpm-ctx-calibration** [STOP] gate=n/a — Humanize execution inconclusive

- 2026-10-27T16:08:15Z campaign-merge **m1pro-int8-weights-r1** [ENABLE] gate=PASS suite_tpot_ms 52.491469->45.56216 — M-scoped int8_g64 weight-only lane on the fusion variant cuts suite decode TPOT 13.20% (paired HL gain 15.25%, p=9.8e-4) with TTFT unchanged and the precision g

- 2026-10-27T16:21:15Z campaign-merge **m1pro-int8-weights-r1** [ENABLE] gate=PASS suite_tpot_ms 52.491469->45.56216 — M-scoped int8_g64 weight-only lane on the fusion variant cuts suite decode TPOT 13.20% (paired HL gain 15.25%, p=9.8e-4) with TTFT unchanged and the precision g

- 2026-10-27T16:22:25Z campaign-merge **m1pro-kv-fp8-or-int8** [STOP] gate=n/a — Humanize execution inconclusive

- 2026-10-27T16:26:52Z campaign-merge **m1pro-kv-fp8-or-int8** [STOP] gate=n/a — Humanize execution inconclusive

- 2026-10-27T18:01:24Z campaign-merge **m1pro-kv-fp8-or-int8** [STOP] gate=PASS suite_tpot_ms 45.594->41.985 — 8-bit KV cuts the payload 44% but MLX's quantized-attention decomposition is dequant-bound, so decode only wins when BF16 is bandwidth-starved and 16K prefill d

- 2026-10-27T18:14:33Z campaign-merge **m1pro-exact-speculation** [STOP] gate=n/a — Measured the direction's own acceptance gate on the dispatch base and it falsifies the lever for this composition: prompt-lookup/n-gram drafting on document con

- 2026-10-27T18:21:37Z campaign-merge **minicpm-ctx-calibration-r2** [STOP] gate=PASS equal_cell_ttft_ms_sum 44344.6->44344.6 — Six-cell calibration recovered without redrawing any timing; all r0/r1 digests match, r0 twin A/A is HL -0.0768% SD 0.3196% sign-p 0.7539 on 10 blocks and the r

- 2026-10-27T19:12:02Z campaign-merge **minicpm-ane-ctx-mlp-probe** [STOP] gate=PASS ane_prefill_ms_per_layer_at_workload_T 176.499->82.992 — All 116 FP16/per-channel-int8 fused MLP programs placed every non-const op on the ANE and passed GATE PASS at the unchanged HEAD; FP16 is 0.47x the GPU MLP per 

- 2026-10-27T19:25:27Z campaign-merge **m1pro-int8-attention-projections** [ENABLE] gate=PASS suite_tpot_ms 45.567174->42.131592 — Attention-projection int8_g64 on top of the merged MLP+table lane cuts suite decode TPOT 7.54% (HL +8.12%, p=9.8e-4) at neutral TTFT with the precision gate gre

- 2026-10-27T20:04:37Z campaign-merge **minicpm-ane-ctx-per-neuron-split** [STOP] gate=PASS split_prefill_ms_per_layer_at_workload_T 173.4->126.2 — Diagnostic complete: FP16-only tier is 0.73x per-layer wall with all-ANE placement and a clean 0-swap census, but composed 42-layer numerics are 2.10x the large

- 2026-10-27T20:05:29Z campaign-merge **m1pro-decode-dispatch-count** [STOP] gate=n/a — Humanize execution inconclusive

- 2026-10-27T20:29:06Z campaign-merge **m1pro-prefill-cpu-gpu-split** [STOP] gate=n/a suite_ttft_ms 1568.8->1780.9 — One length-adaptive CPU/GPU prefill projection-column split candidate falsified its pre-priced S1 at 4K on this host; the lane is committed opt-in-only with its

- 2026-10-27T20:53:30Z campaign-merge **minicpm-ctx-decode-penalty-attribution** [STOP] gate=PASS — Diagnosed (no source change) the post-ANE-prefill decode penalty as host memory pressure from the Core ML/ANE footprint that survives close, not ANE runtime res

- 2026-10-27T23:20Z manager-note **minicpm-ctx-candidate-admission** [FAIL — falsified, not admitted] gate=ane PASS — Length-thresholded ANE FP16 prefill candidate (whole-layer fused MLP, K=12 per the attribution clean regime; short prompts stay GPU, decode never ANE) passed gate_ane (agreement 1.0, controls reject) and measured 8.2% equal-cell TTFT gain over 9 clean blocks (44450.9->40818.1 ms sum), but the six-case free-running complete-answer review caught it changing a minicpm5-agent-4096 answer (software 85.10->84.10, total_cents 30260 inconsistent with category totals 30445) while the ANE-off control reproduced the frozen original exactly. The two-oracle numeric gate did not surface this; the semantic review stage did. Direction disposed tested_fail/CORRECTNESS_FAIL; task itself failed at worker_timeout on a handoff scope violation (tests path outside source_change_paths — see campaigns/minicpm5-m4-ane-ctx-20261027b/FLOW-INCIDENTS.md entry 4; preserved draft in campaigns/minicpm5-m4-ane-ctx-20261027b/evidence/minicpm-ctx-candidate-admission/). Do not re-attempt an ANE long-context prefill candidate unless the free-running agent-4096 answers reproduce the frozen originals exactly.

- 2026-10-28T02:03:53Z campaign-merge **m1p-minicpm-calibration** [STOP] gate=PASS equal_cell_ttft_ms_sum 50791.65->50791.16 — Gate/known-answer/negative-control all PASS on this host and 8/8 valid A/A blocks show a +-0.32% block-level noise band, but the single registered bench run was

- 2026-10-28T05:47:40Z campaign-merge **minicpm-gpu-longkv-decode** [STOP] gate=n/a equal_cell_ttft_ms_sum 44418.108->44291.259 — BF16-exact capacity extension measured +0.21% (8/9 positive blocks) on six-cell TTFT, no bench verdict because only 9 of 10 admission blocks completed before th

- 2026-10-28T07:53:38Z campaign-merge **minicpm-int8-decode-r1** [ENABLE] gate=PASS equal_cell_tpot_ms_sum 331.662->323.144 — The int8_g64 decode lane earned its admission verdict (-2.57% equal-cell TPOT sum, p=0.00098) and is integrated default-ON with the bit-exact BF16 rollback.

- 2026-10-28T08:35:51Z campaign-merge **m1p-minicpm-int8-decode** [FAIL] gate=FAIL decode_tpot_ms_documents_1024 37.75->23.79 — The M-scoped int8_g64 decode lane transfers mechanically (1.0 confident top-1, -37% 1K TPOT in first light, 2.39 GB packed) but fails MiniCPM5's frozen relative

- 2026-10-28T08:48Z campaign-merge **minicpm-int8-decode-r1** [ENABLE] gate=PASS equal_cell_tpot_ms_sum 331.662->323.144 — Owner-integrated as aee4ba04 after a collect.py regressions-field near-miss archived the green ENABLE (FLOW-INCIDENTS 5); M-scoped int8_g64 on 36 ranked gate projections, decode-only, default-ON, ENGINETAILOR_MINICPM_INT8=0 bit-exact rollback.

- 2026-10-28T09:36:46Z campaign-merge **m1p-minicpm-ane-prefill** [STOP] gate=PASS equal_cell_ttft_ms_sum 23132.9->25696.8 — Stage 1 passed on the M1 Pro ANE (2.05-2.18x per-layer MLP speedup, every compute op placed on the ANE), but the K=12 whole-layer port lost end-to-end (TTFT +10

- 2026-10-28T11:22:06Z campaign-merge **m1p-minicpm-compose** [STOP] gate=PASS equal_cell_ttft_ms_sum 50888.37->50231.58 — Gate PASS (1.000 confident agreement, control PASS) and semantic review 16/16 identical at the composed tip, and the tip measured faster than the dispatch base 

- 2026-10-28T12:32:15Z campaign-merge **minicpm-int8-tip-qualification** [STOP] gate=PASS — Read-only independent qualification of unchanged tip aee4ba04 — GATE PASS, CONTROL PASS, int8 default ON with a verified BF16 rollback, structural bench smoke a

- 2026-10-28T13:51:55Z campaign-merge **minicpm-decode-compiled-capacity** [STOP] gate=PASS — STOP after the required long-cell equality failed on three of four cells and both agent answers regressed; final numerical gate/control and 16-case agent receip

- 2026-10-28T15:46:55Z campaign-merge **minicpm-decode-pipelined-session** [ENABLE] gate=PASS equal_cell_tpot_ms_sum 335.306811835076->315.693702747657 — Request-owned device-feedback decode at5bc57e7a reduces equal-cell TPOT medians sum335.306812->315.693703ms (-5.849302percent); BENCH ADMIT, final gate/control,

- 2026-10-28T17:47:12Z campaign-merge **minicpm-decode-attention-longkv** [STOP] gate=PASS equal_cell_tpot_ms_sum 310.7264273344836->310.37784957095033 — STOP at cc8dd128 after one complete unchanged draw; TPOT median-sum310.726427->310.377850ms but paired HL0.081727percent/p0.2158203125 fails admission, both cel

- 2026-10-28T18:32:26Z campaign-merge **minicpm-decode-int8-widen** [STOP] gate=PASS — STOP at a3f4ea3d; the greedy expansion halts at its first RMS breach and the retained K0/Q0 prefix fails8K answer semantics despite GATE PASS and CONTROL PASS; 

- 2026-10-28T20:56:23Z campaign-merge **minicpm-decode-numeric-scope-preserving-capacity** [STOP] gate=PASS equal_cell_tpot_ms_sum 310.75773310231585->313.79678296855667 — STOP at6264780b after one complete10-valid-block/3-MLX-block draw; TPOT medians sum310.757733->313.796783ms and both8K guards regress despite final gate/control

- 2026-10-28T22:48:39Z campaign-merge **minicpm-decode-compose** [STOP] gate=PASS equal_cell_tpot_ms_sum 322.3331614171052->312.0848812317791 — Unchanged c354c14a completes worker source qualification; fresh TPOT median-sum322.333161->312.084881ms (-3.179406percent), paired HL3.248195percent/p0.00097656

2026-10-28 — MiniCPM5-2B / Apple M4 / six-cell longctx B1 O128 — minicpm-decode-compiled-capacity STOP, exact43b0e9af: capacity4096->8448 removes offset-bound fallback but long-cell equality1/4 and both agent financial answers regress. Registered TPOT bench unrun; no speed admission. Short gate/control and16-agent receipt independently green, archive-only; accepted661ca2b5 unchanged. Numerical dispatch envelope changes are source-established; first-divergence cause unisolated. Evidence runs/minicpm-decode-compiled-capacity/RESULT.md; lesson added to compile-fusion-of-parity-mandated-seams.

2026-10-28 — MiniCPM5-2B / Apple M4 / six-cell longctx B1 O128 — minicpm-decode-pipelined-session ENABLE, worker5bc57e7a -> campaignc354c14a: registered10valid/3MLX blocks, TPOT medians sum335.306812->315.693703ms (-5.849302%), pairedHL6.135023% p0.0009765625, TTFT guard PASS;768parent tokens exact, six meanings+16agent receipt PASS. Supervisor independently green/archived/integrated; no second independent timing draw. One physical request cache keeps logical offsets/pending capacity separate; fork rejection archived, donation cause unisolated. Evidence runs/minicpm-decode-pipelined-session/RESULT.md; existing retirement-overlap recipe extended.

2026-10-28 — MiniCPM5-2B / M4 / six-cell longctx B1 O128 — minicpm-decode-attention-longkv STOP, exact cc8dd128: separate single-token RoPE bound9216 preserves full-step/int8 bound4096 and all768 parent tokens, but one full10valid/3MLX draw has TPOT sum310.726427→310.377850ms (0.112182%), HL0.081727%, p0.2158203125, BENCH REJECT. Both guards and all quality reviews pass; supervisor green and archive-only, accepted c354c14a unchanged. Barrier sections inflate step~4x and do not establish recoverable cost; capture export timed out, no GPU attribution. Existing compile/table lessons extended; no identical redraw or scientific saturation. Evidence runs/minicpm-decode-attention-longkv/RESULT.md.

2026-10-28 — MiniCPM5-2B / M4 / six-cell longctx B1 O128 — minicpm-decode-int8-widen STOP, exact a3f4ea3d: K0/Q0 retained at the first K12 RMS breach; short gate RMS improves (1K0.020896,2K0.019607), but 8K financial meaning regresses and doc4K parity is uncertain. Gate/control/768-row BF16 rollback/16-agent receipt pass; streamed long BF16 diagnostics retained, no benchmark or speed claim. Supervisor green/archived, accepted c354 unchanged. Local projection rank is not long semantic quality; Q/K causality unisolated. Evidence runs/minicpm-decode-int8-widen/RESULT.md; existing W8 recipe extended without a gain floor.

2026-10-28 — MiniCPM5-2B / M4 / six-cell B1 O128 — minicpm-decode-numeric-scope-preserving-capacity STOP, exact6264780b: independent8448 execution envelope preserves4096 offset AND capacity precision selection;768parent tokens, state/off-rollbacks and all quality pass. One complete10valid/3MLX draw loses0.977948% TPOT sum310.757733->313.796783ms, HL-0.899284%, both8K guards fail. Supervisor green/archived; acceptedc354 unchanged. Physical cause unisolated; existing compile-seam recipe extended. Evidence runs/minicpm-decode-numeric-scope-preserving-capacity/RESULT.md. Owner acknowledges three measuredSTOPs and requires compose qualification next, no rejected redraw.

2026-10-28 — MiniCPM5-2B/M4/six-cell B1 freshKV O128 — minicpm-decode-compose read-only qualification STOP/archive_only on unchangedc354c14a, independently green/archived. Fresh10valid+3MLX/zero-contaminated draw BENCH ADMIT: TPOTsum322.333161->312.084881ms (-3.179406%), pairedHL3.248195%,p0.0009765625, both guards and full6+16 meanings PASS. Original pipeline5.85% and fresh3.18% remain separate sessions; current long paired stock gap3.76..5.19% is not a recoverable ceiling. Historic A/A TTFT-only, no TPOT calibration/twin. Owner22:20Z ends this window after compose, no further direction/redraw; broad physical/common coverage remains incomplete. Evidence runs/minicpm-decode-compose/RESULT.md and campaign REPORT.md.

- 2026-10-29T01:08:03Z campaign-merge **minicpm-decode-longoffset-int8-scoped** [ENABLE] gate=PASS equal_cell_tpot_ms_sum 311.3237393389302->298.5282938037797 — Worker ENABLE at a3e10381; TPOT median-sum311.323739 to298.528294ms, pairedHL4.221972percent p0.0009765625,10valid main plus3valid MLX blocks with zero contamin

- 2026-10-29T01:48:34Z campaign-merge **minicpm-decode-longoffset-attribution** [STOP] gate=n/a — Archive-only STOP on unchanged705aa2a6; clean production growth and observer cost measured, GQA geometry fails nomination, no registered draw or speedup; fresh 

- 2026-10-29T04:02:33Z campaign-merge **minicpm-decode-compose-2** [STOP] gate=PASS equal_cell_tpot_ms_sum 309.3021965233195->297.13595127498945 — Unchanged705aa2a6 completes worker source qualification; fresh TPOT median sum309.302197->297.135951ms, paired HL4.112715percent/p0.0009765625;10main+3stock val

- 2026-10-29T04:51:00Z campaign-merge **minicpm-metal-collector-readiness** [STOP] gate=PASS — Archive-only STOP; matched helper inputs compile, Instruments record aborts, unchanged705aa incumbent gate/control and fresh16-case semantic review pass.

- 2026-10-29T05:18:32Z campaign-merge **minicpm-metal-direct-clock-canary** [STOP] gate=PASS — Synthetic public clock readiness succeeds at eight of eight records with incumbent gate control and fresh sixteen-case semantic review green; STOP and archive o

- 2026-10-29T06:04:38Z campaign-merge **minicpm-metal-completion-observer** [STOP] gate=PASS validated_production_observer_cases 0.0->0.0 — Read-only STOP at unchanged705aa; readiness0/6 due180gate+84control encoded-zero callbacks despite valid production traces all24answers/state and six disturbanc

- 2026-10-29T07:01:19Z campaign-merge **minicpm-metal-typed-pipeline-attribution** [STOP] gate=PASS — Mandatory read-only STOP with typed observer SLA6/6; gate/control/fresh16 review pass, source unchanged705aa, and physical bottleneck/removable cost remain unkn

2026-10-29T07:41:12Z — MiniCPM decode window2 deliberately terminal stopped_incomplete under owner07:20 conditional-close authority. No source-ready direction with isolated headroom/prepared implementation and a complete remaining protocol; originalhardend10:52:17/counts/gates preserved, sourcecutoff07:40. Qualified705aa retained (4.110013% original admission and3.933449% fresh confirmation, separate draws); all7tasks verified/archived/cleaned.3PARKED/11unresolved methods remain, no saturation/publicdelivery claim. Evidence campaign RESULT.md and committed REPLAN/CLOSEOUT-REVIEW; canonicalcloseoutreceipt1749bca1....

2026-10-29 — MiniCPM5-2B/M4/six-cellB1freshKV O128 — minicpm-decode-longoffset-int8-scoped ENABLE, workera3e10381 -> campaign705aa2a6, independently green/archived. Fixedshort36/long33 gate set omits0/1/11 atlong offsets; one10valid+3MLX/zero-contaminated drawTPOTsum311.323739->298.528294ms(-4.110013%),HL4.221972%,p0.0009765625,bothguards; all6+16meanings andBF16rollback PASS. Conditional reversion effects do not add; layer20 repairs finances but loses a document constraint and is rejected before bench. ExistingW8 lesson extended. Pure compiler/traffic cause and physical attribution remain unknown; no second timing draw or scientific saturation. Evidence runs/minicpm-decode-longoffset-int8-scoped/RESULT.md and campaign preparation/int8-manager-audit.json,int8-manager-semantic-review.json.

2026-10-29 — MiniCPM5-2B/M4 — minicpm-decode-longoffset-attribution STOP on unchanged705aa, independent incumbent quality/source green and archive complete. No nominated source or registered gain draw. Clean local consumer growth8.400729ms vsstock4.773896ms is not a KV-only ceiling; retained-oldKV ABBA adds0.995386/7.678709ms near1K/8K and one extra allocation. GQA query-row screen changes8/24 sampled8K tokens and offers no local saving; destructive1024-key timing is inadmissible. Invalid dual-residency v1/v2 retained, corrected v3 separate processes used. Completed bounded nomination is tested_stop; broader donation-safe production attribution stays PARKED on explicit follow-up. No scientific saturation or physical traffic claim. Evidence archivedRESULT and campaign ATTRIBUTION-FRONTIER-RECONCILIATION.md; existing retirement-overlap recipe extended.

2026-10-29 — MiniCPM5-2B/M4 — minicpm-decode-compose-2 successful read-only source qualification on exact705aa, independently green and durably archived after external raw-reference storage recovery. Fresh10valid+3stock/zero-contaminated drawTPOTsum309.302197->297.135951ms(-3.933449%),HL4.112715%,p0.0009765625,bothguards;2shortFP32,4longBF16/512positions511top1matches and all6+16meanings pass. All60 original compact files byte-equal; oversized reference arrays retained outsideGit with originals/copies/hash/producer manifests, no source/gate/cap/clock change. No new source/default or public target delivery. Broader donation-safe attribution stays PARKED and campaign remains running under original hard wall; no scientific saturation. Evidence archivedRESULT/META and campaign preparation/compose-manager-audit.json,compose-retention-recovery-audit.json.

2026-10-29 — MiniCPM/M4 collector-readiness STOP, unchanged705aa, independentincumbentQAgreen/archived. Matched installedXcodeSDK/privatecaches fix actualworkercompile,templatebind passes, but InstrumentsrecordSIGABRT-6 beforecapture;0rows is unavailable sentinel, not zeroGPUwork or hardwareimpossibility. No modelbenchmark/source/default/permissionchange. FormalCPUprep reviewed/acknowledged; threeSTOPreplan preserves scienceincomplete and selects a distinct documented publiccommandbuffer clockcanary only after CPUAPIcompileproof. Existingregistration-history preconditionsnotreached, no newrecipe. Evidence runs/minicpm-metal-collector-readiness/RESULT.md and campaign REPLAN-AFTER-THREE-STOPS.md.

2026-10-29 — MiniCPM/M4 public-clock readiness STOP/archive-only on unchanged705aa, independently green and archived. One fixed synthetic run yields8/8 completed finite positive public command-buffer records with strict host containment; manager recomputation and fresh16-agent output comparison pass. This establishes synthetic API access despite the separate Instruments preflight failure, not production GPU-busy, kernel cost, bandwidth or a source gain. Keep the local draft as an archived observation; separately review an MLX observer before any new device request. Evidence runs/minicpm-metal-direct-clock-canary/RESULT.md and campaign preparation/direct-clock-manager-audit.json.

2026-10-29 — MiniCPM/M4 actual-object completion-observer STOP0/6, unchanged705aa, independently green/archived after native-library external retention recovery. Full tiny/observedgate/control/four six-cellABBA set completes; all24 production/24warmup answers and42-layer scalar metadata equal accepted source, six disturbance ratios<=1.03(max1.02765), release8active/0cache. Full validity fails on264 event-only zero-span gate/control rows; mechanical callback counts balance and production traces have zero invalid rows. Preserve the frozen STOP; signal/wait aggregation leaves cause unknown, no shader/GPUbusy/traffic/headroom claim.97other files unchanged after archive recovery; no protected tools changed. Evidence runs/minicpm-metal-completion-observer/RESULT.md and campaign preparation/completion-observer-manager-audit.json,completion-event-semantics-review.md.

2026-10-29 — MiniCPM/M4 typed-pipeline diagnostic STOP/archive-only with6/6readiness on unchanged705aa, independently green/archived. All callbacks/types/64function names/24measured+24warmup answers/42layerstates/fresh16 and six disturbance screens(max1.00459) pass;339new event-only zero rows remain typed synchronization records. Whole-buffer groups mix SDPA/GEMV/QMV/norm/copy and isolate no removable source term. Owner07:20 authorizes deliberate incomplete closure if no ready source fits; reviewed replan chooses that branch, preserves qualified4.110013% admission/fresh3.933449% confirmation and3parked/11unresolved methods. No gate/clock extension, source redraw, saturation or delivery claim. Evidence campaign REPLAN-20261029T0720Z.md,CLOSEOUT-REVIEW.md and runs/minicpm-metal-typed-pipeline-attribution/RESULT.md.

- 2026-10-30T18:24:41Z campaign-merge **dlite-verify-split** [STOP] gate=PASS — At tip 24addb7a (=3e26038e engine.py, GATE PASS 0.99128/zh 0.98889, self 2917/2917), the 8-row verify is 84.2/86.7% of the median decode round and splits into p

- 2026-10-30T19:23:48Z campaign-merge **dlite-batch-verify** [STOP] gate=n/a — Precondition probe falsified the padded-batch lane at the Qwen3.5-4B verify shapes (MLX 0.32.3, M4): incumbent M=8 projections are already folded at ~100% of pr

- 2026-10-30T23:11:22Z campaign-merge **dlite-rollback-apply** [WIN] gate=PASS weighted_request_ms 15067.2->12133.6 — WIN admitted on commit 3e26038e vs base 3d57cb30: median weighted request 15067.2 -> 12133.6 ms (-19.47%), 20/20 paired samples positive across 5 valid blocks,

- 2026-10-31T00:01:39Z campaign-merge **dlite-adaptive-off** [STOP] gate=PASS — Precondition probe at the composed tip 681515e6 (two fresh processes, both Metal locks, 3 visits/arm) measured plain decode 15-213% SLOWER than speculation on a

- 2026-10-31T00:01:54Z campaign-merge **dlite-head-quant** [ENABLE] gate=PASS weighted_request_ms 11999.1->11849.7 — The quantized draft head admitted: +1.288% weighted e2e over 24addb7a on 5 valid blocks (BENCH ADMIT, p=0.03125) with GATE PASS, 100% self-consistency, unchange

- 2026-10-31T02:37:58Z campaign-merge **dlite-compose** [ENABLE] gate=PASS weighted_request_ms 14944.4->11884.5 — Composed tip 1ae648b8 QUALIFIES on all 26 cases: -20.48% median weighted request ms vs a7a1b2f2 (20/20 pairs positive over 5 valid blocks), GATE PASS with 100%

- 2026-10-30T23:18:44Z campaign-merge **jev-vision-tower-accept** [ENABLE] gate=PASS suite_ms 24372.5->23876.3 — Acceptance continuation: cherry-picked verified candidate 3d0fbc3 as 44d0b5d, GATE PASS, registered bench ADMITTED at +2.12 % HL suite gain with 12/12 valid sta

- 2026-10-31T04:16:48Z campaign-merge **jev-profile-r2** [STOP] gate=n/a — Humanize execution inconclusive

- 2026-10-31T05:20:35Z campaign-merge **jev-profile-r2b** [STOP] gate=PASS suite_ms 4707.4->4707.4 — Tip attribution (vision compile default-on): row 655 request 4707 ms = vision tower 33.8 %, GDN layers 22.0 %, full attention 6.0 %, MLP 35.5 %, head/preprocess

- 2026-10-31T06:17:09Z campaign-merge **jev-ane-fit-probe** [STOP] gate=n/a — Humanize execution inconclusive

- 2026-10-31T07:33:26Z campaign-merge **jev-ane-handoff-probe** [STOP] gate=PASS suite_ms 2978.8->2978.8 — A04 column-split no-go (dispatch blocks through completion; suite -0.58% projected, 6-tile 1.61x); 1.69 GB fused FP16 text-MLP program set holds swap-clean resi

- 2026-10-31T12:11:46Z campaign-merge **jev-ane-mlp-offload-r2** [STOP] gate=n/a — Humanize execution inconclusive

- 2026-10-31T13:25:56Z campaign-merge **jev-ane-mlp-offload-r3** [STOP] gate=n/a suite_ms 24345.6->26696.9 — Measured falsifier: the cross-process bridge consumes the whole isolated ANE MLP advantage at every offloaded shape; all four offloaded timing rows regress 14-1

- 2026-11-01T01:39:24Z campaign-merge **jev-vision-tower-2-verify** [WIN] gate=PASS suite_ms 23878.0->23738.8 — Cherry-picked 75a5a0c verified end to end: 12/12 valid twin blocks, candidate +0.544% suite (p 2.4e-4, twin A/A usable, no row slower), bit-exact tower outputs 

- 2026-11-01T04:33:50Z campaign-merge **jev-vision-tower-2-enable** [ENABLE] gate=PASS suite_ms 23864.2->23723.4 — Confirmation enable task: cherry-picked preserved variant E (now cd8a39e) onto tip e805159, bit-exact on rows 655/1567, registered 12-block twin bench ADMITTED 

- 2026-11-01T07:20:53Z campaign-merge **jev-fp16-compute** [WIN] gate=PASS suite_ms 23728.8->20252.0 — Whole-forward FP16 with FP16 tower pos/rpe: registered twin bench ADMITTED at +14.65 % suite (20252.0 vs 23728.8 ms, 12/12 blocks, all 8 rows +15-17 %) and gate

- 2026-11-01T10:12:41Z campaign-merge **jev-compose** [STOP] gate=n/a — Humanize execution inconclusive

2026-11-01 — MiniCPM-OCR-Jev / Apple M1 Pro / jev-m1pro-20261101e window close — 1 WIN + 1 ENABLE, tip 23878.0→20252.0 ms (−15.2% this window; −16.9% since the 24372.5 lineage open). jev-fp16-compute WIN (bba2783f): consistent whole-forward FP16 (weights/embeddings/activations, stock norm/softmax accumulation, FP32 logits/head, FP16 tower pos/rpe) admitted +14.65% on the 12-block twin (all 8 rows +15-17%), gate_final PASS mean KL 0.084x stock, default-on with JEV_FP16_COMPUTE=0; prior FP16 negative confirmed as mixed-dtype artifact — consistency, not FP16, was the operative variable. jev-vision-tower-2-enable ENABLE (f43e74c6) under amendment ENABLE-BAR-20261101: preserved variant E cherry-picked, +0.56% third independent draw. jev-gdn-in-proj subsumed (FP16 converted all GEMM families). jev-compose STOP archive-only, execution inconclusive; supervisor verify of unchanged bba2783f ALL GREEN (GATE PASS mean KL 1.35e-5, control convicted), preserved bench 12/12 stable with outputs identical and composed suite 20260.0 ms (−0.04% vs FP16 arm), but the twin ran as an A/A self-twin (baseline_ref==candidate_commit) so admitted=false by the unchanged-candidate rule — read-only compose qualification of an unchanged tip must bench against a genuinely different base or rely on constituent admissions plus fresh gate/control draws. r2b attribution expired at the 20252 ms tip; next window starts with post-FP16 re-attribution (ceiling-estimates-expire-when-the-tip-moves). Evidence runs/jev-fp16-compute/RESULT.md, runs/jev-vision-tower-2-enable/RESULT.md, runs/jev-compose/RESULT.md; reviews in campaigns/jev-m1pro-20261101e/planning/reviews/.

- 2026-11-01T12:19:39Z campaign-merge **jev-ane-overlap-probe** [STOP] gate=PASS suite_ms 20266.6->20266.6 — Isolated per-layer GO for in-process Core ML (46 vs 61 ms), but the in-forward falsifier is the lazy-graph drain: the first in-layer eval pays the whole upstrea

- 2026-11-01T13:08:26Z campaign-merge **jev-profile-r3** [STOP] gate=PASS suite_ms 2538.4->2538.4 — Read-only attribution of the FP16 tip (20252-ms class): row 655 = vision 34.2 % (pre 1.7, body 32.1, merge 0.4), GDN 20.4 %, attention 6.9 %, MLP 36.1 %, head/p

- 2026-11-01T15:58:07Z campaign-merge **jev-vision-preblock-fuse** [WIN] gate=PASS suite_ms 20243.6->20073.7 — GEMM-form patch-embed pre-block admitted WIN at +0.89% suite (12-block twin, p=2.4e-4, all 8 rows faster) with gate_final PASS (mean KL 1.19e-5) and control rej

- 2026-11-01T17:46:20Z campaign-merge **jev-ane-wavefront-probe** [STOP] gate=PASS suite_ms 2546.4->2212.0 — GO — wavefront K=2 PAD=1408 beats the FP16 tip on all four long rows (10.0-17.9%, suite -13.1%, max|dp| 0.0073, gate PASS unchanged); read-only probe, integrati

2026-11-01 — MiniCPM-OCR-Jev / Apple M1 Pro / jev-m1pro-20261101f window close — 0 merges, campaign escalated terminal with a measured-but-unadmitted 12% class candidate. Inherited tip 20252.0 ms (FP16 compute + vision pre-block memoization). jev-vision-preblock-fuse WIN by measurement (+0.892% suite, GEMM-form patch-embed, candidate 4f3d00e) archived vs the 5% bar; amendment ENABLE-BAR-20261101F registered and confirmation task written for the next window. Owner CORRECTION.md re-attributed the ANE overlap probe's in-forward falsifier (lazy-graph drain = attribution; real mechanism = serialization on the layer dependency chain; wavefront overlap = the admissible pattern). jev-ane-wavefront-probe GO (K=2 PAD=1408, all four long rows +10.0-17.9%, projected suite -13.1%, max|dp| 0.0073). jev-ane-wavefront candidate: every measurement stage completed on the task branch (9f8b7e0) — stage-2 numerics in probe classes, GATE PASS + CONTROL PASS under the coreml interpreter (mean KL 0.085x stock), stock fallback bit-exact, twin bench paired medians -11.6% suite (HL -12.63%, p 1.5e-5, twin usable, all_stable) — but the executor ended without a source-bound RESULT before the pinned deadline (worker_timeout FAIL), the registered bench voided 16/16 blocks on the arm-blind vm_stat swapouts contamination rule (host entered the window at ~1.16e8 swapouts vs ~9.2e7 in every clean bench; the manager session's own ~4.8 GB RSS after 9.5 h is a contributor), and the handoff boundary check rejects tests/test_jev.py outside the task's source_change_paths (manager task-spec omission). Owner rescore under amendment rank_stats a2bd8d50 (PR #136) admits 13/16 blocks at +12.43% p 1.2e-4. Escalated terminal at 22:12Z with the candidate preserved. Next window: (1) re-land 3b46632+9f8b7e0 with tests declared in source_change_paths + clean-host registered bench (mechanism measured twice, gates green — highest-value item in the queue); (2) preblock ENABLE confirmation (4f3d00e preserved green); start the manager session lean. Evidence runs/jev-ane-wavefront/owner-rescore/, campaigns/jev-m1pro-20261101f/planning/reviews/jev-ane-wavefront.json; window record campaigns/jev-m1pro-20261101f/PLAN.md.

2026-11-02 — MiniCPM-OCR-Jev / Apple M1 Pro / jev-m1pro-20261101f owner integration — jev-ane-wavefront WIN (9f8b7e0, owner merge into clone main). The GPU/ANE diagonal wavefront runs the fused text MLP of K=2 chunks (PAD=1408) on the ANE while the GPU runs the next unit's mixer. It applies only to rows with 1600 < T <= 2816, and only under minicpm-ocr-env-coreml. The owner applied swap tolerance #136 (campaigns/jev-m1pro-20261101f/RESULT.md). Under it, the registered twin bench keeps 13/16 blocks: suite +12.43 %, p 1.2e-4, twin -0.05 % usable, no cell regression. Rows: 655 +19.4 %, 1196 +17.0 %, 1177 +12.5 %, 1481 +10.0 %. gate_final PASS (worst 0.42x stock, KL 0.085x) and CONTROL PASS. Lesson: the candidate's 24 resident Core ML programs page about 1 GB per block on the 16 GB host. The strict any-swap-out rule voided every block, and the worker misread this as host-wide paging. Next: K=4, idle wake penalty, persistent feed buffers, smaller ANE residency. Rollback: JEV_ANE_WAVEFRONT=0. Evidence: runs/jev-ane-wavefront/RESULT.md.

- 2026-11-02T04:10:18Z campaign-merge **minicpm5-wf-probe-1** [STOP] gate=PASS long_cell_latency_ms 4948.4->4948.4 — Archive-only MiniCPM5-2B/M4 wavefront transfer probe: GATE/CONTROL PASS and ANE placement+numerics PASS, but overlap pricing shows no GPU/ANE concurrency on M4 

2026-11-02 — MiniCPM5-2B / Apple M4 / campaign minicpm5-wavefront-transfer-m4-20261102 (bounded archive-only G6 lane, issue #148) — NO-GO transfer study, 0 merges by design. Fresh sixteen-case natural baseline under the prepared torch-free env (gate 0.99307, control rejected, 13/16 answers token-identical, 3 wording-only reviewed equivalent; long cells 4948.4/4455.7 ms). The Jev M1-Pro GPU/ANE wavefront does NOT transfer as probed: (1) no concurrency — composed GPU-mixer + blocking-ANE-predict unit equals the serial sum (21.74 vs 21.27 ms; A/A healthy at 4.65% false-admission, 98.6% power at 0.5%), while the ANE MLP unit itself is genuinely ~1.9x the GPU BF16 MLP at PAD1024 and places fully on the NE (FP16 rel-RMSE 7.3e-4 vs GPU BF16 4.3e-3 against the FP64 oracle); (2) GPU-only K=2 chunking is not bit-exact at the boundary — one-BF16-ULP layer-0 KV onset with monotone 42-layer amplification, shape-dependent tiling reduction order (unconfirmed rounding hypothesis per owner direction; top1/decode/whole answers preserved; tolerance/answer protocol deferred to a later independently reviewed bounded task). Verify RED was worktree hygiene only (uncommitted new files in protected ecosystem paths); gate PASS, no source changed, nothing merge-eligible. Recipes: m4-blocking-ane-predict-yields-no-gpu-concurrency (ANTI), chunked-prefill-bf16-tiling-breaks-bit-exactness (CONDITIONAL). G6 remains PARTIALLY COMPLETED: the same-model cross-chip third cell (MiniCPM5/M1 Pro) was not prepared — assets are root-owned on another host. Evidence runs/minicpm5-wf-probe-1/; review record campaigns/minicpm5-wavefront-transfer-m4-20261102/planning/reviews/.

- 2026-11-02T10:20:01Z archive-only **minicpm5-wf-probe-2** [STOP] gate=NOT_RUN long_cell_prefill_latency_ms 2661.2->1749.7 — Re-pricing of the K=2 GPU/ANE wavefront after the owner reopen; both probe-1 closure mechanisms overturned with receipts; STOP moves to resident ANE program footprint

2026-11-02 — MiniCPM5-2B / Apple M4 / campaign minicpm5-wavefront-transfer-m4-20261102 (reopened cell minicpm5-wf-prefill-transfer, archive-only, 0 merges by design) — the two mechanisms that closed probe-1 are **overturned**, and the direction re-closes TESTED_STOP on a different falsifier. (1) Concurrency holds on M4: probe-1's composed arm called `mx.eval` on the GPU mixer before the blocking ANE `predict`, so it was a serial program by construction. With `mx.async_eval` the attention submitted behind 83 ANE predicts per cell needed only 2.85 / 1.96 ms of additional wait in total. (2) K=2 chunking is bit-exact: the layer-0 KV drift was MLX 0.32.3 split-K GEMM dispatch for `k_proj`/`v_proj` (N=256, K=2048 take `steel_gemm_splitk_axpby` when `ceil(M/16)*ceil(N/16) <= 1024` and `K >= max(M,N)`), not inherent chunking rounding. Padding k/v inputs to 1025 rows pins every chunk onto the regular kernel; the wavefront-order GPU arm is then bitwise equal to the production prefill in all 42 KV layers and in the logits on both long cells. Re-priced on the real 42-layer forward, 3 arms x 6 interleaved rounds with arm order rotated, arm distributions non-overlapping: wavefront prefill 1749.7 / 1811.0 ms against the production prefill's 2661.2 / 2652.5 ms = **-34.25% / -31.72%**; the schedule's own cost (per-pair eval) is +2.06% / +2.25%, so the ANE lane is worth ~36% / ~33% like-for-like. STOP on a falsifier probe-1 never reached: the timing arm used one compiled layer-20 program standing in for all 42 (valid for timing, identical 2048-6144-2048 shape at tile 1024, and the reason the wavefront arm's own values differ from `full`). A real engine needs 42 programs at 75,517,159 bytes compiled each = 2.95 GiB, on top of the measured 10.13 GiB MLX peak, against a 12 GiB process cap on a 16 GiB machine. That 2.95 GiB is a bound from compiled size, not a measurement of resident cost — measuring it is step one of any reopen. Reopen trigger: a measured per-layer footprint design (int8/palettized weights, a swap-in schedule, one dynamic-weight program, or fewer wavefront layers chosen by measured benefit). Recipes revised: m4-blocking-ane-predict-yields-no-gpu-concurrency ANTI -> CONDITIONAL, chunked-prefill-bf16-tiling-breaks-bit-exactness cause UNCONFIRMED-ROUNDING -> CONFIRMED-DISPATCH with the pin. Ran under both Metal locks queued behind the foreign job; swap unchanged (2447.19 MB before and after), free disk 36.27 GiB. Evidence runs/minicpm5-wf-probe-2/; direction re-disposed at manifest revision 309.

2026-11-03 — MiniCPM5-2B / Apple M4 / probe-3 residency measurement (owner, archive-only, 0 merges by design) — probe-2's STOP clause is **measured** and the proxy it used was wrong on both axes. probe-2 closed the reopened cell on "42 resident ANE programs are 2.95 GiB against a 12 GiB process cap", explicitly a bound from compiled size and named in RESULT.md as "step one of any reopen". probe-3 built all 42 per-layer fused FP16 MLP programs from real BF16 weights (identical 2048-6144-2048 at tile 1024, s_in=s_down=8; 42 x 75,517,159 B compiled = 2.954 GiB, all_same_size), compiled them **one subprocess per layer** so no MIL compiler working set is charged to residency (a 2-layer smoke charged 329.2 MB to a compiling layer vs 2.55 MB to a cached one, inflating the ratio to 2.61), then loaded all 42 in a clean process reading mach phys_footprint per load and per predict. Result 1: task footprint is **373.44 MB**, measured_over_bound **0.123** — the 12 GiB process cap is not the binding constraint, and probe-2's number was 8x high. 42 loads cost 7.1 MB of footprint in total (delta_load 0.02-0.09 MB after the first); the 366.25 MB is all predict-side (8.05 MB each, flat), so the weights never enter our address space. Result 2 (the one that matters): the weights become system **wired** memory. Around the same 42 programs, task +371.1 MB, ANE daemon RSS **-3.4 MB** (aned +0.6, ANECompilerService 0.0, mediaanalysisd -4.0), system wired_down **+4916.8 MB**, free 1771.9 -> 78.6 MB on the 16.00 GiB machine, swapouts unchanged (1821360 both ends). Attribution confirmed by release: wired returns to 1790 MB and free to 2156 MB after exit. So the real constraint is 4.9 GB of wired memory against physical RAM — 66% worse than the proxy — and wired memory is neither swappable, compressible, nor splittable across processes. probe-2's STOP verdict stands; its stated reason does not, and the correction tightens the reopen trigger: a design that merely fits the 12 GiB process cap is insufficient. Per-layer target for any reopen is **117 MB wired per program**, not 75.5 MB compiled. Result 3 settles probe-2's second unmeasured item: real per-layer weights do not change predict cost (42 layers steady-state 9.54-14.23 ms, median 10.65, no layer-index trend, 42-program sweep 0.43 s = 10.2 ms each); the spread is run-to-run noise. Not claimed: the 373 MB was measured without the 10.13 GiB MLX engine co-resident, and adding two separately measured numbers is precisely probe-2's error, so this receipt does not do it — the wired figure needs no such addition, being machine-wide by construction. Host idle, load1 2.7, device_stop None, free disk 34.86 -> 32.04 GiB, both Metal locks held. Evidence runs/minicpm5-wf-probe-3/ (RESULT.md, evidence/residency.json, evidence/system.json, evidence/scripts/{wf_compile_all,wf_program_residency,wf_system_residency}.py); probe-2 RESULT.md amended in place at both the arithmetic section and the not-settled list.

2026-11-03 — MiniCPM5-2B / Apple M4 / probe-4 + probe-5 int8 ANE MLP, end to end (owner, archive-only, 0 merges by design) — **the residency falsifier that closed probe-2 and probe-3 is cleared, and the direction now blocks on the registered gate alone, which is an owner decision.** 42 per-layer int8 programs (coremltools linear_symmetric/per_channel, 37,802,092 B each, exactly half fp16, one subprocess per layer) plus the MLX engine hold in **one process with zero swapouts** on the 16 GiB M4, and the K=2 wavefront runs end to end at **1767.9 ms against 2620.2 ms production prefill, -32.53%** on the one usable long cell. It holds by compressing 2.130 GiB (stored_in_compressor 1.386 -> 3.516 GiB), which is not free.

Four things this corrected, three of them mine. (1) **The -40.15% projection was wrong by 175 ms.** probe-4 measured a single layer's int8 predict 15.2% faster than fp16 with disjoint distributions and carried that into probe-2's measured schedule. A one-program int8 control holding probe-2's methodology fixed decomposes the miss, both terms measured: precision gains **-10.67%** on the ANE lane (1033.3 -> 923.0 ms over 83 predicts), 42-program rotation costs **+6.82%** (923.0 -> 986.0), net **+1.04%** — a real int8 engine's ANE lane is marginally *slower* than probe-2's fp16 single-program stand-in. The single-layer advantage shrinks in context, and rotation was never priced at all, because probe-4 carried a single-layer predict into a schedule itself measured with one hot program. (2) **probe-2's attribution of the wavefront KV divergence to stand-in weights was wrong.** With each layer on its own weights the divergence is the same magnitude (41 of 42 KV layers, logits max abs 24.10 / 56.03 vs probe-2's 29.3 / 28.2), so it belongs to the ANE MLP path, exactly the transfer risk probe-4's "Not claimed" flagged. `gpu_k2` stays bitwise equal to production in all 42 KV layers and in the logits, reconfirmed. (3) **The 4.12 GiB fit criterion was indefensible** — it subtracted a 1.75 GiB system page count from a 10.13 GiB MLX allocator peak, two ledgers never measured together, the same error probe-3's receipt refuses to commit. (4) **probe-5's own first abort floor repeated it**: `free + speculative < 0.75 GiB` was already breached by the engine alone before any program loaded, because macOS holds free pages near zero and keeps slack in inactive and the compressor. Aborts now trigger on swapouts, swap growth and wired-vs-machine-size. The bad run is kept at evidence/staged-floor-misdesign.json.

Structural finding worth more than the latency. **On this corpus 98% teacher-forced top-1 is anti-correlated with semantic correctness.** Three judgement layers disagree in *direction*, not just severity: the op-level rel_rmse filter says both int8 arms die (2.03x / 3.86x over budget); the registered gate says `int8_down` PASSES 431/433 and `int8_all` FAILS 427/433; free-running greedy generation read against each case's rubric says `int8_all` has **zero** factual errors in 16 cases while the gate-passing `int8_down` carries the only real rubric violation, a dropped follow-up. Teacher forcing cannot see that drift, because every step is fed the frozen correct token so a divergence has no trajectory to grow along. Two cases are worse than that: `code-zh-review` and `retrieve-zh-table` are ones where **int8 is more correct than the frozen oracle** and the gate scores it as a mismatch, because the gate's reference is the frozen trajectory, not the task. Also recorded: **baseline's own Chinese margin is zero** (168/171 against a floor of ceil(0.98 x 171) = 168), so any candidate that moves one Chinese token the wrong way fails regardless of meaning.

Two other levers closed on measurement. **Dynamic weights** are expressible (`matmul` takes two non-const operands where `conv` needs a compile-time const), place fully on the Neural Engine, cost **3,476 bytes** compiled against 75,517,159, and are *more* accurate — and are **2.08x slower per predict**, turning +34% into a 7.6% / 11.2% regression. **Weight compression has a floor**: `wired_per_program ~= 0.994 x weight_MB + 44.7 MB` fitted across both precisions, so 42 programs wire 1.83 GiB even at zero weight bytes. Two apparatus notes: MIL fuses `conv_gate` with the following `mul` and renames it `mul_0`, so name-based quantizer selection silently misses the gate projection and shape-based selection is required; and `MLComputePlan.load_from_path` aborts in C++ on an `.mlpackage`, uncatchable from Python, so placement checks run in a subprocess against the compiled `.mlmodelc`.

Discarded rather than used: the Chinese cell of the one-program control. Both its GPU arms climb ~4% together through the second half while the wavefront arm falls, which is host state, and it would have inflated that cell to -40.13% — coincidentally matching the -40.15% projection the control existed to test. The decomposition rests on the English cell alone. **Nothing merges**: `int8_all` fits and fails the gate, `int8_down` passes the gate and does not fit (4.280 GiB), and amending the gate is the owner's call with material at runs/minicpm5-wf-probe-4/INT8-DECISION.md. Next engineering question if the gate opens: whether lowering the MLX cache limit to leave 42 programs uncompressed room recovers the +6.82%, which would move -32.53% toward the control's -36.04%. Both runs under both Metal locks queued behind the foreign study campaign, swap 799 MB unchanged, device_stop_reason null. Evidence runs/minicpm5-wf-probe-4/ (RESULT.md, INT8-DECISION.md, 8 probe scripts) and runs/minicpm5-wf-probe-5/ (RESULT.md, META.md, staged-42prog.json, control-1prog.json, staged-floor-misdesign.json); probe-2 RESULT.md amended again at the divergence attribution and the supersession note.

- 2026-11-03T00:00:00Z archive-only **minicpm5-wf-probe-6** [STOP] gate=NOT_RUN ane_ms_per_predict 12.438->11.607 — Bounded probe-5's +6.82% rotation cost instead of recovering it; the ANE lane overlaps GPU attention, so the whole cost is worth ~1.2 points end to end

2026-11-03 — MiniCPM5-2B / Apple M4 / probe-6 rotation-cost ceiling (owner, archive-only, 0 merges by design) — the open engineering question probe-5 left ("does lowering the MLX cache limit recover the +6.82%?") is **bounded rather than answered, and the bound closes it**. Four arms all holding 42 programs resident and varying only which ones the predicts touch move the ANE lane 7.16% (12.438 -> 11.607 ms per predict) while end-to-end prefill moves **1.15 points** (-29.34% -> -30.49% vs production), because attention wait rises 5.77 -> 17.99 ms in the same comparison. The ANE lane overlaps GPU attention, so time saved there lands in a lane that was already idle — the overlap ceiling flagged but never measured since probe-2. The pre-registered mechanism split **failed and is reported as failed**: switching read +2.41% and locality +4.75% on the English cell, but per-round ANE totals span 28% within a single arm against a 7% effect, and the Chinese cell failed its own pre-registered noise bound at 3.22% with the switching term inverted to -2.68%. The noise bound was the wrong statistic — a difference of two medians over 10 rounds carries sampling error comparable to the effect — and resolving it needs 40+ rounds, not worth spending for a 1.2-point ceiling. Also reconfirmed: the wavefront KV divergence is deterministic, reproducing bit-identically to probe-5 on both cells (logits max abs 24.10400390625 and 56.03125), strengthening probe-5 §4 against probe-2's stand-in-weight attribution. Evidence runs/minicpm5-wf-probe-6/ (RESULT.md, READING-RULES.md, evidence-rotation.json).

- 2026-11-03T15:30:00Z archive-only **minicpm5-wf-probe-7** [STOP] gate=NOT_RUN long_cell_required_facts_preserved 2->0 — First semantic measurement of the real ANE int8 path, free-running to text: both long cells return non-language; gpu_k2 is token-identical to baseline on all 16 cases

2026-11-03 — MiniCPM5-2B / Apple M4 / probe-7 real-ANE int8 semantics (owner, archive-only, 0 merges by design) — **the int8 direction closes on the candidate, not on the gate.** The owner decided to amend the gate and chose to measure the real path's semantics first; that ordering was decisive. Free-running greedy generation to EOS through the 42-program int8 ANE wavefront produces **non-language output on both long cells**: `retrieve-en-exception` (T=2029) returns 14 tokens — `30)040p"asspress(vP"", ( only` — where baseline returns the correct JSON with all four fields, and `retrieve-zh-exception` (T=2032) returns 88 tokens of mixed-script fragments carrying U+FFFD and bidi override controls where baseline returns the correct Chinese sentence. Required facts preserved, per a grading rule fixed in advance: **0 of 2**. Reproduced token-identically on a second pass; greedy decode, so this is the program's output and not sampling. **The attribution is clean**: `gpu_k2`, the same K=2 split order with the MLP on the GPU, is **token-identical to baseline on all 16 cases** in free-running text, extending probe-5/6's bit-exact KV and logits finding through up to 256 decode steps, so the fault is the int8 ANE MLP program and nothing else. This **refutes the transfer assumption behind every favourable semantic number on this direction**: probe-4 §4's "zero factual errors in 16 cases, two answers more correct than the frozen oracle" was MLX quantize-dequantize with the forward path on the GPU, and it does not describe what the ANE computes. By-product with its own value: the lever is length-gated exactly as claimed, verified per token — only 2 of 16 cases exceed T=1024 (2029 and 2032; the rest 76-342) and all 14 short cases are **bit-identical across all three arms**, so the real int8 path can only ever change two of the 16 answers. A validity condition I wrote wrong is recorded in RESULT.md §3: the rules required baseline to reproduce all 16 frozen trajectories, but `code-zh-review` and `retrieve-en-summary` diverge from the oracle under *every* arm, a pre-existing engine-vs-oracle difference already in probe-4; the condition conflated "the engine reproduces the oracle" with "the lever is length-gated" and only the second is this run's premise. Had the gate been amended first, its threshold would have been set from a number that does not describe the path being admitted. 42 int8 programs recompiled (37,802,092 B each ± 2% asserted, the guard that an fp16 program cannot masquerade as an int8 result), both Metal locks held, swapouts flat at 1,824,848, device_stop_reason null. Evidence runs/minicpm5-wf-probe-7/ (READING-RULES.md written before the numbers, RESULT.md, evidence/semantics.json with all 48 answers and token ids, scripts/). Reopen needs a program whose free-running output is readable — diagnose whether the 2^8 input scale plus int8 per-channel weights overflow or underflow the ANE accumulation on this program shape — and semantics re-measured before any timing.

2026-11-03 — MiniCPM5-2B / Apple M4 / **owner amendment to the registered gate (option D)** — `enginetailor.models.minicpm.gate` is now the **stability layer** and `enginetailor.models.minicpm.gate_semantic_agent` is a registered `semantic_module`; both hold a veto and a stability PASS alone is no longer a qualification. The mechanism is not new — `orchestrate/verify.sh` already resolves `semantic_module` from `gate_registry.capability(...)` and the dspark gates register one; this gate had the hole. Two changes, both anchored on measurement. (1) **The floor is anchored on the measured baseline, not an absolute 98%.** Baseline's Chinese agreement is 168/171 and `ceil(0.98 x 171) = 168`, so the old margin was exactly zero and only a trajectory-identical candidate could pass — bit-exactness wearing a percentage. `BASELINE_AGREEMENT` minus `STABILITY_SLACK = 0.015` gives overall 424/433 (old 425), **zh 166/171 (old 168, looser)** and **en 259/262 (old 257, stricter)**, so the amendment is not a blanket relaxation. It is also strictly stronger in one measurable place: destroying `history-en-correction` (5 English tokens) leaves 257/262, **exactly the old floor**, so the round number admitted a case with nothing left of it and the anchored 259 rejects it. (2) **Correctness moved to its own layer** wrapping the house protocol (`orchestrate/semantic_compare`: paired public/candidate free-running answers, pinned snapshot and commits, per-case verdicts with mandatory quoted excerpts, equivalent wording accepted, lost required answer rejected, an error already in the frozen original not a regression), plus one machine rejection the protocol only logged as a diagnostic — `check_readable` fails any answer carrying U+FFFD, unexpected control characters or bidi overrides, quoting the offender. Two uncomfortable consequences recorded rather than hidden, and pinned as tests so they cannot quietly stop being true: **`int8_all` scores zh 166/171, exactly on the new floor, so the stability layer PASSES it** and the correctness layer is its only veto; and **the readability check catches only one of probe-7's two collapses** — the Chinese one carries U+FFFD and bidi controls, the English one has clean character classes and is caught only by the protocol's human per-case review. Two of my own design errors were deleted rather than tuned, both from the data: a letter-share floor (collapsed English scores **0.64** against baseline's correct JSON at **0.62** and a correct Chinese table answer at **0.35**, so any floor rejecting the collapse rejects good answers first), and a per-case 0.80 floor (computed over the real per-case token counts, destroying any one of the 16 cases already breaches a floor, so the rule could never fire — and worth stating precisely, the *overall* floor alone would not do it, since the two 5-token cases leave 425 of 433 above the 424 overall floor and the **per-language** floor is what catches them, which is the reason both populations are scored separately). Receipts now carry `schema_version: 2`, `layer: "stability"`, the declared constants, and `semantic_layer_required`. Changed, all whole-file protected owner paths: `enginetailor/models/minicpm/gate.py`, `enginetailor/models/minicpm/gate_semantic_agent.py` (new), `orchestrate/gate_registry.py`, `tests/test_minicpm_gate.py`. Pre-existing unrelated bug fixed in passing: `tests/test_gate_agent_text.py` asserted that *no other* gate in the registry carried a non-default timeout, which failed for clef_flash and qwen_image21; it now asserts only its own gate's timeout. Evidence runs/minicpm5-wf-probe-4/INT8-DECISION.md and runs/minicpm5-wf-probe-7/. Tasks #100 (split tokens_ok) is partly delivered by this; #99 (long-context semantic suite) is strengthened by probe-7 — two long cases is not a suite.

2026-11-04 — Qwen3-0.6B / Apple M4 / **owner ruling on the `m4ctx-pipelined-generate` semantic rejection — RECORDED, NOT YET IN EFFECT.** The owner ruled that the rejected answer is **correct**: on the Chinese platform question the candidate extends the frozen original's `霍格沃茨特快列车从伦敦的伦敦站出发。` to `...出发，终点站是霍格沃茨。`, and the owner reads `终点站` as the destination (Hogwarts), which makes the added clause true. **The worker's opposite reading is preserved verbatim and is not overwritten**: it graded the clause a regression against the [official Hogsmeade station entry](https://www.harrypotter.com/fact-file/locations/hogsmeade-station), on which the train's final stop is Hogsmeade Station, students disembarking there for boats and carriages; by that reading the clause is a new false assertion rather than a correction of the original's existing omission. Both readings stand on the record; the owner's governs admission. **This amendment does not take effect yet, and on its own it would not admit anything**, because the rejection it lifts was never attributed: `runs/m4ctx-pipelined-generate/evidence/semantic-check.json` records `causality: "not established for the new generator; the trusted collector invokes unchanged session code"` — the trusted collector exercises the unchanged session forward, never the candidate's `generate_tokens`, so the observed answer difference has no established source. The owner directed attribution first (task #120): make the collector exercise the candidate path, re-run the same frozen corpus (suite SHA-256 `502afb11…`, original-output SHA-256 `f6ac662a…`), and determine whether the clause survives. Three clean outcomes — clause gone (the rejection was a collector-path artifact and this amendment is never needed), clause present (attribution holds and this amendment is what lifts the veto), or a third differing case (an apparatus defect to fix). Frozen corpus, oracle and gate are untouched by that work. **What is waiting on it:** the candidate's performance side already meets the win bar — suite TPOT 70.7468 → 67.5091 ms, registered Hodges-Lehmann gain 0.05524 at p=0.0009766, per tier +8.44% / +7.05% / +3.75% at 1024/4096/16384, 10/10 valid blocks, `tokens_ok`, `contended=False`, `no_cell_regression=true`, TPOT and TTFT twins usable, numerical gate PASS and negative control PASS; the sole `BENCH REJECT` reason is `candidate TPOT slower than MLX at 4096,16384`, which TASK's 2026-10-24 owner amendment explicitly waives. Semantic review was the only veto, and 14 of 16 cases are byte-identical with 1 more judged equivalent. Related measurement, not yet transferred: `runs/m1pro-seams-only/` removed this same `generate_tokens` lookahead on the M1 Pro and reported **semantics clean** there, at the cost of 3.75 TPOT points (+8.81% without it against +12.56% with it) — a different suite and chip, so it weakens rather than settles the hypothesis that the lookahead produced the clause. Candidate `956c66f0`, parent `bce1c816`, branch `task/m4ctx-pipelined-generate` and the full evidence tree are present in the mini clone at `et-qwen3-m4-ctx-24h/EngineTailor`; neither commit exists in the local M2 checkout, so all of this work runs on the mini under both Metal locks.

2026-11-04 — Qwen3-0.6B / Apple M4 / **the `m4ctx-pipelined-generate` semantic rejection is attributed, and it does not belong to the candidate.** Two measurements on the mini, both free-running the frozen 16-case corpus (suite SHA-256 `502afb11…`, original-output SHA-256 `f6ac662a…`) through `orchestrate.semantic_compare`, both from a clean detached worktree at `bce1c816`. (1) **A/A, `public` vs `public` at the one commit `bce1c816`: 16 of 16 token-identical, 0 differing, review 16/16 `identical`.** The collector is deterministic on this corpus, so the original FAIL was not collector noise. (2) **The deciding one. `public` vs `fusion` at that same single commit reproduces the original rejection exactly**: `platform` gains the clause `，终点站是霍格沃茨。` and `voldemort-en` gains the word `original`, the same two cases, token-identical to the originals in `runs/m4ctx-pipelined-generate/evidence/semantic/`, with candidate `956c66f0` nowhere in the run. The original comparison's `request.json` records `baseline_variant: "public"`, `candidate_variant: "fusion"` — the two arms differed in *variant* as well as in commit, and the variant alone accounts for all of it. This is the mechanism behind the `causality` note the worker left (`"not established for the new generator; the trusted collector invokes unchanged session code"`): `semantic_compare.greedy_answer` drives `session.prefill_top1` / `session.decode_top1` (`enginetailor/models/mlx/runtime.py:82,88`), code the candidate's diff never touches — it changes only `candidate_fusion.py` (+38) and its test (+102) — so the only thing left that could differ between the arms was the variant, and it did. **Consequence: the sole veto on `956c66f0` was measuring the pre-existing `public`→`fusion` difference, not the candidate.** The bench arms were both `fusion`, so the semantic arms were never matched to them. The owner ruling recorded above (`终点站` = destination, therefore the clause is correct) is **not needed to admit this candidate** and remains on the record as the owner's reading of a difference that predates it; the worker's Hogsmeade reading likewise stands. What this does not establish: whether `fusion` vs `public` is itself an acceptable difference — that is a separate, older question about an already-merged variant, and it now has a clean two-case reproduction at a single commit to be judged on. Apparatus defects found and worked around rather than fixed: `semantic_compare` requires its `--output` directory **not** to exist, and it takes `~/.cache/enginetailor/metal-measure.lock` itself with `LOCK_NB`, so wrapping it in `lock_run --lock` on that same path deadlocks it against itself (`another EngineTailor local experiment holds the Metal lock`); the mini's default `python3` has no torch and the run needs `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python` (torch 2.12.1, matching the original run's recorded stack). Host healthy throughout: load1 2.0–2.5, swap 342.94 MB unchanged, no competing python, the foreign study campaign untouched. Evidence `/tmp/m4ctx-aa-semantic/` (A/A) and `/tmp/m4ctx-variant-semantic/` (public vs fusion) on the mini; both are intermediates and may be deleted once their receipts are copied into the run tree.

2026-11-04 — Qwen3-0.6B / Apple M4 / **correction: the attribution recorded immediately above is wrong, and `956c66f0` is NOT cleared.** The entry above concluded that the two semantic differences "appear from the `public`→`fusion` switch alone, with candidate `956c66f0` nowhere in the run", and therefore did not belong to the candidate. The inference does not hold. Seven sibling runs in the same campaign (`m4ctx-addnorm-r2`, `m4ctx-final-tip`, `m4ctx-fused-decode-r1`, `m4ctx-parity-seams-r2`, `m4ctx-prefill-r1`, `m4ctx-surround-r1`, `m4ctx-surround-r3`) all compare the same `public` baseline at the same commit `bce1c816` against a `fusion` candidate arm, on the same frozen corpus (suite SHA-256 `502afb11…` and public-arm output SHA-256 `f6ac662a…` in all eight receipts), and **all seven show zero token differences in all 16 cases**. Only `m4ctx-pipelined-generate` shows the two. If the variant alone produced them, the seven would show them too. **What my run actually measured** was `fusion` evaluated against the *unpatched baseline worktree* (`--candidate-worktree` pointed at a `bce1c816` checkout), not `fusion` in general: the seven siblings each modify `enginetailor/models/mlx/fusion_kernels.py` as well as `candidate_fusion.py`, while **`956c66f0` is the only candidate in the set that does not touch `fusion_kernels.py`** (its diff is `candidate_fusion.py` +38 and its test +102). Measured directly on the two cases, `956c66f0`'s fusion arm is **token-identical to the unpatched baseline's fusion arm** (`platform` carrying `，终点站是霍格沃茨。`, `voldemort-en` carrying `original`), and all seven siblings' fusion arms carry neither. So the correct statement is that the two differences track whether a candidate modified `fusion_kernels.py`, and are not a property of the variant. **Not established by any measurement I have:** which of the two readings is right — that the siblings' kernel edits correct these two answers and `956c66f0` lacks that correction, or that the baseline behaviour is the reference and the seven are the ones that moved. Deciding it needs a measurement attributing the two answers across the kernel change, which has not been run. The owner ruling recorded two entries above (reading `终点站` as destination) and the worker's opposing Hogsmeade reading both still stand on the record, and the ruling is **again potentially load-bearing**, contrary to what the entry above said. **Second, independent blocker: `956c66f0`'s baseline is stale.** The campaign branch tip is now `f6691d814` (`integrate m4ctx-surround-r3`), and `956c66f0` is not an ancestor of it — its parent is still `bce1c816`. Per the measurement-design rule that the baseline is the current frontier and not a fixed old anchor, the recorded suite TPOT 70.7468 → 67.5091 ms and HL gain 0.05524 were measured against a frontier that has since moved, so they require a re-measurement on `f6691d814` regardless of how the semantic question resolves. **Qualification state:** `orchestrate/verify.sh m4ctx-pipelined-generate` reached 3 of its steps green — task contract **PASS (v2)** (`model='Qwen/Qwen3-0.6B BF16, revision c1899de2…'`, `metric='suite_tpot_ms'`, `direction=lower`), oracle guard **PASS**, smoke **PASS** — and stopped at the semantic layer, which correctly refused a `fusion` baseline against a reference collected with a `public` baseline ("frozen original source, variant, suite, model, inputs, or trusted worker mismatch"). That refusal was not bypassed. Setting both arms to `fusion` had itself been a decision made on the mistaken attribution. Two host defects diagnosed and confirmed not to be the candidate's: the mini's `MacOSX27.0.sdk` has a malformed `libSystem.tbd` (unknown architecture `arm64e.x1`) so torchinductor's C++ link fails — reproduced byte-identically on parent `bce1c816`, and both commits report SMOKE PASS under the installed `MacOSX26.5.sdk`; and a fresh worktree without `TASK.md` makes `verify_config` fall back to LEGACY and load Qwen3-4B, fixed by restoring the dispatch-time `TASK.md` and `task-contract.json` from `campaigns/qwen3-m4-ctx-20261025-s02/dispatch-snapshots/m4ctx-pipelined-generate-a436c2450421-a40c3f454208/` rather than authoring new ones. Host healthy throughout: load1 2.0-2.5, swap 342.94 MB unchanged, 29 GB free, foreign campaign untouched, and the mini clone's nine uncommitted tracked files left alone. Evidence `runs/m4ctx-pipelined-generate/evidence/attribution/` on the mini (now carrying a correction note), plus the eight-run survey this entry rests on.

2026-11-04 — Qwen3-0.6B / Apple M4 / **the `956c66f0` gain is already on the campaign frontier; there is nothing left to merge.** Asked to merge the gain into the task branch, I probed the merge in a throwaway detached worktree without touching `task/m4ctx-pipelined-generate`. `git merge f6691d814 ` into `956c66f0` conflicts in `enginetailor/models/mlx/candidate_fusion.py` and `tests/test_mlx_candidate_fusion.py`, because the frontier rewrote that file (+289/−185 across `bce1c816..f6691d814`) in the same region the candidate's 38 lines land. Reading the conflict rather than resolving it is what settled the question. **The frontier's `generate_tokens` is the candidate's lever, arrived at independently.** It entered at `8f14a13ca` (`integrate m4ctx-prefill-r1 [WIN]`), whose sole parent is `bce1c816` — `956c66f0` is *not* an ancestor of it, so two candidates reached the same token-only decode lookahead from the same baseline. Comparing the two function bodies with docstrings stripped: the **decode loop is line-for-line identical** (`mx.async_eval(following)`, the `index > 1` retirement, the trailing yield), and the whole function differs in exactly one statement — the candidate calls `session.prefill_logits(prompt_ids)` where the frontier calls `_prefill_logits(session, prompt_ids)`, the 4096-token chunked prefill, preceded by the r3 KV pre-sizing loop. Against `8f14a13ca` as first integrated, that one line is the *only* difference in the whole body. The tests are subsumed too: the candidate adds `test_generator_submission_and_retirement_order` and `test_generator_matches_tiny_qwen3_session_with_fresh_cache`, both of which the frontier carries under the same names, plus `test_generator_presizes_only_fresh_request_cache` (16 test functions on the frontier against the candidate's 10). **So merging `956c66f0` onto `f6691d814` is either a no-op or a regression** — resolving the conflict in the candidate's favour would replace chunked prefill with the unchunked `session.prefill_logits` and drop the KV pre-sizing, reverting two integrated wins to re-land a lever that is already there. This also dissolves the two blockers recorded in the entry above without resolving either on its own terms: the stale-baseline re-measurement is moot because the lever is on the frontier and was measured there, and the unresolved semantic question (`956c66f0` being the only candidate not to touch `fusion_kernels.py`) no longer gates anything, since the frontier carries both the lever and the kernel edits. The owner ruling stands on the record and is no longer load-bearing for *this* candidate; whether the baseline's `平台`/`voldemort-en` answers or the seven siblings' are the reference is still unmeasured, and still matters for any future candidate that leaves `fusion_kernels.py` alone. **Operational lesson:** a conflicting merge is evidence about what the frontier already contains. Before resolving conflicts in a candidate's favour, diff the candidate's lever against the frontier's implementation of the same lever — two independent candidates converging on one mechanism is the normal case in a campaign that dispatches siblings from a shared baseline, and the integrated one usually carries strictly more. Branch `task/m4ctx-pipelined-generate` is left at `956c66f0` untouched; the probe worktree was removed and its intermediates deleted.

2026-11-04 — Jev / Apple M4 / **jev-int8-ane-probe [WIN-UNIT] — and a calibration lesson: a unit-level speedup on an overlapped lane does not scale to the request.** Measurement-only probe pricing one int8 ANE MLP program vs the fp16 one on the Jev text wavefront (branch `task/jev-int8-ane-probe`, evidence `runs/jev-int8-ane-probe/`). Unit result: int8 MLP at PAD=1408 is **1.364x faster** than fp16 (12.69 vs 17.30 ms; all-24-layer sweep 1.441x, int8 12.09 / fp16 17.50 ms), half the disk (37,783,183 vs 75,502,771 B), places fully on the Neural Engine per MLComputePlan, and is semantically sane at the unit level — per-layer rel-RMSE ~2e-2 weight-rounding (median 1.95e-2, range 6.1e-3–2.53e-2 over L=0..23), no catastrophic mode, fp16-rebuild control exact (max-abs 0.0) on every layer. The recipe (ane.py fp16 MIL body + `linear_quantize_weights` per-channel linear_symmetric int8, **no host prescale**) avoids the probe-7 catastrophic mode that the 2^8 host-prescale variant produced on MiniCPM5. The probe projected **−11.7% suite** by scaling the lane saving to the whole request. **That projection missed by ~10x**: the integration (`task/jev-int8-default-on`) measured the end-to-end suite effect at **0 to +1.3%** (clean ABBA +1.30%; same-worktree registered bench −0.08%, within its A/A noise floor) because in the shipped wavefront the MLP predict is **~85% hidden behind the GPU mixer lane** — the int8 predict win is absorbed before it reaches the wall clock. Semantics resolved safe downstream: gate_final PASS (mean KL 0.049x stock) + CONTROL PASS; int8 is now default-on (`JEV_ANE_MLP_INT8=0` rolls back bit-exactly). **Lesson for the next unit-probe:** before quoting a suite EV, measure how much of the lane is *exposed* in the real schedule (the lane-probe's ~40 ms/row exposed figure, not the 1.37–1.43 s total lane time, is the right denominator) — an overlapped unit speedup does not transfer linearly. The durable, overlap-independent wins of this direction are **disk 1.73 GB → 0.86 GB** and the cold-start residency win. Receipt-audited: every number in RESULT.md verified against the raw `step*.json`/`step7_layers.jsonl` (two transcription errors in the step7b timing medians found and fixed; verdict unchanged). Tooling note: the envab probe's `outputs_differ`/`all_stable` summary flags read visit-index order, not block order (fixed in `runs/jev-int8-integration/envab/envab_plus.py`); no probe number depended on them.
