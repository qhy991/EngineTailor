# EngineTailor experience ledger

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
