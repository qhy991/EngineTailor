# Predictor MLP / M4 / protocol v2 result

## Outcome

Round r037 is a `status` audit, not an experiment. Own-permission preflight
passed, and fresh trusted `status`/`best` found the same service state as r036:
record 34 remains last, four ordinary measurements and two profiles remain,
and verified best remains `944fd18d...4892` with confirmations `[28,29]`.
Current `solution/kernel.py` and the record-28 archive are byte-identical to
that trusted source, mapped to verified commit
`17ebeb0a4e3e20062b01d027c172f29581fc0187`.

No candidate was edited, no trusted request ran, and no new measured evidence
was produced. Exact fast-division source `101989c2...17bb` was not submitted a
third time because the pre-record service condition has not changed. No
profile ran because it could not establish correctness or admission and no
prospective outcome would create an eligible ordinary first leg or change the
decision. This round retains stable blocker
`trusted-measure-pre-record-http-400`; full evidence is under
`runs/r037-v2-stable-measure-block-status-20261014T1210Z/RESULT.md`.

The preceding r036 round was blocked before measurement. The exact prepared-M1
fast-division candidate
`101989c2c3bd23f1329b28f5ed82093da5ee4cdf06fce89f26d3911dd3ce17bb`
was retried exactly once after fresh preflight/status/best checks, but the
trusted service repeated the same pre-record `HTTP Error 400: Bad Request`.
It assigned no ID, created no submission receipt, consumed no budget counter,
and produced no correctness, memory, timing, or paired evidence. This is not
an experiment under the task's evidence rule, and the candidate is unmeasured
rather than rejected. This second occurrence retains stable blocker
`trusted-measure-pre-record-http-400`. Full evidence is under
`runs/r036-v2-m1-fast-divide-retry-20261014T1200Z/RESULT.md`; the original
blocked attempt remains under
`runs/r035-v2-m1-fast-divide-20261014T1152Z/RESULT.md`.

Fresh post-failure trusted queries still report a running service with 4
ordinary measurements and 2 profiles remaining, record 34 as the last record,
and best source `944fd18d...4892` with confirmations `[28,29]`.
The retry request used candidate commit `4cea3b0...a59`; its source hash and
request bytes matched r035 exactly. `solution/kernel.py` was then restored
byte-for-byte to the verified frontier and passed task preflight. No second
request, alternate source, profile, or confirmation ran. The original source
cutoff and hard end remain unchanged.

The preceding final protocol audit was a `status` round. It had preserved all
four remaining ordinary slots for confirmations because no eligible first-leg
nomination existed. That audit is recorded in
`runs/status-final-audit-20261014T114459Z/RESULT.md`.

The latest measured experiment remains record 34. It replaced only the
prepared M=1 row4 packed gate/up and down explicit lane-reduction trees with
`metal::simd_sum`. Correctness and exact 90 MiB persistent memory passed, but
M=1 measured only `+0.073081%` paired and the registered frame measured
`+0.144937%`, `p_faster=0.3327754037`. The trusted verdict is
`admitted=false`; the exact collective-reduction source is rejected and
closed without redraw.

Fresh trusted `best` remains exact compiled source `944fd18d...4892` with
confirmations `[28,29]`, and `solution/kernel.py` was restored byte-identically
and passed task preflight again during the final audit. The original source
cutoff and hard deadline remain unchanged. The final exploratory ordinary slot
is spent; all four remaining ordinary slots stay reserved for confirmations,
and record 34 created no nomination.

- Confirmed source SHA-256:
  `944fd18dd4d1723763aead7927cfde505c1c0ae8e513e49e74657613d2364892`.
- Verified parent source SHA-256:
  `7d01e58e05209185fac7f1f2cc54af3ec6420e876522ab7ce4dc9ba344926648`;
  verified parent commit `71c4434d8c7bc0db3f858733723ab6a079d197f4`.
- Confirmed source commit:
  `17ebeb0a4e3e20062b01d027c172f29581fc0187`; trusted `best`, current
  `solution/kernel.py`, and the r028 archive are byte-identical to it.
- Rejected record-34 source SHA-256:
  `6e867dbb283ea3c580478e902a7ec49544b876ddd2afd6390f916a7a0ce7a14d`;
  candidate commit `d13d26362a5965c75abeeb1eb510f9b1f5b3fd07`; receipt
  `evidence/submission-034.json`, SHA-256
  `ecdde2b3a75e7931874a617da699383012870c8d731af574feb5a6b675deb11c`.
- Detailed record-34 attempt/failure ledger, correctness/resources, and all 40
  paired measurements:
  `runs/r034-v2-m1-simd-sum-reduction-20261014T113444Z/RESULT.md`.
- Rejected record-32 source SHA-256:
  `f4a613f6ad77304a2f2595622cee0466ce20d34ca2f5a7eff920ed0ce90e5fdf`;
  prospective candidate commit `1e0f1ccfb8f25751d07a9939c966a95b2d9f2302`;
  receipt `evidence/submission-032.json`, SHA-256
  `dd88f13c86401213e191a4638de657340c453b23eff73ebad42d116bd4ec9856`.
- Detailed record-32 attempt/failure ledger, correctness/resources, and all 40
  paired measurements:
  `runs/r032-v2-m1-packed-row8-gate-up-20261014T1100Z/RESULT.md`.
- Record-33 diagnostic receipt: `evidence/submission-033.json`, SHA-256
  `362fc599411e7ccdac8f3051fdcf40293a74d7d804d934e2e3c7f75994d5ea4b`.
- Detailed packed-row8 source-bound profile report:
  `runs/r033-v2-m1-packed-row8-source-bound-profile-20261014T1112Z/RESULT.md`.
- Rejected record-31 source SHA-256:
  `dd5e589f61b10ae27a54351f1c3af93d077d85124646ad94b70763b5894551a5`;
  prospective candidate commit `d0538d74f492b63f86521c745e295b9d99105232`;
  receipt `evidence/submission-031.json`, SHA-256
  `c713ae6f6b77a2df8e4c15798f2b65eeba78e1a1839f4af66e292e92313e6bbb`.
- Detailed record-31 attempt/failure ledger, correctness/resources, and all 40
  paired measurements:
  `runs/r031-v2-m1-gate-up-threadgroup-x-20261014T104517Z/RESULT.md`.
- Confirmation records: record 28 at `+1.465314%` and record 29 at
  `+1.012276%`; both admitted against the same parent.
- Protocol gain versus the parent is the smaller `+1.012276%`; trusted `best`
  cumulative score is `1.1180045656233562` versus the inherited anchor.
- Record-29 receipt: `evidence/submission-029.json`, SHA-256
  `e260cd4313359deef58dcb5f945e3574450d3300e31f0e8b7e29abb1b0fb2e3c`.
- Detailed confirmation report and all 40 new pairs:
  `runs/r029-v2-m1-prepared-custom-graph-compile-confirmation-20261014T101604Z/RESULT.md`.
- Rejected record-16 source SHA-256:
  `d5762043d2623152b8cc89335284b7e21219c152afbb2bffabbc1ec561a0acc4`;
  receipt `evidence/submission-016.json`, SHA-256
  `2a29a8070569c588e02b0868cb82760530a49d9e8fef091c8831237af1069d41`.
- Detailed record-16 report and all 40 pairs:
  `runs/r016-v2-m1-packed-down-unroll24-20261014T0640Z/RESULT.md`.
- Rejected record-17 source SHA-256:
  `e94fe87988d756e77ef7c1fa40edfc17dab57a06754ee16d97e1fe1df65ead2b`;
  receipt `evidence/submission-017.json`, SHA-256
  `2ce4346122542331ae09120d6349be47a9b4672f4ab75a87fc2b120dee6fcc34`.
- Detailed record-17 report and all 40 pairs:
  `runs/r017-v2-m1-packed-down-unroll4-20261014T065255Z/RESULT.md`.
- Record-18 diagnostic receipt: `evidence/submission-018.json`, SHA-256
  `c661c5e5290b28babfa10083588e83238e0c717a8573e12a551276acaa68019f`.
- Detailed source-bound profile report:
  `runs/r018-v2-m1-packed-down-unroll4-source-bound-profile-20261014T0710Z/RESULT.md`.
- Rejected record-19 source SHA-256:
  `823fa5b2d8b1741ebc0995027083b6c1ed3f2691f9ef553f58985e2e50093e41`;
  candidate commit `fcd0f7d5267b0c2b50db106caa0e890c469d1c48`; receipt
  `evidence/submission-019.json`, SHA-256
  `5a102ff86d7752216c4be535b504a4aec73b680a411c06d3e381a9d00109c07d`.
- Detailed record-19 report and all 40 pairs:
  `runs/r019-v2-m1-packed-down-threadgroup-activation-tile-20261014T0730Z/RESULT.md`.
- Rejected record-20 source SHA-256:
  `8e52ee63b442aa5a83c636f6f0bcf821fa022210262471596d33cdd45fe9142a`;
  candidate commit `f12036198d66794660ea4bc3a4cf9a05b192b758`; receipt
  `evidence/submission-020.json`, SHA-256
  `004562fd82525900b97aaba249704edb1c4d421a0effe86c9cd53e13f7b5910f`.
- Detailed record-20 report and all 40 pairs:
  `runs/r020-v2-m1-packed-down-threadgroup-pingpong-20261014T0757Z/RESULT.md`.
- Record-21 diagnostic receipt: `evidence/submission-021.json`, SHA-256
  `6b22459e8ddf435935ed4672ba34977ecac0383836dc09857bef6fedeee032f8`.
- Detailed source-bound ping-pong profile report:
  `runs/r021-v2-m1-packed-down-pingpong-source-bound-profile-20261014T081024Z/RESULT.md`.
- Rejected record-22 source SHA-256:
  `16f35d9305084832249e9cd381f9c55515f1ce5dda801624b850b9b89344c368`;
  candidate commit `abcf38ed46482568b525284b02de880de6f97c16`; receipt
  `evidence/submission-022.json`, SHA-256
  `e912e2d85bd36a0ab9ed92204b965140212934ea5ab8717fd476c2e972e6d241`.
- Detailed record-22 report and all 40 pairs:
  `runs/r022-v2-m1-packed-down-item-lane-pack-20261014T082634Z/RESULT.md`.
- Rejected record-23 source SHA-256:
  `fc590a22c3c1a94402c6a98639d06effbcc0d8e76dd5cc4c6085f40836d541e1`;
  candidate commit `25f3b5a93f8d5f597e397bf270a25484120dd914`; receipt
  `evidence/submission-023.json`, SHA-256
  `4bf71161f290910b550ae28f8ec66757915145cbab51b310805d4a7f9bf64ffa`.
- Detailed record-23 report and all 40 pairs:
  `runs/r023-v2-m1-packed-down-row1-simd32-20261014T084555Z/RESULT.md`.
- Rejected record-24 source SHA-256:
  `31b0e38356a17784a148b656aa814eee106fb94631a8937335f576a58e3d44f2`;
  candidate commit `0e043463b9b8c11f8c9630cb13d1a14bc7a0a166`; receipt
  `evidence/submission-024.json`, SHA-256
  `5d4890510ff9cbb5b536f2e4410542760a59ec3265b56b17b6e3b951e0ba6962`.
- Detailed record-24 report and all 40 pairs:
  `runs/r024-v2-m1-packed-down-tg2-20261014T0903Z/RESULT.md`.
- Rejected record-25 source SHA-256:
  `9cebac021a451e0d3011a770fa095adef38f08ae66b9a0c58eaf224e07441487`;
  candidate commit `e9e108c2b3ddfef2d5d915ccdd1aefdf585220e9`; receipt
  `evidence/submission-025.json`, SHA-256
  `bb9c6147b10cdf21c5e771775a137c0f3c18435345abf2d7dad3d6d13bb0e1eb`.
- Detailed record-25 report and all 40 pairs:
  `runs/r025-v2-m2-prepared-row4-packs-20261014T092039Z/RESULT.md`.
- Closed record-26/27 source SHA-256:
  `7d34f5f62f17d45c27c7e7cf38556f8e5b5ed7c598f24107dc901c368c6b6398`;
  candidate commit `b228129b26c5c0e6b7834496ae1f652991a91452`; receipt
  `evidence/submission-026.json`, SHA-256
  `3eac9984a28b0cd230adf0d7338bada5872361afcc6247eee170fb13bb4f06d7`.
- Detailed record-26 report and all 40 pairs:
  `runs/r026-v2-m2-gate-up-row4-pack-20261014T0940Z/RESULT.md`.
- Confirmation receipt `evidence/submission-027.json`, SHA-256
  `cc9f5d533ff5a8afa38a4d2621177635ffebc04e248b03de7c411e0389d53a57`.
- Detailed record-27 report and all 40 pairs:
  `runs/r027-v2-m2-gate-up-row4-pack-confirmation-20261014T0951Z/RESULT.md`.
- Confirmed record-28/29 source SHA-256:
  `944fd18dd4d1723763aead7927cfde505c1c0ae8e513e49e74657613d2364892`;
  candidate commit `17ebeb0a4e3e20062b01d027c172f29581fc0187`; receipt
  `evidence/submission-028.json`, SHA-256
  `e469200f83640bd2d7f9ee0fdc15da4694d52a4708a6a10a746ed9afb4145625`.
- Detailed record-28 report and all 40 pairs:
  `runs/r028-v2-m1-prepared-custom-graph-compile-20261014T100501Z/RESULT.md`.
- Confirmation receipt `evidence/submission-029.json`, SHA-256
  `e260cd4313359deef58dcb5f945e3574450d3300e31f0e8b7e29abb1b0fb2e3c`.
- Detailed record-29 report and all 40 pairs:
  `runs/r029-v2-m1-prepared-custom-graph-compile-confirmation-20261014T101604Z/RESULT.md`.
- Record-30 diagnostic receipt: `evidence/submission-030.json`, SHA-256
  `6154c5bdc352d01a25216f4fd1aa7ab413f42fe1fb7ec2adff464f0cca4dee93`.
- Detailed compiled-graph source-bound profile report:
  `runs/r030-v2-m1-compiled-graph-source-bound-profile-20261014T1028Z/RESULT.md`.
- Records 5, 8, 10, 11, 16, 17, 19, 20, 22, 23, 24, 25, 31, 32, 34, and the 26/27 candidate are rejected and spent. Record 9
  remains diagnostic only; records 18, 21, 30, and 33 are additional
  diagnostic-only profiles. Records 6/7 and 12/13 remain independently
  confirmed predecessor evidence; none was redrawn. Record 26 was admitted
  once, but record 27's usable confirmation non-admission closed the exact
  source. Records 28/29 independently confirmed the compiled-wrapper source;
  records 30 and 33 did not redraw or revise any ordinary verdict.

Fresh trusted `best` after record 34, not Git `HEAD`, returns source
`944fd18d...4892`, parent `7d01e58e...6648`, confirmation IDs `[28,29]`,
gain `0.010122763624333394`, and cumulative score `1.1180045656233562`.

## Complete v2 attempt ledger

| trusted id | action/source | correctness or validity | measured outcome | decision |
|---:|---|---|---|---|
| 1 | launch A/A, `82e36cb6...` | PASS; 40 valid blocks; environment usable | pseudo-gain `+0.446910%`, `p_faster=0.206267`; M1 `1251.592647 -> 1250.770827 us`, M2 `1192.286720 -> 1186.651559 us` | Calibration usable; control only. |
| 2 | cached-output negative, `ff45aab6...` | FAIL at `real7/prepared`; L2 `4.843435` over `0.008071` budget | Not timed | Correctly convicted; not repeated. |
| 3 | 1.6%-scaled negative, `4f58006c...` | FAIL at `real6/run`; L2 `0.055180` over `0.014767` budget | Not timed | Correctly convicted; not repeated. |
| 4 | frontier profile, `82e36cb6...` | Capture valid, export parsed, target shader rows present | Diagnostic only; no ordinary timing or formal bottleneck attribution | Retained; not repeated. |
| 5 | prepared transpose views, `cc54fb8c...` | PASS on 60 real + 12 fresh synthetic cases through both entry paths; memory PASS | frame gain `-1.055200%`, `p_faster=0.971708`; 40 valid blocks | Rejected, `admitted=false`; no redraw. |
| 6 | fused projection/SwiGLU, `cf176a76...` | PASS on 60 real + 12 fresh synthetic cases; memory PASS | frame gain `+3.483062%`, `p_faster=0.0000090295`; 40 valid blocks | First leg admitted; not sufficient alone. |
| 7 | identical-source confirmation, `cf176a76...` | PASS on 60 real + 12 fresh synthetic cases; memory PASS | frame gain `+2.557560%`, `p_faster=0.0000077325`; 40 valid blocks | Admitted; `confirmed_operator_gain=true`; promoted by trusted `best`. |
| 8 | M=1 SIMD-parallel fused epilogue, `154250df...` | PASS on 60 real + 12 fresh synthetic cases; memory PASS | frame gain `-0.158611%`, `p_faster=0.6427013`; 40 valid blocks | Rejected, `admitted=false`; exact bytes spent and archived; frontier restored. |
| 9 | source-bound profile of rejected `154250df...` vs `cf176a76...` | Tool exit 0; capture valid; exports parsed; 6,969 target shader rows | M1 custom sampled sum/fwd `-0.910855%`, but median `+1.443672%`, total shader union `+0.401026%`; unchanged M2 control shifted more | Diagnostic only; `ordinary_timing=false`, `bottleneck_attributed=false`; schedule parked. |
| 10 | M=1 eight-row fused-projection tile, `d8438d17...` | PASS on 60 real + 12 fresh synthetic cases; memory PASS; 40 valid blocks | M1 paired `+0.463348%`; frame `+0.324961%`, `p_faster=0.2464550` | Rejected, `admitted=false`; exact bytes spent and archived; frontier restored. |
| 11 | M=1 BF16x4 load/dot inner loop, `7d149619...` | PASS on 60 real + 12 fresh synthetic cases; memory PASS; 40 valid blocks | M1 paired `+1.023107%`; frame `+0.913135%`, `p_faster=0.0711743` | Rejected, `admitted=false`; exact bytes spent and archived; frontier restored. |
| 12 | M=1 prepared four-row gate/up pack, `aad20c47...` | PASS on 60 real + 12 fresh synthetic cases; memory `0 -> 60 MiB` PASS; 40 valid blocks | M1 paired `+5.936060%`; frame `+5.882253%`, `p_faster=9.094947e-12` | First leg admitted; `confirmed_operator_gain=false`; exact bytes preserved for one confirmation. |
| 13 | identical-source prepared row4-pack confirmation, `aad20c47...` | PASS on 60 real + 12 fresh synthetic cases; memory `0 -> 60 MiB` PASS; 40 valid blocks | M1 paired `+6.388605%`; frame `+5.537131%`, `p_faster=8.003553e-11` | Admitted; `confirmed_operator_gain=true`; promoted by trusted `best` with protocol gain `+5.537131%`. |
| 14 | M=1 prepared four-row down pack, `7d01e58e...` | PASS on 60 real + 12 fresh synthetic cases; memory `60 -> 90 MiB` PASS; 40 valid blocks | M1 paired `+2.513555%`; frame `+3.044404%`, `p_faster=4.076380e-6` | First leg admitted; `confirmed_operator_gain=false`; exact bytes preserved for one later confirmation. |
| 15 | identical-source prepared down-row-pack confirmation, `7d01e58e...` | PASS on 60 real + 12 fresh synthetic cases; memory `60 -> 90 MiB` PASS; 40 valid blocks | M1 paired `+1.335636%`; frame `+2.257802%`, `p_faster=0.0008411744` | Admitted; `confirmed_operator_gain=true`; promoted by trusted `best` with protocol gain `+2.257802%`. |
| 16 | M=1 packed-down full 24-block unroll, `d5762043...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 90 MiB` PASS; 40 valid blocks | M1 paired `-2.001362%`, `p_slower=0.0018451943`; frame `-1.691622%`, `p_slower=0.0020260549` | Rejected, `admitted=false`; cell-regression guard failed; exact bytes spent and archived; frontier restored. |
| 17 | M=1 packed-down four-way partial unroll, `e94fe879...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 90 MiB` PASS; 40 valid blocks | M1 paired `-1.287763%`; frame `-1.047502%`, `p_faster=0.9456004251` | Rejected, `admitted=false`; exact bytes spent and archived; frontier restored. |
| 18 | source-bound profile of rejected `e94fe879...` vs `7d01e58e...` | Tool exit 0; capture valid; exports parsed; 6,640 target shader rows; model work complete | Changed down sampled sum/fwd `-1.410757%`, but shared M1 control `+7.175501%`, shared M2 projection `+1.558714%`, and M2 wall/fwd `+12.165839%` | Diagnostic only; `ordinary_timing=false`, `bottleneck_attributed=false`; explicit unrolling parked. |
| 19 | M=1 packed-down 128-element threadgroup activation tile, `823fa5b2...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 90 MiB` PASS; 40 valid blocks | M1 paired `-0.350744%`; frame `-0.115036%`, `p_faster=0.6276978209`; 17/40 favorable pairs | Rejected, `admitted=false`; exact bytes spent and archived; frontier restored. |
| 20 | M=1 packed-down two-buffer ping-pong activation tile, `8e52ee63...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 90 MiB` PASS; 40 valid blocks | M1 paired `-0.439537%`; frame `-0.751941%`, `p_faster=0.8787765850`; 19/40 favorable pairs | Rejected, `admitted=false`; exact bytes spent and archived; frontier restored. |
| 21 | source-bound profile of rejected `8e52ee63...` vs `7d01e58e...` | Tool exit 0; capture valid; exports parsed; 7,266 target shader rows; model work complete | Changed down sampled sum/fwd `+5.051624%` with coherent slower M1 phase signs, but unchanged M2 projection moved `-5.450335%` | Diagnostic only; `ordinary_timing=false`, `bottleneck_attributed=false`; activation staging parked. |
| 22 | M=1 packed-down item/lane weight partition, `16f35d93...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 90 MiB` PASS; 40 valid blocks | M1 paired `-0.140586%`; frame `-0.279630%`, `p_faster=0.6574920487`; 21/40 favorable pairs | Rejected, `admitted=false`; exact bytes spent and archived; frontier restored. |
| 23 | M=1 one-row / 32-lane down partition, `fc590a22...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 60 MiB` PASS; 40 valid blocks | M1 paired `-1.399671%`, `p_slower=0.0010302834`; frame `-1.356040%`, `p_slower=0.0012564533`; 9/40 favorable pairs | Rejected, `admitted=false`; cell-regression guard failed; exact bytes spent and archived; frontier restored. |
| 24 | M=1 packed-down two-SIMD threadgroups, `31b0e383...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 90 MiB` PASS; 40 valid blocks | M1 paired `-0.338731%`; frame `-0.218375%`, `p_faster=0.7493126300`; 18/40 favorable pairs | Rejected, `admitted=false`; exact bytes spent and archived; frontier restored. |
| 25 | M=2 prepared row4 gate/up plus down packs, `9cebac02...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 180 MiB` PASS; 40 valid blocks | M2 paired `+5.711278%`, `p_faster=9.094947e-12`; unchanged M1 `-0.254723%`; frame `-0.135562%`, `p_faster=0.6327213450`; 20/40 favorable pairs | Rejected, `admitted=false`; exact combined bytes spent and archived; no confirmation or redraw; frontier restored. |
| 26 | M=2 gate/up-only row4 pack with native down, `7d34f5f6...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 150 MiB` PASS; 40 valid blocks | M2 paired `+4.131561%`, `p_faster=5.002221e-11`; unchanged M1 `+0.301365%`; frame `+0.782254%`, `p_faster=0.0129493053`; 24/40 favorable pairs | First leg admitted; `confirmed_operator_gain=false`; nominated for one exact-source confirmation. |
| 27 | identical-source M=2 gate/up row4 confirmation, `7d34f5f6...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 150 MiB` PASS; 40 valid blocks | M2 paired `+3.866041%`, `p_faster=1.137569e-7`; unchanged M1 `-0.404494%`; frame `+0.088501%`, `p_faster=0.4028634920`; 20/40 favorable pairs | Rejected, `admitted=false`, `confirmed_operator_gain=false`; usable confirmation closes the exact bytes without redraw; frontier restored. |
| 28 | compile accepted prepared M=1 custom graph, `944fd18d...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 90 MiB` PASS; 40 valid blocks | M1 paired `+1.595116%`, `p_faster=2.685580e-6`; unchanged M2 `-0.252874%`; frame `+1.465314%`, `p_faster=6.608918e-6`; 31/40 favorable pairs | First leg admitted; `confirmed_operator_gain=false`; nominated for one exact-source confirmation. |
| 29 | identical-source compiled prepared M=1 graph confirmation, `944fd18d...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 90 MiB` PASS; 40 valid blocks | M1 paired `+1.205002%`, `p_faster=0.0033289368`; unchanged M2 `-0.418582%`; frame `+1.012276%`, `p_faster=0.0050987116`; 29/40 favorable pairs | Admitted; `confirmed_operator_gain=true`; promoted by trusted `best` with protocol gain `+1.012276%`. |
| 30 | source-bound profile of uncompiled parent `7d01e58e...` vs compiled frontier `944fd18d...` | Tool exit 0; capture valid; exports parsed; 6,887 target shader rows; model work complete | Instrumented M1 wall `-4.770234%` and named sums about `-2%`, opposite accepted timing; unchanged M2 wall `-2.702541%`, native-down sampled sum `-8.839400%` | Diagnostic only; `ordinary_timing=false`, `bottleneck_attributed=false`; exact profile closed without redraw. |
| 31 | M=1 whole-input threadgroup staging, `dd5e589f...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 90 MiB` PASS; 40 valid blocks | M1 paired `-0.151891%`; frame `-0.104727%`, `p_faster=0.6073982754`; 19/40 favorable pairs | Rejected, `admitted=false`; exact bytes spent and archived; frontier restored. |
| 32 | M=1 prepared packed-row8 gate/up, `f4a613f6...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 90 MiB` PASS; 40 valid blocks | M1 paired `-3.465036%`, `p_slower=6.004484e-9`; frame `-3.301944%`, `p_slower=2.531942e-8`; 4/40 favorable pairs | Rejected, `admitted=false`; cell-regression guard failed; exact bytes spent and archived; frontier restored. |
| 33 | source-bound profile of rejected row8 `f4a613f6...` vs row4 frontier `944fd18d...` | Tool exit 0; capture valid; exports parsed; 7,407 target shader rows; both unique names and model work complete | Changed gate/up sampled sum/fwd `+11.238498%` and M1 wall `+3.330946%`; unchanged M2 command union `-10.788345%` and wall `-9.539667%` | Diagnostic only; `ordinary_timing=false`, `bottleneck_attributed=false`; row-width work parked without redraw. |
| 34 | prepared M=1 row4 packed `simd_sum` reductions, `6e867dbb...` | PASS on 60 real + 12 fresh synthetic cases; memory `90 -> 90 MiB` PASS; 40 valid blocks | M1 paired `+0.073081%`; unchanged M2 `+0.021905%`; frame `+0.144937%`, `p_faster=0.3327754037`; 22/40 favorable pairs | Rejected, `admitted=false`; exact bytes and combined collective boundary spent and archived; frontier restored. |
| — | r035 fast-division request, `101989c2...` | No evaluator record; pre-record HTTP 400 | No measured evidence | Blocked; stable blocker `trusted-measure-pre-record-http-400`; source remains unmeasured. |
| — | r036 exact-source fast-division retry, `101989c2...` | No evaluator record; identical pre-record HTTP 400 | No measured evidence | Blocked again under the same stable blocker; no further retry without changed service acceptance. |
| — | r037 stable-blocker status audit, verified best `944fd18d...` | Preflight/status/best fresh; service condition and counters unchanged; no request issued | Status only; no measured evidence | Preserved frontier and blocker `trusted-measure-pre-record-http-400`; third unchanged request and activity-only profile avoided. |

The immutable v1 attempts remain preserved in `runs/v1-RESULT.md`: whole-MLP compilation (`50e20e2b...`), prepared transpose views (`cc54fb8c...`), and exact dual-projection MSL (`563c784c...`) all failed v1's distinct all-positive rule. They were reused as mechanism evidence and were not redrawn. Record 5 was TASK.md's one allowed v2 qualification of the transpose-view bytes and also failed.

## Confirmed source lineage and mechanism

The trusted-best source retains its parent's source-mapped gate/up and down
reductions, BF16 narrowing seams, FP32 SiLU with pinned MLX `precise::exp`,
compact activation, and confirmed M=1 row4 packs. Relative to that parent, only
the prepared M=1 callable changes: one global fixed-shape `mx.compile` wrapper
receives `x`, `packed_gate_up`, and `packed_down` as explicit arguments and
calls the same two custom kernels. Public `run`, M=2, Metal sources, layouts,
arithmetic, prepared storage and output allocation remain the parent path.

The parent owns exactly 90 MiB of persistent prepared storage across five
layers. The wrapper adds no measured persistent prepared bytes and removes no
logical weight work. Records 28/29 confirm the complete wrapper boundary but
do not establish physical fusion, dispatch count, host construction cost,
compiler caching, command encoding, GPU execution, traffic, cache behavior,
registers, spills, occupancy, scheduling, or the causal source of the gain.

Earlier lineage first fused gate/up projection with SwiGLU, then physically
packed gate/up rows. Those boundaries were separately confirmed in records
6/7 and 12/13. Records 14/15 now confirm the additional physical down-layout
plus consumer boundary; they do not retrospectively attribute predecessor
savings or establish a full-engine effect.

Records 28/29 then added and confirmed only the fixed-shape compiled callable
around that accepted prepared graph. The smaller `+1.012276%` registered gain
is incremental to records 14/15 and remains operator-only.

Record 16 kept that complete lineage and requested full compiler unrolling of
only the packed-down 24-block loop. Its rejection closes that exact source
boundary. No generated binary was inspected, so the result does not attribute
the regression to code size, instruction cache, registers, spills, occupancy,
or scheduling.

Record 17 retained the same lineage but requested only four-way expansion
inside six ordered chunks. Its rejection closes that exact partial-unroll
boundary. The two negative variants make another factor sweep poor value
without changed binary/profile evidence, but they still do not identify a
physical cause or close unrelated down-projection work partitions.

Record 18 tested the profile-based reopen condition for record 17. The changed
packed-down row moved favorably while unchanged controls and phase-wide
summaries moved more or disagreed in sign, so the diagnostic did not localize
the regression. It closes the explicit-unroll profiling branch without
claiming a physical cause; a later source trial must change the down-projection
work partition rather than sweep another unroll factor.

Records 19 and 20 then tested two complete activation-staging lifetimes. Both
passed correctness and memory but were not admitted. Record 21 tested their
remaining profile-based reopen condition. The changed shader and all M1 phase
summaries moved coherently slower, but unchanged M2 projection movement was
larger, so the profile still did not localize a cause. This parks activation
staging without converting sampled intervals into barrier or traffic claims.

Record 22 then changed only the immutable down-weight partition inside each
128-K block. The new layout reduced a fixed source instruction's SIMD-lane
address stride from 32 to 8 bytes while retaining the frontier's four float
accumulator chains and exact reduction order. Correctness and memory passed,
but the registered M1 and frame effects were negative and non-significant.
This closes the exact item/lane transpose without establishing how either
layout maps to physical transactions, cache behavior, generated instructions,
or another device resource.

Record 23 replaced row4 ownership with one row per full SIMD while preserving
the source-mapped lane-local arithmetic and reduction tree. It quadrupled SIMD
groups, reduced accumulators/lane from four to one, removed the 30 MiB down
pack, and lost activation reuse across four rows. Its significant regression
closes the complete row-major/one-row boundary and supports retaining row4,
without identifying which coupled layout, reuse, resource, or scheduling
change caused the loss. The longer, numerically different two-row/16-lane and
four-row/eight-lane subgroup variants remain parked.

Record 24 retained the accepted row4 pack, four-row SIMD ownership, arithmetic,
bytes, and total SIMD work while halving the number of SIMD groups per
threadgroup. Local inventory plus an idealized equal-work model supplied a
concrete 10-core tail hypothesis, but the complete boundary was not admitted.
This closes the exact two-SIMD source without attributing the result to actual
scheduling, residency, occupancy, registers, spills, or instructions. A
one/eight-SIMD sweep remains unjustified without changed device evidence.

Record 25 left public `run` and the accepted M=1 path unchanged, then reused
both accepted row4 prepared layouts for two-token M=2 consumers with separate
token accumulators. The affected M=2 cell improved strongly in this one paired
record, while the registered 14:1 frame did not. This supports the complete
combined M=2 prepared boundary as a separating hypothesis, but rejects its
exact bytes for the workload and does not isolate gate/up from down packing or
attribute a physical mechanism. The exact combined source is closed; any later
trial must be a materially different component boundary.

Record 26 made that smallest separating change: it retained the exact record-25
M=2 gate/up pack and consumer but restored the frontier's native down path and
removed the extra 30 MiB down pack. Its changed M=2 cell and weighted frame
were admitted once. This supports the complete gate/up-only boundary without
requiring a packed-down consumer, but does not isolate physical layout from
work ownership, reduction order, compiler lowering or device resources.

Record 27 repeated the exact record-26 source against the same frontier. M=2
again improved strongly, but the registered frame was not admitted because
the 14x-weighted unchanged-M1 control moved unfavorably. The two records
support repeatable affected-cell behavior, not workload acceptance. The usable
confirmation non-admission closes the exact bytes; no redraw, weighting change,
or composition with a closed source is permitted to seek favorable control
noise.

## Paired measurements

The registered unit is microseconds per predictor forward: all five layer MLPs and one evaluation, 16 forwards per leg. Absolute medians precede paired effects.

### Record 6 — first admitted leg

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster |
|---|---:|---:|---:|---:|---:|---:|
| M=1 | 1362.120966 | 1306.488784 | 0.0348430 | 0.0449088 | +3.760719% | 0.0000037541 |
| M=2 | 1299.342949 | 1299.618075 | 0.0252747 | 0.0500961 | +0.300381% | 0.5764222 |

Frame weighted: `+3.483062%`, `p_faster=0.0000090295`; 33/40 frame pairs favor the candidate; no cell regression. The full pair table is in `runs/r006-v2-fused-dual-projection-swiglu-20261014T0410Z/RESULT.md`.

### Record 7 — admitted confirmation

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster |
|---|---:|---:|---:|---:|---:|---:|
| M=1 | 1367.610664 | 1332.130994 | 0.0344104 | 0.0426963 | +2.775008% | 0.0000077325 |
| M=2 | 1299.436977 | 1293.891162 | 0.0337842 | 0.0434630 | +0.410989% | 0.1841001 |

Frame weighted: `+2.557560%`, `p_faster=0.0000077325`, `p_slower=0.9999928496`; 33/40 frame pairs favor the candidate; ratios span `0.948043x` to `1.102461x`; no cell regression. The full 40-pair derivation is in the detailed r007 report and raw calls remain in the receipt.

### Rejected record 5

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster |
|---|---:|---:|---:|---:|---:|---:|
| M=1 | 1335.954550 | 1352.805255 | 0.0409811 | 0.0510011 | -0.646708% | 0.9717083 |
| M=2 | 1287.801424 | 1283.360433 | 0.0420554 | 0.0372246 | -0.873471% | 0.3474133 |

Frame weighted: `-1.055200%`, `p_faster=0.9717083`; only 16/40 frame pairs favor the candidate. The source remains rejected and spent.

### Rejected record 8

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster |
|---|---:|---:|---:|---:|---:|---:|
| M=1 | 1350.925812 | 1339.490901 | 0.0487919 | 0.0477757 | -0.499198% | 0.6327213 |
| M=2 | 1322.959759 | 1318.581586 | 0.0518995 | 0.0488137 | +0.974316% | 0.0292014 |

Frame weighted: `-0.158611%`, `p_faster=0.6427013`, `p_slower=0.3622772`; 18/40 frame pairs favor the candidate, with ratios from `0.894328x` to `1.071283x`. Absolute medians favored the candidate, but the registered paired M=1 and frame estimators were negative. M=2 implementation bytes were unchanged, so its favorable estimate is not causal evidence for the M=1 edit. The detailed r008 report contains all 40 pair derivations.

### Rejected record 10

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster |
|---|---:|---:|---:|---:|---:|---:|
| M=1 | 1324.352536 | 1319.431144 | 0.0402460 | 0.0433876 | +0.463348% | 0.2464550 |
| M=2 | 1277.954333 | 1268.778188 | 0.0465658 | 0.0402245 | +0.347305% | 0.7937330 |

Frame weighted: `+0.324961%`, `p_faster=0.2464550`, `p_slower=0.7577396`; 22/40 frame pairs favor the candidate, with ratios from `0.876304x` to `1.069967x`; no cell regression. The positive point estimate did not meet the registered significance rule, and unchanged M=2 also moved, so no tile mechanism is attributed. The detailed r010 report contains all 40 pair derivations.

### Rejected record 11

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster |
|---|---:|---:|---:|---:|---:|---:|
| M=1 | 1259.490729 | 1258.317365 | 0.0404161 | 0.0422065 | +1.023107% | 0.0850441 |
| M=2 | 1229.712452 | 1212.941256 | 0.0386507 | 0.0402366 | +0.470940% | 0.0149472 |

Frame weighted: `+0.913135%`, `p_faster=0.0711743`, `p_slower=0.9306598`; 23/40 frame pairs favor the candidate, with ratios from `0.906734x` to `1.068726x`; no cell regression. The estimate did not meet the registered significance rule. M=2 implementation bytes were unchanged, so their movement is control variation rather than evidence for the M=1 vector/dot edit. The detailed r011 report contains all 40 pair derivations.

### Record 12 — admitted first leg

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster |
|---|---:|---:|---:|---:|---:|---:|
| M=1 | 1303.142929 | 1225.333559 | 0.0404180 | 0.0424116 | +5.936060% | 9.094947e-12 |
| M=2 | 1274.610236 | 1265.510275 | 0.0497252 | 0.0362806 | +0.895246% | 0.0292014 |

Frame weighted: `+5.882253%`, `p_faster=9.094947e-12`,
`p_slower=0.9999999999936335`; 38/40 frame pairs favor the candidate, with
ratios from `0.985785964x` to `1.136993425x`; no cell regression. M2 source was
unchanged, so its movement is control variation. The detailed r012 report
contains the complete 40-pair derivation. This was the first of two required
identical-source legs.

### Record 13 — admitted confirmation

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster |
|---|---:|---:|---:|---:|---:|---:|
| M=1 | 1296.717203 | 1221.433370 | 0.0332357 | 0.0438178 | +6.388605% | 5.002221e-11 |
| M=2 | 1254.702647 | 1257.474322 | 0.0380887 | 0.0357178 | +0.282328% | 0.1987119 |

Frame weighted: `+5.537131%`, `p_faster=8.003553e-11`,
`p_slower=0.9999999999363354`; 37/40 frame pairs favor the candidate, with
ratios from `0.983177448x` to `1.118919756x`; no cell regression. M2 source was
unchanged and its absolute median moved slightly against the candidate, so it
remains control variation. The detailed r013 report contains the complete
40-pair derivation. Combined with record 12, this confirms the exact source at
the smaller `+5.537131%` protocol gain.

### Record 14 — admitted first leg

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster |
|---|---:|---:|---:|---:|---:|---:|
| M=1 | 1224.930849 | 1192.985280 | 0.0764597 | 0.0454421 | +2.513555% | 3.754069e-6 |
| M=2 | 1268.480165 | 1263.144783 | 0.0751283 | 0.0551130 | +1.415519% | 0.0351696 |

Frame weighted: `+3.044404%`, `p_faster=4.076380e-6`,
`p_slower=0.9999962459`; 33/40 frame pairs favored the candidate, with ratios
from `0.959996766x` to `1.187048549x`; no cell regressed. M2 bytes were
unchanged, so its favorable movement is control variation. The detailed r014
report contains the complete 40-pair derivation. This is the first of two
required identical-source legs.

### Record 15 — admitted confirmation

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster |
|---|---:|---:|---:|---:|---:|---:|
| M=1 | 1234.683049 | 1203.689191 | 0.0397963 | 0.0343218 | +1.335636% | 0.0006154034 |
| M=2 | 1254.519517 | 1255.530582 | 0.0335685 | 0.0372408 | -0.832907% | 0.5238470 |

Frame weighted: `+2.257802%`, `p_faster=0.0008411744`,
`p_slower=0.9992009581`; 29/40 frame pairs favored the candidate, with ratios
from `0.929836781x` to `1.138892849x`; no cell regressed. M2 bytes were
unchanged, so their movement is control variation. The detailed r015 report
contains the complete 40-pair derivation. Combined with record 14, this
confirms the exact source at the smaller `+2.257802%` protocol gain.

### Rejected record 16

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster | p slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| M=1 | 1148.247830 | 1162.470068 | 0.0696382 | 0.0560309 | -2.001362% | 0.9982397582 | 0.0018451943 |
| M=2 | 1216.414734 | 1209.581245 | 0.0456080 | 0.0490866 | +0.162308% | 0.2464550101 | 0.7577396117 |

Frame weighted: `-1.691622%`, `p_faster=0.9980662446`,
`p_slower=0.0020260549`; only 10/40 frame pairs favored the candidate, ratios
spanned `0.916726419x` to `1.098745033x`, and
`no_cell_regression=false`. M2 source was unchanged and its small favorable
movement is control variation. The detailed r016 report contains every pair.

### Rejected record 17

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster | p slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| M=1 | 1186.746428 | 1202.801464 | 0.0425565 | 0.0401085 | -1.287763% | 0.9359487096 | 0.0657790753 |
| M=2 | 1244.579141 | 1266.638454 | 0.0424447 | 0.0456567 | -0.558683% | 0.9393005991 | 0.0623581919 |

Frame weighted: `-1.047502%`, `p_faster=0.9456004251`,
`p_slower=0.0559250150`; only 13/40 frame pairs favored the candidate, ratios
spanned `0.907848521x` to `1.100955684x`, and
`no_cell_regression=true`. M2 source was unchanged, so its negative movement is
control variation. The detailed r017 report contains every pair.

### Diagnostic record 18

Record 18 did not run ordinary timing. It profiled the exact record-17 source
against the verified records-14/15 frontier.

| diagnostic summary | frontier us/fwd | candidate us/fwd | candidate movement |
|---|---:|---:|---:|
| distinct M1 packed-down sampled sum | 300.485855 | 296.246730 | `-1.410757%` |
| shared M1 gate/up sampled sum | 316.931153 | 339.672551 | `+7.175501%` |
| shared M2 projection sampled sum | 433.937664 | 440.701509 | `+1.558714%` |
| M1 Shader Timeline union | 616.211697 | 635.577639 | `+3.142742%` |
| M1 GPU interval union | 1081.115427 | 1067.115739 | `-1.294930%` |
| M1 instrumented phase wall | 1296.826425 | 1358.498474 | `+4.755613%` |
| M2 instrumented phase wall | 1399.491608 | 1569.751503 | `+12.165839%` |

Both distinct shader names appeared, but control movement exceeded the source
row effect and phase summaries had mixed signs. Shader Timeline rows were not
a dispatch census. The valid capture remains non-attributing and cannot amend
record 17's paired performance verdict.

### Diagnostic record 21

Record 21 did not run ordinary timing. It profiled the exact record-20 source
against the verified records-14/15 frontier.

| diagnostic summary | frontier us/fwd | candidate us/fwd | candidate movement |
|---|---:|---:|---:|
| distinct M1 packed-down sampled sum | 264.721756 | 278.094503 | `+5.051624%` |
| shared M1 gate/up sampled sum | 310.368453 | 305.453444 | `-1.583605%` |
| shared M2 projection sampled sum | 388.927579 | 367.729722 | `-5.450335%` |
| M1 Shader Timeline union | 573.354814 | 583.555804 | `+1.779176%` |
| M1 GPU interval union | 947.828349 | 948.894809 | `+0.112516%` |
| M1 instrumented phase wall | 1163.538179 | 1276.053093 | `+9.670066%` |
| M2 instrumented phase wall | 1377.050666 | 1323.286927 | `-3.904267%` |

Both distinct shader names appeared and every M1 phase summary moved slower,
but unchanged M2 projection movement exceeded the distinct shader effect.
Shader Timeline rows were not a dispatch census. The valid capture remains
non-attributing and cannot amend record 20's paired performance verdict.

### Rejected record 22

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster | p slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| M=1 | 1104.009800 | 1102.266867 | 0.0377138 | 0.0342734 | -0.140586% | 0.7003955285 | 0.3042529110 |
| M=2 | 1163.980548 | 1161.939789 | 0.0380117 | 0.0403549 | +0.582771% | 0.1876902803 | 0.8158999153 |

Frame weighted: `-0.279630%`, `p_faster=0.6574920487`,
`p_slower=0.3474133358`; 21/40 frame pairs favored the candidate, ratios
spanned `0.897800151x` to `1.103422984x`, and
`no_cell_regression=true`. M2 source was unchanged, so its favorable movement
is control variation. The detailed r022 report contains every pair.

### Rejected record 23

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster | p slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| M=1 | 1097.423869 | 1110.765021 | 0.0336815 | 0.0249220 | -1.399671% | 0.9990202461 | 0.0010302834 |
| M=2 | 1167.576883 | 1169.230379 | 0.0362827 | 0.0253236 | -0.026004% | 0.5344238749 | 0.4708620484 |

Frame weighted: `-1.356040%`, `p_faster=0.9988038848`,
`p_slower=0.0012564533`; only 9/40 frame pairs favored the candidate, ratios
spanned `0.913478652x` to `1.114075992x`, and
`no_cell_regression=false`. M2 source was unchanged and stayed near flat. The
detailed r023 report contains every pair.

### Rejected record 24

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster | p slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| M=1 | 1107.906949 | 1112.027077 | 0.0336126 | 0.0296412 | -0.338731% | 0.7741330305 | 0.2299068366 |
| M=2 | 1176.894750 | 1180.588841 | 0.0269740 | 0.0271309 | +0.080424% | 0.5659832985 | 0.4392535350 |

Frame weighted: `-0.218375%`, `p_faster=0.7493126300`,
`p_slower=0.2549570555`; 18/40 frame pairs favored the candidate, ratios
spanned `0.934111116x` to `1.080163181x`, and
`no_cell_regression=true`. M2 source was unchanged and its small paired
movement is control variation. The detailed r024 report contains every pair.

### Rejected record 25

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster | p slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| M=1 | 1099.312861 | 1099.800683 | 0.0306959 | 0.0444038 | -0.254723% | 0.9015727237 | 0.1007966974 |
| M=2 | 1171.860832 | 1110.266806 | 0.0302801 | 0.0323726 | +5.711278% | 9.094947e-12 | 1.0000000000 |

Frame weighted: `-0.135562%`, `p_faster=0.6327213450`,
`p_slower=0.3723021791`; 20/40 frame pairs favored the candidate, ratios
spanned `0.890947x` to `1.064212x`, and `no_cell_regression=true`. M1 source
was unchanged and its movement dominates 14/15 of the registered frame. The
affected-cell result is one-record evidence for the complete combined M=2
boundary, not independent acceptance or component attribution. The detailed
r025 report contains every pair.

### Record 26 — admitted first leg

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster | p slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| M=1 | 1108.141775 | 1103.254460 | 0.0612267 | 0.0267401 | +0.301365% | 0.0675419204 | 0.9342209247 |
| M=2 | 1171.398006 | 1126.448572 | 0.0388090 | 0.0290264 | +4.131561% | 5.002221e-11 | 1.0000000000 |

Frame weighted: `+0.782254%`, `p_faster=0.0129493053`,
`p_slower=0.9875133725`; 24/40 frame pairs favored the candidate, ratios
spanned `0.930110x` to `1.237622x`, and `no_cell_regression=true`. M1 bytes
were unchanged and their favorable movement is control variation. The detailed
r026 report contains every pair. This was a first-leg nomination, not a
verified frontier.

### Record 27 — rejected confirmation

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster | p slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| M=1 | 1104.239974 | 1106.175000 | 0.0402545 | 0.0316944 | -0.404494% | 0.6427012775 | 0.3622772471 |
| M=2 | 1164.960605 | 1126.000354 | 0.0372773 | 0.0325424 | +3.866041% | 1.137569e-7 | 0.9999998980 |

Frame weighted: `+0.088501%`, `p_faster=0.4028634920`,
`p_slower=0.6022760417`; 20/40 frame pairs favored the candidate, ratios
spanned `0.929806x` to `1.087174x`, and `no_cell_regression=true`. M1 bytes
were unchanged and their movement remains control variation. The detailed r027
report contains every pair. The confirmation was not admitted, so exact source
`7d34f5f6...b6398` is closed without redraw.

### Record 28 — admitted first leg

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster | p slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| M=1 | 1102.406488 | 1089.109160 | 0.0276015 | 0.0188200 | +1.595116% | 2.685580e-6 | 0.9999975336 |
| M=2 | 1175.244211 | 1177.045905 | 0.0206497 | 0.0220872 | -0.252874% | 0.7050122328 | 0.2996044715 |

Frame weighted: `+1.465314%`, `p_faster=6.608918e-6`,
`p_slower=0.9999938947`; 31/40 frame pairs favored the candidate, ratios
spanned `0.968604x` to `1.097197x`, and `no_cell_regression=true`. M2 bytes
were unchanged and their movement remains control variation. The detailed r028
report contains every pair. At that point this was one admitted nomination,
not yet a verified frontier or independent acceptance.

### Record 29 — admitted confirmation

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster | p slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| M=1 | 1110.391766 | 1096.795957 | 0.0328621 | 0.0339910 | +1.205002% | 0.0033289368 | 0.9968141277 |
| M=2 | 1180.333725 | 1187.200398 | 0.0291097 | 0.0339226 | -0.418582% | 0.9149559405 | 0.0871767549 |

Frame weighted: `+1.012276%`, `p_faster=0.0050987116`,
`p_slower=0.9951090012`; 29/40 frame pairs favored the candidate, ratios
spanned `0.903519x` to `1.062898x`, and `no_cell_regression=true`. M2 bytes
were unchanged and their movement remains control variation. The detailed r029
report contains every pair. Combined with record 28, this confirms the exact
source at the smaller `+1.012276%` protocol gain.

### Rejected record 31

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster | p slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| M=1 | 1086.819530 | 1090.308052 | 0.0433311 | 0.0435130 | -0.151891% | 0.6073982754 | 0.3977239583 |
| M=2 | 1178.897651 | 1174.901983 | 0.0304585 | 0.0448433 | -0.248487% | 0.8525915197 | 0.1505307563 |

Frame weighted: `-0.104727%`, `p_faster=0.6073982754`; 19/40 frame pairs
favored the candidate and `no_cell_regression=true`. M2 bytes were unchanged
and remain a control. The detailed r031 report contains every pair. The source
is closed without redraw.

### Rejected record 32

| cell | frontier median us | candidate median us | frontier CV | candidate CV | paired gain | p faster | p slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| M=1 | 1084.054470 | 1123.212846 | 0.0251075 | 0.0253345 | -3.465036% | 0.9999999948 | 6.004484e-9 |
| M=2 | 1160.142098 | 1165.146822 | 0.0367367 | 0.0242871 | +0.108405% | 0.7095966169 | 0.2949877672 |

Frame weighted: `-3.301944%`, `p_faster=0.9999999776`,
`p_slower=2.531942e-8`; only 4/40 frame pairs favored the candidate, ratios
spanned `0.889363x` to `1.057108x`, and `no_cell_regression=false`. M2 bytes
were unchanged and remain a control. The detailed r032 report contains all 40
pair derivations. The source is closed without redraw.

## Correctness and resources

- Record 7 passed all 60 frozen real and 12 fresh synthetic cases through both entry paths, including current-input replacement, output lifetime, immutability, and finiteness.
- Frozen-real metrics exactly match launch A/A and record 6. The largest real-case error/budget ratio is `0.9523809524`.
- Persistent GPU memory passed: parent `4`, candidate `0` in evaluator units, below the parent +128 MiB limit.
- The environment was usable: 40 valid blocks, zero contaminated blocks, quiet pre-run after `5.036865 s`.
- Record 8 separately passed the same frozen-real correctness object, memory `0 -> 0`, and 40-block environment check; it was rejected solely by the registered paired performance verdict.
- Record 10 also passed the identical frozen-real correctness object, memory `0 -> 0`, and 40-block environment check; it was rejected by the registered performance admission rule.
- Record 11 passed all frozen and fresh cases with memory `0 -> 0` and 40 valid blocks. Reassociation changed two of 60 frozen-real metric rows slightly, both toward lower L2 error; the maximum error/budget ratio remained `0.9523809524`. It was rejected only by the registered performance admission rule.
- Record 12 passed all frozen and fresh cases, with frozen-real metrics exactly matching confirmed record 7 and maximum error/budget ratio `0.9523809524`. Persistent memory was exactly `0 -> 62,914,560` bytes, 68 MiB below the guard. The pre-run was quiet after `5.019981 s`, all 40 blocks were valid, and the environment was usable.
- Record 13 passed all frozen and fresh cases; frozen-real metrics matched record 12 exactly and the maximum error/budget ratio remained `0.9523809524`. Persistent memory again measured exactly `0 -> 62,914,560` bytes. The pre-run was quiet after `5.019337 s`, all 40 blocks were valid, and the environment was usable.
- Record 14 passed all frozen and fresh cases; frozen-real metrics matched
  record 13 exactly, prepared and public metrics matched on every frozen case,
  and the maximum error/budget ratio remained `0.9523809524`. Persistent
  memory measured exactly `62,914,560 -> 94,371,840` bytes, the predicted 30
  MiB increment and 98 MiB below the guard. The pre-run was quiet after
  `5.020747 s`, all 40 blocks were valid, and the environment was usable.
- Record 15 passed all frozen and fresh cases; frozen-real metrics matched
  record 14 exactly and the maximum error/budget ratio remained
  `0.9523809524`. Persistent memory again measured exactly
  `62,914,560 -> 94,371,840` bytes. The pre-run was quiet after
  `5.027881 s`, all 40 blocks were valid, and the environment was usable.
- Record 16 passed all frozen and fresh cases; frozen-real metrics matched
  record 15 exactly and the maximum error/budget ratio remained
  `0.9523809524`. Persistent memory was exactly
  `94,371,840 -> 94,371,840` bytes. The pre-run was quiet after
  `5.026907458 s`, all 40 blocks were valid, and the environment was usable.
- Record 17 passed all frozen and fresh cases; frozen-real metrics matched
  records 15/16 exactly and the maximum error/budget ratio remained
  `0.9523809524`. Persistent memory was exactly
  `94,371,840 -> 94,371,840` bytes. The pre-run was quiet after
  `5.017680834 s`, all 40 blocks were valid, and the environment was usable.
- Record 18 ran no correctness or memory gate. It reused the exact record-17
  bytes only for a diagnostic profile; record 17's complete correctness and
  resource PASS remain the bound authority.
- Record 19 passed all 60 frozen real and 12 fresh synthetic cases;
  frozen-real metrics matched record 15 exactly and the maximum error/budget
  ratio remained `0.9523809524`. Persistent memory was exactly
  `94,371,840 -> 94,371,840` bytes. The pre-run was quiet after
  `5.019776 s`, all 40 blocks were valid, and the environment was usable.
- Record 20 passed all 60 frozen real and 12 fresh synthetic cases;
  frozen-real metrics matched record 15 exactly and the maximum error/budget
  ratio remained `0.9523809524`. Persistent memory was exactly
  `94,371,840 -> 94,371,840` bytes. The pre-run was quiet after
  `5.029008 s`, all 40 blocks were valid, and the environment was usable.
- Record 21 ran no correctness or memory gate. It reused the exact record-20
  bytes only for a diagnostic profile; record 20's complete correctness and
  resource PASS remain the bound authority.
- Record 22 passed all 60 frozen real and 12 fresh synthetic cases;
  frozen-real metrics matched record 15 exactly and the maximum error/budget
  ratio remained `0.9523809524`. Persistent memory was exactly
  `94,371,840 -> 94,371,840` bytes. The pre-run was quiet after
  `5.018539625 s`, all 40 blocks were valid, and the environment was usable.
- Record 23 passed all 60 frozen real and 12 fresh synthetic cases;
  frozen-real metrics matched records 15/22 exactly and the maximum
  error/budget ratio remained `0.9523809524`. Persistent memory was exactly
  `94,371,840 -> 62,914,560` bytes, matching the predicted 30 MiB reduction.
  The pre-run was quiet after `5.033090709 s`, all 40 blocks were valid, and
  the environment was usable.
- Record 24 passed all 60 frozen real and 12 fresh synthetic cases;
  frozen-real metrics matched record 15 exactly and the maximum error/budget
  ratio remained `0.9523809524`. Persistent memory was exactly
  `94,371,840 -> 94,371,840` bytes. The pre-run was quiet after
  `5.034265875 s`, all 40 blocks were valid, and the environment was usable.
- Record 25 passed all 60 frozen real and 12 fresh synthetic cases. Five M=2
  prepared frozen metrics differed slightly from public `run`, as allowed by
  the prospectively identified reduction-order change; the maximum candidate
  error/budget ratio was `0.9525043605`. Persistent memory was exactly
  `94,371,840 -> 188,743,680` bytes, matching the predicted 90 MiB increment
  and leaving 38 MiB below the guard. The pre-run was quiet after
  `5.024602542 s`, all 40 blocks were valid, and the environment was usable.
- Record 26 passed all 60 frozen real and 12 fresh synthetic cases. Three M=2
  prepared frozen metrics differed slightly from public `run`; the maximum
  candidate error/budget ratio was `0.9525043605`. Persistent memory was
  exactly `94,371,840 -> 157,286,400` bytes, matching the predicted 60 MiB
  increment and leaving 68 MiB below the guard. The pre-run was quiet after
  `5.032776250 s`, all 40 blocks were valid, and the environment was usable.
- Record 27 passed the same 60 frozen real and 12 fresh synthetic cases. The
  same three M=2 prepared metrics differed slightly from public `run`, and the
  maximum candidate error/budget ratio remained `0.9525043605`. Persistent
  memory again measured exactly `94,371,840 -> 157,286,400` bytes. The pre-run
  was quiet after `5.033450708 s`, all 40 blocks were valid, and the environment
  was usable.
- Record 28 passed all 60 frozen real and 12 fresh synthetic cases; prepared
  and public-run metrics matched on every frozen case and the maximum
  error/budget ratio was `0.9523809524`. Persistent memory was exactly
  `94,371,840 -> 94,371,840` bytes. The pre-run was quiet after
  `5.039038125 s`, all 40 blocks were valid, and the environment was usable.
- Record 29 passed the same 60 frozen real and 12 fresh synthetic cases;
  prepared and public-run metrics again matched on every frozen case and the
  maximum error/budget ratio remained `0.9523809524`. Persistent memory was
  exactly `94,371,840 -> 94,371,840` bytes. The pre-run was quiet after
  `5.016357667 s`, all 40 blocks were valid, and the environment was usable.
- Record 30 ran no correctness or memory gate. It reused archived parent bytes
  only for a diagnostic profile; records 28/29 remain the acceptance authority.
- Record 31 passed all 60 frozen real and 12 fresh synthetic cases; prepared
  and public metrics matched on every frozen case and maximum error/budget
  ratio was `0.9523809524`. Persistent memory was exactly
  `94,371,840 -> 94,371,840` bytes. The pre-run was quiet after
  `5.016840083 s`, all 40 blocks were valid, and the environment was usable.
- Record 32 passed all 60 frozen real and 12 fresh synthetic cases; prepared
  and public metrics matched on every frozen case and maximum error/budget
  ratio was `0.9523809524`. Canonical frozen-real metrics matched the frontier
  at `d54e0a8297a0eba47b662a66fd3557562537ed4e7b9f90061643910af6aa0a9c`.
  Persistent memory was exactly `94,371,840 -> 94,371,840` bytes. The pre-run
  was quiet after `5.037775667 s`, all 40 blocks were valid, and the environment
  was usable.

## Forecast review

The confirmation forecast was `+3.200000%` frame weighted with a `-0.5%` to `+5.5%` plausible interval. Record 7 measured `+2.557560%`, a `-0.642440` percentage-point miss inside that interval. Correctness PASS and memory predictions held; the literal whole-quality-object identity subprediction missed because fresh synthetic inputs used a new seed, while frozen-real metrics matched exactly. M=1 remained the useful effect; M=2 remained statistically flat.

Two admitted runs support the exact fused boundary on this target. They do not identify whether dispatch removal, logical intermediate traffic, scheduling, or generated resource behavior causes the gain.

The r008 point forecast was `+0.420805%`; its paired result was `-0.158611%`, a `-0.579416` percentage-point miss inside the frozen `-1.5%` to `+1.0%` interval. The edit proved that lane-0 reduction results can be redistributed without numerical drift, but not that the resulting broadcast/vector-select epilogue improves the workload. Absolute-median movement and an unchanged-M=2 positive pair estimate do not override that conclusion.

Record 9 supported the structural prediction that the two M1 pipeline identities are distinguishable. It did not support causal timing attribution: custom sampled sum, interval median, total shader union, GPU union, and command-buffer union had mixed signs, while byte-identical M2 moved by `2.24%` to `11.13%`. The profile therefore cannot select this schedule or revise record 8.

The r010 point forecast was `+0.561074%` frame weighted; record 10 measured `+0.324961%`, a `-0.236113` percentage-point miss inside the frozen `-3.0%` to `+2.0%` interval. Correctness and memory predictions held, but only 22/40 frame pairs favored the candidate and `p_faster=0.2464550`. Halving source-level x reads and SIMD groups while doubling accumulators is therefore not an admitted speed mechanism on this target.

The r011 point forecast was `+0.935123%` frame weighted; record 11 measured `+0.913135%`, a `-0.021988` percentage-point miss inside the frozen `-2.5%` to `+3.0%` interval. Correctness and memory predictions held, including the possibility of non-identical error. Nevertheless, only 23/40 frame pairs favored the candidate, `p_faster=0.0711743`, and unchanged M2 moved favorably. The exact scalar-versus-dot schedule is not an admitted or causally attributed speed mechanism.

The r012 point forecast was `+1.168904%` frame weighted; record 12 measured
`+5.882253%`, a `+4.713349` percentage-point miss outside the frozen `-2.5%`
to `+3.5%` interval. Correctness passed and measured persistent memory was the
predicted exact 60 MiB. The result supports the complete packed-layout boundary
for one run, but does not attribute a physical mechanism.

The r013 confirmation forecast used record 12's `+5.882253%` point with a
`+1.0%` to `+9.0%` interval. Record 13 measured `+5.537131%`, a `-0.345122`
percentage-point miss inside that interval. Correctness and exact 60 MiB memory
predictions held. Two admitted identical-source runs now support the complete
packed-layout boundary, while M2 control movement still prevents physical-cause
attribution.

The r014 forecast was `+1.863002%` frame weighted with a `-3.0%` to `+4.5%`
interval. Record 14 measured `+3.044404%`, a `+1.181402` percentage-point miss
inside that interval. M1 measured `+2.513555%` against a `+2.000000%` point.
Correctness and the exact 90 MiB total persistent-memory prediction held. The
result admits the complete down-layout-plus-consumer boundary once; it does not
attribute the gain to physical addressing, traffic, vector instructions, cache,
registers, spills, occupancy, or scheduling, especially because unchanged M2
also moved favorably.

The r015 confirmation forecast used record 14's `+3.044404%` point with a
`+0.5%` to `+6.0%` interval. Record 15 measured `+2.257802%`, a `-0.786602`
percentage-point miss inside that interval. M1 measured `+1.335636%`,
`-1.177919` points below its `+2.513555%` replication point. Correctness and
exact 90 MiB total persistent-memory predictions held. Two admitted
identical-source runs now support the complete down-layout-plus-consumer
boundary, while opposite M2 control movements prevent physical-cause
attribution.

The r016 point forecast was M1 `+0.400000%` and frame `+0.372264%`, with a
`-2.0%` to `+2.0%` frame interval. Record 16 measured M1 `-2.001362%` and
frame `-1.691622%`, misses of `-2.401362` and `-2.063886` percentage points.
The frame result remained barely inside the broad interval; correctness and
exact 90 MiB memory predictions held. Significant slower evidence and a failed
cell guard reject full 24-way unrolling on this source, while absent binary
evidence leaves the physical cause unknown.

The r017 point forecast was M1 `+0.200000%` and frame `+0.185931%`, with a
`-1.5%` to `+1.0%` frame interval. Record 17 measured M1 `-1.287763%` and
frame `-1.047502%`, misses of `-1.487763` and `-1.233433` percentage points.
The frame result stayed inside the broad interval; correctness and exact 90
MiB memory predictions held. The absent positive effect rejects four-way
partial unrolling on this source. Combined with record 16, it parks another
unroll-factor sweep unless new binary or profile evidence changes the premise.

The r018 profile predicted candidate/frontier packed-down sampled duration per
completed M1 forward at `1.04x`, interval `0.92x` to `1.16x`. It measured
`0.985892x` (`-1.410757%`), a `-5.410757` percentage-point miss from the
slower point prediction but inside the wide interval. The structural name
prediction held; the causal prediction did not. Larger unchanged-control
movement and mixed phase signs triggered the prospectively frozen
non-distinguishing branch, so the profile does not reopen either unroll source.

The r019 point forecast was M1 `+0.500000%` and frame `+0.465331%`, with a
`-4.0%` to `+3.5%` frame interval. Record 19 measured M1 `-0.350744%` and
frame `-0.115036%`, misses of `-0.850744` and `-0.580367` percentage points.
Correctness and exact 90 MiB memory predictions held. The source removed the
predicted 5,898,240 explicit activation bytes per M=1 forward, but the complete
two-barrier-per-segment boundary had no admitted net gain. The paired result
does not identify barriers, cache, traffic, compiler lowering, or resource use
as the cause.

The r020 point forecast was M1 `+0.250000%` and frame `+0.232665%`, with a
`-4.0%` to `+3.5%` frame interval. Record 20 measured M1 `-0.439537%` and
frame `-0.751941%`, misses of `-0.689537` and `-0.984606` percentage points.
Correctness and exact 90 MiB memory predictions held. The two-buffer boundary
retained the source activation-load reduction and cut the source barrier count
to 24 but had no admitted net gain. Separate records 19/20 are not a direct
paired barrier-cost comparison and establish no physical cause.

The r021 profile predicted candidate/frontier packed-down sampled duration per
completed M1 forward at `1.02x`, interval `0.90x` to `1.14x`. It measured
`1.050516x` (`+5.051624%`), a `+3.051624` percentage-point miss from the
slower point inside the wide interval. Both unique names and coherent slower
M1 phase signs supported the structural prediction, but unchanged M2
projection moved `-5.450335%`, larger in absolute value. The frozen
non-distinguishing branch fired, so the profile parks activation staging and
does not identify a physical cause.

The r022 point forecast was M1 `+1.000000%` and frame `+0.930661%`, with a
`-2.5%` to `+3.5%` frame interval. Record 22 measured M1 `-0.140586%` and
frame `-0.279630%`, misses of `-1.140586` and `-1.210291` percentage points.
The frame result stayed inside the broad interval; correctness and exact 90 MiB
memory predictions held. The item/lane source-address partition had no admitted
net gain. This closes the exact layout without attributing physical transaction,
cache, compiler, bandwidth, register, spill, occupancy, or scheduling behavior.

The r023 point forecast was M1 `+0.500000%` and frame `+0.467155%`, with a
`-4.0%` to `+3.0%` frame interval. Record 23 measured M1 `-1.399671%` and
frame `-1.356040%`, misses of `-1.899671` and `-1.823195` percentage points.
The frame result stayed inside the broad interval; correctness and the exact
30 MiB memory reduction prediction held. Significant slower evidence rejects
the complete one-row/32-lane boundary. It does not attribute the loss to row
ILP, activation reuse, layout, registers, occupancy, cache, transactions, or
scheduling.

The r024 point forecast was M1 `+0.600000%` and frame `+0.557624%`, with a
`-2.5%` to `+2.5%` frame interval. Record 24 measured M1 `-0.338731%` and
frame `-0.218375%`, misses of `-0.938731` and `-0.775999` percentage points.
The frame result stayed inside the broad interval; correctness and exact 90
MiB memory predictions held. The two-SIMD threadgroup boundary had no admitted
net gain. It does not measure or identify the actual scheduler, occupancy,
register, spill, or instruction behavior behind the result.

The r025 point forecast was M2 `+8.000000%` and frame `+0.564201%`, with a
`-2.5%` to `+1.5%` frame interval. Record 25 measured M2 `+5.711278%` and
frame `-0.135562%`, misses of `-2.288722` and `-0.699763` percentage points;
the frame result stayed inside the frozen interval. Correctness and exact 180
MiB total persistent-memory predictions held. The changed-cell result supports
the complete combined M=2 prepared boundary in one record, but the registered
workload result rejects the exact bytes. It does not separate gate/up from down
packing or identify source reads, traffic, cache, compiler, register, spill,
occupancy, or scheduling behavior.

The r026 point forecast was M2 `+3.000000%` and frame `+0.212265%`, with
M2 interval `-4.0%` to `+8.0%` and frame interval `-2.5%` to `+1.5%`.
Record 26 measured M2 `+4.131561%` and frame `+0.782254%`, misses of
`+1.131561` and `+0.569989` percentage points; both stayed inside their frozen
intervals. Correctness and exact 150 MiB total persistent-memory predictions
held. The gate/up-only boundary is nominated once, not independently accepted,
and no physical cause is attributed.

The r027 confirmation point used record 26's M2 `+4.131561%` and frame
`+0.782254%`, with a `-1.5%` to `+3.0%` frame interval. Record 27 measured M2
`+3.866041%` and frame `+0.088501%`, misses of `-0.265520` and `-0.693753`
percentage points; the frame result stayed inside the frozen interval.
Correctness and exact 150 MiB total persistent-memory predictions held. The M=2
affected-cell effect repeated, but the registered workload did not admit the
confirmation. The exact source is closed and is not independently accepted.

The r028 point forecast was M1 `+1.000000%` and frame `+0.938653%`, with M1
interval `-3.0%` to `+6.0%` and frame interval `-2.8%` to `+5.7%`. Record 28
measured M1 `+1.595116%` and frame `+1.465314%`, misses of `+0.595116` and
`+0.526661` percentage points; both stayed inside their frozen intervals.
Correctness and exact 90 MiB persistent-memory predictions held. The complete
compiled two-custom-kernel wrapper boundary was nominated once, not yet
independently accepted at that point, and no host/compiler/device cause was
attributed.

The r029 confirmation point used record 28's M1 `+1.595116%` and frame
`+1.465314%`, with the original M1 `-3.0%` to `+6.0%` and frame `-2.8%` to
`+5.7%` intervals. Record 29 measured M1 `+1.205002%` and frame
`+1.012276%`, misses of `-0.390114` and `-0.453038` percentage points; both
stayed inside their frozen intervals. Correctness and exact 90 MiB persistent
memory predictions held. Two admitted identical-source records now confirm the
complete wrapper boundary at the smaller `+1.012276%` registered gain, while
the host/compiler/device cause remains unresolved.

The r030 profile predicted uncompiled-parent / compiled-frontier M1
instrumented wall at `1.012x`, interval `0.90x` to `1.14x`, and unchanged M1
named-shader work plus M2 controls at `1.000x`, interval `0.90x` to `1.10x`.
It measured M1 wall `0.952298x`, a `-5.970234` percentage-point directional
miss inside the wide interval. M1 gate/up and down sampled sums were
`0.981544x` and `0.979965x`, but unchanged M2 wall was `0.972975x` and M2
native-down sampled sum was `0.911606x`. Opposite direction and larger
unchanged-control movement trigger the frozen non-distinguishing branch. The
profile leaves the confirmed source unchanged and physical causality unknown.

The r031 point forecast was M1 `+0.500000%` and frame `+0.466280%`, with M1
interval `-2.5%` to `+3.5%` and frame interval `-2.3%` to `+3.3%`. Record 31
measured M1 `-0.151891%` and frame `-0.104727%`, misses of `-0.651891` and
`-0.571007` percentage points; both stayed inside their frozen intervals.
Correctness and exact 90 MiB persistent-memory predictions held. The source
removed `5,898,240` explicit x bytes per five-layer M=1 forward, but the
complete one-barrier/2-KiB boundary had no admitted net gain. Combined with
records 19/20, this parks threadgroup input staging without attributing a
physical cause.

The r032 point forecast was M1 `+0.300000%` and frame `+0.278470%`, with M1
interval `-2.0%` to `+1.5%` and frame interval `-1.9%` to `+1.4%`. Record 32
measured M1 `-3.465036%` and frame `-3.301944%`, misses of `-3.765036` and
`-3.580414` percentage points; both fell outside their frozen intervals.
Correctness and exact 90 MiB persistent-memory predictions held. The candidate
halved source-level groups/x reads and made each row8 K slice contiguous, but
the complete boundary significantly regressed. This closes the exact source
without attributing register, spill, occupancy, layout, traffic, cache,
compiler or scheduling causes.

The r033 profile predicted row8/frontier M1 instrumented wall at `1.035x`,
interval `0.90x..1.20x`, changed gate/up normalized sampled work at `1.070x`,
interval `0.85x..1.30x`, and unchanged controls at parity with interval
`0.85x..1.15x`. It measured M1 wall `1.033309x`, a `-0.169054` percentage-
point miss, and changed-shader work `1.112385x`, a `+4.238498` point miss;
both stayed inside their wide intervals. The affected M1 signs agreed, but
unchanged M2 command union and wall moved `-10.788345%` and `-9.539667%`, and
the trusted receipt reports `bottleneck_attributed=false`. The frozen non-
distinguishing branch therefore fires. The profile parks row-width work and
does not identify registers, spills, occupancy, traffic, cache, compiler
lowering or scheduling.

The r034 point forecast was M1 `+0.600000%` and frame `+0.560059%`, with M1
interval `-2.5%..+2.5%` and frame interval `-2.3%..+2.3%`. Record 34 measured
M1 `+0.073081%` and frame `+0.144937%`, misses of `-0.526919` and `-0.415122`
percentage points, both inside their frozen intervals. Correctness and exact
90 MiB memory predictions held. The source replaced 179,200 explicit
shuffle/add stages with 35,840 collective calls across a five-layer M1
forward, but independent acceptance did not support a workload-speed effect.
The exact source is closed without an instruction, latency, register,
occupancy, traffic, or scheduling attribution.

Records 5, 8, 10, 11, 16, 17, 19, 20, 22, 23, 24, 25, 31, 32, 34, and the 26/27 source remain rejected v2 directions.
Records 6/7, 12/13, 14/15, and 28/29 establish the confirmed source lineage.
The current trusted operator frontier is the exact records-28/29 source at the
smaller `+1.012276%` incremental gain over records 14/15. Record 26's
first-leg admission did not survive confirmation.

## Clock, budget, and limitations

- Original v2 clock: start `2026-10-14T03:53:10+00:00`; source cutoff `2026-10-14T12:53:10+00:00`; hard end `2026-10-14T13:53:10+00:00`. It was not reset or extended.
- After record 34, both pre-record failures, and the r037 status audit: 4
  ordinary measurements and 2 profiles remain. All four
  ordinary slots remain reserved for confirmations; no exploratory ordinary
  slot or current first-leg nomination remains.
- Scope is only the five Qwen3-TTS Predictor MLP layers at M=1/M=2, BF16, captured inputs, MLX 0.32.3, Apple M4.
- No claim is made about attention, sampling, the Talker, codec decoding, full-TTS latency, audio quality, deployment integration, bandwidth, occupancy, registers, spills, or saturation.
- Profile intervals remain sampled diagnostic work, not critical-path or physical-traffic measurements.
- The trusted records-28/29 operator frontier is confirmed under the frozen
  judge with `+1.012276%` gain versus its immediate parent and cumulative score
  `1.1180045656233562` versus the inherited anchor. This remains an operator
  result, not an end-to-end TTS result.
- The exact trusted source is candidate source commit
  `17ebeb0a4e3e20062b01d027c172f29581fc0187` and trusted-best hash
  `944fd18d...4892`; current `solution/kernel.py` and the r028 archive match.
  A later round must run fresh preflight/status/best, require confirmations
  `[28,29]`, and use those verified bytes as its only base. Records 30-34 are
  closed and not redrawn. Exact fast-division hash `101989c2...17bb` remains
  unmeasured after two identical pre-record service failures; do not request it
  again unless trusted-service acceptance changes prospectively or an explicit
  owner/service repair resolves the blocker. Otherwise preserve the four-slot
  confirmation reserve and original deadline and record only status with the
  same blocker identity.
