# Predictor MLP M4 bounded round result

## Outcome

Three bounded experiments have been completed under the new clock. Whole-MLP shapeless compilation, preparation-time transpose-view hoisting, and exact-reduction dual-projection MSL all preserved exact BF16 behavior but failed the registered all-positive paired rule. No new operator gain was established. The trusted best remains the inherited compiled activation seam.

- Verified-best commit: `9751f2940bbf8a1ee62b267c34c7cc22dc324a59`.
- Verified-best source SHA-256: `82e36cb66bc905220ea274f11d1bdc8ebbb7fc43c19045ba67f1c8ba1a5b3040`.
- r001 candidate SHA-256: `50e20e2b214e13d31e31bf78e0072995551c1ac79cfd676bde1c1d342beb632e`; receipt SHA-256: `826d463a45cb85f42473a26bb947de96cb1310127cf34da2b75c5ed26338754f`.
- r002 candidate SHA-256: `cc54fb8c3784a7280309ddb16b9c8bc8941e96a89179887659e90ef2712fb72c`; receipt SHA-256: `83c776dd1f706a5dad5d4f0eab05ff3cf933a46e7206f2804cd8fbd4e7a17b11`.
- r003 candidate SHA-256: `563c784c49b9b930bea57829aedc3b7ebd8bfe4c9ef85229a244cc241b473d1a`; receipt SHA-256: `df4465df9072e8d2fa1bb5d8eba81ca2acb03a25d9ac4866e41fa244755a7b91`.
- Frozen clock: start `2026-10-14T02:49:29+00:00`, source cutoff `2026-10-14T11:49:29+00:00`, hard end `2026-10-14T12:49:29+00:00`.

## Attempt ledger

| trusted id | action/source | correctness | performance / diagnostic outcome | admission |
|---:|---|---|---|---|
| 1 | launch A/A, `82e36cb6…` | PASS, 12 cases | M1 `0.9973049x`, M2 `1.0068425x`, mixed pairs | Control only; no new gain. |
| 2 | cached-output negative, `ff45aab6…` | FAIL at M1/random-a/prepared, max abs `0.4375` | Not timed/ranked | Correctly rejected. |
| 3 | anchor profile, `82e36cb6…` | Not an ordinary timing gate | Valid device-bound capture; target shader rows present; bottleneck not formally attributed | Diagnostic only. |
| 4 | whole-MLP compile, `50e20e2b…` | PASS, 12 cases | M1 `0.9876695039x` (`2/7`); M2 `0.9915157764x` (`3/7`) | Rejected; `stable_gain: false`; no confirmation. |
| 5 | prepared transpose views, `cc54fb8c…` | PASS, 12 cases | M1 `1.0062629828x` (`4/7`); M2 `1.0123649898x` (`5/7`) | Rejected; mixed pairs and `stable_gain: false`; no confirmation. |
| 6 | exact dual-projection MSL, `563c784c…` | PASS, 12 cases | M1 `0.9988397941x` (`3/7`); M2 `1.0196086844x` (`4/7`) | Rejected; mixed pairs and `stable_gain: false`; no confirmation. |

The initial native launcher attempt failed before work because its non-login PATH omitted `/opt/homebrew/bin`; `evidence/LAUNCH-PATH-REPAIR.json` records a process-local PATH repair, no clock reset, and zero measurements. The resumed native Ralph clock is the original clock above.

## Bounded experiment details

### r001 whole-MLP compile

The candidate widened `mx.compile(shapeless=True)` from the explicit FP32 activation/BF16 cast/multiply seam to the whole pure MLP. It retained three native GEMVs, the exact arithmetic order, explicit dynamic inputs and weights, and the preparation contract.

| M | block ratios baseline/candidate | median | positive pairs |
|---:|---|---:|---:|
| 1 | `0.953169295, 0.987868456, 1.011877102, 0.912788506, 0.987669504, 1.000638926, 0.981894964` | `0.9876695039` | `2/7` |
| 2 | `0.991515776, 0.935465172, 0.958424189, 1.002448056, 1.123316065, 0.984720725, 1.007400253` | `0.9915157764` | `3/7` |

Full baseline and candidate microseconds are in `runs/r001-whole-mlp-compile-20261014T0300Z/RESULT.md` and trusted receipt `evidence/submission-004.json`.

### r002 prepared transpose views

The candidate kept `run` equivalent to the anchor and changed only `prepare_benchmark`: it created the three immutable stride-only weight transpose views once, then passed them to a prepared callable that recomputed all activations and outputs from the current `x` on every invocation.

| M | block ratios baseline/candidate | median | positive pairs |
|---:|---|---:|---:|
| 1 | `1.018816286, 0.982357767, 1.006262983, 1.008709298, 0.992711716, 0.968224107, 1.028416489` | `1.0062629828` | `4/7` |
| 2 | `1.037755598, 1.012364990, 1.003033033, 1.078949717, 1.018956448, 0.982969560, 0.898604582` | `1.0123649898` | `5/7` |

Full baseline and candidate microseconds are in `runs/r002-prepared-transpose-views-20261014T031508Z/RESULT.md` and trusted receipt `evidence/submission-005.json`.

### r003 exact dual-projection MSL

The candidate used one custom Metal dispatch for the separate gate and up weights. Its M=1 and M=2 paths mirrored the pinned MLX v0.32.3 native lane chunks, FP32 accumulation order, SIMD shuffle tree and BF16 cast. It left the accepted compiled activation seam and native down projection unchanged.

| M | block ratios baseline/candidate | median | positive pairs |
|---:|---|---:|---:|
| 1 | `1.013817381, 0.998839794, 1.021959513, 0.990428758, 0.988832299, 1.060556558, 0.996549873` | `0.9988397941` | `3/7` |
| 2 | `1.057296473, 1.019608684, 0.997689982, 0.973361381, 1.154386815, 0.967929643, 1.035262083` | `1.0196086844` | `4/7` |

Full baseline and candidate microseconds are in `runs/r003-dual-projection-msl-20261014T032533Z/RESULT.md` and trusted receipt `evidence/submission-006.json`.

## Mechanism conclusion

The profile mapped `497.364 ms` of sampled GEMV intervals and `5.957 ms` of the already-compiled activation seam. Command-buffer spans were larger than GPU intervals, motivating host/graph-boundary tests, but neither whole-MLP compilation nor immutable transpose-view hoisting met the paired stability rule. Both exact boundaries are rejected and must not be rerolled unchanged.

The positive r002 medians and r003 M=2 median are observations, not admission. The r003 correctness pass resolves one prior unknown: a custom kernel can reproduce both observed native reductions exactly on the registered cases. Its mixed timing rejects the implementation, not the mapping method, and provides no bandwidth or launch-limit attribution.

After three rejected directions, the causal replan changes the evidence plan rather than sweeping source. One source-bound profile of the archived r003 hash can test whether its custom path changes per-shape GPU intervals; it is not another timing draw and cannot admit performance. A further source candidate is justified only by that attribution and must materially change tiling or fusion.

## Limitations

- Results cover only the registered Predictor layer-0 MLP, M=1/2, BF16, MLX 0.32.3, Apple M4.
- Inputs are service-generated synthetic probes with fixed real layer-0 weights, not captured utterance hidden states.
- There is no full-model latency, TTS quality, or integration claim.
- Shader Timeline durations are diagnostic samples, not complete critical-path or bandwidth attribution. No counters establish a hardware ceiling.
- Each rejected source was measured once as required; none was redrawn, candidate-profiled, or confirmed.
