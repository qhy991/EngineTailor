# Result

## Outcome

The selected kernel compiles only the fixed-order elementwise activation seam:
gate BF16 to FP32, explicit `f / (1 + exp(-f))`, cast back to BF16, then BF16
multiplication by the up projection. The three GEMM calls and their shapes are
unchanged. The compiled helper receives the current gate and up arrays on every
call and caches neither activations nor outputs.

Exact selected source sha256:
`82e36cb66bc905220ea274f11d1bdc8ebbb7fc43c19045ba67f1c8ba1a5b3040`.

The trusted service independently evaluated that identical hash twice. Both
records passed all 12 correctness cases and had all seven paired ratios above
one for both M=1 and M=2. Record 3 therefore reports
`confirmed_operator_gain=true` under the task's acceptance rule.

## Scope and authority

- Model: Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice revision
  `0c0e3051f131929182e2c023b9537f8b1c68adfe`.
- Target: Predictor layer 0 MLP, Apple M4, MLX 0.32.3, BF16, M in {1,2}.
- Evaluator sha256:
  `e7e59de70ff567dca3d104392094dad0850b6c60f27bc4347cecd435fda8cfa4`.
- Weight bundle sha256:
  `89c903bcf9f2deb7b1bee1bd067e382d31a7a0d8785e98ede36f5358779dc76e`.
- Authority: durable records returned by `python3 scripts/submit.py`; local
  receipt copies are `evidence/submission-001.json` through `003.json`.

Every service record passed the six distributions at both shapes for direct
`run` and the prepared callable, including fresh inputs, in-place input value
replacement, destroyed prior outputs, retained-output lifetime, finiteness,
exact BF16 equality, and input/weight immutability.

## Retrieved experience and prospective predictions

Metal KernelWiki topics retrieved: `fusion`, `mlx-execution`, and `mlx-swiglu`.
Relevant evidence IDs were `mlx-compilation`, `mlx-compile-fusion-0312`,
`local-mlx-swiglu-20261007`, and `mlx-lm-swiglu-0313`.

EngineTailor records retrieved:

- `enginetailor:compile-fusion-of-parity-mandated-seams`, commit
  `f86df62850f045e3a85b6e34f1201652a7d38054`, source sha256
  `0f53024d319ffd8385d946413c0264c415b155d9444199733681656888d6c20d`.
- `enginetailor:projection-weight-fusion`, same commit, source sha256
  `9dd9e2e30a85e4dd1c1ed181a3cf13edd9309afae3894f655dacf0aa687e2f64`.
- Resident BF16 topic `qwen-image-bf16-layer-m4`.

The first candidate prediction was 1.005-1.04 paired speedup for each shape,
central estimate 1.02. The first measurement was higher: 1.09509 for M=1 and
1.10095 for M=2. Before confirmation, the recorded prediction was 1.04-1.14,
central estimate 1.10; confirmation measured 1.06840 and 1.08805.

Projection packing was not submitted. Its retrieved recipe contains three
negative M4 Qwen transfers and warns that changing GEMM N can change BF16
accumulation. Custom MSL was also deferred because no attributable profile was
available and the accepted compiled seam closed the task's requested frontier.

## Attempts and verdicts

| Record | Source sha256 | Purpose | Correctness | M=1 | M=2 | Verdict |
|---|---|---|---|---|---|---|
| 1 | `0b8c78ab...c56b03` | unchanged A/A calibration | PASS | 1.0150996834, not all positive | 0.9738699695, not all positive | no stable gain |
| 2 | `82e36cb6...b3040` | compiled seam, first measurement | PASS | 1.0950939158, 7/7 positive | 1.1009488894, 7/7 positive | stable once, unconfirmed |
| 3 | `82e36cb6...b3040` | identical-hash independent confirmation | PASS | 1.0683993546, 7/7 positive | 1.0880526176, 7/7 positive | confirmed operator gain |

No admitted request failed or timed out. Record 1 is the required unchanged
baseline and is a rejected performance result, not a failed correctness run.
No candidate was redrawn or retried after a negative result.

## Exact paired measurements

Each row is baseline microseconds / candidate microseconds for one synchronized
ABBA block of 40 calls per leg after 10 warmups.

### Record 1: unchanged A/A calibration

| Block | M=1 baseline/candidate us | M=2 baseline/candidate us |
|---:|---:|---:|
| 1 | 419.6760500 / 413.4333375 | 571.5520875 / 591.6437500 |
| 2 | 449.7448000 / 434.5770750 | 455.5692625 / 467.7927000 |
| 3 | 487.1598875 / 489.6630250 | 603.2020750 / 783.1536500 |
| 4 | 519.5140625 / 452.1979250 | 553.9692625 / 563.4531250 |
| 5 | 637.9963625 / 644.4802000 | 673.2333375 / 606.7692625 |
| 6 | 682.8572875 / 786.4052125 | 872.4593750 / 1391.0838625 |
| 7 | 605.3854125 / 594.8843750 | 510.1619750 / 512.5979250 |

Seed: `3633272707815254555`. M=1 had 4/7 positive pairs; M=2 had
1/7. This confirms substantial A/A variation and does not claim a gain.

### Record 2: compiled activation seam

| Block | M=1 baseline/candidate us | M=2 baseline/candidate us |
|---:|---:|---:|
| 1 | 501.9718750 / 450.0208250 | 445.9130125 / 417.1421875 |
| 2 | 474.3645875 / 469.2000125 | 464.2036375 / 432.3994750 |
| 3 | 450.2609250 / 432.0593750 | 451.5765500 / 410.1703125 |
| 4 | 466.2578000 / 435.7182375 | 471.4677000 / 417.6401125 |
| 5 | 481.0265625 / 425.4432250 | 577.5651000 / 542.7895875 |
| 6 | 473.1364625 / 432.0510375 | 491.0416750 / 420.0234375 |
| 7 | 483.0323000 / 427.7260375 | 471.7765625 / 424.2265750 |

Seed: `16947837128620942562`. Both shapes had 7/7 positive pairs;
`stable_gain=true`, but this first result alone did not qualify.

### Record 3: identical-source confirmation

| Block | M=1 baseline/candidate us | M=2 baseline/candidate us |
|---:|---:|---:|
| 1 | 467.1838500 / 420.7604250 | 402.7843750 / 378.4916750 |
| 2 | 507.0489500 / 429.2447875 | 409.4713500 / 385.0307250 |
| 3 | 471.4135375 / 387.2145875 | 573.7036500 / 483.7453125 |
| 4 | 452.0177125 / 441.9088625 | 647.3916750 / 590.7567750 |
| 5 | 432.8583250 / 410.7203125 | 610.0531250 / 492.1697875 |
| 6 | 412.7015625 / 397.6567625 | 574.1880250 / 527.7208250 |
| 7 | 419.1453000 / 392.3114500 | 595.5854125 / 558.7250000 |

Seed: `5091889748911287416`. Both shapes had 7/7 positive pairs;
`stable_gain=true` and `confirmed_operator_gain=true`.

## Budget and failures

Three of twelve admitted requests were used. Nine remained after record 3.
The source was fixed and confirmed before the 3-hour source cutoff. The two
final confirmation-reserve slots were never endangered. There were no service
timeouts, correctness failures, invalid submissions, or direct GPU runs.

Final workspace audit on 2026-10-14 found one non-candidate local preflight
failure. `scripts/check.sh` has no executable bit, so it was invoked with
`bash`; `tests/preflight.py` then stopped at the pinned-skill integrity check.
Two workspace skill links point into the separately maintained EngineTailor
checkout and their targets had changed after the recorded launch validation:

- `enginetailor-engine-design/SKILL.md`: manifest
  `5bcbaf7a91c78323257d2642efe739fa75e41b5242a1dc8fb3879a116f8b8a22`,
  observed
  `52dd83edf2f609da402eb0664b30b4413e94313fd8878caf1f68c8e4a6c23b5f`.
- `enginetailor-profiling/SKILL.md`: manifest
  `56dcd9cc47bc9ef373811efa5e0cc239c79688f4a572f44e34383ffb0a86e0a9`,
  observed
  `d9483b36f55fb14c719ba311e859f2478b10cbcddc9cc92524e93eb6d26b6a31`.

The task forbids editing skill links or contracts, so the mismatch was retained
rather than repaired locally. The other five pinned skill hashes matched. A
direct read-only syntax parse of `solution/kernel.py` and the TASK OPERATOR
marker passed. All three local submission receipts matched their durable-ledger
records byte-for-byte, and this audit did not alter or resubmit the candidate.

## Limitations

- This is a steady-state operator result on synthetic probes with fixed real
  layer-0 weights. It is not an end-to-end TTS result and establishes no speech
  or audio quality claim.
- Only contiguous BF16 tensors and M=1 or M=2 under the specified ABI are
  qualified. No broader shape, dtype, layout, model, MLX version, or Apple GPU
  support is implied.
- Preparation and first compilation are excluded by contract. The result says
  nothing about cold-start latency.
- No Metal trace or counters were collected. The measurements support the
  compiled-seam change at callable wall time, but do not prove a particular
  physical dispatch count, bandwidth limit, or exact causal split.
- Candidate-specific peak memory and compiled-graph residency were not exposed
  by the service and remain unknown.
- A/A timing was visibly noisy. Qualification rests on the prospectively fixed
  all-positive paired rule repeated on the identical hash, not on a single
  favorable median or an arbitrary percentage threshold.
