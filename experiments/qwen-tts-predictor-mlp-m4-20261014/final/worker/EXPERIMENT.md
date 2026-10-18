# Initial retrieval and plan

Owner preparation retrieved metal-kernelwiki `mlx-swiglu`, `mlx-execution`,
`mlx-async-evaluation` and engine-optimization-recipes `projection-weight-fusion`.
Historical M4 projection fusion includes rejected paired trials; do not presume
fewer calls means gain. BF16 custom SwiGLU can change rounding. Start from the
unchanged baseline receipt, then cheap compiled-expression reuse. Measure before
trying custom MSL. Strict BF16 gate may reject algebraic reassociation; preserve
those outcomes, do not relax the judge. Worker must read full matching records
and add prospective predictions before each submission.

M=1 and M=2 are selected production shapes. Synthetic activation distributions
provide an operator contract; no real speech regression is tested in this run.
End-to-end migration remains a separate task after confirmed operator evidence.

## Worker retrieval, 2026-10-14

Retrieved the full Metal KernelWiki topics `fusion`, `mlx-execution`, and
`mlx-swiglu`. Relevant registered evidence IDs are `mlx-compilation`,
`mlx-compile-fusion-0312`, `local-mlx-swiglu-20261007`, and
`mlx-lm-swiglu-0313`. The applicable limits are that source-level compilation
does not prove one physical dispatch, custom arithmetic can change BF16
rounding, and the retained M4 SwiGLU experiment had process rank reversals.

Retrieved EngineTailor recipes
`enginetailor:compile-fusion-of-parity-mandated-seams` at commit
`f86df62850f045e3a85b6e34f1201652a7d38054` (source sha256
`0f53024d319ffd8385d946413c0264c415b155d9444199733681656888d6c20d`)
and `enginetailor:projection-weight-fusion` at the same commit (source sha256
`9dd9e2e30a85e4dd1c1ed181a3cf13edd9309afae3894f655dacf0aa687e2f64`).
The compile recipe is historical evidence only. The projection recipe records
three losing M4 Qwen sibling-projection trials, so gate/up packing is deferred
unless current operator evidence changes its precondition. Also retrieved the
resident-BF16 topic `qwen-image-bf16-layer-m4`; its combined gate/up observations
were not isolated and its timing apparatus had later control failures.

## Experiment 1: compile the activation seam

- Base: unchanged source sha256
  `0b8c78ab60dce8a25d0f0e47199498e570aa9c5982213e416768d2dd28c56b03`;
  trusted submission 1 was admitted before this source change. Record 1 passed
  all 12 correctness cases. Its A/A median paired ratios were 1.0150996834 for
  M=1 and 0.9738699695 for M=2; neither shape had all seven positive pairs, so
  `stable_gain=false` as expected for unchanged source. This is calibration,
  not an optimization result.
- Change class: exact-order graph compilation only. Keep the gate, up, and down
  GEMM calls and shapes unchanged. Compile only gate BF16 -> FP32, explicit
  `f / (1 + exp(-f))`, FP32 -> BF16, and BF16 multiplication by up.
- State protocol: the compiled helper accepts current gate/up arrays on every
  invocation. It captures no activation or output. Both `run` and the prepared
  callable execute the current in-place-updated `x`; weights remain caller-owned.
- Prospective prediction: owner A/A evidence places typical calls around
  486 us (M=1) and 556 us (M=2), but is noisy. Removing graph/dispatch overhead
  from this short elementwise seam is forecast to save 2-20 us for M=1 and
  3-22 us for M=2: paired speedup 1.005-1.04, central estimate 1.02, with a
  credible regression outcome because the retrieved M4 rank order reversed
  across processes. Preparation/first-compile time is outside this forecast.
- Falsifier: any of the 12 direct/prepared dynamic cases is not finite and
  bit-exact, any input/weight changes, old-output lifetime fails, or either
  shape does not have all seven baseline/candidate ratios above 1. A single
  favorable sample is not support. If stable once, repeat the identical hash;
  if flat/negative, restore or select a structurally different bounded trial.
- Alternatives: gate/up row concatenation could remove one GEMM but has direct
  negative M4 transfer evidence and may change BF16 accumulation; custom MSL
  lacks attributable profiling and is higher-cost. Both are deferred for this
  first request.
- Candidate source sha256, frozen before submission:
  `82e36cb66bc905220ea274f11d1bdc8ebbb7fc43c19045ba67f1c8ba1a5b3040`.

### Experiment 1 first service outcome

Trusted record 2 passed all 12 direct/prepared correctness cases, including
dynamic in-place inputs, immutability, finiteness and output lifetime. M=1 had
baseline/candidate microseconds
`501.971875/450.020825`, `474.3645875/469.2000125`,
`450.260925/432.059375`, `466.2578/435.7182375`,
`481.0265625/425.443225`, `473.1364625/432.0510375`, and
`483.0323/427.7260375`; median speedup was 1.0950939158 and all seven pairs
were positive. M=2 had `445.9130125/417.1421875`,
`464.2036375/432.399475`, `451.57655/410.1703125`,
`471.4677/417.6401125`, `577.5651/542.7895875`,
`491.041675/420.0234375`, and `471.7765625/424.226575`; median speedup was
1.1009488894 and all seven pairs were positive. This is one stable service
sample only; `confirmed_operator_gain=false` until an independent identical-hash
submission passes the same rule.

### Identical-hash confirmation prediction

Submit the unchanged `82e36cb...b3040` source. Based on record 2, forecast
median paired speedup 1.04-1.14 for each shape, centrally about 1.10, and require
all seven ratios above 1 for both shapes. Any correctness failure, any
non-positive pair, or a missing response rejects confirmation; check durable
status before any retry. No source work or preparation behavior changes for
this confirmation.

### Experiment 1 confirmation outcome

Trusted record 3 evaluated the identical
`82e36cb66bc905220ea274f11d1bdc8ebbb7fc43c19045ba67f1c8ba1a5b3040`
source with fresh seed `5091889748911287416`. It passed all 12 correctness
cases. M=1 median speedup was 1.0683993546 with seven of seven positive pairs;
M=2 was 1.0880526176 with seven of seven positive pairs. The durable ledger
sets `stable_gain=true` and `confirmed_operator_gain=true`. This confirms only
the fixed operator contract; it does not establish physical dispatch count,
memory cost, end-to-end TTS speed, or speech quality.

The first result exceeded the prospective 1.005-1.04 range, while the
independent confirmation landed inside its prospectively recorded 1.04-1.14
range. The mechanism is supported at the service's steady-state callable wall
boundary. It remains unattributed at the Metal-dispatch/counter level because
the service exposes no profiling action and direct Metal work is forbidden.
