<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->

# Gated recurrence and GDN preparation

[Library index](../README.md)

| Implementation | Model | Backend | Reuse |
|---|---|---|---|
| [d3-gdn-fused-operand-preparation](#d3-gdn-fused-operand-preparation) | d3lite | mlx, msl | direct |
| [d3-gdn-recurrence](#d3-gdn-recurrence) | d3lite | mlx, msl | direct |
| [clef-packed-lookahead-eight-lane-gdn](#clef-packed-lookahead-eight-lane-gdn) | clef_flash | mlx, msl | adapt |
| [clef-prefill-gdn-conv-and-gated-norm](#clef-prefill-gdn-conv-and-gated-norm) | clef_flash | mlx, msl | adapt |
| [d3-gdn-normalization-and-gated-output-boundaries](#d3-gdn-normalization-and-gated-output-boundaries) | d3lite | mlx | adapt |
| [d3-vendored-gdn-stock-reference](#d3-vendored-gdn-stock-reference) | d3lite | mlx, msl | adapt |

## d3-gdn-fused-operand-preparation

d3 gdn fused operand preparation

Family: `d3lite`. Backend: mlx, msl. Reuse: `direct`.

Contract: BF16 contiguous q/k/v projection order, weight[C,4,1], C=2HkDk+HvDv, Dk/Dv multiple32. Conv, SiLU, split and l2norm in FP32; q carries extra Dk^-0.5 scaling.

- `enginetailor/models/d3lite/kernels.py`: `fused_prep`

- `enginetailor/models/d3lite/native/gdn_fused_prep.metal`: complete source

Context and evidence: Removes intermediate BF16 roundings relative to separate nodes. Source-reported bundle result does not establish bit-exactness or a separate gain for this fused primitive.

Inspect metadata with `python -m orchestrate.metal_library show d3-gdn-fused-operand-preparation`.

Evidence owners: `enginetailor/models/d3lite/README.md`, `EXPERIENCE.md`, `orchestrate/gate_registry.py`, `enginetailor/models/d3lite/gate_final.py`.

## d3-gdn-recurrence

d3 gdn recurrence

Family: `d3lite`. Backend: mlx, msl. Reuse: `direct`.

Contract: B1 BF16 q/k/v/beta, FP32 decay and caller-owned state. Dk multiple32; Dv multiple16 for four_values or32 for eight_lanes; Hv multipleHk. Returns BF16 output and FP32 final state.

- `enginetailor/models/d3lite/kernels.py`: `gated_delta`

- `enginetailor/models/d3lite/native/gated_delta_four_values.metal`: complete source

- `enginetailor/models/d3lite/native/gated_delta_eight_lanes.metal`: complete source

Context and evidence: Two actual implementations of the same recurrence with different SIMD/value-row mapping. Existing source-reported promoted bundle selects eight_lanes; no isolated or new-target gain is inferred.

Inspect metadata with `python -m orchestrate.metal_library show d3-gdn-recurrence`.

Evidence owners: `enginetailor/models/d3lite/README.md`, `EXPERIENCE.md`, `orchestrate/gate_registry.py`, `enginetailor/models/d3lite/gate_final.py`.

## clef-packed-lookahead-eight-lane-gdn

clef packed lookahead eight lane gdn

Family: `clef_flash`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Clef fixed B1,Hk16,Hv32,Dk=Dv128. BF16 q/k/v/beta, FP32 g/state. Packed uint BF16 reads, next-time-step lookahead and eight-lane reductions; returns output and final state.

- `enginetailor/models/clef_flash/a04.py`: `eight_lane_recurrence`

- `enginetailor/models/clef_flash/m4a012.py`: `eight_lane_recurrence`

Context and evidence: Distinct from d3 generic eight_lanes mapping: heads and indexing differ. Do not transfer isolated older packed-kernel STOP results onto this later bundled implementation.

Inspect metadata with `python -m orchestrate.metal_library show clef-packed-lookahead-eight-lane-gdn`.

Evidence owners: `enginetailor/models/clef_flash/README.md`, `enginetailor/models/clef_flash/a04.py`, `enginetailor/models/clef_flash/m4a012.py`, `enginetailor/models/clef_flash/protocol_contract.py`, `enginetailor/models/clef_flash/qualify.py`.

## clef-prefill-gdn-conv-and-gated-norm

clef prefill gdn conv and gated norm

Family: `clef_flash`. Backend: mlx, msl. Reuse: `adapt`.

Contract: No-cache prefill, hardcoded8192-channel conv indexing; stock GDN normalization and _compute_g_beta ordering retained; FP32 zero state and original gated norm.

- `enginetailor/models/clef_flash/a04.py`: `create_gdn_core`, `_CAUSAL_CONV_SOURCE`

- `enginetailor/models/clef_flash/m4a012.py`: `create_gdn_core`, `_CAUSAL_CONV_SOURCE`

Context and evidence: A complete GDN consumer region, not only recurrence. _compute_g_beta comes from pinned mlx-vlm and cannot be replaced solely by a similarly named formula.

Inspect metadata with `python -m orchestrate.metal_library show clef-prefill-gdn-conv-and-gated-norm`.

Evidence owners: `enginetailor/models/clef_flash/README.md`, `enginetailor/models/clef_flash/a04.py`, `enginetailor/models/clef_flash/m4a012.py`, `enginetailor/models/clef_flash/protocol_contract.py`, `enginetailor/models/clef_flash/qualify.py`.

## d3-gdn-normalization-and-gated-output-boundaries

d3 gdn normalization and gated output boundaries

Family: `d3lite`. Backend: mlx. Reuse: `adapt`.

Contract: Official l2norm uses epsilon on sum of squares. It is represented by rms_norm epsilon=1e-6/Dk with q scale Dk^-1 and k scale Dk^-0.5. Gated output uses FP32 SiLU and multiply before BF16 write.

- `enginetailor/models/d3lite/engine.py`: `Arm._gdn`, `Arm._gdn_recurrence`

Context and evidence: Replacing this by mlx-lm mean-epsilon normalization changes model probabilities. This reusable correctness boundary is part of the complete executor, not a standalone norm API.

Inspect metadata with `python -m orchestrate.metal_library show d3-gdn-normalization-and-gated-output-boundaries`.

Evidence owners: `enginetailor/models/d3lite/README.md`, `EXPERIENCE.md`, `orchestrate/gate_registry.py`, `enginetailor/models/d3lite/gate_final.py`.

## d3-vendored-gdn-stock-reference

d3 vendored gdn stock reference

Family: `d3lite`. Backend: mlx, msl. Reuse: `adapt`.

Contract: mlx-lm0.31.3 body retained with MIT notice. Gate/beta and mask/state semantics follow that version. GPU kernel versus ops fallback is explicit, and oracle FP32 fallback is recorded.

- `enginetailor/models/d3lite/vendor/mlx_lm_gated_delta.py`: `compute_g`, `_make_gated_delta_kernel`, `gated_delta_kernel`, `gated_delta_ops`, `gated_delta_update`

- `enginetailor/models/d3lite/engine.py`: `Arm`

Context and evidence: This is the stock/oracle comparison implementation, not a custom admitted optimization. Full Arm model semantics are d3-specific.

Inspect metadata with `python -m orchestrate.metal_library show d3-vendored-gdn-stock-reference`.

Evidence owners: `enginetailor/models/d3lite/README.md`, `EXPERIENCE.md`, `orchestrate/gate_registry.py`, `enginetailor/models/d3lite/gate_final.py`.
