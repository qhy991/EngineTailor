---
slug: flux1-vae-b200-full-gn-native-affine-r3-stats-hoist
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: native-elementwise-256bit-vectorization=NOT_APPLICABLE;standalone-native-operator-c-abi-seam=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE;compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE;residual-add-norm-fusion=NOT_APPLICABLE
direction_id: flux-vae-full-gn-native-affine-r3-stats-hoist
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Continuous NVML observed an unrelated container process on leased physical GPU2 after the valid pre-edit B/B and before any candidate GPU measurement; the prospective R3 contract requires immediate STOP and forbids an environmental retry.
direction_evidence: RESULT.md,runs/flux1-vae-b200-full-gn-native-affine-r3-stats-hoist/evidence/environment-stop.json,runs/flux1-vae-b200-full-gn-native-affine-r3-stats-hoist/evidence/watchdog.ledger.jsonl,runs/flux1-vae-b200-full-gn-native-affine-r3-stats-hoist/evidence/watchdog.summary.json,runs/flux1-vae-b200-full-gn-native-affine-r3-stats-hoist/evidence/pre-edit-bb.json
direction_reopen_trigger: A new owner-dispatched task after the GPU2 lease also excludes container workloads that bypass /tmp/ane-b200-gpu-2.lock; R3 itself has no retry authority.
summary: A valid 12-pair OFF/OFF qualification was followed by a forbidden foreign GPU2 process, forcing a source-clean STOP before the C512 operator screen.
---

# Outcome

`STOP / BLOCKED`. The prospective machine contract failed while the continuous
watchdog was still required to be authoritative. At sample 2381, UTC
`2026-08-18T15:24:35.068Z`, physical GPU2 acquired foreign compute PID
`557135`:

`/opt/kda/.venv/bin/python -u dataset/benchmarks/bench_dsv4_inverse_rope_fp8_wo_a.py`

The PID was owned by an unrelated containerd process, not by the dispatch
`flock` ancestry. It remained visible for 29 consecutive 250 ms samples,
through sample 2409 at `15:24:42.068Z`, using 792,723,456 to 1,084,227,584
bytes of GPU memory. TASK.md declares any foreign compute PID an immediate
terminal STOP and explicitly gives R3 no environmental retry. No timing sample
was filtered or redrawn.

The partial source reconstruction was archived, then all candidate runtime and
test source was restored. Tracked source is byte-for-byte the dispatch base
`1e497ab21b1f64cd4f4112d7708c5540aecccade`; no native artifact, selector, or
default remains. Post-restore `python -m omoe.smoke` is `SMOKE PASS`.

# Five-step decision record

## 1. Memory

Before GPU or source work, this task read the repository instructions,
`PHILOSOPHY.md`, `.task-contract.json`, all five required recipes, the Phase-0,
full-boundary, R1, both R2, and R2 frontier-closure records, the complete
archived stronger boundary patch, and native lineage commits `24030ce79`,
`a5a6fa155`, and `0f89e8bca` without importing the intervening CUDA-Graph
experiment.

The archived boundary patch SHA-256 is
`18d831c60addd5b3e3f2f1a4d4908e0c23a27cf357bd3d3336b0660773c7fd54`.
Its old blobs matched the dispatch base, and the temporary reconstruction's six
result blobs matched the archived targets exactly. The distilled ownership,
dataflow, rollback, and acceptance model is in `evidence/DESIGN.md`; the
pre-registered mechanism and falsification order are in
`evidence/HYPOTHESIS.md`.

## 2. Evidence

The dispatch shell was a descendant of
`flock /tmp/ane-b200-gpu-2.lock bash -l`; `.gpu-lease` and
`CUDA_VISIBLE_DEVICES` both selected only physical GPU2. The direct-NVML
watchdog started before the B/B process imported Torch. It bound the exact B200
UUID, registered Xid/error events, sampled compute ancestry and clock reasons,
and read current/requested/default power limits through direct NVML field IDs.

The one permitted pre-edit OFF/OFF qualification passed:

| measure | A | B |
|---|---:|---:|
| retained alternating pairs | 12 | 12 |
| median | 16.464047 ms | 16.508881 ms |
| all-sample span | 0.713375 ms | 0.580928 ms |
| span budget | 1.000000 ms | 1.000000 ms |

The two RGB outputs were BF16, finite, bit-equal, relative L2 `0`, and cosine
`0.9999999404` (the float32 reduction representation of identical BF16 data).
The latent SHA-256 was
`14d79453062222945d67db7dbe8473fa6bd831fa2144e0b503c3f06ad74671a4`.
All samples and AB/BA order are retained in `pre-edit-bb.json`.

Across the complete watchdog lifetime there were 3,125 samples over 781.36
seconds, maximum gap `0.383754 s`, two allowed `SwPowerCap` samples, no Xid or
other registered event, no NVML query error, no disallowed clock reason, and
one invariant power-limit tuple: current/requested/default each
`1,000,000 mW`. The only violations were the 29 foreign-process samples. The
full ancestry and every sample are retained in the ledger and summarized in
`environment-stop.json`.

## 3. Hypothesis

For C512/GN32, one aligned 32-byte activation pack is exactly one 16-channel
normalization group. The sole planned candidate was a compile-time C512 entry
that would load one mean and one reciprocal standard deviation per pack and
reuse them across eight BF16x2 lanes, retaining three V256 global loads and one
V256 store. Generic native C128/C256/C512 existed only as B1 attribution.

The pre-registered first judge was the real 16-site operator projection:
`10*(A_H128-B2_H128)+6*(A_H256-B2_H256) >= 100 us/decode`, followed only if
green by SASS/resource, semantic, reachability, rollback, gate, and 12-pair E2E
evidence. The foreign-process rule intervened before this hypothesis could be
measured, so it remains untested rather than falsified.

## 4. Try

After the valid B/B, the task reconstructed the archived 8-warp 16-site
boundary exactly and began a torch-free ABI-v2 CUDA source with separate
generic and C512 symbols. CPU/meta verification of the exact boundary reached
42 passed tests with two GPU tests deselected, and smoke passed. Before the
native adapter, shared object, model integration, SASS admission, or operator
screen existed, the watchdog recorded the foreign process.

All interrupted candidate text is preserved in
`evidence/partial-candidate.patch`, SHA-256
`67c081abf5c8d8ffbe1e72dfb4a1ce264112e51c32b20648754fd77454ecf4f7`.
It is evidence only, not runnable or promoted source. No candidate GPU
measurement began and `operator-screen.json` does not exist.

## 5. Judge

The machine contract, not the optimization hypothesis, failed. The required
action is immediate STOP without a redraw. Consequently the task did not build
or load a candidate binary, run the A/B1/B2 screen, use NCU or Nsys, run the
faithful gate or negative control, perform the 0/13/0/29 reachability census,
or draw a formal candidate E2E pair. `gate: n/a` is therefore the only honest
gate result. The configured acceptance bar cannot be evaluated.

# SubCUDA consultation

Committed SubCUDA `origin/main`
`5b6b45bbc896ad6862ad61c418a3fcc1ed9865e5` was consulted and each selected
case replayed successfully before implementation:

- accepted `omoe-qwen35-tp1-fused-add-rmsnorm` supplied the strict boundary,
  explicit BF16 seam, V256, C-ABI, SASS, and resource-proof pattern;
- rejected `omoe-qwen35-tp2-r24-gdn-gated-rmsnorm-reject` fixed the promotion
  rule that an isolated operator win only earns E2E measurement;
- `omoe-qwen35-tp2-r93-gdn-vector-io` and
  `omoe-qwen35-tp2-r95-gdn-cuda-counterfactual` selected the honest
  `PTX/SASS-directed CUDA` classification and excluded a Direct-PTX claim;
- `flashinfer-silu-r32-sm100` was non-transferable occupancy evidence, so it
  did not justify a register cap for this 128-thread kernel.

The environmental STOP occurred before any case became an executed FLUX
mechanism.

# Recipe outcomes

- `native-elementwise-256bit-vectorization=NOT_APPLICABLE`: the CUDA draft was
  stopped before a binary or exact SASS width/stats-load proof existed.
- `standalone-native-operator-c-abi-seam=NOT_APPLICABLE`: no artifact was
  built or admitted through SHA/ABI/symbol/dependency/current-stream checks.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: the required
  0/13/0/29 runtime census could not legally run.
- `compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE`: the archived
  boundary was reconstructed and CPU-checked, but the candidate schedule never
  reached a GPU correctness or performance observation in this task.
- `residual-add-norm-fusion=NOT_APPLICABLE`: the six rounded seams were
  reconstructed but not executed before the stop.

No recipe draft is warranted: the new observation is a lease-enforcement
failure, not a transferable kernel mechanism.

# Evidence hashes

- `DESIGN.md`: `aaf45f72328de3e0bafc5539e4630eb6af41a622f715f7abd0baaf4ed3c00134`
- `HYPOTHESIS.md`: `72c32c0526b4bdc67847292bf4d7e477d3a752851c5bf5b146eeae7654901d82`
- B/B driver / result: `4f2f72639dabd7040aaf4e821b60bf8e340cb33f82027cfe66937ff77de88e85` /
  `429ef23185bc126252f10b6937ef1f0e0cc4636b6ca59a3b67f92fe96e4bb7a3`
- watchdog source / ledger / summary:
  `7eeb65d50a13f213ddf7c4a240c8ad2a4084d7a2fbfecda04ad74077c9fc1d17` /
  `9b2720535c2efe5c2615ad9903e84b15d8276b4c9682492ac3182b2ad6078649` /
  `629968703a5ade5af1a904e6e6b821195769a7b404f82bf56472e84761e8b9da`
- compact STOP receipt:
  `c702658c36708a209e8cf8d7b19c08bda0402015c20966caf24dd01fe37e1f4e`
- partial candidate patch:
  `67c081abf5c8d8ffbe1e72dfb4a1ce264112e51c32b20648754fd77454ecf4f7`
- post-restore smoke log:
  `798455169824662172d67a7c1f06e63c223f77d10a6150d52367d3e9dd0ea68e`

# Source and delivery boundary

- Branch: `task/flux1-vae-b200-full-gn-native-affine-r3-stats-hoist`.
- Dispatch base and restored HEAD:
  `1e497ab21b1f64cd4f4112d7708c5540aecccade`.
- Tracked and staged diffs from dispatch base: empty.
- `RESULT.md` and `runs/**` remain untracked for supervisor archival.
- Runtime remained `$HOME/.venvs/omoe-flux-r2-runtime`; no package,
  site-package, oracle, gate, benchmark, power, clock, precision, or workload
  setting was modified.

TASK-DONE flux1-vae-b200-full-gn-native-affine-r3-stats-hoist
