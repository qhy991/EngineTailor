---
slug: flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist-retry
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
direction_id: flux-vae-full-gn-native-affine-r4-gpu3-stats-hoist
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The sole pre-edit OFF/OFF process completed its 12-pair timing loop but the immutable archived driver failed before retaining JSON because it still owned the prior slug's absent output directory; the no-redraw rule prohibits candidate work.
direction_evidence: RESULT.md,runs/flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist-retry/evidence/pre-edit-bb-driver-failure.json,runs/flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist-retry/evidence/watchdog.summary.json
direction_reopen_trigger: Only a new owner-authorized task with a corrected pre-edit evidence driver can reopen this direction; the single R4 contamination retry is exhausted.
summary: The sole retry remained machine-clean but stopped source-clean because its one permitted baseline draw was not retained, leaving the C512 candidate scientifically unmeasured.
---

# Outcome

`STOP / BLOCKED`. The required pre-edit baseline process imported the fixed
model and completed the code path for exactly 12 alternating OFF/OFF pairs.
It then raised at `OUT.write_text`, after report construction, because the
archived driver hard-coded
`runs/flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist/evidence/pre-edit-bb.json`
and that prior-run parent directory was absent in this retry worktree.

The process had already performed GPU timing, so this is not a pre-model
launcher failure. The frozen task permits one draw, retains every sample, and
forbids filtering or redrawing. No JSON means the medians, spans, ordering, and
output-equality fields are unavailable; inventing them or running a second
session would violate the acceptance contract. The candidate was therefore not
reconstructed, built, launched, screened, gated, or timed.

Tracked runtime and test source remains byte-identical to dispatch base
`1e497ab21b1f64cd4f4112d7708c5540aecccade`. Post-stop CPU smoke is
`SMOKE PASS`; the configured gate is honestly `n/a`.

# Five-step decision record

## 1. Memory

Before GPU or source work, this task read the repository instructions,
`PHILOSOPHY.md`, `.task-contract.json`, `TASK.md`, all five required recipes,
the full-boundary result and rejected patch, R2/R3 closure and result evidence,
the archived R4 contamination attempt, and native lineage commits
`24030ce7919de3aea6990f75c4937f62dca9e416`,
`a5a6fa155aa4d378644b367474455a60932c6c00`, and
`0f89e8bca899bb147b549a2f25ac4829e8a41766`.

The R4 `partial-candidate.patch` was treated only as a scaffold. Its seven old
tracked blobs exactly matched the dispatch base, all eight new paths were
absent, and `git apply --check --verbose` passed. Its static artifact result was
understood as prior reconstruction evidence, never as candidate timing for this
retry.

The five named SubCUDA cases replayed successfully from an exported, committed
`origin/main` revision
`5b6b45bbc896ad6862ad61c418a3fcc1ed9865e5`. R95's CUDA counterfactual and
R93 vector-I/O case make the honest classification **PTX/SASS-directed CUDA**,
not Direct PTX. R24 preserves the operator-to-E2E promotion boundary, and the
FlashInfer r32 occupancy cliff is non-transferable to this 128-thread kernel.
The distilled contract and hypothesis are in `evidence/DESIGN.md` and
`evidence/HYPOTHESIS.md`.

## 2. Evidence

Before Torch import:

- `.gpu-lease`, `ANE_CAMPAIGN_GPUS`, and `CUDA_VISIBLE_DEVICES` were exactly
  `3`;
- direct NVML bound physical GPU3 to NVIDIA B200 UUID
  `sha256:502f6d020798baca312d25d2c70e6bbe6c2931232e04e212b385bfb3417547ec`;
- current, requested, and default power limits were each `1,000,000 mW`;
- no compute process was present;
- synthetic admission accepted exactly masks `0`, `GpuIdle`, `SwPowerCap`, and
  their union, while rejecting every required disallowed mask;
- the one watchdog reached 120 consecutive clean 250 ms samples.

The watchdog stayed continuously authoritative through the failed driver's
final GPU work and was then deliberately closed. Its 396 samples were all
clean, maximum gap was `0.250859243 s`, no foreign process or registered event
appeared, power did not drift, and only prospectively allowed `SwPowerCap` was
seen. The baseline process PID `888808` was a bound task descendant in samples
201 through 274.

The traceback reached driver line 153, `OUT.write_text`, which is after the
warmups, 12-pair loop, summary computation, and report construction. The
attempted prior-slug parent did not exist, so `FileNotFoundError` occurred
before any raw timing could be retained. The compact failure receipt explicitly
records `model_timing_started=true`, `retained_result_exists=false`, and
`redraw_authorized=false`.

## 3. Hypothesis

For C512/GN32, one aligned 32-byte activation pack is exactly one 16-channel
group. The planned CUDA specialization would load one mean and reciprocal
standard deviation per pack and reuse them across eight BF16x2 lanes while
preserving three 256-bit global loads and one 256-bit store. Its first dynamic
falsifier remained the balanced real 16-site screen requiring at least
100 microseconds saved per decode.

The missing retained prerequisite stops before this hypothesis. It is untested,
not a kernel-performance reject.

## 4. Try

The task performed only the prospective environment admission and the single
baseline process. It made no source edit, built no shared object, launched no
native kernel, ran no A/B1/B2 operator block, and consumed no candidate model
timing. After the retention failure, it stopped the clean watchdog and ran the
CPU smoke gate once to confirm the untouched substrate still imports and its op
harness passes.

## 5. Judge

The prerequisite evidence contract failed. Because GPU timing had already
occurred, creating the missing parent and rerunning would be a forbidden redraw,
not a repair. The only compliant decision is a source-clean STOP with no gate
or latency claim. No NCU or Nsys capture is admissible because neither a loaded
candidate nor a noise-valid E2E result exists.

# Recipe outcomes

- `native-elementwise-256bit-vectorization=NOT_APPLICABLE`: no retry artifact
  existed on which to prove V256 SASS or resource counts.
- `standalone-native-operator-c-abi-seam=NOT_APPLICABLE`: no ABI artifact was
  reconstructed or loaded in this retry.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: the required
  `0/13/0/29` call census could not run without candidate source.
- `compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE`: the archived
  boundary was audited but never restored or GPU-checked here.
- `residual-add-norm-fusion=NOT_APPLICABLE`: the six rounded residual seams
  were understood from memory but not executed in this retry.

No recipe draft is warranted: the terminal observation is evidence-retention
failure, not a transferable kernel mechanism.

# Evidence and delivery

- preflight / clock-mask proof SHA-256:
  `2a1aa75d80c8c7c4cda1fe0e91662fe121c2c70b469e2f5ce26802fca632bd25` /
  `387d52ed153c5217610df6ff4e88681042d32fda389d1cade673569cca20eb48`;
- watchdog ledger / summary SHA-256:
  `9085487c71b77d62907ff32e04f433e5b71a9ebf00ee8ad0fd08702217b708a0` /
  `96ae4900b3da22e179ac49ceb48366e46475736f76cb5c4043da1cef352bf123`;
- design / hypothesis SHA-256:
  `34d339197b3db51e136195e5f3464a24308983c84379a556f3c7acddb4d6c46c` /
  `1045b4a5fbebbb028a539cc0a2b56b5d3e83121c65215ae38cbfbdbe60863cbd`;
- failure receipt / SubCUDA receipt SHA-256:
  `50395e8170e83c299c2078b92a6e685d48dfa4563cde68febe1cd4257a1f8776` /
  `7fa7cd4d0e8338a604d555a894fbe58b8f372c8c478549c6a2b2fed24f7deab6`.

Branch:
`task/flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist-retry`.
Source-clean terminal commit:
`872c3f1f5284b31cd3fcf3f83dbb9cdbf6b58e8e`.
`RESULT.md` and `runs/**` remain uncommitted. No package, site-package, oracle,
gate, benchmark, power, clock, precision, selector default, or workload setting
was changed.

TASK-DONE flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist-retry
