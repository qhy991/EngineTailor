---
slug: flux1-vae-b200-full-gn-native-affine-r5-gpu3-stats-hoist-retry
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
direction_id: flux-vae-full-gn-native-affine-r5-gpu3-stats-hoist
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The single retained OFF/OFF qualification had correct outputs and a clean continuous GPU3 health window, but arm A spanned 1.255809 ms against the fixed 1.000000 ms limit; the no-redraw rule therefore prohibited source reconstruction and candidate timing.
direction_evidence: RESULT.md,runs/flux1-vae-b200-full-gn-native-affine-r5-gpu3-stats-hoist-retry/evidence/pre-edit/pairs.jsonl,runs/flux1-vae-b200-full-gn-native-affine-r5-gpu3-stats-hoist-retry/evidence/pre-edit/summary.json,runs/flux1-vae-b200-full-gn-native-affine-r5-gpu3-stats-hoist-retry/evidence/evidence/watchdog.summary.json
direction_reopen_trigger: Only a new owner-authorized campaign direction after a prospectively tighter GPU timing environment could revisit the mechanism; this final retry has no redraw or further retry authority.
summary: The final retry retained a correct and health-clean 12-pair baseline, but its A-arm span exceeded the frozen noise bound, forcing a source-clean STOP before candidate work.
---

# Outcome

`STOP / BLOCKED`. The one admissible pre-edit OFF/OFF draw retained all 12
alternating AB/BA pairs, but its A arm spanned `1.2558088303 ms` against the
fixed `1.0000000000 ms` limit. B spanned `0.8438396454 ms`. TASK forbids
filtering or redrawing and makes a passing B/B a prerequisite for source
reconstruction, so no candidate source, fresh native artifact, A/B1/B2 screen,
gate, control, rollback, formal E2E A/B, NCU, or Nsys run was legal.

Tracked runtime and test source remains byte-for-byte dispatch base
`1e497ab21b1f64cd4f4112d7708c5540aecccade`. The forbidden attempt-1 shared
object was never materialized or loaded. The configured gate is honestly
`n/a`, not a pass or a candidate failure.

# Five-step decision record

## 1. Memory

Before candidate work, this retry read the compiled contract, TASK,
repository instructions, `PHILOSOPHY.md`, all five task-bound recipes, the
full-boundary result and profiler evidence, R2/R3 closure evidence, both R4
results, the prior R5 result and retained evidence, native lineage
`24030ce79`, `a5a6fa155`, and `0f89e8bca`, and all five selected SubCUDA cases
at exact authority revision
`5b6b45bbc896ad6862ad61c418a3fcc1ed9865e5`. All five offline case replays
passed. The honest planned classification is **PTX/SASS-directed CUDA**.

The measured bottleneck remains the ten C512/H128 plus six C512/H256 Triton
affine tails totaling `423.558198 us/decode`. The archived complete boundary
improved `16.6943674088 -> 15.8687038422 ms` (`0.8256635666 ms`,
`4.945761324%`), only `0.0090548038 ms` short of the five-percent bar. The sole
live kernel hypothesis therefore remained the preregistered C512 statistics
hoist; no alternate lever was introduced.

## 2. Evidence

Before Torch import, `.gpu-lease`, `ANE_CAMPAIGN_GPUS`, and
`CUDA_VISIBLE_DEVICES` were all exactly `3`. Direct NVML bound physical GPU3
to NVIDIA B200 UUID `sha256:502f6d020798baca312d25d2c70e6bbe6c2931232e04e212b385bfb3417547ec`; current,
requested, and default power limits were each exactly `1,000,000 mW`; no
compute process was present. Synthetic admission accepted only masks `0`,
`GpuIdle`, `SwPowerCap`, and their union.

The exact frozen driver was materialized read-only at SHA-256
`6b1f25be5f83a5052825c61e9896715adf8e963a724e52da7e226c2d5a3918e5`.
Its torch-free explicit-path containment, write/fsync/read, atomic-rename,
directory-fsync, and append-ledger self-test passed. Supporting-tool and patch
hashes matched TASK exactly.

The watchdog had 528 consecutive clean samples before the timing process
imported Torch. Its final summary retained 696 consecutive clean 250 ms
samples, zero violations, zero registered events, maximum gap
`0.2535338130 s`, invariant 1,000,000 mW power limits, and only prospectively
allowed `SwPowerCap`.

The frozen driver initially exited at import because a script under `runs/**`
did not inherit the repository root on `sys.path`. No model construction,
ledger, summary, or timing occurred. Setting `PYTHONPATH` to this immutable
worktree fixed only the launcher; the driver bytes and self-tested output were
unchanged. This was not a timing redraw.

The single actual qualification result was:

| measure | A | B |
|---|---:|---:|
| retained pairs | 12 | 12 |
| median | 16.035424 ms | 16.030640 ms |
| all-sample span | 1.255809 ms | 0.843840 ms |
| span budget | 1.000000 ms | 1.000000 ms |

All BF16 RGB outputs were finite and bit-identical, relative L2 was `0`, and
the raw float32 cosine estimator was `0.9999998808`, within `1e-6` of
mathematical one. The paired B-minus-A median was `-0.0006399155 ms`; it is
not a candidate performance result.

## 3. Hypothesis

For C512/GN32, one aligned V256 activation pack is exactly one 16-channel
group. The sole planned B2 CUDA entry would load one mean and one reciprocal
standard deviation once per pack and reuse them across eight BF16x2 lanes,
while retaining three V256 loads and one V256 store. Generic B1 remained
attribution only. The dynamic falsifier was at least `100 us/decode` saved
across all 16 real tuples.

## 4. Try

This retry ran only the immutable environment/retention authorities, initial
CPU smoke (`SMOKE PASS`), five SubCUDA replays, and the one retained B/B. The
noise prerequisite failed before the archived reconstruction patch could be
applied. No fresh binary or machine-code result exists for this retry, so NCU
was neither needed nor permitted.

## 5. Judge

The candidate hypothesis remains untested rather than falsified. The actual
failed authority is the A-arm all-sample span. Because this was the final
contamination-only retry and the contract explicitly prohibits redraw, the
only compliant result is source-clean `STOP / BLOCKED` with `gate: n/a`.

# Recipe outcomes

- `native-elementwise-256bit-vectorization=NOT_APPLICABLE`: no retry artifact
  existed on which to prove V256 SASS or resources.
- `standalone-native-operator-c-abi-seam=NOT_APPLICABLE`: no retry artifact
  was built or loaded through the C ABI.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: no candidate path
  existed for the required `0/13/0/29` runtime census.
- `compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE`: the faithful
  boundary was understood but not reconstructed in this retry.
- `residual-add-norm-fusion=NOT_APPLICABLE`: the six rounded residual seams
  were understood but not executed.

No new recipe is warranted: an over-span baseline is a run-specific evidence
failure, not a transferable kernel mechanism.

# Evidence hashes and delivery

- preflight / clock-mask proof:
  `1c6189842b697c3eae978d712cb8ffc83255659baadfe974fe5f9a16257495db` /
  `75ea2d8002353e851a1ff04b0e9b8ce12a537595097a6a85bb901f97b32a214b`;
- retention self-test / append ledger:
  `0e84b1dc03caba07a81adf53eb5c4da1434afb99d5e0766b03a79528a510c44a` /
  `97142c8b8d4969db38f8c8c5fe12fcbc6a63159d8b626939cd5e1c50325f4129`;
- B/B sample ledger / derived summary:
  `c35fe430d838205fba5a5786fcb1d3676697a686d466b81c0720290be005d5ab` /
  `76159816527394173e7ffde8e7711e4c339b8250f1eb73b6ba419c0561fe127e`;
- watchdog ledger / final summary:
  `5dafeabc05f8693a9a0e961c38433a3c127d5abff1014943572f4d35fd6b6d70` /
  `f0b66edfcad171d1e783502a166538a255e59c1b1369cc1e245fb8528d19ab34`;
- exact archived reconstruction patch:
  `2140dc9a56284b5bd240361b9274afa70c0d2b14a5634a9911301633b3c177fb`.

`RESULT.md` and `runs/**` remain uncommitted for supervisor archival. No
package, site-package, oracle, gate, benchmark, precision, power, workload,
selector default, or tracked runtime/test source was changed.

TASK-DONE flux1-vae-b200-full-gn-native-affine-r5-gpu3-stats-hoist-retry
