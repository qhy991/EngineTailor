---
slug: flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist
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
recipe_outcomes: native-elementwise-256bit-vectorization=HELD;standalone-native-operator-c-abi-seam=HELD;native-fragment-reachability-gates-fuse=NOT_APPLICABLE;compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE;residual-add-norm-fusion=NOT_APPLICABLE
direction_id: flux-vae-full-gn-native-affine-r4-gpu3-stats-hoist
direction_outcome: BLOCKED
direction_reason_code: DEPENDENCY_UNAVAILABLE
direction_reason: Continuous direct NVML observed an unrelated container process on leased physical GPU3 after the valid pre-edit B/B and passing static candidate build, but before any A/B1/B2 timing or native candidate launch; TASK requires immediate source-clean STOP and permits only the manager to dispatch one exact contamination-only retry.
direction_evidence: RESULT.md,runs/flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist/evidence/environment-stop.json,runs/flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist/evidence/watchdog.ledger.jsonl,runs/flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist/evidence/watchdog.summary.json,runs/flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist/evidence/pre-edit-bb.json,runs/flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist/evidence/static-artifact-audit.json,runs/flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist/evidence/partial-candidate.patch
direction_reopen_trigger: The campaign manager may use TASK's single exact contamination-only retry because the GPU3 health violation occurred before the first A/B1/B2 candidate timing; preserve this task, UUID, dispatch base, hypothesis, selectors, gates, and sample counts.
summary: The candidate's ABI/SASS mechanism passed static admission, but an external container occupied leased GPU3 before the real 16-site screen, forcing a source-clean environmental STOP with candidate performance unmeasured.
---

# Outcome

`STOP / BLOCKED`. The machine contract failed before the first candidate
timing. At watchdog sample 2864, UTC `2026-08-18T16:20:44.297Z`, physical
GPU3 acquired foreign compute PID `798485`:

`/opt/kda/.venv/bin/python dataset/benchmarks/bench_dsv4_inverse_rope_fp8_wo_a.py`

Its parent was unrelated containerd instance
`1519e52bb6181e21af48a9603ef8b6ae016f118570fa777331b6a7a5f4b45160`,
not a descendant of the dispatch `flock` root. The PID remained visible for
30 consecutive 250 ms samples through sample 2893 at
`2026-08-18T16:20:51.545Z`, using 14,680,064 to 1,084,227,584 bytes of GPU
memory. TASK.md makes any foreign compute process an immediate violation. No
sample was filtered or redrawn.

No A/B1/B2 block, native candidate launch, operator-screen result, gate,
negative control, reachability census, candidate E2E pair, NCU, or Nsys capture
occurred. Candidate performance and correctness therefore remain unmeasured;
`gate: n/a` is the only honest gate result. Because the violation preceded
candidate timing, the campaign manager may dispatch the one exact
contamination-only retry authorized by TASK.

The complete candidate source diff and textual build outputs were archived,
then all runtime/test source was restored byte-for-byte to dispatch base
`1e497ab21b1f64cd4f4112d7708c5540aecccade`. The generated shared object was
removed after its pinned hash was verified; the archived source/build
provenance reconstructs it. Post-restore smoke is `SMOKE PASS`.

# Five-step decision record

## 1. Memory

Before source work, this task read the compiled contract, TASK, repository
instructions, `PHILOSOPHY.md`, all five required recipes, the full-boundary
closure/result, R2/R3 closures/results, R4 plan/objective/manager memory, native
lineage commits `24030ce79`, `a5a6fa155`, and `0f89e8bca`, and the exact
five admitted SubCUDA cases at
`5b6b45bbc896ad6862ad61c418a3fcc1ed9865e5`. The intervening CUDA-Graph
lineage was explicitly excluded.

The R3 partial patch was audited rather than trusted: its four old blobs
matched this dispatch base, its restored six-file boundary matched the archived
full-boundary result, and it had no adapter, integration, or built artifact.
The distilled ownership/rollback model and preregistered falsification order
are preserved in `evidence/DESIGN.md` and `evidence/HYPOTHESIS.md`.

## 2. Evidence

Before Torch import, `.gpu-lease`, `ANE_CAMPAIGN_GPUS`, and
`CUDA_VISIBLE_DEVICES` were all exactly `3`. Direct NVML bound physical
index 3 to B200 UUID
`sha256:502f6d020798baca312d25d2c70e6bbe6c2931232e04e212b385bfb3417547ec`; current, requested, and default
power-limit fields were each exactly `1,000,000 mW`; no compute process was
present. Synthetic admission accepted exactly masks `0`, `GpuIdle`,
`SwPowerCap`, and their union and rejected every required disallowed class
before ledger sample 1. The watchdog reached 137 consecutive clean samples
before the first Torch import and 524 before B/B.

The one fresh pre-edit OFF/OFF qualification passed:

| measure | A | B |
|---|---:|---:|
| retained alternating pairs | 12 | 12 |
| median | 16.232608 ms | 16.287760 ms |
| all-sample span | 0.611456 ms | 0.476318 ms |
| span budget | 1.000000 ms | 1.000000 ms |

The BF16 RGB outputs were finite and bit-identical, relative L2 was `0`, and
the retained raw float32 cosine estimator was `1.0000001192`, within
`1e-6` of mathematical 1. The latent SHA-256 was
`14d79453062222945d67db7dbe8473fa6bd831fa2144e0b503c3f06ad74671a4`.

The final watchdog summary contains 4,104 samples, maximum gap
`0.2528499920 s`, no Xid/ECC/recovery/poison/unavailable event, no query
error, no power drift, and no disallowed clock reason. `SwPowerCap` occurred
and was prospectively allowed. The only violations are the 30 foreign-process
samples above. Every sample and full process ancestry remain in the ledger.

## 3. Hypothesis

For C512/GN32, one aligned 32-byte activation pack is exactly one 16-channel
normalization group. The sole candidate specialized the C512 native entry so
one mean and one reciprocal standard deviation are loaded once per pack and
reused across eight BF16x2 lanes, while preserving three V256 global loads and
one V256 store. Generic native B1 remained attribution-only.

The preregistered first dynamic judge was the sum of per-site balanced
`median(Triton)-median(B2)` across all ten real H128 and six real H256
tuples, requiring at least 100 us/decode. Only a green screen could admit
semantic, reachability, gate/control, rollback, formal 12-pair E2E, and
graph-aware Systems evidence. Contamination intervened before that judge, so
the performance hypothesis is untested, not rejected.

## 4. Try

After valid B/B, the task reconstructed the archived faithful 8-warp 16-site
boundary, completed a fail-closed ABI-v2 adapter with exact six-pair admission,
implemented generic B1 and compile-time-C512 B2, and wired one static model
selector. Smoke passed. The focused CPU/meta suite reported
`123 passed, 4 deselected`; native-selected fake composition also passed.

The one authorized AOT build succeeded. Artifact SHA-256 was
`e9211d8c3fdc99c30fd729d4eef82aabd0b550170edab48d9fdedf791c29eadd`.
Its only defined dynamic symbols were the ABI query and the two C entries; its
only dependencies were libc, shared CUDA 13 runtime, libgcc_s, and libstdc++.
The loaded ABI query returned version 2.

Static B2 evidence exactly matched the mechanism:

- 38 registers; zero stack, local, shared memory, barriers, and spills;
- exactly three `LDG.E.ENL2.256` instructions;
- exactly two scalar `LDG` stats instructions;
- exactly one `STG.E.ENL2.256`;
- zero `LDL` or `STL`.

This resolved the static question, so NCU was not needed. The full source diff
is `evidence/partial-candidate.patch`, SHA-256
`2140dc9a56284b5bd240361b9274afa70c0d2b14a5634a9911301633b3c177fb`.
It is archived evidence only, not promoted source.

## 5. Judge

The static mechanism passed, but the continuously authoritative machine
contract failed before dynamic candidate work. TASK requires STOP without
continuing from a later clean window. Consequently the 16-site saving,
B1/B2 runtime identity, seam correctness, 0/13/0/29 reachability counts,
configured gate/control, rollbacks, and formal E2E win bar cannot be evaluated.
The candidate is neither a win nor a performance reject.

The exact next legal action is the manager-owned contamination-only retry.
This worker did not self-retry.

# SubCUDA consultation

Exact SubCUDA `origin/main`
`5b6b45bbc896ad6862ad61c418a3fcc1ed9865e5` was consulted and all five
selected cases replayed successfully:

- accepted TP1 fused add-RMSNorm supplied the strict BF16 seam, aligned V256,
  C-ABI, SASS, resource, and E2E-boundary pattern;
- rejected R24 fixed the rule that isolated operator evidence only earns an
  E2E trial;
- R93 vector I/O established that wide transactions reduce LSU instructions,
  not bytes;
- R95's CUDA counterfactual selected the honest
  `PTX/SASS-directed CUDA` classification rather than Direct PTX;
- FlashInfer SiLU r32 showed an occupancy cliff only at a non-transferable
  1024-thread shape and did not justify a register cap here.

# Recipe outcomes

- `native-elementwise-256bit-vectorization=HELD`: the exact built B2 contains
  three aligned 256-bit loads and one aligned 256-bit store with no
  scalarization or local-memory traffic.
- `standalone-native-operator-c-abi-seam=HELD`: the torch-free artifact passed
  manifest hash, ABI-v2, exact symbol, dependency, architecture, and
  fail-closed adapter contract checks. Dynamic caller-stream launch remains
  untested because of the environmental STOP.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: no native launch
  began, so the required 0/13/0/29 census could not legally run.
- `compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE`: the boundary and
  fake/meta schedule were reconstructed, but no GPU seam correctness result
  was drawn.
- `residual-add-norm-fusion=NOT_APPLICABLE`: the six rounded residual seams
  were present in the archived candidate but not dynamically judged.

No recipe draft is warranted: the new terminal observation is external lease
contamination, not a reusable kernel result.

# Key evidence hashes

- design / hypothesis:
  `9e8c9ba38f7b613b843da26fd87cd00efa649cae8317f4e8b9da1f77f7b78cbb` /
  `9cb5e75af9ca6fc44d607a3ab51d04e4c56abf113423818c095da40c216470e0`
- preflight / synthetic mask proof:
  `3a1aafbb7b83da8c1a5c75a6f55f204ce854f16193d5d4394d6e202ff3c83832` /
  `6ee6e96a3b9c0a28677ea0a1a192d601c9563678a0101f44a2594b276338b4cd`
- pre-edit B/B:
  `27e7529826e8b37494af1e1317741a0e4b14879a88a614fdfaddac80878f66c2`
- watchdog ledger / summary:
  `1f3dd278ab8aa22f9dbe298a368b43439c7b118bb0089d461fd4fafc4c7dff3e` /
  `5275f597439fcff9f2b095527d7f3b5cb838c81b471f0a706267447fab36d22f`
- static artifact audit / raw SASS:
  `6df581ca38a08b0ae424f947c30b45eebdebd44c38ab89a17dcdfa503c000da3` /
  `2f6ab3540adf1a44acf8f3e4ea64daf7ef34cd94664c96722fac7fc5b1b21ec3`
- compact STOP receipt:
  `e6f463baa4427927c14c3594411b406a76b10be4a7d11498e3e4beab9182ce44`
- partial candidate patch:
  `2140dc9a56284b5bd240361b9274afa70c0d2b14a5634a9911301633b3c177fb`

# Source and delivery boundary

- Branch:
  `task/flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist`.
- Dispatch base:
  `1e497ab21b1f64cd4f4112d7708c5540aecccade`.
- Terminal empty commit:
  `49ca3cdda66ab1d763fa09ff234090c449c4732b`.
- Tracked/staged source diff from dispatch base: empty.
- `RESULT.md` and `runs/**` remain uncommitted for supervisor archival.
- Runtime remained `$HOME/.venvs/omoe-flux-r2-runtime`; no package,
  site-package, oracle, gate, benchmark, power, clock, precision, or workload
  setting was modified.

TASK-DONE flux1-vae-b200-full-gn-native-affine-r4-gpu3-stats-hoist
