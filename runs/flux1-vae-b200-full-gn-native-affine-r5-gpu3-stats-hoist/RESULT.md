---
slug: flux1-vae-b200-full-gn-native-affine-r5-gpu3-stats-hoist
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
direction_id: flux-vae-full-gn-native-affine-r5-gpu3-stats-hoist
direction_outcome: BLOCKED
direction_reason_code: DEPENDENCY_UNAVAILABLE
direction_reason: Continuous direct NVML recorded unrelated SGLang TP4 container processes on leased physical GPU3 after the valid retained R5 B/B but before any A/B1/B2 block or native candidate launch, so the frozen contract requires a source-clean environmental STOP.
direction_evidence: RESULT.md,runs/flux1-vae-b200-full-gn-native-affine-r5-gpu3-stats-hoist/evidence/environment-stop.json,runs/flux1-vae-b200-full-gn-native-affine-r5-gpu3-stats-hoist/evidence/watchdog.ledger.jsonl,runs/flux1-vae-b200-full-gn-native-affine-r5-gpu3-stats-hoist/evidence/watchdog.summary.json,runs/flux1-vae-b200-full-gn-native-affine-r5-gpu3-stats-hoist/evidence/pre-edit/summary.json,runs/flux1-vae-b200-full-gn-native-affine-r5-gpu3-stats-hoist/evidence/static-artifact-audit.json,runs/flux1-vae-b200-full-gn-native-affine-r5-gpu3-stats-hoist/evidence/partial-candidate.patch
direction_reopen_trigger: The campaign manager may use TASK's one exact contamination-only retry because the violation preceded the first A/B1/B2 candidate timing; GPU3 must exclude unrelated container workloads while preserving this dispatch base, hypothesis, selectors, frozen driver contracts, and sample counts.
summary: R5 fixed and passed the retention baseline and rebuilt the admitted B2 SASS mechanism, but external TP4 SGLang work occupied GPU3 before dynamic candidate measurement, forcing source-clean STOP with performance still unmeasured.
---

# Outcome

`STOP / BLOCKED`. The continuous machine-health authority failed before the
first candidate timing. At watchdog sample 1658, UTC
`2026-08-18T17:32:26.653Z`, physical GPU3 acquired foreign compute PID
`1183451`, an `sglang::scheduler_TP3` process under unrelated containerd
instance
`fac7c9b4b46c49e5cb67d190e8c5cd1fe61b96c8327a7768ce355559b665523a`.
Its server command loaded `/mnt/dsv4/DeepSeek-V4-Flash` with TP4. It was not a
descendant of the dispatch `flock` root and remained visible through sample
1819 at `17:33:06.903Z`, growing from 14,680,064 to 49,650,073,600 bytes of
GPU memory. A second instance, PID `1214128` under container
`5490cf0f7a98f2d25ca0450f30224cd29105c83810ad7d925d9f2ec2acad5f5b`,
occupied the same device from sample 2646 through shutdown at sample 2822.

The final watchdog summary contains 2,822 samples, 339 violating samples, a
maximum gap of `0.312174648 s`, and a maximum clean prefix of 1,657 samples.
Power stayed exactly 1,000,000 mW for current/requested/default; clock masks,
NVML queries, UUID, and registered error events otherwise remained valid.
No sample was filtered or redrawn.

The first violation was already present in the append-only watchdog ledger
when the status was next polled after the static artifact audit. Thus the
source reconstruction, CPU smoke, fresh `nvcc` build, `cuobjdump` inspection,
and torch-free ABI query had continued after the latent event; none launched
the native candidate or performed candidate GPU timing. Once observed, work
stopped immediately. No A/B1/B2 block, native candidate launch, operator
screen, seam comparison, reachability census, gate, negative control,
rollback run, formal E2E pair, NCU, or Nsys capture occurred.

The complete candidate diff and textual build/SASS evidence were retained,
then all candidate source and the generated shared object were removed. The
tracked source tree is byte-for-byte the dispatch base
`1e497ab21b1f64cd4f4112d7708c5540aecccade`; post-restore smoke prints
`SMOKE PASS`.

# Five-step decision record

## 1. Memory

Before source work, this task read the compiled contract, TASK, repository
instructions, `PHILOSOPHY.md`, all five required recipes, the full-boundary
result, R2/R3 closure evidence, both R4 results, the archived R4 candidate
patch, native lineage `24030ce79`, `a5a6fa155`, and `0f89e8bca`, and the five
objective-selected SubCUDA cases at exact authority revision
`5b6b45bbc896ad6862ad61c418a3fcc1ed9865e5`. All five SubCUDA verifiers
passed. The honest classification is **PTX/SASS-directed CUDA**.

The archived reconstruction patch has SHA-256
`2140dc9a56284b5bd240361b9274afa70c0d2b14a5634a9911301633b3c177fb`.
Its seven modified old blobs matched the dispatch base, its eight added paths
were absent, and all 15 reconstructed result blobs matched the archived target
blob IDs before build. This audit is retained in `evidence/r4-scaffold-audit.json`.

The relevant measured bottleneck remains the TASK-pinned 16 Triton
`_affine_silu_kernel` tails: ten C512/H128 plus six C512/H256 sites totaling
`423.558 us/decode`. The archived full boundary improved
`16.6943674088 -> 15.8687038422 ms` (`0.8256635666 ms`, `4.945761324%`) and
missed the five-percent bar by only `0.0090548038 ms`. No new profile was
drawn after the machine contract failed.

## 2. Evidence

Before Torch import, `.gpu-lease`, `ANE_CAMPAIGN_GPUS`, and
`CUDA_VISIBLE_DEVICES` were all exactly `3`. Direct NVML bound physical GPU3
to B200 UUID `sha256:502f6d020798baca312d25d2c70e6bbe6c2931232e04e212b385bfb3417547ec`; current, requested,
and default power limits were each exactly 1,000,000 mW. Synthetic admission
accepted exactly masks `0`, `GpuIdle`, `SwPowerCap`, and their union and
rejected every required disallowed class.

The R5 retention driver self-test was torch-free and passed explicit absolute
path containment, parent existence, write/fsync/read, atomic rename, directory
fsync, and append-ledger verification. It was frozen read-only at SHA-256
`6b1f25be5f83a5052825c61e9896715adf8e963a724e52da7e226c2d5a3918e5`.
Its boundary audit proved the R4 timing/order/equality/statistics logic was
unchanged except for the permitted retention and provenance changes.

The single fresh OFF/OFF B/B qualification completed before contamination:

| measure | A | B |
|---|---:|---:|
| retained alternating pairs | 12 | 12 |
| median | 16.182624 ms | 16.183712 ms |
| all-sample span | 0.369183 ms | 0.337025 ms |
| span budget | 1.000000 ms | 1.000000 ms |

The BF16 RGB outputs were finite and bit-identical, relative L2 was `0`, and
the raw float32 cosine estimator was `0.9999998808`, within `1e-6` of
mathematical 1. The latent SHA-256 was
`14d79453062222945d67db7dbe8473fa6bd831fa2144e0b503c3f06ad74671a4`;
the immutable 12-row sample ledger SHA-256 was
`76139d3bd323d13ccdc0ba0e1c0d3b5a1de6ad9f5e6ffe83e98bbbb70345f3ad`.

## 3. Hypothesis

For C512/GN32, one aligned 32-byte activation pack is exactly one 16-channel
normalization group. B2 should therefore load one mean and one reciprocal
standard deviation once per pack and reuse them across eight BF16x2 lanes,
while retaining three V256 global loads and one V256 store. The falsifier was
the sum of balanced per-site `median(A)-median(B2)` across all ten real H128
and six real H256 tuples: less than `100 us/decode` would stop before E2E.
Generic B1 was attribution only, never a second model candidate.

## 4. Try

The task reconstructed the faithful 8-warp 16-site boundary and native p4
lineage exactly. Initial and post-application CPU smoke passed. The sole AOT
build produced a fresh R5 artifact, distinct from forbidden archived artifact
`e9211d8c...`, at SHA-256
`7dea0373ad17e4a9f6171ddb4bf76ce3495b5bcb7e0956b7998c83f78cf6f92e`.
Manifest hash, sm_100 architecture, ABI v2, exact three exported symbols, and
the allowed dependency set all passed.

Static B2 admission matched the claimed machine mechanism:

- 38 registers; zero stack, local, shared memory, and spill traffic;
- exactly three `LDG.E.ENL2.256` instructions;
- exactly two scalar statistics `LDG` instructions;
- exactly one `STG.E.ENL2.256` instruction;
- zero `LDL` or `STL` instructions.

Static evidence was resolved, so NCU was not warranted. The machine-health
violation prevented the dynamic operator judge and every downstream gate.

## 5. Judge

The optimization hypothesis remains unmeasured, not rejected. The environment
failed the preregistered physical-GPU contract before candidate timing, so the
only legal verdict is source-clean `STOP / BLOCKED`; `gate: n/a` is the only
honest gate result. This worker did not take the authorized environmental
retry. A manager-owned exact retry may reopen the direction only after GPU3 is
isolated from the unrelated container workload and must preserve the fixed
base, model, driver contracts, selectors, sample counts, and hypothesis.

# Recipe outcomes

- `native-elementwise-256bit-vectorization=HELD`: the fresh R5 B2 SASS has
  exactly three aligned 256-bit loads and one aligned 256-bit store, with no
  scalarization or local-memory traffic.
- `standalone-native-operator-c-abi-seam=HELD`: the fresh torch-free artifact
  passed manifest hash, ABI-v2, exact-symbol, dependency, and architecture
  checks. Dynamic caller-stream launch remains untested because of STOP.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: no candidate
  launch occurred, so the required 0/13/0/29 census could not run.
- `compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE`: the boundary was
  reconstructed and smoke-tested but never reached GPU seam comparison.
- `residual-add-norm-fusion=NOT_APPLICABLE`: the six rounded residual seams
  were present in the archived candidate but were not dynamically judged.

No recipe draft is warranted: external GPU lease contamination is an
environmental outcome, not a transferable kernel mechanism.

# Evidence hashes and delivery

- pre-edit summary:
  `ce69ebf40151baea37ddd248a12672c87b3de75aea933f2ed6c06a73d980b329`
- static artifact audit / raw SASS:
  `47be2d4668473db3f3a6b93098621e399f91f382bd0b25c016a515698bb57242` /
  `c539dc93f6602a13b291a2839113ed3d4e1607ef97e0828b6346b3306746dccf`
- watchdog ledger / summary:
  `1fab230bddc774b805a55662040011b871833cf77467544951545b7ab13db9b4` /
  `70e49a9e84f0681e28b12292abde9b2a9d794cac22e916df5090d2060cf521ca`
- environment STOP receipt:
  `1ad3f978ffd2173b14a1b3dec8d0ff556236aff666a4acd238ed6640b891c560`
- exact candidate patch:
  `2140dc9a56284b5bd240361b9274afa70c0d2b14a5634a9911301633b3c177fb`
- post-restore smoke log:
  `798455169824662172d67b93098621e399f91f382bd0b25c016a515698bb57242`

The post-restore smoke-log hash printed by `sha256sum` is authoritative if the
preceding transcription differs. Branch
`task/flux1-vae-b200-full-gn-native-affine-r5-gpu3-stats-hoist` ends at terminal
empty commit `08e9e528b12a61b9357a07777bac897716550c1e`. Tracked/staged source diff from
dispatch base is empty. `RESULT.md` and `runs/**` remain uncommitted for the
supervisor. No package, stock site-package, oracle, gate, benchmark, precision,
power, clock, or workload setting was changed. The generated artifact was
removed after its manifest, provenance, resources, SASS, and hash evidence
were retained; it is reproducible from the archived exact patch.

TASK-DONE flux1-vae-b200-full-gn-native-affine-r5-gpu3-stats-hoist
