---
slug: flux1-vae-b200-full-gn-native-affine-r2-stats-hoist-retry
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
direction_id: flux-vae-full-gn-native-affine-r2-stats-hoist
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The sole authorized environmental retry stopped during its first retained pre-edit arm when the continuous GPU2 watchdog again observed software power-cap clock throttling, so the fixed contract prohibited a timing redraw or candidate source work.
direction_evidence: RESULT.md,runs/flux1-vae-b200-full-gn-native-affine-r2-stats-hoist-retry/evidence/bb-watchdog-ledger.jsonl,runs/flux1-vae-b200-full-gn-native-affine-r2-stats-hoist-retry/evidence/bb-watchdog-summary.json
direction_reopen_trigger: Explicit owner authorization after the GPU2 software power-cap condition is resolved or the frozen watchdog policy is prospectively revised; this task exhausted its one environmental retry and cannot self-retry.
summary: GPU2 again entered SwPowerCap during the sole authorized pre-edit retry, requiring a source-clean STOP before the optimization hypothesis could be tested.
---

# Outcome

`STOP / BLOCKED`. The sole objective-authorized environmental retry failed its
mandatory pre-edit health prerequisite. During the first retained OFF/OFF arm,
the continuous NVML watchdog recorded clock-event mask `0x4`, identified by the
installed NVML API as `nvmlClocksEventReasonSwPowerCap`. TASK.md explicitly
makes every non-idle throttle event an immediate source-clean STOP and forbids
filtering or redrawing the window.

The driver halted before retaining an arm or completing a B/B pair. There is
therefore no admissible pre-edit metric, operator screen, candidate E2E metric,
or before/after result. No runtime source, test, recipe, native artifact,
package, site-package, oracle, gate, harness, benchmark, selector default,
precision, or workload was changed. The tracked source tree remains identical
to dispatch base `1e497ab21b1f64cd4f4112d7708c5540aecccade`.

# Five-step decision record

## 1. Memory

Before GPU work, the task consulted the required authorities:

- repository instructions, `PHILOSOPHY.md`, `.task-contract.json`, and this
  task's exact retry authority;
- all five task-bound recipes;
- the Phase-0 baseline, faithful 16-site boundary, R1 native-affine, and first
  R2 environmental-STOP evidence needed to reconstruct the current state;
- the complete archived stronger 8-warp boundary patch, SHA-256
  `18d831c60addd5b3e3f2f1a4d4908e0c23a27cf357bd3d3336b0660773c7fd54`;
- native lineage commits `24030ce7919de3aea6990f75c4937f62dca9e416`,
  `a5a6fa155aa4d378644b367474455a60932c6c00`, and
  `0f89e8bca899bb147b549a2f25ac4829e8a41766`, without importing the
  forbidden CUDA-Graph ancestry into the planned reconstruction;
- committed SubCUDA `origin/main`
  `5b6b45bbc896ad6862ad61c418a3fcc1ed9865e5`, excluding its dirty checkout.

The distilled outcome, invariants, SSOT owners, dataflow, failure semantics,
rollback rules, and smallest vertical slice are recorded in
`runs/flux1-vae-b200-full-gn-native-affine-r2-stats-hoist-retry/evidence/DESIGN.md`.

## 2. Evidence

The worker remained under the dispatch-owned
`flock /tmp/ane-b200-gpu-2.lock bash -l`; both `.gpu-lease` and
`CUDA_VISIBLE_DEVICES` selected only physical GPU2. The immutable direct-NVML
watchdog was ready before the benchmark process imported Torch. It sampled
process ownership, clock reasons, Xid/error events, identity, and health every
250 ms, and the benchmark polled its status after every warmup and timed arm.

The actual attempt produced 94 samples over `23.264729435 s`, with a maximum
sample gap of `0.250133285 s`, within the one-second bound. It observed exactly
one disallowed sample:

- sample `84`, UTC `2026-08-18T14:40:18.009Z`;
- physical GPU `2`, UUID
  `sha256:6069c548e731b045ba01a5dfdc3e2ce94e2093aa679861ff24f9cfe0afd575eb`, NVIDIA B200;
- only task-descendant compute PID `321668`; no foreign compute PID;
- clock-event mask `4` (`SwPowerCap`), disallowed mask `4`;
- utilization `97%`, power `572056 mW`, temperature `53 C`;
- SM/memory clocks `1875 / 3996 MHz`;
- no Xid/error event and no NVML/query error.

The first retained timing call executed, then the mandatory post-arm watchdog
check raised before the driver appended the value. Thus no arm was retained,
no pair completed, and `pre-edit-bb.json` was correctly not written.

Two shell-launch validation failures preceded the actual attempt: one resolved
the archived watchdog's nested evidence path, and one removed an unsupported
`--gpu` CLI argument after reading the immutable monitor's declared interface.
In both cases the watchdog never reached readiness and the benchmark process
never launched, so neither was a Torch/model load, health window, timing
attempt, or sample redraw. No output from either preflight was reused.

## 3. Hypothesis

The prerequisite hypothesis was that the immutable dispatch base could produce
one continuous-health, all-sample, 12-pair OFF/OFF B/B session on leased GPU2.
Only a passing B/B would authorize reconstruction of the faithful 16-site
boundary and the C512 stats-hoisted native affine/SiLU entry.

## 4. Try

The one actual retry used the required model/runtime, baseline selectors
`FULL_GN=0,NATIVE_AFFINE_SILU=0`, CUDA Graph and GN launch tuning disabled, and
all accepted fixed overlays enabled. The watchdog was live before Torch import
and remained alive through the failure. The driver stopped at the first
observed throttle event. It did not retry the timing window, reconstruct source,
build a binary, run the A/B1/B2 operator screen, or consume an E2E candidate.

## 5. Judge

The prerequisite failed on the exact condition named by the task. Because this
was the one explicitly authorized retry, the retry frontier is exhausted and
the worker has no authority to draw another health window. The candidate
mechanism remains untested rather than falsified. Smoke, focused correctness,
binary/SASS admission, full gate, negative control, rollback checks,
reachability census, formal paired A/B, Nsys, and NCU were not legal after the
immediate STOP.

# SubCUDA consultation

- Accepted `omoe-qwen35-tp1-fused-add-rmsnorm` supplied the planned strict
  boundary, explicit BF16 seam ownership, fail-closed C ABI, V256 I/O, and
  SASS/resource-proof pattern; it was not FLUX implementation proof.
- Rejected `omoe-qwen35-tp2-r24-gdn-gated-rmsnorm-reject` fixed the promotion
  rule: an isolated operator win would only authorize joined E2E measurement.
- `omoe-qwen35-tp2-r93-gdn-vector-io` and
  `omoe-qwen35-tp2-r95-gdn-cuda-counterfactual` selected the honest planned
  classification `PTX/SASS-directed CUDA`; CUDA recovered most of the cited
  Direct-PTX benefit, so Direct PTX and overlapping gain claims were excluded.
- `flashinfer-silu-r32-sm100` was non-transferable occupancy evidence: its
  1024-thread residency behavior could not justify a register cap for the
  planned 128-thread FLUX kernel.

The environmental prerequisite stopped before any case became an executed
mechanism.

# Recipe outcomes

- `native-elementwise-256bit-vectorization=NOT_APPLICABLE`: no binary existed
  on which to prove aligned V256 loads/stores or exact SASS.
- `standalone-native-operator-c-abi-seam=NOT_APPLICABLE`: the planned
  pre-`dlopen` SHA, ABI, symbol, dependency, stream, and strict-admission seam
  was not reconstructed.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: no candidate path
  existed for the required `0/13/0/29` reachability census.
- `compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE`: the archived
  faithful boundary was understood but not restored.
- `residual-add-norm-fusion=NOT_APPLICABLE`: the six BF16-rounded residual
  ownership seams were understood but not executed.

No recipe draft was created because this retry adds environmental evidence, not
a transferable optimization mechanism.

# Evidence hashes

- design note:
  `2616977e2cb70d22d1287471cfe66f23d3a3a7fea4206ade890a3b1f9e3f3b26`;
- B/B driver:
  `f85a67f75e11c02c1eca3b1fd991191ceec62fafae910e30b1bb4b166021c385`;
- immutable watchdog source:
  `71cc0d5fab09e9e1de678675435c67ce18924f50a35b07e14850c1187b79c2d6`;
- actual watchdog ledger:
  `d49c1c692446e3908347dfa208e8860ccc95e24aba4957621377201929916f05`;
- final watchdog status:
  `e90d8e1888b55ced87b3ed0d6cf8ab6f3b19a24fb51bd82f77040f86983f1a26`;
- actual watchdog summary:
  `83052a77601cd828068f7d78db6ff2136b03487c722cafca080a3c59e91f0773`.

# Source and delivery boundary

- Branch:
  `task/flux1-vae-b200-full-gn-native-affine-r2-stats-hoist-retry`.
- Dispatch base: `1e497ab21b1f64cd4f4112d7708c5540aecccade`.
- Tracked source delta from dispatch base: empty.
- Worker commit is an empty lifecycle receipt only; it contains no file.
- `RESULT.md` and `runs/**` remain untracked for supervisor archival.
- Gate: `n/a`, because the mandatory immediate STOP preceded source work.
- Runtime remained pinned: Python 3.12.13, Torch 2.11.0+cu130, CUDA 13.0,
  diffusers 0.39.0, Triton 3.6.0; no dependency was installed or modified.

TASK-DONE flux1-vae-b200-full-gn-native-affine-r2-stats-hoist-retry
