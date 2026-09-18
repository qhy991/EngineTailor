---
slug: flux1-vae-b200-full-gn-native-affine-r2-stats-hoist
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
direction_reason: The mandatory pre-edit B/B was stopped during its first retained arm when the continuous GPU2 NVML watchdog observed software power-cap clock throttling, so the fixed immediate-STOP rule prohibited source reconstruction or a timing redraw.
direction_evidence: RESULT.md,runs/flux1-vae-b200-full-gn-native-affine-r2-stats-hoist/evidence/bb-watchdog-ledger.jsonl,runs/flux1-vae-b200-full-gn-native-affine-r2-stats-hoist/evidence/bb-watchdog-summary.json,runs/flux1-vae-b200-full-gn-native-affine-r2-stats-hoist/evidence/pre-edit-bb.log
direction_reopen_trigger: A newly dispatched run whose one permitted pre-edit B/B completes with no foreign compute PID, Xid, non-idle throttle event, watchdog gap, or arm-span violation; alternatively an explicit owner revision may classify routine NVML SwPowerCap as allowed.
summary: Continuous NVML detected SwPowerCap throttling in the first retained pre-edit arm, requiring a source-clean environmental STOP before the optimization hypothesis was tested.
---

# Outcome

`STOP / BLOCKED`. The task's mandatory pre-edit B/B prerequisite was not
admissible. During the first retained timing arm, the continuous NVML watchdog
reported clock-event mask `0x4`, which the installed NVML API identifies as
`nvmlClocksEventReasonSwPowerCap`. TASK.md and the campaign PLAN both make any
throttle event an immediate STOP. The run therefore halted without completing
one pair, writing a B/B result, filtering a sample, or redrawing the session.

No runtime source, test, native artifact, package, site-package, oracle, gate,
benchmark, selector default, precision, or workload was changed. The
optimization hypothesis remains untested. The tracked source tree is identical
to dispatch base `1e497ab21b1f64cd4f4112d7708c5540aecccade`.

# Five-step decision record

## 1. Memory

The required memory was read before GPU work:

- all five task-bound recipes;
- the exact three campaign RESULT authorities: Phase-0 baseline, the faithful
  full-decoder boundary STOP, and R1's environmental STOP;
- the full archived stronger 8-warp rejected boundary patch, SHA-256
  `18d831c60addd5b3e3f2f1a4d4908e0c23a27cf357bd3d3336b0660773c7fd54`;
- native commits `24030ce7919de3aea6990f75c4937f62dca9e416`,
  `a5a6fa155aa4d378644b367474455a60932c6c00`, and
  `0f89e8bca899bb147b549a2f25ac4829e8a41766`;
- committed SubCUDA `origin/main`
  `5b6b45bbc896ad6862ad61c418a3fcc1ed9865e5`, excluding its later dirty
  working tree.

The resulting compact design contract is preserved at
`runs/flux1-vae-b200-full-gn-native-affine-r2-stats-hoist/DESIGN.md`.

## 2. Evidence

The shell was already a descendant of
`flock /tmp/ane-b200-gpu-2.lock bash -l`; `.gpu-lease` and
`CUDA_VISIBLE_DEVICES` both named only physical GPU2. Before the task runtime
imported Torch, a direct-NVML monitor registered GPU2 Xid/error events and
began a 250 ms process, clock-reason, health, and gap ledger.

The actual B/B monitor produced 96 samples over 23.81 seconds with maximum
sample gap `0.25113274099 s`. It saw no foreign compute process, no Xid/error
event, no query error, and exactly one disallowed throttle sample:

- sample: `86`, UTC `2026-08-18T14:20:19.680Z`;
- GPU: physical `2`, UUID
  `sha256:6069c548e731b045ba01a5dfdc3e2ce94e2093aa679861ff24f9cfe0afd575eb`, NVIDIA B200;
- compute process: only the task-descendant runtime PID;
- clock-event mask: `4` (`SwPowerCap`);
- utilization: `100%`; power: `510780 mW`; temperature: `53 C`;
- SM/memory clocks: `1747 / 3996 MHz`;
- foreign processes, Xid events, and NVML errors: none.

The B/B driver checked watchdog status after every timed arm and raised as soon
as the violation became visible. Consequently there is no
`pre-edit-bb.json`, no completed pair, no metric sample set, and no admissible
before/after number.

An earlier launcher attempt ended before model load because its ignored driver
did not have the repository root on `PYTHONPATH`. Its separate clean watchdog
receipt contains eight samples, no compute process, and no violation. The
actual attempt changed only `PYTHONPATH`; this startup correction did not
redraw timing because the first attempt performed no model load or timing.
The initial stderr log was overwritten by the actual attempt, so no stronger
claim is made from that missing startup log.

## 3. Hypothesis

The prerequisite hypothesis was that the immutable dispatch base could first
produce one continuous-health, all-sample, 12-pair OFF/OFF B/B session on the
leased GPU. Only a passing prerequisite would authorize reconstruction of the
16-site boundary and the C512 stats-hoisted native entry.

## 4. Try

The task ran exactly one actual B/B attempt with baseline selectors
`FULL_GN=0,NATIVE_AFFINE_SILU=0`, all other fixed overlays at their configured
values, the required model/runtime, and the direct-NVML watchdog live before
Torch import. The run stopped on the first observed throttle event. It did not
retry the B/B, edit candidate source, build a library, or spend the operator or
E2E candidate budget.

## 5. Judge

The prerequisite failed. The fixed rule says a throttle event is immediate
STOP, so a partial first-arm observation cannot be retained as a sample or
used to relax the watchdog predicate after seeing it. No configured gate,
operator screen, binary/SASS admission, rollback, reachability census, formal
A/B, or profiler run was legal after that failure.

# SubCUDA consultation

- Accepted `omoe-qwen35-tp1-fused-add-rmsnorm` would have supplied the strict
  boundary, explicit BF16 seam ownership, fail-closed C ABI, 256-bit I/O, and
  SASS/resource proof pattern. It was not implementation proof for FLUX.
- Rejected `omoe-qwen35-tp2-r24-gdn-gated-rmsnorm-reject` fixed the promotion
  rule: even a large isolated operator win would only earn the joined E2E
  measurement, never replace it.
- `omoe-qwen35-tp2-r93-gdn-vector-io` and
  `omoe-qwen35-tp2-r95-gdn-cuda-counterfactual` selected the honest planned
  classification `PTX/SASS-directed CUDA`; the CUDA arm recovered about 90%
  of the Direct-PTX saving, so Direct PTX and overlapping gain claims were
  excluded.
- `flashinfer-silu-r32-sm100` was non-transferable occupancy evidence: its
  1024-thread residency cliff did not authorize a register cap for the planned
  128-thread FLUX kernel.

Because the environmental prerequisite stopped the task before any candidate
or artifact existed, none of these cases became an executed mechanism.

# Recipe outcomes

- `native-elementwise-256bit-vectorization=NOT_APPLICABLE`: it would have
  required first-class aligned V256 loads/stores plus final SASS proof, but no
  binary was built.
- `standalone-native-operator-c-abi-seam=NOT_APPLICABLE`: it would have required
  pre-`dlopen` SHA, ABI/symbol/dependency/current-stream and strict admission
  checks, but the C ABI was not reconstructed.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: it would have
  required the exact 0/13/0/29 four-state call census; no candidate path was
  instantiated.
- `compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE`: the archived fixed
  boundary was read but not restored, so no compile-fusion claim was tested.
- `residual-add-norm-fusion=NOT_APPLICABLE`: the six BF16-rounded residual
  ownership seams were understood but not executed in this task.

No recipe draft was created: this was an environmental observation, not a new
transferable optimization mechanism.

# Evidence hashes

- design note:
  `aaf45f72328de3e0bafc5539e4630eb6af41a622f715f7abd0baaf4ed3c00134`
- watchdog source:
  `71cc0d5fab09e9e1de678675435c67ce18924f50a35b07e14850c1187b79c2d6`
- B/B driver:
  `7687f5d25d87e5875a28aa3073f81ba482dc270e0419fea977b782b324812517`
- startup-only watchdog ledger / summary:
  `dd7fec46fee28963e3476c9b01ff0063202a45760b4e9a0c065c7cbc9cce0f30` /
  `7732b1808995172e1b4a2102cd7409dddf004f087a44745fa09da079fd381557`
- actual B/B watchdog ledger / summary:
  `f6e74dbb82dc5e02d169b3cab42529390459fd98bde8e1da295a54eec4f4007b` /
  `ca80fc516a46b48e0e94969e0110cada2a1cff75986ff764d73b36cdaa9900a4`
- actual B/B stderr log:
  `7d35db9a30cdc71c565fc3de5eca8a7f4738f01285e00ac39f7bc05f9160b8e6`

# Source and delivery boundary

- Branch: `task/flux1-vae-b200-full-gn-native-affine-r2-stats-hoist`.
- Dispatch base: `1e497ab21b1f64cd4f4112d7708c5540aecccade`.
- Tracked diff from dispatch base: empty.
- `RESULT.md` and `runs/**` remain untracked for supervisor archival.
- Gate: `n/a`, because the mandatory immediate STOP occurred before candidate
  source work.

TASK-DONE flux1-vae-b200-full-gn-native-affine-r2-stats-hoist
