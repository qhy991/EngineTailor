---
slug: flux1-vae-b200-r6-native-gn-v256-owner-final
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
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-elementwise-256bit-vectorization=NOT_APPLICABLE;standalone-native-operator-c-abi-seam=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-r6-native-gn-v256
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Foreign physical-GPU3 compute appeared at direct-NVML sample 182 after the mandatory clean admission but before the OFF/OFF draw, so the zero-retry owner-final contract required a source-clean environmental STOP.
direction_evidence: RESULT.md,runs/flux1-vae-b200-r6-native-gn-v256-owner-final/evidence/environment-stop.json,runs/flux1-vae-b200-r6-native-gn-v256-owner-final/evidence/nvml-ledger.jsonl,runs/flux1-vae-b200-r6-native-gn-v256-owner-final/evidence/nvml-summary.json,runs/flux1-vae-b200-r6-native-gn-v256-owner-final/evidence/source-state-final.txt,runs/flux1-vae-b200-r6-native-gn-v256-owner-final/evidence/smoke-final.log
direction_reopen_trigger: No retry remains under this contract; only a new owner-issued contract after an exclusive GPU3 window is proven could reopen the direction.
summary: An unrelated Nsight Compute workload entered leased GPU3 after clean admission, forcing the specified source-clean STOP before either prospective timing draw or candidate work.
---

# Outcome

`STOP / BLOCKED`. The direct-NVML watchdog started before any task Torch or
pynvml import and bound physical GPU3 to NVIDIA B200 UUID
`sha256:502f6d020798baca312d25d2c70e6bbe6c2931232e04e212b385bfb3417547ec`. Current, requested, and default
power limits were each exactly `1,000,000 mW`. Its synthetic mask proof admitted
only none, `GpuIdle`, `SwPowerCap`, or their union and rejected every specified
hardware/thermal/power-brake/application/user/sync/unknown class.

The monitor passed the required pre-import admission with 181 consecutive clean
250 ms samples. At sample 182, UTC `2026-08-19T03:35:20.747+00:00`, it observed
foreign physical-GPU3 PID `3203036`:

```text
/opt/kda/.venv/bin/python profiles/dsa-warp-v0-baseline/harness/run_once.py --case dense64 --implementation tensor
```

The process was launched by an unrelated Nsight Compute command under container
`da0ec6a68187eff2328cfeebdbbb4547d220588dae7ca00ae58ff7e15939672c` and was
not a descendant of the task root. Its recorded GPU memory grew from
`641,728,512` to `5,689,573,376` bytes. The watchdog retained all 62 violating
rows, samples 182 through 243, without filtering or redraw.

The final monitor summary contains 486 rows, a maximum clean run of 243 samples,
a maximum sample gap of `0.2510008190 s`, no Xid/ECC/recovery event, no power
drift, no query error, and no disallowed clock reason. The foreign process alone
violated the frozen health contract. The monitor closed with the required
non-clean status after every row was fsynced.

No OFF/OFF pair was drawn. No candidate source or artifact was reconstructed,
built, loaded, or launched. The weighted 13-site screen, faithful gate, negative
control, rollback, reachability/hash census, exact benchmark, and formal AB/BA
draw were therefore not legal. The configured gate is honestly `n/a`; there is
no prospective latency number and historical pilots are not relabeled as this
run's result.

# Five-step decision record

## 1. Memory

Before candidate work, this task read `.task-contract.json`, TASK, repository
doctrine and `PHILOSOPHY.md`, all four declared recipes, the complete
`24030ce7919de3aea6990f75c4937f62dca9e416` and
`a5a6fa155aa4d378644b367474455a60932c6c00` diffs and RESULTs, the excluded
`b809febe193bbb28adf86780e8dfebaeeba33d68` CUDA Graph lineage, and the exact
accepted source at dispatch base `1e497ab21b1f64cd4f4112d7708c5540aecccade`.

The historical graph-off pilot (`16.137280 -> 15.816208 ms`, 11/12 wins) and
isolated parameter-tail pilot (`2.073792 -> 1.871904 ms`) were treated only as
expired reconstruction/headroom evidence. They were neither added nor used to
judge this owner-final attempt.

## 2. Evidence

The task-local design note fixes the outcome, non-goals, source owners, two
selectors, BF16 seams, failure/rollback semantics, retained evidence, and the
single falsifiable hypothesis. The CUDA PTX/SASS workflow established that
final loaded SASS plus paired latency—not source intent—would be the decision
authority. The omoe profiling workflow kept evidence at the task-specific
altitude: the TASK-pinned 13-tail wall exposure justified this frozen candidate,
while NCU remained prohibited unless static SASS left the exact instruction and
resource question unresolved.

The exact archived watchdog driver SHA-256 is
`163b3fd8992d11f98d25d8cccd5a128a8ea7fec06de7e2620e4b64f80dfdfa8c`.
Its append-and-fsync ledger is the machine-health SSOT. The frozen vendor probe
completed in the pinned venv, and both initial and final CPU smoke ended with
`SMOKE PASS`.

Tracked source stayed byte-for-byte equal to dispatch base. The diff over every
TASK-declared source path is empty; its archived rejected-candidate patch is
zero bytes. `b809febe1` is not an ancestor, its graph helper/cache/capture/replay
hunks are absent, and no historical root RESULT artifact was imported.

## 3. Hypothesis

The sole preregistered hypothesis was that reconstructing the archived GN
geometry and moving activation, weight, bias, and output as aligned V256
aggregates would preserve all BF16 seams, emit exactly three
`LDG.E.ENL2.256` plus one `STG.E.ENL2.256` with no local/stack/spill traffic,
and improve the current graph-off tip with both arm medians and the paired
candidate-minus-baseline median strictly lower, winning at least 10/12 pairs.

## 4. Try

Only the pre-candidate authorities were attempted: the direct-NVML admission,
frozen vendor probe, initial smoke, and exact dispatch-base proof. The foreign
process appeared before the single OFF/OFF draw. Work stopped without source
edits, candidate reconstruction, GPU candidate launch, or either prospective
timing draw. The exact empty rejected diff was retained and final smoke passed.

## 5. Judge

The performance hypothesis remains untested, not falsified. The failed
authority is exclusive GPU3 health. This is the owner-issued final attempt with
no internal or further retry capacity, so the only compliant outcome is
source-clean `STOP / BLOCKED`, `gate: n/a`, no selector/default change, and no
source promotion.

# Recipe outcomes

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: the GPU2 pilots remained
  expiring memory only; the current prospective authority alone could decide,
  and its environmental failure was not reinterpreted as performance.
- `native-elementwise-256bit-vectorization=NOT_APPLICABLE`: no current artifact
  existed on which to prove V256 SASS, resources, or local timing.
- `standalone-native-operator-c-abi-seam=NOT_APPLICABLE`: no current C-ABI
  source/artifact was built, loaded, or dynamically checked.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: no candidate path
  existed for the required ON=13/OFF=0/zero-fallback runtime census.

No recipe draft is warranted: external lease contamination is run-specific
environment evidence, not a transferable kernel mechanism.

# Evidence hashes and delivery

- NVML ledger / final summary:
  `e7166b77560ff9a3e0a099a2eda26dd8eb1d119649df65cd754b1fd62289321e` /
  `5f4e6575db5849c7be576753517c4410d78684991c1e33c46bd0e0e54c09d2b2`;
- final status / clock-mask proof:
  `0b4ba52472766989f8bf36061fc8540878213205a763b37609c6388340f58900` /
  `297bca7a416a1e64f6c5c00791a5a79f0071285c1319bb23850ad1017b7f6133`;
- exact empty rejected diff:
  `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`;
- compact environmental STOP receipt:
  `6c181c924a5a04f295d0bdbe28a824adbf61b304409a52c11a854e869318458e`;
- final smoke / design note:
  `798455169824662172d67a7c1f06e63c223f77d10a6150d52367d3e9dd0ea68e` /
  `37e6fe766b62eb81da72670ede1a069f44362968f593a9e93b62827fcf6a1348`.

`RESULT.md` and `runs/**` remain uncommitted for supervisor archival. No
package, stock site-package, oracle, gate, benchmark, precision, power,
workload, selector default, runtime source, test source, or artifact was
changed.

TASK-DONE flux1-vae-b200-r6-native-gn-v256-owner-final
