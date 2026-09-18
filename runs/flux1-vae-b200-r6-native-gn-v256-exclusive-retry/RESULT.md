---
slug: flux1-vae-b200-r6-native-gn-v256-exclusive-retry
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
direction_reason: Foreign physical-GPU3 compute appeared at watchdog sample 54 after only 53 consecutive clean 250 ms samples, so the mandatory pre-Torch admission failed before source reconstruction or either prospective timing draw.
direction_evidence: RESULT.md,runs/flux1-vae-b200-r6-native-gn-v256-exclusive-retry/environment-stop.json,runs/flux1-vae-b200-r6-native-gn-v256-exclusive-retry/evidence/nvml-ledger.jsonl,runs/flux1-vae-b200-r6-native-gn-v256-exclusive-retry/evidence/nvml-summary.json,runs/flux1-vae-b200-r6-native-gn-v256-exclusive-retry/source-state.md,runs/flux1-vae-b200-r6-native-gn-v256-exclusive-retry/smoke-final.md
direction_reopen_trigger: No retry remains under this contract; only a new owner-issued contract after an exclusive GPU3 window is proven could reopen the direction.
summary: Foreign GPU3 compute violated the sole pre-Torch admission, forcing the required source-clean environmental STOP before candidate work or timing.
---

# Outcome

`STOP / BLOCKED`. The direct-NVML authority started before any task Torch or
pynvml import and initially bound physical GPU3 to NVIDIA B200 UUID
`sha256:502f6d020798baca312d25d2c70e6bbe6c2931232e04e212b385bfb3417547ec`. Current, requested, and default
power limits were each exactly `1,000,000 mW`; the initial clock mask was `0`,
and the retained synthetic proof admitted only `0`, `GpuIdle`, `SwPowerCap`, or
their union.

The monitor reached only 53 consecutive clean 250 ms samples. At sample 54,
UTC `2026-08-19T02:58:47.069+00:00`, it observed foreign physical-GPU3 PID
`2990308`, an SGLang TP3 scheduler for an unrelated DeepSeek-V4-Flash server:

```text
/opt/kda/.venv/bin/python -m sglang.launch_server ... --tp 4 ...
```

The process belonged to unrelated containerd instance
`230b12e4be7ca50eef85eb70feed81d7f97b0843b0ade79c4cfa079f74c11305`
and was not a descendant of this task root. TASK makes any foreign compute a
terminal source-clean STOP and forbids an internal retry or redraw. The final
monitor retained all 140 rows: 82 violating rows, maximum sample gap
`0.25104103598 s`, no Xid/ECC/recovery event, no power drift, no query error,
and no disallowed clock reason. The first violation alone decided the run.

The 120-sample Torch admission was never reached. Therefore the frozen vendor
probe, initial smoke, OFF/OFF draw, source reconstruction, native build/SASS
audit, focused candidate tests, 13-site screen, candidate gate/control/
rollback/reachability checks, exact benchmark, and formal 12-pair AB/BA draw
were not legal. The configured gate is honestly `n/a`; there is no prospective
latency number and no historical pilot is reported as this run's result.

# Five-step decision record

## 1. Memory

Before candidate work, this task read `.task-contract.json`, TASK, repository
doctrine and `PHILOSOPHY.md`, all four declared recipes, the complete
`24030ce79` and `a5a6fa15` diffs and RESULTs, the excluded `b809febe1` CUDA
Graph diff, the prior source-clean launch-retry evidence, and the exact accepted
source at dispatch base `1e497ab21`.

The historical graph-off pilot (`16.137280 -> 15.816208 ms`, 11/12 wins) and
the isolated parameter-tail pilot (`2.073792 -> 1.871904 ms`) remained stale
reconstruction/headroom evidence only. They were neither added nor used to
label this task.

## 2. Evidence

The compact contract is retained in `evidence/DESIGN.md`. The watchdog used
the exact archived direct-NVML driver at SHA-256
`163b3fd8992d11f98d25d8cccd5a128a8ea7fec06de7e2620e4b64f80dfdfa8c`.
Its append-and-fsync ledger is the sample SSOT. The compact STOP receipt binds
the first foreign process, process ancestry, UUID, three power fields, clock
mask, sample gap, events, and terminal counts.

Tracked source stayed byte-for-byte equal to dispatch base. The complete diff
over all TASK-declared paths is empty. `b809febe1` is not an ancestor; its CUDA
Graph selector/cache/capture/replay hunks and every historical root RESULT
artifact are absent. The exact rejected candidate patch is zero bytes because
candidate work never began.

After the monitor closed, the permitted final source-clean CPU smoke ran in the
pinned venv with the leased environment and exited `0`: all modules imported,
the CPU op harness passed, recipe schema validation passed, and it ended with
`SMOKE PASS`.

## 3. Hypothesis

The sole preregistered hypothesis was that reconstructing the archived GN
geometry and moving activation, weight, bias, and output as aligned V256
aggregates would preserve the BF16 seams, emit exactly three
`LDG.E.ENL2.256` plus one `STG.E.ENL2.256` with no local/stack/spill traffic,
and improve this graph-off tip by at least both `0.250 ms` and `1.0%`.

## 4. Try

Only the pre-Torch machine authority was attempted. The first forbidden
foreign process appeared before the required clean admission and before the
single OFF/OFF draw. No candidate source or binary was reconstructed, built,
loaded, or launched, and neither prospective timing draw was consumed.

## 5. Judge

The performance hypothesis remains untested rather than falsified. The failed
authority is exclusive-GPU admission. This exclusive-retry contract has no
remaining retry capacity, so its only compliant outcome is source-clean
`STOP / BLOCKED`, `gate: n/a`, no default change, and no source promotion.

# Recipe outcomes

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: historical GPU2 pilots
  were treated only as expiring memory; the current prospective authority alone
  could decide, and its environmental failure was not reinterpreted as latency.
- `native-elementwise-256bit-vectorization=NOT_APPLICABLE`: no current
  artifact existed on which to prove V256 SASS, resources, or local timing.
- `standalone-native-operator-c-abi-seam=NOT_APPLICABLE`: no current C-ABI
  source/artifact was built, loaded, or dynamically checked.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: no candidate path
  existed for the required ON=13/OFF=0 runtime census.

No new recipe is warranted: external lease contamination is run-specific
environment evidence, not a transferable kernel mechanism.

# Evidence and delivery

- design / watchdog:
  `c07de41f8d8513440abea5b6765e391031fa8995fa1854a2ae75eb2da2cda7b3` /
  `163b3fd8992d11f98d25d8cccd5a128a8ea7fec06de7e2620e4b64f80dfdfa8c`;
- clock-mask proof / NVML ledger / status / summary:
  `9ec2db11fb9aa1c91533cdbf8e056e092da2f75b2de8e29fc0ed0d1d2b06f1cd` /
  `2e30bb5bf536cfe2be756ac511082c19d261dd9c53f3fd3d3a2775babbe28a19` /
  `7559e51b6309fb2671c772c3d662575ddeed1002381b934b37532b0d5a891b95` /
  `69bd8762aa64c1b6b04b7b9bb1f260fc4d265c0cdc357b7e38d5c7d6fbc3f44e`;
- compact environmental STOP receipt:
  `8d34da0e5aea8a3961d54dc78055a94441dcbad0fce87ffb1a4d07e2265d8782`;
- source state / exact empty rejected diff / final smoke:
  `c28e47491783b7d796a56876bebbca106c0810df9a5284694e5fc22a617196c3` /
  `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` /
  `2d8e9d024611134c01cb3664af647e43590872a83ee71ff2955d46b4a7b41b87`.

`RESULT.md` and `runs/**` remain uncommitted for supervisor archival. The
required terminal commit `44087b86ca8aff26b1ab92c82ea3df37d6229a51` is
empty; its tree `e52d8285f92fc48c51864553a04da6f5b76f4e33` is exactly
the dispatch-base tree. No package, site-package, oracle, gate, benchmark,
precision, power, workload, selector default, runtime source, test source, or
artifact was changed.

TASK-DONE flux1-vae-b200-r6-native-gn-v256-exclusive-retry
