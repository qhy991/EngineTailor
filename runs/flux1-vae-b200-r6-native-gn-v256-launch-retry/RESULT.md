---
slug: flux1-vae-b200-r6-native-gn-v256-launch-retry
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
direction_reason: Direct NVML observed foreign physical-GPU3 compute at sample 69 after only 68 consecutive clean 250 ms samples, so the mandatory 120-sample pre-Torch admission failed before source reconstruction or candidate timing.
direction_evidence: RESULT.md,runs/flux1-vae-b200-r6-native-gn-v256-launch-retry/evidence/environment-stop.json,runs/flux1-vae-b200-r6-native-gn-v256-launch-retry/evidence/nvml-ledger.jsonl,runs/flux1-vae-b200-r6-native-gn-v256-launch-retry/evidence/nvml-summary.json,runs/flux1-vae-b200-r6-native-gn-v256-launch-retry/evidence/source-state.md
direction_reopen_trigger: Only a new owner-authorized dispatch after proving an exclusive GPU3 window may retry the unchanged prospective contract; this launch-retry worker has no internal redraw or retry authority.
summary: Foreign GPU3 compute violated the pre-Torch 120-sample admission, forcing a source-clean environmental STOP before either prospective timing draw or candidate work.
---

# Outcome

`STOP / BLOCKED`. The direct-NVML authority started before any task Torch or
pynvml import and initially bound physical GPU3 to NVIDIA B200 UUID
`sha256:502f6d020798baca312d25d2c70e6bbe6c2931232e04e212b385bfb3417547ec`. Current, requested, and default
power limits were each exactly `1,000,000 mW`; the initial clock mask was `0`,
and the synthetic proof admitted only `0`, `GpuIdle`, `SwPowerCap`, or their
union.

The monitor reached only 68 consecutive clean 250 ms samples. At sample 69,
UTC `2026-08-19T02:25:23.176+00:00`, it observed foreign PID `2836182`:

```text
/opt/kda/.venv/bin/python -u profiles/poll_fused_progress.py
```

The process belonged to unrelated containerd instance
`b125abec7d9b1bf7258a689ca99a40cdb53f7e87f0a4adee83dc6de45e6b4722`
and was not a descendant of the task root. TASK makes any foreign compute a
terminal source-clean STOP and forbids an internal retry. No row was filtered
or redrawn. The final monitor retained 333 rows, 249 violating rows, maximum
sample gap `0.2687431220 s`, no registered Xid/ECC/recovery event, no power
drift, and no disallowed clock reason. Later rows also retained the continued
external GPU3 activity; the first violation alone decided the run.

The 120-sample Torch admission was never reached. Therefore the frozen vendor
probe, pre-edit OFF/OFF draw, source reconstruction, native build/SASS audit,
13-site screen, candidate gate/control/rollback/reachability checks, and formal
12-pair AB/BA draw were not legal. The configured gate is honestly `n/a`, and
there is no prospective latency number to report.

# Five-step decision record

## 1. Memory

Before source work, this task read `.task-contract.json`, TASK, repository
doctrine and `PHILOSOPHY.md`, all four declared recipes, the complete
`24030ce79` and `a5a6fa15` diffs and RESULTs, the excluded `b809febe1` graph
diff, and the exact accepted source at dispatch base `1e497ab21`.

The historical graph-off pilot (`16.137280 -> 15.816208 ms`, 11/12 wins) and
the isolated parameter-tail pilot (`2.073792 -> 1.871904 ms`) were treated only
as stale reconstruction/headroom evidence. They were neither added nor used
as this task's result.

## 2. Evidence

The task-local distilled contract is retained in `evidence/DESIGN.md`. The
monitor used the exact archived direct-NVML driver at SHA-256
`163b3fd8992d11f98d25d8cccd5a128a8ea7fec06de7e2620e4b64f80dfdfa8c`.
Its append-and-fsync ledger is the sample SSOT. The compact STOP receipt binds
the first foreign process, UUID, power fields, mask, gap, and ledger hashes.

Tracked source stayed byte-for-byte equal to dispatch base. The complete diff
over all TASK-declared source paths is empty. `b809febe1` is not an ancestor,
its CUDA Graph hunks are absent, root historical RESULT artifacts were not
imported, and the exact rejected candidate patch is the empty file because
candidate work never began.

After monitor closure, the required final source-clean CPU smoke ran in the
pinned venv with the leased environment and exited `0`: all modules imported,
the applicable CPU op harness checks passed, and recipe schema validation
ended with `SMOKE PASS`.

## 3. Hypothesis

The sole preregistered hypothesis was that reconstructing the archived GN
geometry and moving activation, weight, bias, and output as aligned V256
aggregates would preserve the BF16 seams, emit exactly three
`LDG.E.ENL2.256` plus one `STG.E.ENL2.256` with no local/stack/spill traffic,
and improve this graph-off tip by at least both `0.250 ms` and `1.0%`.

## 4. Try

Only the pre-Torch machine authority was attempted. The first forbidden
foreign process appeared before the required clean admission and before the
single OFF/OFF draw. No source or binary was reconstructed, built, or loaded;
no candidate kernel launched; and neither prospective performance draw was
consumed.

## 5. Judge

The candidate hypothesis remains untested rather than falsified. The actual
failed authority is exclusive-GPU admission. Because this task is already the
predeclared launch retry and explicitly disallows an internal retry, the only
compliant decision is source-clean `STOP / BLOCKED`, with `gate: n/a` and no
default change.

# Recipe outcomes

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: historical GPU2 pilots
  were kept as memory only; the current prospective authority alone was to
  decide, and its environmental failure was not reinterpreted as performance.
- `native-elementwise-256bit-vectorization=NOT_APPLICABLE`: no current artifact
  existed on which to prove V256 SASS, resources, or local timing.
- `standalone-native-operator-c-abi-seam=NOT_APPLICABLE`: no current C-ABI
  source/artifact was built or dynamically checked.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: no candidate path
  existed for the required 13-call/zero-fallback runtime census.

No new recipe is warranted: external lease contamination is run-specific
environment evidence, not a transferable kernel mechanism.

# Evidence hashes and delivery

- NVML ledger / final summary:
  `c1df090283b954d292905030731beaa0f1d175a9c40e1230d6874f72c94a41e8` /
  `e9551e1653c0319ed39288cc811fbe24daab70a64044051076b6ab40c93ab29d`;
- final status / clock-mask proof:
  `c90ec40185083f484b05139825e71b516f5911fcfbe813541cb4fed05ae36e76` /
  `c600815d68cf3c19c53449ff268bc7c06f56e4a58769021253b7ca46021b1e9a`;
- compact environmental STOP receipt:
  `2ce840e9ea55da35d04f42f1dda674a9e25d06aa370c6922f99e26f499f991bd`;
- task-local design note:
  `1a96724b0e225339c76780df6320b440a0b1d3673621ee5440ac065bb48940eb`;
- exact empty rejected diff:
  `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`;
- final smoke receipt:
  `ca9ee451b39f54da81b44295e0f75eb902a7fa7ee4184d50478f07a1d7ebfa45`.

`RESULT.md` and `runs/**` remain uncommitted for supervisor archival. There is
no worker-owned source to commit; HEAD remains exact dispatch base
`1e497ab21b1f64cd4f4112d7708c5540aecccade`. No package, site-package, oracle,
gate, benchmark, precision, power, workload, selector default, runtime, or test
source was changed.

TASK-DONE flux1-vae-b200-r6-native-gn-v256-launch-retry
