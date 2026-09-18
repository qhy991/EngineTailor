---
slug: flux1-vae-b200-r6-full-norm-16site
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
recipe_outcomes: compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE;residual-add-norm-fusion=NOT_APPLICABLE;walloss-b200-pointwise-portfolio=NOT_APPLICABLE
direction_id: flux-vae-r6-full-norm-16site
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Direct NVML found unrelated SGLang compute on physical GPU3 in the first retained sample, so the mandatory 120-clean-sample pre-Torch admission failed and the zero-retry contract required a source-clean STOP before either prospective timing draw or candidate application.
direction_evidence: RESULT.md,runs/flux1-vae-b200-r6-full-norm-16site/evidence/environment-stop.json,runs/flux1-vae-b200-r6-full-norm-16site/evidence/nvml-ledger.jsonl,runs/flux1-vae-b200-r6-full-norm-16site/evidence/nvml-summary.json,runs/flux1-vae-b200-r6-full-norm-16site/evidence/source-state-final.txt,runs/flux1-vae-b200-r6-full-norm-16site/evidence/smoke-final.log
direction_reopen_trigger: Only a new manager-authorized dispatch after an exclusive GPU3 window is proven may retry the unchanged prospective contract; this worker has no redraw or retry authority.
summary: Foreign compute was present on leased GPU3 at watchdog sample 1, forcing the specified source-clean environmental STOP before candidate work or timing.
---

# Outcome

`STOP / BLOCKED`.  The archived direct-NVML watchdog was the first task Python
process.  It bound physical index 3 to NVIDIA B200 UUID
`sha256:502f6d020798baca312d25d2c70e6bbe6c2931232e04e212b385bfb3417547ec`; current, requested, and default
power limits were each exactly `1,000,000 mW`; the clock-mask proof admitted
only none, `GpuIdle`, `SwPowerCap`, or their union.

The very first retained 250-ms sample, at
`2026-08-19T03:50:58.652+00:00`, found foreign PID `3300737`,
`sglang::scheduler_DP3_TP3_EP3`, using `174,801,813,504` bytes on physical
GPU3.  Its ancestry led to an unrelated DeepSeek-V4-Flash SGLang TP4/DP4
server in container
`3f63a06eee5a66296deaf0654ff36395019bba5188caaeab1f81b9673bd01331`;
it was not a descendant of this task root.  The first violation alone is
terminal under the frozen no-retry contract.

All 209 watchdog rows were retained and fsynced.  The final summary records 65
violating rows, maximum clean streak 82 rather than the required 120, maximum
sample gap `0.4020279260 s`, no Xid/ECC/recovery event, no power drift, no
disallowed clock reason, and no `SwPowerCap`.  Later foreign work is retained
in the same ledger and does not alter the sample-1 decision.

The pre-Torch admission never passed.  Therefore the vendor probe, initial
smoke, OFF/OFF draw, patch application, build/SASS audit, focused candidate
tests, reachability census, gate/control/rollback, exact benchmark, and formal
AB/BA draw were not legal.  The configured gate is honestly `n/a`; there is no
prospective latency number and no historical pilot is relabeled as this run's
result.

# Five-step decision record

## 1. Memory

Before candidate work, this task read `.task-contract.json`, TASK,
`PHILOSOPHY.md`, repository doctrine, all three declared recipes, both
pre-admission item-1 environmental RESULTs (`launch-retry` and
`exclusive-retry`), the later owner-final environmental receipt, and the full
archived 16-site RESULT plus its exact rejected patch.

The authorized archived patch has SHA-256
`18d831c60addd5b3e3f2f1a4d4908e0c23a27cf357bd3d3336b0660773c7fd54`
and exactly the six declared source paths.  Its old graph-off pilot reached all
16 sites, passed its semantic and noise authorities, and measured
`16.6943674088 -> 15.8687038422 ms` (gain `0.8256635666 ms`,
`4.945761324%`, 12/12 wins).  That is stale candidate/headroom memory only.
The rejected 4-warp result, native affine/SiLU lineage, R2-R5 statistics
hoists, CUDA Graph, convolution, Direct PTX, and any second implementation
remained excluded.

The archived profile named the incumbent critical-path families before this
task: convolution `7.416091 ms / 61` launches and compiled norm glue
`1.581222 ms / 74` launches out of `14.688319 ms` GPU busy.  These are the
TASK-authorized headroom rationale, not a current profile or acceptance result.

## 2. Evidence

The compact design at `evidence/DESIGN.md` fixes the outcome, non-goals, BF16
residual/statistics/affine seams, SSOT owners, rollback, and evidence order.
The exact archived watchdog driver has SHA-256
`163b3fd8992d11f98d25d8cccd5a128a8ea7fec06de7e2620e4b64f80dfdfa8c`.
Its append-and-fsync ledger is the machine-health SSOT; the compact
`environment-stop.json` binds the first violating process, UUID, three power
fields, clock mask, sample counts, gap, and terminal decision.

Tracked source remained byte-for-byte equal to dispatch base
`1e497ab21b1f64cd4f4112d7708c5540aecccade`.  The diff over every declared
source path is empty, no candidate patch was applied, and the retained rejected
diff is therefore the exact zero-byte patch.  After watchdog closure the
required CPU-only final smoke exited 0 and ended with `SMOKE PASS`.

## 3. Hypothesis

The sole preregistered claim was that reusing the exact archived 8-warp
partial-Welford, merge, and affine/SiLU boundary at ten plain plus six residual
C512 H128/H256 sites would preserve the BF16-rounded residual seams and every
strict contract while lowering both the candidate arm median and paired
candidate-minus-baseline median, with at least 10/12 wins.

## 4. Try

Only the direct-NVML machine authority was attempted.  Foreign compute was
present in sample 1, before the required clean admission and before either
prospective timing draw.  No candidate source or binary was applied, built,
loaded, or launched; no sample was filtered or redrawn.

## 5. Judge

The optimization hypothesis remains untested rather than falsified.  The
failed authority is exclusive GPU3 health.  Because TASK permits no internal
or later retry, the only compliant decision is source-clean `STOP / BLOCKED`,
`gate: n/a`, no default change, and no source promotion.

# Recipe outcomes

- `compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE`: fixed-shape
  compilation and its exact parity order informed the authorized patch, but no
  current candidate closure was legally built or measured.
- `residual-add-norm-fusion=NOT_APPLICABLE`: the six BF16-rounded seams were
  identified in the design, but none executed in this environmental STOP.
- `walloss-b200-pointwise-portfolio=NOT_APPLICABLE`: its dependency-closed
  residual/statistics invariant shaped the contract, but its mechanism could
  not be tested on the current target.

No recipe draft is warranted: external lease contamination is run-specific
environment evidence, not a transferable optimization mechanism.

# Evidence hashes and delivery

- design / watchdog driver:
  `ad679264db4bcf2372cef5d330cf1cee694f6a492541fe32b0bbaf4770deea36` /
  `163b3fd8992d11f98d25d8cccd5a128a8ea7fec06de7e2620e4b64f80dfdfa8c`;
- clock proof / ledger / final status / final summary:
  `b4715aceca54ff8d744dd1ab76df8d10928a33415ad28fdfd33b981d9297f6d7` /
  `a275085363b79a46bf753636685904e71fc20c4d8aed7e25306e71676bcf2a11` /
  `b46b9153eb6150327789a4b2a155124a0328553c23954244e2f05e2a3c4a861a` /
  `b554b044f9804eefa154151ff10e4b90a95e8b32b65d2ad4d1582fd895a30795`;
- compact STOP receipt / exact empty rejected diff:
  `66ef33428d156e7e6ce8b7ad8540eba60437eb7f0ec075d07b8a26f6f897b91e` /
  `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`;
- final smoke / source-state receipt:
  `798455169824662172d67a7c1f06e63c223f77d10a6150d52367d3e9dd0ea68e` /
  `5974c24ba675e6a92c3ff6e58e3d524ae9c09cb4e11cbd444823e89aef196b5d`.

`RESULT.md` and `runs/**` remain uncommitted for supervisor archival.  The
terminal worker commit contains no source or evidence change; the accepted
runtime remains exactly the dispatch-base tree.  No package, site-package,
oracle, gate, benchmark, precision, power, workload, selector default, runtime
source, test source, or artifact was changed.

TASK-DONE flux1-vae-b200-r6-full-norm-16site
