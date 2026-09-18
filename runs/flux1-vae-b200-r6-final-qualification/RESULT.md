---
slug: flux1-vae-b200-r6-final-qualification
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
recipe_outcomes: none
direction_id: flux-vae-r6-final-qualification
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The sole direct-NVML watchdog disappeared after five clean samples and before the mandatory 120-sample admission, so the zero-retry contract prohibited every Torch, gate, selector-census, and timing authority.
direction_evidence: RESULT.md,runs/flux1-vae-b200-r6-final-qualification/environment-stop.json,runs/flux1-vae-b200-r6-final-qualification/evidence/monitor/nvml-ledger.jsonl,runs/flux1-vae-b200-r6-final-qualification/evidence/monitor/nvml-status.json,runs/flux1-vae-b200-r6-final-qualification/evidence/receipts/source-state-final.txt,runs/flux1-vae-b200-r6-final-qualification/evidence/logs/smoke-final.log
direction_reopen_trigger: A new owner-issued qualification contract with a watchdog process that remains live for the full authority window; this zero-retry task cannot reopen itself.
summary: Direct-NVML monitor death before admission forced the specified source-clean environmental STOP with no gate or timing draw.
---

# Outcome

`STOP / BLOCKED`. The sole direct-NVML watchdog started before any task Torch
or pynvml probe and bound the leased physical GPU3 to NVIDIA B200 UUID
`sha256:502f6d020798baca312d25d2c70e6bbe6c2931232e04e212b385bfb3417547ec`. Its archived source matched the
required SHA-256
`163b3fd8992d11f98d25d8cccd5a128a8ea7fec06de7e2620e4b64f80dfdfa8c`.

The watchdog emitted `WATCHDOG READY` and retained five clean, fsynced 250 ms
rows. Every row had the exact UUID, no foreign compute, no Xid/ECC/recovery
event, no query error, an admitted clock mask, a sub-one-second gap, and
current/requested/default power limits of exactly `1,000,000 mW`. Its last row
was sample 5 at `2026-08-19T04:08:15.303+00:00`.

The monitor process then disappeared without a stop request, stderr, or final
summary. Five samples are insufficient for the required 120-sample admission,
and monitor death is an explicit forbidden event. The task permits no restart,
redraw, or retry. Consequently the vendor probe, initial GPU admission smoke,
focused tests, three authority lanes, state/hash census, selector census, and
literal five-sample benchmark were not legal. The configured gate and metric
are honestly `n/a`; no historical latency was relabeled as current evidence.

# Five-step decision record

## 1. Memory

The task read the compiled contract, TASK, repository doctrine, `PHILOSOPHY.md`,
the relevant FLUX VAE entry in `EXPERIENCE.md`, the exact accepted up1/up2
RESULT, both R6 environmental-STOP RESULTs, and the manager's Phase 1-5
disposition. TASK declared no recipe ids. That memory fixes this as a read-only
qualification of `1e497ab21`, not an optimization or reconstruction task.

All eleven required closure files were copied or confirmed byte-identical to
`$HOME/Agents-Native-Engine/`. The intake digest is
`af88f62f1899309fbccd4f198fb1e8411e9c07d2fe93c6517a5b2d726500b807`,
TASK digest is
`be0c4420d18ae5ac8de230247b62bc8ae3c5a8a52205b6a3407b4dda89a696fb`,
and the model weight digest is the pinned
`f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3`.

## 2. Evidence

Before the monitor failure, `HEAD`, `.task-base`, and
`campaign/flux1-vae-b200-engineering-wins-r6-gpu3` all resolved to
`1e497ab21b1f64cd4f4112d7708c5540aecccade`; the tree was
`e52d8285f92fc48c51864553a04da6f5b76f4e33`. Tracked worktree and index state
were clean.

The direct-NVML ledger is the machine-health SSOT. It proves the first five
rows were clean, while the missing PID and absent final summary prove the
required continuous authority did not survive. The final mandated CPU smoke
printed `SMOKE PASS`. No current bottleneck/profile claim exists because the
contract forbids profiling or timing after failed admission.

## 3. Hypothesis

The sole qualification hypothesis was that the unchanged campaign tip could
clear all three correctness/reachability lanes and the literal noise-bounded
metric only under continuous clean GPU3 health. Continuous watchdog liveness
was therefore a prerequisite, not a recoverable implementation detail.

## 4. Try

Only pre-admission work was attempted: canonical closure materialization,
immutable ref/tree/model/task/intake proof, pre-process inventory, and the one
allowed watchdog launch. After the watchdog died at five clean samples, no
vendor/Torch/GPU authority or benchmark ran. The watchdog was not restarted.
The only subsequent runtime check was the TASK-mandated CPU-only final smoke.

## 5. Judge

The exact-tip performance and gate hypothesis remain untested. The failed
authority is continuous machine-health observation. Under the frozen zero-retry
semantics the only compliant result is source-clean `STOP / BLOCKED`,
`gate: n/a`, no metric, no selector/default change, no candidate, and no commit.

# Evidence and delivery

- watchdog ledger / status:
  `7fc2ffd1369c07a4bc6e11d5857f88f789298c5d7ceb53acc9d36b29469f2f0f` /
  `b86a62555bc38b887277367c05d90186298f7ed4e016f71249a62164761a2c89`;
- clock-mask proof:
  `c18b2e82e4fec826249852ff0d5fc5a15e29ff26092b2212a042728ea5e146b3`;
- final CPU smoke:
  `798455169824662172d67a7c1f06e63c223f77d10a6150d52367d3e9dd0ea68e`;
- final source-state receipt:
  `507f80461cd3561e7ac74a1a5432ea60fc59222151254dc079ecdec72d0e4aea`.

`RESULT.md` and `runs/**` remain uncommitted for supervisor archival. No source,
test, recipe, dependency, default, ecosystem authority, oracle, gate, harness,
package, site-package, power setting, or campaign ref was changed.

TASK-DONE flux1-vae-b200-r6-final-qualification
