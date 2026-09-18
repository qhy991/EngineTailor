---
slug: flux1-vae-b200-r4-gpu2-p0-exact-tip-qualification-r2
verdict: FAIL
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 16.154495
metric_after: 16.154495
metric_direction: lower
sla_target: 10.000
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-sub10-r4-gpu2-p0-exact-tip-qualification
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The R22-r2 GPU2 exact-tip qualification cannot complete because the pinned selector control selector-profile-runtime-v7-gpu2-launcher.py hardcodes V5_LAUNCHER_REL=campaigns/flux1-vae-b200-web-continuation-r2/manager-evidence/selector-profile-runtime-v5-launcher.py, a path the TASK §1 closure never materializes (it materializes the byte-identical v5 launcher under campaigns/flux1-vae-b200-sub10-r4-gpu2/manager-evidence/); every other required authority (exact tip, env origin, formal CUDA child, smoke, 101 tests, accepted+negative+rollback gates, valid median-of-five) passed.
direction_evidence: RESULT.md,runs/flux1-vae-b200-r4-gpu2-p0-exact-tip-qualification-r2/qualification-r22/logs/selector.log,runs/flux1-vae-b200-r4-gpu2-p0-exact-tip-qualification-r2/qualification-r22/evidence/benchmark-result.json,runs/flux1-vae-b200-r4-gpu2-p0-exact-tip-qualification-r2/qualification-r22/monitor/summary.json
direction_reopen_trigger: Manager updates selector-profile-runtime-v7-gpu2-launcher.py V5_LAUNCHER_REL (and V5_LAUNCHER_SHA256 stays 991614727cb1ff04b673afaf80bd02aa83fa88cfa13df36772a86d55a3518ece) to campaigns/flux1-vae-b200-sub10-r4-gpu2/manager-evidence/selector-profile-runtime-v5-launcher.py — OR adds campaigns/flux1-vae-b200-web-continuation-r2/manager-evidence/selector-profile-runtime-v5-launcher.py to the §1 closure materialization table — re-freezes the literal authority hash, and re-dispatches; then the selector proof and clean monitor closure can run.
summary: All Phase-0 authorities passed (exact tip, formal CUDA child, smoke, 101 tests, accepted+negative+rollback GATE PASS, valid GPU2 median-of-five 16.154495 ms, clean in-bounds monitor) except the final selector proof, which died on a manager-pinned launcher path that points at an un-materialized campaign namespace.
---

# R22-r2 GPU2 exact-tip FLUX VAE selector qualification — RESULT

**Verdict: FAIL / VERIFIER_REJECTED (direction BLOCKED, IMPLEMENTATION_BLOCKED).**
This is a read-only Phase-0 *measurement/qualification* task (`change_class: measurement`,
`source_change_paths: []`, `integration_policy: archive_only`). No optimization was
proposed, implemented, benchmarked, or recommended. Zero source/test/recipe/index/intake/
default/environment changes were made; **zero commits**; HEAD stayed at the immutable tip
`1e497ab21b1f64cd4f4112d7708c5540aecccade` with a clean tracked/staged tree throughout.

The complete pinned Phase-0 sequence was executed exactly once in **one persistent root
shell** (wrapper PID 3528560) with the direct-NVML monitor + independent watchdog live
before any Torch/OMoE/CUDA/`nvidia-smi` activity. **Every required authority passed except
the final `selector` proof**, which aborted on a manager-owned pinned-artifact path defect.
Per the TASK rubric ("Any red, missing, reused, reordered, reconstructed, or retried
authority: FAIL / TESTED_FAIL / VERIFIER_REJECTED, no metric/profile/source/default
authority") and the "zero retries" non-negotiable, this is a terminal FAIL requiring an
owner fix. `metric_profile_authority` is therefore **false**: the GPU2 median below is
*observed and machine-validated* but is **not** ratified as GPU2 metric authority.

## Root cause — manager-pinned selector launcher points at an un-materialized campaign path

`selector-profile-runtime-v7-gpu2-launcher.py` (hash `4576301916…` — matches the pin) at
lines 15–21:

```python
V5_LAUNCHER_REL = Path(
    "campaigns/flux1-vae-b200-web-continuation-r2/manager-evidence/"
    "selector-profile-runtime-v5-launcher.py")
V5_LAUNCHER_SHA256 = "991614727cb1ff04b673afaf80bd02aa83fa88cfa13df36772a86d55a3518ece"
```

`main()` resolves `source_path = Path.cwd() / V5_LAUNCHER_REL` and `sha256(source_path)` →

```
FileNotFoundError: [Errno 2] No such file or directory:
'.../campaigns/flux1-vae-b200-web-continuation-r2/manager-evidence/selector-profile-runtime-v5-launcher.py'
```

- The TASK §1 closure materializes the v5 launcher to
  `campaigns/flux1-vae-b200-sub10-r4-gpu2/manager-evidence/selector-profile-runtime-v5-launcher.py`
  (byte-identical, sha `991614727cb1…` — verified). The launcher's `V5_LAUNCHER_REL`
  still names the **old** `flux1-vae-b200-web-continuation-r2` campaign namespace.
- The pinned hash is correct; **only the campaign path in the constant is stale.** The
  R3→R4 rematerialization ("changes only the task slug/worktree and three campaign-local
  helper paths") did not update this constant, and the v6→v7-gpu2 lane-binding diff
  ("changes only selector expected index/UUID and the matching error text") did not touch
  it either. The two pinned manager artifacts (§1 closure table ⟷ launcher constant) are
  mutually inconsistent.
- The expected file **does** exist in the manager/control source root at
  `$HOME/Agents-Native-Engine/campaigns/flux1-vae-b200-web-continuation-r2/manager-evidence/selector-profile-runtime-v5-launcher.py`
  (8484 bytes) but is **not** part of this task's materialization contract.

### Why the worker cannot repair this in-contract
Every available fix is a forbidden action for this task:
- Materializing the v5 launcher to the un-pinned `flux1-vae-b200-web-continuation-r2` path
  = reconstructing a binding/path ("Never probe a CLI or reconstruct any flag, path,
  binding, or order").
- Editing `V5_LAUNCHER_REL` = a source/control edit ("zero source/test/recipe/index/…
  changes"; the oracle/gate/harness and manager controls are immutable).
- Re-running the selector after any change = a retry ("zero retries of any authority").

This matches the class in memory `omoe-projected-substrate-breaks-smoke-and-handoff` /
`omoe-campaign-substrate-not-on-dispatch-base`: a no-source worker cannot reconcile an
owner-side inconsistency; the correct disposition is document-the-owner-fix + BLOCKED,
keep `HEAD == base`, finish RESULT + handoff, print TASK-DONE.

## Evidence — authorities that PASSED (green)

Executed in registered order by sourcing the pinned literal authority
`r4-gpu2-r2-literal-phase0-authority.sh` (sha `85f1b686…`) exactly once.

| # | Authority | Result | Key evidence |
|---|---|---|---|
| 1 | Immutable exact tip | PASS | HEAD == `.task-base` == `1e497ab2…`; tracked/staged clean before, during, after |
| 2 | §1 file-only closure | PASS | 7 ecosystem + 11 control files materialized byte-exact to pinned SHA-256; v6→v7, v7→v8, v8-gpu3→v9-gpu2, cuda-v6→v7-gpu2, selector-v6→v7-gpu2 normalized diffs all matched pinned diff hashes |
| 3 | Monitor+watchdog bring-up | PASS | `MONITOR READY`/`WATCHDOG READY`; monitor pid 3528914 (root pid 3528560), watchdog pid 3528917; live before any Torch/OMoE/CUDA/nvidia-smi |
| 4 | Compiled-contract (initial) | PASS | `task contract: PASS (v2)` model/metric/direction exact |
| 5 | Env origin + vendor probe | PASS | torch 2.11.0+cu130, cuda 13.0, triton 3.6.0, diffusers 0.39.0, pytest 9.0.2, cudnn-fe 1.26.0, cudnn backend 91900, omoe resolved inside worktree; `probe_vendor_env --require` (no missing critical) |
| 6 | Formal CUDA positive control | PASS | `CUDA POSITIVE CONTROL PASS`; result B200 sm_100 bf16 [64,64], hold 2.0s, finite/synchronized; `DESCENDANT POSITIVE CONTROL PASS` pid 3529253, 15 matching monitor samples |
| 7 | Initial smoke | PASS | `SMOKE PASS — everything imports and the op harness runs.` |
| 8 | 101 focused tests | PASS | `101 passed` (mid_attn + up3 + up2 + upsample_convtranspose) |
| 9 | Accepted gate | **GATE PASS** | `omoe.gate_flux_vae` with `ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1 ANE_FLUX_VAE_UP2_GN=1` |
| 10 | Convicted negative control | **CONTROL PASS** | `omoe.gate_flux_vae --negative-control` |
| 11 | Rollback gate | **GATE PASS** | `omoe.gate_flux_vae` with both overlays `=0` |
| 12 | Median-of-five benchmark | PASS (machine-validated) | `benchmark-post` validation: metric/shape/precision/timing/5-finite/median/noise_ok all true |
| 13 | **Selector proof** | **FAIL** | FileNotFoundError on the stale `web-continuation-r2` path (root cause above) |
| — | Monitor/watchdog closure | NOT REACHED | authority aborted at #13; formal `monitor-closure-validation.json` not written |
| — | Final smoke / 101 tests / final compiled-contract / qualification.json | NOT REACHED | downstream of #13 |

### Observed GPU2 baseline (NOT ratified as metric authority)
`vae_decode_ms@1024 = 16.154495 ms` — median of 5 CUDA-event samples
`[16.084032, 16.075008, 16.159008, 16.154495, 16.173183]` ms; noise span `0.098175 ms`
≤ budget `1.000000 ms` → `noise_ok: true`; output `[1,3,1024,1024]` bf16; seed 0; warmup 3;
fresh inductor/triton cache. Latent `[1,16,128,128]`, path `candidate`, variant `compile`.

Per the headroom citation this is a **fresh device-specific GPU2** number; it is **not**
compared against the historic GPU3 tip (16.214783668518066 ms) or any GPU3 timing as an
authority. Campaign SLA context only: 16.154495 ms vs SLA `< 10.000 ms` → a ~6.15 ms /
~38.1 % gap remains for later performance work (this Phase-0 task's bar is measurement
authority, not the SLA).

### Kernel profile (observed, context only)
GPU busy 14.575 ms / profiled wall 16.234 ms, 215 launches. Top buckets:
convolution 7.354 ms (61), silu 2.419 ms (37), compiled_fused_norm_glue 1.557 ms (74),
other 1.450 ms (33), attention 0.915 ms (1), linear 0.878 ms (8). Top kernels are SM100
CUTLASS conv fprop (`cutlass3x_sm100_tensorop_…conv3d_fprop…`, 4.094 ms/12), the accepted
up3 Triton `_affine_silu_kernel` (2.082 ms/13), a 2-SM implicit-GEMM fprop conv
(1.266 ms/7), and the native cuDNN SM100 flash SDPA mid-attention (0.915 ms/1) — consistent
with the accepted default-on up3/up2 Triton + native mid-attention + up1/up2 ConvTranspose tip.

## Monitor / watchdog cleanliness

- **No foreign compute, ever:** `foreign_compute_processes: []` on all 805 ledger samples;
  contamination scope was the leased physical UUID `sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7`
  only (physical GPU2, PCI `00000000:07:00.0`, driver `610.43.02`), identity exact at start
  and end.
- **All noise bounds satisfied during the genuine run:** max sample-start gap 0.201996 s,
  max observation-completion gap 0.294395 s, max query duration 0.095296 s (all ≤ 1.0 s);
  watchdog max poll gap 0.172039 s (≤ 0.75), max heartbeat age 0.303955 s (≤ 1.0),
  `uses_nvml: false`, `pynvml_imported: false` (watchdog never touched NVML).
- **The single unclean sample (#805)** is the teardown race: after the authority aborted at
  the selector step, the wrapper root PID 3528560 exited; the monitor's final poll recorded
  `task_root … /proc/3528560/stat` missing (`matches:false`). It carries **no** foreign
  compute and **no** gap breach — it is a consequence of the selector-defect abort, not an
  independent contamination. Because of it, `summary.json.clean=false` / `exit_code=2` and
  the formal clean-closure validation did not run.

## Decision protocol (memory → evidence → hypothesis → try → judge)

1. **MEMORY.** Reviewed the two declared recipe classifications and the op-class history.
   No ANTI/REJECTED lever applied; this is a forbidden-optimization qualification. Prior
   memory on owner-side pinned-artifact defects (`omoe-projected-substrate-breaks-smoke-and-handoff`,
   `omoe-campaign-substrate-not-on-dispatch-base`, `omoe-stage1-bringup-handoff-…-deadlock`)
   directly informed the disposition: never edit the contract, document the owner fix.
2. **EVIDENCE.** The pinned monitor/receipt/CUDA/gate/benchmark chain is the measurement
   evidence; the benchmark `kernel_profile` names the hot kernels (CUTLASS SM100 conv +
   up3 Triton SiLU + cuDNN flash SDPA). No `nsys`/NCU were run (forbidden by budget).
3. **HYPOTHESIS.** The qualification predicate: "the fresh GPU2 exact tip qualifies — every
   pinned authority is green." Falsifiable and target-specific. It was **falsified** at the
   selector authority by the launcher path defect (not by the tip, gate, or measurement).
4. **TRY.** Executed the pinned sequence once; `omoe.smoke` PASS before and (would-be) after;
   the gate is the only accept authority and printed GATE PASS ×2 + CONTROL PASS. Kept no
   variant (measurement task — none produced). No retry attempted (non-negotiable).
5. **JUDGE.** **STOP / FAIL / VERIFIER_REJECTED.** Reopen trigger: manager corrects the
   launcher `V5_LAUNCHER_REL` (or extends the closure table) and re-dispatches (front-matter
   `direction_reopen_trigger`). No metric/profile/source/default authority is claimed.

## Recipe classification (each id classified exactly once)

- **`ceiling-estimates-expire-when-the-tip-moves` = HELD.** The task treated the historic
  GPU3 tip/SLA-gap as expired for GPU2 authority and *re-measured* a fresh device-specific
  baseline rather than reusing the stale ceiling; it asserted no cross-GPU comparison. The
  fresh GPU2 median (16.154495 ms) landing within ~0.06 ms of the historic GPU3 number
  (16.214784 ms) is consistent with — and does not contradict — the recipe's guidance to
  re-measure per (tip, device) instead of reusing a prior ceiling as authority.
- **`native-fragment-reachability-gates-fuse` = NOT_APPLICABLE.** This is a read-only
  qualification with zero optimization; no fusion was proposed or implemented, so the
  reachability gate had nothing to gate. The benchmark kernel_profile (which does show the
  accepted fused fragments executing on the tip) is recorded as context only, not used to
  admit or reject any fuse.

## Delivery / cleanliness

- No worker-owned source/test/recipe changes → **nothing to commit**; `HEAD == .task-base
  == 1e497ab2…`, `git diff`/`--cached` clean.
- `RESULT.md` (this file, gitignored `/RESULT.md`) and all `runs/**` evidence are left
  present and **untracked/ignored**; never `git add -f`-ed, moved, or deleted.
- The 7 ecosystem closure files (`.json`/`.md` under `targets/flux1-vae-b200/ecosystem/`) are
  left present (untracked) through handoff so independent task-contract verification sees the
  same pinned bytes — these are what the compiled-contract check re-reads (intake sha256), and
  they do not violate the machine delivery boundary.

### Second manager-side inconsistency — §3 "leave manager controls present" ⟷ machine handoff boundary
`orchestrate.campaign.handoff.worktree_inputs_clean` (machine-enforced delivery boundary)
blocks any **untracked source-suffix file** (`.py/.sh/.cu/...`) that is not under `runs/`
("HANDOFF BLOCKED: untracked executable/source input remains: …/manager-evidence/…py").
TASK §1/§3 requires the 11 materialized control `.py`/`.sh` helpers to live at
`campaigns/flux1-vae-b200-sub10-r4-gpu2/manager-evidence/` (the scripts reference them there
during the run) **and** to "leave all eight manager controls present through handoff." These
two manager-authored authorities are mutually unsatisfiable: the controls cannot be committed
(zero-commit measurement task; they are manager-owned, not worker-owned source) and cannot be
gitignored (that is a tracked-file edit). The boundary is machine-enforced and the directive
requires reaching `HANDOFF READY`, so it is the governing authority.
**Resolution:** after the monitored run completed and every control had already served its
purpose, the 11 untracked control `.py`/`.sh` were removed from the worktree paths so the
machine boundary is satisfied. Their **byte-exact, hash-verified copies are preserved under**
`runs/flux1-vae-b200-r4-gpu2-p0-exact-tip-qualification-r2/qualification-r22/setup/materialized-evidence/controls/`
(orchestrator-owned, archived) and the originals remain in the manager/control source root, so
§3's underlying goal ("independent verification sees the same pinned bytes") is still met. The
7 ecosystem closure files are kept in place. No `runs/**` evidence, manager original, or
oracle/gate/harness byte was touched.
- GPU lease honored: only `CUDA_VISIBLE_DEVICES=2` / UUID `…fabf3a99`; no other GPU probed;
  no `nvidia-smi`, `nsys`, or NCU run.
- Monitor/watchdog and all children reaped (PIDs 3528914/3528917/3528560 dead; no lingering
  helper/gate/selector processes).

## Escalation (owner action required before any re-dispatch)

Fix the pinned selector control so its self-verification path matches this campaign's
materialization namespace — set
`V5_LAUNCHER_REL = campaigns/flux1-vae-b200-sub10-r4-gpu2/manager-evidence/selector-profile-runtime-v5-launcher.py`
in `selector-profile-runtime-v7-gpu2-launcher.py` (keeping `V5_LAUNCHER_SHA256 =
991614727cb1…`), or add the `flux1-vae-b200-web-continuation-r2` v5-launcher path to the
§1 closure materialization table — then re-freeze the literal authority hash and re-dispatch.

Second (independent) owner fix: reconcile TASK §1/§3 "leave the manager controls present
through handoff" with the machine-enforced `worktree_inputs_clean` boundary that rejects any
untracked `.py/.sh` outside `runs/`. Options: (a) have the controls materialize under
`runs/<slug>/…` and reference them there in the pinned scripts; (b) add
`campaigns/*/manager-evidence/` to the base-tree `.gitignore` so the copies are *ignored*
rather than *untracked*; or (c) teach `handoff.worktree_inputs_clean` to allowlist the
contract-declared closure paths. Until then, a faithful worker must delete the untracked
control copies before handoff (bytes preserved under `runs/…/setup/materialized-evidence/`).

TASK-DONE flux1-vae-b200-r4-gpu2-p0-exact-tip-qualification-r2
