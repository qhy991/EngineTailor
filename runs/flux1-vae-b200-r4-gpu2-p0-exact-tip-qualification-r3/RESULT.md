---
slug: flux1-vae-b200-r4-gpu2-p0-exact-tip-qualification-r3
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 16.054880142211914
metric_after: 16.054880142211914
metric_direction: lower
sla_target: 10.000
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: flux-vae-sub10-r4-gpu2-p0-exact-tip-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: On physical GPU2 (B200 SM100, UUID sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7, PCI 00000000:07:00.0), the accepted default-on tip decodes the fixed B=1 1024px FLUX.1 VAE workload at a fresh median vae_decode_ms=16.054880142211914 under a clean continuous NVML monitor + non-NVML watchdog; this is the campaign's first GPU2 measurement authority and sits 6.054880 ms above the <10.000 ms SLA, so the current tip does not meet the campaign SLA on GPU2.
direction_evidence: RESULT.md,runs/flux1-vae-b200-r4-gpu2-p0-exact-tip-qualification-r3/qualification-r22/qualification.json,runs/flux1-vae-b200-r4-gpu2-p0-exact-tip-qualification-r3/qualification-r22/evidence/benchmark-result.json,runs/flux1-vae-b200-r4-gpu2-p0-exact-tip-qualification-r3/evidence/selector-profile.json,runs/flux1-vae-b200-r4-gpu2-p0-exact-tip-qualification-r3/qualification-r22/monitor/summary.json,runs/flux1-vae-b200-r4-gpu2-p0-exact-tip-qualification-r3/qualification-r22/monitor/watchdog-summary.json
direction_reopen_trigger: A manager-approved optimization direction targeting the up1/up2/up3 or mid-attention fragments on this GPU2 baseline, or a new intake admitting a reachable fuse candidate, reopens optimization on target flux1-vae-b200-sub10-r4-gpu2.
summary: Fresh GPU2 (B200 SM100) Phase-0 measurement authority established — accepted default-on tip median vae_decode_ms=16.054880142211914 ms with all gates/controls/monitor/watchdog/selector green and zero source or tracked change.
---

# R4 GPU2 exact-tip FLUX VAE selector qualification — RESULT

## Verdict

**STOP / TESTED_STOP / MEASURED_STOP.** This is a `change_class: measurement`,
`integration_policy: archive_only` Phase-0 task. It establishes the campaign's
first **physical-GPU2** measurement authority for the accepted default-on tip at
immutable base `1e497ab21b1f64cd4f4112d7708c5540aecccade`. No optimization was
implemented, benchmarked, or recommended; no tracked change or commit was made
(`source_change_paths: []`, `zero commits`). The Phase-0 **measurement-authority
win_bar** (immutable exact tip, faithful GATE PASS, negative CONTROL PASS,
rollback GATE PASS, valid median-of-five, clean continuous monitor/watchdog,
positive formal-CUDA child observation, complete selector proof) is fully met.
`win_bar_met: false` refers to the *campaign performance bar* (>=5% e2e or >=1 ms,
final SLA `vae_decode_ms < 10.000`), which is a later optimization phase and is
not this task's acceptance.

## Decision protocol (memory → evidence → hypothesis → try → judge)

1. **MEMORY.** Contract declares `change_class: measurement`, `archive_only`,
   `source_change_paths: []`, floor `0.2`, phase `correctness_baseline`. The
   directive forbids implementing/retrieving/benchmarking/recommending an
   optimization. Recipes are restricted to the two declared ids. → No lever to
   choose; the task is a faithful read-only qualification.
2. **EVIDENCE.** Dispatch authority: manager quiet-window redispatch-r3
   (`f548358e…`), rematerialization static audit (`5c6ca601…`), bootstrap
   handoff, and the byte-identical R3→R4 literal rematerialization. All pinned
   source hashes verified before execution; all destinations were initially
   absent.
3. **HYPOTHESIS.** None — measurement task. No falsifiable speedup claim is
   admissible under `archive_only`.
4. **TRY.** One persistent root shell: file-only setup → direct-NVML monitor +
   independent watchdog readiness → sourced the pinned
   `r4-gpu2-r3-literal-phase0-authority.sh` (sha `c9b942ba…`) exactly once. It
   drove every receipt/contract/CUDA/smoke/test/gate/benchmark/selector/closure
   command in registered order and printed `R22 LITERAL AUTHORITY PASS`.
5. **JUDGE.** Entire fresh sequence green under a zero-violation monitor →
   `STOP / TESTED_STOP / MEASURED_STOP`, gate `PASS`, default off,
   before=after=fresh GPU2 median, `metric_profile_authority: true`.

## Measurement evidence (all under a live, clean GPU2 monitor/watchdog)

- **Compiled contract (manager-main):** PASS pre and post (initial + final),
  strict v2, `cd $HOME/Agents-Native-Engine`.
- **Environment origin + vendor probe:** PASS — python
  `$HOME/.venvs/omoe-flux-r2-runtime/bin/python`, py3.12,
  torch 2.11.0+cu130, cuda 13.0, triton 3.6.0, diffusers 0.39.0, pytest 9.0.2,
  cudnn-frontend 1.26.0, cudnn-backend 91900; `omoe` resolved inside the
  worktree. (Benign `cuDNN Frontend` "multiple libcudart" warning; strict origin
  check still passed.)
- **Formal CUDA positive control:** device `NVIDIA B200`, compute capability
  `[10, 0]`, `CUDA_VISIBLE_DEVICES=2`, output bf16 [64,64], finite,
  synchronized, held 2.0 s; observed by the monitor as an in-tree descendant for
  `matching_sample_count=14`, `clean=true`.
- **Smoke:** `SMOKE PASS` (initial and final).
- **Focused tests:** `101 passed` (initial and final).
- **Accepted gate (`ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1 ANE_FLUX_VAE_UP2_GN=1`):**
  `GATE PASS` — candidate agreement rel-L2 `7.087255e-03` ≤ `8.0e-03`,
  cosine `0.999975085`; independent Diffusers reload rel-L2 `0.0`; 244
  parameter/buffer tensors untouched.
- **Convicted negative control:** `CONTROL PASS` — control correctly convicted by
  the faithful bar (rel-L2 `1.458806e+00`, cosine `-0.068038389`).
- **Rollback gate (both overlays `=0`):** `GATE PASS` — default-off path remains
  correct.
- **Literal median-of-five benchmark** (`--res 1024 --repeats 5 --path candidate
  --variant compile --profile`, CUDA-event timing):
  - samples_ms = [16.030624389648438, 16.029567718505860, 16.054880142211914,
    16.119199752807617, 16.163616180419922]
  - **median vae_decode_ms = 16.054880142211914**, latent [1,16,128,128] →
    output [1,3,1024,1024], bf16, `noise_ok: true` (span 0.134 ms ≤
    max(1 ms, 2% of median)).
- **Selector:** `SELECTOR PROFILE PASS`, two-arm profile
  (`flux-vae-selector-two-arm-profile-v1`) written to
  `runs/<slug>/evidence/selector-profile.json`; both overlays ON; up3/up2 arms
  and up2 differential recorded — the reachable native upsample fragments on the
  tip path.
- **Monitor closure:** clean=true, exit 0, `final_device_identity_exact=true`,
  physical GPU2, `sample_count=995`, `violation_sample_count=0`,
  `watchdog_violation_observed=false`, stop sentinel observed; max start-gap
  0.379657 s, max completion-gap 0.379961 s, max query-duration 0.083395 s (all
  ≤ 1.0 s). Ledger sha256 `d0e5066b…`.
- **Watchdog closure:** clean=true, exit 0, `violation=null`,
  `uses_nvml=false`, `pynvml_imported=false`, `poll_count=1806`, max poll-gap
  0.461371 s (≤ 0.75 s), max heartbeat-age 0.265637 s (≤ 1.0 s), stop observed.
- **qualification.json:** `flux-vae-r22-exact-tip-qualification-v1`,
  `base_commit=1e497ab…`, `metric_profile_authority: true`.
- **Git inventory:** `HEAD == .task-base == 1e497ab…`; porcelain
  `--untracked-files=no` empty; `git diff` and `git diff --cached` clean. The 7
  ecosystem-closure files and all manager controls are present as untracked
  materializations with the pinned bytes for independent verification.

## No cross-device comparison

Per the headroom citation, the historic **GPU3** tip 16.214783668518066 ms and
its 38.328% SLA gap are context only, not GPU2 comparison authority. The R22
median 16.054880142211914 ms is a **fresh device-specific GPU2 baseline**; it is
**not** compared against any GPU3 or R19 timing. `metric_before == metric_after`
because nothing changed — this is the measured value of the unchanged default-on
tip on GPU2.

## Recipe classifications (both declared ids, each exactly once)

- **`ceiling-estimates-expire-when-the-tip-moves` = HELD.** The prior GPU3 tip
  ceiling/SLA-gap estimate was explicitly refused as GPU2 authority; the task
  required and produced a fresh device-specific GPU2 median. The ceiling estimate
  expired when the tip moved (GPU3 → GPU2), exactly as the recipe warns; a fresh
  measurement was mandatory and was taken.
- **`native-fragment-reachability-gates-fuse` = HELD.** The intake
  (`selected_candidate_ids: []`) admitted no fuse: its risk record states both
  exact upsampler closures already execute named CUTLASS SM100 convolution
  kernels and that official sources expose no nearest-resize producer fused into
  convolution. The selector two-arm profile corroborates this — the reachable
  native fragments (up3/up2 Triton, up1/up2 ConvTranspose, native SM100
  mid-attention) are already on the tip path. Reachability therefore gated the
  fuse decision (nothing admissible), as the recipe states. (This Phase-0
  measurement implemented no fuse; the support is the selector reachability proof
  plus the intake risk record, not a new fuse trial.)

## Reported, not self-dispatched

The intake admits three third-party candidates as bounded trials, none selected:
NVIDIA CUTLASS (`9d79de09…`, plausible), PyTorch 2.11 Inductor (`70d99e99…`,
compatible), Triton 3.6.0 (`7c56a5e4…`, compatible). Any future admission or
optimization direction on this GPU2 baseline is the manager's call
(see `direction_reopen_trigger`); this worker does not self-dispatch it.

TASK-DONE flux1-vae-b200-r4-gpu2-p0-exact-tip-qualification-r3
