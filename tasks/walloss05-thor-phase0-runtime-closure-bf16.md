---
task_contract_version: 2
change_class: measurement
source_change_paths: ""
integration_policy: archive_only
model: "x-square-robot/wall-oss-0.5 at revision b7dc23a82dbf70a65859c9fdd596703234597028 via owner-reviewed Thor pin c354103"
hardware: "one NVIDIA Jetson AGX Thor, sm_110, leased GPU 0, stock image sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5 plus read-only qwen_vl_utils 0.0.11 manifest sha256:6f3344161a123a1cfef8fe308b7a88346ec18b0a32c07de723c2282a56bca776 and torchdiffeq 0.2.5 manifest sha256:488c55676eba7091375b9e81a2be8a6389f217ce4204a3a9c6ed853ee49b0526"
workload: "B=1, face_view plus right_wrist_view at 448x448, H=32, D=26, exactly ten flow steps, BF16 eager oracle and fused_rmsnorm candidate, TF32 off"
primary_metric: "bf16_fused_rmsnorm_e2e_action_chunk_ms"
metric_direction: "lower"
benchmark_command: "flock /mnt/users/wangxiaojian/shared/thor-gpu.lock env PYTHONPATH=/mnt/users/caozhisen/wall-x ANE_MODEL_DIR=/mnt/models/wall-oss-0.5 ANE_WALLX_ROOT=/mnt/users/caozhisen/wall-x ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.bench_walloss --candidate --variant fused_rmsnorm --out evidence/bf16-runtime-closure-fused-rmsnorm.json"
benchmark_repeats: 5
guardrail_command: "flock /mnt/users/wangxiaojian/shared/thor-gpu.lock env PYTHONPATH=/mnt/users/caozhisen/wall-x ANE_MODEL_DIR=/mnt/models/wall-oss-0.5 ANE_WALLX_ROOT=/mnt/users/caozhisen/wall-x ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss --negative-control"
noise_budget: "one quiet Thor; no foreign compute process; two warmups and all five synchronized samples retained for each path; no outlier removal; one complete retry only for documented foreign-GPU contention or infrastructure interruption"
metric_level: L2
cell: "15"
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: WALL-THOR-P0-PIN
backlog_status: ELIGIBLE
floor_item: "0.2"
recipe_ids: "rmsnorm-fused-kernel-substitution,fixed-contract-vla-megagraph-ladder"
direction_id: "thor-phase0-container-bf16"
direction_policy_version: 1
win_bar: "Phase-0 runtime-closure admission SLA: exact image, both read-only overlays, FlashAttention, Wall-X, checkpoint, and sidecar identities verify; unchanged gate_walloss prints GATE PASS; its mechanically derived negative control prints CONTROL PASS; and quiet median-of-5 eager-oracle plus fused_rmsnorm BF16 denominators are recorded without source, package, image-layer, overlay, container-state, or judge mutation"
headroom_citation: "events 73-76, runs/walloss05-thor-phase0-overlay-bf16/RESULT.md, and campaigns/walloss05-thor-fp8/manager-evidence/phase0-dependency-closure-replan.md show absent torchdiffeq blocks 100% of model construction, gate, control, and timing admission; the exact read-only overlay plus complete declared-requirements reachability audit flips that precondition and passes full model-module imports, reachable API imports, all 11 loader tests, and smoke"
budget_limit: "one read-only Codex max-effort non-Fast worker, <=5h wall, zero source/package/image-layer/overlay/container/external-checkout/checkpoint changes, one image-plus-two-overlay manifest, one declared-requirements audit, one focused CPU suite, smoke before and after, one faithful gate, one negative control, one eager benchmark and one fused_rmsnorm benchmark; no FP8 candidate, repair, graph/profile candidate, mizar import, retry except documented foreign contention, or gate/oracle/benchmark/harness change; any new dependency/API blocker parks this runtime direction"
gate_module: omoe.gate_walloss
gate_command: "env PYTHONPATH=/mnt/users/caozhisen/wall-x ANE_MODEL_DIR=/mnt/models/wall-oss-0.5 ANE_WALLX_ROOT=/mnt/users/caozhisen/wall-x ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss"
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Qualify the dependency-closed Thor runtime and publish BF16 denominators

Read `.task-contract.json` first, then the campaign OBJECTIVE and PLAN,
`manager-evidence/owner-landing-review.md`,
`manager-evidence/flash-attn-runtime-audit.md`,
`manager-evidence/qwen-vl-runtime-audit.md`,
`manager-evidence/phase0-dependency-closure-replan.md`, the three prior
archived Phase-0 RESULTs, and both declared recipes.

The source/checkpoint pin is already owner-reviewed. Three read-only attempts
stopped successively on absent FlashAttention, absent `qwen_vl_utils`, and
absent `torchdiffeq`, always before model construction. The manager has now
audited every declared Wall-X requirement and added the exact pure-Python
`torchdiffeq==0.2.5` dependency as a second hash-pinned read-only overlay. This
is one final fresh gate-first admission task, not a replay under an unchanged
precondition.

## Fixed execution boundary

- Keep report writing in this host task worktree. Run every Python, test,
  smoke, model, CUDA, and `nvidia-smi` command in the already-running container
  `ane-walloss05-thor-runtime`.
- The worktree is visible inside the container at the identical host path:

  `/home/wwxq/Projects/users/wwxq/ane-walloss05-thor-phase0-runtime-closure-bf16`

  Use `docker exec --user 1000:1000 --workdir` with that exact path and pass:

  ```text
  HOME=/tmp/ane-walloss05-thor-fp8/container-home
  PYTHONPATH=/mnt/users/caozhisen/wall-x
  ANE_MODEL_DIR=/mnt/models/wall-oss-0.5
  ANE_WALLX_ROOT=/mnt/users/caozhisen/wall-x
  CUDA_VISIBLE_DEVICES=0
  TMPDIR=/tmp/ane-walloss05-thor-fp8
  ```

- Do not start, stop, restart, exec as root, modify, install into, or copy
  files into the container. Do not modify either overlay, the shared host
  venv, Wall-X checkout, checkpoint, site-packages, image, mounts, or container
  writable layer.
- Every GPU/model command inside the container must hold
  `/mnt/users/wangxiaojian/shared/thor-gpu.lock`. The campaign lease separately
  holds `/tmp/ane-b200-gpu-0.lock`. The deterministic supervisor uses the same
  image, overlays, worktree path, and locks.
- Do not copy, import, inspect, or reimplement mizar-robo code.
- Before every gate or timed command, inspect `nvidia-smi pmon`. Do not run
  during foreign compute. If no quiet window occurs within five hours, STOP
  `GPU_CONTENTION` without a latency claim.

## Required sequence

Keep `RESULT.md` and raw `evidence/` untracked.

1. Record task base/HEAD; container and immutable image IDs; UID/GID; all
   mounts and RW flags; Python/Torch/CUDA/GPU; FlashAttention version and the
   three manager-pinned hashes; Wall-X HEAD/closure; checkpoint/sidecar
   manifest; TF32 flags; lock inodes; and GPU process census.
2. Recompute both canonical sorted relative-path file-hash manifests:

   - seven-file `qwen_vl_utils` aggregate
     `6f3344161a123a1cfef8fe308b7a88346ec18b0a32c07de723c2282a56bca776`;
     require `qwen-vl-utils==0.0.11`, payload hashes
     `a0c454a56f2ba478731013afe1ba5d5d9caff652fe0ce51be1c315476e5c7905`
     and
     `77a14dda7d6f3ddf1a1280c75d14f3424155d409296accdee8fb7ebbe883866e`;
   - 24-file `torchdiffeq` aggregate
     `488c55676eba7091375b9e81a2be8a6389f217ce4204a3a9c6ed853ee49b0526`;
     require `torchdiffeq==0.2.5`, payload hashes
     `9092b253060d186b00846d00ff260b6dec72f9fe7e0a9aa0d5bbf87e7c45dcd9`
     and
     `fe10e0df2967f17670b971f25ebb322f2a84ed84909d5dc32e3949f5d703fca5`.

   Require all four overlay mounts read-only, `odeint` callable, both full Qwen
   model modules importable, and adapter registry exactly `['qwen2_5']`.
3. Reproduce the manager's complete declared-requirements table. Confirm
   distribution versions, zero `torchaudio` source imports, no `accelerate`
   imports, and successful directly reachable PEFT, SciPy, and Transformers
   API imports. Any new dependency/API incompatibility terminates this task;
   do not repair it.
4. Inside the container/worktree run:

   `python -m pytest -q -p no:cacheprovider tests/test_loader_walloss_thor.py`

   Require all 11 tests to pass, then run `python -m omoe.smoke`.
5. Run `python scripts/probe_vendor_env.py --require` with the exact target
   environment and preserve output/status. Missing FlashInfer, DeepGEMM,
   sgl-kernel, or a separately packaged Triton remains an inventory skip for
   this BF16 task. Drift in image, overlays, Torch/CUDA/device, working
   FlashAttention, source, checkpoint, or sidecar blocks it.
6. On a quiet GPU under the shared lock, execute the exact front-matter
   faithful command once. Require exactly one `GATE PASS`. Record oracle exact
   self-consistency, rel-L2, cosine, max-abs, shapes, manifests, attention
   backend, TF32 state, and oracle/candidate paths.
7. Only after the faithful gate passes, execute the exact front-matter negative
   control once under the same conditions. Require exactly one `CONTROL PASS`.
8. Only after gate and control pass, run the unchanged eager-oracle benchmark:

   `flock /mnt/users/wangxiaojian/shared/thor-gpu.lock env PYTHONPATH=/mnt/users/caozhisen/wall-x ANE_MODEL_DIR=/mnt/models/wall-oss-0.5 ANE_WALLX_ROOT=/mnt/users/caozhisen/wall-x python -m omoe.bench_walloss --out evidence/bf16-runtime-closure-eager-oracle.json`

   Then run the exact front-matter fused-RMSNorm benchmark. Retain all fixed
   warmups/samples, median/min/max, load time, output metadata, identities, and
   GPU state. These are denominators, not a speedup claim.
9. Run container smoke again. Prove the task branch, main repo, Wall-X imported
   closure, checkpoint, both overlays, image packages, and container writable
   layer are unchanged. Create one empty provenance commit:

   `git commit --allow-empty -m "measure: qualify Thor runtime dependency closure"`

10. Write `RESULT.md`, run worker handoff, and finish only after
    `HANDOFF READY`.

## Verdict and direction contract

- Expected successful measurement result: `verdict: STOP`, `gate: PASS`,
  `default_on: false`, `win_bar_met: false`, `strategic_merge: false`,
  `stop_reason: MEASUREMENT_COMPLETE`. Put the fresh fused-RMSNorm median in
  both `metric_before` and `metric_after`; report the eager median separately.
  This is an archive-only Phase-0 floor measurement, not a rejected speed
  candidate.
- Successful direction fields:
  `direction_id: thor-phase0-container-bf16`,
  `direction_outcome: TESTED_STOP`,
  `direction_reason_code: MEASURED_STOP`,
  `direction_reason: exact stock-image plus both hash-pinned read-only overlays independently qualifies the unchanged Thor BF16 gate, control, and baseline board`,
  `direction_evidence: RESULT.md`.
- Use `FAIL / TESTED_FAIL / CORRECTNESS_FAIL` if the model constructs but
  smoke, faithful gate, control, provenance, or output invariants are red.
- If another dependency or API-compatibility blocker appears before model
  construction, use `FAIL`, `gate: FAIL`, `direction_outcome: PARKED`,
  `direction_reason_code: DEPENDENCY_UNAVAILABLE`, and the concrete reopen
  trigger that an owner supplies one immutable, fully dependency-closed runtime
  image. Do not propose or build a third overlay.
- Classify both recipe ids exactly once as `HELD` only if the gate and BF16
  denominator complete. Otherwise classify from the observed mechanism.

Finish with the exact final non-empty line:

`TASK-DONE walloss05-thor-phase0-runtime-closure-bf16`
