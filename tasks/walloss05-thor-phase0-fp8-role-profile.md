---
task_contract_version: 2
change_class: measurement
source_change_paths: ""
integration_policy: archive_only
model: "x-square-robot/wall-oss-0.5 at revision b7dc23a82dbf70a65859c9fdd596703234597028 via owner-reviewed Thor pin c354103"
hardware: "one NVIDIA Jetson AGX Thor, sm_110, leased GPU 0, dependency-closed stock image sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5 plus read-only qwen_vl_utils 0.0.11 and torchdiffeq 0.2.5 overlays"
workload: "B=1, face_view plus right_wrist_view at 448x448, H=32, D=26, exactly ten flow steps, accepted fused_rmsnorm BF16 denominator, TF32 off; profile V/L/A projection roles and exact-shape FP8 feasibility without integrating a candidate"
primary_metric: "profiled_projection_gpu_busy_ms_per_action_chunk"
metric_direction: "higher"
benchmark_command: "flock /mnt/users/wangxiaojian/shared/thor-gpu.lock env PYTHONPATH=/home/wwxq/Projects/users/wwxq/ane-walloss05-thor-phase0-fp8-role-profile:/mnt/users/caozhisen/wall-x ANE_MODEL_DIR=/mnt/models/wall-oss-0.5 ANE_WALLX_ROOT=/mnt/users/caozhisen/wall-x ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.profile_walloss"
benchmark_repeats: 3
guardrail_command: "flock /mnt/users/wangxiaojian/shared/thor-gpu.lock env PYTHONPATH=/mnt/users/caozhisen/wall-x ANE_MODEL_DIR=/mnt/models/wall-oss-0.5 ANE_WALLX_ROOT=/mnt/users/caozhisen/wall-x ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss --negative-control"
noise_budget: "one quiet Thor; no foreign compute process; profile_walloss two warmups plus three synchronized wall samples and one labeled Kineto pass; exact-shape microbench reports synchronized median with warmup and iteration counts; one retry only for documented contention or profiler infrastructure interruption"
metric_level: L2
cell: "15"
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: WALL-THOR-P0-FP8-PROFILE
backlog_status: ELIGIBLE
floor_item: "0.3"
recipe_ids: "prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun,prefill-fp8-triton-fused-act-quant,prefill-fp8-role-widen-unblocked-by-triton-actquant"
direction_id: "thor-phase0-fp8-role-profile"
direction_policy_version: 1
win_bar: "Phase-0 FP8 attribution SLA: publish a quiet stage/role/kernel census for the exact Thor board, enumerate reached V/L/A linear shapes and call counts, functionally probe stock torch._scaled_mm plus the in-repo Triton activation quant on SM110, and conservatively identify either at least one integrated FP8 candidate with projected recoverable share >=5% e2e or >=1 ms or a measured mechanism that closes the FP8 backend frontier"
headroom_citation: "runs/walloss05-thor-phase0-runtime-closure-bf16/RESULT.md independently establishes the accepted fused BF16 denominator at 610.316370 ms versus the objective's external 70-72 ms FP8 ambition, leaving 538.3 ms / 88.2% total target gap; this measurement task is required to replace that broad gap with a calibrated Thor V/L/A projection share before any FP8 code task"
budget_limit: "one read-only Codex max-effort non-Fast worker, <=4h wall, zero source/package/image-layer/overlay/container/external-checkout/checkpoint edits, one faithful gate and control, one profile_walloss run, one reached-linear shape/call census, and at most one exact-shape BF16-vs-rowwise-FP8 microbench portfolio; no integrated FP8 candidate, graph capture, source patch, ncu campaign, mizar import, or judge/oracle/benchmark/profile semantic change"
gate_module: omoe.gate_walloss
gate_command: "env PYTHONPATH=/mnt/users/caozhisen/wall-x ANE_MODEL_DIR=/mnt/models/wall-oss-0.5 ANE_WALLX_ROOT=/mnt/users/caozhisen/wall-x ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss"
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Attribute Thor projection headroom and qualify the first FP8 backend seam

Read `.task-contract.json` first, then the campaign OBJECTIVE and PLAN,
`runs/walloss05-thor-phase0-runtime-closure-bf16/RESULT.md`,
`manager-evidence/vendor-env.md`, `manager-evidence/memory-classification.md`,
`omoe/backends/fp8_gemm.py`, `omoe/profile_walloss.py`, and all three declared
recipes.

The dependency-closed Thor runtime is now independently qualified. Its accepted
BF16 board is `632.667541 ms` eager and `610.316370 ms` fused-RMSNorm, with the
unchanged continuous-action gate and negative control green. The ~70--72 ms
FP8 number is an external ambition, not a same-harness profile. This task must
measure where Thor time actually goes and whether the already-landed
Torch/Triton rowwise FP8 seam is executable and faster at reached Wall-OSS
shapes. Do not write or integrate an FP8 model path here.

## Fixed execution boundary

- Keep report writing in this host task worktree. Run every Python, test,
  smoke, model, CUDA, profiler, microbenchmark, and `nvidia-smi` command in the
  already-running container `ane-walloss05-thor-runtime`.
- The worktree is visible inside the container at:

  `/home/wwxq/Projects/users/wwxq/ane-walloss05-thor-phase0-fp8-role-profile`

  Use `docker exec --user 1000:1000` and pass:

  ```text
  HOME=/tmp/ane-walloss05-thor-fp8/container-home
  PYTHONPATH=/home/wwxq/Projects/users/wwxq/ane-walloss05-thor-phase0-fp8-role-profile:/mnt/users/caozhisen/wall-x
  ANE_MODEL_DIR=/mnt/models/wall-oss-0.5
  ANE_WALLX_ROOT=/mnt/users/caozhisen/wall-x
  CUDA_VISIBLE_DEVICES=0
  TMPDIR=/tmp/ane-walloss05-thor-fp8
  ```

- Do not start, stop, restart, exec as root, modify, install into, or copy
  files into the container. Do not modify source, the two overlays, shared
  venv, Wall-X checkout, checkpoint, site-packages, image, mounts, container
  layer, oracle, gate, benchmark, or profiler.
- Every GPU/model command must hold
  `/mnt/users/wangxiaojian/shared/thor-gpu.lock`; the campaign lease separately
  holds `/tmp/ane-b200-gpu-0.lock`.
- Do not copy, import, inspect, or reimplement mizar-robo code.
- Inspect `nvidia-smi pmon` before each gate, profile, or microbenchmark. If no
  quiet window occurs within four hours, STOP `GPU_CONTENTION`.

## Required sequence

Keep `RESULT.md` and raw `evidence/` untracked.

1. Verify the exact image, both read-only overlay manifests, Wall-X,
   checkpoint/sidecar, Torch/CUDA/SM110, TF32-off target path, locks, and quiet
   process census from the accepted Phase-0 board. Run focused loader tests and
   `python -m omoe.smoke`.
2. Run the exact faithful gate once and exact negative control once under the
   shared lock. Both must pass before profiling; record the continuous-action
   rel-L2, cosine, max-abs, paths, and shape.
3. Create an untracked directory `evidence/profile-root`. Execute the exact
   front-matter benchmark command from that directory, so the profiler's
   hard-coded relative artifacts land under:

   `evidence/profile-root/runs/walloss05-b200-omoe-bringup/`

   Preserve the JSON and trace. Report three synchronized wall samples,
   summed kernel GPU busy, wall gap, launch/correlation counts, stage table,
   flow-step table, action projection-role table, and top kernels. Do not
   relabel its official-eager measurement as the fused denominator; use the
   already verified 610.316370 ms fused board only when projecting e2e share.
4. In an untracked evidence helper, instrument one additional inference only
   as needed to enumerate every reached `torch.nn.Linear` projection grouped
   into vision, language/prefix, and action roles. Record module names,
   `(M,K,N)`, dtype, call count, and total input rows per action chunk. Hooks
   must be process-local and fully restored. Do not mutate weights or retain a
   patch on the model.
5. Reuse `omoe/backends/fp8_gemm.py`. First verify stock
   `torch._scaled_mm` and its rowwise E4M3 path execute on SM110. Then
   microbenchmark only representative reached shape buckets using actual-shape
   BF16 inputs and weights:

   - BF16 `torch.nn.functional.linear`;
   - one-time per-output-channel FP8 weight quant plus per-row activation
     quant and `torch._scaled_mm` BF16 output;
   - the in-repo Triton activation quant selected when `sgl_kernel` is absent.

   Keep weight preparation outside timing. Include activation quant in the FP8
   hot-path timing, synchronize, report warmups/iterations/median, numerical
   cosine/max-abs as exploratory diagnostics, and name the actual selected
   backend. DeepGEMM, sgl-kernel, FlashInfer, and SGLang remain absent; do not
   install or silently substitute them.
6. Combine measured call counts, role GPU time, and exact-shape speed ratios
   into a conservative recoverable-ms projection against the accepted
   `610.316370 ms` fused denominator. Avoid double-counting overlapping role,
   stage, or kernel totals. Rank at most three candidate scopes:

   - cheapest whole role whose projection clears `>=5%` e2e or `>=1 ms`;
   - a role/layer mask only as a correctness fallback, not as presumed safety;
   - broader V/L/A composition only if each constituent exact shape is faster.

   Every candidate is a proposal for the manager, not a worker dispatch.
7. Run smoke again and prove branch/source/runtime closure unchanged. Create
   one empty provenance commit:

   `git commit --allow-empty -m "measure: profile Thor Wall-OSS FP8 roles"`

8. Write `RESULT.md`, run worker handoff, and finish only after
   `HANDOFF READY`.

## Verdict and direction contract

- Expected successful result is `verdict: STOP`, `gate: PASS`,
  `default_on: false`, `win_bar_met: false`, `strategic_merge: false`,
  `stop_reason: MEASUREMENT_COMPLETE`.
- Set `metric_name: profiled_projection_gpu_busy_ms_per_action_chunk` and put
  the measured non-double-counted projection-role GPU milliseconds in both
  `metric_before` and `metric_after`; report shares and speedups separately.
- Successful direction fields:
  `direction_id: thor-phase0-fp8-role-profile`,
  `direction_outcome: TESTED_STOP`,
  `direction_reason_code: MEASURED_STOP`,
  a falsifiable conclusion naming the measured FP8 candidate scope or measured
  backend closure, and `direction_evidence: RESULT.md` plus raw JSON paths.
- Use `FAIL / TESTED_FAIL / CORRECTNESS_FAIL` for red gate/smoke/provenance.
  Use `STOP / PARKED / DEPENDENCY_UNAVAILABLE` with a concrete owner/runtime
  reopen trigger only if stock SM110 cannot execute any legal FP8 backend.
- Classify every declared recipe exactly once from the observed Thor
  mechanism. Do not draft a recipe unless this target supplies a genuinely
  new transferable mechanism beyond those four recipes.

Finish with the exact final non-empty line:

`TASK-DONE walloss05-thor-phase0-fp8-role-profile`
