---
task_contract_version: 2
change_class: measurement
source_change_paths: ""
integration_policy: archive_only
model: BridgeDepth/OMDepth-modelv3
hardware: 1x NVIDIA GeForce RTX 5070 Laptop GPU 8GB WSL2 sm_120
workload: B=1 stereo @1280x720; dataset 20260616train_test_random20; amp fp16; ANE_OMDEPTH_ROOT engine
primary_metric: median_latency_ms_per_pair@1280
metric_direction: lower
benchmark_command: "flock /tmp/ane-rtx5070-gpu.lock -c 'cd \"$ANE_OMDEPTH_ROOT\" && conda run -n ane python scripts/bench_latency.py --data \"$ANE_OMDEPTH_DATA\" --checkpoint \"$ANE_OMDEPTH_CKPT\" --max-width 1280 --precision fp16 --warmup 1 --retain 3 --out runs/OMOE_MEASURE_BENCH --save-disp'"
benchmark_repeats: 3
guardrail_command: "flock /tmp/ane-rtx5070-gpu.lock -c 'cd \"$ANE_OMDEPTH_ROOT\" && conda run -n ane python scripts/check_disp_regression.py --data \"$ANE_OMDEPTH_DATA\" --pred-disp-dir runs/OMOE_MEASURE_BENCH/pred_disp --max-epe-mean 0.95 --max-d1-mean 1.5'"
noise_budget: "5%"
metric_level: L1
cell: omdepth-rtx5070-latency
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: omdepth-p0-gate-bringup
backlog_status: ELIGIBLE
floor_item: "0.1"
recipe_ids: none
direction_id: omdepth-p0-bringup
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: omdepth-modelv3-rtx5070-pp1280
ecosystem_policy_version: 1
optimization_intake_path: targets/omdepth-modelv3-rtx5070-pp1280/ecosystem/intake.json
optimization_intake_sha256: 8dc9db65b068e37757ec46ecc61b29f93a96bb2cb56d051f5015ac0a318a9201
ecosystem_candidate_ids: none
win_bar: "measurement SLA — archive median_ms + GATE/CONTROL only; no e2e WIN claim this task (anchor: prior tip 274ms vs 397ms in ANE_OMDEPTH_ROOT/RESULT.md)"
headroom_citation: "standalone tip evidence in $ANE_OMDEPTH_ROOT/RESULT.md (274ms vs 397ms); this task only re-verifies under omoe.gate_omdepth"
budget_limit: "1 worker session <=3h; measurement only; no source edits"
gate_module: omoe.gate_omdepth
gate_command: "ANE_OMDEPTH_ROOT=/home/anonymous/depth/OMDepth ANE_OMDEPTH_DATA=/home/anonymous/depth/20260616train_test_random20 python -m omoe.gate_omdepth"
precision: fp16
fp8_baseline_attr: ""
---

# TASK: OMDepth P0 — bring the stereo tip under omoe.gate_omdepth

Measurement-only. Do **not** edit OMDepth or omoe product source. Prove the
registered gate + board harness work on this box, then archive numbers.

## 1. Target (fixed)

- Engine: `$ANE_OMDEPTH_ROOT` (BridgeDepth + `modelv3.pth`)
- Hardware: RTX 5070 Laptop 8GB WSL2
- Workload: 20-pair random20 board @1280 fp16
- Gate: `python -m omoe.gate_omdepth` and `--negative-control`
- Bench: OMDepth `scripts/bench_latency.py` (exact command in front matter)

## 2. Procedure

1. Export the three `ANE_OMDEPTH_*` vars from the OBJECTIVE.
2. `conda activate ane`; GPU under `flock /tmp/ane-rtx5070-gpu.lock`.
3. Run faithful gate → expect `GATE PASS`.
4. Run `python -m omoe.gate_omdepth --negative-control` → expect `CONTROL PASS`.
5. Run `benchmark_command` and `guardrail_command`.
6. Write `RESULT.md` with medians, gate lines, and note whether they match the
   standalone tip in `$ANE_OMDEPTH_ROOT/RESULT.md` (do not merge source).
7. Print `TASK-DONE omdepth-rtx5070-p0-gate-bringup`.

## 3. Out of scope

No speedups, no `bridgedepth.py` edits, no campaign merge of the prior WIN.
