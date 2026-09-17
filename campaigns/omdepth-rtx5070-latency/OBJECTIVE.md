# OBJECTIVE — OMDepth / BridgeDepth stereo latency on RTX 5070 Laptop

Copy-ready objective for `orchestrate.campaign.cli init`. Uses **omoe's campaign
methodology** (floor + WIN bar + registered gate + backlog) while the runtime
substrate is the external OMDepth checkout (BridgeDepth ICCV 2025 + `modelv3.pth`),
not the LLM tip decoder.

---

## Target

| Field | Value |
|---|---|
| Model | BridgeDepth / OMDepth `modelv3.pth` (ConvNeXt stereo + DINOv2 ViT-L mono) |
| Engine root | `$ANE_OMDEPTH_ROOT` (default `/home/anonymous/depth/OMDepth`) |
| Hardware | 1× NVIDIA GeForce RTX 5070 Laptop 8GB (WSL2, sm_120) |
| Env | conda `ane` + flock `/tmp/ane-rtx5070-gpu.lock` |
| Dataset | `/home/anonymous/depth/20260616train_test_random20` (20 stereo pairs + disp/mask) |
| Acceptance gate | `python -m omoe.gate_omdepth` (+ `--negative-control`) |

## Goal (one sentence)

Own B=1 stereo **median ms/pair @1280 fp16** under a registered omoe gate, keep
EPE/D1 on the random20 board, and continue from the already-measured compile tip
without silently drifting off the OMDepth production path.

## Success metrics

1. **Primary:** median CUDA-synchronized ms/pair @1280 fp16 on the 20-pair board
   (`scripts/bench_latency.py` inside `$ANE_OMDEPTH_ROOT`, warmup≥1, retain≥3).
2. **Quality guardrail:** `omoe.gate_omdepth` GATE PASS + CONTROL PASS; board mean
   EPE ≤ 0.95 px and D1 ≤ 1.5% vs disp GT under mask.
3. **Production path:** at least one measurement task must also time
   `infer_depth_tif.py` e2e (depth TIFF path) so tip claims are not harness-only.
4. **WIN bar:** ≥5% e2e on primary vs the immutable dispatch baseline (or an
   explicit SLA). Existing standalone tip (~274 ms vs ~397 ms) is **evidence**,
   not an automatic campaign merge — re-verify under this gate first.

## Budget

| Knob | Value |
|---|---|
| max_parallel_workers | 1 (single 8GB GPU + flock) |
| max_tasks | 8 |
| max_wall_hours | 24 |
| min_e2e_gain for WIN | ≥5% on primary |
| max_consecutive STOP | 3 → saturation |

## Floor starting phase

**Phase 0 bring-up:** register env, run `omoe.gate_omdepth` + CONTROL, pin baseline
board numbers under omoe RESULT archival.
Then Phase 1: production-path e2e timing (`infer_depth_tif`) vs `bench_latency`.
Then Phase 2+: further levers only with profile headroom citation.

## Explicit out of scope

- Retraining `modelv3.pth` / changing stereo geometry for accuracy chasing
- Mixing LLM tip rows into this board
- Editing omoe LLM oracle paths (`_full_attn`, GDN, etc.)

## Required env for every worker

```bash
export ANE_OMDEPTH_ROOT=/home/anonymous/depth/OMDepth
export ANE_OMDEPTH_DATA=/home/anonymous/depth/20260616train_test_random20
export ANE_OMDEPTH_CKPT=$ANE_OMDEPTH_ROOT/checkpoints/modelv3.pth
conda activate ane
# every GPU command:
flock /tmp/ane-rtx5070-gpu.lock -c '...'
```
