# OMDepth ↔ omoe bring-up

OMDepth is an **external engine** (like Pi05/mizar). omoe owns the campaign
loop, registered gate, and RESULT archival; `$ANE_OMDEPTH_ROOT` owns the
BridgeDepth code + `modelv3.pth`.

## 0. One-time env

```bash
export ANE_OMDEPTH_ROOT=/home/anonymous/depth/OMDepth
export ANE_OMDEPTH_DATA=/home/anonymous/depth/20260616train_test_random20
export ANE_OMDEPTH_CKPT=$ANE_OMDEPTH_ROOT/checkpoints/modelv3.pth
conda activate ane
```

## 1. Gate smoke (before campaign)

```bash
cd /home/anonymous/omoe
PYTHONPATH=. flock /tmp/ane-rtx5070-gpu.lock -c \
  'ANE_OMDEPTH_ROOT=/home/anonymous/depth/OMDepth \
   ANE_OMDEPTH_DATA=/home/anonymous/depth/20260616train_test_random20 \
   python -m omoe.models.omdepth.gate'
# expect: GATE PASS

PYTHONPATH=. flock /tmp/ane-rtx5070-gpu.lock -c \
  'ANE_OMDEPTH_ROOT=/home/anonymous/depth/OMDepth \
   ANE_OMDEPTH_DATA=/home/anonymous/depth/20260616train_test_random20 \
   python -m omoe.models.omdepth.gate --negative-control'
# expect: CONTROL PASS
```

## 2. Campaign init (lifecycle v1)

Still required before continuous mgr/worker loop:

1. Refresh `base` if needed (`bash scripts/make_base.sh`).
2. Write a real ecosystem intake under
   `targets/omdepth-modelv3-rtx5070-pp1280/ecosystem/intake.json`
   (or init with `--ecosystem-policy optional` only if you intentionally want
   a legacy campaign).
3. Update the P0 task's `optimization_intake_sha256` to the real digest.
4. Init:

```bash
python -m orchestrate.campaign.cli init \
  --name omdepth-rtx5070-latency \
  --target-id omdepth-modelv3-rtx5070-pp1280 \
  --objective campaigns/templates/OBJECTIVE.omdepth-rtx5070.md \
  --substrate-ref base
```

5. `set-direction` / floor records, then dispatch
   `tasks/omdepth-rtx5070-p0-gate-bringup.md` with
   `ANE_CAMPAIGN_WORKER=claude` / `claude-opus-4-8[1m]` / `xhigh`.

## 3. What already exists outside omoe

Standalone tip (not yet an omoe merge):

- `$ANE_OMDEPTH_ROOT/RESULT.md` — WIN ~274 ms vs ~397 ms baseline
- Speedups baked in `$ANE_OMDEPTH_ROOT/bridgedepth/bridgedepth.py` (`DEFAULT_OPT`)

P0 under omoe **re-verifies** that tip through `omoe.models.omdepth.gate`; it does not
auto-promote it onto `campaign/omdepth-rtx5070-latency`.
