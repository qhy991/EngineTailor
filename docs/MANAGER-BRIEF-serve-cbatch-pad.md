# Manager brief — dispatch `qwen3-4b-b200-serve-cbatch-pad` (S1b)

Full worker spec:
[`tasks/qwen3-4b-b200-serve-cbatch-pad.md`](../tasks/qwen3-4b-b200-serve-cbatch-pad.md).

Prior S1 RESULT:
[`runs/qwen3-4b-b200-serve-cbatch-ttft/RESULT.md`](../runs/qwen3-4b-b200-serve-cbatch-ttft/RESULT.md).

## Cell / backlog

| Field | Value |
|---|---|
| backlog_id | **S1b** |
| status | **ELIGIBLE** |
| cell | **9** OPEN |
| tip prerequisite | S1 ContinuousBatchEngine + `prefill_slots` on tip |

## Dispatch

```bash
CUDA_VISIBLE_DEVICES=1 ANE_GPU_LOCK=/tmp/ane-gpu1.lock \
  orchestrate/spawn.sh qwen3-4b-b200-serve-cbatch-pad \
  tasks/qwen3-4b-b200-serve-cbatch-pad.md
orchestrate/watch.sh qwen3-4b-b200-serve-cbatch-pad
```

## Done looks like

1. Same-session tip vs cand median of 3× VibeSys `duration=20` c16 benches.
2. WIN only if cand ≥ 1.05× tip median + accuracy PASS + gate PASS.
3. `TASK-DONE qwen3-4b-b200-serve-cbatch-pad` + RESULT under
   `runs/qwen3-4b-b200-serve-cbatch-pad/`.
