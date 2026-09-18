# OMOE platform M4 live scheduler gate

Date: 2026-08-09

This is platform evidence, not a target-task optimization result. It exercises
the shared Runtime Host scheduler, paged-KV ownership, Llama model executable,
and FlashInfer attention together on one NVIDIA B200.

Command:

```bash
PYTHONPATH=.:$HOME/megakernel-exp/.venv-omoe/lib/python3.12/site-packages \
CUDA_VISIBLE_DEVICES=0 python scripts/gate_runtime_scheduler.py \
  --model-dir $HOME/models/Llama-3.2-1B-Instruct-unsloth \
  --arch llama
```

Paged result: PASS.

- two concurrent requests completed, four generated tokens each;
- paged continuous execution used the plan-selected FlashInfer backend;
- generation throughput: 43.58 token/s;
- maximum TTFT: 333.91 ms;
- maximum observed ITL: 119.48 ms;
- maximum KV page utilization: 12.5%;
- timeout, cancellation, preemption, and failure counts: zero;
- all 16 physical pages were reclaimed and the ownership audit passed;
- every configured machine-readable SLA limit passed.

The exact result is in `evidence.json`. The command is reusable with another
registered Llama/Qwen model, page backend, prompt set, or SLA envelope.

The same gate with `--kv-layout contiguous` also passed through the retained
CUDA Graph executor and the same `UnifiedScheduler` authority:

- two requests completed with zero timeout/failure;
- generation throughput: 562.11 token/s;
- maximum TTFT: 59.73 ms;
- maximum observed ITL: 10.12 ms;
- the graph executor preserved its qualified batching/replay hot path.

Its exact result is in `contiguous-evidence.json`. Together these two results
are the cross-executor M4 live SLA evidence.
