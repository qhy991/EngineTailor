# OBJECTIVE — Llama-3.1-8B-Instruct / 1×B200 (ANE)

Phase-0 bring-up and independent oracle recovery are complete. This objective
starts the measured optimization campaign from the recovered `main` tip.

| Field | Value |
|---|---|
| Model | `meta-llama/Llama-3.1-8B-Instruct` |
| Weights | `/mnt/OS-oKqEXySb<repo>/models/Llama-3.1-8B-Instruct` |
| Hardware | 1× NVIDIA B200 (not paper H100) |
| Anchor | SGLang same-day (vLLM optional) |
| Metric (after bring-up) | B=1 TG@4k/8k + PP@4k/8k bf16; later optional serving concurrency-16 |

## Goal

Close toward same-box, same-day SGLang parity for B=1 TG@4k/8k while retaining
PP@4k/8k as guardrails. Follow the optimization floor in order: first obtain
exclusive-GPU wall/`nsys` evidence, then bring up the Llama CUDA-graph decode
path only if capturable headroom clears the campaign WIN bar.

## Notes

- The local weights above came from the ungated mirror used during bring-up;
  do not redownload or replace them inside a worker.
- Do not weaken global 98% teacher-forced bar.
- Acceptance authority is `python -m omoe.gate_llama`; its negative control
  must continue to convict.
- WIN bar: at least 5% e2e on the primary metric or at least 1 ms absolute TG.
- Stop after three consecutive sub-5% cycles, or when the SLA is met and no
  gate-safe lever with at least 1 ms recoverable headroom remains.
- Paper numbers are on arXiv only; this campaign measures on **this box**.
- Phase 0: `python scripts/probe_vendor_env.py --require --out runs/llama31-8b-b200/vendor-env.md`
  before claiming tip-path backends; no in-worker pip of FlashInfer/DeepGEMM.
