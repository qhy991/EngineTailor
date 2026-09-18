# CAMPAIGN — 2026-07-17 · B200 PP/TG@4k/8k optimize (post paper-close)

User override: paper-close measurement finished, but scoreboard was still too
toy (short prompts / gate-only). Re-open **one** optimize campaign on the
llama-bench-style **PP + TG@depth** cells at **4096 and 8192**, matching the
reporting style used for Qwen3.5@RTX5070 (`gen@4k` / `gen@8k`).

## Primary task
- Spec: [`tasks/qwen3-4b-b200-pp-tg-4k8k.md`](../tasks/qwen3-4b-b200-pp-tg-4k8k.md)
- Harness: `python -m omoe.models.qwen3.bench_pp_tg --engine both --depths 4096,8192 --n-gen 128 --repeats 5`
- Worker: official Claude subscription via `orchestrate/claude-subscription.sh`
  (`ANE_MODEL=claude-opus-4-8[1m]`, `ANE_EFFORT=xhigh`)

## Constraints
- Exclusive GPU for all benches/gates.
- Do not regress TG@4k/8k or short-ctx `gate 128`.
- Do not count short-ctx-only wins as campaign success.

## Follow-ups (after this WIN/STOP)
- Fair distinct B64 long-decode (if still behind SGLang).
- Batched prefill (B>1) — SwiGLU + gemm-tail (add_norm + merged-QKV) merged 2026-07-20; residual = non-GEMM B3.
- Scoreboard refresh 2026-07-20: `runs/qwen3-4b-pp-tg-4k8k/RESULT.md` (bf16 + fp8 vs SGLang fp8).
- Archive: `runs/qwen3-4b-b200-bf16-gemm-tail/RESULT.md`.
