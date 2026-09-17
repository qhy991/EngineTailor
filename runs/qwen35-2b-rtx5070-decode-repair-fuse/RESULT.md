# RESULT - qwen35-2b-rtx5070-decode-repair-fuse

## Target
- Model: `Qwen/Qwen3.5-2B`
- Hardware: `NVIDIA GeForce RTX 5070 Laptop GPU`, 8 GiB WSL2, `sm_120`
- Env: conda `ane`, `torch 2.13.0+cu130`, `CUDA_HOME=/usr/local/cuda`
- Constraint: every GPU run used `flock /tmp/ane-rtx5070-gpu.lock -c ...`; `nvidia-cutlass-dsl==4.5.3` kept
- Workload: batch=1 graph decode, depths 4096 and 8192, `n_gen=128`
- Oracle/edit guard: eager `forward()`, `_full_attn()`, and `_gdn()` untouched

## Smoke / Gate
- Initial `python -m omoe.smoke`: PASS
- Post-edit `python -m omoe.smoke`: PASS
- Final `python -m omoe.gate_qwen35 128`: GATE PASS, top-1 `127/128 = 99.2%`, Paris PASS, graph decode `11.87 ms/tok`, `84.3 tok/s`
- Final `python -m omoe.gate_qwen35 128 --negative-control`: CONTROL PASS, broken graph rejected at `112/128 = 87.5%`
- Lossy calibration `python -m omoe.gate_qwen35 256`: GATE PASS, top-1 `253/256 = 98.8%`, Paris PASS, graph decode `12.07 ms/tok`, `82.9 tok/s`

## Recipes Consulted
- `selective-lm-head-fp8-decode`: held for the fp8 lm_head + top4 repair boundary; extended with the host-gated repair subcase.
- `attention-decode-kernel-swap`: held as ANTI; attention stayed out of scope.
- `projection-weight-fusion`: held as context only; this task targeted post-dot repair/tail.

## Required Post-Dot Profile
Command: `ANE_QWEN35_DECODE_LM_HEAD_REPAIR_MAX_TOP1=0 python scratch/profile_qwen35_decode_lmhead.py --depth 4096 --steps 20`

| bucket | ms/step | share |
|---|---:|---:|
| `gemm/fp8` | 8.747 | 71.5% |
| `repair/tail` | 1.744 | 14.2% |
| `elementwise` | 1.002 | 8.2% |
| `gdn` | 0.361 | 2.9% |
| `attn` | 0.266 | 2.2% |
| `norm` | 0.114 | 0.9% |

Repair/tail stayed actionable after `REPAIR=dot`; the dominant leaf was the top-k repair-side Cutlass kernel at `1.587 ms/step`.

## Candidate Shipped
Default-on: `ANE_QWEN35_DECODE_LM_HEAD_REPAIR_MAX_TOP1=24.0`.

Mechanism: `GraphDecoderQwen35` captures the fp8-only lm_head graph path and stashes the final hidden state. After replay, it host-checks the fp8 top-1 logit; if below threshold, it applies the existing K=4 `dot`/`linear` repair to the logits tensor outside the graph. `ANE_QWEN35_DECODE_LM_HEAD_REPAIR_MAX_TOP1=0` restores the prior in-graph dot repair.

Important caveat: this did not cut the healthy 4k repair profile. On a random 4k profile at threshold 24, all 45 profiled/warmup steps repaired and 4k e2e stayed flat. The accepted movement is the 8k WSL-limited cell.

## Same-Session Bench

Control:
`ANE_QWEN35_DECODE_LM_HEAD_REPAIR_MAX_TOP1=0 python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine omoe --omoe-engine graph --note qwen35-repair-fuse-control-dot`

Candidate:
`python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine omoe --omoe-engine graph --note qwen35-repair-fuse-guard-top1-24`

| depth | old dot gen t/s | guard-24 gen t/s | speedup | note |
|---:|---:|---:|---:|---|
| 4096 | 82.5 | 82.8 | 1.00x | flat / within noise |
| 8192 | 39.3 | 64.0 | 1.63x | WSL 8 GiB residency-limited control; still below prior clean ~83.9 |

Stretch vs SGLang fp8 was not met: `64.0` at 8k remains well below the last SGLang fp8 peer around `89.2` gen t/s.

## Rejects / Tuning
- `ANE_QWEN35_DECODE_LM_HEAD_REPAIR_MAX_TOP1=21`: GATE PASS at 128 (`127/128`) but e2e regressed at 4k (`82.5 -> 80.1` gen t/s) and was weaker at 8k (`51.5` vs guard-24 `64.0`), so rejected.
- `torch.topk(sorted=False)` runtime probe did not produce a usable signal and was not kept; the next implemented candidate was the graph-safe host guard.

## Files
- `omoe/model_qwen35.py`: factored pure fp8 lm_head and reusable repair helper; added top1 guard threshold env; documented the verdict.
- `omoe/graph_decode_qwen35.py`: captures fp8-only decode when the guard is enabled; repairs logits host-side only below threshold; preserves negative-control reachability through `forward_static`.
- `scratch/profile_qwen35_decode_lmhead.py`: fixed Qwen3.5 loader import.
- `recipes/selective-lm-head-fp8-decode.md`, `recipes/INDEX.md`: updated conditional repair lesson.
- `docs/progress.jsonl`: bench rows recorded by `bench_ollama_std`.

## Cost
- `.task-started`: `2026-07-18T04:01:37Z`
- Report written: `2026-07-18T05:04Z` (~63 min)
- Smoke runs: 3, all PASS
- Gate runs: final 128, final negative-control, final 256; exploratory threshold-21 128; one negative-control bypass was caught and fixed before final
- Bench/profile runs: post-dot profile, old-dot A/B control, guard-24 candidate, guard-21 rejected tuning, confidence probes

## Verdict
Accepted for this worktree as a target-specific 8k WSL repair-path guard. It meets the formal same-session 8k speedup bar and passes `gate_qwen35 128`, negative control, and `gate_qwen35 256`; it should not be described as a healthy 4k repair-tail fusion win.
