# RESULT - qwen35-2b-rtx5070-decode-body-gemv

## Summary

STOP / no accepted decode-body GEMV optimization shipped.

The corrected profile showed the remaining decode work is still projection/GEMV
heavy, and the same-day M=1 role microbench found one new local winner:
`attn.q` fp8 at 1.597x. I wired only that role behind a default-off selector:

```bash
ANE_QWEN35_DECODE_BODY_FP8_ROLE=attn_q|bf16
```

The candidate passed the lossy correctness gates, but failed the e2e speed bar:
matched @4k graph gen was `83.4 -> 82.1 tok/s` (0.985x), below the required
1.03x. Default remains body bf16. Existing decode `lm_head` fp8+top4 dot repair
is unchanged.

## Environment

- Hardware: NVIDIA GeForce RTX 5070 Laptop GPU, 8 GiB, sm_120, WSL2
- Env: conda `ane`, `CUDA_HOME=/usr/local/cuda`,
  `OLLAMA_HOST=127.0.0.1:11434`
- Pin verified: `nvidia-cutlass-dsl==4.5.3`
- All omoe GPU work ran under `flock /tmp/ane-rtx5070-gpu.lock`.
- Ollama was stopped before omoe GPU work.

## Recipes Consulted

- `selective-lm-head-fp8-decode`: held as a boundary. `lm_head` fp8 remains
  repairable at top-k; body/attention fp8 must stand on the teacher-forced gate.
- `decode-body-fp8-top1-boundary` archive: held for prior MLP rejects. I did not
  re-default `mlp_gate_up`, `mlp_down`, or `attn.o`.
- `projection-weight-fusion`: held as regime context. Decode M=1 projection
  microbench is only a filter; e2e remains the acceptance authority.

No new recipe was drafted. The outcome is target-specific evidence for an
existing local-filter-versus-e2e boundary, not a new transferable mechanism.

## Profile And Microbench

Seeded corrected profile artifacts:
`runs/profile/qwen35-2b-rtx5070-postdot-main/`.

Corrected @4k GPU-busy profile:

| bucket | ms/step | share |
|---|---:|---:|
| gemm/fp8 (body bf16 gemvx + fp8 lm_head) | 11.752 | 84.7% |
| elementwise | 1.103 | 7.9% |
| gdn | 0.435 | 3.1% |
| attn | 0.289 | 2.1% |
| repair/tail | 0.172 | 1.2% |
| norm | 0.116 | 0.8% |

M=1 body fp8 microbench:

| role | bf16 ms | fp8 ms | speedup | verdict |
|---|---:|---:|---:|---|
| `mlp.down` | 0.0760 | 0.0528 | 1.440x | prior gate reject |
| `mlp.gate_up` | 0.1490 | 0.1009 | 1.476x | prior gate reject |
| `attn.o` | 0.0172 | 0.0305 | 0.564x | local reject |
| `gdn.out` | 0.0298 | 0.0286 | 1.040x | local reject |
| `gdn.qkv` | 0.0723 | 0.0761 | 0.951x | local reject |
| `gdn.z` | 0.0302 | 0.0297 | 1.019x | local reject |
| `gdn.b` | 0.0067 | 0.0256 | 0.260x | local reject |
| `gdn.a` | 0.0067 | 0.0257 | 0.262x | local reject |
| `attn.q` | 0.0495 | 0.0310 | 1.597x | e2e-tested |
| `attn.k` | 0.0120 | 0.0309 | 0.390x | local reject |
| `attn.v` | 0.0112 | 0.0269 | 0.417x | local reject |

## Candidate Result

`ANE_QWEN35_DECODE_BODY_FP8_ROLE=attn_q`:

| check | result |
|---|---|
| `python -m omoe.gate_qwen35 128` | GATE PASS, 127/128 = 99.2%, Paris PASS, graph decode 14.85 ms/tok |
| `python -m omoe.gate_qwen35 256` | GATE PASS, 255/256 = 99.6%, Paris PASS, graph decode 14.45 ms/tok |
| `python -m omoe.gate_qwen35 128 --negative-control` | CONTROL PASS, broken path rejected at 110/128 = 85.9% |

Matched @4k e2e graph bench, median of 5:

| mode | prompt_tps | gen_tps | ms/tok | speedup |
|---|---:|---:|---:|---:|
| default body bf16 | 9163.2 | 83.4 | 11.99 | 1.000x |
| `attn_q` fp8 opt-in | 9987.2 | 82.1 | 12.17 | 0.985x |

The 8k bench was not rerun for this candidate because this WSL2 8 GiB target
already showed residency thrash in the seeded same-day artifacts
(`verify-main-8k`: `make_resident -12` class behavior, 6.7 gen tok/s). The task
allows using @4k plus gate evidence in that case.

## Final Verification

Default branch state:

| command | result |
|---|---|
| `python -m omoe.smoke` before edit | PASS |
| `python -m omoe.smoke` after edit | PASS |
| `python -m omoe.gate_qwen35 128` | GATE PASS, 127/128 = 99.2%, Paris PASS, graph decode 11.18 ms/tok |
| `python -m omoe.gate_qwen35 128 --negative-control` | CONTROL PASS, broken path rejected at 111/128 = 86.7% |
| `python orchestrate/guard.py task/qwen35-2b-rtx5070-decode-body-gemv --worktree .` | PASS, judges and oracle untouched; expected WARN for reviewed model init/static-path edits |

## Files

- `omoe/model_qwen35.py`: default-off decode `attn_q` fp8 variant in
  `_full_attn_static`; oracle `forward`, `_full_attn`, and `_gdn` were not
  edited.
- `scratch/bench_qwen35_decode_body_fp8.py`: M=1 role microbench extended to GDN
  roles and full-attention q/k/v.
- `scratch/profile_qwen35_decode_lmhead.py`: corrected bucket classification
  keeps fp8 GEMM/Cutlass time out of the true repair/tail bucket.
- `runs/profile/qwen35-2b-rtx5070-postdot-main/`: seeded profile and microbench
  artifacts used for this arm.
- `docs/progress.jsonl`: recorded matched @4k default and `attn_q` graph rows.

## Cost

- `.task-started`: `2026-07-18T08:34:24Z`
- Report written: `2026-07-18T08:50Z`
- Wall-clock to report: about 16 minutes
- Candidates e2e-tested: 1 (`attn_q`)
- Smoke runs: 2, both PASS
- Gate runs: candidate 128 PASS, candidate 256 PASS, candidate control PASS,
  final default 128 PASS, final default control PASS
- Bench runs: matched @4k default and `attn_q`, 5 repeats each

## Verdict

Measured STOP. `attn_q` fp8 is correct enough under the teacher-forced gate, but
it does not improve the end-to-end decode metric. The runnable variant remains
default-off for future re-scoring; no decode-body GEMV role is enabled by
default.
