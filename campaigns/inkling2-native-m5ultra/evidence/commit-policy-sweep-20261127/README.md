# MLX commit-policy sweep on the real engine (manager, 2026-11-27, read-only)

Owner context: rule 1 (the judge's engine environment) held until a read-only sweep shows a gain
(`../../OWNER-DECISION-20261127-integration-rule-v2.md`). Tip `dd4cfdf3` in a detached temporary worktree, the trusted
capture driver (`orchestrate/inkling2_capture_driver.py`), the judge's engine interpreter and env, plus
`MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER` set before python starts (MLX reads them at `import mlx.core`). One
fresh process per run, configs interleaved, whole sweep under `/tmp/enginetailor-metal.lock`. `sweep.py` → JSON here.

## Result

- **Tokens identical in every run** (e1k `263b3fe2e36f110e`, e100k `80c74d484fa5c3b8`): the policy only moves
  command-buffer boundaries.
- **e1k (1024 tokens, 14 configs × 3 rounds):** nothing beats the default (15.446 ms cycle median). Best `mb=400` −0.18%
  (noise); the rest +0.6..+3.4%. Looser policies cut host build (12.4 → 8.8 ms) but raise GPU wait (1.7 → 4.6 ms).
- **e100k (256 tokens):** `mb=400` vs default, 4 interleaved pairs after a discarded warm-up: cycle **−1.95%** (19.61 vs
  20.00 ms; every pair −1.5..−2.8%), TTFT +0.43% (noise), peak memory **+4.2 GB** (43.75 vs 39.57 GB).
- **Unbounded policy (`ops=1000, mb=100000`) is a hazard:** peak memory 91.4 GB of 96 GB and one TTFT of **539 s**
  (swap) against 24.8 s on its other run.

## Price

e100k cells: 4,824 decode cycles × 0.39 ms ≈ **1.9 s suite** (≈ 0.6%); e10k unmeasured (between 0 and ≈ 1 s); e1k ≈ 0.
So the between-command-buffer idle (+0.98 ms per e1k cycle) is **not** reachable through the commit policy; a
long-context-only gain of ≈ 2 s is. Applying it needs the owner's decision on the judge's engine environment (harness),
the same setting for the reference R′, and the shipping launcher setting it before `import mlx.core`.
