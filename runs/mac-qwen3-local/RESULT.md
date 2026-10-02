# First local Qwen3 experiment on M4

Verdict: PARTIAL TARGET COVERAGE; INFRASTRUCTURE VERIFIED

The one-command experiment completed with a nonzero status because two workload
baselines failed the unchanged 98% quality threshold. This is not a campaign
WIN or target promotion. The standard and long-output shapes passed and their
existing BF16 ablations were measured. No runtime source or oracle was edited.

## Fixed target

- Qwen/Qwen3-0.6B, revision `c1899de289a04d12100db370d81485cdf75e47ca`, BF16.
- Existing local snapshot: `/Users/haiyan-mini/Downloads/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`.
- Apple M4, 16 GiB unified memory; MLX 0.31.2, mlx-lm 0.31.3, torch 2.12.1.
- Measured source: `e9be5a6`; first fail-closed check: `8bca4d3`.
- B=1, fixed engineering-text prompts, non-thinking mode; context capacity 2048.
- Synchronized decode only: first output token is produced by untimed prefill;
  two warmups and median of five samples. Fixed output lengths ignore EOS.

## Baseline results

| Workload | Input / output | Teacher-forced top-1 | Gate | Median decode ms/token |
|---|---|---|---|---:|
| Standard | 512 / 128 | 127/128 (99.219%) | PASS | 18.064673 |
| Short chat | 128 / 128 | 125/128 (97.656%) | FAIL | Not admitted |
| Long input | 1024 / 128 | 125/128 (97.656%) | FAIL | Not admitted |
| Long output | 128 / 256 | 252/256 (98.438%) | PASS | 17.662235 |

All four corrupt-logit controls were convicted (0 agreement). Sequential B4
checks, split-prefill equivalence and Paris checks passed. Failed main-stage
agreement was not waived by those passes. Longer trajectories have different
denominators and do not rehabilitate a shorter workload's failed result.

## Existing BF16 ablations

| Variant | Standard ms/token | Long output ms/token |
|---|---:|---:|
| public | 18.064673 | 17.662235 |
| cached-norm-rope | 17.983209 | 17.722848 |
| cached-norm-rope-gate-up | 17.981017 | 18.218515 |
| cached-norm-rope-gate-up-compiled | 17.092391 | 17.296003 |

Every measured arm passed its own gate. Six arms on failed-baseline shapes were
skipped. These sequential measurements do not establish a paired stable gain;
neither compilation nor another variant is promoted on these numbers.

## Reproduce and inspect

```bash
bash scripts/experiment_mac.sh
bash scripts/experiment_mac.sh --ablations
```

The default weight lookup includes the user-provided local HF cache and never
downloads weights. The wrapper provisions a pinned isolated dependency
environment when needed. Full instructions:
[Mac experiment guide](../../docs/reproduction/MAC-EXPERIMENT.md).

Original artifacts are preserved verbatim under
[`evidence/board`](evidence/board/summary.json) and
[`evidence/first-check`](evidence/first-check/summary.json).
They include exact commands, stages, timing samples, package versions and weight
hashes. The original rendered board leaves failed top-1 cells blank; their raw
stage records contain the exact values shown above. The final reporting-only
fix retains failed top-1 counts in future reports and uses the trusted snapshot
manifest's full file set, including tokenizer text assets.

Validation: 50 focused infrastructure/gate tests passed, and full CPU smoke
passed inside both real experiment invocations. Default wrapper environment
provisioning and help were also exercised. No new performance or quality gate
was written. A next source-changing task should investigate the 128- and
1024-token agreement failures before claiming broad workload support.
