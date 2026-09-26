# M2 successor candidate screen — 2026-09-26

This is an exploratory local screen on branch
`codex/enginetailor-repro-current-20260926`. Its first `fusion` run used source
`3c1b78c10c48b8c71654924c209de67c05985f1d`; the `compile-seams` runs
used `79f4e495fce6b3b7875b61b3b892582d49722a48`. The prior M2 campaign
remains archived separately at `adbd285963d252bcbbe5cd947d6096fb6a86a43a`.
The source changes only admitted these pre-registered candidates to the gate
and allowed the paired benchmark to select the previously qualified `public`
arm. Neither candidate was made default-on.

The model was `Qwen/Qwen3-0.6B` at
`c1899de289a04d12100db370d81485cdf75e47ca`, snapshot manifest
`042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`.
The host was Apple M2 (10 GPU cores, 16 GiB unified memory), macOS 15.7.3;
the locked environment included Python 3.12.14, MLX 0.31.2, MLX-LM 0.31.3
and PyTorch 2.13.0. Every model-bearing command used the same local Metal
lock. The frozen workload was BF16, batch one, greedy `/no_think`, 512 prompt
tokens, 128 output tokens and 2048 maximum context.

| Candidate | Trusted gate | Negative control | Product A/B, accepted `public` → candidate | Paired block direction |
|---|---|---|---|---|
| `fusion` | 127/128 teacher-forced; 63/64 batch; 2/2 split prefill; Paris PASS | 0/128 and 0/64, CONTROL PASS | 21.362496 → 20.550687 ms/token; +3.8002% | 6/6 faster |
| `compile-seams`, first | 127/128 teacher-forced; 63/64 batch; 2/2 split prefill; Paris PASS | 0/128 and 0/64, CONTROL PASS | 20.882310 → 18.866828 ms/token; +9.6516% | 6/6 faster |
| `compile-seams`, repeat | Same candidate and code; gate above | Same control above | 21.245385 → 19.240523 ms/token; +9.4367% | 6/6 faster |

The product measurements used one process, separate model instances, the
same public generation callable/stream, two warmups per arm, and six
alternating ABBA/BAAB blocks with twelve retained samples per arm. Raw JSON
and logs remain in the local evidence package rather than the public source
projection; they retain machine-local paths. The A arm drift between runs
is why cross-run absolute medians are not a speedup estimate.

**Decision:** `fusion` is below the registered 5% WIN bar. `compile-seams`
is a promising recipe-derived M2 candidate that cleared that bar twice in
same-session paired screens. These runs were initiated outside the Campaign
Supervisor, so they are not independent acceptance, a target default, a
published engine, or paper-cell evidence. The successor campaign must re-run
the exact gate and paired product test under its independent verifier before
source selection or promotion. The result also refutes using the prior
boundary-only `NO_QUALIFYING_CONSUMER` as evidence that the entire M2 decode
path has no optimization opportunity.
