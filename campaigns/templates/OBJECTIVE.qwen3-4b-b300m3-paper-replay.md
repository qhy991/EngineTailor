# OBJECTIVE — Qwen3-4B / 1×B300-M3 paper-method replay

## Target and evidence boundary

Continue the reviewed Qwen3-4B BF16 implementation on `main` as the immutable
seed. Run a new target campaign on B300-M3 with one broker-managed NVIDIA B300.
This repeats the paper's **multi-round optimization method**: measure the
stock target, test applicable recipes, then autonomously explore measured
residual headroom, with bounded Worker tasks and independent Supervisor gates.
It does not replay the historical B200 branch sequence or equate B300 timings
to B200 measurements.

| Field | Fixed value |
|---|---|
| Model | `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c` |
| Hardware | B300-M3, 1× NVIDIA B300, broker-owned lease |
| Precision | BF16 checkpoint and inference path; no silent FP8 substitution |
| Workload | B=1, PP and TG at 4096 and 8192 prompt tokens, 128 generated tokens |
| Timing | same-card, exclusive broker lease, warmup 2, five repeats, report all samples and medians |
| Acceptance | model-specific teacher-forced gate ≥98%, Paris and batched/prefix regressions, independent guard→smoke→gate→negative control |
| External anchor | same-session SGLang BF16 on B300 where its exact route is available; otherwise explicitly unavailable |

## Objective and prospective rule

Improve the accepted Qwen3-4B BF16 engine for the B300-M3 B=1 PP/TG workload.
Establish a fresh B300 baseline and profile before changing runtime source.
For an engineering `ENABLE`, require a positive paired median on the named
primary cell that exceeds the measured A/A spread and does not worsen any of
the other PP/TG cells beyond their measured A/A spread. The task must pin its
pairing order and numeric A/A threshold **before** trial. A major `WIN` needs
at least 5% on its preregistered primary E2E cell, with the same guardrails.
Both require independent gate PASS. An isolated operator gain is exploratory.

## Iteration and budget

| Knob | Value |
|---|---|
| max_parallel_workers | 1 broker logical slot |
| max_tasks | 12 bounded tasks |
| max_wall_hours | 36 |
| auto_merge | true after independent verification |
| max_consecutive_stops | 3 → evidence-backed replan while budget remains |

Begin with Phase 0 environment/model/broker provenance and Phase 6 same-day
remeasure of the continuing Qwen tip. Re-evaluate the floor checklist against
B300 evidence; record explicit skips for previously completed mechanisms that
remain applicable, and reopen any cell only with B300 headroom. Consult
`recipes/INDEX.md` and `EXPERIENCE.md` before autonomous exploration. After
every verified result, reprofile as needed, update the plan, and dispatch the
next legal direction until the frontier or budget is terminal.

## Runtime and custody

The Manager and Worker shells are CPU-shielded. Every model load, gate,
benchmark, and profiler on B300-M3 uses `gpu-run` through
`python -m orchestrate.campaign.broker`; timing uses `exclusive`. Preserve
broker job ID, physical GPU, terminal state, source SHA, task SHA, model
revision and local checkpoint digest, environment versions, raw timing samples,
and gate result. Never restart the shared broker or directly select a GPU.

Do not edit the oracle, gate judges, or workload semantics. Do not install
packages in the shared environment during active work. The Supervisor archives
terminal evidence; target source reaches `main` only after final qualification
and promotion under the lifecycle policy.
