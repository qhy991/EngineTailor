# Predictor MLP / M4 / native hmz2 Ralph v2

This is an independent OPERATOR experiment, authorized 2026-10-14. It replaces
the mixed operator/full-TTS scope of the historical v1 package for this run.
It does not authorize EngineTailor runtime integration or claim TTS quality.

## Fixed target and ABI

Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice revision
`0c0e3051f131929182e2c023b9537f8b1c68adfe`, Predictor layer 0 MLP,
Apple M4, MLX 0.32.3, BF16. Optimize `solution/kernel.py` only.

`run(x, w_gate, w_up, w_down) -> y` is required.
`prepare_benchmark(*inputs) -> (callable, tuple_args, dict_kwargs)` is optional.
Both run and the prepared callable must compute current inputs on EVERY call.
Preparation can pack immutable weights or compile a function; it cannot cache
activations or output values. Preparation time is excluded from steady-state
measurement, so any gain is steady-state operator latency only.

All tensors are MLX GPU BF16, row-major contiguous. x is [1,M,1024], M=1 or 2;
w_gate/w_up are [3072,1024], w_down [1024,3072]; y is [1,M,1024] BF16.
No biases, residual, quantization or activation scaling. Gate/up matmul outputs
are BF16. SiLU is computed in FP32 and cast to BF16 before multiplication with
the BF16 up projection, followed by down projection. See baseline implementation.
Inputs/weights are caller-owned, immutable during each invocation. The caller
may replace x values IN PLACE between invocations. Weights stay fixed during a
prepared callable's lifetime. Each result must remain valid after subsequent
calls; caller may destroy previous results. No aliasing inputs, mutation,
external IO, environment inspection, runtime monkeypatching or timing detection.
Unsupported shapes/dtypes/layouts are out of contract; no speed/quality claims
are made for them. Do not silently advertise broader support.

## Trusted protocol and acceptance

Use `python3 scripts/submit.py` to submit the exact current kernel source.
It snapshots source at an owner-held localhost service outside this workspace.
The client uses a workspace file mailbox and owner-side relay, so the worker
needs no network permission. Local responses are copies; the external ledger
remains authoritative. Never retry a missing response without checking status.
`python3 scripts/submit.py --status` returns the durable service ledger.
Only service records count. Never run Metal directly from the agent: the service
owns the shared Metal measurement lock and bounded execution.

Correctness: 12 cases = M{1,2} x {random-a, zero, small, large, random-b, random-c}.
Random values use fresh service-generated seeds on every request. Real layer-0
weights are fixed and hash-bound. These are synthetic operator probes, not
captured real utterance hidden states. Each case checks run + prepared callable,
after in-place input replacement and output destruction, against the immutable
baseline. BF16 outputs must be exactly equal and finite, input/weights unchanged.
Any correctness failure excludes the candidate from performance ranking.

Timing: 10 warmups, 7 ABBA blocks per shape, 40 synchronized invocations per leg;
the service changes inputs between blocks and rechecks correctness. Report full
per-shape baseline/candidate microseconds and median paired ratio. A stable
operator gain requires all seven paired ratios >1 for BOTH shapes, followed by
another independent service submission of the IDENTICAL source hash that also
passes correctness and the same stability rule. No arbitrary 5% gain floor.
Mixed/negative/noisy results are not accepted gains. No E2E TTS acceptance here.

## Budget

One immutable owner clock: 4 wall-clock hours, new source cutoff at 3 hours.
At most 12 admitted submissions; final 2 are reserved for already-submitted
hashes. Every admitted failed/timeout request also consumes one. Service request
timeout is min(900 seconds, remaining wall time), including shared GPU lock wait.
Do not restart clocks, services, budgets or self-dispatch other campaigns.
At cutoff, confirm existing best hash or finish. Stop at budget or closed local
frontier. Preserve rejects and write RESULT.md with source hashes and record IDs.

## Reuse and evidence

Read `.agents/skills/metal-kernelwiki/SKILL.md`, engine-design, hillclimb,
acceptance and metal-profile-report before selecting experiments. Profiling and
engine-optimization-recipes are available as well. TASK is authoritative for
this OPERATOR's gate, scope and budget: Qwen3 text 98% gates, full-engine delivery,
Goal-mode/campaign dispatch instructions in generic skills do not apply here.
Use native hmz2 `ralph_loop`, not Goal or a supervisor stand-in.

First submit unchanged baseline to verify connectivity. Then retrieve Metal
compile/fusion and weight-packing experience, record a hypothesis in EXPERIMENT.md,
and test e.g. mx.compile or concatenated gate/up projection with preserved casts.
Do not assume Predictor's historical 49% model share is MLP share: this task must
measure the selected operator before estimating any wider impact.

Design reference: qhy991/KDA-Internal at
`e99a6ce1f0ea69101bb03904b00d39ade988e708`, task-design guide, agent workspace,
and dense_kernel_11_flashattention_3_hopper_forward dynamic-input protocol.
The local service plus source policy is a cooperative research trust boundary,
not a hostile-code sandbox. External owner verification is required before any
integration; this process does not claim adversarial security certification.
