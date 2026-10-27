# Predictor MLP / M4 / native Ralph / 10h, protocol v2

This is an independent OPERATOR experiment, authorized 2026-10-14. The owner
stopped the earlier 10h run (`qwen-tts-predictor-mlp-m4-ralph-10h-20261014`)
after a design review and replaced its acceptance protocol; that run's clock,
ledger, sources and receipts are immutable and summarized under History.
It does not authorize EngineTailor runtime integration or claim TTS quality.
Sections follow the KDA task template (qhy991/KDA-Internal
`docs/kda-task-design-guide.md` §14).

## Objective

Reduce the GPU wall time of the Qwen3-TTS Code Predictor MLP on Apple M4, measured
as one predictor forward (the five layer MLPs, evaluated together) at the two
shapes the predictor runs. Primary metric: per-codec-frame MLP time
`14 x T(M=1) + 1 x T(M=2)`, candidate versus the current frontier (`BEST.json`).

## Non-goals

Attention, norms, residuals, sampling, the Talker, the codec decoder, batch > 1,
full TTS latency or audio quality. Shapes other than M=1 and M=2.

## Source of truth

Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice revision
`0c0e3051f131929182e2c023b9537f8b1c68adfe`, Code Predictor layers 0-4 MLP weights
copied byte-for-byte (`weights-provenance.json` at the judge), Apple M4 16 GiB,
MLX 0.32.3 in the judge's model environment, BF16. Initial frontier: the inherited
compiled-activation seam, sha256
`82e36cb66bc905220ea274f11d1bdc8ebbb7fc43c19045ba67f1c8ba1a5b3040`
(`solution/kernel.py` at launch). Optimize `solution/kernel.py` only.

## Runtime contract

For every codec frame the predictor runs one forward with 2 tokens (Talker hidden
plus first code) and fourteen forwards with 1 token, each through all 5 layers;
the timing weights 14:1 come from that schedule. The real generation loop
evaluates once per frame in sampling mode and once per forward under teacher
forcing; the harness uses one `mx.eval` per forward (5 MLP calls), the more
conservative boundary. Inputs are the real MLP inputs captured from the pinned
MLX runtime on two suite utterances (`real-inputs.json` at the judge).

## Data ABI

`run(x, w_gate, w_up, w_down) -> y` is required.
`prepare_benchmark(*inputs) -> (callable, tuple_args, dict_kwargs)` is optional.
x is BF16 [1,M,1024], M=1 or 2; w_gate/w_up are BF16 [3072,1024], w_down BF16
[1024,3072]; all row-major contiguous on the GPU; y is a new BF16 [1,M,1024]
array. Mathematically y = (SiLU(x Wg^T) * (x Wu^T)) Wd^T with no bias, residual or
quantization. `baseline.py` at the judge is the reference implementation.

## Protocol ABI

The harness prepares one callable per (layer, shape) and replaces x values IN
PLACE between invocations; both `run` and the prepared callable must compute
current inputs on EVERY call. Preparation may pack or transform the immutable
weights (it is excluded from timing, like model loading) and may compile; it must
not cache activations or outputs. Each result must stay valid after later calls;
the caller may destroy earlier results. No mutation of inputs or weights, no IO,
environment inspection, monkeypatching or timing detection. Unsupported shapes
are out of contract; do not advertise broader support.

## Correctness

The oracle is float64 arithmetic on the same BF16 inputs and weights, without
intermediate rounding. Per case, the candidate's total L2 error and worst-token
L2 error versus the oracle must both be at most 1.05 x the larger error of
(a) the reference (FP32 SiLU then BF16 cast, which the inherited anchor
reproduces bit-exactly) and (b) upstream mlx-audio's native-SiLU form. Bitwise
equality with the reference is NOT required: changed reduction orders, packed
weights and custom kernels are legal if they stay inside this budget.

Cases: 60 frozen real inputs (5 layers x {six M=2, six M=1}) and 12 fresh
synthetic inputs per request (M{1,2} x {random-a, zero, small, large, random-b,
random-c} on a random layer), each checked through `run` and the prepared
callable after in-place replacement, plus output destruction and survival,
input/weight immutability and finiteness. Every timing block also checks the
candidate on that block's real inputs. Output caching fails (owner control
`cached.py`), and so does a 1.6% output scaling (owner control `scaled.py`).

## Timing

One leg = 16 forwards of one shape (5 MLP calls + one `mx.eval` each), reported in
microseconds per forward. Each block draws fresh real inputs, then runs both cells
in shuffled order with frontier/candidate legs in random ABBA or BAAB order.
40 valid blocks; a block during which the system wrote pages to swap is kept in
the raw record, marked invalid and replaced (at most 60 blocks). Fewer than 40
valid blocks returns `environment_unusable`, which is not a verdict.

Admission of one run requires all of:

1. one-sided exact Wilcoxon signed-rank p <= 0.05 on per-block
   log(frontier / candidate) frame time, with positive Hodges-Lehmann gain;
2. no cell significantly slower (one-sided Wilcoxon p <= 0.025) by more than 1%
   in median;
3. candidate persistent GPU memory at most the frontier's + 128 MiB.

The verdict reports per-cell absolute frontier/candidate medians and CVs before
any ratio. A NEW frontier requires two admitted runs of the identical source
against the same frontier; its gain is the smaller of the two. Later candidates
are then timed against the new frontier. The owner's launch A/A calibration
(frontier versus itself) must be usable before any candidate is accepted.

## Profiling

`python3 scripts/submit.py profile` records a 10 s Metal System Trace of a fresh
process that runs frontier and candidate forwards (M=1, M=2), with Shader Timeline
bound to the current M4 registry ID; on this host it returns named shader
intervals. Read `evidence/<id>-profile-*/PROFILE-SUMMARY.json` and the target-only
rows. Sampled shader durations are diagnostic work shares, not wall time, overlap
or bandwidth; profiling never admits performance.

## Budget

One immutable owner clock: 10 wall-clock hours, new sources until the 9-hour
cutoff. At most 32 ordinary measurements and 8 profiles, owner controls and
failures included; the last 4 measurement slots are reserved for confirmations.
Owner amendment 001 raises the original profile cap from 4 to 8 within the same
clock; 3 profiles were already spent and all four new slots remain bounded by
the original hard deadline and shared Metal/resource guards.
A final verdict (`admitted`, not admitted, correctness `FAIL`) cannot be redrawn
for the same source against the same frontier; `ERROR`, `NOT_RUN` and
`environment_unusable` can. Request timeout is min(900 s, remaining time).
Do not restart clocks, services or budgets, or dispatch other campaigns.

## Evidence and decision

Use `python3 scripts/submit.py measure` to submit the exact current kernel
source; `status` prints the service ledger and `best` the verified frontier
source. Only service records count; local response copies land in
`evidence/submission-NNN.json`. Never run Metal directly: the service owns the
shared Metal lease. Before each submission record in EXPERIMENT.md the parent
frontier, target cells, the work expected to shrink (cite profile rows), the
mechanism, a forecast of the frame-time gain and the result that would reject it.
Keep every result, including rejects and failures. Finish with RESULT.md: all
attempts with source hashes and record IDs, frame-time and per-cell absolute
latencies, failures, clocks and unresolved scope.

## Search guidance

The inherited profile shows GEMV kernels at about 99% of sampled shader time and
the compiled activation seam at about 1%. M=1 dominates the frame (14 of 15
forwards). Directions that were blocked only by v1's bit-exact rule are now open:
gate/up weight packing into one GEMV, layout transforms in preparation, fused
dual-projection or whole-MLP Metal kernels via `mx.fast.metal_kernel`, and
higher-bandwidth GEMV tiling. Bandwidth floor for one layer MLP is about 18.9 MB
of weights; compare against M4 DRAM bandwidth before claiming headroom. Reuse
native MLX paths first, one mechanism at a time; after three rejected directions
write a causal replan. Record each round with
/Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/round_progress.py as
instructed by the native launcher.

## Reuse

Read `.agents/skills/metal-kernelwiki/SKILL.md`, engine-design, hillclimb,
acceptance and metal-profile-report before selecting experiments;
engine-optimization-recipes is available too. TASK is authoritative for this
OPERATOR's gate, scope and budget: Qwen3 text gates, full-engine delivery and
Goal-mode/campaign dispatch in generic skills do not apply. Use native hmz2
`ralph_loop`, not Goal or a supervisor stand-in. The local service plus source
policy is a cooperative research trust boundary, not a hostile-code sandbox.

## History (v1, owner-stopped 2026-10-14 11:38 CST)

v1 required BF16 bit-exactness and all 7 paired blocks faster for both shapes in
two runs (about 6% admission probability for a true 5% gain on its measured
noise). Its records, under that rule: launch A/A and controls; r001 whole-MLP
compile (correct, M1 0.988x / M2 0.992x); r002 prepared transpose views (correct,
1.006x / 1.012x, rejected by stability); r003/r004 exact dual-projection MSL
(1.0x / 1.02x, rejected). Sources, notes and receipts are under `runs/` and
`evidence/v1/`. They were measured with a different unit and rule, so they are
evidence about mechanisms, not verdicts under v2; resubmitting one under v2 is
allowed once like any new source.
