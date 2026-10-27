# Qwen3-TTS bring-up and performance optimization — 18 hours

Owner request: update EngineTailor, start a new target from generated base,
bring up Qwen3-TTS using existing local weights, then optimize performance.
Manager and every experimental worker must use Codex gpt-6.1-sol with xhigh.

## Confirmed model facts

Local model: Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice.
Checkpoint directory: /Users/haiyan/Documents/Infinity/Agent4Kernel/models/Qwen3-TTS-12Hz-1.7B-CustomVoice.
HF cache ref: 0c0e3051f131929182e2c023b9537f8b1c68adfe (not yet a
verified content identity). The local config has a pristine sibling and was
patched for Transformers 5.x. Preserve the existing files. Bind every consumed
weight/tokenizer/config/codec asset by content before establishing a baseline.
Never infer that the cache ref authenticates a modified local config.

Existing exploratory code: ../qwen-tts-env/Qwen3-TTS-main and gen_tts.py,
with PATCHES.md. This is an unqualified compatibility experiment, not a trusted
reference. The small qwen-tts-env/.venv lacks torch; SoundMind/.venv has torch
2.12.1 and Transformers 5.12.1 but lacks several upstream dependencies.
Do not modify another application's environment or promote import stubs into
a full-support claim. Prepare a separate target environment if needed.

Hardware and execution host CONFIRMED by owner: this MacBook Pro, Apple M1 Pro,
16 GiB unified memory, Metal. Use a model-specific MPS reference and evaluate
MLX/Metal candidate execution as appropriate; never silently fall back to CPU
while reporting Metal timings. Initial BF16 checkpoint identity is fixed;
validate actual device dtype support and pin the execution precision before
freezing originals. No remote B300 task is requested.

## Scope and initial workload

CustomVoice batch-one text-to-waveform inference using the installed checkpoint;
no Base voice cloning or VoiceDesign claim. Pin speaker/language/instruction,
precision and generation/stopping settings before optimization. Use eight real
utterances: four Chinese and four English, covering short interaction, longer
narration, punctuation/numbers and tone instructions. Use stock speaker mappings
and hold the text corpus fixed. Select practical length limits during bring-up,
record any truncation, and never reward candidates for generating less audio.

Primary: geometric mean synchronized end-to-end text-to-waveform latency on the
fixed workload. Include Talker, Code Predictor and waveform decoder. Report
real-time factor, generated duration, codec frame count, peak memory and phase
latency; first-audio latency only when actual streaming is implemented. Startup
and compilation are separate. No excluded codec cost or synthetic-only win.

## Controlled bring-up before optimization

Start campaign integration at the exact reviewed base projection. Implement
one small model-specific execution closure with local loading, explicit state,
reference, gate/control, benchmark and input/output capture. Prefer a callable
upstream implementation. Pin source revision/license and inspect its real
checkpoint loading, talker/code predictor and speech tokenizer execution.
Reference/gate adaptation is protected owner-review work, separate from ordinary
candidate dispatch. Freeze and independently review bootstrap evidence before
handing control to the ordinary manager and supervisor; never disable guards
or claim a label-only launch config supports TTS.

First run an unoptimized real request, then freeze this experiment's original
audio, codec tokens, finish reasons, timing inputs and provenance. Do not replace
originals after an optimization. Verify no NaNs, silence, clipping, missing
speech, early truncation, wrong language/speaker or missing codec frames. Pin a
TTS-appropriate numeric contract after baseline reproducibility calibration:
teacher-forced codec prediction where applicable and waveform/codec decoder
checks on identical token inputs. Require a deliberately corrupt negative
control. Audio quality review is separate from text-token agreement; full audio
pairs and review evidence are mandatory. Do not invent MOS/ASR/speaker scores or
claim listening evidence without actually inspecting audio. If independent
semantic evaluation is unavailable, retain outputs and mark acceptance blocked.

## Optimization loop

Perform broad online ecosystem retrieval, then register exact snapshot/intake.
Candidate references include official QwenLM/Qwen3-TTS and hardware-applicable
execution implementations. CUDA graph and vLLM-Omni candidates apply only to
appropriate NVIDIA targets; do not transfer their performance claims to Metal.
Profile the working stock path before choosing edits. Assess graph compilation
at subgraph, decoder-block and whole-step levels, KV/cache allocation, attention,
projection/MLP, host synchronization, code predictor scheduling and codec decode.
Reuse before custom kernels. Preserve one owner for request/cache/graph state.
No uncontrolled quantization or model substitution under the original target.

Each task pins prospective paired timing, quality, budget and integration rule.
Run a bounded same-source A/A before trusting a small gain. Initial timing
proposal: five AB/BA pairs, raw per-case times, improvement reproduced by an
independent rerun, no unexplained >3% case regression; amend prospectively if
calibration shows this cannot resolve the claimed effect. A performance label
requires measured gain under the fixed quality contract. Correct but unqualified
bring-up is recorded as such, never as a speedup WIN.

## Budget and execution

18 hours wall-clock including controlled bring-up, starting when the experiment
actually launches; one active accelerator worker, max 24 tasks, 90-minute worker
limit. Reserve the final 90 minutes for exact-tip qualification, archiving and
reproduction instructions. Do not reset deadline on resume. Budget exhaustion
with unresolved support or search coverage is incomplete, not saturation.

Use existing gpu-run leases on broker-managed NVIDIA hosts, or one existing
machine-wide measurement lock for Metal; all reference/candidate jobs and
services must follow the same custody rules. Do not interrupt unrelated work.
Use gpt-6.1-sol xhigh for bring-up, manager and workers; tracked Goal required.
After reviewed bootstrap, use the canonical campaign start/loop (manager plus
deterministic supervisor). Do not report live until goal/model settings and
actual execution activity are observable. Archive every outcome, retain exact
source/evidence, and promote only independently qualified source.

## Explicit owner-authorized bootstrap delegation and controller handoff

The owner's request is model support PLUS optimization, so the initial manager
has a bounded controlled-bring-up role before ordinary optimization dispatch.
This section overrides the ordinary manager template's assumption that a working
reference/gate already exists. Read the campaign integration_worktree from state
and perform target-source bring-up ONLY there, on campaign/<name> descended
from the exact base. Do not write runtime source on main/base. Initial allowed
surface: new enginetailor/models/qwen3_tts target code, target-local input and
measurement fixtures, and the minimal reviewed registry/guard/semantic/adapter
support genuinely required by this audio model. Compile an owner-review task
before protected infrastructure changes. Do not use ordinary campaign dispatch
for that protected work. You may delegate a bounded bootstrap implementation
and a separate independent review to gpt-6.1-sol xhigh agents. Keep one controller.
Do not reinterpret missing TTS support as permission to immediately stop.

First actions: read current lifecycle/bring-up templates, record PLAN.md and a
phase-0 progress note, freeze a local checkpoint manifest, prepare a separate
target environment, and execute the smallest real CustomVoice request under
one Metal lock. Existing SoundMind environment is read-only bootstrap tooling,
not a place to pip-install packages. Upstream code and patch logs are evidence;
compare pristine official 4.57.3-compatible execution before trusting ad-hoc
5.12 compatibility patches. Do not edit the original checkpoint or gen_tts.py.

Bootstrap completion requires independent review of source and actual outputs,
frozen originals, a negative control and registered trusted gate/measurement.
Use the repository's reviewed bootstrap receipt adoption where applicable.
After adoption, enter the canonical manager/supervisor bounded-worker loop;
all further candidate tasks use normal dispatch, guard and independent verify.
Do not relax semantic review or mark audio as listened-to without observation.
If quality review is unavailable, preserve numerical/performance diagnostics as
unqualified and explain the missing evidence. No misleading TTS accuracy claim.

Record and register broad ecosystem intake before the first optimization task.
The initialization intentionally leaves intake required/unregistered until
actual model/precision and local code pins are established. This blocks ordinary
candidate dispatch, not the owner-authorized phase-0 bring-up. Candidate sources:
https://github.com/QwenLM/Qwen3-TTS (official oracle),
https://github.com/Blaizzy/mlx-audio (check exact Qwen3-TTS CustomVoice support),
and other relevant sources discovered through current primary-source review.
Pin current commits/licenses; do not import claimed speedups as measured facts.

All Metal/model work uses the shared lock /tmp/enginetailor-metal.lock through
orchestrate.lock_run, or the same inherited campaign lease when dispatcher owns
it. Never nest-lock a worker that already holds the lease. Inspect pre-existing
work before measurement. At launch PID 90290 was running another user's prior
CPU gen_tts.py invocation from qwen-tts-env: do not signal or kill it, and do
not claim clean paired performance while CPU/unified-memory contention remains.
Continue independent CPU/source preparation while waiting.

At 16.5 hours stop new optimization dispatch. Before 18 hours archive all
results, qualify the exact tip where possible, record incomplete items, and
transition campaign state to the legitimate terminal status using the CLI.
No remote push requested for this campaign. Keep local reproduction files and
an end report. Never extend or reset the deadline on restart.

## MPS repair performed before manager dispatch

Read bootstrap/mps-placement/README.md first. The device-placement regression
is fixed, the exploratory 5.12.1 run was interrupted, and the pristine pinned
4.57.3 run produced audio under a cap but still requires natural EOS/quality
validation. Existing CPU process 90290 is no longer running; do not act on the
prior launch-time PID note. Treat gen_tts.py and run_reference_mps.py as preserved
diagnostic evidence, not a qualified target implementation. All numerical and
quality claims above remain prerequisites. The manager may reuse the proven
placement mechanism while independently validating source and waveforms.

The 18-hour clock is the original campaign created_utc; initial MPS diagnosis
counts as bring-up time. Do not reset created_utc or extend the wall budget.

## Final prelaunch repair outcome

The pristine 4.57.3 MPS path now naturally terminates: 293 generated tokens,
last token equals EOS 2150, 292 codec frames, 23.36 seconds of output. See
bootstrap/mps-placement/reference-natural-eos.log and SHA manifest. Model/GPU
execution is fixed. Audio semantics remain unreviewed; bootstrap must collect
and verify the representative suite before accepting optimization. Keep this
untuned reference as the initial comparison. Do not use the clipped cap192 run.
The parent has finished editing/dispatching; you are now the sole controller.
The bootstrap Python is qwen-tts-env/reference-venv/bin/python, not the original
empty qwen-tts-env/.venv. If preparing fuller dependencies, use a campaign-owned
environment and do not mutate SoundMind or the captured reference environment.

## Owner backend requirement: MLX and MSL

The owner explicitly requires MLX + Metal Shading Language for the optimized
execution path. Read [OWNER-AMENDMENT-MLX-MSL.md](OWNER-AMENDMENT-MLX-MSL.md).
This supersedes earlier wording that left PyTorch/MPS and MLX as equivalent
product choices. PyTorch/MPS remains the reference; the budget is unchanged.

## Latest owner model override: Astra

Read [OWNER-AMENDMENT-ASTRA.md](OWNER-AMENDMENT-ASTRA.md) first. The user now
requires gpt-6-astra xhigh for manager and future workers, superseding all earlier
gpt-6.1-sol selections. MLX/MSL scope and original deadline remain unchanged.
