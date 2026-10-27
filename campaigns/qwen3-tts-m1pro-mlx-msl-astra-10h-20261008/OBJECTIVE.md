# Owner-authorized Astra MLX/MSL continuation — 10 hours

User on 2026-10-08 explicitly requests another10-hour Astra experiment.
This is a new budgeted recovery/research round, not a reset of the previous
18-hour campaign. Parent is escalated and stays immutable. Use gpt-6-astra
xhigh for manager, independent reviewers and any future workers.

## Fixed target and source status

Qwen3-TTS-12Hz-1.7B-CustomVoice, original local checkpoint, BF16 execution,
one Apple M1 Pro16GiB, batch1, MLX full execution plus measured custom MSL.
Keep the existing four Chinese/four English texts and speaker/instruction
settings. Source root descends from generated basec6433d4; inherited reference
83ad38f and archived SOURCE.patch are restored byte-for-byte under the new
campaign integration branch. This is a controlled unqualified recovery snapshot,
NOT accepted source, qualified continuation, or permission to set integration
admission pins manually. Ordinary worker dispatch remains barred until trusted
bootstrap/quality authority is independently reviewed and actually passes.

Read the prior END-REPORT and archive REPRODUCE first:
- campaigns/qwen3-tts-m1pro-metal-18h-20261007/END-REPORT.md
- runs/qwen3-tts-m1pro-metal-18h-20261007-controlled-bootstrap/REPRODUCE.md
- runs/qwen3-tts-m1pro-metal-18h-20261007-controlled-bootstrap/SOURCE-MANIFEST.json

Prior complete MLX execution succeeded,8/8natural EOS. Whole-frame compilation
showed5.78% and independently7.48% median E2E gain against parity MLX, with exact
within-pair output bytes, but A/A/outliers and qualification remain incomplete.
MSL SwiGLU ran correctly yet lost to localMLXcompile on complete MLP consumer.
Do not repeat that same losing implementation without a new measured hypothesis.
No previous WIN/ENABLE or registered gate PASS exists.

## Existing assets to reuse

Existing root: /tmp/enginetailor-qwen3-tts/qwen3-tts-m1pro-metal-18h-20261007.
MLX env: <root>/mlx-venv/bin/python. Reference env and source/config paths are
in prior bootstrap manifests and REPRODUCE; verify existence before use.
Persistent raw archive:
/Users/haiyan/Documents/Infinity/Agent4Kernel/EngineTailor-evidence/qwen3-tts-m1pro-metal-18h-20261007.
Read all prior outputs without rewriting. Write NEW captures beneath this
campaign's name and bind exact source bytes, environment, weights and protocol.
The old worktrees were removed by external cleanup; archive-main was restored
and this campaign source reconstructed. Never use stale absolute worktree paths.
Do not modify shared SoundMind or captured reference environments/weights.

## First priority: numerical and reference closure

Localize the residual predictor discrepancy on shared codec trajectories:
Talker42/42 but predictor593/615 (~96.42%) and waveform relL2~0.01114 on the
prior short teacher. Inspect normalization, activation cast order, matmul
accumulation, attention and codec producer/consumer seams against the frozen
MPS computation. Pin tolerances prospectively, preserve original judge, never
weaken it after observing a result. The old gate_mlx is diagnostic only and
always exits2; do not rename that to a passing gate.

Resolve prior zh_numbers512-cap versus standalone1024-cap divergence by checking
RNG/request/cache state and fixed generation, not cherry-picking favorable
samples. Freeze a full complete original corpus once in this NEW experiment,
with explicit relationship to the failed old attempts. Preserve all texts;
any changed cap/policy is a prospective new protocol, not retroactive repair.
Use source-bound codec replay and decoder comparisons plus a convicted negative
control. Register a real independently reviewed TTS gate and bootstrap receipt
only after its prerequisites actually pass. Controlled protected infrastructure
changes require a compiled owner-review scope and independent source review.

## Optimization research continues in parallel with unresolved admission

The owner still wants extreme MLX/MSL E2E performance. Pending observed audio
review must not cause idle time: bounded unqualified source migration, profiling,
numerical localization and MSL research remain explicitly authorized on the
campaign branch. No ordinary candidate dispatch, accepted integration, qualified
delivery or speedup claim until authority/quality is satisfied.

Use the measured stock phase profile: Talker~34%, predictor~40%, codec~13%,
conditioning~11% under diagnostic phase synchronization. Re-profile as needed.
Evaluate whole-frame graph/KV state reuse, predictor scheduling and actual
MSL opportunities in attention/cache, projection+activation/residual boundaries,
codec conv/upsampling or weight/layout reuse. Existing MLX fast operations and
compiler are required baselines. Local subgraph, block and whole-step graph
are distinct scopes; don't call a leaf-kernel change complete graph optimization.
No silent quantization, different checkpoint, shorter audio, Torch fallback,
or omitted codec/transfer cost. BF16 original weight identity remains fixed.

Calibrate same-source A/A with bounded overhead, then preregister paired AB/BA
protocol and noise decision. Measure full synchronized text-to-host-waveform,
with fresh equivalent state, same suite/settings, raw duration/frame counts,
startup/warmup separated. Confirm prospective gains once independently, no
redraw or discarded outliers. Report stock-reference/MLX comparisons separately
from optimized-MLX versus stock-MLX. Failed hypotheses remain archived.

## Quality and implementation authority

Audio semantics must be observed; hashes and no-clipping are insufficient. Use
an actually supported audio reviewer or expose pairs for human review. Never
invent listening/ASR/MOS/speaker scores. When unavailable, explicitly retain
unqualified status while executing permitted research. Required end report:
what ran in MLX/MSL, numerical errors, actual audio review, latency/RTF and
remaining work. Do not call the task completed merely because the clock expired.

## Liveness and budget

10h wall from this campaign created_utc. One Metal job at a time under the shared
/tmp/enginetailor-metal.lock through orchestrate.lock_run; no nested locks.
Every model/profile call has external timeout starting after lock acquisition,
bounded by remaining time. Maximum24 ordinary tasks,90-minute per-worker cap.
Reserve last60minutes for exact-tip checks, archives and reproducible deliverable.
Do not reset/extend either campaign budget. Parent18h archives stay terminal.

Start canonical manager/supervisor loop and maintain tracked Goal. Directly
continue implementation; do not wait on old /root/tts_bootstrap_impl. Any helper
wait is <=120seconds per call; inspect concrete progress at least every10minutes,
interrupt a helper with no artifact/process progress and take over instead of
waiting for hours. CPU/source work proceeds while a bounded GPU job runs.
Produce a source/evidence progress note every15minutes or completed experiment.
Only one controller edits PLAN/dispatches. Independent reviewers use Astra xhigh.

The initial restoration is not a numerical rerun. First verify the24-file
manifest, run cheap structure tests and one bounded MLX utterance, then pursue
the unresolved numerical seams and performance mechanisms. Read/register the
existing ecosystem intake or refresh expired pins before ordinary dispatch.
No push or runtime promotion without qualification. Archive before cleanup;
retain worktrees and local outputs at completion for user inspection.

## Latest owner extension: 24 hours total and metal-kernelwiki

The owner explicitly extends this same campaign to24h TOTAL from its original
created_utc and requires using their metal-kernelwiki. OWNER-EXTENSION-24H.json
is the exact time contract, superseding all older10h deadlines and cutoff notes.
Keep Astra xhigh, checkpoint, MLX/MSL, quality rules and existing raw evidence.
Do not restart the clock or create another controller. Preserve every already
launched measurement's protocol and timeout; extended budget permits NEW bounded
trials, never resampling a failed result for a favorable outcome. Reserve the
last hour under the new deadline for verification/archive. Reconcile any already
prepared old-deadline sealer/timer so it does not terminate this authorized round
prematurely; alter only this campaign's scheduled lifecycle helpers.

Treat metal-kernelwiki as an owner-required source for relevant MSL mechanisms,
source examples and prior evidence. Inspect its README/AGENTS/query interface,
pin the version, and record retrieved entries and applicability to M1Pro, BF16,
actual shapes and complete-consumer costs. Knowledge-base claims remain trial
hypotheses until measured here. Continue numerical closure and credible MLX/MSL
research; do not block all research on unavailable audio-review capabilities.

Metal KernelWiki is now available locally. Read METAL-KERNELWIKI.json for the
exact checkout, revision, skill entry and initial query results. Use the
repository template directly; no global skill install is required. Prioritize
msl-gemv reduction/cancellation and matrix accumulation for the residual
predictor mismatch, and MLX cache/async/compiler/consumer mechanisms for E2E
headroom. Do not repeat failed candidates without changed preconditions.
