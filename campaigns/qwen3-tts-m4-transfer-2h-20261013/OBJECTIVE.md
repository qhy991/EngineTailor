# Qwen3-TTS M4: bounded transfer of existing Metal experience

The user requested actual attempts to transfer feasible optimizations from all
current Metal branches to Qwen-TTS and explicitly chose the current M4. This
first round is bounded to two hours from campaign initialization, six bounded
tasks/scopes, one physical Metal owner, and at most one performance candidate
after readiness/quality and current headroom evidence. Reserve the last20minutes
for durable source/evidence/report closeout. No automatic extension or revival
of old M1 Pro experiments. No remote publication requested.

## Fixed target

Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice, official model revision
0c0e3051f131929182e2c023b9537f8b1c68adfe, original BF16, Apple M4/16GiB,
standalone B1 CustomVoice Vivian, four Chinese/four English natural utterances
and the retained source's exact sampling/EOS protocol. Stable target id:
qwen3-tts-12hz-1b7-customvoice-m4-bf16-b1-v1.
No quantization, replacement model, text-only correctness threshold, shorter
audio, changed seed or relaxed cap to manufacture a win.

## Readiness and source restoration

Read reports/qwen-tts-m4-transfer-20261013/TRANSFER.md and SUBSTRATE-REVIEW.md.
Source282adc1dc5af4c48ffd17ea2f41e75cc5a24b7ee is locally available, source-tree
7ac018082a326ac4cf7fe821a277bee3e6f23026, and remains unqualified. Its two target
CPU smokes and six tests passed in the parent's detached source checkout at
/Users/haiyan-mini/.codex/worktrees/qwen-tts-metal-transfer/EngineTailor.

Restore only the inventoried qwen3_tts runtime/test closure in the isolated
campaign checkout as controlled unqualified bring-up. Record exact source blobs
and restoration; do not merge its old control-plane files or admission pin.
Do not copy TTS runtime to main or pretend restoration is bootstrap admission.
Review current AGENTS, PHILOSOPHY, ARCHITECTURE, engine-design and applicable
profiling/acceptance skills in the decision role.

Existing assets directory:
/Users/haiyan-mini/Agent4Kernel/qwen-tts-m4-transfer-20261013.
The parent is downloading original checkpoint assets with the tracked
prepare_assets.py. Wait for ASSETS COMPLETE and checkpoint-manifest.json; do
not spawn a duplicate download or use partial files. The isolated venv has
MLX/Metal0.32.3, Transformers5.19.0, NumPy2.5.3 and mlx-audio at
70f4add32911bab6f869b824864ad9f1e24dcb97; dependency check passed. Source and
environment manifests exist. Independently verify wheel/source provenance.
Create a separate MPS-reference environment with pinned official upstream
022e286b98fbec7e1e916cb940cdf532cd9f488e as needed. Never change shared packages.
Archive licenses and exact package inventories. Available disk initially31GiB.

Current controller has no registered TTS acceptance gate. Existing gate_mlx is
diagnostic-only and must keep exit2. Historical M1 reference was repaired and
frozen but every tested predictor case still failed its TTS98% floor. Do not
adopt old reference outputs on new M4 hardware. First establish new official
M4 originals, live corruption sensitivity and numerical/real-audio evidence.
Any additive TTS authority/bootstrap infrastructure requires separate bounded
independent review; no ordinary candidate dispatch before its trusted gate is
eligible. Do not disable guard, edit the reference semantics, or register a
diagnostic merely to make task compilation pass.

Read-only source/environment/stock measurements and explicitly unqualified
diagnostic preparation are within this requested attempt. Pin each bounded
scope before execution, retain output/source identities and never call it an
accepted task or fabricate .task-contract.json if the compiler refuses it.
If acceptance infrastructure cannot be completed, return actual baseline and
source-bound diagnostic findings, full audio files and exact blockers within
this round. Do not spend the entire budget rewriting the framework.

## First experiment selection

Profile actual TTS consumers. Highest-priority transferable methods are
cast-preserving compilation, explicit-state/capacity-specialized graph boundaries,
packed residual ownership and shape-preserving scheduling. Existing TTS source
already implements predictor, block, Talker and whole-frame compilation; mere
enablement or code existence is not a new measured gain. Prefer one smallest
changed consumer supported by current headroom. Review rejected TTS trials and
ASR/Clef/Qwen-Image negative transfers in TRANSFER.md before selection.

Preserve real dependency order: the15 residual codebooks are autoregressive,
so MiniCPM independent-row batching is not directly legal. Position-table/constant
hoisting requires proof of repeated materialized work; lazy folding may already
remove it. Whole-frame timing charges its terminal extra predictor work and
host waveform materialization. Counters and overlapping host/GPU intervals
cannot establish recoverable time or speedup.

Record broad online ecosystem snapshot and review/intake for exact M4 target;
register before ordinary dispatch. Pin real utterances/settings/corpus before
candidate source edits. Independently review full actual original/candidate
audio; do not infer listening from arrays or ASR. Missing observation remains
pending. Keep ≥98% historical TTS Talker/predictor floors as constraints in any
reviewed adaptation, not a borrowed text-model waiver; review waveform criteria
prospectively against reference A/A and controls.

Prospective performance admission, only after trusted quality authority:
complete text-to-host-waveform latency, five alternating AB/BA pairs with all
eight cases, each paired geometric-mean ratio<1, overall median ratio<1,
every case median ratio<=1.03, and an independent once-only confirmation under
the same rule. No fixed positive gain floor for ENABLE. First calibrate equal
state A/A and preregister resource/noise limits before candidate data. A failed
calibration or confirmation is inconclusive/STOP, never favorable retry. Record
duration, codec frame count, RTF, startup and memory separately; final numerical,
semantic and resource gates remain authoritative.

## Shared hardware and liveness

Use canonical campaign start (manager tracked Goal plus deterministic supervisor).
The manager exclusively owns subsequent planning/source coordination. Root's
bootstrap chat becomes a read-only observer after launch. Use only legal
registered task directions/phase transitions; preserve all historical failures.

The current M4 lock is /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock
(confirmed in current Qwen-Image, Qwen3 and Clef objectives). Acquire that same
machine-wide lock; additionally the historical /tmp/enginetailor-metal.lock
when needed for compatibility. Every inference,
correctness, timing, profiler and device compilation shares one owner and a
bounded timeout after acquisition plus the campaign deadline. No competing
scheduler or model resident between jobs. Concurrent CPU preparation is allowed.
CPU substrate smoke passes with SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX14.5.sdk.
The default CommandLineTools linker cannot parse the installed macOS27 SDK;
the Xcode clang attempt separately lacked standard C++ headers. These failed
environment attempts remain in the asset directory's substrate logs. The older
SDK override is for CPU smoke only, not a change to target Metal qualification.

## Closeout

Write END-REPORT.md, reproduction commands, exact retained candidate/source,
all negative/unrun results, measured scope and unresolved directions. Archive
raw evidence under this campaign's asset/evidence root and compact receipts on
main without including unrelated dirty files. No accepted gain without fresh
independent numerical, audio and performance verification. Qualified source
still requires final target delivery; otherwise explicitly stopped_incomplete
or evidence-backed escalation, never saturation. Keep rejected source archived
and do not promote it. No new research after the100-minute cutoff.
