# Qwen3-TTS M1 Pro MLX/MSL campaign end report

The recovered campaign produced a complete, runnable MLX CustomVoice path and
actual MSL/graph experiments. It did not produce a qualified target engine.
The final qualification boundary is blocked. The campaign entered the
`escalated` terminal state through the official CLI at2026-10-07T23:37:01Z. No source promotion,
target publication, remote push, or scientific-saturation claim is authorized
by these results.

The original18-hour budget started2026-10-07T06:34:45Z and ends
2026-10-08T00:34:45Z. New optimization work closed at23:04:45Z. One preplanned,
read-only independent confirmation then completed in the reserved verification
period. The deadline was not extended or reset.

## What actually executed

The installed original Qwen3-TTS-12Hz-1.7B-CustomVoice weights ran on the local
Apple M1 Pro16GiB in MLX: conditioning, Talker, all15 predictor codebooks and
waveform decode. Strict loading checked404 Talker/predictor and255 active
waveform-decoder weight tensors, all BF16. The unused waveform encoder was
excluded explicitly. No Torch compute fallback occurred. All eight fixed
Chinese/English requests naturally ended.

Local compilation, stateful decoder-block compilation, whole-Talker compilation
and whole hot codec-frame compilation were exercised separately. The whole hot
frame includes Talker, sampling, all15 predictor steps, next-input construction
and returned KV buffers. Native prefill/cache growth and the host EOS decision
remain explicit. Extra predictor work on a terminal EOS/cap is timed and
then discarded.24 cache-boundary/fresh-request checks preserved logits, hidden
states, live KV and offsets exactly; only three capacity specializations were
traced, not one per offset.

Custom MSL SwiGLU also executed in the actual predictor path. Its M1/M2 real-input
results, shared-trajectory logits/waveform, and eight complete free outputs
matched the explicit-parity MLX baseline bytewise. It remains disabled: the
complete MLP filter favored the available MLX local compiler
(0.361562ms versusMSL0.420250ms forM1;0.655458ms versusMSL0.687896ms forM2).
An operator filter alone is not an E2E rejection or acceptance.

## Timing observations, not admitted wins

The comparator is the locally implemented, still-unqualified explicit-parity
MLX baseline. These are not claimed MPS-to-MLX speedups. Every measurement
includes complete synchronized text-to-host-waveform work; startup and full-suite
warmup are separate. Each pair contains all eight fixed requests.

| Candidate/session | Five aggregate gains | Median gain | Disposition |
|---|---|---:|---|
| Predictor-only compilation |8.171758%,8.664360%,0.179088%,8.066662%,-0.415025%|8.066662%|Fails all-positive stability; no redraw |
| Whole hot frame, first session |6.461612%,0.192210%,15.621803%,5.777256%,5.778927%|5.778927%|Positive5/5; independently repeated once |
| Whole hot frame, independent session |4.197597%,7.482120%,7.199981%,14.193132%,10.911638%|7.482120%|Positive5/5; still unqualified |

All40 within-pair case comparisons in each session have identical tokens and
byte-identical codec/waveform artifacts. All80 measured requests per session
are finite and naturally terminated. Individual timing outliers remain: the
independent session includes a24.9487% zh_short regression in one pair, even
though every per-case median is positive. First-session worst per-case median
regressions are0.42% and0.65%. A/A calibration and interpretation of individual
outliers remain incomplete; no samples were dropped and no failed confirmation
was redrawn. No WIN or ENABLE was admitted.

## Qualification blockers

1. The original eight-case MPS freeze failed because zh_numbers hit the512-token
   cap. Every original output is retained; MLX answers never replace them.
2. Cross-backend diagnostic evidence is incomplete. The preserved short teacher
   gives Talker42/42 and predictor593/615 agreement after the measured SiLU cast
   repair; identical-input waveform relativeL2 is about0.01114. No TTS threshold
   was loosened, registered gate passed, or authoritative corruption-control
   receipt issued. `gate_mlx` is array comparison only and always exits2.
3. Full observed audio review remains unavailable. A fresh native-audio probe
   under Astra returned `audio content omitted because you do not support audio
   input`. No listening, ASR, MOS, speaker score or semantic PASS is invented.
4. The execution/search frontier remains incomplete: unassessed recipes and
   unresolved scheduling, constants, memory and quality directions are preserved.
   A promising timing signal does not establish saturation or permit deployment.

## Validation and durable evidence

An independent Astra reviewer executed the confirmation with unchanged source,
weights, suite, environment and base commit, then passed949 provenance/data
binding checks. The copied persistent dataset passed the same949 checks.
Six CPU regression tests, MLX CPU structure checking and repository smoke passed.
The installed environment matched7883 wheel RECORD entries with zero mismatches.
These checks prove their stated scopes, not audio quality or target qualification.

The canonical run archive is
`runs/qwen3-tts-m1pro-metal-18h-20261007-controlled-bootstrap/`.
Its EXTERNAL-EVIDENCE.json identifies1175 objects,351314548bytes, copied and
rehash-verified in the persistent local directory
`/Users/haiyan/Documents/Infinity/Agent4Kernel/EngineTailor-evidence/qwen3-tts-m1pro-metal-18h-20261007/`.
Large tensors/audio remain outside Git under the repository archive policy;
compact reports, exact source patch/blobs, hashes, licenses and reproduction
instructions remain on main. Existing tracked bootstrap artifacts are unchanged.

All final source/fixture/README/test bytes reconstruct exactly from reference
HEAD83ad38f plus SOURCE.patch.42 historical source versions are retained with
matching contemporaneous hashes. One obsolete, uncommitted loader.py version
from the initial pre-83ad38f MPS request could not be recovered from retained
snapshots; its recorded hash and raw outputs remain, and that preliminary run
is excluded from qualification/performance claims. Every reported MLX variant
and the clean83ad38f reference have complete source bytes.

The campaign worktree and refs are retained. No unsafe cleanup or unverified
runtime-source merge to main occurred. Only provenance/evidence is archived on
main. Missing quality authority and original/audio evidence require a separately
reviewed recovery before any future admission; the current campaign must not
silently resume optimization past its cutoff.

The machine-admitted integration head remains the generated substrate
`c6433d493f75578b3d3a382b2ca0f3537bb376d6`. The retained campaign worktree has
unqualified reference HEAD`83ad38f2d1799c4782f5a58791d6156a15b71005` plus the
new MLX working files. Bootstrap admission never occurred; this distinction
is preserved rather than updating the trusted integration pin by hand.
