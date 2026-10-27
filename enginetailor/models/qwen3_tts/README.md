# Qwen3-TTS CustomVoice on M1 Pro MPS

This bounded bootstrap reuses pinned official QwenLM/Qwen3-TTS with
Transformers 4.57.3, BF16, SDPA, batch one, speaker Vivian and eight fixed
Chinese/English utterances. It has no optimization and no qualification claim.
The candidate initially calls the identical official path. Base voice cloning,
VoiceDesign, serving, streaming, quantization and other hardware are outside
this target. The CPU smoke does not test real inference or audio quality.

`loader.py` verifies every checkpoint and official-source content pin, imports
heavy packages lazily, then explicitly places the Talker and separately owned
codec on MPS and repairs both cached wrapper devices. CPU fallback is rejected.
`reference.py` owns request observation and teacher replay. `candidate.py` is
the only candidate execution seam. No shared registry is consulted in a forward.

Use a campaign-owned environment with real upstream dependencies, including
matching torch/torchaudio releases. Temporary import stubs are unsupported.
The exact dependency versions, Python, source commit/content hashes, checkpoint
manifest, upstream manifest and effective generation configs are recorded.
The owner checkpoint projection maps pristine config content to `config.json`;
the original modified checkpoint is never rewritten.

All model commands need one existing shared Metal lease through
`python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- ...`.
Do not nest that lock when the dispatcher already owns the same lease.
Pass these arguments or the named task-contract environment pins:

| Argument | Environment pin |
|---|---|
| `--snapshot` | `ENGINETAILOR_TTS_SNAPSHOT` |
| `--upstream` | `ENGINETAILOR_TTS_UPSTREAM` |
| `--checkpoint-manifest` | `ENGINETAILOR_TTS_CHECKPOINT_MANIFEST` |
| `--upstream-manifest` | `ENGINETAILOR_TTS_UPSTREAM_MANIFEST` |
| `--environment-manifest` | `ENGINETAILOR_TTS_ENVIRONMENT_MANIFEST` |
| `--environment-manifest-sha256` | `ENGINETAILOR_TTS_ENVIRONMENT_MANIFEST_SHA256` |
| `--suite` | `ENGINETAILOR_TTS_SUITE` |
| gate `--baseline` | `ENGINETAILOR_TTS_BASELINE` |
| gate `--baseline-manifest-sha256` | `ENGINETAILOR_TTS_BASELINE_MANIFEST_SHA256` |
| gate `--criteria` | `ENGINETAILOR_TTS_CRITERIA` |
| gate `--criteria-sha256` | `ENGINETAILOR_TTS_CRITERIA_SHA256` |
| gate `--authority-receipt` | `ENGINETAILOR_TTS_AUTHORITY_RECEIPT` |
| gate `--authority-sha256` | `ENGINETAILOR_TTS_AUTHORITY_SHA256` |
| gate `--candidate-outputs` | `ENGINETAILOR_TTS_CANDIDATE_OUTPUTS` |
| gate `--audio-review` | `ENGINETAILOR_TTS_AUDIO_REVIEW` |
| gate `--out` | `ENGINETAILOR_TTS_GATE_OUT` |
| bench `--out` | `ENGINETAILOR_TTS_BENCH_OUT` |

The canonical acceptance runner filters ambient `ENGINETAILOR_*` variables.
Every required variable must be prospectively pinned in task front matter;
exporting an unrecorded shell variable does not form a workload contract.
Use output directories outside maintained runtime source.

```bash
python -m enginetailor.models.qwen3_tts.smoke
python -m enginetailor.models.qwen3_tts.run --check-environment
python -m enginetailor.models.qwen3_tts.collect --case zh_short --out /new/first-request
python -m enginetailor.models.qwen3_tts.collect --freeze --out /new/originals
python -m enginetailor.models.qwen3_tts.collect --path candidate --out /new/candidate
python -m enginetailor.models.qwen3_tts.gate --calibrate --out /new/calibration
python -m enginetailor.models.qwen3_tts.gate
python -m enginetailor.models.qwen3_tts.gate --negative-control
python -m enginetailor.models.qwen3_tts.bench
python -m enginetailor.models.qwen3_tts.profile --case zh_short --out /new/profile
python -m enginetailor.models.qwen3_tts.run --case en_short --out /new/inference
```

Freeze requires clean committed target source and all eight natural-EOS,
nonempty, finite, nonzero, unclipped outputs. It never overwrites a directory.
Each case preserves full `trajectory.pt`, `codec.int64.npy`,
`waveform.float32.npy`, listening `audio.wav` and `case.json`. The collection
manifest hashes every artifact. The PCM WAV is a listening companion; numerical
checks use the original float32 waveform. Complete utterance semantics remain
unreviewed until actually observed by an independent reviewer.

Calibration makes two independently loaded official replays of the same
original Talker and 15-codebook predictor trajectories. It separately decodes
identical full codec inputs and saves raw logits/waveforms and A/A metrics.
It writes observations only. An independent reviewer then authors a criteria
file with schema `enginetailor.qwen3_tts.v1`, status `independently_reviewed`,
`reviewer`, `reasoning`, `calibration_report`, `calibration_report_sha256` and
numeric `thresholds` containing `min_talker_top1`, `min_predictor_top1`,
`max_waveform_rmse`, `max_waveform_max_abs`. No numerical threshold or quality
PASS is invented by this bootstrap. Criteria must admit measured A/A and retain
the exact frozen corpus and protected source bindings.

Before ordinary dispatch, an independent owner-review receipt must use schema
`enginetailor.qwen3_tts.authority.v1`, status `independently_reviewed`, identified
`reviewer`, source/output `evidence`, and `policy_sha256` from `contract.py`.
It binds `baseline_manifest_sha256`, `reference_commit`, `suite_sha256`,
`criteria_sha256`, `calibration_report_sha256`, `runtime_provenance` and exact
`protected_source_files` (all target closure files except `candidate.py`).
The gate and audio adapter verify its task-pinned SHA256 before following any
acceptance evidence. No authority receipt is manufactured by this bootstrap.

Audio review is separate. Its JSON uses the same schema, an identified
`reviewer`, `baseline_manifest_sha256`, `candidate_manifest_sha256`,
`candidate_commit` and eight `cases`. Each case needs `id`, `verdict: pass`,
`observed_full_pair: true`, substantive `reasoning`, actual
`observation_evidence` and `checks` for `speech_content`, `language`, `speaker`,
`instruction`, `missing_speech`, `truncation`, `artifacts`, each `pass`.
Use pending/uncertain when observation or judgment is incomplete. Hash and
coverage validation establish provenance; they cannot establish the truth of
a listening judgment. No listening, ASR, speaker score or MOS is claimed here.

The gate fails closed if any calibration, audio review, raw artifact, runtime
provenance or exact candidate binding is missing. It compares raw forward top-1
predictions under both frozen teacher trajectories, separately checks codec
waveforms on identical inputs, then independently corrupts actual Talker
logits, predictor logits and waveform. Each affected stage must convict its
own control. Faithful and control receipts use separate exclusive children
`faithful/` and `negative-control/` of the pinned gate output root.

The benchmark retains every case's five complete outputs, completion lengths
and synchronized end-to-end samples. Its primary value is the geometric mean
of the eight case medians. Talker includes predictor work and waveform decode
is included. Load/startup and one optional suite warmup are separate; no
compilation is enabled. It does not implement a paired speedup decision or
automatically accept source. Prospective AB/BA and independent confirmation
remain task/supervisor responsibilities. No shorter-audio speedup is accepted
without the independent full audio review.

Profile saves stage wall times and a host CPU dispatch trace, which is not a
Metal GPU kernel timeline. Current/driver MPS memory is recorded; a reliable
peak-memory API is unavailable and its field remains null. Metal Instruments
and calibrated paired measurement are still needed for optimization headroom.
Actual process-lifetime peak RSS is also preserved, including startup. It is
not a GPU allocator peak or a request-only peak.
The family gate is not a registered acceptance authority until independent
source/output review and separate protected-support adoption are complete.
