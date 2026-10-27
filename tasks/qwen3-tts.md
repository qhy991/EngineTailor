# TASK: Qwen3-TTS-12Hz-1.7B-CustomVoice on Apple M1 Pro and M4, fixed eight-utterance CustomVoice suite

This is the shared lane spec of `campaign/qwen3-tts`, one branch for both
hardware lanes. It follows the section layout of [TEMPLATE.md](TEMPLATE.md)
but has **no v2 front matter**: there is no registered TTS acceptance gate, no
compiled campaign state, no admitted intake and no backlog item, so every
contract field (`gate_module`, `benchmark_command`, `win_bar`, `floor_item`,
`direction_id`, …) would be invented. Add the front matter only when a
reviewed gate exists. Until then this file cannot be dispatched.

Every attempt so far, with outcome and dead ends, is in the
[shared ledger](../docs/research/qwen3-tts/LEDGER.md). Read it before choosing
a direction.

## 1. Target (fixed; do not change)

- Model: `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, revision
  `0c0e3051f131929182e2c023b9537f8b1c68adfe`, original BF16 weights (`model_type
  qwen3_tts`). Three parts: the Talker (28-layer autoregressive decoder, hidden
  2048), the Code Predictor (5 layers, hidden 1024, 15 sequential forwards per
  frame for codebooks 1-15) and the codec waveform decoder at 12 Hz frames.
  The unused waveform encoder is not loaded.
- Checkpoint pins (per host; the manifests differ in schema, not in model):
  - M1 Pro: [checkpoint-manifest.json](../targets/qwen3-tts-12hz-1b7-customvoice-m1pro-metal-b1/checkpoint-manifest.json)
    over the local copy `/Users/haiyan/Documents/Infinity/Agent4Kernel/models/Qwen3-TTS-12Hz-1.7B-CustomVoice`
    (pristine config projected as `config.json`; a Transformers-5 patched
    config must never overwrite the original).
  - M4: [checkpoint-manifest.json](../experiments/qwen-tts-predictor-mlp-m4-20261014/dependencies/checkpoint-manifest.json)
    over `/Users/haiyan-mini/Agent4Kernel/qwen-tts-m4-transfer-20261013/snapshot`.
- Upstream source pins: mlx-audio `70f4add32911bab6f869b824864ad9f1e24dcb97`
  (MIT; every imported Python file is checked against
  [mlx-upstream-manifest.json](../targets/qwen3-tts-12hz-1b7-customvoice-m1pro-metal-b1/mlx-upstream-manifest.json)
  on M1 Pro, [this one](../experiments/qwen-tts-predictor-mlp-m4-20261014/dependencies/mlx-upstream-manifest.json)
  on M4). The MPS reference uses official QwenLM/Qwen3-TTS
  `022e286b98fbec7e1e916cb940cdf532cd9f488e` (Apache-2.0) with Transformers 4.57.3.
- Hardware lanes:

  | Lane | Host | Target id | Notes |
  |---|---|---|---|
  | M1 Pro | laptop, Apple M1 Pro, 16 GB | `qwen3-tts-12hz-1b7-customvoice-m1pro-metal-b1` | Reboot first, adapter >= 60 W, heavy desktop apps closed; both Metal locks |
  | M4 | Mac mini, Apple M4, 16 GB | `qwen3-tts-12hz-1b7-customvoice-m4-bf16-b1-v1` | Rebooted, otherwise idle host; end-to-end blocks with any swap write are void |

  Each lane qualifies on its own hardware. A result on one lane is not
  evidence for the other.
- Workload: standalone batch 1, CustomVoice speaker Vivian, the eight fixed
  utterances in [utterances.json](../enginetailor/models/qwen3_tts/testdata/utterances.json):
  `zh_short`, `zh_narration`, `zh_numbers`, `zh_tone`, `en_short`,
  `en_narration`, `en_numbers`, `en_tone`, seeds 42-49 in that order, two with
  an instruction. Generation as pinned there: non-streaming, sampled
  (`top_k` 50, `top_p` 1.0, temperature 0.9, repetition penalty 1.05, same
  settings for the subtalker), `max_new_tokens` 512, EOS token 2150, natural
  EOS required. Out of scope: voice cloning, VoiceDesign, streaming, serving,
  quantization, shorter audio, changed seeds or caps.
- Calibration seeds are not the workload. The proposed gate's distribution
  check (R4, section 1b) runs the same eight utterances at extra seeds (case
  seed + 1000 j: j = 1-16 for stock and each candidate, 17-32 for stock's A/A
  twin) to measure output distributions. Those runs are never timed; the
  timing workload stays at seeds 42-49.
- Success metric (not yet registered): complete text-to-host-waveform latency
  of the eight-case suite, warmup excluded, waveform decode and host transfer
  included; also report per-frame time and real-time factor.

## 1b. Gate status (read before claiming anything)

- **No registered TTS acceptance gate exists on either lane.**
  `enginetailor.models.qwen3_tts.gate` is the MPS family gate; it fails
  closed until independently reviewed criteria, an authority receipt and an
  audio review exist, and none do. `enginetailor.models.qwen3_tts.gate_mlx`
  compares saved arrays and always exits 2 (diagnostic only).
- The "98% floor": MLX predictor teacher-forced top-1 agreement against the
  repaired MPS reference (d01cc30), per case, on the frozen numerical reference
  trajectories (706 codec frames, 714 Talker rows, 10,590 predictor rows). On
  M1 Pro the latest complete run gave 10,053/10,590 (94.9%) for the stock
  parity path; every predictor case is below 98% and every Talker case passes.
  The short shared-trajectory diagnostic gave Talker 42/42, predictor 593/615
  and waveform relative L2 0.0111. The per-case 98% floor matches the Qwen3
  text gate's teacher-forced top-1 bar in AGENTS.md. No reviewed TTS criteria
  file (`min_predictor_top1` and the other three thresholds, to be set from an
  MPS A/A calibration) was ever written, so no TTS-specific evidence supports
  98% or any other value yet.
- Frozen originals: M1 Pro MPS corpus manifest
  `e7cbf34597a7f531f18fd73fe83eeb9d74426cbff68dfa5eef0e396df26d1a58`, numerical
  reference `f0c6c6d78c725697ed213273faf57733751b9503a125517003f3d19e42bcfcae`,
  under `/Users/haiyan/Documents/Infinity/Agent4Kernel/EngineTailor-evidence/qwen3-tts-m1pro-mlx-msl-astra-12h-20261009`.
  M4 MLX originals (stock parity path, frozen once 2026-10-14) under
  `/Users/haiyan-mini/Agent4Kernel/qwen-tts-e2e-m4-evidence-20261014` on the mini.
- What has passed instead: the M4 end-to-end research trial requires the same
  natural EOS, all 16 codes per frame and byte-identical float32 waveforms as
  the frozen M4 originals. That is right for an exact-arithmetic candidate, is
  not a quality gate and cannot admit a non-exact candidate.
- Audio listening review: pending on both lanes (M1 Pro review pack of 16
  clips exists, no verdicts).

A future gate must be designed and reviewed before any candidate is admitted.
Do not relax a threshold silently; if stock fails a budget, report the numbers
and propose options.

- Proposed gate (2026-10-18, not yet reviewed or registered):
  `enginetailor/models/qwen3_tts/qualify_mlx.py`. FP32 oracle (the same mlx-audio
  code with FP32 activations; F32 codec), teacher-forced Talker and Predictor
  decisions on frozen stock codes, a margin rule (a decision at stock margin m
  may change only where m/2 <= 1.05 x stock's p99 drift from the oracle in that
  case and stage, or toward the oracle), drift budget 1.05x stock, the eight
  utterances end to end (natural EOS, codes; codes that differ from stock need
  the audio review). On the M1 Pro (ledger row 14) stock passes and 944fd18d
  passes the numerics but changes the sampled codes from frame 1-2, so it needs
  the audio review. Stock is at 94.0 % Predictor top-1 against the FP32 oracle:
  the old absolute 98 % floor is not part of this gate (user decision pending).
- Proposed distribution check R4 (2026-10-18, user decisions: end to end is
  judged by distribution; the Predictor is judged end to end with no absolute
  top-1 floor; no quantization; the 1.05x drift budget stays; add an ASR
  intelligibility check with Qwen3-ASR). A new criterion beside R1-R3, which
  keep their semantics. Seed-paired code equality says nothing after a numeric
  change (sampling diverges at frame 1-2), so a non-exact candidate is judged by
  its outputs over 16 calibration seeds against stock's 16: (a) every run
  valid as in R3; (b) per utterance, the mean frame count within stock's
  [min, max]; (c) per codebook, the mean Jensen-Shannon divergence of one
  seed's code histogram from stock's pool of the other seeds at most stock's
  own p95; (d) per utterance, the mean Qwen3-ASR-1.7B error rate (CER for
  Chinese, WER for English) at most stock's p95 plus one reference unit. The
  texts spell numbers out, so both arms go through the same ASR, never against
  zero. Thresholds and their derivation are in the `qualify_mlx.py` docstring
  and comments.

## 1c. Phase evidence (measured, unqualified)

- M4 stock, synchronized phase diagnostic of the eight-case suite (2026-10-13,
  53.50 s wall): conditioning 1.21%, autoregression 92.66% (Predictor 49.02%,
  Talker 42.70%, sampling 0.71%), codec decode 6.13%. Unprofiled: 654 frames,
  52.32 s audio, 54.84 s wall, real-time factor (wall/audio) 1.048, MLX
  process-lifetime allocation peak 5.76 GB. Source:
  [M4 transfer result](../campaigns/qwen3-tts-m4-transfer-2h-20261013/RESULT.md).
- M4 Predictor MLP is about a quarter of a frame; its +11.8% operator gain
  became +1.66% end to end.
- M1 Pro (2026-10-18, contended host, synchronized phases, ledger row 14):
  Talker 18.01 s (35.4 %), Predictor 26.63 s (52.3 %), codec 4.23 s (8.3 %),
  conditioning 1.34 s, sampling 0.55 s of 50.87 s wall for 53.60 s audio
  (RTF 0.949; warm unprofiled 0.921); 670 frames; MLX peak 6.08 GB. The
  whole-hot-frame compile signal (+5.8%, +7.5% medians, unqualified) predates a
  codec FP32 promotion found later, so it does not carry to the corrected source.

## 1d. Readiness

- Runtime source on this branch: `enginetailor/models/qwen3_tts/` (byte-identical
  to retained source 282adc1dc). Default is explicit-parity MLX; experimental
  flags are documented in its [MLX README](../enginetailor/models/qwen3_tts/mlx/README.md).
- M4 trial code: [experiments/qwen3_tts_m4_e2e](../experiments/qwen3_tts_m4_e2e/README.md),
  frontier kernel `kernel_944fd18d.py`. Its scripts still name the mini's paths
  and the pre-rewrite commit 282adc1dc (rewritten 623285d6d).
- CPU checks: `python -m enginetailor.models.qwen3_tts.smoke`,
  `python -m enginetailor.models.qwen3_tts.smoke_mlx`,
  `python -m pytest tests/test_qwen3_tts_mlx.py`.
- Missing before any optimization run: a reviewed gate (above), A/A
  calibration with demonstrated admission power on the lane's host, and a
  per-lane MLX environment (the M1 Pro research venv lived under `/tmp` and is
  gone; rebuild from [requirements.txt](../targets/qwen3-tts-12hz-1b7-customvoice-m1pro-metal-b1/requirements.txt)
  with Python 3.12, or reuse the M4 `requirements.lock`).

## 2. Ground rules

- Follow AGENTS.md: the MPS reference and the trusted judges are not edited;
  no BF16 bit-exact gate for non-exact candidates; real utterances, frozen
  originals reused every round; operator gains are not end-to-end gains.
- Every model run holds `/tmp/enginetailor-metal.lock`, then
  `~/.cache/enginetailor/metal-measure.lock`. Load one model or reference at a
  time on a 16 GB host and record swap and vm_stat swap-outs around each run.
- Records (receipts, ledgers, audio, tensors, logs) stay on the host that made
  them; Git keeps code, inputs and written conclusions (docs/ARCHIVE.md).

## 5. Option space

Ranked from measured shares; the ledger lists what already failed.

- Predictor (49% of M4 wall): whole-frame or per-step compiled graphs,
  per-layer fusion, the M=1 GEMV frontier 944fd18d at all five MLP sites,
  predictor attention over at most 16 keys. Dead ends: native BF16 linear
  provider (agreement fell), transpose views, row8 packs, explicit unrolls.
- Talker (43%): not yet attacked on M4; on M1 Pro only within whole-frame
  compilation.
- Codec decode (6% on M4): convolutional over many frames, the best fit for
  the ANE; not yet probed.
- Persistent-kernel design for the predictor frame:
  [design only](../experiments/qwen3-tts-megakernel-design-20261016/DESIGN.md).

## 8. Environment

| Item | M1 Pro (observed) | M4 (observed) |
|---|---|---|
| Python | 3.12.11 | 3.12.10 |
| MLX / mlx-metal | 0.32.3 | 0.32.3 |
| Transformers (tokenizer) | 5.19.0 | 5.19.0 |
| NumPy | 2.5.3 | 2.5.3 |
| MPS reference env | not pinned here; a local `/Users/haiyan/Documents/Infinity/Agent4Kernel/qwen-tts-env/reference-venv` exists (Python 3.11.2, torch 2.12.1, Transformers 4.57.3), not verified as the campaign's | none (no Torch on the M4 assets env) |
