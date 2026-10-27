# Qwen3-TTS M4 end-to-end Predictor MLP trial

Issue: https://github.com/qhy991/EngineTailor/issues/70

This experiment compares the existing source-bound MLX parity path with the
same path using the independently checked compiled Predictor MLP activation.
The confirmed operator candidate and its result are archived in this branch at
[`../qwen-tts-predictor-mlp-m4-20261014/final/worker/`](../qwen-tts-predictor-mlp-m4-20261014/final/worker/);
its service receipts stay on the mini. The final frontier `944fd18d` of the 10 h
protocol-v2 run is pinned here as `kernel_944fd18d.py` (`final_trial.py`).
The end-to-end runner reproduces that candidate's compiled activation at five
Predictor MLP sites; it does not select a new implementation in the runtime.
The reference source is the Qwen3-TTS tree from `282adc1dc5af4c48ffd17ea2f41e75cc5a24b7ee`;
the runner verifies its Git blobs before importing it. The model weights,
upstream MLX source, eight utterances, and generation settings are verified
before inference. No target runtime source or trusted gate is changed.

The first original run is frozen. Every later run must match its natural
termination, all generated codec codes, first-code tokens, and complete host
waveform bytes. Exact equality is appropriate for this algebraically identical
compiled activation. A mismatch halts the trial and requires manual audio
review and the full registered target authority before any integration claim.

Each timing call synthesizes all eight inputs, including waveform decoding and
host transfer. Warmup is excluded from the paired steady-state comparison.
Each ABBA or BAAB block records the eight-case sum for each call. A/A blocks
calibrate the setup before candidate comparisons. The prospective performance
rule is positive whole-suite gain with one-sided paired Wilcoxon p<=0.05 and
no statistically supported case regression over 1%, using the measurement
skill's rank_stats rule. A positive point estimate alone is not admission.

This is an independent end-to-end *research trial*, not the TTS target's
registered quality gate. Even an exact output match and stable latency gain do
not qualify the model for deployment or establish voice quality against the
original MPS model.

After reboot, run `bash experiments/qwen3_tts_m4_e2e/bench_after_reboot.sh`
from this checkout. It verifies the host, reuses the immutable originals,
runs five A/A blocks, and stops if any are contaminated or calibration detects
drift. It then runs five A/B blocks; a first admitted gain triggers a second,
independent five-block A/B confirmation. Each model stage is bounded to 40
minutes and holds both shared Metal locks. `final-summary.json` in the printed
evidence directory contains the measured gain, exact one-sided p-value,
per-case results, and admission-power estimate. The A/A and A/B fixed caps
mean this command can take roughly an hour; no unbounded retry occurs.
